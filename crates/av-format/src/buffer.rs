use crate::header::{FLAG_SRGB, FLAG_TOP_LEFT_ORIGIN, RqaBufHeader, RqaPixelFormat, RqaSemantic};
use crate::{FormatError, Result};
use half::f16;
use image::ImageFormat;
use memmap2::Mmap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

const PNG_SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

/// IEC 61966-2-1 sRGB to linear light transfer function.
#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    if !c.is_finite() {
        return c;
    }
    if c <= 0.0 {
        0.0
    } else if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// IEC 61966-2-1 linear light to sRGB transfer function.
#[inline]
pub fn linear_to_srgb(c: f32) -> f32 {
    if !c.is_finite() {
        return c;
    }
    if c <= 0.0 {
        0.0
    } else if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

enum BufferBacking {
    Mmap(Mmap),
    Owned(Vec<u8>),
}

impl BufferBacking {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Mmap(m) => m,
            Self::Owned(v) => v,
        }
    }
}

pub struct MmapRqaBuffer {
    backing: BufferBacking,
    header: RqaBufHeader,
    pixel_format: RqaPixelFormat,
    semantic: RqaSemantic,
}

impl MmapRqaBuffer {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let mut file = File::open(path)?;
        let len = file.metadata()?.len();
        if len >= 8 {
            let mut sig = [0u8; 8];
            file.read_exact(&mut sig)?;
            if &sig == PNG_SIGNATURE {
                file.seek(SeekFrom::Start(0))?;
                let mut raw = Vec::with_capacity(len as usize);
                file.read_to_end(&mut raw)?;
                let decoded = image::load_from_memory_with_format(&raw, ImageFormat::Png)
                    .map_err(|e| FormatError::Png(e.to_string()))?;
                let rgba = decoded.into_rgba8();
                let (w, h) = rgba.dimensions();
                return Self::from_rgba8_owned(
                    w,
                    h,
                    RqaSemantic::Final,
                    1.0,
                    FLAG_TOP_LEFT_ORIGIN | FLAG_SRGB,
                    rgba.as_raw(),
                );
            }
        }
        if len < 64 {
            return Err(FormatError::InvalidHeader(format!(
                "file too small ({len} bytes < 64)"
            )));
        }
        // SAFETY: read-only mapping of an immutable .rqabuf capture file.
        let mmap = unsafe { Mmap::map(&file)? };
        Self::from_backing(BufferBacking::Mmap(mmap))
    }

    pub fn from_rgba8_owned(
        width: u32,
        height: u32,
        semantic: RqaSemantic,
        scale_factor: f32,
        flags: u32,
        rgba_bytes: &[u8],
    ) -> Result<Self> {
        let header = RqaBufHeader::new(
            width,
            height,
            0,
            RqaPixelFormat::Rgba8Unorm,
            semantic,
            0,
            scale_factor,
            0.0,
            1.0,
            flags,
        )?;
        let expected = header.payload_bytes as usize;
        if rgba_bytes.len() < expected {
            return Err(FormatError::InvalidHeader(format!(
                "rgba8 payload too small: {} < {expected}",
                rgba_bytes.len()
            )));
        }
        let mut owned = Vec::with_capacity(64 + expected);
        owned.extend_from_slice(&header.to_le_bytes());
        owned.extend_from_slice(&rgba_bytes[..expected]);
        Self::from_bytes(owned)
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::from_backing(BufferBacking::Owned(bytes))
    }

    fn from_backing(backing: BufferBacking) -> Result<Self> {
        let bytes = backing.as_bytes();
        if bytes.len() < 64 {
            return Err(FormatError::InvalidHeader(format!(
                "file too small ({} bytes < 64)",
                bytes.len()
            )));
        }
        let raw_hdr: &[u8; 64] = bytes[0..64].try_into().unwrap();
        let header = RqaBufHeader::from_le_bytes(raw_hdr);
        let (pixel_format, semantic) = header.validate()?;
        let required = 64u64
            .checked_add(header.payload_bytes)
            .ok_or_else(|| FormatError::InvalidHeader("file size overflow".into()))?;
        if (bytes.len() as u64) < required {
            return Err(FormatError::InvalidHeader(format!(
                "file truncated: {} bytes < required {required}",
                bytes.len()
            )));
        }
        Ok(Self {
            backing,
            header,
            pixel_format,
            semantic,
        })
    }

    #[inline]
    pub fn header(&self) -> &RqaBufHeader {
        &self.header
    }

    #[inline]
    pub fn width(&self) -> u32 {
        self.header.width
    }

    #[inline]
    pub fn height(&self) -> u32 {
        self.header.height
    }

    #[inline]
    pub fn pixel_format(&self) -> RqaPixelFormat {
        self.pixel_format
    }

    #[inline]
    pub fn semantic(&self) -> RqaSemantic {
        self.semantic
    }

    #[inline]
    pub fn is_srgb(&self) -> bool {
        self.header.is_srgb()
    }

    #[inline]
    pub fn is_premultiplied_alpha(&self) -> bool {
        self.header.is_premultiplied_alpha()
    }

    #[inline]
    pub fn is_top_left(&self) -> bool {
        self.header.is_top_left()
    }

    #[inline]
    pub fn payload(&self) -> &[u8] {
        let end = 64 + self.header.payload_bytes as usize;
        &self.backing.as_bytes()[64..end]
    }

    /// Returns the raw byte slice for logical top-down row `y` (handles TOP_LEFT_ORIGIN flip).
    #[inline]
    pub fn row_bytes(&self, y: u32) -> &[u8] {
        debug_assert!(y < self.header.height);
        let phys_y = if self.header.is_top_left() {
            y
        } else {
            self.header.height - 1 - y
        };
        let pitch = self.header.row_pitch_bytes as usize;
        let start = (phys_y as usize) * pitch;
        &self.payload()[start..start + pitch]
    }

    /// Reads pixel `(x, y)` as `[r, g, b, a]` in the buffer's native encoding (sRGB or linear),
    /// safely handling arbitrary unaligned `row_pitch_bytes` and `f16 -> f32` conversion.
    #[inline]
    pub fn read_rgba_f32(&self, x: u32, y: u32) -> [f32; 4] {
        debug_assert!(x < self.header.width && y < self.header.height);
        let row = self.row_bytes(y);
        let bpp = self.pixel_format.bpp();
        let off = (x as usize) * bpp;
        match self.pixel_format {
            RqaPixelFormat::Rgba8Unorm => [
                row[off] as f32 / 255.0,
                row[off + 1] as f32 / 255.0,
                row[off + 2] as f32 / 255.0,
                row[off + 3] as f32 / 255.0,
            ],
            RqaPixelFormat::Bgra8Unorm => [
                row[off + 2] as f32 / 255.0,
                row[off + 1] as f32 / 255.0,
                row[off] as f32 / 255.0,
                row[off + 3] as f32 / 255.0,
            ],
            RqaPixelFormat::Rgba16f => {
                let r = f16::from_le_bytes([row[off], row[off + 1]]).to_f32();
                let g = f16::from_le_bytes([row[off + 2], row[off + 3]]).to_f32();
                let b = f16::from_le_bytes([row[off + 4], row[off + 5]]).to_f32();
                let a = f16::from_le_bytes([row[off + 6], row[off + 7]]).to_f32();
                [r, g, b, a]
            }
            RqaPixelFormat::R32f => {
                let v = f32::from_le_bytes([row[off], row[off + 1], row[off + 2], row[off + 3]]);
                [v, v, v, 1.0]
            }
            RqaPixelFormat::R16f => {
                let v = f16::from_le_bytes([row[off], row[off + 1]]).to_f32();
                [v, v, v, 1.0]
            }
            RqaPixelFormat::R8Unorm => {
                let v = row[off] as f32 / 255.0;
                [v, v, v, 1.0]
            }
        }
    }

    #[inline]
    pub fn read_scalar_f32(&self, x: u32, y: u32) -> f32 {
        self.read_rgba_f32(x, y)[0]
    }

    /// Reads pixel `(x, y)` in linear light (decoding sRGB RGB channels when `FLAG_SRGB` is set).
    #[inline]
    pub fn read_rgba_linear(&self, x: u32, y: u32) -> [f32; 4] {
        let p = self.read_rgba_f32(x, y);
        if self.is_srgb() {
            [
                srgb_to_linear(p[0]),
                srgb_to_linear(p[1]),
                srgb_to_linear(p[2]),
                p[3],
            ]
        } else {
            p
        }
    }

    /// Reads pixel `(x, y)` as display sRGB `[u8; 4]` (encoding linear buffers via IEC 61966-2-1).
    #[inline]
    pub fn read_rgba_srgb_u8(&self, x: u32, y: u32) -> [u8; 4] {
        let p = self.read_rgba_f32(x, y);
        let to_u8 = |v: f32| -> u8 {
            if !v.is_finite() {
                255
            } else {
                (v.clamp(0.0, 1.0) * 255.0).round() as u8
            }
        };
        if self.is_srgb() {
            [to_u8(p[0]), to_u8(p[1]), to_u8(p[2]), to_u8(p[3])]
        } else {
            [
                to_u8(linear_to_srgb(p[0])),
                to_u8(linear_to_srgb(p[1])),
                to_u8(linear_to_srgb(p[2])),
                to_u8(p[3]),
            ]
        }
    }
}

pub fn write_rqabuf(path: impl AsRef<Path>, header: &RqaBufHeader, payload: &[u8]) -> Result<()> {
    header.validate()?;
    if (payload.len() as u64) < header.payload_bytes {
        return Err(FormatError::InvalidHeader(format!(
            "payload too small: {} < {}",
            payload.len(),
            header.payload_bytes
        )));
    }
    if let Some(parent) = path.as_ref().parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let mut file = File::create(path)?;
    file.write_all(&header.to_le_bytes())?;
    file.write_all(&payload[..header.payload_bytes as usize])?;
    file.flush()?;
    Ok(())
}

fn validate_pixel_slice_len(width: u32, height: u32, actual_len: usize) -> Result<()> {
    let expected = (width as u64)
        .checked_mul(height as u64)
        .ok_or_else(|| FormatError::InvalidHeader("pixel count overflow".into()))?;
    if (actual_len as u64) < expected {
        return Err(FormatError::InvalidHeader(format!(
            "pixel slice too small: {actual_len} < {width}x{height} ({expected})"
        )));
    }
    Ok(())
}

fn payload_len_usize(header: &RqaBufHeader) -> Result<usize> {
    usize::try_from(header.payload_bytes)
        .map_err(|_| FormatError::InvalidHeader("payload_bytes exceeds usize::MAX".into()))
}

/// Helper to build a synthetic RGBA8 `.rqabuf` with optional custom `row_pitch_bytes`.
#[allow(clippy::too_many_arguments)]
pub fn write_rqabuf_rgba8(
    path: impl AsRef<Path>,
    width: u32,
    height: u32,
    row_pitch_bytes: u32,
    semantic: RqaSemantic,
    frame_index: u32,
    flags: u32,
    pixels: &[[u8; 4]],
) -> Result<()> {
    validate_pixel_slice_len(width, height, pixels.len())?;
    let header = RqaBufHeader::new(
        width,
        height,
        row_pitch_bytes,
        RqaPixelFormat::Rgba8Unorm,
        semantic,
        frame_index,
        1.0,
        0.1,
        1000.0,
        flags,
    )?;
    let pitch = header.row_pitch_bytes as usize;
    let mut payload = vec![0u8; payload_len_usize(&header)?];
    for y in 0..height as usize {
        let row_dst = &mut payload[y * pitch..y * pitch + (width as usize) * 4];
        for x in 0..width as usize {
            let p = pixels[y * (width as usize) + x];
            row_dst[x * 4..x * 4 + 4].copy_from_slice(&p);
        }
    }
    write_rqabuf(path, &header, &payload)
}

/// Helper to build a synthetic RGBA16F `.rqabuf` with optional custom `row_pitch_bytes`.
#[allow(clippy::too_many_arguments)]
pub fn write_rqabuf_rgba16f(
    path: impl AsRef<Path>,
    width: u32,
    height: u32,
    row_pitch_bytes: u32,
    semantic: RqaSemantic,
    frame_index: u32,
    flags: u32,
    pixels: &[[f32; 4]],
) -> Result<()> {
    validate_pixel_slice_len(width, height, pixels.len())?;
    let header = RqaBufHeader::new(
        width,
        height,
        row_pitch_bytes,
        RqaPixelFormat::Rgba16f,
        semantic,
        frame_index,
        1.0,
        0.1,
        1000.0,
        flags,
    )?;
    let pitch = header.row_pitch_bytes as usize;
    let mut payload = vec![0u8; payload_len_usize(&header)?];
    for y in 0..height as usize {
        let row_dst = &mut payload[y * pitch..y * pitch + (width as usize) * 8];
        for x in 0..width as usize {
            let p = pixels[y * (width as usize) + x];
            for (c, &val) in p.iter().enumerate() {
                let bytes = f16::from_f32(val).to_le_bytes();
                row_dst[x * 8 + c * 2..x * 8 + c * 2 + 2].copy_from_slice(&bytes);
            }
        }
    }
    write_rqabuf(path, &header, &payload)
}

/// Helper to build a synthetic R32F `.rqabuf`.
#[allow(clippy::too_many_arguments)]
pub fn write_rqabuf_r32f(
    path: impl AsRef<Path>,
    width: u32,
    height: u32,
    row_pitch_bytes: u32,
    semantic: RqaSemantic,
    frame_index: u32,
    flags: u32,
    values: &[f32],
) -> Result<()> {
    validate_pixel_slice_len(width, height, values.len())?;
    let header = RqaBufHeader::new(
        width,
        height,
        row_pitch_bytes,
        RqaPixelFormat::R32f,
        semantic,
        frame_index,
        1.0,
        0.1,
        1000.0,
        flags,
    )?;
    let pitch = header.row_pitch_bytes as usize;
    let mut payload = vec![0u8; payload_len_usize(&header)?];
    for y in 0..height as usize {
        let row_dst = &mut payload[y * pitch..y * pitch + (width as usize) * 4];
        for x in 0..width as usize {
            let bytes = values[y * (width as usize) + x].to_le_bytes();
            row_dst[x * 4..x * 4 + 4].copy_from_slice(&bytes);
        }
    }
    write_rqabuf(path, &header, &payload)
}

/// Helper to build a synthetic R16F `.rqabuf`.
#[allow(clippy::too_many_arguments)]
pub fn write_rqabuf_r16f(
    path: impl AsRef<Path>,
    width: u32,
    height: u32,
    row_pitch_bytes: u32,
    semantic: RqaSemantic,
    frame_index: u32,
    flags: u32,
    values: &[f32],
) -> Result<()> {
    validate_pixel_slice_len(width, height, values.len())?;
    let header = RqaBufHeader::new(
        width,
        height,
        row_pitch_bytes,
        RqaPixelFormat::R16f,
        semantic,
        frame_index,
        1.0,
        0.1,
        1000.0,
        flags,
    )?;
    let pitch = header.row_pitch_bytes as usize;
    let mut payload = vec![0u8; payload_len_usize(&header)?];
    for y in 0..height as usize {
        let row_dst = &mut payload[y * pitch..y * pitch + (width as usize) * 2];
        for x in 0..width as usize {
            let bytes = f16::from_f32(values[y * (width as usize) + x]).to_le_bytes();
            row_dst[x * 2..x * 2 + 2].copy_from_slice(&bytes);
        }
    }
    write_rqabuf(path, &header, &payload)
}

/// Helper to build a synthetic R8_UNORM `.rqabuf`.
#[allow(clippy::too_many_arguments)]
pub fn write_rqabuf_r8(
    path: impl AsRef<Path>,
    width: u32,
    height: u32,
    row_pitch_bytes: u32,
    semantic: RqaSemantic,
    frame_index: u32,
    flags: u32,
    values: &[u8],
) -> Result<()> {
    validate_pixel_slice_len(width, height, values.len())?;
    let header = RqaBufHeader::new(
        width,
        height,
        row_pitch_bytes,
        RqaPixelFormat::R8Unorm,
        semantic,
        frame_index,
        1.0,
        0.1,
        1000.0,
        flags,
    )?;
    let pitch = header.row_pitch_bytes as usize;
    let mut payload = vec![0u8; payload_len_usize(&header)?];
    for y in 0..height as usize {
        let row_dst = &mut payload[y * pitch..y * pitch + (width as usize)];
        row_dst.copy_from_slice(&values[y * (width as usize)..(y + 1) * (width as usize)]);
    }
    write_rqabuf(path, &header, &payload)
}
