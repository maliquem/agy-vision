use crate::header::{FLAG_SRGB, FLAG_TOP_LEFT_ORIGIN, RqaBufHeader, RqaPixelFormat, RqaSemantic};
use crate::{FormatError, Result};
use half::f16;
use image::ImageFormat;
use memmap2::Mmap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::OnceLock;

const PNG_SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

static F16_LINEAR_TO_SRGB_LUT: OnceLock<Box<[u8; 65536]>> = OnceLock::new();
static F16_LINEAR_U8_LUT: OnceLock<Box<[u8; 65536]>> = OnceLock::new();
static F32_LINEAR_TO_SRGB_LUT_4096: OnceLock<Box<[u8; 4096]>> = OnceLock::new();
static U8_LINEAR_TO_SRGB_LUT: OnceLock<[u8; 256]> = OnceLock::new();

#[inline]
fn f32_to_u8_clamped(v: f32) -> u8 {
    if !v.is_finite() {
        255
    } else if v <= 0.0 {
        0
    } else if v >= 1.0 {
        255
    } else {
        (v * 255.0).round() as u8
    }
}

fn f16_linear_to_srgb_lut() -> &'static [u8; 65536] {
    F16_LINEAR_TO_SRGB_LUT.get_or_init(|| {
        let mut table = vec![0u8; 65536].into_boxed_slice();
        for (bits, slot) in table.iter_mut().enumerate() {
            let v = f16::from_bits(bits as u16).to_f32();
            *slot = if !v.is_finite() {
                255
            } else if v <= 0.0 {
                0
            } else if v >= 1.0 {
                255
            } else {
                f32_to_u8_clamped(linear_to_srgb(v))
            };
        }
        table.try_into().expect("exact 65536-entry f16 sRGB LUT")
    })
}

fn f16_linear_u8_lut() -> &'static [u8; 65536] {
    F16_LINEAR_U8_LUT.get_or_init(|| {
        let mut table = vec![0u8; 65536].into_boxed_slice();
        for (bits, slot) in table.iter_mut().enumerate() {
            let v = f16::from_bits(bits as u16).to_f32();
            *slot = f32_to_u8_clamped(v);
        }
        table.try_into().expect("exact 65536-entry f16 linear u8 LUT")
    })
}

fn f32_linear_to_srgb_lut_4096() -> &'static [u8; 4096] {
    F32_LINEAR_TO_SRGB_LUT_4096.get_or_init(|| {
        let mut table = vec![0u8; 4096].into_boxed_slice();
        for (idx, slot) in table.iter_mut().enumerate() {
            let v = idx as f32 / 4095.0;
            *slot = f32_to_u8_clamped(linear_to_srgb(v));
        }
        table.try_into().expect("exact 4096-entry f32 sRGB LUT")
    })
}

fn u8_linear_to_srgb_lut() -> &'static [u8; 256] {
    U8_LINEAR_TO_SRGB_LUT.get_or_init(|| {
        let mut table = [0u8; 256];
        for (i, slot) in table.iter_mut().enumerate() {
            *slot = f32_to_u8_clamped(linear_to_srgb(i as f32 / 255.0));
        }
        table
    })
}

/// Converts a linear `u8` channel (`0..=255`) into display sRGB `u8` via 256-entry LUT.
#[inline]
pub fn u8_linear_to_srgb(v: u8) -> u8 {
    u8_linear_to_srgb_lut()[v as usize]
}

/// Converts raw IEEE-754 `f16` bits (linear light) into display sRGB `u8` via 65,536-entry LUT.
#[inline]
pub fn f16_bits_to_srgb_u8(bits: u16) -> u8 {
    f16_linear_to_srgb_lut()[bits as usize]
}

/// Converts raw IEEE-754 `f16` bits into clamped `u8` (`0..=255`) via 65,536-entry LUT.
#[inline]
pub fn f16_bits_to_u8(bits: u16) -> u8 {
    f16_linear_u8_lut()[bits as usize]
}

/// Converts a linear `f32` scalar into display sRGB `u8` via 4096-entry LUT.
#[inline]
pub fn f32_linear_to_srgb_u8(v: f32) -> u8 {
    if !v.is_finite() {
        255
    } else if v <= 0.0 {
        0
    } else if v >= 1.0 {
        255
    } else {
        let idx = (v * 4095.0).round() as usize;
        f32_linear_to_srgb_lut_4096()[idx.min(4095)]
    }
}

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

    /// Reads pixel `(x, y)` as display sRGB `[u8; 4]` (encoding linear buffers via IEC 61966-2-1 LUTs).
    #[inline]
    pub fn read_rgba_srgb_u8(&self, x: u32, y: u32) -> [u8; 4] {
        debug_assert!(x < self.header.width && y < self.header.height);
        let row = self.row_bytes(y);
        let off = (x as usize) * self.pixel_format.bpp();
        let is_srgb = self.is_srgb();
        match self.pixel_format {
            RqaPixelFormat::Rgba8Unorm => {
                if is_srgb {
                    [row[off], row[off + 1], row[off + 2], row[off + 3]]
                } else {
                    let lut = u8_linear_to_srgb_lut();
                    [
                        lut[row[off] as usize],
                        lut[row[off + 1] as usize],
                        lut[row[off + 2] as usize],
                        row[off + 3],
                    ]
                }
            }
            RqaPixelFormat::Bgra8Unorm => {
                if is_srgb {
                    [row[off + 2], row[off + 1], row[off], row[off + 3]]
                } else {
                    let lut = u8_linear_to_srgb_lut();
                    [
                        lut[row[off + 2] as usize],
                        lut[row[off + 1] as usize],
                        lut[row[off] as usize],
                        row[off + 3],
                    ]
                }
            }
            RqaPixelFormat::Rgba16f => {
                let rgb_lut = if is_srgb {
                    f16_linear_u8_lut()
                } else {
                    f16_linear_to_srgb_lut()
                };
                let a_lut = f16_linear_u8_lut();
                let r = u16::from_le_bytes([row[off], row[off + 1]]) as usize;
                let g = u16::from_le_bytes([row[off + 2], row[off + 3]]) as usize;
                let b = u16::from_le_bytes([row[off + 4], row[off + 5]]) as usize;
                let a = u16::from_le_bytes([row[off + 6], row[off + 7]]) as usize;
                [rgb_lut[r], rgb_lut[g], rgb_lut[b], a_lut[a]]
            }
            RqaPixelFormat::R32f => {
                let v = f32::from_le_bytes([row[off], row[off + 1], row[off + 2], row[off + 3]]);
                let u = if is_srgb {
                    f32_to_u8_clamped(v)
                } else {
                    f32_linear_to_srgb_u8(v)
                };
                [u, u, u, 255]
            }
            RqaPixelFormat::R16f => {
                let lut = if is_srgb {
                    f16_linear_u8_lut()
                } else {
                    f16_linear_to_srgb_lut()
                };
                let bits = u16::from_le_bytes([row[off], row[off + 1]]) as usize;
                let u = lut[bits];
                [u, u, u, 255]
            }
            RqaPixelFormat::R8Unorm => {
                let u = if is_srgb {
                    row[off]
                } else {
                    u8_linear_to_srgb_lut()[row[off] as usize]
                };
                [u, u, u, 255]
            }
        }
    }

    /// Converts the entire buffer into tightly packed top-down RGBA8 display-sRGB bytes,
    /// preserving alpha.
    pub fn to_rgba8_srgb_vec(&self) -> Vec<u8> {
        self.convert_to_rgba8_srgb_vec(false)
    }

    /// Converts the entire buffer into tightly packed top-down RGBA8 display-sRGB bytes
    /// with alpha forced to `255`.
    pub fn to_rgb_opaque_rgba8_vec(&self) -> Vec<u8> {
        self.convert_to_rgba8_srgb_vec(true)
    }

    fn convert_to_rgba8_srgb_vec(&self, force_opaque: bool) -> Vec<u8> {
        let w = self.header.width as usize;
        let h = self.header.height as usize;
        let row_rgba_bytes = w * 4;
        let mut out = vec![0u8; row_rgba_bytes * h];
        let is_srgb = self.is_srgb();

        match self.pixel_format {
            RqaPixelFormat::Rgba8Unorm => {
                if is_srgb {
                    for (y, dst_row) in out.chunks_exact_mut(row_rgba_bytes).enumerate() {
                        let src_row = &self.row_bytes(y as u32)[..row_rgba_bytes];
                        dst_row.copy_from_slice(src_row);
                        if force_opaque {
                            for px in dst_row.chunks_exact_mut(4) {
                                px[3] = 255;
                            }
                        }
                    }
                } else {
                    let lut = u8_linear_to_srgb_lut();
                    for (y, dst_row) in out.chunks_exact_mut(row_rgba_bytes).enumerate() {
                        let src_row = &self.row_bytes(y as u32)[..row_rgba_bytes];
                        for (src, dst) in src_row.chunks_exact(4).zip(dst_row.chunks_exact_mut(4)) {
                            dst[0] = lut[src[0] as usize];
                            dst[1] = lut[src[1] as usize];
                            dst[2] = lut[src[2] as usize];
                            dst[3] = if force_opaque { 255 } else { src[3] };
                        }
                    }
                }
            }
            RqaPixelFormat::Bgra8Unorm => {
                if is_srgb {
                    for (y, dst_row) in out.chunks_exact_mut(row_rgba_bytes).enumerate() {
                        let src_row = &self.row_bytes(y as u32)[..row_rgba_bytes];
                        for (src, dst) in src_row.chunks_exact(4).zip(dst_row.chunks_exact_mut(4)) {
                            dst[0] = src[2];
                            dst[1] = src[1];
                            dst[2] = src[0];
                            dst[3] = if force_opaque { 255 } else { src[3] };
                        }
                    }
                } else {
                    let lut = u8_linear_to_srgb_lut();
                    for (y, dst_row) in out.chunks_exact_mut(row_rgba_bytes).enumerate() {
                        let src_row = &self.row_bytes(y as u32)[..row_rgba_bytes];
                        for (src, dst) in src_row.chunks_exact(4).zip(dst_row.chunks_exact_mut(4)) {
                            dst[0] = lut[src[2] as usize];
                            dst[1] = lut[src[1] as usize];
                            dst[2] = lut[src[0] as usize];
                            dst[3] = if force_opaque { 255 } else { src[3] };
                        }
                    }
                }
            }
            RqaPixelFormat::Rgba16f => {
                let rgb_lut = if is_srgb {
                    f16_linear_u8_lut()
                } else {
                    f16_linear_to_srgb_lut()
                };
                let src_row_bytes = w * 8;
                if force_opaque {
                    for (y, dst_row) in out.chunks_exact_mut(row_rgba_bytes).enumerate() {
                        let src_row = &self.row_bytes(y as u32)[..src_row_bytes];
                        for (src, dst) in src_row.chunks_exact(8).zip(dst_row.chunks_exact_mut(4)) {
                            let r = u16::from_le_bytes([src[0], src[1]]) as usize;
                            let g = u16::from_le_bytes([src[2], src[3]]) as usize;
                            let b = u16::from_le_bytes([src[4], src[5]]) as usize;
                            dst[0] = rgb_lut[r];
                            dst[1] = rgb_lut[g];
                            dst[2] = rgb_lut[b];
                            dst[3] = 255;
                        }
                    }
                } else {
                    let a_lut = f16_linear_u8_lut();
                    for (y, dst_row) in out.chunks_exact_mut(row_rgba_bytes).enumerate() {
                        let src_row = &self.row_bytes(y as u32)[..src_row_bytes];
                        for (src, dst) in src_row.chunks_exact(8).zip(dst_row.chunks_exact_mut(4)) {
                            let r = u16::from_le_bytes([src[0], src[1]]) as usize;
                            let g = u16::from_le_bytes([src[2], src[3]]) as usize;
                            let b = u16::from_le_bytes([src[4], src[5]]) as usize;
                            let a = u16::from_le_bytes([src[6], src[7]]) as usize;
                            dst[0] = rgb_lut[r];
                            dst[1] = rgb_lut[g];
                            dst[2] = rgb_lut[b];
                            dst[3] = a_lut[a];
                        }
                    }
                }
            }
            RqaPixelFormat::R16f => {
                let lut = if is_srgb {
                    f16_linear_u8_lut()
                } else {
                    f16_linear_to_srgb_lut()
                };
                let src_row_bytes = w * 2;
                for (y, dst_row) in out.chunks_exact_mut(row_rgba_bytes).enumerate() {
                    let src_row = &self.row_bytes(y as u32)[..src_row_bytes];
                    for (src, dst) in src_row.chunks_exact(2).zip(dst_row.chunks_exact_mut(4)) {
                        let v = lut[u16::from_le_bytes([src[0], src[1]]) as usize];
                        dst[0] = v;
                        dst[1] = v;
                        dst[2] = v;
                        dst[3] = 255;
                    }
                }
            }
            RqaPixelFormat::R32f => {
                let src_row_bytes = w * 4;
                for (y, dst_row) in out.chunks_exact_mut(row_rgba_bytes).enumerate() {
                    let src_row = &self.row_bytes(y as u32)[..src_row_bytes];
                    for (src, dst) in src_row.chunks_exact(4).zip(dst_row.chunks_exact_mut(4)) {
                        let f = f32::from_le_bytes([src[0], src[1], src[2], src[3]]);
                        let v = if is_srgb {
                            f32_to_u8_clamped(f)
                        } else {
                            f32_linear_to_srgb_u8(f)
                        };
                        dst[0] = v;
                        dst[1] = v;
                        dst[2] = v;
                        dst[3] = 255;
                    }
                }
            }
            RqaPixelFormat::R8Unorm => {
                if is_srgb {
                    for (y, dst_row) in out.chunks_exact_mut(row_rgba_bytes).enumerate() {
                        let src_row = &self.row_bytes(y as u32)[..w];
                        for (&v, dst) in src_row.iter().zip(dst_row.chunks_exact_mut(4)) {
                            dst[0] = v;
                            dst[1] = v;
                            dst[2] = v;
                            dst[3] = 255;
                        }
                    }
                } else {
                    let lut = u8_linear_to_srgb_lut();
                    for (y, dst_row) in out.chunks_exact_mut(row_rgba_bytes).enumerate() {
                        let src_row = &self.row_bytes(y as u32)[..w];
                        for (&raw, dst) in src_row.iter().zip(dst_row.chunks_exact_mut(4)) {
                            let v = lut[raw as usize];
                            dst[0] = v;
                            dst[1] = v;
                            dst[2] = v;
                            dst[3] = 255;
                        }
                    }
                }
            }
        }
        out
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
