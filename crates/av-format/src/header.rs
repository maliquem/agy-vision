use crate::{FormatError, Result};
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

pub const RQA_BUF_MAGIC: [u8; 8] = *b"RQABUF01";

pub const FLAG_REVERSED_Z: u32 = 1 << 0;
pub const FLAG_PREMULTIPLIED_ALPHA: u32 = 1 << 1;
pub const FLAG_TOP_LEFT_ORIGIN: u32 = 1 << 2;
pub const FLAG_SRGB: u32 = 1 << 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u16)]
pub enum RqaPixelFormat {
    Rgba8Unorm = 1,
    Bgra8Unorm = 2,
    Rgba16f = 3,
    R32f = 4,
    R16f = 5,
    R8Unorm = 6,
}

impl RqaPixelFormat {
    pub fn from_u16(value: u16) -> Result<Self> {
        match value {
            1 => Ok(Self::Rgba8Unorm),
            2 => Ok(Self::Bgra8Unorm),
            3 => Ok(Self::Rgba16f),
            4 => Ok(Self::R32f),
            5 => Ok(Self::R16f),
            6 => Ok(Self::R8Unorm),
            other => Err(FormatError::InvalidHeader(format!(
                "unknown pixel_format: {other}"
            ))),
        }
    }

    pub const fn bpp(self) -> usize {
        match self {
            Self::Rgba8Unorm | Self::Bgra8Unorm | Self::R32f => 4,
            Self::Rgba16f => 8,
            Self::R16f => 2,
            Self::R8Unorm => 1,
        }
    }

    pub const fn is_float(self) -> bool {
        matches!(self, Self::Rgba16f | Self::R32f | Self::R16f)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u16)]
pub enum RqaSemantic {
    SceneRaw = 1,
    Depth = 2,
    FogTrans = 3,
    AoRaw = 4,
    ScenePostFx = 5,
    UiPlane = 6,
    Final = 7,
    Native1x = 8,
}

impl RqaSemantic {
    pub fn from_u16(value: u16) -> Result<Self> {
        match value {
            1 => Ok(Self::SceneRaw),
            2 => Ok(Self::Depth),
            3 => Ok(Self::FogTrans),
            4 => Ok(Self::AoRaw),
            5 => Ok(Self::ScenePostFx),
            6 => Ok(Self::UiPlane),
            7 => Ok(Self::Final),
            8 => Ok(Self::Native1x),
            other => Err(FormatError::InvalidHeader(format!(
                "unknown semantic: {other}"
            ))),
        }
    }

    pub fn parse_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "scene_raw" | "sceneraw" => Some(Self::SceneRaw),
            "depth" | "depth_buffer" => Some(Self::Depth),
            "fog_trans" | "fogtrans" | "fog_transmittance" => Some(Self::FogTrans),
            "ao_raw" | "aoraw" | "ssao_raw" => Some(Self::AoRaw),
            "scene_postfx" | "scenepostfx" | "postfx" => Some(Self::ScenePostFx),
            "ui_plane" | "uiplane" | "ui" => Some(Self::UiPlane),
            "final" | "final_composite" => Some(Self::Final),
            "native_1x" | "native1x" => Some(Self::Native1x),
            _ => None,
        }
    }

    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::SceneRaw => "scene_raw",
            Self::Depth => "depth",
            Self::FogTrans => "fog_trans",
            Self::AoRaw => "ao_raw",
            Self::ScenePostFx => "scene_postfx",
            Self::UiPlane => "ui_plane",
            Self::Final => "final",
            Self::Native1x => "native_1x",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct RqaBufHeader {
    pub magic: [u8; 8],
    pub width: u32,
    pub height: u32,
    pub row_pitch_bytes: u32,
    pub pixel_format: u16,
    pub semantic: u16,
    pub frame_index: u32,
    pub scale_factor: f32,
    pub depth_near: f32,
    pub depth_far: f32,
    pub flags: u32,
    pub reserved_pad: u32,
    pub payload_bytes: u64,
    pub reserved_hash: u64,
}

const _: () = {
    assert!(core::mem::size_of::<RqaBufHeader>() == 64);
    assert!(core::mem::offset_of!(RqaBufHeader, payload_bytes) == 48);
    assert!(core::mem::offset_of!(RqaBufHeader, reserved_hash) == 56);
};

impl RqaBufHeader {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        width: u32,
        height: u32,
        row_pitch_bytes: u32,
        pixel_format: RqaPixelFormat,
        semantic: RqaSemantic,
        frame_index: u32,
        scale_factor: f32,
        depth_near: f32,
        depth_far: f32,
        flags: u32,
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(FormatError::InvalidHeader(
                "width and height must be > 0".into(),
            ));
        }
        let min_pitch = (width as u64)
            .checked_mul(pixel_format.bpp() as u64)
            .ok_or_else(|| FormatError::InvalidHeader("row pitch overflow".into()))?;
        if min_pitch > u32::MAX as u64 {
            return Err(FormatError::InvalidHeader(
                "row pitch exceeds u32::MAX".into(),
            ));
        }
        let pitch = if row_pitch_bytes == 0 {
            min_pitch as u32
        } else if (row_pitch_bytes as u64) < min_pitch {
            return Err(FormatError::InvalidHeader(format!(
                "row_pitch_bytes ({row_pitch_bytes}) < width * bpp ({min_pitch})"
            )));
        } else {
            row_pitch_bytes
        };
        let payload_bytes = (pitch as u64)
            .checked_mul(height as u64)
            .ok_or_else(|| FormatError::InvalidHeader("payload_bytes overflow".into()))?;
        Ok(Self {
            magic: RQA_BUF_MAGIC,
            width,
            height,
            row_pitch_bytes: pitch,
            pixel_format: pixel_format as u16,
            semantic: semantic as u16,
            frame_index,
            scale_factor,
            depth_near,
            depth_far,
            flags,
            reserved_pad: 0,
            payload_bytes,
            reserved_hash: 0,
        })
    }

    pub fn validate(&self) -> Result<(RqaPixelFormat, RqaSemantic)> {
        if self.magic != RQA_BUF_MAGIC {
            return Err(FormatError::InvalidHeader(format!(
                "bad magic: {:?}",
                self.magic
            )));
        }
        if self.width == 0 || self.height == 0 {
            return Err(FormatError::InvalidHeader(
                "width and height must be > 0".into(),
            ));
        }
        if self.reserved_pad != 0 {
            return Err(FormatError::InvalidHeader(format!(
                "reserved_pad must be 0, got {}",
                self.reserved_pad
            )));
        }
        let fmt = RqaPixelFormat::from_u16(self.pixel_format)?;
        let sem = RqaSemantic::from_u16(self.semantic)?;
        let min_pitch = (self.width as u64)
            .checked_mul(fmt.bpp() as u64)
            .ok_or_else(|| FormatError::InvalidHeader("row pitch overflow".into()))?;
        if (self.row_pitch_bytes as u64) < min_pitch {
            return Err(FormatError::InvalidHeader(format!(
                "row_pitch_bytes ({}) < width * bpp ({min_pitch})",
                self.row_pitch_bytes
            )));
        }
        let expected_payload = (self.row_pitch_bytes as u64)
            .checked_mul(self.height as u64)
            .ok_or_else(|| FormatError::InvalidHeader("payload_bytes overflow".into()))?;
        if self.payload_bytes != expected_payload {
            return Err(FormatError::InvalidHeader(format!(
                "payload_bytes ({}) != row_pitch_bytes * height ({expected_payload})",
                self.payload_bytes
            )));
        }
        Ok((fmt, sem))
    }

    pub fn to_le_bytes(&self) -> [u8; 64] {
        let mut out = [0u8; 64];
        out[0..8].copy_from_slice(&self.magic);
        out[8..12].copy_from_slice(&self.width.to_le_bytes());
        out[12..16].copy_from_slice(&self.height.to_le_bytes());
        out[16..20].copy_from_slice(&self.row_pitch_bytes.to_le_bytes());
        out[20..22].copy_from_slice(&self.pixel_format.to_le_bytes());
        out[22..24].copy_from_slice(&self.semantic.to_le_bytes());
        out[24..28].copy_from_slice(&self.frame_index.to_le_bytes());
        out[28..32].copy_from_slice(&self.scale_factor.to_le_bytes());
        out[32..36].copy_from_slice(&self.depth_near.to_le_bytes());
        out[36..40].copy_from_slice(&self.depth_far.to_le_bytes());
        out[40..44].copy_from_slice(&self.flags.to_le_bytes());
        out[44..48].copy_from_slice(&self.reserved_pad.to_le_bytes());
        out[48..56].copy_from_slice(&self.payload_bytes.to_le_bytes());
        out[56..64].copy_from_slice(&self.reserved_hash.to_le_bytes());
        out
    }

    pub fn from_le_bytes(raw: &[u8; 64]) -> Self {
        Self {
            magic: raw[0..8].try_into().unwrap(),
            width: u32::from_le_bytes(raw[8..12].try_into().unwrap()),
            height: u32::from_le_bytes(raw[12..16].try_into().unwrap()),
            row_pitch_bytes: u32::from_le_bytes(raw[16..20].try_into().unwrap()),
            pixel_format: u16::from_le_bytes(raw[20..22].try_into().unwrap()),
            semantic: u16::from_le_bytes(raw[22..24].try_into().unwrap()),
            frame_index: u32::from_le_bytes(raw[24..28].try_into().unwrap()),
            scale_factor: f32::from_le_bytes(raw[28..32].try_into().unwrap()),
            depth_near: f32::from_le_bytes(raw[32..36].try_into().unwrap()),
            depth_far: f32::from_le_bytes(raw[36..40].try_into().unwrap()),
            flags: u32::from_le_bytes(raw[40..44].try_into().unwrap()),
            reserved_pad: u32::from_le_bytes(raw[44..48].try_into().unwrap()),
            payload_bytes: u64::from_le_bytes(raw[48..56].try_into().unwrap()),
            reserved_hash: u64::from_le_bytes(raw[56..64].try_into().unwrap()),
        }
    }

    pub const fn is_reversed_z(&self) -> bool {
        (self.flags & FLAG_REVERSED_Z) != 0
    }

    pub const fn is_premultiplied_alpha(&self) -> bool {
        (self.flags & FLAG_PREMULTIPLIED_ALPHA) != 0
    }

    pub const fn is_top_left(&self) -> bool {
        (self.flags & FLAG_TOP_LEFT_ORIGIN) != 0
    }

    pub const fn is_srgb(&self) -> bool {
        (self.flags & FLAG_SRGB) != 0
    }
}
