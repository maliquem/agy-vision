pub mod blake3_pure;
pub mod buffer;
pub mod header;
pub mod manifest;

pub use blake3_pure::{Blake3Hasher, blake3_hex};

pub use buffer::{
    MmapRqaBuffer, f16_bits_to_srgb_u8, f16_bits_to_u8, f32_linear_to_srgb_u8, linear_to_srgb,
    srgb_to_linear, u8_linear_to_srgb, write_rqabuf, write_rqabuf_r8, write_rqabuf_r16f,
    write_rqabuf_r32f, write_rqabuf_rgba8, write_rqabuf_rgba16f,
};
pub use header::{
    FLAG_PREMULTIPLIED_ALPHA, FLAG_REVERSED_Z, FLAG_SRGB, FLAG_TOP_LEFT_ORIGIN, RQA_BUF_MAGIC,
    RqaBufHeader, RqaPixelFormat, RqaSemantic,
};
pub use manifest::{
    AudioSpec, BufferRef, DumpManifest, ExpectedTextBox, FrameBuffers, FrameEntry, L10nSpec,
    Telemetry, hash_file_blake3, resolve_binary_blake3, resolve_relative,
};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum FormatError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("PNG decode error: {0}")]
    Png(String),
    #[error("invalid rqabuf header: {0}")]
    InvalidHeader(String),
    #[error("invalid manifest: {0}")]
    InvalidManifest(String),
    #[error("missing binary BLAKE3 hash (no binary on disk and no binary_blake3 declared)")]
    MissingBinaryHash,
}

pub type Result<T> = std::result::Result<T, FormatError>;
