pub mod diag;
pub mod rules;

pub use diag::{BBox, write_diagnostic_2x2};
pub use rules::{
    GoldenDiffReport, VideoAuditReport, VideoFinding, audit_manifest, compare_golden_buffers,
};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum VideoError {
    #[error("format error: {0}")]
    Format(#[from] av_format::FormatError),
    #[error("image error: {0}")]
    Image(#[from] image::ImageError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("buffer dimension mismatch: {0}")]
    DimensionMismatch(String),
}

pub type Result<T> = std::result::Result<T, VideoError>;
