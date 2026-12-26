pub mod audit;
pub mod cache;
pub mod diag;
pub mod rules;
pub mod texture_rules;
pub mod ui_rules;

pub use audit::{
    FindingCategory, FindingSeverity, VisualAuditConfig, VisualAuditProfile, VisualAuditReport,
    VisualFinding, audit_cached_frame, audit_visual_image, audit_visual_rgba,
    render_compact_contact_sheet,
};
pub use cache::{FrameAnalysisCache, TileStats, srgb_u8_to_linear, wcag_contrast_ratio};
pub use diag::{BBox, write_diagnostic_2x2};
pub use rules::{
    GoldenDiffReport, VideoAuditReport, VideoFinding, audit_manifest, compare_golden_buffers,
};
pub use texture_rules::evaluate_texture_rules;
pub use ui_rules::evaluate_ui_rules;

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
