pub mod gametrans_bridge;
pub mod paddle_dynamic;
pub mod rules;

pub use gametrans_bridge::{
    FmvCueCompat, FontMetricsCompat, L10nSampleCheckpoint, L10nSamplingPlan, PreparedEntryCompat,
    ReportEntryCompat, build_l10n_sampling_plan, load_fmv_cues, load_font_metrics,
    load_prepared_entries, load_report_entries, plan_l10n_suite,
};
pub use paddle_dynamic::{
    OcrTextResult, PaddleDynamicEngine, PaddleDynamicStatus, REQUIRED_ORT_API_VERSION,
    TextCandidateBox, ctc_greedy_decode, default_ocr_models_dir, extract_boxes_from_dbnet_map,
    find_untranslated_eastern_chars, inspect_ort_dll, prefilter_text_regions,
    prepare_rec_tensor_nchw, probe_paddle_dynamic, select_dual_ocr_candidate, validate_ort_dll,
};
pub use rules::{
    L10nAuditReport, L10nFinding, QuickL10nInput, audit_image_l10n, audit_manifest_l10n,
};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum L10nError {
    #[error("format error: {0}")]
    Format(#[from] av_format::FormatError),
    #[error("video error: {0}")]
    Video(#[from] av_video::VideoError),
    #[error("audio error: {0}")]
    Audio(#[from] av_audio::AudioError),
    #[error("image error: {0}")]
    Image(#[from] image::ImageError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("ONNX Runtime error: {0}")]
    Ort(String),
    #[error("invalid l10n specification: {0}")]
    InvalidSpec(String),
    #[error("missing l10n input: {0}")]
    MissingInput(String),
}

pub type Result<T> = std::result::Result<T, L10nError>;
