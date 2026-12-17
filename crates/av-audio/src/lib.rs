pub mod rules;

pub use rules::{
    AudioAuditReport, AudioBuffer, AudioFinding, audit_audio, audit_manifest_audio, read_wav_f32,
    write_wav_f32_stereo,
};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum AudioError {
    #[error("WAV error: {0}")]
    Hound(#[from] hound::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid audio: {0}")]
    InvalidAudio(String),
}

pub type Result<T> = std::result::Result<T, AudioError>;
