pub mod audit;
pub mod html_capture;
pub mod ledger;
pub mod mcp;
pub mod ocr_setup;
pub mod verify;

use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AuditProfile {
    Full,
    Visual,
    Audio,
    L10n,
}

impl AuditProfile {
    pub const fn run_video(self) -> bool {
        matches!(self, Self::Full | Self::Visual)
    }

    pub const fn run_audio(self) -> bool {
        matches!(self, Self::Full | Self::Audio)
    }

    pub const fn run_l10n(self) -> bool {
        matches!(self, Self::Full | Self::L10n)
    }
}

#[derive(Debug, Error)]
pub enum CliError {
    #[error("format error: {0}")]
    Format(#[from] av_format::FormatError),
    #[error("video audit error: {0}")]
    Video(#[from] av_video::VideoError),
    #[error("audio audit error: {0}")]
    Audio(#[from] av_audio::AudioError),
    #[error("l10n audit error: {0}")]
    L10n(#[from] av_l10n::L10nError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("ledger database error: {0}")]
    Redb(String),
    #[error("postcard codec error: {0}")]
    Postcard(#[from] postcard::Error),
    #[error("gallery blocked: {0}")]
    GalleryBlocked(String),
    #[error("waiver forbidden: {0}")]
    WaiverForbidden(String),
    #[error("not found: {0}")]
    NotFound(String),
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("command execution failed: {0}")]
    CommandFailed(String),
}

impl From<redb::Error> for CliError {
    fn from(e: redb::Error) -> Self {
        Self::Redb(e.to_string())
    }
}

impl From<redb::DatabaseError> for CliError {
    fn from(e: redb::DatabaseError) -> Self {
        Self::Redb(e.to_string())
    }
}

impl From<redb::TransactionError> for CliError {
    fn from(e: redb::TransactionError) -> Self {
        Self::Redb(e.to_string())
    }
}

impl From<redb::TableError> for CliError {
    fn from(e: redb::TableError) -> Self {
        Self::Redb(e.to_string())
    }
}

impl From<redb::StorageError> for CliError {
    fn from(e: redb::StorageError) -> Self {
        Self::Redb(e.to_string())
    }
}

impl From<redb::CommitError> for CliError {
    fn from(e: redb::CommitError) -> Self {
        Self::Redb(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, CliError>;
