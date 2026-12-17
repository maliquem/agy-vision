use crate::header::RqaSemantic;
use crate::{FormatError, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Telemetry {
    #[serde(default)]
    pub validation_errors: u64,
    #[serde(default)]
    pub nan_vertex_rejections: u64,
    #[serde(default)]
    pub audio_ring_underruns: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BufferRef {
    pub semantic: String,
    pub path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum FrameBuffers {
    Map(BTreeMap<String, String>),
    List(Vec<BufferRef>),
}

impl Default for FrameBuffers {
    fn default() -> Self {
        Self::Map(BTreeMap::new())
    }
}

impl FrameBuffers {
    pub fn iter_pairs(&self) -> Vec<(String, String)> {
        match self {
            Self::Map(m) => m.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
            Self::List(list) => list
                .iter()
                .map(|r| (r.semantic.clone(), r.path.clone()))
                .collect(),
        }
    }

    pub fn resolve_semantic(&self, target: RqaSemantic, base_dir: &Path) -> Option<PathBuf> {
        for (sem_name, rel_path) in self.iter_pairs() {
            if RqaSemantic::parse_name(&sem_name) == Some(target) {
                return Some(resolve_relative(base_dir, &rel_path));
            }
        }
        None
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FrameEntry {
    #[serde(default)]
    pub frame_index: u32,
    #[serde(default)]
    pub buffers: FrameBuffers,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioSpec {
    pub wav_path: String,
    #[serde(default)]
    pub reference_wav_path: Option<String>,
}

fn default_border_inset() -> u32 {
    2
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExpectedTextBox {
    #[serde(default)]
    pub box_id: Option<String>,
    #[serde(default)]
    pub scene_id: Option<String>,
    #[serde(default)]
    pub line_id: Option<String>,
    #[serde(default)]
    pub page_index: u32,
    #[serde(default)]
    pub expected_text: Option<String>,
    #[serde(default)]
    pub source_text: Option<String>,
    /// Optional `[x, y, width, height]` ROI in frame pixels.
    #[serde(default)]
    pub roi: Option<[u32; 4]>,
    #[serde(default = "default_border_inset")]
    pub border_inset_px: u32,
    /// Role: "dialogue", "menu", "choice", "save_slot", "subtitle", "graphic"
    #[serde(default)]
    pub role: Option<String>,
    /// Alpha mode hint: "ps1_tim", "ps2_tm2", "standard"
    #[serde(default)]
    pub platform_alpha_mode: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct L10nSpec {
    #[serde(default)]
    pub target_lang: Option<String>,
    #[serde(default)]
    pub source_lang: Option<String>,
    #[serde(default)]
    pub prepared_json_path: Option<String>,
    #[serde(default)]
    pub report_json_path: Option<String>,
    #[serde(default)]
    pub font_atlas_path: Option<String>,
    #[serde(default)]
    pub font_widths_path: Option<String>,
    #[serde(default)]
    pub source_glyph_sheets: Vec<String>,
    #[serde(default)]
    pub reference_untranslated_path: Option<String>,
    #[serde(default)]
    pub fmv_manifest_path: Option<String>,
    #[serde(default)]
    pub audio_time_ms: Option<u64>,
    #[serde(default)]
    pub allow_eastern_chars: Vec<char>,
    #[serde(default = "default_true")]
    pub enable_paddle_ocr: bool,
    #[serde(default)]
    pub ocr_models_dir: Option<String>,
    #[serde(default)]
    pub expected_boxes: Vec<ExpectedTextBox>,
}

impl Default for L10nSpec {
    fn default() -> Self {
        Self {
            target_lang: None,
            source_lang: None,
            prepared_json_path: None,
            report_json_path: None,
            font_atlas_path: None,
            font_widths_path: None,
            source_glyph_sheets: Vec::new(),
            reference_untranslated_path: None,
            fmv_manifest_path: None,
            audio_time_ms: None,
            allow_eastern_chars: Vec::new(),
            enable_paddle_ocr: true,
            ocr_models_dir: None,
            expected_boxes: Vec::new(),
        }
    }
}

impl L10nSpec {
    pub fn resolve_prepared_json(&self, base_dir: &Path) -> Option<PathBuf> {
        self.prepared_json_path
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(|p| resolve_relative(base_dir, p))
    }

    pub fn resolve_report_json(&self, base_dir: &Path) -> Option<PathBuf> {
        self.report_json_path
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(|p| resolve_relative(base_dir, p))
    }

    pub fn resolve_font_atlas(&self, base_dir: &Path) -> Option<PathBuf> {
        self.font_atlas_path
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(|p| resolve_relative(base_dir, p))
    }

    pub fn resolve_font_widths(&self, base_dir: &Path) -> Option<PathBuf> {
        self.font_widths_path
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(|p| resolve_relative(base_dir, p))
    }

    pub fn resolve_source_glyph_sheets(&self, base_dir: &Path) -> Vec<PathBuf> {
        self.source_glyph_sheets
            .iter()
            .filter(|s| !s.trim().is_empty())
            .map(|p| resolve_relative(base_dir, p))
            .collect()
    }

    pub fn resolve_reference_untranslated(&self, base_dir: &Path) -> Option<PathBuf> {
        self.reference_untranslated_path
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(|p| resolve_relative(base_dir, p))
    }

    pub fn resolve_fmv_manifest(&self, base_dir: &Path) -> Option<PathBuf> {
        self.fmv_manifest_path
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(|p| resolve_relative(base_dir, p))
    }

    pub fn resolve_ocr_models_dir(&self, base_dir: &Path) -> Option<PathBuf> {
        self.ocr_models_dir
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(|p| resolve_relative(base_dir, p))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DumpManifest {
    pub schema_version: u32,
    pub project_id: String,
    #[serde(default)]
    pub binary_path: Option<String>,
    #[serde(default)]
    pub binary_blake3: Option<String>,
    pub scene_id: String,
    #[serde(default)]
    pub scene_static: bool,
    #[serde(default)]
    pub backend: String,
    #[serde(default)]
    pub frame_graph_order: Vec<String>,
    #[serde(default)]
    pub telemetry: Telemetry,
    #[serde(default)]
    pub frames: Vec<FrameEntry>,
    #[serde(default)]
    pub audio: Option<AudioSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l10n: Option<L10nSpec>,
}

impl DumpManifest {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let clean = text.strip_prefix('\u{feff}').unwrap_or(&text);
        let manifest: Self = serde_json::from_str(clean)?;
        manifest.validate()?;
        Ok(manifest)
    }

    pub fn validate(&self) -> Result<()> {
        if self.schema_version != 1 {
            return Err(FormatError::InvalidManifest(format!(
                "unsupported schema_version: {} (expected 1)",
                self.schema_version
            )));
        }
        if self.project_id.trim().is_empty() {
            return Err(FormatError::InvalidManifest(
                "project_id must not be empty".into(),
            ));
        }
        if self.scene_id.trim().is_empty() {
            return Err(FormatError::InvalidManifest(
                "scene_id must not be empty".into(),
            ));
        }
        if let Some(ref h) = self.binary_blake3 {
            let trimmed = h.trim();
            if !trimmed.is_empty() && !is_valid_blake3_hex(trimmed) {
                return Err(FormatError::InvalidManifest(format!(
                    "binary_blake3 must be 64 hex chars, got '{h}'"
                )));
            }
        }
        Ok(())
    }

    pub fn resolve_binary_path(&self, base_dir: &Path) -> Option<PathBuf> {
        self.binary_path
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(|p| resolve_relative(base_dir, p))
    }

    pub fn resolve_audio_wav(&self, base_dir: &Path) -> Option<PathBuf> {
        self.audio
            .as_ref()
            .filter(|a| !a.wav_path.trim().is_empty())
            .map(|a| resolve_relative(base_dir, &a.wav_path))
    }

    pub fn resolve_reference_wav(&self, base_dir: &Path) -> Option<PathBuf> {
        self.audio
            .as_ref()
            .and_then(|a| a.reference_wav_path.as_deref())
            .filter(|p| !p.trim().is_empty())
            .map(|p| resolve_relative(base_dir, p))
    }
}

pub fn resolve_relative(base_dir: &Path, path_str: &str) -> PathBuf {
    let p = Path::new(path_str);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base_dir.join(p)
    }
}

pub fn is_valid_blake3_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Computes streaming BLAKE3 hex digest for a file on disk.
pub fn hash_file_blake3(path: impl AsRef<Path>) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = crate::blake3_pure::Blake3Hasher::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize_hex())
}

/// Prioritizes the real BLAKE3 hash computed from `binary_path` on disk whenever the file exists
/// to prevent hash spoofing; falls back to `declared_hash` only when the binary file is absent.
pub fn resolve_binary_blake3(
    binary_path: Option<&Path>,
    declared_hash: Option<&str>,
) -> Result<String> {
    if let Some(path) = binary_path
        && path.is_file()
    {
        return hash_file_blake3(path);
    }
    if let Some(h) = declared_hash.map(str::trim).filter(|s| !s.is_empty()) {
        if !is_valid_blake3_hex(h) {
            return Err(FormatError::InvalidManifest(format!(
                "invalid binary_blake3 hex: '{h}'"
            )));
        }
        return Ok(h.to_ascii_lowercase());
    }
    Err(FormatError::MissingBinaryHash)
}
