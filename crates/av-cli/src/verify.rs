use crate::audit::{
    CaptureHtmlParams, CheckL10nParams, DumpAuditReport, check_dump, check_dump_loaded, check_l10n,
    compute_pixel_buffer_blake3, compute_scene_pixel_fingerprint, ocr_readiness_blake3,
    recommend_model_for_failed_rules,
};
use crate::html_capture::capture_html;
use crate::ledger::{
    CachedAuditSummary, CachedTargetDefect, LoopProgressDelta, LoopVerdict, QaLedger,
    SCENE_PIXEL_PASS_SCHEMA_VERSION, ScenePixelPassRecord, defect_fingerprint,
};
use crate::{AuditProfile, CliError, Result};
use av_format::{Blake3Hasher, MmapRqaBuffer, blake3_hex, hash_file_blake3, resolve_binary_blake3};
use av_video::{
    BBox, FindingCategory, FindingSeverity, VisualAuditConfig, VisualAuditProfile, VisualFinding,
    audit_visual_image, render_compact_contact_sheet,
};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

thread_local! {
    static IN_VERIFY_VISUAL: Cell<bool> = const { Cell::new(false) };
}

struct VerifyVisualSidecarGuard {
    prev: bool,
}

impl VerifyVisualSidecarGuard {
    fn enter() -> Self {
        let prev = IN_VERIFY_VISUAL.with(|f| {
            let p = f.get();
            f.set(true);
            p
        });
        Self { prev }
    }
}

impl Drop for VerifyVisualSidecarGuard {
    fn drop(&mut self) {
        IN_VERIFY_VISUAL.with(|f| f.set(self.prev));
    }
}

const CACHE_SCHEMA_VERSION: u32 = 4;
const MAX_COMPACT_DEFECTS: usize = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VerifyProfile {
    #[default]
    Auto,
    Ui,
    Game,
    Texture,
    L10n,
    Full,
}

impl VerifyProfile {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Ui => "ui",
            Self::Game => "game",
            Self::Texture => "texture",
            Self::L10n => "l10n",
            Self::Full => "full",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MaxTokensMode {
    #[default]
    Compact,
    Verbose,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyVisualParams {
    pub targets: Vec<PathBuf>,
    #[serde(default)]
    pub before_targets: Vec<PathBuf>,
    #[serde(default)]
    pub profile: VerifyProfile,
    #[serde(default)]
    pub loop_id: Option<String>,
    #[serde(default)]
    pub project_id: Option<String>,
    #[serde(default = "default_max_iterations")]
    pub max_iterations: u32,
    #[serde(default)]
    pub out_dir: Option<PathBuf>,
    #[serde(default)]
    pub max_tokens_mode: MaxTokensMode,
    #[serde(default)]
    pub ledger_path: Option<PathBuf>,
    #[serde(default = "default_html_color_scheme")]
    pub color_scheme: String,
    #[serde(default = "default_html_width")]
    pub width: u32,
    #[serde(default = "default_html_height")]
    pub height: u32,
    #[serde(default)]
    pub query: Option<String>,
    #[serde(default)]
    pub browser_bin: Option<PathBuf>,
    #[serde(default)]
    pub target_lang: Option<String>,
    #[serde(default)]
    pub expected_text: Option<String>,
    #[serde(default)]
    pub no_cache: bool,
    #[serde(default)]
    pub force: bool,
}

fn default_max_iterations() -> u32 {
    4
}

fn default_html_color_scheme() -> String {
    "both".to_string()
}

fn default_html_width() -> u32 {
    1440
}

fn default_html_height() -> u32 {
    900
}

impl Default for VerifyVisualParams {
    fn default() -> Self {
        Self {
            targets: Vec::new(),
            before_targets: Vec::new(),
            profile: VerifyProfile::Auto,
            loop_id: None,
            project_id: None,
            max_iterations: default_max_iterations(),
            out_dir: None,
            max_tokens_mode: MaxTokensMode::Compact,
            ledger_path: None,
            color_scheme: default_html_color_scheme(),
            width: default_html_width(),
            height: default_html_height(),
            query: None,
            browser_bin: None,
            target_lang: None,
            expected_text: None,
            no_cache: false,
            force: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactDefect {
    pub rule: String,
    pub sev: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bbox: Option<[u32; 4]>,
    pub target: String,
    pub hint: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub regression: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BeforeAfterDiffSummary {
    pub pairs_compared: usize,
    pub max_changed_pct: f64,
    pub regressions: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyVisualReport {
    pub verdict: String,
    pub passed: bool,
    pub profile: VerifyProfile,
    pub checked: usize,
    pub cache_hits: usize,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cached_pixel_match: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_buffer_blake3: Option<String>,
    pub elapsed_ms: f64,
    pub rules_run: usize,
    pub defect_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iteration: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta: Option<LoopProgressDelta>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub defects: Vec<CompactDefect>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diff: Option<BeforeAfterDiffSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diag_summary: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visual_inspector_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fix_model: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub all_defects: Vec<CompactDefect>,
}

impl VerifyVisualReport {
    /// Emits an ultra-lean JSON payload (targeting <= 180 tokens on PASS, <= 550 tokens on FAIL).
    pub fn to_compact_json(&self) -> Value {
        if self.passed {
            let mut obj = serde_json::Map::new();
            obj.insert("verdict".into(), json!(self.verdict));
            obj.insert("passed".into(), json!(true));
            obj.insert("profile".into(), json!(self.profile));
            obj.insert("checked".into(), json!(self.checked));
            obj.insert("cache_hits".into(), json!(self.cache_hits));
            if self.cached_pixel_match {
                obj.insert("cached_pixel_match".into(), json!(true));
            }
            obj.insert("elapsed_ms".into(), json!(round2(self.elapsed_ms)));
            obj.insert("rules_run".into(), json!(self.rules_run));
            if let Some(iter) = self.iteration {
                obj.insert("iteration".into(), json!(iter));
            }
            if let Some(max_i) = self.max_iterations {
                obj.insert("max_iterations".into(), json!(max_i));
            }
            if let Some(ref diff) = self.diff {
                obj.insert(
                    "diff".into(),
                    json!({
                        "pairs": diff.pairs_compared,
                        "changed_pct": round2(diff.max_changed_pct),
                        "regressions": diff.regressions
                    }),
                );
            }
            return Value::Object(obj);
        }

        let mut obj = serde_json::Map::new();
        obj.insert("verdict".into(), json!(self.verdict));
        obj.insert("passed".into(), json!(false));
        obj.insert("profile".into(), json!(self.profile));
        obj.insert("checked".into(), json!(self.checked));
        obj.insert("cache_hits".into(), json!(self.cache_hits));
        obj.insert("elapsed_ms".into(), json!(round2(self.elapsed_ms)));
        obj.insert("defect_count".into(), json!(self.defect_count));
        if let Some(iter) = self.iteration {
            obj.insert("iteration".into(), json!(iter));
        }
        if let Some(max_i) = self.max_iterations {
            obj.insert("max_iterations".into(), json!(max_i));
        }
        if let Some(ref d) = self.delta {
            obj.insert(
                "delta".into(),
                json!({
                    "resolved": d.resolved_count,
                    "new": d.new_count,
                    "persisting": d.persisting_count
                }),
            );
        }
        if let Some(ref diff) = self.diff {
            obj.insert(
                "diff".into(),
                json!({
                    "pairs": diff.pairs_compared,
                    "changed_pct": round2(diff.max_changed_pct),
                    "regressions": diff.regressions
                }),
            );
        }
        obj.insert("defects".into(), json!(self.defects));
        if let Some(ref diag) = self.diag_summary {
            obj.insert("diag_summary".into(), json!(diag));
        }
        if let Some(ref inspector) = self.visual_inspector_model {
            obj.insert("visual_inspector_model".into(), json!(inspector));
        }
        if let Some(ref fixer) = self.fix_model {
            obj.insert("fix_model".into(), json!(fixer));
        }
        Value::Object(obj)
    }
}

#[inline]
fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn short_target_name(path: &Path) -> String {
    path.file_name()
        .and_then(|s| s.to_str())
        .map(ToString::to_string)
        .unwrap_or_else(|| path.to_string_lossy().into_owned())
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max_chars.saturating_sub(3)).collect();
    out.push_str("...");
    out
}

fn is_supported_target_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    if lower.starts_with("diag_") && lower.ends_with(".png") {
        return false;
    }
    lower == "manifest.json"
        || lower.ends_with(".png")
        || lower.ends_with(".rqabuf")
        || lower.ends_with(".html")
        || lower.ends_with(".htm")
}

fn expand_targets(raw_targets: &[PathBuf]) -> Result<Vec<PathBuf>> {
    if raw_targets.is_empty() {
        return Err(CliError::InvalidArgument(
            "verify-visual requires at least one target path".into(),
        ));
    }
    let mut out = Vec::new();
    for t in raw_targets {
        if t.is_dir() {
            let manifest = t.join("manifest.json");
            if manifest.is_file() {
                out.push(manifest);
                continue;
            }
            let mut entries = Vec::new();
            for entry in std::fs::read_dir(t)? {
                let entry = entry?;
                let p = entry.path();
                if p.is_file() && is_supported_target_file(&p) {
                    entries.push(p);
                }
            }
            entries.sort();
            if entries.is_empty() {
                return Err(CliError::NotFound(format!(
                    "no visual targets (.png, .rqabuf, .html, manifest.json) found in directory '{}'",
                    t.display()
                )));
            }
            out.extend(entries);
        } else if t.is_file() {
            out.push(t.clone());
        } else {
            return Err(CliError::NotFound(format!(
                "visual target does not exist: '{}'",
                t.display()
            )));
        }
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TargetKind {
    Html,
    Manifest,
    RqaBuf,
    Png,
}

fn classify_target(path: &Path) -> Result<TargetKind> {
    let lower = path
        .file_name()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if lower.ends_with(".html") || lower.ends_with(".htm") {
        Ok(TargetKind::Html)
    } else if lower == "manifest.json" || lower.ends_with(".json") {
        Ok(TargetKind::Manifest)
    } else if lower.ends_with(".rqabuf") {
        Ok(TargetKind::RqaBuf)
    } else if lower.ends_with(".png") {
        Ok(TargetKind::Png)
    } else {
        Err(CliError::InvalidArgument(format!(
            "unsupported visual target format '{}' (expected .png, .rqabuf, .html, or manifest.json)",
            path.display()
        )))
    }
}

fn effective_profile_for(requested: VerifyProfile, kind: TargetKind, path: &Path) -> VerifyProfile {
    if requested != VerifyProfile::Auto {
        return requested;
    }
    match kind {
        TargetKind::Html => VerifyProfile::Ui,
        TargetKind::Manifest => VerifyProfile::Full,
        TargetKind::RqaBuf => {
            let name = short_target_name(path).to_ascii_lowercase();
            if name.contains("tex") || name.contains("atlas") || name.contains("font") {
                VerifyProfile::Texture
            } else {
                VerifyProfile::Game
            }
        }
        TargetKind::Png => {
            let name = short_target_name(path).to_ascii_lowercase();
            if name.contains("tex") || name.contains("atlas") {
                VerifyProfile::Texture
            } else {
                VerifyProfile::Auto
            }
        }
    }
}

/// Computes a deterministic BLAKE3 hash of an HTML file plus its referenced local assets
/// (`src="..."` / `href="..."`) so edits to CSS/JS/images invalidate the cache.
fn compute_html_bundle_blake3(html_path: &Path) -> Result<String> {
    let html_bytes = std::fs::read(html_path)?;
    let mut hasher = Blake3Hasher::new();
    hasher.update(b"html:");
    hasher.update(&html_bytes);

    let html_text = String::from_utf8_lossy(&html_bytes);
    let base_dir = html_path.parent().unwrap_or_else(|| Path::new("."));
    let mut refs = BTreeSet::new();

    for attr in ["src=\"", "src='", "href=\"", "href='"] {
        let quote = attr.chars().last().unwrap_or('"');
        let mut rest = html_text.as_ref();
        while let Some(idx) = rest.find(attr) {
            let after = &rest[idx + attr.len()..];
            if let Some(end) = after.find(quote) {
                let raw_ref = after[..end].trim();
                let clean = raw_ref.split(['?', '#']).next().unwrap_or("").trim();
                if !clean.is_empty()
                    && !clean.starts_with("http://")
                    && !clean.starts_with("https://")
                    && !clean.starts_with("data:")
                    && !clean.starts_with("file:")
                    && !clean.starts_with('#')
                {
                    refs.insert(clean.to_string());
                    if refs.len() >= 64 {
                        break;
                    }
                }
                rest = &after[end + 1..];
            } else {
                break;
            }
        }
        if refs.len() >= 64 {
            break;
        }
    }

    for rel in refs {
        let cand = base_dir.join(&rel);
        if cand.is_file() {
            hasher.update(b"\nasset:");
            hasher.update(rel.as_bytes());
            hasher.update(b":");
            if let Ok(bytes) = std::fs::read(&cand) {
                hasher.update(&bytes);
            }
        }
    }

    Ok(hasher.finalize_hex())
}

fn manifest_audit_profile(eff_profile: VerifyProfile) -> AuditProfile {
    match eff_profile {
        VerifyProfile::Ui | VerifyProfile::Game | VerifyProfile::Texture => AuditProfile::Visual,
        VerifyProfile::L10n => AuditProfile::L10n,
        VerifyProfile::Full | VerifyProfile::Auto => AuditProfile::Full,
    }
}

fn manifest_audit_profile_key(p: AuditProfile) -> &'static str {
    match p {
        AuditProfile::Full => "full",
        AuditProfile::Visual => "visual",
        AuditProfile::Audio => "audio",
        AuditProfile::L10n => "l10n",
    }
}

fn build_verify_profile_key(
    kind: TargetKind,
    eff_prof: VerifyProfile,
    params: &VerifyVisualParams,
) -> String {
    let lang = params
        .target_lang
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "-".to_string());
    let exp_hash = params
        .expected_text
        .as_deref()
        .map(|s| blake3_hex(s.as_bytes()).chars().take(16).collect::<String>())
        .unwrap_or_else(|| "-".to_string());
    let l10n_active = eff_prof == VerifyProfile::L10n
        || params.expected_text.is_some()
        || (kind == TargetKind::Html && params.target_lang.is_some());
    let ocr_tag = if l10n_active {
        ocr_readiness_blake3(None)
            .chars()
            .take(12)
            .collect::<String>()
    } else {
        "-".to_string()
    };
    match kind {
        TargetKind::Html => {
            let query_hash = params
                .query
                .as_deref()
                .map(|s| blake3_hex(s.as_bytes()).chars().take(12).collect::<String>())
                .unwrap_or_else(|| "-".to_string());
            format!(
                "v{CACHE_SCHEMA_VERSION}:{}:html:{}:{}x{}:q={query_hash}:lang={lang}:exp={exp_hash}:ocr={ocr_tag}",
                eff_prof.as_str(),
                params.color_scheme,
                params.width,
                params.height,
            )
        }
        _ => format!(
            "v{CACHE_SCHEMA_VERSION}:{}:lang={lang}:exp={exp_hash}:ocr={ocr_tag}",
            eff_prof.as_str(),
        ),
    }
}

fn dump_report_to_target_outcome(rep: DumpAuditReport) -> TargetAuditOutcome {
    let mut defects = Vec::new();
    let mut rules_run = 0usize;

    if let Some(ref v) = rep.video {
        rules_run += v.findings.len();
        for f in &v.findings {
            if !f.passed {
                defects.push(CachedTargetDefect {
                    rule_id: f.rule_id.clone(),
                    category: "video".into(),
                    severity: "error".into(),
                    bbox: f.worst_bbox_px.map(|b| [b.x, b.y, b.width, b.height]),
                    metric: f.metric_value,
                    threshold: f.threshold,
                    fix_hint: truncate_chars(&f.message, 72),
                });
            }
        }
    }
    if let Some(ref a) = rep.audio {
        rules_run += a.findings.len();
        for f in &a.findings {
            if !f.passed {
                defects.push(CachedTargetDefect {
                    rule_id: f.rule_id.clone(),
                    category: "audio".into(),
                    severity: "error".into(),
                    bbox: None,
                    metric: f.metric_value,
                    threshold: f.threshold,
                    fix_hint: truncate_chars(&f.message, 72),
                });
            }
        }
    }
    if let Some(ref l) = rep.l10n {
        rules_run += l.findings.len();
        for f in &l.findings {
            if !f.passed {
                defects.push(CachedTargetDefect {
                    rule_id: f.rule_id.clone(),
                    category: "l10n".into(),
                    severity: "error".into(),
                    bbox: None,
                    metric: f.metric_value,
                    threshold: f.threshold,
                    fix_hint: truncate_chars(&f.message, 72),
                });
            }
        }
    }
    let sample_image = rep.diagnostics.first().cloned();
    TargetAuditOutcome {
        width: 0,
        height: 0,
        rules_run,
        defects,
        sample_image,
    }
}

fn compute_non_manifest_content_blake3(
    path: &Path,
    kind: TargetKind,
) -> Result<(String, Option<String>)> {
    match kind {
        TargetKind::Png | TargetKind::RqaBuf => {
            let px_hash = compute_pixel_buffer_blake3(path)
                .or_else(|_| hash_file_blake3(path).map_err(CliError::from))?;
            Ok((px_hash.clone(), Some(px_hash)))
        }
        TargetKind::Html => {
            let h = compute_html_bundle_blake3(path)?;
            Ok((h, None))
        }
        TargetKind::Manifest => {
            let manifest_bytes = std::fs::read(path)?;
            let mut hasher = Blake3Hasher::new();
            hasher.update(b"manifest:");
            hasher.update(&manifest_bytes);
            if let Ok(m) = av_format::DumpManifest::from_file(path) {
                let base = path.parent().unwrap_or_else(|| Path::new("."));
                for frame in &m.frames {
                    for (_, rel) in frame.buffers.iter_pairs() {
                        let p = av_format::resolve_relative(base, &rel);
                        if p.is_file()
                            && let Ok(h) = hash_file_blake3(&p)
                        {
                            hasher.update(h.as_bytes());
                        }
                    }
                }
            }
            Ok((hasher.finalize_hex(), None))
        }
    }
}

struct TargetAuditOutcome {
    width: u32,
    height: u32,
    rules_run: usize,
    defects: Vec<CachedTargetDefect>,
    sample_image: Option<PathBuf>,
}

fn to_av_video_profile(p: VerifyProfile) -> VisualAuditProfile {
    match p {
        VerifyProfile::Full => VisualAuditProfile::Full,
        VerifyProfile::Ui | VerifyProfile::L10n => VisualAuditProfile::Ui,
        VerifyProfile::Game => VisualAuditProfile::Game,
        VerifyProfile::Texture => VisualAuditProfile::Texture,
        VerifyProfile::Auto => VisualAuditProfile::Auto,
    }
}

fn category_str(c: FindingCategory) -> &'static str {
    match c {
        FindingCategory::Video => "video",
        FindingCategory::Texture => "texture",
        FindingCategory::Ui => "ui",
        FindingCategory::Typography => "typography",
        FindingCategory::Layout => "layout",
    }
}

fn severity_str(s: FindingSeverity) -> &'static str {
    match s {
        FindingSeverity::Info => "info",
        FindingSeverity::Warning => "warning",
        FindingSeverity::Error => "error",
    }
}

fn audit_raster_with_engine(
    path: &Path,
    profile: VerifyProfile,
    params: &VerifyVisualParams,
) -> Result<TargetAuditOutcome> {
    let buf = MmapRqaBuffer::open(path)?;
    let (w, h) = (buf.width(), buf.height());
    let cfg = VisualAuditConfig {
        profile: to_av_video_profile(profile),
        max_findings: 16,
        diag_sheet_path: None,
        include_passed: false,
        render_contact_sheet: false,
    };
    let report = audit_visual_image(&buf, &cfg)?;
    let mut rules_run = report.rules_run;
    let mut defects: Vec<CachedTargetDefect> = report
        .findings
        .into_iter()
        .filter(|f| !f.passed)
        .map(|f| CachedTargetDefect {
            rule_id: f.rule_id,
            category: category_str(f.category).to_string(),
            severity: severity_str(f.severity).to_string(),
            bbox: f.worst_bbox_px.map(|b| [b.x, b.y, b.width, b.height]),
            metric: f.metric_value,
            threshold: f.threshold,
            fix_hint: truncate_chars(
                if f.fix_hint.is_empty() {
                    &f.message
                } else {
                    &f.fix_hint
                },
                72,
            ),
        })
        .collect();

    if profile == VerifyProfile::L10n || params.expected_text.is_some() {
        rules_run += 7;
        let rep = check_l10n(&CheckL10nParams {
            image_path: Some(path.to_path_buf()),
            target_lang: params.target_lang.clone(),
            expected_text: params.expected_text.clone(),
            enable_paddle_ocr: true,
            ..Default::default()
        })?;
        for f in rep.findings {
            if !f.passed {
                defects.push(CachedTargetDefect {
                    rule_id: f.rule_id,
                    category: "l10n".into(),
                    severity: "error".into(),
                    bbox: None,
                    metric: f.metric_value,
                    threshold: f.threshold,
                    fix_hint: truncate_chars(&f.message, 72),
                });
            }
        }
    }

    Ok(TargetAuditOutcome {
        width: w,
        height: h,
        rules_run,
        defects,
        sample_image: Some(path.to_path_buf()),
    })
}

fn audit_single_target_uncached(
    path: &Path,
    kind: TargetKind,
    eff_profile: VerifyProfile,
    params: &VerifyVisualParams,
    scratch_dir: &Path,
) -> Result<TargetAuditOutcome> {
    match kind {
        TargetKind::Html => {
            let cap_dir = scratch_dir.join("html_cap");
            let cap = capture_html(&CaptureHtmlParams {
                html_path: path.to_path_buf(),
                out_dir: Some(cap_dir),
                width: params.width,
                height: params.height,
                color_scheme: params.color_scheme.clone(),
                query: params.query.clone(),
                browser_bin: params.browser_bin.clone(),
                check_l10n: eff_profile == VerifyProfile::L10n
                    || params.expected_text.is_some()
                    || params.target_lang.is_some(),
                target_lang: params.target_lang.clone(),
                expected_text: params.expected_text.clone(),
                check_dom: true,
                ..Default::default()
            })?;

            let mut defects = Vec::new();
            let mut rules_run = 6usize; // 5 DOM rules + blank-frame check
            let mut sample_image = None;
            let mut width = params.width;
            let mut height = params.height;

            for v in &cap.captures {
                if sample_image.is_none() || !v.passed {
                    sample_image = Some(v.png_path.clone());
                }
                width = v.metrics.width;
                height = v.metrics.height;

                if !v.blank_frame_passed {
                    defects.push(CachedTargetDefect {
                        rule_id: "VIS_SOLID_OR_BLANK_FRAME".into(),
                        category: "video".into(),
                        severity: "error".into(),
                        bbox: Some([0, 0, v.metrics.width, v.metrics.height]),
                        metric: v.metrics.std_luma,
                        threshold: 0.008,
                        fix_hint: format!("HTML '{}' rendered blank in {} theme.", short_target_name(path), v.color_scheme),
                    });
                } else if v.png_path.is_file() {
                    // Also run unified av-video UI/typography/contrast pixel audit on rendered PNG
                    if let Ok(buf) = MmapRqaBuffer::open(&v.png_path)
                        && let Ok(vrep) = audit_visual_image(
                            &buf,
                            &VisualAuditConfig {
                                profile: VisualAuditProfile::Ui,
                                max_findings: 8,
                                diag_sheet_path: None,
                                include_passed: false,
                                render_contact_sheet: false,
                            },
                        )
                    {
                        rules_run += vrep.rules_run;
                        for f in vrep.findings {
                            if !f.passed && f.rule_id != "VIS_SOLID_OR_BLANK_FRAME" {
                                defects.push(CachedTargetDefect {
                                    rule_id: f.rule_id,
                                    category: category_str(f.category).to_string(),
                                    severity: severity_str(f.severity).to_string(),
                                    bbox: f.worst_bbox_px.map(|b| [b.x, b.y, b.width, b.height]),
                                    metric: f.metric_value,
                                    threshold: f.threshold,
                                    fix_hint: truncate_chars(
                                        if f.fix_hint.is_empty() {
                                            &f.message
                                        } else {
                                            &f.fix_hint
                                        },
                                        72,
                                    ),
                                });
                            }
                        }
                    }
                }
                for df in &v.dom_findings {
                    defects.push(CachedTargetDefect {
                        rule_id: df.rule_id.clone(),
                        category: "ui".into(),
                        severity: if df.rule_id == "UI_DOM_ALIGNMENT_DRIFT" {
                            "warning".into()
                        } else {
                            "error".into()
                        },
                        bbox: df.bbox,
                        metric: df.metric,
                        threshold: df.threshold,
                        fix_hint: truncate_chars(&df.fix_hint, 72),
                    });
                }
                if let Some(ref l10n) = v.l10n {
                    rules_run += l10n.findings.len();
                    for f in &l10n.findings {
                        if !f.passed {
                            defects.push(CachedTargetDefect {
                                rule_id: f.rule_id.clone(),
                                category: "l10n".into(),
                                severity: "error".into(),
                                bbox: None,
                                metric: f.metric_value,
                                threshold: f.threshold,
                                fix_hint: truncate_chars(&f.message, 72),
                            });
                        }
                    }
                }
            }

            Ok(TargetAuditOutcome {
                width,
                height,
                rules_run,
                defects,
                sample_image,
            })
        }
        TargetKind::Manifest => {
            let audit_prof = manifest_audit_profile(eff_profile);
            let rep = check_dump(path, Some(scratch_dir), audit_prof)?;
            Ok(dump_report_to_target_outcome(rep))
        }
        TargetKind::Png | TargetKind::RqaBuf => audit_raster_with_engine(path, eff_profile, params),
    }
}

fn compare_before_after_pair(before: &Path, after: &Path) -> Result<(f64, Option<[u32; 4]>)> {
    let b_buf = MmapRqaBuffer::open(before)?;
    let a_buf = MmapRqaBuffer::open(after)?;
    let (bw, bh) = (b_buf.width(), b_buf.height());
    let (aw, ah) = (a_buf.width(), a_buf.height());
    if bw != aw || bh != ah || bw == 0 || bh == 0 {
        return Ok((100.0, Some([0, 0, aw.max(1), ah.max(1)])));
    }
    let b_raw = b_buf.to_rgba8_srgb_vec();
    let a_raw = a_buf.to_rgba8_srgb_vec();
    let mut changed = 0usize;
    let total = (aw as usize) * (ah as usize);
    let mut min_x = aw;
    let mut min_y = ah;
    let mut max_x = 0u32;
    let mut max_y = 0u32;

    for y in 0..ah {
        for x in 0..aw {
            let idx = ((y * aw + x) as usize) * 4;
            let dr = (b_raw[idx] as i32 - a_raw[idx] as i32).abs();
            let dg = (b_raw[idx + 1] as i32 - a_raw[idx + 1] as i32).abs();
            let db = (b_raw[idx + 2] as i32 - a_raw[idx + 2] as i32).abs();
            if dr.max(dg).max(db) > 4 {
                changed += 1;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
    }
    let pct = (changed as f64 / total as f64) * 100.0;
    let bbox = if changed > 0 {
        Some([min_x, min_y, max_x - min_x + 1, max_y - min_y + 1])
    } else {
        None
    };
    Ok((pct, bbox))
}

fn render_diag_summary_sheet(
    sample_path: &Path,
    defects: &[CompactDefect],
    out_path: &Path,
) -> Result<()> {
    let buf = MmapRqaBuffer::open(sample_path)?;
    let (w, h) = (buf.width(), buf.height());
    if w == 0 || h == 0 {
        return Ok(());
    }
    let mut vis_findings: Vec<VisualFinding> = defects
        .iter()
        .take(4)
        .map(|d| {
            let bbox = match d.bbox {
                Some([x, y, bw, bh]) if bw > 0 && bh > 0 => Some(BBox {
                    x: x.min(w.saturating_sub(1)),
                    y: y.min(h.saturating_sub(1)),
                    width: bw.min(w.saturating_sub(x.min(w.saturating_sub(1)))).max(1),
                    height: bh.min(h.saturating_sub(y.min(h.saturating_sub(1)))).max(1),
                }),
                _ => Some(BBox {
                    x: 0,
                    y: 0,
                    width: w,
                    height: h,
                }),
            };
            VisualFinding {
                rule_id: d.rule.clone(),
                category: if d.rule.starts_with("TEX_") {
                    FindingCategory::Texture
                } else if d.rule.starts_with("UI_") {
                    FindingCategory::Ui
                } else {
                    FindingCategory::Video
                },
                passed: false,
                severity: if d.sev == "warning" {
                    FindingSeverity::Warning
                } else {
                    FindingSeverity::Error
                },
                message: d.hint.clone(),
                metric_value: 1.0,
                threshold: 0.0,
                offending_pixels: 0,
                worst_bbox_px: bbox,
                fix_hint: d.hint.clone(),
            }
        })
        .collect();
    if vis_findings.is_empty() {
        vis_findings.push(VisualFinding {
            rule_id: "VISUAL_DEFECT".into(),
            category: FindingCategory::Video,
            passed: false,
            severity: FindingSeverity::Error,
            message: "Visual defect".into(),
            metric_value: 1.0,
            threshold: 0.0,
            offending_pixels: 0,
            worst_bbox_px: Some(BBox {
                x: 0,
                y: 0,
                width: w,
                height: h,
            }),
            fix_hint: String::new(),
        });
    }
    render_compact_contact_sheet(&buf, &vis_findings, out_path)?;
    Ok(())
}

fn calibrate_fix_model(failed_rules: &[String], stagnated: bool) -> String {
    if stagnated {
        return "Gemini Neon (XHigh)".to_string();
    }
    recommend_model_for_failed_rules(failed_rules).subagent_model
}

fn deduplicate_and_prioritize_defects(defects: &[CompactDefect]) -> Vec<CompactDefect> {
    let mut ranked: Vec<CompactDefect> = Vec::new();
    let mut seen: BTreeSet<(String, String)> = BTreeSet::new();

    // Sort: regressions first, then errors, then warnings.
    let mut sorted = defects.to_vec();
    sorted.sort_by_key(|d| {
        let reg_rank = if d.regression { 0u8 } else { 1u8 };
        let sev_rank = if d.sev == "error" { 0u8 } else { 1u8 };
        (reg_rank, sev_rank)
    });

    for d in sorted {
        let key = (d.rule.clone(), d.target.clone());
        if seen.insert(key) {
            ranked.push(d);
            if ranked.len() >= MAX_COMPACT_DEFECTS {
                break;
            }
        }
    }
    ranked
}

/// Executes the closed-loop `av_verify_visual` QA pipeline with BLAKE3 caching,
/// before/after regression diffing, DOM+pixel telemetry, and `qa_ledger.redb` loop tracking.
pub fn verify_visual(
    ledger: Option<&QaLedger>,
    params: &VerifyVisualParams,
) -> Result<VerifyVisualReport> {
    let _sidecar_guard = VerifyVisualSidecarGuard::enter();
    let start = Instant::now();
    let targets = expand_targets(&params.targets)?;
    let temp_scratch = tempfile::Builder::new().prefix("av_verify_").tempdir()?;

    let bypass_cache = params.no_cache || params.force;
    let mut total_rules_run = 0usize;
    let mut cache_hits = 0usize;
    let mut cached_pixel_pass_hits = 0usize;
    let mut single_target_pixel_hash: Option<String> = None;
    let mut raw_defects: Vec<CompactDefect> = Vec::new();
    let mut first_sample_for_diag: Option<(PathBuf, Option<[u32; 4]>)> = None;

    // Optional before_targets audit + diff
    let mut before_rules_by_idx: BTreeMap<usize, BTreeSet<String>> = BTreeMap::new();
    let mut max_changed_pct = 0.0f64;
    let mut pairs_compared = 0usize;

    for (idx, before_path) in params.before_targets.iter().enumerate() {
        if !before_path.is_file() {
            return Err(CliError::NotFound(format!(
                "before_target does not exist: '{}'",
                before_path.display()
            )));
        }
        let kind = classify_target(before_path)?;
        let eff_prof = effective_profile_for(params.profile, kind, before_path);
        let (hash, _) = compute_non_manifest_content_blake3(before_path, kind)?;
        let prof_ver = build_verify_profile_key(kind, eff_prof, params);

        let outcome = if !bypass_cache
            && kind != TargetKind::Manifest
            && let Some(db) = ledger
            && let Some(cached) = db.get_cached_audit(&hash, &prof_ver)?
        {
            cache_hits += 1;
            TargetAuditOutcome {
                width: cached.width,
                height: cached.height,
                rules_run: cached.rules_run,
                defects: cached.defects,
                sample_image: None,
            }
        } else {
            let out = audit_single_target_uncached(
                before_path,
                kind,
                eff_prof,
                params,
                &temp_scratch.path().join(format!("before_{idx}")),
            )?;
            if kind != TargetKind::Manifest
                && let Some(db) = ledger
            {
                let ts = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                let _ = db.put_cached_audit(&CachedAuditSummary {
                    schema_version: CACHE_SCHEMA_VERSION,
                    content_blake3: hash,
                    profile_version: prof_ver,
                    width: out.width,
                    height: out.height,
                    passed: out.defects.is_empty(),
                    rules_run: out.rules_run,
                    defects: out.defects.clone(),
                    cached_at_epoch_s: ts,
                });
            }
            out
        };
        let failed_set: BTreeSet<String> = outcome.defects.iter().map(|d| d.rule_id.clone()).collect();
        before_rules_by_idx.insert(idx, failed_set);

        if let Some(after_path) = targets.get(idx)
            && matches!(kind, TargetKind::Png | TargetKind::RqaBuf)
            && matches!(classify_target(after_path)?, TargetKind::Png | TargetKind::RqaBuf)
        {
            let (pct, _) = compare_before_after_pair(before_path, after_path)?;
            if pct > max_changed_pct {
                max_changed_pct = pct;
            }
            pairs_compared += 1;
        }
    }

    let mut regressions = 0usize;
    for (idx, target_path) in targets.iter().enumerate() {
        let kind = classify_target(target_path)?;
        let eff_prof = effective_profile_for(params.profile, kind, target_path);
        let target_label = short_target_name(target_path);

        let mut hit_cached = false;
        let mut hit_pixel_pass = false;

        let outcome = if kind == TargetKind::Manifest {
            // Manifest targets use SCENE_PIXEL_PASS_TABLE exclusively (never AUDIT_CACHE_TABLE),
            // eliminating dual-cache desync and redundant frame decoding/hashing.
            let base = target_path.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
            let audit_prof = manifest_audit_profile(eff_prof);
            let prof_k = manifest_audit_profile_key(audit_prof);
            let parsed_manifest = av_format::DumpManifest::from_file(target_path)?;
            let m_project_id = parsed_manifest.project_id.clone();
            let m_scene_id = parsed_manifest.scene_id.clone();
            let m_target_lang = if audit_prof.run_l10n() {
                parsed_manifest
                    .l10n
                    .as_ref()
                    .and_then(|l| l.target_lang.clone())
                    .filter(|s| !s.trim().is_empty())
            } else {
                None
            };

            let mut fp = if !bypass_cache {
                compute_scene_pixel_fingerprint(&parsed_manifest, &base, audit_prof).ok()
            } else {
                None
            };
            if targets.len() == 1 {
                single_target_pixel_hash = fp.as_ref().and_then(|f| f.final_buffer_blake3.clone());
            }

            if !bypass_cache
                && let Some(db) = ledger
                && let Some(ref fp_val) = fp
                && let Some(ref final_h) = fp_val.final_buffer_blake3
                && db
                    .match_scene_pixel_pass(
                        &m_project_id,
                        &m_scene_id,
                        prof_k,
                        fp_val.target_lang.as_deref(),
                        &fp_val.config_blake3,
                        final_h,
                    )?
                    .is_some()
            {
                hit_cached = true;
                hit_pixel_pass = true;
                cache_hits += 1;
                TargetAuditOutcome {
                    width: 0,
                    height: 0,
                    rules_run: 0,
                    defects: Vec::new(),
                    sample_image: None,
                }
            } else {
                let resolved_bin = parsed_manifest.resolve_binary_path(&base);
                let bin_h = resolve_binary_blake3(
                    resolved_bin.as_deref(),
                    parsed_manifest.binary_blake3.as_deref(),
                )?;
                let manifest_for_fp = if bypass_cache && ledger.is_some() {
                    Some(parsed_manifest.clone())
                } else {
                    None
                };
                let precomputed_final = fp.as_ref().and_then(|f| f.final_buffer_blake3.clone());
                let rep = check_dump_loaded(
                    target_path.clone(),
                    &base,
                    parsed_manifest,
                    resolved_bin,
                    bin_h.clone(),
                    Some(&temp_scratch.path().join(format!("target_{idx}"))),
                    audit_prof,
                    precomputed_final,
                )?;
                if targets.len() == 1 && single_target_pixel_hash.is_none() {
                    single_target_pixel_hash = rep.final_buffer_blake3.clone();
                }
                let out = dump_report_to_target_outcome(rep);
                if let Some(db) = ledger {
                    if out.defects.is_empty() {
                        if fp.is_none()
                            && let Some(ref m_fp) = manifest_for_fp
                        {
                            fp = compute_scene_pixel_fingerprint(m_fp, &base, audit_prof).ok();
                        }
                        if let Some(ref fp_val) = fp
                            && let Some(ref final_h) = fp_val.final_buffer_blake3
                        {
                            let ts = SystemTime::now()
                                .duration_since(UNIX_EPOCH)
                                .map(|d| d.as_secs())
                                .unwrap_or(0);
                            if targets.len() == 1 && single_target_pixel_hash.is_none() {
                                single_target_pixel_hash = Some(final_h.clone());
                            }
                            db.put_scene_pixel_pass(&ScenePixelPassRecord {
                                schema_version: SCENE_PIXEL_PASS_SCHEMA_VERSION,
                                project_id: m_project_id,
                                scene_id: m_scene_id,
                                profile: prof_k.to_string(),
                                target_lang: fp_val.target_lang.clone(),
                                config_blake3: fp_val.config_blake3.clone(),
                                final_buffer_blake3: final_h.clone(),
                                source_binary_blake3: bin_h,
                                passed_at_epoch_s: ts,
                            })?;
                        }
                    } else {
                        db.clear_scene_pixel_pass(
                            &m_project_id,
                            &m_scene_id,
                            prof_k,
                            m_target_lang.as_deref(),
                        )?;
                    }
                }
                out
            }
        } else {
            let prof_ver = build_verify_profile_key(kind, eff_prof, params);
            let (hash, target_pixel_hash) = compute_non_manifest_content_blake3(target_path, kind)?;
            if targets.len() == 1 {
                single_target_pixel_hash = target_pixel_hash.clone();
            }

            if !bypass_cache
                && let Some(db) = ledger
                && let Some(cached) = db.get_cached_audit(&hash, &prof_ver)?
            {
                hit_cached = true;
                cache_hits += 1;
                // Only pixel-hashed targets (.png/.rqabuf) report `cached_pixel_match: true`
                // (never HTML/non-pixel targets).
                if cached.passed && target_pixel_hash.is_some() {
                    hit_pixel_pass = true;
                }
                let sample =
                    if !cached.passed && matches!(kind, TargetKind::Png | TargetKind::RqaBuf) {
                        Some(target_path.clone())
                    } else {
                        None
                    };
                TargetAuditOutcome {
                    width: cached.width,
                    height: cached.height,
                    rules_run: cached.rules_run,
                    defects: cached.defects,
                    sample_image: sample,
                }
            } else {
                let out = audit_single_target_uncached(
                    target_path,
                    kind,
                    eff_prof,
                    params,
                    &temp_scratch.path().join(format!("target_{idx}")),
                )?;
                if let Some(db) = ledger {
                    let ts = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    db.put_cached_audit(&CachedAuditSummary {
                        schema_version: CACHE_SCHEMA_VERSION,
                        content_blake3: hash,
                        profile_version: prof_ver,
                        width: out.width,
                        height: out.height,
                        passed: out.defects.is_empty(),
                        rules_run: out.rules_run,
                        defects: out.defects.clone(),
                        cached_at_epoch_s: ts,
                    })?;
                }
                out
            }
        };

        if hit_pixel_pass {
            cached_pixel_pass_hits += 1;
        }

        // If HTML failed on a cache hit and diag_summary is requested, materialize a PNG sample
        let sample_for_target = if outcome.sample_image.is_some() {
            outcome.sample_image.clone()
        } else if hit_cached && !outcome.defects.is_empty() && kind == TargetKind::Html && params.out_dir.is_some() {
            let cap = capture_html(&CaptureHtmlParams {
                html_path: target_path.clone(),
                out_dir: Some(temp_scratch.path().join(format!("diag_cap_{idx}"))),
                width: params.width,
                height: params.height,
                color_scheme: params.color_scheme.clone(),
                query: params.query.clone(),
                browser_bin: params.browser_bin.clone(),
                check_dom: false,
                ..Default::default()
            }).ok();
            cap.and_then(|c| c.captures.into_iter().next().map(|v| v.png_path))
        } else {
            None
        };

        total_rules_run += outcome.rules_run;
        let prev_failed = before_rules_by_idx.get(&idx);

        for d in &outcome.defects {
            let is_reg = prev_failed.is_some_and(|set| !set.contains(&d.rule_id));
            if is_reg {
                regressions += 1;
            }
            if first_sample_for_diag.is_none()
                && let Some(ref sp) = sample_for_target
            {
                first_sample_for_diag = Some((sp.clone(), d.bbox));
            }
            raw_defects.push(CompactDefect {
                rule: d.rule_id.clone(),
                sev: d.severity.clone(),
                bbox: d.bbox,
                target: target_label.clone(),
                hint: d.fix_hint.clone(),
                regression: is_reg,
            });
        }
    }

    let defect_count = raw_defects.len();
    let passed = defect_count == 0;

    // Closed-loop state machine
    let (verdict, iteration, max_iterations, delta) = if let Some(ref loop_id) = params.loop_id {
        let Some(db) = ledger else {
            return Err(CliError::InvalidArgument(
                "loop_id requires a ledger_path".into(),
            ));
        };
        let proj = params.project_id.as_deref().unwrap_or("default");
        let fps: Vec<String> = raw_defects
            .iter()
            .map(|d| defect_fingerprint(&d.rule, &d.target, d.bbox))
            .collect();
        let outcome = db.advance_visual_loop(proj, loop_id, params.max_iterations, &fps)?;
        (
            outcome.verdict.as_str().to_string(),
            Some(outcome.iteration),
            Some(outcome.max_iterations),
            Some(outcome.delta),
        )
    } else {
        (
            if passed {
                LoopVerdict::Pass.as_str().to_string()
            } else {
                LoopVerdict::FixAndRetry.as_str().to_string()
            },
            None,
            None,
            None,
        )
    };

    let compact_defects = deduplicate_and_prioritize_defects(&raw_defects);

    // Generate SINGLE diag_summary.png ONLY when defects exist and out_dir is provided
    let diag_summary = if !passed
        && let Some(ref out_dir) = params.out_dir
        && let Some((ref sample_path, _bbox)) = first_sample_for_diag
    {
        let diag_path = out_dir.join("diag_summary.png");
        render_diag_summary_sheet(sample_path, &compact_defects, &diag_path)?;
        Some(diag_path)
    } else {
        None
    };

    let visual_inspector_model = diag_summary.as_ref().map(|_| "flash".to_string());
    let failed_rule_ids: Vec<String> = raw_defects.iter().map(|d| d.rule.clone()).collect();
    let stagnated = verdict == LoopVerdict::StagnatedEscalate.as_str();
    let fix_model = if passed {
        None
    } else {
        Some(calibrate_fix_model(&failed_rule_ids, stagnated))
    };

    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

    let diff = if pairs_compared > 0 || !params.before_targets.is_empty() {
        Some(BeforeAfterDiffSummary {
            pairs_compared,
            max_changed_pct,
            regressions,
        })
    } else {
        None
    };

    let cached_pixel_match =
        passed && !targets.is_empty() && cached_pixel_pass_hits == targets.len();

    let report = VerifyVisualReport {
        verdict,
        passed,
        profile: params.profile,
        checked: targets.len(),
        cache_hits,
        cached_pixel_match,
        final_buffer_blake3: single_target_pixel_hash,
        elapsed_ms,
        rules_run: total_rules_run,
        defect_count,
        iteration,
        max_iterations,
        delta,
        defects: compact_defects,
        diff,
        diag_summary,
        visual_inspector_model,
        fix_model,
        all_defects: if params.max_tokens_mode == MaxTokensMode::Verbose {
            raw_defects
        } else {
            Vec::new()
        },
    };

    let est_saved = (targets.len() as u64) * 1800;
    write_vision_autoqa_sidecar(
        "verify-visual",
        params.profile.as_str(),
        &targets,
        &report.verdict,
        report.passed,
        report.defect_count,
        &report
            .defects
            .iter()
            .map(|d| d.rule.as_str())
            .collect::<Vec<_>>()
            .join(", "),
        report.diag_summary.as_deref(),
        report.iteration.unwrap_or(1),
        report.max_iterations.unwrap_or(params.max_iterations),
        report.elapsed_ms,
        report.cache_hits > 0,
        est_saved,
    );

    Ok(report)
}

pub fn verify_visual_json(
    ledger: Option<&QaLedger>,
    params: &VerifyVisualParams,
) -> Result<(bool, Value, Value)> {
    let report = verify_visual(ledger, params)?;
    let compact = report.to_compact_json();
    let full = serde_json::to_value(&report)?;
    Ok((report.passed, compact, full))
}

fn unix_ms_to_iso8601(ts_ms: u64) -> String {
    let secs = ts_ms / 1000;
    let days_since_epoch = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let min = (rem % 3_600) / 60;
    let sec = rem % 60;

    // Howard Hinnant civil-from-days algorithm (UTC)
    let z = days_since_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}Z")
}

fn resolve_autoqa_dir() -> Option<PathBuf> {
    if let Ok(custom) = std::env::var("AGY_VISION_AUTOQA_DIR") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    let home = std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)?;
    Some(
        home.join(".gemini")
            .join("cache")
            .join("agy-toolkit")
            .join("vision-autoqa"),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn write_vision_autoqa_sidecar(
    tool: &str,
    profile: &str,
    targets: &[PathBuf],
    verdict: &str,
    passed: bool,
    defect_count: usize,
    defect_summary: &str,
    diag_sheet: Option<&Path>,
    iteration: u32,
    max_iterations: u32,
    elapsed_ms: f64,
    cache_hit: bool,
    estimated_tokens_saved: u64,
) {
    if tool != "verify-visual" && IN_VERIFY_VISUAL.with(|f| f.get()) {
        return;
    }
    let Some(dir) = resolve_autoqa_dir() else {
        return;
    };
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }

    let ts_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let ts = unix_ms_to_iso8601(ts_ms);
    let cwd = std::env::current_dir()
        .ok()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();
    let target_strs: Vec<String> = targets
        .iter()
        .take(16)
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    let summary_capped = truncate_chars(defect_summary, 120);

    let event = json!({
        "schemaVersion": 1,
        "ts": ts,
        "tsMs": ts_ms,
        "tool": tool,
        "profile": profile,
        "workspaceDir": cwd,
        "targets": target_strs,
        "verdict": verdict,
        "passed": passed,
        "defectCount": defect_count,
        "defectSummary": summary_capped,
        "diagSheet": diag_sheet.map(|p| p.to_string_lossy().into_owned()),
        "iteration": iteration,
        "maxIterations": max_iterations,
        "elapsedMs": round2(elapsed_ms),
        "cacheHit": cache_hit,
        "estimatedTokensSaved": estimated_tokens_saved
    });

    if let Ok(line) = serde_json::to_string(&event) {
        let tmp_path = dir.join(format!("last-verify.{}.tmp", std::process::id()));
        let final_path = dir.join("last-verify.json");
        if std::fs::write(&tmp_path, &line).is_ok() {
            let _ = std::fs::rename(&tmp_path, &final_path);
        }
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("verify-events.jsonl"))
        {
            let _ = writeln!(f, "{line}");
        }
    }
}
