use crate::ledger::{
    GoldenRecord, QaLedger, SCENE_PIXEL_PASS_SCHEMA_VERSION, ScenePixelPassRecord,
    ScenePixelPassUpdate, SceneStatus, SuiteStatus,
};
use crate::{AuditProfile, CliError, Result};

pub use crate::html_capture::{
    BlankFrameMetrics, CaptureHtmlParams, HtmlCaptureReport, HtmlVariantResult,
    HtmlViewportVariant, capture_html, resolve_headless_browser,
};
pub use crate::ocr_setup::{OcrFileStatus, SetupOcrParams, SetupOcrReport, setup_ocr};
pub use crate::verify::{
    BeforeAfterDiffSummary, CompactDefect, MaxTokensMode, VerifyProfile, VerifyVisualParams,
    VerifyVisualReport, verify_visual, verify_visual_json,
};
use crate::verify::write_vision_autoqa_sidecar;
use av_audio::{AudioAuditReport, audit_manifest_audio};
use av_format::{
    Blake3Hasher, DumpManifest, FLAG_PREMULTIPLIED_ALPHA, FLAG_REVERSED_Z, FLAG_SRGB,
    MmapRqaBuffer, RqaSemantic, hash_file_blake3, resolve_binary_blake3,
};
use av_l10n::{
    L10nAuditReport, L10nSamplingPlan, PaddleDynamicStatus, QuickL10nInput, audit_image_l10n,
    audit_manifest_l10n, build_l10n_sampling_plan, plan_l10n_suite, probe_paddle_dynamic,
};
use av_video::{GoldenDiffReport, VideoAuditReport, audit_manifest, compare_golden_buffers};
use serde::{Deserialize, Serialize};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
#[cfg(windows)]
use std::os::windows::process::CommandExt;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const DEFAULT_EXEC_TIMEOUT: Duration = Duration::from_secs(120);
const MAX_CAPTURE_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelRoutingHint {
    pub model_id: String,
    pub subagent_model: String,
    pub tier: String,
    pub reason: String,
}

pub fn recommend_model_for_failed_rules(failed_rules: &[String]) -> ModelRoutingHint {
    if failed_rules.is_empty() {
        return ModelRoutingHint {
            model_id: "gemini-helium-medium".into(),
            subagent_model: "flash".into(),
            tier: "T0_QA_CLEAN".into(),
            reason: "Deterministic agy-vision QA passed; inspection and reporting stay on Helium Medium (flash).".into(),
        };
    }
    if failed_rules
        .iter()
        .any(|r| r.starts_with("VIS_") || r.starts_with("AUD_"))
    {
        return ModelRoutingHint {
            model_id: "gemini-4-neon-xhigh".into(),
            subagent_model: "Gemini Neon (XHigh)".into(),
            tier: "T3_CRITICAL_SYSTEMS".into(),
            reason: "Deterministic GPU/Vulkan/SPU2 rule failed; escalate root-cause fix to Neon XHigh.".into(),
        };
    }
    if failed_rules.iter().any(|r| r.starts_with("TEX_")) {
        return ModelRoutingHint {
            model_id: "gemini-4-neon-high".into(),
            subagent_model: "Gemini Neon (High)".into(),
            tier: "T2_TEXTURE_SHADER".into(),
            reason: "Deterministic texture/alpha/seam/banding rule failed; fix texture or shader pipeline with Neon High.".into(),
        };
    }
    if failed_rules
        .iter()
        .any(|r| r.starts_with("UI_") || r.starts_with("FONT_"))
    {
        return ModelRoutingHint {
            model_id: "gemini-4-hydrogen-high".into(),
            subagent_model: "Gemini Hydrogen (High)".into(),
            tier: "T1_UI_LAYOUT".into(),
            reason: "Deterministic UI layout/typography/contrast rule failed; fix CSS/UI/font with Hydrogen High.".into(),
        };
    }
    let has_text_rewrite_l10n = failed_rules.iter().any(|r| {
        matches!(
            r.as_str(),
            "L10N_UNTRANSLATED_SOURCE"
                | "L10N_EXPECTED_TEXT_MISMATCH"
                | "L10N_BOX_OVERFLOW_CLIP"
                | "L10N_LINE_OVERLAP_EMPTY"
        )
    });
    if has_text_rewrite_l10n {
        return ModelRoutingHint {
            model_id: "gemini-helium-high".into(),
            subagent_model: "Gemini Helium (High)".into(),
            tier: "L10N_GENERAL".into(),
            reason: "Localization text/overflow failure; fix or tighten with Helium High (escalate to gemini-4-neon-high on key scenes/poetry).".into(),
        };
    }
    ModelRoutingHint {
        model_id: "gemini-4-hydrogen-high".into(),
        subagent_model: "Gemini Hydrogen (High)".into(),
        tier: "T1_ENGINEERING".into(),
        reason: "Font atlas, TIM/TM2 alpha, or FMV sync failure; fix codec/hook with Hydrogen High (or gemini-helium-xhigh for full inserir-iso repack).".into(),
    }
}

pub fn recommend_model_for_l10n_report(rep: &L10nAuditReport) -> ModelRoutingHint {
    let failed: Vec<String> = rep
        .findings
        .iter()
        .filter(|f| !f.passed)
        .map(|f| f.rule_id.clone())
        .collect();
    recommend_model_for_failed_rules(&failed)
}

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

#[derive(Debug, Clone, Default)]
pub struct RunSceneOptions {
    pub no_cache: bool,
    pub force: bool,
}

impl RunSceneOptions {
    #[inline]
    pub fn bypass_cache(&self) -> bool {
        self.no_cache || self.force
    }
}

#[derive(Debug, Clone)]
pub struct ScenePixelFingerprint {
    pub final_buffer_blake3: Option<String>,
    pub config_blake3: String,
    pub target_lang: Option<String>,
}

/// Computes an exact pixel-content BLAKE3 digest for a `.png` or `.rqabuf` capture.
///
/// Hashes dimensions, pixel format, buffer semantic (`Final` vs `UiPlane` etc.), color/alpha/depth
/// flags, scale/depth metadata, and every logical top-down pixel row trimmed to `width * bpp`
/// (single contiguous slice hash when `TOP_LEFT_ORIGIN` and tightly packed; ignores PNG container
/// compression/chunk differences and `.rqabuf` frame indices/row padding while invalidating on any
/// 1-bit pixel or semantic change).
pub fn compute_pixel_buffer_blake3(path: &Path) -> Result<String> {
    let buf = MmapRqaBuffer::open(path)?;
    let hdr = buf.header();
    let row_bytes_len = (buf.width() as usize) * buf.pixel_format().bpp();
    let relevant_flags = hdr.flags & (FLAG_SRGB | FLAG_PREMULTIPLIED_ALPHA | FLAG_REVERSED_Z);

    let mut hasher = Blake3Hasher::new();
    hasher.update(b"av-pixel-v2:");
    hasher.update(&buf.width().to_le_bytes());
    hasher.update(&buf.height().to_le_bytes());
    hasher.update(&(hdr.pixel_format as u32).to_le_bytes());
    hasher.update(&hdr.semantic.to_le_bytes());
    hasher.update(&relevant_flags.to_le_bytes());
    hasher.update(&hdr.scale_factor.to_bits().to_le_bytes());
    hasher.update(&hdr.depth_near.to_bits().to_le_bytes());
    hasher.update(&hdr.depth_far.to_bits().to_le_bytes());
    if buf.is_top_left() && (hdr.row_pitch_bytes as usize) == row_bytes_len {
        hasher.update(buf.payload());
    } else {
        for y in 0..buf.height() {
            let row = buf.row_bytes(y);
            hasher.update(&row[..row_bytes_len]);
        }
    }
    Ok(hasher.finalize_hex())
}

/// Returns a deterministic BLAKE3 fingerprint of runtime PaddleOCR readiness
/// (`probe_paddle_dynamic`) so installing/removing ONNX models, `onnxruntime.dll`, or CLI fallback
/// invalidates cached L10N audit entries immediately.
pub(crate) fn ocr_readiness_blake3(ocr_models_dir: Option<&Path>) -> String {
    let status = probe_paddle_dynamic(ocr_models_dir);
    let mut hasher = Blake3Hasher::new();
    hasher.update(b"av-ocr-ready-v1:");
    if let Ok(bytes) = serde_json::to_vec(&status) {
        hasher.update(&bytes);
    } else {
        hasher.update(&[u8::from(status.ready), u8::from(status.ort_dll_valid)]);
        hasher.update(status.mode.as_bytes());
    }
    hasher.finalize_hex()
}

fn hash_scene_finals(final_hashes: &[(u32, String)]) -> Option<String> {
    if final_hashes.is_empty() {
        None
    } else if final_hashes.len() == 1 {
        Some(final_hashes[0].1.clone())
    } else {
        let mut fh = Blake3Hasher::new();
        fh.update(b"av-scene-finals-v2:");
        for (frame_idx, h) in final_hashes {
            fh.update(&frame_idx.to_le_bytes());
            fh.update(b":");
            fh.update(h.as_bytes());
            fh.update(b"\n");
        }
        Some(fh.finalize_hex())
    }
}

/// Lightweight helper hashing only `Final` buffers for stateless `check_dump` reporting.
fn compute_scene_final_buffer_blake3(
    manifest: &DumpManifest,
    base_dir: &Path,
) -> Result<Option<String>> {
    let mut final_hashes: Vec<(u32, String)> = Vec::new();
    for frame in &manifest.frames {
        let mut pairs = frame.buffers.iter_pairs();
        pairs.sort();
        for (sem_name, rel_path) in pairs {
            if RqaSemantic::parse_name(&sem_name) == Some(RqaSemantic::Final) {
                let abs = av_format::resolve_relative(base_dir, &rel_path);
                final_hashes.push((frame.frame_index, compute_pixel_buffer_blake3(&abs)?));
            }
        }
    }
    Ok(hash_scene_finals(&final_hashes))
}

fn audit_profile_key(profile: AuditProfile) -> &'static str {
    match profile {
        AuditProfile::Full => "full",
        AuditProfile::Visual => "visual",
        AuditProfile::Audio => "audio",
        AuditProfile::L10n => "l10n",
    }
}

/// Computes the per-scene `final_buffer_blake3` and non-final `config_blake3` for delta skipping.
///
/// Deliberately excludes `binary_path` and `binary_blake3` so bit-identical pixels across rebuilds
/// can hit the deterministic PASS cache while any 1-bit pixel change, auxiliary buffer change
/// (including `UiPlane`/`ScenePostFx` read by both video and L10N rules), audio WAV change
/// (read by both audio and L10N FMV sync rules), OCR readiness change, telemetry change, or
/// profile/language/L10N config change immediately invalidates it.
pub fn compute_scene_pixel_fingerprint(
    manifest: &DumpManifest,
    base_dir: &Path,
    profile: AuditProfile,
) -> Result<ScenePixelFingerprint> {
    let mut final_hashes: Vec<(u32, String)> = Vec::new();
    let mut aux_buffers: Vec<(u32, String, String, PathBuf)> = Vec::new();

    for frame in &manifest.frames {
        let mut pairs = frame.buffers.iter_pairs();
        pairs.sort();
        for (sem_name, rel_path) in pairs {
            let abs = av_format::resolve_relative(base_dir, &rel_path);
            if RqaSemantic::parse_name(&sem_name) == Some(RqaSemantic::Final) {
                let h = compute_pixel_buffer_blake3(&abs)?;
                final_hashes.push((frame.frame_index, h));
            } else {
                aux_buffers.push((frame.frame_index, sem_name, rel_path, abs));
            }
        }
    }

    let final_buffer_blake3 = hash_scene_finals(&final_hashes);

    let mut cfg = Blake3Hasher::new();
    cfg.update(b"av-scene-cfg-v2:");
    cfg.update(audit_profile_key(profile).as_bytes());
    cfg.update(b"\nstatic:");
    cfg.update(&[u8::from(manifest.scene_static)]);
    cfg.update(b"\nbackend:");
    cfg.update(manifest.backend.as_bytes());
    cfg.update(b"\nfg:");
    for pass in &manifest.frame_graph_order {
        cfg.update(pass.as_bytes());
        cfg.update(b",");
    }
    cfg.update(b"\ntel:");
    cfg.update(&manifest.telemetry.validation_errors.to_le_bytes());
    cfg.update(&manifest.telemetry.nan_vertex_rejections.to_le_bytes());
    cfg.update(&manifest.telemetry.audio_ring_underruns.to_le_bytes());

    // Both video and L10N audits read auxiliary planes (e.g., UiPlane / ScenePostFx)
    if profile.run_video() || profile.run_l10n() {
        aux_buffers.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        for (frame_idx, sem_name, _rel, abs) in &aux_buffers {
            cfg.update(b"\naux:");
            cfg.update(&frame_idx.to_le_bytes());
            cfg.update(b":");
            cfg.update(sem_name.as_bytes());
            cfg.update(b":");
            if abs.is_file() {
                let h = compute_pixel_buffer_blake3(abs)?;
                cfg.update(h.as_bytes());
            } else {
                cfg.update(b"MISSING");
            }
        }
    }

    // Both audio audits and L10N FMV sync rules read `audio.wav_path`
    if profile.run_audio() || profile.run_l10n() {
        cfg.update(b"\naudio:");
        if let Some(wav) = manifest.resolve_audio_wav(base_dir) {
            if wav.is_file() {
                cfg.update(hash_file_blake3(&wav)?.as_bytes());
            } else {
                cfg.update(b"MISSING_WAV");
            }
        }
        if profile.run_audio() {
            cfg.update(b":");
            if let Some(ref_wav) = manifest.resolve_reference_wav(base_dir) {
                if ref_wav.is_file() {
                    cfg.update(hash_file_blake3(&ref_wav)?.as_bytes());
                } else {
                    cfg.update(b"MISSING_REF");
                }
            }
        }
    }

    let target_lang = if profile.run_l10n() {
        manifest
            .l10n
            .as_ref()
            .and_then(|l| l.target_lang.clone())
            .filter(|s| !s.trim().is_empty())
    } else {
        None
    };

    if profile.run_l10n() {
        cfg.update(b"\nl10n:");
        if let Some(ref l10n) = manifest.l10n {
            if let Ok(spec_json) = serde_json::to_vec(l10n) {
                cfg.update(&spec_json);
            }
            if l10n.enable_paddle_ocr {
                let ocr_dir = l10n.resolve_ocr_models_dir(base_dir);
                cfg.update(b"\nocr_ready:");
                cfg.update(ocr_readiness_blake3(ocr_dir.as_deref()).as_bytes());
            }
            for opt_path in [
                l10n.resolve_prepared_json(base_dir),
                l10n.resolve_report_json(base_dir),
                l10n.resolve_font_atlas(base_dir),
                l10n.resolve_font_widths(base_dir),
                l10n.resolve_reference_untranslated(base_dir),
                l10n.resolve_fmv_manifest(base_dir),
            ]
            .into_iter()
            .flatten()
            {
                cfg.update(b"\nl10n_file:");
                if opt_path.is_file() {
                    cfg.update(hash_file_blake3(&opt_path)?.as_bytes());
                } else {
                    cfg.update(b"MISSING");
                }
            }
            for sheet in l10n.resolve_source_glyph_sheets(base_dir) {
                cfg.update(b"\nl10n_sheet:");
                if sheet.is_file() {
                    cfg.update(hash_file_blake3(&sheet)?.as_bytes());
                } else {
                    cfg.update(b"MISSING");
                }
            }
        } else {
            cfg.update(b"NONE");
        }
    }

    Ok(ScenePixelFingerprint {
        final_buffer_blake3,
        config_blake3: cfg.finalize_hex(),
        target_lang,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DumpAuditReport {
    pub project_id: String,
    pub scene_id: String,
    pub binary_blake3: String,
    pub binary_path: Option<String>,
    pub manifest_path: PathBuf,
    pub profile: AuditProfile,
    pub passed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_buffer_blake3: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cached_pixel_match: bool,
    pub video: Option<VideoAuditReport>,
    pub audio: Option<AudioAuditReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l10n: Option<L10nAuditReport>,
    pub failed_rules: Vec<String>,
    pub diagnostics: Vec<PathBuf>,
    pub recommended_model: ModelRoutingHint,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchAuditReport {
    pub passed: bool,
    pub total: usize,
    pub passed_count: usize,
    pub failed_count: usize,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub cached_pixel_matches: usize,
    pub scenes: Vec<DumpAuditReport>,
    pub recommended_model: ModelRoutingHint,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GalleryBuildReport {
    pub project_id: String,
    pub binary_blake3: String,
    pub output_html: PathBuf,
    pub scene_count: usize,
    pub status: SuiteStatus,
}

/// Resolves either a direct `manifest.json` path or a dump directory containing `manifest.json`.
pub fn resolve_manifest_path(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.join("manifest.json")
    } else {
        path.to_path_buf()
    }
}

pub(crate) fn check_dump_loaded(
    manifest_path: PathBuf,
    base_dir: &Path,
    manifest: DumpManifest,
    resolved_bin_path: Option<PathBuf>,
    binary_blake3: String,
    diag_out_dir: Option<&Path>,
    profile: AuditProfile,
    precomputed_final_hash: Option<String>,
) -> Result<DumpAuditReport> {
    let t0 = Instant::now();
    let diag_dir = diag_out_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(|| base_dir.to_path_buf());

    let video = if profile.run_video() {
        Some(audit_manifest(&manifest, base_dir, &diag_dir)?)
    } else {
        None
    };

    let audio = if profile.run_audio() {
        audit_manifest_audio(&manifest, base_dir)?
    } else {
        None
    };

    let l10n = if profile == AuditProfile::L10n {
        if manifest.l10n.is_none() {
            return Err(CliError::InvalidArgument(format!(
                "manifest '{}' has no 'l10n' section (required for --profile l10n)",
                manifest_path.display()
            )));
        }
        Some(audit_manifest_l10n(&manifest, base_dir, &diag_dir)?)
    } else if profile.run_l10n() && manifest.l10n.is_some() {
        Some(audit_manifest_l10n(&manifest, base_dir, &diag_dir)?)
    } else {
        None
    };

    let mut failed_rules = Vec::new();
    let mut diagnostics = Vec::new();

    if let Some(ref v) = video {
        for f in &v.findings {
            if !f.passed {
                failed_rules.push(f.rule_id.clone());
            }
        }
        diagnostics.extend(v.diagnostics.iter().cloned());
    }
    if let Some(ref a) = audio {
        for f in &a.findings {
            if !f.passed {
                failed_rules.push(f.rule_id.clone());
            }
        }
    }
    if let Some(ref l) = l10n {
        for f in &l.findings {
            if !f.passed {
                failed_rules.push(f.rule_id.clone());
            }
        }
        diagnostics.extend(l.diagnostics.iter().cloned());
    }

    let passed = failed_rules.is_empty();
    let recommended_model = recommend_model_for_failed_rules(&failed_rules);
    let summary_str = failed_rules.join(", ");
    let diag_first = diagnostics.first().map(PathBuf::as_path);
    write_vision_autoqa_sidecar(
        "check-dump",
        &format!("{profile:?}").to_ascii_lowercase(),
        std::slice::from_ref(&manifest_path),
        if passed { "PASS" } else { "FAIL" },
        passed,
        failed_rules.len(),
        &summary_str,
        diag_first,
        1,
        1,
        t0.elapsed().as_secs_f64() * 1000.0,
        false,
        1200,
    );

    let final_buffer_blake3 = match precomputed_final_hash {
        Some(h) => Some(h),
        None => compute_scene_final_buffer_blake3(&manifest, base_dir).ok().flatten(),
    };

    Ok(DumpAuditReport {
        project_id: manifest.project_id,
        scene_id: manifest.scene_id,
        binary_blake3,
        binary_path: resolved_bin_path.map(|p| p.to_string_lossy().into_owned()),
        manifest_path,
        profile,
        passed,
        final_buffer_blake3,
        cached_pixel_match: false,
        video,
        audio,
        l10n,
        failed_rules,
        diagnostics,
        recommended_model,
    })
}

pub fn check_dump(
    manifest_or_dir: &Path,
    diag_out_dir: Option<&Path>,
    profile: AuditProfile,
) -> Result<DumpAuditReport> {
    let manifest_path = resolve_manifest_path(manifest_or_dir);
    let base_dir = manifest_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let manifest = DumpManifest::from_file(&manifest_path)?;
    let resolved_bin_path = manifest.resolve_binary_path(&base_dir);
    let binary_blake3 =
        resolve_binary_blake3(resolved_bin_path.as_deref(), manifest.binary_blake3.as_deref())?;
    check_dump_loaded(
        manifest_path,
        &base_dir,
        manifest,
        resolved_bin_path,
        binary_blake3,
        diag_out_dir,
        profile,
        None,
    )
}

#[derive(Debug, Clone, Default)]
pub struct CheckL10nParams {
    pub manifest_path: Option<PathBuf>,
    pub image_path: Option<PathBuf>,
    pub image_paths: Vec<PathBuf>,
    pub target_lang: Option<String>,
    pub source_lang: Option<String>,
    pub prepared_json_path: Option<PathBuf>,
    pub scene_id: Option<String>,
    pub line_id: Option<String>,
    pub page_index: u32,
    pub expected_text: Option<String>,
    pub source_text: Option<String>,
    pub roi: Option<[u32; 4]>,
    pub border_inset_px: u32,
    pub role: Option<String>,
    pub platform_alpha_mode: Option<String>,
    pub reference_untranslated_path: Option<PathBuf>,
    pub font_atlas_path: Option<PathBuf>,
    pub font_widths_path: Option<PathBuf>,
    pub source_glyph_sheets: Vec<PathBuf>,
    pub fmv_manifest_path: Option<PathBuf>,
    pub audio_wav_path: Option<PathBuf>,
    pub audio_time_ms: Option<u64>,
    pub allow_eastern_chars: Vec<char>,
    pub enable_paddle_ocr: bool,
    pub ocr_models_dir: Option<PathBuf>,
    pub diag_out_dir: Option<PathBuf>,
}

pub fn check_l10n(params: &CheckL10nParams) -> Result<L10nAuditReport> {
    if let Some(ref manifest_or_dir) = params.manifest_path {
        let mp = resolve_manifest_path(manifest_or_dir);
        let base_dir = mp.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
        let diag_dir = params
            .diag_out_dir
            .clone()
            .unwrap_or_else(|| base_dir.clone());
        let manifest = DumpManifest::from_file(&mp)?;
        return Ok(audit_manifest_l10n(&manifest, &base_dir, &diag_dir)?);
    }

    let Some(ref img_path) = params.image_path else {
        return Err(CliError::InvalidArgument(
            "check_l10n requires either 'manifest_path' or 'image_path'".into(),
        ));
    };

    let diag_dir = params.diag_out_dir.clone().unwrap_or_else(|| {
        img_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf()
    });
    let input = QuickL10nInput {
        image_path: img_path.clone(),
        target_lang: params.target_lang.clone(),
        source_lang: params.source_lang.clone(),
        prepared_json_path: params.prepared_json_path.clone(),
        scene_id: params.scene_id.clone(),
        line_id: params.line_id.clone(),
        page_index: params.page_index,
        expected_text: params.expected_text.clone(),
        source_text: params.source_text.clone(),
        roi: params.roi,
        border_inset_px: params.border_inset_px,
        role: params.role.clone(),
        platform_alpha_mode: params.platform_alpha_mode.clone(),
        reference_untranslated_path: params.reference_untranslated_path.clone(),
        font_atlas_path: params.font_atlas_path.clone(),
        font_widths_path: params.font_widths_path.clone(),
        source_glyph_sheets: params.source_glyph_sheets.clone(),
        fmv_manifest_path: params.fmv_manifest_path.clone(),
        audio_wav_path: params.audio_wav_path.clone(),
        audio_time_ms: params.audio_time_ms,
        allow_eastern_chars: params.allow_eastern_chars.clone(),
        enable_paddle_ocr: params.enable_paddle_ocr,
        ocr_models_dir: params.ocr_models_dir.clone(),
    };
    Ok(audit_image_l10n(&input, &diag_dir)?)
}

#[derive(Debug, Clone)]
pub struct PlanL10nParams {
    pub project_id: String,
    pub prepared_json_path: Option<PathBuf>,
    pub gametrans_dir: Option<PathBuf>,
    pub target_lang: String,
    pub binary_path: Option<PathBuf>,
    pub binary_blake3: Option<String>,
    pub out_dir: Option<PathBuf>,
    pub max_samples: usize,
    pub register_in_ledger: bool,
}

pub fn plan_l10n(ledger: Option<&QaLedger>, params: &PlanL10nParams) -> Result<L10nSamplingPlan> {
    let lang = if params.target_lang.trim().is_empty() {
        "pt-BR"
    } else {
        params.target_lang.trim()
    };

    let plan = if let Some(ref prep_path) = params.prepared_json_path {
        let ins_dir = prep_path.parent().unwrap_or_else(|| Path::new("."));
        let atlas = ins_dir.join("font_atlas.png");
        let widths = ins_dir.join("font_widths.json");
        build_l10n_sampling_plan(
            &params.project_id,
            prep_path,
            lang,
            params.binary_path.as_deref(),
            params.binary_blake3.as_deref(),
            atlas.is_file().then_some(atlas.as_path()),
            widths.is_file().then_some(widths.as_path()),
            params.out_dir.as_deref(),
            params.max_samples,
        )?
    } else if let Some(ref gt_dir) = params.gametrans_dir {
        plan_l10n_suite(
            &params.project_id,
            gt_dir,
            lang,
            params.binary_path.as_deref(),
            params.binary_blake3.as_deref(),
            params.out_dir.as_deref(),
            params.max_samples,
        )?
    } else {
        return Err(CliError::InvalidArgument(
            "plan_l10n requires either 'prepared_json_path' or 'gametrans_dir'".into(),
        ));
    };

    if params.register_in_ledger
        && let Some(db) = ledger
    {
        let scene_ids: Vec<String> = plan
            .checkpoints
            .iter()
            .map(|c| c.qa_scene_id.clone())
            .collect();
        let bp_str = plan
            .checkpoints
            .first()
            .and_then(|c| c.manifest.binary_path.as_deref())
            .map(ToString::to_string)
            .or_else(|| {
                params.binary_path.as_ref().map(|p| {
                    std::path::absolute(p)
                        .unwrap_or_else(|_| p.clone())
                        .to_string_lossy()
                        .into_owned()
                })
            });
        db.register_required_scenes(
            &plan.project_id,
            &plan.binary_blake3,
            bp_str.as_deref(),
            &scene_ids,
        )?;
    }

    Ok(plan)
}

pub fn check_l10n_json(params: &CheckL10nParams) -> Result<(bool, serde_json::Value)> {
    if !params.image_paths.is_empty() {
        if params.manifest_path.is_some() || params.image_path.is_some() {
            return Err(CliError::InvalidArgument(
                "check_l10n cannot combine 'image_paths' with 'manifest_path' or 'image_path'"
                    .into(),
            ));
        }
        let multi = params.image_paths.len() > 1;
        let mut items = Vec::with_capacity(params.image_paths.len());
        let mut failed_count = 0usize;
        let mut all_failed_rules = Vec::new();

        for (idx, img_path) in params.image_paths.iter().enumerate() {
            let mut single = params.clone();
            single.image_path = Some(img_path.clone());
            single.image_paths = Vec::new();
            single.diag_out_dir = if let Some(ref dir) = params.diag_out_dir {
                Some(if multi {
                    dir.join(format!("item_{idx}"))
                } else {
                    dir.clone()
                })
            } else if multi {
                Some(
                    img_path
                        .parent()
                        .unwrap_or_else(|| Path::new("."))
                        .join(format!("item_{idx}")),
                )
            } else {
                None
            };
            let rep = check_l10n(&single)?;
            if !rep.passed {
                failed_count += 1;
                for f in &rep.findings {
                    if !f.passed {
                        all_failed_rules.push(f.rule_id.clone());
                    }
                }
            }
            let hint = recommend_model_for_l10n_report(&rep);
            let mut item_val = serde_json::to_value(rep)?;
            if let Some(obj) = item_val.as_object_mut() {
                obj.insert(
                    "image_path".into(),
                    serde_json::Value::String(img_path.to_string_lossy().into_owned()),
                );
                obj.insert("recommended_model".into(), serde_json::to_value(hint)?);
            }
            items.push(item_val);
        }

        let all_passed = failed_count == 0;
        let recommended_model = recommend_model_for_failed_rules(&all_failed_rules);
        return Ok((
            all_passed,
            serde_json::json!({
                "passed": all_passed,
                "total": items.len(),
                "failed_count": failed_count,
                "items": items,
                "recommended_model": recommended_model,
            }),
        ));
    }

    let t0 = Instant::now();
    let rep = check_l10n(params)?;
    let passed = rep.passed;
    let hint = recommend_model_for_l10n_report(&rep);
    let failed_summary: String = rep
        .findings
        .iter()
        .filter(|f| !f.passed)
        .map(|f| f.rule_id.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    let failed_cnt = rep.findings.iter().filter(|f| !f.passed).count();
    let targets: Vec<PathBuf> = params
        .image_path
        .iter()
        .chain(params.manifest_path.iter())
        .cloned()
        .collect();
    write_vision_autoqa_sidecar(
        "check-l10n",
        "l10n",
        &targets,
        if passed { "PASS" } else { "FAIL" },
        passed,
        failed_cnt,
        &failed_summary,
        rep.diagnostics.first().map(PathBuf::as_path),
        1,
        1,
        t0.elapsed().as_secs_f64() * 1000.0,
        false,
        1500,
    );
    let mut val = serde_json::to_value(rep)?;
    if let Some(obj) = val.as_object_mut() {
        obj.insert("recommended_model".into(), serde_json::to_value(hint)?);
    }
    Ok((passed, val))
}

pub fn ocr_status(ocr_models_dir: Option<&Path>) -> PaddleDynamicStatus {
    probe_paddle_dynamic(ocr_models_dir)
}

pub fn ocr_status_json(ocr_models_dir: Option<&Path>) -> Result<serde_json::Value> {
    let status = ocr_status(ocr_models_dir);
    let mut val = serde_json::to_value(status)?;
    if let Some(obj) = val.as_object_mut() {
        obj.insert(
            "recommended_qa_model".into(),
            serde_json::json!({
                "model_id": "gemini-helium-medium",
                "subagent_model": "flash",
                "tier": "T0_QA_CLEAN"
            }),
        );
    }
    Ok(val)
}

pub(crate) fn drain_pipe_bounded<R: Read>(mut reader: R) -> String {
    let mut kept = Vec::new();
    let mut buf = [0u8; 4096];
    while let Ok(n) = reader.read(&mut buf) {
        if n == 0 {
            break;
        }
        if kept.len() < MAX_CAPTURE_BYTES {
            let take = (MAX_CAPTURE_BYTES - kept.len()).min(n);
            kept.extend_from_slice(&buf[..take]);
        }
    }
    String::from_utf8_lossy(&kept).into_owned()
}

pub(crate) fn kill_process_tree(child: &mut Child) {
    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let pid = child.id().to_string();
        let _ = Command::new("taskkill")
            .args(["/F", "/T", "/PID", &pid])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW)
            .status();
    }
    let _ = child.kill();
    let _ = child.wait();
}

pub(crate) fn format_output_snippet(stderr: &str, stdout: &str) -> String {
    let raw = if !stderr.trim().is_empty() {
        stderr.trim()
    } else {
        stdout.trim()
    };
    if raw.is_empty() {
        return String::new();
    }
    let truncated: String = raw.chars().take(1024).collect();
    format!(": {truncated}")
}

fn execute_subprocess(cmd: &[String], timeout: Duration) -> Result<()> {
    let Some((program, args)) = cmd.split_first() else {
        return Err(CliError::InvalidArgument(
            "exec_command must not be empty".into(),
        ));
    };
    if program.trim().is_empty() {
        return Err(CliError::InvalidArgument(
            "exec_command program must not be empty".into(),
        ));
    }

    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;

    let stdout_handle = child
        .stdout
        .take()
        .map(|out| std::thread::spawn(move || drain_pipe_bounded(out)));
    let stderr_handle = child
        .stderr
        .take()
        .map(|err| std::thread::spawn(move || drain_pipe_bounded(err)));

    let start = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if start.elapsed() >= timeout {
            kill_process_tree(&mut child);
            let _ = stdout_handle.and_then(|h| h.join().ok());
            let _ = stderr_handle.and_then(|h| h.join().ok());
            return Err(CliError::CommandFailed(format!(
                "command '{program}' timed out after {:.1}s",
                timeout.as_secs_f64()
            )));
        }
        std::thread::sleep(Duration::from_millis(10));
    };

    let stdout = stdout_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let stderr = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();

    if !status.success() {
        let detail = format_output_snippet(&stderr, &stdout);
        return Err(CliError::CommandFailed(format!(
            "command '{program}' exited with status {status}{detail}"
        )));
    }
    Ok(())
}

pub fn run_scene(
    ledger: &QaLedger,
    manifest_or_dir: &Path,
    diag_out_dir: Option<&Path>,
    profile: AuditProfile,
    exec_command: Option<&[String]>,
) -> Result<DumpAuditReport> {
    run_scene_with_options(
        ledger,
        manifest_or_dir,
        diag_out_dir,
        profile,
        exec_command,
        DEFAULT_EXEC_TIMEOUT,
        &RunSceneOptions::default(),
    )
}

pub fn run_scene_with_timeout(
    ledger: &QaLedger,
    manifest_or_dir: &Path,
    diag_out_dir: Option<&Path>,
    profile: AuditProfile,
    exec_command: Option<&[String]>,
    timeout: Duration,
) -> Result<DumpAuditReport> {
    run_scene_with_options(
        ledger,
        manifest_or_dir,
        diag_out_dir,
        profile,
        exec_command,
        timeout,
        &RunSceneOptions::default(),
    )
}

pub fn run_scene_with_options(
    ledger: &QaLedger,
    manifest_or_dir: &Path,
    diag_out_dir: Option<&Path>,
    profile: AuditProfile,
    exec_command: Option<&[String]>,
    timeout: Duration,
    options: &RunSceneOptions,
) -> Result<DumpAuditReport> {
    let t0 = Instant::now();
    if let Some(cmd) = exec_command {
        execute_subprocess(cmd, timeout)?;
    }

    let manifest_path = resolve_manifest_path(manifest_or_dir);
    let base_dir = manifest_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let manifest = DumpManifest::from_file(&manifest_path)?;
    if profile == AuditProfile::L10n && manifest.l10n.is_none() {
        return Err(CliError::InvalidArgument(format!(
            "manifest '{}' has no 'l10n' section (required for --profile l10n)",
            manifest_path.display()
        )));
    }
    let resolved_bin_path = manifest.resolve_binary_path(&base_dir);
    let binary_blake3 =
        resolve_binary_blake3(resolved_bin_path.as_deref(), manifest.binary_blake3.as_deref())?;
    let bin_path_str = resolved_bin_path
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned());

    let prof_key = audit_profile_key(profile);
    let target_lang = if profile.run_l10n() {
        manifest
            .l10n
            .as_ref()
            .and_then(|l| l.target_lang.clone())
            .filter(|s| !s.trim().is_empty())
    } else {
        None
    };

    // Skip pre-lookup full-frame hashing when cache is explicitly bypassed (--no-cache / --force).
    let mut fp = if !options.bypass_cache() && profile != AuditProfile::Audio {
        compute_scene_pixel_fingerprint(&manifest, &base_dir, profile).ok()
    } else {
        None
    };

    if !options.bypass_cache()
        && profile != AuditProfile::Audio
        && let Some(ref fp_val) = fp
        && let Some(ref final_hash) = fp_val.final_buffer_blake3
        && ledger
            .match_scene_pixel_pass(
                &manifest.project_id,
                &manifest.scene_id,
                prof_key,
                fp_val.target_lang.as_deref(),
                &fp_val.config_blake3,
                final_hash,
            )?
            .is_some()
    {
        let short_px: String = final_hash.chars().take(12).collect();
        let summary = format!("PASSED (cached_pixel_match, {profile:?}, pixels={short_px})");
        let manifest_str = manifest_path.to_string_lossy().into_owned();
        ledger.record_scene_result(
            &manifest.project_id,
            &binary_blake3,
            bin_path_str.as_deref(),
            &manifest.scene_id,
            true,
            Some(&manifest_str),
            summary,
            Vec::new(),
            Vec::new(),
        )?;

        write_vision_autoqa_sidecar(
            "run-scene",
            prof_key,
            std::slice::from_ref(&manifest_path),
            "PASS",
            true,
            0,
            "",
            None,
            1,
            1,
            t0.elapsed().as_secs_f64() * 1000.0,
            true,
            1800,
        );

        return Ok(DumpAuditReport {
            project_id: manifest.project_id,
            scene_id: manifest.scene_id,
            binary_blake3,
            binary_path: bin_path_str,
            manifest_path,
            profile,
            passed: true,
            final_buffer_blake3: Some(final_hash.clone()),
            cached_pixel_match: true,
            video: None,
            audio: None,
            l10n: None,
            failed_rules: Vec::new(),
            diagnostics: Vec::new(),
            recommended_model: recommend_model_for_failed_rules(&[]),
        });
    }

    // Compute fresh fingerprint on bypass+pass only after check_dump_loaded; reuse precomputed
    // manifest, binary hash, and final buffer hash to avoid redundant parsing/hashing.
    let manifest_for_fp = if options.bypass_cache() && profile != AuditProfile::Audio {
        Some(manifest.clone())
    } else {
        None
    };
    let precomputed_final = fp.as_ref().and_then(|f| f.final_buffer_blake3.clone());
    let mut report = check_dump_loaded(
        manifest_path,
        &base_dir,
        manifest,
        resolved_bin_path,
        binary_blake3,
        diag_out_dir,
        profile,
        precomputed_final,
    )?;

    let summary = if report.passed {
        format!("PASSED ({:?})", report.profile)
    } else {
        format!("FAILED: {}", report.failed_rules.join(", "))
    };
    let manifest_str = report.manifest_path.to_string_lossy().into_owned();
    let diag_strings: Vec<String> = report
        .diagnostics
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();

    if report.passed && fp.is_none() && profile != AuditProfile::Audio
        && let Some(ref m_fp) = manifest_for_fp
    {
        fp = compute_scene_pixel_fingerprint(m_fp, &base_dir, profile).ok();
    }

    let pixel_update = if profile == AuditProfile::Audio {
        ScenePixelPassUpdate::None
    } else if report.passed {
        if let Some(ref fp_val) = fp
            && let Some(ref final_hash) = fp_val.final_buffer_blake3
        {
            let ts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            report.final_buffer_blake3 = Some(final_hash.clone());
            ScenePixelPassUpdate::Put(ScenePixelPassRecord {
                schema_version: SCENE_PIXEL_PASS_SCHEMA_VERSION,
                project_id: report.project_id.clone(),
                scene_id: report.scene_id.clone(),
                profile: prof_key.to_string(),
                target_lang: fp_val.target_lang.clone(),
                config_blake3: fp_val.config_blake3.clone(),
                final_buffer_blake3: final_hash.clone(),
                source_binary_blake3: report.binary_blake3.clone(),
                passed_at_epoch_s: ts,
            })
        } else {
            ScenePixelPassUpdate::None
        }
    } else {
        ScenePixelPassUpdate::Clear {
            profile: prof_key.to_string(),
            target_lang,
        }
    };

    ledger.record_scene_result_with_pixel_pass(
        &report.project_id,
        &report.binary_blake3,
        report.binary_path.as_deref(),
        &report.scene_id,
        report.passed,
        Some(&manifest_str),
        summary,
        report.failed_rules.clone(),
        diag_strings,
        pixel_update,
    )?;
    report.cached_pixel_match = false;

    Ok(report)
}

pub fn run_batch(
    ledger: &QaLedger,
    manifests: &[PathBuf],
    diag_out_dir: Option<&Path>,
    profile: AuditProfile,
) -> Result<BatchAuditReport> {
    run_batch_with_options(
        ledger,
        manifests,
        diag_out_dir,
        profile,
        &RunSceneOptions::default(),
    )
}

pub fn run_batch_with_options(
    ledger: &QaLedger,
    manifests: &[PathBuf],
    diag_out_dir: Option<&Path>,
    profile: AuditProfile,
    options: &RunSceneOptions,
) -> Result<BatchAuditReport> {
    // Pre-register all discovered scenes so an interruption still leaves unrun scenes Pending
    for path in manifests {
        let mp = resolve_manifest_path(path);
        let base_dir = mp.parent().unwrap_or_else(|| Path::new("."));
        let m = DumpManifest::from_file(&mp)?;
        let bin_path = m.resolve_binary_path(base_dir);
        let hash = resolve_binary_blake3(bin_path.as_deref(), m.binary_blake3.as_deref())?;
        let bp_str = bin_path.as_ref().map(|p| p.to_string_lossy().into_owned());
        ledger.register_required_scenes(
            &m.project_id,
            &hash,
            bp_str.as_deref(),
            &[m.scene_id],
        )?;
    }

    let mut scenes = Vec::with_capacity(manifests.len());
    for path in manifests {
        scenes.push(run_scene_with_options(
            ledger,
            path,
            diag_out_dir,
            profile,
            None,
            DEFAULT_EXEC_TIMEOUT,
            options,
        )?);
    }

    let passed_count = scenes.iter().filter(|s| s.passed).count();
    let failed_count = scenes.len() - passed_count;
    let cached_pixel_matches = scenes.iter().filter(|s| s.cached_pixel_match).count();
    let all_failed_rules: Vec<String> = scenes
        .iter()
        .flat_map(|s| s.failed_rules.iter().cloned())
        .collect();
    let recommended_model = recommend_model_for_failed_rules(&all_failed_rules);
    Ok(BatchAuditReport {
        passed: failed_count == 0,
        total: scenes.len(),
        passed_count,
        failed_count,
        cached_pixel_matches,
        scenes,
        recommended_model,
    })
}

fn find_final_buffer_path(manifest_or_dir: &Path) -> Result<(DumpManifest, PathBuf, PathBuf)> {
    let mp = resolve_manifest_path(manifest_or_dir);
    let base_dir = mp
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let manifest = DumpManifest::from_file(&mp)?;
    let final_path = manifest
        .frames
        .iter()
        .find_map(|f| f.buffers.resolve_semantic(RqaSemantic::Final, &base_dir))
        .ok_or_else(|| {
            CliError::NotFound(format!(
                "no Final buffer listed in {}",
                mp.display()
            ))
        })?;
    Ok((manifest, base_dir, final_path))
}

pub fn promote_golden(
    ledger: &QaLedger,
    manifest_or_dir: &Path,
    project_override: Option<&str>,
    scene_override: Option<&str>,
) -> Result<GoldenRecord> {
    let (manifest, base_dir, final_path) = find_final_buffer_path(manifest_or_dir)?;
    // Validate the buffer is well-formed before promoting
    let _ = MmapRqaBuffer::open(&final_path)?;
    let resolved_bin = manifest.resolve_binary_path(&base_dir);
    let binary_blake3 =
        resolve_binary_blake3(resolved_bin.as_deref(), manifest.binary_blake3.as_deref())?;
    let final_hash = hash_file_blake3(&final_path)?;
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let record = GoldenRecord {
        project_id: project_override
            .map(ToString::to_string)
            .unwrap_or(manifest.project_id),
        scene_id: scene_override
            .map(ToString::to_string)
            .unwrap_or(manifest.scene_id),
        binary_blake3,
        final_buffer_path: final_path.to_string_lossy().into_owned(),
        final_buffer_blake3: final_hash,
        promoted_at_epoch_s: ts,
    };
    ledger.promote_golden(&record)?;
    Ok(record)
}

pub fn diff_golden(
    ledger: &QaLedger,
    manifest_or_dir: &Path,
    project_override: Option<&str>,
    scene_override: Option<&str>,
    diag_out_dir: Option<&Path>,
) -> Result<GoldenDiffReport> {
    let (manifest, base_dir, current_final_path) = find_final_buffer_path(manifest_or_dir)?;
    let project_id = project_override.unwrap_or(&manifest.project_id);
    let scene_id = scene_override.unwrap_or(&manifest.scene_id);

    let golden_rec = ledger.get_golden(project_id, scene_id)?;
    let golden_buf = MmapRqaBuffer::open(&golden_rec.final_buffer_path)?;
    let current_buf = MmapRqaBuffer::open(&current_final_path)?;

    let safe_scene: String = scene_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let diag_out = diag_out_dir
        .unwrap_or(&base_dir)
        .join(format!("diag_GOLDEN_DIFF_{safe_scene}.png"));
    let report = compare_golden_buffers(&golden_buf, &current_buf, Some(&diag_out))?;
    Ok(report)
}

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

fn file_url_href(path_str: &str) -> String {
    let normalized = path_str.replace('\\', "/");
    let trimmed = normalized.trim_start_matches('/');
    let mut encoded = String::with_capacity(trimmed.len() + 8);
    encoded.push_str("file:///");
    for b in trimmed.bytes() {
        match b {
            b'%' => encoded.push_str("%25"),
            b' ' => encoded.push_str("%20"),
            b'#' => encoded.push_str("%23"),
            b'?' => encoded.push_str("%3F"),
            b'"' => encoded.push_str("%22"),
            b'\'' => encoded.push_str("%27"),
            b'<' => encoded.push_str("%3C"),
            b'>' => encoded.push_str("%3E"),
            _ => encoded.push(b as char),
        }
    }
    encoded
}

pub fn build_gallery(
    ledger: &QaLedger,
    project_id: &str,
    output_html: &Path,
    binary_path_override: Option<&Path>,
) -> Result<GalleryBuildReport> {
    let status = ledger.verify_gallery_gate(project_id, binary_path_override)?;

    let mut rows = String::new();
    for scene in &status.scenes {
        let (badge_class, badge_text) = match &scene.status {
            SceneStatus::Passed => ("pass", "PASSED".to_string()),
            SceneStatus::Waived { reason, waived_by } => (
                "waived",
                format!("WAIVED ({} — {})", html_escape(waived_by), html_escape(reason)),
            ),
            other => ("fail", other.label().to_string()),
        };

        let mut diag_links = String::new();
        for d in &scene.diagnostics {
            let escaped = html_escape(d);
            let href = file_url_href(d);
            diag_links.push_str(&format!(
                "<div><a href=\"{href}\">{escaped}</a></div>"
            ));
        }
        if diag_links.is_empty() {
            diag_links.push_str("<em>None</em>");
        }

        rows.push_str(&format!(
            "<tr><td><strong>{}</strong></td><td><span class=\"badge {}\">{}</span></td><td>{}</td><td>{}</td></tr>\n",
            html_escape(&scene.scene_id),
            badge_class,
            badge_text,
            html_escape(&scene.summary),
            diag_links
        ));
    }

    let html = format!(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>agy-vision QA Gallery — {project}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #111318; color: #e6edf3; margin: 24px; }}
  h1 {{ margin: 0 0 8px 0; font-size: 1.5rem; }}
  .meta {{ color: #8b949e; font-family: monospace; margin-bottom: 20px; }}
  table {{ width: 100%; border-collapse: collapse; background: #161b22; border: 1px solid #30363d; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid #30363d; text-align: left; vertical-align: top; }}
  th {{ background: #1f2630; font-weight: 600; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 4px; font-weight: 600; font-size: 0.85rem; }}
  .pass {{ background: #1b4721; color: #7ee787; }}
  .waived {{ background: #4d3800; color: #f2cc60; }}
  .fail {{ background: #5a1e1e; color: #ff7b72; }}
  a {{ color: #58a6ff; }}
</style>
</head>
<body>
  <h1>agy-vision QA Gallery — {project}</h1>
  <div class="meta">Verified Binary BLAKE3: {hash} | Scenes: {count}</div>
  <table>
    <thead>
      <tr><th>Scene</th><th>Status</th><th>Summary</th><th>Diagnostics</th></tr>
    </thead>
    <tbody>
      {rows}
    </tbody>
  </table>
</body>
</html>
"#,
        project = html_escape(&status.project_id),
        hash = html_escape(&status.binary_blake3),
        count = status.scenes.len(),
        rows = rows
    );

    if let Some(parent) = output_html.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(output_html, html)?;

    Ok(GalleryBuildReport {
        project_id: status.project_id.clone(),
        binary_blake3: status.binary_blake3.clone(),
        output_html: output_html.to_path_buf(),
        scene_count: status.scenes.len(),
        status,
    })
}
