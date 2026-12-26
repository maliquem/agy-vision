use crate::ledger::{GoldenRecord, QaLedger, SceneStatus, SuiteStatus};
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
    DumpManifest, MmapRqaBuffer, RqaSemantic, hash_file_blake3, resolve_binary_blake3,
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DumpAuditReport {
    pub project_id: String,
    pub scene_id: String,
    pub binary_blake3: String,
    pub binary_path: Option<String>,
    pub manifest_path: PathBuf,
    pub profile: AuditProfile,
    pub passed: bool,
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

pub fn check_dump(
    manifest_or_dir: &Path,
    diag_out_dir: Option<&Path>,
    profile: AuditProfile,
) -> Result<DumpAuditReport> {
    let t0 = Instant::now();
    let manifest_path = resolve_manifest_path(manifest_or_dir);
    let base_dir = manifest_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let diag_dir = diag_out_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(|| base_dir.clone());

    let manifest = DumpManifest::from_file(&manifest_path)?;
    let resolved_bin_path = manifest.resolve_binary_path(&base_dir);
    let binary_blake3 =
        resolve_binary_blake3(resolved_bin_path.as_deref(), manifest.binary_blake3.as_deref())?;

    let video = if profile.run_video() {
        Some(audit_manifest(&manifest, &base_dir, &diag_dir)?)
    } else {
        None
    };

    let audio = if profile.run_audio() {
        audit_manifest_audio(&manifest, &base_dir)?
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
        Some(audit_manifest_l10n(&manifest, &base_dir, &diag_dir)?)
    } else if profile.run_l10n() && manifest.l10n.is_some() {
        Some(audit_manifest_l10n(&manifest, &base_dir, &diag_dir)?)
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

    Ok(DumpAuditReport {
        project_id: manifest.project_id,
        scene_id: manifest.scene_id,
        binary_blake3,
        binary_path: resolved_bin_path.map(|p| p.to_string_lossy().into_owned()),
        manifest_path,
        profile,
        passed,
        video,
        audio,
        l10n,
        failed_rules,
        diagnostics,
        recommended_model,
    })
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
    run_scene_with_timeout(
        ledger,
        manifest_or_dir,
        diag_out_dir,
        profile,
        exec_command,
        DEFAULT_EXEC_TIMEOUT,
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
    if let Some(cmd) = exec_command {
        execute_subprocess(cmd, timeout)?;
    }

    let report = check_dump(manifest_or_dir, diag_out_dir, profile)?;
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

    ledger.record_scene_result(
        &report.project_id,
        &report.binary_blake3,
        report.binary_path.as_deref(),
        &report.scene_id,
        report.passed,
        Some(&manifest_str),
        summary,
        report.failed_rules.clone(),
        diag_strings,
    )?;

    Ok(report)
}

pub fn run_batch(
    ledger: &QaLedger,
    manifests: &[PathBuf],
    diag_out_dir: Option<&Path>,
    profile: AuditProfile,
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
        scenes.push(run_scene(ledger, path, diag_out_dir, profile, None)?);
    }

    let passed_count = scenes.iter().filter(|s| s.passed).count();
    let failed_count = scenes.len() - passed_count;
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
