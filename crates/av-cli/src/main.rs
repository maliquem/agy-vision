use av_cli::audit::{
    CaptureHtmlParams, CheckL10nParams, DEFAULT_EXEC_TIMEOUT, HtmlViewportVariant, PlanL10nParams,
    RunSceneOptions, SetupOcrParams, build_gallery, capture_html, check_dump, diff_golden,
    plan_l10n, promote_golden, run_batch_with_options, run_scene_with_options, setup_ocr,
};
use av_cli::ledger::QaLedger;
use av_cli::verify::{MaxTokensMode, VerifyProfile, VerifyVisualParams, verify_visual};
use av_cli::{AuditProfile, CliError, Result, mcp};
use clap::{Args, Parser, Subcommand};
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Debug, Parser)]
#[command(name = "agy-vision", version, about = "Deterministic visual & audio QA engine + MCP server")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Flagship closed-loop visual QA entry point (PNG/RQABUF/HTML/manifest/dir + BLAKE3 cache)
    VerifyVisual(Box<VerifyVisualArgs>),
    /// Stateless check of a single dump manifest (video + audio)
    CheckDump {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        out_dir: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = AuditProfile::Full)]
        profile: AuditProfile,
    },
    /// Show suite status from qa_ledger.redb (revalidates binary BLAKE3 on disk)
    SuiteStatus {
        #[arg(long, default_value = "qa_ledger.redb")]
        ledger: PathBuf,
        #[arg(long)]
        project: String,
        #[arg(long)]
        binary_path: Option<PathBuf>,
    },
    /// Run QA on a scene dump and update qa_ledger.redb
    RunScene {
        #[arg(long, default_value = "qa_ledger.redb")]
        ledger: PathBuf,
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        out_dir: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = AuditProfile::Full)]
        profile: AuditProfile,
        #[arg(long, num_args = 1..)]
        exec: Option<Vec<String>>,
        /// Bypass per-scene pixel-hash PASS cache and run full audit
        #[arg(long)]
        no_cache: bool,
        /// Force full verification (alias for --no-cache)
        #[arg(long)]
        force: bool,
    },
    /// Run QA on multiple scene manifests and update qa_ledger.redb
    RunBatch {
        #[arg(long, default_value = "qa_ledger.redb")]
        ledger: PathBuf,
        #[arg(long = "manifest", required = true)]
        manifests: Vec<PathBuf>,
        #[arg(long)]
        out_dir: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = AuditProfile::Full)]
        profile: AuditProfile,
        /// Bypass per-scene pixel-hash PASS cache and run full audit
        #[arg(long)]
        no_cache: bool,
        /// Force full verification (alias for --no-cache)
        #[arg(long)]
        force: bool,
    },
    /// Compare a scene dump Final buffer against its promoted golden
    DiffGolden {
        #[arg(long, default_value = "qa_ledger.redb")]
        ledger: PathBuf,
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        project: Option<String>,
        #[arg(long)]
        scene: Option<String>,
        #[arg(long)]
        out_dir: Option<PathBuf>,
    },
    /// Promote a scene dump Final buffer as golden reference
    PromoteGolden {
        #[arg(long, default_value = "qa_ledger.redb")]
        ledger: PathBuf,
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        project: Option<String>,
        #[arg(long)]
        scene: Option<String>,
    },
    /// Enforce FSM gate and build gallery.html
    BuildGallery {
        #[arg(long, default_value = "qa_ledger.redb")]
        ledger: PathBuf,
        #[arg(long)]
        project: String,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        binary_path: Option<PathBuf>,
    },
    /// Grant an explicit waiver for a Failed scene (forbidden for Stale/Pending)
    WaiveScene {
        #[arg(long, default_value = "qa_ledger.redb")]
        ledger: PathBuf,
        #[arg(long)]
        project: String,
        #[arg(long)]
        scene: String,
        #[arg(long)]
        reason: String,
        #[arg(long, default_value = "user")]
        waived_by: String,
    },
    /// Stateless localization QA check on a manifest or .png/.rqabuf image
    CheckL10n(Box<CheckL10nArgs>),
    /// Generate anti-shortcut localization QA sampling plan from gametrans prepared JSON
    PlanL10n {
        #[arg(long, default_value = "qa_ledger.redb")]
        ledger: PathBuf,
        #[arg(long)]
        project: String,
        #[arg(long)]
        prepared_json: Option<PathBuf>,
        #[arg(long)]
        gametrans_dir: Option<PathBuf>,
        #[arg(long, default_value = "pt-BR")]
        target_lang: String,
        #[arg(long)]
        binary_path: Option<PathBuf>,
        #[arg(long)]
        binary_blake3: Option<String>,
        #[arg(long)]
        out_dir: Option<PathBuf>,
        #[arg(long, default_value_t = 24)]
        max_samples: usize,
        #[arg(long)]
        no_register: bool,
    },
    /// Probe dynamic PaddleOCR ONNX / onnxruntime.dll / CLI fallback status
    OcrStatus {
        #[arg(long)]
        ocr_models_dir: Option<PathBuf>,
    },
    /// Prepare, stage, or download PaddleOCR v4 ONNX models into the canonical directory
    SetupOcr {
        #[arg(long)]
        ocr_models_dir: Option<PathBuf>,
        #[arg(long)]
        from_dir: Option<PathBuf>,
        #[arg(long)]
        download: bool,
        #[arg(long)]
        force: bool,
        #[arg(long)]
        det_url: Option<String>,
        #[arg(long)]
        rec_url: Option<String>,
        #[arg(long)]
        dict_url: Option<String>,
        #[arg(long)]
        japan_rec_url: Option<String>,
        #[arg(long)]
        japan_dict_url: Option<String>,
        #[arg(long)]
        ort_url: Option<String>,
    },
    /// Headlessly render a local .html file without stealing desktop focus and audit PNG(s)
    CaptureHtml(Box<CaptureHtmlArgs>),
    /// Run MCP stdio JSON-RPC 2.0 server
    Mcp {
        #[arg(long, value_enum, default_value_t = AuditProfile::Full)]
        profile: AuditProfile,
        #[arg(long, default_value = "qa_ledger.redb")]
        ledger: PathBuf,
    },
}

#[derive(Debug, Args)]
struct VerifyVisualArgs {
    #[arg(long = "target", alias = "targets", short = 't', num_args = 1..)]
    target_flags: Vec<PathBuf>,
    #[arg(value_name = "TARGETS")]
    positional_targets: Vec<PathBuf>,
    #[arg(long = "before", alias = "before-targets", num_args = 1..)]
    before_targets: Vec<PathBuf>,
    #[arg(long, value_enum, default_value_t = VerifyProfile::Auto)]
    profile: VerifyProfile,
    #[arg(long)]
    loop_id: Option<String>,
    #[arg(long)]
    project: Option<String>,
    #[arg(long, default_value_t = 4)]
    max_iterations: u32,
    #[arg(long, default_value = "qa_ledger.redb")]
    ledger: PathBuf,
    #[arg(long)]
    out_dir: Option<PathBuf>,
    #[arg(long, value_enum, default_value_t = MaxTokensMode::Compact)]
    max_tokens_mode: MaxTokensMode,
    #[arg(long, default_value = "both")]
    color_scheme: String,
    #[arg(long, default_value_t = 1440)]
    width: u32,
    #[arg(long, default_value_t = 900)]
    height: u32,
    #[arg(long)]
    query: Option<String>,
    #[arg(long)]
    browser_bin: Option<PathBuf>,
    #[arg(long)]
    target_lang: Option<String>,
    #[arg(long)]
    expected_text: Option<String>,
    /// Bypass BLAKE3 pixel/content cache and run full verification
    #[arg(long)]
    no_cache: bool,
    /// Force full verification (alias for --no-cache)
    #[arg(long)]
    force: bool,
}

#[derive(Debug, Args)]
struct CheckL10nArgs {
    #[arg(long)]
    manifest: Option<PathBuf>,
    #[arg(long)]
    image: Option<PathBuf>,
    #[arg(long)]
    target_lang: Option<String>,
    #[arg(long)]
    source_lang: Option<String>,
    #[arg(long)]
    prepared_json: Option<PathBuf>,
    #[arg(long)]
    scene_id: Option<String>,
    #[arg(long)]
    line_id: Option<String>,
    #[arg(long, default_value_t = 0)]
    page_index: u32,
    #[arg(long)]
    expected_text: Option<String>,
    #[arg(long)]
    source_text: Option<String>,
    #[arg(long, value_delimiter = ',', num_args = 1..=4)]
    roi: Option<Vec<u32>>,
    #[arg(long, default_value_t = 2)]
    border_inset_px: u32,
    #[arg(long)]
    role: Option<String>,
    #[arg(long)]
    alpha_mode: Option<String>,
    #[arg(long)]
    reference_untranslated: Option<PathBuf>,
    #[arg(long)]
    font_atlas: Option<PathBuf>,
    #[arg(long)]
    font_widths: Option<PathBuf>,
    #[arg(long = "source-glyph-sheet")]
    source_glyph_sheets: Vec<PathBuf>,
    #[arg(long)]
    fmv_manifest: Option<PathBuf>,
    #[arg(long)]
    audio_wav: Option<PathBuf>,
    #[arg(long)]
    audio_time_ms: Option<u64>,
    #[arg(long)]
    allow_eastern: Option<String>,
    #[arg(long)]
    no_paddle_ocr: bool,
    #[arg(long)]
    ocr_models_dir: Option<PathBuf>,
    #[arg(long)]
    out_dir: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct CaptureHtmlArgs {
    #[arg(long)]
    html_path: PathBuf,
    #[arg(long)]
    out_dir: Option<PathBuf>,
    #[arg(long, default_value_t = 1440)]
    width: u32,
    #[arg(long, default_value_t = 900)]
    height: u32,
    #[arg(long, default_value = "dark")]
    color_scheme: String,
    #[arg(long)]
    query: Option<String>,
    #[arg(long)]
    variants_json: Option<String>,
    #[arg(long, default_value_t = 1500)]
    virtual_time_ms: u32,
    #[arg(long, default_value_t = 25_000)]
    timeout_ms: u64,
    #[arg(long)]
    browser_bin: Option<PathBuf>,
    #[arg(long)]
    check_l10n: bool,
    #[arg(long)]
    target_lang: Option<String>,
    #[arg(long)]
    source_lang: Option<String>,
    #[arg(long)]
    expected_text: Option<String>,
    #[arg(long, value_delimiter = ',', num_args = 1..=4)]
    roi: Option<Vec<u32>>,
    #[arg(long)]
    no_dom: bool,
}

fn run() -> Result<bool> {
    let cli = Cli::parse();
    match cli.command {
        Commands::VerifyVisual(args) => {
            let a = *args;
            let mut targets = a.target_flags;
            targets.extend(a.positional_targets);
            let db = QaLedger::open(&a.ledger)?;
            let params = VerifyVisualParams {
                targets,
                before_targets: a.before_targets,
                profile: a.profile,
                loop_id: a.loop_id,
                project_id: a.project,
                max_iterations: a.max_iterations,
                out_dir: a.out_dir,
                max_tokens_mode: a.max_tokens_mode,
                ledger_path: Some(a.ledger),
                color_scheme: a.color_scheme,
                width: a.width,
                height: a.height,
                query: a.query,
                browser_bin: a.browser_bin,
                target_lang: a.target_lang,
                expected_text: a.expected_text,
                no_cache: a.no_cache,
                force: a.force,
            };
            let report = verify_visual(Some(&db), &params)?;
            if a.max_tokens_mode == MaxTokensMode::Verbose {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!("{}", serde_json::to_string(&report.to_compact_json())?);
            }
            Ok(report.passed)
        }
        Commands::CheckDump {
            manifest,
            out_dir,
            profile,
        } => {
            let report = check_dump(&manifest, out_dir.as_deref(), profile)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(report.passed)
        }
        Commands::SuiteStatus {
            ledger,
            project,
            binary_path,
        } => {
            let db = QaLedger::open(&ledger)?;
            let status = db.suite_status(&project, binary_path.as_deref())?;
            println!("{}", serde_json::to_string_pretty(&status)?);
            Ok(status.ready_for_gallery)
        }
        Commands::RunScene {
            ledger,
            manifest,
            out_dir,
            profile,
            exec,
            no_cache,
            force,
        } => {
            let db = QaLedger::open(&ledger)?;
            let report = run_scene_with_options(
                &db,
                &manifest,
                out_dir.as_deref(),
                profile,
                exec.as_deref(),
                DEFAULT_EXEC_TIMEOUT,
                &RunSceneOptions { no_cache, force },
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(report.passed)
        }
        Commands::RunBatch {
            ledger,
            manifests,
            out_dir,
            profile,
            no_cache,
            force,
        } => {
            let db = QaLedger::open(&ledger)?;
            let report = run_batch_with_options(
                &db,
                &manifests,
                out_dir.as_deref(),
                profile,
                &RunSceneOptions { no_cache, force },
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(report.passed)
        }
        Commands::DiffGolden {
            ledger,
            manifest,
            project,
            scene,
            out_dir,
        } => {
            let db = QaLedger::open(&ledger)?;
            let report = diff_golden(
                &db,
                &manifest,
                project.as_deref(),
                scene.as_deref(),
                out_dir.as_deref(),
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(report.passed)
        }
        Commands::PromoteGolden {
            ledger,
            manifest,
            project,
            scene,
        } => {
            let db = QaLedger::open(&ledger)?;
            let rec = promote_golden(&db, &manifest, project.as_deref(), scene.as_deref())?;
            println!("{}", serde_json::to_string_pretty(&rec)?);
            Ok(true)
        }
        Commands::BuildGallery {
            ledger,
            project,
            output,
            binary_path,
        } => {
            let db = QaLedger::open(&ledger)?;
            let rep = build_gallery(&db, &project, &output, binary_path.as_deref())?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
            Ok(true)
        }
        Commands::WaiveScene {
            ledger,
            project,
            scene,
            reason,
            waived_by,
        } => {
            let db = QaLedger::open(&ledger)?;
            let rec = db.waive_scene(&project, &scene, &reason, &waived_by)?;
            println!("{}", serde_json::to_string_pretty(&rec)?);
            Ok(true)
        }
        Commands::CheckL10n(args) => {
            let a = *args;
            let parsed_roi = match a.roi {
                Some(v) if v.len() == 4 => Some([v[0], v[1], v[2], v[3]]),
                Some(v) => {
                    return Err(CliError::InvalidArgument(format!(
                        "--roi expects 4 integers (x,y,w,h), got {}",
                        v.len()
                    )));
                }
                None => None,
            };
            let params = CheckL10nParams {
                manifest_path: a.manifest,
                image_path: a.image,
                image_paths: Vec::new(),
                target_lang: a.target_lang,
                source_lang: a.source_lang,
                prepared_json_path: a.prepared_json,
                scene_id: a.scene_id,
                line_id: a.line_id,
                page_index: a.page_index,
                expected_text: a.expected_text,
                source_text: a.source_text,
                roi: parsed_roi,
                border_inset_px: a.border_inset_px,
                role: a.role,
                platform_alpha_mode: a.alpha_mode,
                reference_untranslated_path: a.reference_untranslated,
                font_atlas_path: a.font_atlas,
                font_widths_path: a.font_widths,
                source_glyph_sheets: a.source_glyph_sheets,
                fmv_manifest_path: a.fmv_manifest,
                audio_wav_path: a.audio_wav,
                audio_time_ms: a.audio_time_ms,
                allow_eastern_chars: a
                    .allow_eastern
                    .map(|s| s.chars().collect())
                    .unwrap_or_default(),
                enable_paddle_ocr: !a.no_paddle_ocr,
                ocr_models_dir: a.ocr_models_dir,
                diag_out_dir: a.out_dir,
            };
            let (passed, val) = av_cli::audit::check_l10n_json(&params)?;
            println!("{}", serde_json::to_string_pretty(&val)?);
            Ok(passed)
        }
        Commands::PlanL10n {
            ledger,
            project,
            prepared_json,
            gametrans_dir,
            target_lang,
            binary_path,
            binary_blake3,
            out_dir,
            max_samples,
            no_register,
        } => {
            let db = if no_register {
                None
            } else {
                Some(QaLedger::open(&ledger)?)
            };
            let params = PlanL10nParams {
                project_id: project,
                prepared_json_path: prepared_json,
                gametrans_dir,
                target_lang,
                binary_path,
                binary_blake3,
                out_dir,
                max_samples,
                register_in_ledger: !no_register,
            };
            let plan = plan_l10n(db.as_ref(), &params)?;
            println!("{}", serde_json::to_string_pretty(&plan)?);
            Ok(true)
        }
        Commands::OcrStatus { ocr_models_dir } => {
            let val = av_cli::audit::ocr_status_json(ocr_models_dir.as_deref())?;
            println!("{}", serde_json::to_string_pretty(&val)?);
            Ok(true)
        }
        Commands::SetupOcr {
            ocr_models_dir,
            from_dir,
            download,
            force,
            det_url,
            rec_url,
            dict_url,
            japan_rec_url,
            japan_dict_url,
            ort_url,
        } => {
            let report = setup_ocr(&SetupOcrParams {
                ocr_models_dir,
                from_dir,
                download,
                force,
                det_url,
                rec_url,
                dict_url,
                japan_rec_url,
                japan_dict_url,
                ort_url,
            })?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(true)
        }
        Commands::CaptureHtml(args) => {
            let a = *args;
            let parsed_roi = match a.roi {
                Some(v) if v.len() == 4 => Some([v[0], v[1], v[2], v[3]]),
                Some(v) => {
                    return Err(CliError::InvalidArgument(format!(
                        "--roi expects 4 integers (x,y,w,h), got {}",
                        v.len()
                    )));
                }
                None => None,
            };
            let variants: Vec<HtmlViewportVariant> = match a.variants_json {
                Some(ref raw) => serde_json::from_str(raw).map_err(|e| {
                    CliError::InvalidArgument(format!("invalid --variants-json: {e}"))
                })?,
                None => Vec::new(),
            };
            let report = capture_html(&CaptureHtmlParams {
                html_path: a.html_path,
                out_dir: a.out_dir,
                width: a.width,
                height: a.height,
                color_scheme: a.color_scheme,
                query: a.query,
                variants,
                virtual_time_ms: a.virtual_time_ms,
                timeout_ms: a.timeout_ms,
                browser_bin: a.browser_bin,
                check_l10n: a.check_l10n,
                target_lang: a.target_lang,
                source_lang: a.source_lang,
                expected_text: a.expected_text,
                roi: parsed_roi,
                check_dom: !a.no_dom,
            })?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(report.passed)
        }
        Commands::Mcp { profile, ledger } => {
            mcp::run_stdio(profile, &ledger)?;
            Ok(true)
        }
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(2),
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
