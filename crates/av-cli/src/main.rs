use av_cli::audit::{
    CheckL10nParams, PlanL10nParams, build_gallery, check_dump, diff_golden, plan_l10n,
    promote_golden, run_batch, run_scene,
};
use av_cli::ledger::QaLedger;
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
    /// Run MCP stdio JSON-RPC 2.0 server
    Mcp {
        #[arg(long, value_enum, default_value_t = AuditProfile::Full)]
        profile: AuditProfile,
        #[arg(long, default_value = "qa_ledger.redb")]
        ledger: PathBuf,
    },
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

fn run() -> Result<bool> {
    let cli = Cli::parse();
    match cli.command {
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
        } => {
            let db = QaLedger::open(&ledger)?;
            let report = run_scene(
                &db,
                &manifest,
                out_dir.as_deref(),
                profile,
                exec.as_deref(),
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(report.passed)
        }
        Commands::RunBatch {
            ledger,
            manifests,
            out_dir,
            profile,
        } => {
            let db = QaLedger::open(&ledger)?;
            let report = run_batch(&db, &manifests, out_dir.as_deref(), profile)?;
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
