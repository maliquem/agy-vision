use av_cli::audit::{
    build_gallery, check_dump, diff_golden, promote_golden, run_batch, run_scene,
};
use av_cli::ledger::QaLedger;
use av_cli::{AuditProfile, Result, mcp};
use clap::{Parser, Subcommand};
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
    /// Run MCP stdio JSON-RPC 2.0 server
    Mcp {
        #[arg(long, value_enum, default_value_t = AuditProfile::Full)]
        profile: AuditProfile,
        #[arg(long, default_value = "qa_ledger.redb")]
        ledger: PathBuf,
    },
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
