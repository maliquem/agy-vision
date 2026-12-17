use crate::ledger::{GoldenRecord, QaLedger, SceneStatus, SuiteStatus};
use crate::{AuditProfile, CliError, Result};
use av_audio::{AudioAuditReport, audit_manifest_audio};
use av_format::{
    DumpManifest, MmapRqaBuffer, RqaSemantic, hash_file_blake3, resolve_binary_blake3,
};
use av_video::{GoldenDiffReport, VideoAuditReport, audit_manifest, compare_golden_buffers};
use serde::{Deserialize, Serialize};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const DEFAULT_EXEC_TIMEOUT: Duration = Duration::from_secs(120);
const MAX_CAPTURE_BYTES: usize = 64 * 1024;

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
    pub failed_rules: Vec<String>,
    pub diagnostics: Vec<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchAuditReport {
    pub passed: bool,
    pub total: usize,
    pub passed_count: usize,
    pub failed_count: usize,
    pub scenes: Vec<DumpAuditReport>,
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

    let passed = failed_rules.is_empty();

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
        failed_rules,
        diagnostics,
    })
}

fn drain_pipe_bounded<R: Read>(mut reader: R) -> String {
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

fn kill_process_tree(child: &mut Child) {
    #[cfg(windows)]
    {
        let pid = child.id().to_string();
        let _ = Command::new("taskkill")
            .args(["/F", "/T", "/PID", &pid])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn format_output_snippet(stderr: &str, stdout: &str) -> String {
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
    Ok(BatchAuditReport {
        passed: failed_count == 0,
        total: scenes.len(),
        passed_count,
        failed_count,
        scenes,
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
