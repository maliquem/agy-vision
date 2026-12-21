use crate::audit::{drain_pipe_bounded, format_output_snippet};
use crate::{CliError, Result};
use av_l10n::{PaddleDynamicStatus, default_ocr_models_dir, probe_paddle_dynamic, validate_ort_dll};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const DEFAULT_PPOCR_DET_URL: &str =
    "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx";
const DEFAULT_PPOCR_REC_URL: &str =
    "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx";
const DEFAULT_PPOCR_DICT_URL: &str =
    "https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/main/ppocr/utils/ppocr_keys_v1.txt";

const HEADER_PEEK_BYTES: usize = 512;
const MAX_DICT_READ_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SetupOcrParams {
    #[serde(default)]
    pub ocr_models_dir: Option<PathBuf>,
    #[serde(default)]
    pub from_dir: Option<PathBuf>,
    #[serde(default)]
    pub download: bool,
    #[serde(default)]
    pub force: bool,
    #[serde(default)]
    pub det_url: Option<String>,
    #[serde(default)]
    pub rec_url: Option<String>,
    #[serde(default)]
    pub dict_url: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrFileStatus {
    pub name: String,
    pub present: bool,
    pub size_bytes: u64,
    pub valid: bool,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SetupOcrReport {
    pub target_dir: PathBuf,
    pub created_dir: bool,
    pub staged_files: Vec<String>,
    pub downloaded_files: Vec<String>,
    pub files_status: Vec<OcrFileStatus>,
    pub status: PaddleDynamicStatus,
    pub ready: bool,
    pub instructions: String,
}

struct TempDownloadGuard(PathBuf);

impl Drop for TempDownloadGuard {
    fn drop(&mut self) {
        if self.0.exists() {
            let _ = std::fs::remove_file(&self.0);
        }
    }
}

fn non_empty_opt(opt: Option<&str>) -> Option<String> {
    opt.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
}

fn non_empty_env(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn resolve_target_dir(override_dir: Option<&Path>) -> Result<PathBuf> {
    if let Some(dir) = override_dir
        && !dir.as_os_str().is_empty()
    {
        return Ok(dir.to_path_buf());
    }
    if let Some(env_dir) = non_empty_env("AGY_VISION_OCR_MODELS_DIR") {
        return Ok(PathBuf::from(env_dir));
    }
    default_ocr_models_dir().ok_or_else(|| {
        CliError::InvalidArgument(
            "unable to determine default OCR models directory; pass --ocr-models-dir".into(),
        )
    })
}

fn resolve_download_url(override_url: Option<&str>, env_name: &str, default_url: &str) -> String {
    non_empty_opt(override_url)
        .or_else(|| non_empty_env(env_name))
        .unwrap_or_else(|| default_url.to_string())
}

fn looks_like_html(bytes: &[u8]) -> bool {
    let text = String::from_utf8_lossy(bytes);
    let lower = text.trim_start().to_ascii_lowercase();
    lower.starts_with("<!doctype")
        || lower.starts_with("<html")
        || lower.starts_with("<head")
        || lower.starts_with("404:")
}

fn read_head(path: &Path, limit: usize) -> std::io::Result<Vec<u8>> {
    let mut file = File::open(path)?;
    let mut buf = vec![0u8; limit];
    let n = file.read(&mut buf)?;
    buf.truncate(n);
    Ok(buf)
}

fn stat_non_empty_file(path: &Path, empty_msg: &str) -> std::result::Result<u64, (bool, u64, String)> {
    if !path.is_file() {
        return Err((false, 0, "file not found".into()));
    }
    let size = std::fs::metadata(path)
        .map(|m| m.len())
        .map_err(|e| (false, 0, format!("failed to stat file: {e}")))?;
    if size == 0 {
        return Err((false, 0, empty_msg.into()));
    }
    Ok(size)
}

fn validate_onnx_file(path: &Path) -> (bool, u64, String) {
    let size = match stat_non_empty_file(path, "ONNX file is empty (0 bytes)") {
        Ok(s) => s,
        Err(res) => return res,
    };
    match read_head(path, HEADER_PEEK_BYTES) {
        Ok(head) if looks_like_html(&head) => (
            false,
            size,
            "file appears to be an HTML error page instead of an ONNX binary".into(),
        ),
        Ok(_) => (true, size, format!("valid non-empty ONNX binary ({size} bytes)")),
        Err(e) => (false, size, format!("failed to read ONNX header: {e}")),
    }
}

fn validate_dict_file(path: &Path) -> (bool, u64, String) {
    let size = match stat_non_empty_file(path, "dictionary file is empty (0 bytes)") {
        Ok(s) => s,
        Err(res) => return res,
    };
    if size <= 16 {
        return (
            false,
            size,
            format!("dictionary file too small ({size} bytes, expected > 16 bytes)"),
        );
    }
    if size > MAX_DICT_READ_BYTES as u64 {
        return (
            false,
            size,
            format!("dictionary file unexpectedly large ({size} bytes)"),
        );
    }
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) => return (false, size, format!("failed to read dictionary file: {e}")),
    };
    if looks_like_html(&bytes[..bytes.len().min(HEADER_PEEK_BYTES)]) {
        return (
            false,
            size,
            "dictionary file appears to be an HTML error page".into(),
        );
    }
    let text = String::from_utf8_lossy(&bytes);
    let line_count = text.lines().filter(|l| !l.trim().is_empty()).count();
    if line_count < 10 {
        return (
            false,
            size,
            format!("dictionary has only {line_count} non-empty lines (expected >= 10)"),
        );
    }
    (
        true,
        size,
        format!("valid dictionary ({size} bytes, {line_count} entries)"),
    )
}

fn validate_dll_file(path: &Path) -> (bool, u64, String) {
    let size = match stat_non_empty_file(path, "onnxruntime.dll is empty (0 bytes)") {
        Ok(s) => s,
        Err(res) => return res,
    };
    if validate_ort_dll(path) {
        (
            true,
            size,
            format!("valid onnxruntime.dll exporting OrtGetApiBase ({size} bytes)"),
        )
    } else {
        (
            false,
            size,
            format!("invalid onnxruntime.dll ({size} bytes; OrtGetApiBase not found)"),
        )
    }
}

fn validate_canonical_file(target_dir: &Path, name: &str) -> OcrFileStatus {
    let path = target_dir.join(name);
    let present = path.is_file();
    let (valid, size_bytes, detail) = match name {
        "det.onnx" | "rec.onnx" => validate_onnx_file(&path),
        "ppocr_keys_v1.txt" => validate_dict_file(&path),
        "onnxruntime.dll" => validate_dll_file(&path),
        _ => (false, 0, "unknown asset".into()),
    };
    OcrFileStatus {
        name: name.to_string(),
        present,
        size_bytes,
        valid,
        detail,
    }
}

fn list_sorted_files(dir: &Path) -> Result<Vec<(String, PathBuf)>> {
    let mut entries = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_file()
            && let Some(name) = path.file_name().and_then(|n| n.to_str())
        {
            entries.push((name.to_string(), path));
        }
    }
    entries.sort_by(|a, b| a.0.to_ascii_lowercase().cmp(&b.0.to_ascii_lowercase()));
    Ok(entries)
}

fn find_matching_source<'a>(
    files: &'a [(String, PathBuf)],
    canonical_name: &str,
) -> Option<&'a Path> {
    let find_exact = |name: &str| {
        files
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, p)| p.as_path())
    };
    match canonical_name {
        "det.onnx" => find_exact("det.onnx")
            .or_else(|| find_exact("ch_PP-OCRv4_det_infer.onnx"))
            .or_else(|| {
                files
                    .iter()
                    .find(|(n, _)| {
                        let l = n.to_ascii_lowercase();
                        l.ends_with(".onnx") && l.contains("det")
                    })
                    .map(|(_, p)| p.as_path())
            }),
        "rec.onnx" => find_exact("rec.onnx")
            .or_else(|| find_exact("ch_PP-OCRv4_rec_infer.onnx"))
            .or_else(|| find_exact("japan_PP-OCRv4_rec_infer.onnx"))
            .or_else(|| {
                files
                    .iter()
                    .find(|(n, _)| {
                        let l = n.to_ascii_lowercase();
                        l.ends_with(".onnx") && l.contains("rec")
                    })
                    .map(|(_, p)| p.as_path())
            }),
        "ppocr_keys_v1.txt" => find_exact("ppocr_keys_v1.txt")
            .or_else(|| find_exact("japan_dict.txt"))
            .or_else(|| {
                files
                    .iter()
                    .find(|(n, _)| {
                        let l = n.to_ascii_lowercase();
                        l.ends_with(".txt") && (l.contains("keys") || l.contains("dict"))
                    })
                    .map(|(_, p)| p.as_path())
            }),
        "onnxruntime.dll" => find_exact("onnxruntime.dll"),
        _ => None,
    }
}

fn is_same_file(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => a == b,
    }
}

fn stage_from_dir(from_dir: &Path, target_dir: &Path, force: bool) -> Result<Vec<String>> {
    if !from_dir.is_dir() {
        return Err(CliError::NotFound(format!(
            "from_dir '{}' does not exist or is not a directory",
            from_dir.display()
        )));
    }
    let files = list_sorted_files(from_dir)?;
    let mut staged = Vec::new();
    for canonical in ["det.onnx", "rec.onnx", "ppocr_keys_v1.txt", "onnxruntime.dll"] {
        let Some(src) = find_matching_source(&files, canonical) else {
            continue;
        };
        let dst = target_dir.join(canonical);
        let existing_valid = validate_canonical_file(target_dir, canonical).valid;
        if dst.exists() && existing_valid && !force {
            continue;
        }
        if is_same_file(src, &dst) {
            continue;
        }
        std::fs::copy(src, &dst)?;
        staged.push(canonical.to_string());
    }
    Ok(staged)
}

fn download_with_curl(url: &str, target_dir: &Path, canonical_name: &str) -> Result<()> {
    let trimmed_url = url.trim();
    let lower_url = trimmed_url.to_ascii_lowercase();
    if !lower_url.starts_with("https://") && !lower_url.starts_with("http://") {
        return Err(CliError::InvalidArgument(format!(
            "download URL for '{canonical_name}' must use http:// or https:// scheme, got '{trimmed_url}'"
        )));
    }

    let tmp_name = format!(".tmp_{canonical_name}_{}", std::process::id());
    let tmp_path = target_dir.join(tmp_name);
    let _guard = TempDownloadGuard(tmp_path.clone());

    #[cfg(windows)]
    let curl_bin = "curl.exe";
    #[cfg(not(windows))]
    let curl_bin = "curl";

    let mut cmd = Command::new(curl_bin);
    cmd.args([
        "--fail",
        "--silent",
        "--show-error",
        "--location",
        "--max-time",
        "120",
        "-o",
    ])
    .arg(&tmp_path)
    .arg("--")
    .arg(trimmed_url)
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());

    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = cmd.spawn().map_err(|e| {
        CliError::CommandFailed(format!("failed to invoke '{curl_bin}' for '{url}': {e}"))
    })?;
    let out_h = child
        .stdout
        .take()
        .map(|s| std::thread::spawn(move || drain_pipe_bounded(s)));
    let err_h = child
        .stderr
        .take()
        .map(|s| std::thread::spawn(move || drain_pipe_bounded(s)));
    let status = child.wait()?;
    let stdout = out_h.and_then(|h| h.join().ok()).unwrap_or_default();
    let stderr = err_h.and_then(|h| h.join().ok()).unwrap_or_default();

    if !status.success() {
        let detail = format_output_snippet(&stderr, &stdout);
        return Err(CliError::CommandFailed(format!(
            "'{curl_bin}' failed for '{url}' with status {status}{detail}"
        )));
    }

    let (valid, _, reason) = match canonical_name {
        "det.onnx" | "rec.onnx" => validate_onnx_file(&tmp_path),
        "ppocr_keys_v1.txt" => validate_dict_file(&tmp_path),
        _ => (false, 0, "unsupported download target".into()),
    };
    if !valid {
        return Err(CliError::CommandFailed(format!(
            "downloaded '{canonical_name}' from '{url}' failed validation: {reason}"
        )));
    }

    let dst = target_dir.join(canonical_name);
    if dst.exists() {
        let _ = std::fs::remove_file(&dst);
    }
    std::fs::rename(&tmp_path, &dst)?;
    Ok(())
}

fn build_instructions(
    target_dir: &Path,
    files_status: &[OcrFileStatus],
    status: &PaddleDynamicStatus,
    ready: bool,
) -> String {
    if ready {
        return format!(
            "PaddleOCR dynamic runtime is ready in '{}' (mode: {}).",
            target_dir.display(),
            status.mode
        );
    }

    let missing_or_invalid: Vec<String> = files_status
        .iter()
        .filter(|f| !f.valid)
        .map(|f| format!("{} ({})", f.name, f.detail))
        .collect();
    let mut parts = vec![format!(
        "OCR runtime is not ready in '{}'. Missing/invalid: {}.",
        target_dir.display(),
        missing_or_invalid.join("; ")
    )];

    let needs_models = files_status
        .iter()
        .any(|f| f.name != "onnxruntime.dll" && !f.valid);
    if needs_models {
        parts.push(format!(
            "Stage local PP-OCRv4 ONNX files with `agy-vision setup-ocr --from-dir <folder> --ocr-models-dir \"{}\"` or fetch them with `--download`.",
            target_dir.display()
        ));
    }
    if !status.ort_dll_valid {
        parts.push(format!(
            "Place a valid `onnxruntime.dll` (Microsoft ONNX Runtime C API) inside '{}' or set ORT_DYLIB_PATH.",
            target_dir.display()
        ));
    }
    parts.join(" ")
}

/// Prepares, stages, optionally downloads, and validates the PaddleOCR v4 ONNX directory.
pub fn setup_ocr(params: &SetupOcrParams) -> Result<SetupOcrReport> {
    let target_dir = resolve_target_dir(params.ocr_models_dir.as_deref())?;
    let created_dir = if !target_dir.exists() {
        std::fs::create_dir_all(&target_dir)?;
        true
    } else {
        false
    };

    let staged_files = if let Some(ref src_dir) = params.from_dir {
        stage_from_dir(src_dir, &target_dir, params.force)?
    } else {
        Vec::new()
    };

    let mut downloaded_files = Vec::new();
    if params.download {
        let det_url = resolve_download_url(
            params.det_url.as_deref(),
            "AGY_VISION_PPOCR_DET_URL",
            DEFAULT_PPOCR_DET_URL,
        );
        let rec_url = resolve_download_url(
            params.rec_url.as_deref(),
            "AGY_VISION_PPOCR_REC_URL",
            DEFAULT_PPOCR_REC_URL,
        );
        let dict_url = resolve_download_url(
            params.dict_url.as_deref(),
            "AGY_VISION_PPOCR_DICT_URL",
            DEFAULT_PPOCR_DICT_URL,
        );

        for (name, url) in [
            ("det.onnx", det_url.as_str()),
            ("rec.onnx", rec_url.as_str()),
            ("ppocr_keys_v1.txt", dict_url.as_str()),
        ] {
            let current = validate_canonical_file(&target_dir, name);
            if params.force || !current.valid {
                download_with_curl(url, &target_dir, name)?;
                downloaded_files.push(name.to_string());
            }
        }
    }

    let files_status = [
        "det.onnx",
        "rec.onnx",
        "ppocr_keys_v1.txt",
        "onnxruntime.dll",
    ]
    .iter()
    .map(|name| validate_canonical_file(&target_dir, name))
    .collect::<Vec<_>>();

    let status = probe_paddle_dynamic(Some(&target_dir));
    let is_valid = |name: &str| {
        files_status
            .iter()
            .find(|f| f.name == name)
            .is_some_and(|f| f.valid)
    };
    let det_ok = files_status
        .iter()
        .find(|f| f.name == "det.onnx")
        .is_none_or(|f| !f.present || f.valid);
    let ready = status.ready && is_valid("rec.onnx") && is_valid("ppocr_keys_v1.txt") && det_ok;
    let instructions = build_instructions(&target_dir, &files_status, &status, ready);

    Ok(SetupOcrReport {
        target_dir,
        created_dir,
        staged_files,
        downloaded_files,
        files_status,
        status,
        ready,
        instructions,
    })
}
