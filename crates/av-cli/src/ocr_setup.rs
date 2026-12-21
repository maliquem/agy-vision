use crate::audit::{drain_pipe_bounded, format_output_snippet};
use crate::{CliError, Result};
use av_l10n::{
    PaddleDynamicStatus, REQUIRED_ORT_API_VERSION, default_ocr_models_dir, inspect_ort_dll,
    probe_paddle_dynamic,
};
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
const DEFAULT_PPOCR_JAPAN_REC_URL: &str =
    "https://huggingface.co/breezedeus/cnocr-ppocr-japan_PP-OCRv3/resolve/main/japan_PP-OCRv3_rec_infer.onnx";
const DEFAULT_PPOCR_JAPAN_DICT_URL: &str =
    "https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/main/ppocr/utils/dict/japan_dict.txt";
#[cfg(all(windows, target_arch = "x86_64"))]
const DEFAULT_ORT_WIN_X64_ZIP_URL: &str =
    "https://github.com/microsoft/onnxruntime/releases/download/v1.22.0/onnxruntime-win-x64-1.22.0.zip";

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
    #[serde(default)]
    pub japan_rec_url: Option<String>,
    #[serde(default)]
    pub japan_dict_url: Option<String>,
    #[serde(default)]
    pub ort_url: Option<String>,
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

fn resolve_ort_download_url(override_url: Option<&str>) -> Option<String> {
    if let Some(url) = non_empty_opt(override_url).or_else(|| non_empty_env("AGY_VISION_ORT_URL")) {
        return Some(url);
    }
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        Some(DEFAULT_ORT_WIN_X64_ZIP_URL.to_string())
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        None
    }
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
    match inspect_ort_dll(path) {
        Ok(ver) => (
            true,
            size,
            format!("valid onnxruntime.dll v{ver} ({size} bytes)"),
        ),
        Err(reason) => (
            false,
            size,
            format!("invalid onnxruntime.dll ({size} bytes; {reason})"),
        ),
    }
}

fn validate_canonical_file(target_dir: &Path, name: &str) -> OcrFileStatus {
    let path = target_dir.join(name);
    let present = path.is_file();
    let (valid, size_bytes, detail) = match name {
        "det.onnx" | "rec.onnx" | "japan_rec.onnx" => validate_onnx_file(&path),
        "ppocr_keys_v1.txt" | "japan_dict.txt" => validate_dict_file(&path),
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
            .or_else(|| {
                files
                    .iter()
                    .find(|(n, _)| {
                        let l = n.to_ascii_lowercase();
                        l.ends_with(".onnx") && l.contains("rec") && !l.contains("japan")
                    })
                    .map(|(_, p)| p.as_path())
            }),
        "ppocr_keys_v1.txt" => find_exact("ppocr_keys_v1.txt").or_else(|| {
            files
                .iter()
                .find(|(n, _)| {
                    let l = n.to_ascii_lowercase();
                    l.ends_with(".txt")
                        && (l.contains("keys") || l.contains("dict"))
                        && !l.contains("japan")
                })
                .map(|(_, p)| p.as_path())
        }),
        "japan_rec.onnx" => find_exact("japan_rec.onnx")
            .or_else(|| find_exact("japan_PP-OCRv4_rec_infer.onnx"))
            .or_else(|| find_exact("japan_PP-OCRv3_rec_infer.onnx"))
            .or_else(|| {
                files
                    .iter()
                    .find(|(n, _)| {
                        let l = n.to_ascii_lowercase();
                        l.ends_with(".onnx") && l.contains("japan") && l.contains("rec")
                    })
                    .map(|(_, p)| p.as_path())
            }),
        "japan_dict.txt" => find_exact("japan_dict.txt").or_else(|| {
            files
                .iter()
                .find(|(n, _)| {
                    let l = n.to_ascii_lowercase();
                    l.ends_with(".txt") && l.contains("japan") && (l.contains("dict") || l.contains("keys"))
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
    for canonical in [
        "det.onnx",
        "rec.onnx",
        "ppocr_keys_v1.txt",
        "japan_rec.onnx",
        "japan_dict.txt",
        "onnxruntime.dll",
    ] {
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

fn validate_http_url(url: &str, canonical_name: &str) -> Result<String> {
    let trimmed_url = url.trim();
    let lower_url = trimmed_url.to_ascii_lowercase();
    if !lower_url.starts_with("https://") && !lower_url.starts_with("http://") {
        return Err(CliError::InvalidArgument(format!(
            "download URL for '{canonical_name}' must use http:// or https:// scheme, got '{trimmed_url}'"
        )));
    }
    Ok(trimmed_url.to_string())
}

fn run_command_capture(mut cmd: Command, context: &str) -> Result<()> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = cmd
        .spawn()
        .map_err(|e| CliError::CommandFailed(format!("failed to invoke {context}: {e}")))?;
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
            "{context} failed with status {status}{detail}"
        )));
    }
    Ok(())
}

fn run_curl_download(
    trimmed_url: &str,
    dst_path: &Path,
    target_name: &str,
    max_time_secs: &str,
) -> Result<()> {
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
        max_time_secs,
        "-o",
    ])
    .arg(dst_path)
    .arg("--")
    .arg(trimmed_url);

    run_command_capture(
        cmd,
        &format!("'{curl_bin}' for '{target_name}' ({trimmed_url})"),
    )
}

fn download_with_curl(url: &str, target_dir: &Path, canonical_name: &str) -> Result<()> {
    let trimmed_url = validate_http_url(url, canonical_name)?;
    let tmp_name = format!(".tmp_{canonical_name}_{}", std::process::id());
    let tmp_path = target_dir.join(tmp_name);
    let _guard = TempDownloadGuard(tmp_path.clone());

    run_curl_download(&trimmed_url, &tmp_path, canonical_name, "120")?;

    let (valid, _, reason) = match canonical_name {
        "det.onnx" | "rec.onnx" | "japan_rec.onnx" => validate_onnx_file(&tmp_path),
        "ppocr_keys_v1.txt" | "japan_dict.txt" => validate_dict_file(&tmp_path),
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

fn find_file_named_ci(dir: &Path, target_name: &str) -> Option<PathBuf> {
    let entries = std::fs::read_dir(dir).ok()?;
    let mut subdirs = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file() {
            if path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case(target_name))
            {
                return Some(path);
            }
        } else if path.is_dir() {
            subdirs.push(path);
        }
    }
    for sub in subdirs {
        if let Some(found) = find_file_named_ci(&sub, target_name) {
            return Some(found);
        }
    }
    None
}

fn extract_ort_dll_from_download(
    download_path: &Path,
    work_dir: &Path,
    source_label: &str,
) -> Result<PathBuf> {
    let head = read_head(download_path, 2).unwrap_or_default();
    let extracted_dll = if head.starts_with(b"MZ") {
        download_path.to_path_buf()
    } else {
        let extract_dir = work_dir.join("extract");
        std::fs::create_dir_all(&extract_dir)?;

        #[cfg(windows)]
        let tar_bin = "tar.exe";
        #[cfg(not(windows))]
        let tar_bin = "tar";

        let mut fast_cmd = Command::new(tar_bin);
        fast_cmd
            .arg("-xf")
            .arg(download_path)
            .arg("--strip-components=2")
            .arg("-C")
            .arg(&extract_dir)
            .arg("*/lib/onnxruntime.dll");
        let _ = run_command_capture(fast_cmd, &format!("'{tar_bin}' targeted ORT extract"));

        let direct = extract_dir.join("onnxruntime.dll");
        if direct.is_file() {
            direct
        } else {
            let mut full_cmd = Command::new(tar_bin);
            full_cmd
                .arg("-xf")
                .arg(download_path)
                .arg("-C")
                .arg(&extract_dir);
            run_command_capture(
                full_cmd,
                &format!("'{tar_bin}' extract for '{source_label}'"),
            )?;
            find_file_named_ci(&extract_dir, "onnxruntime.dll").ok_or_else(|| {
                CliError::CommandFailed(format!(
                    "downloaded ORT archive from '{source_label}' does not contain onnxruntime.dll"
                ))
            })?
        }
    };

    if let Err(reason) = inspect_ort_dll(&extracted_dll) {
        return Err(CliError::CommandFailed(format!(
            "downloaded 'onnxruntime.dll' from '{source_label}' failed validation: {reason}"
        )));
    }
    Ok(extracted_dll)
}

fn download_and_extract_ort_dll(url: &str, target_dir: &Path) -> Result<()> {
    let trimmed_url = validate_http_url(url, "onnxruntime.dll")?;
    let tmp_dir = tempfile::Builder::new()
        .prefix(".tmp_ort_")
        .tempdir_in(target_dir)?;

    let download_path = tmp_dir.path().join("onnxruntime_download.bin");
    run_curl_download(&trimmed_url, &download_path, "onnxruntime.dll", "180")?;

    let extracted_dll = extract_ort_dll_from_download(&download_path, tmp_dir.path(), url)?;

    let dst = target_dir.join("onnxruntime.dll");
    if dst.exists() {
        let _ = std::fs::remove_file(&dst);
    }
    std::fs::rename(&extracted_dll, &dst)?;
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
            "Place a valid `onnxruntime.dll` (Microsoft ONNX Runtime C API v1.{}+) inside '{}' (or run `setup-ocr --download`) or set ORT_DYLIB_PATH.",
            REQUIRED_ORT_API_VERSION,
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
        let japan_rec_url = resolve_download_url(
            params.japan_rec_url.as_deref(),
            "AGY_VISION_PPOCR_JAPAN_REC_URL",
            DEFAULT_PPOCR_JAPAN_REC_URL,
        );
        let japan_dict_url = resolve_download_url(
            params.japan_dict_url.as_deref(),
            "AGY_VISION_PPOCR_JAPAN_DICT_URL",
            DEFAULT_PPOCR_JAPAN_DICT_URL,
        );

        let ort_url = resolve_ort_download_url(params.ort_url.as_deref());

        let targets = [
            ("det.onnx", det_url.as_str()),
            ("rec.onnx", rec_url.as_str()),
            ("ppocr_keys_v1.txt", dict_url.as_str()),
            ("japan_rec.onnx", japan_rec_url.as_str()),
            ("japan_dict.txt", japan_dict_url.as_str()),
        ];
        for (name, url) in &targets {
            let current = validate_canonical_file(&target_dir, name);
            if params.force || !current.valid {
                validate_http_url(url, name)?;
            }
        }
        if let Some(ref url) = ort_url {
            let current = validate_canonical_file(&target_dir, "onnxruntime.dll");
            if params.force || !current.valid {
                validate_http_url(url, "onnxruntime.dll")?;
            }
        }

        for (name, url) in targets {
            let current = validate_canonical_file(&target_dir, name);
            if params.force || !current.valid {
                download_with_curl(url, &target_dir, name)?;
                downloaded_files.push(name.to_string());
            }
        }
        if let Some(ref url) = ort_url {
            let current = validate_canonical_file(&target_dir, "onnxruntime.dll");
            if params.force || !current.valid {
                download_and_extract_ort_dll(url, &target_dir)?;
                downloaded_files.push("onnxruntime.dll".to_string());
            }
        }
    }

    let files_status = [
        "det.onnx",
        "rec.onnx",
        "ppocr_keys_v1.txt",
        "japan_rec.onnx",
        "japan_dict.txt",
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
    let optional_ok = |name: &str| {
        files_status
            .iter()
            .find(|f| f.name == name)
            .is_none_or(|f| !f.present || f.valid)
    };
    let det_ok = optional_ok("det.onnx");
    let ch_pair_valid = is_valid("rec.onnx") && is_valid("ppocr_keys_v1.txt");
    let jp_pair_valid = is_valid("japan_rec.onnx") && is_valid("japan_dict.txt");
    let present_pairs_ok = optional_ok("rec.onnx")
        && optional_ok("ppocr_keys_v1.txt")
        && optional_ok("japan_rec.onnx")
        && optional_ok("japan_dict.txt");
    let ready = status.ready && (ch_pair_valid || jp_pair_valid) && det_ok && present_pairs_ok;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_ort_dll_covers_mz_bypass_archive_layouts_and_validation() {
        let dir = tempfile::tempdir().unwrap();

        // 1. Direct PE ('MZ') download bypasses archive extraction and hits inspect_ort_dll
        let mz_path = dir.path().join("direct.bin");
        std::fs::write(&mz_path, b"MZ-invalid-pe").unwrap();
        let mz_work = dir.path().join("work_mz");
        std::fs::create_dir_all(&mz_work).unwrap();
        let err = extract_ort_dll_from_download(&mz_path, &mz_work, "https://example.com/ort.dll")
            .unwrap_err();
        assert!(err.to_string().contains("failed validation"), "got: {err}");

        #[cfg(windows)]
        let tar_bin = "tar.exe";
        #[cfg(not(windows))]
        let tar_bin = "tar";

        // 2. Standard Microsoft layout: pkg/lib/onnxruntime.dll -> fast targeted extract
        let fast_src = dir.path().join("fast_src");
        let fast_lib = fast_src.join("ort-pkg").join("lib");
        std::fs::create_dir_all(&fast_lib).unwrap();
        std::fs::write(fast_lib.join("onnxruntime.dll"), b"invalid-dll-payload").unwrap();
        let fast_archive = dir.path().join("fast.zip");
        let mut mk_fast = Command::new(tar_bin);
        mk_fast
            .args(["-a", "-c", "-f"])
            .arg(&fast_archive)
            .arg("-C")
            .arg(&fast_src)
            .arg("ort-pkg");
        if run_command_capture(mk_fast, "create fast test archive").is_ok() {
            let fast_work = dir.path().join("work_fast");
            std::fs::create_dir_all(&fast_work).unwrap();
            let err = extract_ort_dll_from_download(
                &fast_archive,
                &fast_work,
                "https://example.com/fast.zip",
            )
            .unwrap_err();
            assert!(
                err.to_string().contains("failed validation"),
                "expected inspect_ort_dll rejection after fast extract, got: {err}"
            );
            assert!(fast_work.join("extract").join("onnxruntime.dll").is_file());
        }

        // 3. Fallback nested layout: custom/sub/onnxruntime.dll -> full extract + find_file_named_ci
        let fallback_src = dir.path().join("fallback_src");
        let fallback_nested = fallback_src.join("custom").join("nested");
        std::fs::create_dir_all(&fallback_nested).unwrap();
        std::fs::write(fallback_nested.join("onnxruntime.dll"), b"invalid-nested-dll").unwrap();
        let fallback_archive = dir.path().join("fallback.zip");
        let mut mk_fb = Command::new(tar_bin);
        mk_fb
            .args(["-a", "-c", "-f"])
            .arg(&fallback_archive)
            .arg("-C")
            .arg(&fallback_src)
            .arg("custom");
        if run_command_capture(mk_fb, "create fallback test archive").is_ok() {
            let fb_work = dir.path().join("work_fb");
            std::fs::create_dir_all(&fb_work).unwrap();
            let err = extract_ort_dll_from_download(
                &fallback_archive,
                &fb_work,
                "https://example.com/fallback.zip",
            )
            .unwrap_err();
            assert!(
                err.to_string().contains("failed validation"),
                "expected inspect_ort_dll rejection after fallback extract, got: {err}"
            );
        }

        // 4. Archive without onnxruntime.dll fails cleanly
        let empty_src = dir.path().join("empty_src");
        std::fs::create_dir_all(&empty_src).unwrap();
        std::fs::write(empty_src.join("README.txt"), b"no dll here").unwrap();
        let empty_archive = dir.path().join("empty.zip");
        let mut mk_empty = Command::new(tar_bin);
        mk_empty
            .args(["-a", "-c", "-f"])
            .arg(&empty_archive)
            .arg("-C")
            .arg(&empty_src)
            .arg("README.txt");
        if run_command_capture(mk_empty, "create empty test archive").is_ok() {
            let empty_work = dir.path().join("work_empty");
            std::fs::create_dir_all(&empty_work).unwrap();
            let err = extract_ort_dll_from_download(
                &empty_archive,
                &empty_work,
                "https://example.com/empty.zip",
            )
            .unwrap_err();
            assert!(
                err.to_string().contains("does not contain onnxruntime.dll"),
                "got: {err}"
            );
        }
    }
}
