use crate::audit::{
    ModelRoutingHint, drain_pipe_bounded, format_output_snippet, kill_process_tree,
    recommend_model_for_failed_rules,
};
use crate::{CliError, Result};
use av_l10n::{L10nAuditReport, QuickL10nInput, audit_image_l10n};
use av_video::{BBox, write_diagnostic_2x2};
use image::RgbaImage;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const DEFAULT_WIDTH: u32 = 1440;
const DEFAULT_HEIGHT: u32 = 900;
const DEFAULT_VIRTUAL_TIME_MS: u32 = 1500;
const DEFAULT_TIMEOUT_MS: u64 = 25_000;
const BLANK_STD_LUMA_MAX: f64 = 0.008;
const ACTIVE_PIXEL_LUMA_DELTA: f64 = 0.012;

fn default_width() -> u32 {
    DEFAULT_WIDTH
}

fn default_height() -> u32 {
    DEFAULT_HEIGHT
}

fn default_color_scheme() -> String {
    "dark".to_string()
}

fn default_virtual_time_ms() -> u32 {
    DEFAULT_VIRTUAL_TIME_MS
}

fn default_timeout_ms() -> u64 {
    DEFAULT_TIMEOUT_MS
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HtmlViewportVariant {
    pub name: String,
    #[serde(default = "default_width")]
    pub width: u32,
    #[serde(default = "default_height")]
    pub height: u32,
    #[serde(default = "default_color_scheme")]
    pub color_scheme: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaptureHtmlParams {
    pub html_path: PathBuf,
    #[serde(default)]
    pub out_dir: Option<PathBuf>,
    #[serde(default = "default_width")]
    pub width: u32,
    #[serde(default = "default_height")]
    pub height: u32,
    #[serde(default = "default_color_scheme")]
    pub color_scheme: String,
    #[serde(default)]
    pub query: Option<String>,
    #[serde(default)]
    pub variants: Vec<HtmlViewportVariant>,
    #[serde(default = "default_virtual_time_ms")]
    pub virtual_time_ms: u32,
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    #[serde(default)]
    pub browser_bin: Option<PathBuf>,
    #[serde(default)]
    pub check_l10n: bool,
    #[serde(default)]
    pub target_lang: Option<String>,
    #[serde(default)]
    pub source_lang: Option<String>,
    #[serde(default)]
    pub expected_text: Option<String>,
    #[serde(default)]
    pub roi: Option<[u32; 4]>,
}

impl Default for CaptureHtmlParams {
    fn default() -> Self {
        Self {
            html_path: PathBuf::new(),
            out_dir: None,
            width: DEFAULT_WIDTH,
            height: DEFAULT_HEIGHT,
            color_scheme: default_color_scheme(),
            query: None,
            variants: Vec::new(),
            virtual_time_ms: DEFAULT_VIRTUAL_TIME_MS,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            browser_bin: None,
            check_l10n: false,
            target_lang: None,
            source_lang: None,
            expected_text: None,
            roi: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlankFrameMetrics {
    pub width: u32,
    pub height: u32,
    pub mean_luma: f64,
    pub std_luma: f64,
    pub active_pixel_ratio: f64,
    pub unique_quantized_buckets: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HtmlVariantResult {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub color_scheme: String,
    pub uri: String,
    pub png_path: PathBuf,
    pub passed: bool,
    pub blank_frame_passed: bool,
    pub metrics: BlankFrameMetrics,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l10n: Option<L10nAuditReport>,
    pub failed_rules: Vec<String>,
    pub diagnostics: Vec<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HtmlCaptureReport {
    pub passed: bool,
    pub browser_bin: PathBuf,
    pub html_path: PathBuf,
    pub captures: Vec<HtmlVariantResult>,
    pub failed_rules: Vec<String>,
    pub diagnostics: Vec<PathBuf>,
    pub recommended_model: ModelRoutingHint,
}

fn non_empty_env(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn resolve_in_path(names: &[&str]) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        for name in names {
            let cand = dir.join(name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

fn resolve_explicit_browser(path: &Path, source_label: &str) -> Result<PathBuf> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    if path.components().count() == 1
        && let Some(name) = path.to_str()
        && let Some(found) = resolve_in_path(&[name])
    {
        return Ok(found);
    }
    Err(CliError::NotFound(format!(
        "headless browser from {source_label} not found: '{}'",
        path.display()
    )))
}

/// Discovers a headless Chromium/Edge binary from explicit override, environment variable,
/// standard Windows installation directories, or `PATH`.
pub fn resolve_headless_browser(browser_bin: Option<&Path>) -> Result<PathBuf> {
    if let Some(explicit) = browser_bin
        && !explicit.as_os_str().is_empty()
    {
        return resolve_explicit_browser(explicit, "browser_bin");
    }

    if let Some(env_bin) = non_empty_env("AGY_VISION_BROWSER_BIN") {
        return resolve_explicit_browser(Path::new(&env_bin), "AGY_VISION_BROWSER_BIN");
    }

    #[cfg(windows)]
    {
        let mut standard_candidates: Vec<PathBuf> = Vec::new();
        for env_key in ["ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"] {
            if let Some(base) = non_empty_env(env_key) {
                standard_candidates.push(
                    PathBuf::from(&base)
                        .join("Microsoft")
                        .join("Edge")
                        .join("Application")
                        .join("msedge.exe"),
                );
            }
        }
        for env_key in ["ProgramFiles", "LOCALAPPDATA"] {
            if let Some(base) = non_empty_env(env_key) {
                standard_candidates.push(
                    PathBuf::from(&base)
                        .join("Google")
                        .join("Chrome")
                        .join("Application")
                        .join("chrome.exe"),
                );
            }
        }
        for cand in standard_candidates {
            if cand.is_file() {
                return Ok(cand);
            }
        }
    }

    if let Some(found) =
        resolve_in_path(&["msedge.exe", "msedge", "google-chrome", "chromium", "chrome.exe", "chrome"])
    {
        return Ok(found);
    }

    Err(CliError::NotFound(
        "no headless Edge/Chrome browser found; pass --browser-bin or set AGY_VISION_BROWSER_BIN"
            .into(),
    ))
}

fn push_percent_encoded_uri_path(out: &mut String, normalized_path: &str) {
    let bytes = normalized_path.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        let is_drive_colon = idx == 1 && b == b':' && bytes[0].is_ascii_alphabetic();
        let unreserved = b.is_ascii_alphanumeric()
            || matches!(b, b'-' | b'_' | b'.' | b'~' | b'/')
            || is_drive_colon;
        if unreserved {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(char::from_digit((b >> 4) as u32, 16).unwrap().to_ascii_uppercase());
            out.push(char::from_digit((b & 0x0f) as u32, 16).unwrap().to_ascii_uppercase());
        }
    }
}

/// Converts a local file path (including Windows `\\?\C:\...` canonical paths and paths with
/// spaces) into a percent-encoded `file:///` URI with optional query/hash suffix.
pub fn path_to_file_uri(path: &Path, query: Option<&str>) -> Result<String> {
    let canonical = std::fs::canonicalize(path)?;
    let raw = canonical.to_string_lossy();

    let mut uri = String::with_capacity(raw.len() + 32);
    if let Some(unc_rest) = raw.strip_prefix(r"\\?\UNC\") {
        uri.push_str("file://");
        push_percent_encoded_uri_path(&mut uri, &unc_rest.replace('\\', "/"));
    } else if let Some(unc_rest) = raw.strip_prefix(r"\\")
        && !raw.starts_with(r"\\?\")
    {
        uri.push_str("file://");
        push_percent_encoded_uri_path(&mut uri, &unc_rest.replace('\\', "/"));
    } else {
        let stripped = raw.strip_prefix(r"\\?\").unwrap_or(&raw);
        let normalized = stripped.replace('\\', "/");
        let trimmed = normalized.trim_start_matches('/');
        uri.push_str("file:///");
        push_percent_encoded_uri_path(&mut uri, trimmed);
    }

    if let Some(q) = query.map(str::trim).filter(|s| !s.is_empty()) {
        if q.starts_with('?') || q.starts_with('#') {
            uri.push_str(q);
        } else {
            uri.push('?');
            uri.push_str(q);
        }
    }

    Ok(uri)
}

fn sanitize_filename_token(raw: &str) -> String {
    let clean: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = clean.trim_matches('_');
    if trimmed.is_empty() {
        "variant".to_string()
    } else {
        trimmed.to_string()
    }
}

fn normalize_single_scheme(raw: &str) -> Result<String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "dark" => Ok("dark".into()),
        "light" => Ok("light".into()),
        other => Err(CliError::InvalidArgument(format!(
            "invalid color_scheme '{other}' (expected 'dark' or 'light')"
        ))),
    }
}

fn expand_variants(params: &CaptureHtmlParams) -> Result<Vec<HtmlViewportVariant>> {
    if !params.variants.is_empty() {
        let mut out = Vec::with_capacity(params.variants.len());
        for v in &params.variants {
            if v.width == 0 || v.height == 0 {
                return Err(CliError::InvalidArgument(format!(
                    "variant '{}' must have non-zero width and height",
                    v.name
                )));
            }
            out.push(HtmlViewportVariant {
                name: v.name.clone(),
                width: v.width,
                height: v.height,
                color_scheme: normalize_single_scheme(&v.color_scheme)?,
                query: v.query.clone().or_else(|| params.query.clone()),
            });
        }
        return Ok(out);
    }

    if params.width == 0 || params.height == 0 {
        return Err(CliError::InvalidArgument(
            "width and height must be greater than zero".into(),
        ));
    }

    match params.color_scheme.trim().to_ascii_lowercase().as_str() {
        "dark" => Ok(vec![HtmlViewportVariant {
            name: "dark".into(),
            width: params.width,
            height: params.height,
            color_scheme: "dark".into(),
            query: params.query.clone(),
        }]),
        "light" => Ok(vec![HtmlViewportVariant {
            name: "light".into(),
            width: params.width,
            height: params.height,
            color_scheme: "light".into(),
            query: params.query.clone(),
        }]),
        "both" => Ok(vec![
            HtmlViewportVariant {
                name: "dark".into(),
                width: params.width,
                height: params.height,
                color_scheme: "dark".into(),
                query: params.query.clone(),
            },
            HtmlViewportVariant {
                name: "light".into(),
                width: params.width,
                height: params.height,
                color_scheme: "light".into(),
                query: params.query.clone(),
            },
        ]),
        other => Err(CliError::InvalidArgument(format!(
            "invalid color_scheme '{other}' (expected 'dark', 'light', or 'both')"
        ))),
    }
}

fn run_browser_once(
    browser_bin: &Path,
    headless_flag: &str,
    user_data_dir: &Path,
    variant: &HtmlViewportVariant,
    virtual_time_ms: u32,
    timeout: Duration,
    png_path: &Path,
    uri: &str,
) -> Result<(bool, String, String)> {
    // Verified on local Chromium/Edge: Blink PreferredColorScheme::kDark = 0, kLight = 1.
    let scheme_arg = if variant.color_scheme == "dark" {
        "--blink-settings=preferredColorScheme=0"
    } else {
        "--blink-settings=preferredColorScheme=1"
    };

    let mut cmd = Command::new(browser_bin);
    cmd.args([
        headless_flag,
        "--no-sandbox",
        "--disable-breakpad",
        "--disable-crash-reporter",
        "--disable-gpu",
        "--hide-scrollbars",
        "--mute-audio",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-extensions",
        "--disable-sync",
        "--allow-file-access-from-files",
        scheme_arg,
    ])
    .arg(format!("--user-data-dir={}", user_data_dir.display()))
    .arg(format!("--window-size={},{}", variant.width, variant.height))
    .arg(format!("--virtual-time-budget={virtual_time_ms}"))
    .arg(format!("--screenshot={}", png_path.display()))
    .arg(uri)
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());

    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = cmd.spawn().map_err(|e| {
        CliError::CommandFailed(format!(
            "failed to spawn headless browser '{}': {e}",
            browser_bin.display()
        ))
    })?;

    let out_h = child
        .stdout
        .take()
        .map(|s| std::thread::spawn(move || drain_pipe_bounded(s)));
    let err_h = child
        .stderr
        .take()
        .map(|s| std::thread::spawn(move || drain_pipe_bounded(s)));

    let start = Instant::now();
    let status = loop {
        if let Some(st) = child.try_wait()? {
            break st;
        }
        if start.elapsed() >= timeout {
            // Kill strictly the spawned child PID tree; never terminate the user's running browser.
            kill_process_tree(&mut child);
            let _ = out_h.and_then(|h| h.join().ok());
            let _ = err_h.and_then(|h| h.join().ok());
            return Err(CliError::CommandFailed(format!(
                "headless browser '{}' timed out after {:.1}s for variant '{}'",
                browser_bin.display(),
                timeout.as_secs_f64(),
                variant.name
            )));
        }
        std::thread::sleep(Duration::from_millis(10));
    };

    let stdout = out_h.and_then(|h| h.join().ok()).unwrap_or_default();
    let stderr = err_h.and_then(|h| h.join().ok()).unwrap_or_default();
    Ok((status.success(), stdout, stderr))
}

/// Evaluates whether a decoded RGBA8 capture is a solid/blank frame using luma variance and
/// quantized color bucket count.
pub fn analyze_blank_frame(img: &RgbaImage) -> (bool, BlankFrameMetrics) {
    let (w, h) = img.dimensions();
    let total = (w as usize) * (h as usize);
    if total == 0 {
        return (
            false,
            BlankFrameMetrics {
                width: w,
                height: h,
                mean_luma: 0.0,
                std_luma: 0.0,
                active_pixel_ratio: 0.0,
                unique_quantized_buckets: 0,
            },
        );
    }

    let mut sum_luma = 0.0f64;
    // 5-bit per channel RGB quantization = 32^3 = 32768 buckets = 512 u64 words.
    let mut buckets = [0u64; 512];

    for p in img.pixels() {
        let [r, g, b, _] = p.0;
        sum_luma += (0.2126 * r as f64 + 0.7152 * g as f64 + 0.0722 * b as f64) / 255.0;
        let idx = (((r >> 3) as usize) << 10) | (((g >> 3) as usize) << 5) | ((b >> 3) as usize);
        buckets[idx >> 6] |= 1u64 << (idx & 63);
    }

    let mean_luma = sum_luma / total as f64;
    let mut sum_sq = 0.0f64;
    let mut active = 0usize;
    for p in img.pixels() {
        let [r, g, b, _] = p.0;
        let l = (0.2126 * r as f64 + 0.7152 * g as f64 + 0.0722 * b as f64) / 255.0;
        let diff = l - mean_luma;
        sum_sq += diff * diff;
        if diff.abs() > ACTIVE_PIXEL_LUMA_DELTA {
            active += 1;
        }
    }

    let std_luma = (sum_sq / total as f64).sqrt();
    let active_pixel_ratio = active as f64 / total as f64;
    let unique_quantized_buckets: usize = buckets.iter().map(|w| w.count_ones() as usize).sum();
    let is_blank = unique_quantized_buckets <= 2 && std_luma < BLANK_STD_LUMA_MAX;

    (
        !is_blank,
        BlankFrameMetrics {
            width: w,
            height: h,
            mean_luma,
            std_luma,
            active_pixel_ratio,
            unique_quantized_buckets,
        },
    )
}

fn push_unique_rule(rules: &mut Vec<String>, rule: &str) {
    if !rules.iter().any(|r| r == rule) {
        rules.push(rule.to_string());
    }
}

/// Captures a local `.html` file headlessly in isolated mode (without stealing desktop focus)
/// and runs deterministic blank-frame plus optional `av-l10n` checks on each rendered PNG.
pub fn capture_html(params: &CaptureHtmlParams) -> Result<HtmlCaptureReport> {
    if !params.html_path.is_file() {
        return Err(CliError::NotFound(format!(
            "HTML file '{}' does not exist",
            params.html_path.display()
        )));
    }

    let browser_bin = resolve_headless_browser(params.browser_bin.as_deref())?;
    let variants = expand_variants(params)?;
    let virtual_time_ms = params.virtual_time_ms.clamp(100, 15_000);
    let timeout = Duration::from_millis(params.timeout_ms.max(1_000));

    let out_dir = match params.out_dir {
        Some(ref dir) => dir.clone(),
        None => std::env::temp_dir().join("agy-vision-captures"),
    };
    std::fs::create_dir_all(&out_dir)?;

    let user_data_dir = tempfile::Builder::new()
        .prefix("agy_vision_html_")
        .tempdir()?;

    let stem = params
        .html_path
        .file_stem()
        .and_then(|s| s.to_str())
        .map(sanitize_filename_token)
        .unwrap_or_else(|| "capture".to_string());

    let run_l10n =
        params.check_l10n || params.target_lang.is_some() || params.expected_text.is_some();

    let mut used_names = HashSet::new();
    let mut captures = Vec::with_capacity(variants.len());
    let mut all_failed_rules = Vec::new();
    let mut all_diagnostics = Vec::new();

    for (idx, variant) in variants.iter().enumerate() {
        let mut safe_var = sanitize_filename_token(&variant.name);
        if !used_names.insert(safe_var.clone()) {
            safe_var = format!("{safe_var}_{idx}");
            used_names.insert(safe_var.clone());
        }
        let png_path = out_dir.join(format!("{stem}_{safe_var}.png"));
        if png_path.exists() {
            let _ = std::fs::remove_file(&png_path);
        }

        let uri = path_to_file_uri(&params.html_path, variant.query.as_deref())?;
        let (_ok1, out1, err1) = run_browser_once(
            &browser_bin,
            "--headless=new",
            user_data_dir.path(),
            variant,
            virtual_time_ms,
            timeout,
            &png_path,
            &uri,
        )?;
        if !png_path.is_file() {
            let (ok2, out2, err2) = run_browser_once(
                &browser_bin,
                "--headless",
                user_data_dir.path(),
                variant,
                virtual_time_ms,
                timeout,
                &png_path,
                &uri,
            )?;
            if !png_path.is_file() {
                let first_detail = format_output_snippet(&err1, &out1);
                let detail = format_output_snippet(&err2, &out2);
                let suffix = if ok2 {
                    " (process exited 0 without creating screenshot)"
                } else {
                    ""
                };
                return Err(CliError::CommandFailed(format!(
                    "headless browser '{}' failed to produce screenshot '{}' for variant '{}'{suffix}{}{}",
                    browser_bin.display(),
                    png_path.display(),
                    variant.name,
                    first_detail,
                    detail
                )));
            }
        }

        let rgba = image::open(&png_path)
            .map_err(|e| {
                CliError::CommandFailed(format!(
                    "failed to decode captured PNG '{}': {e}",
                    png_path.display()
                ))
            })?
            .to_rgba8();

        let (blank_frame_passed, metrics) = analyze_blank_frame(&rgba);
        let mut variant_failed_rules = Vec::new();
        let mut variant_diagnostics = Vec::new();

        if !blank_frame_passed {
            push_unique_rule(&mut variant_failed_rules, "VIS_SOLID_OR_BLANK_FRAME");
            push_unique_rule(&mut all_failed_rules, "VIS_SOLID_OR_BLANK_FRAME");
            let diag_path = out_dir.join(format!("diag_VIS_SOLID_OR_BLANK_FRAME_{safe_var}.png"));
            let err_map = vec![1.0f32; (rgba.width() as usize) * (rgba.height() as usize)];
            let bbox = BBox {
                x: 0,
                y: 0,
                width: rgba.width(),
                height: rgba.height(),
            };
            write_diagnostic_2x2(&rgba, &rgba, &err_map, bbox, &diag_path)?;
            variant_diagnostics.push(diag_path.clone());
            all_diagnostics.push(diag_path);
        }

        let l10n = if run_l10n {
            let l10n_diag_dir = out_dir.join(format!("l10n_{safe_var}"));
            let input = QuickL10nInput {
                image_path: png_path.clone(),
                target_lang: params.target_lang.clone(),
                source_lang: params.source_lang.clone(),
                expected_text: params.expected_text.clone(),
                roi: params.roi,
                border_inset_px: 2,
                enable_paddle_ocr: true,
                ..Default::default()
            };
            let rep = audit_image_l10n(&input, &l10n_diag_dir)?;
            for f in &rep.findings {
                if !f.passed {
                    push_unique_rule(&mut variant_failed_rules, &f.rule_id);
                    push_unique_rule(&mut all_failed_rules, &f.rule_id);
                }
            }
            for d in &rep.diagnostics {
                variant_diagnostics.push(d.clone());
                all_diagnostics.push(d.clone());
            }
            Some(rep)
        } else {
            None
        };

        let variant_passed = variant_failed_rules.is_empty();
        captures.push(HtmlVariantResult {
            name: variant.name.clone(),
            width: variant.width,
            height: variant.height,
            color_scheme: variant.color_scheme.clone(),
            uri,
            png_path,
            passed: variant_passed,
            blank_frame_passed,
            metrics,
            l10n,
            failed_rules: variant_failed_rules,
            diagnostics: variant_diagnostics,
        });
    }

    let passed = all_failed_rules.is_empty();
    let recommended_model = recommend_model_for_failed_rules(&all_failed_rules);

    Ok(HtmlCaptureReport {
        passed,
        browser_bin,
        html_path: params.html_path.clone(),
        captures,
        failed_rules: all_failed_rules,
        diagnostics: all_diagnostics,
        recommended_model,
    })
}
