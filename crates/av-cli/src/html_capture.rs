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

fn default_true() -> bool {
    true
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
    #[serde(default = "default_true")]
    pub check_dom: bool,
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
            check_dom: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DomDefect {
    pub rule_id: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bbox: Option<[u32; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selector: Option<String>,
    pub metric: f64,
    pub threshold: f64,
    pub fix_hint: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DomTelemetrySummary {
    pub client_width: u32,
    pub scroll_width: u32,
    pub client_height: u32,
    pub scroll_height: u32,
    pub broken_images: usize,
    pub font_errors: usize,
    pub clipped_text_count: usize,
    pub overlap_count: usize,
    pub alignment_drift_count: usize,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dom_telemetry: Option<DomTelemetrySummary>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dom_findings: Vec<DomDefect>,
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
    target_uri: &str,
    dump_dom: bool,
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
    .arg(format!("--screenshot={}", png_path.display()));
    if dump_dom {
        cmd.arg("--dump-dom");
    }
    cmd.arg(target_uri)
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

fn html_attr_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

#[derive(Debug, Deserialize)]
struct RawDomProbePayload {
    ok: bool,
    client_width: u32,
    scroll_width: u32,
    client_height: u32,
    scroll_height: u32,
    #[serde(default)]
    broken_images: usize,
    #[serde(default)]
    font_errors: usize,
    #[serde(default)]
    clipped_text_count: usize,
    #[serde(default)]
    overlap_count: usize,
    #[serde(default)]
    alignment_drift_count: usize,
    #[serde(default)]
    defects: Vec<DomDefect>,
}

fn inject_head_base_and_script(raw_html: &str, base_href: &str, probe_script: &str) -> String {
    let lower = raw_html.to_ascii_lowercase();
    let has_base = lower.contains("<base ") || lower.contains("<base>");
    let base_tag = if has_base {
        String::new()
    } else {
        format!("<base href=\"{}\">", html_attr_escape(base_href))
    };

    let mut with_base = if base_tag.is_empty() {
        raw_html.to_string()
    } else if let Some(head_start) = lower.find("<head")
        && let Some(rel_gt) = raw_html[head_start..].find('>')
    {
        let insert_at = head_start + rel_gt + 1;
        let mut s = String::with_capacity(raw_html.len() + base_tag.len());
        s.push_str(&raw_html[..insert_at]);
        s.push_str(&base_tag);
        s.push_str(&raw_html[insert_at..]);
        s
    } else {
        format!("<head>{base_tag}</head>{raw_html}")
    };

    let lower2 = with_base.to_ascii_lowercase();
    if let Some(body_end) = lower2.rfind("</body>") {
        with_base.insert_str(body_end, probe_script);
        with_base
    } else {
        with_base.push_str(probe_script);
        with_base
    }
}

fn write_dom_probe_copy(
    dir: &Path,
    html_path: &Path,
    orig_base_uri: &str,
    query: Option<&str>,
) -> Result<String> {
    let raw_bytes = std::fs::read(html_path)?;
    let raw_html = String::from_utf8_lossy(&raw_bytes);
    let probe_script = r##"
<script>
(function() {
  function sel(el) {
    if (!el || !el.tagName) return "";
    var s = el.tagName.toLowerCase();
    if (el.id) s += "#" + el.id;
    else if (typeof el.className === "string" && el.className.trim()) {
      var parts = el.className.trim().split(/\s+/).slice(0, 2);
      if (parts.length) s += "." + parts.join(".");
    }
    return s.slice(0, 48);
  }
  function rectArr(r) {
    return [Math.max(0, Math.round(r.left)), Math.max(0, Math.round(r.top)), Math.max(1, Math.round(r.width)), Math.max(1, Math.round(r.height))];
  }
  function isVisible(el, win) {
    if (!el || el.nodeType !== 1) return false;
    if (typeof el.checkVisibility === "function" && !el.checkVisibility({ checkOpacity: true, checkVisibilityCSS: true })) return false;
    var det = el.closest && el.closest("details:not([open])");
    if (det && !(el.closest("summary") && det.contains(el.closest("summary")))) return false;
    var cs = win.getComputedStyle(el);
    if (!cs || cs.display === "none" || cs.visibility === "hidden" || parseFloat(cs.opacity || "1") <= 0.01) return false;
    if (el.getClientRects && el.getClientRects().length === 0) return false;
    var r = el.getBoundingClientRect();
    return r.width >= 4 && r.height >= 4;
  }
  function hasDirectText(el) {
    for (var i = 0; i < el.childNodes.length; i++) {
      var n = el.childNodes[i];
      if (n.nodeType === 3 && n.textContent && n.textContent.trim().length > 0) return true;
    }
    return false;
  }
  function runProbe() {
    var d = document;
    var win = window;
    var out = {
      ok: !!(d && win && d.documentElement),
      client_width: 0,
      scroll_width: 0,
      client_height: 0,
      scroll_height: 0,
      broken_images: 0,
      font_errors: 0,
      clipped_text_count: 0,
      overlap_count: 0,
      alignment_drift_count: 0,
      defects: []
    };
    if (out.ok) {
      var docEl = d.documentElement;
      var cw = docEl.clientWidth || 0;
      var sw = Math.max(docEl.scrollWidth || 0, d.body ? (d.body.scrollWidth || 0) : 0);
      var ch = docEl.clientHeight || 0;
      var sh = Math.max(docEl.scrollHeight || 0, d.body ? (d.body.scrollHeight || 0) : 0);
      out.client_width = cw;
      out.scroll_width = sw;
      out.client_height = ch;
      out.scroll_height = sh;

      if (cw > 0 && sw > cw + 2) {
        var diff = sw - cw;
        out.defects.push({
          rule_id: "UI_DOM_OVERFLOW",
          message: "Horizontal overflow: scrollWidth " + sw + "px > clientWidth " + cw + "px",
          bbox: [0, 0, cw, ch],
          selector: "html",
          metric: diff,
          threshold: 2.0,
          fix_hint: "Fix wide fixed-width elements or add flex-wrap/min-width:0 (+" + diff + "px)."
        });
      }

      var imgs = d.images || [];
      for (var i = 0; i < imgs.length; i++) {
        var img = imgs[i];
        var ics = win.getComputedStyle(img);
        if (!ics || ics.display === "none" || ics.visibility === "hidden") continue;
        var src = img.getAttribute("src") || "";
        if (src && img.complete && img.naturalWidth === 0) {
          out.broken_images++;
          if (out.broken_images <= 5) {
            out.defects.push({
              rule_id: "UI_DOM_BROKEN_IMAGE",
              message: "Broken image failed to load: " + src.slice(0, 60),
              bbox: rectArr(img.getBoundingClientRect()),
              selector: sel(img),
              metric: 0.0,
              threshold: 1.0,
              fix_hint: "Fix broken <img> src path or missing image asset."
            });
          }
        }
      }

      if (d.fonts && typeof d.fonts.forEach === "function") {
        d.fonts.forEach(function(face) {
          if (face.status === "error") {
            out.font_errors++;
            if (out.font_errors <= 5) {
              out.defects.push({
                rule_id: "UI_DOM_FONT_FALLBACK",
                message: "Webfont failed to load: " + (face.family || "unknown"),
                bbox: null,
                selector: "font-face",
                metric: 1.0,
                threshold: 0.0,
                fix_hint: "Fix @font-face src URL/format or bundle local fallback."
              });
            }
          }
        });
      }

      var allEls = d.body ? d.body.querySelectorAll("*") : [];
      var interactiveOrLeaf = [];
      for (var j = 0; j < allEls.length; j++) {
        var el = allEls[j];
        var tag = el.tagName;
        if (tag === "SCRIPT" || tag === "STYLE" || tag === "NOSCRIPT" || tag === "SVG" || tag === "PATH") continue;
        if (!isVisible(el, win)) continue;
        var cs = win.getComputedStyle(el);
        var r = el.getBoundingClientRect();
        var direct = hasDirectText(el);
        if (direct && el.textContent.trim().length > 0) {
          var clipX = (cs.overflowX === "hidden" || cs.overflowX === "clip") && (el.scrollWidth > el.clientWidth + 2);
          var clipY = (cs.overflowY === "hidden" || cs.overflowY === "clip") && (el.scrollHeight > el.clientHeight + 2);
          if (clipX || clipY) {
            out.clipped_text_count++;
            if (out.clipped_text_count <= 5) {
              var overPx = Math.max(el.scrollWidth - el.clientWidth, el.scrollHeight - el.clientHeight);
              out.defects.push({
                rule_id: "UI_DOM_CLIPPED_TEXT",
                message: "Clipped text in " + sel(el) + " (overflow +" + overPx + "px)",
                bbox: rectArr(r),
                selector: sel(el),
                metric: overPx,
                threshold: 2.0,
                fix_hint: "Widen container, enable wrap, or shorten text in " + sel(el) + "."
              });
            }
          }
        }

        var isInteractive = el.matches("button,a[href],input:not([type=hidden]),select,textarea,[role=button],[role=tab]");
        if ((isInteractive || (direct && el.children.length === 0)) && cs.pointerEvents !== "none" && interactiveOrLeaf.length < 180) {
          interactiveOrLeaf.push({ el: el, r: r, s: sel(el) });
        }

        if ((cs.display === "flex" || cs.display === "inline-flex" || cs.display === "grid" || cs.display === "inline-grid") && el.children.length >= 2) {
          if (cs.display.indexOf("flex") >= 0 && cs.flexDirection && cs.flexDirection.indexOf("column") >= 0) continue;
          var visKids = [];
          for (var k = 0; k < el.children.length; k++) {
            var kc = el.children[k];
            if (!isVisible(kc, win)) continue;
            var kcs = win.getComputedStyle(kc);
            if (kcs.position === "absolute" || kcs.position === "fixed") continue;
            visKids.push({ el: kc, r: kc.getBoundingClientRect(), cs: kcs });
          }
          if (visKids.length >= 2) {
            var align = cs.alignItems || "";
            for (var a = 0; a < visKids.length - 1; a++) {
              var k1 = visKids[a];
              var k2 = visKids[a + 1];
              var ovY = Math.min(k1.r.bottom, k2.r.bottom) - Math.max(k1.r.top, k2.r.top);
              var minH = Math.min(k1.r.height, k2.r.height);
              if (minH <= 0 || ovY < minH * 0.5) continue;
              if (k1.cs.alignSelf !== "auto" || k2.cs.alignSelf !== "auto") continue;
              var drift = 0;
              if (align === "center") {
                var cy1 = k1.r.top + k1.r.height / 2;
                var cy2 = k2.r.top + k2.r.height / 2;
                drift = Math.abs(cy1 - cy2);
              } else if (Math.abs(k1.r.height - k2.r.height) <= 2) {
                drift = Math.abs(k1.r.top - k2.r.top);
              }
              if (drift >= 2 && drift <= 8) {
                out.alignment_drift_count++;
                if (out.alignment_drift_count <= 4) {
                  out.defects.push({
                    rule_id: "UI_DOM_ALIGNMENT_DRIFT",
                    message: "Sibling alignment drift of " + Math.round(drift) + "px in " + sel(el),
                    bbox: rectArr(el.getBoundingClientRect()),
                    selector: sel(el),
                    metric: drift,
                    threshold: 1.5,
                    fix_hint: "Align flex/grid row items in " + sel(el) + " (align-items/line-height)."
                  });
                }
                break;
              }
            }
          }
        }
      }

      for (var p = 0; p < interactiveOrLeaf.length; p++) {
        var A = interactiveOrLeaf[p];
        for (var q = p + 1; q < interactiveOrLeaf.length; q++) {
          var B = interactiveOrLeaf[q];
          if (A.el.contains(B.el) || B.el.contains(A.el)) continue;
          var ix = Math.min(A.r.right, B.r.right) - Math.max(A.r.left, B.r.left);
          var iy = Math.min(A.r.bottom, B.r.bottom) - Math.max(A.r.top, B.r.top);
          if (ix > 3 && iy > 3) {
            var minArea = Math.min(A.r.width * A.r.height, B.r.width * B.r.height);
            if (minArea > 0 && (ix * iy) / minArea > 0.08) {
              out.overlap_count++;
              if (out.overlap_count <= 5) {
                out.defects.push({
                  rule_id: "UI_DOM_OVERLAP",
                  message: "Overlapping UI elements: " + A.s + " and " + B.s,
                  bbox: [
                    Math.max(0, Math.round(Math.max(A.r.left, B.r.left))),
                    Math.max(0, Math.round(Math.max(A.r.top, B.r.top))),
                    Math.max(1, Math.round(ix)),
                    Math.max(1, Math.round(iy))
                  ],
                  selector: A.s + " x " + B.s,
                  metric: (ix * iy) / minArea,
                  threshold: 0.08,
                  fix_hint: "Separate overlapping elements (" + A.s + " / " + B.s + ")."
                });
              }
            }
          }
        }
      }
    }

    var node = document.getElementById("__av_dom_probe__");
    if (!node) {
      node = document.createElement("script");
      node.id = "__av_dom_probe__";
      node.type = "application/json";
      var host = document.head || document.documentElement || document.body;
      if (host.firstChild) {
        host.insertBefore(node, host.firstChild);
      } else {
        host.appendChild(node);
      }
    }
    node.textContent = JSON.stringify(out).replace(/<\//g, "<\\/");
  }

  function scheduleProbe() {
    runProbe();
    if (typeof requestAnimationFrame === "function") {
      requestAnimationFrame(function() { setTimeout(runProbe, 80); });
    }
  }
  window.addEventListener("load", scheduleProbe);
  if (document.readyState === "complete") {
    scheduleProbe();
  }
})();
</script>"##;
    let instrumented = inject_head_base_and_script(&raw_html, orig_base_uri, probe_script);
    let probe_path = dir.join("av_dom_probe_page.html");
    std::fs::write(&probe_path, instrumented)?;
    path_to_file_uri(&probe_path, query)
}

fn parse_dom_probe_from_stdout(stdout: &str) -> Option<RawDomProbePayload> {
    let marker = "id=\"__av_dom_probe__\"";
    let idx = stdout.find(marker)?;
    let after_marker = &stdout[idx..];
    let gt = after_marker.find('>')?;
    let json_start = &after_marker[gt + 1..];
    let end = json_start.find("</script>")?;
    let raw_json = json_start[..end].trim();
    if raw_json.is_empty() {
        return None;
    }
    let payload: RawDomProbePayload = serde_json::from_str(raw_json).ok()?;
    if !payload.ok {
        return None;
    }
    Some(payload)
}

/// Captures a local `.html` file headlessly in isolated mode (without stealing desktop focus),
/// runs variants in parallel, and performs blank-frame + real DOM layout telemetry + optional `av-l10n` checks.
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

    let stem = params
        .html_path
        .file_stem()
        .and_then(|s| s.to_str())
        .map(sanitize_filename_token)
        .unwrap_or_else(|| "capture".to_string());

    let run_l10n =
        params.check_l10n || params.target_lang.is_some() || params.expected_text.is_some();

    struct PreparedVariant<'a> {
        variant: &'a HtmlViewportVariant,
        safe_var: String,
        png_path: PathBuf,
        uri: String,
    }

    let mut used_names = HashSet::new();
    let mut prepared = Vec::with_capacity(variants.len());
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
        prepared.push(PreparedVariant {
            variant,
            safe_var,
            png_path,
            uri,
        });
    }

    let browser_bin_ref = browser_bin.as_path();
    let out_dir_ref = out_dir.as_path();
    let html_path_ref = params.html_path.as_path();
    let orig_base_uri = path_to_file_uri(html_path_ref, None)?;
    let orig_base_uri_ref = orig_base_uri.as_str();
    let results: Vec<Result<HtmlVariantResult>> = std::thread::scope(|s| {
        let handles: Vec<_> = prepared
            .into_iter()
            .map(|item| {
                s.spawn(move || -> Result<HtmlVariantResult> {
                    let user_data_dir = tempfile::Builder::new()
                        .prefix("agy_vision_html_")
                        .tempdir()?;

                    let launch_uri = if params.check_dom {
                        write_dom_probe_copy(
                            user_data_dir.path(),
                            html_path_ref,
                            orig_base_uri_ref,
                            item.variant.query.as_deref(),
                        )?
                    } else {
                        item.uri.clone()
                    };

                    let (_ok1, out1, err1) = run_browser_once(
                        browser_bin_ref,
                        "--headless=new",
                        user_data_dir.path(),
                        item.variant,
                        virtual_time_ms,
                        timeout,
                        &item.png_path,
                        &launch_uri,
                        params.check_dom,
                    )?;
                    let mut dom_stdout = out1.clone();

                    if !item.png_path.is_file() {
                        let (ok2, out2, err2) = run_browser_once(
                            browser_bin_ref,
                            "--headless",
                            user_data_dir.path(),
                            item.variant,
                            virtual_time_ms,
                            timeout,
                            &item.png_path,
                            &item.uri,
                            false,
                        )?;
                        dom_stdout.clear();
                        if !item.png_path.is_file() {
                            let first_detail = format_output_snippet(&err1, &out1);
                            let detail = format_output_snippet(&err2, &out2);
                            let suffix = if ok2 {
                                " (process exited 0 without creating screenshot)"
                            } else {
                                ""
                            };
                            return Err(CliError::CommandFailed(format!(
                                "headless browser '{}' failed to produce screenshot '{}' for variant '{}'{suffix}{}{}",
                                browser_bin_ref.display(),
                                item.png_path.display(),
                                item.variant.name,
                                first_detail,
                                detail
                            )));
                        }
                    }

                    let rgba = image::open(&item.png_path)
                        .map_err(|e| {
                            CliError::CommandFailed(format!(
                                "failed to decode captured PNG '{}': {e}",
                                item.png_path.display()
                            ))
                        })?
                        .to_rgba8();

                    let (blank_frame_passed, metrics) = analyze_blank_frame(&rgba);
                    let mut variant_failed_rules = Vec::new();
                    let mut variant_diagnostics = Vec::new();

                    if !blank_frame_passed {
                        push_unique_rule(&mut variant_failed_rules, "VIS_SOLID_OR_BLANK_FRAME");
                        let diag_path = out_dir_ref
                            .join(format!("diag_VIS_SOLID_OR_BLANK_FRAME_{}.png", item.safe_var));
                        let err_map =
                            vec![1.0f32; (rgba.width() as usize) * (rgba.height() as usize)];
                        let bbox = BBox {
                            x: 0,
                            y: 0,
                            width: rgba.width(),
                            height: rgba.height(),
                        };
                        write_diagnostic_2x2(&rgba, &rgba, &err_map, bbox, &diag_path)?;
                        variant_diagnostics.push(diag_path);
                    }

                    let (dom_telemetry, dom_findings) = if params.check_dom {
                        if let Some(raw_dom) = parse_dom_probe_from_stdout(&dom_stdout) {
                            for df in &raw_dom.defects {
                                push_unique_rule(&mut variant_failed_rules, &df.rule_id);
                            }
                            let summary = DomTelemetrySummary {
                                client_width: raw_dom.client_width,
                                scroll_width: raw_dom.scroll_width,
                                client_height: raw_dom.client_height,
                                scroll_height: raw_dom.scroll_height,
                                broken_images: raw_dom.broken_images,
                                font_errors: raw_dom.font_errors,
                                clipped_text_count: raw_dom.clipped_text_count,
                                overlap_count: raw_dom.overlap_count,
                                alignment_drift_count: raw_dom.alignment_drift_count,
                            };
                            (Some(summary), raw_dom.defects)
                        } else {
                            (None, Vec::new())
                        }
                    } else {
                        (None, Vec::new())
                    };

                    let l10n = if run_l10n {
                        let l10n_diag_dir = out_dir_ref.join(format!("l10n_{}", item.safe_var));
                        let input = QuickL10nInput {
                            image_path: item.png_path.clone(),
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
                            }
                        }
                        for d in &rep.diagnostics {
                            variant_diagnostics.push(d.clone());
                        }
                        Some(rep)
                    } else {
                        None
                    };

                    let variant_passed = variant_failed_rules.is_empty();
                    Ok(HtmlVariantResult {
                        name: item.variant.name.clone(),
                        width: item.variant.width,
                        height: item.variant.height,
                        color_scheme: item.variant.color_scheme.clone(),
                        uri: item.uri,
                        png_path: item.png_path,
                        passed: variant_passed,
                        blank_frame_passed,
                        metrics,
                        l10n,
                        dom_telemetry,
                        dom_findings,
                        failed_rules: variant_failed_rules,
                        diagnostics: variant_diagnostics,
                    })
                })
            })
            .collect();

        handles
            .into_iter()
            .map(|h| {
                h.join().map_err(|_| {
                    CliError::CommandFailed("parallel HTML capture worker thread panicked".into())
                })?
            })
            .collect()
    });

    let mut captures = Vec::with_capacity(results.len());
    let mut all_failed_rules = Vec::new();
    let mut all_diagnostics = Vec::new();

    for res in results {
        let cap = res?;
        for r in &cap.failed_rules {
            push_unique_rule(&mut all_failed_rules, r);
        }
        all_diagnostics.extend(cap.diagnostics.iter().cloned());
        captures.push(cap);
    }

    let passed = all_failed_rules.is_empty();
    let recommended_model = recommend_model_for_failed_rules(&all_failed_rules);
    crate::verify::write_vision_autoqa_sidecar(
        "capture-html",
        "ui",
        std::slice::from_ref(&params.html_path),
        if passed { "PASS" } else { "FAIL" },
        passed,
        all_failed_rules.len(),
        &all_failed_rules.join(", "),
        all_diagnostics.first().map(PathBuf::as_path),
        1,
        1,
        0.0,
        false,
        captures.len() as u64 * 1800,
    );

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
