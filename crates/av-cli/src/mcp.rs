use crate::audit::{
    CaptureHtmlParams, CheckL10nParams, DEFAULT_EXEC_TIMEOUT, HtmlViewportVariant, PlanL10nParams,
    RunSceneOptions, SetupOcrParams, build_gallery, capture_html, check_dump, check_l10n_json,
    diff_golden, ocr_status_json, plan_l10n, promote_golden, run_batch_with_options,
    run_scene_with_options, setup_ocr,
};
use crate::ledger::QaLedger;
use crate::verify::{MaxTokensMode, VerifyProfile, VerifyVisualParams, verify_visual};
use crate::{AuditProfile, CliError, Result};
use serde_json::{Value, json};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

const MAX_MCP_MESSAGE_BYTES: usize = 16 * 1024 * 1024; // 16 MiB
const MAX_HEADER_LINES: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Framing {
    Newline,
    ContentLength,
}

fn is_mcp_header_line(line: &str) -> bool {
    let Some((k, _)) = line.split_once(':') else {
        return false;
    };
    let key = k.trim();
    key.eq_ignore_ascii_case("content-length") || key.eq_ignore_ascii_case("content-type")
}

fn parse_content_length_header(line: &str) -> io::Result<Option<usize>> {
    let Some((k, v)) = line.split_once(':') else {
        return Ok(None);
    };
    if !k.trim().eq_ignore_ascii_case("content-length") {
        return Ok(None);
    }
    let len = v.trim().parse::<usize>().map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid Content-Length value: '{}'", v.trim()),
        )
    })?;
    if len > MAX_MCP_MESSAGE_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Content-Length {len} exceeds maximum {MAX_MCP_MESSAGE_BYTES} bytes"),
        ));
    }
    Ok(Some(len))
}

fn read_next_message<R: BufRead>(reader: &mut R) -> io::Result<Option<(Framing, String)>> {
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = line.trim_start_matches('\u{feff}').trim();
        if trimmed.is_empty() {
            continue;
        }
        if !is_mcp_header_line(trimmed) {
            return Ok(Some((Framing::Newline, trimmed.to_string())));
        }
        // Content-Length header framing
        let mut content_len: Option<usize> = parse_content_length_header(trimmed)?;
        let mut header_count = 1usize;
        loop {
            line.clear();
            let h = reader.read_line(&mut line)?;
            if h == 0 {
                return Ok(None);
            }
            let t = line.trim();
            if t.is_empty() {
                break;
            }
            header_count += 1;
            if header_count > MAX_HEADER_LINES {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "too many MCP header lines",
                ));
            }
            if let Some(len) = parse_content_length_header(t)? {
                content_len = Some(len);
            }
        }
        let Some(len) = content_len else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "missing Content-Length header",
            ));
        };
        let mut buf = vec![0u8; len];
        reader.read_exact(&mut buf)?;
        let body = String::from_utf8(buf)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
        return Ok(Some((Framing::ContentLength, body)));
    }
}

fn write_message<W: Write>(writer: &mut W, framing: Framing, payload: &Value) -> io::Result<()> {
    let body = serde_json::to_string(payload)?;
    match framing {
        Framing::Newline => {
            writer.write_all(body.as_bytes())?;
            writer.write_all(b"\n")?;
        }
        Framing::ContentLength => {
            write!(writer, "Content-Length: {}\r\n\r\n{}", body.len(), body)?;
        }
    }
    writer.flush()
}

pub fn tool_definitions(profile: AuditProfile) -> Vec<Value> {
    let all = vec![
        json!({
            "name": "av_verify_visual",
            "description": "Flagship closed-loop visual QA entry point with BLAKE3 content caching, auto-profile detection (.png/.rqabuf/.html/manifest.json/dir), DOM+pixel+texture+typography rules, before/after diff, qa_ledger.redb loop FSM, single diag_summary.png, and ultra-lean JSON.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "targets": { "type": "array", "items": { "type": "string" } },
                    "before_targets": { "type": "array", "items": { "type": "string" } },
                    "profile": { "type": "string", "enum": ["auto", "ui", "game", "texture", "l10n", "full"] },
                    "loop_id": { "type": "string" },
                    "project_id": { "type": "string" },
                    "max_iterations": { "type": "integer" },
                    "out_dir": { "type": "string" },
                    "max_tokens_mode": { "type": "string", "enum": ["compact", "verbose"] },
                    "ledger_path": { "type": "string" },
                    "color_scheme": { "type": "string", "enum": ["dark", "light", "both"] },
                    "width": { "type": "integer" },
                    "height": { "type": "integer" },
                    "query": { "type": "string" },
                    "browser_bin": { "type": "string" },
                    "target_lang": { "type": "string" },
                    "expected_text": { "type": "string" },
                    "no_cache": { "type": "boolean" },
                    "force": { "type": "boolean" },
                    "verbose": { "type": "boolean" }
                },
                "required": ["targets"]
            }
        }),
        json!({
            "name": "av_suite_status",
            "description": "Revalidates binary BLAKE3 on disk and returns scene FSM states for a project from qa_ledger.redb.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "ledger_path": { "type": "string" },
                    "project_id": { "type": "string" },
                    "binary_path": { "type": "string" },
                    "verbose": { "type": "boolean" }
                },
                "required": ["project_id"]
            }
        }),
        json!({
            "name": "av_run_scene",
            "description": "Runs visual/audio/l10n QA on a scene dump manifest (capped at Helium Medium / flash by model-router), updates qa_ledger.redb, and returns structured findings + recommended_model escalation hint.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "ledger_path": { "type": "string" },
                    "manifest_path": { "type": "string" },
                    "diag_out_dir": { "type": "string" },
                    "profile": { "type": "string", "enum": ["full", "visual", "audio", "l10n"] },
                    "exec_command": { "type": "array", "items": { "type": "string" } },
                    "no_cache": { "type": "boolean" },
                    "force": { "type": "boolean" },
                    "verbose": { "type": "boolean" }
                },
                "required": ["manifest_path"]
            }
        }),
        json!({
            "name": "av_run_batch",
            "description": "Registers and audits a batch of scene manifests, updating qa_ledger.redb.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "ledger_path": { "type": "string" },
                    "manifests": { "type": "array", "items": { "type": "string" } },
                    "diag_out_dir": { "type": "string" },
                    "profile": { "type": "string", "enum": ["full", "visual", "audio", "l10n"] },
                    "no_cache": { "type": "boolean" },
                    "force": { "type": "boolean" },
                    "verbose": { "type": "boolean" }
                },
                "required": ["manifests"]
            }
        }),
        json!({
            "name": "av_check_dump",
            "description": "Stateless QA audit of a single dump manifest (video + audio + l10n + 2x2 diagnostic PNGs + model-router recommended_model hint).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "manifest_path": { "type": "string" },
                    "diag_out_dir": { "type": "string" },
                    "profile": { "type": "string", "enum": ["full", "visual", "audio", "l10n"] },
                    "verbose": { "type": "boolean" }
                },
                "required": ["manifest_path"]
            }
        }),
        json!({
            "name": "av_diff_golden",
            "description": "Compares a scene dump Final buffer against its promoted golden reference.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "ledger_path": { "type": "string" },
                    "manifest_path": { "type": "string" },
                    "project_id": { "type": "string" },
                    "scene_id": { "type": "string" },
                    "diag_out_dir": { "type": "string" },
                    "verbose": { "type": "boolean" }
                },
                "required": ["manifest_path"]
            }
        }),
        json!({
            "name": "av_promote_golden",
            "description": "Promotes a validated scene dump Final buffer as the golden reference in qa_ledger.redb.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "ledger_path": { "type": "string" },
                    "manifest_path": { "type": "string" },
                    "project_id": { "type": "string" },
                    "scene_id": { "type": "string" }
                },
                "required": ["manifest_path"]
            }
        }),
        json!({
            "name": "av_build_gallery",
            "description": "Revalidates binary BLAKE3 on disk, enforces FSM gate (no Pending/Stale/unwaived Failed scenes), and builds gallery.html.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "ledger_path": { "type": "string" },
                    "project_id": { "type": "string" },
                    "output_html": { "type": "string" },
                    "binary_path": { "type": "string" }
                },
                "required": ["project_id", "output_html"]
            }
        }),
        json!({
            "name": "av_check_l10n",
            "description": "Runs deterministic localization QA (7 L10N_* rules + optional dynamic PaddleOCR + 2x2 diagnostic PNGs + model-router recommended_model hint) on a manifest, single .png/.rqabuf image, or batch image_paths.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "manifest_path": { "type": "string" },
                    "image_path": { "type": "string" },
                    "image_paths": { "type": "array", "items": { "type": "string" } },
                    "target_lang": { "type": "string" },
                    "source_lang": { "type": "string" },
                    "prepared_json_path": { "type": "string" },
                    "scene_id": { "type": "string" },
                    "line_id": { "type": "string" },
                    "page_index": { "type": "integer" },
                    "expected_text": { "type": "string" },
                    "source_text": { "type": "string" },
                    "roi": { "type": "array", "items": { "type": "integer" } },
                    "border_inset_px": { "type": "integer" },
                    "role": { "type": "string" },
                    "platform_alpha_mode": { "type": "string" },
                    "reference_untranslated_path": { "type": "string" },
                    "font_atlas_path": { "type": "string" },
                    "font_widths_path": { "type": "string" },
                    "source_glyph_sheets": { "type": "array", "items": { "type": "string" } },
                    "fmv_manifest_path": { "type": "string" },
                    "audio_wav_path": { "type": "string" },
                    "audio_time_ms": { "type": "integer" },
                    "allow_eastern_chars": { "type": "array", "items": { "type": "string" } },
                    "enable_paddle_ocr": { "type": "boolean" },
                    "ocr_models_dir": { "type": "string" },
                    "diag_out_dir": { "type": "string" },
                    "verbose": { "type": "boolean" }
                }
            }
        }),
        json!({
            "name": "av_plan_l10n",
            "description": "Generates an anti-shortcut localization QA sampling plan from gametrans prepared JSON, writes manifest scaffolds, and registers Pending scenes in qa_ledger.redb.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "ledger_path": { "type": "string" },
                    "project_id": { "type": "string" },
                    "prepared_json_path": { "type": "string" },
                    "gametrans_dir": { "type": "string" },
                    "target_lang": { "type": "string" },
                    "binary_path": { "type": "string" },
                    "binary_blake3": { "type": "string" },
                    "out_dir": { "type": "string" },
                    "max_samples": { "type": "integer" },
                    "register_in_ledger": { "type": "boolean" }
                },
                "required": ["project_id"]
            }
        }),
        json!({
            "name": "av_ocr_status",
            "description": "Probes dynamic PaddleOCR ONNX / onnxruntime.dll / CLI fallback availability.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "ocr_models_dir": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "av_setup_ocr",
            "description": "Prepares and validates the PaddleOCR v4 ONNX directory (stages local files via from_dir or downloads via curl when download=true).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "ocr_models_dir": { "type": "string" },
                    "from_dir": { "type": "string" },
                    "download": { "type": "boolean" },
                    "force": { "type": "boolean" },
                    "det_url": { "type": "string" },
                    "rec_url": { "type": "string" },
                    "dict_url": { "type": "string" },
                    "japan_rec_url": { "type": "string" },
                    "japan_dict_url": { "type": "string" },
                    "ort_url": { "type": "string" },
                    "verbose": { "type": "boolean" }
                }
            }
        }),
        json!({
            "name": "av_capture_html",
            "description": "Headlessly renders a local .html file via isolated Edge/Chrome (zero focus theft) across dark/light/custom viewports and runs VIS_SOLID_OR_BLANK_FRAME + optional av-l10n checks.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "html_path": { "type": "string" },
                    "out_dir": { "type": "string" },
                    "width": { "type": "integer" },
                    "height": { "type": "integer" },
                    "color_scheme": { "type": "string", "enum": ["dark", "light", "both"] },
                    "query": { "type": "string" },
                    "variants": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": { "type": "string" },
                                "width": { "type": "integer" },
                                "height": { "type": "integer" },
                                "color_scheme": { "type": "string", "enum": ["dark", "light"] },
                                "query": { "type": "string" }
                            },
                            "required": ["name"]
                        }
                    },
                    "virtual_time_ms": { "type": "integer" },
                    "timeout_ms": { "type": "integer" },
                    "browser_bin": { "type": "string" },
                    "check_l10n": { "type": "boolean" },
                    "target_lang": { "type": "string" },
                    "source_lang": { "type": "string" },
                    "expected_text": { "type": "string" },
                    "roi": { "type": "array", "items": { "type": "integer" } },
                    "check_dom": { "type": "boolean" },
                    "verbose": { "type": "boolean" }
                },
                "required": ["html_path"]
            }
        }),
    ];

    all.into_iter()
        .filter(|t| {
            t.get("name")
                .and_then(Value::as_str)
                .is_some_and(|name| is_tool_enabled_for_profile(name, profile))
        })
        .collect()
}

fn parse_profile(val: Option<&Value>, server_profile: AuditProfile) -> Result<AuditProfile> {
    let requested = match val {
        None | Some(Value::Null) => return Ok(server_profile),
        Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "visual" => AuditProfile::Visual,
            "audio" => AuditProfile::Audio,
            "l10n" => AuditProfile::L10n,
            "full" => AuditProfile::Full,
            other => {
                return Err(CliError::InvalidArgument(format!(
                    "invalid profile '{other}' (expected 'full', 'visual', 'audio', or 'l10n')"
                )));
            }
        },
        Some(_) => {
            return Err(CliError::InvalidArgument(
                "argument 'profile' must be a string".into(),
            ));
        }
    };

    let allowed = match server_profile {
        AuditProfile::Full => true,
        AuditProfile::Visual => requested == AuditProfile::Visual,
        AuditProfile::Audio => requested == AuditProfile::Audio,
        AuditProfile::L10n => requested == AuditProfile::L10n,
    };
    if !allowed {
        return Err(CliError::InvalidArgument(format!(
            "profile '{requested:?}' is not allowed under server profile '{server_profile:?}'"
        )));
    }
    Ok(requested)
}

fn parse_required_string_array(
    args: &Value,
    key: &str,
    allow_empty_trailing: bool,
) -> Result<Vec<String>> {
    let arr = args
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| CliError::InvalidArgument(format!("missing required array argument '{key}'")))?;
    if arr.is_empty() {
        return Err(CliError::InvalidArgument(format!(
            "argument '{key}' must not be empty"
        )));
    }
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let s = item.as_str().ok_or_else(|| {
            CliError::InvalidArgument(format!("argument '{key}[{idx}]' must be a string"))
        })?;
        if (!allow_empty_trailing || idx == 0) && s.trim().is_empty() {
            return Err(CliError::InvalidArgument(format!(
                "argument '{key}[{idx}]' must not be empty"
            )));
        }
        out.push(s.to_string());
    }
    Ok(out)
}

fn req_str<'a>(args: &'a Value, key: &str) -> Result<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            CliError::InvalidArgument(format!("missing required string argument '{key}'"))
        })
}

fn opt_str<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
}

fn open_ledger(args: &Value, default_ledger: &Path) -> Result<QaLedger> {
    let path = opt_str(args, "ledger_path")
        .map(PathBuf::from)
        .unwrap_or_else(|| default_ledger.to_path_buf());
    QaLedger::open(path)
}

fn parse_opt_roi(args: &Value) -> Result<Option<[u32; 4]>> {
    let Some(val) = args.get("roi") else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let arr = val
        .as_array()
        .ok_or_else(|| CliError::InvalidArgument("argument 'roi' must be an array of 4 integers".into()))?;
    if arr.len() != 4 {
        return Err(CliError::InvalidArgument(format!(
            "argument 'roi' must have 4 elements, got {}",
            arr.len()
        )));
    }
    let mut out = [0u32; 4];
    for (i, v) in arr.iter().enumerate() {
        let n = v.as_u64().ok_or_else(|| {
            CliError::InvalidArgument(format!("argument 'roi[{i}]' must be a non-negative integer"))
        })?;
        out[i] = u32::try_from(n).map_err(|_| {
            CliError::InvalidArgument(format!("argument 'roi[{i}]' overflows u32"))
        })?;
    }
    Ok(Some(out))
}

fn parse_opt_string_array(args: &Value, key: &str) -> Result<Vec<String>> {
    let Some(val) = args.get(key) else {
        return Ok(Vec::new());
    };
    if val.is_null() {
        return Ok(Vec::new());
    }
    let arr = val
        .as_array()
        .ok_or_else(|| CliError::InvalidArgument(format!("argument '{key}' must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let s = item.as_str().ok_or_else(|| {
            CliError::InvalidArgument(format!("argument '{key}[{i}]' must be a string"))
        })?;
        if !s.trim().is_empty() {
            out.push(s.to_string());
        }
    }
    Ok(out)
}

fn parse_allow_eastern_chars(args: &Value) -> Result<Vec<char>> {
    let Some(val) = args.get("allow_eastern_chars") else {
        return Ok(Vec::new());
    };
    match val {
        Value::Null => Ok(Vec::new()),
        Value::String(s) => Ok(s.chars().collect()),
        Value::Array(arr) => {
            let mut out = Vec::new();
            for (i, item) in arr.iter().enumerate() {
                let s = item.as_str().ok_or_else(|| {
                    CliError::InvalidArgument(format!(
                        "argument 'allow_eastern_chars[{i}]' must be a string"
                    ))
                })?;
                out.extend(s.chars());
            }
            Ok(out)
        }
        _ => Err(CliError::InvalidArgument(
            "argument 'allow_eastern_chars' must be a string or array of strings".into(),
        )),
    }
}

fn is_tool_enabled_for_profile(name: &str, profile: AuditProfile) -> bool {
    match profile {
        AuditProfile::Full => true,
        AuditProfile::Visual => !matches!(
            name,
            "av_check_l10n" | "av_plan_l10n" | "av_ocr_status" | "av_setup_ocr"
        ),
        AuditProfile::Audio => !matches!(
            name,
            "av_verify_visual"
                | "av_diff_golden"
                | "av_promote_golden"
                | "av_check_l10n"
                | "av_plan_l10n"
                | "av_ocr_status"
                | "av_setup_ocr"
                | "av_capture_html"
        ),
        AuditProfile::L10n => !matches!(name, "av_diff_golden" | "av_promote_golden"),
    }
}

fn dispatch_tool(
    name: &str,
    args: &Value,
    default_profile: AuditProfile,
    default_ledger: &Path,
) -> Result<Value> {
    if !is_tool_enabled_for_profile(name, default_profile) {
        return Err(CliError::NotFound(format!(
            "tool '{name}' is not enabled under --profile {default_profile:?}"
        )));
    }

    match name {
        "av_verify_visual" => {
            let ledger = open_ledger(args, default_ledger)?;
            let targets: Vec<PathBuf> = parse_required_string_array(args, "targets", false)?
                .into_iter()
                .map(PathBuf::from)
                .collect();
            let before_targets: Vec<PathBuf> = parse_opt_string_array(args, "before_targets")?
                .into_iter()
                .map(PathBuf::from)
                .collect();
            let profile = match opt_str(args, "profile").map(|s| s.to_ascii_lowercase()).as_deref() {
                None | Some("auto") => VerifyProfile::Auto,
                Some("ui") => VerifyProfile::Ui,
                Some("game") => VerifyProfile::Game,
                Some("texture") => VerifyProfile::Texture,
                Some("l10n") => VerifyProfile::L10n,
                Some("full") => VerifyProfile::Full,
                Some(other) => {
                    return Err(CliError::InvalidArgument(format!(
                        "invalid av_verify_visual profile '{other}'"
                    )));
                }
            };
            let max_tokens_mode = match opt_str(args, "max_tokens_mode")
                .map(|s| s.to_ascii_lowercase())
                .as_deref()
            {
                None | Some("compact") => MaxTokensMode::Compact,
                Some("verbose") => MaxTokensMode::Verbose,
                Some(other) => {
                    return Err(CliError::InvalidArgument(format!(
                        "invalid max_tokens_mode '{other}' (expected 'compact' or 'verbose')"
                    )));
                }
            };
            let defaults = VerifyVisualParams::default();
            let params = VerifyVisualParams {
                targets,
                before_targets,
                profile,
                loop_id: opt_str(args, "loop_id").map(ToString::to_string),
                project_id: opt_str(args, "project_id").map(ToString::to_string),
                max_iterations: args
                    .get("max_iterations")
                    .and_then(Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(defaults.max_iterations),
                out_dir: opt_str(args, "out_dir").map(PathBuf::from),
                max_tokens_mode,
                ledger_path: opt_str(args, "ledger_path").map(PathBuf::from),
                color_scheme: opt_str(args, "color_scheme")
                    .map(ToString::to_string)
                    .unwrap_or(defaults.color_scheme),
                width: args
                    .get("width")
                    .and_then(Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(defaults.width),
                height: args
                    .get("height")
                    .and_then(Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(defaults.height),
                query: opt_str(args, "query").map(ToString::to_string),
                browser_bin: opt_str(args, "browser_bin").map(PathBuf::from),
                target_lang: opt_str(args, "target_lang").map(ToString::to_string),
                expected_text: opt_str(args, "expected_text").map(ToString::to_string),
                no_cache: args
                    .get("no_cache")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                force: args
                    .get("force")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
            };
            let report = verify_visual(Some(&ledger), &params)?;
            let verbose = args.get("verbose").and_then(Value::as_bool).unwrap_or(false)
                || max_tokens_mode == MaxTokensMode::Verbose;
            if verbose {
                Ok(serde_json::to_value(report)?)
            } else {
                Ok(json!({
                    "__av_compact": report.to_compact_json(),
                    "__av_full": serde_json::to_value(report)?
                }))
            }
        }
        "av_suite_status" => {
            let ledger = open_ledger(args, default_ledger)?;
            let project_id = req_str(args, "project_id")?;
            let bin_path = opt_str(args, "binary_path").map(Path::new);
            let status = ledger.suite_status(project_id, bin_path)?;
            Ok(serde_json::to_value(status)?)
        }
        "av_check_dump" => {
            let manifest = Path::new(req_str(args, "manifest_path")?);
            let diag = opt_str(args, "diag_out_dir").map(Path::new);
            let profile = parse_profile(args.get("profile"), default_profile)?;
            let report = check_dump(manifest, diag, profile)?;
            Ok(serde_json::to_value(report)?)
        }
        "av_run_scene" => {
            let ledger = open_ledger(args, default_ledger)?;
            let manifest = Path::new(req_str(args, "manifest_path")?);
            let diag = opt_str(args, "diag_out_dir").map(Path::new);
            let profile = parse_profile(args.get("profile"), default_profile)?;
            let exec_cmd: Option<Vec<String>> = match args.get("exec_command") {
                None | Some(Value::Null) => None,
                Some(_) => Some(parse_required_string_array(args, "exec_command", true)?),
            };
            let opts = RunSceneOptions {
                no_cache: args
                    .get("no_cache")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                force: args
                    .get("force")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
            };
            let report = run_scene_with_options(
                &ledger,
                manifest,
                diag,
                profile,
                exec_cmd.as_deref(),
                DEFAULT_EXEC_TIMEOUT,
                &opts,
            )?;
            Ok(serde_json::to_value(report)?)
        }
        "av_run_batch" => {
            let ledger = open_ledger(args, default_ledger)?;
            let manifests: Vec<PathBuf> = parse_required_string_array(args, "manifests", false)?
                .into_iter()
                .map(PathBuf::from)
                .collect();
            let diag = opt_str(args, "diag_out_dir").map(Path::new);
            let profile = parse_profile(args.get("profile"), default_profile)?;
            let opts = RunSceneOptions {
                no_cache: args
                    .get("no_cache")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                force: args
                    .get("force")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
            };
            let report = run_batch_with_options(&ledger, &manifests, diag, profile, &opts)?;
            Ok(serde_json::to_value(report)?)
        }
        "av_promote_golden" => {
            let ledger = open_ledger(args, default_ledger)?;
            let manifest = Path::new(req_str(args, "manifest_path")?);
            let rec = promote_golden(
                &ledger,
                manifest,
                opt_str(args, "project_id"),
                opt_str(args, "scene_id"),
            )?;
            Ok(serde_json::to_value(rec)?)
        }
        "av_diff_golden" => {
            let ledger = open_ledger(args, default_ledger)?;
            let manifest = Path::new(req_str(args, "manifest_path")?);
            let diag = opt_str(args, "diag_out_dir").map(Path::new);
            let rep = diff_golden(
                &ledger,
                manifest,
                opt_str(args, "project_id"),
                opt_str(args, "scene_id"),
                diag,
            )?;
            Ok(serde_json::to_value(rep)?)
        }
        "av_build_gallery" => {
            let ledger = open_ledger(args, default_ledger)?;
            let project_id = req_str(args, "project_id")?;
            let out_html = Path::new(req_str(args, "output_html")?);
            let bin_path = opt_str(args, "binary_path").map(Path::new);
            let rep = build_gallery(&ledger, project_id, out_html, bin_path)?;
            Ok(serde_json::to_value(rep)?)
        }
        "av_check_l10n" => {
            let image_paths: Vec<PathBuf> =
                if args.get("image_paths").is_some_and(|v| !v.is_null()) {
                    parse_required_string_array(args, "image_paths", false)?
                        .into_iter()
                        .map(PathBuf::from)
                        .collect()
                } else {
                    Vec::new()
                };
            let params = CheckL10nParams {
                manifest_path: opt_str(args, "manifest_path").map(PathBuf::from),
                image_path: opt_str(args, "image_path").map(PathBuf::from),
                image_paths,
                target_lang: opt_str(args, "target_lang").map(ToString::to_string),
                source_lang: opt_str(args, "source_lang").map(ToString::to_string),
                prepared_json_path: opt_str(args, "prepared_json_path").map(PathBuf::from),
                scene_id: opt_str(args, "scene_id").map(ToString::to_string),
                line_id: opt_str(args, "line_id").map(ToString::to_string),
                page_index: args
                    .get("page_index")
                    .and_then(Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(0),
                expected_text: opt_str(args, "expected_text").map(ToString::to_string),
                source_text: opt_str(args, "source_text").map(ToString::to_string),
                roi: parse_opt_roi(args)?,
                border_inset_px: args
                    .get("border_inset_px")
                    .and_then(Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(2),
                role: opt_str(args, "role").map(ToString::to_string),
                platform_alpha_mode: opt_str(args, "platform_alpha_mode").map(ToString::to_string),
                reference_untranslated_path: opt_str(args, "reference_untranslated_path")
                    .map(PathBuf::from),
                font_atlas_path: opt_str(args, "font_atlas_path").map(PathBuf::from),
                font_widths_path: opt_str(args, "font_widths_path").map(PathBuf::from),
                source_glyph_sheets: parse_opt_string_array(args, "source_glyph_sheets")?
                    .into_iter()
                    .map(PathBuf::from)
                    .collect(),
                fmv_manifest_path: opt_str(args, "fmv_manifest_path").map(PathBuf::from),
                audio_wav_path: opt_str(args, "audio_wav_path").map(PathBuf::from),
                audio_time_ms: args.get("audio_time_ms").and_then(Value::as_u64),
                allow_eastern_chars: parse_allow_eastern_chars(args)?,
                enable_paddle_ocr: args
                    .get("enable_paddle_ocr")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
                ocr_models_dir: opt_str(args, "ocr_models_dir").map(PathBuf::from),
                diag_out_dir: opt_str(args, "diag_out_dir").map(PathBuf::from),
            };
            let (_passed, val) = check_l10n_json(&params)?;
            Ok(val)
        }
        "av_plan_l10n" => {
            let register_in_ledger = args
                .get("register_in_ledger")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let ledger = if register_in_ledger {
                Some(open_ledger(args, default_ledger)?)
            } else {
                None
            };
            let params = PlanL10nParams {
                project_id: req_str(args, "project_id")?.to_string(),
                prepared_json_path: opt_str(args, "prepared_json_path").map(PathBuf::from),
                gametrans_dir: opt_str(args, "gametrans_dir").map(PathBuf::from),
                target_lang: opt_str(args, "target_lang")
                    .unwrap_or("pt-BR")
                    .to_string(),
                binary_path: opt_str(args, "binary_path").map(PathBuf::from),
                binary_blake3: opt_str(args, "binary_blake3").map(ToString::to_string),
                out_dir: opt_str(args, "out_dir").map(PathBuf::from),
                max_samples: args
                    .get("max_samples")
                    .and_then(Value::as_u64)
                    .map(|v| v as usize)
                    .unwrap_or(24),
                register_in_ledger,
            };
            let plan = plan_l10n(ledger.as_ref(), &params)?;
            Ok(serde_json::to_value(plan)?)
        }
        "av_ocr_status" => {
            let models_dir = opt_str(args, "ocr_models_dir").map(Path::new);
            ocr_status_json(models_dir)
        }
        "av_setup_ocr" => {
            let params = SetupOcrParams {
                ocr_models_dir: opt_str(args, "ocr_models_dir").map(PathBuf::from),
                from_dir: opt_str(args, "from_dir").map(PathBuf::from),
                download: args
                    .get("download")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                force: args.get("force").and_then(Value::as_bool).unwrap_or(false),
                det_url: opt_str(args, "det_url").map(ToString::to_string),
                rec_url: opt_str(args, "rec_url").map(ToString::to_string),
                dict_url: opt_str(args, "dict_url").map(ToString::to_string),
                japan_rec_url: opt_str(args, "japan_rec_url").map(ToString::to_string),
                japan_dict_url: opt_str(args, "japan_dict_url").map(ToString::to_string),
                ort_url: opt_str(args, "ort_url").map(ToString::to_string),
            };
            let report = setup_ocr(&params)?;
            Ok(serde_json::to_value(report)?)
        }
        "av_capture_html" => {
            let html_path = PathBuf::from(req_str(args, "html_path")?);
            let variants: Vec<HtmlViewportVariant> = match args.get("variants") {
                None | Some(Value::Null) => Vec::new(),
                Some(v) => serde_json::from_value(v.clone()).map_err(|e| {
                    CliError::InvalidArgument(format!("invalid 'variants' argument: {e}"))
                })?,
            };
            let defaults = CaptureHtmlParams::default();
            let params = CaptureHtmlParams {
                html_path,
                out_dir: opt_str(args, "out_dir").map(PathBuf::from),
                width: args
                    .get("width")
                    .and_then(Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(defaults.width),
                height: args
                    .get("height")
                    .and_then(Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(defaults.height),
                color_scheme: opt_str(args, "color_scheme")
                    .map(ToString::to_string)
                    .unwrap_or(defaults.color_scheme),
                query: opt_str(args, "query").map(ToString::to_string),
                variants,
                virtual_time_ms: args
                    .get("virtual_time_ms")
                    .and_then(Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(defaults.virtual_time_ms),
                timeout_ms: args
                    .get("timeout_ms")
                    .and_then(Value::as_u64)
                    .unwrap_or(defaults.timeout_ms),
                browser_bin: opt_str(args, "browser_bin").map(PathBuf::from),
                check_l10n: args
                    .get("check_l10n")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                target_lang: opt_str(args, "target_lang").map(ToString::to_string),
                source_lang: opt_str(args, "source_lang").map(ToString::to_string),
                expected_text: opt_str(args, "expected_text").map(ToString::to_string),
                roi: parse_opt_roi(args)?,
                check_dom: args
                    .get("check_dom")
                    .and_then(Value::as_bool)
                    .unwrap_or(defaults.check_dom),
            };
            let report = capture_html(&params)?;
            Ok(serde_json::to_value(report)?)
        }
        other => Err(CliError::NotFound(format!("unknown MCP tool '{other}'"))),
    }
}

fn compact_json_node(v: &Value) -> Value {
    match v {
        Value::Object(map) => {
            let mut out = serde_json::Map::with_capacity(map.len());
            for (k, child) in map {
                if child.is_null() {
                    continue;
                }
                if (k == "findings" || k == "results")
                    && let Some(arr) = child.as_array()
                {
                    let passed_count = arr
                        .iter()
                        .filter(|item| item.get("passed").and_then(Value::as_bool) == Some(true))
                        .count();
                    let failed: Vec<Value> = arr
                        .iter()
                        .filter(|item| item.get("passed").and_then(Value::as_bool) != Some(true))
                        .map(compact_json_node)
                        .collect();
                    out.insert("passed_rules".to_string(), json!(passed_count));
                    out.insert(k.clone(), Value::Array(failed));
                    continue;
                }
                out.insert(k.clone(), compact_json_node(child));
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(compact_json_node).collect()),
        _ => v.clone(),
    }
}

pub fn compact_tool_text_payload(val: &Value, verbose: bool) -> Value {
    if verbose {
        return val.clone();
    }
    compact_json_node(val)
}

fn handle_request(
    req: &Value,
    profile: AuditProfile,
    default_ledger: &Path,
) -> Option<Value> {
    if !req.is_object() {
        return Some(json!({
            "jsonrpc": "2.0",
            "id": Value::Null,
            "error": { "code": -32600, "message": "Invalid Request: expected JSON object" }
        }));
    }
    // JSON-RPC notifications have no `id` and expect no reply
    let id = req.get("id")?.clone();
    let Some(method) = req.get("method").and_then(Value::as_str) else {
        return Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": -32600, "message": "Invalid Request: missing string 'method'" }
        }));
    };
    let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

    match method {
        "initialize" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {
                    "tools": {}
                },
                "serverInfo": {
                    "name": "agy-vision",
                    "version": env!("CARGO_PKG_VERSION")
                }
            }
        })),
        "ping" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {}
        })),
        "tools/list" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "tools": tool_definitions(profile)
            }
        })),
        "tools/call" => {
            let Some(name) = params.get("name").and_then(Value::as_str) else {
                return Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": { "code": -32602, "message": "missing tool name" }
                }));
            };
            let args = match params.get("arguments") {
                None | Some(Value::Null) => json!({}),
                Some(v) if v.is_object() => v.clone(),
                Some(_) => {
                    return Some(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": { "code": -32602, "message": "Invalid params: 'arguments' must be an object" }
                    }));
                }
            };
            let verbose = args.get("verbose").and_then(Value::as_bool).unwrap_or(false);
            match dispatch_tool(name, &args, profile, default_ledger) {
                Ok(val) => {
                    let (structured, text_val) = if let (Some(compact), Some(full)) =
                        (val.get("__av_compact"), val.get("__av_full"))
                    {
                        (full.clone(), compact.clone())
                    } else {
                        let tv = compact_tool_text_payload(&val, verbose);
                        (val, tv)
                    };
                    let text = if verbose {
                        serde_json::to_string_pretty(&text_val).unwrap_or_default()
                    } else {
                        serde_json::to_string(&text_val).unwrap_or_default()
                    };
                    Some(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "content": [{
                                "type": "text",
                                "text": text
                            }],
                            "structuredContent": structured,
                            "isError": false
                        }
                    }))
                }
                Err(err) => Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "content": [{
                            "type": "text",
                            "text": err.to_string()
                        }],
                        "isError": true
                    }
                })),
            }
        }
        other => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {
                "code": -32601,
                "message": format!("Method not found: {other}")
            }
        })),
    }
}

pub fn serve_io<R: BufRead, W: Write>(
    mut reader: R,
    mut writer: W,
    profile: AuditProfile,
    default_ledger: &Path,
) -> Result<()> {
    while let Some((framing, raw)) = read_next_message(&mut reader)? {
        let parsed: Value = match serde_json::from_str(&raw) {
            Ok(v) => v,
            Err(e) => {
                let err_resp = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("Parse error: {e}") }
                });
                write_message(&mut writer, framing, &err_resp)?;
                continue;
            }
        };
        if let Some(resp) = handle_request(&parsed, profile, default_ledger) {
            write_message(&mut writer, framing, &resp)?;
        }
    }
    Ok(())
}

pub fn run_stdio(profile: AuditProfile, default_ledger: &Path) -> Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let reader = BufReader::new(stdin.lock());
    let writer = stdout.lock();
    serve_io(reader, writer, profile, default_ledger)
}
