use crate::audit::{
    build_gallery, check_dump, diff_golden, promote_golden, run_batch, run_scene,
};
use crate::ledger::QaLedger;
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
            "name": "av_suite_status",
            "description": "Revalidates binary BLAKE3 on disk and returns scene FSM states for a project from qa_ledger.redb.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "ledger_path": { "type": "string" },
                    "project_id": { "type": "string" },
                    "binary_path": { "type": "string" }
                },
                "required": ["project_id"]
            }
        }),
        json!({
            "name": "av_run_scene",
            "description": "Runs visual/audio QA on a scene dump manifest, updates qa_ledger.redb, and returns structured findings.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "ledger_path": { "type": "string" },
                    "manifest_path": { "type": "string" },
                    "diag_out_dir": { "type": "string" },
                    "profile": { "type": "string", "enum": ["full", "visual", "audio"] },
                    "exec_command": { "type": "array", "items": { "type": "string" } }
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
                    "profile": { "type": "string", "enum": ["full", "visual", "audio"] }
                },
                "required": ["manifests"]
            }
        }),
        json!({
            "name": "av_check_dump",
            "description": "Stateless QA audit of a single dump manifest (video + audio + 2x2 diagnostic PNGs).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "manifest_path": { "type": "string" },
                    "diag_out_dir": { "type": "string" },
                    "profile": { "type": "string", "enum": ["full", "visual", "audio"] }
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
                    "diag_out_dir": { "type": "string" }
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
    ];

    match profile {
        AuditProfile::Full | AuditProfile::Visual => all,
        AuditProfile::Audio => all
            .into_iter()
            .filter(|t| {
                let name = t.get("name").and_then(Value::as_str).unwrap_or("");
                !matches!(name, "av_diff_golden" | "av_promote_golden")
            })
            .collect(),
    }
}

fn parse_profile(val: Option<&Value>, server_profile: AuditProfile) -> Result<AuditProfile> {
    let requested = match val {
        None | Some(Value::Null) => return Ok(server_profile),
        Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "visual" => AuditProfile::Visual,
            "audio" => AuditProfile::Audio,
            "full" => AuditProfile::Full,
            other => {
                return Err(CliError::InvalidArgument(format!(
                    "invalid profile '{other}' (expected 'full', 'visual', or 'audio')"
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

fn dispatch_tool(
    name: &str,
    args: &Value,
    default_profile: AuditProfile,
    default_ledger: &Path,
) -> Result<Value> {
    if default_profile == AuditProfile::Audio
        && matches!(name, "av_diff_golden" | "av_promote_golden")
    {
        return Err(CliError::NotFound(format!(
            "tool '{name}' is not enabled under --profile audio"
        )));
    }

    match name {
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
            let report = run_scene(&ledger, manifest, diag, profile, exec_cmd.as_deref())?;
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
            let report = run_batch(&ledger, &manifests, diag, profile)?;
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
        other => Err(CliError::NotFound(format!("unknown MCP tool '{other}'"))),
    }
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
            match dispatch_tool(name, &args, profile, default_ledger) {
                Ok(val) => Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "content": [{
                            "type": "text",
                            "text": serde_json::to_string_pretty(&val).unwrap_or_default()
                        }],
                        "structuredContent": val,
                        "isError": false
                    }
                })),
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
