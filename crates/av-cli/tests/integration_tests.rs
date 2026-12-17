use av_audio::write_wav_f32_stereo;
use av_cli::AuditProfile;
use av_cli::audit::{build_gallery, run_scene, run_scene_with_timeout};
use av_cli::ledger::{QaLedger, SceneStatus};
use av_cli::mcp::serve_io;
use av_format::{FLAG_SRGB, FLAG_TOP_LEFT_ORIGIN, RqaSemantic, write_rqabuf_rgba8};
use serde_json::{Value, json};
use std::f64::consts::PI;
use std::io::{BufRead, BufReader, Cursor, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;
use tempfile::tempdir;

fn make_clean_scene(
    root: &Path,
    project_id: &str,
    scene_id: &str,
    binary_path: &Path,
    bleed_ui: bool,
) -> PathBuf {
    let scene_dir = root.join(scene_id);
    std::fs::create_dir_all(&scene_dir).unwrap();
    let (w, h) = (64u32, 64u32);
    let flags = FLAG_TOP_LEFT_ORIGIN | FLAG_SRGB;

    let scene = vec![[100u8, 120, 140, 255]; (w * h) as usize];
    let mut ui = vec![[0u8, 0, 0, 0]; (w * h) as usize];
    let mut fin = scene.clone();

    for y in 8..24 {
        for x in 8..24 {
            let idx = (y * w + x) as usize;
            ui[idx] = [200, 200, 50, 255];
            fin[idx] = if bleed_ui {
                [255, 255, 200, 255]
            } else {
                [200, 200, 50, 255]
            };
        }
    }

    write_rqabuf_rgba8(scene_dir.join("post.rqabuf"), w, h, 0, RqaSemantic::ScenePostFx, 0, flags, &scene).unwrap();
    write_rqabuf_rgba8(scene_dir.join("ui.rqabuf"), w, h, 0, RqaSemantic::UiPlane, 0, flags, &ui).unwrap();
    write_rqabuf_rgba8(scene_dir.join("f0.rqabuf"), w, h, 0, RqaSemantic::Final, 0, flags, &fin).unwrap();
    write_rqabuf_rgba8(scene_dir.join("f1.rqabuf"), w, h, 0, RqaSemantic::Final, 1, flags, &fin).unwrap();

    // Clean stereo Float32 audio
    let sr = 48_000u32;
    let frames = (sr / 4) as usize;
    let mut audio = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let s = (2.0 * PI * 440.0 * (i as f64 / sr as f64)).sin() as f32 * 0.4;
        audio.push(s);
        audio.push(s);
    }
    write_wav_f32_stereo(scene_dir.join("audio.wav"), sr, &audio).unwrap();
    write_wav_f32_stereo(scene_dir.join("ref.wav"), sr, &audio).unwrap();

    let manifest_path = scene_dir.join("manifest.json");
    let manifest_json = json!({
        "schema_version": 1,
        "project_id": project_id,
        "binary_path": binary_path.to_string_lossy(),
        "scene_id": scene_id,
        "scene_static": true,
        "backend": "vulkan",
        "frame_graph_order": ["geometry", "bloom", "tonemap", "ui_composite"],
        "telemetry": { "validation_errors": 0, "nan_vertex_rejections": 0, "audio_ring_underruns": 0 },
        "frames": [
            { "frame_index": 0, "buffers": { "scene_postfx": "post.rqabuf", "ui_plane": "ui.rqabuf", "final": "f0.rqabuf" } },
            { "frame_index": 1, "buffers": { "final": "f1.rqabuf" } }
        ],
        "audio": { "wav_path": "audio.wav", "reference_wav_path": "ref.wav" }
    });
    std::fs::write(&manifest_path, serde_json::to_string_pretty(&manifest_json).unwrap()).unwrap();
    manifest_path
}

#[test]
fn scenario1_clean_scene_passes_and_builds_gallery() {
    let dir = tempdir().unwrap();
    let bin = dir.path().join("recomp_game.exe");
    std::fs::write(&bin, b"recomp binary build #1").unwrap();

    let manifest = make_clean_scene(dir.path(), "bof4", "title_screen", &bin, false);
    let ledger = QaLedger::open(dir.path().join("qa_ledger.redb")).unwrap();

    let rep = run_scene(&ledger, &manifest, None, AuditProfile::Full, None).unwrap();
    assert!(rep.passed, "expected clean scene to pass: {:#?}", rep);
    assert!(rep.video.as_ref().unwrap().passed);
    assert!(rep.audio.as_ref().unwrap().passed);

    let gallery_path = dir.path().join("gallery.html");
    let gal = build_gallery(&ledger, "bof4", &gallery_path, Some(&bin)).unwrap();
    assert_eq!(gal.scene_count, 1);
    let html = std::fs::read_to_string(&gallery_path).unwrap();
    assert!(html.contains("title_screen"));
    assert!(html.contains("PASSED"));
    assert!(html.contains(&rep.binary_blake3));
}

#[test]
fn scenario5_fsm_stale_on_binary_change_blocks_gallery_and_forbids_stale_waiver() {
    let dir = tempdir().unwrap();
    let bin = dir.path().join("recomp_game.exe");
    std::fs::write(&bin, b"binary_v1").unwrap();

    let m_a = make_clean_scene(dir.path(), "sh1", "scene_a", &bin, false);
    let m_b = make_clean_scene(dir.path(), "sh1", "scene_b", &bin, false);
    let ledger = QaLedger::open(dir.path().join("qa_ledger.redb")).unwrap();

    assert!(run_scene(&ledger, &m_a, None, AuditProfile::Full, None).unwrap().passed);
    assert!(run_scene(&ledger, &m_b, None, AuditProfile::Full, None).unwrap().passed);

    let gal_v1 = dir.path().join("gallery_v1.html");
    build_gallery(&ledger, "sh1", &gal_v1, Some(&bin)).unwrap();
    assert!(gal_v1.is_file());

    // Mutate the binary on disk -> BLAKE3 changes -> previous scenes become Stale!
    std::fs::write(&bin, b"binary_v2_recompiled").unwrap();

    let status_after_change = ledger.suite_status("sh1", Some(&bin)).unwrap();
    assert!(!status_after_change.ready_for_gallery);
    assert!(status_after_change
        .scenes
        .iter()
        .all(|s| s.status == SceneStatus::Stale));

    // Gallery MUST be refused while Stale
    let gal_v2 = dir.path().join("gallery_v2.html");
    let blocked = build_gallery(&ledger, "sh1", &gal_v2, Some(&bin));
    assert!(blocked.is_err(), "gallery must be blocked when scenes are Stale");
    assert!(!gal_v2.exists());

    // Waiving a Stale scene MUST be rejected!
    let stale_waiver = ledger.waive_scene("sh1", "scene_a", "trying shortcut", "tester");
    assert!(
        stale_waiver.is_err(),
        "waiver must be forbidden for Stale scene"
    );

    // Re-run scene_a (clean) and scene_b (now failing with UI bleed) on binary v2
    assert!(run_scene(&ledger, &m_a, None, AuditProfile::Full, None).unwrap().passed);
    let m_b_fail = make_clean_scene(dir.path(), "sh1", "scene_b", &bin, true);
    assert!(!run_scene(&ledger, &m_b_fail, None, AuditProfile::Full, None).unwrap().passed);

    // Still blocked because scene_b Failed without waiver
    assert!(build_gallery(&ledger, "sh1", &gal_v2, Some(&bin)).is_err());

    // Explicit waiver IS allowed for Failed scene_b
    let waived = ledger
        .waive_scene("sh1", "scene_b", "known upstream shader quirk #42", "qa_lead")
        .unwrap();
    assert!(matches!(waived.status, SceneStatus::Waived { .. }));

    // Now gallery builds cleanly!
    build_gallery(&ledger, "sh1", &gal_v2, Some(&bin)).unwrap();
    let html = std::fs::read_to_string(&gal_v2).unwrap();
    assert!(html.contains("WAIVED"));
    assert!(html.contains("known upstream shader quirk #42"));
}

fn send_ndjson(stdin: &mut impl Write, reader: &mut impl BufRead, req: &Value) -> Value {
    writeln!(stdin, "{}", serde_json::to_string(req).unwrap()).unwrap();
    stdin.flush().unwrap();
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    serde_json::from_str(&line).unwrap()
}

fn send_content_length(stdin: &mut impl Write, reader: &mut impl BufRead, req: &Value) -> Value {
    let body = serde_json::to_string(req).unwrap();
    write!(stdin, "Content-Length: {}\r\n\r\n{}", body.len(), body).unwrap();
    stdin.flush().unwrap();

    let mut content_len = 0usize;
    let mut line = String::new();
    loop {
        line.clear();
        reader.read_line(&mut line).unwrap();
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
        {
            content_len = v.trim().parse().unwrap();
        }
    }
    let mut buf = vec![0u8; content_len];
    reader.read_exact(&mut buf).unwrap();
    serde_json::from_slice(&buf).unwrap()
}

#[test]
fn mcp_stdio_roundtrip_all_7_tools_and_profiles() {
    let dir = tempdir().unwrap();
    let bin = dir.path().join("game_mcp.exe");
    std::fs::write(&bin, b"mcp binary v1").unwrap();
    let m1 = make_clean_scene(dir.path(), "mcp_proj", "scene_1", &bin, false);
    let m2 = make_clean_scene(dir.path(), "mcp_proj", "scene_2", &bin, false);
    let ledger_path = dir.path().join("qa_ledger.redb");
    let gallery_path = dir.path().join("mcp_gallery.html");

    let exe = env!("CARGO_BIN_EXE_agy-vision");

    // 1. Full profile over NDJSON stdio exercising all 7 MCP tools
    let mut child = Command::new(exe)
        .args([
            "mcp",
            "--profile",
            "full",
            "--ledger",
            ledger_path.to_str().unwrap(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();

    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());

    let init_resp = send_ndjson(
        &mut stdin,
        &mut reader,
        &json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }),
    );
    assert_eq!(init_resp["result"]["serverInfo"]["name"], "agy-vision");

    // Notification (no response expected)
    writeln!(
        stdin,
        "{}",
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized" })
    )
    .unwrap();
    stdin.flush().unwrap();

    // tools/list must expose all 7 tools
    let list_resp = send_ndjson(
        &mut stdin,
        &mut reader,
        &json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }),
    );
    let names: Vec<&str> = list_resp["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    for expected in [
        "av_suite_status",
        "av_run_scene",
        "av_run_batch",
        "av_check_dump",
        "av_diff_golden",
        "av_promote_golden",
        "av_build_gallery",
    ] {
        assert!(names.contains(&expected), "missing MCP tool {expected}");
    }

    // Call av_check_dump
    let check_resp = send_ndjson(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": { "name": "av_check_dump", "arguments": { "manifest_path": m1 } }
        }),
    );
    assert_eq!(check_resp["result"]["isError"], false);
    assert_eq!(check_resp["result"]["structuredContent"]["passed"], true);

    // Call av_run_scene
    let run_scene_resp = send_ndjson(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": { "name": "av_run_scene", "arguments": { "manifest_path": m1 } }
        }),
    );
    assert_eq!(run_scene_resp["result"]["isError"], false);

    // Call av_run_batch
    let batch_resp = send_ndjson(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": { "name": "av_run_batch", "arguments": { "manifests": [m1, m2] } }
        }),
    );
    assert_eq!(batch_resp["result"]["isError"], false);
    assert_eq!(batch_resp["result"]["structuredContent"]["passed_count"], 2);

    // Call av_promote_golden & av_diff_golden
    let promo_resp = send_ndjson(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": { "name": "av_promote_golden", "arguments": { "manifest_path": m1 } }
        }),
    );
    assert_eq!(promo_resp["result"]["isError"], false);

    let diff_resp = send_ndjson(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": { "name": "av_diff_golden", "arguments": { "manifest_path": m1 } }
        }),
    );
    assert_eq!(diff_resp["result"]["isError"], false);
    assert_eq!(diff_resp["result"]["structuredContent"]["passed"], true);

    // Call av_suite_status
    let status_resp = send_ndjson(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": { "name": "av_suite_status", "arguments": { "project_id": "mcp_proj" } }
        }),
    );
    assert_eq!(status_resp["result"]["structuredContent"]["ready_for_gallery"], true);

    // Call av_build_gallery
    let gal_resp = send_ndjson(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "av_build_gallery",
                "arguments": { "project_id": "mcp_proj", "output_html": gallery_path }
            }
        }),
    );
    assert_eq!(gal_resp["result"]["isError"], false);
    assert!(gallery_path.is_file());

    drop(stdin);
    assert!(child.wait().unwrap().success());

    // 2. Test Content-Length framing + --profile audio filtering
    let mut child_audio = Command::new(exe)
        .args(["mcp", "--profile", "audio", "--ledger", ledger_path.to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin_a = child_audio.stdin.take().unwrap();
    let mut reader_a = BufReader::new(child_audio.stdout.take().unwrap());

    let audio_list = send_content_length(
        &mut stdin_a,
        &mut reader_a,
        &json!({ "jsonrpc": "2.0", "id": 10, "method": "tools/list" }),
    );
    let audio_names: Vec<&str> = audio_list["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert!(audio_names.contains(&"av_check_dump"));
    assert!(!audio_names.contains(&"av_diff_golden"));

    let audio_check = send_content_length(
        &mut stdin_a,
        &mut reader_a,
        &json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": { "name": "av_check_dump", "arguments": { "manifest_path": m1 } }
        }),
    );
    assert_eq!(audio_check["result"]["isError"], false);
    assert!(audio_check["result"]["structuredContent"]["video"].is_null());
    assert_eq!(audio_check["result"]["structuredContent"]["audio"]["passed"], true);

    drop(stdin_a);
    assert!(child_audio.wait().unwrap().success());

    // 3. Test --profile visual skips audio
    let mut child_vis = Command::new(exe)
        .args(["mcp", "--profile", "visual", "--ledger", ledger_path.to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin_v = child_vis.stdin.take().unwrap();
    let mut reader_v = BufReader::new(child_vis.stdout.take().unwrap());

    let vis_check = send_ndjson(
        &mut stdin_v,
        &mut reader_v,
        &json!({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": { "name": "av_check_dump", "arguments": { "manifest_path": m1 } }
        }),
    );
    assert_eq!(vis_check["result"]["isError"], false);
    assert!(vis_check["result"]["structuredContent"]["audio"].is_null());
    assert_eq!(vis_check["result"]["structuredContent"]["video"]["passed"], true);

    drop(stdin_v);
    assert!(child_vis.wait().unwrap().success());
}

#[test]
fn mcp_hardening_framing_profile_validation_and_subprocess_isolation() {
    let dir = tempdir().unwrap();
    let bin = dir.path().join("game_hard.exe");
    std::fs::write(&bin, b"hard binary v1").unwrap();
    let m1 = make_clean_scene(dir.path(), "hard_proj", "scene_1", &bin, false);
    let ledger_path = dir.path().join("qa_ledger.redb");

    // 1. Malformed NDJSON returns -32700 without crashing server; BOM-prefixed JSON succeeds
    let input = format!(
        "not valid json at all\n\u{feff}{}\n",
        json!({ "jsonrpc": "2.0", "id": 1, "method": "ping" })
    );
    let mut output = Vec::new();
    serve_io(
        Cursor::new(input.as_bytes()),
        &mut output,
        AuditProfile::Full,
        &ledger_path,
    )
    .unwrap();
    let lines: Vec<Value> = String::from_utf8(output)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["error"]["code"], -32700);
    assert_eq!(lines[1]["id"], 1);
    assert_eq!(lines[1]["result"], json!({}));

    // 2. Oversized Content-Length is rejected before allocation
    let mut oversized_out = Vec::new();
    let res = serve_io(
        Cursor::new(b"Content-Length: 999999999\r\n\r\n{}"),
        &mut oversized_out,
        AuditProfile::Full,
        &ledger_path,
    );
    assert!(res.is_err(), "oversized Content-Length must fail");

    // 3. --profile audio rejects profile escalation ('full', 'visual', 'bogus') and invalid array elements
    let requests = [
        json!({
            "jsonrpc": "2.0", "id": 10, "method": "tools/call",
            "params": { "name": "av_check_dump", "arguments": { "manifest_path": m1, "profile": "full" } }
        }),
        json!({
            "jsonrpc": "2.0", "id": 11, "method": "tools/call",
            "params": { "name": "av_check_dump", "arguments": { "manifest_path": m1, "profile": "bogus" } }
        }),
        json!({
            "jsonrpc": "2.0", "id": 12, "method": "tools/call",
            "params": { "name": "av_run_batch", "arguments": { "manifests": [123] } }
        }),
        json!({
            "jsonrpc": "2.0", "id": 13, "method": "tools/call",
            "params": { "name": "av_run_scene", "arguments": { "manifest_path": m1, "exec_command": [123] } }
        }),
    ];
    let mut batch_in = String::new();
    for r in &requests {
        batch_in.push_str(&serde_json::to_string(r).unwrap());
        batch_in.push('\n');
    }
    let mut batch_out = Vec::new();
    serve_io(
        Cursor::new(batch_in.as_bytes()),
        &mut batch_out,
        AuditProfile::Audio,
        &ledger_path,
    )
    .unwrap();
    let resps: Vec<Value> = String::from_utf8(batch_out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(resps.len(), 4);
    for resp in &resps {
        assert_eq!(resp["result"]["isError"], true, "expected error: {resp}");
    }

    // 4. Subprocess stdout does NOT corrupt MCP stdio framing when invoked via av_run_scene
    let exe = env!("CARGO_BIN_EXE_agy-vision");
    let mut child = Command::new(exe)
        .args(["mcp", "--profile", "full", "--ledger", ledger_path.to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());

    // Invoke `agy-vision --version` as a noisy subprocess that prints to stdout
    let noisy_resp = send_ndjson(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 20,
            "method": "tools/call",
            "params": {
                "name": "av_run_scene",
                "arguments": {
                    "manifest_path": m1,
                    "exec_command": [exe, "--version"]
                }
            }
        }),
    );
    assert_eq!(noisy_resp["id"], 20);
    assert_eq!(noisy_resp["result"]["isError"], false);
    assert_eq!(noisy_resp["result"]["structuredContent"]["passed"], true);
    drop(stdin);
    assert!(child.wait().unwrap().success());

    // 5. Subprocess timeout kills hung command cleanly
    let ledger = QaLedger::open(&ledger_path).unwrap();
    #[cfg(windows)]
    let hang_cmd = vec![
        "powershell".to_string(),
        "-NoProfile".to_string(),
        "-Command".to_string(),
        "Start-Sleep -Seconds 30".to_string(),
    ];
    #[cfg(not(windows))]
    let hang_cmd = vec!["sleep".to_string(), "30".to_string()];

    let timeout_res = run_scene_with_timeout(
        &ledger,
        &m1,
        None,
        AuditProfile::Full,
        Some(&hang_cmd),
        Duration::from_millis(250),
    );
    let err_msg = timeout_res.unwrap_err().to_string();
    assert!(
        err_msg.contains("timed out"),
        "expected timeout error, got: {err_msg}"
    );

    // 6. waive_scene immediately rejects a Failed scene if binary changed on disk
    let m_fail = make_clean_scene(dir.path(), "waive_proj", "scene_fail", &bin, true);
    assert!(!run_scene(&ledger, &m_fail, None, AuditProfile::Full, None).unwrap().passed);
    std::fs::write(&bin, b"hard binary v2 changed").unwrap();
    let stale_waive = ledger.waive_scene("waive_proj", "scene_fail", "late waiver", "tester");
    assert!(
        stale_waive.is_err(),
        "waive_scene must revalidate binary on disk and reject Stale scene immediately"
    );
}
