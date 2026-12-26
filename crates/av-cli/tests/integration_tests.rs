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
    assert_eq!(rep.recommended_model.model_id, "gemini-helium-medium");
    assert_eq!(rep.recommended_model.subagent_model, "flash");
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
    let rep_b_fail = run_scene(&ledger, &m_b_fail, None, AuditProfile::Full, None).unwrap();
    assert!(!rep_b_fail.passed);
    assert_eq!(rep_b_fail.recommended_model.model_id, "gemini-4-neon-xhigh");
    assert_eq!(rep_b_fail.recommended_model.subagent_model, "Gemini Neon (XHigh)");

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

#[test]
fn mcp_l10n_profile_tools_and_plan_pending_to_stale() {
    let dir = tempdir().unwrap();
    let iso = dir.path().join("game.iso");
    std::fs::write(&iso, b"game iso v1").unwrap();

    let prep = dir.path().join("prepared_pt-BR.json");
    std::fs::write(
        &prep,
        r#"[
            {
                "scene_id": "sc1", "line_id": "l1", "box_name": "dialogue",
                "source": "JP", "wrapped_text": "Olá, coração!",
                "box_w_px": 180, "max_line_px": 120, "expansion_ratio": 1.2
            },
            {
                "scene_id": "menu_main", "line_id": "opt1", "box_name": "menu",
                "source": "NEW", "wrapped_text": "Novo Jogo",
                "box_w_px": 120, "max_line_px": 90, "expansion_ratio": 1.1
            }
        ]"#,
    )
    .unwrap();

    // Create a clean PNG frame for direct av_check_l10n and manifest check-dump
    let png_path = dir.path().join("dlg.png");
    let mut img = image::RgbaImage::from_pixel(160, 64, image::Rgba([20, 30, 70, 255]));
    for x in (16..100).step_by(6) {
        for dy in 0..8 {
            img.put_pixel(x, 20 + dy, image::Rgba([245, 245, 245, 255]));
        }
        img.put_pixel(x + 1, 20, image::Rgba([245, 245, 245, 255]));
        img.put_pixel(x + 2, 20, image::Rgba([245, 245, 245, 255]));
        img.put_pixel(x + 2, 24, image::Rgba([245, 245, 245, 255]));
    }
    img.save_with_format(&png_path, image::ImageFormat::Png)
        .unwrap();

    let l10n_manifest = dir.path().join("l10n_scene_manifest.json");
    std::fs::write(
        &l10n_manifest,
        serde_json::to_string_pretty(&json!({
            "schema_version": 1,
            "project_id": "l10n_mcp_proj",
            "binary_path": iso.to_string_lossy(),
            "scene_id": "dlg_check",
            "frames": [{ "frame_index": 0, "buffers": { "final": "dlg.png" } }],
            "l10n": {
                "target_lang": "pt-BR",
                "enable_paddle_ocr": false,
                "expected_boxes": [{
                    "expected_text": "Olá, coração!",
                    "roi": [8, 12, 140, 36],
                    "border_inset_px": 2
                }]
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let ledger_path = dir.path().join("l10n_ledger.redb");
    let scaffolds_dir = dir.path().join("scaffolds");
    let exe = env!("CARGO_BIN_EXE_agy-vision");

    // 1. Full profile exposes all 10 tools and executes av_ocr_status, av_plan_l10n, av_check_l10n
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

    let list_full = send_ndjson(
        &mut stdin,
        &mut reader,
        &json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list" }),
    );
    let full_names: Vec<&str> = list_full["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert_eq!(full_names.len(), 13);
    for expected in [
        "av_verify_visual",
        "av_check_l10n",
        "av_plan_l10n",
        "av_ocr_status",
        "av_setup_ocr",
        "av_capture_html",
    ] {
        assert!(full_names.contains(&expected));
    }

    let ocr_resp = send_ndjson(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": { "name": "av_ocr_status", "arguments": {} }
        }),
    );
    assert_eq!(ocr_resp["result"]["isError"], false);

    let plan_resp = send_ndjson(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {
                "name": "av_plan_l10n",
                "arguments": {
                    "project_id": "l10n_mcp_proj",
                    "prepared_json_path": prep,
                    "binary_path": iso,
                    "out_dir": scaffolds_dir,
                    "max_samples": 10
                }
            }
        }),
    );
    assert_eq!(plan_resp["result"]["isError"], false);
    assert_eq!(plan_resp["result"]["structuredContent"]["checkpoints"].as_array().unwrap().len(), 2);

    // Direct PNG check via av_check_l10n
    let check_png = send_ndjson(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {
                "name": "av_check_l10n",
                "arguments": {
                    "image_path": png_path,
                    "expected_text": "Olá, coração!",
                    "roi": [8, 12, 140, 36],
                    "enable_paddle_ocr": false
                }
            }
        }),
    );
    assert_eq!(check_png["result"]["isError"], false);
    assert_eq!(check_png["result"]["structuredContent"]["passed"], true);

    drop(stdin);
    assert!(child.wait().unwrap().success());

    // Verify Pending -> Stale when ISO mutates on disk
    let ledger = QaLedger::open(&ledger_path).unwrap();
    let st_pending = ledger.suite_status("l10n_mcp_proj", Some(&iso)).unwrap();
    assert!(!st_pending.ready_for_gallery);
    assert!(st_pending.scenes.iter().all(|s| s.status == SceneStatus::Pending));

    std::fs::write(&iso, b"game iso v2 patched").unwrap();
    let st_stale = ledger.suite_status("l10n_mcp_proj", Some(&iso)).unwrap();
    assert!(st_stale.scenes.iter().all(|s| s.status == SceneStatus::Stale));

    // 2. --profile l10n exposes 8 tools, runs av_check_dump with l10n only, blocks escalation & golden tools
    let mut child_l10n = Command::new(exe)
        .args([
            "mcp",
            "--profile",
            "l10n",
            "--ledger",
            ledger_path.to_str().unwrap(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin_l = child_l10n.stdin.take().unwrap();
    let mut reader_l = BufReader::new(child_l10n.stdout.take().unwrap());

    let list_l10n = send_ndjson(
        &mut stdin_l,
        &mut reader_l,
        &json!({ "jsonrpc": "2.0", "id": 10, "method": "tools/list" }),
    );
    let l10n_names: Vec<&str> = list_l10n["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert_eq!(l10n_names.len(), 11);
    assert!(l10n_names.contains(&"av_verify_visual"));
    assert!(l10n_names.contains(&"av_setup_ocr"));
    assert!(l10n_names.contains(&"av_capture_html"));
    assert!(!l10n_names.contains(&"av_diff_golden"));
    assert!(!l10n_names.contains(&"av_promote_golden"));

    let check_l10n_dump = send_ndjson(
        &mut stdin_l,
        &mut reader_l,
        &json!({
            "jsonrpc": "2.0", "id": 11, "method": "tools/call",
            "params": { "name": "av_check_dump", "arguments": { "manifest_path": l10n_manifest } }
        }),
    );
    assert_eq!(check_l10n_dump["result"]["isError"], false);
    assert!(check_l10n_dump["result"]["structuredContent"]["video"].is_null());
    assert!(check_l10n_dump["result"]["structuredContent"]["audio"].is_null());
    assert_eq!(check_l10n_dump["result"]["structuredContent"]["l10n"]["passed"], true);

    let escalated = send_ndjson(
        &mut stdin_l,
        &mut reader_l,
        &json!({
            "jsonrpc": "2.0", "id": 12, "method": "tools/call",
            "params": {
                "name": "av_check_dump",
                "arguments": { "manifest_path": l10n_manifest, "profile": "full" }
            }
        }),
    );
    assert_eq!(escalated["result"]["isError"], true);

    drop(stdin_l);
    assert!(child_l10n.wait().unwrap().success());
}

#[test]
fn cli_plan_l10n_and_check_l10n_with_relative_paths() {
    let dir = tempdir().unwrap();
    std::fs::create_dir_all(dir.path().join("captures")).unwrap();
    std::fs::create_dir_all(dir.path().join("sub")).unwrap();
    std::fs::write(dir.path().join("game.iso"), b"iso relative test").unwrap();

    std::fs::write(
        dir.path().join("sub").join("prepared_pt-BR.json"),
        r#"[{
            "scene_id": "sc1",
            "line_id": "l1",
            "box_name": "dialogue",
            "source": "JP",
            "wrapped_text": "Olá, coração!",
            "box_w_px": 140.0,
            "box_h_px": 32.0
        }]"#,
    )
    .unwrap();

    let mut dlg = image::RgbaImage::from_pixel(160, 64, image::Rgba([20, 30, 70, 255]));
    for x in (16..100).step_by(6) {
        for dy in 0..8 {
            dlg.put_pixel(x, 20 + dy, image::Rgba([245, 245, 245, 255]));
        }
        dlg.put_pixel(x + 1, 20, image::Rgba([245, 245, 245, 255]));
        dlg.put_pixel(x + 2, 20, image::Rgba([245, 245, 245, 255]));
        dlg.put_pixel(x + 2, 24, image::Rgba([245, 245, 245, 255]));
    }
    dlg.save_with_format(dir.path().join("captures").join("dlg.png"), image::ImageFormat::Png)
        .unwrap();

    let mut ref_diff = image::RgbaImage::from_pixel(160, 64, image::Rgba([20, 30, 70, 255]));
    for x in (20..60).step_by(6) {
        for dy in 0..8 {
            ref_diff.put_pixel(x, 42 + dy, image::Rgba([245, 245, 245, 255]));
        }
    }
    ref_diff
        .save_with_format(dir.path().join("captures").join("ref_diff.png"), image::ImageFormat::Png)
        .unwrap();

    let exe = env!("CARGO_BIN_EXE_agy-vision");

    // 1. plan-l10n with relative --prepared-json and --binary-path
    let plan_out = Command::new(exe)
        .current_dir(dir.path())
        .args([
            "plan-l10n",
            "--project",
            "rel_proj",
            "--prepared-json",
            "sub/prepared_pt-BR.json",
            "--binary-path",
            ".\\game.iso",
            "--out-dir",
            "out/plan",
            "--no-register",
        ])
        .output()
        .unwrap();
    assert!(
        plan_out.status.success(),
        "plan-l10n failed: {}",
        String::from_utf8_lossy(&plan_out.stderr)
    );

    let plan_json: Value = serde_json::from_slice(&plan_out.stdout).unwrap();
    let manifest_rel = PathBuf::from(
        plan_json["checkpoints"][0]["manifest_path"]
            .as_str()
            .unwrap(),
    );
    let manifest_abs = if manifest_rel.is_absolute() {
        manifest_rel.clone()
    } else {
        dir.path().join(&manifest_rel)
    };
    let mut scaffold: Value =
        serde_json::from_str(&std::fs::read_to_string(&manifest_abs).unwrap()).unwrap();
    let capture_dst = manifest_abs.parent().unwrap().join("capture.png");
    std::fs::copy(dir.path().join("captures").join("dlg.png"), &capture_dst).unwrap();
    scaffold["frames"] = json!([{ "frame_index": 0, "buffers": { "final": "capture.png" } }]);
    scaffold["l10n"]["enable_paddle_ocr"] = json!(false);
    std::fs::write(&manifest_abs, serde_json::to_string_pretty(&scaffold).unwrap()).unwrap();

    // Scaffold generated by plan-l10n must work with check-dump from any CWD
    let check_scaffold = Command::new(exe)
        .current_dir(dir.path())
        .args([
            "check-dump",
            "--manifest",
            manifest_rel.to_str().unwrap(),
            "--profile",
            "l10n",
        ])
        .output()
        .unwrap();
    assert!(
        check_scaffold.status.success(),
        "check-dump on plan-l10n scaffold failed: {}\n{}",
        String::from_utf8_lossy(&check_scaffold.stdout),
        String::from_utf8_lossy(&check_scaffold.stderr)
    );

    // 2. check-l10n --image with relative paths in subdirectories
    let check_rel_pass = Command::new(exe)
        .current_dir(dir.path())
        .args([
            "check-l10n",
            "--image",
            "captures/dlg.png",
            "--reference-untranslated",
            "captures/ref_diff.png",
            "--prepared-json",
            "sub/prepared_pt-BR.json",
            "--expected-text",
            "Olá, coração!",
            "--roi",
            "8,12,140,36",
            "--no-paddle-ocr",
        ])
        .output()
        .unwrap();
    assert!(
        check_rel_pass.status.success(),
        "check-l10n relative pass failed: {}",
        String::from_utf8_lossy(&check_rel_pass.stderr)
    );

    let check_rel_fail = Command::new(exe)
        .current_dir(dir.path())
        .args([
            "check-l10n",
            "--image",
            "captures/dlg.png",
            "--reference-untranslated",
            "captures/dlg.png",
            "--expected-text",
            "Olá, coração!",
            "--roi",
            "8,12,140,36",
            "--no-paddle-ocr",
        ])
        .output()
        .unwrap();
    assert_eq!(check_rel_fail.status.code(), Some(2));
    let fail_json: Value = serde_json::from_slice(&check_rel_fail.stdout).unwrap();
    assert_eq!(fail_json["recommended_model"]["model_id"], "gemini-helium-high");

    let hint_text = av_cli::audit::recommend_model_for_failed_rules(&["L10N_BOX_OVERFLOW_CLIP".into()]);
    assert_eq!(hint_text.model_id, "gemini-helium-high");
    assert_eq!(hint_text.subagent_model, "Gemini Helium (High)");
    let hint_alpha = av_cli::audit::recommend_model_for_failed_rules(&["L10N_TEXTURE_ALPHA_HALO".into()]);
    assert_eq!(hint_alpha.model_id, "gemini-4-hydrogen-high");
    let hint_mixed = av_cli::audit::recommend_model_for_failed_rules(&[
        "L10N_BOX_OVERFLOW_CLIP".into(),
        "VIS_UI_POSTFX_BLEED".into(),
    ]);
    assert_eq!(hint_mixed.model_id, "gemini-4-neon-xhigh");
}

#[test]
fn mcp_compact_summary_verbose_and_batch_image_paths() {
    let dir = tempdir().unwrap();
    let bin = dir.path().join("game_compact.exe");
    std::fs::write(&bin, b"compact test binary").unwrap();
    let m1 = make_clean_scene(dir.path(), "compact_proj", "scene_1", &bin, false);
    let ledger_path = dir.path().join("compact_ledger.redb");

    // 3 PNG images: 2 clean + 1 with dense CJK bitmaps triggering L10N_UNTRANSLATED_SOURCE
    let mut clean1 = image::RgbaImage::from_pixel(160, 64, image::Rgba([20, 30, 70, 255]));
    for x in (16..90).step_by(6) {
        for dy in 0..8 {
            clean1.put_pixel(x, 22 + dy, image::Rgba([245, 245, 245, 255]));
        }
    }
    let clean1_p = dir.path().join("clean1.png");
    let clean2_p = dir.path().join("clean2.png");
    clean1.save_with_format(&clean1_p, image::ImageFormat::Png).unwrap();
    clean1.save_with_format(&clean2_p, image::ImageFormat::Png).unwrap();

    let mut cjk_fail = image::RgbaImage::from_pixel(160, 64, image::Rgba([20, 30, 70, 255]));
    for gx in [20u32, 40u32] {
        for i in 0..14 {
            cjk_fail.put_pixel(gx + i, 21, image::Rgba([245, 245, 245, 255]));
            cjk_fail.put_pixel(gx + i, 32, image::Rgba([245, 245, 245, 255]));
            cjk_fail.put_pixel(gx + 1, 20 + i, image::Rgba([245, 245, 245, 255]));
            cjk_fail.put_pixel(gx + 12, 20 + i, image::Rgba([245, 245, 245, 255]));
        }
        for x in 1..13 {
            cjk_fail.put_pixel(gx + x, 24, image::Rgba([245, 245, 245, 255]));
            cjk_fail.put_pixel(gx + x, 28, image::Rgba([245, 245, 245, 255]));
        }
        for y in 1..13 {
            cjk_fail.put_pixel(gx + 5, 20 + y, image::Rgba([245, 245, 245, 255]));
            cjk_fail.put_pixel(gx + 9, 20 + y, image::Rgba([245, 245, 245, 255]));
        }
    }
    let cjk_fail_p = dir.path().join("cjk_fail.png");
    cjk_fail.save_with_format(&cjk_fail_p, image::ImageFormat::Png).unwrap();

    let requests = [
        json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": { "name": "av_check_dump", "arguments": { "manifest_path": m1 } }
        }),
        json!({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": { "name": "av_check_dump", "arguments": { "manifest_path": m1, "verbose": true } }
        }),
        json!({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {
                "name": "av_check_l10n",
                "arguments": {
                    "image_paths": [clean1_p, clean2_p, cjk_fail_p],
                    "target_lang": "pt-BR",
                    "roi": [8, 12, 144, 40],
                    "enable_paddle_ocr": false,
                    "diag_out_dir": dir.path().join("batch_diag")
                }
            }
        }),
        json!({
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {
                "name": "av_check_l10n",
                "arguments": {
                    "image_paths": [clean1_p, ""]
                }
            }
        }),
    ];
    let mut input = String::new();
    for r in &requests {
        input.push_str(&serde_json::to_string(r).unwrap());
        input.push('\n');
    }
    let mut output = Vec::new();
    serve_io(
        Cursor::new(input.as_bytes()),
        &mut output,
        AuditProfile::Full,
        &ledger_path,
    )
    .unwrap();
    let resps: Vec<Value> = String::from_utf8(output)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(resps.len(), 4);
    assert_eq!(resps[3]["result"]["isError"], true);

    // 1. Default compact mode: single-line JSON, passed findings collapsed to passed_rules, structuredContent intact
    let compact_text = resps[0]["result"]["content"][0]["text"].as_str().unwrap();
    assert!(!compact_text.contains('\n'), "compact text must be single-line");
    let compact_val: Value = serde_json::from_str(compact_text).unwrap();
    assert_eq!(compact_val["video"]["findings"].as_array().unwrap().len(), 0);
    assert!(compact_val["video"]["passed_rules"].as_u64().unwrap() >= 5);
    assert!(
        resps[0]["result"]["structuredContent"]["video"]["findings"]
            .as_array()
            .unwrap()
            .len()
            >= 5
    );

    // 2. verbose: true keeps full pretty-printed findings in content[0].text
    let verbose_text = resps[1]["result"]["content"][0]["text"].as_str().unwrap();
    assert!(verbose_text.contains('\n'));
    assert!(verbose_text.len() > compact_text.len() * 2);
    let verbose_val: Value = serde_json::from_str(verbose_text).unwrap();
    assert!(verbose_val["video"]["findings"].as_array().unwrap().len() >= 5);

    // 3. Batch av_check_l10n with image_paths
    let batch_sc = &resps[2]["result"]["structuredContent"];
    assert_eq!(batch_sc["passed"], false);
    assert_eq!(batch_sc["total"], 3);
    assert_eq!(batch_sc["failed_count"], 1);
    assert_eq!(batch_sc["items"].as_array().unwrap().len(), 3);
    let batch_text_val: Value =
        serde_json::from_str(resps[2]["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(batch_text_val["items"][0]["findings"].as_array().unwrap().len(), 0);
    assert_eq!(batch_text_val["items"][0]["passed_rules"], 7);
    assert_eq!(batch_text_val["items"][2]["passed"], false);
    assert_eq!(
        batch_text_val["items"][2]["findings"][0]["rule_id"],
        "L10N_UNTRANSLATED_SOURCE"
    );
}

#[test]
fn setup_ocr_offline_from_dir_and_mcp_validation() {
    let dir = tempdir().unwrap();
    let src_dir = dir.path().join("source_models");
    let target_dir = dir.path().join("staged_ppocr_v4");
    std::fs::create_dir_all(&src_dir).unwrap();

    // Stage PaddleOCR-named files to test wildcard matching (*det*.onnx, *rec*.onnx, *keys*.txt)
    std::fs::write(src_dir.join("ch_PP-OCRv4_det_infer.onnx"), b"\x08\x07dummy-det-onnx-model").unwrap();
    std::fs::write(src_dir.join("ch_PP-OCRv4_rec_infer.onnx"), b"\x08\x07dummy-rec-onnx-model").unwrap();
    let dict_content: String = (0..20).map(|i| format!("char_{i}\n")).collect();
    std::fs::write(src_dir.join("ppocr_keys_v1.txt"), dict_content).unwrap();

    let rep = av_cli::ocr_setup::setup_ocr(&av_cli::ocr_setup::SetupOcrParams {
        ocr_models_dir: Some(target_dir.clone()),
        from_dir: Some(src_dir.clone()),
        download: false,
        force: false,
        ..Default::default()
    })
    .unwrap();

    assert!(rep.created_dir);
    assert!(target_dir.join("det.onnx").is_file());
    assert!(target_dir.join("rec.onnx").is_file());
    assert!(target_dir.join("ppocr_keys_v1.txt").is_file());
    assert_eq!(
        rep.staged_files,
        vec![
            "det.onnx".to_string(),
            "rec.onnx".to_string(),
            "ppocr_keys_v1.txt".to_string()
        ]
    );
    assert_eq!(rep.files_status.len(), 6);
    for name in ["det.onnx", "rec.onnx", "ppocr_keys_v1.txt"] {
        let fs = rep.files_status.iter().find(|f| f.name == name).unwrap();
        assert!(fs.present, "{name} should be present");
        assert!(fs.valid, "{name} should be valid: {}", fs.detail);
        assert!(fs.size_bytes > 0);
    }
    for name in ["japan_rec.onnx", "japan_dict.txt"] {
        let fs = rep.files_status.iter().find(|f| f.name == name).unwrap();
        assert!(!fs.present, "{name} should not be present in ZH-only source");
    }

    // Dual ZH+JP staging from_dir stages japan_rec.onnx + japan_dict.txt alongside primary models
    let dual_src = dir.path().join("dual_source");
    let dual_target = dir.path().join("dual_target");
    std::fs::create_dir_all(&dual_src).unwrap();
    std::fs::write(dual_src.join("ch_PP-OCRv4_det_infer.onnx"), b"\x08\x07det").unwrap();
    std::fs::write(dual_src.join("ch_PP-OCRv4_rec_infer.onnx"), b"\x08\x07ch-rec").unwrap();
    let ch_dict: String = (0..20).map(|i| format!("ch_{i}\n")).collect();
    std::fs::write(dual_src.join("ppocr_keys_v1.txt"), ch_dict).unwrap();
    std::fs::write(dual_src.join("japan_PP-OCRv3_rec_infer.onnx"), b"\x08\x07jp-rec").unwrap();
    let jp_dict: String = (0..20).map(|i| format!("jp_{i}\n")).collect();
    std::fs::write(dual_src.join("japan_dict.txt"), jp_dict).unwrap();

    let dual_rep = av_cli::ocr_setup::setup_ocr(&av_cli::ocr_setup::SetupOcrParams {
        ocr_models_dir: Some(dual_target.clone()),
        from_dir: Some(dual_src),
        download: false,
        force: false,
        ..Default::default()
    })
    .unwrap();
    assert!(dual_target.join("japan_rec.onnx").is_file());
    assert!(dual_target.join("japan_dict.txt").is_file());
    assert!(dual_rep.status.japan_rec_model_path.is_some());
    assert!(dual_rep.status.japan_dict_path.is_some());
    assert!(
        dual_rep
            .files_status
            .iter()
            .find(|f| f.name == "japan_rec.onnx")
            .unwrap()
            .valid
    );
    assert!(
        dual_rep
            .files_status
            .iter()
            .find(|f| f.name == "japan_dict.txt")
            .unwrap()
            .valid
    );

    // JP-only from_dir must stage ONLY japan_rec.onnx + japan_dict.txt without duplicating into rec.onnx
    let jp_only_src = dir.path().join("jp_only_src");
    let jp_only_target = dir.path().join("jp_only_target");
    std::fs::create_dir_all(&jp_only_src).unwrap();
    std::fs::write(jp_only_src.join("japan_PP-OCRv3_rec_infer.onnx"), b"\x08\x07jp-only").unwrap();
    let jp_only_dict: String = (0..20).map(|i| format!("jpo_{i}\n")).collect();
    std::fs::write(jp_only_src.join("japan_dict.txt"), jp_only_dict).unwrap();
    let jp_only_rep = av_cli::ocr_setup::setup_ocr(&av_cli::ocr_setup::SetupOcrParams {
        ocr_models_dir: Some(jp_only_target.clone()),
        from_dir: Some(jp_only_src),
        download: false,
        force: false,
        ..Default::default()
    })
    .unwrap();
    assert!(!jp_only_target.join("rec.onnx").exists());
    assert!(!jp_only_target.join("ppocr_keys_v1.txt").exists());
    assert!(jp_only_target.join("japan_rec.onnx").is_file());
    assert!(jp_only_target.join("japan_dict.txt").is_file());
    assert_eq!(jp_only_rep.status.rec_model_path, jp_only_rep.status.japan_rec_model_path);
    let dll_fs = rep
        .files_status
        .iter()
        .find(|f| f.name == "onnxruntime.dll")
        .unwrap();
    assert!(!dll_fs.present);
    assert!(!dll_fs.valid);
    assert!(rep.status.det_model_path.is_some());
    assert!(rep.status.rec_model_path.is_some());
    assert!(rep.status.dict_path.is_some());
    assert!(av_l10n::default_ocr_models_dir().is_some());

    // Invalid HTML error page in another target dir must fail validation
    let bad_src = dir.path().join("bad_src");
    let bad_target = dir.path().join("bad_target");
    std::fs::create_dir_all(&bad_src).unwrap();
    std::fs::write(bad_src.join("det.onnx"), b"<!DOCTYPE html><html>404</html>").unwrap();
    std::fs::write(bad_src.join("ppocr_keys_v1.txt"), b"short").unwrap();
    let bad_rep = av_cli::ocr_setup::setup_ocr(&av_cli::ocr_setup::SetupOcrParams {
        ocr_models_dir: Some(bad_target.clone()),
        from_dir: Some(bad_src),
        download: false,
        force: false,
        ..Default::default()
    })
    .unwrap();
    assert!(!bad_rep.ready);
    assert!(!bad_rep.instructions.contains("runtime is ready"));
    assert!(!bad_rep.files_status.iter().find(|f| f.name == "det.onnx").unwrap().valid);
    assert!(!bad_rep.files_status.iter().find(|f| f.name == "ppocr_keys_v1.txt").unwrap().valid);

    // Reject non-http(s) URLs in download mode before invoking curl (both model and ort_url)
    let bad_url_err = av_cli::ocr_setup::setup_ocr(&av_cli::ocr_setup::SetupOcrParams {
        ocr_models_dir: Some(bad_target.clone()),
        download: true,
        force: true,
        det_url: Some("-Kevil".into()),
        ..Default::default()
    })
    .unwrap_err();
    assert!(bad_url_err.to_string().contains("http:// or https://"));

    let bad_ort_url_err = av_cli::ocr_setup::setup_ocr(&av_cli::ocr_setup::SetupOcrParams {
        ocr_models_dir: Some(target_dir.clone()),
        download: true,
        force: false,
        ort_url: Some("file:///C:/evil.zip".into()),
        ..Default::default()
    })
    .unwrap_err();
    assert!(bad_ort_url_err.to_string().contains("http:// or https://"));

    // inspect_ort_dll / validate_ort_dll reject non-PE files and older System32 v1.17 DLL
    let dummy_dll = dir.path().join("dummy_ort.dll");
    std::fs::write(&dummy_dll, b"not-a-valid-dll").unwrap();
    assert!(!av_l10n::validate_ort_dll(&dummy_dll));
    assert!(av_l10n::inspect_ort_dll(&dummy_dll).is_err());

    #[cfg(windows)]
    {
        let sys_dll = Path::new(r"C:\Windows\System32\onnxruntime.dll");
        if sys_dll.is_file() {
            assert!(!av_l10n::validate_ort_dll(sys_dll));
            let err = av_l10n::inspect_ort_dll(sys_dll).unwrap_err();
            assert!(
                err.contains("does not support required ORT C API"),
                "expected C-ABI rejection for System32 onnxruntime.dll, got: {err}"
            );
        }
    }

    // Explicit non-existent directory passed to probe_paddle_dynamic must NOT fall back silently
    let missing_explicit = dir.path().join("does_not_exist_ppocr");
    let explicit_probe = av_l10n::probe_paddle_dynamic(Some(&missing_explicit));
    assert!(explicit_probe.models_dir.is_none());

    // MCP stdio test for av_setup_ocr
    let ledger_path = dir.path().join("setup_ocr_ledger.redb");
    let mcp_target = dir.path().join("mcp_ppocr_v4");
    let req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "av_setup_ocr",
            "arguments": {
                "ocr_models_dir": mcp_target,
                "from_dir": src_dir,
                "download": false
            }
        }
    });
    let mut out = Vec::new();
    let input = format!("{}\n", serde_json::to_string(&req).unwrap());
    serve_io(
        Cursor::new(input.as_bytes()),
        &mut out,
        AuditProfile::L10n,
        &ledger_path,
    )
    .unwrap();
    let resp: Value = serde_json::from_str(String::from_utf8(out).unwrap().trim()).unwrap();
    assert_eq!(resp["result"]["isError"], false);
    assert_eq!(
        resp["result"]["structuredContent"]["staged_files"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
}

fn create_mock_browser(dir: &Path, dark_png: &Path, light_png: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        let script = dir.join("mock_browser.cmd");
        let content = format!(
            "@echo off\r\n\
            setlocal enabledelayedexpansion\r\n\
            set \"OUT=\"\r\n\
            set \"SCHEME=0\"\r\n\
            :loop\r\n\
            if \"%~1\"==\"\" goto done\r\n\
            set \"A=%~1\"\r\n\
            if \"!A!\"==\"--screenshot\" (\r\n\
              shift\r\n\
              set \"OUT=%~1\"\r\n\
            ) else if \"!A:~0,13!\"==\"--screenshot=\" (\r\n\
              set \"OUT=!A:~13!\"\r\n\
            ) else if \"!A!\"==\"preferredColorScheme=1\" (\r\n\
              set \"SCHEME=1\"\r\n\
            ) else if \"!A!\"==\"--blink-settings=preferredColorScheme=1\" (\r\n\
              set \"SCHEME=1\"\r\n\
            )\r\n\
            shift\r\n\
            goto loop\r\n\
            :done\r\n\
            if not defined OUT exit /b 1\r\n\
            if \"!SCHEME!\"==\"1\" (\r\n\
              copy /Y \"{}\" \"!OUT!\" >nul\r\n\
            ) else (\r\n\
              copy /Y \"{}\" \"!OUT!\" >nul\r\n\
            )\r\n\
            exit /b 0\r\n",
            light_png.display(),
            dark_png.display()
        );
        std::fs::write(&script, content).unwrap();
        script
    }
    #[cfg(not(windows))]
    {
        use std::os::unix::fs::PermissionsExt;
        let script = dir.join("mock_browser.sh");
        let content = format!(
            "#!/bin/sh\n\
            OUT=\"\"\n\
            SCHEME=\"0\"\n\
            for arg in \"$@\"; do\n\
              case \"$arg\" in\n\
                --screenshot=*) OUT=\"${{arg#--screenshot=}}\" ;;\n\
                --blink-settings=preferredColorScheme=1) SCHEME=\"1\" ;;\n\
              esac\n\
            done\n\
            [ -n \"$OUT\" ] || exit 1\n\
            if [ \"$SCHEME\" = \"1\" ]; then\n\
              cp \"{}\" \"$OUT\"\n\
            else\n\
              cp \"{}\" \"$OUT\"\n\
            fi\n",
            light_png.display(),
            dark_png.display()
        );
        std::fs::write(&script, content).unwrap();
        let mut perms = std::fs::metadata(&script).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&script, perms).unwrap();
        script
    }
}

#[test]
fn capture_html_mock_and_real_browser_variants_blank_and_l10n() {
    let dir = tempdir().unwrap();

    // Verify URI encoding with spaces and query strings
    let spaced_dir = dir.path().join("Tiandi Jie Project");
    std::fs::create_dir_all(&spaced_dir).unwrap();
    let html_path = spaced_dir.join("monitor page.html");
    std::fs::write(
        &html_path,
        r#"<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  body { margin: 0; padding: 32px; background: #f4f6f8; color: #111827; font: 28px sans-serif; }
  .card { border: 2px solid #2563eb; padding: 16px; border-radius: 8px; }
  @media (prefers-color-scheme: dark) {
    body { background: #0f172a; color: #e2e8f0; }
    .card { border-color: #38bdf8; }
  }
</style>
</head>
<body>
  <div class="card">Status OK — Monitor</div>
</body>
</html>"#,
    )
    .unwrap();

    let uri = av_cli::html_capture::path_to_file_uri(&html_path, Some("tab=overview")).unwrap();
    assert!(uri.starts_with("file:///"));
    assert!(uri.contains("Tiandi%20Jie%20Project/monitor%20page.html?tab=overview"));
    assert!(!uri.contains("\\\\?\\"));

    // Prepare rich dark & light PNGs rendering crisp 2x bitmap "STATUS OK" (passes both geometric & live OCR checks) + solid-black PNG
    let mut rich_dark = image::RgbaImage::from_pixel(160, 80, image::Rgba([15, 23, 42, 255]));
    let mut rich_light = image::RgbaImage::from_pixel(160, 80, image::Rgba([244, 246, 248, 255]));
    let glyphs_5x7: [&[&str; 7]; 9] = [
        // S
        &["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
        // T
        &["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
        // A
        &["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
        // T
        &["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
        // U
        &["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
        // S
        &["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
        // space
        &["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
        // O
        &["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
        // K
        &["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    ];
    for (gi, g) in glyphs_5x7.iter().enumerate() {
        let gx = 14u32 + (gi as u32) * 12;
        for (ry, row) in g.iter().enumerate() {
            for (rx, ch) in row.bytes().enumerate() {
                if ch == b'1' {
                    for sy in 0..2u32 {
                        for sx in 0..2u32 {
                            let px = gx + (rx as u32) * 2 + sx;
                            let py = 22 + (ry as u32) * 2 + sy;
                            rich_dark.put_pixel(px, py, image::Rgba([226, 232, 240, 255]));
                            rich_light.put_pixel(px, py, image::Rgba([17, 24, 39, 255]));
                        }
                    }
                }
            }
        }
    }
    let solid_black = image::RgbaImage::from_pixel(160, 80, image::Rgba([0, 0, 0, 255]));

    let dark_png = dir.path().join("mock_dark.png");
    let light_png = dir.path().join("mock_light.png");
    let black_png = dir.path().join("mock_black.png");
    rich_dark.save_with_format(&dark_png, image::ImageFormat::Png).unwrap();
    rich_light.save_with_format(&light_png, image::ImageFormat::Png).unwrap();
    solid_black.save_with_format(&black_png, image::ImageFormat::Png).unwrap();

    let mock_ok = create_mock_browser(dir.path(), &dark_png, &light_png);
    let blank_dir = dir.path().join("blank_mock");
    std::fs::create_dir_all(&blank_dir).unwrap();
    let mock_blank = create_mock_browser(&blank_dir, &black_png, &black_png);

    // 1. Both variants + l10n check pass
    let out_ok = dir.path().join("out_ok");
    let rep_ok = av_cli::html_capture::capture_html(&av_cli::html_capture::CaptureHtmlParams {
        html_path: html_path.clone(),
        out_dir: Some(out_ok.clone()),
        width: 1280,
        height: 720,
        color_scheme: "both".into(),
        query: Some("tab=overview".into()),
        browser_bin: Some(mock_ok.clone()),
        check_l10n: true,
        target_lang: Some("pt-BR".into()),
        expected_text: Some("Status OK".into()),
        roi: Some([8, 12, 120, 40]),
        ..Default::default()
    })
    .unwrap();
    assert!(rep_ok.passed, "expected capture_html to pass: {rep_ok:#?}");
    assert_eq!(rep_ok.captures.len(), 2);
    assert_eq!(rep_ok.captures[0].color_scheme, "dark");
    assert_eq!(rep_ok.captures[1].color_scheme, "light");
    assert!(rep_ok.captures[0].metrics.mean_luma < rep_ok.captures[1].metrics.mean_luma);
    assert!(rep_ok.captures[0].l10n.is_some());
    assert!(rep_ok.captures[0].png_path.is_file());
    assert!(rep_ok.captures[1].png_path.is_file());

    // 2. Solid black frame triggers VIS_SOLID_OR_BLANK_FRAME + Neon XHigh hint
    let out_blank = dir.path().join("out_blank");
    let rep_blank = av_cli::html_capture::capture_html(&av_cli::html_capture::CaptureHtmlParams {
        html_path: html_path.clone(),
        out_dir: Some(out_blank),
        color_scheme: "dark".into(),
        browser_bin: Some(mock_blank),
        ..Default::default()
    })
    .unwrap();
    assert!(!rep_blank.passed);
    assert!(rep_blank.failed_rules.contains(&"VIS_SOLID_OR_BLANK_FRAME".to_string()));
    assert_eq!(rep_blank.recommended_model.model_id, "gemini-4-neon-xhigh");
    assert!(!rep_blank.diagnostics.is_empty());
    assert!(rep_blank.diagnostics[0].is_file());

    // 3. MCP av_capture_html over stdio (compact payload when verbose=false)
    let ledger_path = dir.path().join("html_mcp_ledger.redb");
    let out_mcp = dir.path().join("out_mcp");
    let mcp_req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "av_capture_html",
            "arguments": {
                "html_path": html_path,
                "out_dir": out_mcp,
                "color_scheme": "both",
                "browser_bin": mock_ok,
                "check_l10n": true,
                "target_lang": "pt-BR",
                "expected_text": "Status OK",
                "roi": [8, 12, 120, 40]
            }
        }
    });
    let mut mcp_out = Vec::new();
    let mcp_in = format!("{}\n", serde_json::to_string(&mcp_req).unwrap());
    serve_io(
        Cursor::new(mcp_in.as_bytes()),
        &mut mcp_out,
        AuditProfile::Visual,
        &ledger_path,
    )
    .unwrap();
    let mcp_resp: Value = serde_json::from_str(String::from_utf8(mcp_out).unwrap().trim()).unwrap();
    assert_eq!(mcp_resp["result"]["isError"], false);
    assert_eq!(mcp_resp["result"]["structuredContent"]["passed"], true);
    let compact_text = mcp_resp["result"]["content"][0]["text"].as_str().unwrap();
    assert!(!compact_text.contains('\n'));
    let compact_json: Value = serde_json::from_str(compact_text).unwrap();
    assert!(compact_json["captures"][0]["l10n"]["passed_rules"].as_u64().unwrap() >= 6);

    // 4. Real Edge/Chrome smoke test if installed on host (verifies dark vs light media query & non-blank PNG)
    if let Ok(real_browser) = av_cli::html_capture::resolve_headless_browser(None) {
        let out_real = dir.path().join("out_real");
        let rep_real = av_cli::html_capture::capture_html(&av_cli::html_capture::CaptureHtmlParams {
            html_path,
            out_dir: Some(out_real),
            width: 800,
            height: 480,
            color_scheme: "both".into(),
            virtual_time_ms: 800,
            timeout_ms: 20_000,
            browser_bin: Some(real_browser),
            ..Default::default()
        })
        .unwrap();
        assert!(rep_real.passed, "real headless capture failed: {rep_real:#?}");
        assert_eq!(rep_real.captures.len(), 2);
        assert!(rep_real.captures[0].png_path.is_file());
        assert!(rep_real.captures[1].png_path.is_file());
        assert!(
            rep_real.captures[0].metrics.mean_luma < rep_real.captures[1].metrics.mean_luma,
            "dark variant ({:.4}) should be darker than light variant ({:.4})",
            rep_real.captures[0].metrics.mean_luma,
            rep_real.captures[1].metrics.mean_luma
        );
    }
}

#[test]
fn cli_setup_ocr_and_capture_html_timeout_isolated_pid() {
    let dir = tempdir().unwrap();
    let src_dir = dir.path().join("src_models");
    let dst_dir = dir.path().join("dst_models");
    std::fs::create_dir_all(&src_dir).unwrap();
    std::fs::write(src_dir.join("det_v4.onnx"), b"\x08\x07det").unwrap();
    std::fs::write(src_dir.join("rec_v4.onnx"), b"\x08\x07rec").unwrap();
    let dict_content: String = (0..15).map(|i| format!("k{i}\n")).collect();
    std::fs::write(src_dir.join("custom_dict.txt"), dict_content).unwrap();

    let exe = env!("CARGO_BIN_EXE_agy-vision");
    let setup_out = Command::new(exe)
        .args([
            "setup-ocr",
            "--ocr-models-dir",
            dst_dir.to_str().unwrap(),
            "--from-dir",
            src_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        setup_out.status.success(),
        "setup-ocr CLI failed: {}",
        String::from_utf8_lossy(&setup_out.stderr)
    );
    let setup_json: Value = serde_json::from_slice(&setup_out.stdout).unwrap();
    assert_eq!(setup_json["staged_files"].as_array().unwrap().len(), 3);
    assert!(dst_dir.join("det.onnx").is_file());
    assert!(dst_dir.join("rec.onnx").is_file());
    assert!(dst_dir.join("ppocr_keys_v1.txt").is_file());

    // Timeout test using a hung mock script -> killed cleanly by spawned child PID
    let html_file = dir.path().join("hang.html");
    std::fs::write(&html_file, "<html><body>hang</body></html>").unwrap();

    #[cfg(windows)]
    let hang_bin = {
        let p = dir.path().join("hang_browser.cmd");
        std::fs::write(
            &p,
            "@echo off\r\npowershell -NoProfile -Command \"Start-Sleep -Seconds 4\"\r\n",
        )
        .unwrap();
        p
    };
    #[cfg(not(windows))]
    let hang_bin = {
        use std::os::unix::fs::PermissionsExt;
        let p = dir.path().join("hang_browser.sh");
        std::fs::write(&p, "#!/bin/sh\nsleep 30\n").unwrap();
        let mut perms = std::fs::metadata(&p).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&p, perms).unwrap();
        p
    };

    let err = av_cli::html_capture::capture_html(&av_cli::html_capture::CaptureHtmlParams {
        html_path: html_file,
        out_dir: Some(dir.path().join("hang_out")),
        timeout_ms: 1_000,
        browser_bin: Some(hang_bin),
        ..Default::default()
    })
    .unwrap_err();
    assert!(err.to_string().contains("timed out"), "unexpected error: {err}");
}

#[test]
fn verify_visual_cache_loop_fsm_diff_dom_and_mcp_token_budget() {
    use av_cli::verify::{MaxTokensMode, VerifyProfile, VerifyVisualParams, verify_visual};

    let dir = tempdir().unwrap();
    let ledger_path = dir.path().join("verify_ledger.redb");
    let ledger = QaLedger::open(&ledger_path).unwrap();

    // 1. Clean 128x128 UI image (card + crisp aligned glyphs) -> PASS, no diag_summary.png, ultra-lean <= 180 tokens
    let mut clean_img = image::RgbaImage::from_pixel(160, 96, image::Rgba([15, 23, 42, 255]));
    for y in 12..84 {
        for x in 12..148 {
            if x == 12 || x == 147 || y == 12 || y == 83 {
                clean_img.put_pixel(x, y, image::Rgba([56, 189, 248, 255]));
            }
        }
    }
    let glyphs_5x7: [&[&str; 7]; 6] = [
        &["01111", "10000", "10000", "01110", "00001", "00001", "11110"], // S
        &["11111", "00100", "00100", "00100", "00100", "00100", "00100"], // T
        &["01110", "10001", "10001", "11111", "10001", "10001", "10001"], // A
        &["11111", "00100", "00100", "00100", "00100", "00100", "00100"], // T
        &["01110", "10001", "10001", "10001", "10001", "10001", "01110"], // O
        &["10001", "10010", "10100", "11000", "10100", "10010", "10001"], // K
    ];
    for (gi, g) in glyphs_5x7.iter().enumerate() {
        let gx = 28u32 + (gi as u32) * 16;
        for (ry, row) in g.iter().enumerate() {
            for (rx, ch) in row.bytes().enumerate() {
                if ch == b'1' {
                    for sy in 0..2u32 {
                        for sx in 0..2u32 {
                            clean_img.put_pixel(
                                gx + (rx as u32) * 2 + sx,
                                40 + (ry as u32) * 2 + sy,
                                image::Rgba([241, 245, 249, 255]),
                            );
                        }
                    }
                }
            }
        }
    }
    let clean_png = dir.path().join("clean_ui.png");
    clean_img.save_with_format(&clean_png, image::ImageFormat::Png).unwrap();

    let out_clean = dir.path().join("out_clean");
    let rep_clean = verify_visual(
        Some(&ledger),
        &VerifyVisualParams {
            targets: vec![clean_png.clone()],
            out_dir: Some(out_clean.clone()),
            profile: VerifyProfile::Auto,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(rep_clean.passed, "expected clean UI image to pass: {rep_clean:#?}");
    assert_eq!(rep_clean.verdict, "PASS");
    assert!(rep_clean.diag_summary.is_none());
    assert!(!out_clean.join("diag_summary.png").exists());
    let compact_pass = serde_json::to_string(&rep_clean.to_compact_json()).unwrap();
    assert!(
        compact_pass.len() <= 500,
        "PASS compact JSON too large ({} bytes): {compact_pass}",
        compact_pass.len()
    );

    // 2. BLAKE3 cache hit on unchanged PNG -> fast (< 25ms in debug, < 5ms in release)
    let rep_cached = verify_visual(
        Some(&ledger),
        &VerifyVisualParams {
            targets: vec![clean_png.clone()],
            out_dir: Some(out_clean),
            profile: VerifyProfile::Auto,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(rep_cached.passed);
    assert_eq!(rep_cached.cache_hits, 1);

    // 3. Torture texture PNG (magenta #FF00FF checkerboard) -> TEX_MISSING_OR_CHECKERBOARD + diag_summary.png + Neon High
    let mut bad_tex = image::RgbaImage::new(128, 128);
    for y in 0..128u32 {
        for x in 0..128u32 {
            let is_mag = ((x / 16) + (y / 16)) % 2 == 0;
            let px = if is_mag {
                image::Rgba([255, 0, 255, 255])
            } else {
                image::Rgba([0, 0, 0, 255])
            };
            bad_tex.put_pixel(x, y, px);
        }
    }
    let bad_tex_png = dir.path().join("bad_tex_checker.png");
    bad_tex.save_with_format(&bad_tex_png, image::ImageFormat::Png).unwrap();

    // Also test before_targets regression detection (clean -> bad_tex)
    let out_fail = dir.path().join("out_fail");
    let rep_fail = verify_visual(
        Some(&ledger),
        &VerifyVisualParams {
            targets: vec![bad_tex_png.clone()],
            before_targets: vec![clean_png.clone()],
            profile: VerifyProfile::Texture,
            loop_id: Some("tex_loop".into()),
            project_id: Some("demo".into()),
            max_iterations: 4,
            out_dir: Some(out_fail.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!rep_fail.passed);
    assert_eq!(rep_fail.verdict, "FIX_AND_RETRY");
    assert_eq!(rep_fail.iteration, Some(1));
    assert_eq!(rep_fail.max_iterations, Some(4));
    assert_eq!(rep_fail.visual_inspector_model.as_deref(), Some("flash"));
    assert_eq!(rep_fail.fix_model.as_deref(), Some("Gemini Neon (High)"));
    assert!(out_fail.join("diag_summary.png").is_file());
    assert!(rep_fail.diff.as_ref().unwrap().regressions >= 1);
    assert!(
        rep_fail
            .defects
            .iter()
            .any(|d| d.rule == "TEX_MISSING_OR_CHECKERBOARD" && d.regression),
        "expected regression TEX_MISSING_OR_CHECKERBOARD in {rep_fail:#?}"
    );
    let compact_fail = serde_json::to_string(&rep_fail.to_compact_json()).unwrap();
    assert!(
        compact_fail.len() <= 2000,
        "FAIL compact JSON too large ({} bytes): {compact_fail}",
        compact_fail.len()
    );

    // 4. Loop FSM stagnation detection: repeat exact same broken target twice -> iter 2 FIX_AND_RETRY, iter 3 STAGNATED_ESCALATE
    let rep_iter2 = verify_visual(
        Some(&ledger),
        &VerifyVisualParams {
            targets: vec![bad_tex_png.clone()],
            profile: VerifyProfile::Texture,
            loop_id: Some("tex_loop".into()),
            project_id: Some("demo".into()),
            max_iterations: 4,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rep_iter2.verdict, "FIX_AND_RETRY");
    assert_eq!(rep_iter2.iteration, Some(2));
    assert_eq!(rep_iter2.delta.as_ref().unwrap().resolved_count, 0);

    let rep_iter3 = verify_visual(
        Some(&ledger),
        &VerifyVisualParams {
            targets: vec![bad_tex_png],
            profile: VerifyProfile::Texture,
            loop_id: Some("tex_loop".into()),
            project_id: Some("demo".into()),
            max_iterations: 4,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rep_iter3.verdict, "STAGNATED_ESCALATE");
    assert_eq!(rep_iter3.iteration, Some(3));
    assert_eq!(rep_iter3.fix_model.as_deref(), Some("Gemini Neon (XHigh)"));

    // Fixing target on next call resolves loop cleanly to PASS
    let rep_fixed = verify_visual(
        Some(&ledger),
        &VerifyVisualParams {
            targets: vec![clean_png.clone()],
            profile: VerifyProfile::Texture,
            loop_id: Some("tex_loop".into()),
            project_id: Some("demo".into()),
            max_iterations: 4,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rep_fixed.verdict, "PASS");
    assert!(rep_fixed.passed);

    // 5. Real headless HTML DOM telemetry + BLAKE3 HTML cache (if Edge/Chrome installed)
    if let Ok(real_browser) = av_cli::html_capture::resolve_headless_browser(None) {
        let broken_html = dir.path().join("broken_dom.html");
        std::fs::write(
            &broken_html,
            r#"<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  body { margin: 0; background: #0f172a; color: #f8fafc; font: 16px sans-serif; }
  .wide { width: 2200px; height: 24px; background: #1e293b; }
  .clip { width: 60px; overflow: hidden; white-space: nowrap; background: #334155; }
  .btn-a { position: fixed; left: 20px; top: 80px; width: 120px; height: 40px; }
  .btn-b { position: fixed; left: 60px; top: 90px; width: 120px; height: 40px; }
</style>
</head>
<body>
  <div class="wide">Horizontal overflow banner</div>
  <div class="clip">Super long clipped label that definitely overflows 60px</div>
  <img src="does_not_exist_12345.png" width="32" height="32">
  <button class="btn-a">Button A</button>
  <button class="btn-b">Button B</button>
</body>
</html>"#,
        )
        .unwrap();

        let dom_out = dir.path().join("dom_out");
        let rep_dom = verify_visual(
            Some(&ledger),
            &VerifyVisualParams {
                targets: vec![broken_html.clone()],
                profile: VerifyProfile::Ui,
                color_scheme: "dark".into(),
                width: 800,
                height: 600,
                out_dir: Some(dom_out.clone()),
                browser_bin: Some(real_browser.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!rep_dom.passed);
        assert_eq!(rep_dom.fix_model.as_deref(), Some("Gemini Hydrogen (High)"));
        assert!(dom_out.join("diag_summary.png").is_file());
        let rules: Vec<&str> = rep_dom.defects.iter().map(|d| d.rule.as_str()).collect();
        assert!(rules.contains(&"UI_DOM_OVERFLOW"), "missing UI_DOM_OVERFLOW in {rules:?}");
        assert!(rules.contains(&"UI_DOM_CLIPPED_TEXT"), "missing UI_DOM_CLIPPED_TEXT in {rules:?}");
        assert!(rules.contains(&"UI_DOM_BROKEN_IMAGE"), "missing UI_DOM_BROKEN_IMAGE in {rules:?}");
        assert!(rules.contains(&"UI_DOM_OVERLAP"), "missing UI_DOM_OVERLAP in {rules:?}");

        // Second verify_visual on unchanged HTML hits BLAKE3 cache without launching browser
        let rep_dom_cached = verify_visual(
            Some(&ledger),
            &VerifyVisualParams {
                targets: vec![broken_html],
                profile: VerifyProfile::Ui,
                color_scheme: "dark".into(),
                width: 800,
                height: 600,
                out_dir: Some(dom_out),
                browser_bin: Some(real_browser),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(rep_dom_cached.cache_hits, 1);
        assert!(!rep_dom_cached.passed);
    }

    // 6. MCP av_verify_visual over stdio + sidecar emission (drop in-process ledger lock first)
    drop(ledger);
    let mcp_req = json!({
        "jsonrpc": "2.0",
        "id": 99,
        "method": "tools/call",
        "params": {
            "name": "av_verify_visual",
            "arguments": {
                "targets": [clean_png],
                "max_tokens_mode": "compact"
            }
        }
    });
    let mut mcp_out = Vec::new();
    let mcp_in = format!("{}\n", serde_json::to_string(&mcp_req).unwrap());
    serve_io(
        Cursor::new(mcp_in.as_bytes()),
        &mut mcp_out,
        AuditProfile::Full,
        &ledger_path,
    )
    .unwrap();
    let mcp_resp: Value = serde_json::from_str(String::from_utf8(mcp_out).unwrap().trim()).unwrap();
    assert_eq!(mcp_resp["result"]["isError"], false, "unexpected MCP error: {mcp_resp}");
    assert_eq!(mcp_resp["result"]["structuredContent"]["verdict"], "PASS");
    let text_payload = mcp_resp["result"]["content"][0]["text"].as_str().unwrap();
    assert!(!text_payload.contains('\n'));
    assert!(text_payload.len() <= 500);

    // 7. CLI verify-visual (--targets alias used by recomp-lab + positional) & AGY_VISION_AUTOQA_DIR sidecar
    let sidecar_dir = dir.path().join("autoqa_sidecar");
    let exe = env!("CARGO_BIN_EXE_agy-vision");
    let cli_out = Command::new(exe)
        .env("AGY_VISION_AUTOQA_DIR", &sidecar_dir)
        .args([
            "verify-visual",
            "--ledger",
            ledger_path.to_str().unwrap(),
            "--targets",
            clean_png.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        cli_out.status.success(),
        "CLI verify-visual --targets failed: {}",
        String::from_utf8_lossy(&cli_out.stderr)
    );
    let cli_json: Value = serde_json::from_slice(&cli_out.stdout).unwrap();
    assert_eq!(cli_json["verdict"], "PASS");
    assert_eq!(cli_json["cache_hits"], 1);
    assert!(sidecar_dir.join("last-verify.json").is_file());
    assert!(sidecar_dir.join("verify-events.jsonl").is_file());
    let sidecar: Value =
        serde_json::from_str(&std::fs::read_to_string(sidecar_dir.join("last-verify.json")).unwrap())
            .unwrap();
    assert_eq!(sidecar["verdict"], "PASS");
    assert_eq!(sidecar["cacheHit"], true);

    // 8. Verify top-level DOM probe keeps window.parent === window & query string intact + single sidecar event per verify-visual
    if let Ok(real_browser) = av_cli::html_capture::resolve_headless_browser(None) {
        let top_html = dir.path().join("top_level_check.html");
        std::fs::write(
            &top_html,
            r#"<!DOCTYPE html><html><head><style>body{margin:0;padding:24px;background:#111;color:#eee;font:18px sans-serif}</style></head><body><div id="msg">init</div><script>if(window.parent===window && location.search.indexOf('theme=light')>=0){document.getElementById('msg').textContent='TOP_LEVEL_OK';}else{var b=document.createElement('img');b.src='missing_parent.png';document.body.appendChild(b);}</script></body></html>"#,
        )
        .unwrap();
        let cap_top = av_cli::html_capture::capture_html(&av_cli::html_capture::CaptureHtmlParams {
            html_path: top_html.clone(),
            out_dir: Some(dir.path().join("top_out")),
            width: 800,
            height: 600,
            color_scheme: "light".into(),
            query: Some("theme=light".into()),
            browser_bin: Some(real_browser),
            ..Default::default()
        })
        .unwrap();
        assert!(cap_top.passed, "expected top-level window.parent===window & query check to pass: {cap_top:#?}");

        let html_sidecar_dir = dir.path().join("html_sidecar");
        let vv_html = Command::new(exe)
            .env("AGY_VISION_AUTOQA_DIR", &html_sidecar_dir)
            .args([
                "verify-visual",
                "--ledger",
                ledger_path.to_str().unwrap(),
                "--color-scheme",
                "dark",
                "--query",
                "theme=light",
                top_html.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            vv_html.status.success(),
            "vv_html failed: stdout={} stderr={}",
            String::from_utf8_lossy(&vv_html.stdout),
            String::from_utf8_lossy(&vv_html.stderr)
        );
        let ev_lines: Vec<String> = std::fs::read_to_string(html_sidecar_dir.join("verify-events.jsonl"))
            .unwrap()
            .lines()
            .map(ToString::to_string)
            .collect();
        assert_eq!(ev_lines.len(), 1, "verify-visual on HTML must emit exactly 1 sidecar event, got: {ev_lines:?}");
    }
    let _ = MaxTokensMode::Compact;
}

#[test]
fn per_scene_frame_hash_delta_skip_invalidation_and_force_flags() {
    use av_cli::audit::{
        RunSceneOptions, compute_pixel_buffer_blake3, run_batch_with_options,
        run_scene_with_options,
    };
    use av_cli::verify::{VerifyProfile, VerifyVisualParams, verify_visual};

    let dir = tempdir().unwrap();
    let bin = dir.path().join("recomp_delta.exe");
    std::fs::write(&bin, b"recomp binary build v1").unwrap();

    let m_a = make_clean_scene(dir.path(), "delta_proj", "scene_a", &bin, false);
    let m_b = make_clean_scene(dir.path(), "delta_proj", "scene_b", &bin, false);
    let ledger_path = dir.path().join("delta_ledger.redb");
    let ledger = QaLedger::open(&ledger_path).unwrap();

    // 1. Initial full run on binary v1 -> PASS, not cached, records final_buffer_blake3
    let rep_a1 = run_scene(&ledger, &m_a, None, AuditProfile::Full, None).unwrap();
    assert!(rep_a1.passed, "initial scene_a must pass: {rep_a1:#?}");
    assert!(!rep_a1.cached_pixel_match);
    let hash_a1 = rep_a1
        .final_buffer_blake3
        .clone()
        .expect("expected final_buffer_blake3 on DumpAuditReport");
    assert_eq!(hash_a1.len(), 64);

    let rep_b1 = run_scene(&ledger, &m_b, None, AuditProfile::Full, None).unwrap();
    assert!(rep_b1.passed);
    assert!(!rep_b1.cached_pixel_match);

    // 2. Rebuild binary (v1 -> v2) -> binary_blake3 invalidates ledger to Stale (anti-shortcut intact!)
    std::fs::write(&bin, b"recomp binary build v2 (unrelated subsystem edit)").unwrap();
    let stale_status = ledger.suite_status("delta_proj", Some(&bin)).unwrap();
    assert!(!stale_status.ready_for_gallery);
    assert!(stale_status.scenes.iter().all(|s| s.status == SceneStatus::Stale));
    assert!(build_gallery(&ledger, "delta_proj", &dir.path().join("gal_blocked.html"), Some(&bin)).is_err());

    // 3. Re-run scene_a on binary v2 with bit-identical rendered pixels -> instant 0-token cached PASS!
    let rep_a2 = run_scene(&ledger, &m_a, None, AuditProfile::Full, None).unwrap();
    assert!(rep_a2.passed);
    assert!(rep_a2.cached_pixel_match, "identical pixels must hit deterministic pixel-hash cache");
    assert_eq!(rep_a2.final_buffer_blake3.as_deref(), Some(hash_a1.as_str()));
    assert_ne!(rep_a2.binary_blake3, rep_a1.binary_blake3);
    assert_eq!(rep_a2.recommended_model.subagent_model, "flash");

    // 4. Flip exactly 1 bit (LSB) of 1 channel of 1 pixel in scene_b/f0.rqabuf -> MUST miss cache & run full audit!
    let f0_b_path = dir.path().join("scene_b").join("f0.rqabuf");
    let mut f0_bytes = std::fs::read(&f0_b_path).unwrap();
    let hash_b_before = compute_pixel_buffer_blake3(&f0_b_path).unwrap();
    // Payload starts at byte 64; flip LSB of pixel (0, 0) R channel
    f0_bytes[64] ^= 0x01;
    std::fs::write(&f0_b_path, &f0_bytes).unwrap();
    let hash_b_after = compute_pixel_buffer_blake3(&f0_b_path).unwrap();
    assert_ne!(hash_b_before, hash_b_after, "1-bit pixel flip MUST change final_buffer_blake3");

    let rep_b2 = run_scene(&ledger, &m_b, None, AuditProfile::Full, None).unwrap();
    assert!(rep_b2.passed, "1-bit clean pixel shift should still pass full audit: {rep_b2:#?}");
    assert!(
        !rep_b2.cached_pixel_match,
        "1-bit pixel diff MUST cause cache miss and run full verification"
    );
    assert!(rep_b2.video.is_some(), "full verification must populate video report");

    // Gallery now unlocks on binary v2 after both scenes verified!
    let gal_ok = build_gallery(&ledger, "delta_proj", &dir.path().join("gal_v2.html"), Some(&bin)).unwrap();
    assert_eq!(gal_ok.scene_count, 2);

    // 5. Profile change (Full -> Visual) MUST miss cache
    let rep_a_vis = run_scene(&ledger, &m_a, None, AuditProfile::Visual, None).unwrap();
    assert!(rep_a_vis.passed);
    assert!(!rep_a_vis.cached_pixel_match, "profile change must miss pixel-pass cache");

    // Second run with Visual now hits cache
    let rep_a_vis_hit = run_scene(&ledger, &m_a, None, AuditProfile::Visual, None).unwrap();
    assert!(rep_a_vis_hit.passed);
    assert!(rep_a_vis_hit.cached_pixel_match);

    // 6. Explicit --no-cache and --force MUST bypass cache
    let rep_no_cache = run_scene_with_options(
        &ledger,
        &m_a,
        None,
        AuditProfile::Full,
        None,
        Duration::from_secs(30),
        &RunSceneOptions {
            no_cache: true,
            force: false,
        },
    )
    .unwrap();
    assert!(rep_no_cache.passed);
    assert!(!rep_no_cache.cached_pixel_match, "no_cache=true must bypass pixel cache");
    assert!(rep_no_cache.video.is_some());

    let rep_force = run_scene_with_options(
        &ledger,
        &m_a,
        None,
        AuditProfile::Full,
        None,
        Duration::from_secs(30),
        &RunSceneOptions {
            no_cache: false,
            force: true,
        },
    )
    .unwrap();
    assert!(rep_force.passed);
    assert!(!rep_force.cached_pixel_match, "force=true must bypass pixel cache");
    assert!(rep_force.video.is_some());

    // 7. run_batch_with_options aggregates cached_pixel_matches (2 cached by default, 0 with force)
    let batch_cached = run_batch_with_options(
        &ledger,
        &[m_a.clone(), m_b.clone()],
        None,
        AuditProfile::Full,
        &RunSceneOptions::default(),
    )
    .unwrap();
    assert!(batch_cached.passed);
    assert_eq!(batch_cached.cached_pixel_matches, 2);

    let batch_forced = run_batch_with_options(
        &ledger,
        &[m_a.clone(), m_b.clone()],
        None,
        AuditProfile::Full,
        &RunSceneOptions {
            no_cache: false,
            force: true,
        },
    )
    .unwrap();
    assert!(batch_forced.passed);
    assert_eq!(batch_forced.cached_pixel_matches, 0);

    // 8. L10N target_lang change MUST invalidate scene pixel cache
    let png_l10n = dir.path().join("dlg_delta.png");
    let mut img = image::RgbaImage::from_pixel(160, 64, image::Rgba([20, 30, 70, 255]));
    for x in (16..100).step_by(6) {
        for dy in 0..8 {
            img.put_pixel(x, 20 + dy, image::Rgba([245, 245, 245, 255]));
        }
        img.put_pixel(x + 1, 20, image::Rgba([245, 245, 245, 255]));
        img.put_pixel(x + 2, 20, image::Rgba([245, 245, 245, 255]));
        img.put_pixel(x + 2, 24, image::Rgba([245, 245, 245, 255]));
    }
    img.save_with_format(&png_l10n, image::ImageFormat::Png).unwrap();

    let l10n_manifest = dir.path().join("l10n_delta_manifest.json");
    let write_l10n_manifest = |lang: &str| {
        std::fs::write(
            &l10n_manifest,
            serde_json::to_string_pretty(&json!({
                "schema_version": 1,
                "project_id": "delta_l10n",
                "binary_path": bin.to_string_lossy(),
                "scene_id": "dlg_scene",
                "frames": [{ "frame_index": 0, "buffers": { "final": "dlg_delta.png" } }],
                "l10n": {
                    "target_lang": lang,
                    "enable_paddle_ocr": false,
                    "expected_boxes": [{
                        "expected_text": "Hello world!",
                        "roi": [8, 12, 140, 36],
                        "border_inset_px": 2
                    }]
                }
            }))
            .unwrap(),
        )
        .unwrap();
    };
    write_l10n_manifest("pt-BR");
    let l1 = run_scene(&ledger, &l10n_manifest, None, AuditProfile::L10n, None).unwrap();
    assert!(l1.passed);
    assert!(!l1.cached_pixel_match);

    let l2 = run_scene(&ledger, &l10n_manifest, None, AuditProfile::L10n, None).unwrap();
    assert!(l2.passed);
    assert!(l2.cached_pixel_match, "same target_lang + identical pixels must hit cache");

    write_l10n_manifest("en");
    let l3 = run_scene(&ledger, &l10n_manifest, None, AuditProfile::L10n, None).unwrap();
    assert!(l3.passed);
    assert!(!l3.cached_pixel_match, "changing target_lang MUST miss scene pixel cache");

    // 9. verify_visual: identical pixels -> cached_pixel_match=true; 1-bit diff -> miss;
    //    profile/target_lang change -> miss; no_cache/force -> miss; cross-compat with run_scene ledger
    let vv_m1 = verify_visual(
        Some(&ledger),
        &VerifyVisualParams {
            targets: vec![m_a.clone()],
            profile: VerifyProfile::Full,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(vv_m1.passed);
    assert!(
        vv_m1.cached_pixel_match,
        "verify_visual on manifest already passed in run_scene must hit SCENE_PIXEL_PASS_TABLE"
    );
    assert_eq!(vv_m1.to_compact_json()["cached_pixel_match"], json!(true));

    let vv_png1 = verify_visual(
        Some(&ledger),
        &VerifyVisualParams {
            targets: vec![png_l10n.clone()],
            profile: VerifyProfile::Ui,
            target_lang: Some("pt-BR".into()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(vv_png1.passed);
    assert!(!vv_png1.cached_pixel_match);
    let png_hash1 = vv_png1.final_buffer_blake3.clone().unwrap();

    let vv_png2 = verify_visual(
        Some(&ledger),
        &VerifyVisualParams {
            targets: vec![png_l10n.clone()],
            profile: VerifyProfile::Ui,
            target_lang: Some("pt-BR".into()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(vv_png2.passed);
    assert!(vv_png2.cached_pixel_match);
    assert_eq!(vv_png2.cache_hits, 1);

    // Changing target_lang in verify_visual MUST miss cache
    let vv_png_lang = verify_visual(
        Some(&ledger),
        &VerifyVisualParams {
            targets: vec![png_l10n.clone()],
            profile: VerifyProfile::Ui,
            target_lang: Some("en".into()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(vv_png_lang.passed);
    assert!(!vv_png_lang.cached_pixel_match);
    assert_eq!(vv_png_lang.cache_hits, 0);

    // Changing profile in verify_visual MUST miss cache
    let vv_png_prof = verify_visual(
        Some(&ledger),
        &VerifyVisualParams {
            targets: vec![png_l10n.clone()],
            profile: VerifyProfile::Game,
            target_lang: Some("pt-BR".into()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(vv_png_prof.passed);
    assert!(!vv_png_prof.cached_pixel_match);
    assert_eq!(vv_png_prof.cache_hits, 0);

    // Explicit force=true & no_cache=true MUST miss cache
    let vv_png_force = verify_visual(
        Some(&ledger),
        &VerifyVisualParams {
            targets: vec![png_l10n.clone()],
            profile: VerifyProfile::Ui,
            target_lang: Some("pt-BR".into()),
            force: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(vv_png_force.passed);
    assert!(!vv_png_force.cached_pixel_match);
    assert_eq!(vv_png_force.cache_hits, 0);

    // 1-bit pixel flip in PNG MUST miss cache
    let p0 = img.get_pixel_mut(0, 0);
    p0[0] ^= 0x01;
    img.save_with_format(&png_l10n, image::ImageFormat::Png).unwrap();
    let vv_png_1bit = verify_visual(
        Some(&ledger),
        &VerifyVisualParams {
            targets: vec![png_l10n.clone()],
            profile: VerifyProfile::Ui,
            target_lang: Some("pt-BR".into()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(vv_png_1bit.passed);
    assert!(!vv_png_1bit.cached_pixel_match);
    assert_eq!(vv_png_1bit.cache_hits, 0);
    assert_ne!(vv_png_1bit.final_buffer_blake3.as_deref(), Some(png_hash1.as_str()));

    // 10. Failed scene MUST NOT hit PASS pixel cache & clears any prior PASS entry
    let m_fail_check = make_clean_scene(dir.path(), "delta_proj", "scene_a", &bin, true);
    let rep_a_fail = run_scene(&ledger, &m_fail_check, None, AuditProfile::Full, None).unwrap();
    assert!(!rep_a_fail.passed);
    assert!(!rep_a_fail.cached_pixel_match);
    // Re-running the same failing pixels must still fail and never claim cached_pixel_match
    let rep_a_fail2 = run_scene(&ledger, &m_fail_check, None, AuditProfile::Full, None).unwrap();
    assert!(!rep_a_fail2.passed);
    assert!(!rep_a_fail2.cached_pixel_match);
    // Restore clean scene_a and re-pass for CLI/MCP checks below
    let m_a = make_clean_scene(dir.path(), "delta_proj", "scene_a", &bin, false);
    let rep_a_restored = run_scene(&ledger, &m_a, None, AuditProfile::Full, None).unwrap();
    assert!(rep_a_restored.passed);
    assert!(!rep_a_restored.cached_pixel_match);

    // 11. PNG container invariance: different PNG compression level for identical pixels -> SAME final_buffer_blake3 & cache hit
    let png_fast = dir.path().join("same_pixels_fast.png");
    let png_best = dir.path().join("same_pixels_best.png");
    {
        use image::ImageEncoder;
        use image::codecs::png::{CompressionType, FilterType, PngEncoder};
        let f_fast = std::fs::File::create(&png_fast).unwrap();
        PngEncoder::new_with_quality(f_fast, CompressionType::Fast, FilterType::NoFilter)
            .write_image(img.as_raw(), img.width(), img.height(), image::ExtendedColorType::Rgba8)
            .unwrap();
        let f_best = std::fs::File::create(&png_best).unwrap();
        PngEncoder::new_with_quality(f_best, CompressionType::Best, FilterType::Adaptive)
            .write_image(img.as_raw(), img.width(), img.height(), image::ExtendedColorType::Rgba8)
            .unwrap();
    }
    assert_ne!(
        std::fs::read(&png_fast).unwrap(),
        std::fs::read(&png_best).unwrap(),
        "PNG container bytes should differ across compression modes"
    );
    assert_eq!(
        compute_pixel_buffer_blake3(&png_fast).unwrap(),
        compute_pixel_buffer_blake3(&png_best).unwrap(),
        "identical RGBA pixels must produce identical final_buffer_blake3 regardless of PNG container compression"
    );
    let vv_fast = verify_visual(
        Some(&ledger),
        &VerifyVisualParams {
            targets: vec![png_fast],
            profile: VerifyProfile::Ui,
            target_lang: Some("pt-BR".into()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(vv_fast.passed);
    assert!(vv_fast.cached_pixel_match, "identical pixels already cached by vv_png_1bit must hit cache");

    // 12. CLI --no-cache / --force + MCP av_run_scene / av_run_batch / av_verify_visual round-trip
    drop(ledger);
    let sidecar_dir = dir.path().join("delta_sidecar");
    let exe = env!("CARGO_BIN_EXE_agy-vision");

    let cli_hit = Command::new(exe)
        .env("AGY_VISION_AUTOQA_DIR", &sidecar_dir)
        .args([
            "run-scene",
            "--ledger",
            ledger_path.to_str().unwrap(),
            "--manifest",
            m_a.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(cli_hit.status.success());
    let cli_hit_json: Value = serde_json::from_slice(&cli_hit.stdout).unwrap();
    assert_eq!(cli_hit_json["cached_pixel_match"], json!(true));

    let cli_no_cache = Command::new(exe)
        .env("AGY_VISION_AUTOQA_DIR", &sidecar_dir)
        .args([
            "run-scene",
            "--ledger",
            ledger_path.to_str().unwrap(),
            "--manifest",
            m_a.to_str().unwrap(),
            "--no-cache",
        ])
        .output()
        .unwrap();
    assert!(cli_no_cache.status.success());
    let cli_nc_json: Value = serde_json::from_slice(&cli_no_cache.stdout).unwrap();
    assert!(cli_nc_json.get("cached_pixel_match").is_none());

    let mcp_req = format!(
        "{}\n{}\n{}\n",
        json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": { "name": "av_run_batch", "arguments": { "manifests": [m_a, m_b] } }
        }),
        json!({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": { "name": "av_verify_visual", "arguments": { "targets": [png_l10n.clone()], "profile": "ui", "target_lang": "pt-BR", "force": true } }
        }),
        json!({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": { "name": "av_verify_visual", "arguments": { "targets": [png_l10n], "profile": "ui", "target_lang": "pt-BR" } }
        })
    );
    let mut mcp_out = Vec::new();
    serve_io(
        Cursor::new(mcp_req.as_bytes()),
        &mut mcp_out,
        AuditProfile::Full,
        &ledger_path,
    )
    .unwrap();
    let resps: Vec<Value> = String::from_utf8(mcp_out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(resps.len(), 3);
    assert_eq!(resps[0]["result"]["structuredContent"]["cached_pixel_matches"], 2);
    assert_eq!(resps[1]["result"]["structuredContent"]["cache_hits"], 0);
    assert!(resps[1]["result"]["structuredContent"].get("cached_pixel_match").is_none());
    assert_eq!(resps[2]["result"]["structuredContent"]["cache_hits"], 1);
    assert_eq!(resps[2]["result"]["structuredContent"]["cached_pixel_match"], json!(true));
    let compact_hit_text: Value =
        serde_json::from_str(resps[2]["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(compact_hit_text["cached_pixel_match"], json!(true));
}

#[test]
fn regression_analise_l10n_aux_audio_semantic_html_and_single_row_overwrite() {
    use av_cli::audit::compute_pixel_buffer_blake3;
    use av_cli::verify::{VerifyProfile, VerifyVisualParams, verify_visual};

    let dir = tempdir().unwrap();
    let ledger = QaLedger::open(dir.path().join("reg_ledger.redb")).unwrap();
    let bin = dir.path().join("game_reg.exe");
    std::fs::write(&bin, b"reg binary v1").unwrap();

    // 1. Regression (Finding #2): identical pixels with different hdr.semantic (Final vs UiPlane)
    //    MUST produce different pixel hashes and MUST NOT falsely hit verify_visual cache.
    let (w, h) = (32u32, 32u32);
    let flags = FLAG_TOP_LEFT_ORIGIN | FLAG_SRGB;
    let pixels = vec![[120u8, 150, 180, 255]; (w * h) as usize];
    let buf_final = dir.path().join("same_final.rqabuf");
    let buf_ui = dir.path().join("same_ui.rqabuf");
    write_rqabuf_rgba8(&buf_final, w, h, 0, RqaSemantic::Final, 0, flags, &pixels).unwrap();
    write_rqabuf_rgba8(&buf_ui, w, h, 0, RqaSemantic::UiPlane, 0, flags, &pixels).unwrap();

    let h_final = compute_pixel_buffer_blake3(&buf_final).unwrap();
    let h_ui = compute_pixel_buffer_blake3(&buf_ui).unwrap();
    assert_ne!(
        h_final, h_ui,
        "hdr.semantic (Final vs UiPlane) MUST change compute_pixel_buffer_blake3"
    );

    let vv_f = verify_visual(
        Some(&ledger),
        &VerifyVisualParams {
            targets: vec![buf_final],
            profile: VerifyProfile::Game,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(vv_f.cache_hits, 0);

    let vv_u = verify_visual(
        Some(&ledger),
        &VerifyVisualParams {
            targets: vec![buf_ui],
            profile: VerifyProfile::Game,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        vv_u.cache_hits, 0,
        "UiPlane buffer with identical pixels to Final MUST NOT hit Final cache"
    );

    // 2. Regression (Findings #1 & #6): AuditProfile::L10n MUST invalidate when UiPlane/ScenePostFx
    //    or audio.wav mutates, AND config edits must overwrite in-place (no orphan rows).
    let l10n_dir = dir.path().join("l10n_aux");
    std::fs::create_dir_all(&l10n_dir).unwrap();

    let png_path = l10n_dir.join("dlg.png");
    let mut img = image::RgbaImage::from_pixel(160, 64, image::Rgba([20, 30, 70, 255]));
    for x in (16..100).step_by(6) {
        for dy in 0..8 {
            img.put_pixel(x, 20 + dy, image::Rgba([245, 245, 245, 255]));
        }
        img.put_pixel(x + 1, 20, image::Rgba([245, 245, 245, 255]));
        img.put_pixel(x + 2, 20, image::Rgba([245, 245, 245, 255]));
        img.put_pixel(x + 2, 24, image::Rgba([245, 245, 245, 255]));
    }
    img.save_with_format(&png_path, image::ImageFormat::Png).unwrap();

    let ui_path = l10n_dir.join("ui.rqabuf");
    let mut ui_px = vec![[0u8, 0, 0, 0]; (160 * 64) as usize];
    for y in 16..32 {
        for x in 16..48 {
            ui_px[(y * 160 + x) as usize] = [240, 240, 240, 255];
        }
    }
    write_rqabuf_rgba8(&ui_path, 160, 64, 0, RqaSemantic::UiPlane, 0, flags, &ui_px).unwrap();

    let wav_path = l10n_dir.join("voice.wav");
    let sr = 48_000u32;
    let frames = (sr / 8) as usize;
    let mut samples = vec![0.0f32; frames * 2];
    write_wav_f32_stereo(&wav_path, sr, &samples).unwrap();

    let manifest_path = l10n_dir.join("manifest.json");
    std::fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&json!({
            "schema_version": 1,
            "project_id": "l10n_aux_proj",
            "binary_path": bin.to_string_lossy(),
            "scene_id": "scene_l10n_aux",
            "frames": [{
                "frame_index": 0,
                "buffers": { "final": "dlg.png", "ui_plane": "ui.rqabuf" }
            }],
            "audio": { "wav_path": "voice.wav" },
            "l10n": {
                "target_lang": "pt-BR",
                "enable_paddle_ocr": false,
                "expected_boxes": [{
                    "expected_text": "Hello world!",
                    "roi": [8, 12, 140, 36],
                    "border_inset_px": 2
                }]
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let r1 = run_scene(&ledger, &manifest_path, None, AuditProfile::L10n, None).unwrap();
    assert!(r1.passed, "initial L10n run must pass: {r1:#?}");
    assert!(!r1.cached_pixel_match);

    let r2 = run_scene(&ledger, &manifest_path, None, AuditProfile::L10n, None).unwrap();
    assert!(r2.passed);
    assert!(r2.cached_pixel_match, "identical L10n inputs must hit cache");

    // Mutate 1 bit in UiPlane while keeping Final PNG untouched -> MUST miss L10n cache!
    ui_px[0][0] ^= 0x01;
    write_rqabuf_rgba8(&ui_path, 160, 64, 0, RqaSemantic::UiPlane, 0, flags, &ui_px).unwrap();
    let r3 = run_scene(&ledger, &manifest_path, None, AuditProfile::L10n, None).unwrap();
    assert!(r3.passed);
    assert!(
        !r3.cached_pixel_match,
        "mutating UiPlane MUST invalidate AuditProfile::L10n cache"
    );

    // Mutate audio.wav while keeping Final + UiPlane untouched -> MUST miss L10n cache!
    samples[10] = 0.05;
    write_wav_f32_stereo(&wav_path, sr, &samples).unwrap();
    let r4 = run_scene(&ledger, &manifest_path, None, AuditProfile::L10n, None).unwrap();
    assert!(r4.passed);
    assert!(
        !r4.cached_pixel_match,
        "mutating audio.wav MUST invalidate AuditProfile::L10n cache"
    );

    // Finding #6: all config overwrites for (project, scene, l10n, pt-BR) keep exactly 1 row (no orphan accumulation)
    assert_eq!(
        ledger
            .count_scene_pixel_pass_rows("l10n_aux_proj", "scene_l10n_aux")
            .unwrap(),
        1,
        "config/aux/audio edits must overwrite the single (project, scene, profile, lang) row cleanly"
    );

    // 3. Regression (Finding #3): verify_visual on a failing manifest clears SCENE_PIXEL_PASS_TABLE
    //    and never falls back to a stale AUDIT_CACHE_TABLE pass.
    let m_dual = make_clean_scene(dir.path(), "dual_proj", "dual_scene", &bin, false);
    let d1 = verify_visual(
        Some(&ledger),
        &VerifyVisualParams {
            targets: vec![m_dual.clone()],
            profile: VerifyProfile::Full,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(d1.passed);
    assert!(!d1.cached_pixel_match);

    let d2 = verify_visual(
        Some(&ledger),
        &VerifyVisualParams {
            targets: vec![m_dual.clone()],
            profile: VerifyProfile::Full,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(d2.passed);
    assert!(d2.cached_pixel_match);

    let m_dual_fail = make_clean_scene(dir.path(), "dual_proj", "dual_scene", &bin, true);
    let d3 = verify_visual(
        Some(&ledger),
        &VerifyVisualParams {
            targets: vec![m_dual_fail],
            profile: VerifyProfile::Full,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!d3.passed);
    assert!(!d3.cached_pixel_match);
    assert_eq!(
        ledger
            .count_scene_pixel_pass_rows("dual_proj", "dual_scene")
            .unwrap(),
        0,
        "failing manifest verify_visual MUST clear SCENE_PIXEL_PASS_TABLE"
    );

    // 4. Regression (Finding #5): HTML verify_visual cache hit MUST keep cached_pixel_match = false
    if let Ok(real_browser) = av_cli::html_capture::resolve_headless_browser(None) {
        let clean_html = dir.path().join("clean_html_cache.html");
        std::fs::write(
            &clean_html,
            r#"<!DOCTYPE html><html><head><meta charset="utf-8"><style>body{margin:0;padding:32px;background:#0f172a;color:#f8fafc;font:18px/1.5 sans-serif}.card{padding:20px;border:1px solid #334155;border-radius:8px;background:#1e293b}</style></head><body><div class="card">Clean UI card with crisp readable text</div></body></html>"#,
        )
        .unwrap();

        let h1 = verify_visual(
            Some(&ledger),
            &VerifyVisualParams {
                targets: vec![clean_html.clone()],
                profile: VerifyProfile::Ui,
                color_scheme: "dark".into(),
                width: 800,
                height: 600,
                browser_bin: Some(real_browser.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(h1.passed, "clean HTML must pass: {h1:#?}");
        assert_eq!(h1.cache_hits, 0);
        assert!(!h1.cached_pixel_match);

        let h2 = verify_visual(
            Some(&ledger),
            &VerifyVisualParams {
                targets: vec![clean_html],
                profile: VerifyProfile::Ui,
                color_scheme: "dark".into(),
                width: 800,
                height: 600,
                browser_bin: Some(real_browser),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(h2.passed);
        assert_eq!(h2.cache_hits, 1, "HTML bundle cache must still hit");
        assert!(
            !h2.cached_pixel_match,
            "HTML (non-pixel) target MUST NOT report cached_pixel_match=true"
        );
        assert!(
            h2.to_compact_json().get("cached_pixel_match").is_none(),
            "compact JSON for HTML must omit cached_pixel_match"
        );
    }
}
