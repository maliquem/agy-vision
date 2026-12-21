use av_format::{
    DumpManifest, FLAG_PREMULTIPLIED_ALPHA, FLAG_SRGB, FLAG_TOP_LEFT_ORIGIN, RqaSemantic,
    write_rqabuf_r32f, write_rqabuf_rgba8, write_rqabuf_rgba16f,
};
use av_video::{BBox, audit_manifest};
use std::path::Path;
use tempfile::tempdir;

fn write_manifest(dir: &Path, json: &str) -> DumpManifest {
    let path = dir.join("manifest.json");
    std::fs::write(&path, json).unwrap();
    DumpManifest::from_file(&path).unwrap()
}

#[test]
fn clean_scene_passes_all_video_rules() {
    let dir = tempdir().unwrap();
    let (w, h) = (80u32, 64u32);
    let flags = FLAG_TOP_LEFT_ORIGIN | FLAG_SRGB;

    let scene = vec![[110u8, 130, 150, 255]; (w * h) as usize];
    let mut ui = vec![[0u8, 0, 0, 0]; (w * h) as usize];
    let mut final_px = scene.clone();

    // Opaque UI box at (10..30, 10..26)
    for y in 10..26 {
        for x in 10..30 {
            let idx = (y * w + x) as usize;
            ui[idx] = [230, 210, 40, 255];
            final_px[idx] = [230, 210, 40, 255];
        }
    }

    let fog = vec![0.08f32; (w * h) as usize];
    // Properly fog-attenuated AO: 1.0 - 0.5 * 0.08 = 0.96
    let ao = vec![0.96f32; (w * h) as usize];

    write_rqabuf_rgba8(dir.path().join("scene_raw.rqabuf"), w, h, 0, RqaSemantic::SceneRaw, 0, flags, &scene).unwrap();
    write_rqabuf_rgba8(dir.path().join("scene_post.rqabuf"), w, h, 0, RqaSemantic::ScenePostFx, 0, flags, &scene).unwrap();
    write_rqabuf_rgba8(dir.path().join("ui.rqabuf"), w, h, 0, RqaSemantic::UiPlane, 0, flags, &ui).unwrap();
    write_rqabuf_rgba8(dir.path().join("f0_final.rqabuf"), w, h, 0, RqaSemantic::Final, 0, flags, &final_px).unwrap();
    write_rqabuf_rgba8(dir.path().join("f1_final.rqabuf"), w, h, 0, RqaSemantic::Final, 1, flags, &final_px).unwrap();
    write_rqabuf_rgba8(dir.path().join("native.rqabuf"), w, h, 0, RqaSemantic::Native1x, 0, flags, &final_px).unwrap();
    write_rqabuf_r32f(dir.path().join("fog.rqabuf"), w, h, 0, RqaSemantic::FogTrans, 0, FLAG_TOP_LEFT_ORIGIN, &fog).unwrap();
    write_rqabuf_r32f(dir.path().join("ao.rqabuf"), w, h, 0, RqaSemantic::AoRaw, 0, FLAG_TOP_LEFT_ORIGIN, &ao).unwrap();

    let manifest = write_manifest(
        dir.path(),
        r#"{
            "schema_version": 1,
            "project_id": "clean_proj",
            "binary_blake3": "1111111111111111111111111111111111111111111111111111111111111111",
            "scene_id": "clean_town",
            "scene_static": true,
            "backend": "vulkan",
            "frame_graph_order": ["geometry", "ssao", "fog", "bloom", "tonemap", "ui_composite"],
            "telemetry": { "validation_errors": 0, "nan_vertex_rejections": 0, "audio_ring_underruns": 0 },
            "frames": [
                {
                    "frame_index": 0,
                    "buffers": {
                        "scene_raw": "scene_raw.rqabuf",
                        "scene_postfx": "scene_post.rqabuf",
                        "ui_plane": "ui.rqabuf",
                        "final": "f0_final.rqabuf",
                        "native_1x": "native.rqabuf",
                        "fog_trans": "fog.rqabuf",
                        "ao_raw": "ao.rqabuf"
                    }
                },
                {
                    "frame_index": 1,
                    "buffers": { "final": "f1_final.rqabuf" }
                }
            ]
        }"#,
    );

    let report = audit_manifest(&manifest, dir.path(), dir.path()).unwrap();
    assert!(report.passed, "expected clean scene to pass: {:#?}", report.findings);
    assert!(report.diagnostics.is_empty());
}

#[test]
fn ui_postfx_bleed_reports_exact_bbox_and_2x2_diag_png() {
    let dir = tempdir().unwrap();
    let (w, h) = (96u32, 72u32);
    let flags = FLAG_TOP_LEFT_ORIGIN | FLAG_SRGB;

    let scene = vec![[40u8, 60, 80, 255]; (w * h) as usize];
    let mut ui = vec![[0u8, 0, 0, 0]; (w * h) as usize];
    let mut final_px = scene.clone();

    // Opaque UI panel covering (10..60, 10..50)
    for y in 10..50 {
        for x in 10..60 {
            let idx = (y * w + x) as usize;
            ui[idx] = [180, 180, 180, 255];
            final_px[idx] = [180, 180, 180, 255];
        }
    }
    // Inject Bloom bleed strictly inside exact rectangle x=18..32 (w=14), y=22..31 (h=9)
    for y in 22..31 {
        for x in 18..32 {
            let idx = (y * w + x) as usize;
            final_px[idx] = [255, 230, 210, 255];
        }
    }

    write_rqabuf_rgba8(dir.path().join("post.rqabuf"), w, h, 0, RqaSemantic::ScenePostFx, 0, flags, &scene).unwrap();
    write_rqabuf_rgba8(dir.path().join("ui.rqabuf"), w, h, 0, RqaSemantic::UiPlane, 0, flags, &ui).unwrap();
    write_rqabuf_rgba8(dir.path().join("final.rqabuf"), w, h, 0, RqaSemantic::Final, 0, flags, &final_px).unwrap();

    let manifest = write_manifest(
        dir.path(),
        r#"{
            "schema_version": 1,
            "project_id": "ui_proj",
            "binary_blake3": "2222222222222222222222222222222222222222222222222222222222222222",
            "scene_id": "hud_bleed",
            "frame_graph_order": ["geometry", "ui_composite", "bloom"],
            "frames": [{
                "frame_index": 0,
                "buffers": {
                    "scene_postfx": "post.rqabuf",
                    "ui_plane": "ui.rqabuf",
                    "final": "final.rqabuf"
                }
            }]
        }"#,
    );

    let report = audit_manifest(&manifest, dir.path(), dir.path()).unwrap();
    assert!(!report.passed);

    let finding = report
        .findings
        .iter()
        .find(|f| f.rule_id == "VIS_UI_POSTFX_BLEED")
        .expect("VIS_UI_POSTFX_BLEED finding");
    assert!(!finding.passed);
    assert_eq!(finding.offending_pixels, 14 * 9);
    assert_eq!(
        finding.worst_bbox_px,
        Some(BBox {
            x: 18,
            y: 22,
            width: 14,
            height: 9
        })
    );

    let diag_path = finding
        .diagnostic_png
        .as_ref()
        .expect("diag_VIS_UI_POSTFX_BLEED.png");
    assert_eq!(
        diag_path.file_name().unwrap().to_str().unwrap(),
        "diag_VIS_UI_POSTFX_BLEED.png"
    );
    let diag_img = image::open(diag_path).unwrap();
    assert_eq!(diag_img.width(), w * 2);
    assert_eq!(diag_img.height(), h * 2);
}

#[test]
fn ui_premultiplied_alpha_linear_passes_without_false_positive() {
    let dir = tempdir().unwrap();
    let (w, h) = (32u32, 32u32);
    let mut scene = vec![[0.5f32, 0.25, 0.25, 1.0]; (w * h) as usize];
    // Premultiplied alpha 0.96: ui_rgb = straight * 0.96
    let ui = vec![[0.768f32, 0.192, 0.096, 0.96]; (w * h) as usize];
    let mut fin = vec![[0.768 + 0.5 * 0.04, 0.192 + 0.25 * 0.04, 0.096 + 0.25 * 0.04, 1.0]; (w * h) as usize];
    // Vary right half of scene so Final is a non-blank frame while preserving exact premul math
    for y in 0..h {
        for x in w / 2..w {
            let idx = (y * w + x) as usize;
            scene[idx] = [0.1, 0.8, 0.9, 1.0];
            fin[idx] = [0.768 + 0.1 * 0.04, 0.192 + 0.8 * 0.04, 0.096 + 0.9 * 0.04, 1.0];
        }
    }

    write_rqabuf_rgba16f(dir.path().join("post.rqabuf"), w, h, 0, RqaSemantic::ScenePostFx, 0, FLAG_TOP_LEFT_ORIGIN, &scene).unwrap();
    write_rqabuf_rgba16f(dir.path().join("ui.rqabuf"), w, h, 0, RqaSemantic::UiPlane, 0, FLAG_TOP_LEFT_ORIGIN | FLAG_PREMULTIPLIED_ALPHA, &ui).unwrap();
    write_rqabuf_rgba16f(dir.path().join("final.rqabuf"), w, h, 0, RqaSemantic::Final, 0, FLAG_TOP_LEFT_ORIGIN, &fin).unwrap();

    let manifest = write_manifest(
        dir.path(),
        r#"{
            "schema_version": 1,
            "project_id": "premul_proj",
            "binary_blake3": "2222222222222222222222222222222222222222222222222222222222222222",
            "scene_id": "premul_ok",
            "frames": [{
                "frame_index": 0,
                "buffers": { "scene_postfx": "post.rqabuf", "ui_plane": "ui.rqabuf", "final": "final.rqabuf" }
            }]
        }"#,
    );
    let report = audit_manifest(&manifest, dir.path(), dir.path()).unwrap();
    assert!(report.passed, "{:#?}", report.findings);
}

#[test]
fn ao_over_dense_fog_triggers_rule_and_2x2_diag_png() {
    let dir = tempdir().unwrap();
    let (w, h) = (80u32, 64u32);

    // Clear air (t=0.9) outside, dense fog (t=0.08) + strong unattenuated AO (ao=0.18) inside (12..32, 16..36)
    let mut fog = vec![0.90f32; (w * h) as usize];
    let mut ao = vec![0.95f32; (w * h) as usize];
    for y in 16..36 {
        for x in 12..32 {
            let idx = (y * w + x) as usize;
            fog[idx] = 0.08;
            ao[idx] = 0.18; // attenuation = 0.82 >> 0.08 + 0.05
        }
    }

    write_rqabuf_r32f(dir.path().join("fog.rqabuf"), w, h, 0, RqaSemantic::FogTrans, 0, FLAG_TOP_LEFT_ORIGIN, &fog).unwrap();
    write_rqabuf_r32f(dir.path().join("ao.rqabuf"), w, h, 0, RqaSemantic::AoRaw, 0, FLAG_TOP_LEFT_ORIGIN, &ao).unwrap();

    let manifest = write_manifest(
        dir.path(),
        r#"{
            "schema_version": 1,
            "project_id": "fog_proj",
            "binary_blake3": "3333333333333333333333333333333333333333333333333333333333333333",
            "scene_id": "mist_valley",
            "frames": [{
                "frame_index": 0,
                "buffers": { "fog_trans": "fog.rqabuf", "ao_raw": "ao.rqabuf" }
            }]
        }"#,
    );

    let report = audit_manifest(&manifest, dir.path(), dir.path()).unwrap();
    assert!(!report.passed);

    let finding = report
        .findings
        .iter()
        .find(|f| f.rule_id == "VIS_AO_OVER_FOG")
        .expect("VIS_AO_OVER_FOG finding");
    assert!(!finding.passed);
    assert_eq!(finding.offending_pixels, 20 * 20);
    assert_eq!(
        finding.worst_bbox_px,
        Some(BBox {
            x: 12,
            y: 16,
            width: 20,
            height: 20
        })
    );

    let diag_path = finding
        .diagnostic_png
        .as_ref()
        .expect("diag_VIS_AO_OVER_FOG.png");
    assert_eq!(
        diag_path.file_name().unwrap().to_str().unwrap(),
        "diag_VIS_AO_OVER_FOG.png"
    );
    let diag_img = image::open(diag_path).unwrap();
    assert_eq!(diag_img.width(), w * 2);
    assert_eq!(diag_img.height(), h * 2);
}

#[test]
fn flicker_tonemap_crush_vulkan_and_nan_rules_trigger() {
    let dir = tempdir().unwrap();
    let (w, h) = (64u32, 64u32);
    let flags = FLAG_TOP_LEFT_ORIGIN | FLAG_SRGB;

    let native = vec![[128u8, 128, 128, 255]; (w * h) as usize];
    // Crushed black final frame (double gamma crush) + f1 flicker region
    let f0 = vec![[0u8, 0, 0, 255]; (w * h) as usize];
    let mut f1 = f0.clone();
    for y in 4..12 {
        for x in 6..16 {
            f1[(y * w + x) as usize] = [200, 200, 200, 255];
        }
    }
    let mut hdr_nan = vec![[0.5f32, 0.5, 0.5, 1.0]; (w * h) as usize];
    hdr_nan[(5 * w + 7) as usize] = [f32::NAN, 0.5, 0.5, 1.0];

    write_rqabuf_rgba8(dir.path().join("native.rqabuf"), w, h, 0, RqaSemantic::Native1x, 0, flags, &native).unwrap();
    write_rqabuf_rgba8(dir.path().join("f0.rqabuf"), w, h, 0, RqaSemantic::Final, 0, flags, &f0).unwrap();
    write_rqabuf_rgba8(dir.path().join("f1.rqabuf"), w, h, 0, RqaSemantic::Final, 1, flags, &f1).unwrap();
    write_rqabuf_rgba16f(dir.path().join("hdr.rqabuf"), w, h, 0, RqaSemantic::SceneRaw, 0, FLAG_TOP_LEFT_ORIGIN, &hdr_nan).unwrap();

    let manifest = write_manifest(
        dir.path(),
        r#"{
            "schema_version": 1,
            "project_id": "broken_proj",
            "binary_blake3": "4444444444444444444444444444444444444444444444444444444444444444",
            "scene_id": "broken_all",
            "scene_static": true,
            "telemetry": { "validation_errors": 2, "nan_vertex_rejections": 1, "audio_ring_underruns": 0 },
            "frames": [
                { "frame_index": 0, "buffers": { "final": "f0.rqabuf", "native_1x": "native.rqabuf", "scene_raw": "hdr.rqabuf" } },
                { "frame_index": 1, "buffers": { "final": "f1.rqabuf" } }
            ]
        }"#,
    );

    let report = audit_manifest(&manifest, dir.path(), dir.path()).unwrap();
    assert!(!report.passed);
    let failed: Vec<&str> = report
        .findings
        .iter()
        .filter(|f| !f.passed)
        .map(|f| f.rule_id.as_str())
        .collect();
    assert!(failed.contains(&"VIS_VULKAN_VALIDATION"));
    assert!(failed.contains(&"VIS_NAN_GEOMETRY"));
    assert!(failed.contains(&"VIS_TEMPORAL_FLICKER"));
    assert!(failed.contains(&"VIS_TONEMAP_CRUSH"));
    assert!(dir.path().join("diag_VIS_TEMPORAL_FLICKER.png").is_file());
    assert!(dir.path().join("diag_VIS_TONEMAP_CRUSH.png").is_file());
    assert!(dir.path().join("diag_VIS_NAN_GEOMETRY.png").is_file());
}

#[test]
fn missing_declared_buffer_returns_error() {
    let dir = tempdir().unwrap();
    let manifest = write_manifest(
        dir.path(),
        r#"{
            "schema_version": 1,
            "project_id": "missing_proj",
            "binary_blake3": "5555555555555555555555555555555555555555555555555555555555555555",
            "scene_id": "missing_buf",
            "frames": [{
                "frame_index": 0,
                "buffers": { "scene_raw": "does_not_exist.rqabuf" }
            }]
        }"#,
    );
    let err = audit_manifest(&manifest, dir.path(), dir.path());
    assert!(
        err.is_err(),
        "audit_manifest must fail when a declared buffer file is missing"
    );
}

#[test]
fn solid_or_blank_frame_catches_black_white_solid_and_passes_starfield_and_micro() {
    let dir = tempdir().unwrap();
    let (w, h) = (64u32, 64u32);
    let flags = FLAG_TOP_LEFT_ORIGIN | FLAG_SRGB;

    for (label, color) in [
        ("black", [0u8, 0, 0, 255]),
        ("white", [255u8, 255, 255, 255]),
        ("solid_gray", [90u8, 90, 90, 255]),
    ] {
        let sub = dir.path().join(label);
        std::fs::create_dir_all(&sub).unwrap();
        let px = vec![color; (w * h) as usize];
        write_rqabuf_rgba8(sub.join("final.rqabuf"), w, h, 0, RqaSemantic::Final, 0, flags, &px).unwrap();
        let m = write_manifest(
            &sub,
            r#"{
                "schema_version": 1,
                "project_id": "blank_proj",
                "binary_blake3": "6666666666666666666666666666666666666666666666666666666666666666",
                "scene_id": "blank_test",
                "frames": [{ "frame_index": 0, "buffers": { "final": "final.rqabuf" } }]
            }"#,
        );
        let rep = audit_manifest(&m, &sub, &sub).unwrap();
        assert!(!rep.passed, "expected {label} frame to fail");
        let f = rep
            .findings
            .iter()
            .find(|f| f.rule_id == "VIS_SOLID_OR_BLANK_FRAME")
            .expect("VIS_SOLID_OR_BLANK_FRAME");
        assert!(!f.passed);
        assert!(sub.join("diag_VIS_SOLID_OR_BLANK_FRAME.png").is_file());
    }

    // Dark starfield: 99.6% black + 0.4% stars (16 pixels out of 4096) -> MUST PASS
    let star_dir = dir.path().join("starfield");
    std::fs::create_dir_all(&star_dir).unwrap();
    let mut stars = vec![[0u8, 0, 0, 255]; (w * h) as usize];
    for i in 0..16u32 {
        let x = (i * 13 + 3) % w;
        let y = (i * 7 + 5) % h;
        stars[(y * w + x) as usize] = [255, 255, 255, 255];
    }
    write_rqabuf_rgba8(star_dir.join("final.rqabuf"), w, h, 0, RqaSemantic::Final, 0, flags, &stars).unwrap();
    let m_star = write_manifest(
        &star_dir,
        r#"{
            "schema_version": 1,
            "project_id": "star_proj",
            "binary_blake3": "6666666666666666666666666666666666666666666666666666666666666666",
            "scene_id": "star_scene",
            "frames": [{ "frame_index": 0, "buffers": { "final": "final.rqabuf" } }]
        }"#,
    );
    let rep_star = audit_manifest(&m_star, &star_dir, &star_dir).unwrap();
    assert!(rep_star.passed, "starfield should pass: {:#?}", rep_star.findings);

    // Tiny 8x8 solid buffer must remain backward-compatible (rule skipped)
    let micro_dir = dir.path().join("micro");
    std::fs::create_dir_all(&micro_dir).unwrap();
    write_rqabuf_rgba8(micro_dir.join("final.rqabuf"), 8, 8, 0, RqaSemantic::Final, 0, flags, &vec![[0u8, 0, 0, 255]; 64]).unwrap();
    let m_micro = write_manifest(
        &micro_dir,
        r#"{
            "schema_version": 1,
            "project_id": "micro_proj",
            "binary_blake3": "6666666666666666666666666666666666666666666666666666666666666666",
            "scene_id": "micro_scene",
            "frames": [{ "frame_index": 0, "buffers": { "final": "final.rqabuf" } }]
        }"#,
    );
    let rep_micro = audit_manifest(&m_micro, &micro_dir, &micro_dir).unwrap();
    assert!(rep_micro.passed);
}
