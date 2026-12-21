use av_audio::write_wav_f32_stereo;
use av_format::{
    DumpManifest, ExpectedTextBox, FLAG_SRGB, FLAG_TOP_LEFT_ORIGIN, FrameBuffers, FrameEntry,
    L10nSpec, RqaSemantic, write_rqabuf_rgba8,
};
use av_l10n::{
    audit_manifest_l10n, build_l10n_sampling_plan, ctc_greedy_decode, extract_boxes_from_dbnet_map,
    find_untranslated_eastern_chars, load_fmv_cues, prefilter_text_regions,
    prepare_rec_tensor_nchw, probe_paddle_dynamic, select_dual_ocr_candidate,
};
use image::{ImageFormat, Rgba, RgbaImage};
use std::collections::BTreeMap;
use std::path::Path;
use tempfile::tempdir;

fn make_box_bg(w: u32, h: u32, bg: [u8; 4]) -> RgbaImage {
    RgbaImage::from_pixel(w, h, Rgba(bg))
}

fn draw_rect(img: &mut RgbaImage, x: u32, y: u32, rw: u32, rh: u32, color: [u8; 4]) {
    for yy in y..y + rh {
        for xx in x..x + rw {
            if xx < img.width() && yy < img.height() {
                img.put_pixel(xx, yy, Rgba(color));
            }
        }
    }
}

/// Draws sparse 5x8 pseudo-glyph strokes (non-solid, ~35% fill) across `x..x+span_w` at `y`.
fn draw_pseudo_text_line(img: &mut RgbaImage, x0: u32, y0: u32, span_w: u32, color: [u8; 4]) {
    let mut x = x0;
    while x + 4 < x0 + span_w {
        // Left vertical stroke + top/mid bar (looks like thin glyph, not a solid 5x7 tofu block)
        for dy in 0..8 {
            img.put_pixel(x, y0 + dy, Rgba(color));
        }
        img.put_pixel(x + 1, y0, Rgba(color));
        img.put_pixel(x + 2, y0, Rgba(color));
        img.put_pixel(x + 1, y0 + 3, Rgba(color));
        img.put_pixel(x + 3, y0 + 1, Rgba(color));
        img.put_pixel(x + 3, y0 + 2, Rgba(color));
        img.put_pixel(x + 3, y0 + 5, Rgba(color));
        img.put_pixel(x + 3, y0 + 6, Rgba(color));
        img.put_pixel(x + 3, y0 + 7, Rgba(color));
        x += 6;
    }
}

fn save_png(img: &RgbaImage, path: &Path) {
    img.save_with_format(path, ImageFormat::Png).unwrap();
}

fn assert_valid_png(path: &Path) {
    assert!(path.is_file(), "diagnostic PNG missing: {}", path.display());
    let decoded = image::open(path).unwrap();
    assert!(decoded.width() > 0 && decoded.height() > 0);
}

fn make_l10n_manifest(_dir: &Path, img_rel: &str, l10n: L10nSpec) -> DumpManifest {
    let mut bufs = BTreeMap::new();
    bufs.insert("final".to_string(), img_rel.to_string());
    DumpManifest {
        schema_version: 1,
        project_id: "l10n_test".into(),
        binary_path: None,
        binary_blake3: Some("0".repeat(64)),
        scene_id: "l10n_scene".into(),
        scene_static: true,
        backend: "vulkan".into(),
        frame_graph_order: vec![],
        telemetry: Default::default(),
        frames: vec![FrameEntry {
            frame_index: 0,
            buffers: FrameBuffers::Map(bufs),
        }],
        audio: None,
        l10n: Some(l10n),
    }
}

fn find_rule<'a>(rep: &'a av_l10n::L10nAuditReport, id: &str) -> &'a av_l10n::L10nFinding {
    rep.findings
        .iter()
        .find(|f| f.rule_id == id)
        .unwrap_or_else(|| panic!("missing rule {id}"))
}

#[test]
fn rule1_untranslated_source_ref_and_cjk_sheet() {
    let dir = tempdir().unwrap();
    let (w, h) = (160u32, 80u32);

    // Original untranslated frame
    let mut ref_img = make_box_bg(w, h, [20, 30, 70, 255]);
    draw_pseudo_text_line(&mut ref_img, 16, 20, 70, [245, 245, 245, 255]);
    save_png(&ref_img, &dir.path().join("ref.png"));

    // Clean translated frame (different layout/width)
    let mut clean_img = make_box_bg(w, h, [20, 30, 70, 255]);
    draw_pseudo_text_line(&mut clean_img, 16, 20, 110, [245, 245, 245, 255]);
    draw_pseudo_text_line(&mut clean_img, 16, 38, 90, [245, 245, 245, 255]);
    save_png(&clean_img, &dir.path().join("clean.png"));

    let l10n = L10nSpec {
        target_lang: Some("pt-BR".into()),
        reference_untranslated_path: Some("ref.png".into()),
        enable_paddle_ocr: false,
        expected_boxes: vec![ExpectedTextBox {
            box_id: Some("dlg_0".into()),
            expected_text: Some("Olá guerreiro,\nvamos avançar!".into()),
            source_text: Some("こんにちは".into()),
            roi: Some([8, 12, 144, 52]),
            border_inset_px: 2,
            ..Default::default()
        }],
        ..Default::default()
    };

    let clean_rep = audit_manifest_l10n(
        &make_l10n_manifest(dir.path(), "clean.png", l10n.clone()),
        dir.path(),
        dir.path(),
    )
    .unwrap();
    assert!(find_rule(&clean_rep, "L10N_UNTRANSLATED_SOURCE").passed);

    // Untranslated frame identical to ref.png must FAIL Rule 1
    let fail_rep = audit_manifest_l10n(
        &make_l10n_manifest(dir.path(), "ref.png", l10n),
        dir.path(),
        dir.path(),
    )
    .unwrap();
    let f1 = find_rule(&fail_rep, "L10N_UNTRANSLATED_SOURCE");
    assert!(!f1.passed);
    assert_valid_png(f1.diagnostic_png.as_ref().unwrap());

    // Source glyph sheet template match test (without reference_untranslated_path)
    let mut sheet = make_box_bg(32, 32, [0, 0, 0, 255]);
    // Draw a distinctive 12x12 kanji-like cross+frame glyph at (4,4)
    draw_rect(&mut sheet, 4, 4, 12, 2, [255, 255, 255, 255]);
    draw_rect(&mut sheet, 4, 14, 12, 2, [255, 255, 255, 255]);
    draw_rect(&mut sheet, 9, 4, 2, 12, [255, 255, 255, 255]);
    draw_rect(&mut sheet, 4, 9, 12, 2, [255, 255, 255, 255]);
    save_png(&sheet, &dir.path().join("jp_sheet.png"));

    let mut cur_with_jp = make_box_bg(120, 60, [20, 30, 70, 255]);
    draw_rect(&mut cur_with_jp, 14, 14, 12, 2, [255, 255, 255, 255]);
    draw_rect(&mut cur_with_jp, 14, 24, 12, 2, [255, 255, 255, 255]);
    draw_rect(&mut cur_with_jp, 19, 14, 2, 12, [255, 255, 255, 255]);
    draw_rect(&mut cur_with_jp, 14, 19, 12, 2, [255, 255, 255, 255]);
    save_png(&cur_with_jp, &dir.path().join("cur_jp.png"));

    let sheet_l10n = L10nSpec {
        target_lang: Some("pt-BR".into()),
        source_glyph_sheets: vec!["jp_sheet.png".into()],
        enable_paddle_ocr: false,
        expected_boxes: vec![ExpectedTextBox {
            expected_text: Some("Espada Lendária".into()),
            roi: Some([8, 8, 104, 44]),
            border_inset_px: 2,
            ..Default::default()
        }],
        ..Default::default()
    };
    let sheet_diag = dir.path().join("diag_sheet");
    let sheet_rep = audit_manifest_l10n(
        &make_l10n_manifest(dir.path(), "cur_jp.png", sheet_l10n),
        dir.path(),
        &sheet_diag,
    )
    .unwrap();
    let r1_sheet = find_rule(&sheet_rep, "L10N_UNTRANSLATED_SOURCE");
    assert!(!r1_sheet.passed);
    assert_valid_png(r1_sheet.diagnostic_png.as_ref().unwrap());
}

#[test]
fn rule2_expected_text_mismatch_early_truncation() {
    let dir = tempdir().unwrap();
    let (w, h) = (220u32, 80u32);

    let mut clean = make_box_bg(w, h, [16, 24, 48, 255]);
    draw_pseudo_text_line(&mut clean, 12, 14, 150, [240, 240, 240, 255]);
    draw_pseudo_text_line(&mut clean, 12, 34, 130, [240, 240, 240, 255]);
    save_png(&clean, &dir.path().join("clean.png"));

    let mut trunc = make_box_bg(w, h, [16, 24, 48, 255]);
    draw_pseudo_text_line(&mut trunc, 12, 14, 24, [240, 240, 240, 255]);
    save_png(&trunc, &dir.path().join("trunc.png"));

    let l10n = L10nSpec {
        enable_paddle_ocr: false,
        expected_boxes: vec![ExpectedTextBox {
            expected_text: Some("Atravessar a floresta sombria\nantes do amanhecer chegar.".into()),
            roi: Some([8, 8, 200, 64]),
            border_inset_px: 2,
            ..Default::default()
        }],
        ..Default::default()
    };

    let ok_rep = audit_manifest_l10n(
        &make_l10n_manifest(dir.path(), "clean.png", l10n.clone()),
        dir.path(),
        dir.path(),
    )
    .unwrap();
    assert!(find_rule(&ok_rep, "L10N_EXPECTED_TEXT_MISMATCH").passed);

    let bad_rep = audit_manifest_l10n(
        &make_l10n_manifest(dir.path(), "trunc.png", l10n),
        dir.path(),
        dir.path(),
    )
    .unwrap();
    let f2 = find_rule(&bad_rep, "L10N_EXPECTED_TEXT_MISMATCH");
    assert!(!f2.passed);
    assert_valid_png(f2.diagnostic_png.as_ref().unwrap());
}

#[test]
fn rule3_box_overflow_clip_distinguishes_static_border() {
    let dir = tempdir().unwrap();
    let (w, h) = (160u32, 64u32);

    // Clean box WITH a static 1px uniform border around ROI [10, 10, 140, 44]
    let mut clean = make_box_bg(w, h, [20, 20, 60, 255]);
    draw_rect(&mut clean, 10, 10, 140, 1, [220, 220, 220, 255]);
    draw_rect(&mut clean, 10, 53, 140, 1, [220, 220, 220, 255]);
    draw_rect(&mut clean, 10, 10, 1, 44, [220, 220, 220, 255]);
    draw_rect(&mut clean, 149, 10, 1, 44, [220, 220, 220, 255]);
    draw_pseudo_text_line(&mut clean, 18, 22, 110, [255, 255, 255, 255]);
    save_png(&clean, &dir.path().join("clean_border.png"));

    // Overflowing text invading right border inset (ROI ends at x=150, inset=3 -> x>=147)
    let mut overflow = clean.clone();
    draw_pseudo_text_line(&mut overflow, 136, 22, 18, [255, 255, 255, 255]);
    save_png(&overflow, &dir.path().join("overflow.png"));

    let l10n = L10nSpec {
        enable_paddle_ocr: false,
        expected_boxes: vec![ExpectedTextBox {
            expected_text: Some("Menu Principal".into()),
            roi: Some([10, 10, 140, 44]),
            border_inset_px: 3,
            ..Default::default()
        }],
        ..Default::default()
    };

    let ok_rep = audit_manifest_l10n(
        &make_l10n_manifest(dir.path(), "clean_border.png", l10n.clone()),
        dir.path(),
        dir.path(),
    )
    .unwrap();
    assert!(find_rule(&ok_rep, "L10N_BOX_OVERFLOW_CLIP").passed);

    let bad_rep = audit_manifest_l10n(
        &make_l10n_manifest(dir.path(), "overflow.png", l10n),
        dir.path(),
        dir.path(),
    )
    .unwrap();
    let f3 = find_rule(&bad_rep, "L10N_BOX_OVERFLOW_CLIP");
    assert!(!f3.passed);
    assert_valid_png(f3.diagnostic_png.as_ref().unwrap());
}

#[test]
fn rule4_mojibake_tofu_and_checkerboard_garble() {
    let dir = tempdir().unwrap();
    let (w, h) = (160u32, 64u32);

    let mut clean = make_box_bg(w, h, [18, 22, 36, 255]);
    draw_pseudo_text_line(&mut clean, 16, 20, 100, [245, 245, 245, 255]);
    save_png(&clean, &dir.path().join("clean.png"));

    // Solid tofu block (8x12 solid white rectangle)
    let mut tofu = clean.clone();
    draw_rect(&mut tofu, 122, 18, 8, 12, [245, 245, 245, 255]);
    save_png(&tofu, &dir.path().join("tofu.png"));

    // Checkerboard tile garble (8x8 alternating pixels)
    let mut garble = make_box_bg(w, h, [18, 22, 36, 255]);
    draw_pseudo_text_line(&mut garble, 16, 20, 60, [245, 245, 245, 255]);
    for y in 20..28 {
        for x in 80..88 {
            if (x + y) % 2 == 0 {
                garble.put_pixel(x, y, Rgba([245, 245, 245, 255]));
            }
        }
    }
    save_png(&garble, &dir.path().join("garble.png"));

    let l10n = L10nSpec {
        enable_paddle_ocr: false,
        expected_boxes: vec![ExpectedTextBox {
            expected_text: Some("Item equipado!".into()),
            roi: Some([8, 10, 144, 44]),
            border_inset_px: 2,
            ..Default::default()
        }],
        ..Default::default()
    };

    assert!(
        find_rule(
            &audit_manifest_l10n(
                &make_l10n_manifest(dir.path(), "clean.png", l10n.clone()),
                dir.path(),
                dir.path(),
            )
            .unwrap(),
            "L10N_MOJIBAKE_GARBLED_GLYPH"
        )
        .passed
    );

    let tofu_rep = audit_manifest_l10n(
        &make_l10n_manifest(dir.path(), "tofu.png", l10n.clone()),
        dir.path(),
        dir.path(),
    )
    .unwrap();
    let f4_tofu = find_rule(&tofu_rep, "L10N_MOJIBAKE_GARBLED_GLYPH");
    assert!(!f4_tofu.passed);
    assert_valid_png(f4_tofu.diagnostic_png.as_ref().unwrap());

    let garble_dir = dir.path().join("garble_diag");
    let garble_rep = audit_manifest_l10n(
        &make_l10n_manifest(dir.path(), "garble.png", l10n),
        dir.path(),
        &garble_dir,
    )
    .unwrap();
    let f4_garble = find_rule(&garble_rep, "L10N_MOJIBAKE_GARBLED_GLYPH");
    assert!(!f4_garble.passed);
    assert_valid_png(f4_garble.diagnostic_png.as_ref().unwrap());
}

#[test]
fn rule5_line_overlap_and_empty_box() {
    let dir = tempdir().unwrap();
    let (w, h) = (180u32, 72u32);

    // Clean 2-line separated by a clear valley
    let mut clean = make_box_bg(w, h, [20, 28, 52, 255]);
    draw_pseudo_text_line(&mut clean, 16, 14, 120, [245, 245, 245, 255]);
    draw_pseudo_text_line(&mut clean, 16, 36, 120, [245, 245, 245, 255]);
    save_png(&clean, &dir.path().join("clean.png"));

    // Empty box
    let empty = make_box_bg(w, h, [20, 28, 52, 255]);
    save_png(&empty, &dir.path().join("empty.png"));

    // Overlapping 2 lines forming one 24px tall vertical smear (>= 1.75 * 12 = 21px)
    let mut overlap = make_box_bg(w, h, [20, 28, 52, 255]);
    draw_pseudo_text_line(&mut overlap, 16, 14, 120, [245, 245, 245, 255]);
    draw_pseudo_text_line(&mut overlap, 16, 22, 120, [245, 245, 245, 255]);
    draw_pseudo_text_line(&mut overlap, 16, 30, 120, [245, 245, 245, 255]);
    save_png(&overlap, &dir.path().join("overlap.png"));

    let l10n = L10nSpec {
        enable_paddle_ocr: false,
        expected_boxes: vec![ExpectedTextBox {
            expected_text: Some("Primeira linha de texto\nSegunda linha de texto".into()),
            roi: Some([8, 8, 164, 56]),
            border_inset_px: 2,
            ..Default::default()
        }],
        ..Default::default()
    };

    assert!(
        find_rule(
            &audit_manifest_l10n(
                &make_l10n_manifest(dir.path(), "clean.png", l10n.clone()),
                dir.path(),
                dir.path(),
            )
            .unwrap(),
            "L10N_LINE_OVERLAP_EMPTY"
        )
        .passed
    );

    let empty_rep = audit_manifest_l10n(
        &make_l10n_manifest(dir.path(), "empty.png", l10n.clone()),
        dir.path(),
        dir.path(),
    )
    .unwrap();
    let f5_empty = find_rule(&empty_rep, "L10N_LINE_OVERLAP_EMPTY");
    assert!(!f5_empty.passed);
    assert_valid_png(f5_empty.diagnostic_png.as_ref().unwrap());

    let over_dir = dir.path().join("over_diag");
    let over_rep = audit_manifest_l10n(
        &make_l10n_manifest(dir.path(), "overlap.png", l10n),
        dir.path(),
        &over_dir,
    )
    .unwrap();
    let f5_over = find_rule(&over_rep, "L10N_LINE_OVERLAP_EMPTY");
    assert!(!f5_over.passed);
    assert_valid_png(f5_over.diagnostic_png.as_ref().unwrap());
}

#[test]
fn rule6_texture_alpha_halo_tm2_and_tim() {
    let dir = tempdir().unwrap();
    let (w, h) = (96u32, 48u32);
    let flags = FLAG_TOP_LEFT_ORIGIN | FLAG_SRGB;

    // Non-black scene background
    let postfx = vec![[60u8, 110, 140, 255]; (w * h) as usize];
    write_rqabuf_rgba8(
        dir.path().join("postfx.rqabuf"),
        w,
        h,
        0,
        RqaSemantic::ScenePostFx,
        0,
        flags,
        &postfx,
    )
    .unwrap();

    // Clean UI plane: transparent outside glyphs, full 255 alpha on glyphs
    let mut ui_clean = vec![[0u8, 0, 0, 0]; (w * h) as usize];
    for y in 14..26 {
        for x in 14..70 {
            if (x % 6) < 2 || y == 14 {
                ui_clean[(y * w + x) as usize] = [250, 250, 250, 255];
            }
        }
    }
    write_rqabuf_rgba8(
        dir.path().join("ui_clean.rqabuf"),
        w,
        h,
        0,
        RqaSemantic::UiPlane,
        0,
        flags,
        &ui_clean,
    )
    .unwrap();
    write_rqabuf_rgba8(
        dir.path().join("final_clean.rqabuf"),
        w,
        h,
        0,
        RqaSemantic::Final,
        0,
        flags,
        &postfx,
    )
    .unwrap();

    // PS2 TM2 unexpanded 0..128 alpha (max alpha = 128 -> ~0.502)
    let mut ui_tm2 = ui_clean.clone();
    for p in &mut ui_tm2 {
        if p[3] > 0 {
            p[3] = 128;
        }
    }
    write_rqabuf_rgba8(
        dir.path().join("ui_tm2.rqabuf"),
        w,
        h,
        0,
        RqaSemantic::UiPlane,
        0,
        flags,
        &ui_tm2,
    )
    .unwrap();

    // PS1 TIM opaque black halo around glyphs
    let mut ui_tim = vec![[0u8, 0, 0, 255]; (w * h) as usize];
    for y in 14..26 {
        for x in 14..70 {
            if (x % 6) < 2 || y == 14 {
                ui_tim[(y * w + x) as usize] = [250, 250, 250, 255];
            }
        }
    }
    write_rqabuf_rgba8(
        dir.path().join("ui_tim.rqabuf"),
        w,
        h,
        0,
        RqaSemantic::UiPlane,
        0,
        flags,
        &ui_tim,
    )
    .unwrap();

    let mk_manifest = |ui_name: &str, mode: Option<&str>| {
        let mut bufs = BTreeMap::new();
        bufs.insert("scene_postfx".to_string(), "postfx.rqabuf".to_string());
        bufs.insert("ui_plane".to_string(), ui_name.to_string());
        bufs.insert("final".to_string(), "final_clean.rqabuf".to_string());
        DumpManifest {
            schema_version: 1,
            project_id: "alpha_proj".into(),
            binary_path: None,
            binary_blake3: Some("0".repeat(64)),
            scene_id: "alpha_scene".into(),
            scene_static: true,
            backend: "vulkan".into(),
            frame_graph_order: vec![],
            telemetry: Default::default(),
            frames: vec![FrameEntry {
                frame_index: 0,
                buffers: FrameBuffers::Map(bufs),
            }],
            audio: None,
            l10n: Some(L10nSpec {
                enable_paddle_ocr: false,
                expected_boxes: vec![ExpectedTextBox {
                    roi: Some([8, 8, 80, 32]),
                    role: Some("graphic".into()),
                    platform_alpha_mode: mode.map(ToString::to_string),
                    ..Default::default()
                }],
                ..Default::default()
            }),
        }
    };

    assert!(
        find_rule(
            &audit_manifest_l10n(&mk_manifest("ui_clean.rqabuf", None), dir.path(), dir.path())
                .unwrap(),
            "L10N_TEXTURE_ALPHA_HALO"
        )
        .passed
    );

    let tm2_rep = audit_manifest_l10n(
        &mk_manifest("ui_tm2.rqabuf", Some("ps2_tm2")),
        dir.path(),
        dir.path(),
    )
    .unwrap();
    let f6_tm2 = find_rule(&tm2_rep, "L10N_TEXTURE_ALPHA_HALO");
    assert!(!f6_tm2.passed);
    assert_valid_png(f6_tm2.diagnostic_png.as_ref().unwrap());

    let tim_dir = dir.path().join("tim_diag");
    let tim_rep = audit_manifest_l10n(
        &mk_manifest("ui_tim.rqabuf", Some("ps1_tim")),
        dir.path(),
        &tim_dir,
    )
    .unwrap();
    let f6_tim = find_rule(&tim_rep, "L10N_TEXTURE_ALPHA_HALO");
    assert!(!f6_tim.passed);
    assert_valid_png(f6_tim.diagnostic_png.as_ref().unwrap());
}

#[test]
fn rule7_subtitle_undub_sync_srt_and_manifest() {
    let dir = tempdir().unwrap();
    let (w, h) = (180u32, 90u32);

    let srt_path = dir.path().join("movie.srt");
    std::fs::write(
        &srt_path,
        "1\n00:00:01,000 --> 00:00:03,000\nCorram para o navio!\n",
    )
    .unwrap();

    let mut sub_present = make_box_bg(w, h, [10, 10, 20, 255]);
    draw_pseudo_text_line(&mut sub_present, 20, 72, 130, [255, 255, 220, 255]);
    save_png(&sub_present, &dir.path().join("sub_present.png"));

    let sub_missing = make_box_bg(w, h, [10, 10, 20, 255]);
    save_png(&sub_missing, &dir.path().join("sub_missing.png"));

    let l10n_active = L10nSpec {
        fmv_manifest_path: Some("movie.srt".into()),
        audio_time_ms: Some(1500),
        enable_paddle_ocr: false,
        expected_boxes: vec![ExpectedTextBox {
            expected_text: Some("Corram para o navio!".into()),
            roi: Some([10, 64, 160, 24]),
            role: Some("subtitle".into()),
            ..Default::default()
        }],
        ..Default::default()
    };

    assert!(
        find_rule(
            &audit_manifest_l10n(
                &make_l10n_manifest(dir.path(), "sub_present.png", l10n_active.clone()),
                dir.path(),
                dir.path(),
            )
            .unwrap(),
            "L10N_SUBTITLE_UNDUB_SYNC"
        )
        .passed
    );

    let miss_rep = audit_manifest_l10n(
        &make_l10n_manifest(dir.path(), "sub_missing.png", l10n_active),
        dir.path(),
        dir.path(),
    )
    .unwrap();
    let f7_miss = find_rule(&miss_rep, "L10N_SUBTITLE_UNDUB_SYNC");
    assert!(!f7_miss.passed);
    assert_valid_png(f7_miss.diagnostic_png.as_ref().unwrap());

    // Skipped cue in fmv/manifest.json with orphan subtitle rendered must FAIL
    let fmv_json = dir.path().join("fmv_manifest.json");
    std::fs::write(
        &fmv_json,
        r#"{ "cues": [{ "start_ms": 1000, "end_ms": 4000, "text": "SFX", "skip": true }] }"#,
    )
    .unwrap();
    let l10n_skip = L10nSpec {
        fmv_manifest_path: Some("fmv_manifest.json".into()),
        audio_time_ms: Some(2000),
        enable_paddle_ocr: false,
        expected_boxes: vec![ExpectedTextBox {
            roi: Some([10, 64, 160, 24]),
            role: Some("subtitle".into()),
            ..Default::default()
        }],
        ..Default::default()
    };
    let skip_dir = dir.path().join("skip_diag");
    let skip_rep = audit_manifest_l10n(
        &make_l10n_manifest(dir.path(), "sub_present.png", l10n_skip),
        dir.path(),
        &skip_dir,
    )
    .unwrap();
    let f7_skip = find_rule(&skip_rep, "L10N_SUBTITLE_UNDUB_SYNC");
    assert!(!f7_skip.passed);
    assert_valid_png(f7_skip.diagnostic_png.as_ref().unwrap());
}

#[test]
fn paddle_dynamic_pure_helpers_and_probe() {
    // 1. Stage 0 prefilter detects text region
    let mut img = make_box_bg(128, 64, [15, 20, 40, 255]);
    draw_pseudo_text_line(&mut img, 20, 24, 80, [240, 240, 240, 255]);
    let candidates = prefilter_text_regions(&img, None);
    assert!(!candidates.is_empty());

    // 2. prepare_rec_tensor_nchw (horizontal & vertical 90° CCW rotation)
    let tall = RgbaImage::from_pixel(16, 64, Rgba([255, 128, 0, 255]));
    let (hor_t, h1, w1) = prepare_rec_tensor_nchw(&tall, false);
    assert_eq!(h1, 48);
    assert_eq!(w1, 16); // clamped min 16
    assert_eq!(hor_t.len(), 3 * h1 * w1);
    assert!((hor_t[0] - 1.0).abs() < 1e-3); // R=255 -> +1.0
    assert!((hor_t[2 * h1 * w1] + 1.0).abs() < 1e-3); // B=0 -> -1.0

    let (vert_t, h2, w2) = prepare_rec_tensor_nchw(&tall, true);
    assert_eq!(h2, 48);
    assert_eq!(w2, 192); // 64 rotated becomes width 64, height 16 -> scaled x3 = 192
    assert_eq!(vert_t.len(), 3 * h2 * w2);

    // 3. extract_boxes_from_dbnet_map
    let (pw, ph) = (16usize, 8usize);
    let mut probs = vec![0.05f32; pw * ph];
    for y in 2..5 {
        for x in 4..10 {
            probs[y * pw + x] = 0.92;
        }
    }
    // Short 2x6 column: vertical by its kernel, though its grown box (44x80) is not 2:1.
    for y in 1..7 {
        for x in 12..14 {
            probs[y * pw + x] = 0.92;
        }
    }
    let db_boxes = extract_boxes_from_dbnet_map(&probs, pw, ph, 160, 80, 0.3);
    assert_eq!(db_boxes.len(), 2);
    // 6x3 kernel grows 1.5 map px per side (unclip 1.5) -> 9x6, at 10x scale
    let b = db_boxes.iter().find(|b| !b.vertical).unwrap();
    assert_eq!((b.x, b.y, b.width, b.height), (25, 5, 90, 60));
    let col = db_boxes.iter().find(|b| b.vertical).unwrap();
    assert_eq!((col.x, col.y, col.width, col.height), (108, 0, 44, 80));

    // 4. ctc_greedy_decode (blank=0, collapse repeats)
    let dict = vec!["A".to_string(), "B".to_string(), "C".to_string()];
    // Timesteps: [A, A, blank, B, C] -> "ABC"
    let logits = vec![
        0.05, 0.85, 0.05, 0.05, // t0 -> A
        0.05, 0.80, 0.10, 0.05, // t1 -> A (repeat)
        0.90, 0.05, 0.03, 0.02, // t2 -> blank
        0.05, 0.05, 0.85, 0.05, // t3 -> B
        0.05, 0.05, 0.05, 0.85, // t4 -> C
    ];
    let (decoded, conf) = ctc_greedy_decode(&logits, 5, 4, &dict);
    assert_eq!(decoded, "ABC");
    assert!(conf > 0.80);

    // 5. find_untranslated_eastern_chars respecting allow_eastern_chars
    let found = find_untranslated_eastern_chars("Confirm ○ / Cancel × / 漢字カナかな", &['○', '×']);
    assert_eq!(found, vec!['漢', '字', 'カ', 'ナ', 'か', 'な']);
    assert!(find_untranslated_eastern_chars("○ × Ola!", &['○', '×']).is_empty());

    // 6. probe_paddle_dynamic runs cleanly without panic
    let nonexistent = std::env::temp_dir().join("agy_vision_nonexistent_ocr_dir_12345");
    let status = probe_paddle_dynamic(Some(&nonexistent));
    assert!(!status.mode.is_empty());
}

#[test]
fn gametrans_bridge_sampling_plan_covers_diacritics_and_categories() {
    let dir = tempdir().unwrap();
    let bin = dir.path().join("game.iso");
    std::fs::write(&bin, b"simulated PS1 game ISO v1").unwrap();

    let prep_path = dir.path().join("prepared_pt-BR.json");
    let entries = serde_json::json!([
        {
            "scene_id": "sc_001", "line_id": "l1", "box_name": "dialogue",
            "source": "JP1", "wrapped_text": "Atenção à bênção do dragão!",
            "box_w_px": 200.0, "max_line_px": 180.0, "expansion_ratio": 1.35
        },
        {
            "scene_id": "sc_002", "line_id": "l2", "box_name": "dialogue",
            "source": "JP2", "wrapped_text": "Você é o único herói, pôr do sol!",
            "box_w_px": 200.0, "max_line_px": 150.0, "expansion_ratio": 1.20
        },
        {
            "scene_id": "ui_save", "line_id": "slot0", "box_name": "save_slot",
            "source": "SAVE", "wrapped_text": "Espaço de Gravação 01",
            "box_w_px": 160.0, "max_line_px": 152.0, "expansion_ratio": 1.45
        },
        {
            "scene_id": "gfx_title", "line_id": "btn", "box_name": "graphic",
            "source": "START", "wrapped_text": "Iniciar Jogo",
            "box_w_px": 120.0, "max_line_px": 96.0, "expansion_ratio": 1.10
        },
        {
            "scene_id": "fmv_intro", "line_id": "sub1", "box_name": "subtitle",
            "source": "FMV1", "wrapped_text": "Há muito tempo atrás...",
            "box_w_px": 280.0, "max_line_px": 210.0, "expansion_ratio": 1.05
        }
    ]);
    std::fs::write(&prep_path, serde_json::to_string_pretty(&entries).unwrap()).unwrap();

    let out_dir = dir.path().join("plan_scaffolds");
    let plan = build_l10n_sampling_plan(
        "bof4_ptbr",
        &prep_path,
        "pt-BR",
        Some(&bin),
        None,
        None,
        None,
        Some(&out_dir),
        10,
    )
    .unwrap();

    assert_eq!(plan.total_entries_scanned, 5);
    assert!(plan.missing_corpus_diacritics.is_empty());
    for ch in ['ã', 'ç', 'é', 'ô', 'á', 'ó', 'ú', 'ê'] {
        assert!(
            plan.covered_diacritics.contains(&ch),
            "missing diacritic '{ch}' in plan: {:?}",
            plan.covered_diacritics
        );
    }
    assert_eq!(plan.checkpoints.len(), 5);
    for cp in &plan.checkpoints {
        let mp = cp.manifest_path.as_ref().unwrap();
        assert!(mp.is_file());
        let loaded = DumpManifest::from_file(mp).unwrap();
        assert_eq!(loaded.scene_id, cp.qa_scene_id);
        assert!(loaded.l10n.is_some());
    }
}

#[test]
fn rule1_and_rule6_handle_dimension_mismatch_and_ui_only_manifest() {
    let dir = tempdir().unwrap();
    let flags = FLAG_TOP_LEFT_ORIGIN | FLAG_SRGB;

    // 1. Rule 1: 1x reference (80x40) vs 2x current frame (160x80)
    let mut ref_1x = make_box_bg(80, 40, [20, 30, 70, 255]);
    draw_pseudo_text_line(&mut ref_1x, 8, 10, 40, [245, 245, 245, 255]);
    save_png(&ref_1x, &dir.path().join("ref_1x.png"));

    let cur_same_2x = image::imageops::resize(&ref_1x, 160, 80, image::imageops::FilterType::Nearest);
    save_png(&cur_same_2x, &dir.path().join("cur_same_2x.png"));

    let mut cur_diff_2x = make_box_bg(160, 80, [20, 30, 70, 255]);
    draw_pseudo_text_line(&mut cur_diff_2x, 16, 48, 110, [245, 245, 245, 255]);
    save_png(&cur_diff_2x, &dir.path().join("cur_diff_2x.png"));

    let l10n_r1 = L10nSpec {
        target_lang: Some("pt-BR".into()),
        reference_untranslated_path: Some("ref_1x.png".into()),
        enable_paddle_ocr: false,
        expected_boxes: vec![ExpectedTextBox {
            expected_text: Some("Texto traduzido!".into()),
            source_text: Some("未翻訳".into()),
            roi: Some([8, 12, 144, 56]),
            ..Default::default()
        }],
        ..Default::default()
    };

    let rep_match = audit_manifest_l10n(
        &make_l10n_manifest(dir.path(), "cur_same_2x.png", l10n_r1.clone()),
        dir.path(),
        dir.path(),
    )
    .unwrap();
    assert!(!find_rule(&rep_match, "L10N_UNTRANSLATED_SOURCE").passed);

    let rep_clean = audit_manifest_l10n(
        &make_l10n_manifest(dir.path(), "cur_diff_2x.png", l10n_r1),
        dir.path(),
        dir.path(),
    )
    .unwrap();
    assert!(find_rule(&rep_clean, "L10N_UNTRANSLATED_SOURCE").passed);

    // 2. Rule 6: 2x ui_plane (192x96) vs 1x final/postfx (96x48) + ui_plane-only manifest
    let final_1x = vec![[50u8, 80, 120, 255]; 96 * 48];
    write_rqabuf_rgba8(
        dir.path().join("final_1x.rqabuf"),
        96,
        48,
        0,
        RqaSemantic::Final,
        0,
        flags,
        &final_1x,
    )
    .unwrap();

    let mut ui_tm2_2x = vec![[0u8, 0, 0, 0]; 192 * 96];
    for y in 24..56 {
        for x in 24..140 {
            if (x % 6) < 2 || y == 24 {
                ui_tm2_2x[(y * 192 + x) as usize] = [250, 250, 250, 128];
            }
        }
    }
    write_rqabuf_rgba8(
        dir.path().join("ui_tm2_2x.rqabuf"),
        192,
        96,
        0,
        RqaSemantic::UiPlane,
        0,
        flags,
        &ui_tm2_2x,
    )
    .unwrap();

    let mut bufs_mismatch = BTreeMap::new();
    bufs_mismatch.insert("final".into(), "final_1x.rqabuf".into());
    bufs_mismatch.insert("ui_plane".into(), "ui_tm2_2x.rqabuf".into());
    let m_mismatch = DumpManifest {
        schema_version: 1,
        project_id: "r6_dim".into(),
        binary_path: None,
        binary_blake3: Some("0".repeat(64)),
        scene_id: "r6_dim".into(),
        scene_static: true,
        backend: "vulkan".into(),
        frame_graph_order: vec![],
        telemetry: Default::default(),
        frames: vec![FrameEntry {
            frame_index: 0,
            buffers: FrameBuffers::Map(bufs_mismatch),
        }],
        audio: None,
        l10n: Some(L10nSpec {
            enable_paddle_ocr: false,
            expected_boxes: vec![ExpectedTextBox {
                roi: Some([8, 8, 80, 32]),
                role: Some("graphic".into()),
                ..Default::default()
            }],
            ..Default::default()
        }),
    };
    let rep_mismatch = audit_manifest_l10n(&m_mismatch, dir.path(), dir.path()).unwrap();
    assert!(!find_rule(&rep_mismatch, "L10N_TEXTURE_ALPHA_HALO").passed);

    // 3. Manifest with ONLY ui_plane (no final, no role/platform_alpha_mode) still triggers Rule 6
    let mut bufs_ui_only = BTreeMap::new();
    bufs_ui_only.insert("ui_plane".into(), "ui_tm2_2x.rqabuf".into());
    let m_ui_only = DumpManifest {
        schema_version: 1,
        project_id: "r6_ui_only".into(),
        binary_path: None,
        binary_blake3: Some("0".repeat(64)),
        scene_id: "r6_ui_only".into(),
        scene_static: true,
        backend: "vulkan".into(),
        frame_graph_order: vec![],
        telemetry: Default::default(),
        frames: vec![FrameEntry {
            frame_index: 0,
            buffers: FrameBuffers::Map(bufs_ui_only),
        }],
        audio: None,
        l10n: Some(L10nSpec {
            enable_paddle_ocr: false,
            ..Default::default()
        }),
    };
    let rep_ui_only = audit_manifest_l10n(&m_ui_only, dir.path(), dir.path()).unwrap();
    assert!(!find_rule(&rep_ui_only, "L10N_TEXTURE_ALPHA_HALO").passed);
}

#[test]
fn rule3_scaffold_roi_none_with_box_w_px_avoids_false_positive() {
    let dir = tempdir().unwrap();
    let prep = dir.path().join("prepared_pt-BR.json");
    std::fs::write(
        &prep,
        r#"[{
            "scene_id": "sc1",
            "line_id": "l1",
            "box_name": "dialogue",
            "source": "JP",
            "wrapped_text": "Olá guerreiro!",
            "box_w_px": 100.0,
            "box_h_px": 24.0
        }]"#,
    )
    .unwrap();

    let plan = build_l10n_sampling_plan(
        "r3_scaffold",
        &prep,
        "pt-BR",
        None,
        Some(&"0".repeat(64)),
        None,
        None,
        Some(&dir.path().join("scaffolds")),
        4,
    )
    .unwrap();
    let mut manifest = plan.checkpoints[0].manifest.clone();
    let scene_dir = plan.checkpoints[0].manifest_path.as_ref().unwrap().parent().unwrap();

    // Render clean dialogue box at (140, 180) on a 320x240 frame (outside (0,0)-(100,24))
    let mut frame = make_box_bg(320, 240, [16, 20, 44, 255]);
    draw_pseudo_text_line(&mut frame, 140, 180, 90, [245, 245, 245, 255]);
    save_png(&frame, &scene_dir.join("capture.png"));

    let mut bufs = BTreeMap::new();
    bufs.insert("final".into(), "capture.png".into());
    manifest.frames.push(FrameEntry {
        frame_index: 0,
        buffers: FrameBuffers::Map(bufs),
    });
    manifest.l10n.as_mut().unwrap().enable_paddle_ocr = false;

    let rep = audit_manifest_l10n(&manifest, scene_dir, scene_dir).unwrap();
    assert!(
        find_rule(&rep, "L10N_BOX_OVERFLOW_CLIP").passed,
        "scaffold with roi=None must not false-positive against box_w_px/box_h_px"
    );
}

#[test]
fn rule4c_swallowed_pt_br_diacritic_gap() {
    let dir = tempdir().unwrap();
    let mut img = make_box_bg(160, 64, [18, 22, 36, 255]);
    // "Aten" at x=16..40, 16px swallowed gap (>10px), "o" at x=56..64
    draw_pseudo_text_line(&mut img, 16, 24, 24, [245, 245, 245, 255]);
    draw_pseudo_text_line(&mut img, 56, 24, 10, [245, 245, 245, 255]);
    save_png(&img, &dir.path().join("swallowed.png"));

    let l10n = L10nSpec {
        enable_paddle_ocr: false,
        expected_boxes: vec![ExpectedTextBox {
            expected_text: Some("Atenção".into()),
            roi: Some([8, 12, 144, 40]),
            border_inset_px: 2,
            ..Default::default()
        }],
        ..Default::default()
    };
    let rep = audit_manifest_l10n(
        &make_l10n_manifest(dir.path(), "swallowed.png", l10n),
        dir.path(),
        dir.path(),
    )
    .unwrap();
    let f4 = find_rule(&rep, "L10N_MOJIBAKE_GARBLED_GLYPH");
    assert!(!f4.passed);
    assert!(f4.message.contains("swallowed-glyph gap"), "msg: {}", f4.message);
    assert_valid_png(f4.diagnostic_png.as_ref().unwrap());
}

#[test]
fn rule7_wav_rms_active_speech_requires_subtitle() {
    let dir = tempdir().unwrap();
    let (w, h) = (180u32, 90u32);

    let mut sub_present = make_box_bg(w, h, [10, 10, 20, 255]);
    draw_pseudo_text_line(&mut sub_present, 20, 72, 130, [255, 255, 220, 255]);
    save_png(&sub_present, &dir.path().join("sub_present.png"));
    save_png(&make_box_bg(w, h, [10, 10, 20, 255]), &dir.path().join("sub_missing.png"));

    // Loud 440Hz stereo WAV (RMS ~0.35 >> 0.025)
    let sr = 16_000u32;
    let frames = sr as usize;
    let mut samples = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let s = (2.0 * std::f64::consts::PI * 440.0 * (i as f64 / sr as f64)).sin() as f32 * 0.5;
        samples.push(s);
        samples.push(s);
    }
    write_wav_f32_stereo(dir.path().join("speech.wav"), sr, &samples).unwrap();

    let mk = |img_name: &str| {
        let mut m = make_l10n_manifest(
            dir.path(),
            img_name,
            L10nSpec {
                audio_time_ms: Some(500),
                enable_paddle_ocr: false,
                expected_boxes: vec![ExpectedTextBox {
                    expected_text: Some("Fala ativa no áudio!".into()),
                    roi: Some([10, 64, 160, 24]),
                    role: Some("subtitle".into()),
                    ..Default::default()
                }],
                ..Default::default()
            },
        );
        m.audio = Some(av_format::AudioSpec {
            wav_path: "speech.wav".into(),
            reference_wav_path: None,
        });
        m
    };

    assert!(
        find_rule(
            &audit_manifest_l10n(&mk("sub_present.png"), dir.path(), dir.path()).unwrap(),
            "L10N_SUBTITLE_UNDUB_SYNC"
        )
        .passed
    );

    let miss_rep = audit_manifest_l10n(&mk("sub_missing.png"), dir.path(), dir.path()).unwrap();
    let f7 = find_rule(&miss_rep, "L10N_SUBTITLE_UNDUB_SYNC");
    assert!(!f7.passed);
    assert_valid_png(f7.diagnostic_png.as_ref().unwrap());
}

#[test]
fn srt_parser_handles_multibyte_utf8_in_ms_without_panic() {
    let dir = tempdir().unwrap();
    let srt = dir.path().join("utf8_bad_ms.srt");
    std::fs::write(
        &srt,
        "1\n00:00:01,5ç --> 00:00:02,1é\nIgnorar\n\n2\n00:00:03,500 --> 00:00:04,250\nVálido\n",
    )
    .unwrap();
    let cues = load_fmv_cues(&srt).unwrap();
    assert_eq!(cues.len(), 1);
    assert_eq!(cues[0].index, 2);
    assert_eq!(cues[0].start_ms, 3500);
    assert_eq!(cues[0].end_ms, 4250);
    assert_eq!(cues[0].text, "Válido");
}

/// Draws a 14x14 multi-stroke CJK ideograph bitmap (4 horizontal bars + 4 vertical bars).
fn draw_dense_cjk_ideograph(img: &mut RgbaImage, x0: u32, y0: u32, color: [u8; 4], variant: u8) {
    // Outer square / radical frame strokes + interior grid bars
    for i in 0..14 {
        img.put_pixel(x0 + i, y0 + 1, Rgba(color));
        img.put_pixel(x0 + i, y0 + 12, Rgba(color));
        img.put_pixel(x0 + 1, y0 + i, Rgba(color));
        img.put_pixel(x0 + 12, y0 + i, Rgba(color));
    }
    // Interior horizontal strokes
    for x in 1..13 {
        img.put_pixel(x0 + x, y0 + 4, Rgba(color));
        img.put_pixel(x0 + x, y0 + 8, Rgba(color));
    }
    // Interior vertical strokes
    for y in 1..13 {
        img.put_pixel(x0 + 5, y0 + y, Rgba(color));
        if variant % 2 == 0 {
            img.put_pixel(x0 + 9, y0 + y, Rgba(color));
        } else if y < 10 {
            img.put_pixel(x0 + 8, y0 + y, Rgba(color));
        }
    }
}

#[test]
fn rule1_cleartype_latin_pairs_pass_and_cjk_2d_bitmaps_trigger() {
    let dir = tempdir().unwrap();
    let (w, h) = (260u32, 80u32);
    let bg = [20u8, 30, 70, 255];
    let fg = [245u8, 245, 245, 255];
    // High-chroma low-luma ClearType RGB subpixel fringe bridge (dl ~ 0.19 < 0.28)
    let fringe = [165u8, 25, 45, 255];

    // 1. Synthetic ClearType-bridged Latin pairs: "Gu", "fi", "fl", "rn", "Wm", "0***"
    let mut latin = make_box_bg(w, h, bg);
    let mut draw_glyph = |x0: u32, y0: u32, rows: &[&str]| {
        for (dy, row) in rows.iter().enumerate() {
            for (dx, ch) in row.chars().enumerate() {
                if ch == '#' {
                    latin.put_pixel(x0 + dx as u32, y0 + dy as u32, Rgba(fg));
                } else if ch == '~' {
                    latin.put_pixel(x0 + dx as u32, y0 + dy as u32, Rgba(fringe));
                }
            }
        }
    };

    // "Gu" (13x12 with 1px ClearType fringe bridging G and u)
    draw_glyph(16, 20, &[
        ".#####.......",
        "##...##......",
        "##...........",
        "##...........",
        "##..###~#...#",
        "##...##~#...#",
        "##...##~#...#",
        "##...##~#...#",
        "##...##~#...#",
        ".#####..#####",
        "............#",
        ".............",
    ]);
    // "fi" (12x12 with ClearType bridge)
    draw_glyph(36, 20, &[
        "...###...#...",
        "..##.#.......",
        "..##.........",
        ".#####~..#...",
        "..##.....#...",
        "..##.....#...",
        "..##.....#...",
        "..##.....#...",
        "..##.....#...",
        "..##.....#...",
        ".............",
        ".............",
    ]);
    // "fl" (12x12 with ClearType bridge)
    draw_glyph(54, 20, &[
        "...###..##...",
        "..##.#..##...",
        "..##....##...",
        ".#####~~##...",
        "..##....##...",
        "..##....##...",
        "..##....##...",
        "..##....##...",
        "..##....##...",
        "..##....##...",
        ".............",
        ".............",
    ]);
    // "rn" (13x12 with ClearType bridge)
    draw_glyph(72, 20, &[
        ".............",
        ".............",
        ".............",
        ".#.###~#####.",
        ".###..~##..##",
        ".##...~##..##",
        ".##....##..##",
        ".##....##..##",
        ".##....##..##",
        ".##....##..##",
        ".............",
        ".............",
    ]);
    // "Wm" (19x12 with ClearType bridge)
    draw_glyph(92, 20, &[
        "#...#...#..........",
        "#...#...#..........",
        "#..###..#..........",
        ".#.#.#.#.~###.###..",
        ".#.#.#.#.~#..#..#..",
        ".#.#.#.#..#..#..#..",
        "..##.##...#..#..#..",
        "..##.##...#..#..#..",
        "..#...#...#..#..#..",
        "..#...#...#..#..#..",
        "...................",
        "...................",
    ]);
    // "0***" (24x12 with ClearType bridges)
    draw_glyph(120, 20, &[
        ".####...................",
        "##..##~.#.#~.#.#~.#.#...",
        "##..##~.###~.###~.###...",
        "##..##~#.#.#~#.#.#~#.#.#",
        "##..##~.###~.###~.###...",
        "##..##~.#.#~.#.#~.#.#...",
        "##..##..................",
        "##..##..................",
        ".####...................",
        "........................",
        "........................",
        "........................",
    ]);
    save_png(&latin, &dir.path().join("latin_cleartype.png"));

    let western_l10n = L10nSpec {
        target_lang: Some("en-US".into()),
        enable_paddle_ocr: false,
        expected_boxes: vec![ExpectedTextBox {
            box_id: Some("ui_latin".into()),
            roi: Some([8, 12, 240, 48]),
            border_inset_px: 2,
            ..Default::default()
        }],
        ..Default::default()
    };

    let latin_rep = audit_manifest_l10n(
        &make_l10n_manifest(dir.path(), "latin_cleartype.png", western_l10n.clone()),
        dir.path(),
        dir.path(),
    )
    .unwrap();
    let f1_latin = find_rule(&latin_rep, "L10N_UNTRANSLATED_SOURCE");
    assert!(
        f1_latin.passed && f1_latin.offending_pixels == 0,
        "ClearType Latin pairs must pass with 0 hits: {f1_latin:#?}"
    );
    assert!(latin_rep.diagnostics.is_empty());

    // 2. Multi-stroke CJK ideograph bitmaps (古剑, 奇谭, 天地) MUST trigger Rule 1
    let mut cjk = make_box_bg(w, h, bg);
    draw_dense_cjk_ideograph(&mut cjk, 18, 22, fg, 0); // 古
    draw_dense_cjk_ideograph(&mut cjk, 35, 22, fg, 1); // 剑
    draw_dense_cjk_ideograph(&mut cjk, 56, 22, fg, 0); // 奇
    draw_dense_cjk_ideograph(&mut cjk, 73, 22, fg, 1); // 谭
    draw_dense_cjk_ideograph(&mut cjk, 94, 22, fg, 0); // 天
    draw_dense_cjk_ideograph(&mut cjk, 111, 22, fg, 1); // 地
    save_png(&cjk, &dir.path().join("cjk_bitmaps.png"));

    let cjk_rep = audit_manifest_l10n(
        &make_l10n_manifest(dir.path(), "cjk_bitmaps.png", western_l10n.clone()),
        dir.path(),
        dir.path(),
    )
    .unwrap();
    let f1_cjk = find_rule(&cjk_rep, "L10N_UNTRANSLATED_SOURCE");
    assert!(!f1_cjk.passed, "multi-stroke CJK bitmaps must fail Rule 1");
    assert_valid_png(f1_cjk.diagnostic_png.as_ref().unwrap());

    // 3. Left-right radical square CJK glyph (14x14) with 1px core connection across middle valley
    //    must NOT be falsely split & dropped as a ClearType Latin pair.
    let mut lr_cjk = make_box_bg(w, h, bg);
    for gx in [20u32, 42u32] {
        // Left radical (cols 0..6): 3 horiz bars + 2 vert strokes
        for y in [1usize, 5, 9, 12] {
            for x in 0..=5 {
                lr_cjk.put_pixel(gx + x as u32, 22 + y as u32, Rgba(fg));
            }
        }
        for y in 1..=12 {
            lr_cjk.put_pixel(gx + 1, 22 + y, Rgba(fg));
            lr_cjk.put_pixel(gx + 4, 22 + y, Rgba(fg));
        }
        // Single 1px core bridge at col 6, row 5 connecting left & right radicals (col_core == 1)
        lr_cjk.put_pixel(gx + 6, 27, Rgba(fg));
        // Right radical (cols 7..13): 3 horiz bars + 2 vert strokes
        for y in [1usize, 5, 9, 12] {
            for x in 7..=13 {
                lr_cjk.put_pixel(gx + x as u32, 22 + y as u32, Rgba(fg));
            }
        }
        for y in 1..=12 {
            lr_cjk.put_pixel(gx + 8, 22 + y, Rgba(fg));
            lr_cjk.put_pixel(gx + 12, 22 + y, Rgba(fg));
        }
    }
    save_png(&lr_cjk, &dir.path().join("lr_cjk.png"));
    let lr_rep = audit_manifest_l10n(
        &make_l10n_manifest(dir.path(), "lr_cjk.png", western_l10n),
        dir.path(),
        dir.path(),
    )
    .unwrap();
    assert!(
        !find_rule(&lr_rep, "L10N_UNTRANSLATED_SOURCE").passed,
        "1px-connected left-right CJK radicals must still trigger Rule 1"
    );
}

/// Draws a hollow 16x24 Latin-like HD glyph ('e'/'o' shape with 2 vertical walls and 3 horizontal bars).
fn draw_hd_latin_glyph(img: &mut RgbaImage, x0: u32, y0: u32, color: [u8; 4]) {
    for y in y0..y0 + 24 {
        for dx in [0, 1, 14, 15] {
            img.put_pixel(x0 + dx, y, Rgba(color));
        }
    }
    for x in x0..x0 + 16 {
        for dy in [0, 1, 11, 12, 22, 23] {
            img.put_pixel(x, y0 + dy, Rgba(color));
        }
    }
}

#[test]
fn rule4_and_rule5_hd_clean_en_ptbr_avoid_false_positives_and_catch_real_defects() {
    let dir = tempdir().unwrap();
    let (w, h) = (720u32, 160u32);
    let bg = [20u8, 28, 48, 255];
    let fg = [245u8, 245, 245, 255];

    // 1. Clean HD 2-line PT-BR box (24px tall lines, 14px normal word spaces > 10px PS1 default,
    //    vertical 'I'/'l' stems 5x24, horizontal em-dash 38x7, and 8x8 solid period/bullet).
    let mut clean_hd = make_box_bg(w, h, bg);
    // Line 1 (y=20..44): vertical stem 'I' (5x24) + hollow Latin glyphs + 14px word spaces + em-dash (38x7) + 8x8 dot
    // Plus 4px floating diacritics 3px above line 1 (y=13..17) separated by 65px sky to guard against phantom accent slivers
    draw_rect(&mut clean_hd, 36, 13, 10, 4, fg);
    draw_rect(&mut clean_hd, 111, 13, 10, 4, fg);
    draw_rect(&mut clean_hd, 24, 20, 5, 24, fg);
    draw_hd_latin_glyph(&mut clean_hd, 36, 20, fg);
    draw_hd_latin_glyph(&mut clean_hd, 56, 20, fg);
    // 14px normal HD word space (72..86)
    draw_hd_latin_glyph(&mut clean_hd, 86, 20, fg);
    draw_hd_latin_glyph(&mut clean_hd, 106, 20, fg);
    // 14px space + horizontal em-dash (38x7, aspect 5.4, fill 1.0) + 14px space
    draw_rect(&mut clean_hd, 136, 30, 38, 7, fg);
    draw_hd_latin_glyph(&mut clean_hd, 188, 20, fg);
    draw_hd_latin_glyph(&mut clean_hd, 208, 20, fg);
    // 8x8 solid period/dot (< 55% of 24px band height)
    draw_rect(&mut clean_hd, 228, 36, 8, 8, fg);

    // Line 2 (y=76..100): cleanly separated by 32px blank valley, also with floating 4px diacritics above it
    draw_rect(&mut clean_hd, 36, 69, 10, 4, fg);
    draw_rect(&mut clean_hd, 111, 69, 10, 4, fg);
    draw_rect(&mut clean_hd, 24, 76, 5, 24, fg);
    draw_hd_latin_glyph(&mut clean_hd, 36, 76, fg);
    draw_hd_latin_glyph(&mut clean_hd, 56, 76, fg);
    draw_hd_latin_glyph(&mut clean_hd, 86, 76, fg);
    draw_hd_latin_glyph(&mut clean_hd, 106, 76, fg);
    draw_hd_latin_glyph(&mut clean_hd, 136, 76, fg);
    draw_hd_latin_glyph(&mut clean_hd, 156, 76, fg);
    save_png(&clean_hd, &dir.path().join("clean_hd.png"));

    let l10n_hd = L10nSpec {
        target_lang: Some("pt-BR".into()),
        enable_paddle_ocr: false,
        expected_boxes: vec![ExpectedTextBox {
            expected_text: Some("Ação — coração!\nBênção pronta!".into()),
            roi: Some([10, 10, 700, 140]),
            border_inset_px: 2,
            ..Default::default()
        }],
        ..Default::default()
    };

    let clean_rep = audit_manifest_l10n(
        &make_l10n_manifest(dir.path(), "clean_hd.png", l10n_hd.clone()),
        dir.path(),
        dir.path(),
    )
    .unwrap();
    for rule in [
        "L10N_UNTRANSLATED_SOURCE",
        "L10N_EXPECTED_TEXT_MISMATCH",
        "L10N_BOX_OVERFLOW_CLIP",
        "L10N_MOJIBAKE_GARBLED_GLYPH",
        "L10N_LINE_OVERLAP_EMPTY",
    ] {
        let f = find_rule(&clean_rep, rule);
        assert!(f.passed, "HD clean PT-BR should pass {rule}, got: {}", f.message);
    }

    // 2. Real HD tofu block (18x22, aspect 0.82, >= 55% of 24px band) MUST fail Rule 4a
    let mut hd_tofu = clean_hd.clone();
    draw_rect(&mut hd_tofu, 250, 21, 18, 22, fg);
    save_png(&hd_tofu, &dir.path().join("hd_tofu.png"));
    let tofu_rep = audit_manifest_l10n(
        &make_l10n_manifest(dir.path(), "hd_tofu.png", l10n_hd.clone()),
        dir.path(),
        dir.path(),
    )
    .unwrap();
    let f4_tofu = find_rule(&tofu_rep, "L10N_MOJIBAKE_GARBLED_GLYPH");
    assert!(!f4_tofu.passed && f4_tofu.message.contains("solid tofu block"), "got: {}", f4_tofu.message);

    // 3. Real HD swallowed PT-BR diacritic hole (44px blank gap in 24px band) MUST fail Rule 4c
    let mut hd_gap = make_box_bg(w, h, bg);
    draw_hd_latin_glyph(&mut hd_gap, 24, 20, fg);
    draw_hd_latin_glyph(&mut hd_gap, 44, 20, fg);
    // 12px normal spaces + 44px swallowed diacritic hole
    draw_hd_latin_glyph(&mut hd_gap, 72, 20, fg);
    draw_hd_latin_glyph(&mut hd_gap, 100, 20, fg);
    draw_hd_latin_glyph(&mut hd_gap, 160, 20, fg);
    draw_hd_latin_glyph(&mut hd_gap, 24, 76, fg);
    draw_hd_latin_glyph(&mut hd_gap, 44, 76, fg);
    save_png(&hd_gap, &dir.path().join("hd_gap.png"));
    let gap_rep = audit_manifest_l10n(
        &make_l10n_manifest(dir.path(), "hd_gap.png", l10n_hd.clone()),
        dir.path(),
        dir.path(),
    )
    .unwrap();
    let f4_gap = find_rule(&gap_rep, "L10N_MOJIBAKE_GARBLED_GLYPH");
    assert!(!f4_gap.passed && f4_gap.message.contains("swallowed-glyph gap"), "got: {}", f4_gap.message);

    // 4. Real HD vertical line overlap: 2 body runs merged into one band with 2px colliding bridge
    let mut hd_ov = make_box_bg(w, h, bg);
    for gx in [24u32, 48, 72, 96, 120, 144, 168] {
        // Line 1 body y=20..36, Line 2 body y=38..54, colliding ascenders/descenders on y=36..38
        draw_rect(&mut hd_ov, gx, 20, 12, 15, fg);
        draw_rect(&mut hd_ov, gx + 4, 35, 4, 3, fg);
        draw_rect(&mut hd_ov, gx, 38, 12, 15, fg);
    }
    save_png(&hd_ov, &dir.path().join("hd_ov.png"));
    let ov_rep = audit_manifest_l10n(
        &make_l10n_manifest(dir.path(), "hd_ov.png", l10n_hd),
        dir.path(),
        dir.path(),
    )
    .unwrap();
    let f5_ov = find_rule(&ov_rep, "L10N_LINE_OVERLAP_EMPTY");
    assert!(!f5_ov.passed, "merged colliding HD lines must fail Rule 5: {}", f5_ov.message);
}

#[test]
fn dual_jp_zh_ocr_selection_and_probe_detects_both_models() {
    // Pure Hiragana: JP high-conf wins over empty/garbled CH
    let (t, c) = select_dual_ocr_candidate(("71x".into(), 0.55), ("ありがとうまたあした".into(), 0.96));
    assert_eq!(t, "ありがとうまたあした");
    assert!(c > 0.90);

    // Pure Katakana: JP high-conf wins over CH Latin noise
    let (t, _) = select_dual_ocr_candidate(("7X17-9".into(), 0.62), ("テストデータ".into(), 0.95));
    assert_eq!(t, "テストデータ");

    // Traditional/Simplified Chinese: CH high-conf wins over lower-conf JP
    let (t, _) = select_dual_ocr_candidate(
        ("天地劫・神魔至尊傳".into(), 0.95),
        ("天地劫・神魔".into(), 0.78),
    );
    assert_eq!(t, "天地劫・神魔至尊傳");

    // Clean English with em-dash (single & multiple dashes) and short PT-BR with diacritics:
    // stray JP 'ー' hallucinations must NOT beat clean CH Latin
    let (t, _) = select_dual_ocr_candidate(
        ("I'll hold the gate - stand back!".into(), 0.92),
        ("I'll hold the gate ー stand back!".into(), 0.94),
    );
    assert_eq!(t, "I'll hold the gate - stand back!");
    assert!(find_untranslated_eastern_chars(&t, &[]).is_empty());

    let (t2, _) = select_dual_ocr_candidate(
        ("Wait - stop - now!".into(), 0.93),
        ("Wait ー stop ー now!".into(), 0.91),
    );
    assert_eq!(t2, "Wait - stop - now!");

    let (t3, _) = select_dual_ocr_candidate(("Ação -".into(), 0.90), ("Ação ー".into(), 0.92));
    assert_eq!(t3, "Ação -");

    // Probe detects both primary ZH and secondary JP assets in the same directory
    let dir = tempdir().unwrap();
    std::fs::write(dir.path().join("det.onnx"), b"det").unwrap();
    std::fs::write(dir.path().join("rec.onnx"), b"ch-rec").unwrap();
    std::fs::write(dir.path().join("ppocr_keys_v1.txt"), "a\nb\n").unwrap();
    std::fs::write(dir.path().join("japan_rec.onnx"), b"jp-rec").unwrap();
    std::fs::write(dir.path().join("japan_dict.txt"), "あ\nい\n").unwrap();
    let st = probe_paddle_dynamic(Some(dir.path()));
    assert!(st.rec_model_path.as_deref().is_some_and(|p| p.ends_with("rec.onnx")));
    assert!(st.dict_path.as_deref().is_some_and(|p| p.ends_with("ppocr_keys_v1.txt")));
    assert!(st.japan_rec_model_path.as_deref().is_some_and(|p| p.ends_with("japan_rec.onnx")));
    assert!(st.japan_dict_path.as_deref().is_some_and(|p| p.ends_with("japan_dict.txt")));
}
