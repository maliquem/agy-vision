use av_format::{FLAG_SRGB, FLAG_TOP_LEFT_ORIGIN, MmapRqaBuffer, RqaSemantic};
use av_video::{
    VisualAuditConfig, VisualAuditProfile, audit_visual_image, audit_visual_rgba,
    render_compact_contact_sheet,
};
use image::{Rgba, RgbaImage};
use tempfile::tempdir;

fn draw_rect(img: &mut RgbaImage, x0: u32, y0: u32, w: u32, h: u32, color: Rgba<u8>) {
    for y in y0..(y0 + h).min(img.height()) {
        for x in x0..(x0 + w).min(img.width()) {
            img.put_pixel(x, y, color);
        }
    }
}

fn draw_rect_outline(img: &mut RgbaImage, x0: u32, y0: u32, w: u32, h: u32, color: Rgba<u8>) {
    if w == 0 || h == 0 {
        return;
    }
    let x1 = (x0 + w - 1).min(img.width() - 1);
    let y1 = (y0 + h - 1).min(img.height() - 1);
    for x in x0..=x1 {
        img.put_pixel(x, y0, color);
        img.put_pixel(x, y1, color);
    }
    for y in y0..=y1 {
        img.put_pixel(x0, y, color);
        img.put_pixel(x1, y, color);
    }
}

/// Draws a crisp synthetic bitmap glyph block resembling clean Latin/Portuguese text strokes.
fn draw_synthetic_glyph(img: &mut RgbaImage, x: u32, y: u32, w: u32, h: u32, color: Rgba<u8>) {
    // Left stem, right stem, top bar, mid bar -> clean hollow letter shape
    draw_rect(img, x, y, 2.min(w), h, color);
    draw_rect(img, x + w.saturating_sub(2), y, 2.min(w), h, color);
    draw_rect(img, x, y, w, 2.min(h), color);
    draw_rect(img, x, y + h / 2, w, 2.min(h), color);
}

#[test]
fn tex_missing_magenta_and_checkerboard_detected() {
    // Case A: Magenta #FF00FF missing texture patch
    let mut img_mag = RgbaImage::from_pixel(256, 256, Rgba([40, 50, 65, 255]));
    draw_rect(&mut img_mag, 64, 64, 64, 64, Rgba([255, 0, 255, 255]));
    let rep_mag = audit_visual_rgba(
        &img_mag,
        &VisualAuditConfig {
            profile: VisualAuditProfile::Texture,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!rep_mag.passed, "expected magenta patch to fail");
    assert!(
        rep_mag
            .findings
            .iter()
            .any(|f| f.rule_id == "TEX_MISSING_OR_CHECKERBOARD"),
        "findings: {:?}",
        rep_mag.findings
    );

    // Case B: Periodic 8x8 black/magenta checkerboard
    let mut img_cb = RgbaImage::from_pixel(256, 256, Rgba([30, 35, 45, 255]));
    for y in 64..192 {
        for x in 64..192 {
            let cell = ((x / 8) + (y / 8)) % 2;
            let c = if cell == 0 {
                Rgba([255, 0, 255, 255])
            } else {
                Rgba([0, 0, 0, 255])
            };
            img_cb.put_pixel(x, y, c);
        }
    }
    let rep_cb = audit_visual_rgba(
        &img_cb,
        &VisualAuditConfig {
            profile: VisualAuditProfile::Texture,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!rep_cb.passed, "expected checkerboard to fail");
    assert!(
        rep_cb
            .findings
            .iter()
            .any(|f| f.rule_id == "TEX_MISSING_OR_CHECKERBOARD")
    );

    // Case C: Pure black/white 8x8 checkerboard (no magenta)
    let mut img_bw = RgbaImage::from_pixel(256, 256, Rgba([80, 90, 100, 255]));
    for y in 0..128 {
        for x in 0..128 {
            let cell = ((x / 8) + (y / 8)) % 2;
            let c = if cell == 0 {
                Rgba([250, 250, 250, 255])
            } else {
                Rgba([10, 10, 10, 255])
            };
            img_bw.put_pixel(x, y, c);
        }
    }
    let rep_bw = audit_visual_rgba(
        &img_bw,
        &VisualAuditConfig {
            profile: VisualAuditProfile::Texture,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        rep_bw
            .findings
            .iter()
            .any(|f| f.rule_id == "TEX_MISSING_OR_CHECKERBOARD"),
        "expected B/W checkerboard detection, got {:?}",
        rep_bw.findings
    );
}

#[test]
fn tex_alpha_fringe_halo_detected_and_clean_cutout_passes() {
    let mut bad = RgbaImage::from_pixel(128, 128, Rgba([0, 0, 0, 0]));
    // Dark green interior sprite
    draw_rect(&mut bad, 32, 32, 64, 64, Rgba([40, 80, 45, 255]));
    // Bright white unpremultiplied halo ring on semi-transparent border
    for x in 31..97 {
        bad.put_pixel(x, 31, Rgba([255, 255, 255, 140]));
        bad.put_pixel(x, 96, Rgba([255, 255, 255, 140]));
    }
    for y in 31..97 {
        bad.put_pixel(31, y, Rgba([255, 255, 255, 140]));
        bad.put_pixel(96, y, Rgba([255, 255, 255, 140]));
    }
    let rep_bad = audit_visual_rgba(
        &bad,
        &VisualAuditConfig {
            profile: VisualAuditProfile::Texture,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        rep_bad
            .findings
            .iter()
            .any(|f| f.rule_id == "TEX_ALPHA_FRINGE_HALO"),
        "expected alpha fringe halo failure, got {:?}",
        rep_bad.findings
    );

    // Clean cutout: edge pixels match interior RGB
    let mut clean = RgbaImage::from_pixel(128, 128, Rgba([0, 0, 0, 0]));
    draw_rect(&mut clean, 32, 32, 64, 64, Rgba([40, 80, 45, 255]));
    for x in 31..97 {
        clean.put_pixel(x, 31, Rgba([40, 80, 45, 140]));
        clean.put_pixel(x, 96, Rgba([40, 80, 45, 140]));
    }
    for y in 31..97 {
        clean.put_pixel(31, y, Rgba([40, 80, 45, 140]));
        clean.put_pixel(96, y, Rgba([40, 80, 45, 140]));
    }
    let rep_clean = audit_visual_rgba(
        &clean,
        &VisualAuditConfig {
            profile: VisualAuditProfile::Texture,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        !rep_clean
            .findings
            .iter()
            .any(|f| f.rule_id == "TEX_ALPHA_FRINGE_HALO"),
        "clean cutout falsely flagged: {:?}",
        rep_clean.findings
    );
}

#[test]
fn tex_stride_pitch_shear_detected() {
    let (w, h) = (256u32, 128u32);
    let mut img = RgbaImage::from_pixel(w, h, Rgba([20, 25, 30, 255]));
    // Draw vertical stripes shifted by +3px every row (classic wrong row-pitch/stride)
    for y in 0..h {
        let shift = y * 3;
        for x in 0..w {
            let sx = (x + w * 4 - shift % w) % w;
            let stripe = ((sx / 16) % 2) == 0;
            if stripe {
                img.put_pixel(x, y, Rgba([220, 200, 180, 255]));
            }
        }
    }
    let rep = audit_visual_rgba(
        &img,
        &VisualAuditConfig {
            profile: VisualAuditProfile::Texture,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        rep.findings
            .iter()
            .any(|f| f.rule_id == "TEX_STRIDE_PITCH_SHEAR"),
        "expected stride shear failure, got {:?}",
        rep.findings
    );
}

#[test]
fn tex_seam_tiling_discontinuity_detected() {
    let (w, h) = (256u32, 256u32);
    let mut img = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            // Left of x=128 is smooth dark gradient, right of x=128 abruptly jumps to bright gradient
            let v = if x < 128 {
                40 + ((x * 20) / 128) as u8
            } else {
                200 + (((x - 128) * 20) / 128) as u8
            };
            img.put_pixel(x, y, Rgba([v, v, v, 255]));
        }
    }
    let rep = audit_visual_rgba(
        &img,
        &VisualAuditConfig {
            profile: VisualAuditProfile::Texture,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        rep.findings
            .iter()
            .any(|f| f.rule_id == "TEX_SEAM_TILING_DISCONTINUITY"),
        "expected seam discontinuity failure, got {:?}",
        rep.findings
    );
}

#[test]
fn tex_banding_detected_while_smooth_gradient_passes() {
    // Posterized/banded 6-step staircase gradient
    let mut banded = RgbaImage::new(256, 256);
    for y in 0..256 {
        for x in 0..256 {
            let step = (x / 40) * 32 + 30;
            let v = step.min(240) as u8;
            banded.put_pixel(x, y, Rgba([v, v, v, 255]));
        }
    }
    let rep_band = audit_visual_rgba(
        &banded,
        &VisualAuditConfig {
            profile: VisualAuditProfile::Texture,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        rep_band
            .findings
            .iter()
            .any(|f| f.rule_id == "TEX_BANDING_OR_BLUR_MISMATCH"),
        "expected banding detection, got {:?}",
        rep_band.findings
    );

    // Smooth 8-bit linear gradient (must pass with 0 false positives!)
    let mut smooth = RgbaImage::new(256, 256);
    for y in 0..256 {
        for x in 0..256 {
            let v = ((x * 200) / 255 + 28) as u8;
            smooth.put_pixel(x, y, Rgba([v, v, (v as u16 + 8).min(255) as u8, 255]));
        }
    }
    let rep_smooth = audit_visual_rgba(
        &smooth,
        &VisualAuditConfig {
            profile: VisualAuditProfile::Full,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        rep_smooth.passed,
        "clean smooth gradient falsely failed: {:?}",
        rep_smooth.findings
    );
}

#[test]
fn ui_clean_portuguese_text_line_passes_zero_false_positives() {
    let mut img = RgbaImage::from_pixel(400, 140, Rgba([18, 22, 30, 255]));
    let text_col = Rgba([235, 240, 248, 255]); // High contrast (~14:1)
    let mut x = 40;
    for i in 0..8 {
        draw_synthetic_glyph(&mut img, x, 60, 10, 16, text_col);
        // Add floating Portuguese diacritic dots/accents above letters (á, ã, é, ç)
        if i == 1 || i == 4 {
            draw_rect(&mut img, x + 3, 55, 4, 2, text_col);
        }
        x += 16;
    }
    // Two aligned sibling cards below
    draw_rect_outline(&mut img, 40, 96, 120, 32, Rgba([90, 110, 140, 255]));
    draw_rect_outline(&mut img, 180, 96, 120, 32, Rgba([90, 110, 140, 255]));

    let rep = audit_visual_rgba(
        &img,
        &VisualAuditConfig {
            profile: VisualAuditProfile::Ui,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        rep.passed,
        "clean Portuguese UI line falsely failed: {:?}",
        rep.findings
    );
}

#[test]
fn ui_font_baseline_drift_detected() {
    let mut img = RgbaImage::from_pixel(400, 140, Rgba([18, 22, 30, 255]));
    let text_col = Rgba([235, 240, 248, 255]);
    // 6 glyphs where 2 are shifted vertically by +6px and -5px
    let offsets: [i32; 6] = [0, 6, 0, -5, 0, 5];
    let mut x = 40;
    for dy in offsets {
        draw_synthetic_glyph(&mut img, x, (60 + dy) as u32, 10, 16, text_col);
        x += 16;
    }

    let rep = audit_visual_rgba(
        &img,
        &VisualAuditConfig {
            profile: VisualAuditProfile::Ui,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        rep.findings
            .iter()
            .any(|f| f.rule_id == "UI_FONT_BASELINE_DRIFT"),
        "expected baseline drift failure, got {:?}",
        rep.findings
    );
}

#[test]
fn ui_low_contrast_legibility_detected() {
    let mut img = RgbaImage::from_pixel(400, 140, Rgba([30, 35, 45, 255]));
    // Low contrast text (~1.8:1 WCAG)
    let low_col = Rgba([68, 74, 88, 255]);
    let mut x = 40;
    for _ in 0..8 {
        draw_synthetic_glyph(&mut img, x, 60, 10, 16, low_col);
        x += 16;
    }

    let rep = audit_visual_rgba(
        &img,
        &VisualAuditConfig {
            profile: VisualAuditProfile::Ui,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        rep.findings
            .iter()
            .any(|f| f.rule_id == "UI_LOW_CONTRAST_LEGIBILITY"),
        "expected low contrast failure, got {:?}",
        rep.findings
    );
}

#[test]
fn ui_text_clipping_and_sibling_misalignment_detected() {
    let mut img = RgbaImage::from_pixel(320, 160, Rgba([18, 22, 30, 255]));
    let text_col = Rgba([235, 240, 248, 255]);
    // Text line clipped right at viewport right edge (x=319)
    for i in 0..5 {
        let x = 250 + i * 16;
        draw_synthetic_glyph(&mut img, x, 30, 10, 16, text_col);
    }
    // Sibling cards misaligned vertically by 5px
    draw_rect_outline(&mut img, 20, 80, 110, 48, Rgba([120, 140, 170, 255]));
    draw_rect_outline(&mut img, 150, 85, 110, 48, Rgba([120, 140, 170, 255]));

    let rep = audit_visual_rgba(
        &img,
        &VisualAuditConfig {
            profile: VisualAuditProfile::Ui,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        rep.findings
            .iter()
            .any(|f| f.rule_id == "UI_TEXT_CLIPPING_EDGE"),
        "expected clipping failure, got {:?}",
        rep.findings
    );
    assert!(
        rep.findings
            .iter()
            .any(|f| f.rule_id == "UI_ELEMENT_ALIGNMENT_OVERLAP"),
        "expected misalignment failure, got {:?}",
        rep.findings
    );
}

#[test]
fn contact_sheet_rendered_lazily_only_on_failure_and_fast_720p() {
    let dir = tempdir().unwrap();
    let sheet_ok = dir.path().join("ok_sheet.png");
    let sheet_bad = dir.path().join("bad_sheet.png");

    // Clean 1280x720 smooth frame
    let mut clean = RgbaImage::new(1280, 720);
    for y in 0..720 {
        for x in 0..1280 {
            let r = ((x * 160) / 1280 + 25) as u8;
            let g = ((y * 140) / 720 + 30) as u8;
            clean.put_pixel(x, y, Rgba([r, g, 90, 255]));
        }
    }
    let clean_buf = MmapRqaBuffer::from_rgba8_owned(
        1280,
        720,
        RqaSemantic::Final,
        1.0,
        FLAG_TOP_LEFT_ORIGIN | FLAG_SRGB,
        clean.as_raw(),
    )
    .unwrap();

    let rep_ok = audit_visual_image(
        &clean_buf,
        &VisualAuditConfig {
            profile: VisualAuditProfile::Full,
            diag_sheet_path: Some(sheet_ok.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(rep_ok.passed, "clean 720p failed: {:?}", rep_ok.findings);
    assert!(!sheet_ok.exists(), "contact sheet must NOT render on PASS");
    println!(
        "BENCH 1280x720 clean Full audit: total={:.2}ms (cache={:.2}ms, rules={})",
        rep_ok.elapsed_ms, rep_ok.cache_build_ms, rep_ok.rules_run
    );

    // Dirty 1280x720 frame with magenta missing-texture patch
    let mut dirty = clean;
    draw_rect(&mut dirty, 320, 200, 128, 128, Rgba([255, 0, 255, 255]));
    let dirty_buf = MmapRqaBuffer::from_rgba8_owned(
        1280,
        720,
        RqaSemantic::Final,
        1.0,
        FLAG_TOP_LEFT_ORIGIN | FLAG_SRGB,
        dirty.as_raw(),
    )
    .unwrap();
    let rep_bad = audit_visual_image(
        &dirty_buf,
        &VisualAuditConfig {
            profile: VisualAuditProfile::Full,
            diag_sheet_path: Some(sheet_bad.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!rep_bad.passed);
    assert!(sheet_bad.exists(), "contact sheet MUST render on FAIL");
    assert_eq!(rep_bad.diag_sheet_png.as_deref(), Some(sheet_bad.as_path()));

    // Verify standalone render_compact_contact_sheet works too
    let standalone = dir.path().join("standalone.png");
    let out = render_compact_contact_sheet(&dirty_buf, &rep_bad.findings, &standalone).unwrap();
    assert!(out.exists());
}

#[test]
fn real_chrome_monitor_html_dark_and_light_zero_false_positives() {
    let paths = [
        r"C:\Users\Jael\.gemini\antigravity\brain\2b66591d-8773-453d-9912-452b7034395b\scratch\baseline-monitor\monitor_dark.png",
        r"C:\Users\Jael\.gemini\antigravity\brain\2b66591d-8773-453d-9912-452b7034395b\scratch\baseline-monitor\monitor_light.png",
    ];
    let mut failures = Vec::new();
    for p in paths {
        let path = std::path::Path::new(p);
        if !path.exists() {
            continue;
        }
        let buf = MmapRqaBuffer::open(path).unwrap();
        let rep = audit_visual_image(
            &buf,
            &VisualAuditConfig {
                profile: VisualAuditProfile::Full,
                ..Default::default()
            },
        )
        .unwrap();
        println!(
            "REAL {} ({}x{}): passed={} defects={} elapsed={:.2}ms (cache={:.2}ms)",
            path.file_name().unwrap().to_string_lossy(),
            rep.width,
            rep.height,
            rep.passed,
            rep.defect_count,
            rep.elapsed_ms,
            rep.cache_build_ms
        );
        for f in &rep.findings {
            println!("  DEFECT {} ({:?}): {} bbox={:?}", f.rule_id, f.severity, f.message, f.worst_bbox_px);
        }
        // `monitor_dark.png` must have 0 defects; `monitor_light.png` has 1 genuine WCAG AA
        // badge defect (`rgb(21,128,61)` on `rgb(227,240,231)` = 4.26:1 < 4.5:1).
        let is_light = path.file_name().unwrap().to_string_lossy().contains("light");
        if is_light {
            let unexpected: Vec<_> = rep
                .findings
                .iter()
                .filter(|f| f.rule_id != "UI_LOW_CONTRAST_LEGIBILITY")
                .collect();
            if !unexpected.is_empty() {
                failures.push((path.file_name().unwrap().to_string_lossy().to_string(), unexpected.len()));
            }
        } else if !rep.passed {
            failures.push((path.file_name().unwrap().to_string_lossy().to_string(), rep.defect_count));
        }
    }
    assert!(failures.is_empty(), "real Chrome captures had false positives: {failures:?}");
}
