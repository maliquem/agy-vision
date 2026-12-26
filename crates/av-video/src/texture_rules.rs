use crate::audit::{FindingCategory, FindingSeverity, VisualFinding};
use crate::cache::FrameAnalysisCache;
use crate::diag::BBox;
use rayon::prelude::*;

/// Evaluates all 5 SOTA texture defect rules (`TEX_*`) reusing the shared `FrameAnalysisCache`.
pub fn evaluate_texture_rules(cache: &FrameAnalysisCache) -> Vec<VisualFinding> {
    vec![
        rule_missing_or_checkerboard(cache),
        rule_alpha_fringe_halo(cache),
        rule_stride_pitch_shear(cache),
        rule_seam_tiling_discontinuity(cache),
        rule_banding_or_blur_mismatch(cache),
    ]
}

/// Helper: computes normalized Pearson autocorrelation at integer lag `(dx, dy)` inside a tile
/// on mean-centered luminance. Returns `None` if variance is too small.
fn tile_autocorr(cache: &FrameAnalysisCache, x0: u32, y0: u32, x1: u32, y1: u32, mean: f32, dx: u32, dy: u32) -> Option<f32> {
    let w = cache.width as usize;
    let mut num = 0.0f64;
    let mut denom = 0.0f64;
    let mut count = 0u32;

    if x1 <= x0 + dx || y1 <= y0 + dy {
        return None;
    }

    for y in y0..(y1 - dy) {
        let row_a = (y as usize) * w;
        let row_b = ((y + dy) as usize) * w;
        for x in x0..(x1 - dx) {
            let a = (cache.luma[row_a + x as usize] - mean) as f64;
            let b = (cache.luma[row_b + (x + dx) as usize] - mean) as f64;
            num += a * b;
            denom += a * a;
            count += 1;
        }
    }
    if count < 16 || denom < 1e-4 {
        return None;
    }
    Some((num / denom) as f32)
}

/// Detects classic missing-texture patterns:
/// 1) Dense high-saturation magenta (`#FF00FF`) regions.
/// 2) Periodic high-contrast checkerboard blocks (`2x2`, `4x4`, `8x8`, `16x16`, `32x32`).
pub fn rule_missing_or_checkerboard(cache: &FrameAnalysisCache) -> VisualFinding {
    let (w, h) = (cache.width, cache.height);
    if w < 16 || h < 16 {
        return VisualFinding {
            rule_id: "TEX_MISSING_OR_CHECKERBOARD".into(),
            category: FindingCategory::Texture,
            passed: true,
            severity: FindingSeverity::Info,
            message: "Image too small for missing-texture analysis".into(),
            metric_value: 0.0,
            threshold: 0.15,
            offending_pixels: 0,
            worst_bbox_px: None,
            fix_hint: String::new(),
        };
    }

    let mut worst_score = 0.0f32;
    let mut worst_bbox: Option<BBox> = None;
    let mut total_offending = 0u64;
    let mut kind = "";

    // Part A: Dense magenta `#FF00FF` cluster check across 64x64 tiles
    for tile in &cache.tiles {
        if tile.pixel_count < 256 {
            continue;
        }
        let mag_ratio = tile.magenta_ratio();
        if mag_ratio >= 0.18 {
            // Confirm it's genuinely a missing-texture patch (either solid magenta OR magenta + black)
            let dark_or_mag = (tile.magenta_pixels + tile.dark_bin_pixels) as f32 / tile.pixel_count as f32;
            if mag_ratio >= 0.35 || (mag_ratio >= 0.18 && dark_or_mag >= 0.55) {
                total_offending += tile.magenta_pixels as u64;
                if mag_ratio > worst_score {
                    worst_score = mag_ratio;
                    worst_bbox = Some(BBox {
                        x: tile.x0,
                        y: tile.y0,
                        width: tile.width(),
                        height: tile.height(),
                    });
                    kind = "magenta missing-texture patch";
                }
            }
        }
    }

    // Part B: Periodic high-contrast checkerboard (cell sizes 2, 4, 8, 16, 32)
    // A true checkerboard of cell size `p` has:
    //   autocorr(p, p)   ≈ +1.0 (same parity)
    //   autocorr(p, 0)   ≈ -1.0 (opposite parity)
    //   autocorr(0, p)   ≈ -1.0 (opposite parity)
    //   score = (r_pp - 0.5 * (r_px + r_py)) / 2.0  ≈ +1.0
    const PERIODS: [u32; 5] = [2, 4, 8, 16, 32];
    for tile in &cache.tiles {
        let tw = tile.width();
        let th = tile.height();
        if tw < 24 || th < 24 || tile.std_luma < 0.22 || tile.luma_span() < 0.45 {
            continue;
        }
        // Check bimodal distribution (most pixels live near two poles) or magenta+black
        let extreme_ratio = (tile.dark_bin_pixels + tile.bright_bin_pixels + tile.magenta_pixels) as f32
            / tile.pixel_count.max(1) as f32;
        if extreme_ratio < 0.65 && tile.unique_luma_bins > 24 {
            continue;
        }

        let mut best_cb = 0.0f32;
        let mut best_p = 0u32;
        for &p in &PERIODS {
            if p * 3 > tw || p * 3 > th {
                continue;
            }
            let Some(r_pp) = tile_autocorr(cache, tile.x0, tile.y0, tile.x1, tile.y1, tile.mean_luma, p, p) else {
                continue;
            };
            let Some(r_px) = tile_autocorr(cache, tile.x0, tile.y0, tile.x1, tile.y1, tile.mean_luma, p, 0) else {
                continue;
            };
            let Some(r_py) = tile_autocorr(cache, tile.x0, tile.y0, tile.x1, tile.y1, tile.mean_luma, 0, p) else {
                continue;
            };
            // Verify strict checkerboard sign signature: diagonal positive, axial negative
            if r_pp > 0.60 && r_px < -0.50 && r_py < -0.50 {
                let score = ((r_pp - 0.5 * (r_px + r_py)) * 0.5).clamp(0.0, 1.0);
                if score > best_cb {
                    best_cb = score;
                    best_p = p;
                }
            }
        }

        if best_cb >= 0.72 {
            total_offending += tile.pixel_count as u64;
            if best_cb > worst_score {
                worst_score = best_cb;
                worst_bbox = Some(BBox {
                    x: tile.x0,
                    y: tile.y0,
                    width: tw,
                    height: th,
                });
                kind = match best_p {
                    2 => "2x2 checkerboard pattern",
                    4 => "4x4 checkerboard pattern",
                    8 => "8x8 checkerboard pattern",
                    16 => "16x16 checkerboard pattern",
                    _ => "32x32 checkerboard pattern",
                };
            }
        }
    }

    let passed = worst_bbox.is_none();
    VisualFinding {
        rule_id: "TEX_MISSING_OR_CHECKERBOARD".into(),
        category: FindingCategory::Texture,
        passed,
        severity: if passed {
            FindingSeverity::Info
        } else {
            FindingSeverity::Error
        },
        message: if passed {
            "No missing-texture magenta patches or periodic checkerboard blocks detected".into()
        } else {
            format!("Detected {kind} (score={worst_score:.3}, offending_px={total_offending})")
        },
        metric_value: worst_score as f64,
        threshold: 0.72,
        offending_pixels: total_offending,
        worst_bbox_px: worst_bbox,
        fix_hint: if passed {
            String::new()
        } else {
            "Verify texture binding, descriptor set slot, fallback asset path, and UV sampling before draw".into()
        },
    }
}

/// Detects premultiplied/unpremultiplied alpha fringing & bright/dark halos around cutout edges.
pub fn rule_alpha_fringe_halo(cache: &FrameAnalysisCache) -> VisualFinding {
    if !cache.has_transparency || cache.width < 8 || cache.height < 8 {
        return VisualFinding {
            rule_id: "TEX_ALPHA_FRINGE_HALO".into(),
            category: FindingCategory::Texture,
            passed: true,
            severity: FindingSeverity::Info,
            message: "Skipped alpha fringe check (opaque image)".into(),
            metric_value: 0.0,
            threshold: 0.25,
            offending_pixels: 0,
            worst_bbox_px: None,
            fix_hint: String::new(),
        };
    }

    let w = cache.width as usize;
    let h = cache.height as usize;

    let mut edge_total = 0u64;
    let mut halo_count = 0u64;
    let mut halo_bright = 0u64;
    let mut halo_dark = 0u64;
    let mut min_x = u32::MAX;
    let mut min_y = u32::MAX;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut max_delta = 0.0f32;

    for y in 2..h - 2 {
        for x in 2..w - 2 {
            let idx = y * w + x;
            let a = cache.alpha[idx];
            if a <= 8 || a >= 245 {
                continue;
            }
            // Must border a near-transparent pixel (outer cutout edge)
            let touches_transparent = cache.alpha[idx - 1] <= 12
                || cache.alpha[idx + 1] <= 12
                || cache.alpha[idx - w] <= 12
                || cache.alpha[idx + w] <= 12;
            if !touches_transparent {
                continue;
            }

            // Sample nearby fully opaque interior pixels (radius 2..=3)
            let mut int_sum = 0.0f32;
            let mut int_cnt = 0u32;
            for oy in -3isize..=3 {
                let ny = y as isize + oy;
                if ny < 0 || ny >= h as isize {
                    continue;
                }
                for ox in -3isize..=3 {
                    let nx = x as isize + ox;
                    if nx < 0 || nx >= w as isize {
                        continue;
                    }
                    let nidx = (ny as usize) * w + (nx as usize);
                    if cache.alpha[nidx] >= 248 {
                        int_sum += cache.luma[nidx];
                        int_cnt += 1;
                    }
                }
            }
            if int_cnt < 2 {
                continue;
            }
            edge_total += 1;
            let int_luma = int_sum / int_cnt as f32;
            let cur_luma = cache.luma[idx];
            let delta = cur_luma - int_luma;

            // Detect bright halo (white/unpremultiplied fringe) or severe dark premultiply ring
            // while ignoring gentle dark shadows on already-dark interiors.
            let is_bright_halo = delta > 0.24 && cur_luma > 0.72 && int_luma < 0.70;
            let is_dark_halo = delta < -0.28 && cur_luma < 0.14 && int_luma > 0.35;

            if is_bright_halo || is_dark_halo {
                halo_count += 1;
                if is_bright_halo {
                    halo_bright += 1;
                } else {
                    halo_dark += 1;
                }
                let ad = delta.abs();
                if ad > max_delta {
                    max_delta = ad;
                }
                let xu = x as u32;
                let yu = y as u32;
                min_x = min_x.min(xu);
                min_y = min_y.min(yu);
                max_x = max_x.max(xu);
                max_y = max_y.max(yu);
            }
        }
    }

    let ratio = if edge_total >= 12 {
        halo_count as f32 / edge_total as f32
    } else {
        0.0
    };
    let passed = !(edge_total >= 12 && halo_count >= 8 && ratio >= 0.25);
    let worst_bbox = if !passed && min_x <= max_x {
        Some(BBox::from_min_max(min_x, min_y, max_x, max_y))
    } else {
        None
    };

    let halo_kind = if halo_bright >= halo_dark {
        "bright/white unpremultiplied"
    } else {
        "dark/black premultiplied"
    };

    VisualFinding {
        rule_id: "TEX_ALPHA_FRINGE_HALO".into(),
        category: FindingCategory::Texture,
        passed,
        severity: if passed {
            FindingSeverity::Info
        } else {
            FindingSeverity::Warning
        },
        message: if passed {
            format!("Cutout alpha edges clean (fringe_ratio={ratio:.3}, edge_px={edge_total})")
        } else {
            format!(
                "Detected {halo_kind} alpha halo along cutout edges ({halo_count}/{edge_total} px = {:.1}%, max_delta={max_delta:.2})",
                ratio * 100.0
            )
        },
        metric_value: ratio as f64,
        threshold: 0.25,
        offending_pixels: halo_count,
        worst_bbox_px: worst_bbox,
        fix_hint: if passed {
            String::new()
        } else {
            "Dilate RGB bleed into transparent border pixels and match premultiplied vs straight alpha blending mode".into()
        },
    }
}

/// Detects corrupted row-pitch / stride / swizzle diagonal shear by measuring systematic non-zero
/// horizontal lag cross-correlation peaks of horizontal derivatives across consecutive scanlines.
pub fn rule_stride_pitch_shear(cache: &FrameAnalysisCache) -> VisualFinding {
    let w = cache.width as usize;
    let h = cache.height as usize;
    if w < 48 || h < 24 {
        return VisualFinding {
            rule_id: "TEX_STRIDE_PITCH_SHEAR".into(),
            category: FindingCategory::Texture,
            passed: true,
            severity: FindingSeverity::Info,
            message: "Image too small for stride/pitch shear detection".into(),
            metric_value: 0.0,
            threshold: 0.28,
            offending_pixels: 0,
            worst_bbox_px: None,
            fix_hint: String::new(),
        };
    }

    const MAX_LAG: isize = 12;
    let lag_count = (MAX_LAG * 2 + 1) as usize;
    let row_step = (h / 96).max(1);

    // Parallel accumulation of normalized cross-correlation sums over row high-pass derivatives (dI/dx).
    // Using dI/dx makes smooth diagonal gradients vanish (zero false positives) while sharp sheared
    // edges produce a razor-sharp correlation peak at the exact byte/pixel pitch offset `k`.
    let sampled_rows: Vec<usize> = (1..h - 1).step_by(row_step).collect();
    let per_row: Vec<(bool, [f64; lag_count_const()])> = sampled_rows
        .par_iter()
        .map(|&y| {
            let r0 = &cache.luma[y * w..(y + 1) * w];
            let r1 = &cache.luma[(y + 1) * w..(y + 2) * w];

            let mut energy0 = 0.0f64;
            let mut energy1 = 0.0f64;
            for x in 1..w - 1 {
                let d0 = (r0[x + 1] - r0[x - 1]) as f64;
                let d1 = (r1[x + 1] - r1[x - 1]) as f64;
                energy0 += d0 * d0;
                energy1 += d1 * d1;
            }
            let denom = (energy0 * energy1).sqrt();
            if denom < 0.02 {
                return (false, [0.0f64; lag_count_const()]);
            }

            let mut scores = [0.0f64; lag_count_const()];
            let x_lo = (MAX_LAG + 1) as usize;
            let x_hi = w - (MAX_LAG + 1) as usize;
            for lag in -MAX_LAG..=MAX_LAG {
                let mut acc = 0.0f64;
                for x in x_lo..x_hi {
                    let x2 = (x as isize + lag) as usize;
                    let d0 = (r0[x + 1] - r0[x - 1]) as f64;
                    let d1 = (r1[x2 + 1] - r1[x2 - 1]) as f64;
                    acc += d0 * d1;
                }
                scores[(lag + MAX_LAG) as usize] = acc / denom;
            }
            (true, scores)
        })
        .collect();

    let mut active_rows = 0usize;
    let mut sum_scores = [0.0f64; lag_count_const()];
    let mut lag_wins = [0usize; lag_count_const()];

    for (active, scores) in &per_row {
        if !*active {
            continue;
        }
        active_rows += 1;
        let mut best_idx = MAX_LAG as usize;
        let mut best_val = scores[best_idx];
        for i in 0..lag_count {
            sum_scores[i] += scores[i];
            if scores[i] > best_val {
                best_val = scores[i];
                best_idx = i;
            }
        }
        if best_val > 0.25 {
            lag_wins[best_idx] += 1;
        }
    }

    if active_rows < 8 {
        return VisualFinding {
            rule_id: "TEX_STRIDE_PITCH_SHEAR".into(),
            category: FindingCategory::Texture,
            passed: true,
            severity: FindingSeverity::Info,
            message: "Skipped stride shear check (insufficient high-frequency row variance)".into(),
            metric_value: 0.0,
            threshold: 0.28,
            offending_pixels: 0,
            worst_bbox_px: None,
            fix_hint: String::new(),
        };
    }

    let zero_corr = sum_scores[MAX_LAG as usize] / active_rows as f64;
    let mut best_lag_idx = 0usize;
    let mut best_lag_corr = f64::NEG_INFINITY;
    for i in 0..lag_count {
        if i == MAX_LAG as usize {
            continue;
        }
        let mean_c = sum_scores[i] / active_rows as f64;
        if mean_c > best_lag_corr {
            best_lag_corr = mean_c;
            best_lag_idx = i;
        }
    }

    let best_lag = best_lag_idx as isize - MAX_LAG;
    let dominance = best_lag_corr - zero_corr;
    let win_fraction = lag_wins[best_lag_idx] as f64 / active_rows as f64;

    let sheared = best_lag_corr >= 0.40 && dominance >= 0.28 && win_fraction >= 0.55;
    let passed = !sheared;

    VisualFinding {
        rule_id: "TEX_STRIDE_PITCH_SHEAR".into(),
        category: FindingCategory::Texture,
        passed,
        severity: if passed {
            FindingSeverity::Info
        } else {
            FindingSeverity::Error
        },
        message: if passed {
            format!("Row pitch/stride alignment verified (lag0={zero_corr:.3}, max_nonzero={best_lag_corr:.3})")
        } else {
            format!(
                "Systematic diagonal shear at lag={best_lag}px/row (corr={best_lag_corr:.3} vs lag0={zero_corr:.3}, consistency={:.0}%)",
                win_fraction * 100.0
            )
        },
        metric_value: dominance.max(0.0),
        threshold: 0.28,
        offending_pixels: if passed { 0 } else { (w * h) as u64 },
        worst_bbox_px: if passed {
            None
        } else {
            Some(BBox {
                x: 0,
                y: 0,
                width: cache.width,
                height: cache.height,
            })
        },
        fix_hint: if passed {
            String::new()
        } else {
            format!("Check texture/buffer row pitch alignment (detected drift ≈ {best_lag} px per scanline)")
        },
    }
}

const fn lag_count_const() -> usize {
    12 * 2 + 1
}

/// Detects abrupt 1px UV-bleed / atlas-edge / tile-boundary seams along regular grid lines.
pub fn rule_seam_tiling_discontinuity(cache: &FrameAnalysisCache) -> VisualFinding {
    let w = cache.width as usize;
    let h = cache.height as usize;
    if w < 64 || h < 64 {
        return VisualFinding {
            rule_id: "TEX_SEAM_TILING_DISCONTINUITY".into(),
            category: FindingCategory::Texture,
            passed: true,
            severity: FindingSeverity::Info,
            message: "Image too small for seam/tiling discontinuity detection".into(),
            metric_value: 0.0,
            threshold: 4.5,
            offending_pixels: 0,
            worst_bbox_px: None,
            fix_hint: String::new(),
        };
    }

    let mut worst_ratio = 0.0f32;
    let mut worst_step = 0.0f32;
    let mut worst_bbox: Option<BBox> = None;
    let mut seam_desc = String::new();

    // Check vertical seams at multiples of 64 (or half-width when divisible by 2)
    let mut check_x: Vec<usize> = (64..w.saturating_sub(4)).step_by(64).collect();
    if w >= 64 && (w / 2) % 64 != 0 {
        check_x.push(w / 2);
    }

    for &x in &check_x {
        if x < 4 || x + 3 >= w {
            continue;
        }
        let mut seam_diff = 0.0f64;
        let mut inner_diff = 0.0f64;
        let mut cross_diff = 0.0f64;
        let mut span_rows = 0u32;
        let mut sharp_rows = 0u32;

        for y in 4..h - 4 {
            let row = y * w;
            let s = (cache.luma[row + x] - cache.luma[row + x - 1]).abs() as f64;
            let i_l = (cache.luma[row + x - 1] - cache.luma[row + x - 2]).abs() as f64;
            let i_r = (cache.luma[row + x + 1] - cache.luma[row + x]).abs() as f64;
            // Across-seam step confirms two distinct regions rather than a uniform 1px UI divider line
            let c = (cache.luma[row + x + 1] - cache.luma[row + x - 2]).abs() as f64;

            seam_diff += s;
            inner_diff += 0.5 * (i_l + i_r);
            cross_diff += c;
            span_rows += 1;
            if s > 0.14 && c > 0.10 {
                sharp_rows += 1;
            }
        }
        if span_rows == 0 {
            continue;
        }
        let mean_s = (seam_diff / span_rows as f64) as f32;
        let mean_i = ((inner_diff / span_rows as f64) as f32).max(0.006);
        let mean_c = (cross_diff / span_rows as f64) as f32;
        let ratio = mean_s / mean_i;
        let coverage = sharp_rows as f32 / span_rows as f32;

        if mean_s >= 0.14 && mean_c >= 0.10 && ratio >= 4.5 && coverage >= 0.65 && ratio > worst_ratio {
            worst_ratio = ratio;
            worst_step = mean_s;
            worst_bbox = Some(BBox {
                x: (x as u32).saturating_sub(2),
                y: 0,
                width: 5.min(cache.width),
                height: cache.height,
            });
            seam_desc = format!("vertical seam at x={x}");
        }
    }

    // Check horizontal seams at multiples of 64 (or half-height)
    let mut check_y: Vec<usize> = (64..h.saturating_sub(4)).step_by(64).collect();
    if h >= 64 && (h / 2) % 64 != 0 {
        check_y.push(h / 2);
    }

    for &y in &check_y {
        if y < 4 || y + 3 >= h {
            continue;
        }
        let mut seam_diff = 0.0f64;
        let mut inner_diff = 0.0f64;
        let mut cross_diff = 0.0f64;
        let mut span_cols = 0u32;
        let mut sharp_cols = 0u32;

        for x in 4..w - 4 {
            let s = (cache.luma[y * w + x] - cache.luma[(y - 1) * w + x]).abs() as f64;
            let i_u = (cache.luma[(y - 1) * w + x] - cache.luma[(y - 2) * w + x]).abs() as f64;
            let i_d = (cache.luma[(y + 1) * w + x] - cache.luma[y * w + x]).abs() as f64;
            let c = (cache.luma[(y + 1) * w + x] - cache.luma[(y - 2) * w + x]).abs() as f64;

            seam_diff += s;
            inner_diff += 0.5 * (i_u + i_d);
            cross_diff += c;
            span_cols += 1;
            if s > 0.14 && c > 0.10 {
                sharp_cols += 1;
            }
        }
        if span_cols == 0 {
            continue;
        }
        let mean_s = (seam_diff / span_cols as f64) as f32;
        let mean_i = ((inner_diff / span_cols as f64) as f32).max(0.006);
        let mean_c = (cross_diff / span_cols as f64) as f32;
        let ratio = mean_s / mean_i;
        let coverage = sharp_cols as f32 / span_cols as f32;

        if mean_s >= 0.14 && mean_c >= 0.10 && ratio >= 4.5 && coverage >= 0.65 && ratio > worst_ratio {
            worst_ratio = ratio;
            worst_step = mean_s;
            worst_bbox = Some(BBox {
                x: 0,
                y: (y as u32).saturating_sub(2),
                width: cache.width,
                height: 5.min(cache.height),
            });
            seam_desc = format!("horizontal seam at y={y}");
        }
    }

    let passed = worst_bbox.is_none();
    let offending = if let Some(b) = worst_bbox {
        (b.width as u64) * (b.height as u64)
    } else {
        0
    };

    VisualFinding {
        rule_id: "TEX_SEAM_TILING_DISCONTINUITY".into(),
        category: FindingCategory::Texture,
        passed,
        severity: if passed {
            FindingSeverity::Info
        } else {
            FindingSeverity::Warning
        },
        message: if passed {
            "No abrupt 1px UV/atlas seams along regular tile boundaries".into()
        } else {
            format!("Detected {seam_desc} (step={worst_step:.3}, ratio={worst_ratio:.1}x neighbor)")
        },
        metric_value: worst_ratio as f64,
        threshold: 4.5,
        offending_pixels: offending,
        worst_bbox_px: worst_bbox,
        fix_hint: if passed {
            String::new()
        } else {
            "Add half-texel UV inset or atlas edge padding (extrude border texels >= 2px) and verify ClampToEdge addressing".into()
        },
    }
}

/// Detects severe gradient posterization/banding (staircase plateaus) and localized extreme
/// blur/low-res mismatch compared to sharp neighboring tiles.
pub fn rule_banding_or_blur_mismatch(cache: &FrameAnalysisCache) -> VisualFinding {
    let w = cache.width as usize;
    let h = cache.height as usize;
    if w < 64 || h < 64 {
        return VisualFinding {
            rule_id: "TEX_BANDING_OR_BLUR_MISMATCH".into(),
            category: FindingCategory::Texture,
            passed: true,
            severity: FindingSeverity::Info,
            message: "Image too small for banding/blur mismatch detection".into(),
            metric_value: 0.0,
            threshold: 0.60,
            offending_pixels: 0,
            worst_bbox_px: None,
            fix_hint: String::new(),
        };
    }

    // Part A: Staircase banding / posterization on horizontal spans across smooth-range regions.
    // Scanning full row segments (rather than isolated 64x64 tiles) catches wide 24-48px bands
    // AND requires >= 3 same-direction jumps separated by flat plateaus (>= 4px each), so flat
    // UI cards + 1px borders (which flip sign up/down) produce zero false positives.
    let mut worst_band_score = 0.0f32;
    let mut worst_band_bbox: Option<BBox> = None;

    let row_step = (h / 32).max(1);
    let mut banded_rows = 0u32;
    let mut scanned_rows = 0u32;
    let mut first_band_y = u32::MAX;
    let mut last_band_y = 0u32;

    for y in (0..h).step_by(row_step) {
        let row = y * w;
        scanned_rows += 1;
        let mut flat_steps = 0u32;
        let mut small_steps = 0u32;
        let mut jump_steps = 0u32;
        let mut total_steps = 0u32;
        let mut cur_run = 1u32;
        let mut prev_dir = 0i8;
        let mut mono_jumps = 0u32;
        let mut max_mono_jumps = 0u32;
        let mut prev_luma_i = (cache.luma[row] * 255.0).round() as i32;

        for x in 0..w.saturating_sub(1) {
            let next_luma_i = (cache.luma[row + x + 1] * 255.0).round() as i32;
            let signed_d = next_luma_i - prev_luma_i;
            let d = signed_d.abs();
            total_steps += 1;
            if d == 0 {
                flat_steps += 1;
                cur_run += 1;
            } else {
                if d <= 2 {
                    small_steps += 1;
                } else if d >= 5 && d <= 48 {
                    jump_steps += 1;
                    let dir = if signed_d > 0 { 1i8 } else { -1i8 };
                    if cur_run >= 4 && (prev_dir == 0 || dir == prev_dir) {
                        mono_jumps += 1;
                        prev_dir = dir;
                    } else if cur_run >= 4 {
                        prev_dir = dir;
                        mono_jumps = 1;
                    } else {
                        mono_jumps = 0;
                    }
                    max_mono_jumps = max_mono_jumps.max(mono_jumps);
                } else {
                    // Large edge jump resets monotonic gradient ramp run
                    mono_jumps = 0;
                    prev_dir = 0;
                }
                cur_run = 1;
            }
            prev_luma_i = next_luma_i;
        }

        if total_steps >= 128 && jump_steps >= 3 && max_mono_jumps >= 3 {
            let flat_ratio = flat_steps as f32 / total_steps as f32;
            let jump_vs_small = jump_steps as f32 / (jump_steps + small_steps).max(1) as f32;
            if flat_ratio >= 0.80 && jump_vs_small >= 0.78 {
                let score = flat_ratio * jump_vs_small;
                banded_rows += 1;
                first_band_y = first_band_y.min(y as u32);
                last_band_y = last_band_y.max(y as u32);
                if score > worst_band_score {
                    worst_band_score = score;
                }
            }
        }
    }

    if scanned_rows >= 4 && banded_rows * 3 >= scanned_rows && worst_band_score > 0.0 {
        worst_band_bbox = Some(BBox::from_min_max(
            0,
            first_band_y,
            cache.width.saturating_sub(1),
            last_band_y,
        ));
    }

    // Part B: Localized extreme blur mismatch compared to sharp neighboring tiles
    let mut worst_blur_ratio = 0.0f32;
    let mut worst_blur_bbox: Option<BBox> = None;

    if cache.tiles_x >= 3 || cache.tiles_y >= 3 {
        for ty in 0..cache.tiles_y {
            for tx in 0..cache.tiles_x {
                let Some(tile) = cache.tile_at(tx, ty) else {
                    continue;
                };
                // Must have underlying structure (not flat sky/background)
                if tile.pixel_count < 1024 || tile.std_luma < 0.06 || tile.mean_grad <= 0.001 {
                    continue;
                }
                let mut sharp_neighbors = 0u32;
                let mut sum_neighbor_grad = 0.0f32;
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = tx as isize + dx;
                        let ny = ty as isize + dy;
                        if nx >= 0 && ny >= 0 {
                            if let Some(nb) = cache.tile_at(nx as u32, ny as u32) {
                                if nb.mean_grad >= 0.065 && nb.std_luma >= 0.08 {
                                    sharp_neighbors += 1;
                                    sum_neighbor_grad += nb.mean_grad;
                                }
                            }
                        }
                    }
                }
                if sharp_neighbors >= 3 {
                    let avg_nb = sum_neighbor_grad / sharp_neighbors as f32;
                    let sharpness_ratio = tile.mean_grad / avg_nb.max(1e-5);
                    if sharpness_ratio < 0.14 {
                        let severity_score = (1.0 - sharpness_ratio).clamp(0.0, 1.0);
                        if severity_score > worst_blur_ratio {
                            worst_blur_ratio = severity_score;
                            worst_blur_bbox = Some(BBox {
                                x: tile.x0,
                                y: tile.y0,
                                width: tile.width(),
                                height: tile.height(),
                            });
                        }
                    }
                }
            }
        }
    }

    let (passed, metric, bbox, msg, hint) = if let Some(b) = worst_band_bbox {
        (
            false,
            worst_band_score as f64,
            Some(b),
            format!(
                "Gradient posterization/banding detected (staircase_score={worst_band_score:.3})"
            ),
            "Enable triangular dithering or switch gradient render target from 8-bit UNORM to R11G11B10F/RGBA16F",
        )
    } else if let Some(b) = worst_blur_bbox {
        (
            false,
            worst_blur_ratio as f64,
            Some(b),
            format!(
                "Localized low-res/blur mismatch vs sharp neighbors (blur_score={worst_blur_ratio:.3})"
            ),
            "Check mipmap LOD bias, anisotropic filtering, or accidental low-res fallback asset in this region",
        )
    } else {
        (
            true,
            0.0,
            None,
            "No severe gradient banding or localized blur mismatch detected".into(),
            "",
        )
    };

    VisualFinding {
        rule_id: "TEX_BANDING_OR_BLUR_MISMATCH".into(),
        category: FindingCategory::Texture,
        passed,
        severity: if passed {
            FindingSeverity::Info
        } else {
            FindingSeverity::Warning
        },
        message: msg,
        metric_value: metric,
        threshold: 0.60,
        offending_pixels: bbox.map(|b| (b.width as u64) * (b.height as u64)).unwrap_or(0),
        worst_bbox_px: bbox,
        fix_hint: hint.into(),
    }
}
