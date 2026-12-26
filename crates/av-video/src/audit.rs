use crate::cache::FrameAnalysisCache;
use crate::diag::BBox;
use crate::texture_rules::evaluate_texture_rules;
use crate::ui_rules::evaluate_ui_rules;
use crate::Result;
use av_format::MmapRqaBuffer;
use image::{ImageFormat, Rgba, RgbaImage};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisualAuditProfile {
    Full,
    Ui,
    Game,
    Texture,
    #[default]
    Auto,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FindingCategory {
    Video,
    Texture,
    Ui,
    Typography,
    Layout,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FindingSeverity {
    Info,
    Warning,
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisualAuditConfig {
    pub profile: VisualAuditProfile,
    pub max_findings: usize,
    pub diag_sheet_path: Option<PathBuf>,
    pub include_passed: bool,
    pub render_contact_sheet: bool,
}

impl Default for VisualAuditConfig {
    fn default() -> Self {
        Self {
            profile: VisualAuditProfile::Auto,
            max_findings: 10,
            diag_sheet_path: None,
            include_passed: false,
            render_contact_sheet: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisualFinding {
    pub rule_id: String,
    pub category: FindingCategory,
    pub passed: bool,
    pub severity: FindingSeverity,
    pub message: String,
    pub metric_value: f64,
    pub threshold: f64,
    pub offending_pixels: u64,
    pub worst_bbox_px: Option<BBox>,
    pub fix_hint: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisualAuditReport {
    pub passed: bool,
    pub profile_used: VisualAuditProfile,
    pub width: u32,
    pub height: u32,
    pub elapsed_ms: f64,
    pub cache_build_ms: f64,
    pub rules_run: usize,
    pub defect_count: usize,
    pub findings: Vec<VisualFinding>,
    pub diag_sheet_png: Option<PathBuf>,
    pub recommended_model: Option<String>,
}

/// Fast blank/solid frame rule reusing `FrameAnalysisCache` (zero extra frame scans).
fn rule_solid_or_blank_cached(cache: &FrameAnalysisCache) -> VisualFinding {
    let (w, h) = (cache.width, cache.height);
    if w < 16 || h < 16 {
        return VisualFinding {
            rule_id: "VIS_SOLID_OR_BLANK_FRAME".into(),
            category: FindingCategory::Video,
            passed: true,
            severity: FindingSeverity::Info,
            message: "Skipped blank-frame check (image < 16x16)".into(),
            metric_value: 0.0,
            threshold: 0.998,
            offending_pixels: 0,
            worst_bbox_px: None,
            fix_hint: String::new(),
        };
    }
    let total = (w as u64 * h as u64).max(1);
    let luma_span = (cache.global_max_luma - cache.global_min_luma).max(0.0);
    let mode_bin = cache
        .global_hist
        .iter()
        .enumerate()
        .max_by_key(|&(_, count)| count)
        .map_or(0, |(idx, _)| idx);

    let narrow_count: u64 = if luma_span <= 0.012 {
        total
    } else {
        let lo = mode_bin.saturating_sub(1);
        let hi = (mode_bin + 1).min(255);
        cache.global_hist[lo..=hi].iter().sum()
    };
    let narrow_ratio = narrow_count as f64 / total as f64;
    let passed = !(narrow_ratio >= 0.998 && cache.active_tiles == 0);

    VisualFinding {
        rule_id: "VIS_SOLID_OR_BLANK_FRAME".into(),
        category: FindingCategory::Video,
        passed,
        severity: if passed {
            FindingSeverity::Info
        } else {
            FindingSeverity::Error
        },
        message: if passed {
            format!(
                "Active visual contrast verified (span={luma_span:.3}, active_tiles={})",
                cache.active_tiles
            )
        } else {
            format!(
                "Solid/blank frozen frame detected ({:.2}% within luma span {luma_span:.4})",
                narrow_ratio * 100.0
            )
        },
        metric_value: narrow_ratio,
        threshold: 0.998,
        offending_pixels: if passed { 0 } else { total },
        worst_bbox_px: if passed {
            None
        } else {
            Some(BBox {
                x: 0,
                y: 0,
                width: w,
                height: h,
            })
        },
        fix_hint: if passed {
            String::new()
        } else {
            "Check swapchain present, clear color override, camera near/far clip, or stalled render loop".into()
        },
    }
}

fn select_profile(cache: &FrameAnalysisCache, requested: VisualAuditProfile) -> VisualAuditProfile {
    if requested != VisualAuditProfile::Auto {
        return requested;
    }
    // Lightweight heuristic: transparent cutouts lean Texture; sharp uniform-bg screenshots lean Full.
    if cache.has_transparency && cache.semi_alpha_total > 16 {
        VisualAuditProfile::Texture
    } else {
        VisualAuditProfile::Full
    }
}

fn recommend_model(failed: &[VisualFinding]) -> Option<String> {
    if failed.is_empty() {
        return None;
    }
    let has_gpu_or_tex = failed.iter().any(|f| {
        matches!(
            f.category,
            FindingCategory::Texture | FindingCategory::Video
        )
    });
    if has_gpu_or_tex {
        Some("Gemini Neon (High)".into())
    } else {
        Some("Gemini Hydrogen (High)".into())
    }
}

/// Core single-pass visual audit executed over a precomputed `FrameAnalysisCache`.
pub fn audit_cached_frame(
    cache: &FrameAnalysisCache,
    config: &VisualAuditConfig,
    cache_build_ms: f64,
    start: Instant,
) -> Result<VisualAuditReport> {
    let profile_used = select_profile(cache, config.profile);
    let mut all_findings = Vec::with_capacity(12);

    all_findings.push(rule_solid_or_blank_cached(cache));

    match profile_used {
        VisualAuditProfile::Full => {
            all_findings.extend(evaluate_texture_rules(cache));
            all_findings.extend(evaluate_ui_rules(cache));
        }
        VisualAuditProfile::Ui => {
            all_findings.extend(evaluate_ui_rules(cache));
        }
        VisualAuditProfile::Texture => {
            all_findings.extend(evaluate_texture_rules(cache));
        }
        VisualAuditProfile::Game => {
            all_findings.extend(evaluate_texture_rules(cache));
            // Game HUD still benefits from typography legibility & clipping checks
            let ui = evaluate_ui_rules(cache);
            for f in ui {
                if matches!(
                    f.rule_id.as_str(),
                    "UI_TEXT_CLIPPING_EDGE" | "UI_LOW_CONTRAST_LEGIBILITY"
                ) {
                    all_findings.push(f);
                }
            }
        }
        VisualAuditProfile::Auto => {
            all_findings.extend(evaluate_texture_rules(cache));
            all_findings.extend(evaluate_ui_rules(cache));
        }
    }

    let rules_run = all_findings.len();
    let mut failed: Vec<VisualFinding> = all_findings.iter().filter(|f| !f.passed).cloned().collect();
    failed.sort_by(|a, b| {
        b.severity
            .cmp(&a.severity)
            .then(b.offending_pixels.cmp(&a.offending_pixels))
    });

    let defect_count = failed.len();
    let passed = defect_count == 0;
    let recommended_model = recommend_model(&failed);

    // Strictly lazy contact-sheet rendering: allocate & write PNG ONLY when defects exist.
    let diag_sheet_png = if !passed && config.render_contact_sheet {
        if let Some(ref out_path) = config.diag_sheet_path {
            Some(render_contact_sheet_from_cache(cache, &failed, out_path)?)
        } else {
            None
        }
    } else {
        None
    };

    let mut findings = failed;
    if config.include_passed {
        findings.extend(all_findings.into_iter().filter(|f| f.passed));
    }
    if config.max_findings > 0 && findings.len() > config.max_findings {
        findings.truncate(config.max_findings);
    }

    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    Ok(VisualAuditReport {
        passed,
        profile_used,
        width: cache.width,
        height: cache.height,
        elapsed_ms,
        cache_build_ms,
        rules_run,
        defect_count,
        findings,
        diag_sheet_png,
        recommended_model,
    })
}

/// Runs the unified single-pass visual audit on an `MmapRqaBuffer` (`.rqabuf` or `.png`).
pub fn audit_visual_image(
    buf: &MmapRqaBuffer,
    config: &VisualAuditConfig,
) -> Result<VisualAuditReport> {
    let start = Instant::now();
    let cache = FrameAnalysisCache::from_buffer(buf);
    let cache_build_ms = start.elapsed().as_secs_f64() * 1000.0;
    audit_cached_frame(&cache, config, cache_build_ms, start)
}

/// Runs the unified single-pass visual audit on an in-memory `RgbaImage`.
pub fn audit_visual_rgba(
    img: &RgbaImage,
    config: &VisualAuditConfig,
) -> Result<VisualAuditReport> {
    let start = Instant::now();
    let cache = FrameAnalysisCache::from_rgba(img);
    let cache_build_ms = start.elapsed().as_secs_f64() * 1000.0;
    audit_cached_frame(&cache, config, cache_build_ms, start)
}

#[inline]
fn thermal_color(t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    let (r, g, b) = if t < 0.25 {
        let u = t / 0.25;
        (0.0, u, 1.0)
    } else if t < 0.50 {
        let u = (t - 0.25) / 0.25;
        (u, 1.0, 1.0 - u)
    } else if t < 0.75 {
        let u = (t - 0.50) / 0.25;
        (1.0, 1.0 - u, 0.0)
    } else {
        let u = (t - 0.75) / 0.25;
        (1.0, u, u)
    };
    [
        (r * 255.0).round() as u8,
        (g * 255.0).round() as u8,
        (b * 255.0).round() as u8,
    ]
}

fn draw_border(img: &mut RgbaImage, x0: u32, y0: u32, w: u32, h: u32, color: Rgba<u8>) {
    if w == 0 || h == 0 {
        return;
    }
    let x1 = x0 + w - 1;
    let y1 = y0 + h - 1;
    for x in x0..=x1 {
        img.put_pixel(x, y0, color);
        img.put_pixel(x, y1, color);
    }
    for y in y0..=y1 {
        img.put_pixel(x0, y, color);
        img.put_pixel(x1, y, color);
    }
}

fn render_contact_sheet_from_cache(
    cache: &FrameAnalysisCache,
    failed_findings: &[VisualFinding],
    out_path: &Path,
) -> Result<PathBuf> {
    let active: Vec<&VisualFinding> = failed_findings.iter().take(4).collect();
    let count = active.len().max(1);
    let cols = if count == 1 { 1u32 } else { 2u32 };
    let rows = if count <= 2 { 1u32 } else { 2u32 };

    // Each cell shows: Left = 4x nearest-neighbor zoom on defect bbox, Right = heatmap overview.
    let half_w = 240u32;
    let cell_w = half_w * 2;
    let cell_h = 200u32;
    let gap = 4u32;

    let sheet_w = cols * cell_w + (cols - 1) * gap;
    let sheet_h = rows * cell_h + (rows - 1) * gap;
    let mut sheet = RgbaImage::from_pixel(sheet_w, sheet_h, Rgba([20, 24, 30, 255]));

    for (idx, finding) in active.iter().enumerate() {
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        let ox = col * (cell_w + gap);
        let oy = row * (cell_h + gap);

        let bbox = finding.worst_bbox_px.unwrap_or(BBox {
            x: 0,
            y: 0,
            width: cache.width,
            height: cache.height,
        });
        let (cx, cy) = bbox.center();

        // Left half: 4x zoom centered on worst_bbox_px
        let zw = half_w as i64 / 2;
        let zh = cell_h as i64 / 2;
        for dy in 0..cell_h {
            let sy = (cy as i64 + (dy as i64 - zh).div_euclid(4))
                .clamp(0, cache.height.saturating_sub(1) as i64) as u32;
            for dx in 0..half_w {
                let sx = (cx as i64 + (dx as i64 - zw).div_euclid(4))
                    .clamp(0, cache.width.saturating_sub(1) as i64) as u32;
                let p = cache.sample_rgba(sx, sy);
                sheet.put_pixel(ox + dx, oy + dy, Rgba([p[0], p[1], p[2], 255]));
            }
        }

        // Right half: scaled frame overview with thermal overlay on offending bbox + reticle
        for dy in 0..cell_h {
            let sy = ((dy as u64 * cache.height as u64) / cell_h as u64)
                .min(cache.height.saturating_sub(1) as u64) as u32;
            for dx in 0..half_w {
                let sx = ((dx as u64 * cache.width as u64) / half_w as u64)
                    .min(cache.width.saturating_sub(1) as u64) as u32;
                let p = cache.sample_rgba(sx, sy);
                let in_bbox = sx >= bbox.x
                    && sx < bbox.x.saturating_add(bbox.width)
                    && sy >= bbox.y
                    && sy < bbox.y.saturating_add(bbox.height);
                let out_px = if in_bbox {
                    let g = cache.sample_grad(sx, sy).clamp(0.15, 1.0);
                    let heat = thermal_color(g);
                    Rgba([
                        ((p[0] as f32 * 0.35) + (heat[0] as f32 * 0.65)) as u8,
                        ((p[1] as f32 * 0.35) + (heat[1] as f32 * 0.65)) as u8,
                        ((p[2] as f32 * 0.35) + (heat[2] as f32 * 0.65)) as u8,
                        255,
                    ])
                } else {
                    Rgba([
                        (p[0] as f32 * 0.35) as u8,
                        (p[1] as f32 * 0.35) as u8,
                        (p[2] as f32 * 0.35) as u8,
                        255,
                    ])
                };
                sheet.put_pixel(ox + half_w + dx, oy + dy, out_px);
            }
        }

        // Reticle border around bbox in overview
        if cache.width > 0 && cache.height > 0 {
            let bx0 = ox + half_w + ((bbox.x as u64 * half_w as u64) / cache.width as u64) as u32;
            let by0 = oy + ((bbox.y as u64 * cell_h as u64) / cache.height as u64) as u32;
            let bw = ((bbox.width as u64 * half_w as u64) / cache.width as u64)
                .max(3)
                .min((ox + cell_w).saturating_sub(bx0) as u64) as u32;
            let bh = ((bbox.height as u64 * cell_h as u64) / cache.height as u64)
                .max(3)
                .min((oy + cell_h).saturating_sub(by0) as u64) as u32;
            draw_border(&mut sheet, bx0, by0, bw, bh, Rgba([0, 255, 128, 255]));
        }

        let border_col = match finding.severity {
            FindingSeverity::Error => Rgba([239, 68, 68, 255]),
            FindingSeverity::Warning => Rgba([245, 158, 11, 255]),
            FindingSeverity::Info => Rgba([59, 130, 246, 255]),
        };
        draw_border(&mut sheet, ox, oy, cell_w, cell_h, border_col);
    }

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    sheet.save_with_format(out_path, ImageFormat::Png)?;
    Ok(out_path.to_path_buf())
}

/// Renders ONE compact 2x2 diagnostic contact sheet PNG covering up to 4 worst defects
/// (4x nearest-neighbor zoom + thermal heatmap overview + reticle).
pub fn render_compact_contact_sheet(
    buf: &MmapRqaBuffer,
    failed_findings: &[VisualFinding],
    out_path: &Path,
) -> Result<PathBuf> {
    let cache = FrameAnalysisCache::from_buffer(buf);
    render_contact_sheet_from_cache(&cache, failed_findings, out_path)
}
