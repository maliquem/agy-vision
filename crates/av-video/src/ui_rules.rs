use crate::audit::{FindingCategory, FindingSeverity, VisualFinding};
use crate::cache::{FrameAnalysisCache, wcag_contrast_ratio};
use crate::diag::BBox;
use std::collections::VecDeque;

#[derive(Debug, Clone, Copy)]
struct GlyphComponent {
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    area: u32,
    /// True if foreground is brighter than its local tile background.
    is_light_fg: bool,
}

impl GlyphComponent {
    #[inline]
    fn height(&self) -> u32 {
        self.y1.saturating_sub(self.y0) + 1
    }

    #[inline]
    fn center_y(&self) -> f32 {
        (self.y0 + self.y1) as f32 * 0.5
    }
}

#[derive(Debug, Clone)]
struct TextLine {
    glyphs: Vec<GlyphComponent>,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    median_h: f32,
    median_base: f32,
    median_top: f32,
    is_light_fg: bool,
}

impl TextLine {
    fn bbox(&self) -> BBox {
        BBox::from_min_max(self.x0, self.y0, self.x1, self.y1)
    }
}

#[derive(Debug, Clone, Copy)]
struct UiBox {
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
}

impl UiBox {
    #[inline]
    fn width(&self) -> u32 {
        self.x1.saturating_sub(self.x0) + 1
    }

    #[inline]
    fn height(&self) -> u32 {
        self.y1.saturating_sub(self.y0) + 1
    }
}

/// Extracted UI analysis context computed once and shared across all 5 `UI_*` rules.
struct UiSceneAnalysis {
    text_lines: Vec<TextLine>,
    boxes: Vec<UiBox>,
    fg_mask: Vec<bool>,
}

fn median_f32(vals: &mut [f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        vals[mid]
    } else {
        (vals[mid - 1] + vals[mid]) * 0.5
    }
}

fn median_u32(vals: &mut [u32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_unstable();
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        vals[mid] as f32
    } else {
        (vals[mid - 1] + vals[mid]) as f32 * 0.5
    }
}

/// Builds a binary foreground mask per 64x64 tile using the tile's dominant (mode) luminance
/// as local background. Handles both dark themes and light themes seamlessly.
fn build_adaptive_fg_mask(cache: &FrameAnalysisCache) -> (Vec<bool>, Vec<bool>) {
    let w = cache.width as usize;
    let h = cache.height as usize;
    let len = w * h;
    let mut fg_mask = vec![false; len];
    let mut light_fg = vec![false; len];

    for tile in &cache.tiles {
        let bg_luma = tile.mode_luma_bin as f32 / 255.0;
        // Require a reasonable contrast threshold that catches even low-contrast text (for WCAG rule)
        // without drowning in flat gradient noise.
        let thresh = if tile.luma_span() < 0.06 {
            continue;
        } else {
            0.095f32
        };

        for y in tile.y0..tile.y1 {
            let row = (y as usize) * w;
            for x in tile.x0..tile.x1 {
                let idx = row + x as usize;
                let dl = cache.luma[idx] - bg_luma;
                if dl.abs() >= thresh {
                    fg_mask[idx] = true;
                    light_fg[idx] = dl > 0.0;
                }
            }
        }
    }
    (fg_mask, light_fg)
}

/// Suppresses long straight horizontal/vertical border/divider runs from the glyph mask so
/// connected-component glyph extraction doesn't fuse text with box borders.
fn suppress_long_straight_lines(fg_mask: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut clean = fg_mask.to_vec();
    let min_h_run = (w / 10).clamp(28, 120);
    let min_v_run = (h / 10).clamp(28, 120);

    // Horizontal lines
    for y in 0..h {
        let row = y * w;
        let mut x = 0;
        while x < w {
            if !fg_mask[row + x] {
                x += 1;
                continue;
            }
            let start = x;
            while x < w && fg_mask[row + x] {
                x += 1;
            }
            if x - start >= min_h_run {
                // Confirm it's a thin line (<= 4px tall around midpoints) rather than a filled rectangle
                let mid = (start + x) / 2;
                let mut thick = 1usize;
                if y > 0 && fg_mask[(y - 1) * w + mid] {
                    thick += 1;
                }
                if y + 1 < h && fg_mask[(y + 1) * w + mid] {
                    thick += 1;
                }
                if y > 1 && fg_mask[(y - 2) * w + mid] {
                    thick += 1;
                }
                if y + 2 < h && fg_mask[(y + 2) * w + mid] {
                    thick += 1;
                }
                if thick <= 3 {
                    for ix in start..x {
                        clean[row + ix] = false;
                    }
                }
            }
        }
    }

    // Vertical lines
    for x in 0..w {
        let mut y = 0;
        while y < h {
            if !fg_mask[y * w + x] {
                y += 1;
                continue;
            }
            let start = y;
            while y < h && fg_mask[y * w + x] {
                y += 1;
            }
            if y - start >= min_v_run {
                let mid = (start + y) / 2;
                let mut thick = 1usize;
                if x > 0 && fg_mask[mid * w + x - 1] {
                    thick += 1;
                }
                if x + 1 < w && fg_mask[mid * w + x + 1] {
                    thick += 1;
                }
                if x > 1 && fg_mask[mid * w + x - 2] {
                    thick += 1;
                }
                if x + 2 < w && fg_mask[mid * w + x + 2] {
                    thick += 1;
                }
                if thick <= 3 {
                    for iy in start..y {
                        clean[iy * w + x] = false;
                    }
                }
            }
        }
    }

    clean
}

/// Fast 8-connected component extraction for glyph-sized objects.
fn extract_glyph_components(
    cache: &FrameAnalysisCache,
    glyph_mask: &[bool],
    light_fg: &[bool],
) -> Vec<GlyphComponent> {
    let w = cache.width as usize;
    let h = cache.height as usize;
    let mut visited = vec![false; w * h];
    let mut queue = VecDeque::new();
    let mut raw = Vec::new();
    let max_glyph_h = (cache.height / 5).clamp(24, 96);
    let max_glyph_w = (cache.width / 4).clamp(24, 160);

    for sy in 0..h {
        let row = sy * w;
        for sx in 0..w {
            let start_idx = row + sx;
            if visited[start_idx] || !glyph_mask[start_idx] {
                continue;
            }
            visited[start_idx] = true;
            queue.push_back((sx, sy));

            let mut min_x = sx;
            let mut max_x = sx;
            let mut min_y = sy;
            let mut max_y = sy;
            let mut area = 0u32;
            let mut light_votes = 0u32;

            while let Some((x, y)) = queue.pop_front() {
                area += 1;
                if light_fg[y * w + x] {
                    light_votes += 1;
                }
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);

                let ny0 = y.saturating_sub(1);
                let ny1 = (y + 1).min(h - 1);
                let nx0 = x.saturating_sub(1);
                let nx1 = (x + 1).min(w - 1);
                for ny in ny0..=ny1 {
                    let nrow = ny * w;
                    for nx in nx0..=nx1 {
                        let nidx = nrow + nx;
                        if !visited[nidx] && glyph_mask[nidx] {
                            visited[nidx] = true;
                            queue.push_back((nx, ny));
                        }
                    }
                }
            }

            let bw = (max_x - min_x + 1) as u32;
            let bh = (max_y - min_y + 1) as u32;
            // Keep candidate glyphs & floating diacritic marks (2..=max_glyph_h)
            if bw >= 1 && bh >= 2 && bh <= max_glyph_h && bw <= max_glyph_w && area >= 3 {
                // Reject huge solid filled blocks (e.g. buttons/cards without text inversion)
                let fill_ratio = area as f32 / (bw * bh) as f32;
                if bh >= 16 && bw >= 16 && fill_ratio > 0.90 {
                    continue;
                }
                raw.push(GlyphComponent {
                    x0: min_x as u32,
                    y0: min_y as u32,
                    x1: max_x as u32,
                    y1: max_y as u32,
                    area,
                    is_light_fg: light_votes * 2 >= area,
                });
            }
        }
    }

    // Filter out hollow pill/button/card outlines that enclose >= 1 other component.
    let raw_len = raw.len();
    let mut encloses_other = vec![false; raw_len];
    for i in 0..raw_len {
        let outer = &raw[i];
        let ow = outer.x1.saturating_sub(outer.x0) + 1;
        let oh = outer.height();
        if ow < 12 || oh < 12 {
            continue;
        }
        for j in 0..raw_len {
            if i == j {
                continue;
            }
            let inner = &raw[j];
            if inner.x0 > outer.x0
                && inner.y0 > outer.y0
                && inner.x1 < outer.x1
                && inner.y1 < outer.y1
            {
                encloses_other[i] = true;
                break;
            }
        }
    }

    let raw_filtered: Vec<GlyphComponent> = raw
        .into_iter()
        .enumerate()
        .filter(|(i, _)| !encloses_other[*i])
        .map(|(_, g)| g)
        .collect();

    // Separate likely diacritic/punctuation marks (very short components) from glyph bodies.
    // This guarantees Portuguese accents (á é í ó ú ã õ ç), i/j dots, and commas never break
    // baseline-drift or spacing calculations.
    let mut body_heights: Vec<u32> = raw_filtered
        .iter()
        .filter(|g| g.height() >= 6 && g.area >= 8)
        .map(|g| g.height())
        .collect();
    let typical_h = if body_heights.len() >= 3 {
        median_u32(&mut body_heights)
    } else {
        12.0
    };
    let min_body_h = (typical_h * 0.45).max(5.0);
    let max_body_h = (typical_h * 2.8).max(24.0);
    let max_body_w = (typical_h * 3.5).max(32.0);

    let mut bodies: Vec<GlyphComponent> = Vec::new();
    for g in raw_filtered {
        let bw = g.x1.saturating_sub(g.x0) + 1;
        let bh = g.height();
        if (bh as f32) >= min_body_h && (bh as f32) <= max_body_h && (bw as f32) <= max_body_w {
            bodies.push(g);
        }
    }

    bodies.sort_by_key(|g| (g.y0, g.x0));
    bodies
}

/// Groups glyph body components into horizontal text lines.
fn group_into_text_lines(mut glyphs: Vec<GlyphComponent>) -> Vec<TextLine> {
    if glyphs.is_empty() {
        return Vec::new();
    }

    // Sort by vertical center first to cluster into horizontal rows
    glyphs.sort_by(|a, b| a.center_y().total_cmp(&b.center_y()).then(a.x0.cmp(&b.x0)));

    let mut row_clusters: Vec<Vec<GlyphComponent>> = Vec::new();
    for g in glyphs {
        let gh = g.height() as f32;
        let mut placed = false;
        for row in row_clusters.iter_mut().rev() {
            let mut rhs: Vec<u32> = row.iter().map(|r| r.height()).collect();
            let ref_med_h = median_u32(&mut rhs).max(6.0);
            let mut rcys: Vec<f32> = row.iter().map(|r| r.center_y()).collect();
            let ref_med_cy = median_f32(&mut rcys);
            let h_ratio = gh.max(ref_med_h) / gh.min(ref_med_h).max(1.0);
            let cy_diff = (g.center_y() - ref_med_cy).abs();
            // Match against running row median height & require <= 2.0x height ratio so
            // separate lines never chain together into a single cluster.
            if h_ratio <= 2.0
                && cy_diff <= (ref_med_h * 0.55).max(6.0)
                && g.is_light_fg == row[0].is_light_fg
            {
                row.push(g);
                placed = true;
                break;
            }
        }
        if !placed {
            row_clusters.push(vec![g]);
        }
    }

    // Within each horizontal band, split by large horizontal gaps into distinct text runs/columns
    let mut lines = Vec::new();
    for mut row in row_clusters {
        row.sort_by_key(|g| g.x0);
        let mut heights: Vec<u32> = row.iter().map(|g| g.height()).collect();
        let med_h = median_u32(&mut heights).max(6.0);
        let split_gap = (med_h * 3.5).max(36.0) as u32;

        let mut cur_run = vec![row[0]];
        for g in row.into_iter().skip(1) {
            let prev = cur_run.last().unwrap();
            let gap = g.x0 as i32 - prev.x1 as i32;
            if gap > split_gap as i32 {
                if cur_run.len() >= 3 {
                    lines.push(build_text_line(cur_run));
                }
                cur_run = vec![g];
            } else {
                cur_run.push(g);
            }
        }
        if cur_run.len() >= 3 {
            lines.push(build_text_line(cur_run));
        }
    }

    lines.sort_by_key(|l| (l.y0, l.x0));
    lines
}

fn build_text_line(glyphs: Vec<GlyphComponent>) -> TextLine {
    let x0 = glyphs.iter().map(|g| g.x0).min().unwrap_or(0);
    let y0 = glyphs.iter().map(|g| g.y0).min().unwrap_or(0);
    let x1 = glyphs.iter().map(|g| g.x1).max().unwrap_or(0);
    let y1 = glyphs.iter().map(|g| g.y1).max().unwrap_or(0);
    let mut hs: Vec<u32> = glyphs.iter().map(|g| g.height()).collect();
    let mut bases: Vec<u32> = glyphs.iter().map(|g| g.y1).collect();
    let mut tops: Vec<u32> = glyphs.iter().map(|g| g.y0).collect();
    let is_light_fg = glyphs[0].is_light_fg;
    TextLine {
        glyphs,
        x0,
        y0,
        x1,
        y1,
        median_h: median_u32(&mut hs),
        median_base: median_u32(&mut bases),
        median_top: median_u32(&mut tops),
        is_light_fg,
    }
}

/// Fast detector for rectangular outlined UI boxes/cards using sharp horizontal border segments.
fn detect_ui_boxes(cache: &FrameAnalysisCache) -> Vec<UiBox> {
    let w = cache.width as usize;
    let h = cache.height as usize;
    if w < 48 || h < 48 {
        return Vec::new();
    }

    #[derive(Clone, Copy)]
    struct HSeg {
        y: u32,
        x0: u32,
        x1: u32,
    }

    let mut segs: Vec<HSeg> = Vec::new();
    for y in 1..h - 1 {
        let row = y * w;
        let mut x = 1;
        while x + 1 < w {
            if cache.grad_mag[row + x] >= 0.08 {
                let start = x;
                while x + 1 < w && cache.grad_mag[row + x] >= 0.08 {
                    x += 1;
                }
                let len = x - start;
                if len >= 36 && len <= (w * 9) / 10 {
                    segs.push(HSeg {
                        y: y as u32,
                        x0: start as u32,
                        x1: (x - 1) as u32,
                    });
                }
            } else {
                x += 1;
            }
        }
    }

    // Deduplicate adjacent vertical rows of the same thick edge
    let mut dedup: Vec<HSeg> = Vec::new();
    for s in segs {
        let dup = dedup.iter().any(|d| {
            d.y.abs_diff(s.y) <= 2 && d.x0.abs_diff(s.x0) <= 2 && d.x1.abs_diff(s.x1) <= 2
        });
        if !dup {
            dedup.push(s);
        }
    }

    // Pair top & bottom horizontal segments of matching x-span where left/right edges exist
    let mut boxes = Vec::new();
    for i in 0..dedup.len() {
        for j in (i + 1)..dedup.len() {
            let a = dedup[i];
            let b = dedup[j];
            let bh = b.y.saturating_sub(a.y);
            if bh < 20 || bh > (h as u32 * 4) / 5 {
                continue;
            }
            if a.x0.abs_diff(b.x0) <= 2 && a.x1.abs_diff(b.x1) <= 2 {
                // Verify vertical edge presence along left and right borders
                let lx = a.x0 as usize;
                let rx = a.x1 as usize;
                let mut left_hits = 0u32;
                let mut right_hits = 0u32;
                let step = (bh / 8).max(1) as usize;
                let mut checks = 0u32;
                let mut yy = a.y as usize;
                while yy <= b.y as usize {
                    checks += 1;
                    if cache.grad_mag[yy * w + lx] >= 0.06 {
                        left_hits += 1;
                    }
                    if cache.grad_mag[yy * w + rx] >= 0.06 {
                        right_hits += 1;
                    }
                    yy += step;
                }
                if checks >= 6 && left_hits * 100 >= checks * 85 && right_hits * 100 >= checks * 85 {
                    boxes.push(UiBox {
                        x0: a.x0,
                        y0: a.y,
                        x1: a.x1,
                        y1: b.y,
                    });
                    if boxes.len() >= 64 {
                        return boxes;
                    }
                    break;
                }
            }
        }
    }

    boxes
}

fn analyze_ui_scene(cache: &FrameAnalysisCache) -> UiSceneAnalysis {
    let w = cache.width as usize;
    let h = cache.height as usize;
    let (fg_mask, light_fg) = build_adaptive_fg_mask(cache);
    let clean_mask = suppress_long_straight_lines(&fg_mask, w, h);
    let glyphs = extract_glyph_components(cache, &clean_mask, &light_fg);
    let text_lines = group_into_text_lines(glyphs);
    let boxes = detect_ui_boxes(cache);
    UiSceneAnalysis {
        text_lines,
        boxes,
        fg_mask,
    }
}

/// Evaluates all 5 SOTA typography, font alignment & UI layout rules (`UI_*`)
/// reusing the shared `FrameAnalysisCache`.
pub fn evaluate_ui_rules(cache: &FrameAnalysisCache) -> Vec<VisualFinding> {
    if cache.width < 32 || cache.height < 32 || cache.active_tiles == 0 {
        let skipped = |id: &str, cat: FindingCategory| VisualFinding {
            rule_id: id.into(),
            category: cat,
            passed: true,
            severity: FindingSeverity::Info,
            message: "Skipped UI analysis (image too small or blank)".into(),
            metric_value: 0.0,
            threshold: 0.0,
            offending_pixels: 0,
            worst_bbox_px: None,
            fix_hint: String::new(),
        };
        return vec![
            skipped("UI_FONT_BASELINE_DRIFT", FindingCategory::Typography),
            skipped("UI_SPACING_KERNING_ANOMALY", FindingCategory::Typography),
            skipped("UI_TEXT_CLIPPING_EDGE", FindingCategory::Ui),
            skipped("UI_LOW_CONTRAST_LEGIBILITY", FindingCategory::Typography),
            skipped("UI_ELEMENT_ALIGNMENT_OVERLAP", FindingCategory::Layout),
        ];
    }

    let scene = analyze_ui_scene(cache);

    vec![
        rule_font_baseline_drift(&scene),
        rule_spacing_kerning_anomaly(&scene),
        rule_text_clipping_edge(cache, &scene),
        rule_low_contrast_legibility(cache, &scene),
        rule_element_alignment_overlap(&scene),
    ]
}

/// Detects abnormal vertical baseline jitter / misaligned glyphs within a horizontal text run.
/// Robust against ascenders, descenders, and Portuguese diacritics (`áéíóúãõç`).
fn rule_font_baseline_drift(scene: &UiSceneAnalysis) -> VisualFinding {
    let mut worst_drift = 0.0f32;
    let mut worst_bbox: Option<BBox> = None;
    let mut worst_count = 0usize;
    let mut drift_threshold = 2.0f32;

    for line in &scene.text_lines {
        if line.glyphs.len() < 4 {
            continue;
        }
        let tol = (line.median_h * 0.16).max(3.1);
        // Count glyphs whose bottom edge deviates significantly from the line median baseline.
        // A single descender (g, j, p, q, y) is allowed; >= 2 deviating glyphs with vertical
        // jitter (above AND below, or consistent offset >= 2px) flags real baseline drift!
        let mut drifted = 0usize;
        let mut max_dev = 0.0f32;
        let mut above = 0usize;
        let mut below = 0usize;
        let mut min_x = u32::MAX;
        let mut min_y = u32::MAX;
        let mut max_x = 0u32;
        let mut max_y = 0u32;

        for g in &line.glyphs {
            // Skip small punctuation, superscripts, dots, and dashes
            if (g.height() as f32) < line.median_h * 0.72 || g.area < 12 {
                continue;
            }
            let dev = g.y1 as f32 - line.median_base;
            let top_dev = g.y0 as f32 - line.median_top;
            // Allow true proportional descenders (g, j, p, q, y, ç): bottom extends below baseline
            // while top stays near the line's cap/x-height (not shifted down as a whole glyph!).
            if dev > 0.0 && dev <= line.median_h * 0.40 && top_dev <= tol {
                continue;
            }
            if dev.abs() > tol {
                drifted += 1;
                max_dev = max_dev.max(dev.abs());
                if dev < 0.0 {
                    above += 1;
                } else {
                    below += 1;
                }
                min_x = min_x.min(g.x0);
                min_y = min_y.min(g.y0);
                max_x = max_x.max(g.x1);
                max_y = max_y.max(g.y1);
            }
        }

        let frac = drifted as f32 / line.glyphs.len() as f32;
        let real_jitter = drifted >= 2 && (frac >= 0.22 || (above >= 1 && below >= 1));
        if real_jitter && max_dev > worst_drift {
            worst_drift = max_dev;
            worst_count = drifted;
            drift_threshold = tol;
            worst_bbox = Some(BBox::from_min_max(min_x, min_y, max_x, max_y));
        }
    }

    let passed = worst_bbox.is_none();
    VisualFinding {
        rule_id: "UI_FONT_BASELINE_DRIFT".into(),
        category: FindingCategory::Typography,
        passed,
        severity: if passed {
            FindingSeverity::Info
        } else {
            FindingSeverity::Warning
        },
        message: if passed {
            format!(
                "Font baselines aligned across {} text line(s)",
                scene.text_lines.len()
            )
        } else {
            format!(
                "Baseline drift detected: {worst_count} glyph(s) misaligned by up to {worst_drift:.1}px (tol={drift_threshold:.1}px)"
            )
        },
        metric_value: worst_drift as f64,
        threshold: drift_threshold as f64,
        offending_pixels: worst_bbox.map(|b| (b.width as u64) * (b.height as u64)).unwrap_or(0),
        worst_bbox_px: worst_bbox,
        fix_hint: if passed {
            String::new()
        } else {
            "Align font glyph bearings/baseline metrics (yoffset/descent) and snap line vertical origin to integer pixels".into()
        },
    }
}

/// Detects colliding/overlapping glyphs or erratic horizontal spacing spikes within a text line.
fn rule_spacing_kerning_anomaly(scene: &UiSceneAnalysis) -> VisualFinding {
    let mut worst_score = 0.0f32;
    let mut worst_bbox: Option<BBox> = None;
    let mut detail = String::new();

    for line in &scene.text_lines {
        if line.glyphs.len() < 4 {
            continue;
        }
        let mut gaps: Vec<(i32, usize)> = Vec::with_capacity(line.glyphs.len() - 1);
        for i in 0..(line.glyphs.len() - 1) {
            let gap = line.glyphs[i + 1].x0 as i32 - line.glyphs[i].x1 as i32;
            gaps.push((gap, i));
        }

        // Check A: Direct horizontal bounding-box overlap / collision (negative gap <= -2px)
        // Require both components to be full glyph-sized bodies (skip tiny punctuation/slanted marks)
        // and vertically overlapping inside the same line band so multi-part glyphs (e.g. `i`, `é`,
        // slanted `/`) never false-positive.
        let mut overlaps = 0usize;
        let mut worst_ov = 0i32;
        let mut ov_bbox: Option<BBox> = None;
        for &(gap, i) in &gaps {
            if gap <= -2 {
                let a = &line.glyphs[i];
                let b = &line.glyphs[i + 1];
                let ah = a.height() as f32;
                let bh = b.height() as f32;
                let aw = a.x1.saturating_sub(a.x0) + 1;
                let bw = b.x1.saturating_sub(b.x0) + 1;
                let v_overlap = a.y1.min(b.y1).saturating_sub(a.y0.max(b.y0));
                if ah >= line.median_h * 0.72
                    && bh >= line.median_h * 0.72
                    && aw >= 4
                    && bw >= 4
                    && (v_overlap as f32) >= line.median_h * 0.45
                {
                    overlaps += 1;
                    if gap < worst_ov {
                        worst_ov = gap;
                        ov_bbox = Some(BBox::from_min_max(
                            a.x0.min(b.x0),
                            a.y0.min(b.y0),
                            a.x1.max(b.x1),
                            a.y1.max(b.y1),
                        ));
                    }
                }
            }
        }
        if overlaps >= 2 || (overlaps == 1 && worst_ov <= -4 && line.glyphs.len() >= 4) {
            let score = (-worst_ov) as f32;
            if score > worst_score {
                worst_score = score;
                worst_bbox = ov_bbox;
                detail = format!("{overlaps} colliding glyph pair(s) (overlap={worst_ov}px)");
            }
            continue;
        }

        // Check B: Erratic intra-word gap spikes using robust median of intra-word kerning gaps.
        // Exclude inter-word spaces (> 0.30 * median_h) so spaces don't fight kerning.
        let mut pos_gaps: Vec<f32> = gaps
            .iter()
            .map(|&(g, _)| g.max(0) as f32)
            .filter(|&g| g <= line.median_h * 0.30)
            .collect();
        if pos_gaps.len() < 4 {
            continue;
        }
        let med_gap = median_f32(&mut pos_gaps).max(1.0);
        let mut abs_devs: Vec<f32> = pos_gaps.iter().map(|&g| (g - med_gap).abs()).collect();
        let mad = median_f32(&mut abs_devs).max(0.5);
        let spike_ratio = mad / med_gap;
        if mad >= 2.5 && spike_ratio >= 0.85 {
            if spike_ratio > worst_score {
                worst_score = spike_ratio;
                worst_bbox = Some(line.bbox());
                detail = format!("erratic glyph spacing (median={med_gap:.1}px, MAD={mad:.1}px)");
            }
        }
    }

    let passed = worst_bbox.is_none();
    VisualFinding {
        rule_id: "UI_SPACING_KERNING_ANOMALY".into(),
        category: FindingCategory::Typography,
        passed,
        severity: if passed {
            FindingSeverity::Info
        } else {
            FindingSeverity::Warning
        },
        message: if passed {
            "Glyph spacing and kerning consistent across detected text lines".into()
        } else {
            format!("Spacing/kerning anomaly: {detail}")
        },
        metric_value: worst_score as f64,
        threshold: 0.85,
        offending_pixels: worst_bbox.map(|b| (b.width as u64) * (b.height as u64)).unwrap_or(0),
        worst_bbox_px: worst_bbox,
        fix_hint: if passed {
            String::new()
        } else {
            "Verify font xadvance table / kerning pairs and CSS letter-spacing / word-spacing units".into()
        },
    }
}

/// Detects text strokes abruptly truncated against the viewport edge or a container border.
fn rule_text_clipping_edge(cache: &FrameAnalysisCache, scene: &UiSceneAnalysis) -> VisualFinding {
    let w = cache.width;
    let h = cache.height;
    let mut clipped_bbox: Option<BBox> = None;
    let mut clipped_count = 0usize;
    let mut reason = "";

    for line in &scene.text_lines {
        // Check viewport edge clipping (left/right/top always strict; bottom ignores normal
        // scrollable page fold on tall viewport captures h >= 720).
        let touches_left = line.x0 <= 0;
        let touches_right = line.x1 + 1 >= w;
        let touches_top = line.y0 <= 0;
        let touches_bottom = h < 720 && line.y1 + 1 >= h;
        if touches_left || touches_right || touches_top || touches_bottom {
            clipped_count += 1;
            if clipped_bbox.is_none() {
                clipped_bbox = Some(line.bbox());
                reason = "viewport edge";
            }
            continue;
        }

        // Check container box edge clipping (text line strictly straddling left/right/bottom border)
        for bx in &scene.boxes {
            let v_overlap = line.y1 >= bx.y0 && line.y0 <= bx.y1;
            let h_overlap = line.x1 >= bx.x0 && line.x0 <= bx.x1;
            if !v_overlap || !h_overlap {
                continue;
            }
            let crosses_right = line.x0 > bx.x0 + 2 && line.x0 < bx.x1 && line.x1 >= bx.x1;
            let crosses_left = line.x1 < bx.x1.saturating_sub(2) && line.x1 > bx.x0 && line.x0 <= bx.x0;
            if crosses_right || crosses_left {
                clipped_count += 1;
                if clipped_bbox.is_none() {
                    clipped_bbox = Some(line.bbox());
                    reason = "container border";
                }
                break;
            }
        }
    }

    let passed = clipped_count == 0;
    VisualFinding {
        rule_id: "UI_TEXT_CLIPPING_EDGE".into(),
        category: FindingCategory::Ui,
        passed,
        severity: if passed {
            FindingSeverity::Info
        } else {
            FindingSeverity::Error
        },
        message: if passed {
            "No text lines clipped against viewport or container edges".into()
        } else {
            format!("Detected {clipped_count} text line(s) clipped against {reason}")
        },
        metric_value: clipped_count as f64,
        threshold: 0.0,
        offending_pixels: clipped_bbox.map(|b| (b.width as u64) * (b.height as u64)).unwrap_or(0),
        worst_bbox_px: clipped_bbox,
        fix_hint: if passed {
            String::new()
        } else {
            "Add container padding, enable word-wrap/ellipsis, or widen bounding box for expanded strings".into()
        },
    }
}

/// Computes true WCAG 2.1 contrast ratio between detected text foreground strokes and their
/// immediate surrounding local background. Flags unreadable text (< 4.5:1 body, < 3.0:1 large).
fn rule_low_contrast_legibility(
    cache: &FrameAnalysisCache,
    scene: &UiSceneAnalysis,
) -> VisualFinding {
    let w = cache.width as usize;
    let h = cache.height as usize;

    let mut worst_ratio = f32::INFINITY;
    let mut worst_thresh = 4.5f32;
    let mut worst_bbox: Option<BBox> = None;
    let mut low_lines = 0usize;

    for line in &scene.text_lines {
        if line.glyphs.len() < 3 {
            continue;
        }
        let mut fg_lin = Vec::new();
        let mut bg_lin = Vec::new();

        for g in &line.glyphs {
            // Core foreground linear luminances inside glyph bbox
            for y in g.y0..=g.y1 {
                let row = (y as usize) * w;
                for x in g.x0..=g.x1 {
                    let idx = row + x as usize;
                    if scene.fg_mask[idx] {
                        fg_lin.push(cache.linear_luma[idx]);
                    } else {
                        bg_lin.push(cache.linear_luma[idx]);
                    }
                }
            }
            // Local background ring (2px halo immediately outside glyph bbox)
            let rx0 = g.x0.saturating_sub(2);
            let ry0 = g.y0.saturating_sub(2);
            let rx1 = (g.x1 + 2).min(w as u32 - 1);
            let ry1 = (g.y1 + 2).min(h as u32 - 1);
            for y in ry0..=ry1 {
                let row = (y as usize) * w;
                for x in rx0..=rx1 {
                    if x >= g.x0 && x <= g.x1 && y >= g.y0 && y <= g.y1 {
                        continue;
                    }
                    let idx = row + x as usize;
                    if !scene.fg_mask[idx] {
                        bg_lin.push(cache.linear_luma[idx]);
                    }
                }
            }
        }

        if fg_lin.len() < 12 || bg_lin.len() < 12 {
            continue;
        }
        // Use true unblended ink core (2nd-most extreme pixel when enough samples exist)
        // so 1px ClearType/subpixel-AA strokes on 8-12px UI fonts recover the true CSS ink luminance
        // without outlier sensitivity.
        fg_lin.sort_by(|a, b| a.total_cmp(b));
        let core_luma = if line.is_light_fg {
            fg_lin[fg_lin.len().saturating_sub(2)]
        } else {
            fg_lin[1.min(fg_lin.len() - 1)]
        };
        let bg_luma = median_f32(&mut bg_lin);
        let ratio = wcag_contrast_ratio(core_luma, bg_luma);
        let req = if line.median_h >= 24.0 { 3.0f32 } else { 4.5f32 };

        if ratio < req {
            low_lines += 1;
            if ratio < worst_ratio {
                worst_ratio = ratio;
                worst_thresh = req;
                worst_bbox = Some(line.bbox());
            }
        }
    }

    let passed = low_lines == 0;
    VisualFinding {
        rule_id: "UI_LOW_CONTRAST_LEGIBILITY".into(),
        category: FindingCategory::Typography,
        passed,
        severity: if passed {
            FindingSeverity::Info
        } else if worst_ratio < 2.5 {
            FindingSeverity::Error
        } else {
            FindingSeverity::Warning
        },
        message: if passed {
            "All detected text runs meet WCAG 2.1 contrast thresholds".into()
        } else {
            format!(
                "Low-contrast text detected on {low_lines} line(s): worst WCAG ratio={worst_ratio:.2}:1 (required >= {worst_thresh:.1}:1)"
            )
        },
        metric_value: if worst_ratio.is_finite() {
            worst_ratio as f64
        } else {
            21.0
        },
        threshold: worst_thresh as f64,
        offending_pixels: worst_bbox.map(|b| (b.width as u64) * (b.height as u64)).unwrap_or(0),
        worst_bbox_px: worst_bbox,
        fix_hint: if passed {
            String::new()
        } else {
            "Increase foreground/background luminance contrast to >= 4.5:1 (body) or >= 3.0:1 (large text)".into()
        },
    }
}

/// Detects unintentional 1–8px misalignment jitter among sibling UI boxes/rows/cards
/// and overlapping text-line collisions.
fn rule_element_alignment_overlap(scene: &UiSceneAnalysis) -> VisualFinding {
    let mut worst_jitter = 0u32;
    let mut worst_bbox: Option<BBox> = None;
    let mut detail = String::new();

    // Part A: Sibling box alignment jitter (1..=8px)
    for i in 0..scene.boxes.len() {
        for j in (i + 1)..scene.boxes.len() {
            let a = scene.boxes[i];
            let b = scene.boxes[j];
            // Same horizontal row: non-overlapping horizontally, overlapping vertically, matching height
            let h_sep = b.x0 > a.x1 || a.x0 > b.x1;
            let v_band = a.y0.max(b.y0) <= a.y1.min(b.y1);
            if h_sep && v_band && a.height().abs_diff(b.height()) <= 4 {
                let dy_top = a.y0.abs_diff(b.y0);
                let dy_ctr = (a.y0 + a.y1).abs_diff(b.y0 + b.y1) / 2;
                let dy_bot = a.y1.abs_diff(b.y1);
                if (1..=8).contains(&dy_top) && dy_ctr >= 1 && dy_bot >= 1 && dy_top > worst_jitter {
                    worst_jitter = dy_top;
                    worst_bbox = Some(BBox::from_min_max(
                        a.x0.min(b.x0),
                        a.y0.min(b.y0),
                        a.x1.max(b.x1),
                        a.y1.max(b.y1),
                    ));
                    detail = format!("sibling cards misaligned vertically by {dy_top}px");
                }
            }
            // Same vertical column: non-overlapping vertically, overlapping horizontally, matching width
            let v_sep = b.y0 > a.y1 || a.y0 > b.y1;
            let h_band = a.x0.max(b.x0) <= a.x1.min(b.x1);
            if v_sep && h_band && a.width().abs_diff(b.width()) <= 4 {
                let dx_left = a.x0.abs_diff(b.x0);
                let dx_ctr = (a.x0 + a.x1).abs_diff(b.x0 + b.x1) / 2;
                let dx_right = a.x1.abs_diff(b.x1);
                if (1..=8).contains(&dx_left) && dx_ctr >= 1 && dx_right >= 1 && dx_left > worst_jitter {
                    worst_jitter = dx_left;
                    worst_bbox = Some(BBox::from_min_max(
                        a.x0.min(b.x0),
                        a.y0.min(b.y0),
                        a.x1.max(b.x1),
                        a.y1.max(b.y1),
                    ));
                    detail = format!("sibling rows misaligned horizontally by {dx_left}px");
                }
            }
        }
    }

    // Part B: Overlapping text lines (two distinct text runs significantly colliding vertically & horizontally)
    for i in 0..scene.text_lines.len() {
        for j in (i + 1)..scene.text_lines.len() {
            let a = &scene.text_lines[i];
            let b = &scene.text_lines[j];
            let ix0 = a.x0.max(b.x0);
            let iy0 = a.y0.max(b.y0);
            let ix1 = a.x1.min(b.x1);
            let iy1 = a.y1.min(b.y1);
            if ix1 > ix0 && iy1 > iy0 {
                let inter_h = iy1 - iy0 + 1;
                let inter_w = ix1 - ix0 + 1;
                let min_h = (a.y1 - a.y0 + 1).min(b.y1 - b.y0 + 1);
                if inter_w >= 12 && inter_h * 3 >= min_h {
                    worst_jitter = worst_jitter.max(inter_h);
                    worst_bbox = Some(BBox::from_min_max(ix0, iy0, ix1, iy1));
                    detail = format!("overlapping text runs (intersection={inter_w}x{inter_h}px)");
                }
            }
        }
    }

    let passed = worst_bbox.is_none();
    VisualFinding {
        rule_id: "UI_ELEMENT_ALIGNMENT_OVERLAP".into(),
        category: FindingCategory::Layout,
        passed,
        severity: if passed {
            FindingSeverity::Info
        } else {
            FindingSeverity::Warning
        },
        message: if passed {
            format!(
                "UI alignment and text separation clean ({} boxes, {} text lines)",
                scene.boxes.len(),
                scene.text_lines.len()
            )
        } else {
            format!("UI layout defect: {detail}")
        },
        metric_value: worst_jitter as f64,
        threshold: 0.0,
        offending_pixels: worst_bbox.map(|b| (b.width as u64) * (b.height as u64)).unwrap_or(0),
        worst_bbox_px: worst_bbox,
        fix_hint: if passed {
            String::new()
        } else {
            "Align sibling flex/grid items to the same baseline/edge and increase line-height or z-layout separation".into()
        },
    }
}
