use crate::gametrans_bridge::{
    FmvCueCompat, FontMetricsCompat, PT_BR_DIACRITICS, PreparedEntryCompat, load_fmv_cues,
    load_font_metrics, load_prepared_entries,
};
use crate::paddle_dynamic::{
    OcrTextResult, PaddleDynamicEngine, PaddleDynamicStatus, find_untranslated_eastern_chars,
    probe_paddle_dynamic,
};
use crate::{L10nError, Result};
use av_audio::{AudioBuffer, read_wav_f32};
use av_format::{
    DumpManifest, ExpectedTextBox, FLAG_SRGB, FLAG_TOP_LEFT_ORIGIN, L10nSpec, MmapRqaBuffer,
    RqaSemantic,
};
use av_video::{BBox, write_diagnostic_2x2};
use image::RgbaImage;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct L10nFinding {
    pub rule_id: String,
    pub passed: bool,
    pub severity: String,
    pub message: String,
    pub metric_value: f64,
    pub threshold: f64,
    pub offending_pixels: u64,
    pub worst_bbox_px: Option<BBox>,
    pub box_id: Option<String>,
    pub diagnostic_png: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct L10nAuditReport {
    pub passed: bool,
    pub paddle_status: PaddleDynamicStatus,
    pub findings: Vec<L10nFinding>,
    pub diagnostics: Vec<PathBuf>,
}

#[derive(Debug, Clone, Default)]
pub struct QuickL10nInput {
    pub image_path: PathBuf,
    pub target_lang: Option<String>,
    pub source_lang: Option<String>,
    pub prepared_json_path: Option<PathBuf>,
    pub scene_id: Option<String>,
    pub line_id: Option<String>,
    pub page_index: u32,
    pub expected_text: Option<String>,
    pub source_text: Option<String>,
    pub roi: Option<[u32; 4]>,
    pub border_inset_px: u32,
    pub role: Option<String>,
    pub platform_alpha_mode: Option<String>,
    pub reference_untranslated_path: Option<PathBuf>,
    pub font_atlas_path: Option<PathBuf>,
    pub font_widths_path: Option<PathBuf>,
    pub source_glyph_sheets: Vec<PathBuf>,
    pub fmv_manifest_path: Option<PathBuf>,
    pub audio_wav_path: Option<PathBuf>,
    pub audio_time_ms: Option<u64>,
    pub allow_eastern_chars: Vec<char>,
    pub enable_paddle_ocr: bool,
    pub ocr_models_dir: Option<PathBuf>,
}

#[derive(Debug, Clone)]
struct ResolvedBox {
    box_id: String,
    roi: [u32; 4],
    border_inset_px: u32,
    expected_text: Option<String>,
    source_text: Option<String>,
    protected: bool,
    box_w_px: f32,
    box_h_px: f32,
    role: Option<String>,
    platform_alpha_mode: Option<String>,
}

#[derive(Debug, Clone)]
struct RoiMask {
    rx: u32,
    ry: u32,
    rw: u32,
    rh: u32,
    fg: Vec<bool>,
    static_border: Vec<bool>,
    fg_count: u64,
}

impl RoiMask {
    #[inline]
    fn idx(&self, x: u32, y: u32) -> usize {
        ((y - self.ry) as usize) * (self.rw as usize) + ((x - self.rx) as usize)
    }

    #[inline]
    fn is_active_fg(&self, x: u32, y: u32) -> bool {
        if x < self.rx || y < self.ry || x >= self.rx + self.rw || y >= self.ry + self.rh {
            return false;
        }
        let i = self.idx(x, y);
        self.fg[i] && !self.static_border[i]
    }
}

#[inline]
fn luma_u8(p: [u8; 4]) -> f32 {
    (0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32) / 255.0
}

fn buffer_to_rgba_preserve_alpha(buf: &MmapRqaBuffer) -> RgbaImage {
    let (w, h) = (buf.width(), buf.height());
    let raw = buf.to_rgba8_srgb_vec();
    RgbaImage::from_raw(w, h, raw).expect("MmapRqaBuffer::to_rgba8_srgb_vec length matches w*h*4")
}

fn buffer_to_rgb_opaque(buf: &MmapRqaBuffer) -> RgbaImage {
    let (w, h) = (buf.width(), buf.height());
    let raw = buf.to_rgb_opaque_rgba8_vec();
    RgbaImage::from_raw(w, h, raw)
        .expect("MmapRqaBuffer::to_rgb_opaque_rgba8_vec length matches w*h*4")
}

fn clamp_roi_bounds(w: u32, h: u32, roi: [u32; 4]) -> [u32; 4] {
    let x0 = roi[0].min(w);
    let y0 = roi[1].min(h);
    let x1 = roi[0].saturating_add(roi[2]).min(w);
    let y1 = roi[1].saturating_add(roi[3]).min(h);
    [x0, y0, x1.saturating_sub(x0), y1.saturating_sub(y0)]
}

/// Strips `{...}`, `<...>`, `[RAW:...]` control tags while preserving newlines.
pub fn strip_control_tags(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\r' {
            continue;
        }
        if ch == '{' {
            for c in chars.by_ref() {
                if c == '}' {
                    break;
                }
            }
            continue;
        }
        if ch == '<' {
            for c in chars.by_ref() {
                if c == '>' {
                    break;
                }
            }
            continue;
        }
        if ch == '[' {
            let mut buf = String::from("[");
            let mut closed = false;
            for c in chars.by_ref() {
                buf.push(c);
                if c == ']' {
                    closed = true;
                    break;
                }
            }
            if !closed || !buf.to_ascii_uppercase().starts_with("[RAW:") {
                out.push_str(&buf);
            }
            continue;
        }
        out.push(ch);
    }
    out
}

fn expected_lines_from_text(expected_text: Option<&str>) -> Vec<String> {
    let Some(raw) = expected_text else {
        return Vec::new();
    };
    let clean = strip_control_tags(raw);
    let mut lines: Vec<String> = clean
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(ToString::to_string)
        .collect();
    if lines.is_empty() && !clean.trim().is_empty() {
        lines.push(clean.trim().to_string());
    }
    lines
}

fn dominant_bg_rgb(img: &RgbaImage, rx: u32, ry: u32, rw: u32, rh: u32) -> [u8; 3] {
    let mut counts = vec![0u32; 32 * 32 * 32];
    let mut best_key = 0usize;
    let mut best_cnt = 0u32;
    for y in ry..ry + rh {
        for x in rx..rx + rw {
            let [r, g, b, _] = img.get_pixel(x, y).0;
            let key = (((r as usize) >> 3) << 10) | (((g as usize) >> 3) << 5) | ((b as usize) >> 3);
            let c = counts[key] + 1;
            counts[key] = c;
            if c > best_cnt {
                best_cnt = c;
                best_key = key;
            }
        }
    }
    if best_cnt == 0 {
        return [0, 0, 0];
    }
    let (mut sr, mut sg, mut sb) = (0u64, 0u64, 0u64);
    for y in ry..ry + rh {
        for x in rx..rx + rw {
            let [r, g, b, _] = img.get_pixel(x, y).0;
            let key = (((r as usize) >> 3) << 10) | (((g as usize) >> 3) << 5) | ((b as usize) >> 3);
            if key == best_key {
                sr += r as u64;
                sg += g as u64;
                sb += b as u64;
            }
        }
    }
    let c = best_cnt as u64;
    [(sr / c) as u8, (sg / c) as u8, (sb / c) as u8]
}

fn extract_roi_mask(img: &RgbaImage, roi: [u32; 4], inset: u32) -> RoiMask {
    let [rx, ry, rw, rh] = clamp_roi_bounds(img.width(), img.height(), roi);
    let len = (rw as usize) * (rh as usize);
    if len == 0 {
        return RoiMask {
            rx,
            ry,
            rw,
            rh,
            fg: Vec::new(),
            static_border: Vec::new(),
            fg_count: 0,
        };
    }

    let bg = dominant_bg_rgb(img, rx, ry, rw, rh);
    let bg_luma = luma_u8([bg[0], bg[1], bg[2], 255]);
    let mut fg = vec![false; len];

    for dy in 0..rh {
        for dx in 0..rw {
            let p = img.get_pixel(rx + dx, ry + dy).0;
            let max_ch = (p[0] as i32 - bg[0] as i32)
                .abs()
                .max((p[1] as i32 - bg[1] as i32).abs())
                .max((p[2] as i32 - bg[2] as i32).abs());
            let dl = (luma_u8(p) - bg_luma).abs();
            if max_ch >= 45 || dl >= 0.14 {
                fg[(dy as usize) * (rw as usize) + (dx as usize)] = true;
            }
        }
    }

    // Identify continuous uniform static frame lines along the outer perimeter (`> 70%` coverage)
    let mut static_border = vec![false; len];
    let check_band = inset.clamp(1, 4);
    for dy in 0..rh {
        if dy < check_band || dy >= rh.saturating_sub(check_band) {
            let row_off = (dy as usize) * (rw as usize);
            let mut count = 0u32;
            let mut min_c = [255u8; 3];
            let mut max_c = [0u8; 3];
            for dx in 0..rw {
                if fg[row_off + dx as usize] {
                    count += 1;
                    let p = img.get_pixel(rx + dx, ry + dy).0;
                    for c in 0..3 {
                        min_c[c] = min_c[c].min(p[c]);
                        max_c[c] = max_c[c].max(p[c]);
                    }
                }
            }
            let uniform = (0..3).all(|c| max_c[c].saturating_sub(min_c[c]) <= 28);
            if rw >= 8 && (count as f32 / rw as f32) > 0.70 && uniform {
                for dx in 0..rw {
                    if fg[row_off + dx as usize] {
                        static_border[row_off + dx as usize] = true;
                    }
                }
            }
        }
    }
    for dx in 0..rw {
        if dx < check_band || dx >= rw.saturating_sub(check_band) {
            let mut count = 0u32;
            let mut min_c = [255u8; 3];
            let mut max_c = [0u8; 3];
            for dy in 0..rh {
                let idx = (dy as usize) * (rw as usize) + (dx as usize);
                if fg[idx] {
                    count += 1;
                    let p = img.get_pixel(rx + dx, ry + dy).0;
                    for c in 0..3 {
                        min_c[c] = min_c[c].min(p[c]);
                        max_c[c] = max_c[c].max(p[c]);
                    }
                }
            }
            let uniform = (0..3).all(|c| max_c[c].saturating_sub(min_c[c]) <= 28);
            if rh >= 8 && (count as f32 / rh as f32) > 0.70 && uniform {
                for dy in 0..rh {
                    let idx = (dy as usize) * (rw as usize) + (dx as usize);
                    if fg[idx] {
                        static_border[idx] = true;
                    }
                }
            }
        }
    }

    let fg_count = fg
        .iter()
        .zip(static_border.iter())
        .filter(|&(f, sb)| *f && !*sb)
        .count() as u64;

    RoiMask {
        rx,
        ry,
        rw,
        rh,
        fg,
        static_border,
        fg_count,
    }
}

fn detect_line_bands(mask: &RoiMask) -> Vec<(u32, u32)> {
    if mask.rw == 0 || mask.rh == 0 {
        return Vec::new();
    }
    let thresh = (mask.rw / 80).max(2);
    let mut row_has = vec![false; mask.rh as usize];
    for dy in 0..mask.rh {
        let mut cnt = 0u32;
        for dx in 0..mask.rw {
            if mask.is_active_fg(mask.rx + dx, mask.ry + dy) {
                cnt += 1;
            }
        }
        row_has[dy as usize] = cnt >= thresh;
    }

    // Bridge gaps <= 2 rows so diacritics stay attached to their glyph line
    let mut bridged = row_has.clone();
    let mut i = 0usize;
    while i < bridged.len() {
        if bridged[i] {
            for gap in 1..=2 {
                if i + gap + 1 < bridged.len() && bridged[i + gap + 1] {
                    for k in 1..=gap {
                        bridged[i + k] = true;
                    }
                }
            }
        }
        i += 1;
    }

    let mut bands = Vec::new();
    let mut start: Option<u32> = None;
    for (dy, &active) in bridged.iter().enumerate() {
        match (start, active) {
            (None, true) => start = Some(mask.ry + dy as u32),
            (Some(y0), false) => {
                let y1 = mask.ry + dy as u32 - 1;
                if y1 - y0 + 1 >= 4 {
                    bands.push((y0, y1));
                }
                start = None;
            }
            _ => {}
        }
    }
    if let Some(y0) = start {
        let y1 = mask.ry + mask.rh - 1;
        if y1 - y0 + 1 >= 4 {
            bands.push((y0, y1));
        }
    }
    bands
}

fn find_fg_components(mask: &RoiMask, min_w: u32, min_h: u32) -> Vec<(BBox, u64)> {
    let w = mask.rw as usize;
    let h = mask.rh as usize;
    let mut visited = vec![false; w * h];
    let mut queue = VecDeque::new();
    let mut comps = Vec::new();

    for sy in 0..h {
        for sx in 0..w {
            let idx = sy * w + sx;
            if visited[idx] || !mask.fg[idx] || mask.static_border[idx] {
                continue;
            }
            visited[idx] = true;
            queue.push_back((sx, sy));
            let mut min_x = sx;
            let mut max_x = sx;
            let mut min_y = sy;
            let mut max_y = sy;
            let mut count = 0u64;

            while let Some((x, y)) = queue.pop_front() {
                count += 1;
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);

                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = x as isize + dx;
                        let ny = y as isize + dy;
                        if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                            let nidx = (ny as usize) * w + (nx as usize);
                            if !visited[nidx] && mask.fg[nidx] && !mask.static_border[nidx] {
                                visited[nidx] = true;
                                queue.push_back((nx as usize, ny as usize));
                            }
                        }
                    }
                }
            }

            let bw = (max_x - min_x + 1) as u32;
            let bh = (max_y - min_y + 1) as u32;
            if bw >= min_w && bh >= min_h {
                comps.push((
                    BBox {
                        x: mask.rx + min_x as u32,
                        y: mask.ry + min_y as u32,
                        width: bw,
                        height: bh,
                    },
                    count,
                ));
            }
        }
    }

    comps
}

fn normalized_patch_16(img: &RgbaImage, bbox: BBox, bg: [u8; 3]) -> Vec<f32> {
    let crop = image::imageops::crop_imm(img, bbox.x, bbox.y, bbox.width, bbox.height).to_image();
    let resized = image::imageops::resize(&crop, 16, 16, image::imageops::FilterType::Triangle);
    let bg_l = luma_u8([bg[0], bg[1], bg[2], 255]);
    let mut patch = Vec::with_capacity(256);
    for y in 0..16 {
        for x in 0..16 {
            let l = luma_u8(resized.get_pixel(x, y).0);
            patch.push((l - bg_l).abs());
        }
    }
    patch
}

fn zncc(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let n = a.len() as f32;
    let ma = a.iter().sum::<f32>() / n;
    let mb = b.iter().sum::<f32>() / n;
    let mut num = 0.0f32;
    let mut da = 0.0f32;
    let mut db = 0.0f32;
    for (&va, &vb) in a.iter().zip(b.iter()) {
        let xa = va - ma;
        let xb = vb - mb;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
    }
    let denom = (da * db).sqrt();
    if denom < 1e-6 {
        0.0
    } else {
        num / denom
    }
}

fn extract_sheet_templates(sheet_paths: &[PathBuf]) -> Result<Vec<(f32, Vec<f32>)>> {
    let mut templates = Vec::new();
    for path in sheet_paths {
        if !path.is_file() {
            continue;
        }
        let buf = MmapRqaBuffer::open(path)?;
        let img = buffer_to_rgb_opaque(&buf);
        let mask = extract_roi_mask(&img, [0, 0, img.width(), img.height()], 0);
        let bg = dominant_bg_rgb(&img, 0, 0, img.width(), img.height());
        let comps = find_fg_components(&mask, 6, 6);
        for (bbox, count) in comps {
            if count < 12 {
                continue;
            }
            let aspect = bbox.width as f32 / bbox.height as f32;
            let patch = normalized_patch_16(&img, bbox, bg);
            templates.push((aspect, patch));
            if templates.len() >= 256 {
                return Ok(templates);
            }
        }
    }
    Ok(templates)
}

#[inline]
fn is_defringed_core_fg(
    img: &RgbaImage,
    mask: &RoiMask,
    x: u32,
    y: u32,
    bg_luma: f32,
    bg_chroma: u8,
) -> bool {
    if !mask.is_active_fg(x, y) {
        return false;
    }
    let p = img.get_pixel(x, y).0;
    let dl = (luma_u8(p) - bg_luma).abs();
    if dl < 0.28 {
        return false;
    }
    let chroma = p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]);
    if dl < 0.45
        && chroma > bg_chroma.saturating_add(45)
        && (dl * 255.0) < (chroma as f32) * 0.95
    {
        return false;
    }
    true
}

fn split_cjk_candidate_boxes(
    img: &RgbaImage,
    mask: &RoiMask,
    bbox: BBox,
    bg_luma: f32,
    bg_chroma: u8,
) -> Vec<BBox> {
    if bbox.width < 11 || bbox.height < 11 {
        return Vec::new();
    }
    let x_start = bbox.x + bbox.width / 4;
    let x_end = bbox.x + (bbox.width * 3) / 4;
    let mid_x = bbox.x + bbox.width / 2;
    let single_square = (bbox.width as f32 / bbox.height as f32) <= 1.28;
    let mut best_split_x: Option<u32> = None;
    let mut best_count = u32::MAX;
    let mut best_dist = u32::MAX;

    for x in x_start..x_end {
        let mut col_core = 0u32;
        let mut has_fringe = false;
        for y in bbox.y..bbox.y + bbox.height {
            if is_defringed_core_fg(img, mask, x, y, bg_luma, bg_chroma) {
                col_core += 1;
            } else if mask.is_active_fg(x, y) {
                has_fringe = true;
            }
        }
        let is_valley = if single_square {
            col_core == 0 && has_fringe
        } else {
            col_core <= 1
        };
        if is_valley {
            let dist = x.abs_diff(mid_x);
            if col_core < best_count || (col_core == best_count && dist < best_dist) {
                best_count = col_core;
                best_dist = dist;
                best_split_x = Some(x);
            }
        }
    }

    if let Some(sx) = best_split_x {
        let left_w = sx - bbox.x;
        let right_x = sx + 1;
        let right_w = (bbox.x + bbox.width).saturating_sub(right_x);
        let mut out = Vec::new();
        if left_w >= 11 {
            out.extend(split_cjk_candidate_boxes(
                img,
                mask,
                BBox {
                    x: bbox.x,
                    y: bbox.y,
                    width: left_w,
                    height: bbox.height,
                },
                bg_luma,
                bg_chroma,
            ));
        }
        if right_w >= 11 {
            out.extend(split_cjk_candidate_boxes(
                img,
                mask,
                BBox {
                    x: right_x,
                    y: bbox.y,
                    width: right_w,
                    height: bbox.height,
                },
                bg_luma,
                bg_chroma,
            ));
        }
        return out;
    }

    vec![bbox]
}

fn is_dense_cjk_2d_topology(
    img: &RgbaImage,
    mask: &RoiMask,
    bbox: BBox,
    bg_luma: f32,
    bg_chroma: u8,
) -> bool {
    const SAMPLE_FRACS: [f32; 5] = [0.18, 0.34, 0.50, 0.66, 0.82];
    let mut horiz_transitions = 0u32;
    let mut vert_transitions = 0u32;
    let mut horiz_three_stroke_rows = 0u32;
    let mut vert_three_stroke_cols = 0u32;

    for frac in SAMPLE_FRACS {
        let y = bbox.y + ((bbox.height as f32 * frac) as u32).min(bbox.height.saturating_sub(1));
        let mut prev_h = false;
        let mut row_trans = 0u32;
        for x in bbox.x..bbox.x + bbox.width {
            let cur = is_defringed_core_fg(img, mask, x, y, bg_luma, bg_chroma);
            if cur != prev_h {
                row_trans += 1;
                prev_h = cur;
            }
        }
        if prev_h {
            row_trans += 1;
        }
        horiz_transitions += row_trans;
        // >= 6 transitions = >= 3 distinct foreground strokes on this scanline (hollow Latin letters peak at 4)
        if row_trans >= 6 {
            horiz_three_stroke_rows += 1;
        }

        let x = bbox.x + ((bbox.width as f32 * frac) as u32).min(bbox.width.saturating_sub(1));
        let mut prev_v = false;
        let mut col_trans = 0u32;
        for y2 in bbox.y..bbox.y + bbox.height {
            let cur = is_defringed_core_fg(img, mask, x, y2, bg_luma, bg_chroma);
            if cur != prev_v {
                col_trans += 1;
                prev_v = cur;
            }
        }
        if prev_v {
            col_trans += 1;
        }
        vert_transitions += col_trans;
        if col_trans >= 6 {
            vert_three_stroke_cols += 1;
        }
    }

    horiz_three_stroke_rows >= 2
        && vert_three_stroke_cols >= 2
        && horiz_transitions >= 18
        && vert_transitions >= 18
        && (horiz_transitions + vert_transitions) >= 38
}

fn median_f32(vals: &mut [f32]) -> Option<f32> {
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        Some(vals[mid])
    } else {
        Some((vals[mid - 1] + vals[mid]) * 0.5)
    }
}

fn median_band_height(bands: &[(u32, u32)], top_k: Option<usize>) -> Option<f32> {
    if bands.is_empty() {
        return None;
    }
    let mut heights: Vec<f32> = bands.iter().map(|&(y0, y1)| (y1 - y0 + 1) as f32).collect();
    if let Some(k) = top_k
        && k > 0
        && heights.len() > k
    {
        heights.sort_by(|a, b| b.total_cmp(a));
        heights.truncate(k);
    }
    median_f32(&mut heights)
}

/// Drops floating HD diacritic/descender sliver bands (e.g. 4px accent row above a 24px text band).
fn filter_text_line_bands(bands: &[(u32, u32)]) -> Vec<(u32, u32)> {
    let max_h = bands
        .iter()
        .map(|&(y0, y1)| y1 - y0 + 1)
        .max()
        .unwrap_or(0);
    if max_h < 12 {
        return bands.to_vec();
    }
    let min_h = ((max_h as f32) * 0.55).floor() as u32;
    bands
        .iter()
        .copied()
        .filter(|&(y0, y1)| y1 - y0 + 1 >= min_h)
        .collect()
}

fn is_western_lang(target_lang: Option<&str>) -> bool {
    let Some(lang) = target_lang else {
        return false;
    };
    let lower = lang.trim().to_ascii_lowercase();
    ["pt", "en", "es", "fr", "de", "it"]
        .iter()
        .any(|p| lower == *p || lower.starts_with(&format!("{p}-")) || lower.starts_with(&format!("{p}_")))
}

fn char_similarity(a: &str, b: &str) -> f64 {
    let sa: Vec<char> = strip_control_tags(a)
        .chars()
        .filter(|c| !c.is_whitespace())
        .flat_map(char::to_lowercase)
        .collect();
    let sb: Vec<char> = strip_control_tags(b)
        .chars()
        .filter(|c| !c.is_whitespace())
        .flat_map(char::to_lowercase)
        .collect();
    if sa.is_empty() && sb.is_empty() {
        return 1.0;
    }
    let max_len = sa.len().max(sb.len());
    if max_len == 0 {
        return 1.0;
    }
    let mut prev: Vec<usize> = (0..=sb.len()).collect();
    let mut curr = vec![0usize; sb.len() + 1];
    for (i, ca) in sa.iter().enumerate() {
        curr[0] = i + 1;
        for (j, cb) in sb.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    let dist = prev[sb.len()];
    1.0 - (dist as f64 / max_len as f64)
}

fn ensure_error_map(error_map: &mut Vec<f32>, w: u32, h: u32) -> &mut [f32] {
    let len = (w as usize) * (h as usize);
    if error_map.len() < len {
        error_map.resize(len, 0.0);
    }
    error_map.as_mut_slice()
}

fn mark_bbox_in_error_map(error_map: &mut Vec<f32>, w: u32, h: u32, bbox: BBox, val: f32) {
    let em = ensure_error_map(error_map, w, h);
    let x0 = bbox.x.min(w);
    let y0 = bbox.y.min(h);
    let x1 = bbox.x.saturating_add(bbox.width).min(w);
    let y1 = bbox.y.saturating_add(bbox.height).min(h);
    for y in y0..y1 {
        for x in x0..x1 {
            if y == y0 || y + 1 == y1 || x == x0 || x + 1 == x1 {
                let idx = (y as usize) * (w as usize) + (x as usize);
                em[idx] = em[idx].max(val);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn push_l10n_finding(
    findings: &mut Vec<L10nFinding>,
    diagnostics: &mut Vec<PathBuf>,
    rule_id: &str,
    diag_ref_img: &RgbaImage,
    cur_img: &RgbaImage,
    error_map: &[f32],
    diag_dir: &Path,
    metric_value: f64,
    threshold: f64,
    offending_pixels: u64,
    worst_bbox: Option<BBox>,
    worst_box_id: Option<String>,
    reason: Option<String>,
    pass_message: impl Into<String>,
) -> Result<()> {
    let (w, h) = cur_img.dimensions();
    let passed = reason.is_none();
    let diag_png = if !passed {
        let p = diag_dir.join(format!("diag_{rule_id}.png"));
        let bbox = worst_bbox.unwrap_or(BBox { x: 0, y: 0, width: w, height: h });
        let expected_len = (w as usize) * (h as usize);
        if error_map.len() < expected_len {
            let fallback = vec![0.0f32; expected_len];
            write_diagnostic_2x2(diag_ref_img, cur_img, &fallback, bbox, &p)?;
        } else {
            write_diagnostic_2x2(diag_ref_img, cur_img, error_map, bbox, &p)?;
        }
        diagnostics.push(p.clone());
        Some(p)
    } else {
        None
    };

    findings.push(L10nFinding {
        rule_id: rule_id.to_string(),
        passed,
        severity: if passed { "info" } else { "error" }.to_string(),
        message: reason.unwrap_or_else(|| pass_message.into()),
        metric_value,
        threshold,
        offending_pixels,
        worst_bbox_px: worst_bbox,
        box_id: worst_box_id,
        diagnostic_png: diag_png,
    });
    Ok(())
}

fn resolve_boxes(
    l10n: &L10nSpec,
    prepared: &[PreparedEntryCompat],
    w: u32,
    h: u32,
) -> Vec<ResolvedBox> {
    if l10n.expected_boxes.is_empty() {
        return vec![ResolvedBox {
            box_id: "frame".to_string(),
            roi: [0, 0, w, h],
            border_inset_px: 0,
            expected_text: None,
            source_text: None,
            protected: false,
            box_w_px: 0.0,
            box_h_px: 0.0,
            role: None,
            platform_alpha_mode: None,
        }];
    }

    l10n.expected_boxes
        .iter()
        .enumerate()
        .map(|(i, eb)| {
            let matched = prepared.iter().find(|p| {
                let sc_ok = eb
                    .scene_id
                    .as_deref()
                    .is_none_or(|s| p.scene_id == s);
                let ln_ok = eb
                    .line_id
                    .as_deref()
                    .is_none_or(|l| p.line_id == l);
                sc_ok && ln_ok && (eb.scene_id.is_some() || eb.line_id.is_some())
            });
            let expected_text = eb.expected_text.clone().or_else(|| {
                matched.and_then(|m| m.resolved_expected_text(eb.page_index as usize))
            });
            let source_text = eb.source_text.clone().or_else(|| {
                matched
                    .filter(|m| !m.source.trim().is_empty())
                    .map(|m| m.source.clone())
            });
            let box_id = eb
                .box_id
                .clone()
                .or_else(|| {
                    match (eb.scene_id.as_deref(), eb.line_id.as_deref()) {
                        (Some(s), Some(l)) => Some(format!("{s}:{l}")),
                        (Some(s), None) => Some(s.to_string()),
                        (None, Some(l)) => Some(l.to_string()),
                        _ => None,
                    }
                })
                .unwrap_or_else(|| format!("box_{i}"));

            let roi = eb
                .roi
                .map(|r| clamp_roi_bounds(w, h, r))
                .unwrap_or([0, 0, w, h]);

            let has_roi = eb.roi.is_some();
            ResolvedBox {
                box_id,
                roi,
                border_inset_px: if has_roi { eb.border_inset_px } else { 0 },
                expected_text,
                source_text,
                protected: matched.is_some_and(|m| m.protected),
                box_w_px: if has_roi { matched.map_or(0.0, |m| m.box_w_px) } else { 0.0 },
                box_h_px: if has_roi { matched.map_or(0.0, |m| m.box_h_px) } else { 0.0 },
                role: eb.role.clone(),
                platform_alpha_mode: eb.platform_alpha_mode.clone(),
            }
        })
        .collect()
}

fn find_primary_buffer(manifest: &DumpManifest, base_dir: &Path) -> Result<(MmapRqaBuffer, Option<MmapRqaBuffer>, Option<MmapRqaBuffer>)> {
    let mut final_buf = None;
    let mut ui_buf = None;
    let mut postfx_buf = None;

    for frame in &manifest.frames {
        if final_buf.is_none()
            && let Some(p) = frame.buffers.resolve_semantic(RqaSemantic::Final, base_dir)
        {
            final_buf = Some(MmapRqaBuffer::open(&p)?);
        }
        if ui_buf.is_none()
            && let Some(p) = frame.buffers.resolve_semantic(RqaSemantic::UiPlane, base_dir)
        {
            ui_buf = Some(MmapRqaBuffer::open(&p)?);
        }
        if postfx_buf.is_none()
            && let Some(p) = frame
                .buffers
                .resolve_semantic(RqaSemantic::ScenePostFx, base_dir)
        {
            postfx_buf = Some(MmapRqaBuffer::open(&p)?);
        }
    }

    let primary = if let Some(b) = final_buf {
        b
    } else if let Some(b) = ui_buf.take() {
        b
    } else if let Some(b) = postfx_buf.take() {
        b
    } else {
        return Err(L10nError::MissingInput(
            "no Final, UiPlane, or ScenePostFx buffer found in manifest".into(),
        ));
    };

    Ok((primary, ui_buf, postfx_buf))
}

fn has_pt_br_diacritic(s: &str) -> bool {
    s.chars().any(|c| PT_BR_DIACRITICS.contains(&c))
}

fn audio_rms_window(audio: &AudioBuffer, time_ms: Option<u64>) -> f64 {
    let mono = audio.to_mono();
    if mono.is_empty() || audio.sample_rate == 0 {
        return 0.0;
    }
    let (start, end) = match time_ms {
        Some(t) => {
            let center = ((t as f64 / 1000.0) * audio.sample_rate as f64).round() as usize;
            let half = ((0.15 * audio.sample_rate as f64).round() as usize).max(1);
            (center.saturating_sub(half), (center + half).min(mono.len()))
        }
        None => (0, mono.len()),
    };
    if end <= start {
        return 0.0;
    }
    let slice = &mono[start..end];
    let sum_sq: f64 = slice.iter().map(|&s| (s as f64) * (s as f64)).sum();
    (sum_sq / slice.len() as f64).sqrt()
}

pub fn audit_manifest_l10n(
    manifest: &DumpManifest,
    base_dir: &Path,
    diag_dir: &Path,
) -> Result<L10nAuditReport> {
    let l10n = manifest
        .l10n
        .as_ref()
        .ok_or_else(|| L10nError::InvalidSpec("manifest has no 'l10n' section".into()))?;

    let (primary_buf, ui_buf_opt, postfx_buf_opt) = find_primary_buffer(manifest, base_dir)?;
    let audio_wav_path = manifest.resolve_audio_wav(base_dir);
    run_l10n_audit_core(
        l10n,
        base_dir,
        diag_dir,
        &primary_buf,
        ui_buf_opt.as_ref(),
        postfx_buf_opt.as_ref(),
        audio_wav_path.as_deref(),
    )
}

pub fn audit_image_l10n(input: &QuickL10nInput, diag_dir: &Path) -> Result<L10nAuditReport> {
    let primary_buf = MmapRqaBuffer::open(&input.image_path)?;
    // CLI/MCP paths in QuickL10nInput are relative to CWD, not image_path.parent().
    let base_dir = Path::new(".");

    let expected_boxes = if input.expected_text.is_some()
        || input.source_text.is_some()
        || input.roi.is_some()
        || input.role.is_some()
        || input.platform_alpha_mode.is_some()
        || input.scene_id.is_some()
        || input.line_id.is_some()
    {
        vec![ExpectedTextBox {
            box_id: None,
            scene_id: input.scene_id.clone(),
            line_id: input.line_id.clone(),
            page_index: input.page_index,
            expected_text: input.expected_text.clone(),
            source_text: input.source_text.clone(),
            roi: input.roi,
            border_inset_px: input.border_inset_px,
            role: input.role.clone(),
            platform_alpha_mode: input.platform_alpha_mode.clone(),
        }]
    } else {
        Vec::new()
    };

    let l10n = L10nSpec {
        target_lang: input.target_lang.clone(),
        source_lang: input.source_lang.clone(),
        prepared_json_path: input
            .prepared_json_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned()),
        report_json_path: None,
        font_atlas_path: input
            .font_atlas_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned()),
        font_widths_path: input
            .font_widths_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned()),
        source_glyph_sheets: input
            .source_glyph_sheets
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect(),
        reference_untranslated_path: input
            .reference_untranslated_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned()),
        fmv_manifest_path: input
            .fmv_manifest_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned()),
        audio_time_ms: input.audio_time_ms,
        allow_eastern_chars: input.allow_eastern_chars.clone(),
        enable_paddle_ocr: input.enable_paddle_ocr,
        ocr_models_dir: input
            .ocr_models_dir
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned()),
        expected_boxes,
    };

    run_l10n_audit_core(
        &l10n,
        base_dir,
        diag_dir,
        &primary_buf,
        None,
        None,
        input.audio_wav_path.as_deref(),
    )
}

fn run_l10n_audit_core(
    l10n: &L10nSpec,
    base_dir: &Path,
    diag_dir: &Path,
    primary_buf: &MmapRqaBuffer,
    ui_buf_opt: Option<&MmapRqaBuffer>,
    postfx_buf_opt: Option<&MmapRqaBuffer>,
    audio_wav_path: Option<&Path>,
) -> Result<L10nAuditReport> {
    let cur_img = buffer_to_rgb_opaque(primary_buf);
    let mut primary_raw_cache: Option<RgbaImage> = None;
    let (w, h) = cur_img.dimensions();
    let normalize_to_cur = |img: RgbaImage| -> RgbaImage {
        if img.dimensions() == (w, h) {
            img
        } else {
            image::imageops::resize(&img, w, h, image::imageops::FilterType::Nearest)
        }
    };
    let ui_raw = ui_buf_opt.map(|b| normalize_to_cur(buffer_to_rgba_preserve_alpha(b)));
    let postfx_img = postfx_buf_opt.map(|b| normalize_to_cur(buffer_to_rgb_opaque(b)));

    let scale_factor = if primary_buf.header().scale_factor > 0.05 {
        primary_buf.header().scale_factor
    } else {
        1.0
    };

    let prepared = match l10n.resolve_prepared_json(base_dir) {
        Some(p) => load_prepared_entries(&p)?,
        None => Vec::new(),
    };
    let font_metrics = match l10n.resolve_font_widths(base_dir) {
        Some(p) => Some(load_font_metrics(&p)?),
        None => None,
    };
    let ref_untranslated_img = match l10n.resolve_reference_untranslated(base_dir) {
        Some(p) => {
            let b = MmapRqaBuffer::open(&p)?;
            Some(normalize_to_cur(buffer_to_rgb_opaque(&b)))
        }
        None => None,
    };
    let sheet_paths = l10n.resolve_source_glyph_sheets(base_dir);
    let sheet_templates = extract_sheet_templates(&sheet_paths)?;
    let fmv_cues = match l10n.resolve_fmv_manifest(base_dir) {
        Some(p) => load_fmv_cues(&p)?,
        None => Vec::new(),
    };
    let audio_buf = match audio_wav_path {
        Some(p) if p.is_file() => Some(read_wav_f32(p)?),
        _ => None,
    };

    let models_dir_override = l10n.resolve_ocr_models_dir(base_dir);
    let paddle_status = probe_paddle_dynamic(models_dir_override.as_deref());
    let mut ocr_engine = if l10n.enable_paddle_ocr && paddle_status.ready {
        PaddleDynamicEngine::try_load(models_dir_override.as_deref())
    } else {
        None
    };

    let boxes = resolve_boxes(l10n, &prepared, w, h);
    let masks: Vec<RoiMask> = boxes
        .par_iter()
        .map(|b| extract_roi_mask(&cur_img, b.roi, b.border_inset_px))
        .collect();

    // Run OCR per box if enabled and ready
    let mut box_ocr: Vec<Vec<OcrTextResult>> = vec![Vec::new(); boxes.len()];
    if let Some(ref mut engine) = ocr_engine {
        let src_lang = l10n.source_lang.as_deref();
        for (i, b) in boxes.iter().enumerate() {
            if let Ok(res) = engine.recognize_image_for_lang(&cur_img, Some(b.roi), src_lang) {
                box_ocr[i] = res;
            }
        }
    }

    let diag_ref_img = ref_untranslated_img.as_ref().unwrap_or(&cur_img);
    let mut findings = Vec::with_capacity(7);
    let mut diagnostics = Vec::new();

    // --- Rule 1: L10N_UNTRANSLATED_SOURCE ---
    {
        let mut error_map: Vec<f32> = Vec::new();
        let mut offending_pixels = 0u64;
        let mut max_metric = 0.0f64;
        let mut worst_bbox: Option<BBox> = None;
        let mut worst_box_id: Option<String> = None;
        let mut reason: Option<String> = None;

        for (i, b) in boxes.iter().enumerate() {
            if b.protected {
                continue;
            }
            let mask = &masks[i];

            // (a) Untranslated reference frame comparison
            if let Some(ref ref_img) = ref_untranslated_img {
                let differs_from_source = match (&b.expected_text, &b.source_text) {
                    (Some(e), Some(s)) => strip_control_tags(e).trim() != strip_control_tags(s).trim(),
                    (Some(e), None) => !e.trim().is_empty(),
                    _ => true,
                };
                if differs_from_source {
                    let ref_mask = extract_roi_mask(ref_img, b.roi, b.border_inset_px);
                    if ref_mask.fg_count >= 24 && mask.fg_count >= 24 {
                        let mut inter = 0u64;
                        let mut union = 0u64;
                        for dy in 0..mask.rh {
                            for dx in 0..mask.rw {
                                let x = mask.rx + dx;
                                let y = mask.ry + dy;
                                let a = mask.is_active_fg(x, y);
                                let c = ref_mask.is_active_fg(x, y);
                                if a && c {
                                    inter += 1;
                                }
                                if a || c {
                                    union += 1;
                                }
                            }
                        }
                        let iou = if union > 0 {
                            inter as f64 / union as f64
                        } else {
                            0.0
                        };
                        if iou >= 0.90 {
                            let em = ensure_error_map(&mut error_map, w, h);
                            for dy in 0..mask.rh {
                                for dx in 0..mask.rw {
                                    let x = mask.rx + dx;
                                    let y = mask.ry + dy;
                                    if mask.is_active_fg(x, y) && ref_mask.is_active_fg(x, y) {
                                        em[(y as usize) * (w as usize) + (x as usize)] = 1.0;
                                    }
                                }
                            }
                            offending_pixels += inter;
                            if iou > max_metric {
                                max_metric = iou;
                                worst_bbox = Some(BBox {
                                    x: mask.rx,
                                    y: mask.ry,
                                    width: mask.rw,
                                    height: mask.rh,
                                });
                                worst_box_id = Some(b.box_id.clone());
                                reason = Some(format!(
                                    "box '{}' matches untranslated reference (IoU {:.3} >= 0.90)",
                                    b.box_id, iou
                                ));
                            }
                        }
                    }
                }
            }

            // (b) PaddleOCR / CLI fallback
            for ocr in &box_ocr[i] {
                let eastern = find_untranslated_eastern_chars(&ocr.text, &l10n.allow_eastern_chars);
                if !eastern.is_empty() {
                    mark_bbox_in_error_map(&mut error_map, w, h, ocr.bbox, 1.0);
                    offending_pixels += (ocr.bbox.width as u64) * (ocr.bbox.height as u64);
                    if 1.0 > max_metric {
                        max_metric = 1.0;
                    }
                    worst_bbox.get_or_insert(ocr.bbox);
                    worst_box_id.get_or_insert_with(|| b.box_id.clone());
                    let sample: String = eastern.iter().take(6).collect();
                    reason.get_or_insert_with(|| {
                        format!("OCR detected untranslated eastern chars '{sample}' in '{}'", b.box_id)
                    });
                } else if let (Some(src), Some(exp)) = (&b.source_text, &b.expected_text)
                    && strip_control_tags(src).trim() != strip_control_tags(exp).trim()
                    && src.chars().count() >= 4
                {
                    let sim = char_similarity(&ocr.text, src);
                    if sim >= 0.88 {
                        mark_bbox_in_error_map(&mut error_map, w, h, ocr.bbox, 1.0);
                        offending_pixels += (ocr.bbox.width as u64) * (ocr.bbox.height as u64);
                        if sim > max_metric {
                            max_metric = sim;
                        }
                        worst_bbox.get_or_insert(ocr.bbox);
                        worst_box_id.get_or_insert_with(|| b.box_id.clone());
                        reason.get_or_insert_with(|| {
                            format!("OCR text '{}' matches source '{}' (sim {:.2})", ocr.text, src, sim)
                        });
                    }
                }
            }

            // (c) source_glyph_sheets NCC + dense CJK stroke topology
            if !sheet_templates.is_empty() || is_western_lang(l10n.target_lang.as_deref()) {
                let bg = dominant_bg_rgb(&cur_img, mask.rx, mask.ry, mask.rw, mask.rh);
                let bg_luma = luma_u8([bg[0], bg[1], bg[2], 255]);
                let bg_chroma = bg[0].max(bg[1]).max(bg[2]) - bg[0].min(bg[1]).min(bg[2]);
                let comps = find_fg_components(mask, 6, 6);
                let mut dense_cjk_comps = 0u32;
                let mut dense_bbox: Option<BBox> = None;

                for (bbox, count) in &comps {
                    if !sheet_templates.is_empty() && *count >= 12 {
                        let aspect = bbox.width as f32 / bbox.height as f32;
                        let patch = normalized_patch_16(&cur_img, *bbox, bg);
                        for (t_asp, t_patch) in &sheet_templates {
                            let ratio = aspect.max(*t_asp) / aspect.min(*t_asp).max(0.01);
                            if ratio <= 1.35 {
                                let corr = zncc(&patch, t_patch);
                                if corr >= 0.88 {
                                    mark_bbox_in_error_map(&mut error_map, w, h, *bbox, 1.0);
                                    offending_pixels += *count;
                                    if (corr as f64) > max_metric {
                                        max_metric = corr as f64;
                                        worst_bbox = Some(*bbox);
                                        worst_box_id = Some(b.box_id.clone());
                                        reason = Some(format!(
                                            "glyph in '{}' matched source_glyph_sheets (NCC {:.3} >= 0.88)",
                                            b.box_id, corr
                                        ));
                                    }
                                    break;
                                }
                            }
                        }
                    }

                    if is_western_lang(l10n.target_lang.as_deref())
                        && bbox.width >= 11
                        && bbox.height >= 11
                    {
                        let sub_boxes =
                            split_cjk_candidate_boxes(&cur_img, mask, *bbox, bg_luma, bg_chroma);
                        for sub in sub_boxes {
                            let aspect = sub.width as f32 / sub.height as f32;
                            if !(0.78..=1.28).contains(&aspect) {
                                continue;
                            }
                            let mut sub_fg_count = 0u64;
                            for y in sub.y..sub.y + sub.height {
                                for x in sub.x..sub.x + sub.width {
                                    if mask.is_active_fg(x, y) {
                                        sub_fg_count += 1;
                                    }
                                }
                            }
                            let fill = sub_fg_count as f32 / (sub.width * sub.height) as f32;
                            if (0.25..=0.75).contains(&fill)
                                && is_dense_cjk_2d_topology(&cur_img, mask, sub, bg_luma, bg_chroma)
                            {
                                dense_cjk_comps += 1;
                                dense_bbox.get_or_insert(sub);
                            }
                        }
                    }
                }

                if dense_cjk_comps >= 2
                    && let Some(db) = dense_bbox
                {
                    mark_bbox_in_error_map(&mut error_map, w, h, db, 0.9);
                    offending_pixels += (db.width as u64) * (db.height as u64);
                    if max_metric < 0.90 {
                        max_metric = 0.90;
                    }
                    worst_bbox.get_or_insert(db);
                    worst_box_id.get_or_insert_with(|| b.box_id.clone());
                    reason.get_or_insert_with(|| {
                        format!(
                            "detected {dense_cjk_comps} dense square CJK-topology glyph blocks in western target '{}'",
                            b.box_id
                        )
                    });
                }
            }
        }

        push_l10n_finding(
            &mut findings,
            &mut diagnostics,
            "L10N_UNTRANSLATED_SOURCE",
            diag_ref_img,
            &cur_img,
            &error_map,
            diag_dir,
            max_metric,
            0.90,
            offending_pixels,
            worst_bbox,
            worst_box_id,
            reason,
            "No untranslated source text or glyphs detected",
        )?;
    }

    // --- Rule 2: L10N_EXPECTED_TEXT_MISMATCH ---
    {
        let mut error_map: Vec<f32> = Vec::new();
        let mut offending_pixels = 0u64;
        let mut worst_ratio = 1.0f64;
        let mut worst_bbox: Option<BBox> = None;
        let mut worst_box_id: Option<String> = None;
        let mut reason: Option<String> = None;

        for (i, b) in boxes.iter().enumerate() {
            let expected_lines = expected_lines_from_text(b.expected_text.as_deref());
            let char_count: usize = expected_lines
                .iter()
                .map(|l| l.chars().filter(|c| !c.is_whitespace()).count())
                .sum();
            if char_count < 5 {
                continue;
            }

            let mask = &masks[i];
            let bands = filter_text_line_bands(&detect_line_bands(mask));
            let mut observed_total_span = 0u32;
            for &(y0, y1) in &bands {
                let mut min_x = u32::MAX;
                let mut max_x = 0u32;
                for y in y0..=y1 {
                    for dx in 0..mask.rw {
                        let x = mask.rx + dx;
                        if mask.is_active_fg(x, y) {
                            min_x = min_x.min(x);
                            max_x = max_x.max(x);
                        }
                    }
                }
                if max_x >= min_x {
                    observed_total_span += max_x - min_x + 1;
                }
            }

            let fallback_char_w = median_band_height(&bands, Some(expected_lines.len()))
                .map(|bh| ((bh / scale_factor) * 0.45).clamp(7.0, 36.0))
                .unwrap_or(7.0);
            let fallback_ws_w = fallback_char_w * 0.5;
            let expected_total_px: f32 = expected_lines
                .iter()
                .map(|line| match &font_metrics {
                    Some(fm) => fm.measure_line_px(line),
                    None => {
                        let non_ws = line.chars().filter(|c| !c.is_whitespace()).count() as f32;
                        let ws = line.chars().filter(|c| c.is_whitespace()).count() as f32;
                        non_ws * fallback_char_w + ws * fallback_ws_w
                    }
                })
                .sum();

            let width_ratio = if expected_total_px > 0.0 {
                (observed_total_span as f32 / scale_factor) as f64 / expected_total_px as f64
            } else {
                1.0
            };

            let line_mismatch = (expected_lines.len() >= 2 && bands.len() <= 1)
                || (bands.len() > expected_lines.len() + 1);
            let truncated_width = expected_total_px > 0.0 && width_ratio < 0.45;

            let mut ocr_mismatch_sim: Option<f64> = None;
            if !box_ocr[i].is_empty() {
                let confident: Vec<&OcrTextResult> = box_ocr[i]
                    .iter()
                    .filter(|r| r.confidence >= 0.80 && find_untranslated_eastern_chars(&r.text, &[]).is_empty())
                    .collect();
                if !confident.is_empty() {
                    let joined_ocr = confident
                        .iter()
                        .map(|r| r.text.as_str())
                        .collect::<Vec<_>>()
                        .join(" ");
                    let joined_exp = expected_lines.join(" ");
                    let sim = char_similarity(&joined_ocr, &joined_exp);
                    if sim < 0.35 {
                        ocr_mismatch_sim = Some(sim);
                    }
                }
            }

            if line_mismatch || truncated_width || ocr_mismatch_sim.is_some() {
                let bx = BBox {
                    x: mask.rx,
                    y: mask.ry,
                    width: mask.rw,
                    height: mask.rh,
                };
                mark_bbox_in_error_map(&mut error_map, w, h, bx, 1.0);
                offending_pixels += mask.fg_count.max(16);
                let metric = ocr_mismatch_sim.unwrap_or(width_ratio);
                if metric < worst_ratio || worst_box_id.is_none() {
                    worst_ratio = metric;
                    worst_bbox = Some(bx);
                    worst_box_id = Some(b.box_id.clone());
                    reason = Some(if let Some(sim) = ocr_mismatch_sim {
                        format!(
                            "box '{}' OCR text diverged from expected_text (similarity {:.2} < 0.35)",
                            b.box_id, sim
                        )
                    } else if line_mismatch {
                        format!(
                            "box '{}' line count mismatch: observed {} vs expected {}",
                            b.box_id,
                            bands.len(),
                            expected_lines.len()
                        )
                    } else {
                        format!(
                            "box '{}' width truncated: observed {:.1}px vs expected {:.1}px (ratio {:.2} < 0.45)",
                            b.box_id,
                            observed_total_span as f32 / scale_factor,
                            expected_total_px,
                            width_ratio
                        )
                    });
                }
            }
        }

        push_l10n_finding(
            &mut findings,
            &mut diagnostics,
            "L10N_EXPECTED_TEXT_MISMATCH",
            diag_ref_img,
            &cur_img,
            &error_map,
            diag_dir,
            worst_ratio,
            0.45,
            offending_pixels,
            worst_bbox,
            worst_box_id,
            reason,
            "Rendered text line counts and spans match expectation",
        )?;
    }

    // --- Rule 3: L10N_BOX_OVERFLOW_CLIP ---
    {
        let mut error_map: Vec<f32> = Vec::new();
        let mut offending_pixels = 0u64;
        let mut worst_bbox: Option<BBox> = None;
        let mut worst_box_id: Option<String> = None;
        let mut reason: Option<String> = None;

        for (i, b) in boxes.iter().enumerate() {
            let mask = &masks[i];
            if mask.rw == 0 || mask.rh == 0 {
                continue;
            }
            let inset = b.border_inset_px;
            let max_w_lim = if b.box_w_px > 0.0 {
                Some(mask.rx + (b.box_w_px * scale_factor).round() as u32)
            } else {
                None
            };
            let max_h_lim = if b.box_h_px > 0.0 {
                Some(mask.ry + (b.box_h_px * scale_factor).round() as u32)
            } else {
                None
            };
            if inset == 0 && max_w_lim.is_none() && max_h_lim.is_none() {
                continue;
            }

            let mut box_over = 0u64;
            let mut min_ox = u32::MAX;
            let mut min_oy = u32::MAX;
            let mut max_ox = 0u32;
            let mut max_oy = 0u32;

            for dy in 0..mask.rh {
                for dx in 0..mask.rw {
                    let x = mask.rx + dx;
                    let y = mask.ry + dy;
                    if !mask.is_active_fg(x, y) {
                        continue;
                    }
                    let in_ring = inset > 0
                        && (dx < inset
                            || dx >= mask.rw.saturating_sub(inset)
                            || dy < inset
                            || dy >= mask.rh.saturating_sub(inset));
                    let past_prepared = max_w_lim.is_some_and(|lx| x >= lx)
                        || max_h_lim.is_some_and(|ly| y >= ly);
                    if in_ring || past_prepared {
                        box_over += 1;
                        min_ox = min_ox.min(x);
                        min_oy = min_oy.min(y);
                        max_ox = max_ox.max(x);
                        max_oy = max_oy.max(y);
                    }
                }
            }

            if box_over >= 4 {
                let em = ensure_error_map(&mut error_map, w, h);
                for dy in 0..mask.rh {
                    for dx in 0..mask.rw {
                        let x = mask.rx + dx;
                        let y = mask.ry + dy;
                        if !mask.is_active_fg(x, y) {
                            continue;
                        }
                        let in_ring = inset > 0
                            && (dx < inset
                                || dx >= mask.rw.saturating_sub(inset)
                                || dy < inset
                                || dy >= mask.rh.saturating_sub(inset));
                        let past_prepared = max_w_lim.is_some_and(|lx| x >= lx)
                            || max_h_lim.is_some_and(|ly| y >= ly);
                        if in_ring || past_prepared {
                            em[(y as usize) * (w as usize) + (x as usize)] = 1.0;
                        }
                    }
                }
                offending_pixels += box_over;
                if worst_box_id.is_none() {
                    worst_bbox = Some(BBox::from_min_max(min_ox, min_oy, max_ox, max_oy));
                    worst_box_id = Some(b.box_id.clone());
                    reason = Some(format!(
                        "box '{}' has {box_over} glyph pixels invading border/overflow margin",
                        b.box_id
                    ));
                }
            }
        }

        push_l10n_finding(
            &mut findings,
            &mut diagnostics,
            "L10N_BOX_OVERFLOW_CLIP",
            diag_ref_img,
            &cur_img,
            &error_map,
            diag_dir,
            offending_pixels as f64,
            4.0,
            offending_pixels,
            worst_bbox,
            worst_box_id,
            reason,
            "All glyphs fit cleanly inside box margins",
        )?;
    }

    // --- Rule 4: L10N_MOJIBAKE_GARBLED_GLYPH ---
    {
        let mut error_map: Vec<f32> = Vec::new();
        let mut offending_pixels = 0u64;
        let mut max_metric = 0.0f64;
        let mut worst_bbox: Option<BBox> = None;
        let mut worst_box_id: Option<String> = None;
        let mut reason: Option<String> = None;

        for (i, b) in boxes.iter().enumerate() {
            let mask = &masks[i];
            let bands = filter_text_line_bands(&detect_line_bands(mask));

            // (a) Solid tofu blocks (w >= 5, h >= 7, max_dim <= 64, aspect 0.45..=1.35, fill >= 0.88)
            let min_tofu_h = median_band_height(&bands, None)
                .map(|bh| ((bh * 0.55).floor() as u32).max(7))
                .unwrap_or(7);
            for (bbox, count) in find_fg_components(mask, 5, 7) {
                if bbox.width <= 64 && bbox.height <= 64 && bbox.height >= min_tofu_h {
                    let aspect = bbox.width as f64 / bbox.height as f64;
                    if !(0.45..=1.35).contains(&aspect) {
                        continue;
                    }
                    let fill = count as f64 / (bbox.width as f64 * bbox.height as f64);
                    if fill >= 0.88 {
                        mark_bbox_in_error_map(&mut error_map, w, h, bbox, 1.0);
                        offending_pixels += count;
                        if fill > max_metric {
                            max_metric = fill;
                        }
                        worst_bbox.get_or_insert(bbox);
                        worst_box_id.get_or_insert_with(|| b.box_id.clone());
                        reason.get_or_insert_with(|| {
                            format!(
                                "solid tofu block ({}x{}, fill {:.2}) in '{}'",
                                bbox.width, bbox.height, fill, b.box_id
                            )
                        });
                    }
                }
            }

            // (b) 1/2/4bpp checkerboard / tile garble inside active text bands
            for &(by0, by1) in &bands {
                let mut y = by0;
                while y + 8 <= by1 + 1 {
                    let mut x = mask.rx;
                    while x + 8 <= mask.rx + mask.rw {
                        let mut fg_in_cell = 0u32;
                        let mut transitions = 0u32;
                        let mut total_pairs = 0u32;
                        for cy in y..y + 8 {
                            for cx in x..x + 8 {
                                if mask.is_active_fg(cx, cy) {
                                    fg_in_cell += 1;
                                }
                                let l = luma_u8(cur_img.get_pixel(cx, cy).0);
                                if cx + 1 < x + 8 {
                                    total_pairs += 1;
                                    if (l - luma_u8(cur_img.get_pixel(cx + 1, cy).0)).abs() >= 0.25 {
                                        transitions += 1;
                                    }
                                }
                                if cy + 1 < y + 8 {
                                    total_pairs += 1;
                                    if (l - luma_u8(cur_img.get_pixel(cx, cy + 1).0)).abs() >= 0.25 {
                                        transitions += 1;
                                    }
                                }
                            }
                        }
                        if fg_in_cell >= 12 && total_pairs > 0 {
                            let xor_rate = transitions as f64 / total_pairs as f64;
                            if xor_rate > 0.62 {
                                let cell_box = BBox {
                                    x,
                                    y,
                                    width: 8,
                                    height: 8,
                                };
                                mark_bbox_in_error_map(&mut error_map, w, h, cell_box, 1.0);
                                offending_pixels += fg_in_cell as u64;
                                if xor_rate > max_metric {
                                    max_metric = xor_rate;
                                }
                                worst_bbox.get_or_insert(cell_box);
                                worst_box_id.get_or_insert_with(|| b.box_id.clone());
                                reason.get_or_insert_with(|| {
                                    format!(
                                        "checkerboard tile garble (XOR rate {:.2} > 0.62) in '{}'",
                                        xor_rate, b.box_id
                                    )
                                });
                            }
                        }
                        x += 4;
                    }
                    y += 4;
                }
            }

            // (c) Swallowed diacritic gap inside word spans
            if let Some(ref exp) = b.expected_text
                && has_pt_br_diacritic(exp)
                && !exp.contains("  ")
            {
                let metrics_gap_thresh = font_metrics.as_ref().map(|fm| {
                    let space_px = fm.effective_space_px() * scale_factor;
                    (space_px * 2.6).max(10.0 * scale_factor).round() as u32
                });

                for &(by0, by1) in &bands {
                    let mut col_fg = vec![false; mask.rw as usize];
                    for dx in 0..mask.rw {
                        let x = mask.rx + dx;
                        for y in by0..=by1 {
                            if mask.is_active_fg(x, y) {
                                col_fg[dx as usize] = true;
                                break;
                            }
                        }
                    }
                    let first_fg = col_fg.iter().position(|&v| v);
                    let last_fg = col_fg.iter().rposition(|&v| v);
                    if let (Some(c0), Some(c1)) = (first_fg, last_fg) {
                        let mut gaps: Vec<(usize, u32)> = Vec::new();
                        let mut run_start: Option<usize> = None;
                        for (c, &is_fg) in col_fg.iter().enumerate().take(c1 + 1).skip(c0) {
                            if !is_fg {
                                run_start.get_or_insert(c);
                            } else if let Some(gs) = run_start.take() {
                                gaps.push((gs, (c - gs) as u32));
                            }
                        }

                        let band_h = (by1 - by0 + 1) as f32;
                        let gap_thresh = match metrics_gap_thresh {
                            Some(t) => t,
                            None => {
                                let min_word = (band_h * 0.22).max(3.0 * scale_factor);
                                let max_word = band_h * 0.90;
                                let mut word_gaps: Vec<f32> = gaps
                                    .iter()
                                    .map(|&(_, gw)| gw as f32)
                                    .filter(|&gw| gw >= min_word && gw <= max_word)
                                    .collect();
                                let height_floor = (band_h * 1.05).max(10.0 * scale_factor);
                                if word_gaps.len() >= 2
                                    && let Some(med_wg) = median_f32(&mut word_gaps)
                                {
                                    (med_wg * 2.4)
                                        .max(band_h * 0.85)
                                        .max(10.0 * scale_factor)
                                        .round() as u32
                                } else {
                                    height_floor.round() as u32
                                }
                            }
                        };

                        for (gs, gap_w) in gaps {
                            if gap_w > gap_thresh {
                                let gb = BBox {
                                    x: mask.rx + gs as u32,
                                    y: by0,
                                    width: gap_w,
                                    height: by1 - by0 + 1,
                                };
                                mark_bbox_in_error_map(&mut error_map, w, h, gb, 0.85);
                                offending_pixels += (gap_w as u64) * ((by1 - by0 + 1) as u64);
                                max_metric = max_metric.max(gap_w as f64);
                                worst_bbox.get_or_insert(gb);
                                worst_box_id.get_or_insert_with(|| b.box_id.clone());
                                reason.get_or_insert_with(|| {
                                    format!(
                                        "anomalous swallowed-glyph gap ({gap_w}px > {gap_thresh}px) in PT-BR text '{}'",
                                        b.box_id
                                    )
                                });
                            }
                        }
                    }
                }
            }

            // (d) Leaked control tags via OCR
            for ocr in &box_ocr[i] {
                let upper = ocr.text.to_ascii_uppercase();
                let leaked = ["{COLOR", "<VAR", "[RAW:", "%S", "%D", "\\N"]
                    .iter()
                    .find(|tok| upper.contains(*tok));
                if let Some(tok) = leaked {
                    mark_bbox_in_error_map(&mut error_map, w, h, ocr.bbox, 1.0);
                    offending_pixels += (ocr.bbox.width as u64) * (ocr.bbox.height as u64);
                    max_metric = 1.0;
                    worst_bbox.get_or_insert(ocr.bbox);
                    worst_box_id.get_or_insert_with(|| b.box_id.clone());
                    reason.get_or_insert_with(|| {
                        format!("OCR detected leaked control token '{tok}' in '{}'", b.box_id)
                    });
                }
            }
        }

        push_l10n_finding(
            &mut findings,
            &mut diagnostics,
            "L10N_MOJIBAKE_GARBLED_GLYPH",
            diag_ref_img,
            &cur_img,
            &error_map,
            diag_dir,
            max_metric,
            0.62,
            offending_pixels,
            worst_bbox,
            worst_box_id,
            reason,
            "No tofu, garbled tiles, missing-diacritic gaps, or leaked tags",
        )?;
    }

    // --- Rule 5: L10N_LINE_OVERLAP_EMPTY ---
    {
        let mut error_map: Vec<f32> = Vec::new();
        let mut offending_pixels = 0u64;
        let mut max_metric = 0.0f64;
        let mut worst_bbox: Option<BBox> = None;
        let mut worst_box_id: Option<String> = None;
        let mut reason: Option<String> = None;

        let cell_h = font_metrics
            .as_ref()
            .map_or(12.0, FontMetricsCompat::effective_cell_h)
            * scale_factor;

        for (i, b) in boxes.iter().enumerate() {
            let expected_lines = expected_lines_from_text(b.expected_text.as_deref());
            let has_visible_expected = expected_lines
                .iter()
                .any(|l| l.chars().any(|c| !c.is_whitespace()));
            if !has_visible_expected {
                continue;
            }

            let mask = &masks[i];
            let area = (mask.rw as u64) * (mask.rh as u64);
            let fg_ratio = if area > 0 {
                mask.fg_count as f64 / area as f64
            } else {
                0.0
            };

            if mask.fg_count < 12 || fg_ratio < 0.002 {
                let bx = BBox {
                    x: mask.rx,
                    y: mask.ry,
                    width: mask.rw,
                    height: mask.rh,
                };
                mark_bbox_in_error_map(&mut error_map, w, h, bx, 1.0);
                offending_pixels += area.max(1);
                worst_bbox.get_or_insert(bx);
                worst_box_id.get_or_insert_with(|| b.box_id.clone());
                reason.get_or_insert_with(|| {
                    format!(
                        "empty text box '{}' (fg_pixels={}, ratio={:.4})",
                        b.box_id, mask.fg_count, fg_ratio
                    )
                });
                continue;
            }

            if expected_lines.len() >= 2 && mask.rh > 0 {
                let bands = filter_text_line_bands(&detect_line_bands(mask));
                let mut row_fg = vec![0u32; mask.rh as usize];
                for dy in 0..mask.rh {
                    let y = mask.ry + dy;
                    let mut cnt = 0u32;
                    for dx in 0..mask.rw {
                        if mask.is_active_fg(mask.rx + dx, y) {
                            cnt += 1;
                        }
                    }
                    row_fg[dy as usize] = cnt;
                }
                let peak = row_fg.iter().copied().max().unwrap_or(0);
                if peak > 0 {
                    // When font_metrics is absent and lines are cleanly separated into >= expected bands,
                    // adapt cell_h to observed band height so HD/HTML text never false-positives on 12px PS1 defaults.
                    let effective_cell_h = if font_metrics.is_some() {
                        cell_h
                    } else if bands.len() >= expected_lines.len() {
                        median_band_height(&bands, Some(expected_lines.len()))
                            .map_or(cell_h, |mh| mh.max(cell_h))
                    } else {
                        cell_h
                    };
                    let valley_thresh = 0.15 * peak as f32;
                    let overlap_limit = (1.75 * effective_cell_h).round() as u32;
                    let mut run_start: Option<u32> = None;
                    for (dy, &cnt) in row_fg.iter().enumerate() {
                        if (cnt as f32) > valley_thresh {
                            run_start.get_or_insert(dy as u32);
                        } else if let Some(rs) = run_start.take() {
                            let run_h = dy as u32 - rs;
                            if run_h >= overlap_limit {
                                let ob = BBox {
                                    x: mask.rx,
                                    y: mask.ry + rs,
                                    width: mask.rw,
                                    height: run_h,
                                };
                                mark_bbox_in_error_map(&mut error_map, w, h, ob, 1.0);
                                offending_pixels += (mask.rw as u64) * (run_h as u64);
                                max_metric = max_metric.max(run_h as f64 / effective_cell_h as f64);
                                worst_bbox.get_or_insert(ob);
                                worst_box_id.get_or_insert_with(|| b.box_id.clone());
                                reason.get_or_insert_with(|| {
                                    format!(
                                        "vertical line overlap in '{}' (continuous run {run_h}px >= 1.75*cell_h {:.1}px)",
                                        b.box_id, overlap_limit
                                    )
                                });
                            }
                        }
                    }
                    if let Some(rs) = run_start {
                        let run_h = mask.rh - rs;
                        if run_h >= overlap_limit {
                            let ob = BBox {
                                x: mask.rx,
                                y: mask.ry + rs,
                                width: mask.rw,
                                height: run_h,
                            };
                            mark_bbox_in_error_map(&mut error_map, w, h, ob, 1.0);
                            offending_pixels += (mask.rw as u64) * (run_h as u64);
                            max_metric = max_metric.max(run_h as f64 / effective_cell_h as f64);
                            worst_bbox.get_or_insert(ob);
                            worst_box_id.get_or_insert_with(|| b.box_id.clone());
                            reason.get_or_insert_with(|| {
                                format!(
                                    "vertical line overlap in '{}' (continuous run {run_h}px >= 1.75*cell_h {:.1}px)",
                                    b.box_id, overlap_limit
                                )
                            });
                        }
                    }

                    // Merged-band collision check: when expected lines collapse into fewer bands without
                    // a clean blank gap (e.g. CSS line-height ~0.55), detect >=2 dense body runs inside one band.
                    if bands.len() < expected_lines.len() {
                        for &(by0, by1) in &bands {
                            let rel_start = (by0 - mask.ry) as usize;
                            let rel_end = (by1 - mask.ry) as usize;
                            let band_slice = &row_fg[rel_start..=rel_end];
                            let band_peak = band_slice.iter().copied().max().unwrap_or(0);
                            if band_peak == 0 {
                                continue;
                            }
                            let body_thresh = 0.25 * band_peak as f32;
                            let mut body_runs = 0u32;
                            let mut br_start: Option<usize> = None;
                            for (idx, &cnt) in band_slice.iter().enumerate() {
                                if (cnt as f32) > body_thresh {
                                    br_start.get_or_insert(idx);
                                } else if let Some(s) = br_start.take()
                                    && idx - s >= 6
                                {
                                    body_runs += 1;
                                }
                            }
                            if let Some(s) = br_start
                                && band_slice.len() - s >= 6
                            {
                                body_runs += 1;
                            }
                            if body_runs >= 2 {
                                let band_h = by1 - by0 + 1;
                                let ob = BBox {
                                    x: mask.rx,
                                    y: by0,
                                    width: mask.rw,
                                    height: band_h,
                                };
                                mark_bbox_in_error_map(&mut error_map, w, h, ob, 1.0);
                                offending_pixels += (mask.rw as u64) * (band_h as u64);
                                max_metric = max_metric.max(body_runs as f64);
                                worst_bbox.get_or_insert(ob);
                                worst_box_id.get_or_insert_with(|| b.box_id.clone());
                                reason.get_or_insert_with(|| {
                                    format!(
                                        "vertical line overlap in '{}' ({body_runs} colliding line bodies merged into single {band_h}px band)",
                                        b.box_id
                                    )
                                });
                            }
                        }
                    }
                }
            }
        }

        push_l10n_finding(
            &mut findings,
            &mut diagnostics,
            "L10N_LINE_OVERLAP_EMPTY",
            diag_ref_img,
            &cur_img,
            &error_map,
            diag_dir,
            max_metric,
            1.75,
            offending_pixels,
            worst_bbox,
            worst_box_id,
            reason,
            "All expected boxes populated without vertical line overlap",
        )?;
    }

    // --- Rule 6: L10N_TEXTURE_ALPHA_HALO ---
    {
        let mut error_map: Vec<f32> = Vec::new();
        let mut offending_pixels = 0u64;
        let mut metric_val = 0.0f64;
        let mut worst_bbox: Option<BBox> = None;
        let mut worst_box_id: Option<String> = None;
        let mut reason: Option<String> = None;

        let has_ui_plane = ui_raw.is_some() || primary_buf.semantic() == RqaSemantic::UiPlane;

        for (i, b) in boxes.iter().enumerate() {
            let mode = b.platform_alpha_mode.as_deref();
            let check_alpha = has_ui_plane
                || matches!(mode, Some("ps2_tm2") | Some("ps1_tim"))
                || matches!(b.role.as_deref(), Some("graphic") | Some("subtitle"));
            if !check_alpha {
                continue;
            }

            let alpha_src = if let Some(ref ui) = ui_raw {
                ui
            } else {
                primary_raw_cache.get_or_insert_with(|| buffer_to_rgba_preserve_alpha(primary_buf))
            };

            let [rx, ry, rw, rh] = clamp_roi_bounds(alpha_src.width(), alpha_src.height(), b.roi);
            let area = (rw as u64) * (rh as u64);
            if area == 0 {
                continue;
            }

            // 1. PS2 TM2 0..128 unexpanded alpha check
            let mut active_alpha = 0u64;
            let mut max_alpha = 0.0f32;
            let mut above_60 = 0u64;
            for y in ry..ry + rh {
                for x in rx..rx + rw {
                    let a = alpha_src.get_pixel(x, y).0[3] as f32 / 255.0;
                    if a > 0.02 {
                        active_alpha += 1;
                        max_alpha = max_alpha.max(a);
                    }
                    if a > 0.60 {
                        above_60 += 1;
                    }
                }
            }

            if active_alpha >= 32
                && (0.45..=0.53).contains(&max_alpha)
                && above_60 == 0
                && mode != Some("standard")
            {
                let em = ensure_error_map(&mut error_map, w, h);
                for y in ry..ry + rh {
                    for x in rx..rx + rw {
                        let a = alpha_src.get_pixel(x, y).0[3] as f32 / 255.0;
                        if a > 0.02 {
                            em[(y as usize) * (w as usize) + (x as usize)] = 1.0;
                        }
                    }
                }
                offending_pixels += active_alpha;
                metric_val = max_alpha as f64;
                worst_bbox.get_or_insert(BBox { x: rx, y: ry, width: rw, height: rh });
                worst_box_id.get_or_insert_with(|| b.box_id.clone());
                reason.get_or_insert_with(|| {
                    format!(
                        "PS2 TM2 unexpanded 0..128 alpha detected in '{}' (max_alpha={:.3}, no pixels > 0.60)",
                        b.box_id, max_alpha
                    )
                });
            }

            // 2. PS1 TIM / opaque rectangular halo check
            let mask = &masks[i];
            if mode != Some("standard") {
                let mut opaque_halo = 0u64;
                let mut non_halo_active = 0u64;
                let mut has_chroma = false;
                let mut scene_non_black = false;

                for y in ry..ry + rh {
                    for x in rx..rx + rw {
                        let [r, g, bl, a] = alpha_src.get_pixel(x, y).0;
                        if a >= 242 {
                            let is_black = r <= 4 && g <= 4 && bl <= 4;
                            let is_magenta = r >= 251 && g <= 4 && bl >= 251;
                            let is_green = r <= 4 && g >= 251 && bl <= 4;
                            if is_black || is_magenta || is_green {
                                opaque_halo += 1;
                                if is_magenta || is_green {
                                    has_chroma = true;
                                }
                                if let Some(ref pf) = postfx_img {
                                    let sp = pf.get_pixel(x, y).0;
                                    if sp[0] > 12 || sp[1] > 12 || sp[2] > 12 {
                                        scene_non_black = true;
                                    }
                                }
                            } else {
                                non_halo_active += 1;
                            }
                        }
                    }
                }

                let has_glyphs = mask.fg_count >= 8 || non_halo_active >= 8;
                let halo_ratio = opaque_halo as f64 / area as f64;
                let should_flag = mode == Some("ps1_tim")
                    || has_chroma
                    || scene_non_black
                    || (has_ui_plane && matches!(b.role.as_deref(), Some("graphic") | Some("subtitle")));

                if has_glyphs && halo_ratio >= 0.60 && should_flag {
                    let em = ensure_error_map(&mut error_map, w, h);
                    for y in ry..ry + rh {
                        for x in rx..rx + rw {
                            let [r, g, bl, a] = alpha_src.get_pixel(x, y).0;
                            if a >= 242
                                && ((r <= 4 && g <= 4 && bl <= 4)
                                    || (r >= 251 && g <= 4 && bl >= 251)
                                    || (r <= 4 && g >= 251 && bl <= 4))
                            {
                                em[(y as usize) * (w as usize) + (x as usize)] = 1.0;
                            }
                        }
                    }
                    offending_pixels += opaque_halo;
                    metric_val = metric_val.max(halo_ratio);
                    worst_bbox.get_or_insert(BBox { x: rx, y: ry, width: rw, height: rh });
                    worst_box_id.get_or_insert_with(|| b.box_id.clone());
                    reason.get_or_insert_with(|| {
                        format!(
                            "opaque TIM/chroma-key rectangular halo in '{}' ({:.1}% opaque background >= 60%)",
                            b.box_id,
                            halo_ratio * 100.0
                        )
                    });
                }
            }
        }

        push_l10n_finding(
            &mut findings,
            &mut diagnostics,
            "L10N_TEXTURE_ALPHA_HALO",
            diag_ref_img,
            &cur_img,
            &error_map,
            diag_dir,
            metric_val,
            0.60,
            offending_pixels,
            worst_bbox,
            worst_box_id,
            reason,
            "No PS1 TIM halo or unexpanded PS2 TM2 alpha detected",
        )?;
    }

    // --- Rule 7: L10N_SUBTITLE_UNDUB_SYNC ---
    {
        let has_subtitle_box = boxes.iter().any(|b| b.role.as_deref() == Some("subtitle"));
        let sync_enabled = (!fmv_cues.is_empty() && l10n.audio_time_ms.is_some())
            || (has_subtitle_box && audio_buf.is_some());

        let mut error_map: Vec<f32> = Vec::new();
        let mut offending_pixels = 0u64;
        let mut metric_val = 0.0f64;
        let mut worst_bbox: Option<BBox> = None;
        let mut worst_box_id: Option<String> = None;
        let mut reason: Option<String> = None;

        if sync_enabled {
            let sub_idx = boxes
                .iter()
                .position(|b| b.role.as_deref() == Some("subtitle"));
            let (sub_roi, sub_box_id, exp_sub_text) = if let Some(idx) = sub_idx {
                (
                    boxes[idx].roi,
                    boxes[idx].box_id.clone(),
                    boxes[idx].expected_text.clone(),
                )
            } else {
                let y0 = (h * 3) / 4;
                ([0, y0, w, h.saturating_sub(y0)], "subtitle_bottom".to_string(), None)
            };

            let sub_mask = if let Some(idx) = sub_idx {
                masks[idx].clone()
            } else {
                extract_roi_mask(&cur_img, sub_roi, 0)
            };
            let subtitle_visible = sub_mask.fg_count >= 12;

            let mut active_cue: Option<&FmvCueCompat> = None;
            let mut in_skip_cue = false;
            let mut min_dist_to_active = u64::MAX;

            if let Some(t) = l10n.audio_time_ms
                && !fmv_cues.is_empty()
            {
                for cue in &fmv_cues {
                    if cue.skip {
                        if t >= cue.start_ms.saturating_add(120)
                            && t.saturating_add(120) <= cue.end_ms
                        {
                            in_skip_cue = true;
                        }
                        continue;
                    }
                    if t.saturating_add(120) >= cue.start_ms
                        && t <= cue.end_ms.saturating_add(120)
                    {
                        active_cue = Some(cue);
                        min_dist_to_active = 0;
                        break;
                    }
                    let dist = if t < cue.start_ms {
                        cue.start_ms - t
                    } else {
                        t - cue.end_ms
                    };
                    min_dist_to_active = min_dist_to_active.min(dist);
                }
            }

            let wav_rms = audio_buf
                .as_ref()
                .map(|ab| audio_rms_window(ab, l10n.audio_time_ms))
                .unwrap_or(0.0);
            let wav_active = wav_rms >= 0.025;

            let exp_non_empty = exp_sub_text
                .as_deref()
                .is_some_and(|t| !strip_control_tags(t).trim().is_empty())
                || active_cue.is_some_and(|c| !c.text.trim().is_empty());

            let should_show = active_cue.is_some() || (wav_active && exp_non_empty);
            let should_hide = in_skip_cue
                || (!fmv_cues.is_empty()
                    && l10n.audio_time_ms.is_some()
                    && min_dist_to_active > 300
                    && exp_sub_text
                        .as_deref()
                        .is_none_or(|t| strip_control_tags(t).trim().is_empty()));

            if should_show && !subtitle_visible {
                let bx = BBox {
                    x: sub_mask.rx,
                    y: sub_mask.ry,
                    width: sub_mask.rw,
                    height: sub_mask.rh,
                };
                mark_bbox_in_error_map(&mut error_map, w, h, bx, 1.0);
                offending_pixels = (sub_mask.rw as u64) * (sub_mask.rh as u64);
                metric_val = if wav_active { wav_rms } else { 1.0 };
                worst_bbox = Some(bx);
                worst_box_id = Some(sub_box_id);
                reason = Some(format!(
                    "missing subtitle during active speech/cue at {:?}ms (wav_rms={:.3})",
                    l10n.audio_time_ms, wav_rms
                ));
            } else if should_hide && subtitle_visible {
                let bx = BBox {
                    x: sub_mask.rx,
                    y: sub_mask.ry,
                    width: sub_mask.rw,
                    height: sub_mask.rh,
                };
                mark_bbox_in_error_map(&mut error_map, w, h, bx, 1.0);
                offending_pixels = sub_mask.fg_count;
                metric_val = min_dist_to_active as f64;
                worst_bbox = Some(bx);
                worst_box_id = Some(sub_box_id);
                reason = Some(format!(
                    "orphan/stuck subtitle rendered during {} at {:?}ms",
                    if in_skip_cue { "skipped cue" } else { "silence (>300ms)" },
                    l10n.audio_time_ms
                ));
            }
        }

        push_l10n_finding(
            &mut findings,
            &mut diagnostics,
            "L10N_SUBTITLE_UNDUB_SYNC",
            diag_ref_img,
            &cur_img,
            &error_map,
            diag_dir,
            metric_val,
            0.025,
            offending_pixels,
            worst_bbox,
            worst_box_id,
            reason,
            if sync_enabled {
                "Subtitle visibility synchronized with FMV cues/audio"
            } else {
                "Subtitle/undub sync not triggered (no FMV cues + timestamp or subtitle+WAV)"
            },
        )?;
    }

    let passed = findings.iter().all(|f| f.passed);
    Ok(L10nAuditReport {
        passed,
        paddle_status,
        findings,
        diagnostics,
    })
}

/// Helper to build a synthetic RGBA8 `MmapRqaBuffer` in memory (useful in tests & callers).
pub fn rgba_image_to_buffer(img: &RgbaImage, scale_factor: f32) -> Result<MmapRqaBuffer> {
    let (w, h) = img.dimensions();
    Ok(MmapRqaBuffer::from_rgba8_owned(
        w,
        h,
        RqaSemantic::Final,
        scale_factor,
        FLAG_TOP_LEFT_ORIGIN | FLAG_SRGB,
        img.as_raw(),
    )?)
}
