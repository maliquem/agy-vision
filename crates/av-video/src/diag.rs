use crate::{Result, VideoError};
use av_format::MmapRqaBuffer;
use image::{ImageFormat, Rgba, RgbaImage};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BBox {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl BBox {
    pub fn from_min_max(min_x: u32, min_y: u32, max_x: u32, max_y: u32) -> Self {
        Self {
            x: min_x,
            y: min_y,
            width: max_x - min_x + 1,
            height: max_y - min_y + 1,
        }
    }

    pub fn center(&self) -> (u32, u32) {
        (self.x + self.width / 2, self.y + self.height / 2)
    }
}

/// Converts a buffer into a display-space sRGB `RgbaImage`.
pub fn buffer_to_rgba_image(buf: &MmapRqaBuffer) -> RgbaImage {
    let (w, h) = (buf.width(), buf.height());
    let mut img = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let mut p = buf.read_rgba_srgb_u8(x, y);
            p[3] = 255;
            img.put_pixel(x, y, Rgba(p));
        }
    }
    img
}

/// Maps normalized intensity `t` in `0.0..=1.0` to a high-contrast thermal RGB color.
#[inline]
fn thermal_ramp(t: f32) -> [u8; 3] {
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

fn blit_nearest(src: &RgbaImage, dst: &mut RgbaImage, dst_x: u32, dst_y: u32, w: u32, h: u32) {
    let (sw, sh) = (src.width(), src.height());
    if w == 0 || h == 0 || sw == 0 || sh == 0 {
        return;
    }
    for y in 0..h {
        let sy = ((y as u64 * sh as u64) / (h as u64)).min(sh.saturating_sub(1) as u64) as u32;
        for x in 0..w {
            let sx = ((x as u64 * sw as u64) / (w as u64)).min(sw.saturating_sub(1) as u64) as u32;
            dst.put_pixel(dst_x + x, dst_y + y, *src.get_pixel(sx, sy));
        }
    }
}

fn draw_rect_outline(
    img: &mut RgbaImage,
    offset_x: u32,
    offset_y: u32,
    quad_w: u32,
    quad_h: u32,
    bbox: BBox,
    color: Rgba<u8>,
) {
    let x0 = bbox.x.saturating_sub(1);
    let y0 = bbox.y.saturating_sub(1);
    let x1 = (bbox.x + bbox.width).min(quad_w.saturating_sub(1));
    let y1 = (bbox.y + bbox.height).min(quad_h.saturating_sub(1));
    for x in x0..=x1 {
        img.put_pixel(offset_x + x, offset_y + y0, color);
        img.put_pixel(offset_x + x, offset_y + y1, color);
    }
    for y in y0..=y1 {
        img.put_pixel(offset_x + x0, offset_y + y, color);
        img.put_pixel(offset_x + x1, offset_y + y, color);
    }
}

/// Writes the canonical 2x2 diagnostic sheet (`diag_<RULE_ID>.png`):
/// - Q1 (Top-Left): Base / Reference image
/// - Q2 (Top-Right): Audited Current frame
/// - Q3 (Bottom-Left): Amplified thermal heatmap over offending mask + reticle on `bbox`
/// - Q4 (Bottom-Right): Strict 4x nearest-neighbor zoom centered on `bbox`
pub fn write_diagnostic_2x2(
    ref_img: &RgbaImage,
    cur_img: &RgbaImage,
    error_map: &[f32],
    bbox: BBox,
    out_path: &Path,
) -> Result<()> {
    let w = cur_img.width();
    let h = cur_img.height();
    let expected_len = (w as usize)
        .checked_mul(h as usize)
        .ok_or_else(|| VideoError::DimensionMismatch("diagnostic dimensions overflow".into()))?;
    if w == 0 || h == 0 || error_map.len() < expected_len {
        return Err(VideoError::DimensionMismatch(format!(
            "error_map len {} < {}x{} ({expected_len})",
            error_map.len(),
            w,
            h
        )));
    }

    let mut sheet = RgbaImage::new(w * 2, h * 2);

    // Q1 (Top-Left): Reference
    blit_nearest(ref_img, &mut sheet, 0, 0, w, h);

    // Q2 (Top-Right): Current frame
    blit_nearest(cur_img, &mut sheet, w, 0, w, h);

    // Q3 (Bottom-Left): Amplified thermal heatmap + reticle
    let max_err = error_map
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(0.0f32, f32::max)
        .max(1e-6);
    let gain = (1.0 / max_err).min(8.0);

    for y in 0..h {
        for x in 0..w {
            let base = cur_img.get_pixel(x, y).0;
            let dimmed = [
                (base[0] as f32 * 0.28) as u8,
                (base[1] as f32 * 0.28) as u8,
                (base[2] as f32 * 0.28) as u8,
            ];
            let err = error_map[(y as usize) * (w as usize) + (x as usize)];
            let pixel = if err > 0.0 || !err.is_finite() {
                let norm = if err.is_finite() {
                    (err * gain).clamp(0.15, 1.0)
                } else {
                    1.0
                };
                let heat = thermal_ramp(norm);
                Rgba([
                    ((dimmed[0] as f32 * 0.15) + (heat[0] as f32 * 0.85)) as u8,
                    ((dimmed[1] as f32 * 0.15) + (heat[1] as f32 * 0.85)) as u8,
                    ((dimmed[2] as f32 * 0.15) + (heat[2] as f32 * 0.85)) as u8,
                    255,
                ])
            } else {
                Rgba([dimmed[0], dimmed[1], dimmed[2], 255])
            };
            sheet.put_pixel(x, h + y, pixel);
        }
    }
    draw_rect_outline(&mut sheet, 0, h, w, h, bbox, Rgba([0, 255, 128, 255]));

    // Q4 (Bottom-Right): Strict 4x nearest-neighbor zoom centered on worst_bbox_px
    let (cx, cy) = bbox.center();
    let half_w = (w as i64) / 2;
    let half_h = (h as i64) / 2;
    for dy in 0..h {
        let sy = (cy as i64 + (dy as i64 - half_h).div_euclid(4)).clamp(0, (h - 1) as i64) as u32;
        for dx in 0..w {
            let sx =
                (cx as i64 + (dx as i64 - half_w).div_euclid(4)).clamp(0, (w - 1) as i64) as u32;
            sheet.put_pixel(w + dx, h + dy, *cur_img.get_pixel(sx, sy));
        }
    }

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    sheet.save_with_format(out_path, ImageFormat::Png)?;
    Ok(())
}
