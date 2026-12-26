use av_format::MmapRqaBuffer;
use image::RgbaImage;
use rayon::prelude::*;
use std::sync::OnceLock;

pub const DEFAULT_TILE_SIZE: u32 = 64;

/// 256-entry lookup table mapping sRGB `u8` (0..=255) to IEC 61966-2-1 linear light `f32`.
static SRGB_TO_LINEAR_LUT: OnceLock<[f32; 256]> = OnceLock::new();

#[inline]
pub fn srgb_u8_to_linear(v: u8) -> f32 {
    let lut = SRGB_TO_LINEAR_LUT.get_or_init(|| {
        let mut table = [0.0f32; 256];
        for (i, slot) in table.iter_mut().enumerate() {
            let c = i as f32 / 255.0;
            *slot = if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            };
        }
        table
    });
    lut[v as usize]
}

/// Computes the WCAG 2.1 contrast ratio (`1.0..=21.0`) between two relative luminances.
#[inline]
pub fn wcag_contrast_ratio(l1: f32, l2: f32) -> f32 {
    let lighter = l1.max(l2).clamp(0.0, 1.0);
    let darker = l1.min(l2).clamp(0.0, 1.0);
    (lighter + 0.05) / (darker + 0.05)
}

/// Per-64x64 tile summary statistics computed once during cache construction.
#[derive(Debug, Clone, Copy, Default)]
pub struct TileStats {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
    pub pixel_count: u32,
    pub min_luma: f32,
    pub max_luma: f32,
    pub mean_luma: f32,
    pub std_luma: f32,
    pub mean_grad: f32,
    pub max_grad: f32,
    pub high_grad_pixels: u32,
    pub opaque_pixels: u32,
    pub transparent_pixels: u32,
    pub semi_alpha_pixels: u32,
    pub magenta_pixels: u32,
    pub unique_luma_bins: u16,
    pub mode_luma_bin: u8,
    pub mode_luma_count: u32,
    pub dark_bin_pixels: u32,
    pub bright_bin_pixels: u32,
}

impl TileStats {
    #[inline]
    pub fn width(&self) -> u32 {
        self.x1.saturating_sub(self.x0)
    }

    #[inline]
    pub fn height(&self) -> u32 {
        self.y1.saturating_sub(self.y0)
    }

    #[inline]
    pub fn luma_span(&self) -> f32 {
        (self.max_luma - self.min_luma).max(0.0)
    }

    #[inline]
    pub fn magenta_ratio(&self) -> f32 {
        if self.pixel_count == 0 {
            0.0
        } else {
            self.magenta_pixels as f32 / self.pixel_count as f32
        }
    }
}

/// Single-pass precomputed frame feature cache shared across all `VIS_*`, `TEX_*`, and `UI_*` rules.
///
/// Built once in parallel via `rayon` so individual rules perform zero redundant full-frame
/// format conversions, luminance passes, Sobel passes, or tile scans.
#[derive(Debug, Clone)]
pub struct FrameAnalysisCache {
    pub width: u32,
    pub height: u32,
    /// Display-space sRGB RGBA8 buffer (alpha preserved). Length = `w * h * 4`.
    pub rgba: Vec<u8>,
    /// Rec.709 display luminance in `0.0..=1.0`. Length = `w * h`.
    pub luma: Vec<f32>,
    /// WCAG 2.1 relative linear luminance in `0.0..=1.0`. Length = `w * h`.
    pub linear_luma: Vec<f32>,
    /// Contiguous alpha plane (`0..=255`). Length = `w * h`.
    pub alpha: Vec<u8>,
    /// True if any pixel has alpha < 250.
    pub has_transparency: bool,
    /// Normalized Sobel gradient magnitude `(|gx| + |gy|) / 4.0` in `0.0..=1.0+`. Length = `w * h`.
    pub grad_mag: Vec<f32>,
    pub tile_size: u32,
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub tiles: Vec<TileStats>,
    pub global_min_luma: f32,
    pub global_max_luma: f32,
    pub global_mean_grad: f32,
    pub global_hist: [u64; 256],
    pub active_tiles: usize,
    pub magenta_total: u64,
    pub semi_alpha_total: u64,
}

impl FrameAnalysisCache {
    /// Builds the cache from an `MmapRqaBuffer` (`.rqabuf` or `.png`).
    pub fn from_buffer(buf: &MmapRqaBuffer) -> Self {
        let w = buf.width();
        let h = buf.height();
        let rgba = buf.to_rgba8_srgb_vec();
        Self::from_rgba8_vec(w, h, rgba)
    }

    /// Builds the cache from an `RgbaImage`.
    pub fn from_rgba(img: &RgbaImage) -> Self {
        Self::from_rgba8_vec(img.width(), img.height(), img.as_raw().clone())
    }

    /// Builds the cache from an owned tightly-packed sRGB RGBA8 buffer (`w * h * 4` bytes).
    pub fn from_rgba8_vec(width: u32, height: u32, rgba: Vec<u8>) -> Self {
        let w = width as usize;
        let h = height as usize;
        let len = w * h;
        let tile_size = DEFAULT_TILE_SIZE;
        let tiles_x = width.div_ceil(tile_size);
        let tiles_y = height.div_ceil(tile_size);

        if len == 0 {
            return Self {
                width,
                height,
                rgba: Vec::new(),
                luma: Vec::new(),
                linear_luma: Vec::new(),
                alpha: Vec::new(),
                has_transparency: false,
                grad_mag: Vec::new(),
                tile_size,
                tiles_x,
                tiles_y,
                tiles: Vec::new(),
                global_min_luma: 0.0,
                global_max_luma: 0.0,
                global_mean_grad: 0.0,
                global_hist: [0u64; 256],
                active_tiles: 0,
                magenta_total: 0,
                semi_alpha_total: 0,
            };
        }

        // Pass 1 (parallel by row): Rec.709 display luma, WCAG linear luma, alpha plane.
        let mut luma = vec![0.0f32; len];
        let mut linear_luma = vec![0.0f32; len];
        let mut alpha = vec![0u8; len];

        luma.par_chunks_mut(w)
            .zip(linear_luma.par_chunks_mut(w))
            .zip(alpha.par_chunks_mut(w))
            .zip(rgba.par_chunks_exact(w * 4))
            .for_each(|(((luma_row, lin_row), alpha_row), rgba_row)| {
                for x in 0..w {
                    let off = x * 4;
                    let r = rgba_row[off];
                    let g = rgba_row[off + 1];
                    let b = rgba_row[off + 2];
                    let a = rgba_row[off + 3];
                    luma_row[x] =
                        (0.2126 * r as f32 + 0.7152 * g as f32 + 0.0722 * b as f32) / 255.0;
                    lin_row[x] = 0.2126 * srgb_u8_to_linear(r)
                        + 0.7152 * srgb_u8_to_linear(g)
                        + 0.0722 * srgb_u8_to_linear(b);
                    alpha_row[x] = a;
                }
            });

        // Pass 2 (parallel by row): Fast Sobel gradient magnitude `(|gx| + |gy|) / 4.0`.
        let mut grad_mag = vec![0.0f32; len];
        if w >= 3 && h >= 3 {
            let luma_ref = &luma;
            grad_mag
                .par_chunks_mut(w)
                .enumerate()
                .for_each(|(y, grad_row)| {
                    if y == 0 || y + 1 == h {
                        return;
                    }
                    let row_up = &luma_ref[(y - 1) * w..y * w];
                    let row_mid = &luma_ref[y * w..(y + 1) * w];
                    let row_dn = &luma_ref[(y + 1) * w..(y + 2) * w];
                    for x in 1..w - 1 {
                        let tl = row_up[x - 1];
                        let tc = row_up[x];
                        let tr = row_up[x + 1];
                        let ml = row_mid[x - 1];
                        let mr = row_mid[x + 1];
                        let bl = row_dn[x - 1];
                        let bc = row_dn[x];
                        let br = row_dn[x + 1];

                        let gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl);
                        let gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr);
                        grad_row[x] = (gx.abs() + gy.abs()) * 0.25;
                    }
                });
        }

        // Pass 3 (parallel per 64x64 tile): Tile stats + histograms.
        let total_tiles = (tiles_x as usize) * (tiles_y as usize);
        let rgba_ref = &rgba;
        let luma_ref = &luma;
        let alpha_ref = &alpha;
        let grad_ref = &grad_mag;

        let tile_results: Vec<(TileStats, [u64; 256])> = (0..total_tiles)
            .into_par_iter()
            .map(|idx| {
                let tx = (idx as u32) % tiles_x;
                let ty = (idx as u32) / tiles_x;
                let x0 = tx * tile_size;
                let y0 = ty * tile_size;
                let x1 = (x0 + tile_size).min(width);
                let y1 = (y0 + tile_size).min(height);

                let mut hist = [0u64; 256];
                let mut min_l = f32::INFINITY;
                let mut max_l = f32::NEG_INFINITY;
                let mut sum_l = 0.0f64;
                let mut sum_l2 = 0.0f64;
                let mut sum_g = 0.0f64;
                let mut max_g = 0.0f32;
                let mut high_g = 0u32;
                let mut opaque = 0u32;
                let mut transp = 0u32;
                let mut semi = 0u32;
                let mut magenta = 0u32;
                let mut dark_bins = 0u32;
                let mut bright_bins = 0u32;
                let mut count = 0u32;

                for y in y0..y1 {
                    let row_off = (y as usize) * w;
                    for x in x0..x1 {
                        let i = row_off + x as usize;
                        let l = luma_ref[i];
                        let g = grad_ref[i];
                        let a = alpha_ref[i];
                        let p_off = i * 4;
                        let r = rgba_ref[p_off];
                        let gr = rgba_ref[p_off + 1];
                        let b = rgba_ref[p_off + 2];

                        count += 1;
                        min_l = min_l.min(l);
                        max_l = max_l.max(l);
                        sum_l += l as f64;
                        sum_l2 += (l as f64) * (l as f64);
                        sum_g += g as f64;
                        max_g = max_g.max(g);
                        if g > 0.12 {
                            high_g += 1;
                        }

                        if a >= 250 {
                            opaque += 1;
                        } else if a <= 5 {
                            transp += 1;
                        } else {
                            semi += 1;
                        }

                        if r >= 205 && gr <= 50 && b >= 205 && a >= 200 {
                            magenta += 1;
                        }

                        let bin = (l.clamp(0.0, 1.0) * 255.0).round() as usize;
                        let bin_c = bin.min(255);
                        hist[bin_c] += 1;
                        if bin_c <= 40 {
                            dark_bins += 1;
                        } else if bin_c >= 215 {
                            bright_bins += 1;
                        }
                    }
                }

                let (mean_l, std_l, mean_g) = if count > 0 {
                    let n = count as f64;
                    let ml = sum_l / n;
                    let var = (sum_l2 / n - ml * ml).max(0.0);
                    (ml as f32, var.sqrt() as f32, (sum_g / n) as f32)
                } else {
                    (0.0, 0.0, 0.0)
                };

                let mut unique = 0u16;
                let mut mode_bin = 0u8;
                let mut mode_cnt = 0u32;
                for (b, &c) in hist.iter().enumerate() {
                    if c > 0 {
                        unique += 1;
                        if c > mode_cnt as u64 {
                            mode_cnt = c as u32;
                            mode_bin = b as u8;
                        }
                    }
                }

                let stats = TileStats {
                    x0,
                    y0,
                    x1,
                    y1,
                    pixel_count: count,
                    min_luma: if min_l.is_finite() { min_l } else { 0.0 },
                    max_luma: if max_l.is_finite() { max_l } else { 0.0 },
                    mean_luma: mean_l,
                    std_luma: std_l,
                    mean_grad: mean_g,
                    max_grad: max_g,
                    high_grad_pixels: high_g,
                    opaque_pixels: opaque,
                    transparent_pixels: transp,
                    semi_alpha_pixels: semi,
                    magenta_pixels: magenta,
                    unique_luma_bins: unique,
                    mode_luma_bin: mode_bin,
                    mode_luma_count: mode_cnt,
                    dark_bin_pixels: dark_bins,
                    bright_bin_pixels: bright_bins,
                };
                (stats, hist)
            })
            .collect();

        let mut tiles = Vec::with_capacity(total_tiles);
        let mut global_hist = [0u64; 256];
        let mut global_min_luma = f32::INFINITY;
        let mut global_max_luma = f32::NEG_INFINITY;
        let mut sum_grad_total = 0.0f64;
        let mut active_tiles = 0usize;
        let mut magenta_total = 0u64;
        let mut semi_alpha_total = 0u64;
        let mut has_transparency = false;

        for (ts, hist) in tile_results {
            if ts.pixel_count > 0 {
                global_min_luma = global_min_luma.min(ts.min_luma);
                global_max_luma = global_max_luma.max(ts.max_luma);
                sum_grad_total += (ts.mean_grad as f64) * (ts.pixel_count as f64);
                if ts.luma_span() > 0.012 {
                    active_tiles += 1;
                }
                if ts.transparent_pixels > 0 || ts.semi_alpha_pixels > 0 {
                    has_transparency = true;
                }
                magenta_total += ts.magenta_pixels as u64;
                semi_alpha_total += ts.semi_alpha_pixels as u64;
                for (dst, &src) in global_hist.iter_mut().zip(hist.iter()) {
                    *dst += src;
                }
            }
            tiles.push(ts);
        }

        let global_mean_grad = if len > 0 {
            (sum_grad_total / len as f64) as f32
        } else {
            0.0
        };

        Self {
            width,
            height,
            rgba,
            luma,
            linear_luma,
            alpha,
            has_transparency,
            grad_mag,
            tile_size,
            tiles_x,
            tiles_y,
            tiles,
            global_min_luma: if global_min_luma.is_finite() {
                global_min_luma
            } else {
                0.0
            },
            global_max_luma: if global_max_luma.is_finite() {
                global_max_luma
            } else {
                0.0
            },
            global_mean_grad,
            global_hist,
            active_tiles,
            magenta_total,
            semi_alpha_total,
        }
    }

    #[inline]
    pub fn pixel_idx(&self, x: u32, y: u32) -> usize {
        (y as usize) * (self.width as usize) + (x as usize)
    }

    #[inline]
    pub fn sample_rgba(&self, x: u32, y: u32) -> [u8; 4] {
        let off = self.pixel_idx(x, y) * 4;
        [
            self.rgba[off],
            self.rgba[off + 1],
            self.rgba[off + 2],
            self.rgba[off + 3],
        ]
    }

    #[inline]
    pub fn sample_luma(&self, x: u32, y: u32) -> f32 {
        self.luma[self.pixel_idx(x, y)]
    }

    #[inline]
    pub fn sample_linear_luma(&self, x: u32, y: u32) -> f32 {
        self.linear_luma[self.pixel_idx(x, y)]
    }

    #[inline]
    pub fn sample_alpha(&self, x: u32, y: u32) -> u8 {
        self.alpha[self.pixel_idx(x, y)]
    }

    #[inline]
    pub fn sample_grad(&self, x: u32, y: u32) -> f32 {
        self.grad_mag[self.pixel_idx(x, y)]
    }

    #[inline]
    pub fn tile_at(&self, tx: u32, ty: u32) -> Option<&TileStats> {
        if tx >= self.tiles_x || ty >= self.tiles_y {
            return None;
        }
        self.tiles.get((ty as usize) * (self.tiles_x as usize) + (tx as usize))
    }

    /// Reconstructs an `RgbaImage` lazily (call only when writing a diagnostic PNG).
    pub fn to_rgba_image(&self) -> RgbaImage {
        RgbaImage::from_raw(self.width, self.height, self.rgba.clone())
            .expect("FrameAnalysisCache::rgba length matches width * height * 4")
    }
}
