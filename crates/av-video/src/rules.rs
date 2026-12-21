use crate::diag::{BBox, buffer_to_rgba_image, write_diagnostic_2x2};
use crate::{Result, VideoError};
use av_format::{
    DumpManifest, MmapRqaBuffer, RqaPixelFormat, RqaSemantic, f16_bits_to_srgb_u8,
    f16_bits_to_u8, f32_linear_to_srgb_u8, linear_to_srgb, u8_linear_to_srgb,
};
use image::{Rgba, RgbaImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

const TILE_SIZE: u32 = 64;
const PIXEL_TOLERANCE: f32 = 3.0 / 255.0;
const UI_OPAQUE_ALPHA_MIN: f32 = 0.95;
const FOG_DENSE_TRANSMITTANCE_MAX: f32 = 0.20;
const AO_OVER_FOG_SLACK: f32 = 0.05;
const TONEMAP_CRUSH_DELTA_MAX: f64 = 0.15;

const POSTFX_PASS_TOKENS: &[&str] = &[
    "bloom",
    "ao",
    "ssao",
    "hbao",
    "fog",
    "tonemap",
    "dof",
    "postfx",
    "post_fx",
    "vignette",
    "chromatic",
    "blur",
    "motion_blur",
    "color_grade",
    "lut",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoFinding {
    pub rule_id: String,
    pub passed: bool,
    pub severity: String,
    pub message: String,
    pub metric_value: f64,
    pub threshold: f64,
    pub offending_pixels: u64,
    pub worst_bbox_px: Option<BBox>,
    pub diagnostic_png: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoAuditReport {
    pub passed: bool,
    pub findings: Vec<VideoFinding>,
    pub diagnostics: Vec<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoldenDiffReport {
    pub passed: bool,
    pub max_error: f64,
    pub rmse: f64,
    pub offending_pixels: u64,
    pub worst_bbox_px: Option<BBox>,
    pub diagnostic_png: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy)]
struct TileAcc {
    offending: u64,
    max_err: f32,
    sum_sq_err: f64,
    min_x: u32,
    min_y: u32,
    max_x: u32,
    max_y: u32,
}

impl Default for TileAcc {
    fn default() -> Self {
        Self {
            offending: 0,
            max_err: 0.0,
            sum_sq_err: 0.0,
            min_x: u32::MAX,
            min_y: u32::MAX,
            max_x: 0,
            max_y: 0,
        }
    }
}

impl TileAcc {
    #[inline]
    fn record_offending(&mut self, x: u32, y: u32, err: f32) {
        self.offending += 1;
        if err > self.max_err || !err.is_finite() {
            self.max_err = err;
        }
        if x < self.min_x {
            self.min_x = x;
        }
        if y < self.min_y {
            self.min_y = y;
        }
        if x > self.max_x {
            self.max_x = x;
        }
        if y > self.max_y {
            self.max_y = y;
        }
    }

    fn merge(&mut self, other: &Self) {
        self.offending += other.offending;
        self.sum_sq_err += other.sum_sq_err;
        if other.max_err > self.max_err || !other.max_err.is_finite() {
            self.max_err = other.max_err;
        }
        if other.offending > 0 {
            if other.min_x < self.min_x {
                self.min_x = other.min_x;
            }
            if other.min_y < self.min_y {
                self.min_y = other.min_y;
            }
            if other.max_x > self.max_x {
                self.max_x = other.max_x;
            }
            if other.max_y > self.max_y {
                self.max_y = other.max_y;
            }
        }
    }

    fn bbox(&self) -> Option<BBox> {
        if self.offending > 0 {
            Some(BBox::from_min_max(
                self.min_x, self.min_y, self.max_x, self.max_y,
            ))
        } else {
            None
        }
    }
}

/// Deterministic 64x64 tile parallel evaluator: processes each tile in parallel, then merges
/// results in deterministic tile index order.
fn eval_tiles_deterministic<F>(width: u32, height: u32, tile_fn: F) -> TileAcc
where
    F: Fn(u32, u32, u32, u32) -> TileAcc + Sync,
{
    let tiles_x = width.div_ceil(TILE_SIZE);
    let tiles_y = height.div_ceil(TILE_SIZE);
    let total_tiles = (tiles_x as usize) * (tiles_y as usize);

    let per_tile: Vec<TileAcc> = (0..total_tiles)
        .into_par_iter()
        .map(|idx| {
            let tx = (idx as u32) % tiles_x;
            let ty = (idx as u32) / tiles_x;
            let x0 = tx * TILE_SIZE;
            let y0 = ty * TILE_SIZE;
            let x1 = (x0 + TILE_SIZE).min(width);
            let y1 = (y0 + TILE_SIZE).min(height);
            tile_fn(x0, y0, x1, y1)
        })
        .collect();

    let mut total = TileAcc::default();
    for acc in &per_tile {
        total.merge(acc);
    }
    total
}

fn ensure_same_dims(a: &MmapRqaBuffer, b: &MmapRqaBuffer, label: &str) -> Result<()> {
    if a.width() != b.width() || a.height() != b.height() {
        return Err(VideoError::DimensionMismatch(format!(
            "{label}: {}x{} vs {}x{}",
            a.width(),
            a.height(),
            b.width(),
            b.height()
        )));
    }
    Ok(())
}

fn is_ui_composite_pass(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    lower == "ui"
        || lower == "ui_composite"
        || lower == "ui_overlay"
        || lower == "ui_pass"
        || lower.starts_with("ui_")
}

fn is_postfx_pass(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    POSTFX_PASS_TOKENS.iter().any(|tok| {
        lower == *tok
            || lower.contains(&format!("_{tok}"))
            || lower.contains(&format!("{tok}_"))
            || lower.starts_with(tok)
    })
}

fn finite_metric(v: f64) -> f64 {
    if v.is_finite() { v } else { 1e6 }
}

fn read_comparable_rgb(buf: &MmapRqaBuffer, use_linear: bool, x: u32, y: u32) -> [f32; 4] {
    if use_linear {
        buf.read_rgba_linear(x, y)
    } else {
        buf.read_rgba_f32(x, y)
    }
}

fn luminance_rec709(r: f32, g: f32, b: f32) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

#[inline]
fn reconstruct_ui_expected_final(
    scene_postfx: &MmapRqaBuffer,
    ui_plane: &MmapRqaBuffer,
    final_is_srgb: bool,
    x: u32,
    y: u32,
) -> ([f32; 3], f32) {
    let ui_lin = ui_plane.read_rgba_linear(x, y);
    let alpha = ui_lin[3];
    let scene_lin = scene_postfx.read_rgba_linear(x, y);
    let inv_a = 1.0 - alpha;

    let exp_lin = if ui_plane.is_premultiplied_alpha() {
        [
            ui_lin[0] + scene_lin[0] * inv_a,
            ui_lin[1] + scene_lin[1] * inv_a,
            ui_lin[2] + scene_lin[2] * inv_a,
        ]
    } else {
        [
            ui_lin[0] * alpha + scene_lin[0] * inv_a,
            ui_lin[1] * alpha + scene_lin[1] * inv_a,
            ui_lin[2] * alpha + scene_lin[2] * inv_a,
        ]
    };

    let exp_final = if final_is_srgb {
        [
            linear_to_srgb(exp_lin[0].clamp(0.0, 1.0)),
            linear_to_srgb(exp_lin[1].clamp(0.0, 1.0)),
            linear_to_srgb(exp_lin[2].clamp(0.0, 1.0)),
        ]
    } else {
        exp_lin
    };
    (exp_final, alpha)
}

fn rule_vulkan_and_nan(
    manifest: &DumpManifest,
    base_dir: &Path,
    diag_dir: &Path,
) -> Result<Vec<VideoFinding>> {
    let mut findings = Vec::new();

    // 1a. VIS_VULKAN_VALIDATION
    let val_errs = manifest.telemetry.validation_errors;
    findings.push(VideoFinding {
        rule_id: "VIS_VULKAN_VALIDATION".into(),
        passed: val_errs == 0,
        severity: if val_errs == 0 { "info" } else { "error" }.into(),
        message: if val_errs == 0 {
            "No Vulkan validation errors reported".into()
        } else {
            format!("Telemetry reported {val_errs} Vulkan validation error(s)")
        },
        metric_value: val_errs as f64,
        threshold: 0.0,
        offending_pixels: 0,
        worst_bbox_px: None,
        diagnostic_png: None,
    });

    // 1b. VIS_NAN_GEOMETRY (telemetry + float buffer NaN/Inf tile scan)
    let nan_rejects = manifest.telemetry.nan_vertex_rejections;
    let mut nan_pixels = 0u64;
    let mut nan_bbox: Option<BBox> = None;
    let mut nan_diag: Option<PathBuf> = None;
    let mut nan_buf_label = String::new();

    for frame in &manifest.frames {
        for (sem_name, rel_path) in frame.buffers.iter_pairs() {
            let path = av_format::manifest::resolve_relative(base_dir, &rel_path);
            let buf = MmapRqaBuffer::open(&path)?;
            if !buf.pixel_format().is_float() {
                continue;
            }
            let (w, h) = (buf.width(), buf.height());
            let acc = eval_tiles_deterministic(w, h, |x0, y0, x1, y1| {
                let mut local = TileAcc::default();
                for y in y0..y1 {
                    for x in x0..x1 {
                        let p = buf.read_rgba_f32(x, y);
                        if !p[0].is_finite()
                            || !p[1].is_finite()
                            || !p[2].is_finite()
                            || !p[3].is_finite()
                        {
                            local.record_offending(x, y, f32::INFINITY);
                        }
                    }
                }
                local
            });
            if acc.offending > 0 {
                nan_pixels += acc.offending;
                if nan_bbox.is_none() {
                    nan_bbox = acc.bbox();
                    nan_buf_label = format!("frame {} ({sem_name})", frame.frame_index);
                    if let Some(bbox) = nan_bbox {
                        let cur_img = buffer_to_rgba_image(&buf);
                        let mut err_map = vec![0.0f32; (w as usize) * (h as usize)];
                        for y in 0..h {
                            for x in 0..w {
                                let p = buf.read_rgba_f32(x, y);
                                if !p.iter().all(|v| v.is_finite()) {
                                    err_map[(y as usize) * (w as usize) + (x as usize)] = 1.0;
                                }
                            }
                        }
                        let out = diag_dir.join("diag_VIS_NAN_GEOMETRY.png");
                        write_diagnostic_2x2(&cur_img, &cur_img, &err_map, bbox, &out)?;
                        nan_diag = Some(out);
                    }
                }
            }
        }
    }

    let nan_passed = nan_rejects == 0 && nan_pixels == 0;
    let msg = if nan_passed {
        "No NaN/Inf vertices or float pixels detected".into()
    } else {
        format!(
            "NaN/Inf detected: telemetry.nan_vertex_rejections={nan_rejects}, non-finite pixels={nan_pixels} ({nan_buf_label})"
        )
    };
    findings.push(VideoFinding {
        rule_id: "VIS_NAN_GEOMETRY".into(),
        passed: nan_passed,
        severity: if nan_passed { "info" } else { "error" }.into(),
        message: msg,
        metric_value: (nan_rejects + nan_pixels) as f64,
        threshold: 0.0,
        offending_pixels: nan_pixels,
        worst_bbox_px: nan_bbox,
        diagnostic_png: nan_diag,
    });

    Ok(findings)
}

fn rule_ui_postfx_bleed(
    manifest: &DumpManifest,
    base_dir: &Path,
    diag_dir: &Path,
) -> Result<Option<VideoFinding>> {
    // Part A: Check frame_graph_order for any post-FX pass after UI composite
    let mut bad_passes = Vec::new();
    if let Some(ui_idx) = manifest
        .frame_graph_order
        .iter()
        .position(|p| is_ui_composite_pass(p))
    {
        for pass in &manifest.frame_graph_order[ui_idx + 1..] {
            if is_postfx_pass(pass) {
                bad_passes.push(pass.clone());
            }
        }
    }

    // Part B: Pixel-level check when ui_plane + scene_postfx + final are available
    let frame_buffers = manifest.frames.iter().find_map(|f| {
        let ui = f.buffers.resolve_semantic(RqaSemantic::UiPlane, base_dir)?;
        let post = f
            .buffers
            .resolve_semantic(RqaSemantic::ScenePostFx, base_dir)?;
        let fin = f.buffers.resolve_semantic(RqaSemantic::Final, base_dir)?;
        Some((ui, post, fin))
    });

    if frame_buffers.is_none() && bad_passes.is_empty() {
        return Ok(None);
    }

    let mut offending_pixels = 0u64;
    let mut max_err = 0.0f32;
    let mut worst_bbox = None;
    let mut diag_png = None;

    if let Some((ui_path, post_path, fin_path)) = frame_buffers {
        let ui_buf = MmapRqaBuffer::open(&ui_path)?;
        let post_buf = MmapRqaBuffer::open(&post_path)?;
        let fin_buf = MmapRqaBuffer::open(&fin_path)?;
        ensure_same_dims(&ui_buf, &post_buf, "ui_plane vs scene_postfx")?;
        ensure_same_dims(&ui_buf, &fin_buf, "ui_plane vs final")?;

        let (w, h) = (fin_buf.width(), fin_buf.height());
        let final_is_srgb = fin_buf.is_srgb();

        let acc = eval_tiles_deterministic(w, h, |x0, y0, x1, y1| {
            let mut local = TileAcc::default();
            for y in y0..y1 {
                for x in x0..x1 {
                    let (exp_rgb, alpha) =
                        reconstruct_ui_expected_final(&post_buf, &ui_buf, final_is_srgb, x, y);
                    if alpha < UI_OPAQUE_ALPHA_MIN {
                        continue;
                    }
                    let actual = fin_buf.read_rgba_f32(x, y);
                    let err = (actual[0] - exp_rgb[0])
                        .abs()
                        .max((actual[1] - exp_rgb[1]).abs())
                        .max((actual[2] - exp_rgb[2]).abs());
                    if err > PIXEL_TOLERANCE || !err.is_finite() {
                        local.record_offending(x, y, err);
                    }
                }
            }
            local
        });

        offending_pixels = acc.offending;
        max_err = acc.max_err;
        worst_bbox = acc.bbox();

        if let Some(bbox) = worst_bbox {
            let mut expected_img = RgbaImage::new(w, h);
            let cur_img = buffer_to_rgba_image(&fin_buf);
            let mut err_map = vec![0.0f32; (w as usize) * (h as usize)];

            for y in 0..h {
                for x in 0..w {
                    let (exp_rgb, alpha) =
                        reconstruct_ui_expected_final(&post_buf, &ui_buf, final_is_srgb, x, y);
                    let to_disp = |v: f32| -> u8 {
                        let c = if final_is_srgb { v } else { linear_to_srgb(v) };
                        (c.clamp(0.0, 1.0) * 255.0).round() as u8
                    };
                    expected_img.put_pixel(
                        x,
                        y,
                        Rgba([
                            to_disp(exp_rgb[0]),
                            to_disp(exp_rgb[1]),
                            to_disp(exp_rgb[2]),
                            255,
                        ]),
                    );
                    if alpha >= UI_OPAQUE_ALPHA_MIN {
                        let actual = fin_buf.read_rgba_f32(x, y);
                        let err = (actual[0] - exp_rgb[0])
                            .abs()
                            .max((actual[1] - exp_rgb[1]).abs())
                            .max((actual[2] - exp_rgb[2]).abs());
                        if err > PIXEL_TOLERANCE || !err.is_finite() {
                            err_map[(y as usize) * (w as usize) + (x as usize)] = err;
                        }
                    }
                }
            }

            let out = diag_dir.join("diag_VIS_UI_POSTFX_BLEED.png");
            write_diagnostic_2x2(&expected_img, &cur_img, &err_map, bbox, &out)?;
            diag_png = Some(out);
        }
    }

    let passed = bad_passes.is_empty() && offending_pixels == 0;
    let message = if passed {
        "Opaque UI pixels match expected post-FX composite with no bleed".into()
    } else if !bad_passes.is_empty() && offending_pixels > 0 {
        format!(
            "Post-FX passes scheduled after UI composite ({}) and {} opaque UI pixel(s) show bleed (max_err={:.4})",
            bad_passes.join(", "),
            offending_pixels,
            max_err
        )
    } else if !bad_passes.is_empty() {
        format!(
            "Frame graph schedules post-FX pass(es) after UI composite: {}",
            bad_passes.join(", ")
        )
    } else {
        format!(
            "Post-FX bleed detected on {offending_pixels} opaque UI pixel(s) (max_err={max_err:.4})"
        )
    };

    Ok(Some(VideoFinding {
        rule_id: "VIS_UI_POSTFX_BLEED".into(),
        passed,
        severity: if passed { "info" } else { "error" }.into(),
        message,
        metric_value: finite_metric(max_err as f64),
        threshold: PIXEL_TOLERANCE as f64,
        offending_pixels,
        worst_bbox_px: worst_bbox,
        diagnostic_png: diag_png,
    }))
}

fn rule_ao_over_fog(
    manifest: &DumpManifest,
    base_dir: &Path,
    diag_dir: &Path,
) -> Result<Option<VideoFinding>> {
    let found = manifest.frames.iter().find_map(|f| {
        let fog = f.buffers.resolve_semantic(RqaSemantic::FogTrans, base_dir)?;
        let ao = f.buffers.resolve_semantic(RqaSemantic::AoRaw, base_dir);
        let raw = f.buffers.resolve_semantic(RqaSemantic::SceneRaw, base_dir);
        let post = f
            .buffers
            .resolve_semantic(RqaSemantic::ScenePostFx, base_dir);
        if ao.is_some() || (raw.is_some() && post.is_some()) {
            Some((fog, ao, raw, post))
        } else {
            None
        }
    });

    let Some((fog_path, ao_path, raw_path, post_path)) = found else {
        return Ok(None);
    };

    let fog_buf = MmapRqaBuffer::open(&fog_path)?;
    let ao_buf = ao_path.as_deref().map(MmapRqaBuffer::open).transpose()?;
    let raw_buf = raw_path.as_deref().map(MmapRqaBuffer::open).transpose()?;
    let post_buf = post_path.as_deref().map(MmapRqaBuffer::open).transpose()?;

    if let Some(ref b) = ao_buf {
        ensure_same_dims(&fog_buf, b, "fog_trans vs ao_raw")?;
    }
    if let (Some(r), Some(p)) = (&raw_buf, &post_buf) {
        ensure_same_dims(&fog_buf, r, "fog_trans vs scene_raw")?;
        ensure_same_dims(&fog_buf, p, "fog_trans vs scene_postfx")?;
    }

    let (w, h) = (fog_buf.width(), fog_buf.height());

    let pixel_excess = |x: u32, y: u32| -> f32 {
        let t = fog_buf.read_scalar_f32(x, y).clamp(0.0, 1.0);
        if t > FOG_DENSE_TRANSMITTANCE_MAX {
            return 0.0;
        }
        let max_allowed = t + AO_OVER_FOG_SLACK;
        let mut excess = 0.0f32;
        if let Some(ref ao) = ao_buf {
            let ao_val = ao.read_scalar_f32(x, y).clamp(0.0, 1.0);
            let ao_atten = 1.0 - ao_val;
            if ao_atten > max_allowed {
                excess = excess.max(ao_atten - max_allowed);
            }
        }
        if let (Some(raw), Some(post)) = (&raw_buf, &post_buf) {
            let r_lin = raw.read_rgba_linear(x, y);
            let p_lin = post.read_rgba_linear(x, y);
            let lum_r = luminance_rec709(r_lin[0], r_lin[1], r_lin[2]);
            let lum_p = luminance_rec709(p_lin[0], p_lin[1], p_lin[2]);
            if lum_r > 0.05 {
                let residual_darkening = (1.0 - lum_p / lum_r).max(0.0);
                if residual_darkening > max_allowed {
                    excess = excess.max(residual_darkening - max_allowed);
                }
            }
        }
        excess
    };

    let acc = eval_tiles_deterministic(w, h, |x0, y0, x1, y1| {
        let mut local = TileAcc::default();
        for y in y0..y1 {
            for x in x0..x1 {
                let ex = pixel_excess(x, y);
                if ex > 0.0 {
                    local.record_offending(x, y, ex);
                }
            }
        }
        local
    });

    let worst_bbox = acc.bbox();
    let mut diag_png = None;
    if let Some(bbox) = worst_bbox {
        // Q1: Reference (expected fog-attenuated AO or scene_raw)
        let ref_img = if let Some(ref raw) = raw_buf {
            buffer_to_rgba_image(raw)
        } else {
            let mut img = RgbaImage::new(w, h);
            for y in 0..h {
                for x in 0..w {
                    let t = fog_buf.read_scalar_f32(x, y).clamp(0.0, 1.0);
                    let ao_val = ao_buf
                        .as_ref()
                        .map(|b| b.read_scalar_f32(x, y).clamp(0.0, 1.0))
                        .unwrap_or(1.0);
                    let expected_ao = 1.0 - (1.0 - ao_val) * t;
                    let v = (expected_ao.clamp(0.0, 1.0) * 255.0).round() as u8;
                    img.put_pixel(x, y, Rgba([v, v, v, 255]));
                }
            }
            img
        };

        // Q2: Audited image (scene_postfx if present, else ao_raw)
        let cur_img = if let Some(ref post) = post_buf {
            buffer_to_rgba_image(post)
        } else if let Some(ref ao) = ao_buf {
            buffer_to_rgba_image(ao)
        } else {
            buffer_to_rgba_image(&fog_buf)
        };

        let mut err_map = vec![0.0f32; (w as usize) * (h as usize)];
        for y in 0..h {
            for x in 0..w {
                err_map[(y as usize) * (w as usize) + (x as usize)] = pixel_excess(x, y);
            }
        }
        let out = diag_dir.join("diag_VIS_AO_OVER_FOG.png");
        write_diagnostic_2x2(&ref_img, &cur_img, &err_map, bbox, &out)?;
        diag_png = Some(out);
    }

    let passed = acc.offending == 0;
    Ok(Some(VideoFinding {
        rule_id: "VIS_AO_OVER_FOG".into(),
        passed,
        severity: if passed { "info" } else { "error" }.into(),
        message: if passed {
            "AO attenuation decays proportionally under dense fog".into()
        } else {
            format!(
                "AO fails to attenuate under dense fog (t <= {FOG_DENSE_TRANSMITTANCE_MAX:.2}): {} offending pixel(s), max excess={:.4}",
                acc.offending, acc.max_err
            )
        },
        metric_value: acc.max_err as f64,
        threshold: AO_OVER_FOG_SLACK as f64,
        offending_pixels: acc.offending,
        worst_bbox_px: worst_bbox,
        diagnostic_png: diag_png,
    }))
}

fn rule_temporal_flicker(
    manifest: &DumpManifest,
    base_dir: &Path,
    diag_dir: &Path,
) -> Result<Option<VideoFinding>> {
    if !manifest.scene_static || manifest.frames.len() < 2 {
        return Ok(None);
    }
    let Some(f0_path) = manifest.frames[0]
        .buffers
        .resolve_semantic(RqaSemantic::Final, base_dir)
    else {
        return Ok(None);
    };
    let Some(f1_path) = manifest.frames[1]
        .buffers
        .resolve_semantic(RqaSemantic::Final, base_dir)
    else {
        return Ok(None);
    };

    let f0 = MmapRqaBuffer::open(&f0_path)?;
    let f1 = MmapRqaBuffer::open(&f1_path)?;
    ensure_same_dims(&f0, &f1, "f0 vs f1 Final")?;

    let (w, h) = (f0.width(), f0.height());
    let use_linear = f0.is_srgb() != f1.is_srgb();
    let acc = eval_tiles_deterministic(w, h, |x0, y0, x1, y1| {
        let mut local = TileAcc::default();
        for y in y0..y1 {
            for x in x0..x1 {
                let p0 = read_comparable_rgb(&f0, use_linear, x, y);
                let p1 = read_comparable_rgb(&f1, use_linear, x, y);
                let err = (p0[0] - p1[0])
                    .abs()
                    .max((p0[1] - p1[1]).abs())
                    .max((p0[2] - p1[2]).abs());
                if err > PIXEL_TOLERANCE || !err.is_finite() {
                    local.record_offending(x, y, err);
                }
            }
        }
        local
    });

    let worst_bbox = acc.bbox();
    let mut diag_png = None;
    if let Some(bbox) = worst_bbox {
        let ref_img = buffer_to_rgba_image(&f0);
        let cur_img = buffer_to_rgba_image(&f1);
        let mut err_map = vec![0.0f32; (w as usize) * (h as usize)];
        for y in 0..h {
            for x in 0..w {
                let p0 = read_comparable_rgb(&f0, use_linear, x, y);
                let p1 = read_comparable_rgb(&f1, use_linear, x, y);
                let err = (p0[0] - p1[0])
                    .abs()
                    .max((p0[1] - p1[1]).abs())
                    .max((p0[2] - p1[2]).abs());
                if err > PIXEL_TOLERANCE || !err.is_finite() {
                    err_map[(y as usize) * (w as usize) + (x as usize)] = err;
                }
            }
        }
        let out = diag_dir.join("diag_VIS_TEMPORAL_FLICKER.png");
        write_diagnostic_2x2(&ref_img, &cur_img, &err_map, bbox, &out)?;
        diag_png = Some(out);
    }

    let passed = acc.offending == 0;
    Ok(Some(VideoFinding {
        rule_id: "VIS_TEMPORAL_FLICKER".into(),
        passed,
        severity: if passed { "info" } else { "error" }.into(),
        message: if passed {
            "Static scene is temporally stable between f0 and f1".into()
        } else {
            format!(
                "Temporal flicker detected between f0 and f1: {} pixel(s) changed (max_err={:.4})",
                acc.offending,
                finite_metric(acc.max_err as f64)
            )
        },
        metric_value: finite_metric(acc.max_err as f64),
        threshold: PIXEL_TOLERANCE as f64,
        offending_pixels: acc.offending,
        worst_bbox_px: worst_bbox,
        diagnostic_png: diag_png,
    }))
}

fn luminance_histogram_256(buf: &MmapRqaBuffer) -> [u64; 256] {
    let (w, h) = (buf.width(), buf.height());
    let tiles_x = w.div_ceil(TILE_SIZE);
    let tiles_y = h.div_ceil(TILE_SIZE);
    let total_tiles = (tiles_x as usize) * (tiles_y as usize);

    let per_tile: Vec<[u64; 256]> = (0..total_tiles)
        .into_par_iter()
        .map(|idx| {
            let tx = (idx as u32) % tiles_x;
            let ty = (idx as u32) / tiles_x;
            let x0 = tx * TILE_SIZE;
            let y0 = ty * TILE_SIZE;
            let x1 = (x0 + TILE_SIZE).min(w);
            let y1 = (y0 + TILE_SIZE).min(h);
            let mut hist = [0u64; 256];
            for y in y0..y1 {
                for x in x0..x1 {
                    let p = buf.read_rgba_srgb_u8(x, y);
                    let lum = luminance_rec709(p[0] as f32, p[1] as f32, p[2] as f32)
                        .round()
                        .clamp(0.0, 255.0) as usize;
                    hist[lum] += 1;
                }
            }
            hist
        })
        .collect();

    let mut total = [0u64; 256];
    for h_tile in &per_tile {
        for (dst, &src) in total.iter_mut().zip(h_tile.iter()) {
            *dst += src;
        }
    }
    total
}

fn rule_tonemap_crush(
    manifest: &DumpManifest,
    base_dir: &Path,
    diag_dir: &Path,
) -> Result<Option<VideoFinding>> {
    let found = manifest.frames.iter().find_map(|f| {
        let fin = f.buffers.resolve_semantic(RqaSemantic::Final, base_dir)?;
        let nat = f.buffers.resolve_semantic(RqaSemantic::Native1x, base_dir)?;
        Some((fin, nat))
    });

    let Some((fin_path, nat_path)) = found else {
        return Ok(None);
    };

    let fin_buf = MmapRqaBuffer::open(&fin_path)?;
    let nat_buf = MmapRqaBuffer::open(&nat_path)?;

    let fin_hist = luminance_histogram_256(&fin_buf);
    let nat_hist = luminance_histogram_256(&nat_buf);

    let fin_total = (fin_buf.width() as u64 * fin_buf.height() as u64).max(1) as f64;
    let nat_total = (nat_buf.width() as u64 * nat_buf.height() as u64).max(1) as f64;

    let fin_black = (fin_hist[0] + fin_hist[1] + fin_hist[2]) as f64 / fin_total;
    let nat_black = (nat_hist[0] + nat_hist[1] + nat_hist[2]) as f64 / nat_total;
    let fin_white = (fin_hist[253] + fin_hist[254] + fin_hist[255]) as f64 / fin_total;
    let nat_white = (nat_hist[253] + nat_hist[254] + nat_hist[255]) as f64 / nat_total;

    let delta_black = (fin_black - nat_black).max(0.0);
    let delta_white = (fin_white - nat_white).max(0.0);
    let crush_excess = delta_black.max(delta_white);
    let passed = crush_excess <= TONEMAP_CRUSH_DELTA_MAX;

    let mut offending_pixels = 0u64;
    let mut worst_bbox = None;
    let mut diag_png = None;

    if !passed {
        let black_dominates = delta_black >= delta_white;
        let (w, h) = (fin_buf.width(), fin_buf.height());
        let acc = eval_tiles_deterministic(w, h, |x0, y0, x1, y1| {
            let mut local = TileAcc::default();
            for y in y0..y1 {
                for x in x0..x1 {
                    let p = fin_buf.read_rgba_srgb_u8(x, y);
                    let lum_bin = luminance_rec709(p[0] as f32, p[1] as f32, p[2] as f32)
                        .round()
                        .clamp(0.0, 255.0) as usize;
                    let crushed = if black_dominates {
                        lum_bin <= 2
                    } else {
                        lum_bin >= 253
                    };
                    if crushed {
                        local.record_offending(x, y, 1.0);
                    }
                }
            }
            local
        });
        offending_pixels = acc.offending;
        worst_bbox = acc.bbox();
        if let Some(bbox) = worst_bbox {
            let ref_img = buffer_to_rgba_image(&nat_buf);
            let cur_img = buffer_to_rgba_image(&fin_buf);
            let mut err_map = vec![0.0f32; (w as usize) * (h as usize)];
            for y in 0..h {
                for x in 0..w {
                    let p = fin_buf.read_rgba_srgb_u8(x, y);
                    let lum_bin = luminance_rec709(p[0] as f32, p[1] as f32, p[2] as f32)
                        .round()
                        .clamp(0.0, 255.0) as usize;
                    let crushed = if black_dominates {
                        lum_bin <= 2
                    } else {
                        lum_bin >= 253
                    };
                    if crushed {
                        err_map[(y as usize) * (w as usize) + (x as usize)] = 1.0;
                    }
                }
            }
            let out = diag_dir.join("diag_VIS_TONEMAP_CRUSH.png");
            write_diagnostic_2x2(&ref_img, &cur_img, &err_map, bbox, &out)?;
            diag_png = Some(out);
        }
    }

    Ok(Some(VideoFinding {
        rule_id: "VIS_TONEMAP_CRUSH".into(),
        passed,
        severity: if passed { "info" } else { "error" }.into(),
        message: if passed {
            format!(
                "Luminance distribution matches native_1x (delta_black={delta_black:.3}, delta_white={delta_white:.3})"
            )
        } else {
            format!(
                "Abnormal tonemap/double-gamma crush vs native_1x (delta_black={delta_black:.3}, delta_white={delta_white:.3})"
            )
        },
        metric_value: crush_excess,
        threshold: TONEMAP_CRUSH_DELTA_MAX,
        offending_pixels,
        worst_bbox_px: worst_bbox,
        diagnostic_png: diag_png,
    }))
}

#[inline]
fn sample_row_display_luma(buf: &MmapRqaBuffer, row: &[u8], x: u32, is_srgb: bool) -> Option<f32> {
    let off = (x as usize) * buf.pixel_format().bpp();
    match buf.pixel_format() {
        RqaPixelFormat::Rgba8Unorm => {
            let (r, g, b) = if is_srgb {
                (row[off], row[off + 1], row[off + 2])
            } else {
                (
                    u8_linear_to_srgb(row[off]),
                    u8_linear_to_srgb(row[off + 1]),
                    u8_linear_to_srgb(row[off + 2]),
                )
            };
            Some(luminance_rec709(r as f32, g as f32, b as f32) / 255.0)
        }
        RqaPixelFormat::Bgra8Unorm => {
            let (r, g, b) = if is_srgb {
                (row[off + 2], row[off + 1], row[off])
            } else {
                (
                    u8_linear_to_srgb(row[off + 2]),
                    u8_linear_to_srgb(row[off + 1]),
                    u8_linear_to_srgb(row[off]),
                )
            };
            Some(luminance_rec709(r as f32, g as f32, b as f32) / 255.0)
        }
        RqaPixelFormat::Rgba16f => {
            let rb = u16::from_le_bytes([row[off], row[off + 1]]);
            let gb = u16::from_le_bytes([row[off + 2], row[off + 3]]);
            let bb = u16::from_le_bytes([row[off + 4], row[off + 5]]);
            let ab = u16::from_le_bytes([row[off + 6], row[off + 7]]);
            if (rb & 0x7C00) == 0x7C00
                || (gb & 0x7C00) == 0x7C00
                || (bb & 0x7C00) == 0x7C00
                || (ab & 0x7C00) == 0x7C00
            {
                return None;
            }
            let lut = if is_srgb {
                f16_bits_to_u8
            } else {
                f16_bits_to_srgb_u8
            };
            let r = lut(rb) as f32;
            let g = lut(gb) as f32;
            let b = lut(bb) as f32;
            Some(luminance_rec709(r, g, b) / 255.0)
        }
        RqaPixelFormat::R16f => {
            let bits = u16::from_le_bytes([row[off], row[off + 1]]);
            if (bits & 0x7C00) == 0x7C00 {
                return None;
            }
            let u = if is_srgb {
                f16_bits_to_u8(bits)
            } else {
                f16_bits_to_srgb_u8(bits)
            };
            Some(u as f32 / 255.0)
        }
        RqaPixelFormat::R32f => {
            let v = f32::from_le_bytes([row[off], row[off + 1], row[off + 2], row[off + 3]]);
            if !v.is_finite() {
                return None;
            }
            if is_srgb {
                Some(v.clamp(0.0, 1.0))
            } else {
                Some(f32_linear_to_srgb_u8(v) as f32 / 255.0)
            }
        }
        RqaPixelFormat::R8Unorm => {
            let u = if is_srgb {
                row[off]
            } else {
                u8_linear_to_srgb(row[off])
            };
            Some(u as f32 / 255.0)
        }
    }
}

struct BlankScanAcc {
    finite_count: u64,
    min_luma: f32,
    max_luma: f32,
    active_tiles: u64,
    hist: [u64; 256],
}

impl Default for BlankScanAcc {
    fn default() -> Self {
        Self {
            finite_count: 0,
            min_luma: f32::INFINITY,
            max_luma: f32::NEG_INFINITY,
            active_tiles: 0,
            hist: [0u64; 256],
        }
    }
}

fn rule_solid_or_blank_frame(
    manifest: &DumpManifest,
    base_dir: &Path,
    diag_dir: &Path,
) -> Result<Option<VideoFinding>> {
    let Some(fin_path) = manifest
        .frames
        .iter()
        .find_map(|f| f.buffers.resolve_semantic(RqaSemantic::Final, base_dir))
    else {
        return Ok(None);
    };

    let fin_buf = MmapRqaBuffer::open(&fin_path)?;
    let (w, h) = (fin_buf.width(), fin_buf.height());
    // Preserve backward compatibility for tiny < 16x16 unit-test buffers.
    if w < 16 || h < 16 {
        return Ok(None);
    }

    let is_srgb = fin_buf.is_srgb();
    let stride: usize = if w >= 512 || h >= 512 { 2 } else { 1 };
    let tiles_x = w.div_ceil(TILE_SIZE);
    let tiles_y = h.div_ceil(TILE_SIZE);
    let total_tiles = (tiles_x as usize) * (tiles_y as usize);

    let per_tile: Vec<BlankScanAcc> = (0..total_tiles)
        .into_par_iter()
        .map(|idx| {
            let tx = (idx as u32) % tiles_x;
            let ty = (idx as u32) / tiles_x;
            let x0 = tx * TILE_SIZE;
            let y0 = ty * TILE_SIZE;
            let x1 = (x0 + TILE_SIZE).min(w);
            let y1 = (y0 + TILE_SIZE).min(h);
            let mut acc = BlankScanAcc::default();
            for y in (y0..y1).step_by(stride) {
                let row = fin_buf.row_bytes(y);
                for x in (x0..x1).step_by(stride) {
                    if let Some(luma) = sample_row_display_luma(&fin_buf, row, x, is_srgb) {
                        acc.finite_count += 1;
                        acc.min_luma = acc.min_luma.min(luma);
                        acc.max_luma = acc.max_luma.max(luma);
                        let bin = (luma.clamp(0.0, 1.0) * 255.0).round() as usize;
                        acc.hist[bin.min(255)] += 1;
                    }
                }
            }
            if acc.finite_count > 0 && (acc.max_luma - acc.min_luma) > 0.012 {
                acc.active_tiles = 1;
            }
            acc
        })
        .collect();

    let mut total = BlankScanAcc::default();
    for t in &per_tile {
        total.finite_count += t.finite_count;
        total.active_tiles += t.active_tiles;
        if t.finite_count > 0 {
            total.min_luma = total.min_luma.min(t.min_luma);
            total.max_luma = total.max_luma.max(t.max_luma);
            for (dst, &src) in total.hist.iter_mut().zip(t.hist.iter()) {
                *dst += src;
            }
        }
    }

    // Also sample the 4 corners explicitly when stride > 1 might skip right/bottom edge.
    let corners = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)];
    let mut corner_min = f32::INFINITY;
    let mut corner_max = f32::NEG_INFINITY;
    for (cx, cy) in corners {
        let row = fin_buf.row_bytes(cy);
        if let Some(luma) = sample_row_display_luma(&fin_buf, row, cx, is_srgb) {
            corner_min = corner_min.min(luma);
            corner_max = corner_max.max(luma);
            if total.finite_count > 0 && (luma - total.min_luma).abs().max((luma - total.max_luma).abs()) > 0.012 {
                total.active_tiles = total.active_tiles.max(1);
            }
            total.min_luma = total.min_luma.min(luma);
            total.max_luma = total.max_luma.max(luma);
        }
    }
    if corner_max.is_finite() && corner_min.is_finite() && (corner_max - corner_min) > 0.012 {
        total.active_tiles = total.active_tiles.max(1);
    }

    if total.finite_count == 0 {
        return Ok(Some(VideoFinding {
            rule_id: "VIS_SOLID_OR_BLANK_FRAME".into(),
            passed: true,
            severity: "info".into(),
            message: "Skipped blank-frame check (no finite pixels in Final buffer)".into(),
            metric_value: 0.0,
            threshold: 0.998,
            offending_pixels: 0,
            worst_bbox_px: None,
            diagnostic_png: None,
        }));
    }

    let luma_span = (total.max_luma - total.min_luma).max(0.0);
    let mode_bin = total
        .hist
        .iter()
        .enumerate()
        .max_by_key(|&(_, count)| count)
        .map_or(0, |(idx, _)| idx);

    let narrow_count: u64 = if luma_span <= 0.012 {
        total.finite_count
    } else {
        let lo = mode_bin.saturating_sub(1);
        let hi = (mode_bin + 1).min(255);
        total.hist[lo..=hi].iter().sum()
    };
    let narrow_ratio = narrow_count as f64 / total.finite_count as f64;
    let is_solid_or_blank = narrow_ratio >= 0.998 && total.active_tiles == 0;
    let passed = !is_solid_or_blank;

    let mut offending_pixels = 0u64;
    let mut worst_bbox = None;
    let mut diag_png = None;

    if !passed {
        offending_pixels = (w as u64) * (h as u64);
        let bbox = BBox {
            x: 0,
            y: 0,
            width: w,
            height: h,
        };
        worst_bbox = Some(bbox);
        let cur_img = buffer_to_rgba_image(&fin_buf);
        let err_map = vec![1.0f32; (w as usize) * (h as usize)];
        let out = diag_dir.join("diag_VIS_SOLID_OR_BLANK_FRAME.png");
        write_diagnostic_2x2(&cur_img, &cur_img, &err_map, bbox, &out)?;
        diag_png = Some(out);
    }

    Ok(Some(VideoFinding {
        rule_id: "VIS_SOLID_OR_BLANK_FRAME".into(),
        passed,
        severity: if passed { "info" } else { "error" }.into(),
        message: if passed {
            format!(
                "Final frame has active visual contrast (narrow_ratio={narrow_ratio:.4}, active_tiles={}, luma_span={luma_span:.4})",
                total.active_tiles
            )
        } else {
            format!(
                "Solid/blank frozen Final frame detected: {:.2}% pixels within luma span {luma_span:.4} (mode_bin={mode_bin}, active_tiles=0)",
                narrow_ratio * 100.0
            )
        },
        metric_value: narrow_ratio,
        threshold: 0.998,
        offending_pixels,
        worst_bbox_px: worst_bbox,
        diagnostic_png: diag_png,
    }))
}

pub fn audit_manifest(
    manifest: &DumpManifest,
    base_dir: &Path,
    diag_dir: &Path,
) -> Result<VideoAuditReport> {
    let mut findings = rule_vulkan_and_nan(manifest, base_dir, diag_dir)?;

    if let Some(f) = rule_solid_or_blank_frame(manifest, base_dir, diag_dir)? {
        findings.push(f);
    }
    if let Some(f) = rule_ui_postfx_bleed(manifest, base_dir, diag_dir)? {
        findings.push(f);
    }
    if let Some(f) = rule_ao_over_fog(manifest, base_dir, diag_dir)? {
        findings.push(f);
    }
    if let Some(f) = rule_temporal_flicker(manifest, base_dir, diag_dir)? {
        findings.push(f);
    }
    if let Some(f) = rule_tonemap_crush(manifest, base_dir, diag_dir)? {
        findings.push(f);
    }

    let diagnostics: Vec<PathBuf> = findings
        .iter()
        .filter_map(|f| f.diagnostic_png.clone())
        .collect();
    let passed = findings.iter().all(|f| f.passed);

    Ok(VideoAuditReport {
        passed,
        findings,
        diagnostics,
    })
}

/// Compares a golden `.rqabuf` against a current `.rqabuf` deterministically on 64x64 tiles,
/// optionally writing a 2x2 diagnostic sheet when differences exceed tolerance.
pub fn compare_golden_buffers(
    golden: &MmapRqaBuffer,
    current: &MmapRqaBuffer,
    diag_out: Option<&Path>,
) -> Result<GoldenDiffReport> {
    ensure_same_dims(golden, current, "golden vs current")?;
    let (w, h) = (current.width(), current.height());
    let use_linear = golden.is_srgb() != current.is_srgb();

    let acc = eval_tiles_deterministic(w, h, |x0, y0, x1, y1| {
        let mut local = TileAcc::default();
        for y in y0..y1 {
            for x in x0..x1 {
                let g = read_comparable_rgb(golden, use_linear, x, y);
                let c = read_comparable_rgb(current, use_linear, x, y);
                let dr = (c[0] - g[0]) as f64;
                let dg = (c[1] - g[1]) as f64;
                let db = (c[2] - g[2]) as f64;
                if dr.is_finite() && dg.is_finite() && db.is_finite() {
                    local.sum_sq_err += (dr * dr + dg * dg + db * db) / 3.0;
                } else {
                    local.sum_sq_err += 1.0;
                }
                let err = (c[0] - g[0])
                    .abs()
                    .max((c[1] - g[1]).abs())
                    .max((c[2] - g[2]).abs());
                if err > PIXEL_TOLERANCE || !err.is_finite() {
                    local.record_offending(x, y, err);
                }
            }
        }
        local
    });

    let total_pixels = (w as f64 * h as f64).max(1.0);
    let rmse = finite_metric((acc.sum_sq_err / total_pixels).sqrt());
    let worst_bbox = acc.bbox();
    let mut diagnostic_png = None;

    if let (Some(bbox), Some(out_path)) = (worst_bbox, diag_out) {
        let ref_img = buffer_to_rgba_image(golden);
        let cur_img = buffer_to_rgba_image(current);
        let mut err_map = vec![0.0f32; (w as usize) * (h as usize)];
        for y in 0..h {
            for x in 0..w {
                let g = read_comparable_rgb(golden, use_linear, x, y);
                let c = read_comparable_rgb(current, use_linear, x, y);
                let err = (c[0] - g[0])
                    .abs()
                    .max((c[1] - g[1]).abs())
                    .max((c[2] - g[2]).abs());
                if err > PIXEL_TOLERANCE || !err.is_finite() {
                    err_map[(y as usize) * (w as usize) + (x as usize)] = err;
                }
            }
        }
        write_diagnostic_2x2(&ref_img, &cur_img, &err_map, bbox, out_path)?;
        diagnostic_png = Some(out_path.to_path_buf());
    }

    Ok(GoldenDiffReport {
        passed: acc.offending == 0,
        max_error: finite_metric(acc.max_err as f64),
        rmse,
        offending_pixels: acc.offending,
        worst_bbox_px: worst_bbox,
        diagnostic_png,
    })
}
