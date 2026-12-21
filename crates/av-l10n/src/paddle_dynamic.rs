use crate::{L10nError, Result};
use av_video::BBox;
use image::{RgbaImage, imageops::FilterType};
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

const STAGE0_CELL: u32 = 4;
const CLI_OCR_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_CLI_CAPTURE_BYTES: usize = 512 * 1024;
static TMP_PNG_COUNTER: AtomicU64 = AtomicU64::new(0);
static ORT_ENV_CACHE: OnceLock<std::result::Result<Environment, String>> = OnceLock::new();

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextCandidateBox {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub vertical: bool,
    pub edge_density: f32,
    pub foreground_ratio: f32,
}

impl TextCandidateBox {
    pub fn to_bbox(&self) -> BBox {
        BBox {
            x: self.x,
            y: self.y,
            width: self.width,
            height: self.height,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrTextResult {
    pub text: String,
    pub confidence: f32,
    pub bbox: BBox,
    pub vertical: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PaddleDynamicStatus {
    pub ort_dll_path: Option<PathBuf>,
    pub ort_dll_valid: bool,
    pub models_dir: Option<PathBuf>,
    pub det_model_path: Option<PathBuf>,
    pub rec_model_path: Option<PathBuf>,
    pub dict_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub japan_rec_model_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub japan_dict_path: Option<PathBuf>,
    pub cli_fallback_cmd: Option<String>,
    pub ready: bool,
    pub mode: String,
    pub detail: String,
}

#[inline]
fn luma(p: [u8; 4]) -> f32 {
    (0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32) / 255.0
}

fn clamp_roi(img: &RgbaImage, roi: Option<[u32; 4]>) -> (u32, u32, u32, u32) {
    let (w, h) = img.dimensions();
    match roi {
        Some([rx, ry, rw, rh]) => {
            let x0 = rx.min(w);
            let y0 = ry.min(h);
            let x1 = rx.saturating_add(rw).min(w);
            let y1 = ry.saturating_add(rh).min(h);
            (x0, y0, x1.saturating_sub(x0), y1.saturating_sub(y0))
        }
        None => (0, 0, w, h),
    }
}

/// Stage 0 pure-Rust 0-token text candidate detector using luminance gradients and alpha edges
/// on a 4x4 grid with 1-cell horizontal dilation and connected-component grouping.
pub fn prefilter_text_regions(img: &RgbaImage, roi: Option<[u32; 4]>) -> Vec<TextCandidateBox> {
    let (rx, ry, rw, rh) = clamp_roi(img, roi);
    if rw < 6 || rh < 6 {
        return Vec::new();
    }

    let cols = rw.div_ceil(STAGE0_CELL) as usize;
    let rows = rh.div_ceil(STAGE0_CELL) as usize;
    let mut active = vec![false; rows * cols];

    for cy in 0..rows {
        let y0 = ry + (cy as u32) * STAGE0_CELL;
        let y1 = (y0 + STAGE0_CELL).min(ry + rh);
        for cx in 0..cols {
            let x0 = rx + (cx as u32) * STAGE0_CELL;
            let x1 = (x0 + STAGE0_CELL).min(rx + rw);

            let mut min_l = 1.0f32;
            let mut max_l = 0.0f32;
            let mut min_a = 1.0f32;
            let mut max_a = 0.0f32;
            let mut edges = 0u32;

            for y in y0..y1 {
                for x in x0..x1 {
                    let p = img.get_pixel(x, y).0;
                    let l = luma(p);
                    let a = p[3] as f32 / 255.0;
                    min_l = min_l.min(l);
                    max_l = max_l.max(l);
                    min_a = min_a.min(a);
                    max_a = max_a.max(a);

                    if x + 1 < x1 {
                        let pr = img.get_pixel(x + 1, y).0;
                        let dl = (l - luma(pr)).abs();
                        let da = (a - pr[3] as f32 / 255.0).abs();
                        if dl >= 0.14 || da >= 0.18 {
                            edges += 1;
                        }
                    }
                    if y + 1 < y1 {
                        let pd = img.get_pixel(x, y + 1).0;
                        let dl = (l - luma(pd)).abs();
                        let da = (a - pd[3] as f32 / 255.0).abs();
                        if dl >= 0.14 || da >= 0.18 {
                            edges += 1;
                        }
                    }
                }
            }

            let contrast = (max_l - min_l).max(max_a - min_a);
            if edges >= 2 && contrast >= 0.18 {
                active[cy * cols + cx] = true;
            }
        }
    }

    // 1-cell horizontal dilation to bridge character spacing inside words/lines
    let mut dilated = active.clone();
    for cy in 0..rows {
        for cx in 0..cols {
            if active[cy * cols + cx] {
                if cx > 0 {
                    dilated[cy * cols + (cx - 1)] = true;
                }
                if cx + 1 < cols {
                    dilated[cy * cols + (cx + 1)] = true;
                }
            }
        }
    }

    let mut visited = vec![false; rows * cols];
    let mut queue = VecDeque::new();
    let mut boxes = Vec::new();

    for sy in 0..rows {
        for sx in 0..cols {
            let start = sy * cols + sx;
            if !dilated[start] || visited[start] {
                continue;
            }
            visited[start] = true;
            queue.push_back((sx, sy));

            let mut min_cx = sx;
            let mut max_cx = sx;
            let mut min_cy = sy;
            let mut max_cy = sy;
            let mut active_cells = 0u32;

            while let Some((cx, cy)) = queue.pop_front() {
                if active[cy * cols + cx] {
                    active_cells += 1;
                }
                min_cx = min_cx.min(cx);
                max_cx = max_cx.max(cx);
                min_cy = min_cy.min(cy);
                max_cy = max_cy.max(cy);

                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = cx as isize + dx;
                        let ny = cy as isize + dy;
                        if nx >= 0 && ny >= 0 && (nx as usize) < cols && (ny as usize) < rows {
                            let idx = (ny as usize) * cols + (nx as usize);
                            if dilated[idx] && !visited[idx] {
                                visited[idx] = true;
                                queue.push_back((nx as usize, ny as usize));
                            }
                        }
                    }
                }
            }

            if active_cells == 0 {
                continue;
            }

            let bx0 = rx + (min_cx as u32) * STAGE0_CELL;
            let by0 = ry + (min_cy as u32) * STAGE0_CELL;
            let bx1 = (rx + ((max_cx as u32) + 1) * STAGE0_CELL).min(rx + rw);
            let by1 = (ry + ((max_cy as u32) + 1) * STAGE0_CELL).min(ry + rh);
            let bw = bx1.saturating_sub(bx0);
            let bh = by1.saturating_sub(by0);
            if bw < 6 || bh < 6 {
                continue;
            }

            let (edge_density, foreground_ratio) = measure_box_stats(img, bx0, by0, bw, bh);
            if edge_density < 0.01 {
                continue;
            }

            boxes.push(TextCandidateBox {
                x: bx0,
                y: by0,
                width: bw,
                height: bh,
                vertical: bh > bw.saturating_mul(2) && bh >= 24,
                edge_density,
                foreground_ratio,
            });
        }
    }

    boxes.sort_by_key(|b| (b.y, b.x));
    boxes
}

fn measure_box_stats(img: &RgbaImage, bx: u32, by: u32, bw: u32, bh: u32) -> (f32, f32) {
    let total = (bw as usize) * (bh as usize);
    if total == 0 {
        return (0.0, 0.0);
    }

    let mut hist = [0u32; 16];
    for y in by..by + bh {
        for x in bx..bx + bw {
            let l = luma(img.get_pixel(x, y).0);
            let bin = ((l * 15.0).round() as usize).min(15);
            hist[bin] += 1;
        }
    }
    let bg_bin = hist
        .iter()
        .enumerate()
        .max_by_key(|(_, count)| *count)
        .map(|(idx, _)| idx)
        .unwrap_or(0);
    let bg_l = bg_bin as f32 / 15.0;

    let mut edges = 0usize;
    let mut fg = 0usize;
    for y in by..by + bh {
        for x in bx..bx + bw {
            let p = img.get_pixel(x, y).0;
            let l = luma(p);
            if (l - bg_l).abs() >= 0.14 {
                fg += 1;
            }
            let mut is_edge = false;
            if x + 1 < bx + bw && (l - luma(img.get_pixel(x + 1, y).0)).abs() >= 0.14 {
                is_edge = true;
            }
            if !is_edge && y + 1 < by + bh && (l - luma(img.get_pixel(x, y + 1).0)).abs() >= 0.14 {
                is_edge = true;
            }
            if is_edge {
                edges += 1;
            }
        }
    }

    (edges as f32 / total as f32, fg as f32 / total as f32)
}

pub const REQUIRED_ORT_API_VERSION: u32 = ort::MINOR_VERSION;

#[repr(C)]
struct OrtApiBase {
    get_api: unsafe extern "system" fn(u32) -> *const std::ffi::c_void,
    get_version_string: unsafe extern "system" fn() -> *const std::ffi::c_char,
}

/// Validates `onnxruntime.dll` by loading it, querying `OrtGetApiBase`, reading its
/// version string, and verifying `GetApi(ort::MINOR_VERSION)` returns non-null.
pub fn inspect_ort_dll(path: &Path) -> std::result::Result<String, String> {
    let lib = unsafe { libloading::Library::new(path) }
        .map_err(|e| format!("failed to load {}: {e}", path.display()))?;
    let get_api_base: libloading::Symbol<unsafe extern "system" fn() -> *const OrtApiBase> =
        unsafe { lib.get(b"OrtGetApiBase\0") }.map_err(|e| {
            format!(
                "{} does not export OrtGetApiBase: {e}",
                path.display()
            )
        })?;
    let base = unsafe { get_api_base() };
    if base.is_null() {
        return Err(format!("{} OrtGetApiBase() returned null", path.display()));
    }
    let ver_ptr = unsafe { ((*base).get_version_string)() };
    let ver_str = if ver_ptr.is_null() {
        "unknown".to_string()
    } else {
        let s = unsafe { std::ffi::CStr::from_ptr(ver_ptr) }
            .to_string_lossy()
            .trim()
            .to_string();
        if s.is_empty() {
            "unknown".to_string()
        } else {
            s
        }
    };
    let required_api = ort::MINOR_VERSION;
    let api = unsafe { ((*base).get_api)(required_api) };
    if api.is_null() {
        return Err(format!(
            "onnxruntime.dll v{ver_str} does not support required ORT C API v{required_api} (need v1.{required_api}+)"
        ));
    }
    Ok(ver_str)
}

pub fn validate_ort_dll(path: &Path) -> bool {
    inspect_ort_dll(path).is_ok()
}

fn non_empty_env(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Returns the canonical per-user directory for PaddleOCR v4 ONNX models.
pub fn default_ocr_models_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        if let Some(local) = non_empty_env("LOCALAPPDATA") {
            return Some(
                PathBuf::from(local)
                    .join("agy-vision")
                    .join("models")
                    .join("ppocr_v4"),
            );
        }
        non_empty_env("USERPROFILE").map(|home| {
            PathBuf::from(home)
                .join("AppData")
                .join("Local")
                .join("agy-vision")
                .join("models")
                .join("ppocr_v4")
        })
    }
    #[cfg(not(windows))]
    {
        if let Some(xdg) = non_empty_env("XDG_DATA_HOME") {
            return Some(
                PathBuf::from(xdg)
                    .join("agy-vision")
                    .join("models")
                    .join("ppocr_v4"),
            );
        }
        non_empty_env("HOME").map(|home| {
            PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("agy-vision")
                .join("models")
                .join("ppocr_v4")
        })
    }
}

fn dir_has_any_ocr_asset(dir: &Path) -> bool {
    [
        "ch_PP-OCRv4_det_infer.onnx",
        "det.onnx",
        "japan_rec.onnx",
        "japan_PP-OCRv4_rec_infer.onnx",
        "japan_PP-OCRv3_rec_infer.onnx",
        "ch_PP-OCRv4_rec_infer.onnx",
        "rec.onnx",
        "japan_dict.txt",
        "ppocr_keys_v1.txt",
    ]
    .iter()
    .any(|name| dir.join(name).is_file())
}

fn candidate_models_dirs(models_dir_override: Option<&Path>) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(d) = models_dir_override {
        dirs.push(d.to_path_buf());
    }
    if let Some(d) = non_empty_env("AGY_VISION_OCR_MODELS_DIR") {
        dirs.push(PathBuf::from(d));
    }
    if let Some(default_dir) = default_ocr_models_dir() {
        dirs.push(default_dir);
    }
    if let Some(local) = non_empty_env("LOCALAPPDATA") {
        dirs.push(PathBuf::from(local).join("gametrans").join("ocr_models"));
    }
    dirs.push(PathBuf::from(".gametrans").join("ocr_models"));
    dirs
}

fn probe_ort_candidates(
    candidates: &[PathBuf],
) -> (Option<PathBuf>, bool, Option<String>, Option<String>) {
    let mut ort_dll_path = None;
    let mut ort_dll_valid = false;
    let mut ort_dll_version = None;
    let mut ort_rejected_err = None;
    for cand in candidates {
        let looks_bare = cand == Path::new("onnxruntime.dll");
        if !looks_bare && !cand.is_file() {
            continue;
        }
        match inspect_ort_dll(cand) {
            Ok(ver) => {
                ort_dll_path = Some(cand.clone());
                ort_dll_valid = true;
                ort_dll_version = Some(ver);
                break;
            }
            Err(err) => {
                if ort_dll_path.is_none() && cand.is_file() {
                    ort_dll_path = Some(cand.clone());
                }
                if ort_rejected_err.is_none()
                    && (cand.is_file() || !err.starts_with("failed to load "))
                {
                    ort_rejected_err = Some(err);
                }
            }
        }
    }
    (ort_dll_path, ort_dll_valid, ort_dll_version, ort_rejected_err)
}

/// Probes `onnxruntime.dll` (via `libloading` verifying `OrtGetApiBase().GetApi(ort::MINOR_VERSION)`),
/// PaddleOCR v4 ONNX models, and CLI fallback (`AGY_VISION_OCR_CMD` / `GAMETRANS_STAGE1_OCR_CMD`).
pub fn probe_paddle_dynamic(models_dir_override: Option<&Path>) -> PaddleDynamicStatus {
    let models_dir = if let Some(explicit) = models_dir_override {
        explicit.is_dir().then(|| explicit.to_path_buf())
    } else {
        let model_dirs = candidate_models_dirs(None);
        model_dirs
            .iter()
            .find(|d| d.is_dir() && dir_has_any_ocr_asset(d))
            .cloned()
            .or_else(|| model_dirs.iter().find(|d| d.is_dir()).cloned())
    };

    let mut dll_candidates: Vec<PathBuf> = Vec::new();
    if let Some(env_dll) = non_empty_env("ORT_DYLIB_PATH") {
        dll_candidates.push(PathBuf::from(env_dll));
    }
    if let Some(ref md) = models_dir {
        dll_candidates.push(md.join("onnxruntime.dll"));
        if let Some(parent) = md.parent() {
            dll_candidates.push(parent.join("ort").join("onnxruntime.dll"));
        }
    }
    if let Some(default_dir) = default_ocr_models_dir() {
        dll_candidates.push(default_dir.join("onnxruntime.dll"));
    }
    if let Some(local) = non_empty_env("LOCALAPPDATA") {
        let base = PathBuf::from(local).join("gametrans");
        dll_candidates.push(base.join("ocr_models").join("onnxruntime.dll"));
        dll_candidates.push(base.join("ort").join("onnxruntime.dll"));
    }
    dll_candidates.push(PathBuf::from("onnxruntime.dll"));

    let (ort_dll_path, ort_dll_valid, ort_dll_version, ort_rejected_err) =
        probe_ort_candidates(&dll_candidates);

    let mut det_model_path = None;
    let mut rec_model_path = None;
    let mut dict_path = None;
    let mut japan_rec_model_path = None;
    let mut japan_dict_path = None;

    if let Some(ref md) = models_dir {
        let ch_det = md.join("ch_PP-OCRv4_det_infer.onnx");
        let std_det = md.join("det.onnx");
        if ch_det.is_file() {
            det_model_path = Some(ch_det);
        } else if std_det.is_file() {
            det_model_path = Some(std_det);
        }

        let jp_rec = [
            "japan_rec.onnx",
            "japan_PP-OCRv4_rec_infer.onnx",
            "japan_PP-OCRv3_rec_infer.onnx",
        ]
        .iter()
        .map(|n| md.join(n))
        .find(|p| p.is_file());
        let jp_dict = md.join("japan_dict.txt");
        let jp_dict_opt = jp_dict.is_file().then_some(jp_dict);

        let ch_rec = [
            "ch_PP-OCRv4_rec_infer.onnx",
            "rec.onnx",
        ]
        .iter()
        .map(|n| md.join(n))
        .find(|p| p.is_file());
        let pp_dict = md.join("ppocr_keys_v1.txt");
        let pp_dict_opt = pp_dict.is_file().then_some(pp_dict);

        // When Chinese rec + dict are present, keep them primary and attach Japanese rec + dict
        // as dual recognition pair. If only Japanese assets exist, promote them to primary.
        if let (Some(cr), Some(cd)) = (ch_rec.clone(), pp_dict_opt.clone()) {
            rec_model_path = Some(cr);
            dict_path = Some(cd);
            japan_rec_model_path = jp_rec;
            japan_dict_path = jp_dict_opt;
        } else if let (Some(jr), Some(jd)) = (jp_rec.clone(), jp_dict_opt.clone()) {
            rec_model_path = Some(jr.clone());
            dict_path = Some(jd.clone());
            japan_rec_model_path = Some(jr);
            japan_dict_path = Some(jd);
        } else {
            rec_model_path = ch_rec.or(jp_rec.clone());
            dict_path = pp_dict_opt.or(jp_dict_opt.clone());
            japan_rec_model_path = jp_rec;
            japan_dict_path = jp_dict_opt;
        }
    }

    let cli_fallback_cmd =
        non_empty_env("AGY_VISION_OCR_CMD").or_else(|| non_empty_env("GAMETRANS_STAGE1_OCR_CMD"));

    let has_dual_jp = japan_rec_model_path.is_some()
        && japan_dict_path.is_some()
        && japan_rec_model_path != rec_model_path;

    let (ready, mode, detail) =
        if ort_dll_valid && rec_model_path.is_some() && dict_path.is_some() {
            let ver = ort_dll_version.as_deref().unwrap_or("unknown");
            let dual_tag = if has_dual_jp { " (ZH+JP dual)" } else { "" };
            if det_model_path.is_some() {
                (
                    true,
                    "onnx_full".to_string(),
                    format!("Dynamic onnxruntime.dll v{ver} + PaddleOCR v4 det+rec{dual_tag} ONNX models ready"),
                )
            } else {
                (
                    true,
                    "onnx_stage0_plus_rec".to_string(),
                    format!("Dynamic onnxruntime.dll v{ver} + Stage 0 detector + PaddleOCR v4 rec{dual_tag} ONNX ready"),
                )
            }
        } else if let Some(ref cmd) = cli_fallback_cmd {
            (
                true,
                "cli_fallback".to_string(),
                format!("Using external OCR CLI fallback '{cmd}'"),
            )
        } else {
            let mut missing = Vec::new();
            if !ort_dll_valid {
                if let Some(ref reason) = ort_rejected_err {
                    missing.push(format!("onnxruntime.dll ({reason})"));
                } else {
                    missing.push("onnxruntime.dll (OrtGetApiBase)".to_string());
                }
            }
            if rec_model_path.is_none() {
                missing.push("japan_rec.onnx / ch_PP-OCRv4_rec_infer.onnx".to_string());
            }
            if dict_path.is_none() {
                missing.push("japan_dict.txt / ppocr_keys_v1.txt".to_string());
            }
            (
                false,
                "unavailable".to_string(),
                format!("PaddleOCR dynamic unavailable (missing: {})", missing.join(", ")),
            )
        };

    PaddleDynamicStatus {
        ort_dll_path,
        ort_dll_valid,
        models_dir,
        det_model_path,
        rec_model_path,
        dict_path,
        japan_rec_model_path,
        japan_dict_path,
        cli_fallback_cmd,
        ready,
        mode,
        detail,
    }
}

/// DBNet predicts a shrunk text kernel; PaddleOCR grows it back by `area * ratio / perimeter`.
const DBNET_UNCLIP_RATIO: f32 = 1.5;

/// Extracts candidate text boxes from a DBNet probability map `[ph * pw]`.
pub fn extract_boxes_from_dbnet_map(
    probs: &[f32],
    pw: usize,
    ph: usize,
    orig_w: u32,
    orig_h: u32,
    threshold: f32,
) -> Vec<TextCandidateBox> {
    if pw == 0 || ph == 0 || orig_w == 0 || orig_h == 0 || probs.len() < pw * ph {
        return Vec::new();
    }

    let mut visited = vec![false; pw * ph];
    let mut queue = VecDeque::new();
    let mut boxes = Vec::new();

    for sy in 0..ph {
        for sx in 0..pw {
            let start = sy * pw + sx;
            if visited[start] || probs[start] < threshold {
                continue;
            }
            visited[start] = true;
            queue.push_back((sx, sy));

            let mut min_x = sx;
            let mut max_x = sx;
            let mut min_y = sy;
            let mut max_y = sy;
            let mut count = 0usize;

            while let Some((x, y)) = queue.pop_front() {
                count += 1;
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);

                let neighbors = [
                    (x.wrapping_sub(1), y, x > 0),
                    (x + 1, y, x + 1 < pw),
                    (x, y.wrapping_sub(1), y > 0),
                    (x, y + 1, y + 1 < ph),
                ];
                for (nx, ny, ok) in neighbors {
                    if ok {
                        let idx = ny * pw + nx;
                        if !visited[idx] && probs[idx] >= threshold {
                            visited[idx] = true;
                            queue.push_back((nx, ny));
                        }
                    }
                }
            }

            if count < 4 {
                continue;
            }

            let kw = (max_x - min_x + 1) as f32;
            let kh = (max_y - min_y + 1) as f32;
            let grow = kw * kh * DBNET_UNCLIP_RATIO / (2.0 * (kw + kh));
            let px0 = min_x as f32 - grow;
            let py0 = min_y as f32 - grow;
            let px1 = (max_x + 1) as f32 + grow;
            let py1 = (max_y + 1) as f32 + grow;

            let sx_scale = orig_w as f32 / pw as f32;
            let sy_scale = orig_h as f32 / ph as f32;

            let x0 = (px0 * sx_scale).floor().clamp(0.0, (orig_w - 1) as f32) as u32;
            let y0 = (py0 * sy_scale).floor().clamp(0.0, (orig_h - 1) as f32) as u32;
            let x1 = (px1 * sx_scale).ceil().clamp(1.0, orig_w as f32) as u32;
            let y1 = (py1 * sy_scale).ceil().clamp(1.0, orig_h as f32) as u32;
            let bw = x1.saturating_sub(x0);
            let bh = y1.saturating_sub(y0);
            if bw < 6 || bh < 6 {
                continue;
            }

            let fg_ratio = (count as f32 / (kw * kh)).clamp(0.0, 1.0);
            boxes.push(TextCandidateBox {
                x: x0,
                y: y0,
                width: bw,
                height: bh,
                // Aspect of the kernel: growing evens out the sides and would hide 2-char columns.
                vertical: kh * sy_scale > 2.0 * kw * sx_scale && bh >= 24,
                edge_density: fg_ratio,
                foreground_ratio: fg_ratio,
            });
        }
    }

    boxes.sort_by_key(|b| (b.y, b.x));
    boxes
}

/// Prepares a recognition tensor in NCHW `[1, 3, 48, W]` normalized to `[-1.0, 1.0]`.
/// Vertical boxes are rotated 90 degrees counter-clockwise (`rotate270`).
pub fn prepare_rec_tensor_nchw(crop: &RgbaImage, is_vertical: bool) -> (Vec<f32>, usize, usize) {
    let oriented = if is_vertical {
        image::imageops::rotate270(crop)
    } else {
        crop.clone()
    };

    let (src_w, src_h) = oriented.dimensions();
    let target_h = 48usize;
    let target_w = if src_h == 0 || src_w == 0 {
        16usize
    } else {
        ((src_w as f32 * target_h as f32 / src_h as f32).round() as usize).clamp(16, 640)
    };

    let resized = image::imageops::resize(
        &oriented,
        target_w as u32,
        target_h as u32,
        FilterType::Triangle,
    );

    let plane = target_h * target_w;
    let mut nchw = vec![0.0f32; 3 * plane];
    for y in 0..target_h {
        for x in 0..target_w {
            let [r, g, b, a] = resized.get_pixel(x as u32, y as u32).0;
            let alpha = a as f32 / 255.0;
            let idx = y * target_w + x;
            nchw[idx] = ((r as f32 * alpha) / 127.5) - 1.0;
            nchw[plane + idx] = ((g as f32 * alpha) / 127.5) - 1.0;
            nchw[2 * plane + idx] = ((b as f32 * alpha) / 127.5) - 1.0;
        }
    }

    (nchw, target_h, target_w)
}

/// Greedy CTC decoder following PaddleOCR convention (`0` = blank, `1..=dict.len()` = tokens).
pub fn ctc_greedy_decode(
    logits: &[f32],
    timesteps: usize,
    vocab_size: usize,
    dict: &[String],
) -> (String, f32) {
    if timesteps == 0 || vocab_size == 0 || logits.len() < timesteps * vocab_size {
        return (String::new(), 0.0);
    }

    let mut out = String::new();
    let mut prev_idx: Option<usize> = None;
    let mut conf_sum = 0.0f32;
    let mut conf_count = 0usize;

    for t in 0..timesteps {
        let row = &logits[t * vocab_size..(t + 1) * vocab_size];
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        let mut row_sum = 0.0f32;
        let mut non_neg = true;
        for (i, &v) in row.iter().enumerate() {
            if v < 0.0 || !v.is_finite() {
                non_neg = false;
            }
            if v.is_finite() {
                row_sum += v;
                if v > best_val {
                    best_val = v;
                    best_idx = i;
                }
            }
        }

        let prob = if non_neg && (row_sum - 1.0).abs() < 0.05 {
            best_val.clamp(0.0, 1.0)
        } else {
            let mut exp_sum = 0.0f32;
            for &v in row {
                if v.is_finite() {
                    exp_sum += (v - best_val).exp();
                }
            }
            if exp_sum > 0.0 {
                1.0 / exp_sum
            } else {
                0.0
            }
        };

        if best_idx != 0 && Some(best_idx) != prev_idx {
            if let Some(tok) = dict.get(best_idx - 1) {
                out.push_str(tok);
                conf_sum += prob;
                conf_count += 1;
            } else if best_idx == dict.len() + 1 {
                out.push(' ');
                conf_sum += prob;
                conf_count += 1;
            }
        }
        prev_idx = Some(best_idx);
    }

    let avg_conf = if conf_count > 0 {
        conf_sum / conf_count as f32
    } else {
        0.0
    };
    (out, avg_conf)
}

#[inline]
pub fn is_eastern_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{3000}'..='\u{303F}' // CJK symbols and punctuation
            | '\u{3040}'..='\u{309F}' // Hiragana
            | '\u{30A0}'..='\u{30FF}' // Katakana
            | '\u{31F0}'..='\u{31FF}' // Katakana Phonetic Extensions
            | '\u{FF65}'..='\u{FF9F}' // Halfwidth Katakana
            | '\u{3400}'..='\u{4DBF}' // CJK Extension A
            | '\u{4E00}'..='\u{9FFF}' // CJK Unified Ideographs
            | '\u{F900}'..='\u{FAFF}' // CJK Compatibility Ideographs
            | '\u{AC00}'..='\u{D7AF}' // Hangul Syllables
            | '\u{1100}'..='\u{11FF}' // Hangul Jamo
            | '\u{3130}'..='\u{318F}' // Hangul Compatibility Jamo
    )
}

/// Returns unique untranslated East-Asian characters in `text`, ignoring any listed in `allow_eastern`.
pub fn find_untranslated_eastern_chars(text: &str, allow_eastern: &[char]) -> Vec<char> {
    let mut found = Vec::new();
    for ch in text.chars() {
        if is_eastern_char(ch) && !allow_eastern.contains(&ch) && !found.contains(&ch) {
            found.push(ch);
        }
    }
    found
}

fn get_or_init_ort_env(dll_path: &Path) -> Result<Environment> {
    let res = ORT_ENV_CACHE.get_or_init(|| {
        ort::init_from(dll_path)
            .map_err(|e| format!("ort::init_from({}): {e}", dll_path.display()))
            .and_then(|builder| {
                builder
                    .with_name("agy-vision-l10n")
                    .build()
                    .map_err(|e| format!("ort env build: {e}"))
            })
    });
    res.clone().map_err(L10nError::Ort)
}

fn is_japan_lang_hint(source_lang: Option<&str>) -> bool {
    source_lang.is_some_and(|s| {
        let l = s.trim().to_ascii_lowercase();
        l == "ja" || l == "jp" || l.starts_with("ja-") || l.starts_with("ja_")
    })
}

#[inline]
fn is_eastern_punct_or_dash(ch: char) -> bool {
    matches!(ch, 'ー' | '一' | '・' | '、' | '。')
}

fn eastern_script_count(text: &str) -> usize {
    text.chars()
        .filter(|&ch| is_eastern_char(ch) && !is_eastern_punct_or_dash(ch))
        .count()
}

fn is_stray_eastern_punct_in_latin(text: &str) -> bool {
    let mut east = 0usize;
    let mut only_dash_punct = true;
    let mut latin_alnum = 0usize;
    for ch in text.chars() {
        if is_eastern_char(ch) {
            east += 1;
            if !is_eastern_punct_or_dash(ch) {
                only_dash_punct = false;
            }
        } else if ch.is_alphanumeric() {
            latin_alnum += 1;
        }
    }
    east >= 1 && only_dash_punct && latin_alnum >= 3 && east <= latin_alnum / 2
}

fn run_rec_session(
    rec: &mut Session,
    dict: &[String],
    nchw: Vec<f32>,
    th: usize,
    tw: usize,
) -> Result<(String, f32)> {
    let input_tensor = Tensor::from_array((vec![1usize, 3, th, tw], nchw))
        .map_err(|e| L10nError::Ort(e.to_string()))?;
    let outputs = rec
        .run(ort::inputs![input_tensor])
        .map_err(|e| L10nError::Ort(e.to_string()))?;
    if outputs.len() == 0 {
        return Ok((String::new(), 0.0));
    }
    let (shape, data) = outputs[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| L10nError::Ort(e.to_string()))?;
    if shape.len() < 3 {
        return Ok((String::new(), 0.0));
    }
    let timesteps = shape[shape.len() - 2].max(0) as usize;
    let vocab = shape[shape.len() - 1].max(0) as usize;
    Ok(ctc_greedy_decode(data, timesteps, vocab, dict))
}

/// Selects the stronger recognition result between the primary (CH/EN) and Japanese (JP/EN) models,
/// preventing single em-dash->choonpu (`—` -> `ー`) hallucinations on clean Latin text while favoring
/// genuine multi-character Kana/Kanji/Hanzi detections.
pub fn select_dual_ocr_candidate(ch: (String, f32), jp: (String, f32)) -> (String, f32) {
    let (ch_text, ch_conf) = ch;
    let (jp_text, jp_conf) = jp;
    let ch_empty = ch_text.trim().is_empty();
    let jp_empty = jp_text.trim().is_empty();
    if ch_empty {
        return (jp_text, jp_conf);
    }
    if jp_empty {
        return (ch_text, ch_conf);
    }

    let ch_east = ch_text.chars().filter(|&c| is_eastern_char(c)).count();
    let ch_script = eastern_script_count(&ch_text);
    let jp_script = eastern_script_count(&jp_text);
    let jp_stray = is_stray_eastern_punct_in_latin(&jp_text);

    if jp_stray && ch_east == 0 && ch_conf >= 0.70 {
        return (ch_text, ch_conf);
    }
    if jp_script >= 2 && jp_conf >= 0.72 && (ch_script == 0 || jp_conf > ch_conf) {
        return (jp_text, jp_conf);
    }
    if ch_script >= 2 && ch_conf >= 0.72 && (jp_script == 0 || ch_conf >= jp_conf) {
        return (ch_text, ch_conf);
    }
    if !jp_stray && jp_conf > ch_conf + 0.03 {
        (jp_text, jp_conf)
    } else {
        (ch_text, ch_conf)
    }
}

pub struct PaddleDynamicEngine {
    pub status: PaddleDynamicStatus,
    det_session: Option<Session>,
    rec_session: Option<Session>,
    dict: Vec<String>,
    japan_rec_session: Option<Session>,
    japan_dict: Vec<String>,
}

impl PaddleDynamicEngine {
    pub fn try_load(models_dir_override: Option<&Path>) -> Option<Self> {
        let status = probe_paddle_dynamic(models_dir_override);
        if !status.ready {
            return None;
        }
        if status.mode == "cli_fallback" {
            return Some(Self {
                status,
                det_session: None,
                rec_session: None,
                dict: Vec::new(),
                japan_rec_session: None,
                japan_dict: Vec::new(),
            });
        }

        let dll = status.ort_dll_path.as_ref()?;
        let rec_path = status.rec_model_path.as_ref()?;
        let dict_path = status.dict_path.as_ref()?;

        let env = get_or_init_ort_env(dll).ok()?;
        let dict_raw = std::fs::read_to_string(dict_path).ok()?;
        let dict: Vec<String> = dict_raw
            .lines()
            .map(|l| l.trim_end_matches(&['\r', '\n'][..]).to_string())
            .collect();

        let rec_session = Session::builder(&env)
            .ok()?
            .commit_from_file(rec_path)
            .ok()?;

        let det_session = status
            .det_model_path
            .as_ref()
            .and_then(|p| Session::builder(&env).ok()?.commit_from_file(p).ok());

        let (japan_rec_session, japan_dict) = if let (Some(jp_rec_path), Some(jp_dict_path)) =
            (status.japan_rec_model_path.as_ref(), status.japan_dict_path.as_ref())
            && jp_rec_path != rec_path
        {
            match (
                std::fs::read_to_string(jp_dict_path),
                Session::builder(&env).and_then(|mut b| b.commit_from_file(jp_rec_path)),
            ) {
                (Ok(raw), Ok(sess)) => {
                    let jd = raw
                        .lines()
                        .map(|l| l.trim_end_matches(&['\r', '\n'][..]).to_string())
                        .collect();
                    (Some(sess), jd)
                }
                _ => (None, Vec::new()),
            }
        } else {
            (None, Vec::new())
        };

        Some(Self {
            status,
            det_session,
            rec_session: Some(rec_session),
            dict,
            japan_rec_session,
            japan_dict,
        })
    }

    pub fn recognize_image(
        &mut self,
        img: &RgbaImage,
        roi: Option<[u32; 4]>,
    ) -> Result<Vec<OcrTextResult>> {
        self.recognize_image_for_lang(img, roi, None)
    }

    pub fn recognize_image_for_lang(
        &mut self,
        img: &RgbaImage,
        roi: Option<[u32; 4]>,
        source_lang: Option<&str>,
    ) -> Result<Vec<OcrTextResult>> {
        if self.status.mode == "cli_fallback" {
            return self.recognize_via_cli(img, roi);
        }

        let (rx, ry, rw, rh) = clamp_roi(img, roi);
        if rw < 6 || rh < 6 {
            return Ok(Vec::new());
        }

        let boxes = if self.det_session.is_some() {
            let sub = image::imageops::crop_imm(img, rx, ry, rw, rh).to_image();
            let mut det_boxes = self.run_det(&sub)?;
            for b in &mut det_boxes {
                b.x += rx;
                b.y += ry;
            }
            if det_boxes.is_empty() {
                prefilter_text_regions(img, roi)
            } else {
                det_boxes
            }
        } else {
            prefilter_text_regions(img, roi)
        };

        let Some(ref mut rec) = self.rec_session else {
            return Ok(Vec::new());
        };
        let prefer_jp = is_japan_lang_hint(source_lang) && self.japan_rec_session.is_some();

        let mut results = Vec::new();
        for b in boxes {
            let crop = image::imageops::crop_imm(img, b.x, b.y, b.width, b.height).to_image();
            let (nchw, th, tw) = prepare_rec_tensor_nchw(&crop, b.vertical);

            let (text, conf) = if let Some(ref mut jp_rec) = self.japan_rec_session {
                if prefer_jp {
                    let jp_res = run_rec_session(jp_rec, &self.japan_dict, nchw.clone(), th, tw)?;
                    let jp_script = eastern_script_count(&jp_res.0);
                    let need_ch = jp_res.0.trim().is_empty()
                        || jp_res.1 < 0.85
                        || jp_script == 0
                        || is_stray_eastern_punct_in_latin(&jp_res.0);
                    if need_ch {
                        let ch_res = run_rec_session(rec, &self.dict, nchw, th, tw)?;
                        select_dual_ocr_candidate(ch_res, jp_res)
                    } else {
                        jp_res
                    }
                } else {
                    let ch_res = run_rec_session(rec, &self.dict, nchw.clone(), th, tw)?;
                    let ch_east = ch_res.0.chars().filter(|&c| is_eastern_char(c)).count();
                    let ch_script = eastern_script_count(&ch_res.0);
                    let ch_latin_alnum = ch_res
                        .0
                        .chars()
                        .filter(|c| c.is_alphanumeric() && !is_eastern_char(*c))
                        .count();
                    let confident_latin = ch_east == 0 && ch_res.1 >= 0.90 && ch_latin_alnum >= 3;
                    let confident_east = ch_script >= 2 && ch_res.1 >= 0.85;
                    let need_jp = ch_res.0.trim().is_empty() || (!confident_latin && !confident_east);
                    if need_jp {
                        let jp_res = run_rec_session(jp_rec, &self.japan_dict, nchw, th, tw)?;
                        select_dual_ocr_candidate(ch_res, jp_res)
                    } else {
                        ch_res
                    }
                }
            } else {
                run_rec_session(rec, &self.dict, nchw, th, tw)?
            };

            if !text.trim().is_empty() {
                results.push(OcrTextResult {
                    text,
                    confidence: conf,
                    bbox: b.to_bbox(),
                    vertical: b.vertical,
                });
            }
        }

        Ok(results)
    }

    fn run_det(&mut self, sub: &RgbaImage) -> Result<Vec<TextCandidateBox>> {
        let Some(ref mut det) = self.det_session else {
            return Ok(Vec::new());
        };
        let (ow, oh) = sub.dimensions();
        let max_side = 960.0f32;
        let ratio = if ow.max(oh) as f32 > max_side {
            max_side / ow.max(oh) as f32
        } else {
            1.0
        };
        let rw = (((ow as f32 * ratio) / 32.0).ceil() as u32).max(1) * 32;
        let rh = (((oh as f32 * ratio) / 32.0).ceil() as u32).max(1) * 32;
        let resized = image::imageops::resize(sub, rw, rh, FilterType::Triangle);

        let plane = (rw as usize) * (rh as usize);
        let mut nchw = vec![0.0f32; 3 * plane];
        let mean = [0.485f32, 0.456, 0.406];
        let std = [0.229f32, 0.224, 0.225];
        for y in 0..rh as usize {
            for x in 0..rw as usize {
                let [r, g, b, _] = resized.get_pixel(x as u32, y as u32).0;
                let idx = y * (rw as usize) + x;
                nchw[idx] = (r as f32 / 255.0 - mean[0]) / std[0];
                nchw[plane + idx] = (g as f32 / 255.0 - mean[1]) / std[1];
                nchw[2 * plane + idx] = (b as f32 / 255.0 - mean[2]) / std[2];
            }
        }

        let input_tensor = Tensor::from_array((vec![1usize, 3, rh as usize, rw as usize], nchw))
            .map_err(|e| L10nError::Ort(e.to_string()))?;
        let outputs = det
            .run(ort::inputs![input_tensor])
            .map_err(|e| L10nError::Ort(e.to_string()))?;
        if outputs.len() == 0 {
            return Ok(Vec::new());
        }
        let (shape, probs) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| L10nError::Ort(e.to_string()))?;
        if shape.len() < 2 {
            return Ok(Vec::new());
        }
        let ph = shape[shape.len() - 2].max(0) as usize;
        let pw = shape[shape.len() - 1].max(0) as usize;
        Ok(extract_boxes_from_dbnet_map(probs, pw, ph, ow, oh, 0.3))
    }

    fn recognize_via_cli(
        &self,
        img: &RgbaImage,
        roi: Option<[u32; 4]>,
    ) -> Result<Vec<OcrTextResult>> {
        self.recognize_via_cli_with_timeout(img, roi, CLI_OCR_TIMEOUT)
    }

    fn recognize_via_cli_with_timeout(
        &self,
        img: &RgbaImage,
        roi: Option<[u32; 4]>,
        timeout: Duration,
    ) -> Result<Vec<OcrTextResult>> {
        let Some(ref cmd_raw) = self.status.cli_fallback_cmd else {
            return Ok(Vec::new());
        };
        let (rx, ry, rw, rh) = clamp_roi(img, roi);
        if rw < 6 || rh < 6 {
            return Ok(Vec::new());
        }

        let parts = parse_cli_command(cmd_raw);
        let Some((prog, args)) = parts.split_first() else {
            return Ok(Vec::new());
        };

        let sub = image::imageops::crop_imm(img, rx, ry, rw, rh).to_image();
        let id = TMP_PNG_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path = std::env::temp_dir().join(format!(
            "agy_vision_ocr_{}_{}.png",
            std::process::id(),
            id
        ));
        sub.save_with_format(&tmp_path, image::ImageFormat::Png)?;
        let _guard = TempFileGuard(&tmp_path);

        let (status, stdout, stderr) = run_cli_capture(prog, args, &tmp_path, timeout)?;
        if !status.success() {
            return Err(L10nError::Ort(format!(
                "OCR CLI fallback exited with {status}: {}",
                stderr.trim()
            )));
        }

        let trimmed = stdout.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }

        #[derive(Deserialize)]
        struct CliOcrItem {
            #[serde(default)]
            text: String,
            #[serde(default)]
            confidence: f32,
            #[serde(default)]
            x: u32,
            #[serde(default)]
            y: u32,
            #[serde(default)]
            w: u32,
            #[serde(default)]
            h: u32,
            #[serde(default)]
            vertical: bool,
        }

        if let Ok(items) = serde_json::from_str::<Vec<CliOcrItem>>(trimmed) {
            return Ok(items
                .into_iter()
                .filter(|it| !it.text.trim().is_empty())
                .map(|it| OcrTextResult {
                    text: it.text,
                    confidence: it.confidence,
                    bbox: BBox {
                        x: rx + it.x,
                        y: ry + it.y,
                        width: if it.w > 0 { it.w } else { rw },
                        height: if it.h > 0 { it.h } else { rh },
                    },
                    vertical: it.vertical,
                })
                .collect());
        }

        if let Ok(single) = serde_json::from_str::<CliOcrItem>(trimmed)
            && !single.text.trim().is_empty()
        {
            return Ok(vec![OcrTextResult {
                text: single.text,
                confidence: single.confidence,
                bbox: BBox {
                    x: rx + single.x,
                    y: ry + single.y,
                    width: if single.w > 0 { single.w } else { rw },
                    height: if single.h > 0 { single.h } else { rh },
                },
                vertical: single.vertical,
            }]);
        }

        Ok(Vec::new())
    }
}

struct TempFileGuard<'a>(&'a Path);

impl Drop for TempFileGuard<'_> {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(self.0);
    }
}

fn parse_cli_command(cmd_raw: &str) -> Vec<String> {
    let trimmed = cmd_raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if Path::new(trimmed).is_file() {
        return vec![trimmed.to_string()];
    }
    let mut args = Vec::new();
    let mut cur = String::new();
    let mut in_token = false;
    let mut quote: Option<char> = None;
    let mut chars = trimmed.chars().peekable();
    while let Some(ch) = chars.next() {
        match quote {
            Some(q) => {
                if ch == q {
                    quote = None;
                } else if q == '"' && ch == '\\' && chars.peek() == Some(&'"') {
                    cur.push(chars.next().unwrap());
                } else {
                    cur.push(ch);
                }
            }
            None => {
                if ch.is_whitespace() {
                    if in_token {
                        args.push(std::mem::take(&mut cur));
                        in_token = false;
                    }
                } else if ch == '"' || ch == '\'' {
                    quote = Some(ch);
                    in_token = true;
                } else {
                    cur.push(ch);
                    in_token = true;
                }
            }
        }
    }
    if in_token {
        args.push(cur);
    }
    args
}

fn drain_pipe_bounded<R: Read>(mut reader: R) -> String {
    let mut kept = Vec::new();
    let mut buf = [0u8; 4096];
    while let Ok(n) = reader.read(&mut buf) {
        if n == 0 {
            break;
        }
        if kept.len() < MAX_CLI_CAPTURE_BYTES {
            let take = (MAX_CLI_CAPTURE_BYTES - kept.len()).min(n);
            kept.extend_from_slice(&buf[..take]);
        }
    }
    String::from_utf8_lossy(&kept).into_owned()
}

fn kill_child_tree(child: &mut Child) {
    #[cfg(windows)]
    {
        let pid = child.id().to_string();
        let _ = Command::new("taskkill")
            .args(["/F", "/T", "/PID", &pid])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn run_cli_capture(
    prog: &str,
    args: &[String],
    img_path: &Path,
    timeout: Duration,
) -> Result<(std::process::ExitStatus, String, String)> {
    let mut child = Command::new(prog)
        .args(args)
        .arg(img_path)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;

    let out_h = child
        .stdout
        .take()
        .map(|s| std::thread::spawn(move || drain_pipe_bounded(s)));
    let err_h = child
        .stderr
        .take()
        .map(|s| std::thread::spawn(move || drain_pipe_bounded(s)));

    let start = Instant::now();
    let status = loop {
        if let Some(st) = child.try_wait()? {
            break st;
        }
        if start.elapsed() >= timeout {
            kill_child_tree(&mut child);
            let _ = out_h.and_then(|h| h.join().ok());
            let _ = err_h.and_then(|h| h.join().ok());
            return Err(L10nError::Ort(format!(
                "OCR CLI fallback '{prog}' timed out after {:.1}s",
                timeout.as_secs_f64()
            )));
        }
        std::thread::sleep(Duration::from_millis(10));
    };

    let stdout = out_h.and_then(|h| h.join().ok()).unwrap_or_default();
    let stderr = err_h.and_then(|h| h.join().ok()).unwrap_or_default();
    Ok((status, stdout, stderr))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_command_parser_handles_quotes_and_spaces() {
        let parsed = parse_cli_command(
            r#""C:\Program Files\OCR\paddle.exe" "C:\My Models\run.py" --lang 'pt-BR' --flag="a b""#,
        );
        assert_eq!(
            parsed,
            vec![
                r"C:\Program Files\OCR\paddle.exe",
                r"C:\My Models\run.py",
                "--lang",
                "pt-BR",
                "--flag=a b"
            ]
        );
    }

    #[test]
    fn cli_fallback_times_out_cleanly_without_hanging() {
        #[cfg(windows)]
        let cmd = "powershell -NoProfile -Command \"Start-Sleep -Seconds 30; #\"".to_string();
        #[cfg(not(windows))]
        let cmd = "sh -c \"sleep 30\"".to_string();

        let engine = PaddleDynamicEngine {
            status: PaddleDynamicStatus {
                ort_dll_path: None,
                ort_dll_valid: false,
                models_dir: None,
                det_model_path: None,
                rec_model_path: None,
                dict_path: None,
                japan_rec_model_path: None,
                japan_dict_path: None,
                cli_fallback_cmd: Some(cmd),
                ready: true,
                mode: "cli_fallback".into(),
                detail: "test".into(),
            },
            det_session: None,
            rec_session: None,
            dict: Vec::new(),
            japan_rec_session: None,
            japan_dict: Vec::new(),
        };
        let img = RgbaImage::new(32, 16);
        let err = engine
            .recognize_via_cli_with_timeout(&img, None, Duration::from_millis(250))
            .unwrap_err();
        assert!(err.to_string().contains("timed out"), "got: {err}");
    }

    #[test]
    fn inspect_ort_dll_rejects_invalid_and_captures_rejection_detail() {
        let missing = std::env::temp_dir().join("agy_vision_missing_ort_12345.dll");
        assert!(!validate_ort_dll(&missing));
        assert!(inspect_ort_dll(&missing).is_err());

        let dir = tempfile::tempdir().unwrap();
        let fake_dll = dir.path().join("onnxruntime.dll");
        std::fs::write(&fake_dll, b"not-a-pe-dll").unwrap();
        let (_path, valid, _ver, rejected) = probe_ort_candidates(&[fake_dll]);
        assert!(!valid);
        assert!(rejected.is_some());

        #[cfg(windows)]
        {
            let sys_dll = Path::new(r"C:\Windows\System32\onnxruntime.dll");
            if sys_dll.is_file() {
                let err = inspect_ort_dll(sys_dll).unwrap_err();
                assert!(
                    err.contains("does not support required ORT C API"),
                    "expected ORT C API mismatch for System32 v1.17, got: {err}"
                );
                assert!(!validate_ort_dll(sys_dll));

                let (_p, valid, _v, rejected) =
                    probe_ort_candidates(&[PathBuf::from("onnxruntime.dll")]);
                assert!(!valid);
                assert!(
                    rejected
                        .as_deref()
                        .is_some_and(|r| r.contains("does not support required ORT C API")),
                    "expected rejection detail for bare System32 onnxruntime.dll, got: {rejected:?}"
                );
            }
        }
    }
}
