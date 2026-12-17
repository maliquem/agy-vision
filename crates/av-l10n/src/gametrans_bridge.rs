use crate::{L10nError, Result};
use av_format::{DumpManifest, ExpectedTextBox, L10nSpec, resolve_binary_blake3};
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

pub const PT_BR_DIACRITICS: &[char] = &[
    'á', 'à', 'â', 'ã', 'é', 'ê', 'í', 'ó', 'ô', 'õ', 'ú', 'ç', 'Á', 'À', 'Â', 'Ã', 'É', 'Ê',
    'Í', 'Ó', 'Ô', 'Õ', 'Ú', 'Ç',
];

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PreparedEntryCompat {
    #[serde(default)]
    pub scene_id: String,
    #[serde(default)]
    pub line_id: String,
    #[serde(default)]
    pub box_name: String,
    #[serde(default)]
    pub protected: bool,
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub raw_translation: String,
    #[serde(default)]
    pub normalized_text: String,
    #[serde(default)]
    pub wrapped_text: String,
    #[serde(default)]
    pub pages: Vec<Vec<String>>,
    #[serde(default)]
    pub max_line_px: f32,
    #[serde(default)]
    pub max_line_chars: u32,
    #[serde(default)]
    pub line_count: u32,
    #[serde(default)]
    pub page_count: u32,
    #[serde(default)]
    pub box_w_px: f32,
    #[serde(default)]
    pub box_h_px: f32,
    #[serde(default)]
    pub expansion_ratio: f32,
    #[serde(default)]
    pub ok: bool,
}

impl PreparedEntryCompat {
    pub fn resolved_expected_text(&self, page_index: usize) -> Option<String> {
        if let Some(page) = self.pages.get(page_index) {
            let joined = page.join("\n");
            if !joined.trim().is_empty() {
                return Some(joined);
            }
        }
        for cand in [
            &self.wrapped_text,
            &self.normalized_text,
            &self.raw_translation,
        ] {
            if !cand.trim().is_empty() {
                return Some(cand.clone());
            }
        }
        None
    }

    pub fn full_corpus_text(&self) -> String {
        if !self.pages.is_empty() {
            return self
                .pages
                .iter()
                .map(|p| p.join("\n"))
                .collect::<Vec<_>>()
                .join("\n");
        }
        self.resolved_expected_text(0).unwrap_or_default()
    }

    pub fn expansion_score(&self) -> f32 {
        let width_fill = if self.box_w_px > 0.0 {
            self.max_line_px / self.box_w_px
        } else {
            0.0
        };
        self.expansion_ratio.max(width_fill)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReportEntryCompat {
    #[serde(default)]
    pub scene_id: String,
    #[serde(default)]
    pub line_id: String,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub message: String,
}

fn deserialize_char_u32_map<'de, D>(deserializer: D) -> std::result::Result<BTreeMap<char, u32>, D::Error>
where
    D: Deserializer<'de>,
{
    let raw: BTreeMap<String, u32> = BTreeMap::deserialize(deserializer)?;
    let mut out = BTreeMap::new();
    for (k, v) in raw {
        if let Some(ch) = k.chars().next() {
            out.insert(ch, v);
        }
    }
    Ok(out)
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FontMetricsCompat {
    #[serde(default, deserialize_with = "deserialize_char_u32_map")]
    pub glyph_widths: BTreeMap<char, u32>,
    #[serde(default)]
    pub space_px: u32,
    #[serde(default)]
    pub default_glyph_px: u32,
    #[serde(default)]
    pub tracking_px: i32,
    #[serde(default)]
    pub line_height_px: u32,
    #[serde(default)]
    pub cell_w: u32,
    #[serde(default)]
    pub cell_h: u32,
    #[serde(default)]
    pub cols: u32,
    #[serde(default)]
    pub charset: String,
}

impl FontMetricsCompat {
    pub fn effective_default_glyph_px(&self) -> f32 {
        if self.default_glyph_px > 0 {
            self.default_glyph_px as f32
        } else if self.cell_w > 0 {
            self.cell_w as f32
        } else {
            7.0
        }
    }

    pub fn effective_space_px(&self) -> f32 {
        if self.space_px > 0 {
            self.space_px as f32
        } else {
            (self.effective_default_glyph_px() * 0.5).max(3.0)
        }
    }

    pub fn effective_cell_h(&self) -> f32 {
        if self.cell_h > 0 {
            self.cell_h as f32
        } else if self.line_height_px > 0 {
            self.line_height_px as f32
        } else {
            12.0
        }
    }

    pub fn measure_line_px(&self, clean_line: &str) -> f32 {
        let def_w = self.effective_default_glyph_px();
        let sp_w = self.effective_space_px();
        let mut total = 0.0f32;
        for ch in clean_line.chars() {
            if ch.is_whitespace() {
                total += sp_w;
            } else {
                let w = self
                    .glyph_widths
                    .get(&ch)
                    .copied()
                    .map(|v| v as f32)
                    .unwrap_or(def_w);
                total += (w + self.tracking_px as f32).max(1.0);
            }
        }
        total
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FmvCueCompat {
    #[serde(default)]
    pub index: u32,
    #[serde(default)]
    pub start_ms: u64,
    #[serde(default)]
    pub end_ms: u64,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub skip: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct L10nSampleCheckpoint {
    pub qa_scene_id: String,
    pub category: String,
    pub covered_diacritics: Vec<char>,
    pub manifest: DumpManifest,
    pub manifest_path: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct L10nSamplingPlan {
    pub project_id: String,
    pub binary_blake3: String,
    pub target_lang: String,
    pub prepared_json_path: PathBuf,
    pub total_entries_scanned: usize,
    pub covered_diacritics: Vec<char>,
    pub missing_corpus_diacritics: Vec<char>,
    pub checkpoints: Vec<L10nSampleCheckpoint>,
}

fn read_clean_text(path: &Path) -> Result<String> {
    let raw = std::fs::read_to_string(path)?;
    Ok(raw.strip_prefix('\u{feff}').unwrap_or(&raw).to_string())
}

pub fn load_prepared_entries(path: &Path) -> Result<Vec<PreparedEntryCompat>> {
    let clean = read_clean_text(path)?;
    let val: serde_json::Value = serde_json::from_str(&clean)?;
    if val.is_array() {
        return Ok(serde_json::from_value(val)?);
    }
    if let Some(obj) = val.as_object() {
        for key in ["entries", "lines", "items", "records"] {
            if let Some(arr) = obj.get(key) {
                return Ok(serde_json::from_value(arr.clone())?);
            }
        }
    }
    Err(L10nError::InvalidSpec(format!(
        "unsupported prepared JSON shape in {}",
        path.display()
    )))
}

pub fn load_report_entries(path: &Path) -> Result<Vec<ReportEntryCompat>> {
    let clean = read_clean_text(path)?;
    let val: serde_json::Value = serde_json::from_str(&clean)?;
    if val.is_array() {
        return Ok(serde_json::from_value(val)?);
    }
    if let Some(obj) = val.as_object() {
        for key in ["entries", "issues", "items", "lines"] {
            if let Some(arr) = obj.get(key) {
                return Ok(serde_json::from_value(arr.clone())?);
            }
        }
    }
    Ok(Vec::new())
}

pub fn load_font_metrics(path: &Path) -> Result<FontMetricsCompat> {
    let clean = read_clean_text(path)?;
    Ok(serde_json::from_str(&clean)?)
}

fn parse_srt_timestamp_ms(s: &str) -> Option<u64> {
    let norm = s.trim().replace(',', ".");
    let mut parts = norm.split(':');
    let h: u64 = parts.next()?.trim().parse().ok()?;
    let m: u64 = parts.next()?.trim().parse().ok()?;
    let sec_ms = parts.next()?.trim();
    let (sec, ms) = if let Some((a, b)) = sec_ms.split_once('.') {
        let s_val: u64 = a.parse().ok()?;
        if b.is_empty() || !b.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
        let mut ms_str: String = b.chars().take(3).collect();
        while ms_str.len() < 3 {
            ms_str.push('0');
        }
        let ms_val: u64 = ms_str.parse().ok()?;
        (s_val, ms_val)
    } else {
        (sec_ms.parse().ok()?, 0)
    };
    Some(((h * 3600 + m * 60 + sec) * 1000) + ms)
}

fn parse_srt(text: &str) -> Vec<FmvCueCompat> {
    let mut cues = Vec::new();
    let normalized = text.replace("\r\n", "\n");
    for block in normalized.split("\n\n") {
        let lines: Vec<&str> = block
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        if lines.is_empty() {
            continue;
        }
        let Some(arrow_pos) = lines.iter().position(|l| l.contains("-->")) else {
            continue;
        };
        let index: u32 = if arrow_pos > 0 {
            lines[arrow_pos - 1].parse().unwrap_or((cues.len() + 1) as u32)
        } else {
            (cues.len() + 1) as u32
        };
        let Some((lhs, rhs)) = lines[arrow_pos].split_once("-->") else {
            continue;
        };
        let rhs_time = rhs.split_whitespace().next().unwrap_or(rhs);
        let (Some(start_ms), Some(end_ms)) = (
            parse_srt_timestamp_ms(lhs),
            parse_srt_timestamp_ms(rhs_time),
        ) else {
            continue;
        };
        let cue_text = lines[arrow_pos + 1..].join("\n");
        cues.push(FmvCueCompat {
            index,
            start_ms,
            end_ms,
            text: cue_text,
            skip: false,
        });
    }
    cues
}

pub fn load_fmv_cues(path: &Path) -> Result<Vec<FmvCueCompat>> {
    let clean = read_clean_text(path)?;
    let is_srt = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("srt"))
        || (!clean.trim_start().starts_with('{') && !clean.trim_start().starts_with('['));

    if is_srt {
        return Ok(parse_srt(&clean));
    }

    #[derive(Deserialize)]
    struct RawCue {
        #[serde(default)]
        index: u32,
        #[serde(default)]
        start_ms: Option<u64>,
        #[serde(default)]
        end_ms: Option<u64>,
        #[serde(default)]
        start_sec: Option<f64>,
        #[serde(default)]
        end_sec: Option<f64>,
        #[serde(default)]
        text: String,
        #[serde(default)]
        skip: bool,
    }

    let val: serde_json::Value = serde_json::from_str(&clean)?;
    let raw_list: Vec<RawCue> = if val.is_array() {
        serde_json::from_value(val)?
    } else if let Some(obj) = val.as_object() {
        let mut found = None;
        for key in ["cues", "entries", "subtitles", "items"] {
            if let Some(arr) = obj.get(key) {
                found = Some(serde_json::from_value(arr.clone())?);
                break;
            }
        }
        found.unwrap_or_default()
    } else {
        Vec::new()
    };

    Ok(raw_list
        .into_iter()
        .enumerate()
        .map(|(i, c)| {
            let start_ms = c
                .start_ms
                .or_else(|| c.start_sec.map(|s| (s.max(0.0) * 1000.0).round() as u64))
                .unwrap_or(0);
            let end_ms = c
                .end_ms
                .or_else(|| c.end_sec.map(|s| (s.max(0.0) * 1000.0).round() as u64))
                .unwrap_or(start_ms);
            FmvCueCompat {
                index: if c.index > 0 { c.index } else { (i + 1) as u32 },
                start_ms,
                end_ms,
                text: c.text,
                skip: c.skip,
            }
        })
        .collect())
}

fn sanitize_id_part(s: &str) -> String {
    let out: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    if out.is_empty() {
        "item".to_string()
    } else {
        out
    }
}

fn entry_diacritics(entry: &PreparedEntryCompat) -> BTreeSet<char> {
    let text = entry.full_corpus_text();
    let mut set = BTreeSet::new();
    for ch in text.chars() {
        if PT_BR_DIACRITICS.contains(&ch) {
            set.insert(ch);
        }
    }
    set
}

fn classify_role(entry: &PreparedEntryCompat) -> Option<&'static str> {
    let b = entry.box_name.to_ascii_lowercase();
    let s = entry.scene_id.to_ascii_lowercase();
    if s.starts_with("gfx_") || s.starts_with("tex_") || b == "graphic" {
        Some("graphic_textures")
    } else if b.contains("fmv")
        || b.contains("subtitle")
        || s.contains("fmv")
        || s.contains("subtitle")
        || s.contains("cutscene")
    {
        Some("fmv_subtitles")
    } else if matches!(
        b.as_str(),
        "menu" | "choice" | "save_slot" | "item" | "skill" | "battle"
    ) || s.contains("menu")
        || s.contains("save_slot")
    {
        Some("fixed_ui_boxes")
    } else {
        None
    }
}

fn absolutize_path(p: &Path) -> PathBuf {
    std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf())
}

#[allow(clippy::too_many_arguments)]
pub fn build_l10n_sampling_plan(
    project_id: &str,
    prepared_json_path: &Path,
    target_lang: &str,
    binary_path: Option<&Path>,
    binary_blake3: Option<&str>,
    font_atlas_path: Option<&Path>,
    font_widths_path: Option<&Path>,
    out_dir: Option<&Path>,
    max_samples: usize,
) -> Result<L10nSamplingPlan> {
    if project_id.trim().is_empty() {
        return Err(L10nError::InvalidSpec("project_id must not be empty".into()));
    }
    let prepared_json_abs = absolutize_path(prepared_json_path);
    let binary_abs = binary_path.map(absolutize_path);
    let font_atlas_abs = font_atlas_path.map(absolutize_path);
    let font_widths_abs = font_widths_path.map(absolutize_path);

    let resolved_hash = resolve_binary_blake3(binary_abs.as_deref(), binary_blake3)?;
    let entries = load_prepared_entries(&prepared_json_abs)?;
    let budget = max_samples.max(1);

    let candidates: Vec<(usize, &PreparedEntryCompat)> = entries
        .iter()
        .enumerate()
        .filter(|(_, e)| !e.protected && e.resolved_expected_text(0).is_some())
        .collect();

    let mut corpus_diacritics = BTreeSet::new();
    let mut entry_diac_map: Vec<BTreeSet<char>> = vec![BTreeSet::new(); entries.len()];
    for &(idx, e) in &candidates {
        let d = entry_diacritics(e);
        for &ch in &d {
            corpus_diacritics.insert(ch);
        }
        entry_diac_map[idx] = d;
    }

    let mut selected_indices: Vec<(usize, &'static str)> = Vec::new();
    let mut used = BTreeSet::new();
    let mut covered_diacritics = BTreeSet::new();

    // 1. Greedy set-cover for 100% diacritic coverage
    while selected_indices.len() < budget {
        let mut best: Option<(usize, usize)> = None;
        for &(idx, e) in &candidates {
            if used.contains(&idx) {
                continue;
            }
            let gain = entry_diac_map[idx]
                .iter()
                .filter(|&c| !covered_diacritics.contains(c))
                .count();
            if gain == 0 {
                continue;
            }
            match best {
                None => best = Some((idx, gain)),
                Some((b_idx, b_gain)) => {
                    let cmp_gain = gain.cmp(&b_gain);
                    let better = if cmp_gain != std::cmp::Ordering::Equal {
                        cmp_gain == std::cmp::Ordering::Greater
                    } else {
                        let score_a = e.expansion_score();
                        let score_b = entries[b_idx].expansion_score();
                        if (score_a - score_b).abs() > 1e-6 {
                            score_a > score_b
                        } else {
                            (&e.scene_id, &e.line_id) < (&entries[b_idx].scene_id, &entries[b_idx].line_id)
                        }
                    };
                    if better {
                        best = Some((idx, gain));
                    }
                }
            }
        }
        let Some((idx, _)) = best else {
            break;
        };
        used.insert(idx);
        for &ch in &entry_diac_map[idx] {
            covered_diacritics.insert(ch);
        }
        selected_indices.push((idx, "diacritic_coverage"));
    }

    // 2. Fixed UI boxes, Graphic textures, FMV subtitles
    let category_caps = [
        ("fixed_ui_boxes", (budget / 4).max(3)),
        ("graphic_textures", (budget / 5).max(2)),
        ("fmv_subtitles", (budget / 5).max(2)),
    ];

    for (cat, cap) in category_caps {
        let mut pool: Vec<(usize, f32)> = candidates
            .iter()
            .filter(|(idx, e)| !used.contains(idx) && classify_role(e) == Some(cat))
            .map(|(idx, e)| (*idx, e.expansion_score()))
            .collect();
        pool.sort_by(|(ia, sa), (ib, sb)| {
            sb.total_cmp(sa)
                .then_with(|| entries[*ia].scene_id.cmp(&entries[*ib].scene_id))
                .then_with(|| entries[*ia].line_id.cmp(&entries[*ib].line_id))
        });
        for (idx, _) in pool.into_iter().take(cap) {
            if selected_indices.len() >= budget {
                break;
            }
            used.insert(idx);
            for &ch in &entry_diac_map[idx] {
                covered_diacritics.insert(ch);
            }
            selected_indices.push((idx, cat));
        }
    }

    // 3. Top expansion to fill remaining budget
    let mut exp_pool: Vec<(usize, f32)> = candidates
        .iter()
        .filter(|(idx, _)| !used.contains(idx))
        .map(|(idx, e)| (*idx, e.expansion_score()))
        .collect();
    exp_pool.sort_by(|(ia, sa), (ib, sb)| {
        sb.total_cmp(sa)
            .then_with(|| entries[*ia].scene_id.cmp(&entries[*ib].scene_id))
            .then_with(|| entries[*ia].line_id.cmp(&entries[*ib].line_id))
    });
    for (idx, _) in exp_pool {
        if selected_indices.len() >= budget {
            break;
        }
        used.insert(idx);
        for &ch in &entry_diac_map[idx] {
            covered_diacritics.insert(ch);
        }
        selected_indices.push((idx, "top_expansion"));
    }

    if let Some(dir) = out_dir {
        std::fs::create_dir_all(dir)?;
    }

    let mut checkpoints = Vec::with_capacity(selected_indices.len());
    let mut used_qa_ids = BTreeSet::new();

    for (idx, category) in selected_indices {
        let entry = &entries[idx];
        let base_qa_id = format!(
            "l10n_{}_{}_{}",
            category,
            sanitize_id_part(&entry.scene_id),
            sanitize_id_part(&entry.line_id)
        );
        let mut qa_scene_id = base_qa_id.clone();
        let mut suffix = 2usize;
        while !used_qa_ids.insert(qa_scene_id.clone()) {
            qa_scene_id = format!("{base_qa_id}_{suffix}");
            suffix += 1;
        }

        let role = if entry.box_name.trim().is_empty() {
            if category == "graphic_textures" {
                Some("graphic".to_string())
            } else if category == "fmv_subtitles" {
                Some("subtitle".to_string())
            } else {
                Some("dialogue".to_string())
            }
        } else {
            Some(entry.box_name.clone())
        };

        let expected_box = ExpectedTextBox {
            box_id: Some(format!("{}:{}", entry.scene_id, entry.line_id)),
            scene_id: Some(entry.scene_id.clone()),
            line_id: Some(entry.line_id.clone()),
            page_index: 0,
            expected_text: entry.resolved_expected_text(0),
            source_text: if entry.source.trim().is_empty() {
                None
            } else {
                Some(entry.source.clone())
            },
            roi: None,
            border_inset_px: 2,
            role,
            platform_alpha_mode: None,
        };

        let l10n_spec = L10nSpec {
            target_lang: Some(target_lang.to_string()),
            source_lang: None,
            prepared_json_path: Some(prepared_json_abs.to_string_lossy().into_owned()),
            report_json_path: None,
            font_atlas_path: font_atlas_abs
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned()),
            font_widths_path: font_widths_abs
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned()),
            source_glyph_sheets: Vec::new(),
            reference_untranslated_path: None,
            fmv_manifest_path: None,
            audio_time_ms: None,
            allow_eastern_chars: Vec::new(),
            enable_paddle_ocr: true,
            ocr_models_dir: None,
            expected_boxes: vec![expected_box],
        };

        let manifest = DumpManifest {
            schema_version: 1,
            project_id: project_id.to_string(),
            binary_path: binary_abs
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned()),
            binary_blake3: Some(resolved_hash.clone()),
            scene_id: qa_scene_id.clone(),
            scene_static: true,
            backend: "l10n".to_string(),
            frame_graph_order: Vec::new(),
            telemetry: Default::default(),
            frames: Vec::new(),
            audio: None,
            l10n: Some(l10n_spec),
        };

        let manifest_path = if let Some(dir) = out_dir {
            let scene_dir = dir.join(&qa_scene_id);
            std::fs::create_dir_all(&scene_dir)?;
            let mp = scene_dir.join("manifest.json");
            std::fs::write(&mp, serde_json::to_string_pretty(&manifest)?)?;
            Some(mp)
        } else {
            None
        };

        let mut diacs: Vec<char> = entry_diac_map[idx].iter().copied().collect();
        diacs.sort();
        checkpoints.push(L10nSampleCheckpoint {
            qa_scene_id,
            category: category.to_string(),
            covered_diacritics: diacs,
            manifest,
            manifest_path,
        });
    }

    let missing_corpus_diacritics: Vec<char> = corpus_diacritics
        .difference(&covered_diacritics)
        .copied()
        .collect();

    Ok(L10nSamplingPlan {
        project_id: project_id.to_string(),
        binary_blake3: resolved_hash,
        target_lang: target_lang.to_string(),
        prepared_json_path: prepared_json_abs,
        total_entries_scanned: entries.len(),
        covered_diacritics: covered_diacritics.into_iter().collect(),
        missing_corpus_diacritics,
        checkpoints,
    })
}

/// Convenience alias that discovers `.gametrans/insertion/prepared_<target_lang>.json`
/// and optional `font_atlas.png` / `font_widths.json` inside a `gametrans` project folder.
#[allow(clippy::too_many_arguments)]
pub fn plan_l10n_suite(
    project_id: &str,
    gametrans_dir: &Path,
    target_lang: &str,
    binary_path: Option<&Path>,
    binary_blake3: Option<&str>,
    out_dir: Option<&Path>,
    max_samples: usize,
) -> Result<L10nSamplingPlan> {
    let ins_dir = gametrans_dir.join(".gametrans").join("insertion");
    let prepared = ins_dir.join(format!("prepared_{target_lang}.json"));
    if !prepared.is_file() {
        return Err(L10nError::MissingInput(format!(
            "prepared JSON not found: {}",
            prepared.display()
        )));
    }
    let atlas = ins_dir.join("font_atlas.png");
    let widths = ins_dir.join("font_widths.json");
    build_l10n_sampling_plan(
        project_id,
        &prepared,
        target_lang,
        binary_path,
        binary_blake3,
        atlas.is_file().then_some(atlas.as_path()),
        widths.is_file().then_some(widths.as_path()),
        out_dir,
        max_samples,
    )
}
