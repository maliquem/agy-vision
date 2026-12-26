use crate::{CliError, Result};
use av_format::resolve_binary_blake3;
use redb::{Database, ReadableTable, TableDefinition};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const SCENE_TABLE: TableDefinition<(&str, &str, &str), &[u8]> =
    TableDefinition::new("scene_records");
const PROJECT_META_TABLE: TableDefinition<&str, &[u8]> = TableDefinition::new("project_meta");
const GOLDEN_TABLE: TableDefinition<(&str, &str), &[u8]> = TableDefinition::new("golden_records");
const AUDIT_CACHE_TABLE: TableDefinition<(&str, &str), &[u8]> =
    TableDefinition::new("audit_cache");
const VISUAL_LOOPS_TABLE: TableDefinition<(&str, &str), &[u8]> =
    TableDefinition::new("visual_loops");
const SCENE_PIXEL_PASS_TABLE: TableDefinition<(&str, &str, &str), &[u8]> =
    TableDefinition::new("scene_pixel_pass");

pub const SCENE_PIXEL_PASS_SCHEMA_VERSION: u32 = 2;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SceneStatus {
    Pending,
    Passed,
    Failed,
    Stale,
    Waived { reason: String, waived_by: String },
}

impl SceneStatus {
    pub fn is_gallery_passing(&self) -> bool {
        matches!(self, Self::Passed | Self::Waived { .. })
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Pending => "Pending",
            Self::Passed => "Passed",
            Self::Failed => "Failed",
            Self::Stale => "Stale",
            Self::Waived { .. } => "Waived",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneRecord {
    pub project_id: String,
    pub binary_blake3: String,
    pub scene_id: String,
    pub status: SceneStatus,
    pub manifest_path: Option<String>,
    pub summary: String,
    pub failed_rules: Vec<String>,
    pub diagnostics: Vec<String>,
    pub updated_at_epoch_s: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectMeta {
    pub project_id: String,
    pub latest_binary_blake3: String,
    pub binary_path: Option<String>,
    pub required_scenes: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoldenRecord {
    pub project_id: String,
    pub scene_id: String,
    pub binary_blake3: String,
    pub final_buffer_path: String,
    pub final_buffer_blake3: String,
    pub promoted_at_epoch_s: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuiteStatus {
    pub project_id: String,
    pub binary_blake3: String,
    pub binary_path: Option<String>,
    pub ready_for_gallery: bool,
    pub blocking_scenes: Vec<String>,
    pub scenes: Vec<SceneRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedTargetDefect {
    pub rule_id: String,
    pub category: String,
    pub severity: String,
    pub bbox: Option<[u32; 4]>,
    pub metric: f64,
    pub threshold: f64,
    pub fix_hint: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedAuditSummary {
    pub schema_version: u32,
    pub content_blake3: String,
    pub profile_version: String,
    pub width: u32,
    pub height: u32,
    pub passed: bool,
    pub rules_run: usize,
    pub defects: Vec<CachedTargetDefect>,
    pub cached_at_epoch_s: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum LoopVerdict {
    Pass,
    FixAndRetry,
    StagnatedEscalate,
}

impl LoopVerdict {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::FixAndRetry => "FIX_AND_RETRY",
            Self::StagnatedEscalate => "STAGNATED_ESCALATE",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoopProgressDelta {
    pub resolved_count: usize,
    pub new_count: usize,
    pub persisting_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisualLoopRecord {
    pub project_id: String,
    pub loop_id: String,
    pub iteration: u32,
    pub max_iterations: u32,
    pub last_verdict: LoopVerdict,
    pub prev_fingerprints: Vec<String>,
    pub stagnation_streak: u32,
    pub updated_at_epoch_s: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScenePixelPassRecord {
    pub schema_version: u32,
    pub project_id: String,
    pub scene_id: String,
    pub profile: String,
    pub target_lang: Option<String>,
    pub config_blake3: String,
    pub final_buffer_blake3: String,
    pub source_binary_blake3: String,
    pub passed_at_epoch_s: u64,
}

/// Atomic `SCENE_PIXEL_PASS_TABLE` mutation applied inside the same `redb` write transaction
/// as `record_scene_result_with_pixel_pass`.
#[derive(Debug, Clone)]
pub enum ScenePixelPassUpdate {
    None,
    Put(ScenePixelPassRecord),
    Clear {
        profile: String,
        target_lang: Option<String>,
    },
}

/// Builds the deterministic sub-key for `SCENE_PIXEL_PASS_TABLE` combining schema version,
/// profile, and target language (`v2:<prof>:<lang>`). `config_blake3` is stored inside the
/// value and compared on lookup so config/aux/L10N edits overwrite cleanly instead of appending
/// orphan rows.
pub fn scene_pixel_pass_key(profile: &str, target_lang: Option<&str>) -> String {
    let prof = profile.trim().to_ascii_lowercase();
    let lang = target_lang
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "-".to_string());
    format!("v{SCENE_PIXEL_PASS_SCHEMA_VERSION}:{prof}:{lang}")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisualLoopOutcome {
    pub iteration: u32,
    pub max_iterations: u32,
    pub verdict: LoopVerdict,
    pub delta: LoopProgressDelta,
    pub stagnation_streak: u32,
}

/// Computes a quantized defect fingerprint (`rule_id` + 8px quantized bbox) for closed-loop
/// progress and stagnation tracking across fix iterations.
pub fn defect_fingerprint(rule_id: &str, target_key: &str, bbox: Option<[u32; 4]>) -> String {
    match bbox {
        Some([x, y, w, h]) => format!(
            "{rule_id}:{target_key}:{},{},{},{}",
            x / 8,
            y / 8,
            w.div_ceil(8),
            h.div_ceil(8)
        ),
        None => format!("{rule_id}:{target_key}:none"),
    }
}

fn now_epoch_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn short_hash(hash: &str) -> String {
    hash.chars().take(12).collect()
}

fn sync_project_binary_in_txn(
    meta_table: &mut redb::Table<'_, &str, &[u8]>,
    scene_table: &mut redb::Table<'_, (&str, &str, &str), &[u8]>,
    project_id: &str,
    binary_blake3: &str,
    binary_path: Option<&str>,
) -> Result<(ProjectMeta, bool)> {
    let existing_meta: Option<ProjectMeta> = match meta_table.get(project_id)? {
        Some(guard) => Some(postcard::from_bytes(guard.value())?),
        None => None,
    };

    let mut transitioned_stale = false;
    let meta = match existing_meta {
        Some(mut m) => {
            if let Some(bp) = binary_path {
                m.binary_path = Some(bp.to_string());
            }
            if m.latest_binary_blake3 != binary_blake3 {
                transitioned_stale = true;
                let mut to_stale: Vec<(String, String, SceneRecord)> = Vec::new();
                for entry in scene_table.iter()? {
                    let (k, v) = entry?;
                    let (p, h, s) = k.value();
                    if p == project_id && h != binary_blake3 {
                        let mut rec: SceneRecord = postcard::from_bytes(v.value())?;
                        if rec.status != SceneStatus::Stale {
                            rec.status = SceneStatus::Stale;
                            rec.updated_at_epoch_s = now_epoch_s();
                            to_stale.push((h.to_string(), s.to_string(), rec));
                        }
                    }
                }
                for (old_h, scene_id, rec) in to_stale {
                    let bytes = postcard::to_stdvec(&rec)?;
                    scene_table.insert(
                        (project_id, old_h.as_str(), scene_id.as_str()),
                        bytes.as_slice(),
                    )?;
                }

                let ts = now_epoch_s();
                let prev_short = short_hash(&m.latest_binary_blake3);
                let next_short = short_hash(binary_blake3);
                for scene_id in &m.required_scenes {
                    let exists = scene_table
                        .get((project_id, binary_blake3, scene_id.as_str()))?
                        .is_some();
                    if !exists {
                        let stale_rec = SceneRecord {
                            project_id: project_id.to_string(),
                            binary_blake3: binary_blake3.to_string(),
                            scene_id: scene_id.clone(),
                            status: SceneStatus::Stale,
                            manifest_path: None,
                            summary: format!(
                                "Marked Stale after binary BLAKE3 changed from {prev_short} to {next_short}"
                            ),
                            failed_rules: Vec::new(),
                            diagnostics: Vec::new(),
                            updated_at_epoch_s: ts,
                        };
                        let bytes = postcard::to_stdvec(&stale_rec)?;
                        scene_table.insert(
                            (project_id, binary_blake3, scene_id.as_str()),
                            bytes.as_slice(),
                        )?;
                    }
                }
                m.latest_binary_blake3 = binary_blake3.to_string();
            }
            m
        }
        None => ProjectMeta {
            project_id: project_id.to_string(),
            latest_binary_blake3: binary_blake3.to_string(),
            binary_path: binary_path.map(ToString::to_string),
            required_scenes: Vec::new(),
        },
    };

    let bytes = postcard::to_stdvec(&meta)?;
    meta_table.insert(project_id, bytes.as_slice())?;
    Ok((meta, transitioned_stale))
}

pub struct QaLedger {
    db: Database,
}

impl QaLedger {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        if let Some(parent) = path.as_ref().parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let db = Database::create(path)?;
        let write_txn = db.begin_write()?;
        {
            let _ = write_txn.open_table(SCENE_TABLE)?;
            let _ = write_txn.open_table(PROJECT_META_TABLE)?;
            let _ = write_txn.open_table(GOLDEN_TABLE)?;
            let _ = write_txn.open_table(AUDIT_CACHE_TABLE)?;
            let _ = write_txn.open_table(VISUAL_LOOPS_TABLE)?;
            let _ = write_txn.open_table(SCENE_PIXEL_PASS_TABLE)?;
        }
        write_txn.commit()?;
        Ok(Self { db })
    }

    /// Synchronizes the project's active `binary_blake3`. If the binary hash changed relative to
    /// the previously recorded hash, all earlier scene records for this project are transitioned
    /// to `Stale`, and all known required scenes are seeded as `Stale` under the new hash until
    /// re-executed on the new binary.
    pub fn sync_project_binary(
        &self,
        project_id: &str,
        binary_blake3: &str,
        binary_path: Option<&str>,
    ) -> Result<bool> {
        let write_txn = self.db.begin_write()?;
        let transitioned_stale;
        {
            let mut meta_table = write_txn.open_table(PROJECT_META_TABLE)?;
            let mut scene_table = write_txn.open_table(SCENE_TABLE)?;
            let (_, stale) = sync_project_binary_in_txn(
                &mut meta_table,
                &mut scene_table,
                project_id,
                binary_blake3,
                binary_path,
            )?;
            transitioned_stale = stale;
        }
        write_txn.commit()?;
        Ok(transitioned_stale)
    }

    /// Registers scenes as required for `project_id` (new scenes start as `Pending`).
    pub fn register_required_scenes(
        &self,
        project_id: &str,
        binary_blake3: &str,
        binary_path: Option<&str>,
        scene_ids: &[String],
    ) -> Result<()> {
        let write_txn = self.db.begin_write()?;
        {
            let mut meta_table = write_txn.open_table(PROJECT_META_TABLE)?;
            let mut scene_table = write_txn.open_table(SCENE_TABLE)?;
            let (mut meta, _) = sync_project_binary_in_txn(
                &mut meta_table,
                &mut scene_table,
                project_id,
                binary_blake3,
                binary_path,
            )?;
            let mut known: BTreeSet<String> = meta.required_scenes.iter().cloned().collect();
            let ts = now_epoch_s();
            for scene_id in scene_ids {
                if known.insert(scene_id.clone()) {
                    meta.required_scenes.push(scene_id.clone());
                }
                if scene_table
                    .get((project_id, binary_blake3, scene_id.as_str()))?
                    .is_none()
                {
                    let rec = SceneRecord {
                        project_id: project_id.to_string(),
                        binary_blake3: binary_blake3.to_string(),
                        scene_id: scene_id.clone(),
                        status: SceneStatus::Pending,
                        manifest_path: None,
                        summary: "Registered as Pending".into(),
                        failed_rules: Vec::new(),
                        diagnostics: Vec::new(),
                        updated_at_epoch_s: ts,
                    };
                    let bytes = postcard::to_stdvec(&rec)?;
                    scene_table.insert(
                        (project_id, binary_blake3, scene_id.as_str()),
                        bytes.as_slice(),
                    )?;
                }
            }
            let meta_bytes = postcard::to_stdvec(&meta)?;
            meta_table.insert(project_id, meta_bytes.as_slice())?;
        }
        write_txn.commit()?;
        Ok(())
    }

    /// Records the execution outcome (`Passed` or `Failed`) for `(project_id, binary_blake3, scene_id)`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_scene_result(
        &self,
        project_id: &str,
        binary_blake3: &str,
        binary_path: Option<&str>,
        scene_id: &str,
        passed: bool,
        manifest_path: Option<&str>,
        summary: String,
        failed_rules: Vec<String>,
        diagnostics: Vec<String>,
    ) -> Result<SceneRecord> {
        self.record_scene_result_with_pixel_pass(
            project_id,
            binary_blake3,
            binary_path,
            scene_id,
            passed,
            manifest_path,
            summary,
            failed_rules,
            diagnostics,
            ScenePixelPassUpdate::None,
        )
    }

    /// Atomically records the execution outcome in `SCENE_TABLE` / `PROJECT_META_TABLE` and
    /// applies an optional `SCENE_PIXEL_PASS_TABLE` put/clear inside one single `redb` write
    /// transaction (eliminating double fsync and crash-induced cache/ledger desync).
    #[allow(clippy::too_many_arguments)]
    pub fn record_scene_result_with_pixel_pass(
        &self,
        project_id: &str,
        binary_blake3: &str,
        binary_path: Option<&str>,
        scene_id: &str,
        passed: bool,
        manifest_path: Option<&str>,
        summary: String,
        failed_rules: Vec<String>,
        diagnostics: Vec<String>,
        pixel_pass_update: ScenePixelPassUpdate,
    ) -> Result<SceneRecord> {
        let rec = SceneRecord {
            project_id: project_id.to_string(),
            binary_blake3: binary_blake3.to_string(),
            scene_id: scene_id.to_string(),
            status: if passed {
                SceneStatus::Passed
            } else {
                SceneStatus::Failed
            },
            manifest_path: manifest_path.map(ToString::to_string),
            summary,
            failed_rules,
            diagnostics,
            updated_at_epoch_s: now_epoch_s(),
        };

        let write_txn = self.db.begin_write()?;
        {
            let mut meta_table = write_txn.open_table(PROJECT_META_TABLE)?;
            let mut scene_table = write_txn.open_table(SCENE_TABLE)?;
            let mut pixel_table = write_txn.open_table(SCENE_PIXEL_PASS_TABLE)?;
            let (mut meta, _) = sync_project_binary_in_txn(
                &mut meta_table,
                &mut scene_table,
                project_id,
                binary_blake3,
                binary_path,
            )?;
            if !meta.required_scenes.iter().any(|s| s == scene_id) {
                meta.required_scenes.push(scene_id.to_string());
                let meta_bytes = postcard::to_stdvec(&meta)?;
                meta_table.insert(project_id, meta_bytes.as_slice())?;
            }
            let bytes = postcard::to_stdvec(&rec)?;
            scene_table.insert((project_id, binary_blake3, scene_id), bytes.as_slice())?;

            match pixel_pass_update {
                ScenePixelPassUpdate::None => {}
                ScenePixelPassUpdate::Put(pixel_rec) => {
                    let sub_key = scene_pixel_pass_key(
                        &pixel_rec.profile,
                        pixel_rec.target_lang.as_deref(),
                    );
                    let pixel_bytes = postcard::to_stdvec(&pixel_rec)?;
                    pixel_table.insert(
                        (
                            pixel_rec.project_id.as_str(),
                            pixel_rec.scene_id.as_str(),
                            sub_key.as_str(),
                        ),
                        pixel_bytes.as_slice(),
                    )?;
                }
                ScenePixelPassUpdate::Clear {
                    profile,
                    target_lang,
                } => {
                    let sub_key = scene_pixel_pass_key(&profile, target_lang.as_deref());
                    let _ = pixel_table.remove((project_id, scene_id, sub_key.as_str()))?;
                }
            }
        }
        write_txn.commit()?;
        Ok(rec)
    }

    /// Grants an explicit waiver ONLY for a `Failed` scene under the active `binary_blake3`.
    /// `Stale` and `Pending` scenes can NEVER be waived; they must be executed on the current binary.
    pub fn waive_scene(
        &self,
        project_id: &str,
        scene_id: &str,
        reason: &str,
        waived_by: &str,
    ) -> Result<SceneRecord> {
        if reason.trim().is_empty() {
            return Err(CliError::WaiverForbidden(
                "waiver reason must not be empty".into(),
            ));
        }
        if waived_by.trim().is_empty() {
            return Err(CliError::WaiverForbidden(
                "waived_by must not be empty".into(),
            ));
        }
        // Revalidate on-disk binary hash before waiving so stale binaries are rejected immediately.
        let current_meta = self.get_project_meta(project_id)?;
        if let Some(ref bp_str) = current_meta.binary_path {
            let bp = Path::new(bp_str);
            if bp.is_file() {
                let real_hash = resolve_binary_blake3(Some(bp), None)?;
                self.sync_project_binary(project_id, &real_hash, Some(bp_str))?;
            }
        }

        let write_txn = self.db.begin_write()?;
        let updated: SceneRecord;
        {
            let meta_table = write_txn.open_table(PROJECT_META_TABLE)?;
            let mut scene_table = write_txn.open_table(SCENE_TABLE)?;

            let meta: ProjectMeta = {
                let guard = meta_table
                    .get(project_id)?
                    .ok_or_else(|| CliError::NotFound(format!("project '{project_id}'")))?;
                postcard::from_bytes(guard.value())?
            };
            let key = (project_id, meta.latest_binary_blake3.as_str(), scene_id);
            let mut rec: SceneRecord = {
                let guard = scene_table.get(key)?.ok_or_else(|| {
                    CliError::NotFound(format!(
                        "scene '{scene_id}' not found for project '{project_id}'"
                    ))
                })?;
                postcard::from_bytes(guard.value())?
            };

            match rec.status {
                SceneStatus::Failed | SceneStatus::Waived { .. } => {
                    rec.status = SceneStatus::Waived {
                        reason: reason.to_string(),
                        waived_by: waived_by.to_string(),
                    };
                    rec.updated_at_epoch_s = now_epoch_s();
                    let bytes = postcard::to_stdvec(&rec)?;
                    scene_table.insert(key, bytes.as_slice())?;
                    updated = rec;
                }
                SceneStatus::Stale => {
                    return Err(CliError::WaiverForbidden(format!(
                        "scene '{scene_id}' is Stale; waivers are forbidden for Stale scenes — re-run on current binary"
                    )));
                }
                SceneStatus::Pending => {
                    return Err(CliError::WaiverForbidden(format!(
                        "scene '{scene_id}' is Pending; execute the scene before waiving"
                    )));
                }
                SceneStatus::Passed => {
                    return Err(CliError::WaiverForbidden(format!(
                        "scene '{scene_id}' already Passed"
                    )));
                }
            }
        }
        write_txn.commit()?;
        Ok(updated)
    }

    /// Revalidates `binary_blake3` on disk (when a binary path exists) and returns full suite status.
    pub fn suite_status(
        &self,
        project_id: &str,
        binary_path_override: Option<&Path>,
    ) -> Result<SuiteStatus> {
        let meta = self.get_project_meta(project_id)?;

        if let Some(bp) = binary_path_override
            && !bp.is_file()
        {
            return Err(CliError::NotFound(format!(
                "binary_path override does not exist: {}",
                bp.display()
            )));
        }

        // Revalidate actual on-disk binary hash whenever binary_path exists
        let effective_bin_path: Option<PathBuf> = binary_path_override
            .map(Path::to_path_buf)
            .or_else(|| meta.binary_path.as_deref().map(PathBuf::from));

        if let Some(ref bp) = effective_bin_path
            && bp.is_file()
        {
            let real_hash = resolve_binary_blake3(Some(bp.as_path()), None)?;
            let bp_str = bp.to_string_lossy().into_owned();
            self.sync_project_binary(project_id, &real_hash, Some(&bp_str))?;
        }

        let meta = self.get_project_meta(project_id)?;
        let read_txn = self.db.begin_read()?;
        let scene_table = read_txn.open_table(SCENE_TABLE)?;

        let mut scenes = Vec::new();
        let mut blocking_scenes = Vec::new();

        for scene_id in &meta.required_scenes {
            let rec = match scene_table.get((
                project_id,
                meta.latest_binary_blake3.as_str(),
                scene_id.as_str(),
            ))? {
                Some(guard) => postcard::from_bytes::<SceneRecord>(guard.value())?,
                None => SceneRecord {
                    project_id: project_id.to_string(),
                    binary_blake3: meta.latest_binary_blake3.clone(),
                    scene_id: scene_id.clone(),
                    status: SceneStatus::Pending,
                    manifest_path: None,
                    summary: "No run recorded for current binary".into(),
                    failed_rules: Vec::new(),
                    diagnostics: Vec::new(),
                    updated_at_epoch_s: 0,
                },
            };
            if !rec.status.is_gallery_passing() {
                blocking_scenes.push(format!("{} ({})", rec.scene_id, rec.status.label()));
            }
            scenes.push(rec);
        }

        let ready_for_gallery = !scenes.is_empty() && blocking_scenes.is_empty();
        Ok(SuiteStatus {
            project_id: meta.project_id,
            binary_blake3: meta.latest_binary_blake3,
            binary_path: meta.binary_path,
            ready_for_gallery,
            blocking_scenes,
            scenes,
        })
    }

    /// Anti-shortcut gallery gate: refuses gallery generation if any required scene is
    /// `Pending`, `Stale`, or `Failed` (without explicit waiver), after revalidating on-disk hash.
    pub fn verify_gallery_gate(
        &self,
        project_id: &str,
        binary_path_override: Option<&Path>,
    ) -> Result<SuiteStatus> {
        let status = self.suite_status(project_id, binary_path_override)?;
        if status.scenes.is_empty() {
            return Err(CliError::GalleryBlocked(format!(
                "project '{project_id}' has no recorded scenes"
            )));
        }
        if !status.ready_for_gallery {
            return Err(CliError::GalleryBlocked(format!(
                "cannot build gallery for '{}' (binary {}): blocking scenes: {}",
                project_id,
                short_hash(&status.binary_blake3),
                status.blocking_scenes.join(", ")
            )));
        }
        Ok(status)
    }

    pub fn get_project_meta(&self, project_id: &str) -> Result<ProjectMeta> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(PROJECT_META_TABLE)?;
        let guard = table
            .get(project_id)?
            .ok_or_else(|| CliError::NotFound(format!("project '{project_id}' not found")))?;
        Ok(postcard::from_bytes(guard.value())?)
    }

    pub fn list_records_for_project(&self, project_id: &str) -> Result<Vec<SceneRecord>> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(SCENE_TABLE)?;
        let mut out = Vec::new();
        for entry in table.iter()? {
            let (k, v) = entry?;
            if k.value().0 == project_id {
                out.push(postcard::from_bytes(v.value())?);
            }
        }
        Ok(out)
    }

    pub fn promote_golden(&self, record: &GoldenRecord) -> Result<()> {
        let write_txn = self.db.begin_write()?;
        {
            let mut table = write_txn.open_table(GOLDEN_TABLE)?;
            let bytes = postcard::to_stdvec(record)?;
            table.insert(
                (record.project_id.as_str(), record.scene_id.as_str()),
                bytes.as_slice(),
            )?;
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn get_golden(&self, project_id: &str, scene_id: &str) -> Result<GoldenRecord> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(GOLDEN_TABLE)?;
        let guard = table.get((project_id, scene_id))?.ok_or_else(|| {
            CliError::NotFound(format!(
                "no golden promoted for ({project_id}, {scene_id})"
            ))
        })?;
        Ok(postcard::from_bytes(guard.value())?)
    }

    pub fn get_cached_audit(
        &self,
        content_blake3: &str,
        profile_version: &str,
    ) -> Result<Option<CachedAuditSummary>> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(AUDIT_CACHE_TABLE)?;
        match table.get((content_blake3, profile_version))? {
            Some(guard) => Ok(Some(postcard::from_bytes(guard.value())?)),
            None => Ok(None),
        }
    }

    pub fn put_cached_audit(&self, summary: &CachedAuditSummary) -> Result<()> {
        let write_txn = self.db.begin_write()?;
        {
            let mut table = write_txn.open_table(AUDIT_CACHE_TABLE)?;
            let bytes = postcard::to_stdvec(summary)?;
            table.insert(
                (
                    summary.content_blake3.as_str(),
                    summary.profile_version.as_str(),
                ),
                bytes.as_slice(),
            )?;
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn get_scene_pixel_pass(
        &self,
        project_id: &str,
        scene_id: &str,
        profile: &str,
        target_lang: Option<&str>,
    ) -> Result<Option<ScenePixelPassRecord>> {
        let sub_key = scene_pixel_pass_key(profile, target_lang);
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(SCENE_PIXEL_PASS_TABLE)?;
        match table.get((project_id, scene_id, sub_key.as_str()))? {
            Some(guard) => Ok(Some(postcard::from_bytes(guard.value())?)),
            None => Ok(None),
        }
    }

    /// Returns the last passing scene pixel record if and only if the schema version,
    /// `config_blake3`, and `final_buffer_blake3` all match bit-for-bit for `(project_id, scene_id, profile, target_lang)`.
    pub fn match_scene_pixel_pass(
        &self,
        project_id: &str,
        scene_id: &str,
        profile: &str,
        target_lang: Option<&str>,
        config_blake3: &str,
        final_buffer_blake3: &str,
    ) -> Result<Option<ScenePixelPassRecord>> {
        let Some(rec) = self.get_scene_pixel_pass(project_id, scene_id, profile, target_lang)?
        else {
            return Ok(None);
        };
        if rec.schema_version == SCENE_PIXEL_PASS_SCHEMA_VERSION
            && rec.config_blake3 == config_blake3
            && rec.final_buffer_blake3 == final_buffer_blake3
        {
            Ok(Some(rec))
        } else {
            Ok(None)
        }
    }

    pub fn put_scene_pixel_pass(&self, record: &ScenePixelPassRecord) -> Result<()> {
        let sub_key = scene_pixel_pass_key(&record.profile, record.target_lang.as_deref());
        let write_txn = self.db.begin_write()?;
        {
            let mut table = write_txn.open_table(SCENE_PIXEL_PASS_TABLE)?;
            let bytes = postcard::to_stdvec(record)?;
            table.insert(
                (
                    record.project_id.as_str(),
                    record.scene_id.as_str(),
                    sub_key.as_str(),
                ),
                bytes.as_slice(),
            )?;
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn clear_scene_pixel_pass(
        &self,
        project_id: &str,
        scene_id: &str,
        profile: &str,
        target_lang: Option<&str>,
    ) -> Result<()> {
        let sub_key = scene_pixel_pass_key(profile, target_lang);
        let write_txn = self.db.begin_write()?;
        {
            let mut table = write_txn.open_table(SCENE_PIXEL_PASS_TABLE)?;
            let _ = table.remove((project_id, scene_id, sub_key.as_str()))?;
        }
        write_txn.commit()?;
        Ok(())
    }

    /// Counts stored rows in `SCENE_PIXEL_PASS_TABLE` for `(project_id, scene_id)`.
    pub fn count_scene_pixel_pass_rows(&self, project_id: &str, scene_id: &str) -> Result<usize> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(SCENE_PIXEL_PASS_TABLE)?;
        let mut count = 0usize;
        for entry in table.iter()? {
            let (k, _) = entry?;
            let (p, s, _) = k.value();
            if p == project_id && s == scene_id {
                count += 1;
            }
        }
        Ok(count)
    }

    pub fn get_visual_loop(
        &self,
        project_id: &str,
        loop_id: &str,
    ) -> Result<Option<VisualLoopRecord>> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(VISUAL_LOOPS_TABLE)?;
        match table.get((project_id, loop_id))? {
            Some(guard) => Ok(Some(postcard::from_bytes(guard.value())?)),
            None => Ok(None),
        }
    }

    pub fn reset_visual_loop(&self, project_id: &str, loop_id: &str) -> Result<()> {
        let write_txn = self.db.begin_write()?;
        {
            let mut table = write_txn.open_table(VISUAL_LOOPS_TABLE)?;
            let _ = table.remove((project_id, loop_id))?;
        }
        write_txn.commit()?;
        Ok(())
    }

    /// Advances the closed-loop Visual QA state machine for `(project_id, loop_id)`.
    /// Tracks iteration (`1..=max_iterations`), resolved/new/persisting defect deltas, and
    /// triggers `STAGNATED_ESCALATE` if the exact same defect fingerprints repeat twice with no
    /// reduction or when `max_iterations` is exhausted with defects still present.
    pub fn advance_visual_loop(
        &self,
        project_id: &str,
        loop_id: &str,
        max_iterations: u32,
        current_fingerprints: &[String],
    ) -> Result<VisualLoopOutcome> {
        let max_iters = max_iterations.max(1);
        let curr_set: BTreeSet<String> = current_fingerprints.iter().cloned().collect();
        let curr_sorted: Vec<String> = curr_set.iter().cloned().collect();

        let write_txn = self.db.begin_write()?;
        let outcome: VisualLoopOutcome;
        {
            let mut table = write_txn.open_table(VISUAL_LOOPS_TABLE)?;
            let prev_opt: Option<VisualLoopRecord> = match table.get((project_id, loop_id))? {
                Some(guard) => Some(postcard::from_bytes(guard.value())?),
                None => None,
            };

            let (iteration, prev_set, prev_sorted, prev_streak) = match prev_opt {
                Some(prev) if prev.last_verdict != LoopVerdict::Pass => {
                    let ps: BTreeSet<String> = prev.prev_fingerprints.iter().cloned().collect();
                    (
                        prev.iteration.saturating_add(1),
                        ps,
                        prev.prev_fingerprints,
                        prev.stagnation_streak,
                    )
                }
                _ => (1, BTreeSet::new(), Vec::new(), 0),
            };

            let delta = if iteration == 1 {
                LoopProgressDelta {
                    resolved_count: 0,
                    new_count: curr_set.len(),
                    persisting_count: 0,
                }
            } else {
                let resolved_count = prev_set.difference(&curr_set).count();
                let new_count = curr_set.difference(&prev_set).count();
                let persisting_count = curr_set.intersection(&prev_set).count();
                LoopProgressDelta {
                    resolved_count,
                    new_count,
                    persisting_count,
                }
            };

            let (verdict, stagnation_streak) = if curr_set.is_empty() {
                (LoopVerdict::Pass, 0)
            } else {
                let exact_repeat = iteration > 1
                    && delta.resolved_count == 0
                    && curr_sorted == prev_sorted;
                let streak = if exact_repeat {
                    prev_streak.saturating_add(1)
                } else {
                    0
                };
                if streak >= 2 || iteration >= max_iters {
                    (LoopVerdict::StagnatedEscalate, streak)
                } else {
                    (LoopVerdict::FixAndRetry, streak)
                }
            };

            let rec = VisualLoopRecord {
                project_id: project_id.to_string(),
                loop_id: loop_id.to_string(),
                iteration,
                max_iterations: max_iters,
                last_verdict: verdict,
                prev_fingerprints: curr_sorted,
                stagnation_streak,
                updated_at_epoch_s: now_epoch_s(),
            };
            let bytes = postcard::to_stdvec(&rec)?;
            table.insert((project_id, loop_id), bytes.as_slice())?;

            outcome = VisualLoopOutcome {
                iteration,
                max_iterations: max_iters,
                verdict,
                delta,
                stagnation_streak,
            };
        }
        write_txn.commit()?;
        Ok(outcome)
    }
}
