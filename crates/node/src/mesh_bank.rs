//! Persistent, P2P-networkable 3D Mesh & UV Bank + Multi-Pool Neural Composer.
//!
//! Stores normalized 3D triangle meshes with preserved UV coordinates, compact
//! PNG albedo textures, real-world metric scale, and strict CC0/CC-BY-4.0
//! provenance on disk (`<node_data_dir>/mesh_bank`). Pairs with `NeuroRuntime`'s
//! `multi_pool` Hebbian substrate (`mesh_lang` -> `mesh_concept`, `mesh_asset`,
//! `mesh_pose`, `mesh_material`, `mesh_layout`) so plain-English single-object
//! and multi-object prompts synthesize real textured Wavefront OBJ + MTL + UV
//! packages with an honest `GroundingReport` and peer-to-peer delta sync.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as FmtWrite;
use std::fs;
use std::io::{Cursor, Read, Write};
use std::path::{Path, PathBuf};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64;
use blake2::{Blake2s256, Digest};
use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use image::{DynamicImage, ImageFormat, Rgb, RgbImage, RgbaImage, imageops::FilterType};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use w1z4rdv1510n::neuro::{MultiPoolDelta, NeuroRuntime};
use w1z4rdv1510n::streaming::char_label;

pub const POOL_LANG: &str = "mesh_lang";
pub const POOL_CONCEPT: &str = "mesh_concept";
pub const POOL_ASSET: &str = "mesh_asset";
pub const POOL_POSE: &str = "mesh_pose";
pub const POOL_MATERIAL: &str = "mesh_material";
pub const POOL_LAYOUT: &str = "mesh_layout";

const ATLAS_SIZE: u32 = 1024;
const MAX_VERTS: usize = 200_000;
const MAX_FACES: usize = 400_000;
const MAX_ALBEDO_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshProvenance {
    pub source_url: String,
    pub license: String,
    pub license_url: String,
    #[serde(default)]
    pub credit: String,
    pub sha256: String,
    #[serde(default)]
    pub origin_node_id: String,
    #[serde(default)]
    pub trained_at_unix: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredMeshAsset {
    pub asset_id: String,
    pub concept: String,
    pub caption: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub hypernyms: Vec<String>,
    pub verts: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub faces: Vec<[u32; 3]>,
    pub albedo_png: Vec<u8>,
    #[serde(default = "default_natural_height")]
    pub natural_height_m: f32,
    pub provenance: MeshProvenance,
    pub content_hash: String,
}

fn default_natural_height() -> f32 {
    0.75
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshManifestEntry {
    pub asset_id: String,
    pub concept: String,
    pub caption: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub hypernyms: Vec<String>,
    pub natural_height_m: f32,
    pub vertex_count: usize,
    pub face_count: usize,
    pub content_hash: String,
    pub provenance: MeshProvenance,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
struct BankManifestFile {
    #[serde(default)]
    pub schema_version: u32,
    #[serde(default)]
    pub grammar_bootstrapped: bool,
    #[serde(default)]
    pub entries: BTreeMap<String, MeshManifestEntry>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MeshIngestItemReq {
    #[serde(default)]
    pub asset_id: String,
    pub concept: String,
    pub caption: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub hypernyms: Vec<String>,
    pub verts: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub faces: Vec<[u32; 3]>,
    pub albedo_b64: String,
    #[serde(default = "default_natural_height")]
    pub natural_height_m: f32,
    pub provenance: MeshProvenance,
    #[serde(default = "default_ingest_passes")]
    pub passes: usize,
    #[serde(default = "default_ingest_lr")]
    pub lr: f32,
}

fn default_ingest_passes() -> usize {
    18
}
fn default_ingest_lr() -> f32 {
    0.45
}

#[derive(Debug, Clone, Deserialize)]
pub struct MeshIngestBatchReq {
    #[serde(default)]
    pub items: Vec<MeshIngestItemReq>,
    #[serde(default = "default_true")]
    pub bootstrap_grammar: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshDeltaExportReq {
    #[serde(default)]
    pub known_hashes: Vec<String>,
    #[serde(default = "default_delta_limit")]
    pub limit: usize,
    #[serde(default)]
    pub include_multi_pool: bool,
}

fn default_delta_limit() -> usize {
    32
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshDeltaPayload {
    pub origin_node_id: String,
    pub assets: Vec<StoredMeshAsset>,
    pub has_more: bool,
    pub total_manifest_assets: usize,
    #[serde(default)]
    pub multi_pool_delta: Option<MultiPoolDelta>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatchedConceptReport {
    pub clause: String,
    pub query_span: String,
    pub concept: String,
    pub asset_id: String,
    pub match_kind: String,
    pub confidence: f32,
    pub group: String,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshGroundingReport {
    pub grounded: bool,
    pub input_token_coverage: f32,
    pub integrated_confidence: f32,
    pub matched_concepts: Vec<MatchedConceptReport>,
    pub modifiers_applied: Vec<String>,
    pub unmatched_tokens: Vec<String>,
    pub peer_contributions: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub what_would_help: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SynthesizedScenePackage {
    pub verts: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub faces: Vec<[u32; 3]>,
    pub colors: Vec<[f32; 3]>,
    pub groups: Vec<u32>,
    pub vertex_count: usize,
    pub face_count: usize,
    pub obj: String,
    pub mtl: String,
    pub albedo_b64: String,
    pub uv_layout_b64: String,
    pub grounding: MeshGroundingReport,
    pub credits: Vec<MeshProvenance>,
}

struct BankInner {
    manifest: BankManifestFile,
    /// Normalized concept -> ordered asset_ids
    concept_assets: HashMap<String, Vec<String>>,
    /// Normalized phrase -> (kind, target) fallback index mirroring trained pairs
    phrase_targets: HashMap<String, String>,
    /// Normalized hypernym -> child concepts
    hypernym_children: HashMap<String, Vec<String>>,
    /// Hot decoded geometry cache
    asset_cache: HashMap<String, StoredMeshAsset>,
}

pub struct MeshBank {
    root: PathBuf,
    inner: RwLock<BankInner>,
}

impl MeshBank {
    pub fn open(data_dir: &Path) -> Self {
        let root = data_dir.join("mesh_bank");
        let _ = fs::create_dir_all(root.join("assets"));
        let manifest_path = root.join("manifest.json");
        let manifest: BankManifestFile = fs::read(&manifest_path)
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or_else(|| BankManifestFile {
                schema_version: 1,
                grammar_bootstrapped: false,
                entries: BTreeMap::new(),
            });
        let mut inner = BankInner {
            manifest,
            concept_assets: HashMap::new(),
            phrase_targets: HashMap::new(),
            hypernym_children: HashMap::new(),
            asset_cache: HashMap::new(),
        };
        rebuild_indices(&mut inner);
        Self {
            root,
            inner: RwLock::new(inner),
        }
    }

    pub fn save_manifest(&self) -> Result<(), String> {
        let guard = self.inner.read();
        write_manifest_atomic(&self.root, &guard.manifest)
    }

    pub fn asset_count(&self) -> usize {
        self.inner.read().manifest.entries.len()
    }

    pub fn stats(&self, local_node_id: &str) -> serde_json::Value {
        let guard = self.inner.read();
        let peer_assets = guard
            .manifest
            .entries
            .values()
            .filter(|e| !e.provenance.origin_node_id.is_empty() && e.provenance.origin_node_id != local_node_id)
            .count();
        serde_json::json!({
            "total_assets": guard.manifest.entries.len(),
            "total_concepts": guard.concept_assets.len(),
            "hypernym_groups": guard.hypernym_children.len(),
            "grammar_bootstrapped": guard.manifest.grammar_bootstrapped,
            "peer_contributed_assets": peer_assets,
            "bank_dir": self.root.display().to_string(),
        })
    }

    pub fn manifest_summary(&self) -> serde_json::Value {
        let guard = self.inner.read();
        let items: Vec<&MeshManifestEntry> = guard.manifest.entries.values().collect();
        serde_json::json!({
            "schema_version": guard.manifest.schema_version.max(1),
            "total_assets": items.len(),
            "assets": items,
        })
    }

    pub fn ensure_grammar_trained(&self, neuro: &NeuroRuntime, force: bool) {
        {
            let guard = self.inner.read();
            if guard.manifest.grammar_bootstrapped && !force {
                return;
            }
        }
        register_mesh_pools(neuro);
        for &(phrase, target) in GRAMMAR_POSES {
            train_phrase_pair(neuro, POOL_LANG, phrase, POOL_POSE, target, 14, 0.45);
        }
        for &(phrase, target) in GRAMMAR_MATERIALS {
            train_phrase_pair(neuro, POOL_LANG, phrase, POOL_MATERIAL, target, 14, 0.45);
        }
        for &(phrase, target) in GRAMMAR_LAYOUTS {
            train_phrase_pair(neuro, POOL_LANG, phrase, POOL_LAYOUT, target, 14, 0.45);
        }
        let mut guard = self.inner.write();
        guard.manifest.grammar_bootstrapped = true;
        let _ = write_manifest_atomic(&self.root, &guard.manifest);
    }

    pub fn ingest_batch(
        &self,
        neuro: &NeuroRuntime,
        local_node_id: &str,
        req: MeshIngestBatchReq,
    ) -> Result<serde_json::Value, String> {
        register_mesh_pools(neuro);
        if req.bootstrap_grammar {
            self.ensure_grammar_trained(neuro, false);
        }
        let mut accepted = Vec::new();
        for item in req.items {
            let asset = validate_and_build_asset(item.clone(), local_node_id)?;
            self.store_asset(&asset)?;
            train_asset_associations(neuro, &asset, item.passes.max(6), item.lr.clamp(0.05, 1.0));
            accepted.push(serde_json::json!({
                "asset_id": asset.asset_id,
                "concept": asset.concept,
                "content_hash": asset.content_hash,
                "vertices": asset.verts.len(),
                "faces": asset.faces.len(),
            }));
        }
        self.save_manifest()?;
        Ok(serde_json::json!({
            "ok": true,
            "accepted": accepted.len(),
            "items": accepted,
            "total_assets": self.asset_count(),
        }))
    }

    pub fn export_delta(
        &self,
        neuro: &NeuroRuntime,
        local_node_id: &str,
        req: &MeshDeltaExportReq,
    ) -> Result<MeshDeltaPayload, String> {
        let known: HashSet<&str> = req.known_hashes.iter().map(String::as_str).collect();
        let limit = req.limit.clamp(1, 128);
        let (missing_ids, total_manifest_assets) = {
            let guard = self.inner.read();
            let ids: Vec<String> = guard
                .manifest
                .entries
                .values()
                .filter(|entry| !known.contains(entry.content_hash.as_str()))
                .map(|entry| entry.asset_id.clone())
                .collect();
            (ids, guard.manifest.entries.len())
        };
        let has_more = missing_ids.len() > limit;
        let mut assets = Vec::new();
        for id in missing_ids.into_iter().take(limit) {
            if let Some(asset) = self.load_asset(&id) {
                assets.push(asset);
            }
        }
        let multi_pool_delta = if req.include_multi_pool {
            Some(neuro.multi_pool_export_delta())
        } else {
            None
        };
        Ok(MeshDeltaPayload {
            origin_node_id: local_node_id.to_string(),
            assets,
            has_more,
            total_manifest_assets,
            multi_pool_delta,
        })
    }

    pub fn apply_delta(
        &self,
        neuro: &NeuroRuntime,
        payload: MeshDeltaPayload,
    ) -> Result<serde_json::Value, String> {
        register_mesh_pools(neuro);
        let mut stored = 0usize;
        let mut skipped = 0usize;
        for mut asset in payload.assets {
            validate_stored_asset(&asset)?;
            if asset.provenance.origin_node_id.is_empty() {
                asset.provenance.origin_node_id = payload.origin_node_id.clone();
            }
            let already_have = {
                let guard = self.inner.read();
                guard
                    .manifest
                    .entries
                    .get(&asset.asset_id)
                    .map(|e| e.content_hash == asset.content_hash)
                    .unwrap_or(false)
            };
            if already_have {
                skipped += 1;
                continue;
            }
            self.store_asset(&asset)?;
            // Also ensure local multi_pool has direct edges even if multi_pool_delta is partial
            train_asset_associations(neuro, &asset, 10, 0.4);
            stored += 1;
        }
        let synapses_applied = if let Some(ref mp_delta) = payload.multi_pool_delta {
            neuro.multi_pool_apply_delta(mp_delta)
        } else {
            0
        };
        self.save_manifest()?;
        Ok(serde_json::json!({
            "ok": true,
            "assets_applied": stored,
            "assets_skipped": skipped,
            "multi_pool_applied": synapses_applied,
            "total_assets": self.asset_count(),
        }))
    }

    pub fn known_hashes(&self) -> Vec<String> {
        let guard = self.inner.read();
        guard
            .manifest
            .entries
            .values()
            .map(|e| e.content_hash.clone())
            .collect()
    }

    fn store_asset(&self, asset: &StoredMeshAsset) -> Result<(), String> {
        let bytes = bincode::serialize(asset).map_err(|e| format!("serialize mesh asset: {e}"))?;
        let mut gz = GzEncoder::new(Vec::new(), Compression::fast());
        gz.write_all(&bytes).map_err(|e| format!("compress mesh asset: {e}"))?;
        let compressed = gz.finish().map_err(|e| format!("finish gzip: {e}"))?;

        let final_path = self.root.join("assets").join(format!("{}.bin.gz", asset.asset_id));
        let tmp_path = self.root.join("assets").join(format!("{}.bin.gz.tmp", asset.asset_id));
        fs::write(&tmp_path, &compressed).map_err(|e| format!("write {}: {e}", tmp_path.display()))?;
        fs::rename(&tmp_path, &final_path).map_err(|e| format!("commit {}: {e}", final_path.display()))?;

        let entry = MeshManifestEntry {
            asset_id: asset.asset_id.clone(),
            concept: asset.concept.clone(),
            caption: asset.caption.clone(),
            aliases: asset.aliases.clone(),
            hypernyms: asset.hypernyms.clone(),
            natural_height_m: asset.natural_height_m,
            vertex_count: asset.verts.len(),
            face_count: asset.faces.len(),
            content_hash: asset.content_hash.clone(),
            provenance: asset.provenance.clone(),
        };
        let mut guard = self.inner.write();
        guard.manifest.entries.insert(asset.asset_id.clone(), entry);
        if guard.asset_cache.len() > 256 {
            guard.asset_cache.clear();
        }
        guard.asset_cache.insert(asset.asset_id.clone(), asset.clone());
        rebuild_indices(&mut guard);
        Ok(())
    }

    pub fn load_asset(&self, asset_id: &str) -> Option<StoredMeshAsset> {
        if !is_safe_id(asset_id) {
            return None;
        }
        {
            let guard = self.inner.read();
            if let Some(cached) = guard.asset_cache.get(asset_id) {
                return Some(cached.clone());
            }
        }
        let path = self.root.join("assets").join(format!("{asset_id}.bin.gz"));
        let compressed = fs::read(path).ok()?;
        let mut decoder = GzDecoder::new(Cursor::new(compressed));
        let mut raw = Vec::new();
        decoder.read_to_end(&mut raw).ok()?;
        let asset: StoredMeshAsset = bincode::deserialize(&raw).ok()?;
        let mut guard = self.inner.write();
        if guard.asset_cache.len() > 256 {
            guard.asset_cache.clear();
        }
        guard.asset_cache.insert(asset_id.to_string(), asset.clone());
        Some(asset)
    }

    /// Synthesize a complete 3D scene (single or multi-object) from a plain-English
    /// prompt using the trained `multi_pool` neural fabric + persistent `MeshBank`.
    pub fn synthesize_prompt(
        &self,
        neuro: &NeuroRuntime,
        local_node_id: &str,
        prompt: &str,
        hops: usize,
        min_activation: f32,
    ) -> Result<Option<SynthesizedScenePackage>, String> {
        if self.asset_count() == 0 {
            return Ok(None);
        }
        self.ensure_grammar_trained(neuro, false);

        let cleaned_prompt = normalize_phrase(prompt);
        if cleaned_prompt.is_empty() {
            return Err("query must not be empty".to_string());
        }

        // 1. Segment prompt into object clauses + learned spatial relation connectors
        let (clauses, relations, mut modifiers_applied) =
            split_clauses_with_fabric(neuro, prompt, hops, min_activation);

        let mut instances: Vec<PlannedInstance> = Vec::new();
        let mut matched_reports_seed: Vec<(String, String, String, String, String, f32)> = Vec::new();
        let mut all_content_tokens = Vec::new();
        let mut grounded_token_count = 0usize;
        let mut unmatched_tokens = Vec::new();
        let mut confidence_accum = Vec::new();

        for clause in &clauses {
            let resolved = self.resolve_clause(neuro, clause, hops, min_activation);
            all_content_tokens.extend(resolved.content_tokens.iter().cloned());
            grounded_token_count += resolved.grounded_tokens;
            unmatched_tokens.extend(resolved.unmatched_tokens.iter().cloned());
            modifiers_applied.extend(resolved.modifiers.iter().cloned());

            if let Some(hit) = resolved.primary {
                confidence_accum.push(hit.confidence);
                matched_reports_seed.push((
                    clause.trim().to_string(),
                    hit.query_span.clone(),
                    hit.asset.concept.clone(),
                    hit.asset.asset_id.clone(),
                    hit.match_kind.clone(),
                    hit.confidence,
                ));
                instances.push(PlannedInstance {
                    asset: hit.asset,
                    count: resolved.count,
                    requested_height_m: resolved.requested_height_m,
                    scale_mult: resolved.scale_mult,
                    pose: resolved.pose,
                    tint_rgb: resolved.tint_rgb,
                    query_span: hit.query_span,
                    match_kind: hit.match_kind,
                    confidence: hit.confidence,
                    clause: clause.trim().to_string(),
                });
            }
        }

        if instances.is_empty() {
            let total_tok = all_content_tokens.len().max(1);
            return Ok(Some(SynthesizedScenePackage {
                verts: Vec::new(),
                normals: Vec::new(),
                uvs: Vec::new(),
                faces: Vec::new(),
                colors: Vec::new(),
                groups: Vec::new(),
                vertex_count: 0,
                face_count: 0,
                obj: String::new(),
                mtl: String::new(),
                albedo_b64: String::new(),
                uv_layout_b64: String::new(),
                grounding: MeshGroundingReport {
                    grounded: false,
                    input_token_coverage: grounded_token_count as f32 / total_tok as f32,
                    integrated_confidence: 0.0,
                    matched_concepts: Vec::new(),
                    modifiers_applied,
                    unmatched_tokens,
                    peer_contributions: Vec::new(),
                    reason: Some("No trained 3D concept in the W1z4rD mesh bank matched this description.".to_string()),
                    what_would_help: Some("Ingest a permissive CC0/CC-BY 3D reference for the missing noun(s) or sync with a peer W1z4rD node.".to_string()),
                },
                credits: Vec::new(),
            }));
        }

        // 2. Transform each planned instance into world-space geometry(s) and place via relations
        let mut clause_geoms: Vec<PlacedGroup> = Vec::with_capacity(instances.len());
        for inst in &instances {
            clause_geoms.push(build_clause_geometry(inst)?);
        }

        // Apply binary spatial relations right-to-left (when clauses aligned with relations)
        let active_rel_count = relations.len().min(clause_geoms.len().saturating_sub(1));
        for idx in (0..active_rel_count).rev() {
            let anchor_bounds = group_bounds(&clause_geoms[idx + 1]);
            apply_relation_offset(&mut clause_geoms[idx], anchor_bounds, &relations[idx]);
        }

        // Re-center whole scene on X/Z, preserving Y >= 0 (including airborne height!)
        let scene_min_max = overall_bounds(&clause_geoms);
        let center_x = 0.5 * (scene_min_max.0[0] + scene_min_max.1[0]);
        let center_z = 0.5 * (scene_min_max.0[2] + scene_min_max.1[2]);
        let floor_shift_y = if scene_min_max.0[1] < 0.0 { -scene_min_max.0[1] } else { 0.0 };
        for g in &mut clause_geoms {
            translate_group(g, [-center_x, floor_shift_y, -center_z]);
        }

        // 3. Pack UV islands & bake combined 1024x1024 albedo.png + uv-layout.png
        let total_tiles: usize = clause_geoms.iter().map(|g| g.submeshes.len()).sum();
        let grid = (total_tiles as f32).sqrt().ceil().max(1.0) as u32;
        let cell_px = ATLAS_SIZE / grid;
        let pad_px = if grid > 1 { 4u32 } else { 0u32 };
        let inner_px = cell_px.saturating_sub(pad_px * 2).max(16);

        let mut atlas_img = RgbImage::from_pixel(ATLAS_SIZE, ATLAS_SIZE, Rgb([32, 36, 42]));
        let mut all_verts: Vec<[f32; 3]> = Vec::new();
        let mut all_normals: Vec<[f32; 3]> = Vec::new();
        let mut all_uvs: Vec<[f32; 2]> = Vec::new();
        let mut all_faces: Vec<[u32; 3]> = Vec::new();
        let mut all_colors: Vec<[f32; 3]> = Vec::new();
        let mut all_groups: Vec<u32> = Vec::new();
        let mut group_names: Vec<String> = Vec::new();
        let mut matched_concepts: Vec<MatchedConceptReport> = Vec::new();
        let mut credits_map: BTreeMap<String, MeshProvenance> = BTreeMap::new();
        let mut peer_nodes: BTreeSet<String> = BTreeSet::new();

        let mut tile_idx = 0u32;
        for (group_idx, g) in clause_geoms.iter().enumerate() {
            let group_label = format!(
                "{:02}_{}",
                group_idx + 1,
                sanitize_id(&g.concept)
            );
            group_names.push(group_label.clone());
            let (bmin, bmax) = group_bounds(g);
            matched_concepts.push(MatchedConceptReport {
                clause: g.clause.clone(),
                query_span: g.query_span.clone(),
                concept: g.concept.clone(),
                asset_id: g.asset_id.clone(),
                match_kind: g.match_kind.clone(),
                confidence: (g.confidence * 1000.0).round() / 1000.0,
                group: group_label,
                bounds_min: round_vec3(bmin),
                bounds_max: round_vec3(bmax),
            });
            if !g.provenance.origin_node_id.is_empty() && g.provenance.origin_node_id != local_node_id {
                peer_nodes.insert(g.provenance.origin_node_id.clone());
            }
            credits_map.insert(g.asset_id.clone(), g.provenance.clone());

            for sub in &g.submeshes {
                let col = tile_idx % grid;
                let row = tile_idx / grid;
                tile_idx += 1;

                let resized = image::imageops::resize(&sub.texture, inner_px, inner_px, FilterType::Triangle);
                let x0 = col * cell_px + pad_px;
                let y0 = row * cell_px + pad_px;
                blit_with_gutter(&mut atlas_img, &resized, x0, y0, pad_px);

                let u_min = x0 as f32 / ATLAS_SIZE as f32;
                let u_span = inner_px as f32 / ATLAS_SIZE as f32;
                // OBJ v=0 is bottom of image, whereas image y=0 is top of image:
                let v_top = 1.0 - (y0 as f32 / ATLAS_SIZE as f32);
                let v_bottom = 1.0 - ((y0 + inner_px) as f32 / ATLAS_SIZE as f32);
                let v_span = v_top - v_bottom;

                let base_vertex = all_verts.len() as u32;
                for i in 0..sub.verts.len() {
                    let raw_uv = sub.uvs[i];
                    let u_clamped = raw_uv[0].rem_euclid(1.0);
                    let v_clamped = raw_uv[1].rem_euclid(1.0);
                    let mapped_u = (u_min + u_clamped * u_span).clamp(0.0, 1.0);
                    let mapped_v = (v_bottom + v_clamped * v_span).clamp(0.0, 1.0);

                    let px = ((mapped_u * (ATLAS_SIZE - 1) as f32).round() as u32).min(ATLAS_SIZE - 1);
                    let py = (((1.0 - mapped_v) * (ATLAS_SIZE - 1) as f32).round() as u32).min(ATLAS_SIZE - 1);
                    let rgb = atlas_img.get_pixel(px, py).0;
                    let lin = [
                        (rgb[0] as f32 / 255.0).powf(2.2),
                        (rgb[1] as f32 / 255.0).powf(2.2),
                        (rgb[2] as f32 / 255.0).powf(2.2),
                    ];

                    all_verts.push(sub.verts[i]);
                    all_normals.push(sub.normals[i]);
                    all_uvs.push([mapped_u, mapped_v]);
                    all_colors.push(lin);
                    all_groups.push(group_idx as u32);
                }
                for &[a, b, c] in &sub.faces {
                    all_faces.push([base_vertex + a, base_vertex + b, base_vertex + c]);
                }
            }
        }

        let uv_layout_img = render_uv_layout(&all_uvs, &all_faces);
        let albedo_png = encode_png(&DynamicImage::ImageRgb8(atlas_img))?;
        let uv_layout_png = encode_png(&DynamicImage::ImageRgb8(uv_layout_img))?;

        let obj = serialize_obj(&all_verts, &all_uvs, &all_normals, &all_faces, &all_groups, &group_names);
        let mtl = "newmtl W1z4rD_Albedo\nKa 0.12 0.12 0.12\nKd 1.0 1.0 1.0\nKs 0.04 0.04 0.04\nNs 18.0\nd 1.0\nmap_Kd albedo.png\n".to_string();

        let total_tok = all_content_tokens.len().max(1);
        let coverage = (grounded_token_count as f32 / total_tok as f32).clamp(0.0, 1.0);
        let mean_conf = if confidence_accum.is_empty() {
            0.0
        } else {
            confidence_accum.iter().sum::<f32>() / confidence_accum.len() as f32
        };

        Ok(Some(SynthesizedScenePackage {
            vertex_count: all_verts.len(),
            face_count: all_faces.len(),
            verts: all_verts,
            normals: all_normals,
            uvs: all_uvs,
            faces: all_faces,
            colors: all_colors,
            groups: all_groups,
            obj,
            mtl,
            albedo_b64: B64.encode(&albedo_png),
            uv_layout_b64: B64.encode(&uv_layout_png),
            grounding: MeshGroundingReport {
                grounded: true,
                input_token_coverage: (coverage * 1000.0).round() / 1000.0,
                integrated_confidence: (mean_conf * 1000.0).round() / 1000.0,
                matched_concepts,
                modifiers_applied,
                unmatched_tokens,
                peer_contributions: peer_nodes.into_iter().collect(),
                reason: None,
                what_would_help: None,
            },
            credits: credits_map.into_values().collect(),
        }))
    }

    fn resolve_clause(
        &self,
        neuro: &NeuroRuntime,
        clause: &str,
        hops: usize,
        min_activation: f32,
    ) -> ClauseResolution {
        let mut res = ClauseResolution::default();
        res.count = 1;
        res.scale_mult = 1.0;

        // Explicit metric height override e.g. "2 m tall", "45 cm high"
        if let Some(h) = parse_explicit_height_m(clause) {
            res.requested_height_m = Some(h);
            res.modifiers.push(format!("height:{h:.3}m"));
        }

        let raw_tokens = tokenize_words(clause);
        if raw_tokens.is_empty() {
            return res;
        }

        let mut consumed = vec![false; raw_tokens.len()];

        // Mark stop-words / articles as non-content
        for (i, tok) in raw_tokens.iter().enumerate() {
            if let Some(n) = parse_count_token(tok) {
                if i <= 1 {
                    res.count = n.clamp(1, 8);
                    consumed[i] = true;
                    res.modifiers.push(format!("count:{}", res.count));
                }
            }
        }

        // First check if the entire normalized content phrase directly hits a specific asset/concept
        let content_words: Vec<(usize, String)> = raw_tokens
            .iter()
            .enumerate()
            .filter(|(i, w)| !consumed[*i] && !is_article_or_filler(w))
            .map(|(i, w)| (i, w.clone()))
            .collect();
        res.content_tokens = content_words.iter().map(|(_, w)| w.clone()).collect();

        // Scan modifiers (poses, scales, colors/materials) on 3-gram down to 1-gram spans
        let mut modifier_indices = HashSet::new();
        for span_len in (1..=3).rev() {
            if raw_tokens.len() < span_len {
                continue;
            }
            for start in 0..=(raw_tokens.len() - span_len) {
                if (start..start + span_len).any(|k| modifier_indices.contains(&k)) {
                    continue;
                }
                let phrase = raw_tokens[start..start + span_len].join(" ");
                if let Some((pose_tok, _conf)) = query_pool_with_grammar_fallback(
                    neuro,
                    &phrase,
                    POOL_POSE,
                    GRAMMAR_POSES,
                    hops,
                    min_activation,
                ) {
                    apply_pose_token(&mut res, &pose_tok);
                    for k in start..start + span_len {
                        modifier_indices.insert(k);
                    }
                    continue;
                }
                if span_len <= 2 {
                    if let Some((mat_tok, _conf)) = query_pool_with_grammar_fallback(
                        neuro,
                        &phrase,
                        POOL_MATERIAL,
                        GRAMMAR_MATERIALS,
                        hops,
                        min_activation,
                    ) {
                        if let Some(rgb) = parse_color_token(&mat_tok) {
                            res.tint_rgb = Some(rgb);
                            res.modifiers.push(mat_tok);
                            for k in start..start + span_len {
                                modifier_indices.insert(k);
                            }
                        }
                    }
                }
            }
        }

        // Resolve the primary 3D concept:
        //   Pass 1: Exact multi-word asset/concept phrase match across full content_words
        //           (so compound concepts like "toy car", "polar bear", "pine tree", "gold bar" win intact).
        //   Pass 2: Neural + hypernym lookup on pure noun tokens (with pose/color modifiers removed,
        //           so "a golden bird flying in the air" queries cleanly on "bird"!).
        //   Pass 3: Fallback to full content_words if the noun itself was also a color/modifier word
        //           (e.g. "an orange", "a gold coin").
        let non_modifier_words: Vec<(usize, String)> = content_words
            .iter()
            .filter(|(idx, _)| !modifier_indices.contains(idx))
            .cloned()
            .collect();

        let mut best_hit: Option<ConceptHit> = None;

        // Pass 1: exact multi-word phrase hit on content_words (span >= 2)
        let max_full = content_words.len().min(4);
        'exact_multi: for span_len in (2..=max_full).rev() {
            for start in 0..=(content_words.len() - span_len) {
                let raw_span = content_words[start..start + span_len]
                    .iter()
                    .map(|(_, w)| w.as_str())
                    .collect::<Vec<_>>()
                    .join(" ");
                let singular_span = content_words[start..start + span_len]
                    .iter()
                    .enumerate()
                    .map(|(j, (_, w))| if j + 1 == span_len { singularize(w) } else { w.clone() })
                    .collect::<Vec<_>>()
                    .join(" ");
                for candidate in [raw_span.as_str(), singular_span.as_str()] {
                    if let Some(hit) = self.lookup_exact_only(candidate) {
                        best_hit = Some(hit);
                        for item in &content_words[start..start + span_len] {
                            consumed[item.0] = true;
                        }
                        break 'exact_multi;
                    }
                }
            }
        }

        // Pass 2 & Pass 3: non_modifier_words first, then content_words
        if best_hit.is_none() {
            for tok_list in [&non_modifier_words, &content_words] {
                if tok_list.is_empty() {
                    continue;
                }
                let max_span = tok_list.len().min(4);
                'span_search: for span_len in (1..=max_span).rev() {
                    for start in 0..=(tok_list.len() - span_len) {
                        let raw_span = tok_list[start..start + span_len]
                            .iter()
                            .map(|(_, w)| w.as_str())
                            .collect::<Vec<_>>()
                            .join(" ");
                        let singular_span = tok_list[start..start + span_len]
                            .iter()
                            .enumerate()
                            .map(|(j, (_, w))| {
                                if j + 1 == span_len {
                                    singularize(w)
                                } else {
                                    w.clone()
                                }
                            })
                            .collect::<Vec<_>>()
                            .join(" ");

                        for candidate in [raw_span.as_str(), singular_span.as_str()] {
                            if let Some(hit) = self.lookup_concept_span(neuro, candidate, hops, min_activation) {
                                best_hit = Some(hit);
                                for item in &tok_list[start..start + span_len] {
                                    consumed[item.0] = true;
                                }
                                break 'span_search;
                            }
                        }
                    }
                }
                if best_hit.is_some() {
                    break;
                }
            }
        }

        for idx in &modifier_indices {
            consumed[*idx] = true;
        }

        let mut grounded = 0usize;
        for (idx, word) in &content_words {
            if consumed[*idx] {
                grounded += 1;
            } else {
                res.unmatched_tokens.push(word.clone());
            }
        }
        res.grounded_tokens = grounded;
        res.primary = best_hit;
        res
    }

    fn lookup_exact_only(&self, phrase: &str) -> Option<ConceptHit> {
        let norm = normalize_phrase(phrase);
        if norm.is_empty() || is_article_or_filler(&norm) {
            return None;
        }
        let target = {
            let guard = self.inner.read();
            guard.phrase_targets.get(&norm).cloned()
        }?;
        if let Some(aid) = target.strip_prefix("asset:") {
            let asset = self.load_asset(aid)?;
            return Some(ConceptHit {
                asset,
                query_span: norm,
                match_kind: "exact_phrase".to_string(),
                confidence: 0.96,
            });
        }
        if let Some(cname) = target.strip_prefix("concept:") {
            let asset = self.best_asset_for_concept(cname, &norm)?;
            return Some(ConceptHit {
                asset,
                query_span: norm,
                match_kind: "exact_concept".to_string(),
                confidence: 0.95,
            });
        }
        None
    }

    fn lookup_concept_span(
        &self,
        neuro: &NeuroRuntime,
        phrase: &str,
        hops: usize,
        min_activation: f32,
    ) -> Option<ConceptHit> {
        let norm = normalize_phrase(phrase);
        if norm.is_empty() || is_article_or_filler(&norm) {
            return None;
        }
        let atoms: Vec<String> = norm.chars().map(char_label).collect();
        let mp = neuro.multi_pool_query_with_confidence(POOL_LANG, &atoms, hops.max(1), min_activation.min(0.02));

        // 0. Canonical concept or exact phrase priority (never let a sub-variant alias override an exact concept!)
        let ckey = normalize_concept_key(&norm);
        if let Some(asset) = self.best_asset_for_concept(&ckey, &norm) {
            let mp_conf = mp.get(POOL_CONCEPT).map(|(_, c)| *c).unwrap_or(0.95).max(0.92);
            return Some(ConceptHit {
                asset,
                query_span: norm,
                match_kind: "exact_concept".to_string(),
                confidence: mp_conf,
            });
        }
        if let Some(mut exact_hit) = self.lookup_exact_only(&norm) {
            if let Some((_, c)) = mp.get(POOL_CONCEPT).or_else(|| mp.get(POOL_ASSET)) {
                exact_hit.confidence = exact_hit.confidence.max(*c);
            }
            return Some(exact_hit);
        }

        // 1. Direct neural recall in `mesh_asset` (verified against concept/alias/hypernym plausibility)
        if let Some((asset_tok, conf)) = mp.get(POOL_ASSET) {
            let aid = asset_tok.strip_prefix("asset:").unwrap_or(asset_tok);
            if let Some(asset) = self.load_asset(aid) {
                if asset_matches_query(&asset, &norm) {
                    return Some(ConceptHit {
                        asset,
                        query_span: norm,
                        match_kind: "neural_asset".to_string(),
                        confidence: (*conf).max(0.75),
                    });
                }
            }
        }

        // 2. Neural recall in `mesh_concept` (verified against concept/alias/hypernym plausibility)
        if let Some((concept_tok, conf)) = mp.get(POOL_CONCEPT) {
            let cname = concept_tok.strip_prefix("concept:").unwrap_or(concept_tok);
            if let Some(asset) = self.best_asset_for_concept(cname, &norm) {
                if asset_matches_query(&asset, &norm) {
                    return Some(ConceptHit {
                        asset,
                        query_span: norm,
                        match_kind: "neural_concept".to_string(),
                        confidence: (*conf).max(0.72),
                    });
                }
            }
        }

        // 3. Exact manifest phrase/alias/concept index (handles newly synced / cold-tiered concepts)
        let target_opt = {
            let guard = self.inner.read();
            guard.phrase_targets.get(&norm).cloned()
        };
        if let Some(target) = target_opt {
            if let Some(aid) = target.strip_prefix("asset:") {
                if let Some(asset) = self.load_asset(aid) {
                    return Some(ConceptHit {
                        asset,
                        query_span: norm,
                        match_kind: "indexed_asset".to_string(),
                        confidence: 0.85,
                    });
                }
            } else if let Some(cname) = target.strip_prefix("concept:") {
                if let Some(asset) = self.best_asset_for_concept(cname, &norm) {
                    return Some(ConceptHit {
                        asset,
                        query_span: norm,
                        match_kind: "indexed_concept".to_string(),
                        confidence: 0.80,
                    });
                }
            }
        }

        // 4. Hypernym / taxonomic parent group recall (e.g. "bird" -> children ["eagle", "duck", ...])
        let child_concepts = {
            let guard = self.inner.read();
            guard.hypernym_children.get(&norm).cloned()
        };
        if let Some(children) = child_concepts {
            for child in children {
                if let Some(asset) = self.best_asset_for_concept(&child, &norm) {
                    return Some(ConceptHit {
                        asset,
                        query_span: norm,
                        match_kind: "hypernym_family".to_string(),
                        confidence: 0.68,
                    });
                }
            }
        }

        // 5. Built-in English synonym / hypernym bridge to grounded concepts in bank
        if let Some(mapped) = builtin_lexical_bridge(&norm) {
            for candidate in mapped {
                if let Some(asset) = self.best_asset_for_concept(candidate, &norm) {
                    return Some(ConceptHit {
                        asset,
                        query_span: norm,
                        match_kind: "synonym_hypernym_bridge".to_string(),
                        confidence: 0.58,
                    });
                }
            }
        }

        None
    }

    fn best_asset_for_concept(&self, concept: &str, query_hint: &str) -> Option<StoredMeshAsset> {
        let key = normalize_concept_key(concept);
        let ids = {
            let guard = self.inner.read();
            let list = guard.concept_assets.get(&key)?.clone();
            let q_words: HashSet<&str> = query_hint.split_whitespace().collect();
            let mut scored: Vec<(usize, usize, String)> = list
                .into_iter()
                .filter_map(|id| {
                    let entry = guard.manifest.entries.get(&id)?;
                    let cap_norm = normalize_phrase(&entry.caption);
                    let overlap = cap_norm
                        .split_whitespace()
                        .filter(|w| q_words.contains(w))
                        .count();
                    Some((overlap, entry.face_count, id))
                })
                .collect();
            scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
            scored.into_iter().map(|(_, _, id)| id).collect::<Vec<_>>()
        };
        for id in ids {
            if let Some(asset) = self.load_asset(&id) {
                return Some(asset);
            }
        }
        None
    }
}

// ── Geometry & Composition Internals ──────────────────────────────────────────

#[derive(Debug, Default, Clone)]
struct PoseTransform {
    pitch_rad: f32,
    yaw_rad: f32,
    roll_rad: f32,
    elevate_ratio: f32,
}

#[derive(Debug, Default)]
struct ClauseResolution {
    primary: Option<ConceptHit>,
    count: usize,
    requested_height_m: Option<f32>,
    scale_mult: f32,
    pose: PoseTransform,
    tint_rgb: Option<[u8; 3]>,
    modifiers: Vec<String>,
    content_tokens: Vec<String>,
    grounded_tokens: usize,
    unmatched_tokens: Vec<String>,
}

#[derive(Debug)]
struct ConceptHit {
    asset: StoredMeshAsset,
    query_span: String,
    match_kind: String,
    confidence: f32,
}

struct PlannedInstance {
    asset: StoredMeshAsset,
    count: usize,
    requested_height_m: Option<f32>,
    scale_mult: f32,
    pose: PoseTransform,
    tint_rgb: Option<[u8; 3]>,
    query_span: String,
    match_kind: String,
    confidence: f32,
    clause: String,
}

struct TransformedSubmesh {
    verts: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    faces: Vec<[u32; 3]>,
    texture: RgbImage,
}

struct PlacedGroup {
    concept: String,
    asset_id: String,
    query_span: String,
    match_kind: String,
    confidence: f32,
    clause: String,
    provenance: MeshProvenance,
    submeshes: Vec<TransformedSubmesh>,
}

fn build_clause_geometry(inst: &PlannedInstance) -> Result<PlacedGroup, String> {
    let decoded = image::load_from_memory(&inst.asset.albedo_png)
        .map_err(|e| format!("decode albedo for {}: {e}", inst.asset.asset_id))?
        .to_rgb8();
    let base_tex = if let Some(tint) = inst.tint_rgb {
        tint_preserve_shading(&decoded, tint)
    } else {
        decoded
    };

    let (raw_min, raw_max) = verts_bounds(&inst.asset.verts);
    let raw_height = (raw_max[1] - raw_min[1]).max(1e-4);
    let target_height = inst
        .requested_height_m
        .unwrap_or_else(|| inst.asset.natural_height_m.max(0.08) * inst.scale_mult.clamp(0.15, 6.0));
    let scale = target_height / raw_height;
    let raw_cx = 0.5 * (raw_min[0] + raw_max[0]);
    let raw_cz = 0.5 * (raw_min[2] + raw_max[2]);

    let rot = euler_matrix(inst.pose.pitch_rad, inst.pose.yaw_rad, inst.pose.roll_rad);
    let mut proto_verts: Vec<[f32; 3]> = inst
        .asset
        .verts
        .iter()
        .map(|v| {
            let centered = [
                (v[0] - raw_cx) * scale,
                (v[1] - raw_min[1]) * scale,
                (v[2] - raw_cz) * scale,
            ];
            mat3_mul(rot, centered)
        })
        .collect();
    let proto_normals: Vec<[f32; 3]> = inst
        .asset
        .normals
        .iter()
        .map(|n| normalize3(mat3_mul(rot, *n)))
        .collect();

    // Rest rotated mesh cleanly on y=0, then apply airborne elevation if requested
    let (pmin, pmax) = verts_bounds(&proto_verts);
    let lift_y = -pmin[1] + inst.pose.elevate_ratio * (pmax[1] - pmin[1]).max(target_height);
    let pcx = 0.5 * (pmin[0] + pmax[0]);
    let pcz = 0.5 * (pmin[2] + pmax[2]);
    for v in &mut proto_verts {
        v[0] -= pcx;
        v[1] += lift_y;
        v[2] -= pcz;
    }

    let (bmin, bmax) = verts_bounds(&proto_verts);
    let width_x = (bmax[0] - bmin[0]).max(0.05);
    let gap = (width_x * 0.22).min(0.45);
    let step_x = width_x + gap;

    let mut submeshes = Vec::with_capacity(inst.count);
    let half = (inst.count.saturating_sub(1)) as f32 * 0.5;
    for copy_idx in 0..inst.count {
        let dx = (copy_idx as f32 - half) * step_x;
        let copy_verts = proto_verts
            .iter()
            .map(|v| [v[0] + dx, v[1], v[2]])
            .collect();
        submeshes.push(TransformedSubmesh {
            verts: copy_verts,
            normals: proto_normals.clone(),
            uvs: inst.asset.uvs.clone(),
            faces: inst.asset.faces.clone(),
            texture: base_tex.clone(),
        });
    }

    Ok(PlacedGroup {
        concept: inst.asset.concept.clone(),
        asset_id: inst.asset.asset_id.clone(),
        query_span: inst.query_span.clone(),
        match_kind: inst.match_kind.clone(),
        confidence: inst.confidence,
        clause: inst.clause.clone(),
        provenance: inst.asset.provenance.clone(),
        submeshes,
    })
}

fn apply_relation_offset(subject: &mut PlacedGroup, anchor: ([f32; 3], [f32; 3]), rel: &str) {
    let (own_min, own_max) = group_bounds(subject);
    let (peer_min, peer_max) = anchor;
    let own_ext = [
        own_max[0] - own_min[0],
        own_max[1] - own_min[1],
        own_max[2] - own_min[2],
    ];
    let peer_ext = [
        peer_max[0] - peer_min[0],
        peer_max[1] - peer_min[1],
        peer_max[2] - peer_min[2],
    ];
    let own_center = [
        0.5 * (own_min[0] + own_max[0]),
        0.5 * (own_min[1] + own_max[1]),
        0.5 * (own_min[2] + own_max[2]),
    ];
    let peer_center = [
        0.5 * (peer_min[0] + peer_max[0]),
        0.5 * (peer_min[1] + peer_max[1]),
        0.5 * (peer_min[2] + peer_max[2]),
    ];
    let gap = (0.18 * own_ext[0].max(own_ext[2]).min(peer_ext[0].max(peer_ext[2]))).clamp(0.03, 0.35);

    match rel {
        "rel:on" => {
            let dx = peer_center[0] - own_center[0];
            let dy = peer_max[1] - own_min[1];
            let dz = peer_center[2] - own_center[2];
            translate_group(subject, [dx, dy, dz]);
        }
        "rel:above" => {
            let hover = (0.45 * peer_ext[1]).clamp(0.25, 1.5);
            let dx = peer_center[0] - own_center[0];
            let dy = peer_max[1] + hover - own_min[1];
            let dz = peer_center[2] - own_center[2];
            translate_group(subject, [dx, dy, dz]);
        }
        "rel:under" => {
            // Place subject on floor beneath anchor, or lift anchor? Since we move subject:
            let dx = peer_center[0] - own_center[0];
            let dy = peer_min[1] - own_min[1];
            let dz = peer_center[2] - own_center[2];
            translate_group(subject, [dx, dy, dz]);
        }
        "rel:front" => {
            let dx = peer_center[0] - own_center[0];
            let dy = peer_min[1] - own_min[1];
            let dz = peer_max[2] + gap - own_min[2];
            translate_group(subject, [dx, dy, dz]);
        }
        "rel:behind" => {
            let dx = peer_center[0] - own_center[0];
            let dy = peer_min[1] - own_min[1];
            let dz = peer_min[2] - gap - own_max[2];
            translate_group(subject, [dx, dy, dz]);
        }
        "rel:wearing" => {
            // Note: in "A wearing B" (e.g. "a man in a coat"), subject is A (man) and anchor is B (coat).
            // Place A so B sits on A's upper torso [0.35..0.85 of A's height]!
            let target_torso_y = own_min[1] + 0.58 * own_ext[1];
            let dx = peer_center[0] - own_center[0];
            let dy = peer_center[1] - target_torso_y;
            let dz = peer_center[2] - own_center[2];
            translate_group(subject, [dx, dy, dz]);
        }
        "rel:with" => {
            // Subject beside/holding accessory at front-side
            let dx = peer_min[0] - gap * 0.5 - own_max[0];
            let dy = peer_min[1] - own_min[1];
            let dz = peer_center[2] - own_center[2];
            translate_group(subject, [dx, dy, dz]);
        }
        _ => {
            // "rel:beside" default: subject to the left (-X) of anchor
            let dx = peer_min[0] - gap - own_max[0];
            let dy = peer_min[1] - own_min[1];
            let dz = peer_center[2] - own_center[2];
            translate_group(subject, [dx, dy, dz]);
        }
    }
}

fn translate_group(group: &mut PlacedGroup, delta: [f32; 3]) {
    for sub in &mut group.submeshes {
        for v in &mut sub.verts {
            v[0] += delta[0];
            v[1] += delta[1];
            v[2] += delta[2];
        }
    }
}

fn group_bounds(group: &PlacedGroup) -> ([f32; 3], [f32; 3]) {
    let mut min_v = [f32::INFINITY; 3];
    let mut max_v = [f32::NEG_INFINITY; 3];
    for sub in &group.submeshes {
        for v in &sub.verts {
            for k in 0..3 {
                min_v[k] = min_v[k].min(v[k]);
                max_v[k] = max_v[k].max(v[k]);
            }
        }
    }
    if !min_v[0].is_finite() {
        ([0.0; 3], [0.0; 3])
    } else {
        (min_v, max_v)
    }
}

fn overall_bounds(groups: &[PlacedGroup]) -> ([f32; 3], [f32; 3]) {
    let mut min_v = [f32::INFINITY; 3];
    let mut max_v = [f32::NEG_INFINITY; 3];
    for g in groups {
        let ( gmin, gmax ) = group_bounds(g);
        for k in 0..3 {
            min_v[k] = min_v[k].min(gmin[k]);
            max_v[k] = max_v[k].max(gmax[k]);
        }
    }
    if !min_v[0].is_finite() {
        ([0.0; 3], [0.0; 3])
    } else {
        (min_v, max_v)
    }
}

fn verts_bounds(verts: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    let mut min_v = [f32::INFINITY; 3];
    let mut max_v = [f32::NEG_INFINITY; 3];
    for v in verts {
        for k in 0..3 {
            min_v[k] = min_v[k].min(v[k]);
            max_v[k] = max_v[k].max(v[k]);
        }
    }
    (min_v, max_v)
}

fn round_vec3(v: [f32; 3]) -> [f32; 3] {
    [
        (v[0] * 10000.0).round() / 10000.0,
        (v[1] * 10000.0).round() / 10000.0,
        (v[2] * 10000.0).round() / 10000.0,
    ]
}

fn euler_matrix(pitch: f32, yaw: f32, roll: f32) -> [[f32; 3]; 3] {
    let (sx, cx) = pitch.sin_cos();
    let (sy, cy) = yaw.sin_cos();
    let (sz, cz) = roll.sin_cos();
    // Ry(yaw) * Rx(pitch) * Rz(roll)
    [
        [cy * cz + sy * sx * sz, -cy * sz + sy * sx * cz, sy * cx],
        [cx * sz, cx * cz, -sx],
        [-sy * cz + cy * sx * sz, sy * sz + cy * sx * cz, cy * cx],
    ]
}

fn mat3_mul(m: [[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
    [v[0] / len, v[1] / len, v[2] / len]
}

fn tint_preserve_shading(src: &RgbImage, target: [u8; 3]) -> RgbImage {
    let mut out = RgbImage::new(src.width(), src.height());
    let tr = target[0] as f32 / 255.0;
    let tg = target[1] as f32 / 255.0;
    let tb = target[2] as f32 / 255.0;
    for (x, y, px) in src.enumerate_pixels() {
        let r = px.0[0] as f32 / 255.0;
        let g = px.0[1] as f32 / 255.0;
        let b = px.0[2] as f32 / 255.0;
        let lum = (0.299 * r + 0.587 * g + 0.114 * b).clamp(0.18, 1.25);
        let shade = (lum / 0.72).clamp(0.28, 1.35);
        let nr = ((0.78 * (tr * shade) + 0.22 * r).clamp(0.0, 1.0) * 255.0).round() as u8;
        let ng = ((0.78 * (tg * shade) + 0.22 * g).clamp(0.0, 1.0) * 255.0).round() as u8;
        let nb = ((0.78 * (tb * shade) + 0.22 * b).clamp(0.0, 1.0) * 255.0).round() as u8;
        out.put_pixel(x, y, Rgb([nr, ng, nb]));
    }
    out
}

fn blit_with_gutter(dst: &mut RgbImage, tile: &RgbImage, x0: u32, y0: u32, pad: u32) {
    let w = tile.width();
    let h = tile.height();
    for ty in 0..h {
        for tx in 0..w {
            dst.put_pixel(x0 + tx, y0 + ty, *tile.get_pixel(tx, ty));
        }
    }
    for p in 1..=pad {
        for tx in 0..w {
            if y0 >= p {
                dst.put_pixel(x0 + tx, y0 - p, *tile.get_pixel(tx, 0));
            }
            if y0 + h + p - 1 < dst.height() {
                dst.put_pixel(x0 + tx, y0 + h + p - 1, *tile.get_pixel(tx, h - 1));
            }
        }
        for ty in 0..h {
            if x0 >= p {
                dst.put_pixel(x0 - p, y0 + ty, *tile.get_pixel(0, ty));
            }
            if x0 + w + p - 1 < dst.width() {
                dst.put_pixel(x0 + w + p - 1, y0 + ty, *tile.get_pixel(w - 1, ty));
            }
        }
    }
}

fn render_uv_layout(uvs: &[[f32; 2]], faces: &[[u32; 3]]) -> RgbImage {
    let mut img = RgbImage::from_pixel(ATLAS_SIZE, ATLAS_SIZE, Rgb([11, 21, 27]));
    let fill = Rgb([31, 78, 71]);
    let wire = Rgb([114, 232, 181]);
    let s = (ATLAS_SIZE - 1) as f32;

    for &[ia, ib, ic] in faces {
        let a = uvs[ia as usize];
        let b = uvs[ib as usize];
        let c = uvs[ic as usize];
        let pa = [a[0] * s, (1.0 - a[1]) * s];
        let pb = [b[0] * s, (1.0 - b[1]) * s];
        let pc = [c[0] * s, (1.0 - c[1]) * s];
        fill_triangle_2d(&mut img, pa, pb, pc, fill);
    }
    for &[ia, ib, ic] in faces {
        let a = uvs[ia as usize];
        let b = uvs[ib as usize];
        let c = uvs[ic as usize];
        let pa = [(a[0] * s).round() as i32, ((1.0 - a[1]) * s).round() as i32];
        let pb = [(b[0] * s).round() as i32, ((1.0 - b[1]) * s).round() as i32];
        let pc = [(c[0] * s).round() as i32, ((1.0 - c[1]) * s).round() as i32];
        draw_line_2d(&mut img, pa, pb, wire);
        draw_line_2d(&mut img, pb, pc, wire);
        draw_line_2d(&mut img, pc, pa, wire);
    }
    img
}

fn fill_triangle_2d(img: &mut RgbImage, a: [f32; 2], b: [f32; 2], c: [f32; 2], color: Rgb<u8>) {
    let min_x = a[0].min(b[0]).min(c[0]).floor().max(0.0) as i32;
    let max_x = a[0].max(b[0]).max(c[0]).ceil().min((img.width() - 1) as f32) as i32;
    let min_y = a[1].min(b[1]).min(c[1]).floor().max(0.0) as i32;
    let max_y = a[1].max(b[1]).max(c[1]).ceil().min((img.height() - 1) as f32) as i32;
    let area = edge_fn(a, b, c);
    if area.abs() < 1e-4 || (max_x - min_x) > 512 || (max_y - min_y) > 512 {
        return;
    }
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let p = [x as f32 + 0.5, y as f32 + 0.5];
            let w0 = edge_fn(b, c, p);
            let w1 = edge_fn(c, a, p);
            let w2 = edge_fn(a, b, p);
            if (area > 0.0 && w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0)
                || (area < 0.0 && w0 <= 0.0 && w1 <= 0.0 && w2 <= 0.0)
            {
                img.put_pixel(x as u32, y as u32, color);
            }
        }
    }
}

#[inline]
fn edge_fn(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f32 {
    (c[0] - a[0]) * (b[1] - a[1]) - (c[1] - a[1]) * (b[0] - a[0])
}

fn draw_line_2d(img: &mut RgbImage, p0: [i32; 2], p1: [i32; 2], color: Rgb<u8>) {
    let (mut x0, mut y0) = (p0[0], p0[1]);
    let (x1, y1) = (p1[0], p1[1]);
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let w = img.width() as i32;
    let h = img.height() as i32;
    for _ in 0..2048 {
        if x0 >= 0 && x0 < w && y0 >= 0 && y0 < h {
            img.put_pixel(x0 as u32, y0 as u32, color);
        }
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}

fn encode_png(img: &DynamicImage) -> Result<Vec<u8>, String> {
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, ImageFormat::Png)
        .map_err(|e| format!("encode PNG: {e}"))?;
    Ok(buf.into_inner())
}

fn serialize_obj(
    verts: &[[f32; 3]],
    uvs: &[[f32; 2]],
    normals: &[[f32; 3]],
    faces: &[[u32; 3]],
    groups: &[u32],
    group_names: &[String],
) -> String {
    let mut s = String::with_capacity(verts.len() * 72 + faces.len() * 36 + 128);
    let _ = writeln!(s, "# W1z4rDV1510n Neural Mesh Package");
    let _ = writeln!(s, "mtllib mesh.mtl");
    let _ = writeln!(s, "o W1z4rD_Mesh");
    for &[x, y, z] in verts {
        let _ = writeln!(s, "v {x:.6} {y:.6} {z:.6}");
    }
    for &[u, v] in uvs {
        let _ = writeln!(s, "vt {u:.6} {v:.6}");
    }
    for &[nx, ny, nz] in normals {
        let _ = writeln!(s, "vn {nx:.6} {ny:.6} {nz:.6}");
    }
    let _ = writeln!(s, "usemtl W1z4rD_Albedo");
    let mut active_group: Option<u32> = None;
    for &[a, b, c] in faces {
        let g = groups.get(a as usize).copied().unwrap_or(0);
        if active_group != Some(g) {
            if let Some(name) = group_names.get(g as usize) {
                let _ = writeln!(s, "g {name}");
            }
            active_group = Some(g);
        }
        let (ai, bi, ci) = (a + 1, b + 1, c + 1);
        let _ = writeln!(s, "f {ai}/{ai}/{ai} {bi}/{bi}/{bi} {ci}/{ci}/{ci}");
    }
    s
}

// ── Validation, Persistence & Multi-Pool Training Helpers ────────────────────

fn register_mesh_pools(neuro: &NeuroRuntime) {
    for pool in [POOL_LANG, POOL_CONCEPT, POOL_ASSET, POOL_POSE, POOL_MATERIAL, POOL_LAYOUT] {
        neuro.multi_pool_register(pool);
    }
}

fn train_phrase_pair(
    neuro: &NeuroRuntime,
    src_pool: &str,
    src_phrase: &str,
    tgt_pool: &str,
    tgt_token: &str,
    passes: usize,
    lr: f32,
) {
    let norm = normalize_phrase(src_phrase);
    if norm.is_empty() || tgt_token.trim().is_empty() {
        return;
    }
    let src_atoms: Vec<String> = norm.chars().map(char_label).collect();
    let tgt_atoms: Vec<String> = tgt_token.chars().map(char_label).collect();
    for _ in 0..passes.max(1) {
        neuro.multi_pool_train_pair(src_pool, &src_atoms, tgt_pool, &tgt_atoms, lr);
    }
}

fn train_asset_associations(neuro: &NeuroRuntime, asset: &StoredMeshAsset, passes: usize, lr: f32) {
    let concept_target = format!("concept:{}", normalize_concept_key(&asset.concept));
    let asset_target = format!("asset:{}", asset.asset_id);

    train_phrase_pair(neuro, POOL_LANG, &asset.concept, POOL_CONCEPT, &concept_target, passes, lr);
    let spaced_concept = asset.concept.replace('_', " ");
    if spaced_concept != asset.concept {
        train_phrase_pair(neuro, POOL_LANG, &spaced_concept, POOL_CONCEPT, &concept_target, passes, lr);
    }

    for alias in &asset.aliases {
        train_phrase_pair(neuro, POOL_LANG, alias, POOL_CONCEPT, &concept_target, passes, lr);
        train_phrase_pair(neuro, POOL_LANG, alias, POOL_ASSET, &asset_target, (passes / 2).max(4), lr);
    }

    let clean_caption = strip_leading_articles(&normalize_phrase(&asset.caption));
    if !clean_caption.is_empty() && clean_caption.len() <= 64 {
        train_phrase_pair(neuro, POOL_LANG, &clean_caption, POOL_ASSET, &asset_target, (passes / 2).max(4), lr);
        train_phrase_pair(neuro, POOL_LANG, &clean_caption, POOL_CONCEPT, &concept_target, (passes / 2).max(4), lr);
    }

    let child_label = spaced_concept;
    for hyper in &asset.hypernyms {
        let h_norm = normalize_phrase(hyper);
        if !h_norm.is_empty() && h_norm != child_label {
            let _ = neuro.multi_pool_promote_hierarchy(POOL_LANG, &h_norm, std::slice::from_ref(&child_label));
        }
    }
    neuro.multi_pool_tick_all();
}

fn validate_and_build_asset(req: MeshIngestItemReq, local_node_id: &str) -> Result<StoredMeshAsset, String> {
    let concept = normalize_concept_key(&req.concept);
    if concept.is_empty() {
        return Err("concept must contain letters or digits".to_string());
    }
    let albedo_png = B64
        .decode(req.albedo_b64.trim())
        .map_err(|e| format!("invalid albedo_b64: {e}"))?;
    if albedo_png.is_empty() || albedo_png.len() > MAX_ALBEDO_BYTES {
        return Err("albedo PNG must be non-empty and <= 4 MiB".to_string());
    }
    let decoded: RgbaImage = image::load_from_memory(&albedo_png)
        .map_err(|e| format!("albedo_b64 is not a valid image: {e}"))?
        .to_rgba8();
    if decoded.width() == 0 || decoded.height() == 0 || decoded.width() > 2048 || decoded.height() > 2048 {
        return Err("albedo dimensions must be between 1x1 and 2048x2048".to_string());
    }

    let mut prov = req.provenance;
    if !matches!(prov.license.as_str(), "CC0-1.0" | "CC-BY-4.0") {
        return Err(format!(
            "unsupported license {:?}: only CC0-1.0 and CC-BY-4.0 are permitted",
            prov.license
        ));
    }
    if prov.license == "CC-BY-4.0" && prov.credit.trim().is_empty() {
        return Err("CC-BY-4.0 assets require non-empty creator credit".to_string());
    }
    if prov.origin_node_id.trim().is_empty() {
        prov.origin_node_id = local_node_id.to_string();
    }

    let mut hasher = Blake2s256::new();
    hasher.update(concept.as_bytes());
    hasher.update(prov.sha256.as_bytes());
    for v in &req.verts {
        for c in v {
            hasher.update(c.to_le_bytes());
        }
    }
    hasher.update(&albedo_png);
    let content_hash = hex_encode(&hasher.finalize());

    let asset_id = if req.asset_id.trim().is_empty() {
        format!("{}_{}", sanitize_id(&concept), &content_hash[..10])
    } else {
        sanitize_id(&req.asset_id)
    };
    if !is_safe_id(&asset_id) {
        return Err("invalid asset_id".to_string());
    }

    let asset = StoredMeshAsset {
        asset_id,
        concept,
        caption: req.caption.trim().to_string(),
        aliases: req
            .aliases
            .into_iter()
            .map(|a| normalize_phrase(&a))
            .filter(|a| !a.is_empty())
            .collect(),
        hypernyms: req
            .hypernyms
            .into_iter()
            .map(|h| normalize_phrase(&h))
            .filter(|h| !h.is_empty())
            .collect(),
        verts: req.verts,
        normals: req.normals,
        uvs: req.uvs,
        faces: req.faces,
        albedo_png,
        natural_height_m: req.natural_height_m.clamp(0.02, 80.0),
        provenance: prov,
        content_hash,
    };
    validate_stored_asset(&asset)?;
    Ok(asset)
}

fn validate_stored_asset(asset: &StoredMeshAsset) -> Result<(), String> {
    if !is_safe_id(&asset.asset_id) {
        return Err("unsafe asset_id".to_string());
    }
    if !matches!(asset.provenance.license.as_str(), "CC0-1.0" | "CC-BY-4.0") {
        return Err("only CC0-1.0 and CC-BY-4.0 assets are allowed".to_string());
    }
    if asset.provenance.license == "CC-BY-4.0" && asset.provenance.credit.trim().is_empty() {
        return Err("CC-BY-4.0 asset missing credit".to_string());
    }
    let nv = asset.verts.len();
    if !(4..=MAX_VERTS).contains(&nv)
        || asset.normals.len() != nv
        || asset.uvs.len() != nv
        || !(1..=MAX_FACES).contains(&asset.faces.len())
    {
        return Err("invalid mesh array lengths".to_string());
    }
    if !asset.verts.iter().flatten().all(|v| v.is_finite())
        || !asset.normals.iter().flatten().all(|n| n.is_finite())
        || !asset.uvs.iter().flatten().all(|u| u.is_finite())
    {
        return Err("non-finite vertex/normal/UV coordinate".to_string());
    }
    let limit = nv as u32;
    if asset.faces.iter().flatten().any(|&idx| idx >= limit) {
        return Err("face index out of bounds".to_string());
    }
    if asset.albedo_png.is_empty() || asset.albedo_png.len() > MAX_ALBEDO_BYTES {
        return Err("invalid albedo_png size".to_string());
    }
    Ok(())
}

fn write_manifest_atomic(root: &Path, manifest: &BankManifestFile) -> Result<(), String> {
    let data = serde_json::to_vec_pretty(manifest).map_err(|e| format!("serialize manifest: {e}"))?;
    let tmp = root.join("manifest.json.tmp");
    let dst = root.join("manifest.json");
    fs::write(&tmp, &data).map_err(|e| format!("write manifest tmp: {e}"))?;
    fs::rename(&tmp, &dst).map_err(|e| format!("commit manifest: {e}"))?;
    Ok(())
}

fn rebuild_indices(inner: &mut BankInner) {
    inner.concept_assets.clear();
    inner.phrase_targets.clear();
    inner.hypernym_children.clear();
    // Pass 1: register all canonical concepts first so secondary aliases never clobber a canonical noun!
    for (aid, entry) in &inner.manifest.entries {
        let ckey = normalize_concept_key(&entry.concept);
        inner.concept_assets.entry(ckey.clone()).or_default().push(aid.clone());
        let cphrase = normalize_phrase(&entry.concept.replace('_', " "));
        if !cphrase.is_empty() {
            inner.phrase_targets.insert(cphrase, format!("concept:{ckey}"));
        }
    }
    // Pass 2: register aliases, captions, and hypernym parent -> child links without overwriting Pass 1
    for (aid, entry) in &inner.manifest.entries {
        let ckey = normalize_concept_key(&entry.concept);
        for alias in &entry.aliases {
            let ap = normalize_phrase(alias);
            if !ap.is_empty() {
                inner
                    .phrase_targets
                    .entry(ap)
                    .or_insert_with(|| format!("asset:{aid}"));
            }
        }
        let cap = strip_leading_articles(&normalize_phrase(&entry.caption));
        if !cap.is_empty() && cap.len() <= 64 {
            inner
                .phrase_targets
                .entry(cap)
                .or_insert_with(|| format!("asset:{aid}"));
        }
        for hyper in &entry.hypernyms {
            let hp = normalize_phrase(hyper);
            if !hp.is_empty() {
                let list = inner.hypernym_children.entry(hp).or_default();
                if !list.contains(&ckey) {
                    list.push(ckey.clone());
                }
            }
        }
    }
}

// ── Language Parsing, Grammar & Stemming Helpers ─────────────────────────────

const GRAMMAR_POSES: &[(&str, &str)] = &[
    ("flying", "pose:airborne"),
    ("in the air", "pose:airborne"),
    ("in flight", "pose:airborne"),
    ("airborne", "pose:airborne"),
    ("soaring", "pose:airborne"),
    ("hovering", "pose:airborne"),
    ("gliding", "pose:airborne"),
    ("midair", "pose:airborne"),
    ("floating", "pose:airborne"),
    ("diving", "pose:diving"),
    ("swooping", "pose:diving"),
    ("lying down", "pose:lying"),
    ("lying", "pose:lying"),
    ("on its side", "pose:lying"),
    ("fallen", "pose:lying"),
    ("sleeping", "pose:lying"),
    ("tilted", "pose:tilted"),
    ("leaning", "pose:tilted"),
    ("slanted", "pose:tilted"),
    ("angled", "pose:tilted"),
    ("upside down", "pose:inverted"),
    ("inverted", "pose:inverted"),
    ("flipped", "pose:inverted"),
    ("facing left", "pose:left"),
    ("turned left", "pose:left"),
    ("facing right", "pose:right"),
    ("turned right", "pose:right"),
    ("facing away", "pose:back"),
    ("from behind", "pose:back"),
    ("giant", "scale:2.2"),
    ("huge", "scale:2.0"),
    ("massive", "scale:2.2"),
    ("enormous", "scale:2.4"),
    ("large", "scale:1.45"),
    ("big", "scale:1.4"),
    ("small", "scale:0.65"),
    ("little", "scale:0.65"),
    ("compact", "scale:0.70"),
    ("tiny", "scale:0.38"),
    ("miniature", "scale:0.35"),
    ("mini", "scale:0.42"),
];

const GRAMMAR_MATERIALS: &[(&str, &str)] = &[
    ("red", "color:220,56,62"),
    ("crimson", "color:192,38,52"),
    ("scarlet", "color:228,48,44"),
    ("blue", "color:54,132,236"),
    ("navy", "color:34,62,132"),
    ("cyan", "color:52,198,218"),
    ("teal", "color:42,154,158"),
    ("green", "color:68,176,86"),
    ("emerald", "color:44,168,104"),
    ("olive", "color:118,136,64"),
    ("yellow", "color:246,198,58"),
    ("gold", "color:228,178,52"),
    ("golden", "color:232,182,56"),
    ("orange", "color:238,124,52"),
    ("copper", "color:196,112,72"),
    ("bronze", "color:168,118,66"),
    ("purple", "color:156,86,222"),
    ("violet", "color:142,78,214"),
    ("pink", "color:242,116,168"),
    ("white", "color:238,240,242"),
    ("ivory", "color:242,236,218"),
    ("silver", "color:198,204,212"),
    ("black", "color:44,48,56"),
    ("dark", "color:56,62,72"),
    ("charcoal", "color:62,66,74"),
    ("gray", "color:146,152,162"),
    ("grey", "color:146,152,162"),
    ("metallic", "color:168,176,188"),
    ("steel", "color:158,168,180"),
    ("iron", "color:112,118,126"),
    ("brown", "color:142,92,56"),
    ("wooden", "color:158,106,66"),
    ("wood", "color:158,106,66"),
    ("oak", "color:168,118,72"),
    ("walnut", "color:112,74,48"),
    ("leather", "color:132,82,52"),
    ("tan", "color:204,176,136"),
    ("beige", "color:216,198,168"),
    ("stone", "color:164,162,156"),
    ("marble", "color:226,224,220"),
];

const GRAMMAR_LAYOUTS: &[(&str, &str)] = &[
    ("on top of", "rel:on"),
    ("resting on", "rel:on"),
    ("standing on", "rel:on"),
    ("sitting on", "rel:on"),
    ("perched on", "rel:on"),
    ("atop", "rel:on"),
    ("on", "rel:on"),
    ("flying over", "rel:above"),
    ("floating above", "rel:above"),
    ("hovering over", "rel:above"),
    ("above", "rel:above"),
    ("over", "rel:above"),
    ("next to", "rel:beside"),
    ("beside", "rel:beside"),
    ("alongside", "rel:beside"),
    ("near", "rel:beside"),
    ("underneath", "rel:under"),
    ("beneath", "rel:under"),
    ("below", "rel:under"),
    ("under", "rel:under"),
    ("in front of", "rel:front"),
    ("behind", "rel:behind"),
    ("dressed in", "rel:wearing"),
    ("wearing", "rel:wearing"),
    ("in a", "rel:wearing"),
    ("in an", "rel:wearing"),
    ("holding", "rel:with"),
    ("carrying", "rel:with"),
    ("with a", "rel:with"),
    ("with an", "rel:with"),
    ("and", "rel:beside"),
];

fn split_clauses_with_fabric(
    neuro: &NeuroRuntime,
    prompt: &str,
    hops: usize,
    min_activation: f32,
) -> (Vec<String>, Vec<String>, Vec<String>) {
    let words = tokenize_words(prompt);
    if words.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new());
    }

    // Do not split inside fixed pose idioms like "in the air", "on its side", "upside down"
    let protected_spans = ["in the air", "in flight", "on its side", "upside down", "lying down", "from behind"];
    let mut protected = vec![false; words.len()];
    for idiom in protected_spans {
        let iw: Vec<&str> = idiom.split_whitespace().collect();
        if words.len() >= iw.len() {
            for start in 0..=(words.len() - iw.len()) {
                if words[start..start + iw.len()]
                    .iter()
                    .map(String::as_str)
                    .eq(iw.iter().copied())
                {
                    for k in start..start + iw.len() {
                        protected[k] = true;
                    }
                }
            }
        }
    }

    let mut clauses = Vec::new();
    let mut relations = Vec::new();
    let mut mods = Vec::new();
    let mut cur_start = 0usize;
    let mut i = 0usize;

    while i < words.len() {
        if protected[i] {
            i += 1;
            continue;
        }
        let mut matched_rel: Option<(usize, String)> = None;
        for span_len in (1..=3).rev() {
            if i + span_len >= words.len() || i == cur_start {
                continue;
            }
            if (i..i + span_len).any(|k| protected[k]) {
                continue;
            }
            let cand = words[i..i + span_len].join(" ");
            // Only split on known relation connectors verified via multi_pool / grammar table
            if GRAMMAR_LAYOUTS.iter().any(|&(p, _)| p == cand) {
                if let Some((rel_tok, _)) = query_pool_with_grammar_fallback(
                    neuro,
                    &cand,
                    POOL_LAYOUT,
                    GRAMMAR_LAYOUTS,
                    hops,
                    min_activation,
                ) {
                    matched_rel = Some((span_len, rel_tok));
                    break;
                }
            }
        }
        if let Some((span_len, rel_tok)) = matched_rel {
            let left = words[cur_start..i].join(" ");
            if !left.trim().is_empty() && clauses.len() < 6 {
                clauses.push(left);
                mods.push(rel_tok.clone());
                relations.push(rel_tok);
                cur_start = i + span_len;
                i = cur_start;
                continue;
            }
        }
        i += 1;
    }

    let tail = words[cur_start..].join(" ");
    if !tail.trim().is_empty() {
        clauses.push(tail);
    }
    if clauses.len() <= 1 {
        relations.clear();
    }
    (clauses, relations, mods)
}

fn query_pool_with_grammar_fallback(
    neuro: &NeuroRuntime,
    phrase: &str,
    target_pool: &str,
    table: &[(&str, &str)],
    hops: usize,
    min_activation: f32,
) -> Option<(String, f32)> {
    let norm = normalize_phrase(phrase);
    let exact = table.iter().find(|&&(p, _)| p == norm).map(|&(_, t)| t);
    // Only query multi_pool if phrase is a plausible grammar phrase, keeping latency sub-millisecond
    if exact.is_some() {
        let atoms: Vec<String> = norm.chars().map(char_label).collect();
        let mp = neuro.multi_pool_query_with_confidence(POOL_LANG, &atoms, hops.max(1), min_activation.min(0.02));
        if let Some((decoded, conf)) = mp.get(target_pool) {
            return Some((decoded.clone(), *conf));
        }
        if let Some(tok) = exact {
            return Some((tok.to_string(), 0.75));
        }
    }
    None
}

fn apply_pose_token(res: &mut ClauseResolution, token: &str) {
    if let Some(scale_s) = token.strip_prefix("scale:") {
        if let Ok(mult) = scale_s.parse::<f32>() {
            res.scale_mult *= mult;
            res.modifiers.push(token.to_string());
        }
        return;
    }
    match token {
        "pose:airborne" => {
            res.pose.elevate_ratio = res.pose.elevate_ratio.max(0.75);
            res.pose.pitch_rad = -0.16;
            res.pose.roll_rad = 0.08;
            res.modifiers.push(token.to_string());
        }
        "pose:diving" => {
            res.pose.elevate_ratio = res.pose.elevate_ratio.max(0.70);
            res.pose.pitch_rad = 0.45;
            res.modifiers.push(token.to_string());
        }
        "pose:lying" => {
            res.pose.roll_rad = std::f32::consts::FRAC_PI_2;
            res.modifiers.push(token.to_string());
        }
        "pose:tilted" => {
            res.pose.roll_rad = 0.30;
            res.modifiers.push(token.to_string());
        }
        "pose:inverted" => {
            res.pose.roll_rad = std::f32::consts::PI;
            res.modifiers.push(token.to_string());
        }
        "pose:left" => {
            res.pose.yaw_rad = -std::f32::consts::FRAC_PI_2;
            res.modifiers.push(token.to_string());
        }
        "pose:right" => {
            res.pose.yaw_rad = std::f32::consts::FRAC_PI_2;
            res.modifiers.push(token.to_string());
        }
        "pose:back" => {
            res.pose.yaw_rad = std::f32::consts::PI;
            res.modifiers.push(token.to_string());
        }
        _ => {}
    }
}

fn parse_color_token(token: &str) -> Option<[u8; 3]> {
    let rest = token.strip_prefix("color:")?;
    let mut parts = rest.split(',');
    let r = parts.next()?.parse::<u8>().ok()?;
    let g = parts.next()?.parse::<u8>().ok()?;
    let b = parts.next()?.parse::<u8>().ok()?;
    Some([r, g, b])
}

fn parse_explicit_height_m(clause: &str) -> Option<f32> {
    let tokens: Vec<&str> = clause.split_whitespace().collect();
    for i in 0..tokens.len() {
        let num_str = tokens[i].trim_matches(|c: char| !c.is_ascii_digit() && c != '.' && c != ',');
        if num_str.is_empty() {
            continue;
        }
        if let Ok(val) = num_str.replace(',', ".").parse::<f32>() {
            if let Some(&unit_raw) = tokens.get(i + 1) {
                let u = unit_raw.trim_matches(|c: char| !c.is_ascii_alphabetic()).to_ascii_lowercase();
                let factor = match u.as_str() {
                    "mm" | "millimeter" | "millimeters" => Some(0.001),
                    "cm" | "centimeter" | "centimeters" => Some(0.01),
                    "m" | "meter" | "meters" | "metre" | "metres" => Some(1.0),
                    "ft" | "foot" | "feet" => Some(0.3048),
                    _ => None,
                };
                if let Some(f) = factor {
                    let h = val * f;
                    if (0.02..=80.0).contains(&h) {
                        return Some(h);
                    }
                }
            }
        }
    }
    None
}

fn parse_count_token(word: &str) -> Option<usize> {
    match word {
        "2" | "two" | "pair" => Some(2),
        "3" | "three" => Some(3),
        "4" | "four" => Some(4),
        "5" | "five" => Some(5),
        "6" | "six" => Some(6),
        "7" | "seven" => Some(7),
        "8" | "eight" => Some(8),
        _ => None,
    }
}

fn is_article_or_filler(word: &str) -> bool {
    matches!(
        word,
        "a" | "an" | "the" | "of" | "make" | "generate" | "create" | "build"
            | "model" | "3d" | "mesh" | "object" | "please" | "me" | "show"
            | "standing" | "sitting" | "resting"
    )
}

fn singularize(word: &str) -> String {
    match word {
        "men" => return "man".to_string(),
        "women" => return "woman".to_string(),
        "children" => return "child".to_string(),
        "people" | "persons" => return "person".to_string(),
        "mice" => return "mouse".to_string(),
        "geese" => return "goose".to_string(),
        "teeth" => return "tooth".to_string(),
        "feet" => return "foot".to_string(),
        "wolves" => return "wolf".to_string(),
        "leaves" => return "leaf".to_string(),
        "knives" => return "knife".to_string(),
        "loaves" => return "loaf".to_string(),
        "shelves" => return "shelf".to_string(),
        _ => {}
    }
    if word.len() > 4 && word.ends_with("ies") {
        return format!("{}y", &word[..word.len() - 3]);
    }
    if word.len() > 4 && (word.ends_with("ches") || word.ends_with("shes") || word.ends_with("xes") || word.ends_with("boxes")) {
        return word[..word.len() - 2].to_string();
    }
    if word.len() > 3 && word.ends_with('s') && !word.ends_with("ss") && !word.ends_with("us") {
        return word[..word.len() - 1].to_string();
    }
    word.to_string()
}

fn builtin_lexical_bridge(word: &str) -> Option<&'static [&'static str]> {
    match word {
        "bird" | "avian" | "songbird" | "sparrow" | "robin" | "finch" | "pigeon" | "seagull" | "gull" | "hawk" | "falcon" | "crow" | "raven" => {
            Some(&["bird", "eagle", "seagull", "owl", "duck", "parrot", "dove"])
        }
        "duck" | "mallard" | "waterfowl" | "drake" | "swan" | "goose" => {
            Some(&["duck", "goose", "swan", "bird"])
        }
        "bear" | "grizzly" | "polar bear" | "teddy" => {
            Some(&["bear", "polar_bear", "grizzly_bear", "teddy_bear", "animal"])
        }
        "man" | "woman" | "person" | "human" | "guy" | "lady" | "character" | "pedestrian" => {
            Some(&["man", "person", "woman", "human", "character", "figure"])
        }
        "coat" | "jacket" | "trenchcoat" | "overcoat" | "parka" | "blazer" | "hoodie" => {
            Some(&["coat", "jacket", "outerwear", "shirt", "sweater"])
        }
        "car" | "automobile" | "sedan" | "coupe" | "vehicle" => {
            Some(&["car", "automobile", "toy_car", "sports_car", "truck"])
        }
        "desk" | "workstation" | "table" => Some(&["desk", "table", "workbench"]),
        "chair" | "seat" | "armchair" | "stool" => Some(&["chair", "armchair", "stool", "bench"]),
        "lamp" | "lantern" | "light" => Some(&["lamp", "desk_lamp", "lantern", "chandelier"]),
        "dog" | "puppy" | "hound" | "canine" => Some(&["dog", "wolf", "fox"]),
        "cat" | "kitten" | "feline" => Some(&["cat", "tiger", "lion"]),
        "tree" | "pine" | "pine tree" | "oak" | "oak tree" | "palm" | "palm tree" | "fir" | "spruce" => {
            Some(&["tree", "pine_tree", "christmas_tree", "palm_tree", "oak_tree", "plant"])
        }
        _ => None,
    }
}

fn asset_matches_query(asset: &StoredMeshAsset, norm_query: &str) -> bool {
    let q_words: Vec<&str> = norm_query.split_whitespace().collect();
    let concept_spaced = normalize_phrase(&asset.concept.replace('_', " "));
    if concept_spaced == norm_query || asset.aliases.iter().any(|a| normalize_phrase(a) == norm_query) {
        return true;
    }
    let mut bag: HashSet<String> = concept_spaced.split_whitespace().map(singularize).collect();
    for a in &asset.aliases {
        for w in normalize_phrase(a).split_whitespace() {
            bag.insert(singularize(w));
        }
    }
    for h in &asset.hypernyms {
        for w in normalize_phrase(h).split_whitespace() {
            bag.insert(singularize(w));
        }
    }
    // Require the head noun (last word of query span) to match concept/alias/hypernym
    if let Some(&head) = q_words.last() {
        return bag.contains(&singularize(head));
    }
    false
}

pub fn normalize_phrase(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_space = true;
    for ch in text.chars() {
        let lower = ch.to_lowercase().next().unwrap_or(ch);
        if lower.is_alphanumeric() {
            out.push(lower);
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    out.trim().to_string()
}

pub fn normalize_concept_key(text: &str) -> String {
    normalize_phrase(text).replace(' ', "_")
}

fn strip_leading_articles(phrase: &str) -> String {
    let mut words = phrase.split_whitespace().peekable();
    while let Some(&w) = words.peek() {
        if matches!(w, "a" | "an" | "the") {
            words.next();
        } else {
            break;
        }
    }
    words.collect::<Vec<_>>().join(" ")
}

fn tokenize_words(text: &str) -> Vec<String> {
    normalize_phrase(text)
        .split_whitespace()
        .map(String::from)
        .collect()
}

fn sanitize_id(raw: &str) -> String {
    let mut s = String::with_capacity(raw.len().min(72));
    for ch in raw.chars() {
        let c = ch.to_ascii_lowercase();
        if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
            s.push(c);
        } else if !s.ends_with('_') {
            s.push('_');
        }
        if s.len() >= 72 {
            break;
        }
    }
    let trimmed = s.trim_matches('_').to_string();
    if trimmed.is_empty() {
        "mesh_asset".to_string()
    } else {
        trimmed
    }
}

fn is_safe_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 80
        && id
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-')
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use w1z4rdv1510n::neuro::NeuroRuntimeConfig;
    use w1z4rdv1510n::schema::{EnvironmentSnapshot, Timestamp};

    fn test_neuro() -> NeuroRuntime {
        NeuroRuntime::new(
            &EnvironmentSnapshot {
                timestamp: Timestamp { unix: 0 },
                bounds: HashMap::new(),
                symbols: Vec::new(),
                metadata: HashMap::new(),
                stack_history: Vec::new(),
            },
            NeuroRuntimeConfig::default(),
        )
    }

    fn tiny_png(rgb: [u8; 3]) -> String {
        let img = DynamicImage::ImageRgb8(RgbImage::from_pixel(16, 16, Rgb(rgb)));
        B64.encode(encode_png(&img).unwrap())
    }

    fn sample_tetra_item(concept: &str, caption: &str, rgb: [u8; 3], height: f32) -> MeshIngestItemReq {
        MeshIngestItemReq {
            asset_id: String::new(),
            concept: concept.to_string(),
            caption: caption.to_string(),
            aliases: vec![caption.to_string()],
            hypernyms: vec!["animal".to_string()],
            verts: vec![
                [-0.4, 0.0, -0.3],
                [0.4, 0.0, -0.3],
                [0.0, 0.0, 0.45],
                [0.0, 0.65, 0.0],
            ],
            normals: vec![
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            uvs: vec![[0.1, 0.1], [0.9, 0.1], [0.5, 0.9], [0.5, 0.5]],
            faces: vec![[0, 1, 2], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
            albedo_b64: tiny_png(rgb),
            natural_height_m: height,
            provenance: MeshProvenance {
                source_url: "https://example.org/bird.glb".to_string(),
                license: "CC-BY-4.0".to_string(),
                license_url: "https://creativecommons.org/licenses/by/4.0/".to_string(),
                credit: "Test Creator".to_string(),
                sha256: "0123456789abcdef".to_string(),
                origin_node_id: "node-a".to_string(),
                trained_at_unix: 1700000000,
            },
            passes: 12,
            lr: 0.45,
        }
    }

    #[test]
    fn ingest_synthesize_flight_and_delta_sync() {
        let dir_a = tempfile::tempdir().unwrap();
        let dir_b = tempfile::tempdir().unwrap();
        let neuro_a = test_neuro();
        let neuro_b = test_neuro();
        let bank_a = MeshBank::open(dir_a.path());
        let bank_b = MeshBank::open(dir_b.path());

        let mut tree = sample_tetra_item("tree", "green pine tree", [60, 150, 70], 2.5);
        tree.hypernyms = vec!["plant".to_string()];
        let bird = sample_tetra_item("bird", "eagle bird with wings", [180, 140, 90], 0.4);

        bank_a
            .ingest_batch(
                &neuro_a,
                "node-a",
                MeshIngestBatchReq {
                    items: vec![bird, tree],
                    bootstrap_grammar: true,
                },
            )
            .unwrap();

        // Synthesize airborne bird
        let pkg = bank_a
            .synthesize_prompt(&neuro_a, "node-a", "a golden bird flying in the air", 2, 0.05)
            .unwrap()
            .unwrap();
        assert!(pkg.grounding.grounded);
        assert_eq!(pkg.grounding.matched_concepts[0].concept, "bird");
        assert!(pkg.grounding.modifiers_applied.iter().any(|m| m == "pose:airborne"));
        // Airborne bird minimum Y should be elevated > 0.15m above ground!
        let min_y = pkg.verts.iter().map(|v| v[1]).fold(f32::INFINITY, f32::min);
        assert!(min_y > 0.15, "expected airborne elevation, got min_y={min_y}");
        assert!(pkg.obj.contains("usemtl W1z4rD_Albedo"));
        assert!(!pkg.albedo_b64.is_empty());
        assert!(!pkg.uv_layout_b64.is_empty());

        // Delta export from A -> apply to B (P2P sync)
        let delta = bank_a
            .export_delta(
                &neuro_a,
                "node-a",
                &MeshDeltaExportReq {
                    known_hashes: bank_b.known_hashes(),
                    limit: 32,
                    include_multi_pool: true,
                },
            )
            .unwrap();
        assert_eq!(delta.assets.len(), 2);
        bank_b.apply_delta(&neuro_b, delta).unwrap();

        // Node B now synthesizes a multi-object composed scene with peer provenance!
        let scene = bank_b
            .synthesize_prompt(&neuro_b, "node-b", "a red bird flying over a tree", 2, 0.05)
            .unwrap()
            .unwrap();
        assert!(scene.grounding.grounded);
        assert_eq!(scene.grounding.matched_concepts.len(), 2);
        assert_eq!(scene.grounding.peer_contributions, vec!["node-a".to_string()]);
        assert_eq!(scene.credits.len(), 2);
    }
}
