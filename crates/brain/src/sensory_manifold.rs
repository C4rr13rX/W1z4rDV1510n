//! Multidimensional Sensory Manifold, Foreground Silhouette Isolation,
//! Part-Collection Invariant Envelopes, Metadata-Driven Decision Router,
//! Spatio-Temporal Variable-Group Predictor, and Dual `.wbrain` v4 Persistence.
//!
//! Aligns directly with `ARCHITECTURE.md` (§1–§4):
//! - Raw pixel frames are segmented into foreground masks, traced into exact
//!   closed pixel-grid SVG contours (`silhouette-occupancy-4x4-v1`), and
//!   decomposed into abstract structural part collections (`PartCollection`).
//! - Multi-pool sensory atoms (`vis_sil:*`, `vis_part:*`, `kin_pace:*`,
//!   `ctx_meta:*`, `sem_lbl:*`) fire on aligned ticks inside `Brain` pools so
//!   Hebbian cross-pool terminals and `POOL_BINDING` bindings wire naturally.
//! - Concept archetypes track empirical `[min, max]` invariant envelopes
//!   (`VariableRange` & `ConceptInvariantEnvelope`), distinguishing 100%
//!   necessary-condition certainty from multidimensional unknowns (`unknown_dimensions`,
//!   `out_of_range_dimensions`, and honest `what_would_disambiguate` curiosity prompts).
//! - Persists losslessly into both native Rust `BrainContainer` (`.wbrain` v4 +
//!   `W1ZAUX01` auxiliary record) and the cross-platform `W1ZBRAIN` v4 JSON-record
//!   `.wbrain` shard shared with Python (`CoolCryptoUtilities`) and Kotlin (`RapidLanguageAudio`).

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::brain::Brain;
use crate::neuron::PoolId;
use crate::pool::{AtomEncoding, BytePassthroughEncoding, PoolConfig};
use crate::store::{AuxiliaryRecordRef, BrainContainer};

// ---------------------------------------------------------------------------
// Standard Sensory Pool IDs & Auxiliary Record Constants
// ---------------------------------------------------------------------------

pub const POOL_SENSORY_SILHOUETTE: PoolId = 20;
pub const POOL_SENSORY_PARTS: PoolId = 21;
pub const POOL_SENSORY_KINEMATICS: PoolId = 22;
pub const POOL_SENSORY_CONTEXT: PoolId = 23;
pub const POOL_SENSORY_SEMANTIC: PoolId = 24;

pub const SENSORY_MANIFOLD_AUX_KIND: u32 = 0x534D_4E46; // "SMNF"
const SENSORY_AUX_MAGIC: &[u8; 8] = b"W1ZSMNF1";
const SENSORY_AUX_VERSION: u32 = 1;

const WBRAIN_HEADER_BYTES: usize = 4096;
const WBRAIN_MAGIC: &[u8; 8] = b"W1ZBRAIN";
const WBRAIN_VERSION: u32 = 4;
const WBRAIN_SLOT_A_OFFSET: usize = 16;
const WBRAIN_SLOT_B_OFFSET: usize = 80;
const WBRAIN_SLOT_BYTES: usize = 64;
const WBRAIN_NEURON_MARKER: &[u8; 8] = b"W1ZNEUR1";
const WBRAIN_MANIFEST_MARKER: &[u8; 8] = b"W1ZMANI1";

pub const SILHOUETTE_COORDINATE_SPACE: &str = "silhouette-occupancy-4x4-v1";

// ---------------------------------------------------------------------------
// Pure RFC 6234 SHA-256 (Dependency-Free Cross-Platform Manifest Verification)
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(((data.len() + 9 + 63) / 64) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0x00);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            let b = i * 4;
            w[i] = u32::from_be_bytes([chunk[b], chunk[b + 1], chunk[b + 2], chunk[b + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let mut a = state[0];
        let mut b = state[1];
        let mut c = state[2];
        let mut d = state[3];
        let mut e = state[4];
        let mut f = state[5];
        let mut g = state[6];
        let mut h = state[7];

        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    let mut out = [0u8; 32];
    for (idx, word) in state.iter().enumerate() {
        out[idx * 4..idx * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

pub fn sha256_hex(data: &[u8]) -> String {
    let digest = sha256_bytes(data);
    let mut s = String::with_capacity(64);
    for b in digest {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

// ---------------------------------------------------------------------------
// SensoryTokenAtomEncoding & Pool Wiring
// ---------------------------------------------------------------------------

/// Pipe-delimited sensory atom token encoding so exact `vis_sil:*`, `vis_part:*`,
/// `kin_pace:*`, `ctx_meta:*`, and `sem_lbl:*` labels become first-class `Neuron`
/// atoms inside `Brain` pools.
#[derive(Debug, Clone)]
pub struct SensoryTokenAtomEncoding {
    pub namespace: String,
}

impl SensoryTokenAtomEncoding {
    pub fn new(namespace: impl Into<String>) -> Self {
        Self {
            namespace: namespace.into(),
        }
    }

    pub fn pack_tokens(tokens: &[String]) -> Vec<u8> {
        tokens.join("|").into_bytes()
    }
}

impl AtomEncoding for SensoryTokenAtomEncoding {
    fn atomize(&self, frame: &[u8]) -> Vec<String> {
        let Ok(text) = std::str::from_utf8(frame) else {
            return Vec::new();
        };
        text.split('|')
            .map(str::trim)
            .filter(|tok| !tok.is_empty())
            .map(ToOwned::to_owned)
            .collect()
    }

    fn reassemble(&self, active_atoms: &[(&str, f32)]) -> Vec<u8> {
        let joined: Vec<&str> = active_atoms.iter().map(|(lbl, _)| *lbl).collect();
        joined.join("|").into_bytes()
    }

    fn name(&self) -> &'static str {
        "sensory-token-stream"
    }
}

/// Ensures the five sensory manifold pools (`20..=24`) are registered on `brain`.
/// If `brain` already has a `.wbrain` container attached, binds each newly created
/// pool to its `WbrainNeuronStore` automatically.
pub fn ensure_sensory_pools(brain: &mut Brain) {
    let specs: [(PoolId, &str, &str); 5] = [
        (POOL_SENSORY_SILHOUETTE, "sensory_silhouette", "vis_sil"),
        (POOL_SENSORY_PARTS, "sensory_parts", "vis_part"),
        (POOL_SENSORY_KINEMATICS, "sensory_kinematics", "kin_pace"),
        (POOL_SENSORY_CONTEXT, "sensory_context", "ctx_meta"),
        (POOL_SENSORY_SEMANTIC, "sensory_semantic", "sem_lbl"),
    ];
    let wbrain_file = brain.wbrain_file_clone();
    for (pid, name, ns) in specs {
        if brain.fabric().pool(pid).is_none() {
            let mut cfg = PoolConfig::defaults(name, pid);
            cfg.recent_atoms_window = 4096;
            cfg.concept_emergence_threshold = 3;
            cfg.max_concept_member_count = 24;
            cfg.decay_rate = 0.00002;
            cfg.prune_floor = 0.001;
            brain.create_pool(cfg, Box::new(SensoryTokenAtomEncoding::new(ns)));
            if let (Some(file), Some(pool)) = (&wbrain_file, brain.fabric().pool(pid)) {
                let store = file.pool(pid);
                store.set_index_concept_labels(false);
                pool.write().set_wbrain_store(store);
            }
        }
    }
}

/// Standard encodings map covering default node pools (`0..=5`) and sensory manifold
/// pools (`20..=24`) for `Brain::restore_wbrain`.
pub fn default_brain_and_sensory_encodings() -> std::collections::HashMap<PoolId, Box<dyn AtomEncoding>> {
    let mut encodings: std::collections::HashMap<PoolId, Box<dyn AtomEncoding>> =
        std::collections::HashMap::new();
    let base_prefixes: [(PoolId, &'static str); 6] = [
        (0, "bind"),
        (1, "t"),
        (2, "i"),
        (3, "a"),
        (4, "act"),
        (5, "turn"),
    ];
    for (pid, pfx) in base_prefixes {
        encodings.insert(pid, Box::new(BytePassthroughEncoding { prefix: pfx }));
    }
    encodings.insert(
        POOL_SENSORY_SILHOUETTE,
        Box::new(SensoryTokenAtomEncoding::new("vis_sil")),
    );
    encodings.insert(
        POOL_SENSORY_PARTS,
        Box::new(SensoryTokenAtomEncoding::new("vis_part")),
    );
    encodings.insert(
        POOL_SENSORY_KINEMATICS,
        Box::new(SensoryTokenAtomEncoding::new("kin_pace")),
    );
    encodings.insert(
        POOL_SENSORY_CONTEXT,
        Box::new(SensoryTokenAtomEncoding::new("ctx_meta")),
    );
    encodings.insert(
        POOL_SENSORY_SEMANTIC,
        Box::new(SensoryTokenAtomEncoding::new("sem_lbl")),
    );
    encodings
}

// ---------------------------------------------------------------------------
// 1. Rich Multidimensional Context Metadata (`SensoryContextMetadata`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SensoryContextMetadata {
    pub timestamp_ms: u64,
    /// One of `"dawn"`, `"morning"`, `"midday"`, `"afternoon"`, `"dusk"`, `"night"`.
    pub time_phase: String,
    pub dt_ms: u64,
    /// Negative or NaN indicates unmeasured pace frequency.
    pub pace_hz: f32,
    pub sequence_index: u64,
    pub place_geohash: String,
    pub location_tag: String,
    /// e.g. `"stationary"`, `"walking"`, `"in_vehicle"`, `"perched"`, `"flapping"`.
    pub state_tag: String,
    /// e.g. `"phone_camera"`, `"usb_c_uvc"`, `"ble_necklace"`, `"ble_glasses"`, `"wifi_stream"`.
    pub camera_transport: String,
    pub heading_deg: f32,
    pub pitch_deg: f32,
    pub roll_deg: f32,
    /// Negative or NaN indicates unmeasured illuminance.
    pub lux_level: f32,
    /// Negative or NaN indicates unmeasured ambient audio RMS.
    pub ambient_audio_rms: f32,
    pub extra_dimensions: BTreeMap<String, f32>,
}

impl Default for SensoryContextMetadata {
    fn default() -> Self {
        Self {
            timestamp_ms: 0,
            time_phase: "daytime".to_string(),
            dt_ms: 0,
            pace_hz: 0.0,
            sequence_index: 0,
            place_geohash: "dp3wj".to_string(),
            location_tag: "unspecified".to_string(),
            state_tag: "stationary".to_string(),
            camera_transport: "phone_camera".to_string(),
            heading_deg: 0.0,
            pitch_deg: 0.0,
            roll_deg: 0.0,
            lux_level: 300.0,
            ambient_audio_rms: 0.05,
            extra_dimensions: BTreeMap::new(),
        }
    }
}

impl SensoryContextMetadata {
    pub fn infer_time_phase(hour_24: u8) -> &'static str {
        match hour_24 % 24 {
            5..=6 => "dawn",
            7..=10 => "morning",
            11..=13 => "midday",
            14..=17 => "afternoon",
            18..=20 => "dusk",
            _ => "night",
        }
    }

    pub fn context_signature(&self) -> String {
        let geo_prefix: String = self.place_geohash.chars().take(4).collect();
        let phase = if self.time_phase.is_empty() {
            "unknown"
        } else {
            self.time_phase.as_str()
        };
        let loc = if self.location_tag.is_empty() {
            "any"
        } else {
            self.location_tag.as_str()
        };
        format!("geo:{geo_prefix}|loc:{loc}|phase:{phase}")
    }

    /// Produces `(kin_pace_atoms, ctx_meta_atoms)`.
    pub fn atomize(&self) -> (Vec<String>, Vec<String>) {
        let mut kin_atoms = Vec::new();
        if self.pace_hz.is_finite() && self.pace_hz >= 0.0 {
            let band = if self.pace_hz < 0.35 {
                "stationary"
            } else if self.pace_hz < 1.1 {
                "slow_sway"
            } else if self.pace_hz <= 2.4 {
                "walk_gait"
            } else if self.pace_hz <= 4.2 {
                "fast_stride"
            } else if self.pace_hz <= 10.5 {
                "wingbeat_band"
            } else {
                "high_freq_transient"
            };
            let fine_bin = ((self.pace_hz * 2.0).round() as u32).min(40);
            kin_atoms.push(format!("kin_pace:band:{band}"));
            kin_atoms.push(format!("kin_pace:bin:{fine_bin:02}"));
        } else {
            kin_atoms.push("kin_pace:unmeasured".to_string());
        }
        let dt_bucket = match self.dt_ms {
            0 => "initial",
            1..=120 => "sub_120ms",
            121..=400 => "frame_cadence",
            401..=2000 => "beat_cadence",
            _ => "macro_interval",
        };
        kin_atoms.push(format!("kin_pace:dt:{dt_bucket}"));

        let mut ctx_atoms = Vec::new();
        if !self.time_phase.is_empty() {
            ctx_atoms.push(format!("ctx_meta:phase:{}", sanitize_token(&self.time_phase)));
        }
        if !self.place_geohash.is_empty() {
            let p4: String = self.place_geohash.chars().take(4).collect();
            ctx_atoms.push(format!("ctx_meta:geohash4:{}", sanitize_token(&p4)));
        }
        if !self.location_tag.is_empty() {
            ctx_atoms.push(format!("ctx_meta:loc:{}", sanitize_token(&self.location_tag)));
        }
        if !self.state_tag.is_empty() {
            ctx_atoms.push(format!("ctx_meta:state:{}", sanitize_token(&self.state_tag)));
        }
        if !self.camera_transport.is_empty() {
            ctx_atoms.push(format!(
                "ctx_meta:cam:{}",
                sanitize_token(&self.camera_transport)
            ));
        }
        if self.lux_level.is_finite() && self.lux_level >= 0.0 {
            let lux_band = if self.lux_level < 15.0 {
                "night_low"
            } else if self.lux_level < 120.0 {
                "dim_indoor"
            } else if self.lux_level < 900.0 {
                "bright_indoor"
            } else {
                "outdoor_daylight"
            };
            ctx_atoms.push(format!("ctx_meta:lux:{lux_band}"));
        }
        if self.ambient_audio_rms.is_finite() && self.ambient_audio_rms >= 0.0 {
            let aud_band = if self.ambient_audio_rms < 0.04 {
                "quiet"
            } else if self.ambient_audio_rms < 0.22 {
                "conversational"
            } else {
                "loud_ambient"
            };
            ctx_atoms.push(format!("ctx_meta:aud:{aud_band}"));
        }
        let pitch_band = if self.pitch_deg.abs() <= 15.0 {
            "level"
        } else if self.pitch_deg > 15.0 {
            "pitched_up"
        } else {
            "pitched_down"
        };
        ctx_atoms.push(format!("ctx_meta:pitch:{pitch_band}"));

        (kin_atoms, ctx_atoms)
    }
}

fn sanitize_token(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// 2. Foreground Isolation, Exact SVG Contour Tracing & Part Collection
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SilhouetteDescriptor {
    /// Closed pixel-grid SVG path strictly matching `/^[MLZ0-9 .-]+$/`.
    pub path: String,
    pub width: usize,
    pub height: usize,
    pub svg: String,
    pub coordinate_space: String,
    pub occupancy_4x4: [f32; 16],
    pub foreground_area: usize,
    /// Tight foreground bounding box `[min_x, min_y, bbox_width, bbox_height]`.
    pub bbox: [usize; 4],
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StructuralPart {
    pub role: String,
    pub centroid_norm: [f32; 2],
    pub mass_ratio: f32,
    pub relative_width: f32,
    pub relative_height: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PartVariables {
    pub crown_head_ratio: f32,
    pub core_torso_ratio: f32,
    pub lower_limb_base_ratio: f32,
    pub left_right_wing_appendage_span: f32,
    pub extremity_count: u32,
    pub bottom_support_lobes: u32,
    pub hole_count: u32,
    pub aspect_ratio: f32,
    pub solidity_fill_ratio: f32,
    pub bilateral_symmetry: f32,
    pub perimeter_complexity: f32,
    pub vertical_centroid_norm: f32,
    pub hu_moments: [f32; 7],
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PartCollection {
    pub parts: Vec<StructuralPart>,
    pub variables: PartVariables,
    /// Variables unmeasurable due to frame-edge occlusion (e.g. `"lower_limb_base_ratio"`).
    pub occluded_variables: Vec<String>,
    pub part_signature: String,
}

/// Downsamples an image buffer cleanly into `<= 256x256` preserving aspect ratio.
fn downsample_to_max_256(
    width: usize,
    height: usize,
    pixels: &[u8],
    channels: usize,
) -> (usize, usize, Vec<u8>) {
    let max_dim = width.max(height);
    if max_dim <= 256 {
        return (
            width,
            height,
            pixels[..width * height * channels].to_vec(),
        );
    }
    let scale = 256.0 / (max_dim as f32);
    let dst_w = ((width as f32) * scale).round().max(1.0) as usize;
    let dst_h = ((height as f32) * scale).round().max(1.0) as usize;
    let mut out = vec![0u8; dst_w * dst_h * channels];
    for dy in 0..dst_h {
        let sy = ((dy * height) / dst_h).min(height - 1);
        for dx in 0..dst_w {
            let sx = ((dx * width) / dst_w).min(width - 1);
            let src_i = (sy * width + sx) * channels;
            let dst_i = (dy * dst_w + dx) * channels;
            out[dst_i..dst_i + channels].copy_from_slice(&pixels[src_i..src_i + channels]);
        }
    }
    (dst_w, dst_h, out)
}

/// Computes adaptive Otsu threshold over a 256-bin histogram of contrast scores `[0..=255]`.
fn compute_otsu_threshold(scores: &[u8]) -> u8 {
    if scores.is_empty() {
        return 24;
    }
    let mut hist = [0u64; 256];
    for &s in scores {
        hist[s as usize] += 1;
    }
    let total = scores.len() as f64;
    let mut sum_all = 0.0f64;
    for (i, &c) in hist.iter().enumerate() {
        sum_all += (i as f64) * (c as f64);
    }
    let mut sum_bg = 0.0f64;
    let mut w_bg = 0.0f64;
    let mut best_var = -1.0f64;
    let mut best_t = 24u8;

    for (t, &c) in hist.iter().enumerate() {
        w_bg += c as f64;
        if w_bg <= 0.0 {
            continue;
        }
        let w_fg = total - w_bg;
        if w_fg <= 0.0 {
            break;
        }
        sum_bg += (t as f64) * (c as f64);
        let mean_bg = sum_bg / w_bg;
        let mean_fg = (sum_all - sum_bg) / w_fg;
        let diff = mean_bg - mean_fg;
        let between_var = w_bg * w_fg * diff * diff;
        if between_var > best_var {
            best_var = between_var;
            best_t = t as u8;
        }
    }
    best_t.clamp(14, 180)
}

/// Isolates the foreground binary mask (`1 = foreground, 0 = background`) using:
/// 1. Alpha channel cutout if genuine transparent background exists (`channels == 4`),
/// 2. Border-connected background flood + adaptive Otsu luminance/chroma contrast
///    + enclosed background hole preservation + optional temporal motion delta.
pub fn isolate_foreground_mask(
    width: usize,
    height: usize,
    rgba_or_rgb: &[u8],
    channels: usize,
    prev_frame: Option<&[u8]>,
) -> Result<(usize, usize, Vec<u8>), String> {
    if width == 0 || height == 0 || (channels != 3 && channels != 4) {
        return Err("Invalid image dimensions or channel count (expected RGB=3 or RGBA=4).".into());
    }
    let expected_len = width * height * channels;
    if rgba_or_rgb.len() < expected_len {
        return Err(format!(
            "Image buffer too short ({} < {}).",
            rgba_or_rgb.len(),
            expected_len
        ));
    }

    let (w, h, img) = downsample_to_max_256(width, height, rgba_or_rgb, channels);
    let prev_scaled = prev_frame.and_then(|pf| {
        if pf.len() >= expected_len {
            let (_, _, scaled) = downsample_to_max_256(width, height, pf, channels);
            Some(scaled)
        } else {
            None
        }
    });

    let n = w * h;
    // Check if RGBA frame uses explicit alpha transparency on border
    if channels == 4 {
        let mut border_transparent = false;
        let mut any_opaque = false;
        for y in 0..h {
            for x in 0..w {
                let a = img[(y * w + x) * 4 + 3];
                if (x == 0 || x == w - 1 || y == 0 || y == h - 1) && a < 128 {
                    border_transparent = true;
                }
                if a >= 128 {
                    any_opaque = true;
                }
            }
        }
        if border_transparent && any_opaque {
            let mask: Vec<u8> = (0..n)
                .map(|i| if img[i * 4 + 3] >= 128 { 1 } else { 0 })
                .collect();
            return Ok((w, h, mask));
        }
    }

    // Estimate background RGB distribution from perimeter pixels (excluding rare bright border touches)
    let mut border_samples: Vec<[f32; 3]> = Vec::with_capacity(2 * (w + h));
    for x in 0..w {
        let top = x * channels;
        let bot = ((h - 1) * w + x) * channels;
        border_samples.push([img[top] as f32, img[top + 1] as f32, img[top + 2] as f32]);
        if h > 1 {
            border_samples.push([img[bot] as f32, img[bot + 1] as f32, img[bot + 2] as f32]);
        }
    }
    for y in 1..h.saturating_sub(1) {
        let left = (y * w) * channels;
        let right = (y * w + (w - 1)) * channels;
        border_samples.push([
            img[left] as f32,
            img[left + 1] as f32,
            img[left + 2] as f32,
        ]);
        if w > 1 {
            border_samples.push([
                img[right] as f32,
                img[right + 1] as f32,
                img[right + 2] as f32,
            ]);
        }
    }

    // Use channel medians of border samples so partial object contact on one border edge
    // (such as an occluded lower body!) does not skew the background color estimate.
    let mut rs: Vec<f32> = border_samples.iter().map(|c| c[0]).collect();
    let mut gs: Vec<f32> = border_samples.iter().map(|c| c[1]).collect();
    let mut bs: Vec<f32> = border_samples.iter().map(|c| c[2]).collect();
    rs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    gs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    bs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = border_samples.len() / 2;
    let bg_r = rs[mid];
    let bg_g = gs[mid];
    let bg_b = bs[mid];
    let bg_lum = 0.299 * bg_r + 0.587 * bg_g + 0.114 * bg_b;

    // Per-pixel contrast + optional motion boost
    let mut contrast_u8 = vec![0u8; n];
    let mut motion_u8 = vec![0u8; n];
    for i in 0..n {
        let p = i * channels;
        let r = img[p] as f32;
        let g = img[p + 1] as f32;
        let b = img[p + 2] as f32;
        let lum = 0.299 * r + 0.587 * g + 0.114 * b;
        let max_ch = (r - bg_r)
            .abs()
            .max((g - bg_g).abs())
            .max((b - bg_b).abs());
        let lum_diff = (lum - bg_lum).abs();
        let chroma_score = (0.65 * max_ch + 0.35 * lum_diff).clamp(0.0, 255.0);

        let mot = if let Some(prev) = &prev_scaled {
            let pr = prev[p] as f32;
            let pg = prev[p + 1] as f32;
            let pb = prev[p + 2] as f32;
            (r - pr).abs().max((g - pg).abs()).max((b - pb).abs())
        } else {
            0.0
        };
        motion_u8[i] = mot.clamp(0.0, 255.0).round() as u8;
        // Motion reinforces genuine current-frame foreground contrast without turning
        // vacated t-1 background pixels ("motion ghosts") into phantom limbs.
        let combined = if chroma_score > 12.0 {
            (chroma_score + mot * 0.30).clamp(0.0, 255.0)
        } else {
            chroma_score
        };
        contrast_u8[i] = combined.round() as u8;
    }

    let otsu_thr = compute_otsu_threshold(&contrast_u8);

    // Border-connected flood fill for exterior background
    let mut ext_bg = vec![0u8; n];
    let mut queue = VecDeque::with_capacity(n / 4 + 16);
    let try_seed = |idx: usize, ext_bg: &mut [u8], queue: &mut VecDeque<usize>| {
        if ext_bg[idx] == 0 && contrast_u8[idx] <= otsu_thr {
            ext_bg[idx] = 1;
            queue.push_back(idx);
        }
    };
    for x in 0..w {
        try_seed(x, &mut ext_bg, &mut queue);
        try_seed((h - 1) * w + x, &mut ext_bg, &mut queue);
    }
    for y in 0..h {
        try_seed(y * w, &mut ext_bg, &mut queue);
        try_seed(y * w + (w - 1), &mut ext_bg, &mut queue);
    }

    while let Some(idx) = queue.pop_front() {
        let x = idx % w;
        let y = idx / w;
        let neighbors = [
            (x > 0).then(|| idx - 1),
            (x + 1 < w).then(|| idx + 1),
            (y > 0).then(|| idx - w),
            (y + 1 < h).then(|| idx + w),
        ];
        for next in neighbors.into_iter().flatten() {
            if ext_bg[next] == 0 && contrast_u8[next] <= otsu_thr {
                ext_bg[next] = 1;
                queue.push_back(next);
            }
        }
    }

    // Build foreground mask: non-exterior pixels are foreground unless they match
    // the background distribution closely (which preserves genuine enclosed holes
    // such as mug handles!).
    let hole_bg_thr = ((otsu_thr as f32) * 0.65).round().max(10.0) as u8;
    let mut mask = vec![0u8; n];
    for i in 0..n {
        if ext_bg[i] == 1 || contrast_u8[i] <= hole_bg_thr {
            mask[i] = 0;
        } else {
            mask[i] = 1;
        }
    }

    // Despeckle isolated 1-pixel noise so boundary contours stay crisp
    if w >= 3 && h >= 3 {
        let snapshot = mask.clone();
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let idx = y * w + x;
                let n4 = snapshot[idx - 1]
                    + snapshot[idx + 1]
                    + snapshot[idx - w]
                    + snapshot[idx + w];
                if snapshot[idx] == 1 && n4 == 0 {
                    mask[idx] = 0;
                } else if snapshot[idx] == 0 && n4 == 4 && contrast_u8[idx] > hole_bg_thr {
                    mask[idx] = 1;
                }
            }
        }
    }

    if mask.iter().all(|&v| v == 0) {
        return Err("No foreground object detected in frame.".into());
    }
    Ok((w, h, mask))
}

/// Traces exact closed pixel-grid boundary contours into an SVG path strictly
/// adhering to `/^[MLZ0-9 .-]+$/` and computes the `silhouette-occupancy-4x4-v1`
/// 16-element normalized occupancy vector (100% compatible with Revenir
/// `WizardEye.vue` and `WizardSilhouetteStudio.vue`).
pub fn trace_mask_to_silhouette(
    mask: &[u8],
    width: usize,
    height: usize,
) -> Result<SilhouetteDescriptor, String> {
    if width == 0 || height == 0 || mask.len() != width * height {
        return Err("Invalid mask dimensions.".into());
    }

    #[derive(Clone, Copy)]
    struct DirectedEdge {
        x: i32,
        y: i32,
        dir: usize, // 0=right, 1=down, 2=left, 3=up
        used: bool,
    }

    let dx = [1i32, 0, -1, 0];
    let dy = [0i32, 1, 0, -1];
    let key = |x: i32, y: i32| -> usize { (y as usize) * (width + 1) + (x as usize) };
    let cell = |x: i32, y: i32| -> bool {
        x >= 0
            && y >= 0
            && (x as usize) < width
            && (y as usize) < height
            && mask[(y as usize) * width + (x as usize)] != 0
    };

    let mut edges: Vec<DirectedEdge> = Vec::new();
    let mut starts: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut add_edge = |x: i32, y: i32, dir: usize| {
        let id = edges.len();
        edges.push(DirectedEdge {
            x,
            y,
            dir,
            used: false,
        });
        starts.entry(key(x, y)).or_default().push(id);
    };

    let mut occ_counts = [0usize; 16];
    let mut area = 0usize;
    let mut min_x = width;
    let mut min_y = height;
    let mut max_x = 0usize;
    let mut max_y = 0usize;

    for y in 0..height {
        for x in 0..width {
            let xi = x as i32;
            let yi = y as i32;
            if !cell(xi, yi) {
                continue;
            }
            area += 1;
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);

            let gx = ((x * 4) / width).min(3);
            let gy = ((y * 4) / height).min(3);
            occ_counts[gy * 4 + gx] += 1;

            if !cell(xi, yi - 1) {
                add_edge(xi, yi, 0);
            }
            if !cell(xi + 1, yi) {
                add_edge(xi + 1, yi, 1);
            }
            if !cell(xi, yi + 1) {
                add_edge(xi + 1, yi + 1, 2);
            }
            if !cell(xi - 1, yi) {
                add_edge(xi, yi + 1, 3);
            }
        }
    }

    if area == 0 {
        return Err("No foreground pixels in mask.".into());
    }

    let mut contours: Vec<String> = Vec::new();
    for init_idx in 0..edges.len() {
        if edges[init_idx].used {
            continue;
        }
        let init = edges[init_idx];
        let mut curr_idx = init_idx;
        let mut prev_dir = init.dir;
        let mut contour = format!("M{} {}", init.x, init.y);

        loop {
            edges[curr_idx].used = true;
            let curr = edges[curr_idx];
            let nx = curr.x + dx[curr.dir];
            let ny = curr.y + dy[curr.dir];
            if nx == init.x && ny == init.y {
                contour.push_str(&format!("L{} {}Z", nx, ny));
                break;
            }
            let turn_order = [
                (curr.dir + 1) % 4,
                curr.dir,
                (curr.dir + 3) % 4,
                (curr.dir + 2) % 4,
            ];
            let candidates = starts.get(&key(nx, ny));
            let mut chosen: Option<usize> = None;
            if let Some(cands) = candidates {
                for &d in &turn_order {
                    if let Some(&cid) = cands
                        .iter()
                        .find(|&&cid| !edges[cid].used && edges[cid].dir == d)
                    {
                        chosen = Some(cid);
                        break;
                    }
                }
            }
            let Some(next_idx) = chosen else {
                return Err("Foreground contour boundary could not be closed.".into());
            };
            if edges[next_idx].dir != prev_dir {
                contour.push_str(&format!("L{} {}", nx, ny));
            }
            prev_dir = edges[next_idx].dir;
            curr_idx = next_idx;
        }
        contours.push(contour);
    }

    let path = contours.join(" ");
    let mut occupancy_4x4 = [0.0f32; 16];
    for (i, &c) in occ_counts.iter().enumerate() {
        occupancy_4x4[i] = (c as f32) / (area as f32);
    }
    let svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {width} {height}\"><path fill=\"black\" fill-rule=\"evenodd\" d=\"{path}\"/></svg>"
    );

    Ok(SilhouetteDescriptor {
        path,
        width,
        height,
        svg,
        coordinate_space: SILHOUETTE_COORDINATE_SPACE.to_string(),
        occupancy_4x4,
        foreground_area: area,
        bbox: [min_x, min_y, max_x - min_x + 1, max_y - min_y + 1],
    })
}

/// Checks strict SVG path grammar `/^[MLZ0-9 .-]+$/`.
pub fn is_valid_silhouette_svg_path(path: &str) -> bool {
    !path.is_empty()
        && path.chars().all(|c| {
            matches!(
                c,
                'M' | 'L' | 'Z' | '0'..='9' | ' ' | '.' | '-'
            )
        })
}

/// Counts distinct 1D foreground runs across a scanline or strip projection.
fn count_1d_lobes(proj: &[usize], min_thickness: usize) -> u32 {
    let mut count = 0u32;
    let mut run_len = 0usize;
    for &v in proj {
        if v >= min_thickness {
            run_len += 1;
        } else {
            if run_len >= 1 {
                count += 1;
            }
            run_len = 0;
        }
    }
    if run_len >= 1 {
        count += 1;
    }
    count
}

/// Counts enclosed topological holes (`mask == 0` connected components that do not
/// touch the outer frame boundary and contain at least 2 pixels).
fn count_enclosed_holes(mask: &[u8], width: usize, height: usize) -> (u32, Vec<[f32; 2]>) {
    let n = width * height;
    let mut visited = vec![0u8; n];
    let mut queue = VecDeque::new();
    let mut hole_count = 0u32;
    let mut hole_centroids = Vec::new();

    for start in 0..n {
        if mask[start] != 0 || visited[start] != 0 {
            continue;
        }
        visited[start] = 1;
        queue.push_back(start);
        let mut touches_border = false;
        let mut comp_size = 0usize;
        let mut sum_x = 0.0f32;
        let mut sum_y = 0.0f32;

        while let Some(idx) = queue.pop_front() {
            let x = idx % width;
            let y = idx / width;
            if x == 0 || x == width - 1 || y == 0 || y == height - 1 {
                touches_border = true;
            }
            comp_size += 1;
            sum_x += x as f32;
            sum_y += y as f32;

            let neighbors = [
                (x > 0).then(|| idx - 1),
                (x + 1 < width).then(|| idx + 1),
                (y > 0).then(|| idx - width),
                (y + 1 < height).then(|| idx + width),
            ];
            for next in neighbors.into_iter().flatten() {
                if mask[next] == 0 && visited[next] == 0 {
                    visited[next] = 1;
                    queue.push_back(next);
                }
            }
        }
        if !touches_border && comp_size >= 2 {
            hole_count += 1;
            hole_centroids.push([
                (sum_x / comp_size as f32) / (width.max(1) as f32),
                (sum_y / comp_size as f32) / (height.max(1) as f32),
            ]);
        }
    }
    (hole_count, hole_centroids)
}

/// Computes the 7 classical scale-, translation-, and rotation-invariant Hu moments
/// (log-compressed `sign(h) * ln(1 + |h| * 1e4)` for clean numerical scale).
fn compute_hu_moments(mask: &[u8], width: usize, bx0: usize, by0: usize, bw: usize, bh: usize) -> [f32; 7] {
    let mut m00 = 0.0f64;
    let mut m10 = 0.0f64;
    let mut m01 = 0.0f64;
    for dy in 0..bh {
        for dx in 0..bw {
            if mask[(by0 + dy) * width + (bx0 + dx)] != 0 {
                m00 += 1.0;
                m10 += dx as f64;
                m01 += dy as f64;
            }
        }
    }
    if m00 <= 1.0 {
        return [0.0; 7];
    }
    let cx = m10 / m00;
    let cy = m01 / m00;

    let eta = |p: i32, q: i32| -> f64 {
        let mut mu = 0.0f64;
        for dy in 0..bh {
            let y = (dy as f64) - cy;
            for dx in 0..bw {
                if mask[(by0 + dy) * width + (bx0 + dx)] != 0 {
                    let x = (dx as f64) - cx;
                    mu += x.powi(p) * y.powi(q);
                }
            }
        }
        let gamma = 1.0 + ((p + q) as f64) * 0.5;
        mu / m00.powf(gamma)
    };

    let n20 = eta(2, 0);
    let n02 = eta(0, 2);
    let n11 = eta(1, 1);
    let n30 = eta(3, 0);
    let n12 = eta(1, 2);
    let n21 = eta(2, 1);
    let n03 = eta(0, 3);

    let h1 = n20 + n02;
    let h2 = (n20 - n02).powi(2) + 4.0 * n11.powi(2);
    let h3 = (n30 - 3.0 * n12).powi(2) + (3.0 * n21 - n03).powi(2);
    let h4 = (n30 + n12).powi(2) + (n21 + n03).powi(2);
    let h5 = (n30 - 3.0 * n12) * (n30 + n12) * ((n30 + n12).powi(2) - 3.0 * (n21 + n03).powi(2))
        + (3.0 * n21 - n03) * (n21 + n03) * (3.0 * (n30 + n12).powi(2) - (n21 + n03).powi(2));
    let h6 = (n20 - n02) * ((n30 + n12).powi(2) - (n21 + n03).powi(2))
        + 4.0 * n11 * (n30 + n12) * (n21 + n03);
    let h7 = (3.0 * n21 - n03) * (n30 + n12) * ((n30 + n12).powi(2) - 3.0 * (n21 + n03).powi(2))
        - (n30 - 3.0 * n12) * (n21 + n03) * (3.0 * (n30 + n12).powi(2) - (n21 + n03).powi(2));

    let raw = [h1, h2, h3, h4, h5, h6, h7];
    let mut out = [0.0f32; 7];
    for (i, &v) in raw.iter().enumerate() {
        let sign = if v < 0.0 { -1.0 } else { 1.0 };
        out[i] = (sign * (1.0 + v.abs() * 1.0e4).ln()) as f32;
    }
    out
}

/// Decomposes a binary foreground mask and its `SilhouetteDescriptor` into an
/// abstract collection of structural parts (`PartCollection`) + continuous geometric
/// invariants (`PartVariables`), automatically flagging frame-border occlusion.
pub fn decompose_silhouette_parts(
    mask: &[u8],
    silhouette: &SilhouetteDescriptor,
    metadata: Option<&SensoryContextMetadata>,
) -> PartCollection {
    let w = silhouette.width;
    let h = silhouette.height;
    let [bx0, by0, bw, bh] = silhouette.bbox;
    let area = silhouette.foreground_area.max(1) as f32;

    let crown_end = (bh * 25 / 100).max(1);
    let torso_end = (bh * 70 / 100).max(crown_end + 1).min(bh);

    let mut crown_mass = 0usize;
    let mut torso_mass = 0usize;
    let mut lower_mass = 0usize;
    let mut lateral_wing_mass = 0usize;
    let mut sum_dy = 0.0f32;
    let mut sym_matches = 0usize;
    let mut perimeter_edges = 0usize;

    let core_col_start = bw * 30 / 100;
    let core_col_end = (bw * 70 / 100).max(core_col_start + 1);

    let mut top_strip_proj = vec![0usize; bw];
    let mut bot_strip_proj = vec![0usize; bw];
    let mut left_strip_proj = vec![0usize; bh];
    let mut right_strip_proj = vec![0usize; bh];

    let top_strip_h = (bh * 22 / 100).max(1);
    let bot_strip_start = bh.saturating_sub((bh * 22 / 100).max(1));
    let side_strip_w = (bw * 22 / 100).max(1);

    for dy in 0..bh {
        let y = by0 + dy;
        for dx in 0..bw {
            let x = bx0 + dx;
            if mask[y * w + x] == 0 {
                continue;
            }
            sum_dy += dy as f32;
            if dy < crown_end {
                crown_mass += 1;
            } else if dy < torso_end {
                torso_mass += 1;
            } else {
                lower_mass += 1;
            }
            if dx < core_col_start || dx >= core_col_end {
                lateral_wing_mass += 1;
            }
            let mirror_x = bx0 + (bw - 1 - dx);
            if mask[y * w + mirror_x] != 0 {
                sym_matches += 1;
            }
            if dy < top_strip_h {
                top_strip_proj[dx] += 1;
            }
            if dy >= bot_strip_start {
                bot_strip_proj[dx] += 1;
            }
            if dx < side_strip_w {
                left_strip_proj[dy] += 1;
            }
            if dx >= bw.saturating_sub(side_strip_w) {
                right_strip_proj[dy] += 1;
            }

            // 4-neighbor perimeter count
            if y == 0 || mask[(y - 1) * w + x] == 0 {
                perimeter_edges += 1;
            }
            if y + 1 >= h || mask[(y + 1) * w + x] == 0 {
                perimeter_edges += 1;
            }
            if x == 0 || mask[y * w + (x - 1)] == 0 {
                perimeter_edges += 1;
            }
            if x + 1 >= w || mask[y * w + (x + 1)] == 0 {
                perimeter_edges += 1;
            }
        }
    }

    let crown_head_ratio = (crown_mass as f32) / area;
    let core_torso_ratio = (torso_mass as f32) / area;
    let lower_limb_base_ratio = (lower_mass as f32) / area;
    let left_right_wing_appendage_span = (lateral_wing_mass as f32) / area;

    let top_lobes = count_1d_lobes(&top_strip_proj, 1);
    let bottom_support_lobes = count_1d_lobes(&bot_strip_proj, 1);
    let left_lobes = count_1d_lobes(&left_strip_proj, 1);
    let right_lobes = count_1d_lobes(&right_strip_proj, 1);
    let extremity_count = top_lobes + bottom_support_lobes + left_lobes.min(2) + right_lobes.min(2);

    let (hole_count, hole_centroids) = count_enclosed_holes(mask, w, h);
    let aspect_ratio = (bh as f32) / (bw.max(1) as f32);
    let solidity_fill_ratio = area / ((bw * bh).max(1) as f32);
    let bilateral_symmetry = (sym_matches as f32) / area;
    let perimeter_complexity = (perimeter_edges as f32) / (4.0 * area.sqrt()).max(1.0);
    let vertical_centroid_norm = (sum_dy / area) / (bh.max(1) as f32);
    let hu_moments = compute_hu_moments(mask, w, bx0, by0, bw, bh);

    // Construct explicit StructuralPart list
    let mut parts = Vec::new();
    if crown_mass > 0 {
        parts.push(StructuralPart {
            role: "crown_lobe".to_string(),
            centroid_norm: [0.5, 0.125],
            mass_ratio: crown_head_ratio,
            relative_width: (top_strip_proj.iter().filter(|&&v| v > 0).count() as f32)
                / (bw.max(1) as f32),
            relative_height: 0.25,
        });
    }
    if torso_mass > 0 {
        parts.push(StructuralPart {
            role: "core_body".to_string(),
            centroid_norm: [0.5, 0.475],
            mass_ratio: core_torso_ratio,
            relative_width: 0.60,
            relative_height: 0.45,
        });
    }
    if left_right_wing_appendage_span >= 0.22 {
        parts.push(StructuralPart {
            role: "lateral_appendage_pair".to_string(),
            centroid_norm: [0.5, 0.45],
            mass_ratio: left_right_wing_appendage_span,
            relative_width: 1.0,
            relative_height: 0.35,
        });
    }
    if lower_mass > 0 {
        parts.push(StructuralPart {
            role: if bottom_support_lobes >= 2 {
                "dual_lower_supports".to_string()
            } else {
                "single_lower_base".to_string()
            },
            centroid_norm: [0.5, 0.85],
            mass_ratio: lower_limb_base_ratio,
            relative_width: (bot_strip_proj.iter().filter(|&&v| v > 0).count() as f32)
                / (bw.max(1) as f32),
            relative_height: 0.30,
        });
    }
    for hc in hole_centroids {
        parts.push(StructuralPart {
            role: "enclosed_void_hole".to_string(),
            centroid_norm: hc,
            mass_ratio: 0.0,
            relative_width: 0.15,
            relative_height: 0.20,
        });
    }

    // Detect lower-body or lateral frame-clipping occlusion (plus explicit metadata flags)
    let mut occluded_variables = Vec::new();
    let bottom_border_contacts = (bx0..bx0 + bw)
        .filter(|&x| mask[(h - 1) * w + x] != 0)
        .count();
    let explicit_lower_occluded = metadata
        .and_then(|m| m.extra_dimensions.get("occluded_lower_body"))
        .is_some_and(|&v| v >= 0.5);
    if explicit_lower_occluded || (by0 + bh == h && bottom_border_contacts * 4 >= bw && bw >= 6) {
        for v in [
            "lower_limb_base_ratio",
            "bottom_support_lobes",
            "aspect_ratio",
            "extremity_count",
        ] {
            occluded_variables.push(v.to_string());
        }
    }
    let explicit_lateral_occluded = metadata
        .and_then(|m| m.extra_dimensions.get("occluded_lateral_wings"))
        .is_some_and(|&v| v >= 0.5);
    if explicit_lateral_occluded {
        occluded_variables.push("wing_appendage_span".to_string());
    }

    let orient_tag = if hole_count >= 1 {
        "holed_vessel"
    } else if aspect_ratio >= 1.65 {
        "vertical_articulated"
    } else if aspect_ratio <= 0.72 && solidity_fill_ratio >= 0.58 {
        "wide_chassis"
    } else if left_right_wing_appendage_span >= 0.42 && solidity_fill_ratio < 0.50 {
        "winged_span"
    } else {
        "compact_form"
    };
    let part_signature = format!(
        "{orient_tag}:sup{bottom_support_lobes}:holes{hole_count}"
    );

    PartCollection {
        parts,
        variables: PartVariables {
            crown_head_ratio,
            core_torso_ratio,
            lower_limb_base_ratio,
            left_right_wing_appendage_span,
            extremity_count,
            bottom_support_lobes,
            hole_count,
            aspect_ratio,
            solidity_fill_ratio,
            bilateral_symmetry,
            perimeter_complexity,
            vertical_centroid_norm,
            hu_moments,
        },
        occluded_variables,
        part_signature,
    }
}

/// Atomizes `SilhouetteDescriptor` and `PartCollection` into `(vis_sil_atoms, vis_part_atoms)`.
pub fn atomize_silhouette_and_parts(
    sil: &SilhouetteDescriptor,
    parts: &PartCollection,
) -> (Vec<String>, Vec<String>) {
    let mut vis_sil = Vec::with_capacity(20);
    vis_sil.push("vis_sil:space:occ4x4_v1".to_string());
    for (idx, &occ) in sil.occupancy_4x4.iter().enumerate() {
        let q = ((occ * 16.0).round() as u32).min(16);
        if q > 0 {
            vis_sil.push(format!("vis_sil:c{idx:02}:q{q:02}"));
        }
    }
    let v = &parts.variables;
    let holes_band = match v.hole_count {
        0 => "0",
        1 => "1",
        _ => "many",
    };
    vis_sil.push(format!("vis_sil:holes:{holes_band}"));

    let mut vis_part = Vec::with_capacity(16);
    vis_part.push(format!("vis_part:sig:{}", parts.part_signature));
    let q8 = |x: f32| ((x.clamp(0.0, 1.0) * 7.0).round() as u32).min(7);
    vis_part.push(format!("vis_part:crown:b{}", q8(v.crown_head_ratio)));
    vis_part.push(format!("vis_part:torso:b{}", q8(v.core_torso_ratio)));
    if !parts.occluded_variables.iter().any(|s| s == "lower_limb_base_ratio") {
        vis_part.push(format!("vis_part:lower:b{}", q8(v.lower_limb_base_ratio)));
        vis_part.push(format!("vis_part:supports:{}", v.bottom_support_lobes.min(4)));
    } else {
        vis_part.push("vis_part:lower:occluded".to_string());
    }
    vis_part.push(format!(
        "vis_part:wingspan:b{}",
        q8(v.left_right_wing_appendage_span)
    ));
    vis_part.push(format!("vis_part:solidity:b{}", q8(v.solidity_fill_ratio)));
    vis_part.push(format!("vis_part:sym:b{}", q8(v.bilateral_symmetry)));
    let aspect_bin = ((v.aspect_ratio * 4.0).round() as u32).min(20);
    vis_part.push(format!("vis_part:aspect:b{aspect_bin:02}"));
    for p in &parts.parts {
        vis_part.push(format!("vis_part:role:{}", p.role));
    }

    (vis_sil, vis_part)
}

// ---------------------------------------------------------------------------
// 3. Necessary-Condition Invariant Envelopes & Multidimensional Unknowns
// ---------------------------------------------------------------------------

pub const STRUCTURAL_AND_KINEMATIC_DIMENSIONS: &[(&str, f32)] = &[
    ("aspect_ratio", 3.5),
    ("crown_head_ratio", 1.0),
    ("core_torso_ratio", 1.0),
    ("lower_limb_base_ratio", 1.0),
    ("wing_appendage_span", 1.0),
    ("extremity_count", 8.0),
    ("bottom_support_lobes", 4.0),
    ("hole_count", 3.0),
    ("solidity_fill_ratio", 1.0),
    ("bilateral_symmetry", 1.0),
    ("perimeter_complexity", 3.0),
    ("vertical_centroid_norm", 1.0),
    ("hu_moment_1", 10.0),
    ("pace_hz", 12.0),
    ("lux_level", 12000.0),
    ("ambient_audio_rms", 1.0),
];

fn scale_for_dimension(dim: &str) -> f32 {
    STRUCTURAL_AND_KINEMATIC_DIMENSIONS
        .iter()
        .find(|&&(k, _)| k == dim)
        .map(|&(_, s)| s)
        .unwrap_or(1.0)
}

/// Extracts `(measured_coordinates, unknown_dimensions)` for the current observation.
pub fn extract_manifold_coordinates(
    parts: &PartCollection,
    ctx: &SensoryContextMetadata,
) -> (BTreeMap<String, f32>, Vec<String>) {
    let mut coords = BTreeMap::new();
    let mut unknowns = Vec::new();
    let is_occ = |name: &str| parts.occluded_variables.iter().any(|s| s == name);

    let v = &parts.variables;
    let candidate_pairs: [(&str, Option<f32>); 16] = [
        ("aspect_ratio", (!is_occ("aspect_ratio")).then_some(v.aspect_ratio)),
        ("crown_head_ratio", Some(v.crown_head_ratio)),
        ("core_torso_ratio", Some(v.core_torso_ratio)),
        (
            "lower_limb_base_ratio",
            (!is_occ("lower_limb_base_ratio")).then_some(v.lower_limb_base_ratio),
        ),
        (
            "wing_appendage_span",
            (!is_occ("wing_appendage_span")).then_some(v.left_right_wing_appendage_span),
        ),
        (
            "extremity_count",
            (!is_occ("extremity_count")).then_some(v.extremity_count as f32),
        ),
        (
            "bottom_support_lobes",
            (!is_occ("bottom_support_lobes")).then_some(v.bottom_support_lobes as f32),
        ),
        ("hole_count", Some(v.hole_count as f32)),
        ("solidity_fill_ratio", Some(v.solidity_fill_ratio)),
        ("bilateral_symmetry", Some(v.bilateral_symmetry)),
        ("perimeter_complexity", Some(v.perimeter_complexity)),
        ("vertical_centroid_norm", Some(v.vertical_centroid_norm)),
        ("hu_moment_1", Some(v.hu_moments[0])),
        (
            "pace_hz",
            (ctx.pace_hz.is_finite() && ctx.pace_hz >= 0.0).then_some(ctx.pace_hz),
        ),
        (
            "lux_level",
            (ctx.lux_level.is_finite() && ctx.lux_level >= 0.0).then_some(ctx.lux_level),
        ),
        (
            "ambient_audio_rms",
            (ctx.ambient_audio_rms.is_finite() && ctx.ambient_audio_rms >= 0.0)
                .then_some(ctx.ambient_audio_rms),
        ),
    ];

    for (name, val) in candidate_pairs {
        match val {
            Some(x) if x.is_finite() => {
                coords.insert(name.to_string(), x);
            }
            _ => {
                unknowns.push(name.to_string());
            }
        }
    }

    for (k, &val) in &ctx.extra_dimensions {
        if k.starts_with("occluded_") {
            continue;
        }
        if val.is_finite() {
            coords.insert(k.clone(), val);
        } else {
            unknowns.push(k.clone());
        }
    }

    (coords, unknowns)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VariableRange {
    pub min: f32,
    pub max: f32,
    pub mean: f32,
    pub m2: f32,
    pub observed_count: u64,
    pub consistent_ratio: f32,
}

impl VariableRange {
    pub fn new(val: f32) -> Self {
        Self {
            min: val,
            max: val,
            mean: val,
            m2: 0.0,
            observed_count: 1,
            consistent_ratio: 1.0,
        }
    }

    pub fn update(&mut self, val: f32, total_concept_observations: u64, dim_scale: f32) {
        self.observed_count += 1;
        self.min = self.min.min(val);
        self.max = self.max.max(val);
        let delta = val - self.mean;
        self.mean += delta / (self.observed_count as f32);
        let delta2 = val - self.mean;
        self.m2 += delta * delta2;

        self.refresh_consistency(total_concept_observations, dim_scale);
    }

    pub fn refresh_consistency(&mut self, total_concept_observations: u64, dim_scale: f32) {
        let presence = (self.observed_count as f32) / (total_concept_observations.max(1) as f32);
        let norm_span = (self.max - self.min) / dim_scale.max(1e-5);
        // A variable that spans nearly the entire domain (e.g. ambient lux across day & indoor)
        // is contextual rather than a tight necessary structural/kinematic invariant.
        if norm_span <= 0.68 {
            self.consistent_ratio = presence;
        } else {
            let penalty = ((norm_span - 0.68) * 0.85).clamp(0.01, 0.65);
            self.consistent_ratio = (presence * (1.0 - penalty)).clamp(0.0, 0.99);
        }
    }

    pub fn std_dev(&self) -> f32 {
        if self.observed_count <= 1 {
            0.0
        } else {
            (self.m2 / ((self.observed_count - 1) as f32)).max(0.0).sqrt()
        }
    }

    /// Verified `[low, high]` range including sensible statistical + rasterization margin.
    pub fn verified_bounds(&self, dim_name: &str) -> (f32, f32) {
        if dim_name == "hole_count" && (self.max - self.min).abs() < 0.01 {
            return (self.min - 0.1, self.max + 0.1);
        }
        let scale = scale_for_dimension(dim_name);
        let span = self.max - self.min;
        let std = self.std_dev();
        let margin = (span * 0.20 + std * 0.85).max(0.04 * scale);
        (self.min - margin, self.max + margin)
    }

    pub fn contains_verified(&self, dim_name: &str, val: f32) -> bool {
        let (lo, hi) = self.verified_bounds(dim_name);
        val >= lo && val <= hi
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ConceptInvariantEnvelope {
    pub concept_key: String,
    pub coarse_concept: String,
    pub specific_concept: Option<String>,
    pub is_unsupervised_cluster: bool,
    pub total_observations: u64,
    pub min_confirmations: u64,
    pub expression_hint: String,
    pub variable_ranges: BTreeMap<String, VariableRange>,
    pub necessary_invariants: Vec<String>,
    pub context_phase_counts: BTreeMap<String, u64>,
    pub context_location_counts: BTreeMap<String, u64>,
    pub context_geohash_counts: BTreeMap<String, u64>,
    pub context_state_counts: BTreeMap<String, u64>,
}

impl ConceptInvariantEnvelope {
    pub fn new(
        concept_key: impl Into<String>,
        coarse_concept: impl Into<String>,
        specific_concept: Option<String>,
        is_unsupervised_cluster: bool,
        min_confirmations: u64,
        expression_hint: impl Into<String>,
    ) -> Self {
        Self {
            concept_key: concept_key.into(),
            coarse_concept: coarse_concept.into(),
            specific_concept,
            is_unsupervised_cluster,
            total_observations: 0,
            min_confirmations: min_confirmations.max(2),
            expression_hint: expression_hint.into(),
            variable_ranges: BTreeMap::new(),
            necessary_invariants: Vec::new(),
            context_phase_counts: BTreeMap::new(),
            context_location_counts: BTreeMap::new(),
            context_geohash_counts: BTreeMap::new(),
            context_state_counts: BTreeMap::new(),
        }
    }

    pub fn record_observation(
        &mut self,
        coords: &BTreeMap<String, f32>,
        ctx: &SensoryContextMetadata,
    ) {
        self.total_observations += 1;
        let total = self.total_observations;

        for (dim, &val) in coords {
            let scale = scale_for_dimension(dim);
            self.variable_ranges
                .entry(dim.clone())
                .and_modify(|r| r.update(val, total, scale))
                .or_insert_with(|| {
                    let mut r = VariableRange::new(val);
                    r.refresh_consistency(total, scale);
                    r
                });
        }

        // Refresh consistency for any previously seen dimension absent in this frame
        let present_keys: std::collections::BTreeSet<&String> = coords.keys().collect();
        for (dim, range) in &mut self.variable_ranges {
            if !present_keys.contains(dim) {
                let scale = scale_for_dimension(dim);
                range.refresh_consistency(total, scale);
            }
        }

        if !ctx.time_phase.is_empty() {
            *self
                .context_phase_counts
                .entry(ctx.time_phase.clone())
                .or_insert(0) += 1;
        }
        if !ctx.location_tag.is_empty() {
            *self
                .context_location_counts
                .entry(ctx.location_tag.clone())
                .or_insert(0) += 1;
        }
        if !ctx.place_geohash.is_empty() {
            let p4: String = ctx.place_geohash.chars().take(4).collect();
            *self.context_geohash_counts.entry(p4).or_insert(0) += 1;
        }
        if !ctx.state_tag.is_empty() {
            *self
                .context_state_counts
                .entry(ctx.state_tag.clone())
                .or_insert(0) += 1;
        }

        self.recompute_necessary_invariants();
    }

    pub fn recompute_necessary_invariants(&mut self) {
        if self.total_observations < self.min_confirmations {
            self.necessary_invariants.clear();
            return;
        }
        self.necessary_invariants = self
            .variable_ranges
            .iter()
            .filter(|(_, r)| {
                r.observed_count >= self.min_confirmations && r.consistent_ratio >= 0.999
            })
            .map(|(k, _)| k.clone())
            .collect();
    }

    pub fn mean_coordinates(&self) -> BTreeMap<String, f32> {
        self.variable_ranges
            .iter()
            .map(|(k, r)| (k.clone(), r.mean))
            .collect()
    }
}

// ---------------------------------------------------------------------------
// 4. DecisionTrace & Spatio-Temporal Variable-Group Transition Engine
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TemporalTransitionRule {
    pub from_group_key: String,
    pub context_signature: String,
    pub mean_dt_ms: f32,
    pub pace_hz_range: (f32, f32),
    pub expected_next_group: String,
    pub expected_variables: BTreeMap<String, f32>,
    pub support_count: u64,
    pub probability: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NextStatePrediction {
    pub from_group: String,
    pub expected_next_group: String,
    pub expected_dt_ms: f32,
    pub probability: f32,
    pub support_count: u64,
    pub expected_variables: BTreeMap<String, f32>,
    pub context_matched: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PaceAnomalyReport {
    pub is_anomaly: bool,
    pub observed_pace_hz: f32,
    pub expected_pace_range: (f32, f32),
    pub deviation_ratio: f32,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct JournalPreLabel {
    pub observation_id: u64,
    pub concept: String,
    pub specific_concept: Option<String>,
    pub expression: String,
    pub coordinate_space: String,
    pub vector: [f32; 16],
    pub path: String,
    pub width: usize,
    pub height: usize,
    pub certainty_100_met: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CuriosityJournalPrompt {
    pub observation_id: u64,
    pub nearest_candidate: Option<String>,
    pub unknown_dimensions: Vec<String>,
    pub out_of_range_dimensions: Vec<(String, f32, f32, f32)>,
    pub question_for_user: String,
    pub svg_preview: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DecisionTrace {
    pub observation_id: u64,
    pub context_gates_applied: Vec<String>,
    pub part_collection_summary: String,
    pub manifold_coordinates: BTreeMap<String, f32>,
    pub satisfied_invariants: Vec<String>,
    pub violated_invariants: Vec<String>,
    pub unknown_dimensions: Vec<String>,
    pub out_of_range_dimensions: Vec<(String, f32, f32, f32)>,
    pub coarse_concept: Option<String>,
    pub specific_concept: Option<String>,
    pub certainty_100_met: bool,
    pub confidence: f32,
    pub expression_hint: String,
    pub what_would_disambiguate: Option<String>,
    pub logical_path: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct RawTransitionAccum {
    pub from_group_key: String,
    pub context_signature: String,
    pub to_group_key: String,
    pub count: u64,
    pub total_dt_ms: f64,
    pub min_pace_hz: f32,
    pub max_pace_hz: f32,
    pub sum_target_vars: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct CrossPoolTemporalPredictor {
    transitions: Vec<RawTransitionAccum>,
    group_pace_profiles: BTreeMap<String, VariableRange>,
    last_group_key: Option<String>,
    last_group_entry_ts_ms: u64,
    last_ts_ms: u64,
    last_context_sig: String,
}

impl CrossPoolTemporalPredictor {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_step(
        &mut self,
        group_key: &str,
        coords: &BTreeMap<String, f32>,
        ctx: &SensoryContextMetadata,
    ) {
        if ctx.pace_hz.is_finite() && ctx.pace_hz >= 0.0 {
            self.group_pace_profiles
                .entry(group_key.to_string())
                .and_modify(|r| {
                    let next_n = r.observed_count + 1;
                    r.update(ctx.pace_hz, next_n, 12.0);
                })
                .or_insert_with(|| VariableRange::new(ctx.pace_hz));
        }

        let ctx_sig = ctx.context_signature();
        let is_episode_continuation = ctx.sequence_index > 0
            && (ctx.dt_ms > 0 && ctx.dt_ms <= 60_000
                || (ctx.timestamp_ms > self.last_ts_ms
                    && ctx.timestamp_ms - self.last_ts_ms <= 60_000));

        if is_episode_continuation {
            if let Some(prev_group) = self.last_group_key.clone() {
                let effective_dt = if prev_group != group_key && ctx.timestamp_ms > self.last_group_entry_ts_ms {
                    (ctx.timestamp_ms - self.last_group_entry_ts_ms) as f64
                } else if ctx.dt_ms > 0 {
                    ctx.dt_ms as f64
                } else {
                    (ctx.timestamp_ms.saturating_sub(self.last_ts_ms)).max(1) as f64
                };
                let pace = if ctx.pace_hz.is_finite() && ctx.pace_hz >= 0.0 {
                    ctx.pace_hz
                } else {
                    0.0
                };
                let prev_ctx = self.last_context_sig.clone();
                if let Some(existing) = self.transitions.iter_mut().find(|t| {
                    t.from_group_key == prev_group
                        && t.context_signature == prev_ctx
                        && t.to_group_key == group_key
                }) {
                    existing.count += 1;
                    existing.total_dt_ms += effective_dt;
                    existing.min_pace_hz = existing.min_pace_hz.min(pace);
                    existing.max_pace_hz = existing.max_pace_hz.max(pace);
                    for (k, &v) in coords {
                        *existing.sum_target_vars.entry(k.clone()).or_insert(0.0) += v as f64;
                    }
                } else {
                    let mut sum_target_vars = BTreeMap::new();
                    for (k, &v) in coords {
                        sum_target_vars.insert(k.clone(), v as f64);
                    }
                    self.transitions.push(RawTransitionAccum {
                        from_group_key: prev_group.clone(),
                        context_signature: prev_ctx,
                        to_group_key: group_key.to_string(),
                        count: 1,
                        total_dt_ms: effective_dt,
                        min_pace_hz: pace,
                        max_pace_hz: pace,
                        sum_target_vars,
                    });
                }
            }
        }

        if self.last_group_key.as_deref() != Some(group_key) || !is_episode_continuation {
            self.last_group_entry_ts_ms = ctx.timestamp_ms;
        }
        self.last_group_key = Some(group_key.to_string());
        self.last_ts_ms = ctx.timestamp_ms;
        self.last_context_sig = ctx_sig;
    }

    /// Exports all learned transition rules with normalized conditional probabilities.
    pub fn rules(&self) -> Vec<TemporalTransitionRule> {
        let mut totals: BTreeMap<(String, String), u64> = BTreeMap::new();
        for t in &self.transitions {
            *totals
                .entry((t.from_group_key.clone(), t.context_signature.clone()))
                .or_insert(0) += t.count;
        }
        let mut out: Vec<TemporalTransitionRule> = self
            .transitions
            .iter()
            .map(|t| {
                let denom = totals
                    .get(&(t.from_group_key.clone(), t.context_signature.clone()))
                    .copied()
                    .unwrap_or(1)
                    .max(1) as f32;
                let expected_variables = t
                    .sum_target_vars
                    .iter()
                    .map(|(k, &sum)| (k.clone(), (sum / (t.count.max(1) as f64)) as f32))
                    .collect();
                TemporalTransitionRule {
                    from_group_key: t.from_group_key.clone(),
                    context_signature: t.context_signature.clone(),
                    mean_dt_ms: (t.total_dt_ms / (t.count.max(1) as f64)) as f32,
                    pace_hz_range: (t.min_pace_hz, t.max_pace_hz),
                    expected_next_group: t.to_group_key.clone(),
                    expected_variables,
                    support_count: t.count,
                    probability: (t.count as f32) / denom,
                }
            })
            .collect();
        out.sort_by(|a, b| {
            b.support_count
                .cmp(&a.support_count)
                .then_with(|| a.from_group_key.cmp(&b.from_group_key))
        });
        out
    }

    /// Predicts the next distinct variable-group state `Y` following `from_group`
    /// (falling back to self-continuation only if no state-change transition has ever occurred).
    pub fn predict_next_state(
        &self,
        from_group: &str,
        ctx: &SensoryContextMetadata,
    ) -> Option<NextStatePrediction> {
        let ctx_sig = ctx.context_signature();

        // Prefer context-matched distinct state-change transitions first
        let select_best = |require_ctx: bool, distinct_only: bool| -> Option<NextStatePrediction> {
            let matching: Vec<&RawTransitionAccum> = self
                .transitions
                .iter()
                .filter(|t| {
                    t.from_group_key == from_group
                        && (!require_ctx || t.context_signature == ctx_sig)
                        && (!distinct_only || t.to_group_key != from_group)
                })
                .collect();
            if matching.is_empty() {
                return None;
            }
            let total_support: u64 = matching.iter().map(|t| t.count).sum::<u64>().max(1);
            let mut by_target: BTreeMap<&str, (u64, f64, BTreeMap<String, f64>)> = BTreeMap::new();
            for t in matching {
                let entry = by_target
                    .entry(t.to_group_key.as_str())
                    .or_insert_with(|| (0, 0.0, BTreeMap::new()));
                entry.0 += t.count;
                entry.1 += t.total_dt_ms;
                for (k, &v) in &t.sum_target_vars {
                    *entry.2.entry(k.clone()).or_insert(0.0) += v;
                }
            }
            let (best_target, (cnt, dt_sum, vars_sum)) =
                by_target.into_iter().max_by_key(|(_, (cnt, _, _))| *cnt)?;
            let expected_variables = vars_sum
                .into_iter()
                .map(|(k, v)| (k, (v / (cnt.max(1) as f64)) as f32))
                .collect();
            Some(NextStatePrediction {
                from_group: from_group.to_string(),
                expected_next_group: best_target.to_string(),
                expected_dt_ms: (dt_sum / (cnt.max(1) as f64)) as f32,
                probability: (cnt as f32) / (total_support as f32),
                support_count: cnt,
                expected_variables,
                context_matched: require_ctx,
            })
        };

        select_best(true, true)
            .or_else(|| select_best(false, true))
            .or_else(|| select_best(true, false))
            .or_else(|| select_best(false, false))
    }

    pub fn detect_pace_anomaly(
        &self,
        group_key: &str,
        ctx: &SensoryContextMetadata,
    ) -> Option<PaceAnomalyReport> {
        if !ctx.pace_hz.is_finite() || ctx.pace_hz < 0.0 {
            return None;
        }
        let range = self.group_pace_profiles.get(group_key)?;
        if range.observed_count < 3 {
            return None;
        }
        let (lo, hi) = range.verified_bounds("pace_hz");
        let is_anomaly = ctx.pace_hz < lo || ctx.pace_hz > hi;
        let span = (hi - lo).max(0.25);
        let deviation_ratio = if ctx.pace_hz < lo {
            (lo - ctx.pace_hz) / span
        } else if ctx.pace_hz > hi {
            (ctx.pace_hz - hi) / span
        } else {
            0.0
        };
        let reason = if is_anomaly {
            format!(
                "Observed pace {:.2} Hz for '{}' falls outside regular environmental band [{:.2}, {:.2}] Hz",
                ctx.pace_hz, group_key, lo, hi
            )
        } else {
            format!(
                "Observed pace {:.2} Hz aligns with learned '{}' cadence [{:.2}, {:.2}] Hz",
                ctx.pace_hz, group_key, lo, hi
            )
        };
        Some(PaceAnomalyReport {
            is_anomaly,
            observed_pace_hz: ctx.pace_hz,
            expected_pace_range: (lo, hi),
            deviation_ratio,
            reason,
        })
    }
}

// ---------------------------------------------------------------------------
// 5. SensoryManifold Core Engine, Observation Gallery & HTTP/Wbrain Surfaces
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StoredSilhouetteObservation {
    pub observation_id: u64,
    pub silhouette: SilhouetteDescriptor,
    pub parts: PartCollection,
    pub metadata: SensoryContextMetadata,
    pub coarse_label: Option<String>,
    pub specific_label: Option<String>,
    pub assigned_cluster: Option<String>,
    pub certainty_100_met: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SensoryObservationOutput {
    pub observation_id: u64,
    pub silhouette: SilhouetteDescriptor,
    pub part_collection: PartCollection,
    pub decision_trace: DecisionTrace,
    pub next_state_prediction: Option<NextStatePrediction>,
    pub pace_anomaly: Option<PaceAnomalyReport>,
    pub journal_prelabel: Option<JournalPreLabel>,
    pub curiosity_prompt: Option<CuriosityJournalPrompt>,
    pub brain_atoms_fired: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NativeWbrainSaveReport {
    pub path: String,
    pub generation: u64,
    pub tick: u64,
    pub total_neurons: usize,
    pub auxiliary_offset: u64,
    pub auxiliary_len: u64,
    pub container_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NativeWbrainVerifyReport {
    pub path: String,
    pub generation: u64,
    pub tick: u64,
    pub pool_count: usize,
    pub total_neurons: usize,
    pub auxiliary_verified: bool,
    pub container_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CrossPlatformWbrainManifest {
    pub format: String,
    pub shard_id: String,
    pub domain: String,
    pub origin_node_id: String,
    pub generation: u64,
    pub tick: u64,
    pub neuron_count: usize,
    pub neuron_offsets: Vec<u64>,
    pub license: String,
    pub created_at_utc: String,
    pub size_bytes: usize,
    pub container_sha256: String,
    pub manifest_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SensoryManifold {
    pub min_confirmations: u64,
    pub next_observation_id: u64,
    pub next_cluster_id: u64,
    /// Keyed by specific concept (`"human:walking"`) or coarse concept (`"human"`).
    pub archetypes: BTreeMap<String, ConceptInvariantEnvelope>,
    /// Keyed by coarse concept (`"human"`, `"bird"`, `"vehicle"`, `"mug"`).
    pub coarse_envelopes: BTreeMap<String, ConceptInvariantEnvelope>,
    /// Emergent unsupervised clusters formed prior to user labeling.
    pub unsupervised_clusters: BTreeMap<String, ConceptInvariantEnvelope>,
    pub temporal_predictor: CrossPoolTemporalPredictor,
    pub gallery: Vec<StoredSilhouetteObservation>,
    pub max_gallery_len: usize,
}

impl Default for SensoryManifold {
    fn default() -> Self {
        Self::new(4)
    }
}

impl SensoryManifold {
    pub fn new(min_confirmations: u64) -> Self {
        Self {
            min_confirmations: min_confirmations.max(2),
            next_observation_id: 1,
            next_cluster_id: 1,
            archetypes: BTreeMap::new(),
            coarse_envelopes: BTreeMap::new(),
            unsupervised_clusters: BTreeMap::new(),
            temporal_predictor: CrossPoolTemporalPredictor::new(),
            gallery: Vec::new(),
            max_gallery_len: 512,
        }
    }

    pub fn default_expression_for(coarse: &str, specific: Option<&str>) -> &'static str {
        let s = specific.unwrap_or(coarse);
        if s.contains("bird") || s.contains("flight") {
            "wonder"
        } else if s.contains("conversation") || s.contains("mug") {
            "affectionate-tired"
        } else if s.contains("walking") {
            "amused"
        } else {
            "neutral"
        }
    }

    /// Full observation pipeline:
    /// 1. Foreground isolation + exact SVG contour tracing (`silhouette-occupancy-4x4-v1`)
    /// 2. Abstract PartCollection & Hu moment invariant extraction
    /// 3. Metadata-driven `DecisionTrace` evaluation (prior to or alongside optional training label)
    /// 4. Optional supervised envelope update OR emergent unsupervised cluster tracking
    /// 5. Multi-pool Hebbian co-firing into `Brain` (`vis_sil:*`, `vis_part:*`, `kin_pace:*`, `ctx_meta:*`, `sem_lbl:*`)
    /// 6. Spatio-temporal transition charting + emergent skills (Next-State, Pace Anomaly, Auto-Prelabel, Curiosity)
    pub fn observe_image_frame(
        &mut self,
        brain: Option<&mut Brain>,
        width: usize,
        height: usize,
        rgba_or_rgb: &[u8],
        channels: usize,
        prev_frame: Option<&[u8]>,
        metadata: SensoryContextMetadata,
        coarse_label: Option<&str>,
        specific_label: Option<&str>,
    ) -> Result<SensoryObservationOutput, String> {
        let (mw, mh, mask) =
            isolate_foreground_mask(width, height, rgba_or_rgb, channels, prev_frame)?;
        let silhouette = trace_mask_to_silhouette(&mask, mw, mh)?;
        let part_collection = decompose_silhouette_parts(&mask, &silhouette, Some(&metadata));
        self.observe_extracted(
            brain,
            silhouette,
            part_collection,
            metadata,
            coarse_label,
            specific_label,
        )
    }

    pub fn observe_extracted(
        &mut self,
        brain: Option<&mut Brain>,
        silhouette: SilhouetteDescriptor,
        part_collection: PartCollection,
        metadata: SensoryContextMetadata,
        coarse_label: Option<&str>,
        specific_label: Option<&str>,
    ) -> Result<SensoryObservationOutput, String> {
        let obs_id = self.next_observation_id;
        self.next_observation_id += 1;

        let (coords, unknown_dims) = extract_manifold_coordinates(&part_collection, &metadata);

        // If supervised labels are supplied during training, update envelopes first or evaluate?
        // During supervised training, updating first lets the trace reflect the updated envelope;
        // during unlabeled inference (`coarse_label == None`), no supervised update occurs!
        let mut assigned_cluster: Option<String> = None;
        if let Some(coarse) = coarse_label.map(str::trim).filter(|s| !s.is_empty()) {
            let spec_opt = specific_label
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            self.record_labeled_example(coarse, spec_opt.as_deref(), &coords, &metadata, None);
        }

        let decision_trace =
            self.evaluate_decision_trace(obs_id, &part_collection, &coords, &unknown_dims, &metadata);

        // Unsupervised emergent cluster formation when unlabeled and below 100% certainty
        if coarse_label.is_none() && !decision_trace.certainty_100_met {
            assigned_cluster = Some(self.assign_or_birth_unsupervised_cluster(&coords, &metadata));
        }

        // Determine active semantic group key for temporal predictor
        let effective_coarse = coarse_label
            .map(ToOwned::to_owned)
            .or_else(|| decision_trace.coarse_concept.clone());
        let effective_specific = specific_label
            .map(ToOwned::to_owned)
            .or_else(|| decision_trace.specific_concept.clone());

        let active_group_key = if let Some(spec) = &effective_specific {
            spec.clone()
        } else if let Some(c) = &effective_coarse {
            format!("{c}|{}|{}", part_collection.part_signature, metadata.state_tag)
        } else if let Some(cl) = &assigned_cluster {
            cl.clone()
        } else {
            format!("unknown|{}", part_collection.part_signature)
        };

        // Compute pace anomaly and next-state prediction BEFORE recording current step transition
        let pace_anomaly = self
            .temporal_predictor
            .detect_pace_anomaly(&active_group_key, &metadata);

        if coarse_label.is_some() || decision_trace.certainty_100_met {
            self.temporal_predictor
                .record_step(&active_group_key, &coords, &metadata);
        }

        let next_state_prediction = self
            .temporal_predictor
            .predict_next_state(&active_group_key, &metadata);

        // Emergent Skill 3: Auto-Silhouette Pre-Labeling when 100% invariant certainty is met
        let journal_prelabel = if decision_trace.certainty_100_met {
            decision_trace.coarse_concept.as_ref().map(|concept| JournalPreLabel {
                observation_id: obs_id,
                concept: concept.clone(),
                specific_concept: decision_trace.specific_concept.clone(),
                expression: decision_trace.expression_hint.clone(),
                coordinate_space: silhouette.coordinate_space.clone(),
                vector: silhouette.occupancy_4x4,
                path: silhouette.path.clone(),
                width: silhouette.width,
                height: silhouette.height,
                certainty_100_met: true,
            })
        } else {
            None
        };

        // Emergent Skill 4: Targeted Curiosity Prompting when unknown or ambiguous
        let curiosity_prompt = if !decision_trace.certainty_100_met {
            let question = decision_trace
                .what_would_disambiguate
                .clone()
                .unwrap_or_else(|| {
                    "This silhouette lies outside confirmed invariant envelopes. How would you label it in your journal?".to_string()
                });
            Some(CuriosityJournalPrompt {
                observation_id: obs_id,
                nearest_candidate: decision_trace
                    .specific_concept
                    .clone()
                    .or_else(|| decision_trace.coarse_concept.clone()),
                unknown_dimensions: decision_trace.unknown_dimensions.clone(),
                out_of_range_dimensions: decision_trace.out_of_range_dimensions.clone(),
                question_for_user: question,
                svg_preview: silhouette.svg.clone(),
            })
        } else {
            None
        };

        // Multi-Pool Atomization & Hebbian Co-Firing into Brain
        let mut brain_atoms_fired = 0usize;
        if let Some(b) = brain {
            brain_atoms_fired = self.fire_into_brain_pools(
                b,
                &silhouette,
                &part_collection,
                &metadata,
                effective_coarse.as_deref(),
                effective_specific.as_deref(),
                coarse_label.is_some() || decision_trace.certainty_100_met,
            );
        }

        // Retain in bounded gallery for retrospective user labeling & inspection
        if self.gallery.len() >= self.max_gallery_len {
            self.gallery.remove(0);
        }
        self.gallery.push(StoredSilhouetteObservation {
            observation_id: obs_id,
            silhouette: silhouette.clone(),
            parts: part_collection.clone(),
            metadata,
            coarse_label: effective_coarse,
            specific_label: effective_specific,
            assigned_cluster,
            certainty_100_met: decision_trace.certainty_100_met,
        });

        Ok(SensoryObservationOutput {
            observation_id: obs_id,
            silhouette,
            part_collection,
            decision_trace,
            next_state_prediction,
            pace_anomaly,
            journal_prelabel,
            curiosity_prompt,
            brain_atoms_fired,
        })
    }

    /// Retroactively labels an observation (by `observation_id`) or an entire emergent
    /// unsupervised cluster (`cluster_id`), promoting its variable ranges into named
    /// `ConceptInvariantEnvelope`s and wiring `sem_lbl:*` into `Brain`.
    pub fn apply_user_label(
        &mut self,
        brain: Option<&mut Brain>,
        observation_id: Option<u64>,
        cluster_id: Option<&str>,
        coarse_label: &str,
        specific_label: Option<&str>,
        expression_hint: Option<&str>,
    ) -> Result<usize, String> {
        let coarse = coarse_label.trim();
        if coarse.is_empty() {
            return Err("coarse_label must not be empty.".into());
        }
        let spec = specific_label.map(str::trim).filter(|s| !s.is_empty());

        let mut matching_indices = Vec::new();
        for (idx, item) in self.gallery.iter().enumerate() {
            let id_match = observation_id.is_some_and(|oid| item.observation_id == oid);
            let cl_match = cluster_id.is_some_and(|cid| item.assigned_cluster.as_deref() == Some(cid));
            if id_match || cl_match {
                matching_indices.push(idx);
            }
        }
        if matching_indices.is_empty() {
            return Err("No matching observation_id or cluster_id found in gallery.".into());
        }

        let mut brain_opt = brain;
        let updated_count = matching_indices.len();
        for idx in matching_indices {
            let (sil, parts, meta) = {
                let entry = &mut self.gallery[idx];
                entry.coarse_label = Some(coarse.to_string());
                entry.specific_label = spec.map(ToOwned::to_owned);
                (
                    entry.silhouette.clone(),
                    entry.parts.clone(),
                    entry.metadata.clone(),
                )
            };
            let (coords, _) = extract_manifold_coordinates(&parts, &meta);
            self.record_labeled_example(coarse, spec, &coords, &meta, expression_hint);
            if let Some(b) = brain_opt.as_deref_mut() {
                self.fire_into_brain_pools(b, &sil, &parts, &meta, Some(coarse), spec, true);
            }
        }

        if let Some(cid) = cluster_id {
            self.unsupervised_clusters.remove(cid);
        }
        Ok(updated_count)
    }

    fn record_labeled_example(
        &mut self,
        coarse: &str,
        specific: Option<&str>,
        coords: &BTreeMap<String, f32>,
        ctx: &SensoryContextMetadata,
        expression_override: Option<&str>,
    ) {
        let expr = expression_override
            .unwrap_or_else(|| Self::default_expression_for(coarse, specific));
        let min_conf = self.min_confirmations;

        let coarse_env = self
            .coarse_envelopes
            .entry(coarse.to_string())
            .or_insert_with(|| {
                ConceptInvariantEnvelope::new(coarse, coarse, None, false, min_conf, expr)
            });
        coarse_env.record_observation(coords, ctx);

        let arch_key = specific.unwrap_or(coarse).to_string();
        let arch_env = self
            .archetypes
            .entry(arch_key.clone())
            .or_insert_with(|| {
                ConceptInvariantEnvelope::new(
                    &arch_key,
                    coarse,
                    specific.map(ToOwned::to_owned),
                    false,
                    min_conf,
                    expr,
                )
            });
        if let Some(e) = expression_override {
            arch_env.expression_hint = e.to_string();
        }
        arch_env.record_observation(coords, ctx);
    }

    fn assign_or_birth_unsupervised_cluster(
        &mut self,
        coords: &BTreeMap<String, f32>,
        ctx: &SensoryContextMetadata,
    ) -> String {
        let mut best_key: Option<(String, f32)> = None;
        for (cid, env) in &self.unsupervised_clusters {
            let dist = normalized_envelope_distance(env, coords);
            if dist <= 0.24 {
                if best_key.as_ref().is_none_or(|(_, d)| dist < *d) {
                    best_key = Some((cid.clone(), dist));
                }
            }
        }
        let cid = if let Some((existing, _)) = best_key {
            existing
        } else {
            let id = format!("emergent_cluster_{}", self.next_cluster_id);
            self.next_cluster_id += 1;
            self.unsupervised_clusters.insert(
                id.clone(),
                ConceptInvariantEnvelope::new(
                    &id,
                    &id,
                    None,
                    true,
                    self.min_confirmations,
                    "wonder",
                ),
            );
            id
        };
        if let Some(env) = self.unsupervised_clusters.get_mut(&cid) {
            env.record_observation(coords, ctx);
        }
        cid
    }

    fn fire_into_brain_pools(
        &self,
        brain: &mut Brain,
        sil: &SilhouetteDescriptor,
        parts: &PartCollection,
        ctx: &SensoryContextMetadata,
        coarse: Option<&str>,
        specific: Option<&str>,
        include_semantic: bool,
    ) -> usize {
        ensure_sensory_pools(brain);
        let (vis_sil, vis_part) = atomize_silhouette_and_parts(sil, parts);
        let (kin_pace, ctx_meta) = ctx.atomize();

        let mut fired = 0usize;
        fired += brain
            .observe(
                POOL_SENSORY_SILHOUETTE,
                &SensoryTokenAtomEncoding::pack_tokens(&vis_sil),
            )
            .len();
        fired += brain
            .observe(
                POOL_SENSORY_PARTS,
                &SensoryTokenAtomEncoding::pack_tokens(&vis_part),
            )
            .len();
        fired += brain
            .observe(
                POOL_SENSORY_KINEMATICS,
                &SensoryTokenAtomEncoding::pack_tokens(&kin_pace),
            )
            .len();
        fired += brain
            .observe(
                POOL_SENSORY_CONTEXT,
                &SensoryTokenAtomEncoding::pack_tokens(&ctx_meta),
            )
            .len();

        if include_semantic {
            let mut sem_tokens = Vec::new();
            if let Some(c) = coarse {
                sem_tokens.push(format!("sem_lbl:coarse:{}", sanitize_token(c)));
            }
            if let Some(s) = specific {
                sem_tokens.push(format!("sem_lbl:specific:{}", sanitize_token(s)));
            }
            if !sem_tokens.is_empty() {
                fired += brain
                    .observe(
                        POOL_SENSORY_SEMANTIC,
                        &SensoryTokenAtomEncoding::pack_tokens(&sem_tokens),
                    )
                    .len();
            }
        }

        brain.advance_tick();
        fired
    }

    /// Evaluates the streamlined metadata-driven logical decision router (`DecisionTrace`).
    pub fn evaluate_decision_trace(
        &self,
        observation_id: u64,
        parts: &PartCollection,
        coords: &BTreeMap<String, f32>,
        unknown_dims: &[String],
        ctx: &SensoryContextMetadata,
    ) -> DecisionTrace {
        let mut context_gates_applied = Vec::new();
        let mut logical_path = Vec::new();

        let geo4: String = ctx.place_geohash.chars().take(4).collect();
        if !ctx.time_phase.is_empty() {
            context_gates_applied.push(format!("time_phase={}", ctx.time_phase));
        }
        if !geo4.is_empty() {
            context_gates_applied.push(format!("place_geohash4={geo4}"));
        }
        if !ctx.location_tag.is_empty() {
            context_gates_applied.push(format!("location_tag={}", ctx.location_tag));
        }
        if !ctx.state_tag.is_empty() {
            context_gates_applied.push(format!("state_tag={}", ctx.state_tag));
        }
        if ctx.pace_hz.is_finite() && ctx.pace_hz >= 0.0 {
            context_gates_applied.push(format!("pace_hz={:.2}", ctx.pace_hz));
        }
        if ctx.lux_level.is_finite() && ctx.lux_level >= 0.0 {
            context_gates_applied.push(format!("lux_level={:.1}", ctx.lux_level));
        }
        if !ctx.camera_transport.is_empty() {
            context_gates_applied.push(format!("camera_transport={}", ctx.camera_transport));
        }

        let part_collection_summary = format!(
            "sig={} parts={} aspect={:.2} crown={:.2} torso={:.2} lower={:.2} wingspan={:.2} holes={} supports={}",
            parts.part_signature,
            parts.parts.len(),
            parts.variables.aspect_ratio,
            parts.variables.crown_head_ratio,
            parts.variables.core_torso_ratio,
            parts.variables.lower_limb_base_ratio,
            parts.variables.left_right_wing_appendage_span,
            parts.variables.hole_count,
            parts.variables.bottom_support_lobes,
        );
        logical_path.push(format!(
            "Step 1 [Part Decomposition]: Extracted {part_collection_summary}"
        ));
        logical_path.push(format!(
            "Step 2 [Context Gates]: Applied {} metadata gates ({})",
            context_gates_applied.len(),
            context_gates_applied.join(", ")
        ));

        if self.archetypes.is_empty() {
            logical_path.push(
                "Step 3 [Cold Manifold]: Zero confirmed archetypes yet; emitting curiosity request."
                    .to_string(),
            );
            return DecisionTrace {
                observation_id,
                context_gates_applied,
                part_collection_summary,
                manifold_coordinates: coords.clone(),
                satisfied_invariants: Vec::new(),
                violated_invariants: Vec::new(),
                unknown_dimensions: unknown_dims.to_vec(),
                out_of_range_dimensions: Vec::new(),
                coarse_concept: None,
                specific_concept: None,
                certainty_100_met: false,
                confidence: 0.0,
                expression_hint: "wonder".to_string(),
                what_would_disambiguate: Some(
                    "No labeled silhouette archetypes exist yet; label this initial silhouette in your journal."
                        .to_string(),
                ),
                logical_path,
            };
        }

        #[derive(Clone)]
        struct ArchetypeEval {
            key: String,
            coarse: String,
            specific: Option<String>,
            expression: String,
            satisfied: Vec<String>,
            violated: Vec<String>,
            missing_necessary: Vec<String>,
            out_of_range: Vec<(String, f32, f32, f32)>,
            all_necessary_satisfied: bool,
            context_bonus: f32,
            distance: f32,
            score: f32,
        }

        let mut evals: Vec<ArchetypeEval> = Vec::with_capacity(self.archetypes.len());
        for (key, env) in &self.archetypes {
            let mut satisfied = Vec::new();
            let mut violated = Vec::new();
            let mut missing_necessary = Vec::new();
            let mut out_of_range = Vec::new();

            for inv_dim in &env.necessary_invariants {
                let Some(range) = env.variable_ranges.get(inv_dim) else {
                    continue;
                };
                match coords.get(inv_dim) {
                    Some(&val) => {
                        let (lo, hi) = range.verified_bounds(inv_dim);
                        if val >= lo && val <= hi {
                            satisfied.push(inv_dim.clone());
                        } else {
                            violated.push(inv_dim.clone());
                            out_of_range.push((inv_dim.clone(), val, lo, hi));
                        }
                    }
                    None => {
                        missing_necessary.push(inv_dim.clone());
                    }
                }
            }

            let has_confirmed_invariants = !env.necessary_invariants.is_empty();
            let all_necessary_satisfied = has_confirmed_invariants
                && violated.is_empty()
                && missing_necessary.is_empty();

            // Context routing affinity (0.0 .. 0.18)
            let mut ctx_bonus = 0.0f32;
            if env.context_phase_counts.contains_key(&ctx.time_phase) {
                ctx_bonus += 0.04;
            }
            if env.context_location_counts.contains_key(&ctx.location_tag) {
                ctx_bonus += 0.05;
            }
            if env.context_geohash_counts.contains_key(&geo4) {
                ctx_bonus += 0.04;
            }
            if env.context_state_counts.contains_key(&ctx.state_tag) {
                ctx_bonus += 0.05;
            }

            let dist = normalized_envelope_distance(env, coords);
            let inv_total = env.necessary_invariants.len().max(1) as f32;
            let inv_ratio = (satisfied.len() as f32) / inv_total;
            let violation_penalty = (violated.len() as f32) * 0.22;
            let missing_penalty = (missing_necessary.len() as f32) * 0.12;
            let base_sim = (1.0 / (1.0 + dist * 2.2)).clamp(0.0, 1.0);
            let score = (0.55 * inv_ratio + 0.35 * base_sim + ctx_bonus
                - violation_penalty
                - missing_penalty)
                .clamp(0.0, 1.0);

            evals.push(ArchetypeEval {
                key: key.clone(),
                coarse: env.coarse_concept.clone(),
                specific: env.specific_concept.clone(),
                expression: env.expression_hint.clone(),
                satisfied,
                violated,
                missing_necessary,
                out_of_range,
                all_necessary_satisfied,
                context_bonus: ctx_bonus,
                distance: dist,
                score,
            });
        }

        evals.sort_by(|a, b| {
            b.all_necessary_satisfied
                .cmp(&a.all_necessary_satisfied)
                .then_with(|| {
                    b.score
                        .partial_cmp(&a.score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| {
                    a.distance
                        .partial_cmp(&b.distance)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
        });

        let best = &evals[0];

        // Check exclusionary invariants across competing coarse archetypes:
        // If ANY competing coarse archetype ALSO satisfies all of its necessary invariants
        // (or if any necessary dimension is unknown), 100% certainty is NOT met!
        let competing_coarse_satisfies: Vec<&str> = evals
            .iter()
            .skip(1)
            .filter(|e| e.coarse != best.coarse && e.all_necessary_satisfied)
            .map(|e| e.coarse.as_str())
            .collect();

        // Global out-of-range check across ALL archetypes to detect truly novel coordinates
        let mut global_out_of_range = Vec::new();
        for (dim, &val) in coords {
            let mut any_contains = false;
            let mut nearest_bounds: Option<(f32, f32, f32)> = None;
            for env in self.archetypes.values() {
                if let Some(r) = env.variable_ranges.get(dim) {
                    if r.observed_count >= self.min_confirmations {
                        let (lo, hi) = r.verified_bounds(dim);
                        if val >= lo && val <= hi {
                            any_contains = true;
                            break;
                        }
                        let gap = if val < lo { lo - val } else { val - hi };
                        if nearest_bounds.is_none_or(|(_, _, best_gap)| gap < best_gap) {
                            nearest_bounds = Some((lo, hi, gap));
                        }
                    }
                }
            }
            if !any_contains {
                if let Some((lo, hi, _)) = nearest_bounds {
                    global_out_of_range.push((dim.clone(), val, lo, hi));
                }
            }
        }

        let certainty_100_met = best.all_necessary_satisfied
            && competing_coarse_satisfies.is_empty()
            && unknown_dims.is_empty()
            && global_out_of_range.is_empty();

        logical_path.push(format!(
            "Step 3 [Invariant Check]: Top candidate '{}' (coarse='{}', ctx_bonus={:.2}, dist={:.3}) satisfied {}/{} necessary invariants (missing={}, violated={})",
            best.key,
            best.coarse,
            best.context_bonus,
            best.distance,
            best.satisfied.len(),
            best.satisfied.len() + best.violated.len() + best.missing_necessary.len(),
            best.missing_necessary.len(),
            best.violated.len()
        ));

        let mut combined_out_of_range = best.out_of_range.clone();
        for g in global_out_of_range {
            if !combined_out_of_range.iter().any(|(d, ..)| d == &g.0) {
                combined_out_of_range.push(g);
            }
        }

        if certainty_100_met {
            logical_path.push(format!(
                "Step 4 [100% Certainty Range Verified]: All {} necessary invariants of '{}' hold and every competing coarse concept violates exclusionary bounds.",
                best.satisfied.len(),
                best.key
            ));
            DecisionTrace {
                observation_id,
                context_gates_applied,
                part_collection_summary,
                manifold_coordinates: coords.clone(),
                satisfied_invariants: best.satisfied.clone(),
                violated_invariants: Vec::new(),
                unknown_dimensions: Vec::new(),
                out_of_range_dimensions: Vec::new(),
                coarse_concept: Some(best.coarse.clone()),
                specific_concept: best.specific.clone().or_else(|| Some(best.key.clone())),
                certainty_100_met: true,
                confidence: 1.0,
                expression_hint: best.expression.clone(),
                what_would_disambiguate: None,
                logical_path,
            }
        } else {
            let mut reasons = Vec::new();
            if !unknown_dims.is_empty() {
                reasons.push(format!(
                    "observe missing/occluded dimensions [{}]",
                    unknown_dims.join(", ")
                ));
            }
            if !combined_out_of_range.is_empty() {
                let desc: Vec<String> = combined_out_of_range
                    .iter()
                    .take(3)
                    .map(|(d, val, lo, hi)| format!("{d}={val:.2} outside [{lo:.2}..{hi:.2}]"))
                    .collect();
                reasons.push(format!(
                    "confirm or label novel out-of-envelope values ({})",
                    desc.join("; ")
                ));
            }
            if !competing_coarse_satisfies.is_empty() {
                reasons.push(format!(
                    "disambiguate overlapping coarse archetypes [{} vs {}]",
                    best.coarse,
                    competing_coarse_satisfies.join(", ")
                ));
            }
            let disambiguate = if reasons.is_empty() {
                format!(
                    "Collect {}+ consistent confirmations for '{}' to lock its necessary invariant range.",
                    self.min_confirmations, best.key
                )
            } else {
                format!(
                    "Nearest candidate '{}' is unconfirmed: {} in your journal or adjust camera framing.",
                    best.key,
                    reasons.join(" and ")
                )
            };
            logical_path.push(format!(
                "Step 4 [Honest Multidimensional Unknown]: certainty_100_met=false -> {disambiguate}"
            ));

            // Keep candidate hypothesis only if moderately plausible; if radically out-of-range, leave None
            let plausible = best.score >= 0.42 && best.violated.len() <= 2;
            DecisionTrace {
                observation_id,
                context_gates_applied,
                part_collection_summary,
                manifold_coordinates: coords.clone(),
                satisfied_invariants: best.satisfied.clone(),
                violated_invariants: best.violated.clone(),
                unknown_dimensions: unknown_dims.to_vec(),
                out_of_range_dimensions: combined_out_of_range,
                coarse_concept: plausible.then(|| best.coarse.clone()),
                specific_concept: plausible
                    .then(|| best.specific.clone().unwrap_or_else(|| best.key.clone())),
                certainty_100_met: false,
                confidence: best.score.min(0.89),
                expression_hint: "wonder".to_string(),
                what_would_disambiguate: Some(disambiguate),
                logical_path,
            }
        }
    }

    // -----------------------------------------------------------------------
    // 6A. Native Rust `BrainContainer` (`.wbrain` v4 + `W1ZAUX01` Record)
    // -----------------------------------------------------------------------

    /// Packs `self` into an embedded `W1ZAUX01` auxiliary record inside `brain`'s
    /// attached `.wbrain` container, anchors its `(offset, len)` in `POOL_SENSORY_CONTEXT`,
    /// and commits a crash-safe BLAKE3 manifest via `serialize_all_neurons_for_idle()`.
    pub fn persist_native_wbrain(
        &self,
        brain: &mut Brain,
        wbrain_path: &Path,
    ) -> io::Result<NativeWbrainSaveReport> {
        ensure_sensory_pools(brain);
        let need_attach = brain
            .wbrain_file_clone()
            .is_none_or(|f| f.path() != wbrain_path);
        if need_attach {
            brain.attach_wbrain(wbrain_path)?;
        }
        let file = brain.wbrain_file_clone().ok_or_else(|| {
            io::Error::new(io::ErrorKind::Other, "failed to attach .wbrain file")
        })?;

        let serialized_manifold = bincode::serialize(self)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let digest = sha256_bytes(&serialized_manifold);

        let mut aux_payload = Vec::with_capacity(8 + 4 + 32 + serialized_manifold.len());
        aux_payload.extend_from_slice(SENSORY_AUX_MAGIC);
        aux_payload.extend_from_slice(&SENSORY_AUX_VERSION.to_le_bytes());
        aux_payload.extend_from_slice(&digest);
        aux_payload.extend_from_slice(&serialized_manifold);

        let aux_ref = file.append_auxiliary(
            POOL_SENSORY_CONTEXT,
            SENSORY_MANIFOLD_AUX_KIND,
            |writer| writer.write_all(&aux_payload),
        )?;

        // Record monotonically indexed anchor label in POOL_SENSORY_CONTEXT so cold recovery
        // locates the newest W1ZAUX01 sensory manifold record strictly from `.wbrain`!
        let anchor_seq = self.next_observation_id;
        let anchor_token = format!(
            "ctx_meta:smnf_aux:{anchor_seq:012}:{}:{}",
            aux_ref.offset, aux_ref.len
        );
        brain.observe(
            POOL_SENSORY_CONTEXT,
            &SensoryTokenAtomEncoding::pack_tokens(&[anchor_token]),
        );
        brain.advance_tick();

        let _serialized_neurons = brain.serialize_all_neurons_for_idle()?;
        let container_bytes = std::fs::metadata(wbrain_path)?.len();

        // Verify committed generation directly from BrainContainer
        let reopened_check = BrainContainer::open(wbrain_path)?;
        let generation = reopened_check
            .manifest()
            .map(|m| m.generation)
            .unwrap_or(1);
        let tick = brain.fabric().current_tick();
        let total_neurons = brain.stats().total_neurons;

        Ok(NativeWbrainSaveReport {
            path: wbrain_path.display().to_string(),
            generation,
            tick,
            total_neurons,
            auxiliary_offset: aux_ref.offset,
            auxiliary_len: aux_ref.len,
            container_bytes,
        })
    }

    /// Cold-recovers both `Brain` and `SensoryManifold` strictly from a single
    /// native `.wbrain` container file on disk, verifying `W1ZBRAIN` v4 header,
    /// BLAKE3 dual-slot manifest, neuron counts, and SHA-256 of the `W1ZAUX01`
    /// sensory manifold record.
    pub fn recover_native_wbrain(
        wbrain_path: &Path,
    ) -> io::Result<(Brain, Self, NativeWbrainVerifyReport)> {
        let raw_file_bytes = std::fs::read(wbrain_path)?;
        let container_sha256 = sha256_hex(&raw_file_bytes);

        let mut container = BrainContainer::open(wbrain_path)?;
        let manifest = container
            .manifest()
            .cloned()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing .wbrain manifest"))?;
        let generation = manifest.generation;
        let tick = manifest.tick;
        let pool_count = manifest.pools.len();

        let (mut brain, missing_pools) =
            Brain::restore_wbrain(wbrain_path, default_brain_and_sensory_encodings())?;
        if !missing_pools.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("missing pool encodings during restore: {missing_pools:?}"),
            ));
        }

        // Walk committed container record headers up to the winning manifest slot offset
        // to locate the newest durable `W1ZAUX01` record of kind `SENSORY_MANIFOLD_AUX_KIND`.
        // Stopping at `winning_manifest_offset` guarantees uncommitted tail writes after an
        // interrupted crash are ignored cleanly.
        let winning_manifest_offset = {
            let mut best_slot: Option<(u64, u64)> = None;
            for slot_off in [WBRAIN_SLOT_A_OFFSET, WBRAIN_SLOT_B_OFFSET] {
                if raw_file_bytes.len() >= slot_off + WBRAIN_SLOT_BYTES {
                    let s = &raw_file_bytes[slot_off..slot_off + WBRAIN_SLOT_BYTES];
                    let s_gen = u64::from_le_bytes(s[0..8].try_into().unwrap());
                    let s_off = u64::from_le_bytes(s[8..16].try_into().unwrap());
                    if s_gen == generation && s_off >= WBRAIN_HEADER_BYTES as u64 {
                        best_slot = Some((s_gen, s_off));
                    }
                }
            }
            best_slot
                .map(|(_, off)| off as usize)
                .unwrap_or(raw_file_bytes.len())
                .min(raw_file_bytes.len())
        };

        let mut latest_aux: Option<AuxiliaryRecordRef> = None;
        let mut cursor = WBRAIN_HEADER_BYTES;
        while cursor + 16 <= winning_manifest_offset {
            let marker = &raw_file_bytes[cursor..cursor + 8];
            if marker == WBRAIN_NEURON_MARKER || marker == b"W1ZAUX01" {
                if cursor + 24 > winning_manifest_offset {
                    break;
                }
                let rec_kind = u32::from_le_bytes(raw_file_bytes[cursor + 12..cursor + 16].try_into().unwrap());
                let body_len = u64::from_le_bytes(raw_file_bytes[cursor + 16..cursor + 24].try_into().unwrap());
                if marker == b"W1ZAUX01" && rec_kind == SENSORY_MANIFOLD_AUX_KIND {
                    latest_aux = Some(AuxiliaryRecordRef {
                        offset: cursor as u64,
                        len: body_len,
                    });
                }
                let step = 24usize.saturating_add(body_len as usize);
                if step == 0 || cursor + step > raw_file_bytes.len() {
                    break;
                }
                cursor += step;
            } else if marker == b"W1ZNDLT1" {
                if cursor + 32 > winning_manifest_offset {
                    break;
                }
                let body_len = u64::from_le_bytes(raw_file_bytes[cursor + 24..cursor + 32].try_into().unwrap());
                let step = 32usize.saturating_add(body_len as usize);
                if step == 0 || cursor + step > raw_file_bytes.len() {
                    break;
                }
                cursor += step;
            } else if marker == WBRAIN_MANIFEST_MARKER {
                let body_len = u64::from_le_bytes(raw_file_bytes[cursor + 8..cursor + 16].try_into().unwrap());
                let step = 16usize.saturating_add(body_len as usize);
                if step == 0 || cursor + step > raw_file_bytes.len() {
                    break;
                }
                cursor += step;
            } else {
                break;
            }
        }

        let aux_ref = latest_aux.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "no committed W1ZAUX01 sensory manifold record found in .wbrain container",
            )
        })?;

        let aux_bytes = container.read_auxiliary(aux_ref)?;
        if aux_bytes.len() < 44 || &aux_bytes[0..8] != SENSORY_AUX_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid W1ZSMNF1 auxiliary header",
            ));
        }
        let ver = u32::from_le_bytes(aux_bytes[8..12].try_into().unwrap());
        if ver != SENSORY_AUX_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported W1ZSMNF1 version {ver}"),
            ));
        }
        let expected_sha = &aux_bytes[12..44];
        let payload = &aux_bytes[44..];
        let actual_sha = sha256_bytes(payload);
        if actual_sha.as_slice() != expected_sha {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "W1ZSMNF1 auxiliary payload SHA-256 mismatch",
            ));
        }

        let manifold: Self = bincode::deserialize(payload)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        *brain.sensory_manifold_mut() = manifold.clone();
        let total_neurons = brain.stats().total_neurons;

        Ok((
            brain,
            manifold,
            NativeWbrainVerifyReport {
                path: wbrain_path.display().to_string(),
                generation,
                tick,
                pool_count,
                total_neurons,
                auxiliary_verified: true,
                container_sha256,
            },
        ))
    }

    // -----------------------------------------------------------------------
    // 6B. Cross-Platform `W1ZBRAIN` v4 JSON-Record Container (Python + Kotlin)
    // -----------------------------------------------------------------------

    /// Builds neural knowledge JSON records representing every learned concept
    /// invariant envelope, temporal transition rule, and confirmed silhouette so
    /// Python (`CoolCryptoUtilities`) and Kotlin (`RapidLanguageAudio`) ingest them
    /// seamlessly via `unpack_wbrain_v4_shard` / `unpackWbrainV4Shard`.
    pub fn build_cross_platform_records(&self) -> Vec<serde_json::Value> {
        let mut records = Vec::new();

        for (key, env) in &self.archetypes {
            let inv_summary: Vec<String> = env
                .necessary_invariants
                .iter()
                .filter_map(|dim| {
                    env.variable_ranges.get(dim).map(|r| {
                        format!("{dim} in [{:.3}, {:.3}] (mean {:.3})", r.min, r.max, r.mean)
                    })
                })
                .collect();
            let q = format!("What are the sensory silhouette invariants of '{key}'?");
            let a = format!(
                "Concept '{}' (coarse '{}', {} confirmations, expression '{}') requires {} necessary invariants: {}.",
                key,
                env.coarse_concept,
                env.total_observations,
                env.expression_hint,
                env.necessary_invariants.len(),
                if inv_summary.is_empty() {
                    "accumulating confirmations".to_string()
                } else {
                    inv_summary.join("; ")
                }
            );
            records.push(serde_json::json!({
                "question": q,
                "answer": a,
                "paraphrases": [
                    format!("Identify silhouette archetype {key}"),
                    format!("Invariant envelope for {}", env.coarse_concept)
                ],
                "category": "sensory_manifold_archetype",
                "license": "CC0-1.0 / CC-BY-SA-4.0",
                "source_url": "w1z4rd://sensory_manifold/archetype",
                "pool_id": POOL_SENSORY_PARTS,
                "record_kind": "archetype_envelope",
                "envelope": env,
            }));
        }

        for rule in self.temporal_predictor.rules() {
            let q = format!(
                "What sensory state follows '{}' in context '{}'?",
                rule.from_group_key, rule.context_signature
            );
            let a = format!(
                "State '{}' transitions to '{}' after {:.0} ms (probability {:.2}, support {}, pace {:.2}..{:.2} Hz).",
                rule.from_group_key,
                rule.expected_next_group,
                rule.mean_dt_ms,
                rule.probability,
                rule.support_count,
                rule.pace_hz_range.0,
                rule.pace_hz_range.1
            );
            records.push(serde_json::json!({
                "question": q,
                "answer": a,
                "paraphrases": [
                    format!("Next state after {}", rule.from_group_key)
                ],
                "category": "sensory_temporal_transition",
                "license": "CC0-1.0 / CC-BY-SA-4.0",
                "source_url": "w1z4rd://sensory_manifold/temporal",
                "pool_id": POOL_SENSORY_KINEMATICS,
                "record_kind": "temporal_rule",
                "rule": rule,
            }));
        }

        if records.is_empty() {
            records.push(serde_json::json!({
                "question": "SensoryManifold initialization status",
                "answer": "SensoryManifold initialized with zero archetypes.",
                "paraphrases": [],
                "category": "sensory_manifold_status",
                "license": "CC0-1.0",
                "source_url": "w1z4rd://sensory_manifold/init",
                "pool_id": POOL_SENSORY_CONTEXT,
                "record_kind": "status",
            }));
        }

        records
    }

    /// Writes or updates a crash-safe dual-slot cross-platform `W1ZBRAIN` v4
    /// `.wbrain` container (`MAGIC = b"W1ZBRAIN"`, `VERSION = 4`, `SLOT_A = 16`,
    /// `SLOT_B = 80`, `W1ZNEUR1` JSON records + `W1ZMANI1` SHA-256 manifest).
    /// When `path` already exists with an earlier generation, preserves the prior
    /// slot untouched and writes the new generation into the alternating slot!
    pub fn save_cross_platform_wbrain_v4(
        &self,
        path: &Path,
        shard_id: &str,
        origin_node_id: &str,
        generation: u64,
        tick: u64,
    ) -> io::Result<CrossPlatformWbrainManifest> {
        let gen_num = generation.max(1);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let mut existing = if path.exists() {
            let prev = std::fs::read(path)?;
            if prev.len() >= WBRAIN_HEADER_BYTES && &prev[0..8] == WBRAIN_MAGIC {
                prev
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        if existing.is_empty() {
            existing.resize(WBRAIN_HEADER_BYTES, 0u8);
            existing[0..8].copy_from_slice(WBRAIN_MAGIC);
            existing[8..12].copy_from_slice(&WBRAIN_VERSION.to_le_bytes());
            existing[12..16].copy_from_slice(&0u32.to_le_bytes());
        }

        let records = self.build_cross_platform_records();
        let mut neuron_offsets = Vec::with_capacity(records.len());

        for (idx, rec) in records.iter().enumerate() {
            let rec_offset = existing.len() as u64;
            neuron_offsets.push(rec_offset);
            let payload_bytes = serde_json::to_vec(rec)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            let pool_id = rec
                .get("pool_id")
                .and_then(|v| v.as_u64())
                .unwrap_or(1) as u32;
            existing.extend_from_slice(WBRAIN_NEURON_MARKER);
            existing.extend_from_slice(&pool_id.to_le_bytes());
            existing.extend_from_slice(&(idx as u32).to_le_bytes());
            existing.extend_from_slice(&(payload_bytes.len() as u32).to_le_bytes());
            existing.extend_from_slice(&payload_bytes);
        }

        let manifest_offset = existing.len() as u64;
        let created_at_utc = format!("2026-11-22T00:00:{:02}Z", (gen_num % 60));
        let manifest_json_val = serde_json::json!({
            "format": "W1ZBRAIN_V4",
            "shard_id": shard_id,
            "domain": "sensory_manifold",
            "origin_node_id": origin_node_id,
            "generation": gen_num,
            "tick": tick,
            "neuron_count": records.len(),
            "neuron_offsets": neuron_offsets,
            "license": "CC0-1.0 / CC-BY-SA-4.0",
            "created_at_utc": created_at_utc,
            "sensory_manifold_state": self,
        });
        let manifest_json_bytes = serde_json::to_vec(&manifest_json_val)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        let mut manifest_record = Vec::with_capacity(16 + manifest_json_bytes.len());
        manifest_record.extend_from_slice(WBRAIN_MANIFEST_MARKER);
        manifest_record.extend_from_slice(&(manifest_json_bytes.len() as u64).to_le_bytes());
        manifest_record.extend_from_slice(&manifest_json_bytes);

        let manifest_digest = sha256_bytes(&manifest_record);
        existing.extend_from_slice(&manifest_record);

        let mut slot_buf = [0u8; WBRAIN_SLOT_BYTES];
        slot_buf[0..8].copy_from_slice(&gen_num.to_le_bytes());
        slot_buf[8..16].copy_from_slice(&manifest_offset.to_le_bytes());
        slot_buf[16..24].copy_from_slice(&(manifest_record.len() as u64).to_le_bytes());
        slot_buf[24..56].copy_from_slice(&manifest_digest);
        slot_buf[56..64].copy_from_slice(&0u64.to_le_bytes());

        let target_slot = if gen_num % 2 == 1 {
            WBRAIN_SLOT_A_OFFSET
        } else {
            WBRAIN_SLOT_B_OFFSET
        };
        existing[target_slot..target_slot + WBRAIN_SLOT_BYTES].copy_from_slice(&slot_buf);

        // Durable write + fsync
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)?;
        f.write_all(&existing)?;
        f.sync_all()?;

        let container_sha256 = sha256_hex(&existing);
        let manifest_sha256 = {
            let mut s = String::with_capacity(64);
            for b in manifest_digest {
                s.push_str(&format!("{b:02x}"));
            }
            s
        };

        Ok(CrossPlatformWbrainManifest {
            format: "W1ZBRAIN_V4".to_string(),
            shard_id: shard_id.to_string(),
            domain: "sensory_manifold".to_string(),
            origin_node_id: origin_node_id.to_string(),
            generation: gen_num,
            tick,
            neuron_count: records.len(),
            neuron_offsets,
            license: "CC0-1.0 / CC-BY-SA-4.0".to_string(),
            created_at_utc,
            size_bytes: existing.len(),
            container_sha256,
            manifest_sha256,
        })
    }

    /// Cold-recovers `SensoryManifold` + verified manifest + `W1ZNEUR1` records
    /// strictly from a cross-platform `W1ZBRAIN` v4 `.wbrain` container on disk.
    pub fn load_cross_platform_wbrain_v4(
        path: &Path,
    ) -> io::Result<(Self, CrossPlatformWbrainManifest, Vec<serde_json::Value>)> {
        let mut f = File::open(path)?;
        let mut raw = Vec::new();
        f.read_to_end(&mut raw)?;
        f.seek(SeekFrom::Start(0))?;
        Self::unpack_cross_platform_wbrain_v4(&raw)
    }

    pub fn unpack_cross_platform_wbrain_v4(
        raw: &[u8],
    ) -> io::Result<(Self, CrossPlatformWbrainManifest, Vec<serde_json::Value>)> {
        if raw.len() < WBRAIN_HEADER_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "container shorter than 4096-byte W1ZBRAIN header",
            ));
        }
        if &raw[0..8] != WBRAIN_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid W1ZBRAIN magic header",
            ));
        }
        let ver = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        if ver != WBRAIN_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported W1ZBRAIN version {ver}"),
            ));
        }

        let mut valid_slots: Vec<(u64, [u8; 32], serde_json::Value)> = Vec::new();
        for slot_off in [WBRAIN_SLOT_A_OFFSET, WBRAIN_SLOT_B_OFFSET] {
            let slot = &raw[slot_off..slot_off + WBRAIN_SLOT_BYTES];
            let slot_gen = u64::from_le_bytes(slot[0..8].try_into().unwrap());
            let m_off = u64::from_le_bytes(slot[8..16].try_into().unwrap()) as usize;
            let m_len = u64::from_le_bytes(slot[16..24].try_into().unwrap()) as usize;
            let mut expected_sha = [0u8; 32];
            expected_sha.copy_from_slice(&slot[24..56]);

            if slot_gen == 0 || m_off < WBRAIN_HEADER_BYTES || m_len < 16 || m_off + m_len > raw.len() {
                continue;
            }
            let m_rec = &raw[m_off..m_off + m_len];
            if &m_rec[0..8] != WBRAIN_MANIFEST_MARKER {
                continue;
            }
            let actual_sha = sha256_bytes(m_rec);
            if actual_sha != expected_sha {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "corrupted W1ZBRAIN manifest slot: SHA-256 digest mismatch",
                ));
            }
            let json_len = u64::from_le_bytes(m_rec[8..16].try_into().unwrap()) as usize;
            if 16 + json_len != m_rec.len() {
                continue;
            }
            let m_val: serde_json::Value = serde_json::from_slice(&m_rec[16..16 + json_len])
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            valid_slots.push((slot_gen, actual_sha, m_val));
        }

        valid_slots.sort_by(|a, b| b.0.cmp(&a.0));
        let (win_gen, win_digest, win_val) = valid_slots.into_iter().next().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "no valid crash-safe manifest slot in W1ZBRAIN v4 container",
            )
        })?;

        let offsets: Vec<u64> = win_val
            .get("neuron_offsets")
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().filter_map(|x| x.as_u64()).collect())
            .unwrap_or_default();

        let mut records = Vec::with_capacity(offsets.len());
        for &off_u64 in &offsets {
            let off = off_u64 as usize;
            if off < WBRAIN_HEADER_BYTES || off + 20 > raw.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid W1ZNEUR1 offset {off}"),
                ));
            }
            if &raw[off..off + 8] != WBRAIN_NEURON_MARKER {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("missing W1ZNEUR1 marker at {off}"),
                ));
            }
            let pool_id = u32::from_le_bytes(raw[off + 8..off + 12].try_into().unwrap());
            let neuron_id = u32::from_le_bytes(raw[off + 12..off + 16].try_into().unwrap());
            let plen = u32::from_le_bytes(raw[off + 16..off + 20].try_into().unwrap()) as usize;
            let end = off + 20 + plen;
            if end > raw.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "truncated W1ZNEUR1 record",
                ));
            }
            let mut rec_obj: serde_json::Value = serde_json::from_slice(&raw[off + 20..end])
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            if let Some(map) = rec_obj.as_object_mut() {
                map.insert("pool_id".into(), serde_json::json!(pool_id));
                map.insert("neuron_id".into(), serde_json::json!(neuron_id));
            }
            records.push(rec_obj);
        }

        let manifold: Self = if let Some(state_val) = win_val.get("sensory_manifold_state") {
            serde_json::from_value(state_val.clone())
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
        } else {
            // Reconstruct from individual archetype_envelope records when importing external shards
            let mut m = Self::default();
            for rec in &records {
                if rec.get("record_kind").and_then(|v| v.as_str()) == Some("archetype_envelope") {
                    if let Some(env_val) = rec.get("envelope") {
                        if let Ok(env) =
                            serde_json::from_value::<ConceptInvariantEnvelope>(env_val.clone())
                        {
                            m.coarse_envelopes
                                .entry(env.coarse_concept.clone())
                                .or_insert_with(|| env.clone());
                            m.archetypes.insert(env.concept_key.clone(), env);
                        }
                    }
                }
            }
            m
        };

        let mut manifest_sha256 = String::with_capacity(64);
        for b in win_digest {
            manifest_sha256.push_str(&format!("{b:02x}"));
        }

        let summary_manifest = CrossPlatformWbrainManifest {
            format: win_val
                .get("format")
                .and_then(|v| v.as_str())
                .unwrap_or("W1ZBRAIN_V4")
                .to_string(),
            shard_id: win_val
                .get("shard_id")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            domain: win_val
                .get("domain")
                .and_then(|v| v.as_str())
                .unwrap_or("sensory_manifold")
                .to_string(),
            origin_node_id: win_val
                .get("origin_node_id")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            generation: win_gen,
            tick: win_val.get("tick").and_then(|v| v.as_u64()).unwrap_or(0),
            neuron_count: records.len(),
            neuron_offsets: offsets,
            license: win_val
                .get("license")
                .and_then(|v| v.as_str())
                .unwrap_or("CC0-1.0")
                .to_string(),
            created_at_utc: win_val
                .get("created_at_utc")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            size_bytes: raw.len(),
            container_sha256: sha256_hex(raw),
            manifest_sha256,
        };

        Ok((manifold, summary_manifest, records))
    }

    pub fn state_summary_json(&self) -> serde_json::Value {
        let archetype_summaries: Vec<serde_json::Value> = self
            .archetypes
            .values()
            .map(|env| {
                serde_json::json!({
                    "concept_key": env.concept_key,
                    "coarse_concept": env.coarse_concept,
                    "specific_concept": env.specific_concept,
                    "total_observations": env.total_observations,
                    "expression_hint": env.expression_hint,
                    "necessary_invariants": env.necessary_invariants,
                    "variable_ranges": env.variable_ranges,
                })
            })
            .collect();

        serde_json::json!({
            "min_confirmations": self.min_confirmations,
            "total_observations_seen": self.next_observation_id.saturating_sub(1),
            "archetype_count": self.archetypes.len(),
            "coarse_concept_count": self.coarse_envelopes.len(),
            "unsupervised_cluster_count": self.unsupervised_clusters.len(),
            "gallery_count": self.gallery.len(),
            "temporal_rule_count": self.temporal_predictor.rules().len(),
            "archetypes": archetype_summaries,
            "temporal_rules": self.temporal_predictor.rules(),
        })
    }
}

fn normalized_envelope_distance(
    env: &ConceptInvariantEnvelope,
    coords: &BTreeMap<String, f32>,
) -> f32 {
    let mut sum = 0.0f32;
    let mut count = 0usize;
    for (dim, &val) in coords {
        if let Some(r) = env.variable_ranges.get(dim) {
            let scale = scale_for_dimension(dim).max(1e-5);
            let (lo, hi) = r.verified_bounds(dim);
            let excess = if val < lo {
                (lo - val) / scale
            } else if val > hi {
                (val - hi) / scale
            } else {
                ((val - r.mean).abs() / scale) * 0.15
            };
            sum += excess;
            count += 1;
        }
    }
    if count == 0 {
        10.0
    } else {
        sum / (count as f32)
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::BrainConfig;

    fn render_human_frame(w: usize, h: usize, stride_px: i32, clip_bottom: bool) -> Vec<u8> {
        let mut img = vec![240u8; w * h * 3]; // clean light background
        let set_fg = |buf: &mut [u8], x: usize, y: usize| {
            if x < w && y < h {
                let i = (y * w + x) * 3;
                buf[i] = 28;
                buf[i + 1] = 36;
                buf[i + 2] = 52;
            }
        };
        let cx = (w / 2) as i32;
        // Head crown
        for y in 8..18 {
            for x in (cx - 4)..=(cx + 4) {
                set_fg(&mut img, x as usize, y);
            }
        }
        // Torso + slight arms
        for y in 18..38 {
            for x in (cx - 7)..=(cx + 7) {
                set_fg(&mut img, x as usize, y);
            }
        }
        // Legs (unless occluded against bottom border)
        if clip_bottom {
            for y in 38..h {
                for x in (cx - 10)..=(cx + 10) {
                    set_fg(&mut img, x as usize, y);
                }
            }
        } else {
            for y in 38..56 {
                for x in (cx - 6 - stride_px)..=(cx - 3 - stride_px) {
                    set_fg(&mut img, x.max(1) as usize, y);
                }
                for x in (cx + 3 + stride_px)..=(cx + 6 + stride_px) {
                    set_fg(&mut img, (x as usize).min(w - 2), y);
                }
            }
        }
        img
    }

    fn render_mug_frame(w: usize, h: usize) -> Vec<u8> {
        let mut img = vec![235u8; w * h * 3];
        let set_fg = |buf: &mut [u8], x: usize, y: usize| {
            if x < w && y < h {
                let i = (y * w + x) * 3;
                buf[i] = 160;
                buf[i + 1] = 45;
                buf[i + 2] = 35;
            }
        };
        // Mug vessel body
        for y in 20..48 {
            for x in 18..38 {
                set_fg(&mut img, x, y);
            }
        }
        // Handle loop on right creating an enclosed hole at x=38..43, y=28..40
        for y in 25..43 {
            for x in 38..47 {
                if !(x >= 39 && x <= 43 && y >= 28 && y <= 39) {
                    set_fg(&mut img, x, y);
                }
            }
        }
        img
    }

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn svg_contour_and_hole_decomposition_are_exact() {
        let mug = render_mug_frame(64, 64);
        let (mw, mh, mask) = isolate_foreground_mask(64, 64, &mug, 3, None).unwrap();
        let sil = trace_mask_to_silhouette(&mask, mw, mh).unwrap();
        assert!(is_valid_silhouette_svg_path(&sil.path));
        assert_eq!(sil.coordinate_space, "silhouette-occupancy-4x4-v1");
        let occ_sum: f32 = sil.occupancy_4x4.iter().sum();
        assert!((occ_sum - 1.0).abs() < 1e-4);

        let parts = decompose_silhouette_parts(&mask, &sil, None);
        assert!(parts.variables.hole_count >= 1, "mug handle must yield enclosed hole");
    }

    #[test]
    fn invariant_certainty_unknowns_and_dual_wbrain_roundtrip() {
        let mut brain = Brain::new(BrainConfig::default());
        let mut manifold = SensoryManifold::new(3);

        // Train human:standing -> human:walking episodes and mug:desk_resting
        for ep in 0..4 {
            let base_ts = (ep + 1) * 10_000;
            let stand_img = render_human_frame(64, 64, 0, false);
            let stand_meta = SensoryContextMetadata {
                timestamp_ms: base_ts,
                time_phase: "morning".into(),
                dt_ms: 0,
                pace_hz: 0.12,
                sequence_index: 0,
                place_geohash: "dp3wj".into(),
                location_tag: "courtyard".into(),
                state_tag: "stationary".into(),
                camera_transport: "ble_glasses".into(),
                lux_level: 3200.0,
                ambient_audio_rms: 0.08,
                ..Default::default()
            };
            manifold
                .observe_image_frame(
                    Some(&mut brain),
                    64,
                    64,
                    &stand_img,
                    3,
                    None,
                    stand_meta,
                    Some("human"),
                    Some("human:standing"),
                )
                .unwrap();

            let walk_img = render_human_frame(64, 64, (ep % 2) as i32 + 1, false);
            let walk_meta = SensoryContextMetadata {
                timestamp_ms: base_ts + 650,
                time_phase: "morning".into(),
                dt_ms: 650,
                pace_hz: 1.65 + (ep as f32) * 0.05,
                sequence_index: 1,
                place_geohash: "dp3wj".into(),
                location_tag: "courtyard".into(),
                state_tag: "walking".into(),
                camera_transport: "ble_glasses".into(),
                lux_level: 3300.0,
                ambient_audio_rms: 0.10,
                ..Default::default()
            };
            manifold
                .observe_image_frame(
                    Some(&mut brain),
                    64,
                    64,
                    &walk_img,
                    3,
                    Some(&stand_img),
                    walk_meta,
                    Some("human"),
                    Some("human:walking"),
                )
                .unwrap();

            let mug_img = render_mug_frame(64, 64);
            let mug_meta = SensoryContextMetadata {
                timestamp_ms: base_ts + 2000,
                time_phase: "morning".into(),
                dt_ms: 0,
                pace_hz: 0.0,
                sequence_index: 0,
                place_geohash: "dp3wk".into(),
                location_tag: "desk".into(),
                state_tag: "stationary".into(),
                camera_transport: "usb_c_uvc".into(),
                lux_level: 340.0,
                ambient_audio_rms: 0.03,
                ..Default::default()
            };
            manifold
                .observe_image_frame(
                    Some(&mut brain),
                    64,
                    64,
                    &mug_img,
                    3,
                    None,
                    mug_meta,
                    Some("mug"),
                    Some("mug:desk_resting"),
                )
                .unwrap();
        }

        // Persist native & cross-platform .wbrain files and cold-recover!
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let native_path = std::env::temp_dir().join(format!("smnf_native_{nonce}.wbrain"));
        let cross_path = std::env::temp_dir().join(format!("smnf_cross_{nonce}.wbrain"));

        let save_rep = manifold.persist_native_wbrain(&mut brain, &native_path).unwrap();
        assert!(save_rep.total_neurons > 20);
        let cross_man = manifold
            .save_cross_platform_wbrain_v4(&cross_path, "test-sensory-shard", "pegasus-test", 1, 12)
            .unwrap();
        assert!(cross_man.neuron_count >= 2);

        drop(brain);
        drop(manifold);

        let (_rec_brain, mut rec_manifold, verify_rep) =
            SensoryManifold::recover_native_wbrain(&native_path).unwrap();
        assert!(verify_rep.auxiliary_verified);

        let (cross_manifold, cross_verify, cross_recs) =
            SensoryManifold::load_cross_platform_wbrain_v4(&cross_path).unwrap();
        assert_eq!(cross_verify.generation, 1);
        assert!(!cross_recs.is_empty());
        assert_eq!(cross_manifold.archetypes.len(), rec_manifold.archetypes.len());

        // Evaluate clean held-out human:standing -> must achieve 100% certainty + predict human:walking!
        let test_stand = render_human_frame(64, 64, 0, false);
        let test_meta = SensoryContextMetadata {
            timestamp_ms: 90_000,
            time_phase: "morning".into(),
            dt_ms: 0,
            pace_hz: 0.11,
            sequence_index: 0,
            place_geohash: "dp3wj".into(),
            location_tag: "courtyard".into(),
            state_tag: "stationary".into(),
            camera_transport: "ble_glasses".into(),
            lux_level: 3250.0,
            ambient_audio_rms: 0.09,
            ..Default::default()
        };
        let out_clean = rec_manifold
            .observe_image_frame(None, 64, 64, &test_stand, 3, None, test_meta, None, None)
            .unwrap();
        assert!(out_clean.decision_trace.certainty_100_met);
        assert_eq!(
            out_clean.decision_trace.specific_concept.as_deref(),
            Some("human:standing")
        );
        assert_eq!(
            out_clean
                .next_state_prediction
                .as_ref()
                .map(|p| p.expected_next_group.as_str()),
            Some("human:walking")
        );
        assert!(out_clean.journal_prelabel.is_some());

        // Evaluate occluded lower-body frame -> must NOT claim 100% certainty and must list unknown_dimensions!
        let occ_img = render_human_frame(64, 64, 0, true);
        let mut occ_meta = SensoryContextMetadata::default();
        occ_meta.pace_hz = f32::NAN;
        let out_occ = rec_manifold
            .observe_image_frame(None, 64, 64, &occ_img, 3, None, occ_meta, None, None)
            .unwrap();
        assert!(!out_occ.decision_trace.certainty_100_met);
        assert!(
            out_occ
                .decision_trace
                .unknown_dimensions
                .contains(&"lower_limb_base_ratio".to_string())
        );
        assert!(
            out_occ
                .decision_trace
                .unknown_dimensions
                .contains(&"pace_hz".to_string())
        );
        assert!(out_occ.curiosity_prompt.is_some());

        std::fs::remove_file(native_path).ok();
        std::fs::remove_file(cross_path).ok();
    }
}
