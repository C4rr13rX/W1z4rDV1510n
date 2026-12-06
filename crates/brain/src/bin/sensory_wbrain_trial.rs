//! Multi-generation SensoryManifold + `.wbrain` v4 Training, Crash/Cold-Recovery,
//! Invariant-Certainty, Multidimensional-Unknown & Spatio-Temporal Verification Trial.
//!
//! Synthesizes 72+ realistic pixel silhouette frames across 3 incremental generations:
//! - Gen 1: Humans (`human:standing` -> `human:walking`, `human:seated_conversation`) +
//!          Everyday Objects (`mug:desk_resting` with handle hole `hole_count >= 1`)
//! - Gen 2: Cold-restores Gen 1 `.wbrain`, trains Birds (`bird:perched` -> `bird:flapping_flight`)
//! - Gen 3: Cold-restores Gen 2 `.wbrain`, trains Vehicles (`vehicle:parked` -> `vehicle:approaching`)
//!          + additional cross-context confirmations
//!
//! Writes both native Rust `BrainContainer` (`.wbrain` v4 + `W1ZAUX01`) and cross-platform
//! `W1ZBRAIN` v4 JSON-record shards for each generation (`gen1_*`, `gen2_*`, `gen3_*`, plus
//! canonical `native_sensory.wbrain` & `cross_sensory_v4.wbrain`), drops all in-memory state,
//! cold-opens strictly from disk, verifies held-out archetypes, temporal predictions, pace
//! anomalies, and occluded/novel multidimensional unknowns, and emits `verification_report.json`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use w1z4rd_brain::{
    Brain, BrainConfig, SensoryContextMetadata, SensoryManifold, SILHOUETTE_COORDINATE_SPACE,
    is_valid_silhouette_svg_path,
};

const W: usize = 96;
const H: usize = 96;

fn blank_bg(r: u8, g: u8, b: u8, jitter_seed: u32) -> Vec<u8> {
    let mut buf = vec![0u8; W * H * 3];
    for y in 0..H {
        for x in 0..W {
            let idx = (y * W + x) * 3;
            let n = (((x as u32 * 17 + y as u32 * 31 + jitter_seed * 13) % 5) as i16) - 2;
            buf[idx] = (r as i16 + n).clamp(0, 255) as u8;
            buf[idx + 1] = (g as i16 + n).clamp(0, 255) as u8;
            buf[idx + 2] = (b as i16 + n).clamp(0, 255) as u8;
        }
    }
    buf
}

fn fill_rect(buf: &mut [u8], x0: i32, y0: i32, x1: i32, y1: i32, color: [u8; 3]) {
    for y in y0.max(0)..=y1.min(H as i32 - 1) {
        for x in x0.max(0)..=x1.min(W as i32 - 1) {
            let i = (y as usize * W + x as usize) * 3;
            buf[i] = color[0];
            buf[i + 1] = color[1];
            buf[i + 2] = color[2];
        }
    }
}

fn fill_ellipse(buf: &mut [u8], cx: f32, cy: f32, rx: f32, ry: f32, color: [u8; 3]) {
    let x0 = (cx - rx - 1.0).floor().max(0.0) as usize;
    let x1 = (cx + rx + 1.0).ceil().min((W - 1) as f32) as usize;
    let y0 = (cy - ry - 1.0).floor().max(0.0) as usize;
    let y1 = (cy + ry + 1.0).ceil().min((H - 1) as f32) as usize;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let dx = (x as f32 - cx) / rx.max(0.5);
            let dy = (y as f32 - cy) / ry.max(0.5);
            if dx * dx + dy * dy <= 1.0 {
                let i = (y * W + x) * 3;
                buf[i] = color[0];
                buf[i + 1] = color[1];
                buf[i + 2] = color[2];
            }
        }
    }
}

/// Human standing: vertical bilateral silhouette with distinct head crown, torso core, and two close leg supports.
fn synth_human_standing(seed: u32) -> Vec<u8> {
    let mut img = blank_bg(236, 240, 244, seed);
    let fg = [32, 42, 58];
    let shift = ((seed % 3) as i32) - 1;
    let cx = 48 + shift;
    // Head crown
    fill_ellipse(&mut img, cx as f32, 18.0, 5.5, 6.5, fg);
    // Neck + Torso + tucked arms
    fill_rect(&mut img, cx - 2, 24, cx + 2, 27, fg);
    fill_rect(&mut img, cx - 9, 27, cx + 9, 56, fg);
    // Two distinct leg supports
    fill_rect(&mut img, cx - 7, 57, cx - 3, 84, fg);
    fill_rect(&mut img, cx + 3, 57, cx + 7, 84, fg);
    img
}

/// Human walking: wider leg stride + swinging arm separation, higher perimeter complexity.
fn synth_human_walking(seed: u32) -> Vec<u8> {
    let mut img = blank_bg(234, 239, 245, seed);
    let fg = [28, 38, 54];
    let shift = ((seed % 3) as i32) - 1;
    let cx = 48 + shift;
    let stride = 4 + (seed % 2) as i32;
    fill_ellipse(&mut img, cx as f32, 18.0, 5.5, 6.5, fg);
    fill_rect(&mut img, cx - 2, 24, cx + 2, 27, fg);
    // Torso + swinging arms
    fill_rect(&mut img, cx - 8, 27, cx + 8, 55, fg);
    fill_rect(&mut img, cx - 13, 30, cx - 9, 47, fg);
    fill_rect(&mut img, cx + 9, 30, cx + 13, 47, fg);
    // Striding legs
    fill_rect(&mut img, cx - 6 - stride, 56, cx - 2 - stride, 84, fg);
    fill_rect(&mut img, cx + 2 + stride, 56, cx + 6 + stride, 84, fg);
    img
}

/// Human seated conversation: compact upper-to-mid vertical aspect (~1.55..1.80) with single merged chair/base block.
fn synth_human_seated(seed: u32) -> Vec<u8> {
    let mut img = blank_bg(238, 232, 224, seed);
    let fg = [46, 38, 52];
    let shift = ((seed % 3) as i32) - 1;
    let cx = 48 + shift;
    fill_ellipse(&mut img, cx as f32, 24.0, 6.0, 6.5, fg);
    fill_rect(&mut img, cx - 3, 30, cx + 3, 33, fg);
    // Seated torso + gesturing forearms
    fill_rect(&mut img, cx - 12, 33, cx + 12, 56, fg);
    // Seated lap + single pedestal base
    fill_rect(&mut img, cx - 15, 56, cx + 15, 66, fg);
    fill_rect(&mut img, cx - 10, 66, cx + 10, 76, fg);
    img
}

/// Bird perched: compact upright teardrop avian body (`aspect ~ 1.15..1.35`, `solidity ~ 0.44..0.55`, 1 perch tail/foot lobe).
fn synth_bird_perched(seed: u32) -> Vec<u8> {
    let mut img = blank_bg(226, 238, 246, seed);
    let fg = [38, 55, 48];
    let cx = 48.0 + (((seed % 3) as f32) - 1.0);
    // Head + beak
    fill_ellipse(&mut img, cx, 31.0, 4.5, 4.5, fg);
    fill_rect(&mut img, cx as i32 + 4, 30, cx as i32 + 7, 32, fg);
    // Compact folded-wing avian body
    fill_ellipse(&mut img, cx, 44.0, 10.5, 11.5, fg);
    // Narrow single tail/perch support
    fill_rect(&mut img, cx as i32 - 3, 55, cx as i32 + 3, 64, fg);
    img
}

/// Bird flapping flight: wide outstretched bilateral wings (`wingspan > 0.48`, low `solidity ~ 0.25..0.40`, `pace 5.5..8.8 Hz`).
fn synth_bird_flapping(seed: u32) -> Vec<u8> {
    let mut img = blank_bg(224, 236, 248, seed);
    let fg = [30, 48, 44];
    let cx = 48;
    let wing_tip_y = if seed % 2 == 0 { 34 } else { 37 };
    // Slender avian central body + head + tail
    fill_ellipse(&mut img, cx as f32, 41.0, 4.0, 3.5, fg);
    fill_ellipse(&mut img, cx as f32, 48.0, 6.0, 7.5, fg);
    fill_rect(&mut img, cx - 3, 55, cx + 3, 62, fg);
    // Wide outstretched left & right wings leaving open bounding-box corners
    for dx in 6..=32 {
        let wy = 46 - ((dx - 6) * (46 - wing_tip_y)) / 26;
        fill_rect(&mut img, cx - dx, wy, cx - dx, wy + 5, fg);
        fill_rect(&mut img, cx + dx, wy, cx + dx, wy + 5, fg);
    }
    img
}

/// Vehicle (parked or approaching): wide low-aspect horizontal chassis (`aspect ~ 0.46..0.58`, high `solidity ~ 0.68..0.82`, 2 wheel lobes).
fn synth_vehicle(seed: u32, scale_bump: i32) -> Vec<u8> {
    let mut img = blank_bg(230, 232, 235, seed);
    let fg = [45, 52, 68];
    let cx = 48;
    let hw = 28 + scale_bump;
    // Cabin roof + wide lower chassis
    fill_rect(&mut img, cx - (hw - 9), 38, cx + (hw - 9), 47, fg);
    fill_rect(&mut img, cx - hw, 47, cx + hw, 61, fg);
    // Two wheel arches at bottom
    fill_ellipse(&mut img, (cx - hw + 11) as f32, 62.0, 6.5, 5.5, fg);
    fill_ellipse(&mut img, (cx + hw - 11) as f32, 62.0, 6.5, 5.5, fg);
    img
}

/// Mug resting on desk: vessel body with unmistakable enclosed handle hole (`hole_count >= 1`).
fn synth_mug(seed: u32) -> Vec<u8> {
    let mut img = blank_bg(242, 239, 232, seed);
    let bg = [242, 239, 232];
    let fg = [156, 52, 40];
    let shift = ((seed % 2) as i32) - 1;
    let x0 = 28 + shift;
    // Ceramic cylinder body
    fill_rect(&mut img, x0, 30, x0 + 28, 66, fg);
    // Handle outer loop
    fill_rect(&mut img, x0 + 29, 36, x0 + 41, 59, fg);
    // Enclosed handle hole matching background cleanly
    fill_rect(&mut img, x0 + 31, 40, x0 + 37, 55, bg);
    img
}

/// Occluded silhouette: upper body flush-cut at bottom frame border (`y == H - 1`) so lower limbs are missing!
fn synth_occluded_upper_human() -> Vec<u8> {
    let mut img = blank_bg(236, 240, 244, 7);
    let fg = [32, 42, 58];
    fill_ellipse(&mut img, 48.0, 36.0, 9.5, 11.0, fg);
    fill_rect(&mut img, 44, 47, 52, 53, fg);
    fill_rect(&mut img, 30, 53, 66, 95, fg);
    img
}

/// Novel nighttime high-frequency multi-pronged object outside every known envelope.
fn synth_novel_night_object() -> Vec<u8> {
    let mut img = blank_bg(18, 20, 26, 11);
    let fg = [220, 235, 250];
    // Asymmetric multi-hole / star-ring structure with 3 holes
    fill_rect(&mut img, 22, 22, 74, 74, fg);
    fill_rect(&mut img, 28, 28, 40, 40, [18, 20, 26]);
    fill_rect(&mut img, 54, 28, 66, 40, [18, 20, 26]);
    fill_rect(&mut img, 40, 52, 54, 66, [18, 20, 26]);
    img
}

fn parse_args() -> (PathBuf, String) {
    let mut out_dir = PathBuf::from("data/sensory_manifold_verified");
    let mut node_id = std::env::var("COMPUTERNAME")
        .unwrap_or_else(|_| "w1z4rd-sensory-node".to_string())
        .to_ascii_lowercase();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--out-dir" && i + 1 < args.len() {
            out_dir = PathBuf::from(&args[i + 1]);
            i += 2;
        } else if args[i] == "--node-id" && i + 1 < args.len() {
            node_id = args[i + 1].clone();
            i += 2;
        } else {
            i += 1;
        }
    }
    (out_dir, node_id)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (out_dir, node_id) = parse_args();
    std::fs::create_dir_all(&out_dir)?;

    let canonical_native = out_dir.join("native_sensory.wbrain");
    let canonical_cross = out_dir.join("cross_sensory_v4.wbrain");
    // Ensure a clean start in the output directory for reproducible 3-generation progression
    for stale in [
        &canonical_native,
        &canonical_cross,
        &out_dir.join("gen1_native_sensory.wbrain"),
        &out_dir.join("gen2_native_sensory.wbrain"),
        &out_dir.join("gen3_native_sensory.wbrain"),
        &out_dir.join("gen1_cross_sensory_v4.wbrain"),
        &out_dir.join("gen2_cross_sensory_v4.wbrain"),
        &out_dir.join("gen3_cross_sensory_v4.wbrain"),
    ] {
        let _ = std::fs::remove_file(stale);
    }

    let mut generation_summaries = Vec::new();
    let mut total_frames_trained = 0usize;

    // =========================================================================
    // GENERATION 1: Humans (standing -> walking, seated_conversation) + Mug
    // =========================================================================
    {
        let mut cfg = BrainConfig::default();
        cfg.binding_emergence_threshold = 3;
        let mut brain = Brain::new(cfg);
        let mut manifold = SensoryManifold::new(4);

        // 5 multi-step episodes of human:standing (2 frames) -> human:walking (2 frames) = 20 frames
        for ep in 0..5u64 {
            let t0 = 1_700_000_000_000 + ep * 20_000;
            let s0 = synth_human_standing(ep as u32);
            manifold.observe_image_frame(
                Some(&mut brain),
                W,
                H,
                &s0,
                3,
                None,
                SensoryContextMetadata {
                    timestamp_ms: t0,
                    time_phase: "morning".into(),
                    dt_ms: 0,
                    pace_hz: 0.10 + (ep as f32) * 0.01,
                    sequence_index: 0,
                    place_geohash: "dp3wj8".into(),
                    location_tag: "courtyard_walkway".into(),
                    state_tag: "stationary".into(),
                    camera_transport: "ble_glasses".into(),
                    lux_level: 3800.0 + (ep as f32) * 90.0,
                    ambient_audio_rms: 0.07,
                    ..Default::default()
                },
                Some("human"),
                Some("human:standing"),
            )?;
            total_frames_trained += 1;

            let w0 = synth_human_walking(ep as u32);
            manifold.observe_image_frame(
                Some(&mut brain),
                W,
                H,
                &w0,
                3,
                Some(&s0),
                SensoryContextMetadata {
                    timestamp_ms: t0 + 620,
                    time_phase: "morning".into(),
                    dt_ms: 620,
                    pace_hz: 1.55 + (ep as f32) * 0.08,
                    sequence_index: 1,
                    place_geohash: "dp3wj8".into(),
                    location_tag: "courtyard_walkway".into(),
                    state_tag: "walking".into(),
                    camera_transport: "ble_glasses".into(),
                    lux_level: 3900.0 + (ep as f32) * 80.0,
                    ambient_audio_rms: 0.11,
                    ..Default::default()
                },
                Some("human"),
                Some("human:walking"),
            )?;
            total_frames_trained += 1;
        }

        // 5 episodes of human:seated_conversation + 5 episodes of mug:desk_resting = 10 frames (Gen 1 total = 20 frames)
        for ep in 0..5u64 {
            let t0 = 1_700_000_200_000 + ep * 15_000;
            let seat = synth_human_seated(ep as u32);
            manifold.observe_image_frame(
                Some(&mut brain),
                W,
                H,
                &seat,
                3,
                None,
                SensoryContextMetadata {
                    timestamp_ms: t0,
                    time_phase: "afternoon".into(),
                    dt_ms: 0,
                    pace_hz: 0.30 + (ep as f32) * 0.03,
                    sequence_index: 0,
                    place_geohash: "dp3wk2".into(),
                    location_tag: "studio_lounge".into(),
                    state_tag: "seated".into(),
                    camera_transport: "ble_necklace".into(),
                    lux_level: 320.0 + (ep as f32) * 15.0,
                    ambient_audio_rms: 0.22 + (ep as f32) * 0.02,
                    ..Default::default()
                },
                Some("human"),
                Some("human:seated_conversation"),
            )?;
            total_frames_trained += 1;

            let mug = synth_mug(ep as u32);
            manifold.observe_image_frame(
                Some(&mut brain),
                W,
                H,
                &mug,
                3,
                None,
                SensoryContextMetadata {
                    timestamp_ms: t0 + 3000,
                    time_phase: "afternoon".into(),
                    dt_ms: 0,
                    pace_hz: 0.01,
                    sequence_index: 0,
                    place_geohash: "dp3wk2".into(),
                    location_tag: "desk_surface".into(),
                    state_tag: "stationary".into(),
                    camera_transport: "usb_c_uvc".into(),
                    lux_level: 290.0 + (ep as f32) * 12.0,
                    ambient_audio_rms: 0.04,
                    ..Default::default()
                },
                Some("mug"),
                Some("mug:desk_resting"),
            )?;
            total_frames_trained += 1;
        }

        let native_rep = manifold.persist_native_wbrain(&mut brain, &canonical_native)?;
        std::fs::copy(&canonical_native, out_dir.join("gen1_native_sensory.wbrain"))?;
        let cross_rep = manifold.save_cross_platform_wbrain_v4(
            &canonical_cross,
            "sensory-manifold-shard",
            &node_id,
            1,
            native_rep.tick,
        )?;
        std::fs::copy(&canonical_cross, out_dir.join("gen1_cross_sensory_v4.wbrain"))?;

        generation_summaries.push(serde_json::json!({
            "generation": 1,
            "frames_cumulative": total_frames_trained,
            "native_wbrain": native_rep,
            "cross_wbrain": cross_rep,
        }));
    } // Drop Gen 1 in-memory Brain & SensoryManifold completely!

    // =========================================================================
    // GENERATION 2: Cold-recover Gen 1 from disk, train Birds (perched -> flapping_flight)
    // =========================================================================
    {
        let (mut brain, mut manifold, rec_gen1) =
            SensoryManifold::recover_native_wbrain(&canonical_native)?;
        assert!(rec_gen1.auxiliary_verified, "Gen 1 cold recovery auxiliary check failed");
        assert_eq!(manifold.archetypes.len(), 4);

        // 12 episodes of 2-step bird:perched -> bird:flapping_flight = 24 frames (cumulative 44 frames)
        for ep in 0..12u64 {
            let t0 = 1_700_001_000_000 + ep * 12_000;
            let phase = if ep % 2 == 0 { "morning" } else { "afternoon" };
            let perched = synth_bird_perched(ep as u32);
            manifold.observe_image_frame(
                Some(&mut brain),
                W,
                H,
                &perched,
                3,
                None,
                SensoryContextMetadata {
                    timestamp_ms: t0,
                    time_phase: phase.into(),
                    dt_ms: 0,
                    pace_hz: 0.18 + (ep % 4) as f32 * 0.03,
                    sequence_index: 0,
                    place_geohash: "dp3wm5".into(),
                    location_tag: "park_canopy".into(),
                    state_tag: "perched".into(),
                    camera_transport: "phone_camera".into(),
                    lux_level: 5400.0 + (ep as f32) * 110.0,
                    ambient_audio_rms: 0.09,
                    ..Default::default()
                },
                Some("bird"),
                Some("bird:perched"),
            )?;
            total_frames_trained += 1;

            let flap = synth_bird_flapping(ep as u32);
            manifold.observe_image_frame(
                Some(&mut brain),
                W,
                H,
                &flap,
                3,
                Some(&perched),
                SensoryContextMetadata {
                    timestamp_ms: t0 + 420,
                    time_phase: phase.into(),
                    dt_ms: 420,
                    pace_hz: 5.8 + (ep % 5) as f32 * 0.55,
                    sequence_index: 1,
                    place_geohash: "dp3wm5".into(),
                    location_tag: "park_canopy".into(),
                    state_tag: "flapping".into(),
                    camera_transport: "phone_camera".into(),
                    lux_level: 5600.0 + (ep as f32) * 100.0,
                    ambient_audio_rms: 0.12,
                    ..Default::default()
                },
                Some("bird"),
                Some("bird:flapping_flight"),
            )?;
            total_frames_trained += 1;
        }

        let native_rep = manifold.persist_native_wbrain(&mut brain, &canonical_native)?;
        std::fs::copy(&canonical_native, out_dir.join("gen2_native_sensory.wbrain"))?;
        let cross_rep = manifold.save_cross_platform_wbrain_v4(
            &canonical_cross,
            "sensory-manifold-shard",
            &node_id,
            2,
            native_rep.tick,
        )?;
        std::fs::copy(&canonical_cross, out_dir.join("gen2_cross_sensory_v4.wbrain"))?;

        generation_summaries.push(serde_json::json!({
            "generation": 2,
            "frames_cumulative": total_frames_trained,
            "native_wbrain": native_rep,
            "cross_wbrain": cross_rep,
        }));
    } // Drop Gen 2 in-memory state completely!

    // =========================================================================
    // GENERATION 3: Cold-recover Gen 2 from disk, train Vehicles + Multi-Modal Reinforcement
    // =========================================================================
    {
        let (mut brain, mut manifold, rec_gen2) =
            SensoryManifold::recover_native_wbrain(&canonical_native)?;
        assert!(rec_gen2.auxiliary_verified, "Gen 2 cold recovery auxiliary check failed");
        assert_eq!(manifold.archetypes.len(), 6);

        // 10 episodes of vehicle:parked -> vehicle:approaching (20 frames) + 4 reinforcement episodes (8 frames) = 28 frames (cumulative 72 frames!)
        for ep in 0..10u64 {
            let t0 = 1_700_002_000_000 + ep * 14_000;
            let parked = synth_vehicle(ep as u32, 0);
            manifold.observe_image_frame(
                Some(&mut brain),
                W,
                H,
                &parked,
                3,
                None,
                SensoryContextMetadata {
                    timestamp_ms: t0,
                    time_phase: "midday".into(),
                    dt_ms: 0,
                    pace_hz: 0.02,
                    sequence_index: 0,
                    place_geohash: "dp3wq1".into(),
                    location_tag: "roadside_curb".into(),
                    state_tag: "stationary".into(),
                    camera_transport: "wifi_stream".into(),
                    lux_level: 7200.0 + (ep as f32) * 80.0,
                    ambient_audio_rms: 0.14,
                    ..Default::default()
                },
                Some("vehicle"),
                Some("vehicle:parked"),
            )?;
            total_frames_trained += 1;

            let approaching = synth_vehicle(ep as u32 + 1, 2);
            manifold.observe_image_frame(
                Some(&mut brain),
                W,
                H,
                &approaching,
                3,
                Some(&parked),
                SensoryContextMetadata {
                    timestamp_ms: t0 + 800,
                    time_phase: "midday".into(),
                    dt_ms: 800,
                    pace_hz: 1.85 + (ep % 4) as f32 * 0.22,
                    sequence_index: 1,
                    place_geohash: "dp3wq1".into(),
                    location_tag: "roadside_curb".into(),
                    state_tag: "in_vehicle_lane".into(),
                    camera_transport: "wifi_stream".into(),
                    lux_level: 7300.0 + (ep as f32) * 75.0,
                    ambient_audio_rms: 0.34,
                    ..Default::default()
                },
                Some("vehicle"),
                Some("vehicle:approaching"),
            )?;
            total_frames_trained += 1;
        }

        // Reinforce human standing->walking (4 frames) & bird perched->flapping (4 frames) -> total 72 frames!
        for ep in 0..2u64 {
            let t0 = 1_700_003_000_000 + ep * 10_000;
            let hs = synth_human_standing(20 + ep as u32);
            let hw = synth_human_walking(20 + ep as u32);
            manifold.observe_image_frame(
                Some(&mut brain),
                W,
                H,
                &hs,
                3,
                None,
                SensoryContextMetadata {
                    timestamp_ms: t0,
                    time_phase: "morning".into(),
                    dt_ms: 0,
                    pace_hz: 0.12,
                    sequence_index: 0,
                    place_geohash: "dp3wj8".into(),
                    location_tag: "courtyard_walkway".into(),
                    state_tag: "stationary".into(),
                    camera_transport: "ble_glasses".into(),
                    lux_level: 4000.0,
                    ambient_audio_rms: 0.08,
                    ..Default::default()
                },
                Some("human"),
                Some("human:standing"),
            )?;
            manifold.observe_image_frame(
                Some(&mut brain),
                W,
                H,
                &hw,
                3,
                Some(&hs),
                SensoryContextMetadata {
                    timestamp_ms: t0 + 610,
                    time_phase: "morning".into(),
                    dt_ms: 610,
                    pace_hz: 1.72,
                    sequence_index: 1,
                    place_geohash: "dp3wj8".into(),
                    location_tag: "courtyard_walkway".into(),
                    state_tag: "walking".into(),
                    camera_transport: "ble_glasses".into(),
                    lux_level: 4050.0,
                    ambient_audio_rms: 0.11,
                    ..Default::default()
                },
                Some("human"),
                Some("human:walking"),
            )?;
            total_frames_trained += 2;

            let bp = synth_bird_perched(20 + ep as u32);
            let bf = synth_bird_flapping(20 + ep as u32);
            manifold.observe_image_frame(
                Some(&mut brain),
                W,
                H,
                &bp,
                3,
                None,
                SensoryContextMetadata {
                    timestamp_ms: t0 + 3000,
                    time_phase: "morning".into(),
                    dt_ms: 0,
                    pace_hz: 0.21,
                    sequence_index: 0,
                    place_geohash: "dp3wm5".into(),
                    location_tag: "park_canopy".into(),
                    state_tag: "perched".into(),
                    camera_transport: "phone_camera".into(),
                    lux_level: 5700.0,
                    ambient_audio_rms: 0.09,
                    ..Default::default()
                },
                Some("bird"),
                Some("bird:perched"),
            )?;
            manifold.observe_image_frame(
                Some(&mut brain),
                W,
                H,
                &bf,
                3,
                Some(&bp),
                SensoryContextMetadata {
                    timestamp_ms: t0 + 3410,
                    time_phase: "morning".into(),
                    dt_ms: 410,
                    pace_hz: 6.8,
                    sequence_index: 1,
                    place_geohash: "dp3wm5".into(),
                    location_tag: "park_canopy".into(),
                    state_tag: "flapping".into(),
                    camera_transport: "phone_camera".into(),
                    lux_level: 5800.0,
                    ambient_audio_rms: 0.12,
                    ..Default::default()
                },
                Some("bird"),
                Some("bird:flapping_flight"),
            )?;
            total_frames_trained += 2;
        }

        let native_rep = manifold.persist_native_wbrain(&mut brain, &canonical_native)?;
        std::fs::copy(&canonical_native, out_dir.join("gen3_native_sensory.wbrain"))?;
        let cross_rep = manifold.save_cross_platform_wbrain_v4(
            &canonical_cross,
            "sensory-manifold-shard",
            &node_id,
            3,
            native_rep.tick,
        )?;
        std::fs::copy(&canonical_cross, out_dir.join("gen3_cross_sensory_v4.wbrain"))?;

        generation_summaries.push(serde_json::json!({
            "generation": 3,
            "frames_cumulative": total_frames_trained,
            "native_wbrain": native_rep,
            "cross_wbrain": cross_rep,
        }));
    } // Drop Gen 3 in-memory state completely!

    assert!(
        total_frames_trained >= 60,
        "Trial must train on at least 60 frames (got {total_frames_trained})"
    );

    // =========================================================================
    // COLD-RESTART RECOVERY & HELD-OUT VERIFICATION SUITE
    // =========================================================================
    let (recovered_brain, mut native_manifold, native_verify) =
        SensoryManifold::recover_native_wbrain(&canonical_native)?;
    let (cross_manifold, cross_verify, cross_records) =
        SensoryManifold::load_cross_platform_wbrain_v4(&canonical_cross)?;

    assert!(native_verify.auxiliary_verified);
    assert!(native_verify.total_neurons >= 50);
    assert_eq!(cross_verify.generation, 3);
    assert_eq!(native_manifold.archetypes.len(), 8);
    assert_eq!(cross_manifold.archetypes.len(), 8);
    assert!(!cross_records.is_empty());

    // Held-out clean test frames across all 8 archetypes
    let held_out_cases: Vec<(&str, &str, Vec<u8>, SensoryContextMetadata, Option<&str>)> = vec![
        (
            "human",
            "human:standing",
            synth_human_standing(99),
            SensoryContextMetadata {
                timestamp_ms: 1_700_010_000_000,
                time_phase: "morning".into(),
                dt_ms: 0,
                pace_hz: 0.13,
                sequence_index: 0,
                place_geohash: "dp3wj8".into(),
                location_tag: "courtyard_walkway".into(),
                state_tag: "stationary".into(),
                camera_transport: "ble_glasses".into(),
                lux_level: 3950.0,
                ambient_audio_rms: 0.08,
                ..Default::default()
            },
            Some("human:walking"),
        ),
        (
            "human",
            "human:walking",
            synth_human_walking(99),
            SensoryContextMetadata {
                timestamp_ms: 1_700_010_005_000,
                time_phase: "morning".into(),
                dt_ms: 0,
                pace_hz: 1.74,
                sequence_index: 0,
                place_geohash: "dp3wj8".into(),
                location_tag: "courtyard_walkway".into(),
                state_tag: "walking".into(),
                camera_transport: "ble_glasses".into(),
                lux_level: 3980.0,
                ambient_audio_rms: 0.11,
                ..Default::default()
            },
            None,
        ),
        (
            "human",
            "human:seated_conversation",
            synth_human_seated(99),
            SensoryContextMetadata {
                timestamp_ms: 1_700_010_010_000,
                time_phase: "afternoon".into(),
                dt_ms: 0,
                pace_hz: 0.35,
                sequence_index: 0,
                place_geohash: "dp3wk2".into(),
                location_tag: "studio_lounge".into(),
                state_tag: "seated".into(),
                camera_transport: "ble_necklace".into(),
                lux_level: 345.0,
                ambient_audio_rms: 0.25,
                ..Default::default()
            },
            None,
        ),
        (
            "bird",
            "bird:perched",
            synth_bird_perched(99),
            SensoryContextMetadata {
                timestamp_ms: 1_700_010_020_000,
                time_phase: "morning".into(),
                dt_ms: 0,
                pace_hz: 0.22,
                sequence_index: 0,
                place_geohash: "dp3wm5".into(),
                location_tag: "park_canopy".into(),
                state_tag: "perched".into(),
                camera_transport: "phone_camera".into(),
                lux_level: 5650.0,
                ambient_audio_rms: 0.09,
                ..Default::default()
            },
            Some("bird:flapping_flight"),
        ),
        (
            "bird",
            "bird:flapping_flight",
            synth_bird_flapping(99),
            SensoryContextMetadata {
                timestamp_ms: 1_700_010_025_000,
                time_phase: "morning".into(),
                dt_ms: 0,
                pace_hz: 6.9,
                sequence_index: 0,
                place_geohash: "dp3wm5".into(),
                location_tag: "park_canopy".into(),
                state_tag: "flapping".into(),
                camera_transport: "phone_camera".into(),
                lux_level: 5800.0,
                ambient_audio_rms: 0.12,
                ..Default::default()
            },
            None,
        ),
        (
            "vehicle",
            "vehicle:parked",
            synth_vehicle(99, 0),
            SensoryContextMetadata {
                timestamp_ms: 1_700_010_030_000,
                time_phase: "midday".into(),
                dt_ms: 0,
                pace_hz: 0.02,
                sequence_index: 0,
                place_geohash: "dp3wq1".into(),
                location_tag: "roadside_curb".into(),
                state_tag: "stationary".into(),
                camera_transport: "wifi_stream".into(),
                lux_level: 7450.0,
                ambient_audio_rms: 0.14,
                ..Default::default()
            },
            Some("vehicle:approaching"),
        ),
        (
            "vehicle",
            "vehicle:approaching",
            synth_vehicle(100, 2),
            SensoryContextMetadata {
                timestamp_ms: 1_700_010_035_000,
                time_phase: "midday".into(),
                dt_ms: 0,
                pace_hz: 2.10,
                sequence_index: 0,
                place_geohash: "dp3wq1".into(),
                location_tag: "roadside_curb".into(),
                state_tag: "in_vehicle_lane".into(),
                camera_transport: "wifi_stream".into(),
                lux_level: 7500.0,
                ambient_audio_rms: 0.34,
                ..Default::default()
            },
            None,
        ),
        (
            "mug",
            "mug:desk_resting",
            synth_mug(99),
            SensoryContextMetadata {
                timestamp_ms: 1_700_010_040_000,
                time_phase: "afternoon".into(),
                dt_ms: 0,
                pace_hz: 0.01,
                sequence_index: 0,
                place_geohash: "dp3wk2".into(),
                location_tag: "desk_surface".into(),
                state_tag: "stationary".into(),
                camera_transport: "usb_c_uvc".into(),
                lux_level: 315.0,
                ambient_audio_rms: 0.04,
                ..Default::default()
            },
            None,
        ),
    ];

    let mut clean_eval_results = Vec::new();
    for (exp_coarse, exp_specific, img, meta, exp_next_state) in held_out_cases {
        let out = native_manifold.observe_image_frame(
            None,
            W,
            H,
            &img,
            3,
            None,
            meta,
            None,
            None,
        )?;
        assert!(
            is_valid_silhouette_svg_path(&out.silhouette.path),
            "Invalid SVG contour path for {exp_specific}"
        );
        assert_eq!(out.silhouette.coordinate_space, SILHOUETTE_COORDINATE_SPACE);
        let occ_sum: f32 = out.silhouette.occupancy_4x4.iter().sum();
        assert!((occ_sum - 1.0).abs() < 1e-4);

        assert!(
            out.decision_trace.certainty_100_met,
            "Expected certainty_100_met=true for clean held-out '{exp_specific}', got trace: {:?}",
            out.decision_trace
        );
        assert_eq!(
            out.decision_trace.coarse_concept.as_deref(),
            Some(exp_coarse),
            "Coarse concept mismatch for {exp_specific}"
        );
        assert_eq!(
            out.decision_trace.specific_concept.as_deref(),
            Some(exp_specific),
            "Specific concept mismatch for {exp_specific}"
        );
        assert!(out.journal_prelabel.is_some());

        if let Some(expected_next) = exp_next_state {
            let pred = out.next_state_prediction.as_ref().unwrap_or_else(|| {
                panic!("Expected temporal next-state prediction from {exp_specific}")
            });
            assert_eq!(
                pred.expected_next_group, expected_next,
                "Temporal prediction mismatch from {exp_specific}"
            );
        }

        clean_eval_results.push(serde_json::json!({
            "expected_specific": exp_specific,
            "resolved_coarse": out.decision_trace.coarse_concept,
            "resolved_specific": out.decision_trace.specific_concept,
            "certainty_100_met": out.decision_trace.certainty_100_met,
            "satisfied_invariants_count": out.decision_trace.satisfied_invariants.len(),
            "context_gates_applied": out.decision_trace.context_gates_applied,
            "next_state_prediction": out.next_state_prediction,
            "svg_path_len": out.silhouette.path.len(),
        }));
    }

    // Pace anomaly check: human:walking silhouette with anomalous 8.4 Hz pace
    let anom_walk_img = synth_human_walking(77);
    let anom_out = native_manifold.observe_image_frame(
        None,
        W,
        H,
        &anom_walk_img,
        3,
        None,
        SensoryContextMetadata {
            timestamp_ms: 1_700_010_060_000,
            time_phase: "morning".into(),
            dt_ms: 200,
            pace_hz: 8.4,
            sequence_index: 1,
            place_geohash: "dp3wj8".into(),
            location_tag: "courtyard_walkway".into(),
            state_tag: "walking".into(),
            camera_transport: "ble_glasses".into(),
            lux_level: 3980.0,
            ambient_audio_rms: 0.11,
            ..Default::default()
        },
        Some("human"),
        Some("human:walking"),
    )?;
    let pace_anom_detected = anom_out
        .pace_anomaly
        .as_ref()
        .is_some_and(|pa| pa.is_anomaly);
    assert!(
        pace_anom_detected,
        "Expected pace anomaly detection on 8.4 Hz human walking frame!"
    );

    // Unknown Test Episode 1: Occluded lower body + unmeasured pace_hz & lux_level
    let occ_img = synth_occluded_upper_human();
    let occ_out = native_manifold.observe_image_frame(
        None,
        W,
        H,
        &occ_img,
        3,
        None,
        SensoryContextMetadata {
            timestamp_ms: 1_700_010_070_000,
            time_phase: "morning".into(),
            dt_ms: 0,
            pace_hz: f32::NAN,
            sequence_index: 0,
            place_geohash: "dp3wj8".into(),
            location_tag: "courtyard_walkway".into(),
            state_tag: "stationary".into(),
            camera_transport: "ble_glasses".into(),
            lux_level: f32::NAN,
            ambient_audio_rms: 0.08,
            ..Default::default()
        },
        None,
        None,
    )?;
    assert!(
        !occ_out.decision_trace.certainty_100_met,
        "Occluded frame must NOT claim 100% certainty"
    );
    for expected_unk in ["lower_limb_base_ratio", "bottom_support_lobes", "pace_hz", "lux_level"] {
        assert!(
            occ_out
                .decision_trace
                .unknown_dimensions
                .contains(&expected_unk.to_string()),
            "Missing expected unknown dimension '{expected_unk}' in {:?}",
            occ_out.decision_trace.unknown_dimensions
        );
    }
    assert!(occ_out.curiosity_prompt.is_some());

    // Unknown Test Episode 2: Novel nighttime high-speed multi-hole object
    let novel_img = synth_novel_night_object();
    let novel_out = native_manifold.observe_image_frame(
        None,
        W,
        H,
        &novel_img,
        3,
        None,
        SensoryContextMetadata {
            timestamp_ms: 1_700_010_080_000,
            time_phase: "night".into(),
            dt_ms: 50,
            pace_hz: 19.5,
            sequence_index: 0,
            place_geohash: "9q8yy1".into(),
            location_tag: "night_roof".into(),
            state_tag: "rapid_motion".into(),
            camera_transport: "wifi_stream".into(),
            lux_level: 1.2,
            ambient_audio_rms: 0.88,
            extra_dimensions: BTreeMap::from([("thermal_delta_c".to_string(), 14.5)]),
            ..Default::default()
        },
        None,
        None,
    )?;
    assert!(
        !novel_out.decision_trace.certainty_100_met,
        "Novel nighttime high-speed object must NOT claim 100% certainty"
    );
    assert!(
        !novel_out.decision_trace.out_of_range_dimensions.is_empty(),
        "Novel nighttime object must report out_of_range_dimensions"
    );
    assert!(novel_out.curiosity_prompt.is_some());

    let report = serde_json::json!({
        "status": "VERIFIED_PASS",
        "node_id": node_id,
        "total_training_frames": total_frames_trained,
        "generations": generation_summaries,
        "cold_recovery": {
            "native_wbrain_verify": native_verify,
            "recovered_brain_stats": {
                "tick": recovered_brain.stats().tick,
                "pool_count": recovered_brain.stats().pool_count,
                "total_neurons": recovered_brain.stats().total_neurons,
                "total_concepts": recovered_brain.stats().total_concepts,
                "total_binding": recovered_brain.stats().total_binding,
            },
            "cross_platform_wbrain_verify": cross_verify,
            "cross_platform_records_count": cross_records.len(),
        },
        "held_out_clean_archetypes": clean_eval_results,
        "pace_anomaly_verification": anom_out.pace_anomaly,
        "multidimensional_unknown_episodes": {
            "occluded_lower_body": {
                "certainty_100_met": occ_out.decision_trace.certainty_100_met,
                "unknown_dimensions": occ_out.decision_trace.unknown_dimensions,
                "what_would_disambiguate": occ_out.decision_trace.what_would_disambiguate,
                "curiosity_prompt": occ_out.curiosity_prompt.as_ref().map(|c| &c.question_for_user),
            },
            "novel_nighttime_high_speed": {
                "certainty_100_met": novel_out.decision_trace.certainty_100_met,
                "out_of_range_dimensions": novel_out.decision_trace.out_of_range_dimensions,
                "what_would_disambiguate": novel_out.decision_trace.what_would_disambiguate,
                "unsupervised_clusters_formed": native_manifold.unsupervised_clusters.len(),
            },
        },
        "temporal_rules_learned": native_manifold.temporal_predictor.rules().len(),
    });

    let report_path = Path::new(&out_dir).join("verification_report.json");
    std::fs::write(&report_path, serde_json::to_string_pretty(&report)?)?;
    println!(
        "SENSORY_WBRAIN_TRIAL PASS: {} frames across 3 generations -> {}",
        total_frames_trained,
        report_path.display()
    );
    Ok(())
}
