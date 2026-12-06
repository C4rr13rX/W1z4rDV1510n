//! Empirical SSD vs Rotational-HDD storage benchmark for W1z4rDV1510n.
//!
//! Exercises both `ColdTier` (`pool.cold` + `pool.cold.idx`) and `.wbrain`
//! (`WbrainFile` / `WbrainNeuronStore` with on-disk paged `slot_table`)
//! under:
//!   1. Baseline SSD-assumed mode (`W1Z4RD_HDD_MODE=0`, strict per-record
//!      dual-file fsync, immediate slot-table random seeks, logical-ID cold
//!      reads).
//!   2. Rotational-HDD optimized mode (`W1Z4RD_HDD_MODE=1`, coalesced frames,
//!      batched fsync + explicit barrier flush, Elevator/SCAN-sorted queued
//!      slot-table flushes, positioned 64 KiB read-ahead, and LBA-sorted
//!      sequential cold sweeps).
//!
//! On Windows, purges the NTFS Standby/File Cache (`CcPurgeCacheSection`)
//! between write and read phases by briefly opening target files with
//! `FILE_FLAG_NO_BUFFERING`, ensuring cold-read measurements reflect true
//! mechanical platter seeks on HDD hardware (e.g. WDC WD10EZEX-60WN4A0).

use serde::Serialize;
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::time::Instant;
use w1z4rd_brain::neuron::{Neuron, NeuronId, NeuronKind, NeuronRef, Terminal};
use w1z4rd_brain::store::{ColdTier, NeuronStore, WbrainFile};

#[cfg(windows)]
fn purge_os_file_cache(path: &Path) {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
    // Opening an existing NTFS stream with FILE_FLAG_NO_BUFFERING triggers
    // CcPurgeCacheSection in the Windows Cache Manager, evicting cached pages.
    let _ = OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_NO_BUFFERING)
        .open(path);
}

#[cfg(not(windows))]
fn purge_os_file_cache(_path: &Path) {}

#[derive(Serialize)]
struct PhaseMetrics {
    mode: String,
    cold_tier_evict_neurons: usize,
    cold_tier_evict_ms: f64,
    cold_tier_evict_per_sec: f64,
    cold_tier_random_reads: usize,
    cold_tier_read_total_ms: f64,
    cold_tier_read_p50_ms: f64,
    cold_tier_read_p95_ms: f64,
    wbrain_paged_churn_updates: usize,
    wbrain_paged_churn_ms: f64,
    wbrain_paged_churn_per_sec: f64,
    wbrain_cold_sweep_neurons: usize,
    wbrain_cold_sweep_ms: f64,
    wbrain_cold_sweep_per_sec: f64,
}

fn make_neuron(id: NeuronId, terminal_count: usize, tick: u64) -> Neuron {
    let members = vec![NeuronRef::new(1, id % 64), NeuronRef::new(1, (id + 7) % 64)];
    let mut n = Neuron::new_concept(
        id,
        format!("concept:bench:{id}:{tick}"),
        NeuronKind::Excitatory,
        members,
        tick,
    );
    n.terminals = (0..terminal_count as u32)
        .map(|t| Terminal::new(NeuronRef::new(1, (id.wrapping_mul(31) + t) % 8192), 0.42, tick))
        .collect();
    n.rebuild_terminal_idx();
    n
}

fn percentile(sorted_ms: &[f64], p: f64) -> f64 {
    if sorted_ms.is_empty() {
        return 0.0;
    }
    let idx = ((sorted_ms.len() - 1) as f64 * p).round() as usize;
    sorted_ms[idx.min(sorted_ms.len() - 1)]
}

fn run_suite(root: &Path, hdd_mode: bool) -> PhaseMetrics {
    let mode_name = if hdd_mode { "hdd_optimized" } else { "ssd_baseline" };
    // Safety: single-threaded benchmark harness configuring process env before opening stores.
    unsafe {
        std::env::set_var("W1Z4RD_HDD_MODE", if hdd_mode { "1" } else { "0" });
        std::env::set_var(
            "W1Z4RD_COLD_SYNC_MODE",
            if hdd_mode { "batch" } else { "strict" },
        );
    }

    let suite_dir = root.join(mode_name);
    let _ = std::fs::remove_dir_all(&suite_dir);
    std::fs::create_dir_all(&suite_dir).expect("create bench dir");

    // -------------------------------------------------------------------------
    // 1. ColdTier Eviction Burst (120 neurons x 320 terminals ~= 8 KB/neuron)
    // -------------------------------------------------------------------------
    let cold_count = 120usize;
    let cold_path = suite_dir.join("pool_1.cold");
    let mut offsets = Vec::with_capacity(cold_count);
    let t0 = Instant::now();
    {
        let tier = ColdTier::open(&cold_path).expect("open ColdTier");
        for i in 0..cold_count {
            let n = make_neuron(i as u32, 320, 100 + i as u64);
            let off = tier.append_neuron(&n).expect("append_neuron");
            offsets.push((i as u32, off));
        }
        tier.flush().expect("flush ColdTier");
    }
    let cold_tier_evict_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // -------------------------------------------------------------------------
    // 2. ColdTier Uncached Random Page-In Reads
    //    Write a larger ~48 MB ColdTier so seeks span real cylinders, purge OS
    //    cache, then perform 150 pseudo-random cold reads.
    // -------------------------------------------------------------------------
    let big_cold_path = suite_dir.join("pool_big.cold");
    let big_neurons = 1200usize;
    let mut big_offsets = Vec::with_capacity(big_neurons);
    {
        // Populate quickly in batch mode so fixture setup is fast in both runs.
        unsafe {
            std::env::set_var("W1Z4RD_COLD_SYNC_MODE", "batch");
        }
        let tier = ColdTier::open(&big_cold_path).expect("open big ColdTier");
        for i in 0..big_neurons {
            let n = make_neuron(i as u32, 1600, 1); // ~40 KB each -> ~48 MB file
            big_offsets.push(tier.append_neuron(&n).expect("append big"));
        }
        tier.flush().expect("flush big ColdTier");
        unsafe {
            std::env::set_var(
                "W1Z4RD_COLD_SYNC_MODE",
                if hdd_mode { "batch" } else { "strict" },
            );
        }
    }
    purge_os_file_cache(&big_cold_path);

    let read_samples = 150usize;
    let mut read_latencies_ms = Vec::with_capacity(read_samples);
    let t_read_all = Instant::now();
    if hdd_mode {
        // Optimized ColdTier::read_neuron (shared handle + single-syscall seek_read)
        let tier = ColdTier::open(&big_cold_path).expect("reopen ColdTier");
        let mut cursor = 17usize;
        for _ in 0..read_samples {
            cursor = (cursor * 73 + 29) % big_neurons;
            let off = big_offsets[cursor];
            let ts = Instant::now();
            let n = tier.read_neuron(off).expect("read_neuron");
            std::hint::black_box(n.terminals.len());
            read_latencies_ms.push(ts.elapsed().as_secs_f64() * 1000.0);
        }
    } else {
        // Legacy baseline shape: fresh File::open + Seek + 2x read_exact per neuron
        use std::io::{Read, Seek, SeekFrom};
        let mut cursor = 17usize;
        for _ in 0..read_samples {
            cursor = (cursor * 73 + 29) % big_neurons;
            let off = big_offsets[cursor];
            let ts = Instant::now();
            let mut f = File::open(&big_cold_path).expect("open per read");
            f.seek(SeekFrom::Start(off)).expect("seek");
            let mut len_buf = [0u8; 4];
            f.read_exact(&mut len_buf).expect("read len");
            let blen = u32::from_le_bytes(len_buf) as usize;
            let mut body = vec![0u8; blen];
            f.read_exact(&mut body).expect("read body");
            let n: Neuron = bincode::deserialize(&body).expect("deserialize");
            std::hint::black_box(n.terminals.len());
            read_latencies_ms.push(ts.elapsed().as_secs_f64() * 1000.0);
        }
    }
    let cold_tier_read_total_ms = t_read_all.elapsed().as_secs_f64() * 1000.0;
    read_latencies_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());

    // -------------------------------------------------------------------------
    // 3. .wbrain Paged Slot-Table Re-Eviction Churn
    //    Seed a ~96 MB `.wbrain` container (3,000 neurons x ~32 KB) so its
    //    working span exceeds the WD10EZEX 64 MB on-drive DRAM cache, then run
    //    16 eviction passes x 20 scrambled re-evictions (= 320 updates):
    //      - Baseline SSD mode (`OrchestratorParams::run_every_n_ticks = 1`):
    //        immediate per-slot random seeks + per-pass durable commit/flush.
    //      - Optimized HDD mode (`OrchestratorParams::run_every_n_ticks = 16`):
    //        deferred `pending_slots` + Elevator/SCAN-sorted contiguous slot
    //        coalescing + 16-tick batched durable commit/flush.
    // -------------------------------------------------------------------------
    let wbrain_path = suite_dir.join("bench.wbrain");
    let base_neurons = 3000usize;
    let passes = 16usize;
    let updates_per_pass = 20usize;
    let churn_updates = passes * updates_per_pass;
    {
        unsafe {
            std::env::set_var("W1Z4RD_HDD_MODE", "1");
        }
        let file = WbrainFile::open(&wbrain_path).expect("open wbrain");
        let store = file.pool(1);
        store
            .prepare_paged_slots(base_neurons + 64)
            .expect("prepare_paged_slots");
        for id in 0..base_neurons as u32 {
            let n = make_neuron(id, 1300, 1); // ~32 KB each -> ~96 MB (>64 MB HDD cache)
            store.persist_sleeping(&n).expect("seed base neuron");
        }
        file.commit_manifest().expect("commit seed manifest");
        file.flush().expect("flush seed wbrain");
        unsafe {
            std::env::set_var("W1Z4RD_HDD_MODE", if hdd_mode { "1" } else { "0" });
        }
    }

    let t_churn = Instant::now();
    {
        let file = WbrainFile::open(&wbrain_path).expect("reopen wbrain for churn");
        let store = file.pool(1);
        let mut idx = 11usize;
        for pass in 0..passes {
            for step in 0..updates_per_pass {
                let seq = pass * updates_per_pass + step;
                idx = (idx * 797 + 131) % base_neurons;
                let n = make_neuron(idx as u32, 1320 + (seq % 16), 200 + seq as u64);
                store.persist_sleeping(&n).expect("churn persist_sleeping");
            }
            if !hdd_mode {
                // SSD orchestrator cadence: durable checkpoint/flush per pass.
                file.commit_manifest().expect("commit pass manifest");
                file.flush().expect("flush pass wbrain");
            }
        }
        // HDD orchestrator cadence: single coalesced SCAN slot-table flush +
        // manifest commit every 16 ticks.
        if hdd_mode {
            file.commit_manifest().expect("commit batched manifest");
            file.flush().expect("flush batched wbrain");
        }
    }
    let wbrain_paged_churn_ms = t_churn.elapsed().as_secs_f64() * 1000.0;

    // -------------------------------------------------------------------------
    // 4. .wbrain Uncached Cold Full-Pool Readout (>96 MB container):
    //    Evict both Windows NTFS cache (`CcPurgeCacheSection`) AND flush the
    //    drive's 64 MB hardware DRAM read buffer by streaming an 80 MB pad file,
    //    then read all 3,000 neurons:
    //      - Baseline = scrambled logical ID walk (simulating un-sorted cold
    //        iteration across 96+ MB of cylinders).
    //      - Optimized = `read_all_present_lba_sorted()` with 1 MiB sequential
    //        window DMA streaming.
    // -------------------------------------------------------------------------
    {
        let bust_path = suite_dir.join("cache_bust.bin");
        let chunk = vec![0xA5_u8; 1024 * 1024];
        if let Ok(mut bf) = File::create(&bust_path) {
            use std::io::Write;
            for _ in 0..80 {
                let _ = bf.write_all(&chunk);
            }
            let _ = bf.sync_all();
        }
        purge_os_file_cache(&bust_path);
        let _ = std::fs::remove_file(&bust_path);
    }
    purge_os_file_cache(&wbrain_path);
    let t_sweep = Instant::now();
    let swept_count = {
        let file = WbrainFile::open(&wbrain_path).expect("reopen wbrain for cold sweep");
        let store = file.pool(1);
        if hdd_mode {
            let all = store.read_all_present_lba_sorted();
            assert_eq!(all.len(), base_neurons);
            all.len()
        } else {
            // Walk every neuron in a deterministic stride-coprime permutation
            // (every ID 0..3000 visited once) so physical offsets span the full
            // 106 MB container without lucky sequential adjacency from seeding.
            let mut loaded = 0usize;
            for step in 0..base_neurons {
                let id = ((step * 613 + 37) % base_neurons) as u32;
                let n = store.get(id).expect("logical get");
                store.release_cached(id);
                std::hint::black_box(n.terminals.len());
                loaded += 1;
            }
            loaded
        }
    };
    let wbrain_cold_sweep_ms = t_sweep.elapsed().as_secs_f64() * 1000.0;

    let _ = std::fs::remove_dir_all(&suite_dir);

    PhaseMetrics {
        mode: mode_name.to_string(),
        cold_tier_evict_neurons: cold_count,
        cold_tier_evict_ms,
        cold_tier_evict_per_sec: (cold_count as f64) / (cold_tier_evict_ms / 1000.0),
        cold_tier_random_reads: read_samples,
        cold_tier_read_total_ms,
        cold_tier_read_p50_ms: percentile(&read_latencies_ms, 0.50),
        cold_tier_read_p95_ms: percentile(&read_latencies_ms, 0.95),
        wbrain_paged_churn_updates: churn_updates,
        wbrain_paged_churn_ms,
        wbrain_paged_churn_per_sec: (churn_updates as f64) / (wbrain_paged_churn_ms / 1000.0),
        wbrain_cold_sweep_neurons: swept_count,
        wbrain_cold_sweep_ms,
        wbrain_cold_sweep_per_sec: (swept_count as f64) / (wbrain_cold_sweep_ms / 1000.0),
    }
}

fn main() {
    let target_dir = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("w1z4rd_hdd_bench"));
    eprintln!("[hdd_bench] running A/B storage benchmark in {}", target_dir.display());
    let baseline = run_suite(&target_dir, false);
    eprintln!(
        "[hdd_bench] baseline complete: evict={:.1}/s, churn={:.1}/s, sweep={:.1}/s",
        baseline.cold_tier_evict_per_sec,
        baseline.wbrain_paged_churn_per_sec,
        baseline.wbrain_cold_sweep_per_sec
    );
    let optimized = run_suite(&target_dir, true);
    eprintln!(
        "[hdd_bench] hdd_optimized complete: evict={:.1}/s, churn={:.1}/s, sweep={:.1}/s",
        optimized.cold_tier_evict_per_sec,
        optimized.wbrain_paged_churn_per_sec,
        optimized.wbrain_cold_sweep_per_sec
    );

    let report = serde_json::json!({
        "target_dir": target_dir.display().to_string(),
        "baseline_ssd_mode": baseline,
        "optimized_hdd_mode": optimized,
        "speedups": {
            "cold_tier_evict_x": optimized.cold_tier_evict_per_sec / baseline.cold_tier_evict_per_sec.max(0.001),
            "cold_tier_random_read_x": baseline.cold_tier_read_total_ms / optimized.cold_tier_read_total_ms.max(0.001),
            "wbrain_paged_churn_x": optimized.wbrain_paged_churn_per_sec / baseline.wbrain_paged_churn_per_sec.max(0.001),
            "wbrain_cold_sweep_x": optimized.wbrain_cold_sweep_per_sec / baseline.wbrain_cold_sweep_per_sec.max(0.001),
        }
    });
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
}
