//! Continuous cost-aware tier orchestrator.
//!
//! User vision: the brain must decide — online, during training AND
//! prediction — whether holding a neuron in RAM is cheaper than the
//! cost of serializing it now plus the probability-weighted cost of
//! paging it back in later.  No static time threshold, no manual mode
//! switch, no separate "training" vs "predicting" tier policy.  Just
//! a continuous evaluator that runs every tick and keeps the working
//! set tight against a target RAM budget.
//!
//! This module ships only the POLICY.  The mechanical evict / page-in
//! primitives already exist on [`Pool`]:
//!   - [`Pool::evict_neuron`]  — serializes terminals to cold tier,
//!     `shrink_to_fit`s the RAM-resident slot.
//!   - [`Pool::page_in_neuron`] — restores terminals from cold tier.
//! The orchestrator just picks which neurons to flip.
//!
//! ## Cost model
//!
//! For each candidate neuron we compute an `EvictScore`.  Larger score
//! → eviction is more profitable.  Score has three additive components
//! plus one multiplicative gate:
//!
//! ```text
//! score = w_terminals * ln(1 + terminal_count)         // bigger → more savings
//!       + w_staleness * (current_tick - last_fired_tick) / decay_horizon
//!       + w_inverse_salience * (1 / (eps + salience_ema))
//!       - w_pinned * pinned_indicator
//! ```
//!
//! Eviction fires when `score > threshold * pressure_factor`, where
//! `pressure_factor` is `(actual_terminals / target_terminals)` clamped
//! to `[0.25, 4.0]`.  When the brain is far under budget, pressure_factor
//! is small and the threshold is high → almost nothing is evicted.  When
//! the brain is over budget, pressure_factor shrinks the threshold so
//! more candidates qualify, and the orchestrator drains aggressively.
//!
//! Atoms and binding-pool neurons are excluded — same as the manual
//! [`Brain::run_eviction_pass`] policy.

use std::sync::atomic::{AtomicU64, Ordering};

use ahash::AHashMap;

use crate::neuron::PoolId;

/// Tunable knobs.  All overridable via env so production can iterate
/// without recompilation.  Defaults chosen so a fresh brain doesn't
/// thrash before its working set has settled.
#[derive(Debug, Clone, Copy)]
pub struct OrchestratorParams {
    /// Run the orchestrator every N ticks.  1 = every tick.  Higher
    /// values trade responsiveness for less per-tick CPU.
    pub run_every_n_ticks: u64,
    /// Per-pool budget for the round-robin scan window.  The
    /// orchestrator looks at this many neuron slots per pass, not the
    /// whole pool.  Lower keeps per-tick cost bounded on large brains.
    pub scan_budget:       usize,
    /// Per-pool cap on evictions per pass.  Keeps a single pass from
    /// holding the brain lock long.
    pub max_evict_per_pass: usize,
    /// Target total terminals per pool — the implicit RAM budget.
    /// When `total_terminals` is above target, pressure_factor < 1
    /// and the eviction threshold contracts.  Set to 0 to disable
    /// pressure-aware behavior (uses static threshold).
    pub target_terminals_per_pool: usize,
    /// Static cost-benefit threshold.  See module-level math.  Tune
    /// up to evict less, down to evict more.
    pub evict_threshold:   f32,
    /// Co-efficients in the scoring polynomial.
    pub w_terminals:        f32,
    pub w_staleness:        f32,
    pub w_inverse_salience: f32,
    pub w_pinned:           f32,
    /// Staleness numerator — divides (tick - last_fired_tick).  Big
    /// horizon → staleness influence ramps slowly.  Small → ramps fast.
    pub decay_horizon_ticks: u64,
    /// Cap on per-cycle salience_ema considered for the inverse term;
    /// guards against division blowups for never-fired neurons.
    pub salience_eps:       f32,
    /// Proactive page-in: when a fired neuron's outgoing terminals
    /// point at an evicted target, page the target back in if its
    /// salience_ema (saved across eviction) exceeds this floor.
    /// Default 0.0 — no proactive page-in.
    pub page_in_salience_floor: f32,
    /// Hard cap on per-pass page-ins so a hot tick can't blow the
    /// working set back out.
    pub max_page_in_per_pass: usize,
    /// Newborn protection — a concept whose `current_tick - born_tick`
    /// is below this is never evicted, regardless of score.  Without
    /// this the orchestrator throws away brand-new concepts before
    /// they've had a chance to fire a second time and prove their
    /// salience.
    pub min_age_ticks: u64,
    /// Politeness floor: minimum SYSTEM available RAM (MB) the node must
    /// leave for everything else on the machine.  When available system
    /// memory drops toward this floor, the system pressure factor
    /// overrides the per-pool terminal budget and forces aggressive
    /// eviction — the brain must never be the reason the computer locks
    /// up.  0 disables the system-memory check.
    pub min_system_available_mb: u64,
}

impl Default for OrchestratorParams {
    fn default() -> Self {
        // Tuned so a fresh brain doesn't evict anything until either
        // (a) the pool is meaningfully over `target_terminals_per_pool`
        // (pressure_factor < 1 contracts the effective threshold), or
        // (b) a neuron is genuinely stale (last_fired_tick >> tick AND
        // salience_ema near zero).  See the under-budget integration
        // test for the boundary behavior.
        Self {
            run_every_n_ticks: 1,
            scan_budget: 1024,
            max_evict_per_pass: 256,
            target_terminals_per_pool: 1_000_000,
            evict_threshold: 5.0,
            w_terminals: 0.5,
            w_staleness: 2.0,
            w_inverse_salience: 1.0,
            // Pin penalty must dominate even extreme staleness; with
            // w_staleness=2 and a 100k-tick horizon the staleness term
            // alone can reach ~200, so the pin penalty has to be
            // bigger than that ceiling to actually protect a pinned
            // neuron from eviction.
            w_pinned: 10_000.0,
            decay_horizon_ticks: 1_000,
            salience_eps: 0.01,
            page_in_salience_floor: 0.0,
            // Demand paging is ON by default — an evicted neuron that
            // activation is about to reach gets its terminals back from
            // the cold tier before propagation walks it.  0 previously
            // meant the page-in half of the cost model never ran at all.
            max_page_in_per_pass: 128,
            min_age_ticks: 1_000,
            min_system_available_mb: 4_096,
        }
    }
}

impl OrchestratorParams {
    /// Default for `Fabric::new` and snapshot restore.
    ///
    /// The orchestrator runs continuously (the user's "human brain
    /// always doing online tier management" vision) — so on the node
    /// binary it should default ON with conservative params.  But the
    /// manual `Brain::run_eviction_pass` test (and any caller that
    /// relies on neurons NOT silently evicting during bare ticks)
    /// needs a clean off-switch.
    ///
    /// Resolution:
    ///   - `W1Z4RD_TIER_ORCHESTRATOR=off` → explicitly disabled.
    ///   - Any other value, including unset → ENABLED with
    ///     conservative defaults from [`Self::from_env`].
    ///
    /// Tests that need the orchestrator OFF set
    /// `W1Z4RD_TIER_ORCHESTRATOR=off` in the env or call
    /// `set_tier_orchestrator_params(OrchestratorParams::disabled())`
    /// explicitly during setup.
    pub fn from_env_or_disabled() -> Self {
        let off = std::env::var("W1Z4RD_TIER_ORCHESTRATOR")
            .map(|v| matches!(v.to_lowercase().as_str(),
                              "0" | "off" | "false" | "no" | "disabled"))
            .unwrap_or(false);
        if off { Self::disabled() } else { Self::from_env() }
    }

    /// Build a params bundle from env vars, falling back to defaults.
    /// Recognized vars (all optional):
    ///   W1Z4RD_TIER_RUN_EVERY_N
    ///   W1Z4RD_TIER_SCAN_BUDGET
    ///   W1Z4RD_TIER_MAX_EVICT
    ///   W1Z4RD_TIER_TARGET_TERMS
    ///   W1Z4RD_TIER_THRESHOLD
    ///   W1Z4RD_TIER_W_TERM, W1Z4RD_TIER_W_STALE, W1Z4RD_TIER_W_INVSAL, W1Z4RD_TIER_W_PIN
    ///   W1Z4RD_TIER_DECAY_HORIZON
    ///   W1Z4RD_TIER_PAGEIN_FLOOR
    ///   W1Z4RD_TIER_MAX_PAGEIN
    pub fn from_env() -> Self {
        let mut p = Self::default();
        // Rotational HDD preset: amortize eviction sweeps into larger
        // sequential batches and raise the speculative page-in floor so
        // low-salience noise does not trigger ~12 ms random platter seeks.
        // Applied BEFORE individual W1Z4RD_TIER_* env vars so explicit
        // per-knob overrides always win.
        if crate::store::container::hdd_mode_enabled() {
            p.run_every_n_ticks = 16;
            p.scan_budget = 4_096;
            p.max_evict_per_pass = 512;
            p.page_in_salience_floor = 0.05;
            p.max_page_in_per_pass = 32;
            p.min_system_available_mb = 2_048;
        }
        fn u(name: &str, dst: &mut u64) {
            if let Ok(v) = std::env::var(name) { if let Ok(x) = v.parse() { *dst = x; } }
        }
        fn us(name: &str, dst: &mut usize) {
            if let Ok(v) = std::env::var(name) { if let Ok(x) = v.parse() { *dst = x; } }
        }
        fn f(name: &str, dst: &mut f32) {
            if let Ok(v) = std::env::var(name) { if let Ok(x) = v.parse() { *dst = x; } }
        }
        u ("W1Z4RD_TIER_RUN_EVERY_N",  &mut p.run_every_n_ticks);
        us("W1Z4RD_TIER_SCAN_BUDGET",  &mut p.scan_budget);
        us("W1Z4RD_TIER_MAX_EVICT",    &mut p.max_evict_per_pass);
        us("W1Z4RD_TIER_TARGET_TERMS", &mut p.target_terminals_per_pool);
        f ("W1Z4RD_TIER_THRESHOLD",    &mut p.evict_threshold);
        f ("W1Z4RD_TIER_W_TERM",       &mut p.w_terminals);
        f ("W1Z4RD_TIER_W_STALE",      &mut p.w_staleness);
        f ("W1Z4RD_TIER_W_INVSAL",     &mut p.w_inverse_salience);
        f ("W1Z4RD_TIER_W_PIN",        &mut p.w_pinned);
        u ("W1Z4RD_TIER_DECAY_HORIZON", &mut p.decay_horizon_ticks);
        f ("W1Z4RD_TIER_PAGEIN_FLOOR", &mut p.page_in_salience_floor);
        us("W1Z4RD_TIER_MAX_PAGEIN",   &mut p.max_page_in_per_pass);
        u ("W1Z4RD_TIER_MIN_AGE_TICKS", &mut p.min_age_ticks);
        u ("W1Z4RD_TIER_MIN_SYS_AVAIL_MB", &mut p.min_system_available_mb);
        p
    }

    /// "Run only when explicitly invoked" mode.  Used by tests and by
    /// callers that want the manual eviction-pass API.
    pub fn disabled() -> Self {
        Self {
            run_every_n_ticks: u64::MAX,
            ..Self::default()
        }
    }
}

/// Cumulative counters.  All AtomicU64 so /tier_orchestrator_stats
/// can read them without holding the brain lock.
#[derive(Debug, Default)]
pub struct OrchestratorStats {
    pub passes:            AtomicU64,
    pub neurons_scanned:   AtomicU64,
    pub neurons_evicted:   AtomicU64,
    pub neurons_paged_in:  AtomicU64,
    pub evict_errors:      AtomicU64,
    pub page_in_errors:    AtomicU64,
    pub last_pressure_x1k: AtomicU64,  // pressure_factor * 1000, last pass
    pub total_ns:          AtomicU64,
    // Why a scanned neuron was NOT evicted.
    //
    // Measured 2026-09-04 on the production brain: 228,714 scanned per
    // minute against 938 evicted -- 0.41% -- while the fabric sat 30x over
    // its terminal budget and RSS climbed 1,770 MB/h. The aggregate counters
    // above cannot say whether the score, a filter, or the scan window is
    // responsible, so tuning any of them is guesswork. These name the
    // rejecting step.
    pub skipped_atom:      AtomicU64,
    pub skipped_evicted:   AtomicU64,
    pub skipped_newborn:   AtomicU64,
    pub skipped_score:     AtomicU64,
    pub pools_visited:     AtomicU64,
    pub pools_no_tier:     AtomicU64,
    pub pools_underbudget: AtomicU64,
}

impl OrchestratorStats {
    pub fn snapshot(&self) -> OrchestratorStatsSnapshot {
        OrchestratorStatsSnapshot {
            passes:            self.passes.load(Ordering::Relaxed),
            neurons_scanned:   self.neurons_scanned.load(Ordering::Relaxed),
            neurons_evicted:   self.neurons_evicted.load(Ordering::Relaxed),
            neurons_paged_in:  self.neurons_paged_in.load(Ordering::Relaxed),
            evict_errors:      self.evict_errors.load(Ordering::Relaxed),
            page_in_errors:    self.page_in_errors.load(Ordering::Relaxed),
            last_pressure:     (self.last_pressure_x1k.load(Ordering::Relaxed) as f32) / 1000.0,
            total_ns:          self.total_ns.load(Ordering::Relaxed),
            skipped_atom:      self.skipped_atom.load(Ordering::Relaxed),
            skipped_evicted:   self.skipped_evicted.load(Ordering::Relaxed),
            skipped_newborn:   self.skipped_newborn.load(Ordering::Relaxed),
            skipped_score:     self.skipped_score.load(Ordering::Relaxed),
            pools_visited:     self.pools_visited.load(Ordering::Relaxed),
            pools_no_tier:     self.pools_no_tier.load(Ordering::Relaxed),
            pools_underbudget: self.pools_underbudget.load(Ordering::Relaxed),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub struct OrchestratorStatsSnapshot {
    pub passes:           u64,
    pub neurons_scanned:  u64,
    pub neurons_evicted:  u64,
    pub neurons_paged_in: u64,
    pub evict_errors:     u64,
    pub page_in_errors:   u64,
    pub last_pressure:    f32,
    pub total_ns:         u64,
    pub skipped_atom:      u64,
    pub skipped_evicted:   u64,
    pub skipped_newborn:   u64,
    pub skipped_score:     u64,
    pub pools_visited:     u64,
    pub pools_no_tier:     u64,
    pub pools_underbudget: u64,
}

/// Neurons one pass may still page in while under the politeness floor.
///
/// Small enough that bulk hydration is effectively stopped -- the growth path
/// the floor exists to bound -- but non-zero so a single recall can assemble
/// the neurons it needs instead of answering from an empty resident set.
const PAGE_IN_RESERVE_UNDER_FLOOR: usize = 8;

/// Per-pool round-robin scan cursor.  Persisting it across passes makes
/// the orchestrator walk the whole neuron table over time even though
/// each pass only touches `scan_budget` entries.
#[derive(Debug, Default)]
pub struct TierOrchestrator {
    cursors:   AHashMap<PoolId, usize>,
}

impl TierOrchestrator {
    pub fn new() -> Self {
        Self { cursors: AHashMap::new() }
    }

    /// Returns the next cursor position for `pool` after scanning
    /// `consumed` slots starting at the stored cursor.  Wraps mod len.
    pub fn advance_cursor(&mut self, pool: PoolId, consumed: usize, len: usize) -> usize {
        if len == 0 { return 0; }
        let cur = *self.cursors.get(&pool).unwrap_or(&0);
        let next = (cur + consumed) % len;
        self.cursors.insert(pool, next);
        cur
    }

    /// Compute the eviction score for a single candidate.  Pure; no
    /// I/O.  Used by both the orchestrator and tests.
    pub fn score(
        params: &OrchestratorParams,
        terminal_count: usize,
        last_fired_tick: u64,
        current_tick: u64,
        salience_ema: f32,
        pinned: bool,
    ) -> f32 {
        let term = params.w_terminals * (1.0 + terminal_count as f32).ln();
        let stale_dt = current_tick.saturating_sub(last_fired_tick) as f32;
        let stale = params.w_staleness * (stale_dt / params.decay_horizon_ticks.max(1) as f32);
        let inv_sal = params.w_inverse_salience
            * (1.0 / (params.salience_eps.max(1e-6) + salience_ema.max(0.0)));
        let pin = if pinned { params.w_pinned } else { 0.0 };
        term + stale + inv_sal - pin
    }

    /// Pressure factor.  > 1 means we're under target (evict less);
    /// < 1 means we're over target (evict more aggressively).
    pub fn pressure_factor(actual: usize, target: usize) -> f32 {
        if target == 0 { return 1.0; }
        let raw = (actual as f32) / (target as f32);
        // Higher raw means more terminals than budget → smaller
        // factor → smaller threshold → more eviction.
        let inv = 1.0 / raw.max(0.001);
        inv.clamp(0.25, 4.0)
    }

    /// System-memory pressure factor — the politeness gate.  Pure math
    /// so it's testable; callers pass the current available system RAM.
    ///
    /// Mapping (min = `min_system_available_mb`):
    ///   available >= 2*min → 4.0  (machine has headroom; no extra effort)
    ///   available == min   → 1.0  (at the floor; normal aggression)
    ///   available <= min/2 → 0.25 (starving the machine; max aggression)
    /// Linear in between.  The caller combines this with the terminal
    /// budget via `min()`, so whichever signal is more urgent wins.
    pub fn system_pressure_factor(available_mb: u64, min_mb: u64) -> f32 {
        if min_mb == 0 { return 4.0; }
        let a = available_mb as f32;
        let m = min_mb as f32;
        if a >= 2.0 * m {
            return 4.0;
        }
        if a >= m {
            // [m, 2m) → [1.0, 4.0)
            return 1.0 + 3.0 * ((a - m) / m);
        }
        // [m/2, m) → [0.25, 1.0); below m/2 clamps to 0.25
        (0.25 + 0.75 * ((a - m / 2.0) / (m / 2.0)).max(0.0)).min(1.0)
    }

    /// Current available system memory in MB.  Uses a cached
    /// [`sysinfo::System`] refreshed at most every ~2 s so calling this
    /// every tick costs a mutex lock + timestamp compare, not a syscall
    /// storm.  Returns `u64::MAX` if the probe fails (never force
    /// eviction on bad data).
    pub fn system_available_mb() -> u64 {
        use std::sync::Mutex;
        use std::time::{Duration, Instant};
        static PROBE: Mutex<Option<(sysinfo::System, Instant)>> = Mutex::new(None);
        let Ok(mut guard) = PROBE.lock() else { return u64::MAX };
        let now = Instant::now();
        let needs_refresh = match &*guard {
            Some((_, at)) => now.duration_since(*at) > Duration::from_secs(2),
            None => true,
        };
        if needs_refresh {
            let mut sys = match guard.take() {
                Some((sys, _)) => sys,
                None => sysinfo::System::new(),
            };
            sys.refresh_memory();
            *guard = Some((sys, now));
        }
        match &*guard {
            Some((sys, _)) => sys.available_memory() / (1024 * 1024),
            None => u64::MAX,
        }
    }

    /// Is the machine below the politeness floor?  Pure so it is testable;
    /// callers pass the current available system RAM.
    ///
    /// This is the ADMISSION question, distinct from
    /// [`system_pressure_factor`], which only scales how eagerly resident
    /// neurons are evicted. Scaling an eviction threshold cannot bound
    /// allocation: when page-in outruns eviction the node keeps growing.
    /// Measured 2026-08-19 it reached 13.7-16.1 GB against a 6 GB floor with
    /// only 0.45-1.15 GB left for the rest of the machine.
    pub fn below_floor(available_mb: u64, min_mb: u64) -> bool {
        min_mb > 0 && available_mb < min_mb
    }

    /// How many neurons one hydration pass may page in.
    ///
    /// The floor exists to bound *growth*, not to switch recall off. Refusing
    /// to hydrate at all is only equivalent to "walk the resident fabric" when
    /// something is already resident: a `.wbrain` brain starts with every body
    /// asleep, so a hard refusal makes propagation walk an empty set and the
    /// brain answers nothing at all -- silently, and with full confidence that
    /// it simply knows nothing.
    ///
    /// Under the floor, page-in is therefore reduced to a small reserve rather
    /// than zero. One request can still assemble the handful of neurons it
    /// needs while bulk hydration stops, which is what actually bounded the
    /// 13.7-16.1 GB oscillation.
    pub fn page_in_budget(available_mb: u64, min_mb: u64, max_per_pass: usize) -> usize {
        if !Self::below_floor(available_mb, min_mb) {
            return max_per_pass;
        }
        PAGE_IN_RESERVE_UNDER_FLOOR.min(max_per_pass)
    }

    /// How hard eviction must work to hold a terminal budget.
    ///
    /// The per-pass caps (`max_evict_per_pass`, `scan_budget`) are fixed, so
    /// eviction has a fixed ceiling on throughput while ingest does not.
    /// Measured 2026-08-19 over 45s: resident terminals grew by 46,156 while
    /// ~1,572 neurons were evicted -- at ~14.7 terminals per neuron that
    /// retires ~23,108, exactly **50% of inflow**. The node therefore grew at
    /// half the ingest rate indefinitely, regardless of pressure, because
    /// scaling an eviction *threshold* cannot raise a *throughput* ceiling.
    ///
    /// Returns a multiplier for the per-pass caps, from the ratio of resident
    /// terminals to budget. 1.0 while inside budget; grows linearly with the
    /// overage so a pool at 1.8x budget does ~1.8x the work. Clamped so one
    /// pass can never monopolise the tick.
    pub fn eviction_effort(resident_terminals: usize, budget: usize) -> f32 {
        if budget == 0 {
            return 1.0;
        }
        let ratio = resident_terminals as f32 / budget as f32;
        ratio.clamp(1.0, 16.0)
    }

    /// Decide whether a candidate evicts.  Pure; used by tests.
    pub fn should_evict(
        params: &OrchestratorParams,
        score: f32,
        pressure_factor: f32,
    ) -> bool {
        score > params.evict_threshold * pressure_factor
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    /// Eviction had a fixed throughput ceiling while ingest had none.
    ///
    /// Measured 2026-08-19 over a 45s window on the live node: resident
    /// terminals grew by 46,156 while roughly 1,572 neurons were evicted. At
    /// ~14.7 terminals per neuron that retires ~23,108 -- exactly half the
    /// inflow -- so the node grew at half the ingest rate indefinitely.
    /// Raising pressure could not help: pressure scales the eviction
    /// THRESHOLD (`should_evict`), and the shortfall was in per-pass
    /// THROUGHPUT (`max_evict_per_pass`, `scan_budget`).
    #[test]
    fn eviction_effort_scales_with_the_budget_overage() {
        let budget = 1_000_000;

        // Inside budget: no extra work, so normal training pays nothing.
        assert_eq!(TierOrchestrator::eviction_effort(500_000, budget), 1.0);
        assert_eq!(TierOrchestrator::eviction_effort(budget, budget), 1.0);

        // The measured state: 7.09M terminals across 4 pools is ~1.77M per
        // pool, i.e. 1.8x budget, and must do ~1.8x the work.
        let effort = TierOrchestrator::eviction_effort(1_773_513, budget);
        assert!((effort - 1.7735).abs() < 1e-3, "effort was {effort}");

        // The point is proportionality, not a single pass clearing the
        // backlog: eviction runs every tick, so a 1.77x lift compounds. One
        // pass retires ~1.77x what it did before, which is what turns a
        // 50%-of-inflow deficit into a surplus over many passes.
        let before = 256.0 * 14.7;
        let after = (256.0 * effort) * 14.7;
        assert!(after > before * 1.7, "after {after} vs before {before}");

        // Clamped so one pool can never monopolise the tick.
        assert_eq!(TierOrchestrator::eviction_effort(usize::MAX, budget), 16.0);
        // A disabled budget must not divide by zero.
        assert_eq!(TierOrchestrator::eviction_effort(5_000_000, 0), 1.0);
    }


    /// Eviction pressure cannot bound allocation; admission has to.
    ///
    /// `should_evict` scales a THRESHOLD, so it only changes how likely a
    /// resident neuron is to leave. When page-in outruns eviction the node
    /// keeps climbing: measured 2026-08-19 it oscillated between 13.7 and
    /// 16.1 GB against a 6 GB floor while the machine sat at 0.45-1.15 GB
    /// free. `hydrate_for_propagation` consults this before pulling anything
    /// back out of the cold tier.
    #[test]
    fn below_floor_gates_admission_independently_of_eviction() {
        let floor_mb = 6_144;

        // The measured failure: plenty of pressure, still admitting.
        assert!(TierOrchestrator::below_floor(1_100, floor_mb));
        assert!(TierOrchestrator::below_floor(460, floor_mb));
        // At or above the floor, admission is allowed.
        assert!(!TierOrchestrator::below_floor(floor_mb, floor_mb));
        assert!(!TierOrchestrator::below_floor(12_000, floor_mb));
        // 0 disables the check, matching min_system_available_mb's contract.
        assert!(!TierOrchestrator::below_floor(1, 0));

        // The distinction that matters: at 1.1 GB against a 6 GB floor the
        // pressure factor is already clamped to maximum aggression, yet
        // eviction alone did not hold the line -- so admission must also stop.
        let pressure = TierOrchestrator::system_pressure_factor(1_100, floor_mb);
        assert!((pressure - 0.25).abs() < 1e-6, "pressure was {pressure}");
        assert!(TierOrchestrator::below_floor(1_100, floor_mb));
    }

    /// Under the floor page-in must shrink, never stop.
    ///
    /// Refusing outright is only equivalent to "walk the resident fabric" when
    /// something is resident. A `.wbrain` brain starts fully asleep, so a zero
    /// budget makes every recall answer from an empty set -- measured
    /// 2026-08-20 on the AWS brain: 93.8M learned terminals, 0 resident, every
    /// reply empty, indistinguishable from knowing nothing.
    #[test]
    fn page_in_keeps_a_reserve_under_the_floor() {
        let floor_mb = 6_144;

        // Above the floor nothing is withheld.
        assert_eq!(TierOrchestrator::page_in_budget(12_000, floor_mb, 128), 128);
        assert_eq!(
            TierOrchestrator::page_in_budget(floor_mb, floor_mb, 128),
            128
        );

        // Under it, bulk hydration stops but recall can still assemble.
        let starved = TierOrchestrator::page_in_budget(460, floor_mb, 128);
        assert!(starved > 0, "a zero budget silently disables recall");
        assert!(starved < 128, "bulk hydration must still be curtailed");

        // The operator's own cap is never exceeded, floor or no floor.
        assert_eq!(TierOrchestrator::page_in_budget(460, floor_mb, 4), 4);
        // And an explicitly disabled pager stays disabled.
        assert_eq!(TierOrchestrator::page_in_budget(460, floor_mb, 0), 0);
        // 0 disables the floor check entirely.
        assert_eq!(TierOrchestrator::page_in_budget(1, 0, 128), 128);
    }


    #[test]
    fn pressure_factor_in_range() {
        // Way over budget → small factor (more eviction)
        assert!(TierOrchestrator::pressure_factor(10_000_000, 1_000_000) < 0.5);
        // Way under budget → large factor (less eviction)
        assert!(TierOrchestrator::pressure_factor(100, 1_000_000) > 1.5);
        // Exactly at budget → ~1
        let f = TierOrchestrator::pressure_factor(1_000_000, 1_000_000);
        assert!((f - 1.0).abs() < 0.01);
    }

    #[test]
    fn system_pressure_factor_politeness_curve() {
        // Plenty of headroom (>= 2x floor) → no extra effort
        assert_eq!(TierOrchestrator::system_pressure_factor(16_384, 4_096), 4.0);
        assert_eq!(TierOrchestrator::system_pressure_factor(8_192, 4_096), 4.0);
        // At the floor → normal aggression
        let at_floor = TierOrchestrator::system_pressure_factor(4_096, 4_096);
        assert!((at_floor - 1.0).abs() < 0.01);
        // Halfway between floor and 2x floor → between 1 and 4
        let mid = TierOrchestrator::system_pressure_factor(6_144, 4_096);
        assert!(mid > 1.0 && mid < 4.0);
        // Below half the floor → maximum aggression
        assert_eq!(TierOrchestrator::system_pressure_factor(1_000, 4_096), 0.25);
        assert_eq!(TierOrchestrator::system_pressure_factor(0, 4_096), 0.25);
        // Between half-floor and floor → between 0.25 and 1
        let squeezed = TierOrchestrator::system_pressure_factor(3_072, 4_096);
        assert!(squeezed > 0.25 && squeezed < 1.0);
        // Disabled check never forces eviction
        assert_eq!(TierOrchestrator::system_pressure_factor(0, 0), 4.0);
    }

    #[test]
    fn score_grows_with_terminal_count_and_staleness() {
        let p = OrchestratorParams::default();
        let small = TierOrchestrator::score(&p, 10,    100, 200,   0.5, false);
        let big   = TierOrchestrator::score(&p, 10_000, 100, 200,   0.5, false);
        assert!(big > small, "more terminals → higher evict score");
        let fresh = TierOrchestrator::score(&p, 1000, 200,  200,  0.5, false);
        let stale = TierOrchestrator::score(&p, 1000, 100,  10_000, 0.5, false);
        assert!(stale > fresh, "more stale → higher evict score");
    }

    #[test]
    fn pinned_overrides_high_score() {
        let p = OrchestratorParams::default();
        let pinned = TierOrchestrator::score(&p, 10_000, 0, 100_000, 0.0, true);
        // Pinned penalty of 100 should make even the most evictable
        // candidate net negative — i.e., never crosses threshold > 1.
        assert!(pinned < 0.0, "pinned neuron must net negative");
    }

    #[test]
    fn cursor_round_robin_wraps() {
        let mut o = TierOrchestrator::new();
        // Scan 3 slots out of 10 → next cursor = 3
        let c0 = o.advance_cursor(1, 3, 10);
        assert_eq!(c0, 0);
        let c1 = o.advance_cursor(1, 3, 10);
        assert_eq!(c1, 3);
        // Walk past end → wraps mod 10
        o.advance_cursor(1, 5, 10); // cursor now 11 % 10 = 1
        let c2 = o.advance_cursor(1, 0, 10);
        assert_eq!(c2, 1);
    }

    #[test]
    fn disabled_params_never_fire() {
        let p = OrchestratorParams::disabled();
        assert_eq!(p.run_every_n_ticks, u64::MAX);
    }
}
