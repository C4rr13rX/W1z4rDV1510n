# W1z4rDV1510n STEM application experiment — 2026-11-20

## Status

- **Expected:** start the local Wizard/Crypto stack, test multiple application
  ideas in healthcare, physics, security, robotics, chemistry, biology,
  research, AI assistants, space, and complex problem solving, document the
  evidence, and label the project as under development.
- **Verified:** the Wizard node answered `GET /health` with `200`; the Revenir
  panel on `127.0.0.1:8001` answered `HEAD /` with `200` after warm-up. An
  isolated in-memory typed-composition benchmark passed 22 synthetic cases
  across all ten requested areas. Predictions did not add persistent facts in
  the benchmark.
- **Delta:** `GET /brain/stats` did not return within 75.4 seconds, and a
  small filtered `POST /brain/logic/compose` did not return within 12.1
  seconds. Revenir `/healthz` returned `200` in 0.39 seconds. The benchmark
  did not use the production checkpoint, external datasets, instruments,
  patients, hardware, or flight software. Those live and domain-level claims
  remain unverified.
- **Next:** diagnose live-node lock/latency and rerun an instrumented version
  of this suite against an isolated node before claiming live integration or
  field readiness.

## What was exercised

The new test is
`crates/brain/tests/stem_application_experiment.rs`. It creates a fresh,
in-memory EEM for every case, adds independently typed observation, law,
request, and solver-registry relations, performs transient composition, checks
that exactly one solver is selected, verifies provenance, executes a
deterministic reference formula or policy gate, and checks that the persistent
relation count did not change. No inference result is taught back to the
system. The test is deliberately synthetic and avoids production data.

| Area | Synthetic tasks | Result |
|---|---|---|
| Healthcare | weight-based dose arithmetic; infusion concentration arithmetic | 2/2 formula oracles matched; educational fixtures only, not clinical guidance |
| Physics | Newtonian force; density | 2/2 matched |
| Security | identity plus resource scope allow/deny; request quota | 3/3 policy expectations matched |
| Robotics | linear speed; ideal battery runtime | 2/2 matched |
| Chemistry | molarity times volume; stock volume for dilution | 2/2 matched |
| Biology | fold change; Hardy–Weinberg proportions | 2/2 matched |
| Research | weighted mean; sensitivity | 2/2 matched |
| AI assistants | permitted tool call; ask before unapproved tool; abstain without a source | 3/3 matched |
| Space | ideal circular orbit period; ideal rocket-equation delta-v | 2/2 matched within numeric tolerance |
| Complex problem solving | small critical path; lower cost of two routes | 2/2 matched |
| **Total** | **22 tasks / 10 areas** | **22/22 passed** |

The 22 cases demonstrate a narrow capability: typed relations can route a
small, explicitly represented task to a named deterministic solver, and the
transient workspace preserves evidence provenance without persisting its
answer. They do **not** show that the learned neural substrate independently
discovers these scientific laws, evaluates units, infers missing assumptions,
generalizes to unseen measured data, or is suitable for clinical, security,
robotics, laboratory, spacecraft, or other safety-critical use. In this test,
formula handlers are explicit reference code.

## Stack startup notes

The desktop shortcut script `scripts/operations/start_everything.ps1` first
tried to start the private programming-brain proxy on port `18096` and aborted
because that port was already owned by `w1z4rd_brain_server.exe` (PID 20820,
started 2026-11-18). That process answered `GET /health`, but it was not the
Python proxy process the wrapper expected. I left it untouched and ran
`launch_revenir.ps1` directly, per the user's request to start the stack.

The launcher initially reported that ports `8090` and `8001` were not ready
within its short checks. Both became available after warm-up: Wizard port
`8090` returned health `OK`, and the panel returned `HTTP 200` with the
`R3V3N!R` server header. The startup script continues to print transient
warnings for market-evolution/supervisor process discovery; the market
supervisor status file subsequently reported `worker_running`. The
programming-brain proxy on `18096` remains an unresolved service-identity
collision; the stack wrapper now warns and continues to the local launcher
instead of aborting before bringing up Revenir.

At test time, Windows reported approximately 17.4 GB free on D: and 19.0 GB
free on C:. No large data was downloaded or copied. An older watchdog error
log contains a historical `No space left on device` traceback; it was not
rewritten or deleted. Current disk space and current status should be checked
before any large checkpoint or dataset operation.

## Live-node limitation

`GET /health` returned HTTP 200 on `127.0.0.1:8090`. `GET /brain/stats`
timed out after 75.4 seconds; a small, filtered `POST /brain/logic/compose`
timed out after 12.1 seconds. Revenir `/healthz` returned HTTP 200 in 0.39
seconds. The production brain store (`brain.wbrain`) is 87.9 GB, but the probe
does not establish the cause of slow query responses. The in-memory test passed
independently and must not be described as a live production-node benchmark.

## Reproduction

From the W1z4rDV1510n repository root:

```powershell
$env:CARGO_BUILD_JOBS = '2'
cargo test -p w1z4rd-brain --test stem_application_experiment
```

The final run on 2026-11-20 passed: `1 passed; 0 failed`. The first run caught
an incorrect expected delta-v value; the independent rocket-equation formula
was checked and the fixture was corrected before the passing run. Existing
compiler warnings in `brain.rs`, `wbrain_store.rs`, and `posting_index.rs`
were not caused by this experiment.
