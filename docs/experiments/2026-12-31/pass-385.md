# Restored recall and executed edits · Pass 385 · December 31, 2026

**Best configuration** · [Native autonomous recall at 64 probes with caller-run execution](#taught-edits) produced **2/2** correct taught files and **8/8** passing checks. No changed requirement reached execution.

These development comparisons used separate training schedules. Recovering a one-byte marker, proposing an edit and passing a file test are three different outcomes.

## Which revision recovered the markers?

The first experiment crossed the revision that wrote a training log with the revision that read it. Each process started from the same initial checkpoint. A bare run had no lessons. Fresh training used eight background exposures and eight task exposures. Each task exposure taught a request-to-marker link and a marker-to-edit link in that order. Replay applied the saved write-ahead log without retraining.

The table counts exact first-step marker replies from pool 1 to pool 2, with 32 probes and two threads. Each cell tested the same two taught requests and three negative controls covering missing information, conflict and an unknown request.

| Reader and native route | Bare | Fresh training | Newer log | Historical log |
|---|---:|---:|---:|---:|
| Historical direct | 0/2 | 1/2 | 0/2 | 0/2 |
| Historical autonomous | 0/2 | 0/2 | 0/2 | 0/2 |
| Newer direct | 0/2 | 1/2 | 0/2 | 0/2 |
| Newer autonomous | 0/2 | 2/2 | 2/2 | 2/2 |

**Changing the log changed none of 20 matched replies or grounding reports.** The historical log contained 192 events and the newer one 1,029. Both preserved the same ordered marker pairs. The reader and route determined which markers surfaced in this comparison. All three controls were silent in each cell. These are repetitions of five inputs.

The primary panel comprised 60 calls. The historical-log cross added 20. Another 36 instrumented calls reproduced their corresponding primary answers and counters. After a compiler timeout, the diagnostic run paired a successfully built historical probe with a separately rebuilt newer probe. Only builds with verified exits and matching artifacts contributed results.

### Why the decoder alone is insufficient

The auxiliary best-binding decoder retrieved the correct marker on all 16 taught presentations with training or replay in the diagnostic subset. It also produced a marker on **8/8** presentations of the missing-information control in those arms. The primary grounded calls were silent on all eight. These extra decoder reads followed the primary call and were never dispatched as actions.

For one taught binding, fresh training recorded three uses and 36 outgoing terminals. Replay restored its ordered members with zero uses and no outgoing terminals. The newer source includes an exact-binding fallback when the target candidate set is empty. The evidence does not establish which branch ran on each call or how either revision handles arbitrary code.

## Taught edits

A separate native panel used the newer revision with a neutral schedule of two alternating background lessons over eight exposures, then four exposures to each of two coding skills. Each route and budget used independent restores.

| Native route | 64 probes | 128 probes |
|---|---:|---:|
| Direct integration | 2/2 | 2/2 |
| Autonomous integration | 2/2 | 2/2 |

These eight payloads repeat two known edits. The harness selected the two autonomous 64-probe outputs and delivered their unchanged write actions through the installed C0d3rV2 registry. Each workspace had an initial file, a test file and an untouched neighbor. The harness read the target, wrote it, read it back and invoked the executor. Both files matched the requested contents. All four checks per file passed and the other files remained unchanged. The caller provided delivery and tests. This demonstrates execution of recalled edits on this schedule.

The [earlier wrong-file result](pass-341.md#pass-341-correction) used a different training setup. The new result does not overturn it or isolate a single cause.

## Activation and dialogue

At 64 probes, changing from read-only observation to prediction removed the two extra neurons observed on each of four matched inputs across both routes. Neither mode returned an answer on the changed requirement. The matched missing-file controls stayed silent. Two previously unseen input bytes accounted for the count increase.

In a separate dialogue test the last frame stayed fixed. Eight presentations included an earlier requirement and three omitted it. All 11 final autonomous calls returned the same silent grounding report. Reported binding precision was 0.03 against a 0.70 floor. Both indexed first-turn decoder reads proposed an unrelated taught file. Those proposals were never executed. The first-turn comparison changed both activation and readout, so it cannot distinguish their effects.

The stock autonomous route used zero substitution probes on the changed request, its missing-file control and the dialogue final. Calling the substitution diagnostic explicitly yielded no answers at 64, 128 or 512 probes per cue. At 512, the first two deletion scans completed without finding an exact taught subquestion. The dialogue scan remained unresolved. A separate relation diagnostic added two probes on each completed-negative case and produced no proposal.

The original query-order panel remains incomplete. One of 48 planned final calls timed out before training finished and eight were unexercised. The continuation stopped at its memory check before launching any child. No full-panel score or latency comparison is reported.

## Why a lower precision threshold would admit the control

**December 31 update** · In both activation modes, the request missing a target file scored higher than the complete changed requirement. These four calls are the autonomous subset of the activation comparison above. Each started from a fresh restore on revision `9617b702cf99`, used the 16-exposure neutral schedule and a 64-probe budget, and had no prior turn.

| Activation | Complete request | Missing-file control |
|---|---:|---:|
| Read-only observation | 0.16 | 0.18 |
| Prediction | 0.15 | 0.16 |

The table shows reported atom-level binding precision. All four values fell below the 0.70 threshold. Both valid calls stayed silent, both controls were declined and the derivation counters stayed at zero. With these scores fixed, any minimum precision that admits the valid request also admits the control to the next stage. Whether either would produce an action remains untested.

SHA-256 prefixes for this development comparison are `57888acc0c3d` for the plan, `64c6992b0d2c` for the probe and `5e0211220984` for the grades.

## What counted as completion?

An independent caller study tested two valid histories and six adverse histories using actual syntax and behavior checks on isolated reference files. No native edit was scored in this study.

| Evidence required | Valid retained | Controls rejected |
|---|---:|---:|
| Delivery summary | 2/2 | 0/6 |
| Installed branch decision | 2/2 | 1/6 |
| Latest validator exit | 2/2 | 2/6 |
| Latest check of the requested path and final digest after the last write | 2/2 | 5/6 |
| Same checks plus five behavior tests | 2/2 | 6/6 |

An equal-byte neighbor could pass the wrong file check. A syntax-valid edit could still implement the old behavior. Replaying the detailed delivery function gave identical output for checks of different files, even when the input events named the checked subject. Retaining the original command and its target is necessary to reconstruct that distinction.

A second panel graded **final-file behavior** instead of delivery history. Four files were correct and four were controls. Across 16 paired wrapper invocations, reporting a failed behavior test only in JSON left one false acceptance. Returning the verdict as the process exit retained 4/4 positives and rejected 4/4 controls. The sole repaired case was a syntax-valid file with obsolete behavior.

## Reproduction record

Git revisions and SHA-256 prefixes identify the local development artifacts. Use fresh restores per case, keep both routes separate, and count every timing repeat independently of distinct tasks.

| Evidence | Identifiers |
|---|---|
| Historical revision, library, marker probe | `d57d0580c17e` · `48420462865a` · `ff87a2b42fe2` |
| Newer revision, library, marker probe | `9617b702cf99` · `146855c52bd3` · `fb5c6ad114e0` |
| Initial checkpoint, marker schedule, primary grades | `f10f19ab181b` · `f3ee660024de` · `e6de95de7975` |
| Log lineage, reader cross, diagnostic grades | `86a5677f32ac` · `402f297abfa2` · `ae78e4ed1f35` |
| Neutral schedule, coding probe, execution plan | `87384d76bc27` · `f448018da0db` · `3ff6b97608b7` |
| Execution receipts | `d55493b5ddcb` · `1cfa1d9b98a9` |
| Activation, substitution, budget, relation checks | `5e0211220984` · `bc4abd22786f` · `8096f3f9bc91` · `c743a39fda1a` |
| Delivery history, final-file wrapper, detailed projection | `469681c9954d` · `6152e3dacd0b` · `cbac275230f1` |

Hyp3rF0cu$ v2 ranked the follow-up contrasts. The denominators above come from completed case records. No separate typed, rendered, distributed or held-out all-domain score is claimed.
