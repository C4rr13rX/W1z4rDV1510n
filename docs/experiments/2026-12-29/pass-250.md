# Pass 250 · Where did the second step fail?

December 29, 2026 · [Experiment log](../README.md) · [Previous comparison](passes-248-249.md)

On the two branches tested in both teaching orders, a single autonomous call answered **4/4** one-link questions and **0/4** two-link questions. The branches still used separate pools at the second link. The first observed loss therefore preceded the shared midpoint. A driver supplying each successive pool pair recovered all four second-link outputs.

## Routing

### Single-call readout

The development test moved the requested endpoint along a trained 32-link path. It kept the starting cue fixed within each comparison. Each method ran 52 trials. The positive denominator counts endpoint checks, some on the same underlying path.

| Method | One link correct | Longer distances correct | Silent positives | Controls declined |
|---|---:|---:|---:|---:|
| Direct integration | 0/10 | 0/28 | 38 | 14/14 |
| Autonomous integration | 10/10 | 0/28 | 28 | 14/14 |

The longer checks sampled distances 2, 16, 17, 18, 19 and 32. The four paired cases above are a subset of this table. The probe recorded returned bytes. It did not track which intermediate pools a single call visited, so silence alone cannot locate an internal stopping point.

### Caller-assisted relay

The driver specified the sequence of pool pairs and passed each output unchanged to the next call. The two layouts either shared a midpoint mapping or separated the colliding mappings. Moving a taught link off the route simulated withdrawal. Each layout used seven cases in two teaching orders. The controls covered a withdrawn link, a crossed request and a missing qualification.

| Split and depth | Shared correct | Shared controls declined | Isolated correct | Isolated controls declined | Repairs / damage |
|---|---:|---:|---:|---:|---:|
| Frozen confirmation, 32 transfers | 6/8 | 4/6 | 8/8 | 6/6 | 4 / 0 |
| Development retry, 64 transfers | 6/8 | 4/6 | 8/8 | 6/6 | 4 / 0 |
| Development retry, 128 transfers | 6/8 | 4/6 | 8/8 | 6/6 | 4 / 0 |

Each row gained two correct endpoints and prevented two false accepts. The shared layout gave two wrong answers on valid inputs. The isolated layout preserved the healthy neighbor. The larger runs reached 65 and 129 distinct pools emitting nonempty outputs. These repeats test depth and reuse case types. They do not expand the set of independent tasks.

The 64-transfer retry completed the same 28 planned cases that timed out in pass 249. The original partial attempt remains unscored as a comparison. The first 128-transfer attempt stopped during scoring because two representations of the same endpoint pair compared unequal. A fresh run normalized the representation and completed all 28 cases. The checks matched outputs to case IDs and verified every observed handoff. Hyp3rF0cu$ ranked the isolated relay first on the completed 128-transfer development comparison. The frozen confirmation cases were evaluated separately.

## Context

A separate experiment tested status retrieval with an event observed before or after the request. The event went either to another pool or to the request pool itself. Each of two revisions ran the same 84 development trials using direct integration, 48 training entries per trial and a fresh in-memory brain. The table gives counts **per revision**.

| Event delivery | Changed request activation at readout vs. no event | Correct statuses | Controls declined |
|---|---:|---:|---:|
| No event | Baseline | 0/6 | 8/8 |
| Other pool, before request | 0/14 | 0/6 | 8/8 |
| Other pool, after request | 0/14 | 0/6 | 8/8 |
| Request pool, before request | 2/14 | 0/6 | 8/8 |
| Request pool, after request | 12/14 | 0/6 | 8/8 |
| Caller supplied the combined key | 14/14 | 6/6 | 8/8 |

The other pool responded in all 12 event-present cases in each order. Even where the request pool's activation changed, separately delivered events changed zero answer bytes. The six valid cases stayed silent. Only the caller-built key retrieved the six correct statuses. Activation cleared after readout, but some neuron or concept counts changed. Reuse of the same brain across requests was not tested.

## Execution controls

The first reference check failed on a line-ending comparison. After correcting the check, four independent reference writes passed their behavioral tests. A read-only registry refused a write and the file hash stayed unchanged. Of 16 training controls, four passed, eleven returned failure and one timed out before its exit status was captured. A separate retry of the timed-out check returned failure.

The timeout halted the planned feedback experiment before training or selection. **All 54 planned native trials remain unscored.** The reference executions provide no credit for generated code. No typed, rendered or end-to-end chat result was measured.

## Reproduction notes

The routing probe used revision [9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423), executable SHA-256 prefix `fcca05e480c54a12`, a 128-probe budget, a fresh in-memory brain per request and read-only cleanup after each call. The context comparison used the same budget on that revision and [d57d0580](https://github.com/C4rr13rX/W1z4rDV1510n/commit/d57d0580c17e654f659979d4f8b7c08bbeb8dcc2). Their brain library SHA-256 prefixes were `146855c52bd3689a` and `48420462865adc4c`, respectively. The separate context confirmation set remains unused.
