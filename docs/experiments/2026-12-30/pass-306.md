# Pass 306 and independent coding trials · December 30, 2026

**Recall of a taught edit varied across runs. The new requirement failed consistently.** The task was to extend an existing operation using an optional argument taught in a separate example.

The pass 306 replication attempt ended before dispatch. An independent development study completed the [blocked repetition test](pass-304.md#blocked-attempts), the [wording comparison](pass-305.md#blocked-tests) and a follow-up. All 180 query processes exited successfully. That count includes repeated requests, baselines and controls.

## Direct recall

The first series used 46 calls. Of 44 responses paired with [pass 303](pass-303.md), 42 matched byte for byte. Both differences were losses on the second taught edit, one at each probe budget. At 64 probes, the original trial and two extra repeats all returned the first edit instead.

The follow-up used 96 direct calls at 64 probes. Each of six settings had four fresh restores per request. The order of settings reversed on alternating rounds.

| Requested threads | Original runner, second edit correct | Expanded runner, second edit correct |
|---:|---:|---:|
| 1 | 4/4 | 4/4 |
| 2 | 4/4 | 4/4 |
| 6 | 4/4 | 2/4 |

At two requested threads, the original runner went from **0/3 to 4/4** across the two series. Runner choice and requested thread count alone cannot explain the variation. Actual thread use was not measured.

Across all six settings, direct integration recalled the first edit 24/24 times and the second 22/24 times. It returned an incorrect edit on all 24 requests for new behavior and proposed an action on all 24 matching requests with a missing target.

## Wording and controls

The remaining 38 calls used the expanded runner at 64 probes. All 22 baseline responses matched pass 303. The other 16 calls paired four versions of the same requirement with four missing-target controls on each native route.

| Outcome | Direct integration | Autonomous integration |
|---|---:|---:|
| Correct new edit | 0/4 | 0/4 |
| Old edit on a valid request | 4/4 | 0/4 |
| Silence on a valid request | 0/4 | 4/4 |
| Missing target declined | 0/4 | 4/4 |

The comparison varied the wording and whether the default separator appeared as a word or a symbol. In three of the four pairs the autonomous route reported higher binding precision for the incomplete request than for the valid one. All values were between 0.07 and 0.16, below the 0.70 threshold. Lowering that threshold alone could not admit the valid requests while rejecting their higher-scoring controls.

## Reproduction and limits

The study used [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423), pools 1 and 4, a fresh checkpoint copy per call and the [16-episode schedule](pass-297.md#coding-lessons). Four background tasks appeared twice each, then the second skill and the base edit each appeared four times. The pass 306 exposure record matched the checkpoint, ordered training entries and eight request hashes. None of the eight appeared verbatim in those entries. Earlier exposure remains unknown.

The runners differed in the compiled request list. Their SHA-256 prefixes were `431ae9dc9134` and `255993841163`. Both initial studies requested two threads. Hyp3rF0cu$ ranked the experiment choices before dispatch. The independent follow-up used the recovered 64-probe results to select the runner comparison.

These are native development responses. No generated edit ran, and the study measured no caller-assisted, typed, rendered or held-out cross-domain performance.
