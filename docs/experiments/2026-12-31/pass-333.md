# Pass 332 recovery · Testing the reverse prediction · December 31, 2026

**Best configuration** · [Caller-assisted autonomous relay](#full-requests), 32 probes per step. All three schedules tied. Combined, 12/12 repeats of two taught edits, 0/6 changed requests and 42/42 controls rejected.

## Where the response stopped

[The preceding study](../2026-12-30/pass-332.md) reduced position matches for one unfamiliar combination and saw the failure move from pool 4 to pool 2. This study increased matches for the other combination. The failure moved in the predicted direction under both label assignments. **Neither change recovered an answer.**

The caller supplied the second combination directly to pool 2 for this diagnostic. The position count measures how many bytes of the input matched a training message at the same positions, taking the highest count across messages.

| Training schedule | Matching positions | Autonomous diagnostic for the second combination |
|---|---:|---|
| Original | 6/10 | Pool 2 binding precision 0.60, below 0.70 |
| Proposed rotation | 7/10 | Full input coverage, no target activated in pool 4 |
| Opposite rotation | 6/10 | Pool 2 binding precision 0.60, below 0.70 |

The first combination remained at 7/10 and stopped in pool 4 throughout. Compared with the original schedule, only 2/124 diagnostic traces changed under the proposed rotation and 0/124 under the opposite rotation, excluding timing and runtime counters. No first or final reply changed. This result covers two combinations and leaves the internal precision calculation unresolved.

## Training and checks

Hyp3rF0cu$ v2 selected the reverse test before training. Each schedule used 16 lessons with 24 pairs plus eight two-link examples connecting a request to a ten-byte message and that message to an edit. The interventions rotated bytes at the same three positions in one training message in opposite directions, consistently on both links. Requests, edit targets, byte frequencies, lesson order and the seven other messages stayed fixed. The starting schedule rotated across cases.

On familiar supplied messages, the autonomous second step retrieved 12/12 stored edits. Direct inference was silent in all 12. Both routes stayed silent across **24 presentations of the two unfamiliar combinations**. In separate single-byte checks, taught labels retrieved 24/24 edits and the unused label was rejected 12/12 times.

## Full requests

Each route saw four valid requests and seven controls under three schedules and two label assignments. Native inference used 64 probes from pool 1 to 4. For the [assisted relay](../2026-12-30/pass-321.md#live-relay), the caller selected pools 1 → 2 → 4 and forwarded the first nonempty reply unchanged. An empty reply ended the attempt.

| Route | Taught edits | Paraphrase | Changed request | Valid silent | Valid wrong | Controls rejected |
|---|---:|---:|---:|---:|---:|---:|
| Native direct | 0/12 | 0/6 | 0/6 | 24 | 0 | 42/42 |
| Native autonomous | 0/12 | 0/6 | 0/6 | 12 | 12 | 42/42 |
| Assisted direct | 6/12 | 0/6 | 0/6 | 18 | 0 | 42/42 |
| Assisted autonomous | 12/12 | 0/6 | 0/6 | 12 | 0 | 42/42 |

The relay recovered six direct silences and corrected 12 autonomous errors without losing any correct answers. No control produced an intermediate reply. Separate first-step checks returned the correct label 6/12 times for direct and 12/12 for autonomous inference.

Median native times for 22 presentations per schedule were 6.21, 7.23 and 6.25 ms for direct and 3.78, 4.39 and 4.13 ms for autonomous inference, for the original, proposed and opposite schedules respectively. Runtime conditions varied across segments.

## Verification and worker window

The independent development study completed 372 fresh restores and 390 calls in six segments. The 264 full requests, 24 first-step checks and 84 supplied checks are separate counts. All 124 original-schedule replies matched the previous reference. Reindexing added no trials. There was no typed, rendered, executed or held-out evaluation.

The three pass 333 worker openings arrived 496–501 seconds into a 900-second window. One worker reported a timeout reading the architecture and a successful retry after the clock ran out. No worker claim, ranking or inference was verified by expiry. After checking ownership and available memory, the independent study resumed at the first untouched record and completed the last 190 restores. The subsequent ranking selected a joint comparison of both message changes for future testing. No configuration qualified for promotion.

Revision `9617b702cf99` used two requested threads. SHA-256 prefixes were `146855c52bd3` for the library, `958c4911f71d` for the runner, `f3ee660024de` for the baseline schedule, `62a5749e28de` for the plan and `2dcc2629bbd5` for the results.
