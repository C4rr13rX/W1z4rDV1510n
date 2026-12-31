# Pass 333 recovery · Combining two changes to training messages · December 31, 2026

**Best configuration** · [Caller-assisted autonomous relay](#full-requests), 32 probes per step. All four schedules tied. Together they scored 16/16 on repeats of two taught edits, 0/8 on a changed requirement and 56/56 on rejecting controls.

## Did the changes interfere?

Both effects survived together. Each change moved the point where inference stopped for one unfamiliar combination. **Neither combination produced an answer.**

[The first study](../2026-12-30/pass-332.md) and [the reverse test](pass-333.md) each reordered three bytes in a different training message. This study applied the changes separately and together. For this diagnostic the caller supplied the intermediate message directly to pool 2. The table shows where autonomous inference stopped under both label assignments.

| Training schedule | First unfamiliar combination | Second unfamiliar combination |
|---|---|---|
| Original | Pool 4 | Pool 2 |
| First change only | Pool 2 | Pool 2 |
| Second change only | Pool 4 | Pool 4 |
| Both changes | Pool 2 | Pool 4 |

At pool 2, binding precision was 0.60 against a 0.70 threshold. At pool 4, the input had full coverage but activated no target. The largest number of matching byte positions against any training message fell from 7/10 to 6/10 for the first combination and rose from 6/10 to 7/10 for the second. These observations cover two combinations and leave the precision calculation unresolved.

Each change was tested with and without the other change. In each of those four comparisons, 2/124 paired diagnostics changed, excluding timing and runtime counters. No intermediate or final answer changed.

## Full requests

Each schedule used four valid requests and seven negative controls under two label assignments. Native inference queried pools 1 → 4 with 64 probes. For the assisted routes the caller selected 1 → 2 → 4 and passed the first reply through unchanged, stopping on silence.

| Route | Taught edits | Paraphrase | Changed requirement | Valid silent | Valid wrong | Controls rejected |
|---|---:|---:|---:|---:|---:|---:|
| Native direct | 0/16 | 0/8 | 0/8 | 32 | 0 | 56/56 |
| Native autonomous | 0/16 | 0/8 | 0/8 | 16 | 16 | 56/56 |
| Assisted direct | 8/16 | 0/8 | 0/8 | 24 | 0 | 56/56 |
| Assisted autonomous | 16/16 | 0/8 | 0/8 | 16 | 0 | 56/56 |

The caller recovered eight direct silences and corrected 16 autonomous errors. No control elicited an intermediate reply. Controls included missing, conflicting, unknown and denied requests. Separate first-step checks returned the correct label 8/16 times for direct and 16/16 for autonomous inference.

## Training and verification

Hyp3rF0cu$ v2 selected this comparison before training. Each schedule kept 16 lessons with 24 pairs and eight extra examples linking a request to a ten-byte message and then to an edit. Both links used the same transformed message. Requests, edit targets, byte counts and lesson order stayed fixed.

The 112 supplied-input checks included 32/32 correct taught-label lookups and 16/16 unused-label rejections. Familiar messages recovered 16/16 stored edits via autonomous inference and 0/16 via direct inference. All 32 presentations of unfamiliar combinations were silent.

Seven segments covered 496 fresh restores and 520 calls. The 352 full requests, 32 first-step checks and 112 supplied-input checks are separate counts. All 372 reference traces matched the earlier studies. Reindexing added no calls. This independent development study included no worker or cluster measurements, typed or rendered scoring, code execution or held-out evaluation.

Revision `9617b702cf99` used two requested threads. SHA-256 prefixes were `146855c52bd3` for the library, `d9e14f6e33ab` for the runner, `f3ee660024de` for the baseline schedule, `65ad1222be96` for the plan and `b9b7a4d21b2a` for the results.

## Pass 334 worker attempts

The three opening reports arrived 373–393 seconds into a 900-second window. One architecture read required a retry. All three workers reached the scratch claim with no time left. No worker ranking or inference was verified. The independent study resumed at the first untouched record after checking ownership and memory, completing its final 250 restores after the worker deadline.
