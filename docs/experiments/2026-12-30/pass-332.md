# Pass 331 recovery · Message order and silent replies · December 30, 2026

**Best configuration** · [Caller-assisted autonomous relay](#full-requests), 32 probes per step. Both schedules tied. Combined results were 8/8 repeats of two taught edits, 0/4 changed requests and 28/28 controls rejected.

## Where the response stopped

Reordering three bytes in one training message changed where a new combination failed. **No answer changed in 124 matched comparisons.** Only two diagnostic traces changed, both for the same combination under opposite label assignments. This matched the prediction recorded before training.

| New combination supplied to the autonomous second step | Original training | Reordered training |
|---|---|---|
| First | Full input coverage, no target activated in pool 4 | Pool 2 binding precision 0.60, below 0.70 |
| Second | Pool 2 binding precision 0.60, below 0.70 | Same |

Hyp3rF0cu$ v2 selected this comparison after [pass 331](pass-331.md#what-the-second-step-learned). Both schedules used 16 lessons with 24 pairs plus eight examples linking a request to a ten-byte message and that message to an edit. We permuted the final three bytes of one other message on both links. Requests, edit targets, byte counts, training sequence and the other seven messages stayed fixed.

For the first new combination, the largest number of positions matching any training message fell from 7/10 to 6/10. The second stayed at 6/10. Byte order also changed, so this comparison cannot isolate position count or establish how the brain computes precision.

When the caller supplied messages directly to pool 2, the autonomous route returned the stored edits on 8/8 familiar presentations. The direct route was silent on all eight. Both routes stayed silent on all 16 presentations of the two new combinations. Separate single-byte checks retrieved the taught edits 16/16 times and rejected the unused label 8/8 times.

## Full requests

Each route saw four valid requests and seven controls under two schedules and both label assignments. Native inference used 64 probes from pool 1 to 4. For the [assisted relay](pass-321.md#live-relay), the caller chose pools 1 → 2 → 4 and forwarded only the actual nonempty first reply, unchanged.

| Route | Taught edits | Paraphrase | Changed request | Valid silent | Valid wrong | Controls rejected |
|---|---:|---:|---:|---:|---:|---:|
| Native direct | 0/8 | 0/4 | 0/4 | 16 | 0 | 28/28 |
| Native autonomous | 0/8 | 0/4 | 0/4 | 8 | 8 | 28/28 |
| Assisted direct | 4/8 | 0/4 | 0/4 | 12 | 0 | 28/28 |
| Assisted autonomous | 8/8 | 0/4 | 0/4 | 8 | 0 | 28/28 |

The relay recovered four direct silences and corrected eight autonomous errors. No control produced an intermediate reply. Median native times across 22 presentations per schedule were 6.44 and 6.29 ms for direct inference and 3.45 and 3.97 ms for autonomous inference, original then reordered. These development trials establish no speed advantage.

## Verification

The independent study used 248 fresh restores and 260 calls in two segments. The 176 full requests, 16 first-step checks and 56 supplied inputs are separate counts. All 124 original-schedule replies matched the prior study. Trace comparisons excluded timing and runtime counters. Rebuilding the index added no trials. There was no typed, rendered, executed or held-out evaluation.

Revision `9617b702cf99` used two requested threads. SHA-256 prefixes were `146855c52bd3` for the library, `8b19e7fb07a6` for the runner, `f3ee660024de` for the baseline schedule, `a1a5d945283b` for the plan and `6ed966dfc4ef` for the results.

## Pass 332 worker attempts

The three opening reports arrived 533–558 seconds into a 900-second window. No worker claim, ranking or inference was verified by expiry. The independent follow-up checked 40 historical records. Available memory measured 2,226 and then 1,803 MiB, below the 3,072 MiB minimum. The follow-up was deferred without a new score.
