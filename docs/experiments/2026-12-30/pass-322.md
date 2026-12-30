# Pass 322 · Varying the wording of training requests · December 30, 2026

**The extra phrasings changed retrieval scores without changing a single final reply.** The caller-assisted relay still recovered both taught edits with autonomous integration. It stopped at the first call on every paraphrase and changed requirement.

## Training

Hyp3rF0cu$ v2 ranked this development comparison before the run. It used the [pass 321 relay](pass-321.md#live-relay) and four schedules. The original and its repeat used two distinct phrasings for one skill. The other schedules replaced two repetitions with two equivalent requests, once in each order. This raised the number of distinct phrasings to four. Each original run recorded nine bindings before inference and each varied run recorded eleven.

The first 14 lessons, training targets, pool connections and test cases stayed fixed. Eight background lessons used pools 1 → 4. Eight skill lessons each taught 1 → 2 and 2 → 4, for 24 training pairs in 16 lessons. Each schedule ran with both assignments of the two intermediate labels.

## Results

Each row covers eight presentations of each of 11 distinct requests. The seven controls included missing information, conflicting instructions, unknown input, denied permission and a wrong target.

| Route | Taught edits correct | Paraphrase correct | Changed requirement correct | Controls rejected |
|---|---:|---:|---:|---:|
| Native direct | 0/16 | 0/8 | 0/8 | 56/56 |
| Native autonomous | 0/16 | 0/8 | 0/8 | 56/56 |
| Caller-assisted direct | 8/16 | 0/8 | 0/8 | 56/56 |
| Caller-assisted autonomous | 16/16 | 0/8 | 0/8 | 56/56 |

Across 64 valid native presentations, 16 returned wrong edits at reported confidence 1 and 48 stayed silent. The relay corrected all 16 errors and recovered eight silent cases. Those gains came from forwarding the first reply and were present under the original schedule. The caller forwarded all 24 nonempty replies unchanged on the same brain. Each produced the correct taught edit. No control triggered a second call.

## First call

The autonomous relay returned no label on 72 of 88 first calls. Its reported best binding precision stayed below the fixed 0.70 threshold on all 72. Both label assignments gave the same rounded values.

| Request | Original and repeat | Both varied orders |
|---|---:|---:|
| Paraphrase | 0.09 | 0.17 |
| Changed requirement | 0.10 | 0.14 |
| Unknown control | 0.02 | 0.06 |
| Wrong target, highest control | 0.12 | 0.12 |

The weaker of the two valid scores moved from 0.03 below the highest control to 0.02 above it. These are internal diagnostics. The unknown control rose as well, and two valid requests cannot establish generalization.

## Verification

The independent study completed 432 fresh checkpoint restores and 456 model calls. These comprised 176 native calls, 176 initial relay calls, 24 follow-ups and 80 separate component checks. Probe caps were 64 for a single native call and 32 per relay step or isolated check. Three isolated direct outputs changed on the identical repeat. The primary replies stayed stable, so the component checks are reported separately.

Verification covered the build, initial state, schedules, exits, intermediate bytes and final grades. The run requested two threads on [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423). SHA-256 prefixes were `146855c52bd3` for the library, `7ff3f1dc8952` for the runner and `49678a1dd89f` for the plan. The original, varied and reverse-order schedules were `65d9270e02ed`, `f3ee660024de` and `6fe16c0cd848`.

All three worker attempts reached their deadlines before fresh inference. Two recorded rankings from different input versions. One checked 60 historical outcomes. A prerequisite still referenced an older input. These attempts add no trials to the independent study. There were no typed, rendered, executed or held-out results.
