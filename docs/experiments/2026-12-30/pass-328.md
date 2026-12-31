# Pass 328 · Grouping examples by operation or subject · December 30, 2026

**Best configuration** · [Caller-assisted autonomous relay](#results), 32 probes per step. All schedules tied, with 16/16 repeats of two taught edits and 0/8 changed requests overall.

## What the two labels could return

The first step stayed silent on the changed request. To check the second step independently, the study supplied each learned label directly. **All 32 replies reproduced one of two taught edits.** Sixteen returned a numerical function with an optional parameter. Sixteen returned a text-joining function with one parameter and a fixed delimiter. The unused label produced 16 silences.

The changed request needed an optional parameter on the text-joining function. Choosing between these two observed outputs alone could never provide that combination. The check covered the tested labels and training schedules. It leaves other intermediate replies and training methods open. All 24 nonempty live relays agreed with their corresponding supplied-label checks. The signature check parsed the returned functions without executing them.

## Training

Following [pass 327](pass-327.md), Hyp3rF0cu$ v2 selected a comparison of two ways to assign labels. Two references retained 16 lessons and 24 pairs. Each experimental schedule added the same eight first-step examples in the same order, crossing two operations, two subjects and two wordings. Grouping by operation instead of subject changed four labels. Each label appeared four times, twice per wording. The first and last labels, five transitions and all second-step training pairs stayed fixed.

## Results

The independent study tested 11 development requests under four schedules and two opposite label assignments. Native calls had a cap of 64 probes. The [relay](pass-321.md#live-relay) followed a caller-selected path and forwarded the actual first reply unchanged when present.

| Route | Taught edits | Paraphrase | Changed requirement | Controls rejected |
|---|---:|---:|---:|---:|
| Native direct | 0/16 | 0/8 | 0/8 | 56/56 |
| Native autonomous | 0/16 | 0/8 | 0/8 | 56/56 |
| Caller-assisted direct | 8/16 | 0/8 | 0/8 | 56/56 |
| Caller-assisted autonomous | 16/16 | 0/8 | 0/8 | 56/56 |

The direct relay recovered eight silences. The autonomous relay corrected 16 wrong answers. Each route rejected all seven control types across eight presentations each. Every final and intermediate reply matched its counterpart in the pass 327 reference without additions.

Both groupings increased the binding count from 11 to 19. Their first-step precision scores were identical. The changed request stayed at 0.14 and the paraphrase at 0.17. The incomplete paraphrase rose from 0.10 to 0.12, reducing the gap to 0.05. The wrong target rose from 0.12 to 0.13. All stayed below 0.70.

## Reproduction

The run completed 456 calls across 432 fresh restores, including component checks. Native direct medians were 4.84–5.61 ms for the references and 6.55–6.84 ms with additions. Autonomous medians were 2.37–2.61 and 3.43–3.44 ms respectively. Each median covers 22 queries without setup or training. Load varied.

The study used the same revision, library, baseline schedule and two requested threads as [pass 327](pass-327.md#reproduction). SHA-256 prefixes were `241e2815b211` for the runner and `0be93f646cea` for the plan. No typed, rendered, executed or held-out cases were scored.

## Worker attempts

The worker deadline expired before a claim. Two closeouts confirmed that the historical check had run out of time. One also reported a shell startup failure. A separate replay reproduced the prior ranking and checked 120 historical records. These checks added no trials to the independent study.
