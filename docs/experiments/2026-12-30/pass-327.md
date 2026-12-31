# Pass 327 · Does the starting position matter? · December 30, 2026

**Best configuration** · [Caller-assisted autonomous relay](#results), 32 probes per step. All schedules tied, with 40/40 repeats of two taught edits and 0/20 changed requests overall.

Changing the starting position of a training list left every reply and every reported first-step precision value unchanged. The two lists gave different scores for the changed requirement, but neither produced an answer.

## Training

Hyp3rF0cu$ v2 selected this independent development comparison after [pass 326](pass-326.md). Two reference runs used 16 lessons and 24 training pairs. Eight other schedules added 16 first-step examples from one of the two alternating lists in [pass 325](pass-325.md). Each list started at offsets 0, 1, 8 and 9, wrapping around to the beginning. Each rotation kept the exact examples and 15 alternations. Most neighboring pairs stayed together, so other order effects remain possible.

## Results

Each route saw 11 distinct requests under ten schedules and two opposite label assignments. The seven controls covered incomplete, unknown, conflicting, unauthorized and wrong-target requests. Native calls used 64 probes at most. The caller chose the [two-step path](pass-321.md#live-relay) and forwarded only nonempty replies unchanged.

| Route | Taught edits | Paraphrase | Changed requirement | Controls rejected |
|---|---:|---:|---:|---:|
| Native direct | 0/40 | 0/20 | 0/20 | 140/140 |
| Native autonomous | 0/40 | 0/20 | 0/20 | 140/140 |
| Caller-assisted direct | 20/40 | 0/20 | 0/20 | 140/140 |
| Caller-assisted autonomous | 40/40 | 0/20 | 0/20 | 140/140 |

The direct relay recovered 20 silences. The autonomous relay corrected 40 wrong answers reported at confidence 1. All final and intermediate replies matched the corresponding unrotated conditions from pass 325.

## First-step precision

| Examples | Changed request | Incomplete counterpart | Gap |
|---|---:|---:|---:|
| Original training | 0.14 | 0.07 | 0.07 |
| First list | 0.15 | 0.15 | 0.00 |
| Second list | 0.24 | 0.16 | 0.08 |

The second list gained 0.10 on the valid request and 0.09 on its incomplete counterpart. The gap widened by just 0.01. All 180 silent autonomous first calls reported precision below 0.70. These rounded values cannot identify the winning label.

## Reproduction

The independent run completed 1,140 calls across 1,080 fresh restores, including component checks. The memory guard delayed 23 launches. The continuation verified the first 459 records before resuming. Native direct median query times were 4.21–5.13 ms for references and 6.72–7.65 ms with additions. Autonomous medians were 2.07–2.99 and 4.47–5.97 ms respectively. Each median covers 22 presentations and excludes setup and training. Load varied.

The run requested two threads on [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423). SHA-256 prefixes were `146855c52bd3` for the library, `12fe604da76b` for the runner, `f3ee660024de` for the baseline schedule and `afcf36939ee9` for the plan. No typed, rendered, executed or held-out cases were scored.
