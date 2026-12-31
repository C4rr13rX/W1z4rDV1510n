# Pass 324 · Phrase order and transfer · December 30, 2026

**Repeating a phrase order did not improve transfer.** Four additional lessons raised the reported binding count from 11 to 15. Every schedule still produced the same final replies on the four main routes.

## Training

Hyp3rF0cu$ v2 selected phrase repetition using [pass 323](pass-323.md) development results. Two reference runs kept its 16 baseline lessons and 24 training pairs. Four other schedules each added four positive examples mapping a request to an intermediate skill label. The edit associated with that label stayed fixed.

Two schedules each used one consistent phrase order. Two alternated the orders, starting on opposite choices. The consistent pair and alternating pair contained the same examples in aggregate. Corresponding examples matched in byte and word counts.

## Results

Each of 11 distinct development requests ran under six schedules and two opposite skill-label assignments. Seven controls covered missing information, conflict, unknown input, denied permission and an incorrect target.

| Route | Two taught edits correct | Paraphrase correct | Changed requirement correct | Controls rejected |
|---|---:|---:|---:|---:|
| Native direct | 0/24 | 0/12 | 0/12 | 84/84 |
| Native autonomous | 0/24 | 0/12 | 0/12 | 84/84 |
| Caller-assisted direct | 0/24 | 0/12 | 0/12 | 84/84 |
| Caller-assisted autonomous | 24/24 | 0/12 | 0/12 | 84/84 |

Across 96 valid single-call presentations, the direct route stayed silent on all 48. The autonomous route returned 24 wrong edits at reported confidence 1 and stayed silent on the other 24. The [live relay](pass-321.md#live-relay) passed each nonempty first reply unchanged to a second call on the same brain. This recovered all 24 taught autonomous edits. No control triggered a second call. When a separate diagnostic supplied the correct intermediate label, both routes returned 24/24 taught edits.

### Where the scores moved

On the autonomous relay's first call, the changed requirement scored 0.14 throughout. Its incomplete counterpart rose from 0.07 to 0.15–0.16 with extra lessons, overtaking the valid request. The paraphrase scored 0.17–0.19 while its incomplete counterpart rose from 0.10 to 0.16–0.17. All remained below the 0.70 threshold. These are rounded best-binding scores. The consistent and alternating pairs had equal means on each reported score.

## Repeatability

The direct relay had recovered 12/24 taught edits in pass 323. It recovered none here, even without extra lessons. An interleaved recheck repeated selected unchanged references from both studies on 24 fresh restores. The direct relay recovered the taught adjustment 8/8 times, isolated label checks succeeded 8/8 times, and missing-information controls stayed silent 8/8 times. Four relay misses and one label miss changed to hits. These 32 calls are separate from the original scores.

A retrospective check grouped first labels for that same adjustment by available memory before launch. The split uses the estimated default emergency boundary of 2,731 MiB, rounded from two thirds of 4,096 MiB.

| Reused observations | Above boundary | At or below boundary |
|---|---:|---:|
| Passes 316–320, isolated checks at cap 64 | 26/26 | 0/24 |
| Passes 321–324 and recheck, isolated and relay first calls at cap 32 | 68/68 | 1/24 |

These are repeated observations of one learned mapping. The prelaunch reading cannot establish memory conditions during inference. The release counter was recorded after the answer. Timing, schedule and other differences remain possible explanations. The association warrants a controlled repeat with stable memory headroom.

## Reproduction

The main study used 648 fresh restores and 672 calls, including the separate component diagnostics. The single-call cap was 64 and the relay allowed two calls of up to 32 each. The study requested two threads on [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423). SHA-256 prefixes were `146855c52bd3` for the library, `145caf8b116e` for the runner, `65d9270e02ed` for the schedule and `0f6c67d98a8f` for the plan.

A separate worker opening check failed because its time budget had expired. It added no fresh ranking or inference. The independent study produced no typed, rendered, executed or held-out scores.
