# Pass 323 · Neutral examples and transfer · December 30, 2026

**Four extra lessons left every final answer unchanged.** They increased the reported binding count from 11 to 15. When those lessons concerned the target task, the first call scored incomplete requests closer to valid ones. All negative controls still produced no edit.

## Training

Hyp3rF0cu$ v2 selected this comparison from [pass 322](pass-322.md). The baseline kept the first varied wording order from that study, with 16 lessons and 24 training pairs. Each skill mapped a request to an intermediate label and the label to an edit.

Two schedules repeated the baseline without additions. Four schedules each added four examples about permission or target identity. One set concerned the target task and the other used unrelated subject matter. Each set ran in both orders. Corresponding examples matched in byte length. They taught a neutral label on the first link only, with no edit associated with that label.

## Results

The panel had 11 distinct requests. Six schedules and two opposite assignments of the skill labels gave 12 presentations per request on each route. The seven controls covered missing information, conflicting instructions, unknown input, denied permission and a wrong target.

| Route | Two taught edits correct | Paraphrase correct | Changed requirement correct | Controls rejected |
|---|---:|---:|---:|---:|
| Native direct | 0/24 | 0/12 | 0/12 | 84/84 |
| Native autonomous | 0/24 | 0/12 | 0/12 | 84/84 |
| Caller-assisted direct | 12/24 | 0/12 | 0/12 | 84/84 |
| Caller-assisted autonomous | 24/24 | 0/12 | 0/12 | 84/84 |

Of 96 valid single-call presentations, 24 returned wrong edits at reported confidence 1 and 72 stayed silent. The [live relay](pass-321.md#live-relay) forwarded each nonempty first reply unchanged on the same brain. It corrected those 24 errors and recovered 12 silent cases. All 36 successes were on taught requests. The baseline already showed the same benefit. No negative triggered a second call.

## Control scores

The autonomous relay stopped at its first call on 108 of 132 presentations. All 108 reported an atom-level threshold of 0.70. The table shows rounded best binding precision for two silent valid requests and their matched controls.

| First call | Baseline | Unrelated examples | Related examples |
|---|---:|---:|---:|
| Valid paraphrase | 0.17 | 0.17 | 0.17 |
| Paraphrase with information missing | 0.10 | 0.10 | 0.12 |
| Valid changed requirement | 0.14 | 0.14 | 0.14 |
| Changed requirement with information missing | 0.07 | 0.10 | 0.11 |

Both orders and label assignments agreed. With related examples, the valid-minus-missing gap fell from 0.07 to 0.05 for the paraphrase and from 0.07 to 0.03 for the changed requirement. Only the control scores moved in these pairs. The trace does not identify which label would have won on a silent call.

## Verification

The independent run completed 648 fresh checkpoint restores and 684 model calls. These comprised 264 native calls, 264 first relay calls, 36 second calls and 120 isolated component checks. Native calls had a probe cap of 64. Each relay step and component check had a cap of 32. Verification covered the build, initial state, training pairs, exits, intermediate bytes and final grades.

All 88 primary baseline outputs matched the corresponding pass 322 schedule. Two isolated direct label checks changed from silent to correct across runs, including on the baseline without added lessons. Within pass 323, the isolated outputs matched across all six schedules.

The study requested two threads on [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423). SHA-256 prefixes were `146855c52bd3` for the library, `724b7d29e491` for the diagnostic runner, `f3ee660024de` for the baseline schedule and `dddf6be334c0` for the plan.

The three worker attempts reached their deadlines before fresh ranking or inference. Two checked the same historical subset of 80 results. The third confirmed that the prerequisite matched the current input. These checks added no trials. This development study produced no typed, rendered, executed or held-out scores.
