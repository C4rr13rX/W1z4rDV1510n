# Pass 325 · Sixteen extra examples and a memory check · December 30, 2026

The caller-assisted direct route recovered one taught edit on **12/12 presentations**, up from 0/12 in [pass 324](pass-324.md#repeatability). Both unchanged reference runs recovered it too. The extra lessons therefore get no credit for the recovery. The result matches [pass 323](pass-323.md#results).

## Results

Each of 11 distinct development requests appeared under six training schedules and two opposite skill-label assignments. Seven controls covered missing information, conflict, unknown input, denied permission and an incorrect target.

| Route | Two taught edits correct | Paraphrase correct | Changed requirement correct | Controls rejected |
|---|---:|---:|---:|---:|
| Native direct | 0/24 | 0/12 | 0/12 | 84/84 |
| Native autonomous | 0/24 | 0/12 | 0/12 | 84/84 |
| Caller-assisted direct | 12/24 | 0/12 | 0/12 | 84/84 |
| Caller-assisted autonomous | 24/24 | 0/12 | 0/12 | 84/84 |

Of 96 valid native presentations, 72 stayed silent and 24 returned wrong edits at reported confidence 1. The [live relay](pass-321.md#live-relay) forwarded each nonempty first reply unchanged on the same brain. It recovered 12 direct silences and corrected the 24 autonomous errors. No control triggered forwarding.

Isolated direct label checks on the recovered skill rose from 8/12 to 12/12. The other skill still gave no direct label in 12 attempts. When a separate diagnostic supplied the intermediate label, both routes produced 24/24 correct taught edits and rejected the unused label 12/12 times.

## Training

Hyp3rF0cu$ v2 selected the increase from four to sixteen extra examples using prior development results. Two runs kept the original 16 lessons and 24 training pairs. Four schedules each added 16 requests mapped to a taught label without adding edit examples. Two kept one phrase order throughout and two alternated orders. The two pairs used the same examples in aggregate. Reported bindings rose from 11 to 27. All schedules produced identical first replies and final answers.

A new prelaunch check deferred three launches until at least 3,072 MiB of memory was available. All ran, with a minimum recorded availability of 3,136 MiB. Timing and other running conditions varied, so the recovery does not establish a causal effect of memory.

## Diagnostic scores

The autonomous relay stayed silent at its first step on 108/132 presentations. All 108 reported atom-level precision below the unchanged 0.70 threshold. The table pairs the changed requirement with an incomplete version. A and B denote two ways to order the same phrases in a training request.

| Training | Valid | Incomplete | Difference |
|---|---:|---:|---:|
| No additions, both references | 0.14 | 0.07 | +0.07 |
| Four additions, starting with B, pass 324 | 0.14 | 0.16 | −0.02 |
| Sixteen additions, starting with B | 0.24 | 0.16 | +0.08 |
| Sixteen additions, starting with A | 0.15 | 0.15 | 0.00 |

The largest gap exceeded the unchanged reference by only 0.01. Each group of two augmented schedules included one consistent and one alternating order. The comparison cannot isolate initial order from the particular examples included.

Across 22 presentations per schedule, median native direct query times were 3.85–4.16 ms for the references and 5.62–5.91 ms with additions. Native autonomous medians were 2.23–2.31 ms and 3.46–4.24 ms respectively. These measurements exclude training and restore time.

## Reproduction

The independent study used 648 fresh restores and 684 calls including diagnostic checks. Native calls had a cap of 64 and relay calls had a cap of 32 per step. Two threads were requested on [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423). SHA-256 prefixes were `146855c52bd3` for the library, `145caf8b116e` for the runner, `f3ee660024de` for the baseline schedule and `e0dda76102a9` for the plan.

The three worker attempts ran out of time before fresh ranking or inference. One verified 120 historical records. Those checks added no trials. There were no typed, rendered, executed or held-out scores.
