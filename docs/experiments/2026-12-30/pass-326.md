# Pass 326 · Scaling to 64 additional examples · December 30, 2026

**Every final reply across 648 restores matched [pass 325](pass-325.md), including every silence.** All intermediate relay replies also matched. The larger training sets increased query time relative to the unchanged references without solving either transfer request.

## Results

Each route saw 11 distinct development requests under six schedules and two opposite skill-label assignments. The seven controls covered missing information, conflict, unknown input, denied permission and an incorrect target.

| Route | Two taught edits correct | Paraphrase correct | Changed requirement correct | Controls rejected |
|---|---:|---:|---:|---:|
| Native direct | 0/24 | 0/12 | 0/12 | 84/84 |
| Native autonomous | 0/24 | 0/12 | 0/12 | 84/84 |
| Caller-assisted direct | 12/24 | 0/12 | 0/12 | 84/84 |
| Caller-assisted autonomous | 24/24 | 0/12 | 0/12 | 84/84 |

The 96 valid native presentations produced 72 silences and 24 wrong edits at reported confidence 1. The [live relay](pass-321.md#live-relay) forwarded only nonempty first replies, unchanged, on the same brain. It recovered 12 direct silences on one taught edit and corrected 24 autonomous errors. No control triggered forwarding. When a separate diagnostic supplied the intermediate label, both routes recovered 24/24 taught edits and rejected the unused label 12/12 times.

## Training

Hyp3rF0cu$ v2 selected the increase from 16 to 64 extra examples using earlier development results. Two reference runs retained the baseline of 16 lessons and 24 training pairs. Four schedules each added 64 distinct requests mapped to an existing label. The edit lessons stayed fixed. Two schedules used a consistent phrase order and two alternated. Both pairs used identical examples in aggregate. The reported binding count rose from 11 to 75.

Across 22 presentations per schedule, median native direct query times were 4.01 and 4.15 ms in the references and 9.94–10.57 ms with additions. Autonomous medians were 2.98 and 1.97 ms in the references and 7.85–8.55 ms with additions. These timings exclude training and restores. System load varied.

## Diagnostic scores

On the autonomous relay, 108/132 first calls stayed silent. All 108 reported atom-level precision below the 0.70 threshold. A and B identify the two phrase orders used in the first additional example.

| Training | Changed requirement | Incomplete version | Paraphrase | Incomplete paraphrase | Wrong target |
|---|---:|---:|---:|---:|---:|
| No additions | 0.14 | 0.07 | 0.17 | 0.10 | 0.12 |
| 64 starting with A | 0.20 | 0.16 | 0.19 | 0.16 | 0.19 |
| 64 starting with B | 0.24 | 0.16 | 0.20 | 0.17 | 0.21 |

Compared with 16 additions, the schedules starting with B gained 0.01 on the paraphrase and 0.04 on the wrong target. The wrong target now scored higher. The best score for the changed requirement stayed at 0.24. These rounded scores cannot identify which label the system would have chosen. Each alternating schedule paired a given opening with only one phrase order, so example selection and presentation order remain difficult to separate.

## Reproduction

The independent study recorded 684 calls across 648 fresh restores, including component checks. A minimum of 3,072 MiB available memory delayed 48 launches. All eventually ran. The cap was 64 for a native call and 32 per relay step. The study requested two threads on [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423). SHA-256 prefixes were `146855c52bd3` for the library, `145caf8b116e` for the runner, `f3ee660024de` for the baseline schedule and `719d206cd9ad` for the plan.

Two worker attempts encountered historical verification timeouts and one encountered a shell startup failure. Their deadlines expired before fresh ranking or inference. A later in-process audit verified 120 historical records and added no trials. This study produced no typed, rendered, executed or held-out scores.
