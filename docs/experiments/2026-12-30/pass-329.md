# Pass 329 · Learning from incomplete requests · December 30, 2026

**Best configuration** · [Caller-assisted autonomous relay](#results), 32 probes per step. All schedules tied at 16/16 repeats of two taught edits overall, 0/8 changed requests and 56/56 controls rejected.

## Training

Could examples with an unspecified target teach the brain when to decline an edit? Hyp3rF0cu$ v2 selected this comparison before training. Two reference schedules used the same 16 lessons and 24 training pairs. Each experimental schedule added the same 16 first-step requests in the same order. Eight requests named a file and eight left it unspecified.

One schedule assigned all incomplete examples to a third label with no associated edit. The other swapped the assignments within four pairs, changing eight labels. Both kept label frequencies, first and last labels, transition counts, summed positions per label and byte totals equal. Second-step training stayed fixed. The study also reversed the two edit labels.

## Results

**Neither assignment changed a first or final reply.** Each row covers four schedules and two label mappings applied to the same four valid requests and seven controls. The native calls used 64 probes. The [caller-assisted relay](pass-321.md#live-relay) chose the two steps and forwarded each nonempty reply unchanged.

| Route | Taught edits | Paraphrase | Changed request | Valid silent | Valid wrong | Controls rejected |
|---|---:|---:|---:|---:|---:|---:|
| Native direct | 0/16 | 0/8 | 0/8 | 32 | 0 | 56/56 |
| Native autonomous | 0/16 | 0/8 | 0/8 | 16 | 16 | 56/56 |
| Assisted direct | 8/16 | 0/8 | 0/8 | 24 | 0 | 56/56 |
| Assisted autonomous | 16/16 | 0/8 | 0/8 | 16 | 0 | 56/56 |

The direct relay recovered eight silences. The autonomous relay corrected 16 wrong replies. Neither damaged a correct reply. All 112 relay control presentations stopped at the first call. These are new trials, separate from the [audit of pass 328](pass-329-audit.md).

Bindings increased from 11 to 27. In the first autonomous step, reported precision stayed at 0.14 for the changed request and 0.07 for its incomplete counterpart. The wrong-file control rose from 0.12 to 0.13 in both enlarged schedules. All remained below 0.70. Supplying the labels directly produced one of the two taught edits in 32/32 checks and silence on the third label in 16/16.

## Reproduction

The independent study completed 456 calls across 432 fresh restores, including component checks. A memory guard stopped the initial run before the next launch. The continuation verified 170 completed records and ran the remaining 262 once. Both continuation and scoring succeeded. No typed, rendered, executed or held-out cases were scored.

Each native median covers 22 queries, excluding setup and training. Direct medians were 5.59–5.61 ms for the references and 10.50–11.00 ms with additions. Autonomous medians were 2.72–4.04 and 5.40–6.19 ms respectively. Load varied across the interruption.

Revision `9617b702cf99` used two requested threads. SHA-256 prefixes were `146855c52bd3` for the library, `a993b8939862` for the runner, `f3ee660024de` for the reference schedule, `c77c88cc9aa6` for the plan and `ff34787ae105` for the verified results.

## Pass 330 worker window

No worker claimed a trial within 900 seconds. Two independent ranking replays selected output composition. The historical check verified 80 earlier records, but available memory was below the 3,072 MiB minimum on both checks. The design review matched eight pairs by operation and length. This preparation produced no new inference or accuracy score.
