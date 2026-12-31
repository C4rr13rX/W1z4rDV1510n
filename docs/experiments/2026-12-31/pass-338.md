# Coding experiments during passes 335–338 · December 31, 2026

**Best configuration** · [Caller-assisted autonomous relay](#wording-test), 32 probes per step, no operation labels. The relay recovered 16/16 taught edits across eight requests and 0/16 after a prefix change. It rejected 14/14 controls.

## Wording test

The relay could use a ten-byte intermediate message to retrieve a stored edit. A short courtesy prefix stopped it **before it produced the message**. The edit itself, the training and the rest of the input bytes stayed fixed.

The caller selected pools 1 → 2 → 4. It passed the actual first reply unchanged and stopped on silence. Each of eight training requests appeared under two context assignments. Each row below covers 16 presentations from fresh restores.

| Method at each step | Input | Correct first message | Correct edit | Median first call |
|---|---|---:|---:|---:|
| Autonomous | Exact | 16/16 | 16/16 | 6.97 ms |
| Autonomous | Prefixed | 0/16 | 0/16 | 4.19 ms |
| Direct | Exact | 0/16 | 0/16 | 6.27 ms |
| Direct | Prefixed | 0/16 | 0/16 | 7.16 ms |

All first-step misses were silent. The shorter median for prefixed autonomous calls reflects failure before forwarding. Each route also repeated the original four valid requests and seven controls under both assignments. Autonomous recovered 4/8 and direct 2/8. Both rejected 14/14 controls. All 44 original traces matched the earlier relay. The 32 exact first replies matched the isolated tests below.

### Why more probes alone cannot help these cases

The autonomous route checks binding precision before it uses the derivation budget. All 16 prefixed presentations stopped at the atom tier. Fourteen reported 0.09 precision and two reported 0.11 against a threshold of 0.70. The wrong-file control reached 0.12 twice. A cutoff low enough to admit even one of these variants would also admit that control to the next stage. Admission alone does not predict a returned edit.

A December 31 retrospective checked the position comparison. For each training input, count equal bytes at the same offsets up to the shorter length. Divide that count by the training length for precision and by the observed length for recall. Rank candidates by the product. Adding a prefix shifts the remaining bytes even when their order is unchanged.

This calculation matched displayed precision and score on all 34 low-precision first calls in this panel and 72 in an earlier four-schedule archive. Tolerances were 0.00501 for rounded precision and 0.000001 for score. The remaining 36 exact hits had confidence 1 and do not establish which tier matched. These are checks of existing records, with no new inference or benchmark credit. The independent calculation predicts scores only.

## Isolated recall

The preceding study queried pools 1 → 2 and 2 → 4 on separate restores. The second query received the stored message directly. Each schedule used the same eight auxiliary lessons and two context assignments.

| Extra message-to-label links | Autonomous first message | Autonomous edit given message | Direct first message | Direct edit given message |
|---|---:|---:|---:|---:|
| None | 16/16 | 16/16 | 0/16 | 0/16 |
| Consistent operation labels | 16/16 | 0/16 | 0/16 | 0/16 |
| Same mapping with label names exchanged | 16/16 | 0/16 | 0/16 | 0/16 |

Adding labels displaced all 32 previously correct autonomous edit responses with the assigned label. Direct inference returned the assigned label 13 times and the other label 19 times. The original control requests and the unused label were rejected on 96/96 presentations. The 168 repeated reference checks are included in the 360 calls.

## Shared operation labels

The first study extended the [second message change](pass-334.md). It kept 16 lessons forming 24 training pairs, then added eight auxiliary requests, each linked to a ten-byte message and from there to an edit. One baseline had no further links. Eight variants added one label per message, using four mappings and two label assignments.

### Did a label represent the operation?

The caller supplied four messages directly to pool 2. Two operations and two subjects formed two familiar pairings and two unfamiliar pairings. A rule based on the opposite subject label can look correct on both unfamiliar pairings. Checking all four exposes the difference.

| Direct integration, 32 probes | Unfamiliar correct | Familiar correct | All four correct |
|---|---:|---:|---:|
| Consistent labels | 7/8 | 3/8 | 0/4 |
| Shuffled labels | 5/8 | 4/8 | 0/4 |
| Nearer example carries the exception | 3/8 | 3/8 | 0/4 |
| More distant example carries the exception | 4/8 | 5/8 | 0/4 |

Each mapping used two context assignments and two label assignments. Under consistent training, changing just the subject changed 6/8 replies. Changing just the operation changed 2/8. The 64 observations in this analysis are part of the 252 supplied-input checks. The 7/8 result does not establish operation transfer.

Autonomous inference stayed silent on all 36 unfamiliar presentations. Across both methods, taught one-byte labels retrieved 72/72 edits and an unused label was rejected 36/36 times.

### Full requests

Each of the nine schedules used two context assignments. Per assignment there were two taught requests, one paraphrase, one changed requirement and seven controls covering missing, conflicting, unknown, denied and wrong-file cases. Native inference used 64 probes from pool 1 to 4. The caller-assisted relay used 32 per step.

| Route | Taught | Paraphrase | Changed requirement | Valid silent | Valid wrong | Controls rejected |
|---|---:|---:|---:|---:|---:|---:|
| Native direct | 0/36 | 0/18 | 0/18 | 72 | 0 | 126/126 |
| Native autonomous | 0/36 | 0/18 | 0/18 | 36 | 36 | 126/126 |
| Assisted direct | 18/36 | 0/18 | 0/18 | 54 | 0 | 126/126 |
| Assisted autonomous | 36/36 | 0/18 | 0/18 | 36 | 0 | 126/126 |

All nine schedules tied on full requests. The caller recovered 18 direct silences and corrected 36 autonomous errors. Every successful relay forwarded a one-byte label. None of these 396 relays produced a ten-byte message. The [wording test](#wording-test) used the separate auxiliary requests to check that capability. Repetitions across schedules are dependent.

## Verification and worker attempts

These independent development studies used revision `9617b702cf99`, library `146855c52bd3`, schedule `f3ee660024de` and two requested threads. Each restore began at the pinned checkpoint. Hyp3rF0cu$ v2 ranked the label comparison first and included each later diagnostic in a tie. The table gives SHA-256 prefixes. A live relay uses a second call only after a nonempty first reply.

| Study | Restores | Calls | Runner | Plan or design | Results |
|---|---:|---:|---|---|---|
| Shared labels | 1,116 | 1,170 | `441f8078fdf2` | `eafc06b7d1f9` | `8d5bee995f1a` |
| Isolated recall | 360 | 360 | `a3513f9533fe` | `2347df3989e4` | `b6df6de2224d` |
| Wording test | 108 | 130 | `321a5c04c626` | `cdd788aa0e5f` | `6a4c6e094fb4` |

The first study included 792 full requests, 72 first-step checks and 252 supplied inputs. Reindexing and retrospective analysis added no calls. No worker or cluster inference is included. No code ran from the proposed edits. Typed and rendered outputs were unscored. These trials do not establish held-out performance.

| Worker pass | Verified stopping point |
|---|---|
| 335 | A timeout and incomplete prerequisite reads or clock checks prevented the workers from claiming a run. |
| 336 | Two required reads were truncated. One shell failed to initialize under memory pressure. |
| 337 | One worker ranked the input and checked 80 historical rows. Only 18 seconds remained against the 60-second launch minimum. |
| 338 | All three workers ranked the same input and checked the same 180 historical rows. Available memory at launch and retry was 2,019 and 2,655 MiB against a 3,072 MiB minimum. |

No fresh worker inference was verified in these passes. Blocked attempts receive no score.
