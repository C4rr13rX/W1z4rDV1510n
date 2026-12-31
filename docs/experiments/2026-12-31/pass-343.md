# When a second training example silences a reply · December 31, 2026

**Best configuration** · [Caller-assisted autonomous relay](#edit-scores), 32 probes per step. Each schedule scored 4/4 on original wording, 0/4 on new prefixes and rejected 14/14 controls.

## Changing one operation

When we changed the examples for just one operation, only that operation stopped producing first replies. Swapping the training schedules between the two operations moved the silence with them. **No final edit improved.**

In the [earlier study](pass-341.md#training-variety), both operations changed together. Here each operation received three examples with a courtesy prefix. One repeated a single subject three times (AAA). The other replaced the third example with a different subject (AAB). The total number of learned bindings stayed at 30 in all 136 restores.

| Direct integration within the relay | Taught prefix | Prefix new to the subject | Correct final edits from these prefixes |
|---|---|---|---:|
| AAA | 4/4 correct first replies | 4/4 copied the wrong subject | 0/8 |
| AAB | 4/4 silent | 4/4 silent | 0/8 |

All eight AAA first replies matched the earlier repetition condition byte for byte. Introducing a second subject suppressed correct and incorrect replies alike. This result narrows the effect to the operation whose examples changed in this test. We still cannot tell whether the cause was losing one repetition or introducing a competing subject.

## Does example order matter?

A separate comparison gave both operations the same order. A and B identify two subjects within each operation. We compared AAB with ABB and BBA with BAA, changing only the middle example in each pair. Direct integration stayed silent on all 32 taught-prefix and 16 new-prefix presentations. There was no reply from which to infer a preference for the most frequent or most recent subject.

A retrospective check matched 17 requests across two contexts and both methods in six schedules. The restored brain had 29 bindings with one repeated subject per operation, 31 with two subjects and 33 with three. Final answers were byte-identical across all six schedules. This check reused 408 restores and 500 calls, including records from the order comparison. It added no inference.

## Edit scores

Each row gives results **per schedule**. The order comparison tested four schedules and the one-operation comparison tested two. The former tested a second taught subject for each operation, accounting for its larger taught-prefix denominator.

| Comparison | Assisted method | Original wording | Taught prefix | New prefix | Four baseline requests | Controls rejected |
|---|---|---:|---:|---:|---:|---:|
| Order | Autonomous | 4/4 | 8/8 | 0/4 | 4/8 | 14/14 |
| Order | Direct | 0/4 | 0/8 | 0/4 | 2/8 | 14/14 |
| One operation | Autonomous | 4/4 | 4/4 | 0/4 | 4/8 | 14/14 |
| One operation | Direct | 0/4 | 0/4 | 0/4 | 2/8 | 14/14 |

The new-prefix column covers two previously taught requests under two context assignments. The change to the required separator is a separate test within the four baseline requests. It scored **0/16** across methods and schedules in the order comparison and **0/8** in the one-operation comparison. All 112 and 56 negative presentations respectively stayed silent.

## Reproduction and scope

Both independent local development studies used the first rotation of the earlier fixture. Each fresh restore received the fixed training sequence, eight original auxiliary lessons and six interleaved prefixed links in forward order. The caller selected pools 1 → 2 → 4, used either `integrate` or `integrate_autonomous` throughout, forwarded the first response unchanged and stopped on silence. Neither method ran standalone.

Revision `9617b702cf99`, library `146855c52bd3`, checkpoint `f10f19ab181b`, schedule `f3ee660024de`, fixture `b41f5629b46f`, runner `fce834dd2534`, two requested threads. Identifiers are abbreviated Git or SHA-256 hashes.

| Study | Fresh restores | Calls including forwards | Forwards | Design | Results |
|---|---:|---:|---:|---|---|
| Order | 304 | 376 | 72 | `18fc39a3dd68` | `9b9d1fa5d239` |
| One operation | 136 | 172 | 36 | `ab76bc44abe7` | `40faf8d52420` |

The matched replay is recorded under `c64d9b8dfe34`. Hyp3rF0cu$ ranked the development questions before testing. Replaying the final scores found no repairs or damage on matched requests. No configuration was promoted. These trials add no worker, cluster, standalone native, typed, rendered, executed or held-out score.

## Worker passes 342 and 343

All three workers ranked the same frozen input and checked the same 180 historical records in both passes. The [wrong-file correction](pass-341.md#pass-341-correction) still holds. Historical native direct responses were silent twice and native autonomous proposals targeted the wrong file twice.

- **342** · All three opening checks fell below the 3,072 MiB memory minimum. Capacity later cleared for the launch worker, who reported 29 seconds left against the 60-second minimum.
- **343** · Memory cleared for all three. The dispatch check recorded 25 seconds left and blocked all four planned native calls.

Neither pass produced a fresh worker score. The independent development studies above are counted separately.
