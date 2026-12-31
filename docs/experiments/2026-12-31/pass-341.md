# Coding transfer and target accuracy · December 31, 2026

**Best configuration** · [Caller-assisted autonomous relay](#training-variety), 32 probes per step, either training mix. Exact edits 16/16, new wording 0/16, controls rejected 56/56 per mix.

## Training variety

Repeating an example made the direct integration method more likely to name a subject from training. On all 16 presentations of new wording it identified the operation but substituted the wrong subject. Varying the examples yielded 16 silent first steps instead. **Neither mix produced a correct edit on the new wording.**

The study rotated eight taught requests across two operations. For each rotation, one subject per operation kept its original training but received no training with a courtesy prefix. The other examples supplied six extra request-to-message links. For each operation, one mix repeated a single subject three times and the other showed three subjects once each. Both added the same number of input bytes. Each request appeared under two context assignments.

The caller selected pools 1 → 2 → 4, forwarded only the actual first reply and stopped on silence. Both rows below describe assisted runs. The direct method used `integrate` at each step. The autonomous method used `integrate_autonomous`. Final scores were identical for the two mixes, so each cell gives the result **per mix**.

| Method | Original wording | Prefix taught | Prefix new to subject | Original four requests | Negative controls rejected |
|---|---:|---:|---:|---:|---:|
| Autonomous | 16/16 | 16/16 | 0/16 | 16/32 | 56/56 |
| Direct | 0/16 | 0/16 | 0/16 | 8/32 | 56/56 |

The four original requests and seven controls ran under both assignments in all four rotations. The changed coding requirement scored 0/8 in every method and mix. On a separate paraphrase, repetition also produced the wrong intermediate subject in both contexts. The second step stayed silent. Varying the training examples neither repaired nor damaged a final edit.

### Can confidence identify the wrong subject?

Each wrong first message had a matched trial where that same message was correct for the trained subject. All 16 pairs shared the highest grounding tier and the speculation flag. In eight pairs, **both messages had confidence 1.0**. Confidence alone could not separate those errors from correct first messages. None of these direct-method pairs produced a final edit.

## One space at a time

Moving one space changed where the autonomous relay stopped. The [previous wording test](pass-338.md#wording-test) used a longer prefix. Here the same eight requests appeared twice per condition.

| Input | Autonomous first step | Correct edits | Median first call |
|---|---|---:|---:|
| Exact | 16 correct messages | 16/16 | 8.52 ms |
| Courtesy prefix | 16 precision rejections | 0/16 | 4.00 ms |
| Leading space | 16 precision rejections | 0/16 | 3.24 ms |
| Trailing space | 16 reached pool 2 without an active target | 0/16 | 60.24 ms |

The direct method returned no first message in any of these 64 presentations. On the original requests the autonomous relay scored 4/8 and the direct relay 2/8. Both rejected 14/14 controls. The timings describe different stopping points and exclude setup.

On 86 separate restores, the matcher reported precision and recall without requesting an answer. All 64 measurements on the eight taught requests matched the position-based predictions. A leading space kept precision below 0.70. A trailing space preserved precision at 1.0 but reduced recall to 82/83 or 109/110, eight times each. Both fall below the 0.999 exact-match requirement. That rules out an exact match by this test. It does not establish which internal branch the earlier live call took. All 14 negative observations stayed below the initial precision cutoff.

## Pass 341 correction

A worker summary credited two historical native writes as successful skill recall. Both targeted files other than the ones requested. Checking the original response bytes against the two requested edits gives the following results.

| Historical route | Probe budget | Writes proposed | Correct edits |
|---|---|---:|---:|
| Native direct | 64 | 0/2 | 0/2 |
| Native autonomous | 64 | 2/2 | 0/2 |
| Caller-assisted autonomous | 32 per step | 2/2 | 2/2 |

These six records came from the earlier aligned AB schedule. The review corrects the interpretation of those records. It adds no inference or execution and leaves the original grades intact.

## Verification and worker attempts

The independent development studies used revision `9617b702cf99`, library `146855c52bd3`, checkpoint `f10f19ab181b`, schedule `f3ee660024de` and two requested threads. The table gives SHA-256 prefixes. Each restore started from the same checkpoint.

| Study | Restores | Answer calls | Runner | Design | Results |
|---|---:|---:|---|---|---|
| Space position | 172 | 194 | `8976b4b12483` | `c92d81ea1bf2` | `273c3d7b3dcb` |
| Binding measurements | 86 | 0 | `5dc2a967ad1d` | `75be77a4707e` | `1cb8d16f1a35` |
| Training variety | 544 | 690 | `fce834dd2534` | `49bad8c4121e` | `3dfe6c7e5e71` |

The training study finished during pass 342 after memory and time pauses. Its 690 calls include 146 forwards. The earlier partial count is included once. Hyp3rF0cu$ v2 replayed the final outcomes by method and context. All four comparisons tied. No configuration was promoted. These local trials include no cluster or worker inference, no executed edits and no typed, rendered or held-out scores.

| Worker pass | Verified stopping point |
|---|---|
| 339 | The guarded clock check timed out. A manual rank and historical audit completed. The launch worker had 2,286 MiB available against a 3,072 MiB minimum. |
| 340 | The clock check timed out again. Ranking and the historical audit completed, with 26 seconds left at dispatch. |
| 341 | Guarded ranking succeeded. Dispatch had 55 seconds left against the 60-second minimum. |

All three workers ranked the same frozen input in each pass. Rechecking the same 180 historical rows added no new trials. No fresh worker skill runs were verified for passes 339–341. Blocked attempts receive no score.
