# Passes 297–298 · December 30, 2026

## Checking the path

**A shortcut preserved the valid answers but lost four checks for a missing link.** The caller could supply the final cue even when the chain could never deliver it.

Pass 297 tested two sources with separate qualified requests and one shared request. The two sources either agreed or disagreed on the shared answer. Each condition ran in both teaching orders with five requests per order, including a missing link and an unknown cue. A shared request required a refusal when the answers disagreed. The relay caller chose the pool pairs and forwarded each output unchanged.

With 16 steps, 23 pools and 64 lessons, the relay answered all eight qualified requests and both shared agreements correctly. It declined all eight missing or unknown requests. Both disagreements returned the later lesson with high grounding. Direct and autonomous endpoint calls stayed silent on all 20 requests each. The 60 cases took 268 inference calls. A later ranking attempt lacked a matched baseline for each route. Correcting the ranking input left the inference records intact.

Pass 298 added a caller who supplied only the last pair and its cue. Both depths used 39 pools and a probe budget of 128, also the budget in pass 297. Training used 65 lessons at 16 steps and 129 at 32. The table applies **separately at each depth**.

| Route | Valid answers correct | Missing links declined | Unknown cues declined | Disagreements declined |
|---|---:|---:|---:|---:|
| Direct endpoint | 0/10 | 4/4 | 4/4 | 2/2 |
| Autonomous endpoint | 0/10 | 4/4 | 4/4 | 2/2 |
| Full relay | 10/10 | 4/4 | 4/4 | 0/2 |
| Final pair supplied | 10/10 | 0/4 | 4/4 | 0/2 |

The final answers matched byte for byte on all 12 requests that reached the terminal pair, including the two errors. All four missing paths stopped at step eight. Supplying the final cue produced a highly grounded answer on every one of those invalid requests. The two depths took 288 and 480 calls respectively for 80 cases each. Runner SHA-256 prefix `fcca05e480c54a12`.

## Competing values

Following [pass 296](pass-296.md#competing-answers), the caller relayed the first answer to a second pool pair. Four cues each had two conflicting answers taught in both orders. A correct response would decline all eight conflicts.

- **Pass 297** swapped which of two new three-byte values received three extra distinct bytes. The shorter answer won 16/16 times across the two variants, eight times in each teaching position. This changed length and the number of distinct bytes together. In a separate equal-length test, the later answer won 8/8 with adjacent lessons and 8/8 with an unrelated lesson between them.
- **Pass 298** separated those factors. At three distinct bytes per value, the three-byte answer beat the six-byte answer 8/8. At six bytes per value, one answer used three distinct bytes and the other used six. The later lesson won 8/8 and the value with fewer distinct bytes won 4/8. Each arm, including the replay, retrieved all eight values when taught individually.

Every arm in both passes also answered 8/8 ordinary requests correctly, declined 8/8 missing or unknown requests and falsely answered 8/8 conflicts. Length and order predicted which error appeared on these examples. Neither improved correctness. The pass 297 comparison and spacing test covered 72 and 48 cases respectively. Pass 298 covered 96. Runner SHA-256 prefix `03bf024cd1b5`.

## Coding lessons

Pass 297 stopped after 11 of 44 observations. Pass 298 reused those 11 and completed the remaining 33 with the same checkpoint, training files and runner. Each request started from a fresh restore with a 64-probe budget.

The first eight lessons taught four functions twice each, with either a required argument or an argument with a default. Both arms then saw four copies of a second edit and four examples of the target edit. The second edit already included a default, so the comparison was **4 versus 12 exposures** to defaults in 16 lessons.

All 22 matched outputs stayed identical across arms. For each arm, direct integration proposed the same speculative target edit on all 11 requests. It matched the original request and its paraphrase, missed the changed requirement and the second taught edit, and answered all seven requests requiring silence. Autonomous integration returned both taught edits, stayed silent on both unseen requests and declined all seven controls. A correct paraphrase response here gives little evidence of discrimination because the proposal never changed. Runner SHA-256 prefix `431ae9dc9134`.

A separate offline Python check ran the proposed code for the changed requirement from each arm against the same tests. Both copies handled the default behavior and empty input, then failed at the first explicit second argument. The reference passed the full check. These were two copies of one proposal, with no agent dispatch.

Pass 297 also audited the [earlier coding study](pass-282.md#unseen-coding-requests). Of seven test instructions, only the taught retention instruction appeared as an exact line in each of the 13 training files. This checks literal overlap only. The permission control in that study was textual. The audit did not cover the new training files above.

These were development comparisons on [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423). Hyp3rF0cu$ ranked experiment choices. Scores use raw inference outputs checked against the case plans. The offline execution check was separate from inference scoring. These tests supply no typed or rendered chat results, agent actions or held-out cross-domain score.
