# Pass 260 · December 29, 2026

## Event training across revisions

**Joint training produced one constant response per revision.** The October build always returned reinstatement. The later build always returned a grant. Neither distinguished a valid history from missing, crossed or unknown evidence.

Pass 260 added 24 historical trials to the [24 development trials from pass 259](passes-258-259.md#event-training). Each revision ran the same eight scenarios in three conditions. Every trial started with a fresh five-pool brain, 72 training episodes and a 128-probe budget. The two native conditions used the same frames and varied which frames appeared together. The assisted condition supplied a combined lookup key.

| Route | Revision | Valid hits | Wrong | Silent on valid | Controls declined |
|---|---|---:|---:|---:|---:|
| Native, separate episodes | Both, each | 0/5 | 0 | 5 | 3/3 |
| Native, joint episodes | October | 2/5 | 3 | 0 | 0/3 |
| Native, joint episodes | Later | 1/5 | 4 | 0 | 0/3 |
| Caller-assisted key | Both, each | 5/5 | 0 | 0 | 2/3 |

The one-hit drop hides three changes. The later build recovered the valid neighboring request and lost both arrival orders of the reinstatement history. Both builds missed withdrawal in either order. The assisted key still accepted reinstatement from the wrong scope. Separate training declined the controls by staying silent on every request.

The matched fixture and probe had SHA-256 prefixes `ab47b664a9175da0` and `89eaa7b10217d97a`. Both builds and both probes exited successfully. The table counts each recorded request once.

| Revision | Event executable SHA-256 prefix | Room executable SHA-256 prefix |
|---|---|---|
| [October d57d0580](https://github.com/C4rr13rX/W1z4rDV1510n/commit/d57d0580c17e654f659979d4f8b7c08bbeb8dcc2) | `5e87633c88a541c8` | `3b6ac079bc709478` |
| [Later 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423) | `f9ee08c3b6390e99` | `4d5e99d0f38d21fd` |

## Seed recall and room actions

Pass 260 regraded eight saved turns from pass 170. Each revision crossed seed installation on or off with a recall check present or absent before the turn. The room was a simulated token inventory. The harness tracked the spare supply, the neighbor’s balance and the player’s balance, in that order.

With the seed installed, each turn recalled 21/21 taught pairs afterward. Without it, each recalled 0/21. **All eight native turns emitted both actions**, giving a spare token and taking a token from the neighbor. Applying both changed the inventory from (1, 1, 0) to (0, 1, 1). A separately called resolver selected only the gift in all eight turns. Applying that choice produced (0, 2, 0). The harness performed both state updates. This replay adds no independent trials.

## Pending comparisons

The depth-256 caller-assisted relay test prepared ten cases that exchanged the identities of two midpoint pool pairs. The pass deadline arrived before any case ran. The teaching-order test also had no verified result at closeout. Neither contributes an accuracy score. These development studies leave held-out cross-domain integration, typed and rendered chat, and autonomous code execution unmeasured.
