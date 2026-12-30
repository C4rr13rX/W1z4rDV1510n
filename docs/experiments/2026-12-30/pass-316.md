# Pass 316 independent coding study · December 30, 2026

## Order test

**The proposed edit stayed wrong even when its formatting changed.** [Pass 315](pass-315.md#joint-test) replaced whole training examples. This study separated two smaller changes within one unrelated example. One reversed the order of two sentences in the training request. The other reversed the order of two fields in the stored reply. Both preserved the original byte counts and frequencies. The stored action and code remained equivalent after parsing.

| Training condition | Primary replies with different bytes vs. original | Different decoded actions |
|---|---:|---:|
| Original | 0/44 | 0 |
| Sentence order only | 0/44 | 0 |
| Reply field order only | 2/44 | 0 |
| Both changes | 2/44 | 0 |
| Repeated original | 0/44 | 0 |

The four changed strings reproduced the training reply’s field order on one exact request under both label assignments in two conditions. The same unrelated edit won each time. This result applies to these reorderings and leaves other features of the training examples untested.

| Route | Correct native edits | Wrong edits | Silent on valid requests | Negative controls rejected |
|---|---:|---:|---:|---:|
| Direct integration | 0/40 | 0 | 40 | 70/70 |
| Autonomous integration | 0/40 | 20 | 20 | 70/70 |

The 20 wrong proposals came from repeated presentations of two exact requests. Each reported confidence 1.0 and an empty composition trace. Autonomous integration remained silent on all ten paraphrases and ten changed requirements. Neither route produced a proposal eligible for execution on a changed requirement.

## Repeatability

The identical originals agreed on all 64 outputs within this study. Compared with the first original in pass 315, all 44 primary replies matched, but **five correct direct diagnostics became misses**. One was a label lookup and four were edits requested with a caller-supplied label.

| Separate diagnostic | Direct | Autonomous |
|---|---:|---:|
| Correct intermediate label | 0/20 | 20/20 |
| Correct edit given a supplied label | 0/20 | 20/20 |
| Unknown labels rejected | 10/10 | 10/10 |

A follow-up alternated the previous and current runners on the unchanged schedule. They agreed on **20/20 paired outputs** across 40 additional calls. Both recovered 0/4 direct labels and 4/4 direct edits given a label. Both recovered 4/4 autonomous labels and 4/4 autonomous edits given a label. Each rejected all four unknowns across the two routes.

The direct supplied-label answers returned on both runners. The comparison found no consistent difference between builds under those conditions. The cause of variation across runs remains open. The follow-up adds no primary calls and leaves the original misses in the record.

## Training dose

A separate design audit found that reducing the background to two distinct lessons while keeping eight presentations changed the total input and reply lengths. Of 6,435 possible selections with repetition from eight lessons, ignoring order, 81 matched both original byte totals. Every match needed at least four distinct lessons. Hyp3rF0cu$ prioritized a revised comparison that matches lengths at every position and balances lesson identities across paired schedules. The audit produced no new inference score.

## Reproduction

Hyp3rF0cu$ ranked the order test before dispatch and the runner comparison separately. Both used [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423), fresh checkpoint copies, two requested threads and a 64-probe cap. The [linked training schedule](pass-311.md#linked-training) retained 16 lessons and 24 training pairs. The research runner applied each change at positions two and six. The two originals bracketed the three variants, whose order rotated across cases and label assignments. Runner SHA-256 prefixes were `5c486c940552` for this study and `a1eebf703e6d` for the earlier comparison runner.

All 320 development calls and 40 follow-up calls exited successfully. Verification covered the build, training inputs, restores, routes, raw answers and grades. The three workers reported expired budgets before fresh measurements. A later archive audit rechecked the 440 primary calls across passes 315 and 316 without adding trials. No typed, rendered, executed or held-out result was recorded.
