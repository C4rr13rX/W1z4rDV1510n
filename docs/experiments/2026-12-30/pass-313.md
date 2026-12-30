# Pass 313 and pass 312 follow-up · December 30, 2026

**One wrong answer followed the lesson that supplied it.** Changing where the brain saw the lesson had left the answer unchanged. Changing what the lesson taught changed the edit the brain proposed. The proposal remained wrong.

## Lesson replacement

Pass 313 used the [linked training schedule](pass-311.md#linked-training). A different coding example replaced both presentations of one unrelated skill, in lessons two and six. The two examples had equal prompt lengths and equal response lengths. Both the cue and the edit changed, so the study cannot say which feature drove retrieval.

For each request, the study interleaved the replacement schedule with two copies of the original. The unchanged copies matched on all 64 outputs. The replacement changed two outputs, both on the autonomous route.

| Exact request | Original training | Replacement training |
|---|---|---|
| First skill, both label assignments | Previous unrelated edit twice | New unrelated edit twice |
| Second skill, both label assignments | A different unrelated edit twice | Same unrelated edit twice |

All 12 autonomous exact proposals across the three conditions carried confidence 1.0 and an empty composition trace. Neither skill gained a correct answer. The two changed outputs represent one request under two label assignments.

## Baseline drift

The earlier [pass 312 comparison](pass-312.md#training-order) exchanged two lessons in even positions. A follow-up rotated the first four lessons by one place in both repetitions, moving both sources of wrong edits into odd positions. **None of the 64 paired outputs changed.**

A separate comparison of identical training schedules exposed a reproducibility problem. Six direct checks went from correct to silent and back to correct when the baseline was run again in reverse launch order. Two tested prompt-to-label retrieval and four tested edits from caller-supplied labels. All 44 primary prompt-to-edit outputs remained identical across the three baselines.

| Six affected checks | Earlier original | Rotation study original | Reverse launch repeat |
|---|---:|---:|---:|
| Correct | 6/6 | 0/6 | 6/6 |
| Available memory before launch, MiB | 3,088–3,552 | 2,092–2,713 | 2,888–3,423 |
| Residents released after answering | 0 | 2–7 | 0 |

A retrospective review of 176 saved checks from eight studies found a similar association. In the linked subset, direct lookup from known supplied labels succeeded on 20/20 calls with zero releases and 0/8 with positive releases. An earlier training setup included a correct answer with positive releases. Cleanup happens after the answer. Memory availability and launch order varied together, and the repeat contained only zero-release cases. The observations do not establish cause or justify excluding any calls.

## Results by route

The following primary counts apply to each of the six conditions across the two studies, including repeats. Each condition had 44 native prompt-to-edit calls, eight separate native label checks and 12 caller-assisted edit checks.

| Primary outcome per condition | Direct | Autonomous |
|---|---:|---:|
| Correct exact edits | 0/4 | 0/4 |
| Wrong exact edits | 0/4 | 4/4 |
| Silent exact requests | 4/4 | 0/4 |
| Silent paraphrases and changed requirements | 4/4 | 4/4 |
| Negative requests rejected | 14/14 | 14/14 |

On separate restores, autonomous integration retrieved 4/4 labels and 4/4 edits from supplied labels in each condition. Direct integration scored 0/4 on both checks except in the reverse launch repeat, where it recovered 2/4 labels and 4/4 edits. Both routes rejected both unknown labels in every condition.

## Reproduction

The two independent development studies used [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423), runner SHA-256 prefix `a1eebf703e6d`, a fresh three-pool checkpoint copy per call, two requested threads and a 64-probe cap. The 16 lessons taught 24 pairs. The final eight each taught prompt to label followed by label to edit. Hyp3rF0cu$ ranked each training comparison before dispatch.

All 384 new calls exited successfully. The rotation comparison accounted for 128, its separate repeat for 64 and the replacement comparison for 192. Checks covered checkpoint and schedule hashes, training records, raw answers and controls. The retrospective review reused existing cases. No proposed code ran. No typed, rendered or held-out results were scored.

The pass 312 seed-loop closeout and the pass 313 seed-loop and integration closeouts recorded deadline limits before fresh inference. Their prerequisite checks and historical replays contributed no new performance scores.
