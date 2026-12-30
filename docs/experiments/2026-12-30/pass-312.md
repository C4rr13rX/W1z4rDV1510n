# Pass 312 independent studies · December 30, 2026

**The same two wrong edits persisted through both changes to training order.** Each exact request still elicited its own unrelated edit from autonomous integration, with reported confidence 1.0 and an empty composition trace. No proposal was executed.

## Training order

Both development studies started from the [linked training in pass 311](pass-311.md#linked-training). They kept the same three pools, 16 lessons and 24 training pairs. Each study used a fresh baseline and changed one aspect of the schedule.

| Comparison | Single change | Outputs that changed |
|---|---|---:|
| Order within a lesson | In the last eight lessons, teach label to edit before prompt to label instead of after it. | 0/64 |
| Position of earlier lessons | Keep the original pair order. Exchange the two earlier lessons whose edits appeared in the wrong answers. Swap positions 2 and 4, then 6 and 8, counting from one. | 0/64 |

Every baseline output in the first study matched the previous linked condition. All 64 fresh baseline outputs in the second matched the first study’s original order. The comparisons used the returned bytes, so identical grades could not hide a switch between wrong edits.

The two source lessons stayed in even-numbered positions. The result weakens the prediction that the errors would trade places when those lessons moved. It leaves open whether content, a preference for even positions or a stable tie determined the choice.

## Results by route

These counts apply to **each** of the four conditions, including the two baselines. Two opposite label assignments repeated the same two skills.

| Check | Direct | Autonomous |
|---|---:|---:|
| Exact prompts, correct edits | 0/4 | 0/4 |
| Exact prompts, wrong edits | 0/4 | 4/4 |
| Exact prompts, silent | 4/4 | 0/4 |
| Paraphrase and changed requirement, silent | 4/4 | 4/4 |
| Negative requests rejected | 14/14 | 14/14 |
| Separate prompt-to-label checks correct | 2/4 | 4/4 |
| Edits correct with a caller-supplied label | 4/4 | 4/4 |
| Unknown labels rejected | 2/2 | 2/2 |

Each condition comprised 44 native prompt-to-edit calls, eight separate native label checks and 12 caller-assisted checks. Each check used its own restore and probe budget. The separate successes do not establish that a single request followed both links.

## Reproduction and scope

Hyp3rF0cu$ ranked each comparison before dispatch. Both used [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423), runner SHA-256 prefix `a1eebf703e6d`, two requested threads and a 64-probe cap. All 256 calls exited successfully. The checks covered checkpoint hashes, training order, readout, returned bytes and control outcomes.

These measurements came from independent lead runs. Worker results remain pending. No typed, rendered, executed or held-out performance was scored.
