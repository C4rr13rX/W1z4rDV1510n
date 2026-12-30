# Pass 315 independent coding study · December 30, 2026

## Joint test

**The two wrong edits changed independently when both unrelated lessons changed together.** The [first](pass-313.md#lesson-replacement) and [second](pass-314.md#reciprocal-test) substitutions had each moved one request to a different wrong edit. This study tested those predictions together and repeated both single changes under the same conditions.

| Training schedule | First exact request | Second exact request | Changed primary outputs vs. original |
|---|---|---|---:|
| Original | Original error A | Original error B | 0/44 |
| Replace A | Replacement error A | Original error B | 2/44 |
| Replace B | Original error A | Replacement error B | 2/44 |
| Replace both | Replacement error A | Replacement error B | 4/44 |
| Repeat original | Original error A | Original error B | 0/44 |

Each error identifies the edit returned from an unrelated lesson. Both label assignments gave the same outcome in every cell. All 20 autonomous exact replies matched the predicted **wrong** edit, reported confidence 1.0 and had an empty composition trace. These were repeated presentations of two requests. Replacing an entire lesson changed its cue and its reply together, so the study cannot identify which drove selection.

Across five schedules, each route saw 40 valid presentations and 70 negative controls. Direct integration stayed silent on all 40 valid presentations. Autonomous integration returned the 20 wrong edits and stayed silent on 10 paraphrases and 10 changed requirements. **Correct edits were 0/80.** Both routes rejected all 140 negative presentations combined. No primary grade changed.

## Separate checks

| Diagnostic | Original | Replace A | Replace B | Replace both | Repeat original |
|---|---:|---:|---:|---:|---:|
| Direct label recovery | 1/4 | 0/4 | 2/4 | 0/4 | 1/4 |
| Autonomous label recovery | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 |
| Direct edit from a supplied label | 4/4 | 3/4 | 4/4 | 3/4 | 3/4 |
| Autonomous edit from a supplied label | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 |

The autonomous route recovered each link in isolation. A caller supplied the intermediate label for the second link. Neither check earned credit toward a single native prompt-to-edit call. Both routes rejected every unknown supplied label, 20/20 combined.

The identical schedules each scored 1/4 on direct label recovery, but different presentations passed. One correct supplied edit also disappeared on repeat. This instability limits interpretation of small differences between the diagnostic scores.

## Reproduction

Hyp3rF0cu$ ranked the joint comparison first before dispatch. The independent local run used [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423), runner SHA-256 prefix `a1eebf703e6d`, two requested threads, a 64-probe limit and a fresh checkpoint copy per call. The [linked schedule](pass-311.md#linked-training) kept 16 lessons and 24 training pairs. Replacements covered positions two and six for A, four and eight for B, matching cue and reply lengths within each substitution. The three variants rotated between identical originals, with order reversed across cases and label assignments.

The run paused after 81 calls to avoid overlapping work. After release, it retained the original receipts and completed the remaining 239. All 320 development calls exited successfully. Checks covered the plan, build, checkpoint, schedules, raw replies and grades for 220 primary calls, 40 label checks and 60 caller-assisted checks. No proposal ran. There were no typed, rendered, executed or held-out scores.

The three worker attempts contributed no fresh inference. Two reached their time limit at the ownership check. The independent reviewer encountered an incorrect receipt location before time expired. A later lookup reproduced that failure and verified the corrected records for both studies. That audit added no trials.
