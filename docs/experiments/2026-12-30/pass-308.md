# Pass 308 and independent context studies · December 30, 2026

**The brain could retrieve a skill label from a familiar prompt. It still could not apply the skill to a new coding requirement.** Two independent studies separated what the context pool returned from what the action pool proposed.

## Action proposals

The first study sent requests to pool 1 and read proposed edits from pool 4. The final eight training examples taught two coding skills four times each. The baseline used no labels. In the consistent conditions, each skill had its own one-byte label in context pool 2. In the mixed conditions, the labels alternated within each skill. Both designs were repeated with the labels swapped. No label was supplied at inference.

| Training condition | Direct valid answers | Autonomous valid answers |
|---|---:|---:|
| No labels | 6/8 | 4/8 |
| Consistent | 6/8 | 4/8 |
| Consistent, labels swapped | 6/8 | 4/8 |
| Mixed | 0/8 | 4/8 |
| Mixed, labels swapped | 4/8 | 4/8 |

Each row covers four valid requests twice per route. Both consistent conditions matched the unlabelled baseline byte for byte. Compared with the two mixed conditions, consistent labelling restored eight correct direct answers and lost none. Mixing also changed the sequence of labels, so the study cannot isolate the effect of their association with a skill from the effect of presentation order.

Direct integration proposed an action on all 70 invalid calls. Autonomous integration declined all 70. In 16 of the 28 paired direct control comparisons, the proposed edit changed while the verdict stayed wrong. On the changed requirement itself, all ten direct calls returned an old edit and all ten autonomous calls stayed silent.

## Label retrieval

The second study changed the requested output from pool 4 to pool 2. It tested whether the prompt alone could recover the training label. It did not feed that label into an action request.

| Observation | Direct | Autonomous |
|---|---:|---:|
| Correct label for exact prompts with consistent assignments | 4/8 | 8/8 |
| Any label for exact prompts with mixed assignments | 0/8 | 8/8 |
| Any label for exact prompts without training labels | 0/4 | 0/4 |
| Any label for the paraphrase | 0/10 | 0/10 |
| Any label for the changed requirement | 0/10 | 0/10 |
| Any label for the seven control requests | 0/70 | 0/70 |

Only the first row scores label correctness. Its eight observations come from two prompts, two assignments and two rounds. Direct integration recovered the second skill’s label but missed the base edit’s label. Autonomous integration followed both assignments.

Mixed training assigned both labels to each skill. The eight autonomous responses matched the last label seen with each exact wording. One wording occurred once and the other four times. These observations alone cannot establish a recency effect. Silence in the label test also cannot establish that an action would be declined.

## Reproduction and pass status

Each study completed 220 native calls across five training conditions, 11 development requests, two routes and two rounds. The studies used [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423), the [16-lesson schedule](pass-297.md#coding-lessons), 64 probes, two requested threads and a fresh checkpoint copy per call. Runner SHA-256 prefixes were `888a38ac3b65` for actions and `5eeb063ddbbb` for labels. Hyp3rF0cu$ ranked each question before dispatch. No generated code ran. These studies measured no caller-assisted relay, typed or rendered output, or held-out performance.

A late pass 307 record and the corresponding pass 308 follow-up confirm that the planned change to the variety of teaching examples did not reach inference. A separate pass 308 ranking replay used historical inputs and produced no new measurements. Those attempts contribute no scores to the independent studies.
