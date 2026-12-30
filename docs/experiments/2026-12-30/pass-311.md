# Pass 311 and independent coding studies · December 30, 2026

**Both steps worked separately, yet the combined request failed.** On two familiar coding tasks, autonomous integration proposed unrelated edits with reported confidence 1.0. Switching the label assignments left the errors unchanged. No proposal was executed.

## Linked training

The [previous replay](pass-310.md#relay-replay) paired historical outputs. This study trained two associations per lesson for the last eight of 16 lessons. The first eight retained one pair each. Both conditions used 24 pairs and the same three pools.

- **Flat** taught prompt to label and prompt to edit.
- **Linked** taught prompt to label and label to edit.

The final eight lessons always taught the label first. The second pair changed which input accompanied the edit, so the linked condition also removed direct exposure to that prompt and edit together. The physical pool topology stayed fixed.

Each route saw two exact prompts, one paraphrase, one changed requirement and seven negatives under two opposite label assignments. Each primary call gave the brain only the prompt and requested an edit.

| Training and route | Exact hits | Paraphrase hits | Changed hits | False proposals on negatives |
|---|---:|---:|---:|---:|
| Flat, direct | 3/4 | 2/2 | 0/2 | 14/14 |
| Flat, autonomous | 4/4 | 0/2 | 0/2 | 0/14 |
| Linked, direct | 0/4 | 0/2 | 0/2 | 0/14 |
| Linked, autonomous | 0/4 | 0/2 | 0/2 | 0/14 |

Linked direct integration stayed silent on all 22 requests. Linked autonomous integration returned two unrelated taught edits, one per exact prompt. All four errors carried the highest grounding rating and an empty composition trace. The other 18 calls were silent.

On independent restores, linked autonomous integration produced the intended label from the prompt 4/4 times. When a caller supplied the correct label, it retrieved the edit 4/4 times. Linked direct integration returned 2/4 labels and 4/4 edits from supplied labels. Under flat training, the label scores were identical, but neither route returned an edit from a supplied label. All eight unknown-label checks yielded no edit. These checks gave each link a separate budget. They establish access to the associations without demonstrating that the brain followed a chain.

The first run included 88 prompt-to-edit calls, 16 prompt-to-label checks and 24 caller-supplied label checks. Repeating the 32 linked autonomous calls in reverse launch order reproduced every output byte, including all four errors. Repeated presentations of two skills provide limited evidence about confidence on other tasks.

## New lesson

The [subtraction experiment](pass-310.md#second-skill) left recall of the new lesson open. Here lesson nine used either an optional argument or a fixed constant. Two routes, two schedules, 15 requests and three rounds produced 180 calls.

Autonomous integration recovered each implementation on 3/3 exact presentations in its own training condition. Adding one polite word and a space at the start of the request produced silence on all six presentations. The reported binding precision was 0.13 and 0.11, below the 0.70 threshold. Direct integration returned the unrelated base edit on the supplementary requests.

Across the original 11 requests, changing the lesson altered 0/66 paired outputs. Neither route solved the changed requirement. Direct integration proposed edits on all 42 negative presentations. Autonomous integration rejected all 42.

## Probe limit

A separate study requested only the label. It compared caps of 32 and 64 probes on two routes, three label conditions, 11 requests and two rounds. All 132 output pairs matched. The cap gives an upper bound on probes, and actual consumption was unmeasured.

At each cap, autonomous integration returned 8/8 exact labels across consistent and reversed assignments. Direct integration returned 0/8. Unlabelled training yielded no labels. Both routes stayed silent on paraphrases, changed requirements and all 168 negative presentations. Four previous direct hits from [pass 308](pass-308.md#label-retrieval) disappeared even at 64, so reducing the cap cannot explain that difference.

## Reproduction and pass status

The three independent development studies used [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423), fresh checkpoint copies, two requested threads and a 64-probe cap except in the limit comparison. Runner SHA-256 prefixes were `7181c5f3c243` for linked training, `47a9409faf56` for lesson access and `5eeb063ddbbb` for probe limits. Hyp3rF0cu$ ranked the designs before dispatch. All 604 calls including repeats exited successfully. No typed, rendered, executed or held-out results were scored.

The pass 311 worker records document a historical ranking replay and an assisted readout check. The planned worker comparisons of linked training and 64 versus 128 probes had no fresh inference receipts. The 32 versus 64 comparison above measured labels only.
