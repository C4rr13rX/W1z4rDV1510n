# Pass 310 and independent training studies · December 30, 2026

**The brain stored more associations, but every paired output stayed the same.** Two independent studies changed the training examples while holding the number of lessons fixed. The first measured skill labels. The second measured proposed edits. Neither tested recall of the newly introduced examples themselves.

## Wording diversity

Two repeated examples near the end of the [16-lesson schedule](pass-297.md#coding-lessons) were replaced with equal-length descriptions of the same base edit. The four presentations now used four distinct wordings instead of two. Every taught response stayed byte-identical.

The test requested a label from pool 2 using only the prompt in pool 1. It covered unlabelled training, consistent labels and reversed assignments. Two schedules, three conditions, 11 requests, two routes and two rounds produced 264 calls.

- Stored bindings rose from seven to nine. None of the 132 paired label outputs changed.
- On each schedule, autonomous integration recovered the correct label on 8/8 presentations of the two exact prompts with assigned labels. Direct integration recovered 2/8. Without training labels, neither route returned one.
- Neither route produced a label for the unseen paraphrase or changed requirement. All 168 negative presentations were also silent. Action rejection was outside this test.

The repeated baseline matched [the earlier label study](pass-308.md#label-retrieval) on 130/132 outputs. Direct integration lost two previously correct recalls of the second skill. Both losses also appeared under the varied schedule, so they cannot be attributed to that change.

## Second skill

The comparison replaced the first of four addition lessons with a subtraction lesson that used the same optional-argument convention. Prompt and response lengths matched. The remaining 15 lessons stayed fixed. This change both broadened the examples and reduced repetitions of addition.

The brain received the request in pool 1 and proposed an edit from pool 4. Each schedule covered 11 requests, two routes and three rounds. The 132 calls yielded 66 matched pairs. Bindings rose from seven to eight. All 66 pairs returned identical bytes, including the errors and silent responses.

| Outcome per schedule | Direct | Autonomous |
|---|---:|---:|
| Correct base recall | 3/3 | 3/3 |
| Correct addition recall | 2/3 | 3/3 |
| Correct paraphrase | 3/3 | 0/3 |
| Correct changed edit | 0/3 | 0/3 |
| False proposals on negative requests | 21/21 | 0/21 |

On the changed requirement, direct integration repeated the base edit and autonomous integration stayed silent. Direct integration also returned the base edit in place of addition during the second round under both schedules.

## Relay replay

A retrospective check joined 500 historical observations from [prompt and label tests](pass-308.md) and [caller-supplied label tests](pass-309.md#supplied-labels). For each exact prompt it looked up the edit previously recorded for the label actually returned. A missing label left nothing to forward.

| Exact prompts | Correct one-step edits | Labels available | Matching edits in the separate lookup |
|---|---:|---:|---:|
| Direct, consistent labels | 8/8 | 4/8 | 2/8 |
| Autonomous, consistent labels | 8/8 | 8/8 | 8/8 |
| Autonomous, mixed labels | 8/8 | 8/8 | 4/8 |

Pairing with the opposite repetition gave the same totals. No label was available on any of the 20 paraphrase, 20 changed-request or 140 negative presentations. Each historical lookup had a separate restore and its own 64-probe budget. The replay cannot establish how a live relay would perform with a single shared budget.

## Reproduction and pass status

Both new studies used [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423), 64 probes, two requested threads and a fresh checkpoint copy per call. Runner SHA-256 prefixes were `5eeb063ddbbb` for labels and `75731cc8dc9e` for edits. Hyp3rF0cu$ ranked the designs before dispatch. The 396 new calls measured native development outputs. No proposed code ran, and no typed, rendered or held-out results were scored.

Pass 310 workers ranked the second-skill comparison, inventoried available runners and checked eight request variants against 16 exported training examples. No request exactly matched an exported training prompt. That check leaves semantic overlap and earlier checkpoint exposure unresolved. The workers recorded no fresh inference before their deadline. The independent studies supplied all new measurements. The linked-pool coding comparison remains open.
