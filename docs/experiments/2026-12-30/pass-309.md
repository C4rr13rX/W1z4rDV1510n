# Pass 309 and independent label studies · December 30, 2026

**A caller could retrieve either taught edit by supplying its label.** The earlier [prompt-to-label test](pass-308.md#label-retrieval) and this label-to-edit test ran on separate restores. Neither demonstrated that the brain could connect the two steps on an unseen request.

## Supplied labels

The caller supplied one byte to context pool 2 and requested an edit from action pool 4. The test compared the returned bytes with the taught edits. Each route received two familiar labels and one unknown label under five training conditions, twice each.

| Observation | Direct integration | Autonomous integration |
|---|---:|---:|
| Correct edit with consistent assignments, including reversed labels | 6/8 | 8/8 |
| No answer to the unknown label across all conditions | 10/10 | 10/10 |
| No answer to either familiar label after training without labels | 4/4 | 4/4 |
| Base edit returned when both labels had been used for both skills | 6/8 | 8/8 |

Both direct misses were silent on the second skill. Each occurred on one of two repeats under the same assignment. Mixed assignments had no unique correct edit, so the last row measures preference only. All 60 calls were caller-assisted, including those using the autonomous API.

## Lesson order

A separate native test asked autonomous integration for a label from the prompt alone, reading pool 1 into pool 2. The last four lessons taught one edit using one wording once and another wording three times. Exchanging lessons 13 and 14 moved the once-taught wording while keeping the sequence of labels, edit bytes and lesson counts fixed.

With alternating labels, **both wordings switched labels together** in all four comparisons across two label assignments and two rounds. Those eight changes accounted for all differences across 96 paired calls. The repeated wording sometimes returned a label different from both its most recent and its most frequent label. Its least frequent label always coincided with the one attached to the once-taught wording. This design cannot distinguish those explanations.

The 192 calls covered 12 queries, four labelling conditions, two orders and two rounds. The conditions were unlabelled, consistent, alternating and alternating with labels exchanged. All 88 original-order results shared with the earlier study matched. The unseen paraphrase and changed requirement returned no label in 32/32 presentations. The seven negative controls returned none in 112/112. These counts measure label output only.

## Replay

A replay matched 220 pairs of [earlier action and label observations](pass-308.md) by query, route, training condition and round. In the consistent-label direct subset, a rule requiring a nonempty label would have suppressed all 28 false accepts and all four incorrect answers on the changed requirement. It would also have discarded eight of 12 correct answers, including every correct paraphrase. This estimate uses separate restores. No live filter ran.

## Reproduction and pass status

The two new studies used [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423), the [16-lesson training schedule](pass-297.md#coding-lessons) with the stated position change, 64 probes, two requested threads and a fresh checkpoint copy per call. Runner SHA-256 prefixes were `eec84b31eaaa` for supplied labels and `9bade1115246` for lesson order. Hyp3rF0cu$ ranked each design before dispatch. These were development diagnostics. They measured no typed or rendered answers, code execution or held-out success.

The late pass 308 record and pass 309 closeout confirm that the flat versus linked comparison ran out of time before a compatible runner was ready. Pass 309 also stopped before testing more varied examples. The worker replay reproduced the historical comparison above. All 252 new calls came from the independent studies.
