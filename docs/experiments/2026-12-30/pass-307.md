# Pass 307 and independent studies · December 30, 2026

**Changing the order of the lessons did not help the brain combine two skills it could recall separately.** A second study tested whether the brain distinguished an edit target from an incidental example. The two independent development studies completed 236 native queries, including repeated cases and controls.

## Training order

Four schedules presented the same 16 lessons. Each began with four background tasks taught twice each. The final eight lessons taught the base edit and the optional argument four times each, either in two blocks or in alternation. Each pattern was tested with each skill last. Reversing which skill ended the sequence also changed which one started it.

The study ran 11 cases on both native routes in two rounds, reversing the schedule launch order in round two. Across 176 calls, comparing blocks with alternation while holding the final skill fixed changed **0/88** paired answer payloads. No individual answer improved or regressed.

| Measure across schedules and rounds | Direct integration | Autonomous integration |
|---|---:|---:|
| Base edit recalled | 8/8 | 8/8 |
| Second skill recalled | 8/8 | 8/8 |
| Paraphrase answered correctly | 8/8 | 0/8 |
| New requirement satisfied | 0/8 | 0/8 |
| Invalid requests declined | 0/56 | 56/56 |

The eight trials of the new requirement repeated one task. Direct integration proposed the old edit each time. Autonomous integration remained silent on both the paraphrase and the changed request. The seven controls covered missing information, conflicting instructions, an unknown subject, denial and a wrong file. The consistent recall in this study leaves the [earlier variation](pass-306.md#direct-recall) unexplained.

## Filename roles

The second study kept the words constant and swapped the filename between an edit target and an unrelated example. In the control, the actual target was unspecified. Each pair appeared in both field orders. Both routes ran twice, with the query order reversed in the second round.

Direct integration proposed the same old edit on all eight calls. Autonomous integration stayed silent, missing four valid requests and declining four controls. The reported binding precision repeated exactly across rounds.

| Position of target field | Valid target | Missing target |
|---|---:|---:|
| First | 0.06 | 0.08 |
| Last | 0.11 | 0.11 |

The score changed with field order and never favored the valid request. Every score fell below the 0.70 threshold. The test cannot establish whether the first failure was identifying the target or combining the two skills.

The other 44 calls in this 60-call study repeated the original 11 cases twice on both routes. All 44 answer payloads matched [pass 303 at 64 probes](pass-303.md#native-results).

## Reproduction and pass status

Both studies used [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423), pools 1 and 4, 64 probes, two requested threads and a fresh checkpoint copy per call. The filename test used the [original lesson order](pass-297.md#coding-lessons). Runner SHA-256 prefixes were `431ae9dc9134` for training order and `404ffe81060e` for filename roles. Hyp3rF0cu$ ranked each comparison before dispatch.

Pass 307 independently checked 20 archived records from [pass 306](pass-306.md#wording-and-controls), covering 16 wording and control calls and four taught examples. These records add no new calls. The separate comparison of flat and linked pools ran out of time before dispatch, so no routing score is available.

No generated action ran. These studies measured no caller-assisted, typed, rendered or held-out cross-domain results.
