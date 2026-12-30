# Pass 319 · Background training paths · December 30, 2026

**Rerouting the background lessons removed the wrong edits without producing a correct one.** Both variants left every valid request unanswered. The autonomous route could still recover the intermediate label and, in a separate call given that label, the intended edit.

## Training paths

[Pass 318](pass-317-318.md#pass-318) found that autonomous integration preferred an unrelated edit even when its example appeared only once. This development study kept all examples and their order fixed and changed which pools received the first eight lessons.

Pool 1 held requests, pool 2 held labels and pool 4 held edits. The original background lessons linked 1 → 4. Each variant moved one endpoint of all eight background lessons. The final eight lessons always taught [two links](pass-311.md#linked-training), 1 → 2 followed by 2 → 4. Each schedule therefore had 16 lessons and 24 training pairs. Every primary call went directly from 1 to 4.

## Native results

Each row covers four valid requests and seven negative controls under two opposite label assignments on each of two routes. Repetitions count as presentations of the same cases.

| Background path | Direct correct / wrong / silent | Autonomous correct / wrong / silent | Controls rejected across both routes |
|---|---:|---:|---:|
| 1 → 4 original | 0 / 0 / 8 | 0 / 4 / 4 | 28/28 |
| 2 → 4 | 0 / 0 / 8 | 0 / 0 / 8 | 28/28 |
| 1 → 2 | 0 / 0 / 8 | 0 / 0 / 8 | 28/28 |
| 1 → 4 repeated | 0 / 0 / 8 | 0 / 4 / 4 | 28/28 |

All 44 primary replies matched between originals and agreed with the first original in pass 318. Each original produced four wrong autonomous edits on the two exact requests, each with reported confidence 1. Both routes stayed silent on the paraphrase and the changed requirement throughout.

Across 176 primary calls, **0/64 valid presentations were correct**, eight returned wrong edits and 56 went unanswered. All 112 negative controls were rejected, including missing, unknown and conflicting inputs.

## Component checks

| Separate test | Direct | Autonomous |
|---|---:|---:|
| Native label recovery | 4/16 | 16/16 |
| Edit recovery with a caller-supplied label | 14/16 | 16/16 |
| Unknown supplied label rejected | 8/8 | 8/8 |

These 80 checks carry no primary credit. One direct answer with a supplied label changed between identical originals. That variation matched the size of the largest apparent gain on this check. The study leaves open why a single call failed to connect the two skills.

## Reproduction

Hyp3rF0cu$ ranked the comparison before dispatch. The independent study used [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423), two requested threads, a 64-probe cap and a fresh checkpoint copy per call. SHA-256 prefixes were `146855c52bd3` for the library, `6a5d86e10e39` for the diagnostic runner and `65d9270e02ed` for the lesson schedule. The runner changed to support the two training paths.

All 256 calls exited successfully. Verification covered the plan, build, checkpoint copies, training paths, raw replies and grades. The three worker attempts reached their deadlines before new measurements. The independent run supplied all scores. No typed, rendered, executed or held-out results were measured.