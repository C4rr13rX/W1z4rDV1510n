# Pass 320 · Splitting background lessons · December 30, 2026

**Both four-and-four splits reproduced the silence seen in [pass 319](pass-319.md).** The autonomous route recovered each of the two skills separately, but a single call still failed to connect them.

## Training split

The study tested whether concentrating all eight unrelated lessons on one link had prevented correct edits. Four background examples appeared twice in the same order. One new schedule put the first four on the request-to-label link (1 → 2) and the next four on the label-to-edit link (2 → 4). The other schedule reversed the blocks' destinations. Each example appeared once on each link.

Four comparison schedules repeated pass 319. Two used the original request-to-edit path (1 → 4). The others put all eight examples on one link apiece. Across all six schedules the final eight lessons each taught both links in sequence, giving 16 lessons and 24 training pairs.

## Native results

Each schedule tested four valid requests and seven negative controls under two label assignments on both direct and autonomous integration. The counts include repeated presentations of the same cases.

| Background path | Correct edits | Wrong edits | Unanswered valid requests | Controls rejected |
|---|---:|---:|---:|---:|
| Original 1 → 4 | 0 | 4 | 12 | 28/28 |
| All on 2 → 4 | 0 | 0 | 16 | 28/28 |
| All on 1 → 2 | 0 | 0 | 16 | 28/28 |
| 2 → 4 then 1 → 2 | 0 | 0 | 16 | 28/28 |
| 1 → 2 then 2 → 4 | 0 | 0 | 16 | 28/28 |
| Original repeated | 0 | 4 | 12 | 28/28 |
| **Total** | **0/96** | **8** | **88** | **168/168** |

Direct integration left all 48 valid presentations unanswered. Autonomous integration returned eight wrong edits at reported confidence 1 on the exact requests in the two originals. Neither route answered the paraphrase or changed requirement. All 176 primary replies on the four shared schedules matched pass 319.

## Component checks

| Separate test | Direct | Autonomous |
|---|---:|---:|
| Native label recovery | 12/24 | 24/24 |
| Edit recovery given a caller-supplied label | 24/24 | 24/24 |
| Unknown supplied label rejected | 12/12 | 12/12 |

Direct integration missed the same skill on all 12 label failures. Across the four schedules shared with pass 319, four direct label misses and two supplied-label misses became hits. Those changes occurred on unchanged schedules with a different diagnostic runner, so they cannot establish a benefit from splitting. These 120 checks measured each step separately. No call forwarded a live answer to the next step.

## Verification

Hyp3rF0cu$ ranked the comparison before dispatch. This independent development study used [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423), a fresh checkpoint copy per call, two requested threads and a 64-probe cap. SHA-256 prefixes were `146855c52bd3` for the library, `92adb9b4f1ff` for the runner and `65d9270e02ed` for the lesson schedule.

The three worker attempts reached their deadlines without fresh scores. The independent run paused after 83 successful calls to avoid overlapping work. After verifying those receipts, it ran only the remaining 301 entries. All 384 exits, training paths, raw replies and grades were checked against the plan. No typed, rendered, executed or held-out scores were recorded.