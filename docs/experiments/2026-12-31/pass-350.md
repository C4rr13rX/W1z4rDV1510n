# Native coding recall · Passes 349–350 · December 31, 2026

**Best configuration** · [Earlier aligned AB training](pass-341.md#pass-341-correction), caller-assisted autonomous relay at 32 probes per step, 2/2 taught edits. Both native routes scored 0/2 at 64 probes.

## Worker attempts

The planned development test paired two taught edits with direct and autonomous integration, then checked matching requests with missing files. **Neither pass launched a fresh query.** The four planned probes have no score.

| Pass | What completed | What stopped the test |
|---|---|---|
| 349 | All three workers ranked the frozen input. Two completed the historical and capacity checks. | The third ran out of time during those checks. The native recall worker reported 22 seconds left against a 60-second launch minimum. |
| 350 | Two workers completed ranking and historical checks. One measured 2,225 MiB free, below the required 3,000 MiB threshold. The other cleared the disk check with 3,344 MiB. | The latter had 53 seconds left at dispatch. The third worker produced ranking output, but its final time check failed. That ranking remains unverified. |

Hyp3rF0cu$ v2 tied three proposed experiments on message order, operation versus subject, and training examples versus request wording. No training change was tested. An independent repeat of the capacity check went from a disk failure at 2,713 MiB to a pass at 3,637 MiB.

## Historical checks

Four completed worker audits each revisited the **same 180 records**. Nine training schedules × two contexts × two native routes gave 36 presentations per case at 64 probes. All 36 valid separator changes went unanswered. The same silence rejected 144/144 control presentations covering two missing-input cases, a conflict and an unknown. These rechecks add no evidence of successful transfer.

The earlier runs used revision `9617b702cf99`, library `146855c52bd3` and checkpoint `f10f19ab181b`. Short SHA-256 identifiers distinguish the historical runner `441f8078fdf2` and record index `1748c33487dd` from the planned recall runner `7ff3f1dc8952` and schedule `f3ee660024de`. Both passes used development input `0a4ac1f2e239`. No fresh control, typed, rendered, execution or held-out results were recorded.
