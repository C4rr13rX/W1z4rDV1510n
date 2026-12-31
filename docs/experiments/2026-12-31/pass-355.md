# Which edits did native integration return? · December 31, 2026

**Best configuration** · [Caller-assisted autonomous relay](pass-338.md#full-requests), pools 1 → 2 → 4, 32 probes per step. **36/36** taught presentations, **0/18** changed requirements, **126/126** controls rejected.

## Two wrong edits accounted for all 36 errors

Pass 355 rechecked the 792 full requests from the [shared-label study](pass-338.md#shared-operation-labels). The [earlier file check](pass-341.md#pass-341-correction) found two native proposals aimed at the wrong files. The wider review found exact matches for both proposals in the training records.

| Taught request | Native autonomous, 64 probes | Exact matches among eight background lesson outputs | Assisted autonomous |
|---|---|---|---|
| First | Same wrong edit on 18/18 presentations | Positions 4 and 8 | 18/18 correct |
| Second | A different wrong edit on 18/18 presentations | Positions 2 and 6 | 18/18 correct |

Positions count from one. For each request, the entire wrong proposal matched the same stored output byte for byte across all nine schedules and both context assignments. This shows which examples matched. It does not establish why the system chose them or whether repetition caused the error.

## How the comparison was checked

Each schedule kept the same 16 base lessons and added eight auxiliary requests. The schedules varied how intermediate messages linked to operation labels. Each context presented two taught requests, one paraphrase, one changed separator requirement and seven controls. Four routes × nine schedules × two contexts × 11 requests gave 792 presentations. The workers’ repeated 180-record checks covered a subset of those same presentations.

The review matched each case, initial state, command, exit status and output digest to the original record. Native calls went directly from pool 1 to 4. The relay forwarded the first reply unchanged and stopped on silence. All 54 forwards were one byte long. Static checks confirmed the [previous route totals](pass-338.md#full-requests). No proposed edit was executed. This development audit added no inference calls, typed or rendered scores, cluster results or held-out evidence.

The original run used revision `9617b702cf99`, library `146855c52bd3`, checkpoint `f10f19ab181b`, runner `441f8078fdf2` and two threads. SHA-256 prefixes identify the plan `539e95509e4d`, original results `1748c33487dd`, independent grades `c408aa06a5d3` and byte comparison `2e3d37f05d0a`.

## Worker attempts

The native recall test produced **no fresh measurements** in passes 353–355. The completed Hyp3rF0cu$ v2 rankings used the same frozen development input, `0a4ac1f2e239`.

| Pass | Verified progress | Where work stopped |
|---|---|---|
| 353 | Two workers completed ranking and historical checks. | The launch worker had 2,522 MiB of memory commit headroom against a 3,072 MiB minimum. |
| 354 | All three workers posted opening measurements. | None claimed a trial or completed a verified rank. |
| 355 | One worker completed ranking, the historical check and the independent review above. | The opening check found 2,885 MiB of free disk space against a requirement of more than 3,000 MiB. |

A separate check of passes 346–355 found that the controller marked all ten passes complete. Only [pass 346](pass-348.md#worker-attempts) recorded a call from the planned four-query native panel. That call returned silence. The other nine passes have no score on this panel.
