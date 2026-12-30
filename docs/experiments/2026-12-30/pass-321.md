# Pass 321 · Forwarding the first reply · December 30, 2026

**A caller-assisted relay recovered both taught edits with autonomous integration.** A single call missed both. The relay still failed on unfamiliar wording and on a changed coding requirement. In each failure the first call returned no label.

## Live relay

[Pass 320](pass-320.md#component-checks) tested the two skills separately by supplying a known label to the second call. This development study instead asked the brain for a label and passed the actual reply to the next call on the same restored brain.

1. The first call took a request from pool 1 and asked pool 2 for a label.
2. If the reply was empty, the relay stopped. Otherwise the caller forwarded the bytes unchanged from pool 2 to request an edit from pool 4.

The caller chose the path. It never supplied the expected label, filtered a reply against the answer key or retried. The native comparison requested the edit directly from pool 1 to pool 4. Each single call had a probe cap of 64. Each relay step had a cap of 32. These limits do not measure actual probe consumption.

## Paired results

Each row covers two taught requests, one paraphrase, one changed requirement and seven negative controls. Two opposite label assignments and three training schedules gave six presentations of each request.

| Route | Taught edits correct | Paraphrase correct | Changed requirement correct | Controls rejected |
|---|---:|---:|---:|---:|
| Native direct | 0/12 | 0/6 | 0/6 | 42/42 |
| Native autonomous | 0/12 | 0/6 | 0/6 | 42/42 |
| Caller-assisted direct | 6/12 | 0/6 | 0/6 | 42/42 |
| Caller-assisted autonomous | 12/12 | 0/6 | 0/6 | 42/42 |

Across the two native routes, eight valid requests elicited wrong edits at reported confidence 1 and 40 went unanswered. The relay corrected those eight errors and answered ten previously silent requests. That yielded **18/48 correct assisted responses**, 30 unanswered requests and no wrong edits. Direct integration recovered only one of the two taught skills through the relay.

Every one of the 18 nonempty first replies matched the intended label. Each reached the second call unchanged and produced the correct edit. All 84 negative presentations stopped at the first call, including missing, unknown and conflicting inputs. The same first-step silence prevented testing whether the second call could handle a new requirement.

## Verification

Hyp3rF0cu$ ranked the comparison before dispatch. The study used [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423) with two requested threads and a fresh checkpoint copy per launch. SHA-256 prefixes were `146855c52bd3` for the library, `7ff3f1dc8952` for the diagnostic runner and `65d9270e02ed` for the lesson schedule.

The first eight background lessons used the 1 → 4 path in the original and repeat, and 2 → 4 in the third condition. The last eight lessons each taught 1 → 2 followed by 2 → 4. That gave 16 lessons and 24 training pairs. The two originals agreed on all 108 outputs, including the separate checks. All 132 native replies matched their counterparts in pass 320.

The independent run completed 324 launches and 342 model calls. There were 132 single calls, 132 relay attempts, 18 second calls and 60 separate component checks. Verification covered the plan, builds, checkpoint copies, training paths, exits, intermediate bytes, final replies and grades.

Two workers completed the ranking but reached their deadlines before inference. An independent audit confirmed 192 historical outcomes from pass 320. Neither the rankings nor the audit added new trials. No typed, rendered, executed or held-out scores were measured.
