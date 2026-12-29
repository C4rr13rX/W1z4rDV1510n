# Pass 253 · One completed relay retry

December 29, 2026 · [Experiment log](../README.md) · [Original depth-256 attempt](pass-251.md#relay-timeouts)

## Caller-assisted relay

Both layouts returned the expected endpoint for one previously interrupted neighbor comparison. The isolated layout had no scored outcome in the original attempt. The shared layout repeated its earlier correct answer. **Six other pairs remain unresolved.**

The retry used the original development inputs and teaching order for that pair. The driver supplied the route and passed each output unchanged to the next call. The layouts differed in whether conflicting midpoint mappings shared a pool. Every recorded handoff matched the next input.

| Layout in retry order | Pass 251 | Pass 253 | Transfers | Process wall time |
|---|---|---|---:|---:|
| Isolated | Blocked | Correct | 256 | 32.14 s |
| Shared | Correct | Correct | 256 | 15.77 s |

Each layout ran in a separate process with its own 40-second deadline. Both processes exited successfully and each trace spanned 257 emitting pools. Pass 251 ran the shared layout first under a single deadline for the pair. Since both the order and the deadline allocation changed, this retry cannot isolate the cause of the earlier timeout. One run per layout gives no reliable speed comparison.

The probe used [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423), executable SHA-256 prefix `fcca05e480c54a12`, two threads, a 128-probe budget and a fresh in-memory brain per request. The Hyp3rF0cu$ research profile prioritized equal deadlines. No negative controls ran in this retry and neither layout qualified for promotion.

## Blocked development trials

| Planned comparison | Unscored requests | Where it stopped |
|---|---:|---|
| Two-link integration with a fixed cue, separate link checks and caller-supplied intermediate evidence | 20 | The test build reached its 35-second limit. |
| Independently observed permissions versus caller qualification for coding actions | 12 | The test build reached its 45-second limit. |
| Joint versus separate event training with matched exposure, reversed event arrival and a caller-qualified control | 48 | The available time expired before either build started. Each of `9617b702` and [d57d0580](https://github.com/C4rr13rX/W1z4rDV1510n/commit/d57d0580c17e654f659979d4f8b7c08bbeb8dcc2) had 24 planned requests. |

All 80 requests stopped before inference. They contribute no hits, misses or control decisions. This pass adds no native reach, typed or rendered output, tool execution or held-out benchmark result.

## Pass 254 follow-up

**December 29 update.** The development window closed before the planned relay and permission checks on `9617b702` began. The two selected reverse-order relay pairs received no new attempts, so all six unresolved pairs from pass 253 remain open. The permission check carried forward the same 12 requests, six with native input and six with caller qualification. None ran. These are the same cases counted above and add no new failures or accuracy measurements.

## Passes 255 and 256

**December 29 update.** Both passes reused the same development plans. Neither reached inference.

- **Pass 255** selected joint versus separate event training. The test build for `9617b702` exceeded its 105-second limit. No successful build exit was recorded, so the probe remained unused and the `d57d0580` comparison stayed pending.
- **Pass 256** reranked the saved permission experiment. The available time expired before the selected test could run.

The unscored set covers four relay requests across the two layouts, 12 permission requests and 48 event requests across both revisions. Repeated scheduling adds no independent cases. The six unresolved relay pairs remain open.

## Pass 257 relay plan

**December 29 update.** Hyp3rF0cu$ reranked saved development evidence from `9617b702` and selected separate 40-second limits for each layout. The planned caller-assisted comparison paired a withdrawal control with a valid request in reverse teaching order. Checking both would distinguish a correct rejection from a layout that stays silent on every request.

The run window closed before dispatch. The same four relay, 12 permission and 48 event requests from passes 255 and 256 remain unscored. The ranking chose a test design and established no performance winner.
