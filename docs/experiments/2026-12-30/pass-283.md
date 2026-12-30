# Pass 283 · December 30, 2026

## Relay training length

The caller supplied the same 1,024-step route as in [pass 282](pass-282.md#relay-and-execution-diagnostics). Hyp3rF0cu$ prioritized varying how far training continued past the transfer at step 129. Each run retained three lessons per trained step and one off-route lesson. The caller passed each native output to the next pair of pools.

| Trained steps | Lessons | Setup | Elapsed | Observed result |
|---:|---:|---:|---:|---|
| 257 | 772 | 62.24 s | 87.66 s | 257 matching outputs, then silence at step 258. Process completed. |
| 513 | 1,540 | 83.18 s | 109.29 s | Timed out after 290 recorded outputs. Endpoint unscored. |

The shorter run stopped at its first untaught transition, as the 129-step training run did in pass 282. The longer run matched the shorter one through step 257 and continued on taught transitions. In the longer run each pool pair through step 130 had one taught response. Pairs at steps 131–290 had three, but the route exercised only one cue per pair. These records establish neither autonomous route selection nor an end-to-end accuracy comparison.

Both runs used [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423), runner SHA-256 prefix `fcca05e480c54a12`, 4,125 allocated pools, 128 probes, two threads and a 100-second child limit. Elapsed time includes setup and process overhead.

## Unseen coding diagnostics

An audit of the [13 earlier training runs](pass-282.md#unseen-coding-requests) found that the best reported binding precision peaked at **0.23** for the paraphrase and **0.19** for the new behavior. The required threshold was **0.70**. All 26 observations across those two requests returned no answer and reported no annealer confidence.

Integrated confidence is a separate measure. At 193 episodes with varied wording, the generic missing-detail control scored 0.03245, slightly higher than the request for new behavior at 0.03223. Both received silence. The earlier controls covered missing, unknown, conflicting and denied requests, but did not pair each target request with a closely matched omission.

### Follow-up blocked before inference

Hyp3rF0cu$ prioritized changing wording for the target task itself. Four planned arms shared the same 193-episode repetition baseline. Each added four or eight lessons with either repeated or rewritten instructions for the same one-argument action. Both unseen requests stayed out of training.

The plan retained the previous checkpoint, autonomous integration and 64 probes on revision `9617b702`. It added two matched omission controls and one wrong-file control to the original seven cases. Compilation exceeded its 80-second limit after 87.83 seconds elapsed. **All 40 planned observations were blocked.** There were no new native answers, typed or rendered replays, tool executions or held-out scores.
