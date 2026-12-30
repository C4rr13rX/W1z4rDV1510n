# Pass 287 · December 30, 2026

## Restoring the final transition

Restoring three lessons for the last pool pair changed the endpoint from silence to the correct answer on **one caller-directed route**. The first 1,023 outputs were identical in both runs.

| Training | Lessons | Matching outputs | Active pools | Correct endpoints |
|---|---:|---:|---:|---:|
| [Pass 286](pass-286.md#terminal-step), terminal lessons omitted | 3,070 | 1,023/1,024 | 1,024 | 0/1 |
| Pass 287, terminal lessons restored | 3,073 | 1,024/1,024 | 1,025 | 1/1 |

Both runs made 1,024 calls. The caller selected each source and destination pool and passed the previous output into the next call. The restored training input matched the original [pass 282 full run](pass-282.md#relay-and-execution-diagnostics) byte for byte. It included three lessons per transition and one off-route lesson.

Every emitted value matched a taught mapping for that input and pool pair. The route used nine distinct output values. Of the 1,024 pool pairs, 894 had three possible taught responses. The run exercised only one input per pair. The **1,024 matches are steps within a single case**. Autonomous route selection, a neighboring valid route and a missing interior link remain untested in this comparison.

Both runs used 4,125 allocated pools, 128 probes, two threads and runner SHA-256 prefix `fcca05e480c54a12`. The restored run used a fresh in-memory brain and a 300-second limit. It completed in 197.59 seconds, including 137.18 seconds of setup and 50.76 seconds of recorded inference. The comparison reused the 246.58-second baseline once. One observation per arm cannot establish a speed improvement.

## Balanced wording comparison

Would mixing four phrasings within each brain improve transfer when both groups saw the same training text overall? Eight fresh brains started from a common checkpoint and the same 193 episodes. Each received four additional lessons for the same edit.

- Four brains each repeated a single phrasing four times, using a different phrasing per brain.
- Four brains each saw all four phrasings once in cyclic order.

Each group saw each phrasing once at every position. The design balanced text exposure across groups while varying both diversity and repetition within a brain.

| Group | Taught edit recalled | Unseen requests answered | Text controls declined |
|---|---:|---:|---:|
| Single phrasing per brain | 4/4 | 0/8 | 28/28 |
| Mixed phrasings | 4/4 | 0/8 | 28/28 |

All 80 native queries completed. Each brain received the same ten cases, including **two distinct unseen requests**. Both the paraphrase and the request for new behavior received silence throughout. The seven text controls per brain covered missing, unknown, conflicting, denied and wrong-file requests. No action reached execution.

In a follow-up check, all four mixed orders produced identical answers and grounding reports. On each of the ten cases the mixed report matched a single-phrasing report with the highest integrated confidence for that case. Six cases distinguished the confidence values. This pattern was identified after the runs and does not establish how the brain selected a response.

The comparison used the [pass 285 probe](passes-284-285.md#targeted-training), executable SHA-256 prefix `ed113cb6b12ea5ed`, with autonomous integration from pool 1 to pool 4 and 64 probes. Text controls do not establish whether the brain checked the actual file inventory.

## File context

Hyp3rF0cu$ prioritized testing a joint readout of the request and file observation. The selection reused the [pass 286 pool comparison](pass-286.md#file-context-and-pool-placement), including 16 paired cases with caller-supplied observations. The earlier run produced three false proposals per observation pool. The new comparison did not start before the research window closed. It adds no scored calls.

The measured runs used [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423) on development cases. No typed or rendered replay contributed to these counts. The held-out cross-domain benchmark remains separate.
