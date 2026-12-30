# Pass 294 relay replay and pass 295 · December 30, 2026

## Conflict controls

**Pass 294.** An independent replay of a two-step task reproduced all 48 archived answers. A caller-directed relay reached all eight valid endpoints but also answered every unresolved conflict. **Both steps reported high grounding on all eight false accepts.** Those local reports did not establish that the final answer was justified.

| Method | Valid endpoints correct | Missing or unknown declined | Conflicts declined |
|---|---:|---:|---:|
| One autonomous endpoint call | 0/8 | 8/8 | 8/8 |
| Caller-directed relay | 8/8 | 8/8 | 0/8 |

The caller gave each method the same cue and ordered lessons within each of 24 pairs. The endpoint call received the starting and ending pool IDs. For the relay, the caller also chose the intermediate pool and passed the first output into a second call when available. The single-call method stayed silent on every request. The 48 cases used 68 native calls in total.

Each of four ordinary and four swapped mappings had eight lessons. Removing one lesson tested missing information. Unknown cues retained eight lessons. Adding a competing ninth lesson created four conflicts, each tested in both orders. Reversing the two competing lessons kept the first output fixed in all four pairs and changed the final answer in two. The replay adds a reproducibility check on the same cases. Executable SHA-256 prefix `03bf024cd1b5`.

## Allocation and distance

**Pass 295.** Reducing the allocation from 8,221 to 4,125 pools preserved the [pass 294 one-step result](pass-294.md#one-call-versus-a-relay). Both two-step attempts timed out at the smaller allocation, leaving no completed two-step comparison across allocations.

| Distance from original cue | Direct integration | Autonomous integration |
|---|---|---|
| 1 | Silent | Correct |
| 2 | Timed out | Timed out |
| 4 | Not scheduled | Silent |
| 8 | Not scheduled | Silent |

Four of six scheduled calls returned results. Each started fresh with the same 384 lessons, original cue and 60-second process limit. The caller specified the source and destination, supplying no intermediate outputs. Each tested destination appeared as a target in only one lesson. The first-step hit alone cannot show whether the cue distinguished competing answers at that destination.

The [archived caller-directed relay](pass-292.md#endpoint-timeout) matched the taught path through all eight steps. Timeouts left no answer to score. One attempt per setting cannot establish a speed advantage or a general limit on depth. Runner SHA-256 prefix `fcca05e480c54a12`.

## Deferred comparisons

Pass 295 also proposed repeating the conflict test with fresh terminal labels and varying wording while keeping the original instruction in both training arms. Neither comparison reached inference. In the [earlier wording test](pass-294.md#wording-and-incorrect-proposals), only one training arm included the original instruction.

The completed experiments used [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423). Hyp3rF0cu$ prioritized the route and allocation tests. These development results include no typed or rendered answers, tool executions or held-out cross-domain scores.
