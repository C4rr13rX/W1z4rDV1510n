# Pass 271 · December 29, 2026

## What can the last event explain?

A lookup that ignored the request reproduced **all six native outputs from [pass 270](passes-269-270.md#native-integration-by-source-pool)**, including the four declines. This shows that the six cases cannot distinguish exact event recall from using the request to decide which evidence applies. It leaves the brain's internal method unresolved.

For each development case, the replay extracted three distinct event-to-answer pairs from the 72 training episodes. It matched the last event received against the exact bytes taught in pool 1 and returned the associated pool 3 answer. Missing or unfamiliar events yielded an empty answer. The rule used neither the request nor the expected answer.

| Saved development set | Comparison | Valid cases | Controls | Total |
|---|---|---:|---:|---:|
| Pass 270, two teaching orders | Agreement with recorded event-pool outputs | 2/2 | 4/4 | 6/6 |
| [Pass 259, joint training](passes-258-259.md#event-training) | Correct lookup decisions against expected answers | 3/5 | 3/3 | 6/8 |

The earlier set exposes a limitation. Reversing arrival order left the request, training and event versions unchanged. The lookup returned a grant after a later withdrawal had superseded it. It also returned a withdrawal after a later reinstatement. Both histories were correct in chronological order.

**The 6/8 score belongs to the offline lookup.** Pass 271 made no new native calls. Testing the event pool on these same reversals would show whether it preserves the latest version when an older event arrives last.

The replay used saved development inputs from revision `9617b702`. SHA-256 prefixes were `e16f00b23f815c7b` for pass 270 and `ab47b664a9175da0` for the full pass 259 input before selecting its eight joint-training cases. The sets overlap and their counts should stay separate. No held-out, typed, rendered, execution or timing result was added.
