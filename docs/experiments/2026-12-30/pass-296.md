# Pass 296 · December 30, 2026

## Wording with the original instruction retained

**Changing two training phrases changed none of the 22 paired outputs.** The test addressed a limitation of [pass 294](pass-294.md#wording-and-incorrect-proposals), where only one arm had seen the original instruction.

Both arms received the same twelve background and secondary task lessons. The final four taught the same target edit. One arm saw the original instruction followed by three copies of phrasing A. The other saw the original followed by B, C and A. This kept both the first and last exposures fixed.

Each of the 44 native calls used a fresh restore and 64 probes. The results below apply to **each training arm**.

| Request | Direct integration | Autonomous integration |
|---|---|---|
| Original instruction | Correct bytes, speculative | Correct, highly grounded |
| Second taught edit | Correct, highly grounded | Correct, highly grounded |
| Unseen paraphrase | Correct bytes, speculative | Silent |
| Unseen change in behavior | Wrong edit | Silent |
| Seven invalid controls | 7 false proposals | 7 rejections |

Direct integration repeated the same 131-byte edit on ten of eleven requests, including all seven invalid controls. The paraphrase match therefore provides no evidence of reliable request selection. The two autonomous arms tied on retention and control rejection. Neither answered either unseen request. Executable SHA-256 prefix `5e0af1d3e368`.

A separate check of the [13 archived training inputs](pass-282.md#unseen-coding-requests) found only the taught instruction among seven complete query strings in each input. This checks literal overlap. It cannot establish how much of the requested behavior was already taught.

## Competing answers

The [two-step relay replay](pass-295.md#conflict-controls) was repeated with original and replacement terminal values. Each replacement preserved the byte length of the value it replaced. Both arms reached **8/8 valid endpoints**, rejected **8/8 missing or unknown requests** and falsely accepted **8/8 conflicts**. All 24 matched cases retained their first-step output. On all eight conflict pairs, the same lesson position supplied the final answer before and after replacement.

A pattern emerged after scoring the 16 conflict errors across both arms.

| Competing values | Observed choice |
|---|---|
| Equal byte lengths | Later lesson in 8/8 |
| Different byte lengths | Shorter value in 8/8 |

Both steps reported high grounding on every error. The equal-length pairs occurred at two cue positions and the unequal-length pairs at the other two. Because the replacement preserved that arrangement, these observations cannot separate length from position. Testing both length conditions at every position would distinguish the explanations. The caller supplied the intermediate pool and passed the first answer to the second call. Executable SHA-256 prefix `03bf024cd1b5`.

## Eight-step isolation

The experiment moved either a disputed lesson or an unrelated lesson to a separate source pool. Both placements used 26 lessons, 12 allocated pools, 128 probes and both teaching orders. Each combination of method and placement had eight cases. All 48 cases completed, with 120 native calls in total.

| Method | Valid neighbors correct | Missing or unknown declined | Conflicts declined |
|---|---:|---:|---:|
| Direct endpoint | 0/2 | 4/4 | 2/2 |
| Autonomous endpoint | 0/2 | 4/4 | 2/2 |
| Caller-directed relay | 2/2 | 4/4 | 0/2 |

The table applies to **each placement**. Both single-call methods stayed silent throughout. The relay caller chose the path and passed each output to the next step. Moving the disputed lesson left one matching final lesson on that path instead of two. The relay still answered both unresolved conflicts. One of the two incorrect answers changed, even though the scores stayed the same. Runner SHA-256 prefix `fcca05e480c54a12`.

These were development tests on [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423). Hyp3rF0cu$ ranked the comparisons. No typed or rendered response, tool execution or held-out cross-domain score contributed to these results.
