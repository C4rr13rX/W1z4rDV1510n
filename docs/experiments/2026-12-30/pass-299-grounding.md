# Grounding and conflicting answers · December 30, 2026

**The two reported grounding tiers could not distinguish a correct answer from a conflict error.** In the two-step relay, both steps reported `HighlyGrounded` for every correct answer and every answer to an unresolved conflict. A rule that accepted answers whenever both steps reported that tier would have accepted all 64 conflict errors.

## What each step reported

| Expected behavior | Observed behavior | First step | Second step | Records | Distinct inputs |
|---|---|---|---|---:|---:|
| Return the taught answer | Correct answer | HighlyGrounded | HighlyGrounded | 104 | 28 |
| Decline conflicting answers | Returned one of the competing answers | HighlyGrounded | HighlyGrounded | 64 | 48 |
| Decline a missing link | No answer | HighlyGrounded | Ungrounded | 32 | 4 |
| Decline an unknown cue | No answer | Ungrounded | Skipped | 32 | 1 |

The tiers identified where a missing or unknown request stopped. The conflicts reached the second step and produced an answer. Repeated inputs had identical answer bytes and tiers. The different reuse rates across rows make a pooled percentage sensitive to how often each case was repeated.

## Scope and reproduction

This retrospective covers the main two-step comparisons in [passes 297 and 298](pass-297.md#competing-values) and [pass 299](pass-299.md#does-a-shared-prefix-explain-the-shorter-answer). The three grids contributed 72, 96 and 64 records respectively. The separate spacing experiment, longer relays and coding studies are excluded. No new training or inference was run.

The original trials used [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423), runner SHA-256 prefix `03bf024cd1b51885`, seven to nine lessons per case and a 128-probe budget. The caller chose both pool pairs and forwarded the first answer unchanged to the second autonomous integration call. An empty first answer stopped the relay.

The review checked each raw call against its planned pool pair, input, output and tier. It counted each full serialized input once after removing only the row identifier, retaining the query, routing and ordered lessons. The 232 records reduced to 81 distinct inputs. They share cues and trained values, so they cannot establish an independent error rate for new domains. This analysis covers the exposed tiers on this assisted development route. It provides no typed, rendered, executed or held-out result.
