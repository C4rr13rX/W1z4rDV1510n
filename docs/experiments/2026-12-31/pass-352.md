# What changed when one operation got a fifth example · December 31, 2026

**Best configuration** · [Earlier AAAB training](pass-348.md#what-changed-with-training), caller-assisted autonomous relay, 32 probes per step. **64/96** valid proposals, **0/16** unseen combinations, **56/56** controls rejected.

## Which answers disappeared

The autonomous relay fell from **64/96 to 56/96** in each of four training orders. All eight losses came from requests for a subject whose prefixed example was omitted. The relay went silent on each. All other final replies stayed the same. The four comparisons reuse the same eight earlier successes.

Both studies used six extra examples. The earlier AAAB schedule assigned four to one coding operation and two to another. The new schedules assigned five to the first operation and kept just one example of the other in slot three. The order also changed, so the comparison cannot isolate the effect of removing the example.

## What the final score hid

A and B stand for two subjects of the same operation. The table shows the five examples of that operation, omitting the fixed third slot. Both methods used the same caller-selected path through pools 1 → 2 → 4. The caller forwarded the first reply unchanged or stopped on silence.

| Order | Direct first replies correct for prefixed A | Direct first replies copying A on unseen combinations | Direct final hits | Autonomous final hits |
|---|---:|---:|---:|---:|
| AAAAB | 8/8 | 0/16 | 8/96 | 56/96 |
| AAABB | 8/8 | 0/16 | 8/96 | 56/96 |
| BAAAA | 8/8 | 8/16 | 8/96 | 56/96 |
| BBAAA | 8/8 | 8/16 | 8/96 | 56/96 |

Changing the split from four against one to three against two left every first and final reply unchanged within each direction. Reversing the orders turned 16 silent first replies into incorrect copies of A. Each copy matched the correct first reply for a different request byte for byte. Even on prefixed A itself, direct integration produced **0/8** final edits per order.

A forecast recorded before the remaining trials anticipated eight wrong copies and no copies on four other presentations. All four were silent. Those 12 checks covered two repeated requests. They count within the table.

## Scope and reproduction

Across both methods and all orders, the relay scored **0/128** when the prefix was new to the subject and **0/64** on the changed separator requirement. Each method rejected 56/56 controls per order, **448/448** overall, including missing, conflicting, unknown, denied and wrong-file cases.

Four panels swapped A and B across two operations. Each panel combined four orders, two context assignments, two methods and 19 requests (12 valid and seven controls). The independent development study used 1,216 clean restores and 1,520 calls, including 304 forwards. Partial reports overlap these totals. The outcomes measure proposals. No edit was executed, and no native, typed, rendered, cluster or held-out score follows from this relay.

The run used two threads, revision `9617b702cf99`, library `146855c52bd3`, checkpoint `f10f19ab181b`, runner `fce834dd2534`, schedule `f3ee660024de` and fixture `b41f5629b46f`. Hyp3rF0cu$ v2 ranked the question before testing (`3b134e240be0`) and replayed 64 conditions afterward (`f76ce88a5cfa`). Abbreviated SHA-256 identifiers cover the design `a98dc3a20db2`, results `2b9b9e101fee`, matched comparison `45995946a11e` and forecast `98024ba40ec7`.

## Worker attempts

The separate worker test paired two taught edits with direct and autonomous native recall at 64 probes, followed by missing-file controls. Neither pass produced a fresh query or a score.

- **351** · One worker produced provisional ranking output but ran out of time before completing verification. No worker completed a verified rank.
- **352** · All three workers ranked the frozen input and rechecked the same 180 historical records, including 36 silent separator misses and 144 control rejections. Two opening checks found less than 3,072 MiB of available memory. A later capacity check passed, but the final resource check stopped dispatch before inference. The receipt does not specify which resource failed.

The [previous worker report](pass-350.md#historical-checks) describes the reused evidence. The frozen input was `0a4ac1f2e239` and the planned native runner was `7ff3f1dc8952`.
