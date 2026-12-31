# When repetition helped coding recall · December 31, 2026

**Best configuration** · [Caller-assisted autonomous relay](#what-changed-with-training), 32 probes per step. Three mixed orders tied at 64/96 valid presentations each, with 0/16 unseen combinations and 56/56 controls rejected.

## What changed with training

All eight additional correct proposals per mixed order came from teaching the prefixed request for subject B. On every other matched request, the final answer stayed identical.

Within each panel, A and B were two subjects for the same coding operation. Six extra training examples used a common prefix. Four positions varied as shown below. Positions two and five in the six-example sequence stayed fixed on the other operation. The caller selected pools 1 → 2 → 4 and passed the first reply unchanged, stopping on silence. Both steps used the method named in the column.

| Four variable examples | Correct first replies for A with direct integration | Correct final proposals with direct integration | Correct final proposals with autonomous integration |
|---|---:|---:|---:|
| AAAA | 8/8 | 8/96 | 56/96 |
| AAAB | 8/8 | 8/96 | 64/96 |
| AABA | 8/8 | 8/96 | 64/96 |
| AABB | 0/8 | 8/96 | 64/96 |

With AAAA, direct integration copied A into 16 first replies that needed a different subject. Each mixed order turned those 16 errors into silence. AABB also lost eight correct first replies for A. The final score hid that loss because even the correct first replies for A had led to silence. All eight direct final hits per order were repeats of one other taught edit.

Two subjects never received the prefix in training. Across all methods and orders, those combinations produced **0/128** correct edits. A changed separator requirement scored **0/64**. The relay rejected **448/448** control presentations, including missing, conflicting, unknown, denied and wrong-file cases. Each method and order contributed 56 controls.

## Same message, different edit outcome

In 56 paired presentations, both methods returned the same correct first message under the same training and context. The outcomes below cover only these pairs.

| First message | Times its message-to-edit link was taught | Direct final hits | Autonomous final hits |
|---|---:|---:|---:|
| One byte, one taught task | 4 | 32/32 | 32/32 |
| Ten bytes, four other subjects | 1 | 0/24 | 24/24 |

Message length, task, training order and repetition varied together. The comparison cannot identify which caused the gap. We did not switch methods between steps, so this comparison cannot isolate the effect of changing only the second step.

An earlier review of the first three panels found six groups where three requests requiring different edits produced the same first message. A later step receiving only those bytes could not distinguish the three requests. Both reviews reuse the study records and add no calls.

## Reproduction and scope

Four panels covered two operations with the roles of A and B reversed. Each used four orders, two methods, two context assignments and 19 requests per combination, including 12 valid requests and seven controls. The resulting 1,216 fresh development restores produced 1,536 calls, including 320 forwards. These are repeated presentations. The [match audit that included the first panel](pass-345.md#audit-scope) overlaps this study.

The independent study used two requested threads, revision `9617b702cf99`, library `146855c52bd3`, checkpoint `f10f19ab181b`, schedule `f3ee660024de`, fixture `b41f5629b46f` and runner `fce834dd2534`. Hyp3rF0cu$ v2 ranked the question before testing and replayed 64 conditions afterward. Abbreviated SHA-256 identifiers cover the design `35b2b539862d`, results `15da37e36417`, replay `3b134e240be0` and two reviews `5bff434c62af` and `7346e50edde0`.

## Worker attempts

- **346** · All three workers ranked the frozen input. One of four planned native diagnostics ran. Direct integration at 64 probes returned silence on a taught request, matching the [earlier miss](pass-341.md#pass-341-correction). The call exited successfully and independent grading confirmed the miss. A resource check stopped the batch before the second call. Runner `7ff3f1dc8952`, plan `135fe028cd82`, receipt `0838865e8bbd`.
- **347** · All three ranks completed. Insufficient free disk space blocked all three opening checks.
- **348** · Two workers cleared ranking and resource checks. The third had too little time left to rank. The launch window closed without another native call.

The eight completed worker checks revisited the same 180 historical records. The worker panel remains incomplete. No new matched native control result, typed or rendered score, executed edit, cluster contribution or held-out result is claimed.
