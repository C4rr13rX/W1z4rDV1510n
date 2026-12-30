# Pass 291 · December 30, 2026

## Probe settings

**Raising the configured derivation probe budget from 64 to 128 changed none of the 20 paired answers or grounding reports.** Both settings reproduced the [pass 288 results](pass-288.md#direct-and-autonomous-integration) for each route. The runs measured 40 native responses on ten distinct development requests.

| Route | Probe setting | Taught edit | Grounded unseen answers | Invalid requests declined | False proposals |
|---|---:|---|---:|---:|---:|
| Direct integration | 64 | Speculative | 0/2 | 0/7 | 7/7 |
| Direct integration | 128 | Speculative | 0/2 | 0/7 | 7/7 |
| Autonomous integration | 64 | Highly grounded | 0/2 | 7/7 | 0/7 |
| Autonomous integration | 128 | Highly grounded | 0/2 | 7/7 | 0/7 |

Direct integration repeated the taught edit throughout. That left the paraphrase unverified and gave the wrong behavior on the other unseen request. Autonomous integration stayed silent on both. The controls covered missing information, unknown, conflicting and denied requests, and a wrong file. They tested text alone.

Each run restored the same checkpoint once, trained on 197 episodes and queried pools 1 and 4 in the same order with exact recall first. The [pass 290 probe](pass-290.md#does-a-taught-query-prime-the-next-edit) used two threads. Its executable SHA-256 prefix was `6e384f276111`. The settings do not establish how many probes inference consumed. Runs at the two settings overlapped in time, with one observation per configuration, so there is no speed comparison.

Hyp3rF0cu$ ranked a separate test reversing the order of two taught edits. The saved ranking matches the plan and predates inference. A later attempt to reuse the same receipt failed. All 44 teaching-order observations remain pending.

## File context

The [pass 290 file experiment](pass-290.md#file-evidence) cleared its previous build timeout. The probe linked in 57.23 seconds under a 155-second limit, with executable SHA-256 prefix `e76ef0cf8082`. The caller-assisted comparison kept the same checkpoint, training inputs and 64-probe setting. It varied whether the request and file inventory appeared in the same lesson or separate lessons.

All 32 processes completed four task lessons and stopped at the fifth, neutral lesson before any query. The lesson targeted pool 3, while each restored identity listed only pools 1, 2 and 4. This mismatch is a candidate cause. A controlled retry is needed to establish causation. **Both arms had 16 blocked cases and no measured accuracy.**

## Native reach

The research window closed before the [two routes](pass-290.md#withdrawal-control) could be tested without relayed answers. Thirteen prepared inputs retained the cue and 3,073 lessons. Two specified automatic endpoint queries and eleven specified direct distances from 1 to 1,024 in powers of two. The caller selected source and destination pools. None ran. A separate allocation control also remained pending.

These studies used [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423). No typed or rendered responses, tool executions or held-out cross-domain results contributed to the counts.
