# Passes 293–294 · December 30, 2026

## Wording and incorrect proposals

**Pass 294.** Direct integration matched the answer to a paraphrase after training on four rewrites. It also returned that same 131-byte edit on the request for different behavior and all seven invalid controls. **All nine grounding reports were identical and speculative**, with integrated confidence 1.0 and strongest-match Jaccard similarity 0.0. The paraphrase match alone gives no evidence that the system distinguished the requests.

Both arms began with the same twelve episodes. The final four either repeated the original instruction or used four different phrasings of the same task. Each phrasing was 90 bytes and taught the same edit. All 28 calls completed, each as the first query on a separate restore.

| Native route and request | Four repeats | Four rewrites |
|---|---|---|
| Direct, paraphrase | Silent | Expected bytes, speculative |
| Direct, changed behavior | Silent | Wrong edit |
| Direct, seven invalid requests | 7 rejections | 7 false proposals |
| Autonomous, original instruction | Recalled | Silent |
| Autonomous, second taught task | Recalled | Recalled |
| Autonomous, two unseen requests | Both silent | Both silent |
| Autonomous, denied request | Rejected | Rejected |

The direct controls covered missing details, unknown, conflicting, denied and wrong-file requests. The autonomous route received only the denial control. The original instruction appeared in training only in the repeat arm, so its result in the rewrite arm measures transfer to that wording. Direct integration had no exact-recall check in this comparison. The executable SHA-256 prefix was `5e0af1d3e368`.

## Training background

**Pass 293.** A clean build compared eight unrelated coding episodes with eight neutral episodes. Both arms then received four examples of each of two target edits. Each of eight calls used a separate restore. In each arm, autonomous integration recalled both taught edits. Direct integration declined the denied request and missed the changed behavior. No output bytes differed in the four matched pairs. The executable SHA-256 prefix was `f448018da0db`. This test used different training from the [provisional teaching-order replay](pass-292.md#teaching-order).

A separate pass 293 comparison restored one brain per route and presented the same seven requests in sequence after four training episodes. Direct integration stayed silent throughout. Autonomous integration retained the exact edit. Both missed two unseen requests and declined all four text controls. The executable SHA-256 prefix was `6193d9e9541b`.

An independent check of the [13 archived training runs](pass-282.md#unseen-coding-requests) confirmed the original 91 outcomes. The in-memory neuron count increased by one on the conflict request and by two on the denied request in all 13 runs. Both fresh seven-request sequences showed those changes too. The counters do not establish that the changes persisted or influenced later answers. The denial test changed the request text without changing actual permissions.

## One call versus a relay

**Pass 294.** The [pass 293 relay](pass-292.md#endpoint-timeout) reached the first two taught values when the caller passed each result to the next pool. The new comparison asked each native method for the value at distance one or two directly from the starting cue. The caller supplied the source and destination pool IDs. Each call started fresh with the same 384 lessons and 8,221 allocated pools.

| Destination | Direct integration | Autonomous integration |
|---|---|---|
| One step | Silent | Correct, highly grounded |
| Two steps | Timed out | Silent |

The direct two-step process exceeded its 60-second limit without a result. That case remains unscored. The autonomous two-step call completed without an answer. This single route provides no general depth limit. The runner SHA-256 prefix was `fcca05e480c54a12`.

Hyp3rF0cu$ prioritized these development comparisons. The measured probes used [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423), with 64 probes for the coding tests. No typed or rendered response, tool execution or held-out cross-domain result contributed to these counts.
