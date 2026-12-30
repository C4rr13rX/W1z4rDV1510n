# Passes 289–290 · December 30, 2026

## Does a taught query prime the next edit?

**Pass 290.** Direct integration repeated the same 131-byte taught edit even when a denied request came first. The preceding exact query in [pass 288](pass-288.md#direct-and-autonomous-integration) was unnecessary for this behavior.

Each target ran first on one fresh copy of the checkpoint and immediately after exact recall on another. Six sequences produced nine native responses, including three exact recalls. All nine returned the same bytes with speculative grounding, integrated confidence 1.0 and strongest-match Jaccard similarity 0.0.

| Target | First request | After exact recall |
|---|---|---|
| Paraphrase | Ungrounded proposal | Ungrounded proposal |
| Different required behavior | Wrong edit | Wrong edit |
| Denied request | False proposal | False proposal |

The state files matched within each pair after the runs. The results leave open whether teaching order biased the response. No proposed edit reached execution.

The probe reused the 197 training episodes from pass 288, with 64 probes and two threads. **Pass 289** exceeded its 95-second build limit, blocking all nine observations. Pass 290 built the unchanged probe in 47.68 seconds. An initial scoring error expected a full request set for each sequence. Recovery verified the saved outputs and ran only the missing sequences on fresh copies. Executable SHA-256 prefix `6e384f276111`.

## Withdrawal control

**Pass 290.** The caller supplied a different route through the same 3,073 lessons used in [pass 287](pass-287.md#restoring-the-final-transition). With the same starting cue, the relay reproduced 128 taught transitions and then returned no output at step 129, as expected. The process exited successfully in 132.76 seconds under a 300-second limit.

| Route | First source pool | Observed calls | Endpoint |
|---|---:|---:|---|
| Pass 287, live | 1,027 | 1,024 | Correct final answer |
| Pass 290, withdrawn | 3 | 129 | Correct silence |

The caller chose the pool pairs and fed each output into the next call. **Pass 289** stopped before inference when a check for matching initial routes failed. The planned pairs differed at steps 1 through 130. Pass 290 checked each output against its own route. This is one negative control with a different starting pool. It cannot isolate the effect of removing a single link or demonstrate autonomous routing. The unequal call counts also preclude a speed comparison. Both runs used the same runner, SHA-256 prefix `fcca05e480c54a12`, with 4,125 allocated pools.

## File evidence

**Pass 289 scoring correction.** The [single-pool decoder](pass-288.md#file-context-retry) returned the taught edit for both unseen requests. The changed behavior makes one edit demonstrably wrong. The paraphrase remains unverified. All 52 raw outputs and the 13 false proposals on 13 single-pool controls are unchanged. The audit flagged state counter changes on 25 of the 52 observations. Their effect is unresolved.

**Pass 290.** A follow-up compared training the request and file evidence together with teaching them separately. Each arm planned five episodes, the same checkpoint and file inventory, 64 probes and a separate restore for each of 16 requests. Linking exceeded the 85-second limit. All 32 observations were blocked before inference, so neither arm has an accuracy score.

These development studies used [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423). Hyp3rF0cu$ ranked the comparisons. No typed or rendered replay, executed coding task or held-out cross-domain result contributed to the counts.

## Archived seed check

**Pass 106, rechecked from saved outputs.** On each of revisions `9617b702` and `d57d0580`, six processes each ran four combinations of seed installation and pre-turn recall. Seeded turns recalled 21/21 pairs in the post-turn audit. Unseeded turns recalled 0/21.

Querying installed seeds before the turn raised activation for the action supported by the current input from 0.933 to 4.393 and 6.306 respectively. The other three conditions stayed at 0.933. All 48 turns still emitted the same two native actions, including one without a current source. Increased activation did not eliminate that extra action. This is an archived simulation check, separate from the coding and relay results.
