# Passes 330–331 · Combining familiar message parts · December 30, 2026

**Best configuration** · [Caller-assisted autonomous relay](#full-requests), 32 probes per step. All schedules tied at 16/16 repeats of two taught edits overall, 0/8 changed requests and 56/56 controls rejected.

## What the second step learned

The caller supplied four messages directly to the second step. Two appeared in the expanded training schedules. The other two combined a familiar operation with a subject previously paired with the other operation. Each message ran under two label assignments.

| Autonomous second step | Familiar pairings | New pairings |
|---|---|---|
| Original training and repeat | 8/8 silent | 8/8 silent |
| Matching subject links | 4/4 correct stored edits | 4/4 silent |
| Exchanged subject links | 4/4 followed the exchange | 4/4 silent |

Exchanging the subjects changed all four familiar replies to the other assigned edits. Each reported confidence 1.0 despite naming the wrong subject for the supplied message. The direct second step stayed silent on all 32 presentations. Across both routes, **all 32 presentations of the two new pairings were silent**.

The autonomous diagnostics distinguished two reasons for silence under the expanded schedules. One new pairing showed full input coverage but no activated target in pool 4. The other reported binding precision of 0.60 in pool 2, below the 0.70 threshold. Each pattern repeated four times on one message. Whether the byte positions shared with other training messages contributed to this difference remains untested.

## Full requests

Hyp3rF0cu$ v2 selected an output composition test following [pass 329](pass-329.md). The original schedule and its repeat used 16 lessons and 24 pairs each. Both expanded schedules added eight examples with two links each, from request to ten-byte message and from message to edit. Exchanging subjects within each operation preserved the requests, intermediate messages, output frequencies and lengths. Training omitted the requested combination.

Each route saw four valid requests and seven controls under four schedules and two opposite label assignments. Native inference used 64 probes from pool 1 to 4. The [relay](pass-321.md#live-relay) used a caller-selected path through pool 2 and forwarded only the actual nonempty reply, unchanged.

| Route | Taught edits | Paraphrase | Changed request | Valid silent | Valid wrong | Controls rejected |
|---|---:|---:|---:|---:|---:|---:|
| Native direct | 0/16 | 0/8 | 0/8 | 32 | 0 | 56/56 |
| Native autonomous | 0/16 | 0/8 | 0/8 | 16 | 16 | 56/56 |
| Assisted direct | 8/16 | 0/8 | 0/8 | 24 | 0 | 56/56 |
| Assisted autonomous | 16/16 | 0/8 | 0/8 | 16 | 0 | 56/56 |

Neither expanded schedule changed any first or final reply on full requests. Direct assistance recovered eight silences. Autonomous assistance corrected 16 errors. Neither damaged a correct reply. No control produced an intermediate label. The subject exchanges affected only the separately supplied inputs.

## Verification

The independent study completed 496 fresh restores and 520 calls in seven segments. After a memory or time stop, testing resumed at the first untouched record. The 352 full requests, 32 first-step checks, 64 supplied messages and 48 original label checks are separate counts. The original labels retrieved their edits 32/32 times, and the unused label gave 16/16 silences. Replaying the results index added no trials. No typed, rendered, executed or held-out score was measured.

Revision `9617b702cf99` used two requested threads. SHA-256 prefixes were `146855c52bd3` for the library, `4218516d35db` for the diagnostic runner, `f3ee660024de` for the original schedule, `6083fe71dc1b` for the plan and `5a85442b2ce4` for the results.

## Worker attempts

The independent run began after the [pass 330 worker window](pass-329.md#pass-330-worker-window). In pass 331 the three opening reports arrived 542–563 seconds into a 900-second window. No worker claim, ranking or inference was recorded before expiry. These attempts have no accuracy score.
