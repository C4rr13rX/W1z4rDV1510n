# Can two perfect scores identify the right subject? · December 31, 2026

**Best configuration** · [Caller-assisted direct relay](#when-both-scores-were-perfect), 32 probes per step. No winner on prefixed requests. All 176 presentations ended without an edit.

## When both scores were perfect

Of 36 first replies with both a strongest-match Jaccard score of 1.0 and fabric confidence of 1.0, **10 named the wrong subject**. Requiring both scores to be perfect would still let those errors through.

| First step | Presentations | Both scores at 1.0 |
|---|---:|---:|
| Correct subject | 26 | 26 |
| Copied a different subject | 24 | 10 |
| Silent | 126 | No reply to assess |

For each of those ten errors, another request in the same training schedule and context produced the same message byte for byte. It named the correct subject for that other request. The two replies also tied on input coverage. These ten errors represent five distinct substitutions, each observed under two context assignments.

The caller chose pools 1 → 2 → 4 and used direct integration at each step. It stopped on silence and otherwise forwarded the message unchanged. All 50 messages reached the second step. None yielded a final edit.

## Audit scope

We rechecked every prefixed request on this route in four development records. Training varied the subjects and order of six extra prefixed examples. The audit included both taught and unfamiliar subject–prefix combinations.

| Source | Presentations |
|---|---:|
| [Training variety](pass-341.md#training-variety) | 64 |
| [Example order](pass-343.md#does-example-order-matter) | 48 |
| [One operation changed](pass-343.md#changing-one-operation) | 16 |
| First completed panel of the repetition study | 48 |

The repetition study remains open. Only its frozen first panel contributed to this audit. The 176 records are repeated presentations from existing runs. The audit added no inference, negative controls, native standalone results, typed or rendered scores, execution or held-out evidence. No thresholds changed.

The source runs used revision `9617b702cf99`, library `146855c52bd3`, checkpoint `f10f19ab181b`, schedule `f3ee660024de`, runner `fce834dd2534` and two requested threads. The audit record is `9324ecf2c946`. Identifiers are abbreviated Git or SHA-256 hashes.

## Worker attempts

All three researchers used Hyp3rF0cu$ v2 and rechecked the same 180 historical calls in both passes. The three proposed comparisons tied. Neither pass produced new worker inference or execution scores.

- **344** · A Windows process check failed before the first launch. The retry reached its first clock check with 60.46 seconds left. The next check closed the window before any of the four native calls ran.
- **345** · All three opening checks cleared the memory and disk requirements. The launch researcher reported pausing to review a message about a later experiment. By the next check, 21 seconds remained against the 60-second minimum.
