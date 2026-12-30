# Subject tracking and unseen coding · December 30, 2026

## Subject and arrival order

**Pass 282.** Each mixed history contained one event about the requested subject and one about another subject. Reversing their arrival order left the required answer unchanged.

| Where the relevant event arrived | Correct | Wrong | Silent |
|---|---:|---:|---:|
| First | 0/4 | 2/4 | 2/4 |
| Last | 4/4 | 0/4 | 0/4 |

These eight cases belong to a 17-case development comparison. Each revision answered **7/12** valid requests correctly, gave three wrong answers and stayed silent twice. Each declined **3/5** controls and falsely accepted two. Both returned the same result on every row.

### What predicted the mistakes?

The [earlier subject test](../2026-12-29/passes-280-281.md#wrong-subject-controls) varied whether an incorrect name introduced an unfamiliar byte. A late pass 281 comparison extended those ten cases to 18. Each revision answered both valid requests correctly but accepted 7/16 wrong-subject histories. Five of the eight added controls produced false answers.

An exploratory rule fit all 16 controls. Compare the distinct bytes in the last event with those in the trained event for that status, ignoring order and repetition. All seven matches produced a false status. All nine differences produced silence. This rule also reproduced all 17 outputs in the mixed-history comparison, including errors.

Pass 282 then recorded predictions before testing six more histories. Each began with a relevant event and ended with an event about a different subject. The two rules differed on whether the number of occurrences of each byte mattered.

| Change to the final event | Observed behavior per revision |
|---|---|
| Transpose letters, preserving counts | Two wrong answers |
| Change counts, preserving the distinct bytes | Two wrong answers |
| Introduce an unfamiliar byte | Two silent responses |

The distinct-byte rule predicted **6/6 outputs** and the count rule predicted **4/6**. The brain answered **0/6 correctly**. This small comparison tests a description of the observed behavior. It does not identify the internal mechanism.

Each test used the same inputs on [October d57d0580](https://github.com/C4rr13rX/W1z4rDV1510n/commit/d57d0580c17e654f659979d4f8b7c08bbeb8dcc2) and [later 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423). The caller supplied the events and selected pool 1 for native `integrate(1, 3)`. Each case used a fresh brain with 72 lessons and 128 probes. The pinned executables matched pass 280. No typed answer, rendered response or tool execution contributed to these counts.

## Unseen coding requests

**Separate training study.** Hyp3rF0cu$ prioritized testing whether varied instructions for other tasks would help on a target file. The target edit was taught once. Six pairs of fresh brains then received either repeated instructions or varied wording for the same three unrelated tasks. Actions, episode counts and order matched within each pair. Wording length varied.

The study used one shared four-episode baseline and paired runs at 7, 13, 25, 49, 97 and 193 total episodes. All 13 runs used revision `9617b702`, the same initial checkpoint, native autonomous integration and 64 probes. The probe executable SHA-256 prefix was `6193d9e9541b7012`.

| Measure | Result |
|---|---:|
| Taught action reproduced byte for byte | 13/13 |
| Unseen paraphrase answered | 0/13 |
| Request for new behavior answered | 0/13 |
| Missing, unknown, conflicting or denied requests declined | 52/52 |

The study repeated **two distinct unseen requests**. One changed the wording. The other required an optional parameter. Neither produced a tool action to execute. No candidate qualified on unseen requests.

At 193 episodes the reported confidence rose from 0.00733 to 0.08565 for the paraphrase and from 0.00719 to 0.03223 for the changed behavior when the unrelated wording varied. Both requests still had zero reported input atom coverage. The higher values establish no accuracy gain.

## Relay and execution diagnostics

**Pass 281 closeout.** Offline verification recovered the previously reported 130 relay records. The retry reached its time check before either arm launched. It added no scored calls.

**Pass 282 relay.** The caller directed the same 1,024-step path on the later revision with 128 probes, two threads and a 100-second child limit. The full 3,073-lesson run timed out after 100.38 seconds with no recorded hops. The 388-lesson run preserved the extra off-route lesson, returned the taught transfer at step 129 and fell silent at step 130. That process finished in 24.39 seconds. The timeout leaves the endpoint comparison unresolved. Elapsed process times include setup.

**Pass 282 execution.** The same shell command completed once in three attempts with pipe capture and once in three with file capture. A separate direct Python process control completed three times out of three. Each call had a 15-second limit. Neither capture mode eliminated timeouts. These were process checks, with no coding credit or held-out evaluation.
