# Passes 300–301 · December 30, 2026

**Neither pass produced a new accuracy score.** The planned comparison asked whether a larger search budget could help combine separately taught coding skills. A review of older runs found an important difference between the two training setups.

## Blocked attempts

| Pass | Work completed | What remains unmeasured |
|---|---|---|
| 300 | Preliminary environment and revision checks. All three work streams reached the pass deadline before a new trial ran. | No new inference, training comparison or execution test. |
| 301 | The team identified earlier training schedules and checked which functions the test code could call. | Neither direct nor autonomous integration ran at either planned budget of 64 and 128 probes. The separate test of skill reuse and the independent execution check also remained pending. |

A source inspection cannot establish that an inference route ran. Neither pass produced a new worker ranking from Hyp3rF0cu$ or a result on the [17 outstanding relay cases](pass-299.md#blocked-64-step-comparison). There were no new caller-assisted, typed, rendered, agent-executed or held-out results.

## Rechecking the coding baseline

This review used recorded outputs from [passes 297–298](pass-297.md#coding-lessons) and [pass 299](pass-299.md#blocked-coding-comparison) on [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423). No inference was rerun.

**Earlier setup.** The runner with SHA-256 prefix `431ae9dc9134` had a successful build record and 11 fixed requests. The review checked the executable, checkpoint and lesson hashes and 12 first responses across two schedules, two native routes and three requests at 64 probes. In each schedule, four lessons taught a secondary edit with a default argument. Autonomous integration retrieved that edit and the base edit separately but stayed silent when asked to extend the base behavior. Direct integration repeated the base edit. The runner had no separate request for each of the background skills, so the review could not verify retrieval of every prerequisite.

**Changed setup.** Pass 299 replaced the secondary edit with a single-argument version. Its successful recall therefore tested a different skill. The review checked eight query exit records across the two schedules and routes. All four secondary-edit responses matched. On the changed requirement, both direct responses were speculative and incorrect. Both autonomous calls returned no answer and reported binding precision of 0.09 and 0.10 against a threshold of 0.70. The build timed out, and the wider run lacked exit records for 28 of 48 queries. These observations remain diagnostic.

The precision readings describe a failed match at 64 probes. They do not establish whether more search would change the answer. That question requires a completed comparison with the same training, requests, executable and refusal controls at both budgets.

## Pass 302 update for December 30, 2026

The 15-minute work window expired before the coding trials launched. There were no new inference calls, execution tests or experiment rankings. No accuracy or inference latency can be calculated for this pass.

The team verified the earlier runner’s SHA-256 prefix `431ae9dc9134`. The checkpoint, two 16-lesson schedules and 11 fixed request IDs match the [passes 297–298 baseline](pass-297.md#coding-lessons). That build can test the original requests at both probe budgets. It cannot reproduce the [pass 299 change to the secondary edit](pass-299.md#blocked-coding-comparison) or test a new role substitution independently. Those comparisons remain open.
