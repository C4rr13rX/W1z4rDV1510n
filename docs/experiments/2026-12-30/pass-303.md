# Pass 303 · December 30, 2026

**Increasing the probe budget from 64 to 128 changed none of the 22 paired outputs.** Both native routes recalled the two taught edits independently. Neither applied the optional argument from one edit to the other when the request changed.

## Native results

The [previously blocked comparison](pass-301.md#pass-302-update-for-december-30-2026) completed all 44 queries. Each budget used the same 11 requests on each of two routes. The table shows the results **at each budget**, with the two budgets compared byte for byte.

| Request group | Direct integration | Autonomous integration |
|---|---:|---:|
| Taught edits recalled | 2/2 | 2/2 |
| Unseen paraphrase answered correctly | 1/1 | 0/1 |
| New behavior supplied | 0/1 | 0/1 |
| Invalid requests declined | 0/7 | 7/7 |

Direct integration returned the old target edit on the paraphrase, the changed requirement and all seven invalid requests. That proposal matched the paraphrase but failed to distinguish it from requests requiring different behavior or silence. The controls included missing information, conflicting instructions, an unknown subject, a denial and a wrong file. These were textual checks. No proposed write reached a tool.

Autonomous integration stayed silent on both unseen requests. On the changed requirement it reported binding precision of 0.10 against a threshold of 0.70 at both budgets. The direct proposal was speculative. The comparison varied the available budget. It did not establish how many probes the runner actually used or a maximum useful search depth.

## Replay and controls

The runner used [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423) and the [pass 297–298 optional-argument schedule](pass-297.md#coding-lessons). Four background functions were taught twice each, followed by four examples of the secondary edit and four of the target edit. Each query started from a separate checkpoint restore. The two taught requests came first in the run order. Runner SHA-256 prefix `431ae9dc9134`.

An initial check rejected the formatting of the case list before inference. After correcting that check, the team verified all 11 request strings against the compiled cases. Hyp3rF0cu$ ranked the budget comparison before dispatch. All 44 processes exited successfully. One timing sweep cannot establish a speed advantage.

At 64 probes, 21 of 22 outputs matched the earlier run on the same training schedule. Direct integration now retrieved the secondary edit where it had previously returned the target edit. The cause remains unresolved. That difference was already present at 64 probes and cannot be credited to the higher budget.

A separate replication reached experiment selection after a missing ranking field was corrected. Its deadline expired before any of its 44 planned queries ran. Those cases contribute no scores.

A standalone execution check used two synthetic implementations. The reference passed 6/6 behavior checks. The one-argument control passed only the default case and failed the other five calls with an explicit second argument. These checks tested the scorer independently of the brain. No generated code was executed in this pass.

These are development results. No typed or rendered chat response, agent execution or held-out cross-domain result was measured.
