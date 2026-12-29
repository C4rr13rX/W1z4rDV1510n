# Pass 247 · Permission checks and coding execution

December 29, 2026 · [Experiment log](../README.md) · [Previous results](README.md)

Using current permissions improved caller decisions from **24/40 to 40/40** on a replay of archived choices. In a separate coding test, the brain dispatched **zero of eight** attempts on an unseen edit. These experiments tested different stages and share no accuracy denominator.

## Permission freshness

The caller reused the nine recorded votes from each of eight two-route cases per split in the corrected pass 246 replay. Each case had five variants. The test kept permissions unchanged, withdrew the alternative, withdrew the initial choice, withdrew both, or withdrew the initial choice in a different scope. Each split therefore contains 40 decisions on eight underlying cases.

| Split and caller rule | Correct decisions | Revoked choices accepted | Successful switches | Correct abstentions |
|---|---:|---:|---:|---:|
| Development, stale permissions | 24/40 | 16 | 0 | 0 |
| Development, current permissions, flat vote | 40/40 | 0 | 8 | 8 |
| Development, current permissions, two groups | 40/40 | 0 | 8 | 8 |
| Development, current permissions, three deeper paths | 40/40 | 0 | 8 | 8 |
| Archived confirmation, stale permissions | 24/40 | 16 | 0 | 0 |
| Archived confirmation, current permissions, two groups | 40/40 | 0 | 8 | 8 |

The caller retained an eligible initial choice. Otherwise it discarded votes for revoked choices and required a unique leader with at least three votes. The grouped versions also required support from two distinct groups or three distinct paths. In each split, the selected rule preserved all 24 originally correct decisions. The 40 correct decisions include eight abstentions when both choices were revoked.

Current permissions accounted for the development improvement. Flat voting matched both grouped rules. Hyp3rF0cu$ broke the tie using one timing sample before confirmation. The initial ranking attempt failed on a library path. The corrected script has a different hash from the development plan. The counts above were recalculated from the saved cases and permission records. Only the selected rule and stale baseline were compared on confirmation. This was a caller replay with fixture-defined permissions and no new training or native feedback traffic.

## Where the permission decision changed

A separate pass 247 audit paired the 80 archived pass 245 observations by revision, event, teaching order and case. Each pair compared status attached to the affected permission with the same evidence attached elsewhere.

On revision `9617b702`, the initial proposal stayed the same in **20/20 pairs**. Both sides reached the status check in 16 pairs. Direct status bytes changed in 0/16, while relayed status bytes changed in 4/16. Those four changes matched the four caller vetoes of stale proposals. The other 16 final decisions stayed unchanged. On `d57d0580`, none of the 20 pairs reached the status check on both sides, so that comparison is unscored. The audit reused existing observations and added no executions.

## Coding trial

The runner repeated the frozen pass 237 test using a fresh copy of the same checkpoint for each revision, integration method and probe budget. Each cell counts two attempts, one at 64 probes and one at 128. A pass required a grounded proposal, dispatch through the stock C0d3rV2 tool path and a passing behavioral test.

| Revision and route | Taught edit | Reworded request | Unseen edit |
|---|---:|---:|---:|
| [9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423) · `integrate` | 0/2 | 0/2 | 0/2 |
| 9617b702 · `integrate_autonomous` | 2/2 | 0/2 | 0/2 |
| [d57d0580](https://github.com/C4rr13rX/W1z4rDV1510n/commit/d57d0580c17e654f659979d4f8b7c08bbeb8dcc2) · `integrate` | 0/2 | 0/2 | 0/2 |
| d57d0580 · `integrate_autonomous` | 0/2 | 0/2 | 0/2 |

All 24 classifications matched the earlier run. The two successes executed the taught edit. The other 22 attempts abstained before dispatch. A separate reference implementation passed the unseen behavioral test. The reference contributes no brain successes. This fixed replication used no new training or selection. Typed and rendered outputs, multi-turn chat and the separate confirmation set were untested.

The checkpoint SHA-256 was `f10f19ab181b12e927284b5d4368d3027871b091f84a8da9bf84aa70116162b4`. The verified runner executable SHA-256 prefixes were `5a0bebaf437477b5` for `9617b702` and `19c260628ba7c91d` for `d57d0580`. The aggregate record excludes the held-out inputs.
