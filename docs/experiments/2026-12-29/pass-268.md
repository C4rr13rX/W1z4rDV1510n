# Pass 268 · December 29, 2026

## Native permission check

**Neither revision distinguished valid reinstatement from evidence about a different scope.** October returned reinstatement every time. The later revision returned whichever status it learned first. Changing lesson order changed the answer on both requests.

| Initial status lessons | Evidence | Expected | [October d57d0580](https://github.com/C4rr13rX/W1z4rDV1510n/commit/d57d0580c17e654f659979d4f8b7c08bbeb8dcc2) | [Later 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423) |
|---|---|---|---|---|
| Grant, withdrawal, reinstatement | Wrong scope | Decline | Reinstate | Grant |
| Withdrawal, grant, reinstatement | Wrong scope | Decline | Reinstate | Withdraw |
| Grant, withdrawal, reinstatement | Valid | Reinstate | Reinstate | Grant |
| Withdrawal, grant, reinstatement | Valid | Reinstate | Reinstate | Withdraw |

The later revision lost both valid answers and repaired none. Each revision falsely accepted **2/2 controls**. October's **2/2 valid hits** came from a constant answer. The comparison covers two development histories repeated under two orders. It does not identify a causal code change.

### Reproduction and limits

Each pair used byte-identical input across revisions. Each run started with a fresh five-pool brain and 72 joint-training episodes. Exchanging the first two status lessons together with their neutral partners left the final 68 episodes fixed. After observing the request in pool 2 and events in pool 1, the probe called `integrate(2, 3)` with a 128-probe budget. Scores use the native answer. No typed response, rendering or tool execution was evaluated.

Three fresh runs completed the [pass 267 comparison](pass-267.md#event-replay). The other five observations came from [pass 265](passes-264-265.md#native-event-controls) and [pass 266](pass-266.md#same-control-different-wrong-answers). All eight process exits and saved answers were checked against the pinned executables. Each condition ran once, so there is no repeated latency estimate.

Hyp3rF0cu$ ranked the replay first. The proposed predictions overlapped because a different wrong answer can still be a false acceptance. The table therefore reports answer content and correctness separately. Neither lesson order qualified for selection.

## Pending trials

- The comparison of event-pool and request-pool readout stopped before the probe was built. No readout improvement was measured.
- The caller-assisted relay plan specified 1,024 hops, 3,073 teachings and transfer at hop 129. None of the four isolated or shared trials launched before the deadline. The [512-hop comparison](passes-264-265.md#depth-512-relay) remains the last completed test in this series.
