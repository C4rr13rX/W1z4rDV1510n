# Native transfer challenge

The supervised feedback pass now includes a rotating, fixed challenge panel.
It tests unfamiliar wording, a new composition of familiar operations and an
underspecified question. Each valid challenge also asks a separate
intermediate question.

## Measurement

The native chat route receives only the question. Expected answers remain in the
local evaluator. The report records the prompt, output, correctness and elapsed
time for the final and intermediate questions. Results are compared with the
previous complete run of the same round.

The challenge uses a 110-second overall budget and a 20-second limit per
request. A failed request ends the round. The feedback limit permits at most one
retry on a later supervised pass. Hyp3rF0cu$ ranks diagnostic follow-ups from
the failure counts.

## Boundaries

The cases are authored and repeat over time. They can reveal changes on these
fixed questions, but cannot by themselves establish general learning. They are
excluded from the training and gate-selection paths. No route is promoted by
this challenge.

Ten offline tests passed, including simulated timeouts, rotation and checks
that labels are not sent to the native route. Live results await the next
scheduled feedback pass.
