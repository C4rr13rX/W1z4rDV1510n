# Live research checkpoint

Automatically summarized from the latest recorded CR status. Taught recall and held-out transfer are separate measures. Results apply to the recorded test panel.

- Taught recall battery: 8/8, 32/32, 128/128, 512/512, 1024/1024, 2044/2048. Taught recall is not generalization.
- baseline (Wizard chat now)   taught 3/3  transfer 0/4  declined-unknown 2/2  wrong 0  silent 4  9944ms  loss 2.3277
- bottom-up (best + 1 step)    taught 3/3  transfer 0/4  declined-unknown 2/2  wrong 0  silent 4  15871ms  loss 2.9204
- top-down (goal state)        taught 0/3  transfer 0/4  declined-unknown 0/2  wrong 6  silent 3  83786ms  loss 12.2675
- hybrid, gate=typed_agree     taught 3/3  transfer 0/4  declined-unknown 1/2  wrong 1  silent 4  89839ms  loss 10.6506
- Measured verdict: reject.
- Held-out coding course: {'no_response': 10}
- English readiness, stage 0: 0/2
