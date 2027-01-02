# Live research checkpoint

Automatically summarized from the latest recorded CR status. Taught recall and held-out transfer are separate measures. Results apply to the recorded test panel.

- Taught recall battery: 8/8, 32/32, 128/128, 512/512, 1024/1024, 2044/2048. Taught recall is not generalization.
- baseline (Wizard chat now)   taught 3/3  transfer 0/4  declined-unknown 2/2  wrong 0  silent 4  16418ms  loss 2.9751
- bottom-up (best + 1 step)    taught 3/3  transfer 0/4  declined-unknown 2/2  wrong 0  silent 4  22304ms  loss 3.5638
- top-down (goal state)        taught 0/3  transfer 0/4  declined-unknown 0/2  wrong 9  silent 0  60591ms  loss 10.6147
- hybrid, gate=typed           taught 3/3  transfer 0/4  declined-unknown 0/2  wrong 2  silent 4  67881ms  loss 8.7881
- Measured verdict: reject.
- Held-out coding course: {'no_response': 10}
- English readiness, stage 0: 0/2
