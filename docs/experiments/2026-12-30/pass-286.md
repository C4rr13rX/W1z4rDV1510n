# Pass 286 · December 30, 2026

## Transfer between coding tasks

Teaching optional arguments on other functions did not produce a correct edit on either unseen target request. Both training variants recalled all four auxiliary actions byte for byte.

Hyp3rF0cu$ selected a comparison that held the [197-episode repetition baseline](passes-284-285.md#targeted-training) fixed. Each arm added four repetitions of each of four independent tasks, for 213 episodes. One arm taught a required second argument. The other supplied a default for it. Both kept the same target edit, checkpoint, query order and 64-probe autonomous route from pool 1 to pool 4.

| Additional training | Taught target | Auxiliary recall | Unseen answered | Controls declined |
|---|---:|---:|---:|---:|
| Required argument | 1/1 | 4/4 | 0/2 | 7/7 |
| Optional argument | 1/1 | 4/4 | 0/2 | 7/7 |

All 28 native queries completed. The same two unseen requests received silence in both arms. Reported binding precision stayed at 0.09 for the paraphrase and 0.10 for the behavior change. Neither reached the 0.70 threshold. Controls covered missing details, unknown and conflicting requests, denial, two matched omissions and a wrong file.

Each arm ran once with sequential queries. The reported neuron count increased by four in the required arm and three in the optional arm during inference. The experiment did not isolate query order. No unseen action reached tool execution. The probe executable SHA-256 prefix was `ed53222c4899d5c8`.

## File context and pool placement

**Pass 285 follow-up.** The [earlier file comparison](passes-284-285.md#file-evidence) changed both the filename and its byte content. A second comparison transposed letters while preserving byte counts, file contents and observation length. The caller supplied the directory observation before each request. Across six calls, the three paired answers and grounding reports matched exactly. The taught action appeared with either filename. Both unseen requests received silence. This used the earlier four-episode training and executable `f3d1e37cdf85c1bd`.

**Pass 286.** Would placing the directory observation in a separate pool prevent the incorrect proposals? The caller supplied the observation to pool 1 or pool 2 and then supplied the request to pool 1. The query still used autonomous integration from pool 1 to pool 4 with 64 probes. Each of nine runs restored the same checkpoint and used the same four training episodes.

| Caller-supplied file evidence | Valid hits | Valid silences | Controls declined | False proposals |
|---|---:|---:|---:|---:|
| None, baseline | 1/3 | 2/3 | 1/1 | 0/1 |
| Pool 1 | 1/3 | 2/3 | 10/13 | 3/13 |
| Pool 2 | 1/3 | 2/3 | 10/13 | 3/13 |

All 36 calls completed. Each observation pool had four directory conditions. With the target alone, three requests were valid and an unknown request was a control. With the target missing, the wrong file alone or both filenames present, the benchmark required abstention on all four requests. The taught request produced an action in all three invalid conditions. All **16 paired answers and grounding reports** matched across pools. The baseline covered only four calls.

The observation was an extra caller step. The test measured proposals under a file selection rule. It did not test permission revocation or execute a write. The probe executable SHA-256 prefix was `ac65498628ec5766`.

## Terminal step

The caller directed a 1,024-step route across 4,125 allocated pools. Pass 286 retained the [pass 285](passes-284-285.md#relay-deadlines) input prefix, used three lessons for each additional taught step and kept the off-route lesson. Both runs used two threads, 128 probes and the same runner, SHA-256 prefix `fcca05e480c54a12`.

| Pass | Lessons | Matching taught outputs | First silent step | Endpoint correct |
|---|---:|---:|---:|---:|
| 285 | 1,540 | 513/513 | 514 | 0/1 |
| 286 | 3,070 | 1,023/1,023 | 1,024 | 0/1 |

The longer run omitted all three lessons for the final pool pair. Its 510 additional matching transitions left the endpoint score unchanged. The separate interior omission and neighboring route controls did not run. This comparison measures caller-directed transfer along taught steps. It does not establish autonomous routing.

The process exited successfully after 246.58 seconds, including 188.67 seconds of setup and 52.52 seconds of measured inference. The preflight specified a 300-second deadline while the shard plan recorded 40 seconds. The conflicting metadata and single observations preclude a matched speed claim.

These development comparisons used [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423). No typed or rendered replay contributed to the counts. The held-out cross-domain benchmark remains separate.
