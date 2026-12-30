# Pass 288 and pass 289 file controls · December 30, 2026

## Direct and autonomous integration

**Pass 288.** Direct integration returned the same 131-byte taught action and the same grounding report on all ten requests. **Every direct response was marked speculative**, including the exact recall. The reported integrated confidence was 1.0 throughout, while the strongest match had a Jaccard similarity of 0.0. Confidence alone did not distinguish correct recall from an invalid proposal.

| Request | Direct integration | Autonomous integration |
|---|---|---|
| Taught request | Reproduced the edit, speculative | Reproduced the edit, highly grounded |
| Unseen paraphrase | Repeated the taught edit | Silent |
| Unseen behavior change | Repeated the old behavior, incorrect | Silent |
| Seven invalid text controls | 7 false proposals | 7 rejections |

The paraphrase elicited a candidate that was identical to the response on every control. Neither route executed an unseen edit. The controls tested missing details, unknown, conflicting and denied requests, matched omissions and a wrong file. They supplied no live file evidence.

The autonomous route reported binding precision of 0.09 for the paraphrase and 0.10 for the behavior change, below the 0.70 threshold. The denied request also scored 0.09 at the displayed precision. A separate ten-call binding diagnostic found an exact binding only for the taught request. Those calls add no answer credit.

Each route started from a fresh copy of the same checkpoint and used 197 episodes from a [single-phrasing arm](pass-287.md#balanced-wording-comparison), pools 1 and 4, 64 probes and two threads. The taught request came first in each sequence. This ordering leaves open whether the first query influenced later responses. All three processes exited successfully. The executable SHA-256 prefix was `ed113cb6b12ea5ed`.

## File context retry

**Pass 288** scheduled 52 observations. The scratch probe failed to compile before inference, blocking every row. **Pass 289** completed all 52 on a new build, SHA-256 prefix `8aa6227ec5085577`. The failed attempt contributes no measured outcomes.

The retry used four training episodes, the same starting checkpoint across runs, two threads and 64 probes. The caller presented the request to pool 1. For the three matched routes the caller also supplied a directory observation to pool 2. Each route faced three valid requests and 13 controls under the [pass 286 file rule](pass-286.md#file-context-and-pool-placement).

| Readout | Taught request | Two unseen requests | Controls declined | False proposals |
|---|---|---|---:|---:|
| Autonomous integration | Recalled | Both silent | 10/13 | 3/13 |
| Scored decoder, pool 1 | Recalled | [One unverified, one wrong](pass-290.md#file-evidence) | 0/13 | 13/13 |
| Scored decoder, pools 1 and 2 | Silent | Both silent | 13/13 | 0/13 |

Joint scoring removed the three false proposals seen with autonomous integration, but it also lost the valid recall. The single-pool decoder returned the original edit on both unseen requests, including the one that required new behavior. No proposal was executed. A separate four-call baseline without directory evidence reproduced the taught edit, missed both unseen requests and declined the unknown request.

The task lessons linked pool 1 to pool 4. A separate calibration explicitly trained a joint association across pools 1, 2 and 4. It returned the taught output with matching context and stayed silent with mismatched or empty context. This checks the decoder on a different training setup. It does not establish file selection on the coding task.

## Interior omission

**Pass 288.** The [pass 287 relay](pass-287.md#restoring-the-final-transition) reached its taught endpoint. Removing only the three lessons for step 514 left 3,070 lessons. With the same starting cue and caller-supplied route, the first 513 outputs matched the baseline byte for byte. **The first silence occurred at step 514**, exactly at the omitted link. The process ended there after 514 of 1,024 scheduled calls. This was one successful negative control.

The runner used 4,125 allocated pools, two threads, 128 probes and a 210-second deadline. It exited successfully after 147.51 seconds. The runner SHA-256 prefix was `fcca05e480c54a12`. The run did not test a second route or autonomous routing. The different numbers of completed calls preclude a speed comparison.

These development studies used [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423). Hyp3rF0cu$ prioritized the comparisons. No typed or rendered replay, tool execution or held-out cross-domain result contributed to the counts.
