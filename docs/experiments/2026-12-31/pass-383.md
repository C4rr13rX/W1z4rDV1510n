# What the relay recalled · Passes 356–383 · December 31, 2026

**Best configuration** · [Assisted autonomous relay](#exact-lookup), 32 probes per step. **656/656** valid presentations with an exact trained path, **0/408** without one. These totals pool five development studies.

## Exact lookup

Could a two-step table explain the results? The lead audit used only the training pairs for each restore. It looked up the request bytes to obtain an intermediate message, then looked up that message to obtain an edit. A missing entry meant silence. This simple rule reproduced both outputs, including silence, on **1,708/1,708** autonomous relay presentations.

| Training path | Paired presentations | Autonomous correct | Direct correct |
|---|---:|---:|---:|
| Valid request with both links | 656 | 656 | 92 |
| Valid request without an exact path | 408 | 0 | 0 |
| Negative control | 644 | 644 rejected | 644 rejected |

There were only 20 distinct valid request strings. Eight appeared both with and without a complete path in different restores. The match establishes what a lookup table could reproduce. It does not identify the brain's internal algorithm.

The caller selected pools 1 → 2 → 4 and forwarded the first reply unchanged. Both methods used 32 probes per step. The 1,064 valid pairs break down as follows.

| Outcome | Pairs |
|---|---:|
| Both methods proposed the correct edit | 92 |
| Only autonomous succeeded, direct was silent at the first step | 488 |
| Only autonomous succeeded despite identical correct first replies | 76 |
| Both were silent at the first step | 354 |
| Direct returned another subject's message and no final edit, autonomous stayed silent | 54 |

Changing only the second call could address the 76 matched first replies. It could not recover the 488 missing first replies. A further comparison changed one of six training slots in 24 schedule pairs. All 16 autonomous repairs involved wording newly added to training. Keeping the set of taught requests fixed produced no autonomous repairs.

In a separate [shared-label replay](pass-338.md#shared-operation-labels), exchanging the two intermediate labels changed the first reply while preserving the correct edit in 18/18 autonomous pairs and 9/18 direct pairs. Direct remained silent on the other nine. Supplying the opposite label separately produced the other taught edit in 54/54 active presentations. This checks the learned mapping between two known edits.

### Reproduction

The five archives varied training diversity, repetition, order and neighboring subjects. They contain 3,416 restores and 4,294 calls. The comparison matched training, subject, context and budget within each pair and excluded 408 reused records. See [training variety](pass-341.md), [ordering](pass-343.md), [repetition](pass-348.md) and [five exposures](pass-352.md). The main revision was `9617b702cf99`, library `146855c52bd3`, runner `fce834dd2534`, checkpoint `f10f19ab181b`, schedule `f3ee660024de`, two threads. SHA-256 prefixes for the paired records, lookup check, single-slot comparison and label swap are `e31ab8714c9a`, `5a2de127f3fa`, `8fb0f3bbe2b8` and `805e9b25d6a3`. No new inference or execution credit comes from replay.

## Conflicting routes

Passes 367 and 370 rechecked overlapping archived pool trials. At both 32 and 128 hops the caller-directed relay answered 10/10 valid paths but rejected only 4/8 controls on the ambiguity panel. Moving disputed lessons off the active route retained 10/10 and raised rejections to 8/8. The isolated 256-hop stress trial also scored 10/10 and 8/8, with no unisolated arm at that depth. A different endpoint panel at 32 and 128 hops had 0/8 valid answers per depth on one native call, versus 8/8 by explicit relay.

**Pass 373** tested whether a source marker attached during training could resolve a dispute that remained reachable. Two branches converged. One training arm balanced the markers within each terminal lesson, the other associated each lesson with one marker. Both used four exposures per terminal lesson. The final cue stayed fixed and the caller supplied no source marker at readout.

| Route | Valid hits per arm | Controls rejected per arm |
|---|---:|---:|
| Single native endpoint | 0/10 | 6/6 |
| Caller-directed 128-hop relay | 10/10 | 4/6 |
| Caller supplied the final link's input | 8/8 | 2/4 |

Each row combines two lesson orders on one synthetic fixture. Reversing lesson order changed the disputed answer in both training arms. Both accepted the dispute twice. Overall marker frequencies also differed between arms, so this does not isolate marker association alone. The terminal-only test had a smaller case set.

Each presentation started with a fresh brain, two requested threads and 128 probes per call. The runner was `fcca05e480c5` on the same library. Archive audit `74f7d41ff2d9` covered 154 presentations. The two fresh order records are `4b40d790aaf5` and `3786c4e594f2`, with terminal-only records `3e04744c881a` and `bec449beb4b0`.

## Where coding evidence was lost

- **Passes 368–370 and 376.** A caller-supplied reference passed both behavior suites. Each suite alone missed one of five deliberately faulty variants, and the two missed different faults. The combined checks rejected all five. Pass 376 separately verified that the taught implementation passed the old contract and failed the changed contract. The reference passed the changed contract. These are test-harness controls.
- **Passes 369, 373 and 375.** Four fresh checks at 64 probes in pass 373 reproduced the [wrong-file result](pass-341.md#pass-341-correction). Direct was silent twice and autonomous proposed two unrelated edits. In a separate audit of 180 earlier calls, 31 changed presentations and 31 missing-file controls produced the same direct answer and grounding bytes as their matched taught request. A matching confidence report could not establish that the proposed file was correct.
- **Passes 374–381.** Offline client tests found that nonempty text could hide speculation or outside-grounding flags. An empty indexed success lost a grounded preview that chat and fallback after an indexed error preserved. On synthetic post-tool replies, chat and indexed-first each retained the valid example. Indexed-first also reported completion on both unsupported controls, versus neither for chat. These were intercepted responses.
- **Passes 382–383.** On eight synthetic histories the installed completion branch retained 1/1 valid and rejected 4/7 controls. Checking the final target, behavior and validation order retained 1/1 and rejected 7/7. In a separate four-history replay, using the latest validator result retained 2/2 valid and rejected 2/2 controls. The installed branch rejected 1/2. An earlier passing receipt could survive a later failure.
- **Conversation transport.** Passes 382–383 intercepted 40 requests from 20 two-turn conversations. For each route, only two of five paired presentations kept different earlier requirements distinguishable in the final frame. A 360-character envelope worked in this fixture. One extra padding character erased the distinction. This measures caller transport. [Pass 385](pass-385.md#activation-and-dialogue) checks native responses separately.

The reference suite, direct-reply audit, completion replay and transport records are `6ae825db385a`, `343d6f0aa1d7`, `51d52e064b5c` and `6bbf615d4ac5`. The session source fingerprint was `9b9f100569c3` in the flag tests. Caller, rendered and execution outcomes are separate from native scores.

## Checkpoint and coverage limits

Passes 376 and 378–383 checked the starting checkpoint, encoding map, metadata and write-ahead logs. The full layout decoded 15/15 metadata payloads across three revision descriptions. Removing the fanout layout or truncating a byte failed all 15 checks per condition. This was offline parsing. Across 360 archived readouts, 60 showed a neuron-count change. The number of distinct input bytes absent from the query pool predicted the change in all 360. An exact stored pair matched 151 emitted answers, while 19 differed and 70 stayed silent. Another 120 stayed silent with no exact pair. A stored pair alone did not guarantee recall.

The early pass range has gaps in completed reports. The 64-hop archive inspected in pass 362 timed out. Pass 368 stopped after two of 44 planned native rows when memory headroom fell below the launch minimum. Passes 370 and 374 recorded blocked native panels. Pass 384 was interrupted. None of those incomplete panels receives a score here. Repeated historical screening, rankings and failed launches add no independent trials. These studies provide no typed, distributed or held-out all-domain result.
