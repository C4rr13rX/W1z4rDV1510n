# Integration, training and correction · December 28–29, 2026

[Experiment log](../README.md) · [Tested revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/tree/9617b702cf99042fec5edcf069a074d63aa48423)

The strongest native result was **216 correct answers to 216 held-out room questions**. The strongest effect of training feedback was an increase from 116 to 320 successful selections in 320 Python skill trials. That second test supplied the functions and a caller to execute them.

These are development experiments on disposable brains. Held-out questions were absent from training, but the team used the fixture to compare settings. The larger cross-domain evaluation, including the Senior Software Engineer strand, remains open. No result here measures end-to-end Wizard Chat fluency or unrestricted code synthesis.

## 1. What did relation transfer contribute?

The brain learned 744 question–answer pairs in one pass. Each **room** is a text ID from `r000` through `r031`. It identifies which bed, chair, mirror, desk, lamp, door, window and paper the question refers to. The input contains no images, coordinates or floor plan.

| Example from the run | Answer | What it measures |
|---|---|---|
| `r000 lamp on?` | `desk` | A fact supplied in training |
| `r000 desk material?` | `glass` | A second training fact |
| `r000 lamp on material?` | `glass` | Combine the two facts to identify the material of the supporting object. The lamp itself is steel. |
| `r017 next?` | `r018` | A trained link to the next ID in a circular sequence |
| `r017 beside?` | `r018` | Apply a second wording learned in other rooms to this link |
| `r017 wall weight?` | No answer | Recognize missing information. The room exists, but no training pair describes a wall or its weight. |

Every room has a `next?` link, including `r031` back to `r000`. In eight rooms, starting at `r000` and then every fourth room, training also supplied `beside?` with the same answer. The other 24 rooms tested whether the brain could transfer that wording. Here “beside” means the single next ID in the sequence.

The 216 held-out questions comprised 96 about the material of a supporting object, 64 about color in the next room, 32 combining both relations and 24 using `beside?`. None matched a training query. Four separately scored controls asked about three missing details in known rooms and one unknown room (`r999`). This fixture had no conflicting teachings.

| Derivation probes | Relation transfer | Correct | Wrong | Silent | Unknowns declined |
|---:|---|---:|---:|---:|---:|
| 64 | On | 215 | 0 | 1 | 4/4 |
| 96 | On | 215 | 0 | 1 | 4/4 |
| 128 | On | 216 | 0 | 0 | 4/4 |
| 128 | Off during inference | 192 | 0 | 24 | 4/4 |

At 64 and 96 probes the single omission was `r031 beside?`. At 128 the answer was `r000`. Turning off relation transfer removed all 24 adjacency answers and left the other 192 unchanged. The independent second machine reproduced the 64- and 128-probe output files byte for byte. The two machines ran separate tests.

**Check the results.** [Training facts in presentation order](facts.tsv) and [each question, expected answer and four observed outputs](rooms.tsv) are tab-separated. Compare each output column with `expected`, keeping the four `control` rows separate. The marker `silent` means the call returned no answer. Known-fact recall was 744/744 on every arm and is excluded from the integration total.

<details>
<summary>Native run settings and sequence</summary>

1. Start with a fresh brain. Set binding emergence to 3 and moment history to 256. Use byte passthrough pools 1 and 2 with prefixes `q` and `a`. Set recent atoms to 2048, concept emergence to 2, maximum concept members to 64, decay to 0.0001 and prune floor to 0.005.
2. With the initial derivation budget at 64, call `pretrain_binding_episode` on each query and answer pair and `eem_mut().induce_from_episode` on its bytes. Check recall in the original fixture order, using `decode_best_trained_binding` with `integrate` as fallback. For each room in numerical order, check color then material for bed, chair, mirror, desk, lamp, door, window and paper. Then check on and near for lamp, paper and mirror, followed by next and, every fourth room starting at zero, beside.
3. Set the test budget. Change the transfer switch only for the disabled comparison. Follow the published question order because earlier calls can warm caches. Use `observe_read_only`, `integrate_autonomous` and `finish_read_only_inference`. Use the build defaults for threshold (100), depth (3) and visits (200). Score the returned answer bytes directly.
4. The 128-probe run took 44.21 seconds from start to finish, including setup. This elapsed duration is also called wall-clock time. Timed inference calls including controls totaled 30.98 seconds. Host load and cache state affect timing.

</details>

## 2. Can execution feedback improve skill selection?

The caller supplied input type and permission context. The brain ranked destination IDs and returned the selected function through `integrate_autonomous`. The caller checked the returned bytes against an allowlist and ran eligible functions on two evaluation inputs. Each of ten assignments of destination IDs and training order reused the same 32 valid requests and 32 controls.

| Training | Valid executions | Controls declined | False proposals | Median valid inference |
|---|---:|---:|---:|---:|
| Joint binding with neutral outcomes | 116/320 | 280/320 | 40 | 0.82 ms |
| Joint binding with execution feedback | 320/320 | 280/320 | 40 | 0.84 ms |

[Per-seed counts](skills.tsv) show the matched comparison. Timing covers feature selection and integration only. It excludes execution, training, process communication and setup.

The driver loaded eight existing Python functions, grouped compatible candidates by input type and presented each compatible pairing six times. Each of eight rounds tested the first choice on two training inputs. It applied the outcome for the chosen ID after all eight choices, without supplying the correct ID on a failure. Neutral training used the same schedule without success or failure evidence. Evaluation used different inputs and returned no feedback.

Every ambiguous control received a proposal. None of the controls executed. A separate wording challenge with feedback reached **14/32** correct and **18/32** silent. New wording and ambiguity handling are the main gaps in this test.

## 3. Can longer paths and sparse feedback help?

**Distinct pools.** The driver supplied the ordered pool IDs and passed the returned bytes unchanged to the next call at a budget of 128. Training covered individual edges only. Before training, the driver moved contradictory outputs for a single source pool, input and destination into off-route pools. This preprocessing gave the active route a way to abstain.

| Path | Valid paths | Controls declined | Median positive inference |
|---|---:|---:|---:|
| 32 transfers, ordinary bindings | 140/140 | 56/112 | 12.53 ms |
| 32 transfers, conflicting bindings isolated | 140/140 | 112/112 | 15.75 ms |
| 256 transfers, conflicting bindings isolated | 10/10 | 8/8 | 235.30 ms |

The two 32-step rows use the same 14 seeds. The 256-step run used seed 1997 and 257 active pools. Its eight controls comprised two missing links, two unknown inputs and four conflicts. Path lengths count caller-scheduled transfers. On a separate 128-step fixture, a single endpoint call stayed silent on all eight valid trials.

**Sparse correction.** A primary group of 128 eight-step routes and a smaller group of 16 checking chains communicated over one alert and one reply link. The caller checked grounding and exact trained bindings, sent a native feedback signal on failure, decoded the returned route and retried once. Both groups used the same training-derived membership information. No target endpoint was sent with the alert.

The driver shifted every sixteenth available route proposal by one position, using the frozen row index starting at zero. The first pass had 120 correct answers, six wrong answers and three omissions. The checker repaired **9/9** injected faults. The 120 healthy paths required no cross-group messages. Both unknowns were rejected. Eleven alerts and nine replies activated six checking chains. The clean flat index already reached 129/129 and both rejections, so the test establishes recovery from staged damage. It leaves the value of a second group with an incorrect underlying index unresolved.

On the smaller 16-by-2 setup, checker depths of 8, 16, 32 and 64 each yielded 17/17 correct with two rejections and 16 repairs. Equal-scale groups and eight channel pairs tied the single-pair score at depth eight. These comparisons establish no preferred size ratio or link density.

## 4. What changes when later steps add evidence?

A four-pool loop learned signed state transitions bounded at ±31. The caller appended the next binary observation and advanced the pool ID. A fifth pool read the decision. The observations were independent with the stated probability of being right, or repeated in blocks of eight. These steps revisit pools. They do not represent unique physical pools.

| Stream | 1 step | 127 steps | 255 steps | 511 steps | 1,023 steps |
|---|---:|---:|---:|---:|---:|
| 60% reliable, fresh observations | 45/64 | 63/64 | 64/64 | — | — |
| Same sample, repeated blocks | 45/64 | 53/64 | 49/64 | — | — |
| Independent 60% sample, fresh | 22/32 | 32/32 | 32/32 | — | — |
| Independent sample, repeated blocks | 22/32 | 22/32 | 24/32 | — | — |
| 55% reliable, fresh observations | 14/32 | 26/32 | 31/32 | 31/32 | 32/32 |

[All checkpoints and paired changes](depth.tsv) use seeds 296512 (development), 885723 (independent check) and 721102 (harder sample). Dashes mark untested depths. At 511 steps the harder sample gained one correct answer and lost another. The next checkpoint recovered the remaining error. A simple majority of the same fresh observations matched every measured decision. The 1,088 fresh checkpoints share 128 streams.

A replay with two grounded routes used the one-step decision as the first proposal. The caller triggered feedback when the recorded later decision disagreed. At 255, 511 and 1,023 steps respectively, the replay repaired 17, 18 and 18 of the initial 18 errors while spoiling zero, one and zero correct decisions. The caller had access to the later decision. This replay adds no independent trials.

## 5. Which checks failed in the application tests?

| Experiment | Observation | Boundary |
|---|---|---|
| Formatter routing, pass 245 | In each of two wording splits, separate reads plus caller agreement preserved 10/10 positives and declined 16/16 negatives. Merging the cues produced eight false proposals per split. | The caller compared the decisions. |
| Nested corrections, pass 245 | Development tied at 8/12. On confirmation, flat voting got 8/12 and nested voting got 6/12 with two silent cases. | Both methods overwrote correct leaf signals under correlated errors. |
| Source identity, pass 246 | Deduplicating a shared source suppressed four useful repairs and four damaging changes. Correct endpoints stayed at 8/16. | A corrected replay assigned source identities by position or shared origin. The earlier label-dependent replay was excluded. |
| Grant withdrawal, pass 245 | Attaching negative status to the affected grant let the caller veto 4/4 stale proposals and preserve 8/8 eligible guarded executions. An unrelated attachment vetoed none. | The caller enforced the veto in a scratch C0d3rV2 test. The original recalled proposal persisted. |
| Width 256, pass 245 | Training timed out before inference. All 259 planned rows were unscored. | Width measures parallel alternatives. The successful 256-step chain measured depth. |

## Provenance and next test

The experiments used the existing brain library on three Windows hosts in separate runs. Hyp3rF0cu$ ranked measured candidates for further testing, including the sparse configuration used at width 128. The harder evidence extension was chosen from the first 23 completed development pairs. The independent stream sample was excluded from selection. Timing comparisons are descriptive because concurrent load varied.

| Artifact | SHA-256 |
|---|---|
| Pinned brain library | `146855c52bd3689a162b225bcf3469552f06f8d3658f2601c50e1be4afa3d1fa` |
| Room probe executable | `417d45d15b5e3c33fb63073fdec516c5ab55ca6325ef32c07a70b05e88d6910c` |
| Python skill routing probe | `0edcb1f64a0d8ae5e3b8fcefc20916facef5589f7795a76fcb9ff7d2fa4f6a88` |
| 256-step pool probe | `fcca05e480c54a12bd598252c25fef07e2bfede84bb6201c653ff97d22736e97` |
| Sparse feedback and recurrent probe | `4d9cc82daa65777d14e7599546b881ce87889ae9223eb8611264758945166cc2` |

The next test should give the checking group independently observed evidence when two grounded routes are both valid. Compare fresh observations with stale repeats and an equal-information flat control. Track damaged answers as well as repairs on the same requests.
