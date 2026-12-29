# Pass 251 · Can execution feedback improve the first choice?

December 29, 2026 · [Experiment log](../README.md) · [Pass 250 setup](pass-250.md#execution-controls)

On a development set of four Python skills, training with measured outcomes improved the brain’s first choice from **2/8 to 8/8**. The eight requests comprised four training phrasings and one paraphrase per skill. The brain still proposed a skill on **5/10 controls**. A caller prevented those proposals from reaching the execution tool.

## First choices

This fresh run used the development cases planned in pass 250. It reused the same four preloaded functions, candidate IDs, trial order and training dose across three separate processes. The driver tested every skill against every candidate. Four of the 16 training pairs passed and 12 failed. All four reference writes passed their checks. A denied write left the file unchanged.

Each process received six neutral presentations of every pair, then six more with the indicated feedback, for 192 presentations. The rotated condition assigned each outcome to the next candidate in a fixed cycle. All three processes completed 18 requests each. The table reports the same cases under each condition.

| Training feedback | Familiar wording correct | Paraphrases correct | Wrong first choices | Controls declined by brain |
|---|---:|---:|---:|---:|
| Neutral | 1/4 | 1/4 | 6 | 5/10 |
| Measured outcomes | 4/4 | 4/4 | 0 | 5/10 |
| Rotated outcomes | 0/4 | 0/4 | 8 | 5/10 |

Measured feedback repaired six choices and preserved both previously correct choices. No valid request went unanswered. All three conditions declined four withdrawn permissions and one unknown request. Each proposed a skill for four requests outside the authorized scope and one ambiguous request. The caller alone received the scope distinction. The four corresponding valid requests and scope controls looked identical to the brain.

## Execution audit

The brain ranked candidate IDs. The driver passed the first ID to autonomous integration to retrieve the stored function, checked eligibility and dispatched a file write for every valid request. No control triggered a write. The execution counts below require a successful original test and a separate behavioral check of the saved function.

| Training feedback | Verified executions | Wrong behavior | Timeout | Planned valid requests |
|---|---:|---:|---:|---:|
| Neutral | 1 | 6 | 1 | 8 |
| Measured outcomes | 7 | 0 | 1 | 8 |
| Rotated outcomes | 0 | 8 | 0 | 8 |

The initial behavioral test accepted two wrong selections under rotated feedback. Its inputs happened to give the same answers for oddness and negativity. A follow-up check used inputs that distinguish the predicates and caught both errors. The two timeouts remained unscored. The first verification attempt failed. A subsequent verifier completed against the saved records without repeating the training run.

## Event delivery

A separate development test varied how an event reached the brain after a status request. Both read-only APIs were tested with the event delivered to the request pool or to a separate pool. Each condition used a fresh brain per request, 48 training entries and direct integration. Seven cases ran in two teaching orders. The eight controls per condition covered an unknown event version, unrelated scope, crossed scope and a missing event.

The table gives counts **per revision**. The completed runs on `9617b702` and `d57d0580` used the same 84 development cases and produced identical counts.

| Input | Status hits | Controls declined | Request activation changed vs. no event |
|---|---:|---:|---:|
| No event | 0/6 | 8/8 | Baseline |
| Separate pool, ordinary observation | 0/6 | 8/8 | 0/14 |
| Separate pool, fabric observation | 0/6 | 8/8 | 0/14 |
| Request pool, ordinary observation | 0/6 | 8/8 | 12/14 |
| Request pool, fabric observation | 0/6 | 8/8 | 12/14 |
| Caller supplied the combined key | 6/6 | 8/8 | 14/14 |

For events delivered to the request pool, the two APIs produced identical snapshots of that pool just before readout in all 14 paired cases on each revision. Both changed activation relative to the no-event baseline in 12 cases. Neither changed any answer bytes. Only the caller-supplied combined key recovered the six valid answers.

### Historical retry

**December 29 update.** The initial build for [d57d0580](https://github.com/C4rr13rX/W1z4rDV1510n/commit/d57d0580c17e654f659979d4f8b7c08bbeb8dcc2) timed out after 80 seconds. None of its 84 planned requests ran in that attempt. A sequential retry built the probe successfully and finished all 84 requests with exit status zero. The retry reused the same training, direct integration route, 128-probe budget and development fixture as the main run. This repeats the same development cases across revisions. No held-out cases were scored.

SHA-256 prefixes for this comparison were `1b22f184e11ba882` for the probe source, `0dc6727268201051` for the fixture and `68279ebae4431121` for the historical executable.

## Relay timeouts

The [pass 250 routing comparison](pass-250.md#caller-assisted-relay) extended to 256 caller-directed transfers. The driver paired shared and isolated midpoint mappings in 14 processes, one per case and teaching order. Seven processes finished and seven reached the 40-second limit. The shared layout always ran first, leaving the isolated layout with whatever time remained. In the seven interrupted processes, five isolated runs emitted no steps and two stopped after 105 and 140 steps. Six interruptions occurred in reverse teaching order. All seven isolated outcomes remain blocked. The incomplete run establishes no accuracy or speed comparison at this depth. No new single-call reach test ran.

## Reproduction and scope

The feedback run used [revision 9617b702](https://github.com/C4rr13rX/W1z4rDV1510n/commit/9617b702cf99042fec5edcf069a074d63aa48423), a 128-probe budget and the same development fixture across conditions. SHA-256 prefixes were `146855c52bd3689a` for the library, `0edcb1f64a0d8ae5` for the feedback probe and `35ca2f2448b8f239` for the development fixture. The main event run and the relay attempt used the same revision and probe budget, with executable SHA-256 prefixes `2d886cab0467e6c6` and `fcca05e480c54a12` respectively. The version 2 research profile for Hyp3rF0cu$ prioritized the feedback comparison after the reference checks. No condition met the criteria for promotion.

The feedback comparison measures selection and retrieval from a fixed library. It provides no score for generating new code, native tool dispatch, typed or rendered chat, or held-out integration. The [earlier eight-skill study](README.md#2-can-execution-feedback-improve-skill-selection) used a different training schedule and case set.

## Pass 252 authority replay

**December 29 update.** The replay paired each of four authorized requests with its out-of-scope counterpart under each feedback condition. Within **12/12 pairs**, the saved request and context bytes were identical and the brain returned the same nonempty list of candidate IDs in the same order. Neutral training returned four candidates per request. Measured and rotated feedback each returned one, even when the choice was wrong.

The native input lacked the scope distinction. Only the caller could use it to prevent a write. The replay checked the original 54 development records from revision `9617b702` and reproduced the earlier scores. It added no training, inference calls or executions. The planned test of independently observed authority did not run.
