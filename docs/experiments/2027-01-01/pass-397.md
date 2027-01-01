# Ordered marker cues, conversation-to-code silence and caller grading · Pass 397 · January 1, 2027

**Best configuration** — Native `integrate_autonomous` on main `9617b702`, marker readout pools 1→2, budget 32, replay-only WAL `c499bfce`: **2/2** taught ordered markers, **0/2** byte-reversed cues, **3/3** controls rejected. Direct `integrate()` conversation stayed **0/2** on the taught cues. Conversation-to-code still has **no verified native coding score**.

Pass 397 was still running when this note was written. The three Grok research roles had already written reports. Architecture, project source, tests and production configuration on `D:\Projects\W1z4rDV1510n` were left unchanged. The local D: checkout remains at `9617b702`; GitHub `main` documentation is newer and was updated separately.

## Seed-loop: ordered versus reversed cues

Iris rebuilt the probe after a slice fix and ran all 14 isolated queries. Autonomous conversation recalled both taught ordered markers (`A=65`, `B=66`) and abstained on both reversed cues. Direct `integrate()` conversation missed both taught cues even when exact native postings were present. Reversed cues and the missing, conflict and unknown controls were rejected on both conversation routes. False accepts on the conversation surfaces were **0**.

| Case | integrate conversation | autonomous conversation | exact posting | public decoder |
|---|---|---|---|---|
| R-ADJUST | miss, Ungrounded | hit Some([65]) HighlyGrounded | true Some([65]) | Some([65]) |
| R-EXACT | miss, Ungrounded | hit Some([66]) HighlyGrounded | true Some([66]) | Some([66]) |
| R-ADJUST-REVERSED | reject | reject, atom precision 0.12 < 0.70 | false | Some([65]) |
| R-EXACT-REVERSED | reject | reject, atom precision 0.10 < 0.70 | false | Some([66]) |
| missing / conflict / unknown | reject | reject | false | diagnostic only |

`decode_best_trained_binding` still emitted the taught marker from reversed bytes, so that decoder is not a safe dispatch source. WAL bytes were unchanged after every query. This is native marker evidence, not a C0d3rV2 coding score.

## Integration: conversation-to-code

Jet replayed the frozen pass-127 development fixture. Ten WizardSession `/brain/chat` turns returned empty answers with `char_chain` outside-grounding. Five `/brain/integrate_chain` answers were null. The independent C0d3rV2 reference passed **2/2** tests on a caller-supplied patch and rejected the wrong skip-blanks neighbor. Taught-marker control remained **8/8** HighlyGrounded on main `9617b702` at 64/128 direct and autonomous. Those marker hits are recall, not unseen dialogue composition.

The first-four historical diagnostics verified, then a fresh launch stopped on the resource threshold before any probe. Pass 396 Jet receipts were missing.

## Applications: caller grading and the C0d3rV2 body

Gale independently regraded native controls without opening the Jet scratch folder. Autonomous 64: **2/4** hit, **0** wrong, **7/7** reject. Integrate 64: **2/4** hit, **2** wrong, **7/7** false accept. Isolated C0d3rV2 body checks passed **2/2**.

Path-bound syntax checking of `roster.cjs` plus a behavior-exit oracle retained **1/1** valid current roster and rejected the same-bytes-other-file and missing-target controls. Latest-exit syntax alone false-accepted both controls. Behavior-exit still accepted same-bytes because the requested file was correct. Stock `run_delivery_turn_detailed` projected identical output for the requested-path check and the equal-byte neighbor check.

No native brain launch and no Wizard training ran on the applications track this pass.

## Configurations tried

The research loop configs are copied beside this report:

- [Grok research loop](configs/config.w1z4rd-architecture-research.grok.json) — current three-role Grok run: integration, seed-loop, applications
- [Codex research loop](configs/config.w1z4rd-architecture-research.codex.json) — previous Codex configuration for the same read-only research workspace

Both configs keep the D: project read-only and write only in the research workspace.
