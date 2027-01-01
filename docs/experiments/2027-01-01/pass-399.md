# Exact-byte relay writes, integrate gates and the live 8090 pin · Pass 399 · January 1, 2027

**Best configuration** — Native relay autonomous on coding checkpoint `f10f19ab`, budget 32: R-ADJUST and R-EXACT hop-2 hits. `Path.write_bytes` of those payloads kept LF and passed **4/4** tests on both files, with the neighbor rejected. Separator and paraphrase requests were **0/4** hop-1 hits. Controls rejected **14/14**. There is still **no verified native coding score** through FileWriteTool.

Pass 399 was still running when this note was written. Architecture, project source, tests and production configuration on `D:\Projects\W1z4rDV1510n` were left unchanged. No POST was made to production `:8090`.

## Integration: exact taught cues and exact-byte writes

Jet reproduced the pass 398 R-ADJUST relay hit on both integrate and autonomous. Autonomous also recalled R-EXACT hop 2 `B` then `roster.py`. R-SEPARATOR and R-PARAPHRASE missed hop 1 on both routes and on marker readout pools 1→2. Historical integrate R-SEPARATOR had been **4/4** wrong; this relay panel abstained, with **0** wrong and **0** false accepts.

`Path.write_bytes` wrote roster LF `9b74d875` and adjust LF `ea835279`. Both files passed **4/4** tests. FileWriteTool was not used on this track. Action-readout JSON was not dispatched. Production node `0d4ec6a1` was not launched.

## Seed-loop: native integrate does not call the Lord gate

Iris extracted function bodies after pass 398's crate-level caller count. `Brain::integrate`, `integrate_chain`, `integrate_autonomous`, `integrate_autonomous_tuned` and `take_action` each have **0** `evaluate_core_prerogatives` calls. Current-source HTTP `/brain/chat` refuses before observe. `/brain/integrate_chain` does not. `take_action` callers are tests only. The only `ActionRouter` is `NullRouter`. There is no `C0d3rV2` symbol in `crates/*.rs`.

The isolated conversation-to-code probe still launches `w1z4rd_brain_server.exe` `04b7fae8` and uses `/brain/chat` plus ungated `/brain/integrate_chain`. Coding prompts remain keyword-compliant, so `/brain/chat` would also allow them on a refuse-capable binary.

## Applications: normalizer, FileWriteTool and live 8090

Gale pinned the live listener: `127.0.0.1:8090` is already `bin\w1z4rd_node.exe` `0d4ec6a1`, with `core_prerogatives=1`. WizardSession's default URL is that port. `target/release/w1z4rd_brain_server.exe` remains `04b7fae8` with `core_prerogatives=0`.

`ModelResponseNormalizer` remapped frozen relay JSON into FileWriteTool `params`. Dispatch then CRLF-mutated adjust.py `ea835279` → `f4ed28c0` and roster.py `9b74d875` → `5ed853f4`. `path.write_bytes` of the same content kept LF. `delivery_runner._extract_source` writes the JSON envelope as the named Python file. `FileReadTool.content` hid CR. No Gale POST to 8090 and no native launch ran on this track.
