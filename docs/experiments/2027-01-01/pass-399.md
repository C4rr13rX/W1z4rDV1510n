# Exact-byte relay writes, integrate gates and the live 8090 pin · Pass 399 · January 1, 2027

**Best configuration** — Native relay `READOUT=relay` autonomous on coding checkpoint `f10f19ab`, budget 32: R-ADJUST and R-EXACT hop-2 hits. `Path.write_bytes` of those payloads kept LF and passed **4/4** tests on both files, with the neighbor rejected. Separator, paraphrase and role-order requests were **0/4** hop-1 hits. Forced-B caller supply false-accepted **5/5** controls. There is still **no verified native coding score** through FileWriteTool.

Pass 399 finished at 09:54 after 39.3 minutes. Architecture, project source, tests and production configuration on `D:\Projects\W1z4rDV1510n` were left unchanged. No POST was made to production `:8090`. Item `e9e4d8d4` stays in progress.

## Integration: exact taught cues and exact-byte writes

Jet reproduced the pass 398 R-ADJUST relay hit on both integrate and autonomous. Autonomous also recalled R-EXACT hop 2 `B` then `roster.py`. Relay integrate R-EXACT missed at hop 1; that miss is the typed compose of the marker hop. Marker readout pools 1→2 split the same way: autonomous R-EXACT hit `B`, integrate R-EXACT missed, and both routes hit R-ADJUST `A`. Reverse lesson layout did not create B-on-integrate. R-SEPARATOR, R-PARAPHRASE, R-ROLE-FIRST and R-ROLE-LAST missed hop 1. Frozen-panel controls rejected **14/14**.

`Path.write_bytes` wrote roster LF `9b74d875` and adjust LF `ea835279`. Both files passed **4/4** tests. FileWriteTool was not used on this track. Production node `0d4ec6a1` was not launched.

An extra `glue.py` lesson never bound R-SEPARATOR hop 1. Sharing label B with a glue majority made hop 2 emit `glue.py`; equal 2-2, 1-3 and glue-on-C kept `roster.py`. `READOUT=supplied` missed R-EXACT because pool 2 binds the B marker, not the request. `READOUT=action` autonomous emitted background collisions (`scale.py`, `round.py`); action integrate abstained. Caller-forced B wrote the taught one-arg roster file on missing, unknown, denied, conflict and wrong-file controls (**5/5** false accepts). Those forced writes were not dispatched.

## Seed-loop: native integrate does not call the Lord gate

Iris extracted function bodies after pass 398's crate-level caller count. `Brain::integrate`, `integrate_chain`, `integrate_autonomous`, `integrate_autonomous_tuned` and `take_action` each have **0** `evaluate_core_prerogatives` calls. Current-source HTTP `/brain/chat` refuses before observe. `/brain/integrate_chain` does not. `take_action` callers are tests only. The only `ActionRouter` is `NullRouter`. There is no `C0d3rV2` symbol in `crates/*.rs`. `Brain.core_prerogative_frame` is test-only.

The isolated conversation-to-code probe still launches `w1z4rd_brain_server.exe` `04b7fae8` and uses `/brain/chat` plus ungated `/brain/integrate_chain`. Coding prompts remain keyword-compliant, so `/brain/chat` would also allow them on a refuse-capable binary. Sleep-dream keyword misses still set `prerogative_upheld=true` on both branches. Independent pathlib confirmed `write_bytes` LF `ea835279` versus `write_text` CRLF `f4ed28c0`, and FileReadTool hid CR. Delivery `_extract_source.strip()` is a second digest, `9f913c33`.

## Applications: normalizer, FileWriteTool and live 8090

Gale pinned the live listener: `127.0.0.1:8090` is still pid 14416 `bin\w1z4rd_node.exe` `0d4ec6a1`, with `core_prerogatives=1`. WizardSession's default URL is that port. `target/release/w1z4rd_brain_server.exe` remains `04b7fae8` with `core_prerogatives=0`. `127.0.0.1:8765` is CodexAntigravityBridge, not a native OS tool.

`ModelResponseNormalizer` remapped frozen relay JSON into FileWriteTool `params`. Dispatch then CRLF-mutated adjust.py `ea835279` → `f4ed28c0` and roster.py `9b74d875` → `5ed853f4`. Empty and no-newline strings stayed exact. Already-CRLF content became CRCRLF. An identity FileWriteTool patch of Frozen LF also wrote `f4ed28c0`. Extra `newline`/`encoding` params were ignored. `path.write_bytes` of the same content kept LF. Installed conversation-to-code callers have **0** `write_bytes`. FileReadTool.content hid CR. CRLF files still executed (`adjust(5, 2)=7`, `join_names(['Ada','Bob'])='Ada|Bob'`). `delivery_runner._extract_source` writes the JSON envelope as the named Python file, and `.strip()` of raw Python drops the trailing LF. `conversation-to-code/probe.py` FileWriteTool unittest passed and still wrote CRLF.

WizardSession `/chat` fallback continues only on HTTP 404. Empty answers become OOG strings that FileWriteTool syntax-rejects. A refuse returns `"No."`, which is not the OOG sentinel. Frozen relay payloads have **0** commandment needles. Live `WIZARD_INDEXED_PREDICT_FIRST` is unset. No Gale POST to 8090 or 8765 and no native launch ran on this track.
