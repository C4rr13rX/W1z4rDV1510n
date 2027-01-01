# Exact-cue dose, integrate hop-1 and C2C scorers · Pass 400 · January 1, 2027

**Best configuration** — Native relay `READOUT=relay` on coding checkpoint `f10f19ab`, budget 32, disposable exact-cue dose 3 (`roster` ×3 + `roster-1`, labels AAAABBBB): integrate and autonomous R-EXACT hop-2 `B` then `roster.py`; R-ADJUST hop-2 `A` then `adjust.py`. `Path.write_bytes` of that integrate hop-2 roster payload kept LF `9b74d875` and passed **4/4** tests, with the neighbor rejected. Frozen `ab.txt` still has one exact roster line, so integrate hop-1 still misses there. Dose 1–2 miss; dose 3–4 hit. There is still **no verified native coding score** through FileWriteTool.

Pass 400 was still running when this note was written. Architecture, project source, tests and production configuration on `D:\Projects\W1z4rDV1510n` were left unchanged. No POST was made to production `:8090`. Item `e9e4d8d4` stays in progress.

## Integration: exact-cue dose and hop-1

Jet found that hop-2 already binds the one-byte marker: supplied `B` writes `roster.py` and supplied `A` writes `adjust.py` on both routes. Literal `A`/`B` on pool 1 missed **4/4**, so hop-1 `B` is not a pool-1 cue. On disposable schedules, exact-cue dose 1 and 2 missed integrate R-EXACT; dose 3 and 4 hit. A clean dose-2 schedule with no paraphrases still missed, so paraphrases are not the blocker. At dose 3+, integrate hop-1 returns `B` with `strongest_match` pool 0 neuron 6 and `speculation_flag` true. Relay integrate then writes roster LF `9b74d875`. Autonomous still hits at dose 1. R-PARAPHRASE stays a miss when paraphrases are dropped.

## Seed-loop: integrate HighlyGrounded gate versus autonomous decode

Iris split the hop-1 routes. `Brain::integrate` HighlyGrounded shortcut requires `binding_score >= 0.95` and `use_count >= 2`. Autonomous empty-chain decode calls `decode_best_trained_binding` and can answer a once-trained binding while leaving `strongest_match` unset. Matching episodes map as 1→`use_count` 0 miss, 2→1 miss, 3→2 hit, which matches Jet’s dose-2 miss and dose-3 hit. Native integrate R-ADJUST at 64 probes returned grounded wrong-skill roster JSON `f8f439c5` **3/3**; autonomous returned adjust JSON `6514a446`. Lord framing does not catch that wrong-skill JSON. `integrate_chain` still uses learning `Fabric::observe`.

## Applications: disk graders and FileWriteTool

Gale graded C2C writes with `path.read_bytes` against Frozen LF `ea835279` / `9b74d875`. FileWriteTool still writes CRLF `f4ed28c0` / `5ed853f4`. FileReadTool.content and FileWriteTool.bytes false-accept Frozen LF after FileWriteTool. Independent native repeat matched archived `verified.json` **46/46**. FileWriteTool can keep a no-LF JSON envelope exact; extracted Python still becomes CRLF. Live `:8090` remains pid 14416 `0d4ec6a1`. `:8095` is not listening. No Gale POST and no native launch ran on this track.
