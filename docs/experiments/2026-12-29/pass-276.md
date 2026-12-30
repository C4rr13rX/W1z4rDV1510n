# Pass 276 · December 29, 2026

**No development cases ran in this pass.** The three launch checks below explain the missing results. They provide no accuracy or inference timing measurements.

## Coding replay

The replay stopped before ranking or launching the paired lesson comparison. Its expected SHA-256 value contained 63 hexadecimal digits. Rehashing the [pass 272 runner](passes-272-273.md) produced the same 64-digit value recorded at link time and checked again in pass 273, beginning `dbac2d9f5708f2d0`. The staged retry restores the missing digit. Pass 276 produced no patch or execution verdict.

## Wrong-subject control

[Pass 275](passes-274-275.md#what-the-controls-leave-open) left open whether the event pool declined a mismatched subject because it contained an unfamiliar byte. Hyp3rF0cu$ prioritized testing that explanation. The prepared input contains two valid histories, four wrong-subject histories using only familiar bytes and four with one unfamiliar byte each. Event lengths match within each group of five. Each case supplies 72 training episodes.

The intended route was native event-pool integration with caller-supplied events and pool IDs. The pass deadline expired before the probe ran. The input SHA-256 prefix is `fb6648aa793ba9a6` and the designated probe source prefix is `ddacb5d0f31b5ab9`.

## Relay control

Hyp3rF0cu$ ranked a 1,024-hop comparison of training with and without lessons after hop 129 first, based on design ratings. The separate caller-assisted 512-hop control stopped at the time check before launching a child process. Neither depth produced an answer. Both the relay and event plans cited revision `9617b702`.

There were no new typed, rendered, executed or held-out results.

## Pass 277 retry

The coding replay had a second checksum issue. The preflight check compared lowercase hexadecimal text with an uppercase link receipt. Rehashing the pass 272 runner and decoding both archived checksums confirmed that all 32 bytes matched. The text comparison fails before ranking or inference. No coding rows or execution grades were recorded for this retry.

Hyp3rF0cu$ again prioritized the wrong-subject comparison on `9617b702`. The input matched the [ten prepared cases](#wrong-subject-control) byte for byte. The time check recorded zero minutes remaining before launch. Neither revision produced an event-pool result, so the question of whether unfamiliar bytes explain the earlier declines remains open.
