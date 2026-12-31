# Pass 329 · Worker attempts and relay audit · December 30, 2026

**Best configuration** · No new score. The [pass 328 autonomous relay](pass-328.md#results) used 32 probes per step and recovered 16/16 repeats of two taught edits, with 0/8 changed requests.

## First replies

A silent final reply can conceal a mistake if the first call returns a label that has no associated edit. This audit checked all 176 caller-assisted development trials from [pass 328](pass-328.md#training). The caller forwarded a nonempty first reply unchanged and otherwise stopped. No new training or inference took place.

| Prior presentations | Direct first call | Autonomous first call |
|---|---:|---:|
| Two taught edits | 8 correct labels, 8 silent | 16 correct labels |
| Paraphrase and changed requirement | 16 silent | 16 silent |
| Seven control types | 56 silent | 56 silent |

All 112 control rejections occurred at the first call. No control reached the second call. The same early silence also prevented every transfer attempt. The audit distinguished two simulated cases where an incorrect first reply led to a silent final result. These checks add no model trials.

To reproduce the counts, group the two relay routes separately across four schedules and both label assignments. Compare each nonempty first reply with the operation label for its assignment. Check that a silent first reply caused no second call. The audit used [the original build and schedules](pass-328.md#reproduction), plan SHA-256 prefix `0be93f646cea`, and verified results prefix `65d23305db1d`.

## Worker attempts

The three opening reports arrived 378–454 seconds into the 900-second window. One opening was posted twice, 261 seconds apart. The window expired before any worker claimed a trial. These attempts have no accuracy score.

**Pass 328 follow-up.** The final closeout confirmed a second shell startup failure. A separate replay of the updated ranking input reproduced the ranking and checked 80 historical records. This was a different input from the earlier [120-record check](pass-328.md#worker-attempts).
