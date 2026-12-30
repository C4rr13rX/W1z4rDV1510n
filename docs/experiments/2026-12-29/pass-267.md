# Pass 267 · December 29, 2026

## Event replay

**No new native calls ran.** The development comparison still has one of four planned pairs. Pass 267 rechecked the [pass 266 control](pass-266.md#same-control-different-wrong-answers) against both saved outputs. Neither revision declined evidence from the wrong scope. Revision `9617b702` returned a grant and `d57d0580` returned reinstatement.

| First three lessons | Wrong-scope control | Valid reinstatement |
|---|---|---|
| Grant, withdrawal, reinstatement | Prior pair reused | Blocked |
| Withdrawal, grant, reinstatement | Blocked | Blocked |

The three retries reached the time limit before launch. Hyp3rF0cu$ ranked the matched replay first and found neither order eligible after the coverage check. The missing valid cases leave answer retention unresolved.

The [original setup](pass-266.md) used a fresh five-pool brain for each request, 72 training episodes with each initial lesson paired with a neutral episode, and a 128-probe budget. The native call read the request pool after observing the request and events separately.

A separate check of the [earlier eight-case runs](passes-261-262.md#teaching-order) confirmed that missing evidence, wrong-scope evidence and valid reinstatement produced identical answer bytes within each order on `9617b702`. Those earlier runs do not fill the blocked single-case trials. The replay adds no timing, typed output, rendered response or execution measurements.
