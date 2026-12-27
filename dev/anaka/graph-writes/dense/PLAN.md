# Dense setter and timestamp control, frozen before measurement

KITE proposed a dense control to test whether excess gaps still track the WHILE return positions when every step brackets the same setter path. Each arm runs a synthetic chain of 256 unsigned steps. In W4 and W8 set the WHILE condition after every step, true for steps 1–255 and false for step 256. The condition controls continuation at the end of each four- or eight-step body. F4 and F8 never call the setter. All four arms record start, pre and end every step. No CUPTI. The earlier sparse experiment is separate.

Run one forward process on T4. Run four fresh processes with one executable on one H100 in forward, reverse, reverse, forward creation order. Forward creates F4, W4, F8, W8 and reverse creates W8, F8, W4, F4. Creation order never changes launch order. Evaluate each process separately. Record creation order alongside each result.

## Eligibility and pairing

Require a successful collection, exact records, all 80 launches and no extra lines. Check all 20,480 rows and all 40,960 unsigned outputs against the recurrence seeded with 1, twice per step. Require monotone relative timestamps beginning at zero with nonzero total span. Ties are allowed. Require start ≤ pre ≤ end ≤ next start where applicable. A zero-width bracket is valid at any step. Keep all runs including slow observations. A failed or missing process is inconclusive. Require DENSE v=1 headers with creation=forward or creation=reverse immediately before gpu=. Reject duplicate process bodies even with altered headers. Matching device and toolchain fields and distinct outputs across H100 processes are necessary but cannot independently authenticate a card, executable, exit status or profiler state. The collector must check these separately.

The Williams rows are ABDC, BCAD, CDBA, DACB, where A = F4, B = W4, C = F8, D = W8. Score only groups 0 through 15 after checking warm groups −4 through −1. Within each four-group cycle pair rows 0 and 2, then 1 and 3. Each arm visits reverse launch positions in a pair. This gives eight disjoint mirrored blocks. Do not pool edges, blocks across processes, or devices.

## Primary statistic in nanoseconds

Number steps k from 1 to 256. The gap after step k is g(k) = start(k+1) − end(k), for k = 1 through 255. No gap crosses graph launches or follows the final false setter. The gap includes kernel tail, graph control and next entry work. The setter path itself precedes end(k).

For each launch take the median of g(k) − [g(k−1) + g(k+1)] / 2 separately over the 32 changed positions k = 4, 12, …, 252 and 31 retained positions k = 8, 16, …, 248. The 63 centers have 126 distinct adjacent noncenter controls. Average the two launch medians for each arm within the mirrored block. Use ordinary midpoints for even medians. Define C4, C8, R4, R8 as WHILE minus matched flat for each position class and unroll. Compute within each block

* drop = C4 − C8
* selective drop = drop − (R4 − R8)

Require **C4, R4, R8, drop and selective drop all strictly positive in the same block**, in at least seven of the eight blocks of each process. Zeros and negative values fail that block. Six joint positives fail even if each component separately has seven positives. A positive drop accompanied by an equal decline at retained positions fails. One process below threshold prevents a repeatable H100 finding, regardless of other process medians. A valid mixed-sign result below threshold means the prespecified pattern was not established. It does not establish the reverse. T4 cannot rescue or veto the H100 outcome.

Report per-process medians over the eight block estimates, component signs and all joint outcomes. This is a consistency rule for correlated measurements, without a significance or independence claim. A positive result supports selective attenuation of changed-position excess in this fixture. It does not establish C8 = 0, unchanged retained magnitude, a causal mechanism or a speedup.

## Descriptive controls only

Report absolute gaps, neighboring-gap mean, adjusted gaps by arm, WHILE-only change, flat-only change, and raw WHILE-minus-flat differences. Also report the pre-to-end bracket, adjusted inclusive gap, whole-launch event duration and internal span. Take per-launch medians where applicable, average reversed launches, form contrasts within block, then report block medians. Do not use a difference of displayed process medians as a paired estimate. For inclusive timing use h(k) = start(k+1) − pre(k) at each of the 255 gaps. Take the launch median of h(k) − [h(k−1) + h(k+1)] / 2 within each position class. This includes both neighboring brackets, which can now be nonzero. Include the final bracket only in the all-256 bracket summary. No alternative interval, sign threshold or filtering can overturn the primary gate.
