# MIDPOINT v=1 retained-gap diagnostic

Frozen before measurement. This tests KITE’s proposed midpoint-write control in a synthetic chain of 256 unsigned steps. No CUPTI. Each arm stamps start and end at every step and pre just before the conditional setter path every fourth step, with pre equal to end elsewhere.

| Arm | Graph | Setter steps |
| --- | --- | --- |
| A = W44 | WHILE, four steps per body | Every fourth |
| B = W84 | WHILE, eight steps per body | Every fourth |
| C = W88 | WHILE, eight steps per body | Every eighth |
| D = F88 | Flat | None |

All writes through step 252 are true, including the 32 extra writes in W84 relative to W88. The write at step 256 is false. F88 is a descriptive control.

## Collection and eligibility

Use a single executable and one card per device series. Launch four fresh H100 processes in forward, reverse, reverse, forward creation order. Separately run one forward T4 process. Forward means creating A, B, C, D in that order and reverse means D, C, B, A. Launch order is independent of creation order. Use the DENSE v=1 record layout with MIDPOINT replacing DENSE and creation immediately before gpu. A collector must verify successful exits, card identity, executable and absence of profiling. Header text cannot authenticate these conditions.

Require exact ASCII and LF termination, matching device and software fields, the expected creation order, distinct process bodies, all 80 launches, 20,480 steps and 40,960 correct uint32 witnesses per process. Reset x to 1 every launch and advance twice per step with x = (1664525 x + 1013904223) mod 2³². Relative timestamps start at zero and obey previous end ≤ start ≤ pre ≤ end. Ties are allowed. Require positive span and event duration. Check the final PASS line and reject extra records. Incomplete or invalid data are inconclusive. Retain all valid observations, including slow ones.

Launch the Williams rows ABDC, BCAD, CDBA, DACB for warm groups −4 to −1 and again in each cycle of four measured groups 0 to 15. Validate the warm groups without scoring them. Pair rows 0 and 2, then 1 and 3 within each measured cycle. This yields eight disjoint mirrored blocks per process.

## Primary measure

Index steps k from 1 to 256. The post-bracket gap is g(k) = start(k+1) − end(k). Only the 31 retained positions k = 8, 16, …, 248 enter the primary measure. Never include a gap after step 256 or between launches.

For each arm in each mirrored block take the arithmetic mean of the 31 gaps in each launch and average the two launch means equally. This is the sum of 62 gaps divided by 62. Within that block subtract the raw arm means without flat subtraction, neighbor adjustment or medians.

* W44 − W84 holds the setter sequence fixed while changing the WHILE body.
* W84 − W88 holds the body fixed while changing the midpoint writes.
* W44 − W88 is the total. Calculate it directly and require exact equality with the sum of the first two differences in every block.

A positive value means the first arm has longer gaps. Test each of the two components separately. Seven or eight positive blocks give a positive direction and seven or eight negative blocks a negative direction. Zeros count toward neither. Otherwise the direction is unresolved. H100 requires the same resolved direction in every process for that component. Mixed or unresolved processes give an unresolved result for it alone. Report all eight block signs and means per process. The total is descriptive. T4 cannot rescue or veto H100. No pooling of processes, devices or individual edges as independent trials. No significance, magnitude, mechanism or speedup claim.

## Secondary measures

Apply the same within-launch arithmetic means and mirrored pairing at the 32 switched positions k = 4, 12, …, 252. For both classes also report adjacent mean n(k) = [g(k−1) + g(k+1)] / 2, adjusted gap g(k) − n(k), bracket end(k) − pre(k), and adjusted inclusive gap start(k+1) − pre(k) − n(k). Both neighbors have zero-width brackets by construction. Include the final bracket only in the summary over all 64 brackets. Report event duration and internal span for every arm. For compactness summarize these controls by averaging the eight block observations within each process, including W88 − F88 as the flat reference. Secondary measures cannot change a directional decision.
