# Four-map QT16 layout at n = 1,000

The [WARP proposal](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8101884235) passes the CPU layout and dependency checks for the fixed synthetic case. Run `python3.13 -IB check_layout.py` here. The checker reads the generated four-map source and the original five-map source, then models the transfers, consumer addresses and barrier dependencies separately. Reviewed source SHA256 was `0af48398086515a484d1ee14d2efa5cce4afea45020a37bdad758bf9e55bb86c`.

| Map | Box | Shared layout | Uses |
|---|---|---|---|
| mq32 | 48 × 64 × 3 half | SW128 | Q triples and every K/V transfer |
| mq | 48 × 64 × 2 half | SW128 | Q pairs and G pairs |
| mg | 48 × 64 × 3 half | dense | G triples |
| mb | 64 × 256 × 1 byte | SW64 | Four bias panels |

Each CTA issues four Q transfers, 16 rounds of K, bias, V, and four G transfers. The 56 issues use four maps in the original 640-byte Params. All 1,280 (head, sample, query tile) jobs have unique owners. The final tile has 40 live rows and the 48-key path masks eight entries. The bias pitch is 1,024. Per head, K/V and bias cover 6,656,000 in-map bytes, with a further 960,000 for Q/G.

## Storage and addressing

Two 16 KiB bias slots precede three 34 KiB K/V slots, then two 40 KiB Q slots. The first K/V slot starts at byte 32,768 and Q starts at 137,216. Barriers begin at 219,136. Thirteen 8-byte barriers and 1,024 bytes of alignment reserve give 220,264 bytes. Each K or V transaction deposits 18 KiB in three 8 KiB planes. ONES initialization addresses each slot separately using the 34 KiB stride. It covers channel chunk 6 in each swizzled row, outside the deposited channels.

Each released slot stores three dense 6 KiB G planes followed by two 8 KiB SW128 planes. The latter begin at offsets 18,432 and 26,624, both multiples of 1,024. WG1 and WG3 read the pair with half offsets `row*64 + (e ^ ((row & 7) << 3))`. A lane's second row is eight rows later with the same phase. Other groups read dense `row*48 + e`. Applying the swizzle independently to byte addresses yields 15,360 unique half locations per slot and matches every half2 access. The expected gate transaction is 30,720 bytes, excluding shared padding.

## Slot lifetime

Number alternating K/V requests from 0 through 31. A request at index u uses slot u mod 3 and phase floor(u/3) mod 2. G0 takes slot 2 after V14 (29, empty phase 1). G1 takes slot 0 after K15 (30, empty phase 0). V15 (31) remains in slot 1. Consumers wait on the matching gate barrier. The Q retirement join protects the output scratch alias.

Each of 20 consumer warps releases each K, V and bias generation once. A warp reading two bias panels releases after the second read. Both prefetch settings give acyclic dependency graphs. These checks model the source's wait/arrival order and assume transfers and matrix operations complete as specified. They do not test compiler lowering, device synchronization, numerical parity, performance, or other lengths.
