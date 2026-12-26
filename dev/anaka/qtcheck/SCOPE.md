# Additional QT16 correctness checks

`gen.py` takes the first 93,274 bytes of the paired QT16 source unchanged, including both device kernels. The only change to the existing host fixture grants a helper access to the guarded inputs. Run `python3 -IB check.py` for CPU checks of the source prefix, packing and scalar identities.

The supplemental program takes no arguments. It performs 24 direct launches at n = 1,000, with no graphs or timing. Each case covers both kernels and both prefetch modes, first with B8 padding 255, then 0. Each launch starts with NaN output and cleared flags, checks finite outputs, overflow flags, all input bytes and both 512 KiB guard regions on every allocation.

- For each of the two original seeds, only the 384,000 padded B8 bytes change between passes. Eight of the 24 padded keys per row enter the final 48-key arithmetic. All 3,840,000 output words per launch must match that seed's first stock result.
- The selected-key case has zero Q, K, query bias and gate. Each head permutes all 1,000 keys. One key per row receives B8 code 0 and the others receive 255. Under this kernel's folded arithmetic the chosen key has weight 1/32. Earlier contributions rescale to zero if the peak arrives late. The denominator uses 1/256 and the gate gives 1/2, so each answer is exactly the tagged V value with the half exponent raised by seven. All 80,000 row signatures are distinct. The host computes the expected bits before any launch.

The constructed case checks routing and scaling, leaving general dot products and varying gates to differential tests. The guards detect persistent writes. They do not establish race freedom or exclude out-of-bounds reads. These checks provide no performance evidence.
