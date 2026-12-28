# Exact-size read with an explicit EOF check

Same fixture, scheduling, thresholds and guest settings as [stage25](../stage25/PLAN.md). Test A 7e211278 vs B exact26. Split the read into the expected size plus an explicit growth check of one byte. A truncated file fails the length check first. Use separate [reader checks](../independent/size26/README.md) for the revised call sequence.

The previous prototype lost all eight comparisons on the large-file case even though the loss did not exceed the noise threshold. Apply an additional veto to the revised candidate if any control loses all eight paired blocks. Keep this evidence distinct from the first prototype.
