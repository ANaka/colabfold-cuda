# Optimize only the small source reads

Use [the original comparison](../stage25/PLAN.md), fixtures and thresholds. Compare stock 7e211278 against the read of size plus one limited to files smaller than 128 KiB. Keep the original read size otherwise. The cutoff separates the known header cases from large inputs as a conservative initial hypothesis, without assuming that any particular system allocator needs it.

Add a stricter veto if a control loses at least 7/8 with median >1% slower, or more than 3% overall regardless of order. Test a separate file-size distribution before any submission. No claim of RSS reduction. No timing from stage25 or stage26 is pooled.
