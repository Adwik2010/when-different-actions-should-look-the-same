# Replication plan for the tolerance sweep

This local plan precedes the new numerical runs. The exact conflicts and decision results on valid/007 are already known. This is an exploratory extension of the valid/006 sweep.

1. Use the complete valid/007 panel and all 131 controlled label conflicts, in shard order. Confirm the selection, the original label margins and the three positive controls (ties on the floor, labels on the floor, both unrestricted). No model updates or goal filtering.
2. Repeat the valid/006 upper and lower constructions without tuning. Use the four RMS thresholds 0.0001, 0.001, 0.01 and 0.1, the same 45 penalties, the same SLSQP starts and stopping rules, and the same optional L-BFGS-B winner repair. Require label margins above 0.001, geometric residuals below 1e-7 and signed winner gaps above 1e-8. Retain unresolved rows.
3. Save per-menu bounds, margins and numerical witnesses. Check the original decoder and all squared distances directly, and reconstruct the selected lower bounds and controls independently. Report excluded, witnessed and unresolved counts for labels and joint winners, including the number of label witnesses that already preserve winners. Report panel support, near ties or discrepancies. Negative searches are inconclusive.
