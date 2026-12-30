# Frozen Dash predictors on shared layouts

Record a local SHA-256 digest of this plan before either new draw.
Earlier results on other layouts are known. No independent timestamp or
external registration. The frozen weight manifest weights.sha256 has
SHA-256 040b833b8fbd202db3a6c34f43755a2d0482ccb7fa7d3b9bbed8a3cb2c3ad385.
No training, tuning, discarded fits, panel replacement or matching on test.

## Design

For the separate-output CNN use all seeds 1601 through 1612, 2,000
updates. For the shared FiLM predictor use all seeds 1801 through 1812,
1,000 updates. Each has stopped (base) and recovery (recover) fits.
Within each original seed pair the initialization and minibatches were
shared. Training budgets differ between architectures.

Replicate the earlier three-command Dash sampler. Use NumPy default_rng
with seed 786421 for validation and 786422 for test. Draw 100 independent
uniforms per 10 by 10 layout, walls below 0.28, force perimeter walls,
then choose one open start uniformly in row-major indexing. Reject empty
maps. Exclude wall patterns up to rotation and reflection from the
original Dash train, validation and test sets, both dash2 panels, the
training comparison, longer and alternative panels and every previously
accepted map. For each split keep the first 128 layouts with at least two
directions in which step and dash reach the same new cell and at least
two goals at shortest distance three commands. Use every such goal once
per fit and policy, sharing layouts and goals across both architectures.

For validation run only the full menu. Match within architecture, without
replacement. Require an absolute difference of at most 5 percentage
points in validation hits divided by the shared number of goals. Maximize
the number of pairs, then minimize the sum of absolute hit differences.
Break ties by the lexicographically smallest list of (stopped seed,
recovery seed) pairs sorted by stopped seed. Freeze pair lists before
drawing test layouts. Include perfect fits. If no pairs match report
that failure. Always show all original seed pairs as a second comparison.

## Decisions

At each decision use the true current image, exhaustively forecast all
512, 64 or 8 remaining sequences, then minimize squared terminal player
image error to the goal over suffixes for each command. Order by cost,
lowest unfiltered command index in the true destination group and then
command index. Score before any removal. Replan from the observed cell
after each actual command. Success means reaching the goal on command 3.

Compare full with step preference at every decision, removing each dash
whose same-direction step has the same destination, including holds.
Also run the converse dash preference. Two additional controls apply
each preference only at decision one and only to equal moving pairs.
These controls leave all holds and all later commands available.
All filters use true local geometry independent of the goal and scores.

## Reporting

The main contrast is the recovery minus stopped difference in fractions
of trials changing success relative to full under step preference, within
each validation-matched sample separately. Report all signs. Report
rescues (miss to hit), losses (hit to miss), preserved hits, preserved
misses, net gain, full-menu rates, residual balance, perfect fits and
paths changed. Include the same summaries for other filters and the
original seed pairs. Show both shared full hits and shared full misses.
Include per-fit and per-layout data. Also measure mean squared forecast
distance on moving equivalent pairs once per start and direction.

Report leave-one-pair and leave-one-layout ranges. Resample the 128 test
layouts with replacement 10,000 times using default_rng(786423), sharing
each draw across all fits and policies and keeping all goals on a layout.
Use the 2.5 and 97.5 percentiles of goal-weighted contrasts to describe
layout uncertainty conditional on these fixed fits and matches. Also
report deletion of an original training seed, dropping every match that
uses either fit of that seed. Do not treat goals as independent or
generalize these intervals to new training runs. Matching may cross
seeds and sacrifice the original pairing. Test imbalance, ceiling or
floor effects and sparse overlap limit interpretation. No causal claim
about training or equivalence of underlying competence.
