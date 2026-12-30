# Does filter sensitivity persist at similar full-menu success?

On 128 fresh test layouts, **FiLM recovery fits changed success on 812 of
6,640 trials under step preference, compared with 418 for stopped fits**.
The difference was 5.93 percentage points. Most of the excess came from
rescued misses. Both groups succeeded on about 35% of trials before
filtering. Matching the separate-output CNN left almost exclusively
perfect fits. All seven changes in that comparison came from a single
recovery fit. These results describe the frozen models that could be
matched under the chosen rule.

## What was held fixed

The [plan](PLAN.md) and [weight list](weights.sha256) were hashed locally
before either new draw. The [pair list](matches.json) was saved and
hashed before drawing the test layouts. Neither digest has an independent
timestamp. Earlier experiments motivated these choices. No fits were
retrained and test outcomes never entered the assignment.

Each architecture has 12 stopped and 12 recovery fits. Within each
original seed the fits shared initialization and minibatches. Stopped
blocks the command recovery loss at the predictor output. Recovery lets
it update the predictor. The separate-output CNN used 2,000 updates and
FiLM used 1,000. Comparing architectures cannot isolate the effect of
architecture from the training budget or seeds.

Both architectures see the same starts and goals. The sampler excluded
3,352 earlier wall patterns up to rotation and reflection. New layouts
are also disjoint under those symmetries. Each start has at least two
directions where step and dash reach the same new cell. Each layout
contributes all its goals at shortest distance three, between 2 and 16.
The 128 validation layouts took 568 draws and supplied 909 goals and 274
moving pairs. The 128 test layouts took 563 draws and supplied 830 goals
and 278 moving pairs. A trial is one fit on one layout and goal. Every
trial gets equal weight.

Within architecture, require full-menu validation hit rates within five
percentage points, maximize the number of pairs without replacement,
then minimize total absolute gaps. Break ties lexicographically by
stopped and recovery seed. This yielded eight matched pairs for each
architecture. The remaining four fits per arm and architecture appear
in the original-seed analyses. Only two CNN matches and no FiLM matches
kept the same seed. A matched pair compares measured validation success
and can differ on many other properties.

| Architecture | Validation stopped / recovery | Test stopped / recovery | Mean absolute test gap | Maximum test gap | Test pairs within five points |
|---|---|---|---|---|---|
| CNN | 100.00% / 99.93% | 100.00% / 99.95% | 0.05 pp | 0.36 pp | 8 of 8 |
| FiLM | 34.86% / 33.90% | 35.23% / 34.26% | 3.46 pp | 7.35 pp | 6 of 8 |

## Test results

At each of three decisions, score all remaining sequences before
filtering. Use the minimum predicted terminal squared image error over
suffixes for each command. Ties use the smallest original command index
in the physical destination group, then the command index. Replan from
the actual new image after each executed command. Step preference drops a
dash if a step in the same direction has the same true destination. Dash
preference drops the corresponding step. Both include holds. The initial
variants filter only moving pairs at decision one and restore the full
menu for decisions two and three. These rules use local physics and
never consult the goal or the scores to decide which commands to remove.

A rescue changes a miss on the full menu to a hit at the third command.
A loss reverses a hit. Changes count both directions. Net hits subtract
losses from rescues. Preserved outcomes can follow different paths.

| Matched fit group | Filter | Full hits | Filtered hits | Rescues | Losses | Kept hits | Kept misses | Changes | Net hits |
|---|---|---|---|---|---|---|---|---|---|
| CNN stopped | Step | 6,640 | 6,640 | 0 | 0 | 6,640 | 0 | 0 | 0 |
| CNN recovery | Step | 6,637 | 6,630 | 0 | 7 | 6,630 | 3 | 7 | −7 |
| CNN stopped | Dash | 6,640 | 6,640 | 0 | 0 | 6,640 | 0 | 0 | 0 |
| CNN recovery | Dash | 6,637 | 6,635 | 0 | 2 | 6,635 | 3 | 2 | −2 |
| FiLM stopped | Step | 2,339 | 2,443 | 261 | 157 | 2,182 | 4,040 | 418 | +104 |
| FiLM recovery | Step | 2,275 | 2,821 | 679 | 133 | 2,142 | 3,686 | 812 | +546 |
| FiLM stopped | Dash | 2,339 | 2,151 | 146 | 334 | 2,005 | 4,155 | 480 | −188 |
| FiLM recovery | Dash | 2,275 | 2,170 | 209 | 314 | 1,961 | 4,156 | 523 | −105 |

For 3,425 matched FiLM trials both full policies missed the same goal.
Step preference rescued 160 with stopped gradients and 480 with recovery.
Among 1,399 shared full hits the corresponding losses were 78 and 74.
Conditioning on the fitted policies can select different kinds of trials.
This comparison cannot identify a mechanism.

### Sensitivity to fits and layouts

The primary contrast subtracts the stopped change rate from the recovery
change rate under step preference. Each entry below is in percentage
points. The layout bootstrap resamples 128 test layouts with replacement
10,000 times and keeps all goals on each selected layout. Each draw is
shared across every fit and policy. The last column gives its 2.5th and
97.5th percentiles, conditional on the frozen fits, validation set and
assignment. It excludes uncertainty about training seeds or rematching.
The omission checks keep the original assignment fixed. Omitting a
training seed drops all pairs using either of its fits.

| Comparison | Gap | Omit one pair | Omit one training seed | Omit one layout | Layout percentiles |
|---|---|---|---|---|---|
| CNN matched | +0.11 | 0.00 to 0.12 | 0.00 to 0.14 | 0.08 to 0.11 | 0.03 to 0.20 |
| FiLM matched | +5.93 | 4.51 to 7.25 | 4.68 to 7.73 | 5.82 to 6.05 | 4.93 to 6.97 |
| CNN original | +2.12 | 1.51 to 2.31 | 1.51 to 2.31 | 2.07 to 2.15 | 1.77 to 2.47 |
| FiLM original | +4.45 | 3.53 to 5.28 | 3.53 to 5.28 | 4.36 to 4.56 | 3.67 to 5.24 |

Six matched FiLM pairs showed more changes under recovery and two showed
fewer. The corresponding CNN counts were one and zero, with seven ties.
Omitting recovery seed 1601 removes the entire CNN difference. Seven
recovery fits and eight stopped fits were perfect on full-menu test
trials. This ceiling leaves little opportunity for rescue. In FiLM the
matched groups differed by 0.96 points in average test success and two
pairs exceeded the validation caliper on test. These limits preclude a
claim of equal underlying competence.

For matched FiLM the change-rate gap fell to +0.65 points when preferring
dash, with four pairs positive and four negative. At the first decision
alone, restricting removals to moving equivalents produced 274 versus
403 changes for step (+1.94 points) and 418 versus 338 for dash (−1.20).
The preference and timing matter. The mean squared one-step forecast
distance between equivalent moving commands also depends on the sample.
It was 0.1602 versus 0.2132 for matched FiLM fits and 0.1937 versus 0.1760
for all FiLM fits. Matching changes the composition of the comparison.

### Original pairs, including unmatched fits

Each row below contains 9,960 trials per arm. These models share
initialization and minibatch order within seed but differ substantially
in full-menu success.

| Architecture | Arm | Full hits | Step rescues | Step losses | Step changes | Dash changes |
|---|---|---|---|---|---|---|
| CNN | Stopped | 9,262 | 6 | 8 | 14 | 42 |
| CNN | Recovery | 8,698 | 173 | 52 | 225 | 165 |
| FiLM | Stopped | 4,662 | 406 | 216 | 622 | 675 |
| FiLM | Recovery | 2,506 | 880 | 185 | 1,065 | 604 |

## Reproduction

Run the following commands in this directory. The recorded environment
used Python 3.12.15, NumPy 2.6.0 and CPU PyTorch 2.8.0. The first two
commands need only NumPy. The third uses PyTorch. No network access or
training data download is needed.

```sh
python -B summarize.py
python -B check.py
python -B replay.py --workers 2
```

The summary check can run without weights. It reconstructs the tables
from the archived paths. The audit additionally regenerates both panels
and all exclusions, checks the assignment with a second optimization,
enumerates every real tick and shortest goal, verifies the ranking and
selection against the unfiltered costs, and independently reconstructs
the four outcome counts per fit. It also checks one-step distances by
direct NumPy convolution. The maximum observed absolute discrepancy was
8.57 × 10⁻⁷. The network replay recalculates every archived value from
frozen weights, including all costs and rankings. Exact floating point
agreement can depend on CPU kernels and library versions.

To rebuild the archives, use a clean directory containing the four Python
files, PLAN.md, PLAN.sha256, weights.sha256 and the weights directory.
Generation uses exclusive file creation. The resulting archives are
checked by array value.

```sh
python -B replay.py --generate --workers 2
python -B summarize.py --generate
python -B check.py
```

## Data guide

- [matches.json](matches.json) lists all validation counts, assignments
  and unmatched seeds. The [digest](matches.sha256) refers to its bytes.
- [fits.csv](fits.csv) gives every fit and filter. [pairs.csv](pairs.csv)
  gives both pairings. [layouts.csv](layouts.csv) aggregates each layout
  and [pair_layouts.csv](pair_layouts.csv) retains the pair and layout
  jointly. Initial filters always leave later decisions unrestricted.
- [results.json](results.json) contains all arm totals, shared outcomes,
  omission ranges and interval endpoints. Arrays of two arms follow
  stopped then recovery. Sign counts follow positive, zero, negative.
  All contrasts are recovery minus stopped and pp means percentage points.
- [validation.npz](validation.npz) and [test.npz](test.npz) store boards
  in x with walls and player channels. Goal and layout indices are
  parallel arrays. Cells are zero-based row-major. The moving array
  identifies each eligible start by layout and direction. Separation has
  axes architecture, seed index, arm and moving pair.
- Position, action and cost_rows have axes architecture, seed index,
  arm, rule, layout-goal trial and decision. The validation rule is full.
  Test rule order is full, step, dash, initial_step and initial_dash.
  CNN seeds start at 1601 and FiLM seeds at 1801. Commands 0–3 step up,
  down, left and right. Commands 4–7 dash in the same order. Order appends
  an axis of eight command IDs best first. Indexing cost_values with
  cost_rows recovers all eight scores in command order. Both archives
  can be loaded with NumPy's default pickle-free reader.
