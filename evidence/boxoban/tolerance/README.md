# How much score spread restores the command labels?

On Boxoban valid/007, a root mean square (RMS) spread of 0.01 admitted correct labels in **130 of 131** exact conflicts. Requiring the same physical winner under every nonempty subset of the hold commands gave **127 of 131**. Both tests passed on all 131 at 0.1. No numerical exclusion applied at 0.01, so the remaining cases are open.

The earlier valid/006 sweep chose the tolerances after seeing the data. This exploratory extension uses the same thresholds, starts, penalties and stopping rules on valid/007. Its exact conflicts and earlier winner results were known before this run. [PLAN.md](PLAN.md) records the local plan. A menu is one layout paired with a trained predictor. Layouts and fits recur, so these are counts on fixed panels.

| Panel | RMS limit | Excluded | Labels | Labels open | Same table keeps winner | Joint search | Joint open |
|---|---:|---:|---:|---:|---:|---:|---:|
| valid/006 | 0.0001 | 144 | 19 | 45 | 18 | 19 | 45 |
| | 0.001 | 27 | 76 | 105 | 70 | 76 | 105 |
| | 0.01 | 0 | 203 | 5 | 153 | 203 | 5 |
| | 0.1 | 0 | 208 | 0 | 155 | 208 | 0 |
| valid/007 | 0.0001 | 80 | 13 | 38 | 13 | 13 | 38 |
| | 0.001 | 22 | 46 | 63 | 42 | 46 | 63 |
| | 0.01 | 0 | 130 | 1 | 84 | 127 | 4 |
| | 0.1 | 0 | 131 | 0 | 84 | 131 | 0 |

The exclusion bound applies to both tasks. Each open count subtracts exclusions and verified solutions from its panel total. The joint search starts from the label table and keeps it if it already preserves the winners. An unsuccessful search or an achieved spread above the limit leaves feasibility open. RMS bounds an average and permits larger individual differences.

## Reproduce the checks

Use Python 3.10 or later and NumPy. SciPy is needed only to regenerate the search. The recorded run used Python 3.12.15, NumPy 2.6.0 and SciPy 1.18.1 on CPU with one BLAS thread per worker. From this directory run

```sh
python -B verify.py --panel ../winners --out results
python -B verify.py --panel ../fresh --original ../approx
```

The checker reads each panel's `inputs.npz` and eight `shard0` through `shard7` CSV and NPZ pairs. The second command reads the earlier `brackets.csv`, `joint.csv`, `witnesses.npz` and `joint.npz` in `../approx`. No training, network access or optimization is required. Add `--export NEW_DIRECTORY` to either command to regenerate the checks in a new directory. Each run prints the summary and fails on an inconsistent witness, certificate or case index.

To rerun the valid/007 search, choose an unused output directory. The included `results` is already populated. These commands leave the original files intact.

```sh
python -B sweep.py --panel ../winners --out rerun --jobs 2
python -B verify.py --panel ../winners --out rerun --export rerun-check
```

In a clean working copy without the recorded `results` directory the production command is `python -B sweep.py --panel ../winners --out results --jobs 2`. Both scripts resolve paths relative to the current directory. Numerical optimizers may return different feasible tables across environments. Replay the recorded tables to test the reported claims.

## Population and controls

For valid/007 the checker scans all 1,536 layout–fit entries and reconstructs the selection flag from control availability and reported margins. For each selected row it verifies the original labels and the three positive controls directly. First, floor deviations allow exact score ties without a label requirement. Second, floor deviations allow correct labels without a tie requirement. Third, unrestricted deviations allow both exact ties and the original logits. The negative control is a numerical upper bound below −0.001 on the best minimum label margin with floor deviations and exact ties. The checker reconstructs this bound for every selected row.

The valid/007 set contains 106 pairs and 25 triples, spanning 55 layouts, 12 fits and 48,380 menu–goal queries. The earlier check covers 3,072 entries and 208 selected menus, with 158 pairs and 50 triples spanning 48 layouts, 23 fits and 69,443 queries. Each case uses every listed goal.

## Numeric rules

* The hold group consists of commands with true successor equal to the current state. Each other command is a fixed singleton. The replacements keep the hold centroid and total centered squared norm. Centered changes vanish on walls and sum to zero within each channel. Centroid, energy, wall, channel and mean cost errors must each be below 1e-7. These are real-valued forecasts.
* For every goal, subtract the mean squared Euclidean cost across the hold commands from each hold cost. RMS is the square root of the average squared residual across all commands and goals in this group. Compare RMS to each threshold using ≤. A correct command logit must exceed every rival by more than 0.001.
* Compare the original mean hold cost with the cheapest singleton cost at each goal. Require a reference gap above 1e-9 in absolute value. Multiply each replacement cost minus the cheapest singleton cost by the sign of this reference gap. The minimum signed gap must exceed 1e-8 to preserve the physical winner for every nonempty hold subset. This is a one-step test. The minimum reference gap on valid/007 was 9.8982e-7.
* The search minimizes ten times RMS in centered floor coordinates with SLSQP. It enforces energy equality and targets a margin of 0.00101. It retains normalized iterates with margin above 0.001001. It tries the best feasible control and the tie control, up to 135 iterations each with function tolerance 1e-10, stopping starts below RMS 0.00099. Above RMS 0.01 it tries interpolation weights 0.15, 0.5, 0.85, 0 and 1 on the label start, requesting an extra 0.001 margin, up to 180 iterations each at 1e-9 and stopping starts below 0.00999.
* Winner repair uses L-BFGS-B on the energy sphere with squared penalties for signed gaps below 2e-6 and margins below 0.0013. The multiplier on squared RMS takes values 1e-3, 1e-5 and 0 until a witness passes. Each run allows 350 iterations with function tolerance 1e-19 and gradient tolerance 1e-12.

The lower bound uses a convex mixture of correct-minus-rival margins and quadratic upper envelopes of ReLUs. For a centered floor coordinate vector z with squared norm E, its polynomial is a + rᵀz + zᵀQz. Let G project the goals onto the floor basis after subtracting the forecast centroid for pairs or the mean goal for triples. Put P = I ⊗ (GᵀG). With m commands and n goals, mn RMS² ≥ 4zᵀPz. For positive definite M = λI − Q + ηP, the penalized minimum margin is at most U = a + λE + rᵀM⁻¹r/4. Thus nonnegative margins require RMS ≥ √[4 max(0, −U − 1e-7)/(mnη)]. The search checks 45 penalties η from 1e-4 to 1e7 in quarter decades. For each it bisects λ for 35 steps, adds 1e-8 and checks positive definiteness by Cholesky before retaining the largest valid bound.

The independent checker uses explicit Helmert bases, stacked decoder maps and direct linear solves to verify the selected penalty and multiplier. It uses a singular value cutoff of 1e-8 only for the exact exclusion. It evaluates saved forecasts directly on the original crops and computes squared costs for every goal. Completion comparisons allow 1e-7, RMS lower bounds 1e-9 and saved witness quantities 1e-10. All checks use float64. The bounds are numerical, without interval arithmetic.

## Data files

* [results/sweep.csv](results/sweep.csv) records layout source, training seed, group and goal counts `m,n`, lower bound, selected `eta,lam,U` and measured `rms,margin,slack,residual` for the two searches. The second set has a `joint_` prefix. The residual is the largest geometry error.
* [results/witnesses.npz](results/witnesses.npz) stores two float64 arrays `labels` and `winners`, each 287 × 200. Consume the next `m` rows for each CSV case in order, with commands sorted by action index. All singleton rows come from the panel.
* [check007](check007) and [check006](check006) contain independently measured `controls.csv` and threshold counts with layout and fit support in `counts.csv`. In the control tables `labels_margin` refers to the original floor-only control, `margin` to the RMS search and `joint_margin` to the winner search. `exact_upper` is the exact-tie exclusion. `worst_mean_error` and `worst_residual` take the maximum across both saved tables.

For valid/007 the largest achieved RMS was 0.013868 rounded upward for labels and 0.021909 for joint winners. The smallest joint signed gap exceeded 4.98e-7. The largest absolute mean cost error was below 1.60e-14. At RMS 0.01 the four open joint cases, as (source, seed), are (65, 1006), (117, 1001), (147, 1012) and (168, 1001). Only (117, 1001) also remained open for labels alone.
