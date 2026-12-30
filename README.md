# When Different Actions Should Look the Same

[Read the paper (PDF)](paper/main.pdf) · [Editable LaTeX](paper/main.tex) · [Source checks](paper/SOURCES.md) · [Run the audit](#try-the-audit)

Two commands leave a robot still, at predicted costs 1 and 7. Moving costs 3. Delete the cheaper hold and the robot moves, even though it can still stay put. This study asks when such changes matter to task success.

**Research status**  
This is an AI-led research record. It has never been submitted to ICLR or UniWorld. The anonymous ICLR 2027 template automatically prints review text. That text has no bearing on the status of this work. See the disclosure on page 9 and the [UniWorld authorship requirement](https://uniworld-ai.github.io/). This public repository identifies its owner. The manuscript omits identifying author information.

## Findings

On shared, unseen Dash layouts we compared a fixed rule that prefers steps over equivalent dashes. The table counts trials from eight validation-matched FiLM pairs. A rescue turns a miss into a hit. A loss turns a hit into a miss.

| Training | Full-menu hits | Rescues | Losses | Changes | Net hits |
|---|---:|---:|---:|---:|---:|
| Stopped gradient | 2,339 / 6,640 | 261 | 157 | 418 | +104 |
| Command recovery | 2,275 / 6,640 | 679 | 133 | 812 | +546 |

The difference in change rates was 5.93 percentage points. Six pairs showed more changes under recovery and two showed fewer. Preferring dashes instead cost 188 and 105 hits on balance. The second predictor family was near ceiling. Matching selected different seeds, so these counts describe the fitted controllers and do not establish a causal training effect.

The grid experiment distinguishes exact ties from approximate agreement. Of 1,536 layout–fit pairs, 1,130 passed controls. Among them 131 numerically excluded exact ties with correct labels, 513 admitted a solution and 486 remained unresolved. At RMS cost spread 0.01, 130 of those 131 exclusions had label witnesses and 127 had joint label and winner witnesses. Navigation tests of learned imitation and robustness failed their joint criteria.

## Try the audit

With NumPy installed, run this example from the repository root.

```python
from audit import audit, from_traces

tree = {
    "scores": [1, 7, 3],
    "groups": from_traces(["hold", "hold", "right"]),
    "keep": [False, True, True],
    "children": [False, True],
}
result = audit(tree)
assert (result["full"], result["fixed"], result["pooled"]) == (False, True, True)
assert result["removals_to_flip"] == 1
```

In real data replace the names with complete, hashable physical histories including observations, duration, rewards, termination, next menu and controller memory. Compute command costs on the full menu after lookahead. Group IDs give tie priority. Supply one child per group, either another scored node or a boolean for terminal success. The optional boolean `keep` mask must leave each group represented. Without a mask the fixed rule keeps the first member per group. The audit evaluates a supplied mask, so the caller is responsible for using the same goal-independent rule across tasks. Use `ordinal=True` with strict costs and SciPy for the rank extension.

## Reproduce the results

Python 3.12 was used for the checks. The core audit needs NumPy. The numerical checks also use SciPy, and redrawing figures needs Matplotlib. The optional network replay used PyTorch 2.8.0 on CPU. Run from a clean checkout before rebuilding the PDF. Numerical checks rely on assertions, so keep Python optimization disabled.

```sh
python -m pip install -r requirements.txt
python -B -m unittest discover -s audit
python -B verify.py
```

The verifier checks recorded file hashes, the finite-tree tests, counts and uncertainty calculations, grid certificates, winner witnesses, both tolerance panels and the frozen Dash experiments. For a full network replay with PyTorch installed use `python -B verify.py --networks`. The numerical tests run offline. The initial environment installation may need a package index.

| Evidence | Contents and limits |
|---|---|
| [Boxoban](evidence/boxoban/tolerance/README.md) | Frozen inputs, controls, solver settings, upper bounds, RMS limits, and direct witness verification for 208 and 131 cases. [Choice checks](evidence/boxoban/winners/verify_choices.py) count stable decisions. |
| [Navigation](evidence/navigation/results.csv) | Paired counts by head and start. [Imitation](evidence/navigation/imitation.csv) and rank data support the supplemental checks. The original LeWM training cache and backbone are excluded. |
| [Previous Dash panels](evidence/dash) | Per-fit metrics, transfer counts and physical trajectories on the two earlier three-command panels. |
| [Shared-layout comparison](evidence/matched/README.md) | Local plan, validation matches, 48 frozen networks, rankings, test trajectories, uncertainty and replay. [Sensitivity](evidence/matched/sensitivity.py) explores other matching thresholds after the primary analysis. |
| [Historical recount](evidence/recount.py) | Recomputes earlier aggregate comparisons from these saved records. Full training and new environments would be separate replications. |

## Build the paper

The PDF has eight main pages, two disclosure and reference pages, and six appendix pages. Run the following with a LaTeX distribution containing latexmk, pdfLaTeX, BibTeX and the standard math and graphics packages.

```sh
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The included figures are ready to compile. Regenerate them with `python figures/draw.py`, `python figures/paths.py` and `python figures/starts.py` from the paper directory. A rebuilt PDF may carry a different timestamp. [Build notes](paper/BUILD.md) describe checks on the released copy.

## Sources and reuse

The unchanged style, bibliography style and bundled LaTeX support files come from the [ICLR 2027 kit](https://media.iclr.cc/Conferences/ICLR2027/iclr-2027-style-files.zip). Third-party files retain their respective terms. The Boxoban evidence includes derived board tensors and computed targets from [Boxoban levels](https://github.com/google-deepmind/boxoban-levels/tree/78011d8c86ad423bfb2e1005012393b4c3c24409) by Guez and colleagues. See the [dataset notice](evidence/boxoban/NOTICE.md) and [license](evidence/boxoban/LICENSE-boxoban.txt). The [source notes](paper/SOURCES.md) give the checkpoint and dataset revisions. No general license has been assigned to the original project materials.
