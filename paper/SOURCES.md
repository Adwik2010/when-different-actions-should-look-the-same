# What the cited sources establish

The 16 keys below identify the exact editions used. Section and equation numbers refer to the linked texts. The comparisons describe the authors' reported findings and the limits of applying them to this study. They do not establish priority or independently reproduce earlier results.

## Closest comparisons

- `lei` — [Lei, arXiv 2612.32755v1](https://arxiv.org/html/2612.32755v1), §§4.2–4.3, 5.1, 5.3 and Appendices F.4–F.5, F.7. In TwoRoom, commands outside the bounds can clip to identical inputs to the simulator. Scoring clipped commands improved ranking in fixed pools. Averaging elites before clipping could break equivalence. Clipped reranking gave no clear success gain. Equivalence fine-tuning lowered 50-step success by 3.52 and 2.19 percentage points against the corresponding controls. Only the first interval excluded zero. This study examines in-bounds collisions and the effect of deleting representatives. [The arXiv record](https://arxiv.org/abs/2612.32755v1) reports ICLR 2027 acceptance in the author comments. The bibliography cites the December 2026 text.
- `qiu` — [Qiu et al., AD-WM, arXiv 2609.30264v2](https://arxiv.org/html/2609.30264v2), Fig. 2, §§III-C–D, Eqs. (3)–(4), §IV-C and Table II. Training targets learned action embeddings. Gradients pass through predicted successors, and both recovery heads are removed for planning. Panel B already varies the inverse head's inputs while the normalized objective still uses predicted endpoints. The authors report control gains over a matched baseline. Recovering issued commands here tests a different requirement.
- `seo` — [Seo et al., ACID, arXiv 2607.02403v2](https://arxiv.org/html/2607.02403v2), §§3.2–3.3, Eq. (7), Algorithm 1 and Table 4. ACID uses per-step inverse errors during planning and adapts their weight using the spread of candidate costs each iteration. The fixed first-command penalties in this study provide no test of that adaptive rule.
- `min` — [Min et al., arXiv 2610.05550v1](https://arxiv.org/html/2610.05550v1), Fig. 1, §§4.1 and 7.1–7.3. Separating the common prediction offset from action-relative responses in a fixed pool distinguishes error magnitude from the benefit of correcting it. Here the mean is computed separately for each physical path.

## Redundancy, abstraction and value

The physical coverage guarantee in this study follows from exact grouping and keeping at least one member of every group. Prior work uses several different criteria.

| Key and source | What to check |
|---|---|
| `baram` · [Baram et al., UAI 2021](https://proceedings.mlr.press/v161/baram21a/baram21a.pdf#page=4) | Definition 2 and Proposition 2 on p. 379 relate transition entropy in deterministic systems to policy mass on actions sharing a successor. |
| `zhong` · [Zhong et al., AAAI 2024](https://ojs.aaai.org/index.php/AAAI/article/download/29652/31109#page=4) | Eqs. (4)–(5) and the paragraph before Lemma 1 choose one representative from each group formed with a similarity threshold. |
| `wang` · [Wang et al., Algorithms 2024](https://doi.org/10.3390/a17020060) | §4.2, Eqs. (8)–(9), combines behavioral aggregation with removal of actions that always return to the same state. This study retains the hold option. |
| `li` · [Li et al., ISAIM 2006](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/camera-ready-9.pdf#page=4) | Definition 3 and Theorem 2 order abstractions of states by which model, value and policy information they preserve. |
| `grimm` · [Grimm et al., NeurIPS 2020](https://proceedings.neurips.cc/paper_files/paper/2020/file/3bb585ea00014b0e3ebe4c6dd165a358-Paper.pdf#page=3) | Definition 1 compares Bellman updates on specified sets of policies and functions. |
| `proper` · [Grimm et al., NeurIPS 2021](https://proceedings.neurips.cc/paper_files/paper/2021/file/400e5e6a7ce0c754f281525fae75a873-Paper.pdf#page=3) | Definition 1, Eq. (5), requires equality of value functions for a given policy set. Neither definition concerns arbitrary deletion of actions. |
| `vak` · [Vakalis, arXiv 2607.04464v2](https://arxiv.org/html/2607.04464v2) | §§2.1–2.2 and 4.1–4.2 compare observable rollout errors with reward and value proxies. The [record](https://arxiv.org/abs/2607.04464v2) mentions an RLC workshop. The citation identifies the arXiv edition. |

## Data, model and methods

- `guez` — [Boxoban levels, 2018 dataset](https://github.com/google-deepmind/boxoban-levels/tree/78011d8c86ad423bfb2e1005012393b4c3c24409). The README's BibTeX and Description sections identify the 14 contributors and the unfiltered layouts. The [ICML 2019 paper](https://proceedings.mlr.press/v97/guez19a.html) has a different author list. The experiments use board layouts with their own goals and stopping rules.
- `maes` — [Maes et al., LeWorldModel, arXiv 2603.19312v3](https://arxiv.org/html/2603.19312v3), §3, Fig. 4 and Appendix F.1. These describe the visual predictor and planning procedure. The [TwoRoom weights and configuration](https://huggingface.co/quentinll/lewm-tworooms/tree/77adaae0bc31deab21c93740d1f8bb947cd0bdec) and [trajectory archive](https://huggingface.co/datasets/quentinll/lewm-tworooms/tree/6903a2de048b13819d812da0b4dd661290bc01e4) have separate revisions. This study adds its own fitted heads and candidate menus.
- `film` — [Perez et al., AAAI 2018](https://doi.org/10.1609/aaai.v32i1.11671), [author text, Eqs. (1)–(2)](https://arxiv.org/pdf/1709.07871#page=2). FiLM scales and shifts feature maps using parameters determined by a conditioning input. Here that input is a command.
- `zhang` — [Zhang et al., NeurIPS 2018](https://proceedings.neurips.cc/paper/2018/file/d04863f100d59b3eb688a11f95b0ae60-Paper.pdf#page=6), §§3.2–3.3. CROWN supplies precedent for activation bounds and quadratic relaxations. The particular global ReLU inequality, constraint set and margin test are justified in this study.
- `mclennan` — [McLennan, Journal of Economic Theory 2002](https://doi.org/10.1006/jeth.2001.2864), publisher abstract. The random assignment result connects stochastic dominance with utility representations via separation. Only the abstract was available for this check. The manuscript proves the finite rank test directly.

## Bibliographic checks

Publisher records supply the venue, year and author order where available. The [FiLM record](https://api.crossref.org/works/10.1609/aaai.v32i1.11671) and [No Prior Mask record](https://api.crossref.org/works/10.1609/aaai.v38i15.29652) identify the published AAAI articles. DBLP confirms the [ISAIM venue and year](https://dblp.org/rec/conf/isaim/LiWL06.html) and supplies page ranges for [Perez et al.](https://dblp.org/rec/conf/aaai/PerezSVDC18.html) and [Zhang et al.](https://dblp.org/rec/conf/nips/ZhangWCHD18.html).
