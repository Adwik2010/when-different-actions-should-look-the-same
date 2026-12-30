# Boxoban data notice

The inputs in `fresh` and `winners` include data derived from [Boxoban levels](https://github.com/google-deepmind/boxoban-levels/tree/78011d8c86ad423bfb2e1005012393b4c3c24409), DeepMind, 2018, by Arthur Guez and colleagues. See the upstream [citation](https://github.com/google-deepmind/boxoban-levels#citation) and included [Apache License 2.0](LICENSE-boxoban.txt).

We selected unfiltered validation layouts, converted walls, player and crates to occupancy tensors, enumerated reachable goals and added simulated transitions, fitted predictions and decoder parameters. These experiments use different tasks and stopping conditions from puzzle solving. The derived arrays are modified research data. Upstream authors did not evaluate or endorse the analysis.
