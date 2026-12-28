# Corrected experiment results (2026-12-24)

All outputs in this folder were generated with the corrected code. Historical
outputs remain in the parent `results/` directory and must not be combined
with these corrected outputs for inferential comparisons.

## Completed corrected outputs

### 75 Gbps GA/GWO convergence

Completed for 200 Uniform and 200 Gravity matrices per optimizer. Each
optimizer trace contains 41 points (generation/iteration 0 through 40).

| Traffic model | GA mean delay (ms) | GWO mean delay (ms) | GA mean max utilization | GWO mean max utilization |
|---|---:|---:|---:|---:|
| Uniform | 13.970517 | 13.938494 | 0.934349 | 0.932994 |
| Gravity | 9.260875 | 9.237969 | 0.844074 | 0.838963 |

Both optimizers produced 200/200 feasible final allocations in both traffic
models. These are one-seed-per-matrix convergence experiments; the five-seed
robustness experiment is reported separately.

### 10-100 Gbps load sensitivity

The final per-matrix file contains exactly 8,000 unique method records:
200 matrices x 2 traffic models x 5 loads x 4 methods. All 40 condition/
algorithm summaries were independently recomputed from the raw CSV and
matched.

| Load | Traffic | Equal Split | Dijkstra | GA | GWO |
|---:|---|---:|---:|---:|---:|
| 10 | Uniform | 200/200 | 200/200 | 200/200 | 200/200 |
| 10 | Gravity | 200/200 | 200/200 | 200/200 | 200/200 |
| 25 | Uniform | 200/200 | 200/200 | 200/200 | 200/200 |
| 25 | Gravity | 200/200 | 200/200 | 200/200 | 200/200 |
| 50 | Uniform | 200/200 | 200/200 | 200/200 | 200/200 |
| 50 | Gravity | 200/200 | 200/200 | 200/200 | 200/200 |
| 75 | Uniform | 50/200 | 188/200 | 200/200 | 200/200 |
| 75 | Gravity | 87/200 | 188/200 | 200/200 | 200/200 |
| 100 | Uniform | 0/200 | 0/200 | 121/200 | 200/200 |
| 100 | Gravity | 0/200 | 28/200 | 191/200 | 200/200 |

The paired statistical analysis contains 280 comparisons across the planned
algorithm-pair / metric / load / traffic-model family. Continuous delay and
utilization comparisons use common feasible matrices only.

### Five-seed GA/GWO robustness

Completed: 20,000 optimizer runs (200 matrices x 2 traffic models x 5 loads x
5 optimizer seeds x 2 algorithms). The raw records and all three aggregation
levels are present:

- `multi_seed_per_matrix.csv`: raw optimizer-run results.
- `multi_seed_summary.csv`: overall condition summaries.
- `multi_seed_seed_summary.csv`: summaries by optimizer-seed replicate.
- `multi_seed_per_matrix_aggregate.csv`: five-seed aggregates per matrix.

GA/GWO are paired by the same matrix and seed index. At 10-75 Gbps, both
algorithms were feasible in all 1,000 runs for each condition. At 100 Gbps,
GA feasibility was 65.6% in Uniform and 96.4% in Gravity; GWO was 100% for
both models.

The overall `std_delay_feasible_only_ms` in the run summary mixes
between-matrix variation with optimizer-seed variation. For seed robustness,
use `statistical_analysis/multi_seed_seed_stability_summary.csv`, which first
calculates within-matrix seed variability.

### Matrix-clustered multi-seed inference

Run:

```bash
python scripts/analyze_multi_seed_robustness.py
```

This script treats the 200 traffic matrices as the inferential units. It pairs
GA/GWO within matrix and seed, averages paired seed differences within each
matrix, evaluates delay/utilization only on common-feasible seed pairs, tests
matrix-level paired differences, computes 5,000-resample matrix bootstrap
95% confidence intervals and applies Benjamini-Hochberg correction by metric.

It produces 50 paired comparisons in
`multi_seed_paired_statistical_tests.csv`, a seed variability table and two
traffic-model figures.

Interpretation caveat: Wilcoxon signed-rank p-values and bootstrap confidence
intervals address different aspects of the difference distribution. At
75 Gbps many matrix-level outcomes are exactly tied; report both effect sizes
and uncertainty rather than presenting a blanket GWO superiority claim.

## Metric semantics

The supplied topology has zero configured link-loss probabilities. Thus
packet loss is zero, and goodput equals offered traffic for feasible runs.
Goodput is `NaN` for unstable M/M/1 allocations because no finite-buffer
overflow model is implemented. Neither metric distinguishes algorithms in
this experiment. Jitter is not implemented.

## Validation

- `python -m pytest -q`: 40 passed.
- `python -m compileall -q src scripts tests`: passed.
- 14 nodes, 22 physical links, 44 directed arcs.
- 0 candidate-path/Dijkstra first-path mismatches across 182 OD pairs.
- Load-sensitivity and multi-seed aggregate summaries match independent
  recomputation from their raw CSVs.

See the root `EXPERIMENTAL_RESULTS_REVIEW_2026-12-24.md` for a detailed
interpretation and remaining academic work.
