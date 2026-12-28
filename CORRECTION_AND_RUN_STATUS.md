# Corrective implementation and verified run status

Date: 2026-12-24

This package is the corrected working copy based on the latest uploaded
`QoS_Multipath_Optimization_Corrected(1).zip`. Historical outputs remain under
`results/`; corrected outputs are isolated under `results/corrected/`.

## Code corrections and cleanup

1. Candidate path index 0 is the exact `networkx.dijkstra_path` result for
   every ordered OD pair, including ties between shortest paths.
2. Queue instability is treated as an M/M/1 feasibility failure; it is not
   converted into an artificial 100% packet-loss assumption.
3. Packet loss is derived only from explicit link-loss probabilities.
   Goodput is undefined (`NaN`) for unstable allocations because this model
   has no finite-buffer overflow/drop model.
4. Zero-allocation paths are excluded from weighted-delay accumulation to
   prevent `0 * inf` numerical contamination.
5. Traffic-matrix validation rejects non-finite/negative values, invalid
   dimensions/labels and non-zero diagonal values.
6. Multi-seed summaries aggregate the five optimizer seeds at the correct
   matrix/seed hierarchy and provide overall, seed-level and per-matrix files.
7. Load-sensitivity timing uses the same declared method boundary. Dijkstra
   route computation is included; GA/GWO include their full optimizer call.
8. GA/GWO parameter settings are explicit in experiment scripts and metadata.
9. The GA/GWO clip-and-normalize operator is described accurately as a simplex
   feasibility repair, not a Euclidean projection.
10. A duplicated `PACKET_SIZE_BYTES` assignment was removed.

## Completed corrected experiments

| Experiment | Verified records | Status |
|---|---:|---|
| 75 Gbps GA/GWO convergence | 200 Uniform + 200 Gravity matrices per optimizer; 41 trace points each | Complete |
| 10-100 Gbps load sensitivity | 8,000 / 8,000 method records | Complete |
| Five-seed GA/GWO robustness | 20,000 / 20,000 optimizer runs | Complete |
| Load-sensitivity paired statistical tests | 280 comparisons | Complete |
| Matrix-clustered multi-seed paired statistical tests | 50 comparisons | Complete |

The load-sensitivity and multi-seed aggregate files were independently
recomputed from their raw CSVs. All summary values matched at numeric
precision. No duplicate run keys were detected. All expected model/load/
algorithm/matrix/seed combinations were present.

## Validation

- `python -m pytest -q`: 40 tests passed.
- `python -m compileall -q src scripts tests`: passed.
- Topology: 14 nodes, 22 physical links, 44 directed arcs.
- Candidate path validation: 0 Dijkstra-first mismatches across 182 OD pairs.
- Load sensitivity: 8,000 unique rows.
- Multi-seed robustness: 20,000 unique rows, five paired seed indices per
  traffic matrix and algorithm.
- Multi-seed analysis script generated 50 matrix-clustered comparisons and
  applied Benjamini-Hochberg correction by metric.

## Important result interpretation

- At 10-50 Gbps, GA/GWO generally retain the Dijkstra incumbent, so they do
  not provide an observable delay improvement in these scenarios.
- At 75 Gbps, GA/GWO are 100% feasible for both traffic models. GWO's mean
  delay and maximum-utilization advantages are small and concentrated in a
  minority of matrices; most per-matrix outcomes are tied.
- At 100 Gbps, GWO is more reliable in feasibility. The delay trade-off is
  traffic-model dependent: GA can achieve lower delay on jointly feasible
  Gravity cases, while GWO retains higher feasibility and lower maximum
  utilization.
- Packet loss is zero on all current runs because configured link-loss
  probabilities are zero. Goodput equals offered load for feasible runs and
  is undefined for unstable runs. Neither metric distinguishes the methods
  under this model.

## New multi-seed analysis

Run after the five-seed experiment:

```bash
python scripts/analyze_multi_seed_robustness.py
```

The script treats the traffic matrix as the inferential unit. It pairs GA and
GWO within matrix and seed, averages paired seed differences within each
matrix, uses Wilcoxon signed-rank tests across matrix-level units, computes
matrix-cluster bootstrap confidence intervals for mean differences and
applies Benjamini-Hochberg correction by metric.

Outputs are written to:

`results/corrected/multi_seed_robustness/statistical_analysis/`

## Remaining project work

The main coding and experiment-generation stages are complete. The remaining
work is primarily academic:

1. Verify and expand the primary-source literature review and topology/K=3
   justification.
2. Explain the fixed GA/GWO hyperparameters; add a bounded sensitivity or
   ablation experiment if project scope permits.
3. Discuss assumptions and limitations: uniform 10 Gbps capacities,
   synthetic traffic, M/M/1 queues, fixed 1500-byte packets, K=3 paths,
   zero configured packet loss and no finite buffers/jitter/packet-level
   validation.
4. Prepare the final Results, Discussion, Limitations and Conclusion sections.

The full interpretation is in `EXPERIMENTAL_RESULTS_REVIEW_2026-12-24.md`.
