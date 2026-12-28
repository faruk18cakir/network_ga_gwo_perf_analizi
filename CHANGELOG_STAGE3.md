# Project change log

## Stage 3 — GA and experiment validation

- Added the GA multipath optimizer using a simplex-constrained chromosome.
- Included Equal Split and Dijkstra incumbent solutions in the initial
  population.
- Added 10 Gbps baseline and 75 Gbps stress experiments with paired traffic
  matrices.
- Added per-matrix results, convergence traces, plots and paired statistical
  comparisons.

## Stage 4 — GWO and comparison

- Added GWO using the same chromosome, candidate paths, M/M/1 objective and
  link-stability constraints as GA.
- Added GWO per-matrix and convergence outputs for the baseline and 75 Gbps
  scenarios.
- Added convergence analysis that normalizes GA `generation` and GWO
  `iteration` into a common axis.
- Added paired Wilcoxon tests for continuous metrics, exact binomial tests for
  paired feasibility discordances, and Benjamini-Hochberg adjusted p-values.

## Review and corrective changes (2026-12-15)

- Added `capacity_gbps` to topology edges. Previously the topology loader only
  exposed `capacity_bps`, while QoS/GA/GWO read `capacity_gbps` and silently
  fell back to the default 10 Gbps. The supplied dataset is uniformly 10 Gbps,
  so archived results are numerically unchanged; heterogeneous capacity
  topologies now use their actual configured values.
- Added finite-value and duplicate-physical-link validation to topology input.
- Added default use of topology `loss_probability`, while preserving explicit
  per-direction loss-rate overrides.
- Strengthened candidate-path validation for OD coverage, path ordering, and
  common K. This makes the `candidate_paths[0]` = Dijkstra-seed assumption
  explicit and testable.
- Added validation for malformed traffic matrices.
- Changed experiment output paths to resolve from the project root rather
  than the process working directory.
- Removed a redundant second GWO population evaluation after elitist
  replacement. The archived individual's previously computed fitness,
  feasibility, delay and link loads are reused. This reduces runtime without
  changing the selected population or optimization trajectory.
- Added regression tests for capacity units, topology loss defaults and
  overrides, traffic-matrix validation, and GWO evaluation count.
- Unit tests after review: 30 passed.

## Interpretation cautions

- The 10 Gbps capacity is a modelling assumption, not a measured historical
  NSFNET property.
- The 75 Gbps aggregate offered-load experiment is a researcher-defined stress
  scenario.
- Existing runtime CSVs were generated before the GWO redundant-evaluation
  optimization and must be regenerated before comparing GA/GWO runtimes.
- The supplied topology has zero loss probabilities; its goodput and loss
  results are zero-loss model outputs, not measured network results.
- Jitter is not implemented.


## Corrective review (2026-12-24)

- Candidate path index 0 is now the exact `networkx.dijkstra_path` result for
  every ordered OD pair, including tied shortest-path cases. The validator
  explicitly checks both nondecreasing path length and exact Dijkstra identity.
- Queue instability no longer fabricates a 100% packet-loss probability.
  Path loss is computed from configured link-loss probabilities even when a
  queue is unstable; delay remains infinite and feasibility is false.
- Goodput is `NaN` for unstable networks because no finite-buffer overflow/drop
  model exists. Zero-allocation alternative paths are skipped to prevent
  `0 * inf` from creating `NaN` in demand-delay calculations.
- Multi-seed summaries now include overall, seed-level and per-traffic-matrix
  aggregation. The matrix-specific derived optimizer seed is no longer used as
  a grouping key that produced one-row pseudo-summaries.
- Load-sensitivity runtime now includes Dijkstra path calculation and reports
  a common routing-decision measurement scope.
- Corrected result files are isolated under `results/corrected/`; historical
  result CSVs are preserved.
- Added regression tests for tied Dijkstra path selection, unstable queue /
  packet-loss semantics, undefined overloaded goodput, zero-fraction paths,
  hierarchical multi-seed aggregation, and malformed traffic matrices.
- Re-ran the corrected 75 Gbps GA/GWO convergence experiment (200 matrices per
  traffic model and optimizer) and independently validated final-generation
  metrics. Added paired Wilcoxon, rank-biserial and bootstrap interval outputs.
- Unit tests after corrective review: 36 passed.

## Final corrected run and analysis (2026-12-24)

- Revalidated the latest uploaded archive `QoS_Multipath_Optimization_Corrected(1).zip`.
- Verified all 8,000 corrected load-sensitivity records and all 20,000 five-seed
  GA/GWO optimizer records. Raw keys are unique and all expected model/load/
  matrix/algorithm/seed combinations are present.
- Independently recomputed the load-sensitivity summary and all three
  multi-seed aggregation levels from raw CSVs; no summary mismatches were found.
- Added `scripts/analyze_multi_seed_robustness.py`, which treats the traffic
  matrix as the inferential unit, pairs GA/GWO by matrix and seed, evaluates
  continuous metrics on common-feasible seed pairs, and reports matrix-level
  Wilcoxon tests, sign tests, rank-biserial effects, 5,000-resample bootstrap
  confidence intervals and Benjamini-Hochberg adjusted p-values.
- Added matrix-clustered multi-seed statistical outputs and Uniform/Gravity
  robustness plots under `results/corrected/multi_seed_robustness/
  statistical_analysis/`.
- Regenerated the 280 load-sensitivity statistical comparisons and plots.
- Added four statistical-analysis regression tests; the full suite now passes
  40 tests. `python -m compileall -q src scripts tests` also passes.
- Removed the stale 1,900-row load-sensitivity progress checkpoint from the
  final package; the full 8,000-row result is authoritative.
- Updated README, result documentation and the final run-status report.

### Current interpretation

- GWO is more reliable at 100 Gbps in the tested synthetic traffic scenarios.
- Delay performance at 100 Gbps depends on traffic model: GWO is better on
  Uniform traffic, while GA can achieve lower delay on common-feasible
  Gravity cases. GWO retains higher feasibility and lower maximum utilization.
- At 75 Gbps, many GA/GWO matrix-level results are tied. Small average or
  rank-based differences must not be inflated into a blanket superiority claim.
- Packet loss is zero in the configured topology; goodput does not distinguish
  algorithms under the present assumptions.
- Remaining work is primarily academic: primary-source literature, parameter
  justification/sensitivity, limitations, discussion and final report writing.
