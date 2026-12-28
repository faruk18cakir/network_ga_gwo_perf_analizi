# QoS-Based Multipath Routing Optimization on NSFNET

## 1. Research objective

This project studies QoS-aware multipath traffic allocation on a 14-node,
22-physical-link NSFNET-derived topology. It compares four routing/allocation
methods:

1. **Equal Split**: distributes each OD demand equally over its K candidate paths.
2. **Dijkstra**: sends each OD demand over one minimum-distance path.
3. **Genetic Algorithm (GA)**: jointly optimizes path-splitting fractions.
4. **Grey Wolf Optimizer (GWO)**: optimizes the same allocation problem.

The single optimization objective is to minimize offered-traffic-weighted
mean end-to-end delay subject to directed-link M/M/1 stability constraints.
Feasibility is reported separately from delay. Packet loss, goodput,
utilization and runtime are evaluation metrics, not additional terms in the
optimization objective.

## 2. Topology and modelling assumptions

### Topology

The topology is based on the 14-node / 22-physical-link NSFNET-derived layout
reported in Sartzetakis & Varvarigos (2023). The A-N labels in
`data/nsfnet_links.csv` are local identifiers assigned by this project. Every
physical connection is represented in both directions, yielding 44 directed
arcs. This bidirectional representation is a modelling assumption, not a
claim about historical operational directionality.

Every link is assigned a capacity of 10 Gbps in the supplied CSV. This is a
uniform experimental scenario, not a measured historical NSFNET capacity.
Fibre propagation speed is approximated as 2.0 x 10^8 m/s, giving
`propagation_delay_ms = length_km / 200`.

### Queueing model and objective

The analytical model is M/M/1 with a fixed packet size of 1500 bytes:

    lambda_e = x_e * 10^9 / (1500 * 8)       packets/s
    mu_e     = C_e * 10^9 / (1500 * 8)       packets/s
    W_e      = 1 / (mu_e - lambda_e)         seconds, if lambda_e < mu_e
    D_e      = propagation_delay_e + 1000 * W_e  milliseconds

A network allocation is feasible only when every directed arc satisfies
`x_e < C_e`. The objective is the offered-traffic-weighted average of path
delays over active OD demands. The model assumes Poisson arrivals, exponential
service times, one queue/server per directed arc and fixed packet size. It is
an analytical model, not packet-level simulation.

### Packet loss and goodput semantics

Packet loss is derived only from the explicit per-link
`loss_probability` values (or explicit per-direction overrides), with
independent per-link loss events assumed when composing path-loss probability.
An unstable
M/M/1 queue (`lambda >= mu`) means that no finite stationary mean delay exists.
It does **not** imply that every packet is lost. Therefore:

- An unstable path has infinite/undefined delay and makes the allocation infeasible.
- Its loss probability is still calculated from configured link-loss values.
- The current model has no finite-buffer overflow/drop model.
- Network goodput is consequently reported as `NaN` for unstable allocations,
  rather than being inferred from an unsupported overload-loss assumption.

The supplied topology uses zero link-loss probabilities, so packet-loss
values in feasible runs are zero. These are model outputs, not measured packet
loss. Jitter is not implemented and must not be reported.

## 3. Traffic matrices and candidate paths

- Traffic models: `uniform` and `gravity`.
- 200 synthetic matrices per model and load in the full experiments.
- Uniform seed: 42; Gravity seed: 10042.
- Each matrix is normalized to the selected aggregate offered load.
- **Uniform** uses independent random OD weights in [0.5, 1.5], then normalizes
the total; it does not assign exactly equal demand to every OD pair.
- **Gravity** uses random origin production and destination attraction weights,
  divided by shortest physical distance raised to beta = 1.0.
- K = 3 loop-free candidate paths per ordered OD pair.

A critical path-ordering invariant is now enforced: candidate path index 0 is
the exact path returned by `networkx.dijkstra_path` for that OD pair, including
when multiple paths have equal physical length. The remaining paths are the
next shortest simple paths. This makes the GA/GWO Dijkstra incumbent and the
standalone Dijkstra baseline consistent.

## 4. Optimization algorithms

### GA

Each chromosome stores a K-dimensional path-allocation vector for each active
OD demand. A clip-and-normalize repair enforces the probability-simplex
constraints: fractions are non-negative and sum to one. This is a feasible
simplex repair, not the Euclidean projection onto a simplex. The initial
population includes Equal Split and Dijkstra allocations. Defaults: population
30, 40 generations, crossover rate 0.90, mutation rate 0.10, Gaussian mutation
sigma 0.15, elitism 2.

### GWO

Each wolf uses the same representation, delay objective and link-stability
constraints as GA. The initial population also includes Equal Split and
Dijkstra allocations. Defaults: population 30 and 40 iterations. An elitist
best-so-far archive retains the best incumbent.

## 5. Reproducible experiments

Create an environment and install dependencies:

    python -m venv .venv
    # Windows PowerShell: .\.venv\Scripts\Activate.ps1
    # macOS/Linux: source .venv/bin/activate
    python -m pip install --upgrade pip
    pip install -r requirements.txt

Run tests:

    python -m pytest -q

Run the full 10-100 Gbps paired load-sensitivity experiment (8,000 method
runs: 200 matrices x 2 traffic models x 5 loads x 4 methods):

    python scripts/run_load_sensitivity.py

Run the paired load-sensitivity statistical analysis after the experiment:

    python scripts/analyze_load_sensitivity_statistics.py

Run the 75 Gbps GA convergence experiment:

    python scripts/run_75gbps_ga_convergence.py

Run the 75 Gbps GWO convergence experiment:

    python scripts/run_75gbps_gwo_validation.py

Analyze and plot the paired convergence traces:

    python scripts/analyze_75gbps_convergence.py

Run the full GA/GWO five-seed robustness experiment (20,000 optimizer runs).
Progress is checkpointed every 25 matrices:

    python scripts/run_multi_seed_robustness.py

Run the matrix-clustered multi-seed statistical analysis after the robustness
experiment:

    python scripts/analyze_multi_seed_robustness.py

The corrected scripts write to `results/corrected/` so historical outputs are
preserved. Do not combine old `results/` CSVs with corrected result files in a
single statistical comparison. New results should be accompanied by the
metadata JSON created by each experiment.

## 6. Statistical interpretation

- Report feasibility ratios alongside delay results.
- Compare delay/utilization only on paired matrices where both compared
  algorithms are feasible.
- Goodput is defined only for stable runs under the current analytical model.
- Runtime comparisons from the corrected load-sensitivity experiment use
  one scope: from method invocation until the routing allocation is ready.
  Dijkstra path computation is included; GA/GWO include their complete search.
- For multi-seed results, distinguish the five optimizer-seed replicates from
  the 200 underlying traffic matrices. The five seeds reuse each traffic
  matrix and must not be treated as five independent traffic matrices.
- The multi-seed analysis pairs GA/GWO by matrix and seed, averages paired
  differences within each matrix, then performs inference across the 200
  matrix-level units. Delay/utilization are conditional on both methods being
  feasible.
- Report effect sizes and uncertainty alongside p-values. The load-sensitivity
  and multi-seed scripts apply Benjamini-Hochberg adjustment to their planned
  paired-comparison families. The multi-seed script also reports a matrix-level
  bootstrap confidence interval for the mean paired difference.

## 7. Current limitations

- The topology is an NSFNET-derived analytical model with researcher-assigned
  labels and a bidirectional-link assumption.
- Uniform 10 Gbps capacity is a scenario assumption, not historical link data.
- M/M/1 is a queueing approximation; no packet-level simulator is used.
- The topology has zero configured link-loss probabilities. Non-zero loss
  scenarios need separately justified assumptions or measurements.
- No finite buffer, overflow-drop, jitter, bursty-arrival, heterogeneous
  packet-size, dynamic-failure or Mininet/iperf3 validation is implemented.
- The traffic matrices are synthetic and should not be presented as measured
  operator traffic.
- The 75-100 Gbps settings are researcher-defined stress scenarios and should
  not be generalized to real network operation without calibration.

## 8. Research references

- Sartzetakis, I. & Varvarigos, E. (2023). *Network Tomography with Partial
  Topology Knowledge and Dynamic Routing*. Journal of Network and Systems
  Management, 31, 73. https://doi.org/10.1007/s10922-023-09763-y
- Chen et al. (2024). *Dynamic routing optimization in software-defined
  networking based on a metaheuristic algorithm*. Journal of Cloud Computing,
  13, 41. https://doi.org/10.1186/s13677-024-00603-1


## 9. Verified experiment status (2026-12-24)

The current corrected result set contains:

- 8,000/8,000 load-sensitivity method records.
- 20,000/20,000 GA/GWO optimizer runs across five optimizer seeds.
- A completed 75 Gbps GA/GWO convergence rerun: 200 Uniform and 200 Gravity
  matrices per optimizer, with 41 trace points per matrix.
- 280 load-sensitivity paired statistical comparisons.
- 50 matrix-clustered multi-seed paired statistical comparisons.
- 40 passing tests and successful `compileall` validation.

The results and their interpretation are documented in
`EXPERIMENTAL_RESULTS_REVIEW_2026-12-24.md`. The file
`CORRECTION_AND_RUN_STATUS.md` records the current run status. Historical
outputs remain under `results/`; corrected outputs are under
`results/corrected/`.

Key interpretation: at 10-50 Gbps, GA/GWO generally retain the Dijkstra
incumbent and do not improve delay. At 75 Gbps both metaheuristics maintain
100% feasibility and GWO shows small, matrix-dependent improvements. At
100 Gbps, GWO is more reliable in feasibility; delay trade-offs depend on the
traffic model. Packet loss is zero in the current topology and therefore does
not distinguish algorithms.
