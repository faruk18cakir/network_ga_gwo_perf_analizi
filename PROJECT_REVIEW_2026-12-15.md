> **Historical review (2026-12-15).** This document records an earlier
> project state and is retained for audit history. Its run-status statements
> and recommendations are superseded by `CORRECTION_AND_RUN_STATUS.md` and
> `EXPERIMENTAL_RESULTS_REVIEW_2026-12-24.md`, which describe the current
> corrected code and completed experiments. Do not use this historical file
> as the source of current result counts.

# Technical review report — 2026-12-15

## Scope reviewed

The submitted Stage 3 GA project archive was unpacked and reviewed across the
Python source modules, experiment scripts, unit tests, generated traffic
matrices, result CSVs, convergence traces, statistical outputs, README and
changelog. The original archive included a Windows `.venv`, Python bytecode,
pytest cache, and a duplicated nested project directory; these are excluded
from the cleaned deliverable.

## Findings and corrective actions

### 1. Topology capacity attribute mismatch — corrected

`load_physical_topology()` previously stored link capacity only as
`capacity_bps`, while `calculate_link_qos()`, GA and GWO read
`capacity_gbps`. Those components therefore silently used the 10 Gbps default
instead of the value in the topology CSV. The supplied CSV currently assigns
10 Gbps to every link, so the old result values are numerically unchanged.
The loader now stores both units explicitly, and a regression test checks the
conversion. A future heterogeneous-capacity topology will now be evaluated
using its actual configured capacity.

### 2. Topology input validation — strengthened

The topology loader now rejects non-numeric/non-finite link lengths,
capacities and loss probabilities, missing endpoints, and repeated physical
connections even when the endpoint order is reversed.

### 3. Topology packet-loss field — connected to QoS

The QoS evaluator previously ignored the topology edge's `loss_probability`
field unless a separate override dictionary was passed. It now uses the
per-edge topology value by default; an explicit `(u, v)` override still takes
precedence. All supplied topology loss probabilities are 0.0, so existing
loss and goodput outputs do not change.

### 4. Candidate path ordering assumption — validated

The GA/GWO initial population assumes candidate path index 0 is the shortest
path, which is the Dijkstra incumbent. Candidate-path validation now checks
complete ordered-OD coverage, loop-free valid paths, nondecreasing path
lengths, and a common K value across OD pairs. This prevents a malformed path
set from silently invalidating the baseline seed or chromosome dimensions.

### 5. Traffic matrix input validation — strengthened

Traffic normalization now rejects non-square, negative, non-finite, or
non-positive-total inputs before scaling the matrix.

### 6. GWO redundant objective evaluation — optimized

GWO previously evaluated the new population, inserted the best-so-far archive
in place of the worst wolf, and then evaluated the entire population again.
The second evaluation was redundant: the archived wolf's fitness, feasibility,
delay and link loads were already known. The implementation now updates those
cached values directly. The selected wolves and search trajectory are
unchanged, while one full population evaluation per iteration is removed.

The revised GWO was regression-checked on the first Uniform and Gravity
matrices of the 75 Gbps experiment using the archived random seeds. Its
objective values match the archived pre-optimization values to floating-point
precision, and the independent QoS evaluator returns the same delay.

### 7. Independent QoS cross-check — added

The experiment runners now verify both feasibility and, for feasible
solutions, objective delay against the independent `calculate_qos_metrics()`
result. A mismatch stops the experiment rather than silently saving
inconsistent output.

### 8. Output paths — corrected

The experiment module now resolves `results/` and generated traffic paths
relative to the project root. Running `main.py` from a different shell working
directory will not redirect experiment artifacts elsewhere.

### 9. Project documentation and packaging — updated

The README now documents the topology assumptions, M/M/1 equations, traffic
seeds, candidate-path assumptions, GA/GWO parameters, experiment commands,
interpretation constraints and limitations. A results-directory note explains
which archived timing fields are stale. `.gitignore` and a clean requirements
file were added. The deliverable excludes `.venv`, bytecode and test caches.

## Verification performed

- `python -m pytest -q`: **30 passed**.
- `python -m compileall -q main.py src scripts tests`: passed.
- `python scripts/analyze_convergence.py`: passed; it accepts GA's
  `generation` and GWO's `iteration` column and normalizes both.
- `python scripts/analyze_75gbps_convergence.py`: passed.
- `python scripts/analyze_algorithm_comparison.py`: passed; paired statistical
  output regenerated.
- GWO regression check: archived and revised objective values matched on one
  Uniform and one Gravity 75 Gbps matrix to floating-point precision.

The complete 400-matrix-per-algorithm baseline was not rerun during this code
review because the end-to-end pipeline is long-running. Existing algorithm
quality outputs were retained. GWO timing values from the pre-optimization
revision were cleared from summary/per-matrix outputs and removed from the
archived statistical table; regenerate GWO timing measurements before making
runtime claims.

## Archived experiment findings

### 10 Gbps baseline

All 200 Uniform and 200 Gravity matrices were feasible for Equal Split,
Dijkstra, GA and GWO. At the final convergence step, the mean best delay was
13.811857 ms for Uniform and 9.129768 ms for Gravity. GA and GWO did not improve
the initial best solution in these low-load scenarios; the Dijkstra incumbent
was already competitive. This is not evidence of a meaningful metaheuristic
advantage at 10 Gbps.

### 75 Gbps stress scenario

Feasible matrices out of 200:

| Method | Uniform | Gravity |
|---|---:|---:|
| Equal Split | 50 | 87 |
| Dijkstra | 188 | 188 |
| GA | 200 | 200 |
| GWO | 200 | 200 |

Feasible-only mean delay from the archived summaries:

| Method | Uniform (ms) | Gravity (ms) |
|---|---:|---:|
| Dijkstra | 13.817845 | 9.140370 |
| GA | 13.970485 | 9.261001 |
| GWO | 13.939612 | 9.237965 |

These all-feasible-subset means have different sample sizes for Dijkstra and
for the two optimizers; they are descriptive only. The paired statistical
analysis is the appropriate comparison on shared feasible matrices.

Paired GA-versus-GWO delay differences (GA minus GWO) were 0.030873 ms for
Uniform and 0.023035 ms for Gravity; the corresponding Benjamini-Hochberg
adjusted p-values were 0.010077 and 0.002395. The direction favors GWO, but
the absolute delay differences are small. The algorithms were both feasible
on all 200 matrices in each model.

The 75 Gbps load is a researcher-defined stress scenario, not measured
historical NSFNET traffic. These findings should be framed accordingly.

## Current continuation point

The code and analysis pipeline are now in a stable state for continuing the
academic study. The immediate next work is to run `python scripts/run_10gbps_gwo_validation.py`
and `python scripts/run_75gbps_gwo_validation.py` to regenerate GWO timing
measurements with the revised implementation. Then run
`python scripts/analyze_convergence.py`,
`python scripts/analyze_75gbps_convergence.py`, and
`python scripts/analyze_algorithm_comparison.py`. This refreshes the runtime
comparisons without rerunning Equal Split, Dijkstra or GA. Afterward, proceed
to sensitivity analysis (e.g. offered-load levels and optimizer random seeds)
before finalizing the comparative results.
