import sys
from pathlib import Path
from time import perf_counter

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import K_CANDIDATE_PATHS
from src.topology import (
    load_physical_topology,
    to_bidirectional_digraph,
    validate_topology,
)
from src.traffic import generate_traffic_matrices
from src.paths import (
    generate_candidate_paths,
    validate_candidate_paths,
)
from src.qos import (
    build_traffic_demands,
    calculate_qos_metrics,
)
from src.ga import GeneticAlgorithmOptimizer
from src.gwo import GreyWolfOptimizer


# --------------------------------------------------
# EXPERIMENT CONFIGURATION
# --------------------------------------------------

# Corrected runs are isolated from the historical results.
OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "corrected"
    / "multi_seed_robustness"
)

LOAD_LEVELS_GBPS = [10, 25, 50, 75, 100]

NUMBER_OF_MATRICES = 200
BASE_TRAFFIC_GBPS = 10.0

TRAFFIC_SEEDS = {
    "uniform": 42,
    "gravity": 10042,
}

OPTIMIZER_SEEDS = [
    42,
    1042,
    2042,
    3042,
    4042,
]

POPULATION_SIZE = 30
GENERATIONS = 40
GA_PARAMETERS = {
    "crossover_rate": 0.90,
    "mutation_rate": 0.10,
    "mutation_sigma": 0.15,
    "elite_count": 2,
    "tournament_size": 3,
}
GWO_PARAMETERS = {}

ALGORITHMS = ["ga", "gwo"]


def evaluate_optimizer(
    algorithm,
    optimizer_seed,
    graph,
    traffic_matrix,
    demands,
    candidate_paths,
):
    """
    Run one optimizer and independently validate its allocation.
    """

    started = perf_counter()

    if algorithm == "ga":

        optimizer = GeneticAlgorithmOptimizer(
            population_size=POPULATION_SIZE,
            generations=GENERATIONS,
            random_seed=optimizer_seed,
            **GA_PARAMETERS,
        )

    elif algorithm == "gwo":

        optimizer = GreyWolfOptimizer(
            population_size=POPULATION_SIZE,
            iterations=GENERATIONS,
            random_seed=optimizer_seed,
            **GWO_PARAMETERS,
        )

    else:
        raise ValueError(
            f"Unsupported algorithm: {algorithm}"
        )

    optimization = optimizer.optimize(
        graph=graph,
        traffic_matrix=traffic_matrix,
        demands=demands,
        candidate_paths=candidate_paths,
    )

    runtime = perf_counter() - started

    allocation = optimization["allocation"]

    # Independent QoS evaluation.
    qos = calculate_qos_metrics(
        graph=graph,
        traffic_matrix=traffic_matrix,
        candidate_paths=candidate_paths,
        allocation=allocation,
    )

    # Verify optimizer and independent evaluator agree.
    if optimization["feasible"] != qos["feasible"]:
        raise AssertionError(
            f"{algorithm.upper()} feasibility mismatch: "
            f"optimizer={optimization['feasible']}, "
            f"QoS={qos['feasible']}"
        )

    if qos["feasible"]:
        objective_difference = abs(
            optimization["objective_value"]
            - qos["average_delay_ms"]
        )

        if objective_difference > 1e-8:
            raise AssertionError(
                f"{algorithm.upper()} objective mismatch: "
                f"difference={objective_difference}"
            )

    return {
        "feasible": bool(qos["feasible"]),
        "average_delay_ms": qos["average_delay_ms"],
        "maximum_utilization": qos["maximum_utilization"],
        "average_utilization": qos["average_utilization"],
        "average_packet_loss": qos["average_packet_loss"],
        "expected_goodput_gbps": qos["expected_goodput_gbps"],
        "goodput_defined": bool(qos["goodput_defined"]),
        "optimization_runtime_seconds": runtime,
    }


def _summarize_group(group, keys, group_key):
    """Create metrics for one explicitly defined experiment group."""
    feasible = group[group["feasible"]]
    key_values = dict(zip(keys, group_key if isinstance(group_key, tuple) else (group_key,)))
    return {
        **key_values,
        "optimizer_runs": int(len(group)),
        "unique_matrices": int(group["matrix_id"].nunique()),
        "feasible_runs": int(group["feasible"].sum()),
        "feasibility_ratio": float(group["feasible"].mean()),
        "mean_delay_feasible_only_ms": (
            float(feasible["average_delay_ms"].mean())
            if not feasible.empty else float("nan")
        ),
        "std_delay_feasible_only_ms": (
            float(feasible["average_delay_ms"].std())
            if len(feasible) > 1 else float("nan")
        ),
        "mean_maximum_utilization_feasible": (
            float(feasible["maximum_utilization"].mean())
            if not feasible.empty else float("nan")
        ),
        "mean_average_utilization_feasible": (
            float(feasible["average_utilization"].mean())
            if not feasible.empty else float("nan")
        ),
        # Packet loss is derived only from explicit link-loss probabilities.
        "mean_packet_loss": float(group["average_packet_loss"].mean()),
        # Goodput is undefined for unstable networks and is summarized only
        # over runs for which the M/M/1 model reports a stable network.
        "goodput_defined_runs": int(group["goodput_defined"].sum()),
        "mean_goodput_feasible_only_gbps": (
            float(feasible["expected_goodput_gbps"].mean())
            if not feasible.empty else float("nan")
        ),
        "mean_runtime_seconds": float(group["optimization_runtime_seconds"].mean()),
        "std_runtime_seconds": (
            float(group["optimization_runtime_seconds"].std())
            if len(group) > 1 else float("nan")
        ),
    }


def build_summaries(results):
    """Build overall, optimizer-seed and per-matrix replicate summaries.

    The raw experiment has five optimizer-seed replicates for each of the
    same 200 traffic matrices. Grouping by the matrix-specific derived seed
    would create one-row pseudo-summaries; these groupings preserve the true
    experimental hierarchy.
    """
    overall_keys = ["traffic_load_gbps", "traffic_model", "algorithm"]
    seed_keys = [
        "traffic_load_gbps", "traffic_model", "algorithm",
        "seed_index", "seed_base",
    ]
    matrix_keys = [
        "traffic_load_gbps", "traffic_model", "algorithm", "matrix_id",
    ]

    overall_rows = []
    for group_key, group in results.groupby(overall_keys, sort=True):
        overall_rows.append(_summarize_group(group, overall_keys, group_key))

    seed_rows = []
    for group_key, group in results.groupby(seed_keys, sort=True):
        seed_rows.append(_summarize_group(group, seed_keys, group_key))

    matrix_rows = []
    for group_key, group in results.groupby(matrix_keys, sort=True):
        matrix_rows.append(_summarize_group(group, matrix_keys, group_key))

    return (
        pd.DataFrame(overall_rows),
        pd.DataFrame(seed_rows),
        pd.DataFrame(matrix_rows),
    )


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 75)
    print("MULTI-SEED GA / GWO ROBUSTNESS EXPERIMENT")
    print("=" * 75)

    expected_runs = (
        len(LOAD_LEVELS_GBPS)
        * len(TRAFFIC_SEEDS)
        * len(OPTIMIZER_SEEDS)
        * NUMBER_OF_MATRICES
        * len(ALGORITHMS)
    )

    print(f"Traffic matrices per model: {NUMBER_OF_MATRICES}")
    print(f"Optimizer seeds: {OPTIMIZER_SEEDS}")
    print(f"Load levels: {LOAD_LEVELS_GBPS}")
    print(f"Algorithms: {ALGORITHMS}")
    print(f"Expected optimizer runs: {expected_runs}")

    # --------------------------------------------------
    # 1. Load and validate topology
    # --------------------------------------------------

    physical_graph = load_physical_topology()

    validate_topology(physical_graph)

    graph = to_bidirectional_digraph(
        physical_graph
    )

    print(
        f"\nTopology: {graph.number_of_nodes()} nodes, "
        f"{graph.number_of_edges()} directed arcs"
    )

    # --------------------------------------------------
    # 2. Generate candidate paths
    # --------------------------------------------------

    print("\nGenerating candidate paths...")

    candidate_paths = generate_candidate_paths(
        graph,
        k=K_CANDIDATE_PATHS,
    )

    validate_candidate_paths(
        graph,
        candidate_paths,
        k=K_CANDIDATE_PATHS,
    )

    print(
        f"OD pairs with candidate paths: {len(candidate_paths)}"
    )

    # --------------------------------------------------
    # 3. Generate fixed traffic matrices
    # --------------------------------------------------

    print("\nGenerating fixed traffic matrices...")

    base_matrices = {}

    for model, traffic_seed in TRAFFIC_SEEDS.items():

        base_matrices[model] = generate_traffic_matrices(
            graph=graph,
            model=model,
            number_of_matrices=NUMBER_OF_MATRICES,
            total_traffic_gbps=BASE_TRAFFIC_GBPS,
            random_seed=traffic_seed,
        )

        print(
            f"{model}: {len(base_matrices[model])} matrices "
            f"(traffic seed={traffic_seed})"
        )

    # --------------------------------------------------
    # 4. Run all load / model / seed combinations
    # --------------------------------------------------

    progress_file = OUTPUT_DIR / "multi_seed_progress.csv"
    if progress_file.exists():
        checkpoint = pd.read_csv(progress_file)
        all_results = checkpoint.to_dict(orient="records")
        completed_keys = {
            (
                float(row["traffic_load_gbps"]),
                row["traffic_model"],
                int(row["matrix_id"]),
                row["algorithm"],
                int(row["optimizer_seed"]),
            )
            for row in all_results
        }
        completed_runs = len(all_results)
        print(f"Resuming from {completed_runs} completed optimizer runs.")
    else:
        all_results = []
        completed_keys = set()
        completed_runs = 0

    for load_gbps in LOAD_LEVELS_GBPS:

        print("\n" + "=" * 75)
        print(f"TRAFFIC LOAD: {load_gbps} Gbps")
        print("=" * 75)

        for model in ("uniform", "gravity"):

            print(f"\n{model.upper()} - {load_gbps} Gbps")

            for matrix_id, base_matrix in enumerate(
                base_matrices[model],
                start=1,
            ):

                traffic_matrix = (
                    base_matrix
                    * (load_gbps / BASE_TRAFFIC_GBPS)
                )

                demands = build_traffic_demands(
                    traffic_matrix
                )

                for seed_index, seed_base in enumerate(
                    OPTIMIZER_SEEDS
                ):

                    # Same numeric seed is paired across GA and GWO.
                    # Different matrices and traffic models receive
                    # deterministic, distinct seed values.
                    optimizer_seed = (
                        seed_base
                        + matrix_id
                        + (100000 if model == "gravity" else 0)
                    )

                    for algorithm in ALGORITHMS:

                        run_key = (
                            float(load_gbps), model, int(matrix_id),
                            algorithm, int(optimizer_seed),
                        )
                        if run_key in completed_keys:
                            continue

                        metrics = evaluate_optimizer(
                            algorithm=algorithm,
                            optimizer_seed=optimizer_seed,
                            graph=graph,
                            traffic_matrix=traffic_matrix,
                            demands=demands,
                            candidate_paths=candidate_paths,
                        )

                        result = {
                            "algorithm": algorithm,
                            "matrix_id": matrix_id,
                            "traffic_model": model,
                            "traffic_load_gbps": load_gbps,
                            "optimizer_seed": optimizer_seed,
                            "seed_index": seed_index,
                            "seed_base": seed_base,
                            "traffic_matrix_seed": TRAFFIC_SEEDS[model],
                        }

                        result.update(metrics)
                        all_results.append(result)
                        completed_keys.add(run_key)

                        completed_runs += 1

                if matrix_id % 25 == 0:
                    # Preserve an auditable checkpoint if a long run is
                    # interrupted. Final files are written after validation.
                    pd.DataFrame(all_results).to_csv(
                        progress_file,
                        index=False,
                    )
                    print(
                        f"{matrix_id}/{NUMBER_OF_MATRICES} matrices "
                        f"completed | optimizer runs: {completed_runs}"
                    )

    # --------------------------------------------------
    # 5. Validate and save per-matrix results
    # --------------------------------------------------

    results = pd.DataFrame(all_results)

    if len(results) != expected_runs:
        raise RuntimeError(
            f"Expected {expected_runs} runs, "
            f"but generated {len(results)}."
        )

    if results.duplicated(
        subset=[
            "traffic_load_gbps",
            "traffic_model",
            "matrix_id",
            "algorithm",
            "optimizer_seed",
        ]
    ).any():
        raise RuntimeError(
            "Duplicate experiment records detected."
        )

    per_matrix_file = (
        OUTPUT_DIR / "multi_seed_per_matrix.csv"
    )

    results.to_csv(
        per_matrix_file,
        index=False,
    )

    # --------------------------------------------------
    # 6. Generate seed-level summary
    # --------------------------------------------------

    overall_summary, seed_summary, matrix_summary = build_summaries(results)

    summary_file = OUTPUT_DIR / "multi_seed_summary.csv"
    seed_summary_file = OUTPUT_DIR / "multi_seed_seed_summary.csv"
    matrix_summary_file = OUTPUT_DIR / "multi_seed_per_matrix_aggregate.csv"

    overall_summary.to_csv(summary_file, index=False)
    seed_summary.to_csv(seed_summary_file, index=False)
    matrix_summary.to_csv(matrix_summary_file, index=False)

    # --------------------------------------------------
    # 7. Save experiment metadata
    # --------------------------------------------------

    metadata = {
        "experiment": "multi_seed_robustness",
        "traffic_matrix_count_per_model": NUMBER_OF_MATRICES,
        "traffic_matrix_seeds": TRAFFIC_SEEDS,
        "optimizer_seed_bases": OPTIMIZER_SEEDS,
        "load_levels_gbps": LOAD_LEVELS_GBPS,
        "algorithms": ALGORITHMS,
        "population_size": POPULATION_SIZE,
        "generations_or_iterations": GENERATIONS,
        "ga_parameters": GA_PARAMETERS,
        "gwo_parameters": GWO_PARAMETERS,
        "expected_optimizer_runs": expected_runs,
        "actual_optimizer_runs": len(results),
        "traffic_matrix_policy": (
            "Fixed traffic matrices across optimizer seeds "
            "and load levels."
        ),
        "seed_policy": (
            "For each matrix and traffic model, the same numeric "
            "optimizer seed is paired across GA and GWO. Five optimizer "
            "seed replicates are grouped by seed_index/seed_base; derived "
            "matrix-specific optimizer_seed is not used as a summary group."
        ),
        "candidate_path_policy": (
            "Candidate path index 0 is exactly the NetworkX Dijkstra path; "
            "remaining candidates are shortest simple paths."
        ),
        "runtime_scope": (
            "Wall-clock time of optimizer.optimize() only; independent QoS "
            "re-evaluation is outside the timer."
        ),
        "loss_and_goodput_policy": (
            "Packet loss uses explicit configured link-loss probabilities. "
            "Goodput is undefined (NaN) for unstable M/M/1 networks because "
            "no finite-buffer overflow/drop model is included."
        ),
    }

    metadata_file = (
        OUTPUT_DIR / "experiment_metadata.json"
    )

    import json

    with metadata_file.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # --------------------------------------------------
    # 8. Display final summary
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("MULTI-SEED EXPERIMENT SUMMARY")
    print("=" * 75)

    print(
        overall_summary.round(6).to_string(index=False)
    )

    print("\nSaved files:")
    print(per_matrix_file)
    print(summary_file)
    print(seed_summary_file)
    print(matrix_summary_file)
    print(metadata_file)

    if progress_file.exists():
        progress_file.unlink()

    print("\nExperiment completed successfully.")


if __name__ == "__main__":
    main()