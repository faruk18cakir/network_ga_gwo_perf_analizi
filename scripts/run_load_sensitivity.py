import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from time import perf_counter

import pandas as pd
import json
import platform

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
from src.dijkstra import (
    generate_dijkstra_paths,
    create_dijkstra_allocation,
)
from src.qos import (
    build_traffic_demands,
    create_equal_split_allocation,
    calculate_qos_metrics,
)
from src.ga import GeneticAlgorithmOptimizer
from src.gwo import GreyWolfOptimizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Corrected outputs are written separately; historical CSVs are preserved.
OUTPUT_DIR = PROJECT_ROOT / "results" / "corrected" / "load_sensitivity"

LOAD_LEVELS_GBPS = [10, 25, 50, 75, 100]

NUMBER_OF_MATRICES = 200
BASE_TRAFFIC_GBPS = 10.0

RANDOM_SEED = 42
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


def evaluate_method(
    algorithm,
    graph,
    traffic_matrix,
    demands,
    candidate_paths,
    matrix_id,
    model,
):
    """
    Bir algoritmanın trafik matrisi üzerindeki
    dağıtımını oluşturur ve QoS performansını ölçer.
    """

    started = perf_counter()
    paths_for_qos = candidate_paths

    if algorithm == "equal_split":

        allocation = create_equal_split_allocation(
            demands,
            candidate_paths,
        )

    elif algorithm == "dijkstra":

        # Include shortest-path computation in the measured method runtime.
        # Previously this work was precomputed outside the timer, making the
        # Dijkstra runtime incomparable with GA/GWO.
        dijkstra_paths = generate_dijkstra_paths(graph)
        allocation = create_dijkstra_allocation(
            demands,
            dijkstra_paths,
        )
        paths_for_qos = dijkstra_paths

    elif algorithm == "ga":

        optimizer_seed = (
            RANDOM_SEED
            + matrix_id
            + (100000 if model == "gravity" else 0)
        )

        optimizer = GeneticAlgorithmOptimizer(
            population_size=POPULATION_SIZE,
            generations=GENERATIONS,
            random_seed=optimizer_seed,
            **GA_PARAMETERS,
        )

        optimization = optimizer.optimize(
            graph=graph,
            traffic_matrix=traffic_matrix,
            demands=demands,
            candidate_paths=candidate_paths,
        )

        allocation = optimization["allocation"]

    elif algorithm == "gwo":

        optimizer_seed = (
            RANDOM_SEED
            + matrix_id
            + (100000 if model == "gravity" else 0)
        )

        optimizer = GreyWolfOptimizer(
            population_size=POPULATION_SIZE,
            iterations=GENERATIONS,
            random_seed=optimizer_seed,
            **GWO_PARAMETERS,
        )

        optimization = optimizer.optimize(
            graph=graph,
            traffic_matrix=traffic_matrix,
            demands=demands,
            candidate_paths=candidate_paths,
        )

        allocation = optimization["allocation"]

    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    runtime = perf_counter() - started

    qos = calculate_qos_metrics(
        graph=graph,
        traffic_matrix=traffic_matrix,
        candidate_paths=paths_for_qos,
        allocation=allocation,
    )

    # Independent validation of the optimizer's result.
    if algorithm in ("ga", "gwo"):

        if optimization["feasible"] != qos["feasible"]:
            raise AssertionError(
                f"{algorithm.upper()} feasibility mismatch."
            )

        if qos["feasible"]:
            if abs(
                optimization["objective_value"]
                - qos["average_delay_ms"]
            ) > 1e-8:
                raise AssertionError(
                    f"{algorithm.upper()} objective mismatch."
                )

    return {
        "algorithm": algorithm,
        "matrix_id": matrix_id,
        "feasible": qos["feasible"],
        "average_delay_ms": qos["average_delay_ms"],
        "maximum_utilization": qos["maximum_utilization"],
        "average_utilization": qos["average_utilization"],
        "average_packet_loss": qos["average_packet_loss"],
        "expected_goodput_gbps": qos["expected_goodput_gbps"],
        "goodput_defined": bool(qos["goodput_defined"]),
        "method_runtime_seconds": runtime,
        # Compatibility alias for existing downstream plots. It now covers
        # the complete routing-decision method for every algorithm.
        "optimization_runtime_seconds": runtime,
    }


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 70)
    print("TRAFFIC LOAD SENSITIVITY ANALYSIS")
    print("=" * 70)

    # --------------------------------------------------
    # 1. Load NSFNET topology
    # --------------------------------------------------

    physical_graph = load_physical_topology()

    validate_topology(physical_graph)

    graph = to_bidirectional_digraph(
        physical_graph
    )

    print(
        f"Topology: {graph.number_of_nodes()} nodes, "
        f"{graph.number_of_edges()} directed arcs"
    )

    # --------------------------------------------------
    # 2. Generate candidate paths
    # --------------------------------------------------

    print("\nGenerating candidate paths...")

    multipath_candidates = generate_candidate_paths(
        graph,
        k=K_CANDIDATE_PATHS,
    )

    validate_candidate_paths(
        graph,
        multipath_candidates,
        k=K_CANDIDATE_PATHS,
    )

    print(
        f"Multipath OD pairs: {len(multipath_candidates)}"
    )

    # --------------------------------------------------
    # 3. Generate base traffic matrices ONCE
    # --------------------------------------------------

    print("\nGenerating base traffic matrices...")

    base_matrices = {}

    for model, seed in (
        ("uniform", RANDOM_SEED),
        ("gravity", RANDOM_SEED + 10000),
    ):

        base_matrices[model] = generate_traffic_matrices(
            graph=graph,
            model=model,
            number_of_matrices=NUMBER_OF_MATRICES,
            total_traffic_gbps=BASE_TRAFFIC_GBPS,
            random_seed=seed,
        )

        print(
            f"{model}: "
            f"{len(base_matrices[model])} matrices generated."
        )

    # --------------------------------------------------
    # 4. Run all load scenarios
    # --------------------------------------------------

    progress_file = OUTPUT_DIR / "load_sensitivity_progress.csv"
    if progress_file.exists():
        checkpoint = pd.read_csv(progress_file)
        all_results = checkpoint.to_dict(orient="records")
        completed_keys = {
            (float(row["traffic_load_gbps"]), row["traffic_model"], int(row["matrix_id"]), row["algorithm"])
            for row in all_results
        }
        print(f"Resuming from {len(all_results)} completed method evaluations.")
    else:
        all_results = []
        completed_keys = set()

    algorithms = [
        "equal_split",
        "dijkstra",
        "ga",
        "gwo",
    ]

    for load_gbps in LOAD_LEVELS_GBPS:

        print("\n" + "=" * 70)
        print(f"TRAFFIC LOAD: {load_gbps} Gbps")
        print("=" * 70)

        for model in ("uniform", "gravity"):

            print(
                f"\n{model.upper()} - {load_gbps} Gbps"
            )

            for matrix_id, base_matrix in enumerate(
                base_matrices[model],
                start=1,
            ):

                # Scale the SAME base matrix.
                traffic_matrix = (
                    base_matrix
                    * (load_gbps / BASE_TRAFFIC_GBPS)
                )

                demands = build_traffic_demands(
                    traffic_matrix
                )

                for algorithm in algorithms:

                    run_key = (float(load_gbps), model, int(matrix_id), algorithm)
                    if run_key in completed_keys:
                        continue

                    paths = multipath_candidates

                    result = evaluate_method(
                        algorithm=algorithm,
                        graph=graph,
                        traffic_matrix=traffic_matrix,
                        demands=demands,
                        candidate_paths=paths,
                        matrix_id=matrix_id,
                        model=model,
                    )

                    result.update({
                        "traffic_model": model,
                        "traffic_load_gbps": load_gbps,
                    })

                    all_results.append(result)
                    completed_keys.add(run_key)

                if matrix_id % 25 == 0:
                    pd.DataFrame(all_results).to_csv(
                        progress_file,
                        index=False,
                    )
                    print(
                        f"{matrix_id}/{NUMBER_OF_MATRICES} "
                        "matrices completed."
                    )

    # --------------------------------------------------
    # 5. Save per-matrix results
    # --------------------------------------------------

    results = pd.DataFrame(all_results)

    per_matrix_file = (
        OUTPUT_DIR / "load_sensitivity_per_matrix.csv"
    )

    results.to_csv(
        per_matrix_file,
        index=False,
    )

    # --------------------------------------------------
    # 6. Generate summary
    # --------------------------------------------------

    summary_rows = []

    group_columns = [
        "traffic_load_gbps",
        "traffic_model",
        "algorithm",
    ]

    for keys, group in results.groupby(group_columns):

        load_gbps, model, algorithm = keys

        feasible = group[group["feasible"]]

        summary_rows.append({

            "traffic_load_gbps": load_gbps,
            "traffic_model": model,
            "algorithm": algorithm,

            "total_matrices": len(group),

            "feasible_matrices": int(
                group["feasible"].sum()
            ),

            "feasibility_ratio": (
                group["feasible"].mean()
            ),

            "mean_delay_feasible_only_ms": (
                feasible["average_delay_ms"].mean()
                if not feasible.empty else float("nan")
            ),

            "mean_maximum_utilization_feasible": (
                feasible["maximum_utilization"].mean()
                if not feasible.empty else float("nan")
            ),

            "mean_packet_loss": (
                group["average_packet_loss"].mean()
            ),

            "goodput_defined_matrices": int(group["goodput_defined"].sum()),

            "mean_goodput_feasible_only_gbps": (
                feasible["expected_goodput_gbps"].mean()
                if not feasible.empty else float("nan")
            ),

            "mean_method_runtime_seconds": (
                group["method_runtime_seconds"].mean()
            ),
        })

    summary = pd.DataFrame(summary_rows)

    summary_file = (
        OUTPUT_DIR / "load_sensitivity_summary.csv"
    )

    summary.to_csv(
        summary_file,
        index=False,
    )

    # --------------------------------------------------
    # 7. Display summary
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("LOAD SENSITIVITY SUMMARY")
    print("=" * 70)

    print(
        summary.round(6).to_string(index=False)
    )

    metadata = {
        "experiment": "corrected_load_sensitivity",
        "traffic_matrix_count_per_model": NUMBER_OF_MATRICES,
        "traffic_seeds": {"uniform": RANDOM_SEED, "gravity": RANDOM_SEED + 10000},
        "load_levels_gbps": LOAD_LEVELS_GBPS,
        "algorithms": algorithms,
        "population_size": POPULATION_SIZE,
        "generations_or_iterations": GENERATIONS,
        "ga_parameters": GA_PARAMETERS,
        "gwo_parameters": GWO_PARAMETERS,
        "expected_method_evaluations": len(results),
        "python_version": platform.python_version(),
        "runtime_scope": (
            "Wall-clock time from method invocation until routing allocation "
            "is ready. Dijkstra path search is included; GA/GWO include their "
            "complete optimization; Equal Split includes allocation creation."
        ),
        "packet_loss_policy": (
            "Packet loss is derived from explicit link loss probabilities only; "
            "queue instability is not treated as packet loss."
        ),
        "goodput_policy": (
            "Goodput is NaN for unstable M/M/1 networks because the model "
            "does not include finite-buffer overflow drops."
        ),
        "candidate_path_policy": (
            "Candidate path index 0 is exactly NetworkX Dijkstra's path."
        ),
    }
    with (OUTPUT_DIR / "experiment_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)

    if progress_file.exists():
        progress_file.unlink()

    print("\nSaved files:")
    print(per_matrix_file)
    print(summary_file)
    print(OUTPUT_DIR / "experiment_metadata.json")

    print("\nLoad sensitivity analysis completed.")


if __name__ == "__main__":
    main()
