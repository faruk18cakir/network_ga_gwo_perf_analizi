import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from time import perf_counter

import pandas as pd
import numpy as np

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
OUTPUT_DIR = PROJECT_ROOT / "results" / "load_sensitivity"

LOAD_LEVELS_GBPS = [10, 25, 50, 75, 100]

NUMBER_OF_MATRICES = 200
BASE_TRAFFIC_GBPS = 10.0

RANDOM_SEED = 42
POPULATION_SIZE = 30
GENERATIONS = 40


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

    if algorithm == "equal_split":

        allocation = create_equal_split_allocation(
            demands,
            candidate_paths,
        )

    elif algorithm == "dijkstra":

        allocation = create_dijkstra_allocation(
            demands,
            candidate_paths,
        )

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
        candidate_paths=candidate_paths,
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

    dijkstra_paths = generate_dijkstra_paths(graph)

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

    all_results = []

    algorithms = [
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

                    if algorithm == "dijkstra":
                        paths = dijkstra_paths
                    else:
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

                if matrix_id % 25 == 0:
                    print(
                        f"{matrix_id}/{NUMBER_OF_MATRICES} "
                        "matrices completed."
                    )

    # --------------------------------------------------
    # 5. Save per-matrix results
    # --------------------------------------------------

    new_gwo_results = pd.DataFrame(all_results)

    per_matrix_file = (
        OUTPUT_DIR / "load_sensitivity_per_matrix.csv"
    )

    if not per_matrix_file.exists():
        raise FileNotFoundError(
            "Existing load sensitivity results were not found. "
            "GWO refresh cannot continue safely."
        )

    # Beklenen GWO kayıt sayısını kontrol et.
    expected_gwo_records = (
        len(LOAD_LEVELS_GBPS)
        * 2
        * NUMBER_OF_MATRICES
    )

    if len(new_gwo_results) != expected_gwo_records:
        raise RuntimeError(
            f"Expected {expected_gwo_records} GWO records, "
            f"but generated {len(new_gwo_results)}."
        )

    # Önceki sonuçları yükle.
    existing_results = pd.read_csv(per_matrix_file)

    # Eski GWO kayıtlarını çıkar; diğer algoritmaları koru.
    preserved_results = existing_results[
        existing_results["algorithm"] != "gwo"
    ].copy()

    # Yeni GWO sonuçlarını mevcut kayıtlarla birleştir.
    results = pd.concat(
        [
            preserved_results,
            new_gwo_results,
        ],
        ignore_index=True,
    )

    # Her algoritma ve yük seviyesindeki kayıt sayısını doğrula.
    expected_total_records = (
        4
        * len(LOAD_LEVELS_GBPS)
        * 2
        * NUMBER_OF_MATRICES
    )

    if len(results) != expected_total_records:
        raise RuntimeError(
            f"Expected {expected_total_records} total records, "
            f"but found {len(results)}."
        )

    results.to_csv(
        per_matrix_file,
        index=False,
    )

    print(
        f"\nPreserved records: {len(preserved_results)}"
    )

    print(
        f"Refreshed GWO records: {len(new_gwo_results)}"
    )

    print(
        f"Total records: {len(results)}"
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

            "mean_goodput_gbps": (
                group["expected_goodput_gbps"].mean()
            ),

            "mean_runtime_seconds": (
                group["optimization_runtime_seconds"].mean()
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

    print("\nSaved files:")
    print(per_matrix_file)
    print(summary_file)

    print("\nLoad sensitivity analysis completed.")


if __name__ == "__main__":
    main()
