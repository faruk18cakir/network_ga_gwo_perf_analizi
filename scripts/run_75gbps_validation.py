"""Paired 200-matrix validation at 75 Gbps aggregate offered traffic.

This is a separate stress scenario; it does not overwrite the 10 Gbps baseline
results produced by main.py.
"""

from pathlib import Path
import sys
from time import perf_counter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.topology import load_physical_topology, to_bidirectional_digraph
from src.paths import generate_candidate_paths
from src.dijkstra import generate_dijkstra_paths, create_dijkstra_allocation
from src.traffic import generate_traffic_matrices
from src.qos import build_traffic_demands, create_equal_split_allocation, calculate_qos_metrics
from src.ga import GeneticAlgorithmOptimizer


def main():
    graph = to_bidirectional_digraph(load_physical_topology())
    candidate_paths = generate_candidate_paths(graph, k=3)
    dijkstra_paths = generate_dijkstra_paths(graph)
    rows = []

    for model, traffic_seed, optimizer_offset in (
        ("uniform", 42, 0),
        ("gravity", 10042, 100000),
    ):
        matrices = generate_traffic_matrices(
            graph=graph,
            model=model,
            number_of_matrices=200,
            total_traffic_gbps=75.0,
            random_seed=traffic_seed,
        )

        for matrix_id, matrix in enumerate(matrices, start=1):
            demands = build_traffic_demands(matrix)
            methods = {
                "equal_split": (
                    candidate_paths,
                    create_equal_split_allocation(demands, candidate_paths),
                    None,
                ),
                "dijkstra": (
                    dijkstra_paths,
                    create_dijkstra_allocation(demands, dijkstra_paths),
                    None,
                ),
            }

            optimizer = GeneticAlgorithmOptimizer(
                population_size=30,
                generations=40,
                random_seed=42 + optimizer_offset + matrix_id,
            )
            started = perf_counter()
            ga_result = optimizer.optimize(graph, matrix, demands, candidate_paths)
            ga_runtime = perf_counter() - started
            methods["ga"] = (candidate_paths, ga_result["allocation"], ga_runtime)

            for algorithm, (paths, allocation, runtime) in methods.items():
                qos = calculate_qos_metrics(graph, matrix, paths, allocation)
                rows.append({
                    "traffic_model": model,
                    "matrix_id": matrix_id,
                    "algorithm": algorithm,
                    "total_offered_traffic_gbps": 75.0,
                    "feasible": qos["feasible"],
                    "average_delay_ms": qos["average_delay_ms"],
                    "maximum_utilization": qos["maximum_utilization"],
                    "average_utilization": qos["average_utilization"],
                    "average_packet_loss": qos["average_packet_loss"],
                    "expected_goodput_gbps": qos["expected_goodput_gbps"],
                    "goodput_defined": qos["goodput_defined"],
                    "optimization_runtime_seconds": runtime,
                })

            if matrix_id % 25 == 0:
                print(f"{model}: {matrix_id}/200 matrisi değerlendirildi.")

    results = pd.DataFrame(rows)
    results_dir = PROJECT_ROOT / "results" / "corrected" / "stress_75gbps"
    results_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_dir / "load75_per_matrix.csv", index=False)

    summary_rows = []
    for (model, algorithm), group in results.groupby(["traffic_model", "algorithm"]):
        feasible = group[group["feasible"]]
        summary_rows.append({
            "traffic_model": model,
            "algorithm": algorithm,
            "matrices": len(group),
            "feasible_matrices": int(group["feasible"].sum()),
            "feasibility_ratio": float(group["feasible"].mean()),
            "mean_delay_feasible_only_ms": (
                float(feasible["average_delay_ms"].mean()) if len(feasible) else float("nan")
            ),
            "mean_maximum_utilization_feasible_only": (
                float(feasible["maximum_utilization"].mean()) if len(feasible) else float("nan")
            ),
            "mean_optimization_runtime_seconds": (
                float(feasible["optimization_runtime_seconds"].mean())
                if len(feasible) and feasible["optimization_runtime_seconds"].notna().any()
                else float("nan")
            ),
        })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(results_dir / "load75_summary.csv", index=False)
    print("\n75 Gbps paired validation summary")
    print(summary.round(6).to_string(index=False))
    print("\nSaved results/load75_per_matrix.csv and results/load75_summary.csv")


if __name__ == "__main__":
    main()
