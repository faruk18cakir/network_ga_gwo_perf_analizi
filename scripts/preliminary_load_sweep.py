"""Exploratory load sweep (20 matrices per traffic model and load level).

This is a preliminary calibration experiment, not the final 200-matrix study.
It compares Equal Split, Dijkstra and GA at several aggregate offered loads.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.topology import load_physical_topology, to_bidirectional_digraph
from src.paths import generate_candidate_paths
from src.dijkstra import generate_dijkstra_paths, create_dijkstra_allocation
from src.traffic import generate_traffic_matrices
from src.qos import (
    build_traffic_demands,
    create_equal_split_allocation,
    calculate_qos_metrics,
)
from src.ga import GeneticAlgorithmOptimizer


def main():
    graph = to_bidirectional_digraph(load_physical_topology())
    candidate_paths = generate_candidate_paths(graph, k=3)
    dijkstra_paths = generate_dijkstra_paths(graph)
    rows = []

    for total_traffic in (10.0, 25.0, 50.0, 75.0, 100.0):
        for model, traffic_seed, optimizer_offset in (
            ("uniform", 42, 0),
            ("gravity", 10042, 100000),
        ):
            matrices = generate_traffic_matrices(
                graph=graph,
                model=model,
                number_of_matrices=20,
                total_traffic_gbps=total_traffic,
                random_seed=traffic_seed,
            )
            per_algorithm = {
                "equal_split": [],
                "dijkstra": [],
                "ga": [],
            }

            for matrix_index, matrix in enumerate(matrices, start=1):
                demands = build_traffic_demands(matrix)
                allocations = {
                    "equal_split": (
                        candidate_paths,
                        create_equal_split_allocation(demands, candidate_paths),
                    ),
                    "dijkstra": (
                        dijkstra_paths,
                        create_dijkstra_allocation(demands, dijkstra_paths),
                    ),
                }
                ga_result = GeneticAlgorithmOptimizer(
                    population_size=30,
                    generations=40,
                    random_seed=42 + optimizer_offset + matrix_index,
                ).optimize(graph, matrix, demands, candidate_paths)
                allocations["ga"] = (candidate_paths, ga_result["allocation"])

                for algorithm, (paths, allocation) in allocations.items():
                    qos = calculate_qos_metrics(graph, matrix, paths, allocation)
                    per_algorithm[algorithm].append(qos)

            for algorithm, metrics in per_algorithm.items():
                feasible_delays = [m["average_delay_ms"] for m in metrics if m["feasible"]]
                rows.append({
                    "total_offered_traffic_gbps": total_traffic,
                    "traffic_model": model,
                    "algorithm": algorithm,
                    "matrices": len(metrics),
                    "feasible_matrices": sum(bool(m["feasible"]) for m in metrics),
                    "feasibility_ratio": sum(bool(m["feasible"]) for m in metrics) / len(metrics),
                    "mean_delay_feasible_only_ms": (
                        sum(feasible_delays) / len(feasible_delays)
                        if feasible_delays else float("nan")
                    ),
                })
            print(f"Completed {total_traffic:g} Gbps / {model}")

    output = Path("results/preliminary_load_sweep_20.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
