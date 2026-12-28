
"""
Record GA convergence history for the existing 75 Gbps stress scenarios.

This script:
- Uses the same traffic seeds as run_75gbps_validation.py.
- Uses the same GA optimizer seeds and parameters.
- Runs GA only.
- Does not overwrite existing 75 Gbps comparison results.
"""

from pathlib import Path
import sys
from time import perf_counter
import math

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.topology import (
    load_physical_topology,
    to_bidirectional_digraph,
)

from src.paths import generate_candidate_paths

from src.traffic import generate_traffic_matrices

from src.qos import (
    build_traffic_demands,
    calculate_qos_metrics,
)

from src.ga import GeneticAlgorithmOptimizer


def main():

    print("=" * 70)
    print("75 Gbps GA CONVERGENCE EXPERIMENT")
    print("=" * 70)

    graph = to_bidirectional_digraph(
        load_physical_topology()
    )

    candidate_paths = generate_candidate_paths(
        graph,
        k=3,
    )

    convergence_rows = []
    final_rows = []
    runtime_rows = []

    experiment_settings = [
        ("uniform", 42, 0),
        ("gravity", 10042, 100000),
    ]

    for model, traffic_seed, optimizer_offset in experiment_settings:

        print("\n" + "=" * 60)
        print(f"{model.upper()} TRAFFIC")
        print("=" * 60)

        matrices = generate_traffic_matrices(
            graph=graph,
            model=model,
            number_of_matrices=200,
            total_traffic_gbps=75.0,
            random_seed=traffic_seed,
        )

        for matrix_id, matrix in enumerate(matrices, start=1):

            demands = build_traffic_demands(matrix)

            optimizer = GeneticAlgorithmOptimizer(
                population_size=30,
                generations=40,
                random_seed=42 + optimizer_offset + matrix_id,
            )

            started = perf_counter()

            result = optimizer.optimize(
                graph,
                matrix,
                demands,
                candidate_paths,
            )

            runtime = perf_counter() - started

            # Save every generation's best-so-far result.
            for record in result["convergence"]:

                convergence_rows.append({
                    "traffic_model": model,
                    "matrix_id": matrix_id,
                    "generation": record["generation"],
                    "best_fitness": record["best_fitness"],
                    "best_average_delay_ms":
                        record["best_average_delay_ms"],
                    "best_feasible": record["best_feasible"],
                    "feasible_population":
                        record["feasible_population"],
                })

            # Independently evaluate the final allocation
            # with the project's QoS calculation function.
            qos = calculate_qos_metrics(
                graph=graph,
                traffic_matrix=matrix,
                candidate_paths=candidate_paths,
                allocation=result["allocation"],
            )
            if result["feasible"] != qos["feasible"]:
                raise AssertionError("GA optimizer feasibility ile QoS doğrulaması uyuşmuyor.")
            if qos["feasible"] and not math.isclose(
                result["objective_value"], qos["average_delay_ms"],
                rel_tol=1e-8, abs_tol=1e-9,
            ):
                raise AssertionError("GA objective ile QoS gecikmesi uyuşmuyor.")

            final_rows.append({
                "traffic_model": model,
                "matrix_id": matrix_id,
                "feasible": qos["feasible"],
                "average_delay_ms": qos["average_delay_ms"],
                "maximum_utilization": qos["maximum_utilization"],
                "average_utilization": qos["average_utilization"],
                "average_packet_loss": qos["average_packet_loss"],
                "expected_goodput_gbps": qos["expected_goodput_gbps"],
                "goodput_defined": qos["goodput_defined"],
                "optimizer_objective_ms": result["objective_value"],
            })

            runtime_rows.append({
                "traffic_model": model,
                "matrix_id": matrix_id,
                "optimization_runtime_seconds": runtime,
            })

            if matrix_id % 25 == 0:

                print(
                    f"{model}: {matrix_id}/200 tamamlandı. "
                    f"Son çözüm fizibil: {qos['feasible']}"
                )

    results_dir = PROJECT_ROOT / "results" / "corrected" / "convergence_75gbps"
    results_dir.mkdir(parents=True, exist_ok=True)

    convergence_df = pd.DataFrame(convergence_rows)
    final_df = pd.DataFrame(final_rows)
    runtime_df = pd.DataFrame(runtime_rows)

    convergence_file = (
        results_dir / "load75_ga_convergence.csv"
    )

    final_file = (
        results_dir / "load75_ga_convergence_final.csv"
    )

    runtime_file = (
        results_dir / "load75_ga_runtime.csv"
    )

    convergence_df.to_csv(
        convergence_file,
        index=False,
    )

    final_df.to_csv(
        final_file,
        index=False,
    )

    runtime_df.to_csv(
        runtime_file,
        index=False,
    )

    print("\n" + "=" * 70)
    print("75 Gbps GA CONVERGENCE SUMMARY")
    print("=" * 70)

    summary = (
        final_df
        .groupby("traffic_model")
        .agg(
            matrices=("matrix_id", "count"),
            feasible_matrices=("feasible", "sum"),
            feasibility_ratio=("feasible", "mean"),
            mean_delay_ms=("average_delay_ms", "mean"),
            mean_maximum_utilization=(
                "maximum_utilization",
                "mean",
            ),
        )
        .reset_index()
    )

    runtime_summary = (
        runtime_df
        .groupby("traffic_model")
        ["optimization_runtime_seconds"]
        .mean()
        .reset_index()
    )

    summary = summary.merge(
        runtime_summary,
        on="traffic_model",
    )

    print(
        summary.round(6).to_string(index=False)
    )

    print("\nSaved files:")
    print(convergence_file)
    print(final_file)
    print(runtime_file)

    print("\nExperiment completed.")


if __name__ == "__main__":
    main()
