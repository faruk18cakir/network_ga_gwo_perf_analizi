
"""
GWO-only stress validation at 75 Gbps aggregate offered traffic.

Uses the same NSFNET topology, candidate paths, traffic seeds and QoS
calculation as the Stage 3 validation. It writes separate GWO result files
and does not overwrite the existing Equal Split / Dijkstra / GA validation.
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
    to_bidirectional_digraph
)

from src.paths import generate_candidate_paths
from src.traffic import generate_traffic_matrices
from src.qos import (
    build_traffic_demands,
    calculate_qos_metrics
)

from src.gwo import GreyWolfOptimizer


def main():

    total_traffic_gbps = 75.0
    number_of_matrices = 200
    random_seed = 42

    k = 3
    population_size = 30
    iterations = 40

    # 1. NSFNET topolojisini yükle.
    graph = to_bidirectional_digraph(
        load_physical_topology()
    )

    # 2. GWO için aday yolları oluştur.
    candidate_paths = generate_candidate_paths(
        graph,
        k=k
    )

    rows = []
    convergence_rows = []

    # 3. Uniform ve Gravity trafik modellerini çalıştır.
    for model, traffic_seed, optimizer_seed_offset in (
        ("uniform", random_seed, 0),
        ("gravity", random_seed + 10000, 100000),
    ):

        print(
            f"\n{'=' * 60}\n"
            f"GWO – {model.upper()} – "
            f"{total_traffic_gbps:g} Gbps\n"
            f"{'=' * 60}"
        )

        matrices = generate_traffic_matrices(
            graph=graph,
            model=model,
            number_of_matrices=number_of_matrices,
            total_traffic_gbps=total_traffic_gbps,
            random_seed=traffic_seed,
        )

        for matrix_id, matrix in enumerate(
            matrices,
            start=1
        ):

            demands = build_traffic_demands(
                matrix
            )

            optimizer = GreyWolfOptimizer(
                population_size=population_size,
                iterations=iterations,
                random_seed=(
                    random_seed
                    + optimizer_seed_offset
                    + matrix_id
                ),
            )

            # 4. GWO optimizasyonunu çalıştır.
            started = perf_counter()

            optimization = optimizer.optimize(
                graph=graph,
                traffic_matrix=matrix,
                demands=demands,
                candidate_paths=candidate_paths,
            )

            runtime_seconds = (
                perf_counter() - started
            )

            # 5. Bağımsız QoS doğrulaması yap.
            qos = calculate_qos_metrics(
                graph=graph,
                traffic_matrix=matrix,
                candidate_paths=candidate_paths,
                allocation=optimization["allocation"],
            )

            if optimization["feasible"] != qos["feasible"]:
                raise AssertionError(
                    "GWO iç değerlendirmesi ile "
                    "QoS doğrulaması uyuşmuyor."
                )
            if qos["feasible"] and not math.isclose(
                optimization["objective_value"], qos["average_delay_ms"],
                rel_tol=1e-8, abs_tol=1e-9,
            ):
                raise AssertionError("GWO objective ile bağımsız QoS gecikmesi uyuşmuyor.")

            # 6. Matris bazlı sonuçları kaydet.
            rows.append({
                "traffic_model": model,
                "matrix_id": matrix_id,
                "algorithm": "gwo_elitist",
                "total_offered_traffic_gbps":
                    total_traffic_gbps,
                "feasible": qos["feasible"],
                "average_delay_ms":
                    qos["average_delay_ms"],
                "maximum_utilization":
                    qos["maximum_utilization"],
                "average_utilization":
                    qos["average_utilization"],
                "average_packet_loss":
                    qos["average_packet_loss"],
                "expected_goodput_gbps":
                    qos["expected_goodput_gbps"],
                "goodput_defined": qos["goodput_defined"],
                "optimization_runtime_seconds":
                    runtime_seconds,
                "objective_value_ms":
                    optimization["objective_value"],
            })

            # 7. Yakınsama değerlerini kaydet.
            for point in optimization["convergence"]:

                convergence_rows.append({
                    "traffic_model": model,
                    "matrix_id": matrix_id,
                    **point,
                })

            if matrix_id % 25 == 0:
                print(
                    f"{model}: "
                    f"{matrix_id}/{number_of_matrices} "
                    "matris tamamlandı."
                )

    # 8. Sonuçları DataFrame'e dönüştür.
    results = pd.DataFrame(rows)

    convergence = pd.DataFrame(
        convergence_rows
    )

    results_dir = PROJECT_ROOT / "results" / "corrected" / "convergence_75gbps"
    results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # 9. Ham sonuç ve yakınsama dosyalarını kaydet.
    results_path = (
        results_dir / "load75_gwo_per_matrix.csv"
    )

    convergence_path = (
        results_dir / "load75_gwo_convergence.csv"
    )

    summary_path = (
        results_dir / "load75_gwo_summary.csv"
    )

    results.to_csv(
        results_path,
        index=False
    )

    convergence.to_csv(
        convergence_path,
        index=False
    )

    # 10. Trafik modeli bazında özet istatistikleri hesapla.
    summary_rows = []

    for model, group in results.groupby(
        "traffic_model"
    ):

        feasible = group[
            group["feasible"]
        ]

        summary_rows.append({
            "traffic_model": model,
            "algorithm": "gwo_elitist",
            "matrices": len(group),
            "feasible_matrices":
                int(group["feasible"].sum()),
            "feasibility_ratio":
                float(group["feasible"].mean()),
            "mean_delay_feasible_only_ms": (
                float(feasible["average_delay_ms"].mean())
                if len(feasible)
                else float("nan")
            ),
            "mean_maximum_utilization_feasible_only": (
                float(feasible["maximum_utilization"].mean())
                if len(feasible)
                else float("nan")
            ),
            "mean_optimization_runtime_seconds":
                float(
                    group["optimization_runtime_seconds"].mean()
                ),
        })

    summary = pd.DataFrame(
        summary_rows
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    print("\n75 Gbps GWO validation summary")

    print(
        summary.round(6).to_string(
            index=False
        )
    )

    print("\nSaved:")
    print(results_path)
    print(convergence_path)
    print(summary_path)


if __name__ == "__main__":
    main()
