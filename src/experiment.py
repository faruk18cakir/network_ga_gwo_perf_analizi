
from pathlib import Path
from time import perf_counter
import math

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results" / "corrected" / "baseline"
TRAFFIC_DIR = PROJECT_ROOT / "results" / "corrected" / "generated_traffic"

from src.traffic import (
    generate_traffic_matrices,
    save_traffic_matrices,
)

from src.ga import GeneticAlgorithmOptimizer
from src.gwo import GreyWolfOptimizer

from src.dijkstra import (
    generate_dijkstra_paths,
    create_dijkstra_allocation,
)

from src.qos import (
    build_traffic_demands,
    create_equal_split_allocation,
    calculate_qos_metrics,
)

from src.paths import (
    generate_candidate_paths,
    validate_candidate_paths,
    calculate_path_length,
)


def save_candidate_paths(
    graph,
    candidate_paths,
    output_file
):
    """
    Bütün kaynak-hedef çiftleri için oluşturulan
    aday yolları CSV dosyasına kaydeder.
    """

    rows = []

    for (source, destination), paths in candidate_paths.items():

        for path_index, path in enumerate(paths, start=1):

            rows.append({
                "source": source,
                "destination": destination,
                "path_index": path_index,
                "path_nodes": " -> ".join(path),
                "path_length_km": calculate_path_length(
                    graph,
                    path
                ),
            })

    dataframe = pd.DataFrame(rows)

    dataframe.to_csv(
        output_file,
        index=False
    )

    return dataframe


def evaluate_traffic_model(
    graph,
    candidate_paths,
    model,
    number_of_matrices=200,
    total_traffic_gbps=10.0,
    random_seed=42
):
    """
    Belirtilen trafik modeli için:

    1. Trafik matrislerini üretir.
    2. Matrisleri CSV olarak kaydeder.
    3. Eşit trafik dağıtımını uygular.
    4. QoS metriklerini hesaplar.
    5. Her matrisin sonuçlarını kaydeder.

    """

    print()
    print("=" * 55)
    print(f"{model.upper()} TRAFFIC EXPERIMENT")
    print("=" * 55)

    matrices = generate_traffic_matrices(
        graph=graph,
        model=model,
        number_of_matrices=number_of_matrices,
        total_traffic_gbps=total_traffic_gbps,
        random_seed=random_seed
    )

    # Üretilen trafik matrislerini kaydet.
    save_traffic_matrices(
        matrices=matrices,
        model=model,
        output_directory=TRAFFIC_DIR
    )

    results = []

    for index, traffic_matrix in enumerate(matrices, start=1):

        # Trafik matrisini trafik taleplerine dönüştür.
        demands = build_traffic_demands(
            traffic_matrix
        )

        # Eşit trafik dağıtımını oluştur.
        allocation = create_equal_split_allocation(
            demands,
            candidate_paths
        )

        # QoS değerlerini hesapla.
        qos = calculate_qos_metrics(
            graph=graph,
            traffic_matrix=traffic_matrix,
            candidate_paths=candidate_paths,
            allocation=allocation
        )

        results.append({
            "traffic_model": model,
            "matrix_id": index,
            "feasible": qos["feasible"],
            "total_offered_traffic_gbps":
                qos["total_offered_traffic_gbps"],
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
        })

        if index % 25 == 0:
            print(
                f"{index}/{number_of_matrices} "
                "matris değerlendirildi."
            )

    return pd.DataFrame(results)


def create_experiment_summary(results):
    """
    Her trafik modeli için performans metriklerinin
    ortalama, standart sapma, minimum ve maksimum
    değerlerini hesaplar.
    """

    metrics = [
        "average_delay_ms",
        "maximum_utilization",
        "average_utilization",
        "average_packet_loss",
        "expected_goodput_gbps",
    ]
    if "optimization_runtime_seconds" in results.columns:
        metrics.append("optimization_runtime_seconds")

    summary = (
        results
        .groupby("traffic_model")[metrics]
        .agg(["mean", "std", "min", "max"])
    )

    return summary


def run_equal_split_experiment(
    graph,
    number_of_matrices=200,
    total_traffic_gbps=10.0,
    random_seed=42,
    k=3
):
    """
    Uniform ve Gravity trafik modelleri üzerinde
    eşit trafik dağıtımı deneyini çalıştırır.
    """

    results_directory = RESULTS_DIR

    results_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    # 1. Aday yolları yalnızca bir kez üret.
    print("Generating candidate paths...")

    candidate_paths = generate_candidate_paths(
        graph,
        k=k
    )

    validate_candidate_paths(
        graph,
        candidate_paths,
        k=k
    )

    print(
        f"Candidate paths generated: "
        f"{len(candidate_paths)} OD pairs"
    )

    # Aday yolları CSV olarak kaydet.
    path_dataframe = save_candidate_paths(
        graph,
        candidate_paths,
        results_directory / "candidate_paths.csv"
    )

    print(
        f"Total candidate paths: {len(path_dataframe)}"
    )

    # 2. Uniform trafik deneyini çalıştır.
    uniform_results = evaluate_traffic_model(
        graph=graph,
        candidate_paths=candidate_paths,
        model="uniform",
        number_of_matrices=number_of_matrices,
        total_traffic_gbps=total_traffic_gbps,
        random_seed=random_seed
    )

    # 3. Gravity trafik deneyini çalıştır.
    gravity_results = evaluate_traffic_model(
        graph=graph,
        candidate_paths=candidate_paths,
        model="gravity",
        number_of_matrices=number_of_matrices,
        total_traffic_gbps=total_traffic_gbps,
        random_seed=random_seed + 10000
    )

    # 4. İki deneyin sonuçlarını birleştir.
    all_results = pd.concat(
        [
            uniform_results,
            gravity_results
        ],
        ignore_index=True
    )

    # 5. Matris bazındaki sonuçları kaydet.
    all_results.to_csv(
        results_directory / "equal_split_per_matrix.csv",
        index=False
    )

    # 6. İstatistiksel özeti oluştur.
    summary = create_experiment_summary(
        all_results
    )

    summary.to_csv(
        results_directory / "equal_split_summary.csv"
    )

    # 7. Özet bilgileri ekrana yazdır.
    print()
    print("=" * 65)
    print("EQUAL SPLIT EXPERIMENT SUMMARY")
    print("=" * 65)

    print(summary.round(6).to_string())

    feasible_count = int(
        all_results["feasible"].sum()
    )

    total_count = len(all_results)

    print()
    print(
        f"Feasible matrices: {feasible_count}/{total_count}"
    )

    print()
    print("Experiment completed.")

    return all_results, summary


def run_dijkstra_experiment(
    graph,
    number_of_matrices=200,
    total_traffic_gbps=10.0,
    random_seed=42,
):
    """Evaluate single-shortest-path Dijkstra on the same traffic scenarios.

    The traffic generator and seeds intentionally match Stage 1: uniform uses
    ``random_seed`` and gravity uses ``random_seed + 10000``. This makes the
    per-matrix comparison paired and reproducible.
    """
    results_directory = RESULTS_DIR
    results_directory.mkdir(parents=True, exist_ok=True)

    print("\nGenerating Dijkstra shortest paths...")
    dijkstra_paths = generate_dijkstra_paths(graph)
    print(f"Dijkstra paths generated: {len(dijkstra_paths)} OD pairs")

    path_rows = []
    for (source, destination), paths in dijkstra_paths.items():
        path = paths[0]
        path_rows.append({
            "source": source,
            "destination": destination,
            "path_nodes": " -> ".join(path),
            "path_length_km": calculate_path_length(graph, path),
        })
    pd.DataFrame(path_rows).to_csv(
        results_directory / "dijkstra_paths.csv", index=False
    )

    model_results = []
    for model, seed in (("uniform", random_seed), ("gravity", random_seed + 10000)):
        print(f"\n{'=' * 55}\nDIJKSTRA – {model.upper()} TRAFFIC EXPERIMENT\n{'=' * 55}")
        matrices = generate_traffic_matrices(
            graph=graph,
            model=model,
            number_of_matrices=number_of_matrices,
            total_traffic_gbps=total_traffic_gbps,
            random_seed=seed,
        )

        rows = []
        for index, traffic_matrix in enumerate(matrices, start=1):
            demands = build_traffic_demands(traffic_matrix)
            allocation = create_dijkstra_allocation(demands, dijkstra_paths)
            qos = calculate_qos_metrics(
                graph=graph,
                traffic_matrix=traffic_matrix,
                candidate_paths=dijkstra_paths,
                allocation=allocation,
            )
            rows.append({
                "traffic_model": model,
                "matrix_id": index,
                "feasible": qos["feasible"],
                "total_offered_traffic_gbps": qos["total_offered_traffic_gbps"],
                "average_delay_ms": qos["average_delay_ms"],
                "maximum_utilization": qos["maximum_utilization"],
                "average_utilization": qos["average_utilization"],
                "average_packet_loss": qos["average_packet_loss"],
                "expected_goodput_gbps": qos["expected_goodput_gbps"],
            })
            if index % 25 == 0:
                print(f"{index}/{number_of_matrices} matris değerlendirildi.")
        model_results.append(pd.DataFrame(rows))

    all_results = pd.concat(model_results, ignore_index=True)
    all_results.to_csv(results_directory / "dijkstra_per_matrix.csv", index=False)
    summary = create_experiment_summary(all_results)
    summary.to_csv(results_directory / "dijkstra_summary.csv")

    print("\n" + "=" * 65)
    print("DIJKSTRA EXPERIMENT SUMMARY")
    print("=" * 65)
    print(summary.round(6).to_string())
    print(f"\nFeasible matrices: {int(all_results['feasible'].sum())}/{len(all_results)}")
    print("Dijkstra experiment completed.")
    return all_results, summary



def run_ga_experiment(
    graph,
    number_of_matrices=200,
    total_traffic_gbps=10.0,
    random_seed=42,
    k=3,
    population_size=30,
    generations=40,
):
    """Run the GA multipath optimizer on paired uniform/gravity matrices."""
    results_directory = RESULTS_DIR
    results_directory.mkdir(parents=True, exist_ok=True)

    print("\nGenerating candidate paths for GA...")
    candidate_paths = generate_candidate_paths(graph, k=k)
    validate_candidate_paths(graph, candidate_paths, k=k)
    print(f"GA candidate paths: {len(candidate_paths)} OD pairs / "
          f"{sum(len(paths) for paths in candidate_paths.values())} paths")

    model_results = []
    convergence_rows = []

    for model, traffic_seed, optimizer_seed_offset in (
        ("uniform", random_seed, 0),
        ("gravity", random_seed + 10000, 100000),
    ):
        print(f"\n{'=' * 55}\nGENETIC ALGORITHM – {model.upper()} TRAFFIC\n{'=' * 55}")
        matrices = generate_traffic_matrices(
            graph=graph,
            model=model,
            number_of_matrices=number_of_matrices,
            total_traffic_gbps=total_traffic_gbps,
            random_seed=traffic_seed,
        )

        rows = []
        for index, traffic_matrix in enumerate(matrices, start=1):
            demands = build_traffic_demands(traffic_matrix)
            optimizer = GeneticAlgorithmOptimizer(
                population_size=population_size,
                generations=generations,
                random_seed=random_seed + optimizer_seed_offset + index,
            )

            started = perf_counter()
            optimization = optimizer.optimize(
                graph=graph,
                traffic_matrix=traffic_matrix,
                demands=demands,
                candidate_paths=candidate_paths,
            )
            runtime_seconds = perf_counter() - started

            qos = calculate_qos_metrics(
                graph=graph,
                traffic_matrix=traffic_matrix,
                candidate_paths=candidate_paths,
                allocation=optimization["allocation"],
            )

            if optimization["feasible"] != qos["feasible"]:
                raise AssertionError("GA iç değerlendirmesi ile QoS doğrulaması uyuşmuyor.")
            if qos["feasible"] and not math.isclose(
                optimization["objective_value"],
                qos["average_delay_ms"],
                rel_tol=1e-8,
                abs_tol=1e-9,
            ):
                raise AssertionError("GA objective ile bağımsız QoS gecikmesi uyuşmuyor.")

            rows.append({
                "traffic_model": model,
                "matrix_id": index,
                "feasible": qos["feasible"],
                "total_offered_traffic_gbps": qos["total_offered_traffic_gbps"],
                "average_delay_ms": qos["average_delay_ms"],
                "maximum_utilization": qos["maximum_utilization"],
                "average_utilization": qos["average_utilization"],
                "average_packet_loss": qos["average_packet_loss"],
                "expected_goodput_gbps": qos["expected_goodput_gbps"],
                "optimization_runtime_seconds": runtime_seconds,
                "objective_value_ms": optimization["objective_value"],
            })

            for convergence_point in optimization["convergence"]:
                convergence_rows.append({
                    "traffic_model": model,
                    "matrix_id": index,
                    **convergence_point,
                })

            if index % 25 == 0:
                print(f"{index}/{number_of_matrices} matris optimize edildi.")

        model_results.append(pd.DataFrame(rows))

    all_results = pd.concat(model_results, ignore_index=True)
    all_results.to_csv(results_directory / "ga_per_matrix.csv", index=False)

    convergence = pd.DataFrame(convergence_rows)
    convergence.to_csv(results_directory / "ga_convergence.csv", index=False)

    summary = create_experiment_summary(all_results)
    summary.to_csv(results_directory / "ga_summary.csv")

    print("\n" + "=" * 65)
    print("GENETIC ALGORITHM EXPERIMENT SUMMARY")
    print("=" * 65)
    print(summary.round(6).to_string())
    print(f"\nFeasible matrices: {int(all_results['feasible'].sum())}/{len(all_results)}")
    print("GA experiment completed.")
    return all_results, summary


def run_gwo_experiment(
    graph,
    number_of_matrices=200,
    total_traffic_gbps=10.0,
    random_seed=42,
    k=3,
    population_size=30,
    iterations=40,
):
    """
    Run GWO on the same paired traffic matrices and objective as the GA.
    """

    results_directory = RESULTS_DIR
    results_directory.mkdir(parents=True, exist_ok=True)

    print("\nGenerating candidate paths for GWO...")

    candidate_paths = generate_candidate_paths(
        graph,
        k=k
    )

    validate_candidate_paths(
        graph,
        candidate_paths,
        k=k
    )

    print(
        f"GWO candidate paths: {len(candidate_paths)} OD pairs / "
        f"{sum(len(paths) for paths in candidate_paths.values())} paths"
    )

    model_results = []
    convergence_rows = []

    for model, traffic_seed, optimizer_seed_offset in (
        ("uniform", random_seed, 0),
        ("gravity", random_seed + 10000, 100000),
    ):

        print(
            f"\n{'=' * 55}\n"
            f"GREY WOLF OPTIMIZER – {model.upper()} TRAFFIC\n"
            f"{'=' * 55}"
        )

        matrices = generate_traffic_matrices(
            graph=graph,
            model=model,
            number_of_matrices=number_of_matrices,
            total_traffic_gbps=total_traffic_gbps,
            random_seed=traffic_seed,
        )

        rows = []

        for index, traffic_matrix in enumerate(matrices, start=1):

            demands = build_traffic_demands(
                traffic_matrix
            )

            optimizer = GreyWolfOptimizer(
                population_size=population_size,
                iterations=iterations,
                random_seed=(
                    random_seed
                    + optimizer_seed_offset
                    + index
                ),
            )

            started = perf_counter()

            optimization = optimizer.optimize(
                graph=graph,
                traffic_matrix=traffic_matrix,
                demands=demands,
                candidate_paths=candidate_paths,
            )

            runtime_seconds = perf_counter() - started

            qos = calculate_qos_metrics(
                graph=graph,
                traffic_matrix=traffic_matrix,
                candidate_paths=candidate_paths,
                allocation=optimization["allocation"],
            )

            if optimization["feasible"] != qos["feasible"]:
                raise AssertionError(
                    "GWO iç değerlendirmesi ile QoS doğrulaması uyuşmuyor."
                )
            if qos["feasible"] and not math.isclose(
                optimization["objective_value"],
                qos["average_delay_ms"],
                rel_tol=1e-8,
                abs_tol=1e-9,
            ):
                raise AssertionError("GWO objective ile bağımsız QoS gecikmesi uyuşmuyor.")

            rows.append({
                "traffic_model": model,
                "matrix_id": index,
                "feasible": qos["feasible"],
                "total_offered_traffic_gbps":
                    qos["total_offered_traffic_gbps"],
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
                "optimization_runtime_seconds":
                    runtime_seconds,
                "objective_value_ms":
                    optimization["objective_value"],
            })

            for convergence_point in optimization["convergence"]:

                convergence_rows.append({
                    "traffic_model": model,
                    "matrix_id": index,
                    **convergence_point,
                })

            if index % 25 == 0:
                print(
                    f"{index}/{number_of_matrices} "
                    "matris optimize edildi."
                )

        model_results.append(
            pd.DataFrame(rows)
        )

    all_results = pd.concat(
        model_results,
        ignore_index=True
    )

    all_results.to_csv(
        results_directory / "gwo_per_matrix.csv",
        index=False
    )

    convergence = pd.DataFrame(
        convergence_rows
    )

    convergence.to_csv(
        results_directory / "gwo_convergence.csv",
        index=False
    )

    summary = create_experiment_summary(
        all_results
    )

    summary.to_csv(
        results_directory / "gwo_summary.csv"
    )

    print("\n" + "=" * 65)
    print("GREY WOLF OPTIMIZER EXPERIMENT SUMMARY")
    print("=" * 65)

    print(
        summary.round(6).to_string()
    )

    print(
        f"\nFeasible matrices: "
        f"{int(all_results['feasible'].sum())}/{len(all_results)}"
    )

    print("GWO experiment completed.")

    return all_results, summary
