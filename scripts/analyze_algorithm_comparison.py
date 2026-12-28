
"""
Paired statistical comparison of Equal Split, Dijkstra, GA and GWO.

Analyzes:
- 10 Gbps baseline experiments
- 75 Gbps stress experiments

Uses paired Wilcoxon signed-rank tests for continuous metrics
and exact McNemar tests for feasibility outcomes.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

ALGORITHMS = [
    "equal_split",
    "dijkstra",
    "ga",
    "gwo",
]

COMPARISONS = [
    ("equal_split", "dijkstra"),
    ("dijkstra", "ga"),
    ("dijkstra", "gwo"),
    ("ga", "gwo"),
]


def load_baseline_results():

    files = {
        "equal_split": "equal_split_per_matrix.csv",
        "dijkstra": "dijkstra_per_matrix.csv",
        "ga": "ga_per_matrix.csv",
        "gwo": "gwo_per_matrix.csv",
    }

    frames = []

    for algorithm, filename in files.items():

        path = RESULTS_DIR / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Sonuç dosyası bulunamadı: {path}"
            )

        data = pd.read_csv(path)
        data["algorithm"] = algorithm

        frames.append(data)

    return pd.concat(
        frames,
        ignore_index=True
    )


def load_stress_results():

    baseline_path = RESULTS_DIR / "load75_per_matrix.csv"
    gwo_path = RESULTS_DIR / "load75_gwo_per_matrix.csv"

    for path in (baseline_path, gwo_path):

        if not path.exists():
            raise FileNotFoundError(
                f"Sonuç dosyası bulunamadı: {path}"
            )

    baseline = pd.read_csv(baseline_path)
    gwo = pd.read_csv(gwo_path)

    baseline = baseline.copy()
    gwo = gwo.copy()

    # GWO-only dosyasındaki algoritma adını standartlaştır.
    gwo["algorithm"] = "gwo"

    # Önceki stres testi dosyasında algoritma adları:
    # equal_split, dijkstra, ga.
    baseline["algorithm"] = (
        baseline["algorithm"].replace({
            "gwo_elitist": "gwo"
        })
    )

    return pd.concat(
        [baseline, gwo],
        ignore_index=True
    )


def paired_wilcoxon(
    first,
    second,
    metric
):

    columns = [
        "traffic_model",
        "matrix_id",
        metric,
    ]

    first_data = first[columns].rename(
        columns={metric: "first_value"}
    )

    second_data = second[columns].rename(
        columns={metric: "second_value"}
    )

    paired = first_data.merge(
        second_data,
        on=["traffic_model", "matrix_id"],
        how="inner"
    )

    paired = paired.dropna(
        subset=["first_value", "second_value"]
    )

    if len(paired) < 2:
        return None

    differences = (
        paired["first_value"].to_numpy()
        - paired["second_value"].to_numpy()
    )

    # Remove negligible floating-point differences.
    differences[
        np.abs(differences) <= 1e-10
    ] = 0.0

    if np.all(differences == 0):
        statistic = 0.0
        p_value = 1.0

    else:
        test = wilcoxon(
            differences,
            alternative="two-sided",
            zero_method="wilcox",
            method="approx",
        )

        statistic = float(test.statistic)
        p_value = float(test.pvalue)

    return {
        "sample_size": len(paired),
        "mean_first": float(
            paired["first_value"].mean()
        ),
        "mean_second": float(
            paired["second_value"].mean()
        ),
        "mean_difference_first_minus_second": float(
            differences.mean()
        ),
        "median_difference_first_minus_second": float(
            np.median(differences)
        ),
        "wilcoxon_statistic": statistic,
        "p_value": p_value,
    }


def paired_feasibility_test(
    first,
    second
):

    columns = [
        "traffic_model",
        "matrix_id",
        "feasible",
    ]

    first_data = first[columns].rename(
        columns={"feasible": "first_feasible"}
    )

    second_data = second[columns].rename(
        columns={"feasible": "second_feasible"}
    )

    paired = first_data.merge(
        second_data,
        on=["traffic_model", "matrix_id"],
        how="inner"
    )

    if paired.empty:
        return None

    first_only = (
        paired["first_feasible"].astype(bool)
        & ~paired["second_feasible"].astype(bool)
    ).sum()

    second_only = (
        ~paired["first_feasible"].astype(bool)
        & paired["second_feasible"].astype(bool)
    ).sum()

    discordant = int(first_only + second_only)

    if discordant == 0:
        p_value = 1.0
    else:
        p_value = float(
            binomtest(
                int(first_only),
                discordant,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )

    return {
        "sample_size": len(paired),
        "first_only_feasible": int(first_only),
        "second_only_feasible": int(second_only),
        "discordant_pairs": discordant,
        "p_value": p_value,
    }


def benjamini_hochberg(values):

    values = np.asarray(
        values,
        dtype=float
    )

    adjusted = np.full(
        len(values),
        np.nan
    )

    valid_indices = np.where(
        np.isfinite(values)
    )[0]

    if len(valid_indices) == 0:
        return adjusted

    valid_p = values[valid_indices]

    order = np.argsort(valid_p)
    sorted_p = valid_p[order]

    n = len(sorted_p)

    corrected = (
        sorted_p
        * n
        / np.arange(1, n + 1)
    )

    corrected = np.minimum.accumulate(
        corrected[::-1]
    )[::-1]

    corrected = np.clip(
        corrected,
        0,
        1
    )

    restored = np.empty(n)
    restored[order] = corrected

    adjusted[valid_indices] = restored

    return adjusted


def analyze_dataset(
    dataset_name,
    results
):

    output_rows = []

    for model in ("uniform", "gravity"):

        model_data = results[
            results["traffic_model"] == model
        ]

        for first_name, second_name in COMPARISONS:

            first = model_data[
                model_data["algorithm"] == first_name
            ]

            second = model_data[
                model_data["algorithm"] == second_name
            ]

            if first.empty or second.empty:
                continue

            # Fizibilite karşılaştırması.
            feasibility = paired_feasibility_test(
                first,
                second
            )

            if feasibility is not None:

                output_rows.append({
                    "dataset": dataset_name,
                    "traffic_model": model,
                    "comparison": (
                        f"{first_name} vs {second_name}"
                    ),
                    "metric": "feasibility",
                    **feasibility,
                })

            # Sürekli performans metrikleri.
            for metric in (
                "average_delay_ms",
                "maximum_utilization",
            ):

                first_feasible = first[
                    first["feasible"].astype(bool)
                ]

                second_feasible = second[
                    second["feasible"].astype(bool)
                ]

                # Yalnızca iki algoritmanın da fizibil
                # olduğu aynı matrisler karşılaştırılır.
                common_first = first_feasible.merge(
                    second_feasible[
                        ["matrix_id"]
                    ],
                    on="matrix_id",
                    how="inner"
                )

                common_second = second_feasible.merge(
                    first_feasible[
                        ["matrix_id"]
                    ],
                    on="matrix_id",
                    how="inner"
                )

                test_result = paired_wilcoxon(
                    common_first,
                    common_second,
                    metric
                )

                if test_result is not None:

                    output_rows.append({
                        "dataset": dataset_name,
                        "traffic_model": model,
                        "comparison": (
                            f"{first_name} vs {second_name}"
                        ),
                        "metric": metric,
                        **test_result,
                    })

            # Optimizasyon süresi yalnızca iki algoritmada
            # da süre ölçümü mevcutsa karşılaştırılır.
            if (
                "optimization_runtime_seconds" in first.columns
                and "optimization_runtime_seconds" in second.columns
            ):

                runtime_result = paired_wilcoxon(
                    first,
                    second,
                    "optimization_runtime_seconds"
                )

                if runtime_result is not None:

                    output_rows.append({
                        "dataset": dataset_name,
                        "traffic_model": model,
                        "comparison": (
                            f"{first_name} vs {second_name}"
                        ),
                        "metric": "optimization_runtime_seconds",
                        **runtime_result,
                    })

    return pd.DataFrame(output_rows)


def main():

    print("=" * 70)
    print("PAIRED STATISTICAL ALGORITHM COMPARISON")
    print("=" * 70)

    baseline = load_baseline_results()
    stress = load_stress_results()

    baseline_analysis = analyze_dataset(
        "10Gbps",
        baseline
    )

    stress_analysis = analyze_dataset(
        "75Gbps",
        stress
    )

    combined = pd.concat(
        [
            baseline_analysis,
            stress_analysis,
        ],
        ignore_index=True
    )

    if combined.empty:
        raise RuntimeError(
            "İstatistiksel analiz için sonuç üretilemedi."
        )

    # Çoklu karşılaştırmalarda yanlış pozitif riskini
    # azaltmak için Benjamini-Hochberg düzeltmesi.
    combined["adjusted_p_value"] = np.nan

    for _, indices in combined.groupby(
        ["dataset", "traffic_model", "metric"]
    ).groups.items():

        combined.loc[
            indices,
            "adjusted_p_value"
        ] = benjamini_hochberg(
            combined.loc[
                indices,
                "p_value"
            ].to_numpy()
        )

    output_path = (
        RESULTS_DIR / "paired_statistical_comparison.csv"
    )

    combined.to_csv(
        output_path,
        index=False
    )

    display_columns = [
        "dataset",
        "traffic_model",
        "comparison",
        "metric",
        "sample_size",
        "mean_difference_first_minus_second",
        "p_value",
        "adjusted_p_value",
    ]

    available_columns = [
        column
        for column in display_columns
        if column in combined.columns
    ]

    print(
        combined[available_columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nAnalysis saved:")
    print(output_path)


if __name__ == "__main__":
    main()