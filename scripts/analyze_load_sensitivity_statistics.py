
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


# ============================================================
# PATHS AND EXPERIMENT SETTINGS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "corrected"
    / "load_sensitivity"
    / "load_sensitivity_per_matrix.csv"
)

SUMMARY_FILE = (
    PROJECT_ROOT
    / "results"
    / "corrected"
    / "load_sensitivity"
    / "load_sensitivity_summary.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "corrected"
    / "load_sensitivity"
    / "statistical_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALGORITHMS = [
    "equal_split",
    "dijkstra",
    "ga",
    "gwo",
]

# Comparisons are intentionally selected to answer
# the main research questions.
COMPARISONS = [
    ("equal_split", "dijkstra"),
    ("dijkstra", "ga"),
    ("dijkstra", "gwo"),
    ("ga", "gwo"),
]

FEASIBLE_ONLY_METRICS = [
    "average_delay_ms",
    "maximum_utilization",
    "average_utilization",
    "expected_goodput_gbps",
]

ALL_METRICS = [
    "average_delay_ms",
    "maximum_utilization",
    "average_utilization",
    "average_packet_loss",
    "expected_goodput_gbps",
    "method_runtime_seconds",
]


# ============================================================
# BENJAMINI-HOCHBERG CORRECTION
# ============================================================

def benjamini_hochberg(p_values):
    """
    Benjamini-Hochberg FDR correction.

    Returns adjusted p-values in the original order.
    NaN values remain NaN.
    """

    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(p_values), np.nan)

    valid_indices = np.where(np.isfinite(p_values))[0]

    if len(valid_indices) == 0:
        return adjusted

    valid_p = p_values[valid_indices]
    order = np.argsort(valid_p)

    sorted_p = valid_p[order]
    n = len(sorted_p)

    corrected = sorted_p * n / np.arange(1, n + 1)

    # Enforce monotonicity from the largest rank backwards.
    corrected = np.minimum.accumulate(corrected[::-1])[::-1]
    corrected = np.clip(corrected, 0, 1)

    restored = np.empty(n)
    restored[order] = corrected

    adjusted[valid_indices] = restored

    return adjusted


# ============================================================
# PAIRED METRIC COMPARISON
# ============================================================

def compare_metric(
    subset,
    algorithm_a,
    algorithm_b,
    metric,
    feasible_only=False,
):
    """
    Paired Wilcoxon signed-rank comparison.

    Difference is calculated as:

        algorithm_a - algorithm_b

    Positive difference means algorithm_b has a lower value.
    """

    data_a = (
        subset[subset["algorithm"] == algorithm_a]
        .set_index("matrix_id")
    )

    data_b = (
        subset[subset["algorithm"] == algorithm_b]
        .set_index("matrix_id")
    )

    joined = data_a[
        [metric, "feasible"]
    ].join(
        data_b[[metric, "feasible"]],
        how="inner",
        lsuffix="_a",
        rsuffix="_b",
    )

    if feasible_only:
        common_feasible = (
            joined["feasible_a"].astype(bool)
            & joined["feasible_b"].astype(bool)
        )

        joined = joined.loc[common_feasible]

    joined = joined.replace(
        [np.inf, -np.inf],
        np.nan,
    ).dropna(
        subset=[f"{metric}_a", f"{metric}_b"]
    )

    values_a = joined[f"{metric}_a"].to_numpy(dtype=float)
    values_b = joined[f"{metric}_b"].to_numpy(dtype=float)

    
    differences = values_a - values_b

    # Remove negligible floating-point differences.
    differences[
        np.abs(differences) <= 1e-10
    ] = 0.0

    n = len(differences)

    if n == 0:
        return {
            "n_pairs": 0,
            "mean_difference_a_minus_b": np.nan,
            "median_difference_a_minus_b": np.nan,
            "p_value": np.nan,
            "a_lower_fraction": np.nan,
            "equal_fraction": np.nan,
            "rank_biserial_correlation": np.nan,
        }

    if np.all(differences == 0):
        p_value = 1.0
    else:
        _, p_value = stats.wilcoxon(
            differences,
            zero_method="wilcox",
            alternative="two-sided",
        )


    nonzero = differences[differences != 0]
    if len(nonzero):
        ranks = stats.rankdata(np.abs(nonzero), method="average")
        positive_rank_sum = float(ranks[nonzero > 0].sum())
        negative_rank_sum = float(ranks[nonzero < 0].sum())
        rank_biserial = (
            positive_rank_sum - negative_rank_sum
        ) / float(ranks.sum())
    else:
        rank_biserial = 0.0

    return {
        "n_pairs": n,
        "mean_difference_a_minus_b": float(
            np.mean(differences)
        ),
        "median_difference_a_minus_b": float(
            np.median(differences)
        ),
        "rank_biserial_correlation": float(rank_biserial),
        "p_value": float(p_value),
        "a_lower_fraction": float(
            np.mean(differences < 0)
        ),
        "equal_fraction": float(
            np.mean(np.isclose(differences, 0))
        ),
    }


# ============================================================
# PAIRED FEASIBILITY COMPARISON
# ============================================================

def compare_feasibility(
    subset,
    algorithm_a,
    algorithm_b,
):
    """
    Exact paired binomial test on discordant outcomes.

    a_only: A feasible, B infeasible.
    b_only: A infeasible, B feasible.
    """

    data_a = (
        subset[subset["algorithm"] == algorithm_a]
        .set_index("matrix_id")["feasible"]
        .astype(bool)
    )

    data_b = (
        subset[subset["algorithm"] == algorithm_b]
        .set_index("matrix_id")["feasible"]
        .astype(bool)
    )

    joined = pd.concat(
        [data_a.rename("a"), data_b.rename("b")],
        axis=1,
        join="inner",
    )

    a_only = int(
        (joined["a"] & ~joined["b"]).sum()
    )

    b_only = int(
        (~joined["a"] & joined["b"]).sum()
    )

    discordant = a_only + b_only

    if discordant == 0:
        p_value = 1.0
    else:
        p_value = stats.binomtest(
            min(a_only, b_only),
            n=discordant,
            p=0.5,
            alternative="two-sided",
        ).pvalue

    return {
        "n_pairs": len(joined),
        "a_feasibility_ratio": float(joined["a"].mean()),
        "b_feasibility_ratio": float(joined["b"].mean()),
        "a_only_feasible": a_only,
        "b_only_feasible": b_only,
        "p_value": float(p_value),
    }


# ============================================================
# STATISTICAL ANALYSIS
# ============================================================

def run_statistical_analysis(data):

    records = []

    grouping = [
        "traffic_load_gbps",
        "traffic_model",
    ]

    for (load, model), subset in data.groupby(grouping):

        print(
            f"Analyzing {load} Gbps - "
            f"{model.upper()}"
        )

        for algorithm_a, algorithm_b in COMPARISONS:

            # Feasibility comparison
            feasibility = compare_feasibility(
                subset,
                algorithm_a,
                algorithm_b,
            )

            records.append({
                "traffic_load_gbps": load,
                "traffic_model": model,
                "algorithm_a": algorithm_a,
                "algorithm_b": algorithm_b,
                "metric": "feasibility",
                **feasibility,
                "mean_difference_a_minus_b": np.nan,
                "median_difference_a_minus_b": np.nan,
                "a_lower_fraction": np.nan,
                "equal_fraction": np.nan,
            })

            # Continuous metric comparisons
            for metric in ALL_METRICS:

                feasible_only = (
                    metric in FEASIBLE_ONLY_METRICS
                )

                result = compare_metric(
                    subset,
                    algorithm_a,
                    algorithm_b,
                    metric,
                    feasible_only=feasible_only,
                )

                records.append({
                    "traffic_load_gbps": load,
                    "traffic_model": model,
                    "algorithm_a": algorithm_a,
                    "algorithm_b": algorithm_b,
                    "metric": metric,
                    **result,
                    "a_feasibility_ratio": np.nan,
                    "b_feasibility_ratio": np.nan,
                    "a_only_feasible": np.nan,
                    "b_only_feasible": np.nan,
                })

    results = pd.DataFrame(records)

    # Apply BH correction separately for each
    # algorithm comparison and metric.
    results["p_value_bh"] = np.nan

    for (algorithm_a, algorithm_b, metric), indices in (
        results.groupby(
            ["algorithm_a", "algorithm_b", "metric"]
        ).groups.items()
    ):

        p_values = results.loc[
            indices, "p_value"
        ].to_numpy()

        results.loc[
            indices, "p_value_bh"
        ] = benjamini_hochberg(p_values)

    results["significant_bh_05"] = (
        results["p_value_bh"] < 0.05
    )

    output_file = OUTPUT_DIR / "paired_statistical_tests.csv"

    results.to_csv(
        output_file,
        index=False,
    )

    print("\nStatistical results saved:")
    print(output_file)

    return results


# ============================================================
# PERFORMANCE PLOTS
# ============================================================

def create_performance_plots(summary):

    models = ["uniform", "gravity"]

    for model in models:

        subset = summary[
            summary["traffic_model"] == model
        ].copy()

        subset = subset.sort_values(
            "traffic_load_gbps"
        )

        fig, axes = plt.subplots(
            2,
            2,
            figsize=(14, 10),
        )

        metrics = [
            (
                "feasibility_ratio",
                "Feasibility Ratio",
                "Feasibility",
            ),
            (
                "mean_delay_feasible_only_ms",
                "Average Delay (ms)",
                "Delay",
            ),
            (
                "mean_maximum_utilization_feasible",
                "Maximum Link Utilization",
                "Maximum Utilization",
            ),
            (
                "mean_method_runtime_seconds",
                "Method Runtime (seconds)",
                "Runtime",
            ),
        ]

        for ax, (column, ylabel, title) in zip(
            axes.flat,
            metrics,
        ):

            for algorithm in ALGORITHMS:

                algorithm_data = subset[
                    subset["algorithm"] == algorithm
                ]

                ax.plot(
                    algorithm_data["traffic_load_gbps"],
                    algorithm_data[column],
                    marker="o",
                    label=algorithm.upper(),
                )

            ax.set_title(title)
            ax.set_xlabel("Traffic Load (Gbps)")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)
            ax.legend()

        fig.suptitle(
            f"Traffic Load Sensitivity - {model.upper()}",
            fontsize=14,
        )

        fig.tight_layout()

        output_file = (
            OUTPUT_DIR
            / f"load_sensitivity_{model}.png"
        )

        fig.savefig(
            output_file,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

        print("Plot saved:", output_file)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("LOAD SENSITIVITY STATISTICAL ANALYSIS")
    print("=" * 70)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    if not SUMMARY_FILE.exists():
        raise FileNotFoundError(
            f"Summary file not found: {SUMMARY_FILE}"
        )

    data = pd.read_csv(INPUT_FILE)
    summary = pd.read_csv(SUMMARY_FILE)

    required_columns = {
        "algorithm",
        "matrix_id",
        "feasible",
        "traffic_model",
        "traffic_load_gbps",
        *ALL_METRICS,
    }

    missing = required_columns - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    expected_rows = (
        5 * 2 * 4 * 200
    )

    if len(data) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} records, "
            f"found {len(data)}."
        )

    duplicate_count = data.duplicated(
        [
            "traffic_load_gbps",
            "traffic_model",
            "matrix_id",
            "algorithm",
        ]
    ).sum()

    if duplicate_count:
        raise ValueError(
            f"Found {duplicate_count} duplicate records."
        )

    print("Input records:", len(data))
    print("Output directory:", OUTPUT_DIR)

    results = run_statistical_analysis(data)

    create_performance_plots(summary)

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETED")
    print("=" * 70)

    print(
        "\nStatistical test records:",
        len(results),
    )

    print(
        "BH-significant results:",
        int(results["significant_bh_05"].sum()),
    )

    print("\nOutput files:")
    print(
        OUTPUT_DIR / "paired_statistical_tests.csv"
    )
    print(
        OUTPUT_DIR / "load_sensitivity_uniform.png"
    )
    print(
        OUTPUT_DIR / "load_sensitivity_gravity.png"
    )


if __name__ == "__main__":
    main()
