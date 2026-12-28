"""Cluster-aware statistical analysis for the five-seed GA/GWO experiment.

The experimental unit for inference is the traffic matrix (n=200), not
individual optimizer-seed runs (n=1,000), because five seed replicates reuse
the same matrix. Continuous metrics are paired within matrix and seed, then
averaged within matrix before inference. Delay/utilization are restricted to
seed pairs where both algorithms are feasible.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = (
    PROJECT_ROOT / "results" / "corrected" / "multi_seed_robustness"
    / "multi_seed_per_matrix.csv"
)
OUTPUT_DIR = (
    PROJECT_ROOT / "results" / "corrected" / "multi_seed_robustness"
    / "statistical_analysis"
)

EXPECTED_ROWS = 20_000
EXPECTED_MATRICES = 200
EXPECTED_SEEDS = 5
EXPECTED_MODELS = ("uniform", "gravity")
EXPECTED_LOADS = (10, 25, 50, 75, 100)
EXPECTED_ALGORITHMS = ("ga", "gwo")
METRICS = (
    "feasibility_rate",
    "average_delay_ms",
    "maximum_utilization",
    "average_utilization",
    "optimization_runtime_seconds",
)


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR correction, preserving NaN positions."""
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full(p_values.shape, np.nan, dtype=float)
    valid = np.flatnonzero(np.isfinite(p_values))
    if valid.size == 0:
        return adjusted

    order = np.argsort(p_values[valid])
    sorted_p = p_values[valid][order]
    n = sorted_p.size
    corrected = sorted_p * n / np.arange(1, n + 1)
    corrected = np.minimum.accumulate(corrected[::-1])[::-1]
    corrected = np.clip(corrected, 0.0, 1.0)

    restored = np.empty(n, dtype=float)
    restored[order] = corrected
    adjusted[valid] = restored
    return adjusted


def bootstrap_mean_ci(
    values: np.ndarray,
    *,
    rng: np.random.Generator,
    n_bootstrap: int = 5000,
) -> tuple[float, float]:
    """Percentile CI for a mean, resampling matrix-level units."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan, np.nan
    if values.size == 1:
        return float(values[0]), float(values[0])

    draws = rng.integers(0, values.size, size=(n_bootstrap, values.size))
    boot_means = values[draws].mean(axis=1)
    low, high = np.quantile(boot_means, [0.025, 0.975])
    return float(low), float(high)


def paired_test_summary(
    differences: np.ndarray,
    *,
    rng: np.random.Generator,
    n_bootstrap: int = 5000,
) -> dict:
    """Summarize GA-GWO differences across independent matrix units."""
    differences = np.asarray(differences, dtype=float)
    differences = differences[np.isfinite(differences)]
    n = int(differences.size)

    if n == 0:
        return {
            "n_matrices": 0,
            "mean_difference_ga_minus_gwo": np.nan,
            "median_difference_ga_minus_gwo": np.nan,
            "ci95_lower": np.nan,
            "ci95_upper": np.nan,
            "p_value": np.nan,
            "sign_test_p_value": np.nan,
            "rank_biserial_correlation": np.nan,
            "ga_lower_fraction": np.nan,
            "equal_fraction": np.nan,
            "gwo_lower_fraction": np.nan,
            "ga_lower_matrices": 0,
            "equal_matrices": 0,
            "gwo_lower_matrices": 0,
        }

    nonzero_for_sign = differences[np.abs(differences) > 1e-12]
    if nonzero_for_sign.size == 0:
        sign_test_p_value = 1.0
    else:
        positive_count = int(np.sum(nonzero_for_sign > 0))
        negative_count = int(np.sum(nonzero_for_sign < 0))
        sign_test_p_value = float(
            stats.binomtest(
                min(positive_count, negative_count),
                n=positive_count + negative_count,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )

    if np.allclose(differences, 0.0, rtol=0.0, atol=1e-12):
        p_value = 1.0
        rank_biserial = 0.0
    else:
        try:
            p_value = float(
                stats.wilcoxon(
                    differences,
                    zero_method="wilcox",
                    alternative="two-sided",
                    method="auto",
                ).pvalue
            )
        except ValueError:
            p_value = 1.0

        nonzero = differences[np.abs(differences) > 1e-12]
        if nonzero.size:
            ranks = stats.rankdata(np.abs(nonzero), method="average")
            positive = float(ranks[nonzero > 0].sum())
            negative = float(ranks[nonzero < 0].sum())
            rank_biserial = (positive - negative) / float(ranks.sum())
        else:
            rank_biserial = 0.0

    ci_low, ci_high = bootstrap_mean_ci(
        differences, rng=rng, n_bootstrap=n_bootstrap
    )
    return {
        "n_matrices": n,
        "mean_difference_ga_minus_gwo": float(np.mean(differences)),
        "median_difference_ga_minus_gwo": float(np.median(differences)),
        "ci95_lower": ci_low,
        "ci95_upper": ci_high,
        "p_value": p_value,
        "sign_test_p_value": sign_test_p_value,
        "rank_biserial_correlation": float(rank_biserial),
        "ga_lower_fraction": float(np.mean(differences < -1e-12)),
        "equal_fraction": float(np.mean(np.abs(differences) <= 1e-12)),
        "gwo_lower_fraction": float(np.mean(differences > 1e-12)),
        "ga_lower_matrices": int(np.sum(differences < -1e-12)),
        "equal_matrices": int(np.sum(np.abs(differences) <= 1e-12)),
        "gwo_lower_matrices": int(np.sum(differences > 1e-12)),
    }


def validate_input(data: pd.DataFrame) -> None:
    required = {
        "algorithm", "matrix_id", "traffic_model", "traffic_load_gbps",
        "seed_index", "seed_base", "optimizer_seed", "feasible",
        "average_delay_ms", "maximum_utilization", "average_utilization",
        "optimization_runtime_seconds",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if len(data) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS} rows, found {len(data)}."
        )

    key_cols = [
        "traffic_model", "traffic_load_gbps", "matrix_id",
        "algorithm", "seed_index",
    ]
    duplicate_count = int(data.duplicated(key_cols).sum())
    if duplicate_count:
        raise ValueError(f"Found {duplicate_count} duplicate experiment keys.")

    if set(data["algorithm"].unique()) != set(EXPECTED_ALGORITHMS):
        raise ValueError("Unexpected algorithm set.")
    if set(data["traffic_model"].unique()) != set(EXPECTED_MODELS):
        raise ValueError("Unexpected traffic-model set.")
    if set(data["traffic_load_gbps"].unique()) != set(EXPECTED_LOADS):
        raise ValueError("Unexpected traffic-load set.")

    expected_matrix_ids = set(range(1, EXPECTED_MATRICES + 1))
    for (model, load), group in data.groupby(["traffic_model", "traffic_load_gbps"]):
        if set(group["matrix_id"].unique()) != expected_matrix_ids:
            raise ValueError(f"Incomplete matrix IDs for {model}, {load} Gbps.")

    if set(data["seed_index"].unique()) != set(range(EXPECTED_SEEDS)):
        raise ValueError("Unexpected optimizer seed-index set.")

    counts = data.groupby(
        ["traffic_model", "traffic_load_gbps", "matrix_id", "algorithm"]
    )["seed_index"].nunique()
    if not (counts == EXPECTED_SEEDS).all():
        raise ValueError("Not every matrix/algorithm group has five seed replicates.")

    paired = data.pivot_table(
        index=["traffic_model", "traffic_load_gbps", "matrix_id", "seed_index"],
        columns="algorithm",
        values="optimizer_seed",
        aggfunc="count",
    )
    if paired.isna().any().any():
        raise ValueError("GA/GWO seed pairs are incomplete.")

    seed_values = data.pivot(
        index=["traffic_model", "traffic_load_gbps", "matrix_id", "seed_index"],
        columns="algorithm",
        values="optimizer_seed",
    )
    if not (seed_values["ga"] == seed_values["gwo"]).all():
        raise ValueError("GA/GWO optimizer seeds are not paired identically.")

    seed_bases = data.pivot(
        index=["traffic_model", "traffic_load_gbps", "matrix_id", "seed_index"],
        columns="algorithm",
        values="seed_base",
    )
    if not (seed_bases["ga"] == seed_bases["gwo"]).all():
        raise ValueError("GA/GWO seed-base pairing is inconsistent.")

    if (data["optimization_runtime_seconds"] <= 0).any():
        raise ValueError("Optimizer runtimes must be positive.")

    feasible = data["feasible"].astype(bool)
    if not np.isfinite(data.loc[feasible, "average_delay_ms"]).all():
        raise ValueError("Feasible runs must have finite average delay.")
    if not np.isinf(data.loc[~feasible, "average_delay_ms"]).all():
        raise ValueError("Infeasible runs must have infinite delay.")


def analyze_condition(
    subset: pd.DataFrame,
    *,
    traffic_model: str,
    load: int,
    rng: np.random.Generator,
    n_bootstrap: int = 5000,
) -> list[dict]:
    """Produce matrix-level paired tests for one traffic/load condition."""
    rows: list[dict] = []

    # Feasibility is aggregated to one success-rate value per matrix.
    feasibility = (
        subset.groupby(["matrix_id", "algorithm"])["feasible"]
        .mean()
        .unstack("algorithm")
        .reindex(columns=list(EXPECTED_ALGORITHMS))
    )
    feasibility_diff = (
        feasibility["ga"] - feasibility["gwo"]
    ).to_numpy(dtype=float)

    feasibility_stats = paired_test_summary(
        feasibility_diff, rng=rng, n_bootstrap=n_bootstrap
    )
    rows.append({
        "traffic_model": traffic_model,
        "traffic_load_gbps": load,
        "metric": "feasibility_rate",
        "paired_seed_runs": EXPECTED_MATRICES * EXPECTED_SEEDS,
        "mean_ga": float(feasibility["ga"].mean()),
        "mean_gwo": float(feasibility["gwo"].mean()),
        **feasibility_stats,
        "p_value_method": "Wilcoxon signed-rank on matrix-level differences",
        "interpretation": (
            "Positive GA-GWO difference favours GA feasibility. "
            "The bootstrap CI targets the mean matrix-level difference."
        ),
    })

    # Match every GA/GWO run using the same matrix and seed index.
    index_cols = ["matrix_id", "seed_index"]
    wide_feas = subset.pivot(
        index=index_cols, columns="algorithm", values="feasible"
    )
    continuous_metrics = [
        "average_delay_ms",
        "maximum_utilization",
        "average_utilization",
    ]

    for metric in continuous_metrics:
        wide = subset.pivot(
            index=index_cols, columns="algorithm", values=metric
        )
        common = wide_feas["ga"].astype(bool) & wide_feas["gwo"].astype(bool)
        paired = wide.loc[common, ["ga", "gwo"]].copy()
        paired["difference"] = paired["ga"] - paired["gwo"]

        # Each traffic matrix contributes one equally weighted mean paired
        # difference, preventing five seed replicates from acting as five
        # independent traffic matrices.
        matrix_diffs = paired.groupby(level="matrix_id")["difference"].mean()
        matrix_ga = paired.groupby(level="matrix_id")["ga"].mean()
        matrix_gwo = paired.groupby(level="matrix_id")["gwo"].mean()

        metric_stats = paired_test_summary(
            matrix_diffs.to_numpy(dtype=float),
            rng=rng,
            n_bootstrap=n_bootstrap,
        )
        rows.append({
            "traffic_model": traffic_model,
            "traffic_load_gbps": load,
            "metric": metric,
            "paired_seed_runs": int(len(paired)),
            "mean_ga": float(matrix_ga.mean()) if len(matrix_ga) else np.nan,
            "mean_gwo": float(matrix_gwo.mean()) if len(matrix_gwo) else np.nan,
            **metric_stats,
            "p_value_method": "Wilcoxon signed-rank on matrix-level differences",
            "interpretation": (
                "Positive GA-GWO difference favours GWO (lower metric); "
                "conditional on both algorithms being feasible. The bootstrap "
                "CI targets the mean matrix-level difference."
            ),
        })

    # Runtime is defined for every run and is averaged within each matrix.
    runtime = (
        subset.groupby(["matrix_id", "algorithm"])["optimization_runtime_seconds"]
        .mean()
        .unstack("algorithm")
    )
    runtime_diff = (
        runtime["ga"] - runtime["gwo"]
    ).to_numpy(dtype=float)
    runtime_stats = paired_test_summary(
        runtime_diff, rng=rng, n_bootstrap=n_bootstrap
    )
    rows.append({
        "traffic_model": traffic_model,
        "traffic_load_gbps": load,
        "metric": "optimization_runtime_seconds",
        "paired_seed_runs": EXPECTED_MATRICES * EXPECTED_SEEDS,
        "mean_ga": float(runtime["ga"].mean()),
        "mean_gwo": float(runtime["gwo"].mean()),
        **runtime_stats,
        "p_value_method": "Wilcoxon signed-rank on matrix-level differences",
        "interpretation": (
            "Positive GA-GWO difference means GWO has lower runtime. "
            "The bootstrap CI targets the mean matrix-level difference."
        ),
    })

    return rows


def build_seed_stability_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Summarize run-to-run variability within each fixed traffic matrix."""
    records = []
    keys = ["traffic_model", "traffic_load_gbps", "algorithm", "matrix_id"]
    for group_key, group in data.groupby(keys, sort=True):
        feasible = group[group["feasible"].astype(bool)]
        delay_sd = (
            float(feasible["average_delay_ms"].std())
            if len(feasible) >= 2 else np.nan
        )
        maxutil_sd = (
            float(feasible["maximum_utilization"].std())
            if len(feasible) >= 2 else np.nan
        )
        records.append({
            "traffic_model": group_key[0],
            "traffic_load_gbps": group_key[1],
            "algorithm": group_key[2],
            "matrix_id": group_key[3],
            "feasible_seed_runs": int(group["feasible"].sum()),
            "seed_feasibility_rate": float(group["feasible"].mean()),
            "within_matrix_delay_sd_ms": delay_sd,
            "within_matrix_max_utilization_sd": maxutil_sd,
        })

    matrix_level = pd.DataFrame(records)
    summary_records = []
    for (model, load, algorithm), group in matrix_level.groupby(
        ["traffic_model", "traffic_load_gbps", "algorithm"], sort=True
    ):
        delay_sd = group["within_matrix_delay_sd_ms"].dropna()
        util_sd = group["within_matrix_max_utilization_sd"].dropna()
        summary_records.append({
            "traffic_model": model,
            "traffic_load_gbps": load,
            "algorithm": algorithm,
            "matrices": int(group["matrix_id"].nunique()),
            "overall_seed_feasibility_ratio": float(
                group["seed_feasibility_rate"].mean()
            ),
            "matrices_all_5_seeds_feasible": int(
                (group["feasible_seed_runs"] == EXPECTED_SEEDS).sum()
            ),
            "matrices_with_0_feasible_seeds": int(
                (group["feasible_seed_runs"] == 0).sum()
            ),
            "matrices_with_2plus_feasible_seeds": int(
                (group["feasible_seed_runs"] >= 2).sum()
            ),
            "mean_within_matrix_delay_sd_ms": (
                float(delay_sd.mean()) if len(delay_sd) else np.nan
            ),
            "median_within_matrix_delay_sd_ms": (
                float(delay_sd.median()) if len(delay_sd) else np.nan
            ),
            "p90_within_matrix_delay_sd_ms": (
                float(delay_sd.quantile(0.90)) if len(delay_sd) else np.nan
            ),
            "mean_within_matrix_max_utilization_sd": (
                float(util_sd.mean()) if len(util_sd) else np.nan
            ),
        })
    return pd.DataFrame(summary_records)


def add_bh_adjustment(results: pd.DataFrame) -> pd.DataFrame:
    results = results.copy()
    results["p_value_bh"] = np.nan
    for metric, indexes in results.groupby("metric").groups.items():
        results.loc[indexes, "p_value_bh"] = benjamini_hochberg(
            results.loc[indexes, "p_value"].to_numpy(dtype=float)
        )
    results["significant_bh_05"] = results["p_value_bh"] < 0.05
    return results


def create_plots(
    data: pd.DataFrame,
    stability: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Create descriptive figures; statistical inference is in the CSV."""
    algorithms = list(EXPECTED_ALGORITHMS)
    for model in EXPECTED_MODELS:
        model_data = stability[stability["traffic_model"] == model]
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        metrics = [
            ("overall_seed_feasibility_ratio", "Feasibility ratio"),
            ("mean_within_matrix_delay_sd_ms", "Within-matrix seed SD of delay (ms)"),
            ("mean_within_matrix_max_utilization_sd", "Within-matrix seed SD of max utilization"),
        ]
        for ax, (column, ylabel) in zip(axes.flat[:3], metrics):
            for algorithm in algorithms:
                part = model_data[model_data["algorithm"] == algorithm].sort_values(
                    "traffic_load_gbps"
                )
                ax.plot(
                    part["traffic_load_gbps"],
                    part[column],
                    marker="o",
                    label=algorithm.upper(),
                )
            ax.set_xlabel("Aggregate offered load (Gbps)")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)
            ax.legend()

        runtime = (
            data[data["traffic_model"] == model]
            .groupby(["traffic_load_gbps", "algorithm"])[
                "optimization_runtime_seconds"
            ].mean()
            .reset_index()
        )
        ax = axes.flat[3]
        for algorithm in algorithms:
            part = runtime[runtime["algorithm"] == algorithm].sort_values(
                "traffic_load_gbps"
            )
            ax.plot(
                part["traffic_load_gbps"],
                part["optimization_runtime_seconds"],
                marker="o",
                label=algorithm.upper(),
            )
        ax.set_xlabel("Aggregate offered load (Gbps)")
        ax.set_ylabel("Mean runtime per optimizer run (s)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.suptitle(f"Five-seed robustness: {model.upper()} traffic")
        fig.tight_layout()
        fig.savefig(
            output_dir / f"multi_seed_robustness_{model}.png",
            dpi=220,
            bbox_inches="tight",
        )
        plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(INPUT_FILE)
    validate_input(data)

    rng = np.random.default_rng(20261224)
    records = []
    for model in EXPECTED_MODELS:
        for load in EXPECTED_LOADS:
            subset = data[
                (data["traffic_model"] == model)
                & (data["traffic_load_gbps"] == load)
            ].copy()
            if len(subset) != EXPECTED_MATRICES * EXPECTED_SEEDS * 2:
                raise ValueError(
                    f"Incomplete condition: {model}, {load} Gbps."
                )
            records.extend(
                analyze_condition(
                    subset,
                    traffic_model=model,
                    load=load,
                    rng=rng,
                )
            )

    paired = add_bh_adjustment(pd.DataFrame(records))
    stability = build_seed_stability_summary(data)

    paired.to_csv(
        OUTPUT_DIR / "multi_seed_paired_statistical_tests.csv",
        index=False,
    )
    stability.to_csv(
        OUTPUT_DIR / "multi_seed_seed_stability_summary.csv",
        index=False,
    )

    create_plots(data, stability, OUTPUT_DIR)

    print("Multi-seed statistical analysis completed.")
    print(f"Raw optimizer runs validated: {len(data):,}")
    print(f"Paired statistical comparisons: {len(paired)}")
    print(f"BH-significant comparisons: {int(paired['significant_bh_05'].sum())}")
    print(f"Outputs: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
