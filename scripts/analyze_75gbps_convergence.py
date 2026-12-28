
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "corrected" / "convergence_75gbps"

GA_FILE = RESULTS / "load75_ga_convergence.csv"
GWO_FILE = RESULTS / "load75_gwo_convergence.csv"

GA_FINAL_FILE = RESULTS / "load75_ga_convergence_final.csv"
GWO_FINAL_FILE = RESULTS / "load75_gwo_per_matrix.csv"

OUTPUT_DIR = RESULTS / "analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def parse_bool(value):

    if isinstance(value, bool):
        return value

    if pd.isna(value):
        return False

    if isinstance(value, (int, float)):
        return bool(value)

    return str(value).strip().lower() in {
        "true", "1", "yes", "y"
    }


def load_convergence_file(path, algorithm):

    if not path.exists():
        raise FileNotFoundError(
            f"Dosya bulunamadı: {path}"
        )

    df = pd.read_csv(path)

    # GA uses generation; GWO uses iteration.
    if "generation" not in df.columns:

        if "iteration" in df.columns:
            df = df.rename(
                columns={"iteration": "generation"}
            )

        else:
            raise ValueError(
                f"{path.name}: generation/iteration alanı yok. "
                f"Mevcut sütunlar: {list(df.columns)}"
            )

    required = {
        "traffic_model",
        "matrix_id",
        "generation",
        "best_average_delay_ms",
        "best_feasible",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{path.name}: eksik sütunlar: {sorted(missing)}"
        )

    df["traffic_model"] = (
        df["traffic_model"].astype(str).str.lower()
    )

    df["matrix_id"] = pd.to_numeric(
        df["matrix_id"], errors="raise"
    ).astype(int)

    df["generation"] = pd.to_numeric(
        df["generation"], errors="raise"
    ).astype(int)

    df["best_average_delay_ms"] = pd.to_numeric(
        df["best_average_delay_ms"], errors="coerce"
    )

    df["best_feasible"] = (
        df["best_feasible"].map(parse_bool)
    )

    df["algorithm"] = algorithm

    if df.duplicated(
        ["traffic_model", "matrix_id", "generation"]
    ).any():

        raise ValueError(
            f"{path.name}: aynı matris ve nesil için "
            "birden fazla kayıt bulundu."
        )

    return df


def load_final_data():

    ga = pd.read_csv(GA_FINAL_FILE)
    gwo = pd.read_csv(GWO_FINAL_FILE)

    ga["traffic_model"] = (
        ga["traffic_model"].astype(str).str.lower()
    )

    gwo["traffic_model"] = (
        gwo["traffic_model"].astype(str).str.lower()
    )

    # GWO per-matrix file may contain multiple algorithms.
    if "algorithm" in gwo.columns:

        gwo = gwo[
            gwo["algorithm"].astype(str).str.lower()
            .isin(["gwo", "gwo_elitist"])
        ].copy()

    return ga, gwo


def validate_final_generation(
    convergence,
    ga_final,
    gwo_final,
):

    print("\nFINAL RESULT VALIDATION")
    print("-" * 70)

    for model in ["uniform", "gravity"]:

        for algorithm, final_df in [
            ("GA", ga_final),
            ("GWO", gwo_final),
        ]:

            final_rows = convergence[
                (convergence["traffic_model"] == model)
                & (convergence["algorithm"] == algorithm)
            ]

            last_generation = final_rows["generation"].max()

            last_rows = final_rows[
                final_rows["generation"] == last_generation
            ]

            feasible = last_rows[
                last_rows["best_feasible"]
                & last_rows["best_average_delay_ms"].notna()
            ]

            expected = final_df[
                final_df["traffic_model"] == model
            ]

            if "feasible" in expected.columns:
                expected = expected[
                    expected["feasible"].map(parse_bool)
                ]

            if "average_delay_ms" not in expected.columns:
                print(
                    f"{model} {algorithm}: "
                    "Nihai dosyada average_delay_ms bulunamadı."
                )
                continue

            observed_mean = (
                feasible["best_average_delay_ms"].mean()
            )

            expected_mean = (
                pd.to_numeric(
                    expected["average_delay_ms"],
                    errors="coerce",
                ).mean()
            )

            difference = abs(
                observed_mean - expected_mean
            )

            print(
                f"{model:8s} {algorithm:3s} | "
                f"last_generation={last_generation:2d} | "
                f"convergence={observed_mean:.6f} ms | "
                f"final_csv={expected_mean:.6f} ms | "
                f"diff={difference:.8f} ms | "
                f"n={len(feasible)}"
            )


def prepare_paired_data(ga, gwo, model):

    ga_model = ga[
        (ga["traffic_model"] == model)
        & ga["best_feasible"]
        & ga["best_average_delay_ms"].notna()
    ][
        ["matrix_id", "generation", "best_average_delay_ms"]
    ].rename(
        columns={
            "best_average_delay_ms": "ga_delay_ms"
        }
    )

    gwo_model = gwo[
        (gwo["traffic_model"] == model)
        & gwo["best_feasible"]
        & gwo["best_average_delay_ms"].notna()
    ][
        ["matrix_id", "generation", "best_average_delay_ms"]
    ].rename(
        columns={
            "best_average_delay_ms": "gwo_delay_ms"
        }
    )

    paired = ga_model.merge(
        gwo_model,
        on=["matrix_id", "generation"],
        how="inner",
        validate="one_to_one",
    )

    if paired.empty:
        raise ValueError(
            f"{model}: GA ve GWO için ortak fizibil kayıt yok."
        )

    paired["ga_minus_gwo_ms"] = (
        paired["ga_delay_ms"] - paired["gwo_delay_ms"]
    )

    return paired


def summarize_by_generation(paired):

    rows = []

    for generation, group in paired.groupby("generation"):

        for algorithm, column in [
            ("GA", "ga_delay_ms"),
            ("GWO", "gwo_delay_ms"),
        ]:

            values = group[column].dropna()

            rows.append({
                "generation": generation,
                "algorithm": algorithm,
                "sample_size": len(values),
                "mean_delay_ms": values.mean(),
                "median_delay_ms": values.median(),
                "q25_delay_ms": values.quantile(0.25),
                "q75_delay_ms": values.quantile(0.75),
                "std_delay_ms": values.std(),
            })

    return pd.DataFrame(rows)


def plot_delay_convergence(summary, model):

    fig, ax = plt.subplots(figsize=(12, 7))

    for algorithm in ["GA", "GWO"]:

        data = summary[
            summary["algorithm"] == algorithm
        ].sort_values("generation")

        x = data["generation"].to_numpy()
        mean = data["mean_delay_ms"].to_numpy()
        q25 = data["q25_delay_ms"].to_numpy()
        q75 = data["q75_delay_ms"].to_numpy()

        ax.plot(
            x,
            mean,
            marker="o",
            markersize=3,
            linewidth=2,
            label=f"{algorithm} mean",
        )

        ax.fill_between(
            x,
            q25,
            q75,
            alpha=0.16,
            label=f"{algorithm} IQR",
        )

    ax.set_title(
        f"75 Gbps {model.capitalize()} Traffic: "
        "GA vs GWO Delay Convergence"
    )

    ax.set_xlabel("Generation / Iteration")
    ax.set_ylabel("Best Feasible Average Delay (ms)")

    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    path = OUTPUT_DIR / f"load75_{model}_delay_convergence.png"

    fig.savefig(path, dpi=200)
    plt.close(fig)

    print(f"Saved: {path}")


def plot_paired_difference(paired, model):

    summary = (
        paired.groupby("generation")["ga_minus_gwo_ms"]
        .agg(
            mean="mean",
            median="median",
            q25=lambda x: x.quantile(0.25),
            q75=lambda x: x.quantile(0.75),
            count="count",
        )
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(12, 6))

    x = summary["generation"].to_numpy()
    mean = summary["mean"].to_numpy()

    ax.plot(
        x,
        mean,
        marker="o",
        linewidth=2,
        label="GA delay - GWO delay",
    )

    ax.fill_between(
        x,
        summary["q25"].to_numpy(),
        summary["q75"].to_numpy(),
        alpha=0.2,
        label="IQR",
    )

    ax.axhline(
        0,
        linestyle="--",
        linewidth=1,
    )

    ax.set_title(
        f"75 Gbps {model.capitalize()} Traffic: "
        "Paired GA-GWO Delay Difference"
    )

    ax.set_xlabel("Generation / Iteration")
    ax.set_ylabel("GA delay - GWO delay (ms)")

    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    path = OUTPUT_DIR / f"load75_{model}_paired_difference.png"

    fig.savefig(path, dpi=200)
    plt.close(fig)

    return summary



def analyze_final_paired_results(ga_final, gwo_final, output_dir):
    """Compare final GA/GWO outputs on the same feasible traffic matrices."""
    rng = np.random.default_rng(20261224)
    rows = []

    for model in ("uniform", "gravity"):
        ga_model = ga_final[ga_final["traffic_model"] == model].copy()
        gwo_model = gwo_final[gwo_final["traffic_model"] == model].copy()

        paired = ga_model[
            ["matrix_id", "feasible", "average_delay_ms", "maximum_utilization"]
        ].merge(
            gwo_model[
                ["matrix_id", "feasible", "average_delay_ms", "maximum_utilization"]
            ],
            on="matrix_id",
            suffixes=("_ga", "_gwo"),
            validate="one_to_one",
        )
        paired = paired[
            paired["feasible_ga"].map(parse_bool)
            & paired["feasible_gwo"].map(parse_bool)
        ]

        for metric in ("average_delay_ms", "maximum_utilization"):
            difference = (
                paired[f"{metric}_ga"].to_numpy(dtype=float)
                - paired[f"{metric}_gwo"].to_numpy(dtype=float)
            )
            n = len(difference)
            if n == 0:
                continue

            p_value = (
                1.0
                if np.allclose(difference, 0.0)
                else float(stats.wilcoxon(difference, zero_method="wilcox").pvalue)
            )

            nonzero = difference[difference != 0.0]
            if len(nonzero):
                ranks = stats.rankdata(np.abs(nonzero), method="average")
                rank_biserial = float(
                    (ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum())
                    / ranks.sum()
                )
            else:
                rank_biserial = 0.0

            bootstrap_means = np.mean(
                rng.choice(difference, size=(10000, n), replace=True),
                axis=1,
            )
            ci_low, ci_high = np.quantile(bootstrap_means, [0.025, 0.975])

            rows.append({
                "traffic_model": model,
                "metric": metric,
                "n_paired_matrices": n,
                "ga_mean": float(paired[f"{metric}_ga"].mean()),
                "gwo_mean": float(paired[f"{metric}_gwo"].mean()),
                "mean_difference_ga_minus_gwo": float(difference.mean()),
                "median_difference_ga_minus_gwo": float(np.median(difference)),
                "bootstrap_95ci_low": float(ci_low),
                "bootstrap_95ci_high": float(ci_high),
                "wilcoxon_p_value": p_value,
                "rank_biserial_correlation": rank_biserial,
                "ga_lower_fraction": float(np.mean(difference < 0.0)),
                "gwo_lower_fraction": float(np.mean(difference > 0.0)),
                "equal_fraction": float(np.mean(np.isclose(difference, 0.0))),
            })

    results = pd.DataFrame(rows)
    results["p_value_bh"] = np.nan
    for _, indices in results.groupby("metric").groups.items():
        p_values = results.loc[indices, "wilcoxon_p_value"].to_numpy()
        order = np.argsort(p_values)
        sorted_p = p_values[order]
        count = len(sorted_p)
        adjusted = np.minimum.accumulate(
            (sorted_p * count / np.arange(1, count + 1))[::-1]
        )[::-1]
        adjusted = np.clip(adjusted, 0.0, 1.0)
        restored = np.empty(count)
        restored[order] = adjusted
        results.loc[indices, "p_value_bh"] = restored

    results["significant_bh_05"] = results["p_value_bh"] < 0.05
    output_file = output_dir / "load75_final_paired_tests.csv"
    results.to_csv(output_file, index=False)
    print("\nFINAL PAIRED STATISTICAL COMPARISON")
    print(results.round(6).to_string(index=False))
    print("Saved:", output_file)
    return results

def main():

    print("=" * 75)
    print("75 Gbps GA-GWO CONVERGENCE ANALYSIS")
    print("=" * 75)

    ga = load_convergence_file(
        GA_FILE,
        "GA",
    )

    gwo = load_convergence_file(
        GWO_FILE,
        "GWO",
    )

    print("\nDATA VALIDATION")
    print("-" * 70)

    for algorithm, df in [
        ("GA", ga),
        ("GWO", gwo),
    ]:

        for model in ["uniform", "gravity"]:

            subset = df[
                df["traffic_model"] == model
            ]

            print(
                f"{algorithm:3s} | {model:8s} | "
                f"matrices={subset['matrix_id'].nunique():3d} | "
                f"generations={subset['generation'].nunique():3d} | "
                f"records={len(subset):5d}"
            )

    combined = pd.concat(
        [ga, gwo],
        ignore_index=True,
    )

    ga_final, gwo_final = load_final_data()

    validate_final_generation(
        combined,
        ga_final,
        gwo_final,
    )

    analyze_final_paired_results(ga_final, gwo_final, OUTPUT_DIR)

    all_summaries = []
    all_differences = []

    for model in ["uniform", "gravity"]:

        paired = prepare_paired_data(
            ga,
            gwo,
            model,
        )

        summary = summarize_by_generation(
            paired
        )

        difference = plot_paired_difference(
            paired,
            model,
        )

        plot_delay_convergence(
            summary,
            model,
        )

        paired["traffic_model"] = model
        summary["traffic_model"] = model
        difference["traffic_model"] = model

        all_summaries.append(summary)
        all_differences.append(difference)

        print(f"\n{model.upper()} PAIRED ANALYSIS")
        print("-" * 70)

        print(
            "Generation | N | GA mean | GWO mean | "
            "GA-GWO mean"
        )

        for generation in sorted(
            paired["generation"].unique()
        ):

            row = paired[
                paired["generation"] == generation
            ]

            print(
                f"{generation:10d} | "
                f"{len(row):3d} | "
                f"{row['ga_delay_ms'].mean():8.6f} | "
                f"{row['gwo_delay_ms'].mean():8.6f} | "
                f"{row['ga_minus_gwo_ms'].mean():10.6f}"
            )

    summary_df = pd.concat(
        all_summaries,
        ignore_index=True,
    )

    difference_df = pd.concat(
        all_differences,
        ignore_index=True,
    )

    summary_df.to_csv(
        OUTPUT_DIR / "load75_convergence_summary.csv",
        index=False,
    )

    difference_df.to_csv(
        OUTPUT_DIR / "load75_paired_difference_summary.csv",
        index=False,
    )

    print("\n" + "=" * 75)
    print("ANALYSIS COMPLETED")
    print("=" * 75)

    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
