
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

POPULATION_SIZE = 30
CONVERGENCE_TOLERANCE = 0.01

INPUT_FILES = {
    "GA": RESULTS_DIR / "ga_convergence.csv",
    "GWO": RESULTS_DIR / "gwo_convergence.csv",
}


# ============================================================
# DATA LOADING AND NORMALIZATION
# ============================================================

def parse_boolean_column(series):
    """Convert CSV boolean representations into actual booleans."""

    if pd.api.types.is_bool_dtype(series):
        return series

    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
    }

    converted = series.astype(str).str.strip().str.lower().map(mapping)

    if converted.isna().any():
        invalid = series[converted.isna()].unique()
        raise ValueError(
            f"Boolean sütununda tanınmayan değerler: {invalid}"
        )

    return converted.astype(bool)


def load_one_algorithm(algorithm, file_path):

    if not file_path.exists():
        raise FileNotFoundError(
            f"Yakınsama dosyası bulunamadı: {file_path}"
        )

    data = pd.read_csv(file_path)

    # GA: generation
    # GWO: iteration
    if "generation" in data.columns:
        data["generation"] = pd.to_numeric(
            data["generation"],
            errors="raise",
        )

    elif "iteration" in data.columns:
        data["generation"] = pd.to_numeric(
            data["iteration"],
            errors="raise",
        )

    else:
        raise ValueError(
            f"{algorithm} dosyasında generation veya iteration "
            "sütunu bulunamadı."
        )

    required_columns = [
        "traffic_model",
        "matrix_id",
        "generation",
        "best_average_delay_ms",
        "best_feasible",
        "feasible_population",
    ]

    missing = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"{algorithm} dosyasında eksik sütunlar: {missing}\n"
            f"Mevcut sütunlar: {list(data.columns)}"
        )

    data["traffic_model"] = (
        data["traffic_model"].astype(str).str.lower()
    )

    data["matrix_id"] = pd.to_numeric(
        data["matrix_id"],
        errors="raise",
    ).astype(int)

    data["generation"] = pd.to_numeric(
        data["generation"],
        errors="raise",
    ).astype(int)

    data["best_average_delay_ms"] = pd.to_numeric(
        data["best_average_delay_ms"],
        errors="coerce",
    )

    data["feasible_population"] = pd.to_numeric(
        data["feasible_population"],
        errors="raise",
    )

    data["best_feasible"] = parse_boolean_column(
        data["best_feasible"]
    )

    if (data["feasible_population"] < 0).any():
        raise ValueError(
            f"{algorithm}: negatif feasible_population değeri bulundu."
        )

    if (data["feasible_population"] > POPULATION_SIZE).any():
        raise ValueError(
            f"{algorithm}: feasible_population değeri "
            f"{POPULATION_SIZE} değerini aşıyor. "
            "POPULATION_SIZE ayarını kontrol edin."
        )

    data["algorithm"] = algorithm

    return data


def load_convergence_data():

    frames = []

    for algorithm, file_path in INPUT_FILES.items():

        frames.append(
            load_one_algorithm(
                algorithm,
                file_path,
            )
        )

    data = pd.concat(
        frames,
        ignore_index=True,
    )

    duplicate_mask = data.duplicated(
        subset=[
            "algorithm",
            "traffic_model",
            "matrix_id",
            "generation",
        ],
        keep=False,
    )

    if duplicate_mask.any():
        raise ValueError(
            "Aynı algoritma, trafik modeli, matris ve nesil "
            "için birden fazla kayıt bulundu."
        )

    return data


# ============================================================
# DATA QUALITY CHECKS
# ============================================================

def validate_convergence_data(data):

    print("\nDATA VALIDATION")
    print("-" * 65)

    for algorithm in ("GA", "GWO"):

        subset = data[data["algorithm"] == algorithm]

        for model in ("uniform", "gravity"):

            model_data = subset[
                subset["traffic_model"] == model
            ]

            matrix_count = model_data["matrix_id"].nunique()

            generation_count = (
                model_data["generation"].nunique()
            )

            print(
                f"{algorithm:4s} | {model:8s} | "
                f"matrices={matrix_count:3d} | "
                f"generations={generation_count:3d}"
            )

            if model_data.empty:
                raise ValueError(
                    f"{algorithm} - {model} verisi bulunamadı."
                )

            counts = (
                model_data
                .groupby("matrix_id")["generation"]
                .nunique()
            )

            if counts.nunique() != 1:
                raise ValueError(
                    f"{algorithm} - {model}: "
                    "matrisler arasında nesil sayısı tutarsız."
                )


# ============================================================
# GENERATION-LEVEL SUMMARY
# ============================================================

def calculate_generation_summary(data):

    rows = []

    grouping = data.groupby(
        ["traffic_model", "algorithm", "generation"]
    )

    for (model, algorithm, generation), group in grouping:

        feasible_best = group[
            group["best_feasible"]
        ]

        if len(feasible_best) > 0:

            delays = feasible_best[
                "best_average_delay_ms"
            ].dropna()

            if len(delays) > 0:
                mean_delay = delays.mean()
                median_delay = delays.median()
                q25 = delays.quantile(0.25)
                q75 = delays.quantile(0.75)
                delay_std = delays.std()
            else:
                mean_delay = np.nan
                median_delay = np.nan
                q25 = np.nan
                q75 = np.nan
                delay_std = np.nan

        else:

            mean_delay = np.nan
            median_delay = np.nan
            q25 = np.nan
            q75 = np.nan
            delay_std = np.nan

        rows.append({
            "traffic_model": model,
            "algorithm": algorithm,
            "generation": generation,

            "matrix_count": len(group),

            "best_solution_feasible_ratio":
                group["best_feasible"].mean(),

            "mean_population_feasibility_ratio":
                (
                    group["feasible_population"]
                    / POPULATION_SIZE
                ).mean(),

            "mean_best_delay_ms": mean_delay,
            "median_best_delay_ms": median_delay,
            "delay_std_ms": delay_std,
            "delay_q25_ms": q25,
            "delay_q75_ms": q75,

            "feasible_matrix_count": len(feasible_best),
        })

    return pd.DataFrame(rows)


# ============================================================
# PER-MATRIX CONVERGENCE ANALYSIS
# ============================================================

def calculate_matrix_convergence(data):

    rows = []

    grouping = data.groupby(
        [
            "traffic_model",
            "algorithm",
            "matrix_id",
        ]
    )

    for (model, algorithm, matrix_id), group in grouping:

        group = group.sort_values("generation")

        feasible = group[
            group["best_feasible"]
            & group["best_average_delay_ms"].notna()
        ]

        if feasible.empty:
            rows.append({
                "traffic_model": model,
                "algorithm": algorithm,
                "matrix_id": matrix_id,
                "initial_feasible_delay_ms": np.nan,
                "final_best_delay_ms": np.nan,
                "improvement_percent": np.nan,
                "first_generation_within_1pct": np.nan,
                "final_feasible": False,
            })
            continue

        initial_delay = feasible.iloc[0][
            "best_average_delay_ms"
        ]

        final_delay = feasible.iloc[-1][
            "best_average_delay_ms"
        ]

        if initial_delay > 0:
            improvement = (
                (initial_delay - final_delay)
                / initial_delay
            ) * 100.0
        else:
            improvement = np.nan

        threshold = final_delay * (
            1.0 + CONVERGENCE_TOLERANCE
        )

        reached = feasible[
            feasible["best_average_delay_ms"] <= threshold
        ]

        first_generation = (
            int(reached.iloc[0]["generation"])
            if not reached.empty
            else np.nan
        )

        final_generation = group.iloc[-1]["generation"]

        final_feasible = bool(
            group.iloc[-1]["best_feasible"]
        )

        rows.append({
            "traffic_model": model,
            "algorithm": algorithm,
            "matrix_id": matrix_id,
            "initial_feasible_delay_ms": initial_delay,
            "final_best_delay_ms": final_delay,
            "improvement_percent": improvement,
            "first_generation_within_1pct":
                first_generation,
            "final_feasible": final_feasible,
            "final_generation": final_generation,
        })

    return pd.DataFrame(rows)


# ============================================================
# PLOT: DELAY CONVERGENCE
# ============================================================

def plot_delay_convergence(summary):

    for model in ("uniform", "gravity"):

        subset = summary[
            summary["traffic_model"] == model
        ]

        plt.figure(figsize=(11, 6))

        for algorithm in ("GA", "GWO"):

            algorithm_data = subset[
                subset["algorithm"] == algorithm
            ].sort_values("generation")

            x = algorithm_data["generation"]
            y = algorithm_data["mean_best_delay_ms"]

            lower = algorithm_data["delay_q25_ms"]
            upper = algorithm_data["delay_q75_ms"]

            plt.plot(
                x,
                y,
                linewidth=2,
                marker="o",
                markersize=3,
                label=algorithm,
            )

            plt.fill_between(
                x,
                lower,
                upper,
                alpha=0.15,
            )

        plt.xlabel("Generation / Iteration")
        plt.ylabel("Mean Best Feasible Delay (ms)")

        plt.title(
            f"{model.capitalize()} Traffic: "
            "GA vs GWO Delay Convergence"
        )

        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()

        output = (
            RESULTS_DIR
            / f"convergence_delay_{model}.png"
        )

        plt.savefig(output, dpi=300)
        plt.close()

        print(f"Saved: {output}")


# ============================================================
# PLOT: BEST-SOLUTION FEASIBILITY
# ============================================================

def plot_best_feasibility(summary):

    for model in ("uniform", "gravity"):

        subset = summary[
            summary["traffic_model"] == model
        ]

        plt.figure(figsize=(11, 6))

        for algorithm in ("GA", "GWO"):

            algorithm_data = subset[
                subset["algorithm"] == algorithm
            ].sort_values("generation")

            plt.plot(
                algorithm_data["generation"],
                algorithm_data[
                    "best_solution_feasible_ratio"
                ],
                linewidth=2,
                marker="o",
                markersize=3,
                label=algorithm,
            )

        plt.xlabel("Generation / Iteration")
        plt.ylabel("Best-Solution Feasibility Ratio")
        plt.ylim(-0.05, 1.05)

        plt.title(
            f"{model.capitalize()} Traffic: "
            "Best-Solution Feasibility"
        )

        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()

        output = (
            RESULTS_DIR
            / f"convergence_best_feasibility_{model}.png"
        )

        plt.savefig(output, dpi=300)
        plt.close()

        print(f"Saved: {output}")


# ============================================================
# PLOT: POPULATION FEASIBILITY
# ============================================================

def plot_population_feasibility(summary):

    for model in ("uniform", "gravity"):

        subset = summary[
            summary["traffic_model"] == model
        ]

        plt.figure(figsize=(11, 6))

        for algorithm in ("GA", "GWO"):

            algorithm_data = subset[
                subset["algorithm"] == algorithm
            ].sort_values("generation")

            plt.plot(
                algorithm_data["generation"],
                algorithm_data[
                    "mean_population_feasibility_ratio"
                ],
                linewidth=2,
                marker="o",
                markersize=3,
                label=algorithm,
            )

        plt.xlabel("Generation / Iteration")
        plt.ylabel("Mean Feasible Population Ratio")
        plt.ylim(-0.05, 1.05)

        plt.title(
            f"{model.capitalize()} Traffic: "
            "Population Feasibility"
        )

        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()

        output = (
            RESULTS_DIR
            / f"convergence_population_feasibility_{model}.png"
        )

        plt.savefig(output, dpi=300)
        plt.close()

        print(f"Saved: {output}")


# ============================================================
# FINAL SUMMARY
# ============================================================

def print_final_summary(generation_summary, matrix_summary):

    print("\nFINAL GENERATION SUMMARY")
    print("=" * 90)

    final_rows = (
        generation_summary
        .sort_values("generation")
        .groupby(
            ["traffic_model", "algorithm"],
            as_index=False,
        )
        .tail(1)
    )

    columns = [
        "traffic_model",
        "algorithm",
        "generation",
        "mean_best_delay_ms",
        "median_best_delay_ms",
        "best_solution_feasible_ratio",
        "mean_population_feasibility_ratio",
    ]

    print(
        final_rows[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nPER-MATRIX CONVERGENCE SUMMARY")
    print("=" * 90)

    matrix_summary_print = (
        matrix_summary
        .groupby(
            ["traffic_model", "algorithm"]
        )
        .agg(
            mean_improvement_percent=(
                "improvement_percent",
                "mean",
            ),
            median_improvement_percent=(
                "improvement_percent",
                "median",
            ),
            mean_generation_within_1pct=(
                "first_generation_within_1pct",
                "mean",
            ),
            median_generation_within_1pct=(
                "first_generation_within_1pct",
                "median",
            ),
            final_feasibility_ratio=(
                "final_feasible",
                "mean",
            ),
        )
        .reset_index()
    )

    print(
        matrix_summary_print
        .round(6)
        .to_string(index=False)
    )


# ============================================================
# MAIN
# ============================================================

def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 70)
    print("GA - GWO CONVERGENCE ANALYSIS")
    print("=" * 70)

    data = load_convergence_data()

    validate_convergence_data(data)

    generation_summary = calculate_generation_summary(
        data
    )

    matrix_summary = calculate_matrix_convergence(
        data
    )

    generation_summary.to_csv(
        RESULTS_DIR / "convergence_generation_summary.csv",
        index=False,
    )

    matrix_summary.to_csv(
        RESULTS_DIR / "convergence_per_matrix_summary.csv",
        index=False,
    )

    plot_delay_convergence(generation_summary)

    plot_best_feasibility(generation_summary)

    plot_population_feasibility(generation_summary)

    print_final_summary(
        generation_summary,
        matrix_summary,
    )

    print("\nConvergence analysis completed.")


if __name__ == "__main__":
    main()
