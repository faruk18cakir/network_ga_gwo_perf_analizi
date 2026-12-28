import numpy as np
import pandas as pd

from scripts.analyze_multi_seed_robustness import (
    analyze_condition,
    benjamini_hochberg,
    build_seed_stability_summary,
    paired_test_summary,
)


def test_benjamini_hochberg_preserves_nan_and_original_order():
    adjusted = benjamini_hochberg(np.array([0.01, 0.04, np.nan, 0.03]))
    assert np.allclose(adjusted[[0, 1, 3]], [0.03, 0.04, 0.04])
    assert np.isnan(adjusted[2])


def test_paired_test_summary_handles_all_zero_differences():
    result = paired_test_summary(
        np.zeros(20),
        rng=np.random.default_rng(1),
        n_bootstrap=200,
    )
    assert result["n_matrices"] == 20
    assert result["mean_difference_ga_minus_gwo"] == 0.0
    assert result["p_value"] == 1.0
    assert result["rank_biserial_correlation"] == 0.0
    assert result["ci95_lower"] == 0.0
    assert result["ci95_upper"] == 0.0


def test_seed_stability_summary_is_matrix_level():
    rows = []
    for algorithm, delays in {
        "ga": [[1.0, 2.0, 3.0, 4.0, 5.0], [4.0, np.nan, np.nan, np.nan, np.nan]],
        "gwo": [[1.0, 1.0, 1.0, 1.0, 1.0], [4.0, 4.0, 4.0, 4.0, 4.0]],
    }.items():
        for matrix_id, matrix_delays in enumerate(delays, start=1):
            for seed_index, delay in enumerate(matrix_delays):
                feasible = np.isfinite(delay)
                rows.append({
                    "traffic_model": "uniform",
                    "traffic_load_gbps": 10,
                    "algorithm": algorithm,
                    "matrix_id": matrix_id,
                    "seed_index": seed_index,
                    "feasible": feasible,
                    "average_delay_ms": delay if feasible else np.inf,
                    "maximum_utilization": 0.5 if feasible else 1.1,
                })
    summary = build_seed_stability_summary(pd.DataFrame(rows))
    ga = summary[summary.algorithm == "ga"].iloc[0]
    gwo = summary[summary.algorithm == "gwo"].iloc[0]
    assert ga["matrices_all_5_seeds_feasible"] == 1
    assert ga["matrices_with_0_feasible_seeds"] == 0
    assert np.isclose(ga["mean_within_matrix_delay_sd_ms"], np.std([1, 2, 3, 4, 5], ddof=1))
    assert np.isclose(gwo["mean_within_matrix_delay_sd_ms"], 0.0)


def test_condition_analysis_uses_shared_feasible_seed_pairs():
    rows = []
    for matrix_id in (1, 2, 3):
        for seed_index in (0, 1):
            for algorithm in ("ga", "gwo"):
                feasible = not (
                    matrix_id == 3 and algorithm == "ga" and seed_index == 1
                )
                delay = (
                    10.0 + matrix_id + (0.1 if algorithm == "ga" else 0.0)
                    if feasible else np.inf
                )
                rows.append({
                    "algorithm": algorithm,
                    "matrix_id": matrix_id,
                    "traffic_model": "uniform",
                    "traffic_load_gbps": 10,
                    "seed_index": seed_index,
                    "feasible": feasible,
                    "average_delay_ms": delay,
                    "maximum_utilization": 0.5,
                    "average_utilization": 0.2,
                    "optimization_runtime_seconds": (
                        0.2 if algorithm == "ga" else 0.1
                    ),
                })
    result = pd.DataFrame(analyze_condition(
        pd.DataFrame(rows),
        traffic_model="uniform",
        load=10,
        rng=np.random.default_rng(2),
        n_bootstrap=200,
    ))
    delay = result[result.metric == "average_delay_ms"].iloc[0]
    runtime = result[result.metric == "optimization_runtime_seconds"].iloc[0]
    assert delay["paired_seed_runs"] == 5
    assert delay["n_matrices"] == 3
    assert np.isclose(delay["mean_difference_ga_minus_gwo"], 0.1)
    assert np.isclose(runtime["mean_difference_ga_minus_gwo"], 0.1)
