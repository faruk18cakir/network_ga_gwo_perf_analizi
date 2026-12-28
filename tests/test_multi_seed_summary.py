import pandas as pd

from scripts.run_multi_seed_robustness import build_summaries


def test_multi_seed_summary_uses_seed_replicates_not_derived_unique_seed():
    rows = []
    for matrix_id in (1, 2):
        for seed_index, seed_base in enumerate((42, 1042, 2042, 3042, 4042)):
            for algorithm in ("ga", "gwo"):
                rows.append({
                    "traffic_load_gbps": 75,
                    "traffic_model": "uniform",
                    "algorithm": algorithm,
                    "matrix_id": matrix_id,
                    "seed_index": seed_index,
                    "seed_base": seed_base,
                    "optimizer_seed": seed_base + matrix_id,
                    "feasible": True,
                    "average_delay_ms": 10.0 + seed_index,
                    "maximum_utilization": 0.8,
                    "average_utilization": 0.4,
                    "average_packet_loss": 0.0,
                    "expected_goodput_gbps": 75.0,
                    "goodput_defined": True,
                    "optimization_runtime_seconds": 0.1,
                })

    overall, by_seed, by_matrix = build_summaries(pd.DataFrame(rows))

    assert len(overall) == 2
    assert len(by_seed) == 10
    assert len(by_matrix) == 4
    assert set(by_seed["optimizer_runs"]) == {2}
    assert set(by_matrix["optimizer_runs"]) == {5}
    assert set(overall["optimizer_runs"]) == {10}
