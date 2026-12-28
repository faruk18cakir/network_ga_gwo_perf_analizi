
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

OLD_FILE = RESULTS / "load75_per_matrix.csv"
NEW_FILE = RESULTS / "load75_ga_convergence_final.csv"


def main():

    old = pd.read_csv(OLD_FILE)
    new = pd.read_csv(NEW_FILE)

    old = old[
        old["algorithm"].astype(str).str.lower() == "ga"
    ].copy()

    keys = ["traffic_model", "matrix_id"]

    merged = old.merge(
        new,
        on=keys,
        suffixes=("_old", "_new"),
        validate="one_to_one",
    )

    metrics = [
        ("feasible", "feasible"),
        ("average_delay_ms", "average_delay_ms"),
        ("maximum_utilization", "maximum_utilization"),
        ("average_utilization", "average_utilization"),
    ]

    print("=" * 70)
    print("GA 75 Gbps REPRODUCIBILITY VALIDATION")
    print("=" * 70)

    print(f"Matched matrices: {len(merged)}")

    all_match = True

    for old_column, new_column in metrics:

        first = merged[f"{old_column}_old"]
        second = merged[f"{new_column}_new"]

        if old_column == "feasible":

            matches = (
                first.astype(bool).to_numpy()
                == second.astype(bool).to_numpy()
            )

        else:

            matches = np.isclose(
                pd.to_numeric(first).to_numpy(),
                pd.to_numeric(second).to_numpy(),
                rtol=1e-8,
                atol=1e-10,
                equal_nan=True,
            )

        match_count = int(matches.sum())

        print(
            f"{old_column}: "
            f"{match_count}/{len(merged)} eşleşme"
        )

        if not matches.all():
            all_match = False

            print(
                "  Maksimum mutlak fark:",
                np.nanmax(
                    np.abs(
                        pd.to_numeric(first).to_numpy()
                        - pd.to_numeric(second).to_numpy()
                    )
                )
            )

    print("-" * 70)

    if all_match and len(merged) == 400:
        print("PASS: Eski ve yeni GA sonuçları tutarlı.")
    else:
        print("WARNING: Sonuçlar tam olarak eşleşmedi.")
        print("Deney tohumları ve parametreleri incelenmeli.")


if __name__ == "__main__":
    main()

