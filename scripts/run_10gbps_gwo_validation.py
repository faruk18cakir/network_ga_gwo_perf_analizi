"""Re-run only the 10 Gbps GWO baseline to refresh timings after optimization.

This avoids rerunning Equal Split, Dijkstra and GA when only the GWO runtime
measurements need to be regenerated. Traffic seeds and optimizer seeds match
run_gwo_experiment() called by main.py.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.topology import load_physical_topology, to_bidirectional_digraph
from src.experiment import run_gwo_experiment


def main():
    graph = to_bidirectional_digraph(load_physical_topology())
    run_gwo_experiment(
        graph=graph,
        number_of_matrices=200,
        total_traffic_gbps=10.0,
        random_seed=42,
        k=3,
        population_size=30,
        iterations=40,
    )


if __name__ == "__main__":
    main()
