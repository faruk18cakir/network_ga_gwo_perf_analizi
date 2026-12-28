import networkx as nx
import numpy as np
import pandas as pd

from src.dijkstra import (
    create_dijkstra_allocation,
    generate_dijkstra_paths,
)

from src.gwo import GreyWolfOptimizer

from src.paths import generate_candidate_paths

from src.qos import (
    build_traffic_demands,
    calculate_qos_metrics,
    validate_allocation,
)


def _small_problem():
    graph = nx.DiGraph()

    edges = [
        ("A", "B", 2.0),
        ("B", "A", 2.0),
        ("B", "C", 2.0),
        ("C", "B", 2.0),
        ("A", "C", 5.0),
        ("C", "A", 5.0),
    ]

    for u, v, length in edges:
        graph.add_edge(
            u,
            v,
            length_km=length,
            capacity_gbps=10.0,
            propagation_delay_ms=length / 200.0,
        )

    matrix = pd.DataFrame(
        [
            [0.0, 1.0, 2.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
        ],
        index=["A", "B", "C"],
        columns=["A", "B", "C"],
    )

    paths = generate_candidate_paths(graph, k=2)
    demands = build_traffic_demands(matrix)

    return graph, matrix, paths, demands


def test_gwo_returns_valid_simplex_allocations_and_feasible_qos():
    graph, matrix, paths, demands = _small_problem()

    result = GreyWolfOptimizer(
        population_size=8,
        iterations=5,
        random_seed=7,
    ).optimize(
        graph,
        matrix,
        demands,
        paths,
    )

    assert result["feasible"] is True

    assert validate_allocation(
        demands,
        paths,
        result["allocation"],
    )

    qos = calculate_qos_metrics(
        graph,
        matrix,
        paths,
        result["allocation"],
    )

    assert qos["feasible"] is True

    assert np.isclose(
        qos["average_delay_ms"],
        result["objective_value"],
    )


def test_gwo_is_reproducible_for_same_seed():
    graph, matrix, paths, demands = _small_problem()

    kwargs = {
        "population_size": 8,
        "iterations": 4,
        "random_seed": 123,
    }

    first = GreyWolfOptimizer(**kwargs).optimize(
        graph, matrix, demands, paths
    )

    second = GreyWolfOptimizer(**kwargs).optimize(
        graph, matrix, demands, paths
    )

    assert first["allocation"] == second["allocation"]

    assert (
        first["objective_value"]
        == second["objective_value"]
    )


def test_gwo_convergence_contains_initial_and_final_iteration():
    graph, matrix, paths, demands = _small_problem()

    result = GreyWolfOptimizer(
        population_size=8,
        iterations=3,
        random_seed=11,
    ).optimize(
        graph,
        matrix,
        demands,
        paths,
    )

    assert len(result["convergence"]) == 4

    assert result["convergence"][0]["iteration"] == 0

    assert result["convergence"][-1]["iteration"] == 3


def test_gwo_best_solution_is_not_worse_than_feasible_dijkstra_seed():
    graph, matrix, paths, demands = _small_problem()

    dijkstra_paths = generate_dijkstra_paths(graph)

    dijkstra_allocation = create_dijkstra_allocation(
        demands,
        dijkstra_paths,
    )

    dijkstra_qos = calculate_qos_metrics(
        graph,
        matrix,
        dijkstra_paths,
        dijkstra_allocation,
    )

    result = GreyWolfOptimizer(
        population_size=8,
        iterations=4,
        random_seed=19,
    ).optimize(
        graph,
        matrix,
        demands,
        paths,
    )

    assert result["feasible"]

    assert (
        result["objective_value"]
        <= dijkstra_qos["average_delay_ms"] + 1e-9
    )

def test_gwo_evaluates_population_once_per_iteration(monkeypatch):
    graph, matrix, paths, demands = _small_problem()
    optimizer = GreyWolfOptimizer(
        population_size=8, iterations=3, random_seed=5
    )
    original = optimizer._evaluate_population
    calls = {"count": 0}

    def counted(population, arrays):
        calls["count"] += 1
        return original(population, arrays)

    monkeypatch.setattr(optimizer, "_evaluate_population", counted)
    optimizer.optimize(graph, matrix, demands, paths)
    assert calls["count"] == 4  # initial population + 3 iterations
