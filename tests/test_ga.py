import networkx as nx
import numpy as np
import pandas as pd

from src.ga import GeneticAlgorithmOptimizer
from src.paths import generate_candidate_paths
from src.qos import build_traffic_demands, calculate_qos_metrics, validate_allocation


def _small_problem():
    graph = nx.DiGraph()
    edges = [
        ("A", "B", 2.0), ("B", "A", 2.0),
        ("B", "C", 2.0), ("C", "B", 2.0),
        ("A", "C", 5.0), ("C", "A", 5.0),
    ]
    for u, v, length in edges:
        graph.add_edge(u, v, length_km=length, capacity_gbps=10.0)
    matrix = pd.DataFrame(
        [[0.0, 1.0, 2.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]],
        index=["A", "B", "C"],
        columns=["A", "B", "C"],
    )
    paths = generate_candidate_paths(graph, k=2)
    demands = build_traffic_demands(matrix)
    return graph, matrix, paths, demands


def test_ga_returns_valid_simplex_allocations_and_feasible_qos():
    graph, matrix, paths, demands = _small_problem()
    optimizer = GeneticAlgorithmOptimizer(
        population_size=8,
        generations=5,
        random_seed=7,
    )
    result = optimizer.optimize(graph, matrix, demands, paths)

    assert result["feasible"] is True
    assert validate_allocation(demands, paths, result["allocation"])
    qos = calculate_qos_metrics(graph, matrix, paths, result["allocation"])
    assert qos["feasible"] is True
    assert np.isclose(qos["average_delay_ms"], result["objective_value"])


def test_ga_is_reproducible_for_same_seed():
    graph, matrix, paths, demands = _small_problem()
    kwargs = dict(population_size=8, generations=4, random_seed=123)
    first = GeneticAlgorithmOptimizer(**kwargs).optimize(graph, matrix, demands, paths)
    second = GeneticAlgorithmOptimizer(**kwargs).optimize(graph, matrix, demands, paths)

    assert first["allocation"] == second["allocation"]
    assert first["objective_value"] == second["objective_value"]


def test_ga_convergence_contains_initial_and_final_generation():
    graph, matrix, paths, demands = _small_problem()
    result = GeneticAlgorithmOptimizer(
        population_size=8,
        generations=3,
        random_seed=11,
    ).optimize(graph, matrix, demands, paths)

    assert len(result["convergence"]) == 4
    assert result["convergence"][0]["generation"] == 0
    assert result["convergence"][-1]["generation"] == 3


def test_ga_keeps_shortest_path_baseline_as_an_initial_incumbent():
    from src.dijkstra import create_dijkstra_allocation, generate_dijkstra_paths

    graph, matrix, paths, demands = _small_problem()
    dijkstra_paths = generate_dijkstra_paths(graph)
    dijkstra_allocation = create_dijkstra_allocation(demands, dijkstra_paths)
    dijkstra_qos = calculate_qos_metrics(graph, matrix, dijkstra_paths, dijkstra_allocation)

    ga_result = GeneticAlgorithmOptimizer(
        population_size=8,
        generations=3,
        random_seed=19,
    ).optimize(graph, matrix, demands, paths)

    assert ga_result["feasible"]
    assert ga_result["objective_value"] <= dijkstra_qos["average_delay_ms"] + 1e-9
