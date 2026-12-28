import networkx as nx
import pandas as pd

from src.dijkstra import generate_dijkstra_paths, create_dijkstra_allocation
from src.qos import build_traffic_demands, calculate_qos_metrics


def test_dijkstra_returns_one_shortest_path_per_ordered_pair():
    graph = nx.DiGraph()
    graph.add_edge("A", "B", length_km=2, capacity_gbps=10.0)
    graph.add_edge("B", "A", length_km=2, capacity_gbps=10.0)
    graph.add_edge("B", "C", length_km=3, capacity_gbps=10.0)
    graph.add_edge("C", "B", length_km=3, capacity_gbps=10.0)
    graph.add_edge("A", "C", length_km=10, capacity_gbps=10.0)
    graph.add_edge("C", "A", length_km=10, capacity_gbps=10.0)

    paths = generate_dijkstra_paths(graph)

    assert len(paths) == 6
    assert paths[("A", "C")] == [["A", "B", "C"]]
    assert all(len(path_list) == 1 for path_list in paths.values())


def test_dijkstra_allocation_sends_all_demand_on_single_path():
    demands = [{"source": "A", "destination": "C", "demand_gbps": 2.5}]
    paths = {("A", "C"): [["A", "B", "C"]]}

    allocation = create_dijkstra_allocation(demands, paths)

    assert allocation == {("A", "C"): [1.0]}


def test_dijkstra_allocation_is_compatible_with_qos_evaluation():
    graph = nx.DiGraph()
    graph.add_edge("A", "B", length_km=100, capacity_gbps=10.0)
    graph.add_edge("B", "A", length_km=100, capacity_gbps=10.0)
    matrix = pd.DataFrame([[0.0, 1.0], [0.0, 0.0]], index=["A", "B"], columns=["A", "B"])
    paths = generate_dijkstra_paths(graph)
    demands = build_traffic_demands(matrix)
    allocation = create_dijkstra_allocation(demands, paths)

    result = calculate_qos_metrics(graph, matrix, paths, allocation)

    assert result["feasible"] is True
    assert result["total_offered_traffic_gbps"] == 1.0
