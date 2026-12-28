import networkx as nx
import numpy as np
import pandas as pd

from src.qos import (
    build_traffic_demands,
    create_equal_split_allocation,
    calculate_qos_metrics,
    calculate_link_qos,
)


def create_test_graph():

    graph = nx.DiGraph()

    edges = [
        ("A", "B", 100),
        ("B", "A", 100),
        ("B", "C", 100),
        ("C", "B", 100),
        ("A", "C", 250),
        ("C", "A", 250),
    ]

    for u, v, length in edges:

        graph.add_edge(
            u,
            v,
            length_km=length,
            capacity_gbps=10.0
        )

    return graph


def test_build_traffic_demands():

    matrix = pd.DataFrame(
        [
            [0.0, 1.0, 2.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        index=["A", "B", "C"],
        columns=["A", "B", "C"]
    )

    demands = build_traffic_demands(matrix)

    assert len(demands) == 2

    assert demands[0]["source"] == "A"
    assert demands[0]["destination"] == "B"
    assert demands[0]["demand_gbps"] == 1.0


def test_equal_split_allocation():

    graph = create_test_graph()

    matrix = pd.DataFrame(
        [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        index=["A", "B", "C"],
        columns=["A", "B", "C"]
    )

    from src.paths import generate_candidate_paths

    demands = build_traffic_demands(matrix)

    paths = generate_candidate_paths(
        graph,
        k=3
    )

    allocation = create_equal_split_allocation(
        demands,
        paths
    )

    fractions = allocation[("A", "C")]

    assert np.isclose(
        sum(fractions),
        1.0
    )

    assert len(fractions) == 2


def test_qos_metrics():

    graph = create_test_graph()

    matrix = pd.DataFrame(
        [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        index=["A", "B", "C"],
        columns=["A", "B", "C"]
    )

    from src.paths import generate_candidate_paths

    demands = build_traffic_demands(matrix)

    paths = generate_candidate_paths(
        graph,
        k=3
    )

    allocation = create_equal_split_allocation(
        demands,
        paths
    )

    results = calculate_qos_metrics(
        graph,
        matrix,
        paths,
        allocation
    )

    assert results["feasible"] is True

    assert np.isclose(
        results["total_offered_traffic_gbps"],
        1.0
    )

    assert results["average_delay_ms"] > 0

    assert results["maximum_utilization"] > 0

    assert np.isclose(
        results["average_packet_loss"],
        0.0
    )

    assert results["expected_goodput_gbps"] > 0

def test_topology_loss_probability_is_used_as_default():
    graph = nx.DiGraph()
    graph.add_edge(
        "A", "B", length_km=100.0, capacity_gbps=10.0,
        loss_probability=0.02,
    )
    link_results = calculate_link_qos(
        graph, {("A", "B"): 1.0}
    )
    assert np.isclose(link_results[("A", "B")]["loss_rate"], 0.02)


def test_explicit_link_loss_rate_overrides_topology_default():
    graph = nx.DiGraph()
    graph.add_edge(
        "A", "B", length_km=100.0, capacity_gbps=10.0,
        loss_probability=0.02,
    )
    link_results = calculate_link_qos(
        graph, {("A", "B"): 1.0}, {("A", "B"): 0.05}
    )
    assert np.isclose(link_results[("A", "B")]["loss_rate"], 0.05)


def test_unstable_queue_does_not_imply_total_packet_loss():
    from src.qos import calculate_path_qos

    link_results = {
        ("A", "B"): {
            "stable": False,
            "total_delay_ms": float("inf"),
            "loss_rate": 0.02,
        },
        ("B", "C"): {
            "stable": True,
            "total_delay_ms": 5.0,
            "loss_rate": 0.03,
        },
    }

    result = calculate_path_qos(["A", "B", "C"], link_results)

    assert result["stable"] is False
    assert np.isinf(result["delay_ms"])
    assert np.isclose(result["loss_rate"], 1.0 - (0.98 * 0.97))


def test_unstable_network_goodput_is_undefined_not_invented():
    graph = nx.DiGraph()
    graph.add_edge(
        "A", "B", length_km=100.0, capacity_gbps=10.0,
        loss_probability=0.02,
    )
    matrix = pd.DataFrame(
        [[0.0, 10.0], [0.0, 0.0]],
        index=["A", "B"], columns=["A", "B"],
    )
    paths = {("A", "B"): [["A", "B"]]}
    allocation = {("A", "B"): [1.0]}

    result = calculate_qos_metrics(graph, matrix, paths, allocation)

    assert result["feasible"] is False
    assert np.isinf(result["average_delay_ms"])
    assert np.isclose(result["average_packet_loss"], 0.02)
    assert result["goodput_defined"] is False
    assert np.isnan(result["expected_goodput_gbps"])


def test_zero_fraction_unstable_alternative_does_not_create_nan_for_demand():
    graph = nx.DiGraph()
    graph.add_edge("S", "T", length_km=100.0, capacity_gbps=10.0)
    graph.add_edge("S", "X", length_km=100.0, capacity_gbps=10.0)
    graph.add_edge("X", "Y", length_km=100.0, capacity_gbps=10.0)
    graph.add_edge("Y", "T", length_km=100.0, capacity_gbps=10.0)

    matrix = pd.DataFrame(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 10.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        index=["S", "T", "X", "Y"],
        columns=["S", "T", "X", "Y"],
    )
    paths = {
        ("S", "T"): [["S", "T"], ["S", "X", "Y", "T"]],
        ("X", "Y"): [["X", "Y"]],
    }
    allocation = {
        ("S", "T"): [1.0, 0.0],
        ("X", "Y"): [1.0],
    }

    result = calculate_qos_metrics(graph, matrix, paths, allocation)

    assert result["feasible"] is False
    assert np.isfinite(result["demand_results"][("S", "T")]["average_delay_ms"])
    assert np.isclose(result["demand_results"][("S", "T")]["loss_rate"], 0.0)
    assert not np.isnan(result["average_delay_ms"])


def test_build_traffic_demands_rejects_nonfinite_or_negative_values():
    import pytest

    nan_matrix = pd.DataFrame(
        [[0.0, np.nan], [0.0, 0.0]],
        index=["A", "B"], columns=["A", "B"],
    )
    negative_matrix = pd.DataFrame(
        [[0.0, -1.0], [0.0, 0.0]],
        index=["A", "B"], columns=["A", "B"],
    )

    with pytest.raises(ValueError, match="NaN or infinite"):
        build_traffic_demands(nan_matrix)
    with pytest.raises(ValueError, match="cannot be negative"):
        build_traffic_demands(negative_matrix)
