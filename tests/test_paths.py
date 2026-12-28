import networkx as nx

from src.paths import (
    generate_candidate_paths,
    validate_candidate_paths,
    calculate_path_length,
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
            length_km=length
        )

    return graph


def test_candidate_path_generation():

    graph = create_test_graph()

    paths = generate_candidate_paths(
        graph,
        k=3
    )

    assert len(paths) == 6

    assert validate_candidate_paths(
        graph,
        paths,
        k=3
    )


def test_candidate_path_count():

    graph = create_test_graph()

    paths = generate_candidate_paths(
        graph,
        k=2
    )

    for candidate_list in paths.values():

        assert 1 <= len(candidate_list) <= 2


def test_path_length_calculation():

    graph = create_test_graph()

    path = ["A", "B", "C"]

    length = calculate_path_length(
        graph,
        path
    )

    assert length == 200

def test_candidate_paths_are_sorted_and_complete():
    import pytest
    from src.paths import validate_candidate_paths

    graph = nx.DiGraph()
    graph.add_weighted_edges_from([
        ("A", "B", 1.0), ("B", "C", 1.0),
        ("A", "C", 3.0), ("C", "A", 1.0),
        ("C", "B", 1.0), ("B", "A", 3.0),
    ], weight="length_km")
    paths = generate_candidate_paths(graph, k=2)
    assert validate_candidate_paths(graph, paths, k=2)

    key = ("A", "C")
    paths[key] = list(reversed(paths[key]))
    with pytest.raises(AssertionError, match="ordered by length"):
        validate_candidate_paths(graph, paths, k=2)


def test_first_candidate_is_exact_dijkstra_path_when_shortest_paths_tie():
    graph = nx.DiGraph()
    nodes = ["A", "B", "C", "D"]
    for source in nodes:
        for destination in nodes:
            if source != destination:
                graph.add_edge(
                    source,
                    destination,
                    length_km=(2.0 if (source, destination) == ("A", "D") else 1.0),
                )
    # Make two equal-cost alternatives tie with the direct A->D route.
    graph["A"]["B"]["length_km"] = 1.0
    graph["B"]["D"]["length_km"] = 1.0
    graph["A"]["C"]["length_km"] = 1.0
    graph["C"]["D"]["length_km"] = 1.0

    paths = generate_candidate_paths(graph, k=2)
    expected = nx.dijkstra_path(graph, "A", "D", weight="length_km")
    assert paths[("A", "D")][0] == expected
    assert validate_candidate_paths(graph, paths, k=2)

    # Equal path lengths are not sufficient: index 0 must be the exact
    # deterministic Dijkstra route used by the GA/GWO incumbent.
    paths[("A", "D")] = list(reversed(paths[("A", "D")]))
    import pytest
    with pytest.raises(AssertionError, match="exactly match NetworkX Dijkstra"):
        validate_candidate_paths(graph, paths, k=2)
