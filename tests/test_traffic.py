
import networkx as nx
import numpy as np

from src.traffic import (
    generate_traffic_matrices,
)


def create_test_graph():

    graph = nx.DiGraph()

    graph.add_edge(
        "A", "B",
        length_km=100
    )

    graph.add_edge(
        "B", "A",
        length_km=100
    )

    graph.add_edge(
        "B", "C",
        length_km=200
    )

    graph.add_edge(
        "C", "B",
        length_km=200
    )

    graph.add_edge(
        "A", "C",
        length_km=250
    )

    graph.add_edge(
        "C", "A",
        length_km=250
    )

    return graph


def test_uniform_matrix_generation():

    graph = create_test_graph()

    matrices = generate_traffic_matrices(
        graph,
        model="uniform",
        number_of_matrices=5,
        total_traffic_gbps=10.0
    )

    assert len(matrices) == 5

    for matrix in matrices:

        assert np.isclose(
            matrix.to_numpy().sum(),
            10.0
        )

        assert np.all(
            np.diag(matrix.to_numpy()) == 0
        )

        assert (matrix.to_numpy() >= 0).all()


def test_gravity_matrix_generation():

    graph = create_test_graph()

    matrices = generate_traffic_matrices(
        graph,
        model="gravity",
        number_of_matrices=5,
        total_traffic_gbps=10.0
    )

    assert len(matrices) == 5

    for matrix in matrices:

        assert np.isclose(
            matrix.to_numpy().sum(),
            10.0
        )

        assert np.all(
            np.diag(matrix.to_numpy()) == 0
        )

        assert (matrix.to_numpy() >= 0).all()


def test_traffic_matrix_reproducibility():

    graph = create_test_graph()

    first_run = generate_traffic_matrices(
        graph,
        model="uniform",
        number_of_matrices=3,
        random_seed=42
    )

    second_run = generate_traffic_matrices(
        graph,
        model="uniform",
        number_of_matrices=3,
        random_seed=42
    )

    for first, second in zip(first_run, second_run):

        assert np.allclose(
            first.to_numpy(),
            second.to_numpy()
        )


def test_normalize_traffic_matrix_rejects_negative_values():
    import pytest
    from src.traffic import normalize_traffic_matrix

    with pytest.raises(ValueError, match="negative"):
        normalize_traffic_matrix([[0.0, -1.0], [1.0, 0.0]], 10.0)


def test_normalize_traffic_matrix_rejects_non_finite_values():
    import pytest
    from src.traffic import normalize_traffic_matrix

    with pytest.raises(ValueError, match="non-finite"):
        normalize_traffic_matrix([[0.0, float("nan")], [1.0, 0.0]], 10.0)
