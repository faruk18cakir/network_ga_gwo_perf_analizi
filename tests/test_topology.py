import networkx as nx
from src.topology import (
    load_physical_topology,
    to_bidirectional_digraph,
    validate_topology,
    propagation_delay_ms,
)

def test_topology_structure():
    g = load_physical_topology()
    assert validate_topology(g)
    assert g.number_of_nodes() == 14
    assert g.number_of_edges() == 22
    assert nx.is_connected(g)

def test_bidirectional_arc_count():
    g = load_physical_topology()
    dg = to_bidirectional_digraph(g)
    assert dg.number_of_edges() == 44

def test_propagation_delay():
    assert abs(propagation_delay_ms(1000) - 5.0) < 1e-9


def test_topology_exposes_capacity_in_both_units():
    graph = load_physical_topology()
    _, _, data = next(iter(graph.edges(data=True)))
    assert data["capacity_gbps"] == 10.0
    assert data["capacity_bps"] == 10e9
