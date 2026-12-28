"""Load and validate the source-based NSFNET topology."""

from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx

from src.config import FIBER_PROPAGATION_SPEED_M_PER_S

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LINKS_FILE = PROJECT_ROOT / "data" / "nsfnet_links.csv"

def load_physical_topology(csv_path=DEFAULT_LINKS_FILE):
    """Return an undirected graph with one row per physical link."""
    df = pd.read_csv(csv_path)
    required = {
        "link_id", "node_u", "node_v", "length_km",
        "capacity_gbps", "loss_probability"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing topology columns: {sorted(missing)}")

    if df["link_id"].duplicated().any():
        raise ValueError("Duplicate link_id values detected.")

    for column in ("length_km", "capacity_gbps", "loss_probability"):
        df[column] = pd.to_numeric(df[column], errors="raise")
        if not np.isfinite(df[column].to_numpy(dtype=float)).all():
            raise ValueError(f"Column {column!r} contains non-finite values.")

    if df[["node_u", "node_v"]].isna().any().any():
        raise ValueError("Physical link endpoints cannot be empty.")
    if (df["node_u"] == df["node_v"]).any():
        raise ValueError("Self-loop found in physical topology.")
    if (df["length_km"] <= 0).any():
        raise ValueError("All link lengths must be positive.")
    if (df["capacity_gbps"] <= 0).any():
        raise ValueError("All link capacities must be positive.")
    if not df["loss_probability"].between(0, 1).all():
        raise ValueError("Loss probability must be between 0 and 1.")

    # An undirected Graph silently overwrites a repeated physical connection.
    # Detect duplicates independent of endpoint order before building it.
    physical_pairs = df.apply(
        lambda row: frozenset((row["node_u"], row["node_v"])), axis=1
    )
    if physical_pairs.duplicated().any():
        raise ValueError("Duplicate physical connection detected (endpoint order ignored).")

    graph = nx.Graph()
    for row in df.to_dict(orient="records"):
        graph.add_edge(
            row["node_u"],
            row["node_v"],
            link_id=row["link_id"],
            length_km=float(row["length_km"]),
            capacity_gbps=float(row["capacity_gbps"]),
            capacity_bps=float(row["capacity_gbps"]) * 1e9,
            loss_probability=float(row["loss_probability"]),
        )
    return graph

def to_bidirectional_digraph(physical_graph):
    """Represent each bidirectional physical link as two directed arcs."""
    directed = nx.DiGraph()
    directed.add_nodes_from(physical_graph.nodes(data=True))
    for u, v, attrs in physical_graph.edges(data=True):
        directed.add_edge(u, v, **attrs)
        directed.add_edge(v, u, **attrs)
    return directed

def propagation_delay_ms(length_km):
    """One-way fibre propagation delay in milliseconds: L / 200."""
    return (
        float(length_km) * 1000.0
        / FIBER_PROPAGATION_SPEED_M_PER_S
    ) * 1000.0

def validate_topology(graph):
    expected_nodes = 14
    expected_physical_edges = 22
    if graph.number_of_nodes() != expected_nodes:
        raise AssertionError(
            f"Expected {expected_nodes} nodes; got {graph.number_of_nodes()}."
        )
    if graph.number_of_edges() != expected_physical_edges:
        raise AssertionError(
            f"Expected {expected_physical_edges} physical links; "
            f"got {graph.number_of_edges()}."
        )
    if not nx.is_connected(graph):
        raise AssertionError("The physical topology is not connected.")
    return True

if __name__ == "__main__":
    g = load_physical_topology()
    validate_topology(g)
    dg = to_bidirectional_digraph(g)
    print("NSFNET topology validation: OK")
    print(f"Nodes: {g.number_of_nodes()}")
    print(f"Physical links: {g.number_of_edges()}")
    print(f"Directed arcs under bidirectional assumption: {dg.number_of_edges()}")
    print(f"Connected: {nx.is_connected(g)}")
    print("\nLink-level propagation delays:")
    for u, v, data in sorted(g.edges(data=True), key=lambda x: x[2]["link_id"]):
        delay = propagation_delay_ms(data["length_km"])
        print(
            f'{data["link_id"]}: {u}-{v}, '
            f'{data["length_km"]:.0f} km, {delay:.3f} ms, '
            f'{data["capacity_bps"]/1e9:.1f} Gbps'
        )
