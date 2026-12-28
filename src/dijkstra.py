"""Single-path shortest-distance routing baseline (Dijkstra)."""

import networkx as nx


def generate_dijkstra_paths(graph):
    """Return one minimum-distance path for every ordered OD pair."""
    if graph.number_of_nodes() < 2:
        raise ValueError("Dijkstra için en az iki düğüm gereklidir.")

    paths = {}
    nodes = list(graph.nodes())

    for source in nodes:
        for destination in nodes:
            if source == destination:
                continue
            try:
                paths[(source, destination)] = [
                    nx.dijkstra_path(
                        graph,
                        source=source,
                        target=destination,
                        weight="length_km",
                    )
                ]
            except nx.NetworkXNoPath as error:
                raise ValueError(
                    f"{source} -> {destination} arasında yol bulunamadı."
                ) from error

    return paths


def create_dijkstra_allocation(demands, dijkstra_paths):
    """Assign 100% of each OD demand to its sole shortest path."""
    allocation = {}
    for demand in demands:
        key = (demand["source"], demand["destination"])
        if key not in dijkstra_paths:
            raise KeyError(f"Dijkstra yolu bulunamadı: {key}")
        if len(dijkstra_paths[key]) != 1:
            raise ValueError(f"{key} için tam olarak bir Dijkstra yolu bekleniyor.")
        allocation[key] = [1.0]
    return allocation
