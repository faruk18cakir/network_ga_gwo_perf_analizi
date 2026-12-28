
from src.topology import (
    load_physical_topology,
    to_bidirectional_digraph,
    validate_topology,
)

from src.experiment import (
    run_equal_split_experiment,
    run_dijkstra_experiment,
    run_ga_experiment,
    run_gwo_experiment,
)


def main():

    print(
        "QoS Multipath Routing Optimization"
    )

    print("=" * 55)

    # 1. Fiziksel NSFNET topolojisini yükle.
    physical_graph = load_physical_topology()

    # 2. Topolojiyi çift yönlü yönlü grafa dönüştür.
    graph = to_bidirectional_digraph(
        physical_graph
    )

    # 3. Topolojiyi doğrula.
    validate_topology(physical_graph)

    print(
        f"Nodes: {graph.number_of_nodes()}"
    )

    print(
        f"Physical links: {physical_graph.number_of_edges()}"
    )

    print(
        f"Directed arcs: {graph.number_of_edges()}"
    )

    print(
        f"Connected topology: "
        f"{'YES' if nx_is_connected(graph) else 'NO'}"
    )

    # 4. İlk referans deneyini çalıştır.
    run_equal_split_experiment(
        graph=graph,
        number_of_matrices=200,
        total_traffic_gbps=10.0,
        random_seed=42,
        k=3
    )

    # 5. İkinci referans deneyi: tek yollu Dijkstra.
    run_dijkstra_experiment(
        graph=graph,
        number_of_matrices=200,
        total_traffic_gbps=10.0,
        random_seed=42,
    )

    # 6. İlk çok yollu optimizasyon deneyi: Genetic Algorithm.
    run_ga_experiment(
        graph=graph,
        number_of_matrices=200,
        total_traffic_gbps=10.0,
        random_seed=42,
        k=3,
        population_size=30,
        generations=40,
    )

    # 7. İlk çok yollu optimizasyon deneyi: Grey Wolf Optimizer.
    run_gwo_experiment(
        graph=graph,
        number_of_matrices=200,
        total_traffic_gbps=10.0,
        random_seed=42,
        k=3,
        population_size=30,
        iterations=40,
    )


def nx_is_connected(graph):

    import networkx as nx

    return nx.is_weakly_connected(graph)


if __name__ == "__main__":

    main()
