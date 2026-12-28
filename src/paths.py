
import networkx as nx


def generate_candidate_paths(graph, k=3):
    """Generate up to *k* loop-free paths per ordered OD pair.

    The exact path returned by ``networkx.dijkstra_path`` is deliberately
    placed first. Remaining paths are the next shortest simple paths, with
    the Dijkstra path skipped if it appears in the generator. This makes the
    optimizer's candidate index 0 a deterministic shortest-path incumbent,
    including when several shortest paths have equal length.
    """

    if k < 1:
        raise ValueError("k en az 1 olmalıdır.")

    nodes = list(graph.nodes())
    candidate_paths = {}

    for source in nodes:
        for destination in nodes:
            if source == destination:
                continue

            try:
                dijkstra_path = nx.dijkstra_path(
                    graph,
                    source=source,
                    target=destination,
                    weight="length_km",
                )
                paths = [dijkstra_path]

                if k > 1:
                    path_generator = nx.shortest_simple_paths(
                        graph,
                        source=source,
                        target=destination,
                        weight="length_km",
                    )
                    for path in path_generator:
                        if path == dijkstra_path:
                            continue
                        paths.append(path)
                        if len(paths) == k:
                            break

                candidate_paths[(source, destination)] = paths

            except nx.NetworkXNoPath as error:
                raise ValueError(
                    f"{source} -> {destination} arasında "
                    "bağlantı bulunamadı."
                ) from error

    return candidate_paths


def validate_candidate_paths(
    graph,
    candidate_paths,
    k=3
):
    """Validate OD coverage, path validity, ordering and common path count."""
    nodes = list(graph.nodes())
    expected_pairs = {
        (source, destination)
        for source in nodes
        for destination in nodes
        if source != destination
    }

    actual_pairs = set(candidate_paths)
    if actual_pairs != expected_pairs:
        missing = sorted(expected_pairs - actual_pairs)
        extra = sorted(actual_pairs - expected_pairs)
        raise AssertionError(
            "Candidate-path OD keys do not match the topology. "
            f"Missing={missing[:5]}, extra={extra[:5]}"
        )

    path_counts = set()
    for (source, destination), paths in candidate_paths.items():
        if not 1 <= len(paths) <= k:
            raise AssertionError(
                f"{source} -> {destination}: candidate path count must be 1..{k}."
            )
        path_counts.add(len(paths))

        lengths = []
        for path in paths:
            if not path or path[0] != source or path[-1] != destination:
                raise AssertionError(
                    f"{source} -> {destination}: path endpoints are incorrect."
                )
            if len(path) != len(set(path)):
                raise AssertionError(
                    f"{source} -> {destination}: path contains a loop."
                )
            for u, v in zip(path, path[1:]):
                if not graph.has_edge(u, v):
                    raise AssertionError(
                        f"{source} -> {destination}: missing edge {u} -> {v}."
                    )
            lengths.append(calculate_path_length(graph, path))

        if any(a > b + 1e-9 for a, b in zip(lengths, lengths[1:])):
            raise AssertionError(
                f"{source} -> {destination}: paths must be ordered by length."
            )

        expected_dijkstra_path = nx.dijkstra_path(
            graph,
            source=source,
            target=destination,
            weight="length_km",
        )
        if paths[0] != expected_dijkstra_path:
            raise AssertionError(
                f"{source} -> {destination}: candidate path 0 must exactly "
                "match NetworkX Dijkstra's selected shortest path."
            )

    if len(path_counts) != 1:
        raise AssertionError(
            "All OD pairs must have the same candidate-path count because "
            "the current GA/GWO chromosome uses a fixed K dimension."
        )

    return True


def calculate_path_length(graph, path):
    """
    Bir yolun toplam fiziksel uzunluğunu hesaplar.
    Birim: km.
    """

    total_length = 0.0

    for index in range(len(path) - 1):

        u = path[index]
        v = path[index + 1]

        total_length += graph[u][v]["length_km"]

    return total_length
