
import os

import networkx as nx
import numpy as np
import pandas as pd

from src.config import (
    TOTAL_OFFERED_TRAFFIC_GBPS,
    GRAVITY_BETA,
    TRAFFIC_RANDOM_SEED,
)


def calculate_shortest_distances(graph):
    """
    Ağdaki bütün düğüm çiftleri arasındaki en kısa
    fiziksel mesafeleri hesaplar.

    Mesafe birimi: kilometre.
    """

    distances = dict(
        nx.all_pairs_dijkstra_path_length(
            graph,
            weight="length_km"
        )
    )

    return distances


def normalize_traffic_matrix(matrix, total_traffic_gbps):
    """
    Trafik matrisindeki değerleri normalize eder.

    Matrisin toplam trafik miktarını belirlenen
    Gbps değerine eşitler.
    """

    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Traffic matrix must be a square 2D array.")
    if not np.isfinite(matrix).all():
        raise ValueError("Traffic matrix contains non-finite values.")
    if np.any(matrix < 0.0):
        raise ValueError("Traffic demands cannot be negative.")
    if not np.isfinite(total_traffic_gbps) or total_traffic_gbps <= 0.0:
        raise ValueError("total_traffic_gbps must be finite and positive.")

    # Bir düğümün kendisine trafik göndermesini engelle.
    np.fill_diagonal(matrix, 0.0)

    current_total = matrix.sum()

    if current_total <= 0:
        raise ValueError(
            "Trafik matrisi toplamı sıfır veya negatif olamaz."
        )

    # Bütün trafik taleplerini aynı toplam değere ölçekle.
    matrix = (
        matrix / current_total
    ) * total_traffic_gbps

    return matrix


def generate_uniform_matrix(
    graph,
    total_traffic_gbps,
    random_generator
):
    """
    Uniform trafik modeli üretir.

    Her kaynak-hedef çifti için rastgele trafik
    ağırlığı oluşturulur.

    Sonrasında toplam trafik normalize edilir.
    """

    nodes = list(graph.nodes())
    node_count = len(nodes)

    # Her kaynak-hedef çifti için rastgele ağırlık üret.
    random_weights = random_generator.uniform(
        low=0.5,
        high=1.5,
        size=(node_count, node_count)
    )

    # Köşegen değerleri sıfır olmalı.
    np.fill_diagonal(random_weights, 0.0)

    matrix = normalize_traffic_matrix(
        random_weights,
        total_traffic_gbps
    )

    return pd.DataFrame(
        matrix,
        index=nodes,
        columns=nodes
    )


def generate_gravity_matrix(
    graph,
    total_traffic_gbps,
    random_generator,
    beta=1.0
):
    """
    Gravity trafik modeli üretir.

    Trafik miktarı:
    - Kaynak düğümün üretim ağırlığına,
    - Hedef düğümün çekim ağırlığına,
    - Kaynak-hedef arasındaki en kısa fiziksel mesafeye

    bağlı olarak belirlenir.
    """

    nodes = list(graph.nodes())
    node_count = len(nodes)

    distances = calculate_shortest_distances(graph)

    # Her düğüm için kaynak üretim ağırlığı.
    origin_weights = random_generator.uniform(
        low=0.5,
        high=1.5,
        size=node_count
    )

    # Her düğüm için hedef çekim ağırlığı.
    destination_weights = random_generator.uniform(
        low=0.5,
        high=1.5,
        size=node_count
    )

    matrix = np.zeros(
        (node_count, node_count),
        dtype=float
    )

    for i, source in enumerate(nodes):

        for j, destination in enumerate(nodes):

            # Aynı düğüm için trafik oluşturma.
            if source == destination:
                continue

            distance = distances[source][destination]

            # Gravity modelinin temel formülü.
            traffic_weight = (
                origin_weights[i]
                * destination_weights[j]
            ) / (distance ** beta)

            matrix[i, j] = traffic_weight

    matrix = normalize_traffic_matrix(
        matrix,
        total_traffic_gbps
    )

    return pd.DataFrame(
        matrix,
        index=nodes,
        columns=nodes
    )


def generate_traffic_matrices(
    graph,
    model,
    number_of_matrices=200,
    total_traffic_gbps=TOTAL_OFFERED_TRAFFIC_GBPS,
    random_seed=TRAFFIC_RANDOM_SEED,
    beta=GRAVITY_BETA
):
    """
    Belirtilen trafik modeline göre birden fazla
    trafik matrisi üretir.

    Desteklenen modeller:
    - uniform
    - gravity
    """

    model = model.lower()

    if model not in ["uniform", "gravity"]:
        raise ValueError(
            "Desteklenmeyen trafik modeli: "
            f"{model}"
        )

    matrices = []

    for matrix_index in range(number_of_matrices):

        # Her matris için bağımsız ama tekrar üretilebilir
        # bir rastgele sayı üreteci oluştur.
        rng = np.random.default_rng(
            random_seed + matrix_index
        )

        if model == "uniform":

            matrix = generate_uniform_matrix(
                graph,
                total_traffic_gbps,
                rng
            )

        else:

            matrix = generate_gravity_matrix(
                graph,
                total_traffic_gbps,
                rng,
                beta
            )

        matrices.append(matrix)

    return matrices


def save_traffic_matrices(
    matrices,
    model,
    output_directory="data/generated_traffic"
):
    """
    Üretilen trafik matrislerini CSV dosyaları
    olarak kaydeder.
    """

    os.makedirs(
        output_directory,
        exist_ok=True
    )

    for index, matrix in enumerate(matrices, start=1):

        filename = (
            f"{model}_{index:03d}.csv"
        )

        file_path = os.path.join(
            output_directory,
            filename
        )

        matrix.to_csv(file_path)

    print(
        f"{len(matrices)} adet {model} "
        f"trafik matrisi kaydedildi."
    )
