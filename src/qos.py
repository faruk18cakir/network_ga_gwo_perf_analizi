
import numpy as np

from src.config import (
    DEFAULT_CAPACITY_GBPS,
    PACKET_SIZE_BYTES,
)


def build_traffic_demands(traffic_matrix):
    """Convert a square, finite, non-negative OD matrix into demand records."""

    if not hasattr(traffic_matrix, "index") or not hasattr(traffic_matrix, "columns"):
        raise TypeError("traffic_matrix must be a pandas-like labeled matrix.")
    if traffic_matrix.ndim != 2 or traffic_matrix.shape[0] != traffic_matrix.shape[1]:
        raise ValueError("Traffic matrix must be square.")
    if traffic_matrix.index.has_duplicates or traffic_matrix.columns.has_duplicates:
        raise ValueError("Traffic matrix row and column labels must be unique.")
    if list(traffic_matrix.index) != list(traffic_matrix.columns):
        raise ValueError("Traffic matrix row and column labels must match in the same order.")

    values = np.asarray(traffic_matrix, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Traffic matrix contains NaN or infinite values.")
    if np.any(values < 0.0):
        raise ValueError("Traffic demands cannot be negative.")
    if np.any(np.diag(values) != 0.0):
        raise ValueError("Self-to-self traffic matrix diagonal must be zero.")

    demands = []

    for source in traffic_matrix.index:

        for destination in traffic_matrix.columns:

            if source == destination:
                continue

            demand = float(
                traffic_matrix.loc[source, destination]
            )

            # Sıfır trafik taleplerini optimizasyon
            # değişkenlerine dahil etmiyoruz.
            if demand <= 0:
                continue

            demands.append({
                "source": source,
                "destination": destination,
                "demand_gbps": demand,
            })

    return demands


def create_equal_split_allocation(
    demands,
    candidate_paths
):
    """
    Her trafik talebini mevcut aday yollarına
    eşit olarak dağıtır.

    Bu yöntem başlangıç karşılaştırma yöntemi
    olarak kullanılacaktır.
    """

    allocation = {}

    for demand in demands:

        source = demand["source"]
        destination = demand["destination"]

        paths = candidate_paths[
            (source, destination)
        ]

        path_count = len(paths)

        allocation[
            (source, destination)
        ] = [
            1.0 / path_count
        ] * path_count

    return allocation


def validate_allocation(
    demands,
    candidate_paths,
    allocation,
    tolerance=1e-6
):
    """
    Trafik dağıtım oranlarının geçerli olup
    olmadığını kontrol eder.
    """

    for demand in demands:

        source = demand["source"]
        destination = demand["destination"]

        key = (source, destination)

        if key not in allocation:
            raise ValueError(
                f"{source} -> {destination} için "
                "trafik dağıtımı bulunamadı."
            )

        fractions = allocation[key]

        expected_path_count = len(
            candidate_paths[key]
        )

        if len(fractions) != expected_path_count:
            raise ValueError(
                f"{source} -> {destination} için "
                "dağıtım oranı sayısı hatalı."
            )

        if any(
            fraction < 0 or fraction > 1
            for fraction in fractions
        ):
            raise ValueError(
                f"{source} -> {destination} için "
                "geçersiz dağıtım oranı."
            )

        if not np.isclose(
            sum(fractions),
            1.0,
            atol=tolerance
        ):
            raise ValueError(
                f"{source} -> {destination} için "
                "trafik dağıtım oranlarının toplamı 1 olmalı."
            )

    return True


def calculate_link_traffic(
    graph,
    demands,
    candidate_paths,
    allocation
):
    """
    Bütün trafik taleplerini dikkate alarak
    her yönlü bağlantının toplam yükünü hesaplar.

    Birim: Gbps.
    """

    link_traffic = {
        (u, v): 0.0
        for u, v in graph.edges()
    }

    for demand in demands:

        source = demand["source"]
        destination = demand["destination"]
        demand_gbps = demand["demand_gbps"]

        key = (source, destination)

        paths = candidate_paths[key]
        fractions = allocation[key]

        for path, fraction in zip(paths, fractions):

            path_traffic = demand_gbps * fraction

            for index in range(len(path) - 1):

                u = path[index]
                v = path[index + 1]

                link_traffic[(u, v)] += path_traffic

    return link_traffic


def calculate_link_qos(
    graph,
    link_traffic,
    link_loss_rates=None
):
    """
    Her yönlü bağlantı için:

    - Trafik miktarı
    - Kapasite
    - Kullanım oranı
    - Yayılma gecikmesi
    - M/M/1 sistem gecikmesi
    - Toplam bağlantı gecikmesi
    - Paket kayıp oranı

    hesaplar.
    """

    if link_loss_rates is None:
        link_loss_rates = {}

    packet_size_bits = PACKET_SIZE_BYTES * 8

    link_results = {}

    for u, v, attributes in graph.edges(data=True):

        traffic_gbps = link_traffic[(u, v)]

        capacity_gbps = attributes.get(
            "capacity_gbps",
            DEFAULT_CAPACITY_GBPS
        )

        length_km = attributes["length_km"]

        # Bağlantı kullanım oranı.
        utilization = traffic_gbps / capacity_gbps

        # Gbps -> bit/s dönüşümü.
        arrival_rate = (
            traffic_gbps * 1e9
        ) / packet_size_bits

        service_rate = (
            capacity_gbps * 1e9
        ) / packet_size_bits

        # M/M/1 modelinde kararlılık koşulu.
        stable = arrival_rate < service_rate

        # Fiber yayılma gecikmesi.
        propagation_delay_ms = (
            attributes.get(
                "propagation_delay_ms",
                length_km / 200.0
            )
        )

        if stable:

            system_delay_seconds = (
                1.0 / (service_rate - arrival_rate)
            )

            system_delay_ms = (
                system_delay_seconds * 1000.0
            )

            total_delay_ms = (
                propagation_delay_ms
                + system_delay_ms
            )

        else:

            # Kapasiteye eşit veya daha fazla trafik
            # gönderilirse M/M/1 kuyruğu kararlı değildir.
            system_delay_ms = float("inf")
            total_delay_ms = float("inf")

        # Explicit per-direction overrides take precedence; otherwise use
        # the probability carried by the topology edge (zero by default).
        loss_rate = float(
            link_loss_rates.get(
                (u, v),
                attributes.get("loss_probability", 0.0),
            )
        )

        if not 0.0 <= loss_rate <= 1.0:
            raise ValueError(
                f"{u} -> {v} için paket kayıp oranı "
                "0 ile 1 arasında olmalıdır."
            )

        link_results[(u, v)] = {
            "traffic_gbps": traffic_gbps,
            "capacity_gbps": capacity_gbps,
            "utilization": utilization,
            "propagation_delay_ms": propagation_delay_ms,
            "system_delay_ms": system_delay_ms,
            "total_delay_ms": total_delay_ms,
            "loss_rate": loss_rate,
            "stable": stable,
        }

    return link_results


def calculate_path_qos(path, link_results):
    """Combine per-link delay and configured loss probabilities.

    Queue instability makes the path delay undefined (represented by
    ``inf``), but it does *not* imply a 100% packet-loss probability. Loss is
    calculated only from the explicit per-link loss probabilities supplied
    by the topology or ``link_loss_rates`` override.
    """

    total_delay_ms = 0.0
    path_survival_probability = 1.0
    path_stable = True

    for index in range(len(path) - 1):
        u = path[index]
        v = path[index + 1]
        link = link_results[(u, v)]

        path_survival_probability *= 1.0 - link["loss_rate"]

        if not link["stable"]:
            path_stable = False
        elif path_stable:
            total_delay_ms += link["total_delay_ms"]

    path_loss_rate = 1.0 - path_survival_probability
    if not path_stable:
        total_delay_ms = float("inf")

    return {
        "delay_ms": total_delay_ms,
        "loss_rate": path_loss_rate,
        "stable": path_stable,
    }


def calculate_qos_metrics(
    graph,
    traffic_matrix,
    candidate_paths,
    allocation,
    link_loss_rates=None
):
    """
    Bütün ağ için QoS performansını hesaplar.

    Döndürülen temel metrikler:

    - Ortalama gecikme
    - Maksimum bağlantı kullanımı
    - Ortalama bağlantı kullanımı
    - Paket kaybı oranı
    - Explicit link-loss modeline göre paket kaybı
    - Kararlı ağlarda beklenen goodput
    - Fiziksel kapasite / M/M/1 kararlılığı

    Note: The current model has no finite-buffer overflow/drop model. Queue
    instability therefore makes delay and delivered goodput undefined; it is
    not converted into an artificial 100% packet-loss probability.
    """

    demands = build_traffic_demands(
        traffic_matrix
    )

    validate_allocation(
        demands,
        candidate_paths,
        allocation
    )

    link_traffic = calculate_link_traffic(
        graph,
        demands,
        candidate_paths,
        allocation
    )

    link_results = calculate_link_qos(
        graph,
        link_traffic,
        link_loss_rates
    )

    utilizations = [
        result["utilization"]
        for result in link_results.values()
    ]

    maximum_utilization = max(utilizations)

    average_utilization = (
        float(np.mean(utilizations))
        if utilizations else 0.0
    )

    total_offered_traffic = sum(
        demand["demand_gbps"]
        for demand in demands
    )

    total_delay_weighted = 0.0
    total_lost_traffic = 0.0

    demand_results = {}

    network_stable = all(
        result["stable"]
        for result in link_results.values()
    )

    for demand in demands:

        source = demand["source"]
        destination = demand["destination"]
        demand_gbps = demand["demand_gbps"]

        key = (source, destination)

        paths = candidate_paths[key]
        fractions = allocation[key]

        demand_delay = 0.0
        demand_loss = 0.0

        for path, fraction in zip(paths, fractions):

            # A zero-flow path contributes neither delay nor loss. In
            # particular, do not evaluate 0 * inf for an unstable unused path.
            if fraction <= 0.0:
                continue

            path_qos = calculate_path_qos(
                path,
                link_results
            )

            demand_delay += fraction * path_qos["delay_ms"]
            demand_loss += fraction * path_qos["loss_rate"]

        total_delay_weighted += (
            demand_gbps * demand_delay
        )

        total_lost_traffic += (
            demand_gbps * demand_loss
        )

        demand_results[key] = {
            "demand_gbps": demand_gbps,
            "average_delay_ms": demand_delay,
            "loss_rate": demand_loss,
        }

    if total_offered_traffic > 0:

        average_delay_ms = (
            total_delay_weighted
            / total_offered_traffic
        )

        average_packet_loss = (
            total_lost_traffic
            / total_offered_traffic
        )

    else:

        average_delay_ms = 0.0
        average_packet_loss = 0.0

    # The current queue model is infinite-buffer M/M/1 and does not describe
    # overflow drops under overload. Therefore delivered goodput cannot be
    # inferred for an unstable network from link-loss probabilities alone.
    expected_goodput_gbps = (
        total_offered_traffic - total_lost_traffic
        if network_stable else float("nan")
    )

    return {
        "feasible": network_stable,
        "total_offered_traffic_gbps": total_offered_traffic,
        "average_delay_ms": average_delay_ms,
        "maximum_utilization": maximum_utilization,
        "average_utilization": average_utilization,
        "average_packet_loss": average_packet_loss,
        "expected_goodput_gbps": expected_goodput_gbps,
        "goodput_defined": bool(network_stable),
        "link_traffic": link_traffic,
        "link_results": link_results,
        "demand_results": demand_results,
    }
