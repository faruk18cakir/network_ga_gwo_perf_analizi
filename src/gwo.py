"""Grey Wolf Optimizer for QoS-aware multipath traffic allocation.

Each wolf encodes one traffic-splitting simplex for every active OD demand.
The objective, link-stability constraint, and M/M/1 delay expression match
GeneticAlgorithmOptimizer so the two metaheuristics solve the same problem.

This implementation uses an elitist best-so-far archive: the best solution
found is retained across iterations and cannot be lost during position updates.
"""

from __future__ import annotations

import numpy as np

from src.config import DEFAULT_CAPACITY_GBPS, PACKET_SIZE_BYTES


class GreyWolfOptimizer:
    def __init__(
        self,
        population_size: int = 30,
        iterations: int = 40,
        random_seed: int = 42,
    ):
        if population_size < 4:
            raise ValueError("population_size en az 4 olmalıdır.")
        if iterations < 1:
            raise ValueError("iterations en az 1 olmalıdır.")

        self.population_size = population_size
        self.iterations = iterations
        self.random_seed = random_seed

    @staticmethod
    def _normalize_population(population: np.ndarray) -> np.ndarray:
        """Repair each OD vector to non-negative fractions summing to one.

        This clip-and-normalize repair enforces simplex feasibility; it is not
        the Euclidean projection onto a simplex.
        """
        population = np.maximum(population, 0.0)
        row_sums = population.sum(axis=2, keepdims=True)
        invalid = row_sums[:, :, 0] <= 1e-15

        if np.any(invalid):
            population[invalid] = 1.0 / population.shape[2]
            row_sums = population.sum(axis=2, keepdims=True)

        return population / row_sums

    @staticmethod
    def _build_evaluation_arrays(graph, demands, candidate_paths):
        edges = list(graph.edges())
        edge_index = {edge: index for index, edge in enumerate(edges)}

        demand_count = len(demands)
        first_key = (
            demands[0]["source"],
            demands[0]["destination"]
        )
        path_count = len(candidate_paths[first_key])

        incidence = np.zeros(
            (demand_count, path_count, len(edges)),
            dtype=float
        )
        demand_values = np.empty(demand_count, dtype=float)

        for demand_index, demand in enumerate(demands):
            key = (
                demand["source"],
                demand["destination"]
            )
            paths = candidate_paths[key]

            if len(paths) != path_count:
                raise ValueError(
                    "GWO için bütün OD çiftlerinde "
                    "aynı aday yol sayısı gereklidir."
                )

            demand_values[demand_index] = float(
                demand["demand_gbps"]
            )

            for path_index, path in enumerate(paths):
                for node_index in range(len(path) - 1):
                    edge = (
                        path[node_index],
                        path[node_index + 1]
                    )

                    if edge not in edge_index:
                        raise ValueError(
                            f"Aday yol graf üzerinde "
                            f"bulunmayan bağlantı içeriyor: {edge}"
                        )

                    incidence[
                        demand_index,
                        path_index,
                        edge_index[edge]
                    ] = 1.0

        capacities = np.array([
            float(graph[u][v].get("capacity_gbps", DEFAULT_CAPACITY_GBPS))
            for u, v in edges
        ], dtype=float)
        if not np.isfinite(capacities).all() or np.any(capacities <= 0.0):
            raise ValueError("All directed links must have finite positive capacities.")

        propagation = np.array([
            float(
                graph[u][v].get(
                    "propagation_delay_ms",
                    graph[u][v]["length_km"] / 200.0
                )
            )
            for u, v in edges
        ], dtype=float)

        weighted_incidence = (
            incidence * demand_values[:, None, None]
        ).reshape(demand_count * path_count, len(edges))

        return (
            edges,
            incidence,
            demand_values,
            capacities,
            propagation,
            weighted_incidence
        )

    @staticmethod
    def _evaluate_population(population, arrays):
        (
            _,
            incidence,
            demand_values,
            capacities,
            propagation,
            weighted_incidence
        ) = arrays

        population_size = population.shape[0]
        total_demand = float(demand_values.sum())
        packet_bits = PACKET_SIZE_BYTES * 8.0

        link_loads = (
            population.reshape(population_size, -1)
            @ weighted_incidence
        )

        feasible = np.all(
            link_loads < capacities[None, :] - 1e-12,
            axis=1
        )

        remaining_capacity = (
            capacities[None, :] - link_loads
        )

        safe_remaining = np.maximum(
            remaining_capacity, 1e-12
        )

        system_delay = (
            1000.0 * packet_bits
        ) / (safe_remaining * 1e9)

        link_delay = (
            propagation[None, :] + system_delay
        )

        path_delay = np.einsum(
            "pe,dke->pdk",
            link_delay,
            incidence,
            optimize=True
        )

        average_delay = np.sum(
            population
            * path_delay
            * demand_values[None, :, None],
            axis=(1, 2)
        ) / total_demand

        overload = np.maximum(
            link_loads - capacities[None, :] + 1e-12,
            0.0
        )

        penalty = (
            1e6
            + np.sum(
                overload / capacities[None, :],
                axis=1
            ) * 1e6
        )

        fitness = np.where(
            feasible,
            average_delay,
            average_delay + penalty
        )

        return fitness, feasible, average_delay, link_loads

    def optimize(
        self,
        graph,
        traffic_matrix,
        demands,
        candidate_paths
    ):
        """Return best allocation, objective, feasibility and convergence."""

        if not demands:
            raise ValueError(
                "GWO optimizasyonu için en az bir trafik talebi gereklidir."
            )

        rng = np.random.default_rng(self.random_seed)

        demand_count = len(demands)

        first_key = (
            demands[0]["source"],
            demands[0]["destination"]
        )

        path_count = len(candidate_paths[first_key])

        arrays = self._build_evaluation_arrays(
            graph,
            demands,
            candidate_paths
        )

        # Initial wolf population.
        population = rng.dirichlet(
            np.ones(path_count),
            size=(self.population_size, demand_count)
        )

        # Equal Split reference solution.
        population[0] = 1.0 / path_count

        # Dijkstra reference solution.
        # Candidate path 0 is the shortest path.
        population[1] = 0.0
        population[1, :, 0] = 1.0

        fitness, feasible, delays, link_loads = (
            self._evaluate_population(population, arrays)
        )

        best_index = int(np.argmin(fitness))

        best_position = population[best_index].copy()
        best_fitness = float(fitness[best_index])
        best_delay = float(delays[best_index])
        best_feasible = bool(feasible[best_index])
        best_loads = link_loads[best_index].copy()

        convergence = []

        for iteration in range(self.iterations + 1):

            # Alpha, Beta and Delta leaders.
            leader_indices = np.argsort(fitness)[:3]

            alpha, beta, delta = population[leader_indices]

            convergence.append({
                "iteration": iteration,
                "best_fitness": best_fitness,
                "best_average_delay_ms": best_delay,
                "best_feasible": best_feasible,
                "feasible_population": int(feasible.sum())
            })

            if iteration == self.iterations:
                break

            # Linearly decreasing control parameter.
            a = 2.0 - 2.0 * (
                iteration / self.iterations
            )

            # Alpha coefficients.
            r1 = rng.random(
                (self.population_size, demand_count, path_count)
            )
            r2 = rng.random(
                (self.population_size, demand_count, path_count)
            )

            A1 = 2.0 * a * r1 - a
            C1 = 2.0 * r2

            # Beta coefficients.
            r1 = rng.random(
                (self.population_size, demand_count, path_count)
            )
            r2 = rng.random(
                (self.population_size, demand_count, path_count)
            )

            A2 = 2.0 * a * r1 - a
            C2 = 2.0 * r2

            # Delta coefficients.
            r1 = rng.random(
                (self.population_size, demand_count, path_count)
            )
            r2 = rng.random(
                (self.population_size, demand_count, path_count)
            )

            A3 = 2.0 * a * r1 - a
            C3 = 2.0 * r2

            # Position updates.
            alpha_term = (
                alpha[None, :, :]
                - A1 * np.abs(
                    C1 * alpha[None, :, :] - population
                )
            )

            beta_term = (
                beta[None, :, :]
                - A2 * np.abs(
                    C2 * beta[None, :, :] - population
                )
            )

            delta_term = (
                delta[None, :, :]
                - A3 * np.abs(
                    C3 * delta[None, :, :] - population
                )
            )

            next_population = self._normalize_population(
                (alpha_term + beta_term + delta_term) / 3.0
            )

            (
                next_fitness,
                next_feasible,
                next_delays,
                next_loads
            ) = self._evaluate_population(
                next_population,
                arrays
            )

            # Update global best-so-far archive.
            candidate_index = int(
                np.argmin(next_fitness)
            )

            if float(next_fitness[candidate_index]) < best_fitness:
                best_position = (
                    next_population[candidate_index].copy()
                )

                best_fitness = float(
                    next_fitness[candidate_index]
                )

                best_delay = float(
                    next_delays[candidate_index]
                )

                best_feasible = bool(
                    next_feasible[candidate_index]
                )

                best_loads = (
                    next_loads[candidate_index].copy()
                )

            # Elitist retention. The archived solution's metrics are already
            # known, so replace the worst wolf and its cached evaluation rather
            # than evaluating the entire population a second time.
            worst_index = int(np.argmax(next_fitness))
            next_population[worst_index] = best_position
            next_fitness[worst_index] = best_fitness
            next_feasible[worst_index] = best_feasible
            next_delays[worst_index] = best_delay
            next_loads[worst_index] = best_loads

            population = next_population

            fitness = next_fitness
            feasible = next_feasible
            delays = next_delays
            link_loads = next_loads

        allocation = {}

        for demand_index, demand in enumerate(demands):
            allocation[
                (
                    demand["source"],
                    demand["destination"]
                )
            ] = best_position[demand_index].tolist()

        return {
            "allocation": allocation,
            "objective_value": best_delay,
            "feasible": best_feasible,
            "convergence": convergence,
            "best_link_loads_gbps": {
                edge: float(load)
                for edge, load in zip(arrays[0], best_loads)
            }
        }