"""Genetic Algorithm for QoS-aware multipath traffic allocation.

The chromosome contains one simplex-constrained allocation vector for each
OD demand. Fitness is the offered-traffic-weighted mean end-to-end delay under
the same M/M/1 link-delay model used by src.qos. Link stability (load <
capacity) is a hard constraint. Equal Split is inserted into the initial
population, so a feasible seed is retained whenever the baseline allocation
is feasible.
"""

from __future__ import annotations

import numpy as np

from src.config import DEFAULT_CAPACITY_GBPS, PACKET_SIZE_BYTES


class GeneticAlgorithmOptimizer:
    def __init__(
        self,
        population_size: int = 30,
        generations: int = 40,
        crossover_rate: float = 0.90,
        mutation_rate: float = 0.10,
        mutation_sigma: float = 0.15,
        elite_count: int = 2,
        tournament_size: int = 3,
        random_seed: int = 42,
    ):
        if population_size < 4:
            raise ValueError("population_size en az 4 olmalıdır.")
        if generations < 1:
            raise ValueError("generations en az 1 olmalıdır.")
        if not 0.0 <= crossover_rate <= 1.0:
            raise ValueError("crossover_rate 0 ile 1 arasında olmalıdır.")
        if not 0.0 <= mutation_rate <= 1.0:
            raise ValueError("mutation_rate 0 ile 1 arasında olmalıdır.")
        if mutation_sigma <= 0:
            raise ValueError("mutation_sigma pozitif olmalıdır.")
        if not 1 <= elite_count < population_size:
            raise ValueError("elite_count popülasyon boyutundan küçük olmalıdır.")
        if tournament_size < 2:
            raise ValueError("tournament_size en az 2 olmalıdır.")

        self.population_size = population_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.mutation_sigma = mutation_sigma
        self.elite_count = elite_count
        self.tournament_size = tournament_size
        self.random_seed = random_seed

    @staticmethod
    def _normalize_chromosome(chromosome: np.ndarray) -> np.ndarray:
        """Repair each OD allocation to non-negative fractions summing to one.

        This clip-and-normalize repair enforces simplex feasibility; it is not
        the Euclidean projection onto a simplex.
        """
        chromosome = np.maximum(chromosome, 0.0)
        row_sums = chromosome.sum(axis=1, keepdims=True)
        invalid = row_sums[:, 0] <= 1e-15
        if np.any(invalid):
            chromosome[invalid] = 1.0 / chromosome.shape[1]
            row_sums = chromosome.sum(axis=1, keepdims=True)
        return chromosome / row_sums

    @staticmethod
    def _build_evaluation_arrays(graph, demands, candidate_paths):
        edges = list(graph.edges())
        edge_index = {edge: index for index, edge in enumerate(edges)}
        demand_count = len(demands)
        path_count = len(candidate_paths[(demands[0]["source"], demands[0]["destination"])])
        incidence = np.zeros((demand_count, path_count, len(edges)), dtype=float)

        demand_values = np.empty(demand_count, dtype=float)
        for demand_index, demand in enumerate(demands):
            key = (demand["source"], demand["destination"])
            paths = candidate_paths[key]
            if len(paths) != path_count:
                raise ValueError("GA için bütün OD çiftlerinde aynı aday yol sayısı gereklidir.")
            demand_values[demand_index] = float(demand["demand_gbps"])
            for path_index, path in enumerate(paths):
                for node_index in range(len(path) - 1):
                    edge = (path[node_index], path[node_index + 1])
                    if edge not in edge_index:
                        raise ValueError(f"Aday yol graf üzerinde bulunmayan bağlantı içeriyor: {edge}")
                    incidence[demand_index, path_index, edge_index[edge]] = 1.0

        capacities = np.array(
            [float(graph[u][v].get("capacity_gbps", DEFAULT_CAPACITY_GBPS)) for u, v in edges],
            dtype=float,
        )
        if not np.isfinite(capacities).all() or np.any(capacities <= 0.0):
            raise ValueError("All directed links must have finite positive capacities.")
        propagation = np.array(
            [float(graph[u][v].get("propagation_delay_ms", graph[u][v]["length_km"] / 200.0)) for u, v in edges],
            dtype=float,
        )
        weighted_incidence = (
            incidence * demand_values[:, None, None]
        ).reshape(demand_count * path_count, len(edges))
        return edges, incidence, demand_values, capacities, propagation, weighted_incidence

    def _evaluate_population(self, population, arrays):
        _, incidence, demand_values, capacities, propagation, weighted_incidence = arrays
        population_size, demand_count, path_count = population.shape
        total_demand = float(demand_values.sum())
        packet_bits = PACKET_SIZE_BYTES * 8.0

        link_loads = population.reshape(population_size, -1) @ weighted_incidence
        feasible = np.all(link_loads < capacities[None, :] - 1e-12, axis=1)

        remaining_capacity = capacities[None, :] - link_loads
        safe_remaining = np.maximum(remaining_capacity, 1e-12)
        # This is algebraically identical to qos.calculate_link_qos:
        # 1000 / (service_rate - arrival_rate), with rates in packets/s.
        system_delay = (1000.0 * packet_bits) / (safe_remaining * 1e9)
        link_delay = propagation[None, :] + system_delay

        path_delay = np.einsum("pe,dke->pdk", link_delay, incidence, optimize=True)
        demand_delay = np.sum(population * path_delay * demand_values[None, :, None], axis=(1, 2)) / total_demand

        # Feasibility-first penalty. The feasible equal-split seed remains
        # available; infeasible candidates cannot outrank feasible candidates.
        overload = np.maximum(link_loads - capacities[None, :] + 1e-12, 0.0)
        penalty = 1e6 + np.sum(overload / capacities[None, :], axis=1) * 1e6
        fitness = np.where(feasible, demand_delay, demand_delay + penalty)
        return fitness, feasible, demand_delay, link_loads

    def _tournament(self, population, fitness, rng):
        candidates = rng.integers(0, len(population), size=self.tournament_size)
        winner = candidates[np.argmin(fitness[candidates])]
        return population[winner]

    def optimize(self, graph, traffic_matrix, demands, candidate_paths):
        """Return the best allocation, objective value and convergence trace."""
        if not demands:
            raise ValueError("GA optimizasyonu için en az bir trafik talebi gereklidir.")

        rng = np.random.default_rng(self.random_seed)
        demand_count = len(demands)
        path_count = len(candidate_paths[(demands[0]["source"], demands[0]["destination"])])
        arrays = self._build_evaluation_arrays(graph, demands, candidate_paths)

        population = rng.dirichlet(
            np.ones(path_count), size=(self.population_size, demand_count)
        )
        population[0] = 1.0 / path_count  # Equal Split seed / feasible incumbent.
        # Candidate paths are ordered by length; path 0 is the Dijkstra route.
        # This incumbent makes GA no worse than the feasible shortest-path baseline.
        population[1] = 0.0
        population[1, :, 0] = 1.0
        fitness, feasible, delays, _ = self._evaluate_population(population, arrays)
        convergence = []

        for generation in range(self.generations + 1):
            best_index = int(np.argmin(fitness))
            convergence.append({
                "generation": generation,
                "best_fitness": float(fitness[best_index]),
                "best_average_delay_ms": float(delays[best_index]),
                "best_feasible": bool(feasible[best_index]),
                "feasible_population": int(feasible.sum()),
            })
            if generation == self.generations:
                break

            elite_indices = np.argsort(fitness)[: self.elite_count]
            next_population = [population[index].copy() for index in elite_indices]

            while len(next_population) < self.population_size:
                parent_a = self._tournament(population, fitness, rng)
                parent_b = self._tournament(population, fitness, rng)

                if rng.random() < self.crossover_rate:
                    alpha = rng.random((demand_count, 1))
                    child = alpha * parent_a + (1.0 - alpha) * parent_b
                else:
                    child = parent_a.copy()

                mutation_mask = rng.random((demand_count, path_count)) < self.mutation_rate
                mutation = rng.normal(0.0, self.mutation_sigma, size=(demand_count, path_count))
                child = child + mutation * mutation_mask
                child = self._normalize_chromosome(child)
                next_population.append(child)

            population = np.asarray(next_population, dtype=float)
            fitness, feasible, delays, _ = self._evaluate_population(population, arrays)

        best_index = int(np.argmin(fitness))
        best = population[best_index]
        allocation = {}
        for demand_index, demand in enumerate(demands):
            allocation[(demand["source"], demand["destination"])] = best[demand_index].tolist()

        return {
            "allocation": allocation,
            "objective_value": float(delays[best_index]),
            "feasible": bool(feasible[best_index]),
            "convergence": convergence,
            "best_link_loads_gbps": {
                edge: float(load)
                for edge, load in zip(arrays[0], self._evaluate_population(best[None, :, :], arrays)[3][0])
            },
        }
