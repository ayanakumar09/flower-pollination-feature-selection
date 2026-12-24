"""Flower Pollination Algorithm (Yang, 2012) for binary feature selection.

A flower is a candidate solution: a binary vector over the feature set, where a
1 means the feature is selected. Each iteration moves every flower by one of two
operators, chosen by a switch probability p:

    global pollination (r < p)   cross-pollination, Levy flight toward the
                                 current global best
    local pollination  (r >= p)  self-pollination, a small step along the
                                 difference between two randomly chosen flowers
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np


def levy_flight(lam: float = 1.5) -> float:
    """Draw a step size from a Levy distribution via Mantegna's algorithm.

    Most draws are small; occasional large jumps let the search reach parts of
    the space that a Gaussian walk would not.
    """
    sigma = (
        math.gamma(1 + lam)
        * math.sin(math.pi * lam / 2)
        / (math.gamma((1 + lam) / 2) * lam * 2 ** ((lam - 1) / 2))
    ) ** (1 / lam)
    u = np.random.normal(0, sigma)
    v = np.random.normal(0, 1)
    return u / abs(v) ** (1 / lam)


@dataclass
class FPAResult:
    """Outcome of one optimisation run."""

    best_solution: np.ndarray
    best_cost: float
    fitness_history: list[float] = field(default_factory=list)

    def selected(self, columns: Sequence[str]) -> list[str]:
        """Names of the features the run selected."""
        return [c for c, bit in zip(columns, self.best_solution) if bit == 1]


def flower_pollination(
    cost_fn: Callable[[np.ndarray], float],
    n_features: int,
    n_flowers: int = 20,
    p: float = 0.8,
    iterations: int = 50,
    lam: float = 1.5,
    init_population: np.ndarray | None = None,
    seed: int | None = None,
) -> FPAResult:
    """Run FPA over a binary search space.

    Parameters
    ----------
    cost_fn
        Objective to minimise. Takes a binary vector, returns a float.
    n_features
        Dimension of the search space.
    n_flowers
        Population size.
    p
        Switch probability. Higher means more global pollination.
    iterations
        Number of generations.
    lam
        Levy distribution exponent.
    init_population
        Optional starting population, shape (n_flowers, n_features). Random if
        not given.
    seed
        Seed for numpy and random, for reproducible runs.
    """
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)

    if init_population is None:
        population = np.random.randint(2, size=(n_flowers, n_features))
    else:
        population = np.asarray(init_population, dtype=int).copy()
        n_flowers = population.shape[0]

    fitness = np.array([cost_fn(ind) for ind in population])
    best = population[np.argmin(fitness)].copy()
    history = [float(fitness.min())]

    for _ in range(iterations):
        for i in range(n_flowers):
            if random.random() < p:
                # Global pollination: Levy flight toward the global best.
                step = np.random.randint(2, size=n_features)
                candidate = population[i] + int(levy_flight(lam)) * (step - best)
            else:
                # Local pollination: step between two other flowers.
                epsilon = random.random()
                j, k = np.random.choice(n_flowers, size=2, replace=False)
                candidate = population[i] + epsilon * (population[j] - population[k])

            candidate = np.where(candidate > 0.5, 1, 0)
            candidate_cost = cost_fn(candidate)

            if candidate_cost < fitness[i]:
                population[i] = candidate
                fitness[i] = candidate_cost

        best = population[np.argmin(fitness)].copy()
        history.append(float(fitness.min()))

    return FPAResult(best_solution=best, best_cost=float(fitness.min()), fitness_history=history)


def seed_population_with_top_features(
    n_flowers: int, n_features: int, top_indices: Sequence[int]
) -> np.ndarray:
    """Build a population whose first flower selects `top_indices`, rest random.

    Used to start the search from a filter-ranked subset rather than from noise.
    """
    population = np.random.randint(2, size=(n_flowers, n_features))
    first = np.zeros(n_features, dtype=int)
    for idx in top_indices:
        first[idx] = 1
    population[0] = first
    return population
