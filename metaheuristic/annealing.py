"""Simulated annealing multiobjetivo por escalarización con archivo de Pareto."""
from __future__ import annotations

import math
import random

from common.evaluator import evaluate, record, refine
from common.graph import CityGraph
from common.pareto import ParetoArchive
from common.tours import nearest_neighbour, proxy_matrix, random_neighbour
from geo_heuristic.solver import local_search


def solve(graph: CityGraph, seed: int = 0, budget: int = 9600, n_weights: int = 8,
          t0: float = 0.02, t_end: float = 0.001, **_):
    """Refina la solución geométrica de cada peso distancia/riesgo con una cadena SA."""
    rng = random.Random(seed)
    archive = ParetoArchive()
    iters = budget // n_weights
    alpha = (t_end / t0) ** (1 / max(1, iters - 1))
    ref = evaluate(graph, nearest_neighbour(proxy_matrix(graph, 0.5)))
    d0 = min(x[0] for x in ref) if ref else 1.0
    r0 = min(x[1] for x in ref) if ref else 1.0
    evaluations = 0
    for c in range(n_weights):
        w = c / (n_weights - 1)
        gamma = 0.01 if c % 2 == 0 else 0.08      # penalización por cada recarga

        def cost(tour):
            nonlocal evaluations
            evaluations += 1
            labels = evaluate(graph, tour)
            if not labels:
                return math.inf
            record(archive, labels, tour)
            return min((1 - w) * x[0] / d0 + w * x[1] / r0 + gamma * x[2] for x in labels)

        m = proxy_matrix(graph, w)
        cur = local_search(m, nearest_neighbour(m))   # punto de partida geométrico
        cur_cost, temp = cost(cur), t0
        for _i in range(iters - 1):
            cand = random_neighbour(cur, rng)
            cand_cost = cost(cand)
            delta = cand_cost - cur_cost
            if delta <= 0 or rng.random() < math.exp(-delta / temp):
                cur, cur_cost = cand, cand_cost
            temp *= alpha
    refine(graph, archive)
    return archive, {"evaluations": evaluations}
