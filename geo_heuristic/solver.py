"""Heurística geométrica: caminos por visibilidad + construcción + búsqueda local.

La geometría (grafo de visibilidad, test de intersección) genera los tramos
factibles; aquí se construyen circuitos por barrido angular y vecino más cercano
y se mejoran con 2-opt y Or-opt para varios compromisos distancia/riesgo.
"""
from __future__ import annotations

from common.evaluator import evaluate, record, refine
from common.graph import CityGraph
from common.pareto import ParetoArchive
from common.tours import (angular_sweep, nearest_neighbour, or_opt, proxy_matrix,
                          tour_cost, two_opt)

WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)


def local_search(m, tour: list[int]) -> list[int]:
    """Descenso de primera mejora con 2-opt y Or-opt."""
    best, cost = tour, tour_cost(m, tour)
    n, improved = len(tour), True
    while improved:
        improved = False
        moves = [(two_opt, (i, j)) for i in range(n - 1) for j in range(i + 1, n)]
        moves += [(or_opt, (i, k, j)) for k in (1, 2, 3)
                  for i in range(n - k + 1) for j in range(n - k + 1) if i != j]
        for op, args in moves:
            cand = op(best, *args)
            c = tour_cost(m, cand)
            if c < cost - 1e-9:
                best, cost, improved = cand, c, True
    return best


def solve(graph: CityGraph, seed: int = 0, **_):
    archive = ParetoArchive()
    sweep = angular_sweep(graph)
    tried: set[tuple[int, ...]] = set()
    for w in WEIGHTS:
        m = proxy_matrix(graph, w)
        for start in (nearest_neighbour(m), sweep, sweep[::-1]):
            for tour in (start, local_search(m, start)):
                for t in (tuple(tour), tuple(tour[::-1])):   # el grafo es dirigido
                    if t not in tried:
                        tried.add(t)
                        record(archive, evaluate(graph, t), t)
    refine(graph, archive)
    return archive, {"tours": len(tried)}
