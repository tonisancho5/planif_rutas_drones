"""Constructores y operadores de vecindad sobre permutaciones de destinos."""
from __future__ import annotations

import math
import random

from .graph import CityGraph


def proxy_matrix(graph: CityGraph, w: float) -> list[list[float]]:
    """Coste escalar (1-w)*distancia + w*riesgo normalizados, por par de destinos."""
    n = graph.n + 1
    pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    d0 = sum(min(a.dist for a in graph.arcs[p]) for p in pairs) / len(pairs)
    r0 = sum(min(a.risk for a in graph.arcs[p]) for p in pairs) / len(pairs)
    m = [[0.0] * n for _ in range(n)]
    for i, j in pairs:
        m[i][j] = min((1 - w) * a.dist / d0 + w * a.risk / r0 for a in graph.arcs[i, j])
    return m


def tour_cost(m: list[list[float]], tour) -> float:
    seq = (0, *tour, 0)
    return sum(m[a][b] for a, b in zip(seq, seq[1:]))


def nearest_neighbour(m: list[list[float]]) -> list[int]:
    pending, cur, tour = set(range(1, len(m))), 0, []
    while pending:
        cur = min(pending, key=lambda j: (m[cur][j], j))
        pending.remove(cur)
        tour.append(cur)
    return tour


def angular_sweep(graph: CityGraph) -> list[int]:
    hx, hy = graph.nodes[0]
    return sorted(range(1, graph.n + 1),
                  key=lambda i: math.atan2(graph.nodes[i][1] - hy, graph.nodes[i][0] - hx))


def two_opt(tour: list[int], i: int, j: int) -> list[int]:
    """Invierte el subcamino tour[i..j]."""
    return tour[:i] + tour[i:j + 1][::-1] + tour[j + 1:]


def or_opt(tour: list[int], i: int, length: int, j: int) -> list[int]:
    """Mueve el bloque de `length` destinos que empieza en i a la posición j."""
    block, rest = tour[i:i + length], tour[:i] + tour[i + length:]
    return rest[:j] + block + rest[j:]


def random_neighbour(tour: list[int], rng: random.Random) -> list[int]:
    n = len(tour)
    move = rng.random()
    if move < 0.5:
        i, j = sorted(rng.sample(range(n), 2))
        return two_opt(tour, i, j)
    if move < 0.85:
        length = rng.randint(1, min(3, n - 1))
        return or_opt(tour, rng.randrange(n - length + 1), length, rng.randrange(n - length + 1))
    i, j = rng.sample(range(n), 2)
    new = list(tour)
    new[i], new[j] = new[j], new[i]
    return new
