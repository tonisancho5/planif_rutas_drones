"""NSGA-II para el circuito: permutación + gen de preferencia distancia/riesgo."""
from __future__ import annotations

import random

from common.evaluator import evaluate, record, refine
from common.graph import CityGraph
from common.pareto import ParetoArchive
from common.tours import nearest_neighbour, proxy_matrix, random_neighbour


def dominates(a, b) -> bool:
    return all(x <= y for x, y in zip(a, b)) and a != b


def fast_non_dominated_sort(objs: list) -> list[list[int]]:
    n = len(objs)
    dominated_by = [[] for _ in range(n)]
    count = [0] * n
    for i in range(n):
        for j in range(n):
            if dominates(objs[i], objs[j]):
                dominated_by[i].append(j)
            elif dominates(objs[j], objs[i]):
                count[i] += 1
    fronts = [[i for i in range(n) if count[i] == 0]]
    while fronts[-1]:
        nxt = []
        for i in fronts[-1]:
            for j in dominated_by[i]:
                count[j] -= 1
                if count[j] == 0:
                    nxt.append(j)
        fronts.append(nxt)
    return fronts[:-1]


def crowding(objs: list, front: list[int]) -> dict[int, float]:
    dist = {i: 0.0 for i in front}
    for m in range(len(objs[0])):
        order = sorted(front, key=lambda i: objs[i][m])
        span = objs[order[-1]][m] - objs[order[0]][m] or 1.0
        dist[order[0]] = dist[order[-1]] = float("inf")
        for a, b, c in zip(order, order[1:], order[2:]):
            dist[b] += (objs[c][m] - objs[a][m]) / span
    return dist


def order_crossover(p1: list[int], p2: list[int], rng: random.Random) -> list[int]:
    """Cruce OX: copia un bloque de p1 y completa respetando el orden de p2."""
    i, j = sorted(rng.sample(range(len(p1) + 1), 2))
    block = p1[i:j]
    used = set(block)
    rest = [g for g in p2 if g not in used]
    return rest[:i] + block + rest[i:]


def solve(graph: CityGraph, seed: int = 0, budget: int = 9600, pop_size: int = 60, **_):
    rng = random.Random(seed)
    archive = ParetoArchive()
    base = nearest_neighbour(proxy_matrix(graph, 0.5))
    ref = evaluate(graph, base)
    d0 = min(x[0] for x in ref) if ref else 1.0
    r0 = min(x[1] for x in ref) if ref else 1.0

    def fitness(tour, w):
        labels = evaluate(graph, tour)
        if not labels:
            return (float("inf"),) * 3
        record(archive, labels, tour)
        best = min(labels, key=lambda x: (1 - w) * x[0] / d0 + w * x[1] / r0 + 0.02 * x[2])
        return (best[0], best[1], best[2])

    pop = []
    for i in range(pop_size):
        w = i / (pop_size - 1)
        if i % 10 == 0:
            tour = nearest_neighbour(proxy_matrix(graph, w))
        else:
            tour = rng.sample(range(1, graph.n + 1), graph.n)
        pop.append((tour, w, fitness(tour, w)))
    evaluations = pop_size

    def rank(population):
        objs = [p[2] for p in population]
        info = {}
        for level, front in enumerate(fast_non_dominated_sort(objs)):
            cd = crowding(objs, front)
            for i in front:
                info[i] = (level, -cd[i])
        return info

    while evaluations + pop_size <= budget:
        info = rank(pop)

        def tournament():
            a, b = rng.sample(range(len(pop)), 2)
            return pop[a] if info[a] < info[b] else pop[b]

        children = []
        for _i in range(pop_size):
            a, b = tournament(), tournament()
            tour = order_crossover(a[0], b[0], rng) if rng.random() < 0.9 else list(a[0])
            if rng.random() < 0.8:
                tour = random_neighbour(tour, rng)
            w = min(1.0, max(0.0, (a[1] + b[1]) / 2 + rng.gauss(0, 0.15)))
            children.append((tour, w, fitness(tour, w)))
        evaluations += pop_size
        union = pop + children
        info = rank(union)
        pop = [union[i] for i in sorted(info, key=info.get)[:pop_size]]
    refine(graph, archive)
    return archive, {"evaluations": evaluations}
