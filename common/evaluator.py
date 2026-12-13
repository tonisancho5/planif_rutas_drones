"""Evaluación de una permutación: programación dinámica con etiquetas.

Dada la secuencia de destinos, decide en cada tramo qué camino usar y si recargar.
Cada etiqueta es (distancia, riesgo, recargas, batería_usada, padre, opción).
"""
from __future__ import annotations

from .graph import CityGraph
from .pareto import Solution

Label = tuple  # (d, r, k, used, parent, option)
ROOT: Label = (0.0, 0.0, 0, 0.0, None, None)


def extend(labels: list[Label], options: list, capacity: float) -> list[Label]:
    """Combina cada etiqueta con cada opción de tramo respetando la batería."""
    out = []
    for lab in labels:
        d, r, k, used = lab[0], lab[1], lab[2], lab[3]
        for o in options:
            if used + o.b1 > capacity:
                continue
            new_used = o.b2 if o.k else used + o.b1
            out.append((d + o.dist, r + o.risk, k + o.k, new_used, lab, o))
    return out


def prune(labels: list[Label], eps: float = 0.0, cap: int | None = None) -> list[Label]:
    """Dominancia en (d, r, k, batería); eps relaja d y r, nunca la factibilidad."""
    labels.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    kept: list[Label] = []
    factor = 1 + eps
    for c in labels:
        r_lim, k, used = c[1] * factor + 1e-9, c[2], c[3] + 1e-9
        for o in kept:               # o.d <= c.d por el orden
            if o[1] <= r_lim and o[2] <= k and o[3] <= used:
                break
        else:
            kept.append(c)
    if cap and len(kept) > cap:      # submuestreo que conserva los extremos
        must = {min(range(len(kept)), key=lambda i: kept[i][j]) for j in (0, 1, 2, 3)}
        step = (len(kept) - 1) / (cap - 1)
        must |= {round(i * step) for i in range(cap)}
        kept = [kept[i] for i in sorted(must)]
    return kept


def to_solution(label: Label, tour: tuple[int, ...]) -> Solution:
    choices, node = [], label
    while node[4] is not None:
        choices.append(node[5])
        node = node[4]
    return Solution(label[0], label[1], label[2], tuple(tour), tuple(reversed(choices)))


def evaluate(graph: CityGraph, tour, eps: float = 0.01, cap: int = 10) -> list[Label]:
    """Etiquetas no dominadas del circuito hub -> tour -> hub (vacío si es infactible)."""
    labels = [ROOT]
    prev = 0
    for node in (*tour, 0):
        labels = prune(extend(labels, graph.legs[prev, node], graph.B), eps, cap)
        if not labels:
            return []
        prev = node
    return labels


def record(archive, labels: list[Label], tour) -> None:
    for lab in labels:
        if not archive.dominated(lab[0], lab[1], lab[2]):
            archive.add(to_solution(lab, tour))


def refine(graph: CityGraph, archive) -> None:
    """Fase final: reevalúa con más etiquetas los circuitos que sobreviven en el archivo.

    Durante la búsqueda se usan pocas etiquetas (rápido); aquí se recupera el
    detalle de las decisiones de camino y recarga de los mejores circuitos.
    """
    for tour in sorted({s.tour for s in archive.solutions()}):
        record(archive, evaluate(graph, tour, eps=0.002, cap=60), tour)
