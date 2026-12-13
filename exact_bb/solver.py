"""Branch-and-Bound multiobjetivo (DFS con vuelta atrás) y poda por cotas inferiores.

Garantía: si termina antes del límite de tiempo, toda solución del modelo discreto
queda cubierta por la frontera devuelta con un factor aproximado (1+eps)^2 en
distancia y riesgo (eps en la poda por archivo y eps repartido entre niveles).
"""
from __future__ import annotations

import math
import time

from common.evaluator import ROOT, evaluate, extend, prune, record
from common.graph import CityGraph
from common.pareto import ParetoArchive
from common.tours import nearest_neighbour, proxy_matrix


class BranchAndBound:
    def __init__(self, graph: CityGraph, eps: float = 0.01, time_limit: float = 60.0) -> None:
        self.g, self.eps, self.time_limit = graph, eps, time_limit
        n = graph.n + 1
        self.full = (1 << n) - 2                 # máscara con todos los destinos
        mins = lambda f: [[min(f(o) for o in graph.legs[i, j]) if i != j else math.inf
                           for j in range(n)] for i in range(n)]
        self.md = mins(lambda o: o.dist)
        self.mr = mins(lambda o: o.risk)
        self.mb = mins(lambda o: o.b1 + o.b2)
        # Vecinos ordenados de cada nodo: acelera el cálculo de mínimos en las cotas.
        order = lambda m: [sorted((j for j in range(n) if j != i), key=lambda j: m[i][j])
                           for i in range(n)]
        transpose = lambda m: [list(c) for c in zip(*m)]
        self.tables = [(m, order(m), transpose(m), order(transpose(m)))
                       for m in (self.md, self.mr, self.mb)]
        self.cache: dict[tuple[int, int], tuple[float, float, float]] = {}

    def lower_bound(self, cur: int, remaining: int) -> tuple[float, float, float]:
        """Cota inferior de (dist, riesgo, batería) para ir de cur al hub visitando remaining.

        Relajación de asignación: cada nodo pendiente necesita un arco de salida
        y uno de entrada; se toma la mayor de las dos sumas de mínimos.
        """
        key = (cur, remaining)
        if key in self.cache:
            return self.cache[key]
        rest = [v for v in range(1, self.g.n + 1) if remaining >> v & 1]
        bounds = []
        for out, out_order, inc, inc_order in self.tables:
            targets = remaining | 1
            s_out = sum(next(out[v][j] for j in out_order[v] if targets >> j & 1)
                        for v in (cur, *rest) if rest or v == cur) if rest else out[cur][0]
            sources = remaining | (1 << cur)
            s_in = sum(next(inc[v][j] for j in inc_order[v] if sources >> j & 1)
                       for v in (0, *rest)) if rest else out[cur][0]
            bounds.append(max(s_out, s_in))
        self.cache[key] = tuple(bounds)
        return self.cache[key]

    def solve(self) -> tuple[ParetoArchive, dict]:
        g = self.g
        archive = ParetoArchive()
        start = time.perf_counter()
        stats = {"nodes": 0, "pruned": 0, "complete": True}
        warm = nearest_neighbour(proxy_matrix(g, 0.5))
        record(archive, evaluate(g, warm), warm)
        level_eps = self.eps / (g.n + 1)
        tour: list[int] = []

        def bounded(labels, lb):
            """Descarta etiquetas cuya mejor terminación posible ya está dominada."""
            lb_d, lb_r, lb_b = lb
            out = []
            for lab in labels:
                lb_k = max(0, math.ceil((lab[3] + lb_b - g.B) / g.B - 1e-9))
                if not archive.dominated(lab[0] + lb_d, lab[1] + lb_r, lab[2] + lb_k, self.eps):
                    out.append(lab)
            return out

        def dfs(cur: int, visited: int, labels: list) -> None:
            stats["nodes"] += 1
            if time.perf_counter() - start > self.time_limit:
                stats["complete"] = False
                return
            if visited == self.full:
                record(archive, prune(extend(labels, g.legs[cur, 0], g.B), level_eps), tour)
                return
            children = [j for j in range(1, g.n + 1) if not visited >> j & 1]
            children.sort(key=lambda j: self.md[cur][j] + 2 * self.mr[cur][j])
            for j in children:
                if not stats["complete"]:
                    return
                lb = self.lower_bound(j, self.full & ~(visited | 1 << j))
                new = bounded(extend(labels, g.legs[cur, j], g.B), lb)
                new = prune(new, level_eps) if new else new
                if not new:
                    stats["pruned"] += 1
                    continue
                tour.append(j)
                dfs(j, visited | 1 << j, new)
                tour.pop()

        dfs(0, 0, [ROOT])
        return archive, stats


def solve(graph: CityGraph, seed: int = 0, time_limit: float = 60.0, eps: float = 0.01):
    """Interfaz común; el algoritmo es determinista (seed no se usa)."""
    return BranchAndBound(graph, eps, time_limit).solve()
