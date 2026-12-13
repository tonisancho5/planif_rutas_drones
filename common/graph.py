"""Grafo dirigido multi-atributo construido sobre un grafo de visibilidad.

Para cada par de nodos (hub, destinos, estaciones) se calculan varios caminos
alternativos libres de zonas no-fly, con pesos w = (distancia, riesgo, batería).
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

from .geometry import inflate, point_in_polygon, segment_blocked
from .instance import Instance

LAMBDAS = (0.0, 1.0, 6.0)   # aversión al riesgo de cada camino alternativo
MARGIN = 0.08               # holgura (km) alrededor de las zonas no-fly
BASE_RISK = 0.02            # riesgo por km en cualquier punto de la ciudad


@dataclass(frozen=True)
class Arc:
    dist: float
    risk: float
    batt: float
    path: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class LegOption:
    """Forma de ir de un destino a otro, directa (k=0) o con una recarga (k=1)."""
    dist: float
    risk: float
    k: int
    b1: float            # batería consumida hasta la estación (o hasta el final)
    b2: float            # batería consumida después de recargar (0 si k=0)
    path: tuple          # secuencia de puntos geométricos
    station: int = -1


def segment_risk(p, q, zones, step: float = 0.1) -> float:
    """Integral numérica (regla del punto medio) de la densidad de riesgo sobre pq."""
    length = math.dist(p, q)
    m = max(1, int(length / step))
    total = 0.0
    for i in range(m):
        t = (i + 0.5) / m
        x, y = p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])
        dens = BASE_RISK
        for z in zones:
            d2 = (x - z["center"][0]) ** 2 + (y - z["center"][1]) ** 2
            dens += z["weight"] * math.exp(-d2 / (2 * z["sigma"] ** 2))
        total += dens
    return total * length / m


def pareto_filter(items: list, key) -> list:
    """Elimina los elementos cuyo vector key(x) está dominado o repetido."""
    kept: list = []
    for item in sorted(items, key=key):
        v = key(item)
        if not any(all(a <= b + 1e-9 for a, b in zip(key(o), v)) for o in kept):
            kept.append(item)
    return kept


class CityGraph:
    """Nodos: 0 = hub, 1..n = destinos, n+1.. = estaciones de recarga."""

    def __init__(self, inst: Instance) -> None:
        self.inst = inst
        self.n = inst.n
        self.B = inst.battery_capacity
        self.polygons = [[tuple(v) for v in p] for p in inst.no_fly]
        self.nodes = [tuple(p) for p in [inst.hub, *inst.destinations, *inst.stations]]
        self.station_ids = range(self.n + 1, len(self.nodes))
        self._build_visibility()
        self.arcs = self._build_arcs()
        self.legs = self._build_legs()

    # ------------------------------------------------------------------ visibilidad
    def _build_visibility(self) -> None:
        pts = list(self.nodes)
        for poly in self.polygons:                    # vértices para rodear obstáculos
            pts += inflate(poly, MARGIN)
        for z in self.inst.risk_zones:                # puntos para rodear zonas sensibles
            cx, cy, s = *z["center"], z["sigma"]
            for i in range(8):
                p = (cx + 1.8 * s * math.cos(i * math.pi / 4),
                     cy + 1.8 * s * math.sin(i * math.pi / 4))
                if (0 <= p[0] <= 10 and 0 <= p[1] <= 10
                        and not any(point_in_polygon(p, q) for q in self.polygons)):
                    pts.append(p)
        self.points = pts
        wx, wy = self.inst.wind
        self.adj: list[list[tuple[int, float, float, float]]] = [[] for _ in pts]
        for i, p in enumerate(pts):
            for j in range(i + 1, len(pts)):
                q = pts[j]
                d = math.dist(p, q)
                if d < 1e-9 or segment_blocked(p, q, self.polygons):
                    continue
                r = segment_risk(p, q, self.inst.risk_zones)
                along = ((q[0] - p[0]) * wx + (q[1] - p[1]) * wy) / d
                # El viento a favor reduce el consumo; en contra lo aumenta.
                self.adj[i].append((j, d, r, d * (1 - along)))
                self.adj[j].append((i, d, r, d * (1 + along)))

    # ------------------------------------------------------------------ caminos
    def _dijkstra(self, src: int, lam: float) -> dict[int, Arc]:
        best = {src: 0.0}
        info = {src: (0.0, 0.0, 0.0, -1)}
        heap = [(0.0, src)]
        while heap:
            cost, u = heapq.heappop(heap)
            if cost > best[u]:
                continue
            d0, r0, b0, _ = info[u]
            for v, d, r, b in self.adj[u]:
                nc = cost + d + lam * r
                if nc < best.get(v, math.inf):
                    best[v] = nc
                    info[v] = (d0 + d, r0 + r, b0 + b, u)
                    heapq.heappush(heap, (nc, v))
        out = {}
        for t in range(len(self.nodes)):
            if t == src or t not in info:
                continue
            path, u = [], t
            while u != -1:
                path.append(self.points[u])
                u = info[u][3]
            d, r, b, _ = info[t]
            out[t] = Arc(d, r, b, tuple(reversed(path)))
        return out

    def _build_arcs(self) -> dict[tuple[int, int], list[Arc]]:
        arcs: dict[tuple[int, int], list[Arc]] = {}
        for src in range(len(self.nodes)):
            for lam in LAMBDAS:
                for dst, arc in self._dijkstra(src, lam).items():
                    arcs.setdefault((src, dst), []).append(arc)
        return {key: pareto_filter(v, lambda a: (a.dist, a.risk, a.batt))
                for key, v in arcs.items()}

    def _build_legs(self) -> dict[tuple[int, int], list[LegOption]]:
        legs = {}
        customers = range(self.n + 1)
        for i in customers:
            for j in customers:
                if i == j:
                    continue
                direct = [LegOption(a.dist, a.risk, 0, a.batt, 0.0, a.path)
                          for a in self.arcs.get((i, j), []) if a.batt <= self.B]
                via = []
                for s in self.station_ids:
                    for a in self.arcs.get((i, s), []):
                        for c in self.arcs.get((s, j), []):
                            if a.batt <= self.B and c.batt <= self.B:
                                via.append(LegOption(a.dist + c.dist, a.risk + c.risk, 1,
                                                     a.batt, c.batt, a.path + c.path[1:], s))
                legs[i, j] = (pareto_filter(direct, lambda o: (o.dist, o.risk, o.b1))
                              + pareto_filter(via, lambda o: (o.dist, o.risk, o.b1, o.b2)))
                if not legs[i, j]:
                    raise ValueError(f"No hay forma factible de volar de {i} a {j}.")
        return legs
