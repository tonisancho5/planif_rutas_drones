"""Archivo de soluciones no dominadas y métricas de calidad (3 objetivos, minimizar)."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Solution:
    dist: float
    risk: float
    recharges: int
    tour: tuple[int, ...]       # destinos en orden de visita (sin el hub)
    choices: tuple              # LegOption elegida en cada tramo

    @property
    def obj(self) -> tuple[float, float, int]:
        return (self.dist, self.risk, self.recharges)


class ParetoArchive:
    """Una "escalera" 2D (distancia creciente, riesgo decreciente) por cada nº de recargas.

    La consulta de dominancia cuesta O(K log m), con K niveles de recarga.
    """

    def __init__(self) -> None:
        self.levels: dict[int, tuple[list[float], list[float], list[Solution]]] = {}

    def dominated(self, d: float, r: float, k: int, eps: float = 0.0) -> bool:
        """¿Hay alguna solución que domine (salvo factor 1+eps) al punto (d, r, k)?"""
        d, r = d * (1 + eps) + 1e-9, r * (1 + eps) + 1e-9
        for level, (ds, rs, _) in self.levels.items():
            if level <= k:
                i = bisect_right(ds, d)
                if i and rs[i - 1] <= r:
                    return True
        return False

    def add(self, sol: Solution) -> bool:
        d, r, k = sol.obj
        if self.dominated(d, r, k):
            return False
        for level, (ds, rs, sols) in self.levels.items():
            if level >= k:        # elimina lo que la nueva solución domina
                keep = [i for i in range(len(ds)) if not (ds[i] >= d and rs[i] >= r)]
                if len(keep) != len(ds):
                    ds[:] = [ds[i] for i in keep]
                    rs[:] = [rs[i] for i in keep]
                    sols[:] = [sols[i] for i in keep]
        ds, rs, sols = self.levels.setdefault(k, ([], [], []))
        i = bisect_right(ds, d)
        ds.insert(i, d)
        rs.insert(i, r)
        sols.insert(i, sol)
        return True

    def solutions(self) -> list[Solution]:
        return [s for k in sorted(self.levels) for s in self.levels[k][2]]


def nondominated(points: np.ndarray) -> np.ndarray:
    """Máscara booleana de las filas no dominadas."""
    mask = np.ones(len(points), dtype=bool)
    for i, p in enumerate(points):
        if mask[i]:
            worse = np.all(points >= p, axis=1) & np.any(points > p, axis=1)
            mask[worse] = False
    return mask


def _hv2d(points: np.ndarray, ref: np.ndarray) -> float:
    area, best_y = 0.0, ref[1]
    for x, y in points[np.lexsort((points[:, 1], points[:, 0]))]:
        if x < ref[0] and y < best_y:
            area += (ref[0] - x) * (best_y - y)
            best_y = y
    return area


def hypervolume(points: np.ndarray, ref: np.ndarray) -> float:
    """Hipervolumen exacto en 3D por rebanadas a lo largo del tercer objetivo."""
    if len(points) == 0:
        return 0.0
    zs = np.unique(points[:, 2])
    total = 0.0
    for i, z in enumerate(zs):
        top = zs[i + 1] if i + 1 < len(zs) else ref[2]
        if z < ref[2]:
            total += _hv2d(points[points[:, 2] <= z][:, :2], ref) * (min(top, ref[2]) - z)
    return total


def diversity(points: np.ndarray) -> float:
    """Distancia euclídea media entre pares de soluciones de la frontera."""
    if len(points) < 2:
        return 0.0
    diff = points[:, None, :] - points[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=2))
    return float(dist.sum() / (len(points) * (len(points) - 1)))
