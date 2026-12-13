"""Lectura, escritura y generación reproducible de instancias JSON."""
from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass

from .geometry import inflate, point_in_polygon, segments_intersect


@dataclass
class Instance:
    name: str
    hub: list[float]
    destinations: list[list[float]]
    stations: list[list[float]]
    no_fly: list[list[list[float]]]      # polígonos convexos
    risk_zones: list[dict]               # {"center": [x, y], "sigma": s, "weight": w}
    battery_capacity: float
    wind: list[float]                    # vector de viento relativo (hace el grafo dirigido)

    @property
    def n(self) -> int:
        return len(self.destinations)

    @staticmethod
    def load(path: str) -> "Instance":
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        inst = Instance(**data)
        inst.validate()
        return inst

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(asdict(self), fh, indent=1)

    def validate(self) -> None:
        if not self.destinations:
            raise ValueError("La instancia no tiene destinos.")
        if self.battery_capacity <= 0:
            raise ValueError("La capacidad de batería debe ser positiva.")
        for p in [self.hub, *self.destinations, *self.stations]:
            if any(point_in_polygon(tuple(p), [tuple(v) for v in z]) for z in self.no_fly):
                raise ValueError(f"El punto {p} está dentro de una zona no-fly.")


def _random_polygon(rng: random.Random, cx: float, cy: float) -> list[list[float]]:
    """Polígono convexo: vértices ordenados por ángulo sobre una circunferencia."""
    k, radius = rng.randint(4, 6), rng.uniform(0.6, 1.1)
    base = rng.uniform(0, 2 * math.pi)
    angles = [base + 2 * math.pi * (i + rng.uniform(-0.2, 0.2)) / k for i in range(k)]
    return [[round(cx + radius * math.cos(a), 3), round(cy + radius * math.sin(a), 3)]
            for a in angles]


def generate(n: int, seed: int, n_polygons: int = 4, n_stations: int = 6) -> Instance:
    """Genera una ciudad de 10x10 km con n destinos, reproducible con la semilla."""
    rng = random.Random(seed)
    hub = [5.0, 5.0]
    polygons: list[list[list[float]]] = []
    centres: list[tuple[float, float]] = []
    while len(polygons) < n_polygons:
        c = (rng.uniform(1.5, 8.5), rng.uniform(1.5, 8.5))
        if math.dist(c, hub) > 1.8 and all(math.dist(c, o) > 2.4 for o in centres):
            centres.append(c)
            polygons.append(_random_polygon(rng, *c))
    blocked = [inflate([tuple(v) for v in p], 0.3) for p in polygons]

    def free_point(others: list[list[float]], min_sep: float) -> list[float]:
        while True:
            p = [round(rng.uniform(0.4, 9.6), 3), round(rng.uniform(0.4, 9.6), 3)]
            if any(point_in_polygon(tuple(p), b) for b in blocked):
                continue
            if all(math.dist(p, o) > min_sep for o in others):
                return p

    # Estaciones de recarga repartidas en anillo para que toda zona tenga una cerca.
    stations: list[list[float]] = []
    for i in range(n_stations):
        ang = 2 * math.pi * i / n_stations
        while True:
            p = [round(5 + 3 * math.cos(ang) + rng.uniform(-0.7, 0.7), 3),
                 round(5 + 3 * math.sin(ang) + rng.uniform(-0.7, 0.7), 3)]
            if not any(point_in_polygon(tuple(p), b) for b in blocked):
                stations.append(p)
                break
    destinations: list[list[float]] = []
    while len(destinations) < n:
        destinations.append(free_point([hub, *destinations, *stations], 0.45))
    zones = [{"center": [round(rng.uniform(1.5, 8.5), 3), round(rng.uniform(1.5, 8.5), 3)],
              "sigma": round(rng.uniform(0.6, 1.2), 3),
              "weight": round(rng.uniform(0.5, 1.5), 3)} for _ in range(5)]
    angle = rng.uniform(0, 2 * math.pi)
    wind = [round(0.2 * math.cos(angle), 3), round(0.2 * math.sin(angle), 3)]
    return Instance(f"city_n{n}", hub, destinations, stations, polygons, zones, 18.0, wind)
