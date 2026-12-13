"""Geometría computacional básica (Tema 7): orientación, intersección y visibilidad."""
from __future__ import annotations

import math

Point = tuple[float, float]
EPS = 1e-9


def orientation(a: Point, b: Point, c: Point) -> int:
    """Signo del producto vectorial (b-a) x (c-a): 1 antihorario, -1 horario, 0 colineal."""
    v = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return 0 if abs(v) < EPS else (1 if v > 0 else -1)


def on_segment(a: Point, b: Point, p: Point) -> bool:
    """Indica si p, colineal con ab, cae dentro de la caja del segmento."""
    return (min(a[0], b[0]) - EPS <= p[0] <= max(a[0], b[0]) + EPS
            and min(a[1], b[1]) - EPS <= p[1] <= max(a[1], b[1]) + EPS)


def segments_intersect(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    """Test de intersección de los segmentos p1p2 y q1q2, incluidos los casos degenerados."""
    o1, o2 = orientation(p1, p2, q1), orientation(p1, p2, q2)
    o3, o4 = orientation(q1, q2, p1), orientation(q1, q2, p2)
    if o1 != o2 and o3 != o4:
        return True
    return ((o1 == 0 and on_segment(p1, p2, q1)) or (o2 == 0 and on_segment(p1, p2, q2))
            or (o3 == 0 and on_segment(q1, q2, p1)) or (o4 == 0 and on_segment(q1, q2, p2)))


def point_in_polygon(p: Point, poly: list[Point]) -> bool:
    """Algoritmo del rayo: paridad de cruces de una semirrecta horizontal."""
    inside = False
    for i, a in enumerate(poly):
        b = poly[(i + 1) % len(poly)]
        if (a[1] > p[1]) != (b[1] > p[1]):
            if p[0] < a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]):
                inside = not inside
    return inside


def segment_blocked(p: Point, q: Point, polygons: list[list[Point]]) -> bool:
    """True si el segmento pq toca el borde o el interior de alguna zona no-fly."""
    lo_x, hi_x = min(p[0], q[0]), max(p[0], q[0])
    lo_y, hi_y = min(p[1], q[1]), max(p[1], q[1])
    for poly in polygons:
        xs, ys = [v[0] for v in poly], [v[1] for v in poly]
        # Descarte rápido por cajas envolventes.
        if hi_x < min(xs) or lo_x > max(xs) or hi_y < min(ys) or lo_y > max(ys):
            continue
        for i, a in enumerate(poly):
            if segments_intersect(p, q, a, poly[(i + 1) % len(poly)]):
                return True
        if point_in_polygon(((p[0] + q[0]) / 2, (p[1] + q[1]) / 2), poly):
            return True
    return False


def inflate(poly: list[Point], margin: float) -> list[Point]:
    """Desplaza los vértices de un polígono convexo hacia fuera (margen de seguridad)."""
    cx = sum(v[0] for v in poly) / len(poly)
    cy = sum(v[1] for v in poly) / len(poly)
    out = []
    for x, y in poly:
        d = math.hypot(x - cx, y - cy)
        out.append((x + margin * (x - cx) / d, y + margin * (y - cy) / d))
    return out
