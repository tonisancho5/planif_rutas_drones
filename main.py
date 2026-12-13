"""Punto de entrada: resuelve una instancia .json con uno o todos los algoritmos."""
from __future__ import annotations

import argparse
import json
import os
import time

from common.graph import CityGraph
from common.instance import Instance
from common.plots import plot_front, plot_routes
from exact_bb import solver as bb
from geo_heuristic import solver as geo
from metaheuristic import annealing, nsga2

ALGORITHMS = {"bb": bb.solve, "geo": geo.solve, "sa": annealing.solve, "nsga2": nsga2.solve}


def main() -> None:
    ap = argparse.ArgumentParser(description="Planificación multiobjetivo de rutas de drones")
    ap.add_argument("instance", help="archivo de instancia .json")
    ap.add_argument("--algo", choices=[*ALGORITHMS, "all"], default="all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time-limit", type=float, default=60.0, help="límite del B&B (s)")
    ap.add_argument("--out", default="results/run")
    args = ap.parse_args()

    inst = Instance.load(args.instance)
    graph = CityGraph(inst)
    os.makedirs(args.out, exist_ok=True)
    fronts = {}
    for name in ALGORITHMS if args.algo == "all" else [args.algo]:
        start = time.perf_counter()
        archive, stats = ALGORITHMS[name](graph, seed=args.seed, time_limit=args.time_limit)
        elapsed = time.perf_counter() - start
        sols = archive.solutions()
        fronts[name] = [s.obj for s in sols]
        if not sols:
            print(f"[{name}] sin soluciones factibles")
            continue
        best_d = min(sols, key=lambda s: s.dist)
        print(f"[{name}] {elapsed:.2f} s | {len(sols)} soluciones | "
              f"dist mín {best_d.dist:.2f} | riesgo mín {min(s.risk for s in sols):.2f} | "
              f"recargas mín {min(s.recharges for s in sols)} | {stats}")
        with open(f"{args.out}/{inst.name}_{name}.json", "w", encoding="utf-8") as fh:
            json.dump([{"distance": s.dist, "risk": s.risk, "recharges": s.recharges,
                        "tour": [0, *s.tour, 0],
                        "stations": [o.station for o in s.choices if o.k]} for s in sols],
                      fh, indent=1)
        plot_routes(graph, sols, f"{args.out}/{inst.name}_{name}_rutas.png", name)
    plot_front(fronts, f"{args.out}/{inst.name}_frontera.png", inst.name)
    print(f"Resultados en {args.out}/")


if __name__ == "__main__":
    main()
