"""Experimentos: 5 réplicas por algoritmo e instancia; CSV, métricas y gráficas."""
from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics as st
import time
import tracemalloc

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common.graph import CityGraph
from common.instance import Instance
from common.pareto import diversity, hypervolume, nondominated
from common.plots import COLORS, LABELS, draw_map, draw_route, front_legend, scatter_front
from main import ALGORITHMS

SIZES = (10, 15, 20, 25)


def run_experiments(reps: int, time_limit: float, algos: list[str]) -> dict:
    data = {"time_limit": time_limit, "python": platform.python_version(), "runs": [],
            "memory": [], "graph_time": {}}
    for n in SIZES:
        inst = Instance.load(f"instances/city_n{n}.json")
        t = time.perf_counter()
        graph = CityGraph(inst)
        data["graph_time"][n] = time.perf_counter() - t
        for name in algos:
            solve = ALGORITHMS[name]
            for seed in range(reps):
                t = time.perf_counter()
                archive, stats = solve(graph, seed=seed, time_limit=time_limit)
                elapsed = time.perf_counter() - t
                data["runs"].append({"n": n, "algo": name, "seed": seed, "time": elapsed,
                                     "stats": stats,
                                     "front": [s.obj for s in archive.solutions()]})
                print(f"n={n} {name} seed={seed} {elapsed:.2f}s {stats}", flush=True)
            # La memoria se mide aparte porque tracemalloc distorsiona los tiempos.
            tracemalloc.start()
            solve(graph, seed=0, time_limit=time_limit)
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            data["memory"].append({"n": n, "algo": name, "peak_mb": peak / 2 ** 20})
    return data


def summarise(data: dict) -> list[dict]:
    """Normaliza por instancia (ideal/nadir de la frontera de referencia) y agrega."""
    rows = []
    for n in SIZES:
        runs = [r for r in data["runs"] if r["n"] == n]
        union = np.unique(np.array([p for r in runs for p in r["front"]], float), axis=0)
        reference = union[nondominated(union)]
        lo, span = union.min(axis=0), np.ptp(union, axis=0)
        span[span == 0] = 1
        norm = lambda pts: (np.array(pts, float).reshape(-1, 3) - lo) / span
        ref_point = np.full(3, 1.1)
        ref_norm = norm(reference)
        for algo in ALGORITHMS:
            sel = [r for r in runs if r["algo"] == algo]
            values = {"time": [r["time"] for r in sel], "size": [], "hv": [], "div": [],
                      "igd": [], "dmin": [], "rmin": [], "kmin": []}
            for r in sel:
                pts = norm(r["front"])
                values["size"].append(len(pts))
                values["hv"].append(hypervolume(pts, ref_point) / 1.1 ** 3)
                values["div"].append(diversity(pts))
                # IGD+: distancia media desde la referencia a la frontera obtenida.
                gap = np.maximum(pts[None, :, :] - ref_norm[:, None, :], 0)
                values["igd"].append(float(np.sqrt((gap ** 2).sum(axis=2)).min(axis=1).mean()))
                for j, key in enumerate(("dmin", "rmin", "kmin")):
                    values[key].append(min(p[j] for p in r["front"]))
            row = {"n": n, "algo": algo}
            for key, v in values.items():
                row[key] = st.mean(v)
                row[key + "_std"] = st.pstdev(v)
            row["peak_mb"] = next(m["peak_mb"] for m in data["memory"]
                                  if m["n"] == n and m["algo"] == algo)
            found = {tuple(np.round(p, 6)) for r in sel for p in r["front"]}
            row["ref_share"] = sum(tuple(np.round(p, 6)) in found for p in reference) / len(reference)
            row["complete"] = sum(bool(r["stats"].get("complete", False)) for r in sel)
            rows.append(row)
    return rows


def plot_metric(rows, key, ylabel, path, log=False) -> None:
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    for i, algo in enumerate(ALGORITHMS):
        sel = [r for r in rows if r["algo"] == algo]
        x = np.array([r["n"] for r in sel]) + (i - 1.5) * 0.18
        ax.errorbar(x, [r[key] for r in sel], yerr=[r.get(key + "_std", 0) for r in sel],
                    marker="o", ms=4, capsize=2, color=COLORS[algo], label=LABELS[algo])
    if log:
        ax.set_yscale("log")
    ax.set_xticks(SIZES)
    ax.set_xlabel("N (destinos)")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6.5, loc="lower right" if key == "div" else "best")
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def figures(data: dict, rows: list[dict]) -> None:
    plot_metric(rows, "time", "Tiempo medio (s, log)", "results/tiempo.png", log=True)
    plot_metric(rows, "hv", "Hipervolumen normalizado", "results/hipervolumen.png")
    plot_metric(rows, "div", "Diversidad (dist. media)", "results/diversidad.png")
    plot_metric(rows, "peak_mb", "Memoria pico (MB, log)", "results/memoria.png", log=True)
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 5.6))
    for ax, n in zip(axes.flat, SIZES):
        fronts = {a: next(r["front"] for r in data["runs"]
                          if r["n"] == n and r["algo"] == a and r["seed"] == 0)
                  for a in ALGORITHMS}
        scatter_front(ax, fronts)
        ax.set_title(f"N = {n}", fontsize=10)
    all_fronts = {a: [p for r in data["runs"] if r["algo"] == a and r["seed"] == 0
                      for p in r["front"]] for a in ALGORITHMS}
    fig.legend(handles=front_legend(all_fronts), loc="lower center", ncol=4, fontsize=8)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig("results/fronteras.png", dpi=200)
    plt.close(fig)
    # Ejemplo de ruta sobre el mapa (instancia N=20, solución de mínima distancia).
    graph = CityGraph(Instance.load("instances/city_n20.json"))
    archive, _ = ALGORITHMS["sa"](graph, seed=0)
    sols = archive.solutions()
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.5))
    picks = [("Mínima distancia", min(sols, key=lambda s: (s.dist, s.risk))),
             ("Mínimo riesgo", min(sols, key=lambda s: (s.risk, s.dist)))]
    for ax, (title, s) in zip(axes, picks):
        draw_map(ax, graph)
        draw_route(ax, s)
        ax.set_title(f"{title}\n{s.dist:.1f} km · riesgo {s.risk:.2f} · {s.recharges} rec.",
                     fontsize=9)
    axes[0].legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    fig.savefig("results/rutas.png", dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--only-plots", action="store_true")
    ap.add_argument("--algos", nargs="+", choices=list(ALGORITHMS), default=list(ALGORITHMS),
                    help="repite solo estos y conserva el resto de results/raw.json")
    args = ap.parse_args()
    partial = set(args.algos) != set(ALGORITHMS)
    old = None
    if args.only_plots or partial:
        with open("results/raw.json") as fh:
            old = json.load(fh)
        old["graph_time"] = {int(k): v for k, v in old["graph_time"].items()}
    if args.only_plots:
        data = old
    else:
        data = run_experiments(args.reps, args.time_limit, args.algos)
        if partial:
            for key in ("runs", "memory"):
                data[key] += [x for x in old[key] if x["algo"] not in args.algos]
        with open("results/raw.json", "w") as fh:
            json.dump(data, fh)
    rows = summarise(data)
    with open("results/summary.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    figures(data, rows)


if __name__ == "__main__":
    main()
