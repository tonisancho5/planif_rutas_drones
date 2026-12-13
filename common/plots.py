"""Visualizaciones de mapas, rutas y fronteras de Pareto."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABELS = {"bb": "Branch-and-Bound", "geo": "Geométrica", "sa": "Sim. annealing",
          "nsga2": "NSGA-II"}
COLORS = {"bb": "#2a6fdb", "geo": "#d9730d", "sa": "#1a9e6b", "nsga2": "#8a4fbf"}
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "<", ">"]


def draw_map(ax, graph) -> None:
    inst = graph.inst
    xs = ys = np.linspace(0, 10, 200)
    X, Y = np.meshgrid(xs, ys)
    Z = sum(z["weight"] * np.exp(-((X - z["center"][0]) ** 2 + (Y - z["center"][1]) ** 2)
                                 / (2 * z["sigma"] ** 2)) for z in inst.risk_zones)
    ax.imshow(Z, extent=(0, 10, 0, 10), origin="lower", cmap="Reds", alpha=0.45)
    for poly in inst.no_fly:
        ax.add_patch(plt.Polygon(poly, color="#333333", alpha=0.85))
    d = np.array(inst.destinations)
    s = np.array(inst.stations)
    ax.scatter(d[:, 0], d[:, 1], s=18, c="black", zorder=4, label="destino")
    ax.scatter(s[:, 0], s[:, 1], s=55, marker="^", c="#1a9e6b", zorder=4, label="recarga")
    ax.scatter(*inst.hub, s=130, marker="*", c="#2a6fdb", zorder=5, label="hub")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect("equal")


def draw_route(ax, solution, color="#2a6fdb") -> None:
    for option in solution.choices:
        p = np.array(option.path)
        ax.plot(p[:, 0], p[:, 1], color=color, lw=1.2, zorder=3)


def plot_routes(graph, solutions, path: str, name: str) -> None:
    """Dos extremos de la frontera: mínima distancia y mínimo riesgo."""
    picks = [("Mínima distancia", min(solutions, key=lambda s: (s.dist, s.risk))),
             ("Mínimo riesgo", min(solutions, key=lambda s: (s.risk, s.dist)))]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6))
    for ax, (title, sol) in zip(axes, picks):
        draw_map(ax, graph)
        draw_route(ax, sol)
        ax.set_title(f"{title}: d={sol.dist:.1f} km, r={sol.risk:.1f}, k={sol.recharges}",
                     fontsize=9)
    axes[0].legend(loc="upper left", fontsize=7)
    fig.suptitle(f"{LABELS[name]} — {graph.inst.name}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def scatter_front(ax, fronts: dict) -> None:
    """Distancia frente a riesgo; el color es el algoritmo y el símbolo las recargas."""
    for name, pts in fronts.items():
        for k in sorted({p[2] for p in pts}):
            sel = np.array([p[:2] for p in pts if p[2] == k])
            ax.scatter(sel[:, 0], sel[:, 1], s=14, alpha=0.75, color=COLORS[name],
                       marker=MARKERS[int(k) % len(MARKERS)])
    ax.set_xlabel("Distancia (km)")
    ax.set_ylabel("Riesgo acumulado")


def front_legend(fronts: dict):
    handles = [plt.Line2D([], [], ls="", marker="o", color=COLORS[n], label=LABELS[n])
               for n in fronts]
    ks = sorted({int(p[2]) for pts in fronts.values() for p in pts})
    handles += [plt.Line2D([], [], ls="", marker=MARKERS[k % len(MARKERS)], color="gray",
                           label=f"{k} recargas") for k in ks]
    return handles


def plot_front(fronts: dict, path: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    scatter_front(ax, fronts)
    if any(fronts.values()):
        ax.legend(handles=front_legend(fronts), fontsize=7)
    ax.set_title(f"Aproximación a la frontera de Pareto — {title}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
