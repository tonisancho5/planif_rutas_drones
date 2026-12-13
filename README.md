# Planificación multiobjetivo de rutas de drones en entornos urbanos

Minimiza **distancia**, **riesgo** y **recargas** en un circuito hub → destinos → hub que
evita zonas no-fly.

## Uso
Requiere Python ≥ 3.10.

```bash
make install                                   # numpy, matplotlib, reportlab
make run                                       # los 4 algoritmos en la instancia N=10
make run INSTANCE=instances/city_n25.json ALGO=sa
make test                                      # tests (~1 min)
make experiments                               # experimentos completos (~25 min)
make memoria NOMBRE="Tu Nombre" FECHA="dd/mm/aaaa" REPO="https://github.com/..."
```
Sin `make` (p. ej. en Windows): `python main.py instances/city_n10.json --algo all`.

## Estructura
| Carpeta | Contenido |
|---|---|
| `exact_bb/` | Branch-and-Bound con cotas inferiores |
| `geo_heuristic/` | Construcción geométrica + 2-opt / Or-opt |
| `metaheuristic/` | Simulated annealing y NSGA-II |
| `common/` | Geometría, visibilidad, grafo, etiquetas, Pareto, métricas, gráficas |
| `instances/` | Dataset (N = 10, 15, 20, 25) |
| `experiments/` | Generador de instancias y banco de pruebas |
| `results/` | Resultados crudos (`raw.json`), resumen (`summary.csv`) y figuras |
| `tests/` | Geometría, hipervolumen, factibilidad, B&B contra fuerza bruta |
| `docs/` | Memoria (PDF y su generador) |

## Formato de instancia
```json
{"name": "demo", "hub": [5, 5], "destinations": [[1, 2]], "stations": [[3, 3]],
 "no_fly": [[[6, 6], [7, 6], [7, 7]]],
 "risk_zones": [{"center": [4, 4], "sigma": 0.8, "weight": 1.0}],
 "battery_capacity": 18.0, "wind": [0.2, 0.0]}
```
Coordenadas en km dentro de un cuadrado 10×10. Los polígonos deben ser convexos.

Los tiempos dependen de la máquina. Con límite de tiempo, los resultados del B&B
también pueden variar en otro equipo.
