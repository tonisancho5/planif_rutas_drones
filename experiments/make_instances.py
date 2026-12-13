"""Crea el dataset del experimento (semillas fijas)."""
from common.instance import generate

SPECS = [(10, 101, 3), (15, 102, 4), (20, 103, 4), (25, 104, 5)]

if __name__ == "__main__":
    for n, seed, polys in SPECS:
        generate(n, seed, polys).save(f"instances/city_n{n}.json")
        print(f"instances/city_n{n}.json")
