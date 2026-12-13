"""Juegos de test (CE2): geometría, métricas, factibilidad y exactitud del B&B."""
import itertools
import unittest

import numpy as np

from common.evaluator import evaluate
from common.geometry import point_in_polygon, segment_blocked, segments_intersect
from common.graph import CityGraph
from common.instance import Instance, generate
from common.pareto import ParetoArchive, Solution, hypervolume
from main import ALGORITHMS

SQUARE = [(1, 1), (2, 1), (2, 2), (1, 2)]


class Geometry(unittest.TestCase):
    def test_intersections(self):
        self.assertTrue(segments_intersect((0, 0), (2, 2), (0, 2), (2, 0)))
        self.assertTrue(segments_intersect((0, 0), (1, 1), (1, 1), (2, 0)))   # toque
        self.assertTrue(segments_intersect((0, 0), (2, 0), (1, 0), (3, 0)))   # colineal
        self.assertFalse(segments_intersect((0, 0), (1, 0), (0, 1), (1, 1)))

    def test_polygon(self):
        self.assertTrue(point_in_polygon((1.5, 1.5), SQUARE))
        self.assertTrue(segment_blocked((0, 1.5), (3, 1.5), [SQUARE]))
        self.assertTrue(segment_blocked((1.2, 1.2), (1.8, 1.8), [SQUARE]))    # interior
        self.assertFalse(segment_blocked((0, 0), (3, 0), [SQUARE]))


class Pareto(unittest.TestCase):
    def test_archive(self):
        a = ParetoArchive()
        for d, r, k in [(5, 5, 1), (4, 6, 1), (6, 4, 1), (5, 5, 0), (7, 7, 0)]:
            a.add(Solution(d, r, k, (), ()))
        self.assertEqual(sorted(s.obj for s in a.solutions()),
                         [(4, 6, 1), (5, 5, 0), (6, 4, 1)])

    def test_hypervolume(self):
        ref = np.array([2.0, 2.0, 2.0])
        self.assertAlmostEqual(hypervolume(np.array([[1.0, 1, 1]]), ref), 1.0)
        self.assertAlmostEqual(hypervolume(np.array([[1.0, 1, 1], [0, 1.5, 1.5]]), ref), 1.25)


class Solvers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = CityGraph(generate(5, 7, 3))

    def check_feasible(self, graph, sol):
        self.assertEqual(sorted(sol.tour), list(range(1, graph.n + 1)))
        used = 0.0
        for option in sol.choices:
            for p, q in zip(option.path, option.path[1:]):
                self.assertFalse(segment_blocked(p, q, graph.polygons))
            self.assertLessEqual(used + option.b1, graph.B + 1e-9)
            used = option.b2 if option.k else used + option.b1
        self.assertLessEqual(used, graph.B + 1e-9)

    def test_all_routes_are_feasible(self):
        for name, solve in ALGORITHMS.items():
            with self.subTest(name):
                archive, _ = solve(self.graph, seed=1)
                self.assertTrue(archive.solutions())
                for sol in archive.solutions():
                    self.check_feasible(self.graph, sol)

    def test_branch_and_bound_covers_brute_force(self):
        eps = 0.01
        archive, stats = ALGORITHMS["bb"](self.graph, eps=eps)
        self.assertTrue(stats["complete"])
        for tour in itertools.permutations(range(1, self.graph.n + 1)):
            for lab in evaluate(self.graph, tour, eps=0.0, cap=None):
                self.assertTrue(archive.dominated(lab[0], lab[1], lab[2], (1 + eps) ** 2 - 1),
                                (tour, lab[:3]))

    def test_seed_reproducibility(self):
        for name in ("sa", "nsga2"):
            a, _ = ALGORITHMS[name](self.graph, seed=3)
            b, _ = ALGORITHMS[name](self.graph, seed=3)
            self.assertEqual([s.obj for s in a.solutions()], [s.obj for s in b.solutions()])

    def test_instances_load(self):
        for n in (10, 15, 20, 25):
            inst = Instance.load(f"instances/city_n{n}.json")
            self.assertEqual(inst.n, n)
            self.assertGreaterEqual(len(inst.no_fly), 3)


if __name__ == "__main__":
    unittest.main()
