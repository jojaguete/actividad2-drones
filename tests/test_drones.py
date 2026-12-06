"""
Batería de pruebas unitarias para validar:
  - Intersección de segmentos y detección de inclusión en polígonos no-fly (Tema 7).
  - Dominancia de Pareto, hipervolumen y diversidad (Tema 5).
  - Factibilidad de las rutas generadas por exact_bb, geo_heuristic y metaheuristic.

Autor: Jose Javier Guerrero
"""

import os
import tempfile
import unittest

from common.geometry import point_in_polygon, segment_is_valid, segments_intersect
from common.model import generate_urban_instance, load_instance
from common.pareto import ParetoSolution, compute_diversity, compute_hypervolume_2d, dominates, filter_pareto_front
from exact_bb.solver import solve_branch_and_bound
from geo_heuristic.solver import solve_geometric_visibility
from metaheuristic.solver import solve_multiobjective_sa


class TestDronePlanning(unittest.TestCase):
    def test_segment_intersection_and_polygon(self):
        # Segmentos que se cruzan en X
        self.assertTrue(segments_intersect((0, 0), (10, 10), (0, 10), (10, 0)))
        # Segmentos paralelos disjuntos
        self.assertFalse(segments_intersect((0, 0), (10, 0), (0, 5), (10, 5)))
        # Segmentos colineales que se solapan
        self.assertTrue(segments_intersect((0, 0), (5, 0), (3, 0), (8, 0)))

        square = [(2, 2), (6, 2), (6, 6), (2, 6)]
        self.assertTrue(point_in_polygon((4, 4), square))
        self.assertTrue(point_in_polygon((2, 4), square))  # En el borde
        self.assertFalse(point_in_polygon((1, 1), square))

        # Tramo que atraviesa el polígono no-fly debe ser rechazado
        self.assertFalse(segment_is_valid((0, 4), (8, 4), [square]))
        # Tramo que rodea por fuera debe ser válido
        self.assertTrue(segment_is_valid((0, 1), (8, 1), [square]))

    def test_pareto_dominance_and_metrics(self):
        s1 = ParetoSolution([1, 2], 100.0, 50.0, 1, [0, 1, 2, 0])
        s2 = ParetoSolution([2, 1], 120.0, 30.0, 1, [0, 2, 1, 0])
        s3 = ParetoSolution([1, 2], 130.0, 60.0, 2, [0, 1, 2, 0])  # Dominada por s1

        self.assertTrue(dominates(s1.objectives, s3.objectives))
        self.assertFalse(dominates(s1.objectives, s2.objectives))

        front = filter_pareto_front([s1, s2, s3])
        self.assertEqual(len(front), 2)
        hv = compute_hypervolume_2d(front, (150.0, 80.0))
        self.assertGreater(hv, 0.0)
        div = compute_diversity(front)
        self.assertGreater(div, 0.0)

    def test_solvers_feasibility_on_small_instance(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "test_N6.json")
            generate_urban_instance(num_destinations=6, seed=101, filepath=json_path)
            inst = load_instance(json_path)

            bb_front, _ = solve_branch_and_bound(inst, timeout_sec=1.0)
            geo_front = solve_geometric_visibility(inst)
            sa_front = solve_multiobjective_sa(inst, seed=42, iterations=80)

            for front in (bb_front, geo_front, sa_front):
                self.assertGreater(len(front), 0)
                for sol in front:
                    # Verificar que visita todos los destinos exactamente una vez
                    self.assertEqual(sorted(sol.permutation), list(range(1, 7)))
                    # Verificar que ningún tramo de la ruta interseca zonas no-fly
                    for idx in range(len(sol.route) - 1):
                        p1 = inst.nodes[sol.route[idx]]
                        p2 = inst.nodes[sol.route[idx + 1]]
                        self.assertTrue(segment_is_valid(p1, p2, inst.no_fly_zones))


if __name__ == "__main__":
    unittest.main()
