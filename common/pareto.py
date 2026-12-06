"""
Utilidades de optimización multiobjetivo (Tema 5):
  - Relación de dominancia de Pareto para minimización de (distancia, riesgo, recargas).
  - Extracción del primer frente no dominado (F0).
  - Cálculo de Hipervolumen dominado (2D/3D) respecto a un punto de referencia.
  - Cálculo de Diversidad de la frontera (distancia euclídea media entre soluciones adyacentes).

Autor: Jose Javier Guerrero
"""

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple


@dataclass
class ParetoSolution:
    """Representa una solución factible no dominada en el espacio de objetivos."""
    permutation: List[int]
    distance: float
    risk: float
    recharges: int
    route: List[int]

    @property
    def objectives(self) -> Tuple[float, float, int]:
        return (self.distance, self.risk, self.recharges)


def dominates(obj_a: Sequence[float], obj_b: Sequence[float]) -> bool:
    """
    Devuelve True si obj_a domina a obj_b (minimización):
    obj_a[i] <= obj_b[i] para todo objetivo i, y obj_a[j] < obj_b[j] en al menos un j.
    """
    not_worse = all(a <= b for a, b in zip(obj_a, obj_b))
    strictly_better = any(a < b for a, b in zip(obj_a, obj_b))
    return not_worse and strictly_better


def filter_pareto_front(solutions: List[ParetoSolution]) -> List[ParetoSolution]:
    """Filtra un conjunto de soluciones y devuelve únicamente el frente no dominado (F0)."""
    front: List[ParetoSolution] = []
    for cand in solutions:
        # Evitar duplicados exactos en objetivos
        if any(
            abs(cand.distance - f.distance) < 1e-4
            and abs(cand.risk - f.risk) < 1e-4
            and cand.recharges == f.recharges
            for f in front
        ):
            continue

        if any(dominates(other.objectives, cand.objectives) for other in solutions):
            continue

        front.append(cand)

    front.sort(key=lambda s: (s.distance, s.risk, s.recharges))
    return front


def compute_hypervolume_2d(
    front: List[ParetoSolution],
    ref_point: Tuple[float, float],
) -> float:
    """
    Calcula el hipervolumen (área) dominado en el plano (distancia, riesgo)
    respecto al punto de referencia nadir ref_point = (ref_dist, ref_risk).
    """
    if not front:
        return 0.0

    # Proyección no dominada en 2D (distancia, riesgo)
    pts = []
    for s in front:
        if s.distance < ref_point[0] and s.risk < ref_point[1]:
            pts.append((s.distance, s.risk))

    if not pts:
        return 0.0

    # Filtrar no dominados en 2D y ordenar por distancia creciente
    nd_2d = []
    for p in pts:
        if not any(q[0] <= p[0] and q[1] <= p[1] and (q[0] < p[0] or q[1] < p[1]) for q in pts):
            if not any(abs(q[0] - p[0]) < 1e-6 and abs(q[1] - p[1]) < 1e-6 for q in nd_2d):
                nd_2d.append(p)

    nd_2d.sort(key=lambda x: x[0])

    hv = 0.0
    prev_risk = ref_point[1]
    for dist_val, risk_val in nd_2d:
        width = ref_point[0] - dist_val
        height = prev_risk - risk_val
        if width > 0 and height > 0:
            hv += width * height
            prev_risk = risk_val

    return round(hv, 2)


def compute_diversity(front: List[ParetoSolution]) -> float:
    """
    Calcula la diversidad de la frontera de Pareto como la distancia euclídea media
    entre soluciones consecutivas ordenadas por distancia (normalizada en [0, 1]).
    """
    if len(front) < 2:
        return 0.0

    ordered = sorted(front, key=lambda s: (s.distance, s.risk))
    d_vals = [s.distance for s in ordered]
    r_vals = [s.risk for s in ordered]

    d_span = max(d_vals) - min(d_vals) or 1.0
    r_span = max(r_vals) - min(r_vals) or 1.0

    step_dists = []
    for i in range(len(ordered) - 1):
        dd = (ordered[i + 1].distance - ordered[i].distance) / d_span
        dr = (ordered[i + 1].risk - ordered[i].risk) / r_span
        step_dists.append(math.hypot(dd, dr))

    return round(sum(step_dists) / len(step_dists), 4)
