"""
Enfoque 2: Algoritmo Geométrico basado en Visibilidad e Intersección de Segmentos (Tema 7).
Construye caminos mínimos libres de colisión con zonas no-fly bajo distintos pesos
de compromiso alpha in [0, 1] entre distancia y riesgo, aplicando construcción voraz
geométrica y mejora local 2-opt libre de cruces para generar una frontera de Pareto diversa.

Autor: Jose Javier Guerrero
"""

from typing import List

from common.model import DroneInstance, evaluate_permutation, precompute_shortest_paths
from common.pareto import ParetoSolution, filter_pareto_front


def _two_opt_improve(
    perm: List[int],
    instance: DroneInstance,
    sp_table,
    alpha_risk: float,
) -> List[int]:
    """
    Aplica búsqueda local 2-opt para eliminar cruces geométricos en el recorrido
    y reducir la combinación ponderada (1 - alpha) * distancia + alpha * riesgo.
    """
    best_perm = list(perm)
    ev_best = evaluate_permutation(best_perm, instance, sp_table)
    if ev_best is None:
        return best_perm

    def scalar_score(ev_tuple) -> float:
        d, r, c, _ = ev_tuple
        return (1.0 - alpha_risk) * d + alpha_risk * r + 15.0 * c

    best_score = scalar_score(ev_best)
    n = len(best_perm)
    improved = True

    while improved:
        improved = False
        for i in range(n - 1):
            for k in range(i + 1, n):
                cand = best_perm[:i] + best_perm[i : k + 1][::-1] + best_perm[k + 1 :]
                ev_cand = evaluate_permutation(cand, instance, sp_table)
                if ev_cand is not None:
                    sc = scalar_score(ev_cand)
                    if sc + 1e-6 < best_score:
                        best_perm = cand
                        best_score = sc
                        improved = True
                        break
            if improved:
                break

    return best_perm


def solve_geometric_visibility(instance: DroneInstance) -> List[ParetoSolution]:
    """
    Genera la frontera de Pareto aproximada combinando:
      - Caminos mínimos en el grafo de visibilidad (evitando polígonos no-fly).
      - Barrido paramétrico de compromiso distancia-riesgo alpha in [0.0, 1.0].
      - Construcción voraz multi-arranque + refinamiento geométrico 2-opt.
    """
    n_dest = len(instance.destinations)
    all_nodes = list(range(1, n_dest + 1))
    candidates: List[ParetoSolution] = []

    alphas = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

    for alpha in alphas:
        sp_alpha = precompute_shortest_paths(instance.adj, len(instance.nodes), alpha_risk=alpha)

        # Probar distintos nodos iniciales para diversificar la cobertura geométrica
        starts = [0] + all_nodes[: min(5, n_dest)]
        for st in starts:
            unvisited = set(all_nodes)
            perm: List[int] = []
            curr = 0
            if st != 0 and st in unvisited:
                perm.append(st)
                unvisited.remove(st)
                curr = st

            while unvisited:
                best_v = None
                best_w = float("inf")
                for v in unvisited:
                    if (curr, v) in sp_alpha:
                        _, d, r, _ = sp_alpha[(curr, v)]
                        w = (1.0 - alpha) * d + alpha * r
                        if w < best_w:
                            best_w = w
                            best_v = v
                if best_v is None:
                    break
                perm.append(best_v)
                unvisited.remove(best_v)
                curr = best_v

            if len(perm) == n_dest:
                refined = _two_opt_improve(perm, instance, sp_alpha, alpha)
                ev = evaluate_permutation(refined, instance, sp_alpha)
                if ev is not None:
                    d_tot, r_tot, c_tot, full_route = ev
                    candidates.append(ParetoSolution(refined, d_tot, r_tot, c_tot, full_route))

    return filter_pareto_front(candidates)
