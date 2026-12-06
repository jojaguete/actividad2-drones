"""
Enfoque 1: Branch-and-Bound Multiobjetivo (Temas 4 y 6).
Explora el árbol de permutaciones de destinos con poda por:
  1. Cotas inferiores admisibles (distancia mínima saliente de nodos no visitados + retorno al hub).
  2. Dominancia parcial de Pareto frente al archivo de soluciones no dominadas halladas.
  3. Límite de tiempo controlado (timeout_sec) para garantizar terminación en instancias grandes.

Autor: Jose Javier Guerrero
"""

import time
from typing import List, Tuple

from common.model import DroneInstance, evaluate_permutation
from common.pareto import ParetoSolution, dominates, filter_pareto_front


def solve_branch_and_bound(
    instance: DroneInstance,
    timeout_sec: float = 1.5,
) -> Tuple[List[ParetoSolution], bool]:
    """
    Ejecuta Branch-and-Bound multiobjetivo sobre la instancia dada.
    Devuelve (frontera_pareto, completado_sin_timeout).
    """
    n_dest = len(instance.destinations)
    all_nodes = list(range(1, n_dest + 1))
    sp = instance.shortest_paths

    # Precalcular cota inferior mínima de salida para cada nodo (0..N)
    min_out_dist = [0.0] * (n_dest + 1)
    min_out_risk = [0.0] * (n_dest + 1)
    for u in range(n_dest + 1):
        best_d = float("inf")
        best_r = float("inf")
        for v in range(n_dest + 1):
            if u != v and (u, v) in sp:
                _, d, r, _ = sp[(u, v)]
                if d < best_d:
                    best_d = d
                if r < best_r:
                    best_r = r
        min_out_dist[u] = best_d if best_d < float("inf") else 0.0
        min_out_risk[u] = best_r if best_r < float("inf") else 0.0

    # Ordenar vecinos prometedores por distancia desde cada nodo
    neighbors_ordered = {}
    for u in range(n_dest + 1):
        cands = [v for v in all_nodes if v != u and (u, v) in sp]
        cands.sort(key=lambda v: sp[(u, v)][1])
        neighbors_ordered[u] = cands

    archive: List[ParetoSolution] = []
    start_time = time.process_time()
    timed_out = False

    def insert_archive(sol: ParetoSolution) -> None:
        nonlocal archive
        for existing in archive:
            if dominates(existing.objectives, sol.objectives):
                return
            if (
                abs(existing.distance - sol.distance) < 1e-4
                and abs(existing.risk - sol.risk) < 1e-4
                and existing.recharges == sol.recharges
            ):
                return
        archive = [ex for ex in archive if not dominates(sol.objectives, ex.objectives)]
        archive.append(sol)

    # Inicializar archivo con una ruta voraz rápida para tener cotas de poda desde el inicio
    greedy_perm: List[int] = []
    unvisited_init = set(all_nodes)
    curr = 0
    while unvisited_init:
        nxt = min(unvisited_init, key=lambda v: sp[(curr, v)][1] if (curr, v) in sp else float("inf"))
        greedy_perm.append(nxt)
        unvisited_init.remove(nxt)
        curr = nxt
    init_eval = evaluate_permutation(greedy_perm, instance)
    if init_eval is not None:
        d0, r0, c0, route0 = init_eval
        insert_archive(ParetoSolution(greedy_perm, d0, r0, c0, route0))

    nodes_explored = 0

    def dfs(curr_node: int, visited_mask: int, perm: List[int], acc_d: float, acc_r: float) -> None:
        nonlocal timed_out, nodes_explored
        nodes_explored += 1
        if nodes_explored % 256 == 0:
            if time.process_time() - start_time > timeout_sec:
                timed_out = True
                return

        if len(perm) == n_dest:
            ev = evaluate_permutation(perm, instance)
            if ev is not None:
                d_tot, r_tot, c_tot, full_route = ev
                insert_archive(ParetoSolution(list(perm), d_tot, r_tot, c_tot, full_route))
            return

        # Cota inferior admisible de distancia y riesgo restantes (incluyendo retorno al hub)
        rem_d = min_out_dist[curr_node]
        rem_r = min_out_risk[curr_node]
        for nxt in all_nodes:
            if not (visited_mask & (1 << nxt)):
                rem_d += min_out_dist[nxt]
                rem_r += min_out_risk[nxt]

        lb_obj = (acc_d + rem_d, acc_r + rem_r, 0)

        # Poda si la cota inferior ya está dominada por alguna solución completa del archivo
        if any(dominates(sol.objectives, lb_obj) for sol in archive):
            return

        for nxt in neighbors_ordered[curr_node]:
            if timed_out:
                return
            if not (visited_mask & (1 << nxt)):
                _, d_step, r_step, _ = sp[(curr_node, nxt)]
                perm.append(nxt)
                dfs(nxt, visited_mask | (1 << nxt), perm, acc_d + d_step, acc_r + r_step)
                perm.pop()

    dfs(0, 1, [], 0.0, 0.0)
    return filter_pareto_front(archive), not timed_out
