"""
Enfoque 3: Metaheurística Aleatorizada - Recocido Simulado Multiobjetivo (Temas 5 y 8).
Implementa Simulated Annealing Multiobjetivo (MOSA) partiendo de soluciones geométricas
y aleatorias, explorando el vecindario mediante operadores swap, 2-opt e inserción,
aceptando movimientos según la regla probabilística de Metropolis e incrementando
un archivo externo no dominado de Pareto.

Autor: Jose Javier Guerrero
"""

import math
import random
from typing import List

from common.model import DroneInstance, evaluate_permutation
from common.pareto import ParetoSolution, dominates, filter_pareto_front
from geo_heuristic.solver import solve_geometric_visibility


def _neighbor_move(perm: List[int], rng: random.Random) -> List[int]:
    """Genera una solución vecina aplicando aleatoriamente swap, inversión 2-opt o inserción."""
    n = len(perm)
    cand = list(perm)
    if n < 2:
        return cand

    op = rng.random()
    i, j = sorted(rng.sample(range(n), 2))
    if op < 0.35:
        # Operador Swap
        cand[i], cand[j] = cand[j], cand[i]
    elif op < 0.70:
        # Operador 2-opt (inversión de subsegmento)
        cand[i : j + 1] = reversed(cand[i : j + 1])
    else:
        # Operador Inserción
        val = cand.pop(j)
        cand.insert(i, val)
    return cand


def solve_multiobjective_sa(
    instance: DroneInstance,
    seed: int = 42,
    iterations: int = 450,
    initial_temp: float = 25.0,
    cooling_rate: float = 0.992,
) -> List[ParetoSolution]:
    """
    Ejecuta Recocido Simulado Multiobjetivo (MOSA) con dirección de búsqueda adaptativa
    para aproximar y expandir la frontera de Pareto.
    """
    rng = random.Random(seed)
    n_dest = len(instance.destinations)
    all_nodes = list(range(1, n_dest + 1))

    # Inicializar el archivo de Pareto con soluciones de partida
    archive: List[ParetoSolution] = solve_geometric_visibility(instance)

    # Añadir también permutaciones aleatorias factibles para fomentar diversidad estocástica
    for _ in range(15):
        rand_perm = list(all_nodes)
        rng.shuffle(rand_perm)
        ev = evaluate_permutation(rand_perm, instance)
        if ev is not None:
            archive.append(ParetoSolution(rand_perm, ev[0], ev[1], ev[2], ev[3]))

    archive = filter_pareto_front(archive)

    if archive:
        curr_sol = rng.choice(archive)
    else:
        curr_perm = list(all_nodes)
        ev = evaluate_permutation(curr_perm, instance)
        curr_sol = ParetoSolution(curr_perm, ev[0], ev[1], ev[2], ev[3])
        archive.append(curr_sol)

    temp = initial_temp

    for step in range(iterations):
        # Peso dinámico en [0, 1] para barrer toda la frontera de Pareto (distancia <-> riesgo)
        w_risk = 0.5 * (1.0 + math.sin(2.0 * math.pi * step / max(1, iterations // 3)))
        w_dist = 1.0 - w_risk

        cand_perm = _neighbor_move(curr_sol.permutation, rng)
        ev_cand = evaluate_permutation(cand_perm, instance)
        if ev_cand is None:
            temp *= cooling_rate
            continue

        cand_sol = ParetoSolution(cand_perm, ev_cand[0], ev_cand[1], ev_cand[2], ev_cand[3])

        # Actualizar archivo externo de Pareto si no está dominada
        if not any(dominates(ex.objectives, cand_sol.objectives) for ex in archive):
            archive.append(cand_sol)
            if len(archive) > 40:
                archive = filter_pareto_front(archive)

        # Criterio de aceptación de Metropolis
        curr_energy = w_dist * curr_sol.distance + w_risk * curr_sol.risk + 20.0 * curr_sol.recharges
        cand_energy = w_dist * cand_sol.distance + w_risk * cand_sol.risk + 20.0 * cand_sol.recharges
        delta = cand_energy - curr_energy

        if delta <= 0 or rng.random() < math.exp(-delta / max(temp, 1e-6)):
            curr_sol = cand_sol
        elif step % 45 == 0 and archive:
            # Reinicio ocasional desde una solución aleatoria del archivo de Pareto
            curr_sol = rng.choice(archive)

        temp *= cooling_rate

    return filter_pareto_front(archive)
