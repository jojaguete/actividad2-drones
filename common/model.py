"""
Modelado formal del problema de planificación multiobjetivo de rutas de drones.
Gestiona la carga/generación de instancias JSON, la construcción del grafo de visibilidad
con pesos vectoriales w = <distancia, riesgo, consumo_bateria> y la simulación de ruta
con gestión automática de estaciones de recarga.

Autor: Jose Javier Guerrero
"""

import json
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from common.geometry import Point, Polygon, euclidean_distance, point_in_polygon, segment_is_valid


@dataclass
class DroneInstance:
    """Representa una instancia urbana completa cargada desde JSON."""
    name: str
    hub: Point
    destinations: List[Point]          # Índices 1..N en el grafo completo
    chargers: List[Point]              # Índices N+1..N+M en el grafo completo
    no_fly_zones: List[Polygon]
    battery_capacity: float
    consumption_per_unit: float
    risk_zones: List[Dict]             # Zonas de densidad poblacional / riesgo
    nodes: List[Point]                 # [hub] + destinations + chargers
    adj: Dict[int, Dict[int, Tuple[float, float, float]]]  # u -> v: (dist, risk, batt)
    shortest_paths: Dict[Tuple[int, int], Tuple[List[int], float, float, float]]


def _segment_risk_factor(p1: Point, p2: Point, risk_zones: List[Dict]) -> float:
    """
    Calcula el factor de riesgo por unidad de distancia del segmento p1-p2
    muestreando puntos a lo largo del tramo respecto a zonas sensibles urbanas.
    """
    base_risk = 0.25
    samples = 5
    acc_factor = 0.0
    for s in range(samples + 1):
        t = s / samples
        x = p1[0] + t * (p2[0] - p1[0])
        y = p1[1] + t * (p2[1] - p1[1])
        local = base_risk
        for rz in risk_zones:
            cx, cy = rz["center"]
            rad = rz["radius"]
            weight = rz["weight"]
            dist_sq = (x - cx) ** 2 + (y - cy) ** 2
            if dist_sq <= rad * rad:
                # Mayor riesgo cuanto más cerca del centro de la zona sensible
                proximity = 1.0 - (math.sqrt(dist_sq) / rad)
                local += weight * (0.4 + 0.6 * proximity)
        acc_factor += local
    return acc_factor / (samples + 1)


def build_visibility_graph(
    nodes: List[Point],
    no_fly_zones: List[Polygon],
    risk_zones: List[Dict],
    consumption_per_unit: float,
) -> Dict[int, Dict[int, Tuple[float, float, float]]]:
    """
    Construye el grafo de visibilidad dirigido ponderado G = (V, E).
    Solo añade aristas (u, v) si el segmento recto no interseca ninguna zona no-fly.
    Cada arista almacena w(u, v) = <distancia, riesgo, consumo_bateria>.
    """
    num_nodes = len(nodes)
    adj: Dict[int, Dict[int, Tuple[float, float, float]]] = {i: {} for i in range(num_nodes)}

    for u in range(num_nodes):
        for v in range(u + 1, num_nodes):
            if segment_is_valid(nodes[u], nodes[v], no_fly_zones):
                dist = euclidean_distance(nodes[u], nodes[v])
                r_factor = _segment_risk_factor(nodes[u], nodes[v], risk_zones)
                risk = dist * r_factor
                batt = dist * consumption_per_unit
                adj[u][v] = (dist, risk, batt)
                adj[v][u] = (dist, risk, batt)

    return adj


def _dijkstra_shortest(
    adj: Dict[int, Dict[int, Tuple[float, float, float]]],
    num_nodes: int,
    start: int,
    goal: int,
    alpha_risk: float = 0.0,
) -> Optional[Tuple[List[int], float, float, float]]:
    """
    Calcula el camino mínimo en el grafo de visibilidad entre start y goal
    minimizando (1 - alpha_risk) * dist + alpha_risk * risk.
    """
    dist_cost = [float("inf")] * num_nodes
    parent = [-1] * num_nodes
    visited = [False] * num_nodes
    dist_cost[start] = 0.0

    for _ in range(num_nodes):
        u = -1
        best = float("inf")
        for i in range(num_nodes):
            if not visited[i] and dist_cost[i] < best:
                best = dist_cost[i]
                u = i
        if u == -1 or u == goal:
            break
        visited[u] = True

        for v, (d, r, _) in adj[u].items():
            if not visited[v]:
                w = (1.0 - alpha_risk) * d + alpha_risk * r
                if dist_cost[u] + w < dist_cost[v]:
                    dist_cost[v] = dist_cost[u] + w
                    parent[v] = u

    if dist_cost[goal] == float("inf"):
        return None

    path = []
    curr = goal
    while curr != -1:
        path.append(curr)
        curr = parent[curr]
    path.reverse()

    tot_d = 0.0
    tot_r = 0.0
    tot_b = 0.0
    for idx in range(len(path) - 1):
        d, r, b = adj[path[idx]][path[idx + 1]]
        tot_d += d
        tot_r += r
        tot_b += b

    return path, tot_d, tot_r, tot_b


def precompute_shortest_paths(
    adj: Dict[int, Dict[int, Tuple[float, float, float]]],
    num_nodes: int,
    alpha_risk: float = 0.0,
) -> Dict[Tuple[int, int], Tuple[List[int], float, float, float]]:
    """Precalcula los caminos mínimos libres de colisión entre todo par de vértices."""
    sp: Dict[Tuple[int, int], Tuple[List[int], float, float, float]] = {}
    for u in range(num_nodes):
        for v in range(num_nodes):
            if u == v:
                sp[(u, v)] = ([u], 0.0, 0.0, 0.0)
            else:
                res = _dijkstra_shortest(adj, num_nodes, u, v, alpha_risk=alpha_risk)
                if res is not None:
                    sp[(u, v)] = res
    return sp


def load_instance(filepath: str) -> DroneInstance:
    """Carga una instancia urbana desde un archivo .json y construye su grafo de visibilidad."""
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    hub: Point = tuple(data["hub"])
    destinations: List[Point] = [tuple(p) for p in data["destinations"]]
    chargers: List[Point] = [tuple(p) for p in data["chargers"]]
    no_fly_zones: List[Polygon] = [[tuple(pt) for pt in poly] for poly in data["no_fly_zones"]]
    battery_capacity = float(data["battery_capacity"])
    consumption_per_unit = float(data["consumption_per_unit"])
    risk_zones = data.get("risk_zones", [])

    # Añadimos vértices de las zonas no-fly como nodos de paso (waypoints) para rodear obstáculos
    waypoints: List[Point] = []
    for poly in no_fly_zones:
        # Calculamos el centroide del polígono para expandir ligeramente cada vértice hacia fuera
        cx = sum(p[0] for p in poly) / len(poly)
        cy = sum(p[1] for p in poly) / len(poly)
        for vx, vy in poly:
            dx, dy = vx - cx, vy - cy
            norm = math.hypot(dx, dy) or 1.0
            wx = vx + (dx / norm) * 1.5
            wy = vy + (dy / norm) * 1.5
            cand = (round(wx, 3), round(wy, 3))
            if not any(point_in_polygon(cand, p) for p in no_fly_zones):
                waypoints.append(cand)

    nodes = [hub] + destinations + chargers + waypoints
    adj = build_visibility_graph(nodes, no_fly_zones, risk_zones, consumption_per_unit)
    sp = precompute_shortest_paths(adj, len(nodes), alpha_risk=0.0)

    return DroneInstance(
        name=data.get("name", filepath),
        hub=hub,
        destinations=destinations,
        chargers=chargers,
        no_fly_zones=no_fly_zones,
        battery_capacity=battery_capacity,
        consumption_per_unit=consumption_per_unit,
        risk_zones=risk_zones,
        nodes=nodes,
        adj=adj,
        shortest_paths=sp,
    )


def evaluate_permutation(
    perm: List[int],
    instance: DroneInstance,
    sp_table: Optional[Dict[Tuple[int, int], Tuple[List[int], float, float, float]]] = None,
) -> Optional[Tuple[float, float, int, List[int]]]:
    """
    Evalúa una permutación de destinos (índices 1..N) partiendo y regresando al hub (0).
    Simula el consumo de batería e inserta automáticamente paradas en la estación de recarga
    más cercana (o en el hub) cuando la autonomía no alcanza para el siguiente tramo + margen.
    Devuelve (distancia_total, riesgo_total, num_recargas, ruta_expandida) o None si es infactible.
    """
    if sp_table is None:
        sp_table = instance.shortest_paths

    n_dest = len(instance.destinations)
    n_chargers = len(instance.chargers)
    charger_indices = [0] + list(range(n_dest + 1, n_dest + 1 + n_chargers))

    sequence = [0] + list(perm) + [0]
    curr_node = 0
    battery = instance.battery_capacity
    total_dist = 0.0
    total_risk = 0.0
    recharges = 0
    full_route = [0]

    for next_target in sequence[1:]:
        if (curr_node, next_target) not in sp_table:
            return None

        path_to_target, d_leg, r_leg, b_leg = sp_table[(curr_node, next_target)]

        # Margen mínimo necesario tras llegar a next_target para poder alcanzar alguna estación
        min_reserve = float("inf")
        for ch in charger_indices:
            if (next_target, ch) in sp_table:
                _, _, _, b_ch = sp_table[(next_target, ch)]
                if b_ch < min_reserve:
                    min_reserve = b_ch

        if battery < b_leg + min_reserve:
            # Buscar la estación de recarga alcanzable que minimice el desvío
            best_ch = None
            best_detour = float("inf")
            for ch in charger_indices:
                if ch == curr_node:
                    continue
                if (curr_node, ch) in sp_table and (ch, next_target) in sp_table:
                    _, d1, _, b1 = sp_table[(curr_node, ch)]
                    _, d2, _, b2 = sp_table[(ch, next_target)]
                    if b1 <= battery and b2 + min_reserve <= instance.battery_capacity:
                        if d1 + d2 < best_detour:
                            best_detour = d1 + d2
                            best_ch = ch

            if best_ch is None:
                return None

            # Desviar a estación de recarga
            p_ch, d_ch, r_ch, _ = sp_table[(curr_node, best_ch)]
            total_dist += d_ch
            total_risk += r_ch
            full_route.extend(p_ch[1:])
            curr_node = best_ch
            battery = instance.battery_capacity
            recharges += 1

            # Recalcular tramo desde la estación hasta next_target
            path_to_target, d_leg, r_leg, b_leg = sp_table[(curr_node, next_target)]
            if battery < b_leg:
                return None

        total_dist += d_leg
        total_risk += r_leg
        battery -= b_leg
        full_route.extend(path_to_target[1:])
        curr_node = next_target

    return round(total_dist, 4), round(total_risk, 4), recharges, full_route


def generate_urban_instance(num_destinations: int, seed: int, filepath: str) -> None:
    """
    Genera una instancia urbana reproducible en formato JSON con:
      - Hub central en (50, 50)
      - >= 3 polígonos no-fly distribuidos en el mapa [0, 100] x [0, 100]
      - N puntos de entrega fuera de zonas prohibidas
      - Estaciones de recarga estratégicas
      - Zonas sensibles de riesgo poblacional
    """
    rng = random.Random(seed)
    hub = [50.0, 50.0]

    # 4 polígonos no-fly (supera el requisito de >= 3 polígonos)
    no_fly_zones = [
        [[22.0, 22.0], [36.0, 22.0], [36.0, 35.0], [22.0, 35.0]],
        [[64.0, 20.0], [80.0, 20.0], [76.0, 36.0], [64.0, 32.0]],
        [[20.0, 65.0], [35.0, 62.0], [38.0, 78.0], [22.0, 78.0]],
        [[63.0, 64.0], [79.0, 64.0], [79.0, 80.0], [63.0, 80.0]],
    ]
    polys_tuple = [[tuple(p) for p in poly] for poly in no_fly_zones]

    chargers = [
        [25.0, 50.0],
        [75.0, 50.0],
        [50.0, 25.0],
        [50.0, 75.0],
    ]

    risk_zones = [
        {"center": [42.0, 62.0], "radius": 18.0, "weight": 1.6},
        {"center": [60.0, 42.0], "radius": 16.0, "weight": 1.4},
        {"center": [35.0, 40.0], "radius": 14.0, "weight": 1.2},
    ]

    destinations = []
    while len(destinations) < num_destinations:
        x = round(rng.uniform(5.0, 95.0), 2)
        y = round(rng.uniform(5.0, 95.0), 2)
        pt = (x, y)
        if euclidean_distance(pt, tuple(hub)) < 6.0:
            continue
        if any(point_in_polygon(pt, poly) for poly in polys_tuple):
            continue
        if any(euclidean_distance(pt, tuple(d)) < 4.5 for d in destinations):
            continue
        destinations.append([x, y])

    data = {
        "name": f"Mapa_Urbano_N{num_destinations}",
        "hub": hub,
        "battery_capacity": 165.0,
        "consumption_per_unit": 1.0,
        "no_fly_zones": no_fly_zones,
        "chargers": chargers,
        "risk_zones": risk_zones,
        "destinations": destinations,
    }

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
