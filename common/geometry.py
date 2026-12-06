"""
Módulo de geometría computacional en 2D (Tema 7).
Implementa:
  - Orientación de tripletes de puntos mediante producto vectorial 2D.
  - Comprobación de punto colineal sobre un segmento.
  - Detección exacta de intersección entre dos segmentos cerrados.
  - Inclusión de un punto en un polígono (ray casting + frontera).
  - Validación de trayectorias rectilíneas frente a polígonos de exclusión (no-fly).

Autor: Jose Javier Guerrero
"""

from typing import List, Tuple

Point = Tuple[float, float]
Polygon = List[Point]

EPS = 1e-9


def cross_product(o: Point, a: Point, b: Point) -> float:
    """Calcula el producto vectorial 2D (OA x OB) respecto al origen O."""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def orientation(p: Point, q: Point, r: Point) -> int:
    """
    Determina la orientación del triplete ordenado (p, q, r):
      0 -> Colineales
      1 -> Giro horario (derecha)
      2 -> Giro antihorario (izquierda)
    """
    val = cross_product(p, q, r)
    if abs(val) <= EPS:
        return 0
    return 1 if val < 0 else 2


def on_segment(p: Point, q: Point, r: Point) -> bool:
    """Comprueba si el punto q cae dentro del rectángulo delimitador del segmento pr."""
    return (
        min(p[0], r[0]) - EPS <= q[0] <= max(p[0], r[0]) + EPS
        and min(p[1], r[1]) - EPS <= q[1] <= max(p[1], r[1]) + EPS
    )


def segments_intersect(p1: Point, q1: Point, p2: Point, q2: Point) -> bool:
    """
    Comprueba si el segmento cerrado p1q1 interseca con el segmento cerrado p2q2
    mediante análisis de orientaciones y casos especiales de colinealidad.
    """
    o1 = orientation(p1, q1, p2)
    o2 = orientation(p1, q1, q2)
    o3 = orientation(p2, q2, p1)
    o4 = orientation(p2, q2, q1)

    # Caso general: orientaciones opuestas en ambos pares
    if o1 != o2 and o3 != o4:
        return True

    # Casos especiales de colinealidad
    if o1 == 0 and on_segment(p1, p2, q1):
        return True
    if o2 == 0 and on_segment(p1, q2, q1):
        return True
    if o3 == 0 and on_segment(p2, p1, q2):
        return True
    if o4 == 0 and on_segment(p2, q1, q2):
        return True

    return False


def point_in_polygon(pt: Point, polygon: Polygon) -> bool:
    """
    Determina si un punto pt está dentro de un polígono simple o sobre su borde
    utilizando el algoritmo de lanzamiento de rayo horizontal hacia la derecha.
    """
    n = len(polygon)
    if n < 3:
        return False

    inside = False
    x, y = pt

    for i in range(n):
        a = polygon[i]
        b = polygon[(i + 1) % n]

        # Comprobar si el punto cae exactamente sobre el borde ab
        if orientation(a, pt, b) == 0 and on_segment(a, pt, b):
            return True

        # Cruce del rayo horizontal hacia +infinito
        if (a[1] > y) != (b[1] > y):
            x_intersect = a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if x < x_intersect:
                inside = not inside

    return inside


def segment_hits_polygon(p1: Point, p2: Point, polygon: Polygon) -> bool:
    """
    Verifica si el tramo rectilíneo entre p1 y p2 invade una zona restringida (no-fly):
      1. Alguno de sus extremos o su punto medio cae dentro del polígono.
      2. El segmento interseca con cualquiera de las aristas del polígono.
    """
    mid: Point = ((p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5)
    if point_in_polygon(p1, polygon) or point_in_polygon(p2, polygon) or point_in_polygon(mid, polygon):
        return True

    n = len(polygon)
    for i in range(n):
        a = polygon[i]
        b = polygon[(i + 1) % n]
        if segments_intersect(p1, p2, a, b):
            return True

    return False


def segment_is_valid(p1: Point, p2: Point, no_fly_zones: List[Polygon]) -> bool:
    """Devuelve True si el segmento p1-p2 no interseca con ninguna zona no-fly."""
    for poly in no_fly_zones:
        if segment_hits_polygon(p1, p2, poly):
            return False
    return True


def euclidean_distance(p1: Point, p2: Point) -> float:
    """Calcula la distancia euclídea 2D entre dos puntos."""
    dx = p1[0] - p2[0]
    dy = p1[1] - p2[1]
    return (dx * dx + dy * dy) ** 0.5
