# Actividad 2: Planificación multiobjetivo de rutas de drones en entornos urbanos

**Autor:** Jose Javier Guerrero

Este repositorio implementa y compara tres paradigmas algorítmicos para planificar rutas óptimas de drones en entornos urbanos con zonas de exclusión aérea (*no-fly zones*), gestión de autonomía de batería y múltiples objetivos en conflicto (minimizar distancia total, minimizar riesgo acumulado sobre zonas sensibles y minimizar paradas de recarga):

* **`exact_bb/` (Branch-and-Bound Multiobjetivo):** Búsqueda exacta con ramificación y poda guiada por cotas inferiores admisibles y dominancia parcial de Pareto.
* **`geo_heuristic/` (Algoritmo Geométrico de Visibilidad):** Construcción del grafo de visibilidad mediante orientación e intersección exacta de segmentos 2D, caminos mínimos multi-criterio y refinamiento local *2-opt*.
* **`metaheuristic/` (Recocido Simulado Multiobjetivo - MOSA):** Optimización estocástica con archivo externo de Pareto y operadores de vecindario (*swap*, *2-opt* e inserción).

## Estructura del proyecto

El proyecto está desarrollado en Python 3 utilizando únicamente su biblioteca estándar (`json`, `math`, `random`, `time`, `tracemalloc`, `unittest`, `csv`), sin dependencias externas:

* `common/`: Contiene el motor geométrico (`geometry.py`), el modelado del grafo ponderado y simulación de batería (`model.py`), y el cálculo de dominancia, hipervolumen y diversidad (`pareto.py`).
* `exact_bb/`, `geo_heuristic/`, `metaheuristic/`: Implementaciones independientes de cada estrategia de resolución.
* `instances/`: Archivos de instancia urbanos en formato `.json` para $N \in \{10, 15, 20, 25\}$ destinos y 4 polígonos *no-fly*.
* `tests/`: Batería de pruebas unitarias (`test_drones.py`) que valida intersecciones geométricas, dominancia de Pareto y factibilidad de rutas.
* `main.py` y `Makefile`: Punto de entrada único para ejecutar pruebas, simulaciones (5 réplicas por instancia) y generación automática de métricas y gráficas.

## Instrucciones de ejecución

Para ejecutar las pruebas unitarias y el banco completo de experimentos con un único comando desde la raíz del proyecto:

* En Linux / macOS: `make run` (o `python3 main.py`)
* En Windows: `python main.py`

También es posible evaluar una instancia JSON individual ejecutando `python main.py --instance instances/instance_N15.json`.

## Resultados generados

Al finalizar la ejecución, el programa crea el directorio `results/` con el resumen estadístico en CSV (`resumen_metricas.csv`) y las gráficas vectoriales en SVG: tiempo medio de CPU en escala logarítmica (`tiempo_vs_n_log.svg`), hipervolumen dominado (`hipervolumen.svg`), diversidad de la frontera (`diversidad.svg`) y la frontera de Pareto aproximada para $N=20$ (`frontera_pareto_N20.svg`).
