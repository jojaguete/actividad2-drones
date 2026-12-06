"""
Punto de entrada único del proyecto (Actividad 2: Planificación multiobjetivo de rutas de drones).
Ejecuta secuencialmente:
  1. Batería de pruebas unitarias (tests/test_drones.py).
  2. Generación de instancias JSON urbanas para N in {10, 15, 20, 25} con >= 3 polígonos no-fly.
  3. Ejecución experimental con 5 réplicas por algoritmo (exact_bb, geo_heuristic, metaheuristic),
     midiendo tiempo medio de CPU, pico máximo de memoria, hipervolumen y diversidad.
  4. Exportación de métricas a CSV y generación de gráficas vectoriales SVG en results/.

Autor: Jose Javier Guerrero
"""

import argparse
import csv
import math
import os
import statistics
import sys
import time
import tracemalloc
import unittest
from typing import Dict, List, Tuple

from common.model import DroneInstance, generate_urban_instance, load_instance
from common.pareto import ParetoSolution, compute_diversity, compute_hypervolume_2d
from exact_bb.solver import solve_branch_and_bound
from geo_heuristic.solver import solve_geometric_visibility
from metaheuristic.solver import solve_multiobjective_sa


def run_unit_tests() -> bool:
    """Ejecuta las pruebas unitarias y devuelve True si todas pasan."""
    print("=========================================================================")
    print("FASE 1: Ejecutando pruebas unitarias (geometría, Pareto y factibilidad)...")
    print("=========================================================================")
    loader = unittest.TestLoader()
    suite = loader.discover("tests")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return result.wasSuccessful()


def ensure_instances(instances_dir: str = "instances") -> List[str]:
    """Genera las 4 instancias JSON requeridas (N = 10, 15, 20, 25) si no existen."""
    os.makedirs(instances_dir, exist_ok=True)
    sizes = [10, 15, 20, 25]
    paths = []
    for n in sizes:
        fp = os.path.join(instances_dir, f"instance_N{n}.json")
        if not os.path.exists(fp):
            generate_urban_instance(num_destinations=n, seed=100 + n, filepath=fp)
        paths.append(fp)
    return paths


def measure_run(fn, *args, **kwargs) -> Tuple[List[ParetoSolution], float, float]:
    """Mide tiempo efectivo de CPU (s) y pico máximo de memoria RAM (KB) de una ejecución."""
    tracemalloc.start()
    t0 = time.process_time()
    res = fn(*args, **kwargs)
    cpu_s = time.process_time() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    front = res[0] if isinstance(res, tuple) else res
    return front, max(cpu_s, 1e-5), peak_bytes / 1024.0


def save_svg_line_chart(
    x_labels: List[str],
    series: Dict[str, List[float]],
    filename: str,
    title: str,
    y_label: str,
    log_y: bool = False,
) -> None:
    """Genera gráficas lineales vectoriales en formato SVG sin librerías externas."""
    width, height = 740, 420
    pad_l, pad_r, pad_t, pad_b = 85, 190, 50, 55
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    colors = {
        "exact_bb": "#d9534f",
        "geo_heuristic": "#0275d8",
        "metaheuristic": "#5cb85c",
    }
    labels = {
        "exact_bb": "Branch &amp; Bound (Exacto)",
        "geo_heuristic": "Heurística Geométrica",
        "metaheuristic": "Metaheurística (MOSA)",
    }

    def transform_y(v: float) -> float:
        if log_y:
            return math.log10(max(v, 1e-5))
        return v

    all_t = [transform_y(v) for vals in series.values() for v in vals if v is not None]
    min_y = min(all_t) if log_y else 0.0
    max_y = max(all_t) if all_t else 1.0
    if abs(max_y - min_y) < 1e-9:
        max_y = min_y + 1.0
    if log_y:
        min_y = math.floor(min_y)
        max_y = math.ceil(max_y)

    x_pos = [pad_l + i * plot_w / max(1, len(x_labels) - 1) for i in range(len(x_labels))]

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'style="font-family: Arial, sans-serif; background: #ffffff;">',
        f'<text x="{width / 2}" y="28" text-anchor="middle" font-size="15" font-weight="bold">{title}</text>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#333" stroke-width="1.5"/>',
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" stroke="#333" stroke-width="1.5"/>',
        f'<text x="20" y="{pad_t + plot_h / 2}" text-anchor="middle" font-size="12" '
        f'transform="rotate(-90, 20, {pad_t + plot_h / 2})">{y_label}</text>',
        f'<text x="{pad_l + plot_w / 2}" y="{height - 12}" text-anchor="middle" font-size="12">'
        f'Número de destinos (N)</text>',
    ]

    steps = 5
    for s in range(steps + 1):
        ty = min_y + s * (max_y - min_y) / steps
        y = pad_t + plot_h - s * plot_h / steps
        lines.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + plot_w}" y2="{y:.1f}" '
            f'stroke="#e0e0e0" stroke-dasharray="4"/>'
        )
        disp = f"10^{ty:.1f}" if log_y else f"{ty:.1f}"
        lines.append(
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="10">{disp}</text>'
        )

    for idx, lbl in enumerate(x_labels):
        lines.append(
            f'<text x="{x_pos[idx]:.1f}" y="{pad_t + plot_h + 18}" text-anchor="middle" font-size="11">{lbl}</text>'
        )

    for s_idx, (key, vals) in enumerate(series.items()):
        pts = []
        for idx, v in enumerate(vals):
            if v is None:
                continue
            ty = transform_y(v)
            y = pad_t + plot_h - ((ty - min_y) / (max_y - min_y)) * plot_h
            pts.append((x_pos[idx], y))
        if pts:
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            lines.append(
                f'<polyline fill="none" stroke="{colors[key]}" stroke-width="2.5" points="{poly}"/>'
            )
            for x, y in pts:
                lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{colors[key]}"/>')

        lx = pad_l + plot_w + 15
        ly = pad_t + 20 + s_idx * 26
        lines.append(f'<rect x="{lx}" y="{ly - 10}" width="14" height="14" fill="{colors[key]}"/>')
        lines.append(f'<text x="{lx + 20}" y="{ly + 1}" font-size="11">{labels[key]}</text>')

    lines.append("</svg>")
    with open(filename, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def save_pareto_scatter_svg(
    fronts: Dict[str, List[ParetoSolution]],
    filename: str,
    title: str,
) -> None:
    """Genera gráfica 2D (Distancia vs. Riesgo) de las fronteras de Pareto aproximadas."""
    width, height = 740, 420
    pad_l, pad_r, pad_t, pad_b = 85, 190, 50, 55
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    colors = {
        "exact_bb": "#d9534f",
        "geo_heuristic": "#0275d8",
        "metaheuristic": "#5cb85c",
    }
    labels = {
        "exact_bb": "Branch &amp; Bound",
        "geo_heuristic": "Heurística Geométrica",
        "metaheuristic": "Metaheurística (MOSA)",
    }

    all_d = [s.distance for fr in fronts.values() for s in fr]
    all_r = [s.risk for fr in fronts.values() for s in fr]
    min_d, max_d = min(all_d) * 0.95, max(all_d) * 1.05
    min_r, max_r = min(all_r) * 0.95, max(all_r) * 1.05
    if abs(max_d - min_d) < 1e-6:
        max_d = min_d + 1.0
    if abs(max_r - min_r) < 1e-6:
        max_r = min_r + 1.0

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'style="font-family: Arial, sans-serif; background: #ffffff;">',
        f'<text x="{width / 2}" y="28" text-anchor="middle" font-size="15" font-weight="bold">{title}</text>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#333" stroke-width="1.5"/>',
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" stroke="#333" stroke-width="1.5"/>',
        f'<text x="20" y="{pad_t + plot_h / 2}" text-anchor="middle" font-size="12" '
        f'transform="rotate(-90, 20, {pad_t + plot_h / 2})">Riesgo acumulado</text>',
        f'<text x="{pad_l + plot_w / 2}" y="{height - 12}" text-anchor="middle" font-size="12">'
        f'Distancia total recorrida</text>',
    ]

    for s in range(6):
        y = pad_t + plot_h - s * plot_h / 5
        val_r = min_r + s * (max_r - min_r) / 5
        lines.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + plot_w}" y2="{y:.1f}" stroke="#e0e0e0" stroke-dasharray="4"/>'
        )
        lines.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="10">{val_r:.1f}</text>')

        x = pad_l + s * plot_w / 5
        val_d = min_d + s * (max_d - min_d) / 5
        lines.append(f'<text x="{x:.1f}" y="{pad_t + plot_h + 18}" text-anchor="middle" font-size="10">{val_d:.1f}</text>')

    for idx, (key, fr) in enumerate(fronts.items()):
        ordered = sorted(fr, key=lambda s: s.distance)
        pts = []
        for sol in ordered:
            px = pad_l + ((sol.distance - min_d) / (max_d - min_d)) * plot_w
            py = pad_t + plot_h - ((sol.risk - min_r) / (max_r - min_r)) * plot_h
            pts.append((px, py, sol.recharges))
        if len(pts) >= 2:
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
            lines.append(
                f'<polyline fill="none" stroke="{colors[key]}" stroke-width="1.8" stroke-dasharray="3" points="{poly}"/>'
            )
        for x, y, rec in pts:
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{colors[key]}"/>')
            lines.append(f'<text x="{x + 6:.1f}" y="{y - 4:.1f}" font-size="9" fill="#333">r={rec}</text>')

        lx = pad_l + plot_w + 15
        ly = pad_t + 20 + idx * 26
        lines.append(f'<rect x="{lx}" y="{ly - 10}" width="14" height="14" fill="{colors[key]}"/>')
        lines.append(f'<text x="{lx + 20}" y="{ly + 1}" font-size="11">{labels[key]}</text>')

    lines.append("</svg>")
    with open(filename, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def run_experiments(instance_paths: List[str], replicas: int = 5) -> None:
    """Ejecuta el banco experimental con 5 réplicas por instancia y algoritmo."""
    os.makedirs("results", exist_ok=True)
    print("\n=========================================================================")
    print(f"FASE 2: Ejecutando experimentos ({replicas} réplicas por instancia y técnica)...")
    print("=========================================================================")

    header = (
        f"{'N':>4} | {'Algoritmo':<14} | {'CPU medio (s)':>13} | {'Mem pico (KB)':>13} | "
        f"{'|Pareto|':>8} | {'Hipervol.':>10} | {'Diversidad':>10}"
    )
    print("-" * len(header))
    print(header)
    print("-" * len(header))

    csv_rows = []
    n_labels = []
    time_series = {"exact_bb": [], "geo_heuristic": [], "metaheuristic": []}
    hv_series = {"exact_bb": [], "geo_heuristic": [], "metaheuristic": []}
    div_series = {"exact_bb": [], "geo_heuristic": [], "metaheuristic": []}

    for fp in instance_paths:
        inst = load_instance(fp)
        n = len(inst.destinations)
        n_labels.append(str(n))

        # Ejecutamos las 5 réplicas para cada enfoque
        algos = [
            ("exact_bb", lambda r: solve_branch_and_bound(inst, timeout_sec=1.2)),
            ("geo_heuristic", lambda r: solve_geometric_visibility(inst)),
            ("metaheuristic", lambda r: solve_multiobjective_sa(inst, seed=42 + r * 17, iterations=400)),
        ]

        fronts_by_algo: Dict[str, List[ParetoSolution]] = {}
        metrics_by_algo = {}

        for algo_name, runner_fn in algos:
            times = []
            mems = []
            last_front: List[ParetoSolution] = []
            for rep in range(replicas):
                front, cpu_s, mem_kb = measure_run(runner_fn, rep)
                times.append(cpu_s)
                mems.append(mem_kb)
                if len(front) >= len(last_front):
                    last_front = front

            fronts_by_algo[algo_name] = last_front
            metrics_by_algo[algo_name] = {
                "mean_cpu": round(statistics.mean(times), 5),
                "max_mem": round(max(mems), 2),
                "front": last_front,
            }

        # Punto de referencia nadir común para comparar hipervolumen en igualdad de condiciones
        all_sols = [s for m in metrics_by_algo.values() for s in m["front"]]
        ref_dist = max(s.distance for s in all_sols) * 1.15
        ref_risk = max(s.risk for s in all_sols) * 1.15
        ref_point = (ref_dist, ref_risk)

        for algo_name in ["exact_bb", "geo_heuristic", "metaheuristic"]:
            m = metrics_by_algo[algo_name]
            fr = m["front"]
            hv = compute_hypervolume_2d(fr, ref_point)
            div = compute_diversity(fr)

            time_series[algo_name].append(m["mean_cpu"])
            hv_series[algo_name].append(hv)
            div_series[algo_name].append(div)

            print(
                f"{n:>4} | {algo_name:<14} | {m['mean_cpu']:>13.5f} | {m['max_mem']:>13.2f} | "
                f"{len(fr):>8} | {hv:>10.2f} | {div:>10.4f}"
            )
            csv_rows.append(
                {
                    "N": n,
                    "algoritmo": algo_name,
                    "cpu_medio_s": m["mean_cpu"],
                    "memoria_pico_kb": m["max_mem"],
                    "tamano_pareto": len(fr),
                    "hipervolumen": hv,
                    "diversidad": div,
                }
            )

        if n == 20:
            save_pareto_scatter_svg(
                fronts_by_algo,
                os.path.join("results", "frontera_pareto_N20.svg"),
                "Frontera de Pareto Aproximada (N = 20 destinos)",
            )

    csv_path = os.path.join("results", "resumen_metricas.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    save_svg_line_chart(
        n_labels,
        time_series,
        os.path.join("results", "tiempo_vs_n_log.svg"),
        "Tiempo Medio de CPU vs. N (Escala Logarítmica)",
        "log10(Tiempo CPU [s])",
        log_y=True,
    )
    save_svg_line_chart(
        n_labels,
        hv_series,
        os.path.join("results", "hipervolumen.svg"),
        "Hipervolumen Dominado de Pareto vs. N",
        "Hipervolumen (Distancia × Riesgo)",
        log_y=False,
    )
    save_svg_line_chart(
        n_labels,
        div_series,
        os.path.join("results", "diversidad.svg"),
        "Diversidad de la Frontera de Pareto vs. N",
        "Distancia media normalizada",
        log_y=False,
    )

    print("-" * len(header))
    print("Resultados exportados en 'results/resumen_metricas.csv' y gráficas SVG en 'results/'.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Planificación multiobjetivo de rutas de drones en entornos urbanos."
    )
    parser.add_argument(
        "--instance",
        type=str,
        default=None,
        help="Ruta a un archivo .json de instancia específica para resolver de forma individual.",
    )
    args = parser.parse_args()

    if not run_unit_tests():
        print("Error: Fallaron las pruebas unitarias.")
        sys.exit(1)

    if args.instance:
        inst = load_instance(args.instance)
        print(f"\nResolviendo instancia individual: {inst.name} (N={len(inst.destinations)})")
        bb_front, _ = solve_branch_and_bound(inst, timeout_sec=1.5)
        geo_front = solve_geometric_visibility(inst)
        sa_front = solve_multiobjective_sa(inst, seed=42, iterations=400)
        for name, fr in [("exact_bb", bb_front), ("geo_heuristic", geo_front), ("metaheuristic", sa_front)]:
            print(f"  - {name}: {len(fr)} soluciones en frontera de Pareto")
            for sol in fr[:3]:
                print(f"      Dist={sol.distance:.2f}, Riesgo={sol.risk:.2f}, Recargas={sol.recharges}")
    else:
        paths = ensure_instances("instances")
        run_experiments(paths, replicas=5)


if __name__ == "__main__":
    main()
