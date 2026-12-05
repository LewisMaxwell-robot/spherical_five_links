#!/usr/bin/env python3
"""Brute-force grid search of link angles maximizing global dexterity G_ω.

Locked defaults (grill-me):
  - Design: α1..α4 ∈ [5°,175°], β ∈ [0°,175°], step 30° (endpoints included)
  - Task: α_task=35°, φ=0°, ψ=45°, Δγ=1°, Δλ=5°
  - assembly_mode = +1
  - β=0 → base_axis = u6(φ,ψ); β>0 → classic u1=+z
  - try_build fail → not ranked; G_ω = mean(μ) over full task grid
    (unreachable tips contribute μ=0)
  - CSV checkpoint/resume + top-10 export + multiprocessing
  - Optional --beta-fixed 0: search α only with β≡0; default out-dir
    outputs/dexterity_grid_beta0/; CSV/top show reach_pct
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Editable install or repo root
_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from spherical_five_bar import (  # noqa: E402
    global_dexterity_omega,
    params_from_degrees,
    spherical_to_tip,
    try_build,
)
from spherical_five_bar.workspace import task_cone_grid  # noqa: E402

CSV_FIELDS = [
    "alpha1_deg",
    "alpha2_deg",
    "alpha3_deg",
    "alpha4_deg",
    "beta_deg",
    "G_omega",
    "N",
    "n_reachable",
    "reach_pct",
    "n_zero_mu",
    "status",
]


@dataclass(frozen=True)
class TaskSpec:
    half_deg: float = 35.0
    phi_deg: float = 0.0
    psi_deg: float = 45.0
    d_gamma_deg: float = 1.0
    d_lambda_deg: float = 5.0
    assembly_mode: int = +1


def deg_grid(lo: float, hi: float, step: float) -> list[float]:
    xs = [float(x) for x in np.arange(lo, hi + 1e-9, step)]
    if not xs or abs(xs[-1] - hi) > 1e-9:
        xs.append(float(hi))
    # unique sorted
    out: list[float] = []
    for x in xs:
        if not out or abs(out[-1] - x) > 1e-9:
            out.append(x)
    return out


def _config_key(row: dict) -> tuple[float, float, float, float, float]:
    return (
        float(row["alpha1_deg"]),
        float(row["alpha2_deg"]),
        float(row["alpha3_deg"]),
        float(row["alpha4_deg"]),
        float(row["beta_deg"]),
    )


def load_done_keys(csv_path: Path) -> set[tuple[float, float, float, float, float]]:
    if not csv_path.is_file():
        return set()
    done: set[tuple[float, float, float, float, float]] = set()
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row or "alpha1_deg" not in row:
                continue
            done.add(_config_key(row))
    return done


def evaluate_one(
    angles: tuple[float, float, float, float, float],
    task: TaskSpec,
) -> dict:
    a1, a2, a3, a4, beta = angles
    u6 = spherical_to_tip(np.deg2rad(task.phi_deg), np.deg2rad(task.psi_deg))
    params = params_from_degrees(a1, a2, a3, a4, beta, clip=True)
    base_axis = u6 if abs(params.beta) < 1e-12 else None
    mech, err = try_build(params, base_axis=base_axis)
    if mech is None:
        return {
            "alpha1_deg": a1,
            "alpha2_deg": a2,
            "alpha3_deg": a3,
            "alpha4_deg": a4,
            "beta_deg": beta,
            "G_omega": "",
            "N": 0,
            "n_reachable": 0,
            "reach_pct": "",
            "n_zero_mu": 0,
            "status": f"build_fail:{err}",
        }
    tips = task_cone_grid(
        u6,
        np.deg2rad(task.half_deg),
        d_gamma_deg=task.d_gamma_deg,
        d_lambda_deg=task.d_lambda_deg,
    )
    report = global_dexterity_omega(
        mech, tips, assembly_mode=task.assembly_mode
    )
    n_tot = int(report.N)
    n_reach = int(report.n_reachable)
    reach_pct = 100.0 * n_reach / n_tot if n_tot > 0 else 0.0
    return {
        "alpha1_deg": a1,
        "alpha2_deg": a2,
        "alpha3_deg": a3,
        "alpha4_deg": a4,
        "beta_deg": beta,
        "G_omega": float(report.G),
        "N": n_tot,
        "n_reachable": n_reach,
        "reach_pct": float(reach_pct),
        "n_zero_mu": int(report.n_zero_mu),
        "status": "ok",
    }


def _worker(payload: tuple[tuple[float, float, float, float, float], TaskSpec]) -> dict:
    angles, task = payload
    return evaluate_one(angles, task)


def append_row(csv_path: Path, row: dict, write_header: bool) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})


def write_top10(results_csv: Path, top10_csv: Path, top_n: int = 10) -> list[dict]:
    rows: list[dict] = []
    if not results_csv.is_file():
        return rows
    with results_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            if row.get("status") != "ok":
                continue
            try:
                g = float(row["G_omega"])
            except (TypeError, ValueError):
                continue
            if not np.isfinite(g):
                continue
            rows.append(row)
    rows.sort(key=lambda r: float(r["G_omega"]), reverse=True)
    top = rows[:top_n]
    top10_csv.parent.mkdir(parents=True, exist_ok=True)
    with top10_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in top:
            writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})
    return top


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--step", type=float, default=30.0, help="Grid step in degrees")
    p.add_argument(
        "--beta-fixed",
        type=float,
        nargs="?",
        const=0.0,
        default=None,
        metavar="DEG",
        help="Fix β (currently only 0 supported). Use --beta-fixed or --beta-fixed 0",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 2) - 1),
        help="Process pool size",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory for results.csv / top10.csv "
        "(default: outputs/dexterity_grid or ..._beta0 with --beta-fixed 0)",
    )
    p.add_argument(
        "--max-configs",
        type=int,
        default=0,
        help="If >0, only evaluate the first N pending configs (smoke test)",
    )
    p.add_argument(
        "--top",
        type=int,
        default=10,
        help="How many top rows to export",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    task = TaskSpec()
    alphas = deg_grid(5.0, 175.0, args.step)
    if args.beta_fixed is not None:
        if abs(float(args.beta_fixed)) > 1e-9:
            raise SystemExit("--beta-fixed currently only supports 0")
        betas = [0.0]
        default_out = _ROOT / "outputs" / "dexterity_grid_beta0"
    else:
        betas = deg_grid(0.0, 175.0, args.step)
        default_out = _ROOT / "outputs" / "dexterity_grid"
    out_dir: Path = args.out_dir if args.out_dir is not None else default_out

    all_cfgs = [
        (a1, a2, a3, a4, b)
        for a1 in alphas
        for a2 in alphas
        for a3 in alphas
        for a4 in alphas
        for b in betas
    ]
    results_csv = out_dir / "results.csv"
    top10_csv = out_dir / "top10.csv"

    done = load_done_keys(results_csv)
    pending = [c for c in all_cfgs if c not in done]
    if args.max_configs > 0:
        pending = pending[: args.max_configs]

    beta_note = "β≡0" if args.beta_fixed is not None else f"|β|={len(betas)}"
    print(
        f"step={args.step}°  |α|={len(alphas)}  {beta_note}  "
        f"total={len(all_cfgs)}  done={len(done)}  pending={len(pending)}  "
        f"workers={args.workers}"
    )
    print(
        f"task: α={task.half_deg}° φ={task.phi_deg}° ψ={task.psi_deg}° "
        f"Δγ={task.d_gamma_deg}° Δλ={task.d_lambda_deg}° mode={task.assembly_mode:+d}"
    )
    print(f"results → {results_csv}")

    write_header = not results_csv.is_file() or results_csv.stat().st_size == 0
    t0 = time.perf_counter()
    n_ok = n_skip = 0

    if not pending:
        print("Nothing pending; refreshing top-10 from existing CSV.")
    elif args.workers <= 1:
        for i, cfg in enumerate(pending, 1):
            row = evaluate_one(cfg, task)
            append_row(results_csv, row, write_header=write_header)
            write_header = False
            if row["status"] == "ok":
                n_ok += 1
            else:
                n_skip += 1
            if i % 10 == 0 or i == len(pending):
                dt = time.perf_counter() - t0
                print(
                    f"[{i}/{len(pending)}] ok={n_ok} skip={n_skip} "
                    f"elapsed={dt:.1f}s last={row['status']}"
                )
    else:
        payloads = [(cfg, task) for cfg in pending]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_worker, p): p[0] for p in payloads}
            for i, fut in enumerate(as_completed(futures), 1):
                row = fut.result()
                append_row(results_csv, row, write_header=write_header)
                write_header = False
                if row["status"] == "ok":
                    n_ok += 1
                else:
                    n_skip += 1
                if i % 20 == 0 or i == len(pending):
                    dt = time.perf_counter() - t0
                    print(
                        f"[{i}/{len(pending)}] ok={n_ok} skip={n_skip} "
                        f"elapsed={dt:.1f}s last={row['status']}"
                    )

    top = write_top10(results_csv, top10_csv, top_n=args.top)
    print(f"\nTop {args.top} by G_ω → {top10_csv}")
    if not top:
        print("(no valid rows yet)")
    else:
        print(
            f"{'rank':>4}  {'α1':>5} {'α2':>5} {'α3':>5} {'α4':>5} {'β':>5}  "
            f"{'G_ω':>10}  {'N':>5}  {'可达':>5}  {'可达%':>7}"
        )
        for i, row in enumerate(top, 1):
            n_reach = row.get("n_reachable", "")
            try:
                n_reach_i = int(n_reach)
            except (TypeError, ValueError):
                n_reach_i = 0
            try:
                pct = float(row.get("reach_pct") or 0.0)
            except (TypeError, ValueError):
                n_tot = int(row.get("N") or 0)
                pct = 100.0 * n_reach_i / n_tot if n_tot else 0.0
            print(
                f"{i:4d}  {float(row['alpha1_deg']):5.0f} "
                f"{float(row['alpha2_deg']):5.0f} "
                f"{float(row['alpha3_deg']):5.0f} "
                f"{float(row['alpha4_deg']):5.0f} "
                f"{float(row['beta_deg']):5.0f}  "
                f"{float(row['G_omega']):10.6f}  "
                f"{int(row['N']):5d}  "
                f"{n_reach_i:5d}  "
                f"{pct:6.2f}%"
            )
    print(f"total wall time {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
