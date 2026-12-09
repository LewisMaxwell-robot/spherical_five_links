#!/usr/bin/env python3
"""Brute-force grid search of link angles maximizing global dexterity G_ω.

Locked defaults (grill-me):
  - Design: α1..α4 ∈ [5°,175°], β ∈ [0°,175°], step 30° (endpoints included)
  - Task half-angle α_task=35°, Δγ=1°, Δλ=5°, assembly_mode=+1
  - For each design: sweep task axis (φ,ψ) ∈ [0°,180°]² (step --task-step,
    default 15°); score design by max G_ω over that sweep; store best (φ,ψ)
  - β=0 → base_axis = u6(φ,ψ) per task pose; β>0 → classic u1=+z once
  - try_build fail → not ranked; G_ω = mean(μ) over full tip grid
    (unreachable tips contribute μ=0)
  - mu_min = min(μ) over reachable tips only (excludes unreachable)
  - CSV: results.csv (best task WS per design) + task_results.csv (all poses)
  - Checkpoint/resume + top-10 export + multiprocessing
  - Optional --beta-fixed 0: search α only with β≡0; default out-dir
    outputs/dexterity_grid_tasksweep_beta0/
"""

from __future__ import annotations

import argparse
import csv
from functools import lru_cache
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
    params_from_degrees,
    spherical_to_tip,
    try_build,
)
from spherical_five_bar.cuda_env import cuda_is_usable  # noqa: E402
from spherical_five_bar.dexterity_fast import (  # noqa: E402
    global_dexterity_omega_fast,
)
from spherical_five_bar.workspace import task_cone_grid  # noqa: E402

CSV_FIELDS = [
    "alpha1_deg",
    "alpha2_deg",
    "alpha3_deg",
    "alpha4_deg",
    "beta_deg",
    "G_omega",
    "mu_min",
    "N",
    "n_reachable",
    "reach_pct",
    "n_zero_mu",
    "task_phi_deg",
    "task_psi_deg",
    "n_task_ok",
    "n_task_total",
    "status",
]

TASK_CSV_FIELDS = [
    "alpha1_deg",
    "alpha2_deg",
    "alpha3_deg",
    "alpha4_deg",
    "beta_deg",
    "task_phi_deg",
    "task_psi_deg",
    "G_omega",
    "mu_min",
    "N",
    "n_reachable",
    "reach_pct",
    "n_zero_mu",
    "status",
]


@dataclass(frozen=True)
class TaskSpec:
    half_deg: float = 35.0
    d_gamma_deg: float = 1.0
    d_lambda_deg: float = 5.0
    assembly_mode: int = +1
    axis_lo_deg: float = 0.0
    axis_hi_deg: float = 180.0
    axis_step_deg: float = 15.0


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


def _fail_config_row(
    angles: tuple[float, float, float, float, float],
    err: str,
    *,
    n_task_total: int = 0,
) -> dict:
    a1, a2, a3, a4, beta = angles
    return {
        "alpha1_deg": a1,
        "alpha2_deg": a2,
        "alpha3_deg": a3,
        "alpha4_deg": a4,
        "beta_deg": beta,
        "G_omega": "",
        "mu_min": "",
        "N": 0,
        "n_reachable": 0,
        "reach_pct": "",
        "n_zero_mu": 0,
        "task_phi_deg": "",
        "task_psi_deg": "",
        "n_task_ok": 0,
        "n_task_total": n_task_total,
        "status": f"build_fail:{err}",
    }


@lru_cache(maxsize=8)
def build_task_pose_cones(task: TaskSpec) -> tuple[np.ndarray, np.ndarray]:
    """Precompute (poses_deg [P,2], pose_tips [P,N_tips,3]) once per TaskSpec."""
    phis = deg_grid(task.axis_lo_deg, task.axis_hi_deg, task.axis_step_deg)
    psis = deg_grid(task.axis_lo_deg, task.axis_hi_deg, task.axis_step_deg)
    poses: list[tuple[float, float]] = []
    cones: list[np.ndarray] = []
    half_rad = np.deg2rad(task.half_deg)
    for phi in phis:
        for psi in psis:
            poses.append((float(phi), float(psi)))
            u6 = spherical_to_tip(np.deg2rad(phi), np.deg2rad(psi))
            tips = task_cone_grid(
                u6,
                half_rad,
                d_gamma_deg=task.d_gamma_deg,
                d_lambda_deg=task.d_lambda_deg,
            )
            cones.append(np.ascontiguousarray(tips, dtype=np.float64))
    poses_arr = np.asarray(poses, dtype=np.float64).reshape(-1, 2)
    if cones:
        cones_arr = np.ascontiguousarray(np.stack(cones, axis=0))
    else:
        cones_arr = np.zeros((0, 0, 3), dtype=np.float64)
    return poses_arr, cones_arr


def _eval_task_pose(
    mech,
    *,
    angles: tuple[float, float, float, float, float],
    phi_deg: float,
    psi_deg: float,
    task: TaskSpec,
    tips: np.ndarray | None = None,
) -> dict:
    a1, a2, a3, a4, beta = angles
    if tips is None:
        u6 = spherical_to_tip(np.deg2rad(phi_deg), np.deg2rad(psi_deg))
        tips = task_cone_grid(
            u6,
            np.deg2rad(task.half_deg),
            d_gamma_deg=task.d_gamma_deg,
            d_lambda_deg=task.d_lambda_deg,
        )
    report = global_dexterity_omega_fast(
        mech, tips, assembly_mode=task.assembly_mode
    )
    n_tot = int(report.N)
    n_reach = int(report.n_reachable)
    reach_pct = 100.0 * n_reach / n_tot if n_tot > 0 else 0.0
    mu_min = (
        float(report.mu_min) if np.isfinite(float(report.mu_min)) else ""
    )
    return {
        "alpha1_deg": a1,
        "alpha2_deg": a2,
        "alpha3_deg": a3,
        "alpha4_deg": a4,
        "beta_deg": beta,
        "task_phi_deg": float(phi_deg),
        "task_psi_deg": float(psi_deg),
        "G_omega": float(report.G),
        "mu_min": mu_min,
        "N": n_tot,
        "n_reachable": n_reach,
        "reach_pct": float(reach_pct),
        "n_zero_mu": int(report.n_zero_mu),
        "status": "ok",
    }


def _task_sort_key(row: dict) -> tuple:
    """Higher G first; then reach_pct, mu_min; then smaller φ,ψ."""
    try:
        g = float(row["G_omega"])
    except (TypeError, ValueError):
        g = float("-inf")
    try:
        reach = float(row.get("reach_pct") or 0.0)
    except (TypeError, ValueError):
        reach = float("-inf")
    try:
        mu = float(row.get("mu_min") or "")
        if not np.isfinite(mu):
            mu = float("-inf")
    except (TypeError, ValueError):
        mu = float("-inf")
    try:
        phi = float(row.get("task_phi_deg") or 0.0)
        psi = float(row.get("task_psi_deg") or 0.0)
    except (TypeError, ValueError):
        phi, psi = 0.0, 0.0
    return (g, reach, mu, -phi, -psi)


def _best_to_config_row(
    best: dict,
    *,
    n_task_ok: int,
    n_task_total: int,
) -> dict:
    return {
        "alpha1_deg": best["alpha1_deg"],
        "alpha2_deg": best["alpha2_deg"],
        "alpha3_deg": best["alpha3_deg"],
        "alpha4_deg": best["alpha4_deg"],
        "beta_deg": best["beta_deg"],
        "G_omega": best["G_omega"],
        "mu_min": best["mu_min"],
        "N": best["N"],
        "n_reachable": best["n_reachable"],
        "reach_pct": best["reach_pct"],
        "n_zero_mu": best["n_zero_mu"],
        "task_phi_deg": best["task_phi_deg"],
        "task_psi_deg": best["task_psi_deg"],
        "n_task_ok": n_task_ok,
        "n_task_total": n_task_total,
        "status": "ok",
    }


def evaluate_one(
    angles: tuple[float, float, float, float, float],
    task: TaskSpec,
    *,
    include_task_rows: bool = True,
) -> tuple[dict, list[dict]]:
    """Return (best-config row, all per-task rows if include_task_rows)."""
    a1, a2, a3, a4, beta = angles
    poses_deg, pose_tips = build_task_pose_cones(task)
    n_task_total = int(poses_deg.shape[0])
    params = params_from_degrees(a1, a2, a3, a4, beta, clip=True)
    beta0 = abs(params.beta) < 1e-12

    task_rows: list[dict] = []
    ok_rows: list[dict] = []

    if not beta0:
        mech, err = try_build(params, base_axis=None)
        if mech is None:
            return _fail_config_row(angles, err or "build_fail", n_task_total=0), []
        for p in range(n_task_total):
            phi = float(poses_deg[p, 0])
            psi = float(poses_deg[p, 1])
            row = _eval_task_pose(
                mech,
                angles=angles,
                phi_deg=phi,
                psi_deg=psi,
                task=task,
                tips=pose_tips[p],
            )
            if include_task_rows:
                task_rows.append(row)
            ok_rows.append(row)
    else:
        for p in range(n_task_total):
            phi = float(poses_deg[p, 0])
            psi = float(poses_deg[p, 1])
            u6 = spherical_to_tip(np.deg2rad(phi), np.deg2rad(psi))
            mech, err = try_build(params, base_axis=u6)
            if mech is None:
                if include_task_rows:
                    task_rows.append(
                        {
                            "alpha1_deg": a1,
                            "alpha2_deg": a2,
                            "alpha3_deg": a3,
                            "alpha4_deg": a4,
                            "beta_deg": beta,
                            "task_phi_deg": phi,
                            "task_psi_deg": psi,
                            "G_omega": "",
                            "mu_min": "",
                            "N": 0,
                            "n_reachable": 0,
                            "reach_pct": "",
                            "n_zero_mu": 0,
                            "status": f"build_fail:{err}",
                        }
                    )
                continue
            row = _eval_task_pose(
                mech,
                angles=angles,
                phi_deg=phi,
                psi_deg=psi,
                task=task,
                tips=pose_tips[p],
            )
            if include_task_rows:
                task_rows.append(row)
            ok_rows.append(row)

    if not ok_rows:
        return (
            _fail_config_row(
                angles,
                "no_valid_task_workspace",
                n_task_total=n_task_total,
            ),
            task_rows,
        )

    best = max(ok_rows, key=_task_sort_key)
    return (
        _best_to_config_row(
            best, n_task_ok=len(ok_rows), n_task_total=n_task_total
        ),
        task_rows,
    )


def _worker(
    payload: tuple[tuple[float, float, float, float, float], TaskSpec, bool],
) -> tuple[dict, list[dict]]:
    angles, task, include_task_rows = payload
    return evaluate_one(angles, task, include_task_rows=include_task_rows)


def ensure_csv_schema(csv_path: Path, fields: list[str]) -> None:
    """Rewrite CSV if header differs from expected fields."""
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        return
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        header = list(reader.fieldnames or [])
        if header == fields:
            return
        rows = list(reader)
    tmp = csv_path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})
    tmp.replace(csv_path)


def append_row(csv_path: Path, row: dict, fields: list[str], write_header: bool) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fields})


def append_rows(
    csv_path: Path, rows: list[dict], fields: list[str], write_header: bool
) -> bool:
    """Append many rows; returns whether header was written (False after)."""
    if not rows:
        return write_header
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
            write_header = False
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})
    return write_header


def write_top10(results_csv: Path, top10_csv: Path, top_n: int = 10) -> list[dict]:
    """Stream results.csv and keep only the best ``top_n`` ok rows by G_ω.

    Uses a fixed-size heap so a multi-GB CSV never has to be loaded whole
    (the previous full-list approach OOMs after large GPU runs).
    """
    import heapq

    top_n = max(0, int(top_n))
    if top_n == 0 or not results_csv.is_file():
        return []

    def candidates():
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
                yield g, row

    # heapq.nlargest keeps ≤ top_n items while scanning the generator.
    top = [row for _g, row in heapq.nlargest(top_n, candidates(), key=lambda t: t[0])]
    top10_csv.parent.mkdir(parents=True, exist_ok=True)
    with top10_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in top:
            writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})
    return top


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--step", type=float, default=30.0, help="Design grid step in degrees")
    p.add_argument(
        "--task-step",
        type=float,
        default=15.0,
        help="Task axis (φ,ψ) grid step in degrees (range 0..180)",
    )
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
        "--device",
        choices=("auto", "gpu", "cpu"),
        default="auto",
        help="Execution backend: auto (GPU if CUDA available else CPU), gpu, or cpu",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Configs evaluated per GPU batch (only used on GPU)",
    )
    p.add_argument(
        "--save-task-poses",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also write per-pose task_results.csv (default: disabled to avoid huge CSV I/O)",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 2) - 1),
        help="CPU process pool size (used when backend is CPU)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory for results.csv / task_results.csv / top10.csv "
        "(default: outputs/dexterity_grid_tasksweep or ..._beta0)",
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


def _resolve_use_gpu(device: str) -> bool:
    if device == "cpu":
        return False
    usable = cuda_is_usable()
    if device == "gpu" and not usable:
        raise SystemExit(
            "--device gpu requested, but CUDA is not usable in this environment"
        )
    return usable


def main() -> None:
    args = parse_args()
    use_gpu = _resolve_use_gpu(args.device)
    save_poses = bool(args.save_task_poses)
    batch_size = max(1, int(args.batch_size))

    task = TaskSpec(axis_step_deg=float(args.task_step))
    alphas = deg_grid(5.0, 175.0, args.step)
    if args.beta_fixed is not None:
        if abs(float(args.beta_fixed)) > 1e-9:
            raise SystemExit("--beta-fixed currently only supports 0")
        betas = [0.0]
        default_out = _ROOT / "outputs" / "dexterity_grid_tasksweep_beta0"
    else:
        betas = deg_grid(0.0, 175.0, args.step)
        default_out = _ROOT / "outputs" / "dexterity_grid_tasksweep"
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
    task_csv = out_dir / "task_results.csv"
    top10_csv = out_dir / "top10.csv"
    ensure_csv_schema(results_csv, CSV_FIELDS)
    if save_poses:
        ensure_csv_schema(task_csv, TASK_CSV_FIELDS)

    done = load_done_keys(results_csv)
    pending = [c for c in all_cfgs if c not in done]
    if args.max_configs > 0:
        pending = pending[: args.max_configs]

    axis = deg_grid(task.axis_lo_deg, task.axis_hi_deg, task.axis_step_deg)
    beta_note = "β≡0" if args.beta_fixed is not None else f"|β|={len(betas)}"
    backend_note = (
        f"backend=CUDA(batch={batch_size})"
        if use_gpu
        else f"backend=CPU(workers={args.workers})"
    )
    print(
        f"step={args.step}°  |α|={len(alphas)}  {beta_note}  "
        f"total={len(all_cfgs)}  done={len(done)}  pending={len(pending)}  "
        f"{backend_note}",
        flush=True,
    )
    print(
        f"task: α={task.half_deg}°  φ,ψ∈[{task.axis_lo_deg:g},{task.axis_hi_deg:g}] "
        f"step={task.axis_step_deg:g}° (|axis|={len(axis)}, "
        f"poses={len(axis) ** 2})  "
        f"Δγ={task.d_gamma_deg}° Δλ={task.d_lambda_deg}° mode={task.assembly_mode:+d}",
        flush=True,
    )
    print(f"results → {results_csv}", flush=True)
    if save_poses:
        print(f"task poses → {task_csv}", flush=True)
    else:
        print("task poses → (disabled; pass --save-task-poses to export)", flush=True)

    write_header = not results_csv.is_file() or results_csv.stat().st_size == 0
    write_task_header = (
        not task_csv.is_file() or task_csv.stat().st_size == 0
    )
    t0 = time.perf_counter()
    n_ok = n_skip = 0

    def _consume(row: dict, task_rows: list[dict]) -> None:
        nonlocal write_header, write_task_header, n_ok, n_skip
        append_row(results_csv, row, CSV_FIELDS, write_header=write_header)
        write_header = False
        if save_poses and task_rows:
            write_task_header = append_rows(
                task_csv, task_rows, TASK_CSV_FIELDS, write_header=write_task_header
            )
        if row["status"] == "ok":
            n_ok += 1
        else:
            n_skip += 1

    if not pending:
        print("Nothing pending; refreshing top-10 from existing CSV.", flush=True)
    elif use_gpu:
        from spherical_five_bar.dexterity_cuda import GpuPoseSweepEvaluator

        poses_deg, pose_tips = build_task_pose_cones(task)
        evaluator = GpuPoseSweepEvaluator(
            poses_deg,
            pose_tips,
            assembly_mode=task.assembly_mode,
        )
        n_pending = len(pending)
        for start in range(0, n_pending, batch_size):
            batch_cfgs = pending[start : start + batch_size]
            batch_out = evaluator.evaluate_configs(
                batch_cfgs, include_task_rows=save_poses
            )
            batch_rows = [r for r, _ in batch_out]
            write_header = append_rows(
                results_csv, batch_rows, CSV_FIELDS, write_header=write_header
            )
            if save_poses:
                flat_t_rows = [tr for _, trs in batch_out for tr in trs]
                write_task_header = append_rows(
                    task_csv,
                    flat_t_rows,
                    TASK_CSV_FIELDS,
                    write_header=write_task_header,
                )
            for r in batch_rows:
                if r["status"] == "ok":
                    n_ok += 1
                else:
                    n_skip += 1
            done_now = start + len(batch_cfgs)
            dt = time.perf_counter() - t0
            rate = done_now / dt if dt > 0 else 0.0
            eta = (n_pending - done_now) / rate if rate > 0 else 0.0
            last_status = batch_rows[-1]["status"] if batch_rows else ""
            print(
                f"[{done_now}/{n_pending}] ok={n_ok} skip={n_skip} "
                f"rate={rate:.1f} cfg/s elapsed={dt:.1f}s eta={eta:.1f}s "
                f"last={last_status}",
                flush=True,
            )
    elif args.workers <= 1:
        for i, cfg in enumerate(pending, 1):
            row, task_rows = evaluate_one(
                cfg, task, include_task_rows=save_poses
            )
            _consume(row, task_rows)
            if i % 20 == 0 or i == len(pending):
                dt = time.perf_counter() - t0
                rate = i / dt if dt > 0 else 0.0
                print(
                    f"[{i}/{len(pending)}] ok={n_ok} skip={n_skip} "
                    f"rate={rate:.1f} cfg/s elapsed={dt:.1f}s last={row['status']}",
                    flush=True,
                )
    else:
        payloads = [(cfg, task, save_poses) for cfg in pending]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_worker, p): p[0] for p in payloads}
            for i, fut in enumerate(as_completed(futures), 1):
                row, task_rows = fut.result()
                _consume(row, task_rows)
                if i % 20 == 0 or i == len(pending):
                    dt = time.perf_counter() - t0
                    rate = i / dt if dt > 0 else 0.0
                    print(
                        f"[{i}/{len(pending)}] ok={n_ok} skip={n_skip} "
                        f"rate={rate:.1f} cfg/s elapsed={dt:.1f}s last={row['status']}",
                        flush=True,
                    )

    top = write_top10(results_csv, top10_csv, top_n=args.top)
    print(f"\nTop {args.top} by best-task G_ω → {top10_csv}")
    if not top:
        print("(no valid rows yet)")
    else:
        print(
            f"{'rank':>4}  {'α1':>5} {'α2':>5} {'α3':>5} {'α4':>5} {'β':>5}  "
            f"{'G_ω':>10}  {'μmin':>10}  {'φ':>5} {'ψ':>5}  "
            f"{'N':>5}  {'可达':>5}  {'可达%':>7}"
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
            try:
                mu_min_v = float(row.get("mu_min") or "")
                mu_min_s = f"{mu_min_v:10.6f}"
            except (TypeError, ValueError):
                mu_min_s = f"{'—':>10}"
            try:
                phi_s = f"{float(row['task_phi_deg']):5.0f}"
                psi_s = f"{float(row['task_psi_deg']):5.0f}"
            except (TypeError, ValueError, KeyError):
                phi_s, psi_s = f"{'—':>5}", f"{'—':>5}"
            print(
                f"{i:4d}  {float(row['alpha1_deg']):5.0f} "
                f"{float(row['alpha2_deg']):5.0f} "
                f"{float(row['alpha3_deg']):5.0f} "
                f"{float(row['alpha4_deg']):5.0f} "
                f"{float(row['beta_deg']):5.0f}  "
                f"{float(row['G_omega']):10.6f}  "
                f"{mu_min_s}  "
                f"{phi_s} {psi_s}  "
                f"{int(row['N']):5d}  "
                f"{n_reach_i:5d}  "
                f"{pct:6.2f}%"
            )
    print(f"total wall time {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
