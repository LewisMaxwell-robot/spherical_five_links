#!/usr/bin/env python3
"""Particle-swarm optimization of G_ω over 8 continuous design/task angles.

Decision variables (degrees):
  α1..α4 ∈ [5, 175], β ∈ [0, 175], φ,ψ ∈ [0, 180]

Objective: maximize G_ω on the task cone about u6(φ,ψ)
  (half=35°, Δγ=1°, Δλ=5°, assembly_mode=+1).
  μ_min / reachability are recorded only.

Evaluation: CUDA batched tip-grid when available (see dexterity_cuda),
else Numba CPU. Build failure → G_ω = -1.

Defaults: swarm=48, iters=40, w=0.7, c1=c2=1.5, vmax=20% of range.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from spherical_five_bar.cuda_env import cuda_is_usable  # noqa: E402
from spherical_five_bar.dexterity_fast import evaluate_design_deg  # noqa: E402

CSV_FIELDS = [
    "generation",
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
    "status",
]

TOP_FIELDS = [f for f in CSV_FIELDS if f != "generation"]

# (lo, hi) for α1,α2,α3,α4,β,φ,ψ
BOUNDS = np.array(
    [
        [5.0, 175.0],
        [5.0, 175.0],
        [5.0, 175.0],
        [5.0, 175.0],
        [0.0, 175.0],
        [0.0, 180.0],
        [0.0, 180.0],
    ],
    dtype=float,
)
DIM = BOUNDS.shape[0]


@dataclass(frozen=True)
class EvalRow:
    x: np.ndarray
    G: float
    mu_min: float
    N: int
    n_reachable: int
    reach_pct: float
    status: str

    def sort_key(self) -> tuple:
        mu = self.mu_min if np.isfinite(self.mu_min) else float("-inf")
        return (self.G, self.reach_pct, mu)


def _eval_vector(x: np.ndarray) -> EvalRow:
    x = np.asarray(x, dtype=float).reshape(DIM)
    r = evaluate_design_deg(
        float(x[0]),
        float(x[1]),
        float(x[2]),
        float(x[3]),
        float(x[4]),
        float(x[5]),
        float(x[6]),
    )
    return EvalRow(
        x=x.copy(),
        G=float(r.G),
        mu_min=float(r.mu_min),
        N=int(r.N),
        n_reachable=int(r.n_reachable),
        reach_pct=float(r.reach_pct),
        status=str(r.status),
    )


def _worker_init() -> None:
    # Warm Numba kernels once per process on a tiny tip set
    from spherical_five_bar import SphericalFiveBar
    from spherical_five_bar.dexterity_fast import global_dexterity_omega_fast

    m = SphericalFiveBar()
    tips = np.asarray([m.u30], dtype=np.float64)
    global_dexterity_omega_fast(m, tips, assembly_mode=+1)


def _worker_eval(x: np.ndarray) -> EvalRow:
    return _eval_vector(x)


def _row_dict(ev: EvalRow, generation: int | None = None) -> dict:
    d = {
        "alpha1_deg": float(ev.x[0]),
        "alpha2_deg": float(ev.x[1]),
        "alpha3_deg": float(ev.x[2]),
        "alpha4_deg": float(ev.x[3]),
        "beta_deg": float(ev.x[4]),
        "task_phi_deg": float(ev.x[5]),
        "task_psi_deg": float(ev.x[6]),
        "G_omega": float(ev.G),
        "mu_min": "" if not np.isfinite(ev.mu_min) else float(ev.mu_min),
        "N": int(ev.N),
        "n_reachable": int(ev.n_reachable),
        "reach_pct": float(ev.reach_pct),
        "status": ev.status,
    }
    if generation is not None:
        d["generation"] = int(generation)
    return d


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fields})


def _append_csv(path: Path, row: dict, fields: list[str], write_header: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in fields})


_X_KEYS = (
    "alpha1_deg",
    "alpha2_deg",
    "alpha3_deg",
    "alpha4_deg",
    "beta_deg",
)


def _opt_float(val) -> float | None:
    if val is None or val == "":
        return None
    try:
        x = float(val)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


# --init-range names → column in the 7-vector (α1,α2,α3,α4,β,φ,ψ)
INIT_RANGE_KEYS = {
    "alpha1": 0,
    "alpha2": 1,
    "alpha3": 2,
    "alpha4": 3,
    "beta": 4,
    "phi": 5,
    "psi": 6,
}
_RANGE_EPS = 1e-9

Range = tuple[float | None, float | None]


def parse_init_ranges(specs: list[str] | None) -> dict[str, Range]:
    """Parse ``NAME=LO:HI`` specs (either bound may be empty = open).

    NAME ∈ alpha1..alpha4, beta, phi, psi. Repeating a NAME is an error.
    Examples: ``alpha1=10:20``  ``beta=90:``  ``phi=:120``
    """
    out: dict[str, Range] = {}
    for spec in specs or []:
        name, sep, rest = str(spec).partition("=")
        name = name.strip()
        lo_s, colon, hi_s = rest.partition(":")
        if name not in INIT_RANGE_KEYS or not sep or not colon:
            raise ValueError(
                f"bad --init-range {spec!r}: expected NAME=LO:HI with NAME in "
                f"{', '.join(INIT_RANGE_KEYS)}"
            )
        if name in out:
            raise ValueError(f"--init-range {name} given more than once")
        try:
            lo = float(lo_s) if lo_s.strip() else None
            hi = float(hi_s) if hi_s.strip() else None
        except ValueError as exc:
            raise ValueError(f"bad --init-range {spec!r}: {exc}") from None
        if lo is not None and hi is not None and lo > hi:
            raise ValueError(f"--init-range {name}: lower bound {lo:g} > upper bound {hi:g}")
        if lo is not None or hi is not None:
            out[name] = (lo, hi)
    return out


def load_init_particles(
    csv_path: Path,
    n: int,
    rng: np.random.Generator,
    ranges: dict[str, Range] | None = None,
    stats: dict | None = None,
) -> np.ndarray:
    """Top-``n`` designs of a grid/PSO ``results.csv`` as (m, 7) start positions.

    ``ranges`` restricts the candidates first: maps a name of
    ``INIT_RANGE_KEYS`` to an inclusive ``(lo, hi)`` (either may be None).
    Any combination of the 7 parameters may be constrained; a row lacking
    φ/ψ cannot satisfy a φ/ψ constraint and is dropped. If ``stats`` is a
    dict it receives ``n_match`` = candidate rows that pass the filters.

    Rows are ranked like the optimizer does (G_ω, then reach %, then μ_min;
    earlier rows win ties); only ``status == ok`` rows with finite G_ω count,
    and duplicate designs are dropped. m ≤ n when the CSV has fewer designs.
    A missing task axis (φ,ψ) — e.g. an old grid CSV — is drawn uniformly at
    random (unless constrained, see above). Positions are clipped into
    ``BOUNDS``.
    """
    import heapq

    n = max(0, int(n))
    checks = [
        (INIT_RANGE_KEYS[k], lo, hi)
        for k, (lo, hi) in (ranges or {}).items()
        if k in INIT_RANGE_KEYS and (lo is not None or hi is not None)
    ]
    n_match = 0
    if n == 0 or not Path(csv_path).is_file():
        if stats is not None:
            stats["n_match"] = 0
        return np.zeros((0, DIM), dtype=float)

    def in_ranges(vec: list) -> bool:
        for col, lo, hi in checks:
            v = vec[col]
            if v is None:
                return False
            if lo is not None and v < lo - _RANGE_EPS:
                return False
            if hi is not None and v > hi + _RANGE_EPS:
                return False
        return True

    def candidates():
        nonlocal n_match
        with Path(csv_path).open(newline="") as f:
            for idx, row in enumerate(csv.DictReader(f)):
                if row.get("status") != "ok":
                    continue
                g = _opt_float(row.get("G_omega"))
                if g is None:
                    continue
                xs = [_opt_float(row.get(k)) for k in _X_KEYS]
                if any(v is None for v in xs):
                    continue
                reach = _opt_float(row.get("reach_pct"))
                mu = _opt_float(row.get("mu_min"))
                phi = _opt_float(row.get("task_phi_deg"))
                psi = _opt_float(row.get("task_psi_deg"))
                if checks and not in_ranges([*xs, phi, psi]):
                    continue
                n_match += 1
                yield (
                    g,
                    reach if reach is not None else 0.0,
                    mu if mu is not None else float("-inf"),
                    -idx,
                    tuple(xs),
                    phi,
                    psi,
                )

    # Over-fetch so duplicate designs (e.g. repeated PSO gbest rows) can be dropped.
    best = heapq.nlargest(n * 4 + 16, candidates(), key=lambda c: c[:4])
    if stats is not None:
        stats["n_match"] = n_match
    out: list[list[float]] = []
    seen: set[tuple] = set()
    for _g, _r, _m, _i, xs, phi, psi in best:
        key = (xs, phi, psi)
        if key in seen:
            continue
        seen.add(key)
        phi_v = phi if phi is not None else float(rng.uniform(BOUNDS[5, 0], BOUNDS[5, 1]))
        psi_v = psi if psi is not None else float(rng.uniform(BOUNDS[6, 0], BOUNDS[6, 1]))
        out.append([*xs, phi_v, psi_v])
        if len(out) >= n:
            break
    if not out:
        return np.zeros((0, DIM), dtype=float)
    arr = np.asarray(out, dtype=float)
    return np.clip(arr, BOUNDS[:, 0], BOUNDS[:, 1])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--swarm", type=int, default=48, help="Particle count")
    p.add_argument(
        "--init-from",
        type=Path,
        default=None,
        metavar="RESULTS_CSV",
        help="Seed the swarm with the best --swarm designs (by G_ω) of this "
        "grid-search results.csv; any shortfall is filled randomly. "
        "Default: all-random initialization.",
    )
    p.add_argument(
        "--init-range",
        action="append",
        default=[],
        metavar="NAME=LO:HI",
        help="With --init-from: only consider grid rows whose NAME lies in "
        "[LO, HI] (degrees, inclusive; either bound may be empty). NAME is one "
        "of alpha1 alpha2 alpha3 alpha4 beta phi psi; repeat the option to "
        "combine any of the 7 parameters, e.g. --init-range alpha1=10:20 "
        "--init-range beta=90:",
    )
    p.add_argument(
        "--beta-fixed",
        type=float,
        nargs="?",
        const=0.0,
        default=None,
        metavar="DEG",
        help="Hold β fixed for the whole run (currently only 0 supported). "
        "Positions/velocities on the β dimension stay at that value; with "
        "--init-from, seed selection is also restricted to β=DEG.",
    )
    p.add_argument("--iters", type=int, default=40, help="PSO iterations")
    p.add_argument("--w", type=float, default=0.7, help="Inertia weight")
    p.add_argument("--c1", type=float, default=1.5, help="Cognitive coefficient")
    p.add_argument("--c2", type=float, default=1.5, help="Social coefficient")
    p.add_argument(
        "--vmax-frac",
        type=float,
        default=0.2,
        help="Max speed as fraction of each dimension range",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 2) - 1),
        help="CPU process-pool size (ignored on --device gpu)",
    )
    p.add_argument(
        "--device",
        choices=("auto", "gpu", "cpu"),
        default="auto",
        help="Evaluate tip grids on GPU (batched) or CPU processes",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="RNG seed (0 = nondeterministic)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=_ROOT / "outputs" / "dexterity_pso",
        help="Directory for results.csv / top.csv",
    )
    p.add_argument(
        "--top",
        type=int,
        default=10,
        help="How many final-population rows to export",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    n_part = max(2, int(args.swarm))
    n_iter = max(1, int(args.iters))
    w = float(args.w)
    c1 = float(args.c1)
    c2 = float(args.c2)
    workers = max(1, int(args.workers))
    rng = np.random.default_rng(None if int(args.seed) == 0 else int(args.seed))
    want_gpu = args.device == "gpu" or (
        args.device == "auto" and cuda_is_usable()
    )
    if args.device == "gpu" and not cuda_is_usable():
        raise SystemExit("GPU requested but Numba CUDA is not usable")
    use_gpu = bool(want_gpu)

    beta_fixed: float | None = None
    if args.beta_fixed is not None:
        if abs(float(args.beta_fixed)) > 1e-9:
            raise SystemExit("--beta-fixed currently only supports 0")
        beta_fixed = 0.0

    # Search bounds; with --beta-fixed collapse the β dimension to a point.
    lo = BOUNDS[:, 0].copy()
    hi = BOUNDS[:, 1].copy()
    vmax = float(args.vmax_frac) * (hi - lo)
    if beta_fixed is not None:
        lo[4] = hi[4] = float(beta_fixed)
        vmax[4] = 0.0

    out_dir: Path = args.out_dir
    results_csv = out_dir / "results.csv"
    top_csv = out_dir / "top.csv"

    # Init positions / velocities
    X = rng.uniform(lo, hi, size=(n_part, DIM))
    V = rng.uniform(-vmax, vmax, size=(n_part, DIM))
    n_seed = 0
    init_stats: dict = {}
    try:
        init_ranges = parse_init_ranges(args.init_range)
    except ValueError as exc:
        raise SystemExit(str(exc))
    if beta_fixed is not None:
        # Seed filter must match the frozen β (override a conflicting --init-range).
        init_ranges["beta"] = (float(beta_fixed), float(beta_fixed))
    if init_ranges and args.init_from is None:
        raise SystemExit("--init-range requires --init-from")
    if args.init_from is not None:
        if not Path(args.init_from).is_file():
            raise SystemExit(f"--init-from file not found: {args.init_from}")
        seeds = load_init_particles(
            Path(args.init_from), n_part, rng, ranges=init_ranges, stats=init_stats
        )
        n_seed = int(seeds.shape[0])
        if n_seed:
            X[:n_seed] = seeds
    if beta_fixed is not None:
        X[:, 4] = float(beta_fixed)
        V[:, 4] = 0.0

    print(
        f"PSO  dim={DIM}  swarm={n_part}  iters={n_iter}  "
        f"w={w} c1={c1} c2={c2}  vmax_frac={args.vmax_frac}  "
        f"device={'gpu' if use_gpu else 'cpu'}  workers={workers}"
        + (f"  β≡{beta_fixed:g}" if beta_fixed is not None else "")
    )
    if init_ranges:
        rng_txt = ", ".join(
            f"{k}∈[{'-∞' if lo is None else f'{lo:g}'},{'+∞' if hi is None else f'{hi:g}'}]"
            for k, (lo, hi) in init_ranges.items()
        )
    else:
        rng_txt = ""
    if args.init_from is None:
        print(f"init: {n_part} random particles")
    elif n_seed == 0:
        print(
            f"init: no usable rows in {args.init_from}"
            + (f" matching {rng_txt}" if rng_txt else "")
            + f"; fell back to {n_part} random particles"
        )
    else:
        print(
            f"init: top {n_seed} of {args.init_from} (by G_ω)"
            + (f" with {rng_txt}" if rng_txt else "")
            + f"  [{init_stats.get('n_match', 0)} rows match]"
            + (
                f" + {n_part - n_seed} random"
                if n_seed < n_part
                else ""
            )
        )
    print(f"results → {results_csv}")

    t0 = time.perf_counter()
    write_header = True
    pbest: list[EvalRow | None] = [None] * n_part
    gbest: EvalRow | None = None

    gpu_eval = None
    if use_gpu:
        from spherical_five_bar.dexterity_cuda import evaluate_batch_deg_gpu

        gpu_eval = evaluate_batch_deg_gpu

    pool_ctx = None
    if not use_gpu:
        pool_ctx = ProcessPoolExecutor(
            max_workers=workers, initializer=_worker_init
        )
    pool = pool_ctx
    try:
        for gen in range(n_iter):
            if use_gpu:
                assert gpu_eval is not None
                batch = gpu_eval(X)
                evals = [
                    EvalRow(
                        x=X[i].copy(),
                        G=float(batch[i].G),
                        mu_min=float(batch[i].mu_min),
                        N=int(batch[i].N),
                        n_reachable=int(batch[i].n_reachable),
                        reach_pct=float(batch[i].reach_pct),
                        status=str(batch[i].status),
                    )
                    for i in range(n_part)
                ]
            else:
                assert pool is not None
                futs = [pool.submit(_worker_eval, X[i].copy()) for i in range(n_part)]
                evals = [f.result() for f in futs]

            for i, ev in enumerate(evals):
                if pbest[i] is None or ev.sort_key() > pbest[i].sort_key():
                    pbest[i] = ev
                if gbest is None or ev.sort_key() > gbest.sort_key():
                    gbest = ev

            assert gbest is not None
            _append_csv(
                results_csv,
                _row_dict(gbest, generation=gen),
                CSV_FIELDS,
                write_header=write_header,
            )
            write_header = False

            dt = time.perf_counter() - t0
            print(
                f"[gen {gen + 1}/{n_iter}] best G_ω={gbest.G:.6f}  "
                f"reach={gbest.reach_pct:.2f}%  "
                f"α=({gbest.x[0]:.1f},{gbest.x[1]:.1f},"
                f"{gbest.x[2]:.1f},{gbest.x[3]:.1f})  "
                f"β={gbest.x[4]:.1f}  φ={gbest.x[5]:.1f} ψ={gbest.x[6]:.1f}  "
                f"elapsed={dt:.1f}s",
                flush=True,
            )

            if gen + 1 >= n_iter:
                # Final population ranking for top.csv
                ranked = sorted(evals, key=lambda e: e.sort_key(), reverse=True)
                top_n = ranked[: max(1, int(args.top))]
                _write_csv(
                    top_csv,
                    [_row_dict(e) for e in top_n],
                    TOP_FIELDS,
                )
                break

            # Velocity / position update toward personal & global best
            assert gbest is not None
            for i in range(n_part):
                pb = pbest[i]
                assert pb is not None
                r1 = rng.random(DIM)
                r2 = rng.random(DIM)
                V[i] = (
                    w * V[i]
                    + c1 * r1 * (pb.x - X[i])
                    + c2 * r2 * (gbest.x - X[i])
                )
                V[i] = np.clip(V[i], -vmax, vmax)
                X[i] = np.clip(X[i] + V[i], lo, hi)
            if beta_fixed is not None:
                # Re-pin β after the update (vmax[4]=0 already; this is belt-and-braces).
                X[:, 4] = float(beta_fixed)
                V[:, 4] = 0.0
    finally:
        if pool_ctx is not None:
            pool_ctx.shutdown(wait=True)

    assert gbest is not None
    print(f"\nDone. Best G_ω={gbest.G:.6f} → {top_csv}")
    print(f"total wall time {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
