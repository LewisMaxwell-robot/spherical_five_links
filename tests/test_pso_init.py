"""PSO initial particles are seeded from a grid-search results.csv."""

from __future__ import annotations

import csv
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / "scripts" / "optimize_dexterity_pso.py"

GRID_FIELDS = [
    "alpha1_deg", "alpha2_deg", "alpha3_deg", "alpha4_deg", "beta_deg",
    "G_omega", "mu_min", "N", "n_reachable", "reach_pct", "n_zero_mu",
    "task_phi_deg", "task_psi_deg", "n_task_ok", "n_task_total", "status",
]


@pytest.fixture(scope="module")
def pso():
    spec = importlib.util.spec_from_file_location("optimize_dexterity_pso", _SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _grid_csv(path: Path, rows: list[dict]) -> Path:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=GRID_FIELDS)
        w.writeheader()
        for r in rows:
            full = {k: "" for k in GRID_FIELDS}
            full.update({"N": 10, "n_reachable": 5, "n_zero_mu": 0, "status": "ok"})
            full.update(r)
            w.writerow(full)
    return path


def _row(a, g, phi=10, psi=20, beta=60, **kw):
    r = dict(
        alpha1_deg=a, alpha2_deg=a + 1, alpha3_deg=a + 2, alpha4_deg=a + 3,
        beta_deg=beta, G_omega=g, mu_min=0.1, reach_pct=50,
        task_phi_deg=phi, task_psi_deg=psi,
    )
    r.update(kw)
    return r


def test_top_n_by_g_with_tie_breaks(tmp_path, pso):
    rng = np.random.default_rng(0)
    p = _grid_csv(
        tmp_path / "results.csv",
        [
            _row(10, 0.20),
            _row(20, 0.50, phi=30, psi=40),
            _row(30, 0.50, phi=31, psi=41, reach_pct=80),  # same G, higher reach
            _row(40, 0.35),
            dict(_row(50, 0.99), status="build_fail:x"),  # ignored
            _row(60, ""),  # no G → ignored
        ],
    )
    x = pso.load_init_particles(p, 3, rng)
    assert x.shape == (3, 7)
    # ranking: (G, reach) → a=30, a=20, a=40
    assert x[:, 0].tolist() == [30.0, 20.0, 40.0]
    assert x[0].tolist() == [30, 31, 32, 33, 60, 31, 41]
    # fewer rows than requested → only what exists
    assert pso.load_init_particles(p, 99, rng).shape[0] == 4


def test_dedup_missing_task_axis_and_clip(tmp_path, pso):
    rng = np.random.default_rng(1)
    p = _grid_csv(
        tmp_path / "results.csv",
        [
            _row(10, 0.5),
            _row(10, 0.5),                          # exact duplicate (e.g. PSO gbest)
            dict(_row(20, 0.4), task_phi_deg="", task_psi_deg=""),  # old grid CSV
            _row(200, 0.3, beta=300),               # out of bounds → clipped
        ],
    )
    x = pso.load_init_particles(p, 4, rng)
    assert x.shape[0] == 3
    assert np.all(x >= pso.BOUNDS[:, 0]) and np.all(x <= pso.BOUNDS[:, 1])
    assert x[2, 0] == 175.0 and x[2, 4] == 175.0
    # missing φ,ψ drawn inside their bounds
    assert 0.0 <= x[1, 5] <= 180.0 and 0.0 <= x[1, 6] <= 180.0
    assert pso.load_init_particles(tmp_path / "missing.csv", 3, rng).shape == (0, 7)


def test_cli_seeds_first_generation(tmp_path):
    seeds = [_row(10 + 5 * i, 0.9 - 0.1 * i, phi=20 + i, psi=30 + i) for i in range(6)]
    gdir = tmp_path / "grid"
    gdir.mkdir()
    grid = _grid_csv(gdir / "results.csv", seeds)
    out = tmp_path / "pso_out"
    proc = subprocess.run(
        [
            sys.executable, str(_SCRIPT),
            "--swarm", "4", "--iters", "1", "--device", "cpu", "--workers", "1",
            "--seed", "3", "--top", "10",
            "--init-from", str(grid), "--out-dir", str(out),
        ],
        capture_output=True, text=True, timeout=300, cwd=str(_ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    assert "init: top 4" in proc.stdout
    with (out / "top.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    # one generation, nothing moved: final population == the 4 best grid designs
    got = {(float(r["alpha1_deg"]), float(r["task_phi_deg"]), float(r["task_psi_deg"])) for r in rows}
    want = {(10.0, 20.0, 30.0), (15.0, 21.0, 31.0), (20.0, 22.0, 32.0), (25.0, 23.0, 33.0)}
    assert got == want


# ---------------------------------------------------------------- --init-range
def test_parse_init_ranges(pso):
    r = pso.parse_init_ranges(["alpha1=10:20", "beta=90:", "phi=:120"])
    assert r == {"alpha1": (10.0, 20.0), "beta": (90.0, None), "phi": (None, 120.0)}
    assert pso.parse_init_ranges(["psi=:"]) == {}  # no bound → no constraint
    assert pso.parse_init_ranges(None) == {}
    for bad in ("alpha1", "alpha9=1:2", "alpha1=1", "alpha1=x:2", "alpha1=30:10"):
        with pytest.raises(ValueError):
            pso.parse_init_ranges([bad])
    with pytest.raises(ValueError):
        pso.parse_init_ranges(["beta=1:2", "beta=3:4"])


def _range_csv(tmp_path):
    rows = [
        _row(10, 0.9, phi=10, psi=100, beta=30),
        _row(15, 0.8, phi=50, psi=110, beta=60),
        _row(20, 0.7, phi=90, psi=120, beta=90),
        _row(25, 0.6, phi=130, psi=130, beta=120),
        _row(12, 0.5, phi=170, psi=140, beta=150),
        dict(_row(14, 0.95), task_phi_deg="", task_psi_deg=""),  # old-style row, beta=60
    ]
    return _grid_csv(tmp_path / "results.csv", rows)


def _select(pso, p, n, **ranges):
    st: dict = {}
    x = pso.load_init_particles(p, n, np.random.default_rng(0), ranges=ranges, stats=st)
    return x, st["n_match"]


def test_init_ranges_filter_before_top_n(tmp_path, pso):
    p = _range_csv(tmp_path)

    # spec example: α1 ∈ [10, 20] → best n *among those rows only* (a=25 excluded)
    x, n_match = _select(pso, p, 2, alpha1=(10, 20))
    assert n_match == 5
    assert x[:, 0].tolist() == [14.0, 10.0]
    # without the filter a=14 and a=10 are also best, but a=25 would not be skipped
    x_all, n_all = _select(pso, p, 6)
    assert n_all == 6 and x_all[:, 0].tolist() == [14.0, 10.0, 15.0, 20.0, 25.0, 12.0]

    # inclusive on both ends; single point works
    assert _select(pso, p, 9, alpha1=(10, 10))[1] == 1
    assert _select(pso, p, 9, alpha4=(28, 28))[0][:, 0].tolist() == [25.0]

    # any combination of the 7 parameters (AND)
    x, n = _select(pso, p, 9, alpha1=(10, 20), beta=(60, 100))
    assert n == 3 and x[:, 0].tolist() == [14.0, 15.0, 20.0]
    x, n = _select(pso, p, 9, alpha2=(26, None), psi=(125, None), phi=(None, 140))
    assert n == 1 and x[0].tolist()[:1] == [25.0]
    x, n = _select(
        pso, p, 9,
        alpha1=(10, 30), alpha2=(11, 30), alpha3=(12, 40), alpha4=(13, 50),
        beta=(30, 150), phi=(0, 180), psi=(100, 140),
    )
    assert n == 5  # all rows that carry φ,ψ

    # φ/ψ constraints exclude rows that have no task axis; unconstrained keep them
    x, n = _select(pso, p, 9, phi=(40, 100))
    assert n == 2 and sorted(x[:, 0].tolist()) == [15.0, 20.0]
    assert _select(pso, p, 9)[1] == 6

    # open bounds / unknown names ignored; empty match → no particles
    assert _select(pso, p, 9, alpha1=(None, None), bogus=(1, 2))[1] == 6
    x, n = _select(pso, p, 9, alpha1=(100, 120))
    assert x.shape == (0, 7) and n == 0


def _cli(pso_args, tmp_path, seeds):
    gdir = tmp_path / "grid"
    gdir.mkdir(exist_ok=True)
    grid = _grid_csv(gdir / "results.csv", seeds)
    out = tmp_path / "pso_out"
    proc = subprocess.run(
        [
            sys.executable, str(_SCRIPT), "--iters", "1", "--device", "cpu",
            "--workers", "1", "--seed", "3", "--top", "10", "--out-dir", str(out),
            *pso_args, "--init-from", str(grid),
        ],
        capture_output=True, text=True, timeout=300, cwd=str(_ROOT),
    )
    return proc, out


def test_cli_init_range_selects_filtered_seeds(tmp_path):
    seeds = [_row(10 + 5 * i, 0.9 - 0.1 * i) for i in range(6)]  # a = 10..35
    proc, out = _cli(
        ["--swarm", "3", "--init-range", "alpha1=20:35", "--init-range", "beta=:100"],
        tmp_path, seeds,
    )
    assert proc.returncode == 0, proc.stderr
    assert "init: top 3" in proc.stdout and "alpha1∈[20,35]" in proc.stdout
    with (out / "top.csv").open(newline="") as f:
        got = {float(r["alpha1_deg"]) for r in csv.DictReader(f)}
    assert got == {20.0, 25.0, 30.0}  # best 3 inside [20, 35], not the global best 3


def test_cli_init_range_errors(tmp_path):
    seeds = [_row(10, 0.9)]
    # bad spec
    proc, _ = _cli(["--swarm", "2", "--init-range", "alpha1=30:10"], tmp_path, seeds)
    assert proc.returncode != 0 and "lower bound" in (proc.stderr + proc.stdout)
    # --init-range without --init-from
    proc = subprocess.run(
        [sys.executable, str(_SCRIPT), "--swarm", "2", "--iters", "1",
         "--device", "cpu", "--workers", "1", "--out-dir", str(tmp_path / "o2"),
         "--init-range", "alpha1=10:20"],
        capture_output=True, text=True, timeout=120, cwd=str(_ROOT),
    )
    assert proc.returncode != 0 and "--init-from" in (proc.stderr + proc.stdout)
    # nothing matches → falls back to random, still runs
    proc, _ = _cli(["--swarm", "2", "--init-range", "alpha1=100:120"], tmp_path, seeds)
    assert proc.returncode == 0, proc.stderr
    assert "fell back to 2 random" in proc.stdout
