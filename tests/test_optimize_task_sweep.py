"""Task-axis sweep for optimize_dexterity_grid.evaluate_one."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / "scripts" / "optimize_dexterity_grid.py"


def _load_optimize():
    spec = importlib.util.spec_from_file_location("optimize_dexterity_grid", _SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def opt():
    return _load_optimize()


def test_task_sweep_picks_best_g(opt):
    task = opt.TaskSpec(axis_step_deg=90.0)  # φ,ψ ∈ {0,90,180} → 9 poses
    angles = (60.0, 60.0, 60.0, 60.0, 90.0)
    best, task_rows = opt.evaluate_one(angles, task)
    assert len(task_rows) == 9
    assert all(r["status"] == "ok" for r in task_rows)
    assert best["status"] == "ok"
    assert best["n_task_ok"] == 9
    assert best["n_task_total"] == 9
    gs = [float(r["G_omega"]) for r in task_rows]
    assert float(best["G_omega"]) == pytest.approx(max(gs))
    assert float(best["task_phi_deg"]) in (0.0, 90.0, 180.0)
    assert float(best["task_psi_deg"]) in (0.0, 90.0, 180.0)


def test_task_sweep_beta0_records_failures(opt):
    task = opt.TaskSpec(axis_step_deg=180.0)  # 2×2 = 4 poses
    # Extreme short links often fail zero-pose for some axes
    angles = (5.0, 5.0, 5.0, 5.0, 0.0)
    best, task_rows = opt.evaluate_one(angles, task)
    assert len(task_rows) == 4
    assert best["n_task_total"] == 4
    if best["status"] == "ok":
        assert best["n_task_ok"] >= 1
        assert float(best["G_omega"]) == pytest.approx(
            max(
                float(r["G_omega"])
                for r in task_rows
                if r["status"] == "ok"
            )
        )
    else:
        assert best["n_task_ok"] == 0
        assert all(r["status"] != "ok" for r in task_rows)


def test_deg_grid_includes_endpoints(opt):
    xs = opt.deg_grid(0.0, 180.0, 15.0)
    assert xs[0] == 0.0
    assert xs[-1] == 180.0
    assert len(xs) == 13
