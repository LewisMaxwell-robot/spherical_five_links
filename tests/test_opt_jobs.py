"""Command building and background job control for the UI optimizer."""

from __future__ import annotations

import sys
import time

import pytest

from app.opt_jobs import JobManager, build_grid_argv, build_pso_argv, sanitize_out_name


def test_sanitize_out_name():
    assert sanitize_out_name("", "ui_grid") == "ui_grid"
    assert sanitize_out_name("run_1", "ui_grid") == "run_1"
    with pytest.raises(ValueError):
        sanitize_out_name("../etc", "ui_grid")
    with pytest.raises(ValueError):
        sanitize_out_name("a b", "ui_grid")


def test_build_grid_and_pso_argv():
    argv, out = build_grid_argv(
        step=30,
        task_step=30,
        workers=2,
        beta_fixed=True,
        max_configs=1,
        top=5,
        out_name="grid_ui",
    )
    assert "--beta-fixed" in argv
    assert argv[argv.index("--step") + 1] == "30.0"
    assert argv[argv.index("--device") + 1] == "auto"
    assert argv[argv.index("--batch-size") + 1] == "128"
    assert "--save-task-poses" not in argv
    assert out.name == "grid_ui"

    argv_gpu, _ = build_grid_argv(
        step=30,
        task_step=15,
        workers=2,
        beta_fixed=False,
        max_configs=10,
        top=10,
        out_name="grid_gpu",
        device="gpu",
        batch_size=256,
        save_task_poses=True,
    )
    assert argv_gpu[argv_gpu.index("--device") + 1] == "gpu"
    assert argv_gpu[argv_gpu.index("--batch-size") + 1] == "256"
    assert "--save-task-poses" in argv_gpu

    argv, out = build_pso_argv(
        swarm=8,
        iters=3,
        w=0.6,
        c1=1.2,
        c2=1.4,
        vmax_frac=0.1,
        workers=1,
        device="cpu",
        seed=2,
        top=4,
        out_name="pso_ui",
    )
    assert argv[argv.index("--device") + 1] == "cpu"
    assert argv[argv.index("--swarm") + 1] == "8"
    assert out.name == "pso_ui"
    assert "--init-from" not in argv


def test_pso_init_from_validation(tmp_path):
    from app.opt_jobs import _ROOT, resolve_init_csv

    kw = dict(
        swarm=8, iters=3, w=0.6, c1=1.2, c2=1.4, vmax_frac=0.1,
        workers=1, device="cpu", seed=2, top=4, out_name="pso_ui",
    )
    assert resolve_init_csv(None) is None
    assert resolve_init_csv("") is None
    # outside outputs/, wrong filename, or missing → rejected
    other = tmp_path / "results.csv"
    other.write_text("x\n")
    with pytest.raises(ValueError):
        build_pso_argv(init_from=str(other), **kw)
    with pytest.raises(ValueError):
        build_pso_argv(init_from=str(_ROOT / "outputs" / "nope" / "results.csv"), **kw)
    with pytest.raises(ValueError):
        build_pso_argv(init_from=str(_ROOT / "pyproject.toml"), **kw)
    # valid file inside outputs/
    d = _ROOT / "outputs" / "_pytest_init_seed"
    d.mkdir(parents=True, exist_ok=True)
    try:
        f = d / "results.csv"
        f.write_text("x\n")
        argv, _ = build_pso_argv(init_from=str(f), **kw)
        assert argv[argv.index("--init-from") + 1] == str(f.resolve())
    finally:
        (d / "results.csv").unlink(missing_ok=True)
        d.rmdir()


def test_job_start_and_stop(tmp_path):
    job = JobManager()
    log_dir = tmp_path / "job"
    argv = [sys.executable, "-c", "import time; time.sleep(30)"]
    job.start(argv, log_dir, "sleep")
    assert job.running()
    time.sleep(0.2)
    msg = job.stop()
    assert "停止" in msg
    assert not job.running()


def test_pso_init_ranges_in_argv(tmp_path):
    import importlib.util

    from app.opt_jobs import (
        _ROOT,
        PSO_INIT_FIELDS,
        PSO_PARAM_BOUNDS,
        normalize_init_ranges,
    )

    kw = dict(
        swarm=8, iters=3, w=0.6, c1=1.2, c2=1.4, vmax_frac=0.1,
        workers=1, device="cpu", seed=2, top=4, out_name="pso_ui",
    )
    # the UI "full range" defaults mirror the PSO script's search bounds
    spec = importlib.util.spec_from_file_location(
        "pso_bounds", _ROOT / "scripts" / "optimize_dexterity_pso.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    for (name, _), (lo, hi) in zip(PSO_INIT_FIELDS, mod.BOUNDS):
        assert PSO_PARAM_BOUNDS[name] == (float(lo), float(hi))
        assert mod.INIT_RANGE_KEYS[name] == [n for n, _ in PSO_INIT_FIELDS].index(name)

    # full-range / empty sides drop out; real constraints survive, any combination
    full = {n: PSO_PARAM_BOUNDS[n] for n, _ in PSO_INIT_FIELDS}
    assert normalize_init_ranges(full) == {}
    got = normalize_init_ranges(
        {**full, "alpha1": (10, 20), "beta": (90, 175), "psi": (None, 120), "phi": ("", "")}
    )
    assert got == {"alpha1": (10.0, 20.0), "beta": (90.0, None), "psi": (None, 120.0)}
    with pytest.raises(ValueError):
        normalize_init_ranges({"alpha2": (50, 40)})

    d = _ROOT / "outputs" / "_pytest_init_range"
    d.mkdir(parents=True, exist_ok=True)
    try:
        f = d / "results.csv"
        f.write_text("x\n")
        argv, _ = build_pso_argv(
            init_from=str(f),
            init_ranges={**full, "alpha1": (10, 20), "beta": (90, 175), "psi": (None, 120)},
            **kw,
        )
        specs = [argv[i + 1] for i, a in enumerate(argv) if a == "--init-range"]
        assert specs == ["alpha1=10.0:20.0", "beta=90.0:", "psi=:120.0"]
        # parsed identically by the script
        assert mod.parse_init_ranges(specs) == {
            "alpha1": (10.0, 20.0), "beta": (90.0, None), "psi": (None, 120.0),
        }
        # full-range only → no --init-range flags at all
        argv, _ = build_pso_argv(init_from=str(f), init_ranges=full, **kw)
        assert "--init-range" not in argv and "--init-from" in argv
        # random init ignores ranges
        argv, _ = build_pso_argv(init_from=None, init_ranges={"alpha1": (10, 20)}, **kw)
        assert "--init-range" not in argv and "--init-from" not in argv
    finally:
        (d / "results.csv").unlink(missing_ok=True)
        d.rmdir()
