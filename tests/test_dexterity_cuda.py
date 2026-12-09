"""GPU dexterity vs CPU Numba; skipped if CUDA is not usable."""

from __future__ import annotations

import numpy as np
import pytest

from spherical_five_bar import SphericalFiveBar
from spherical_five_bar.cuda_env import cuda_is_usable
from spherical_five_bar.dexterity_fast import global_dexterity_omega_fast
from spherical_five_bar.workspace import base_bisector_axis, task_cone_grid

pytestmark = pytest.mark.skipif(
    not cuda_is_usable(), reason="Numba CUDA not usable"
)


def test_cuda_matches_cpu_small_cone():
    from spherical_five_bar.dexterity_cuda import global_dexterity_omega_cuda

    m = SphericalFiveBar()
    u6 = base_bisector_axis(m.u1, m.u4)
    tips = task_cone_grid(u6, np.deg2rad(15.0), d_gamma_deg=15.0, d_lambda_deg=90.0)
    cpu = global_dexterity_omega_fast(m, tips, assembly_mode=+1)
    gpu = global_dexterity_omega_cuda(m, tips, assembly_mode=+1)
    assert gpu.N == cpu.N
    assert gpu.n_reachable == cpu.n_reachable
    assert gpu.G == pytest.approx(cpu.G, abs=1e-6, rel=1e-6)
    if cpu.n_reachable > 0:
        assert gpu.mu_min == pytest.approx(cpu.mu_min, abs=1e-6, rel=1e-6)


def test_cuda_batch_eval():
    from spherical_five_bar.dexterity_cuda import evaluate_batch_deg_gpu
    from spherical_five_bar.dexterity_fast import evaluate_design_deg

    xs = np.array(
        [
            [60.0, 60.0, 60.0, 60.0, 90.0, 0.0, 45.0],
            [5.0, 5.0, 5.0, 5.0, 30.0, 0.0, 0.0],
        ]
    )
    batch = evaluate_batch_deg_gpu(
        xs, half_deg=15.0, d_gamma_deg=15.0, d_lambda_deg=90.0
    )
    a = evaluate_design_deg(
        60, 60, 60, 60, 90, 0, 45,
        half_deg=15.0, d_gamma_deg=15.0, d_lambda_deg=90.0,
    )
    assert batch[0].status == "ok"
    assert batch[0].G == pytest.approx(a.G, abs=1e-6, rel=1e-6)
    assert batch[0].n_reachable == a.n_reachable


def test_gpu_pose_sweep_matches_single_pose_cuda_and_grid_eval():
    import importlib.util
    from pathlib import Path
    import sys

    from spherical_five_bar.dexterity_cuda import (
        GpuPoseSweepEvaluator,
        global_dexterity_omega_cuda,
    )
    from spherical_five_bar.geometry import spherical_to_tip
    from spherical_five_bar.params import params_from_degrees, try_build

    script = Path(__file__).resolve().parents[1] / "scripts" / "optimize_dexterity_grid.py"
    spec = importlib.util.spec_from_file_location("opt_grid_cuda_test", script)
    assert spec is not None and spec.loader is not None
    opt = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = opt
    spec.loader.exec_module(opt)

    task = opt.TaskSpec(
        half_deg=25.0,
        d_gamma_deg=5.0,
        d_lambda_deg=30.0,
        axis_step_deg=60.0,  # 4×4 = 16 poses
    )
    poses_deg, pose_tips = opt.build_task_pose_cones(task)
    # Use small max_items_per_launch=7 to exercise chunked kernel launches too
    ev = GpuPoseSweepEvaluator(
        poses_deg,
        pose_tips,
        assembly_mode=task.assembly_mode,
        max_items_per_launch=7,
    )

    configs = [
        (65.0, 95.0, 65.0, 95.0, 60.0),   # valid β > 0
        (65.0, 95.0, 65.0, 95.0, 0.0),    # valid β == 0
        (5.0, 5.0, 5.0, 5.0, 90.0),       # build_fail β > 0
        (5.0, 5.0, 175.0, 5.0, 0.0),      # build_fail β == 0
    ]
    gpu_out = ev.evaluate_configs(configs, include_task_rows=True)
    assert len(gpu_out) == len(configs)

    # 1) Block-reduce kernel must match single-pose CUDA kernel to float64 precision
    for cfg_idx in (0, 1):
        best_gpu, task_rows_gpu = gpu_out[cfg_idx]
        assert best_gpu["status"] == "ok"
        assert len(task_rows_gpu) == len(poses_deg)
        a1, a2, a3, a4, b = configs[cfg_idx]
        p = params_from_degrees(a1, a2, a3, a4, b)
        for pi, tr in enumerate(task_rows_gpu):
            u6 = spherical_to_tip(
                np.deg2rad(poses_deg[pi, 0]),
                np.deg2rad(poses_deg[pi, 1]),
            )
            m, err = try_build(p, base_axis=u6 if b == 0.0 else None)
            assert m is not None, err
            ref = global_dexterity_omega_cuda(m, pose_tips[pi], assembly_mode=task.assembly_mode)
            assert tr["N"] == ref.N
            assert tr["n_reachable"] == ref.n_reachable
            assert tr["n_zero_mu"] == ref.n_zero_mu
            assert float(tr["G_omega"]) == pytest.approx(ref.G, abs=1e-9, rel=1e-9)
            if ref.n_reachable > 0:
                assert float(tr["mu_min"]) == pytest.approx(ref.mu_min, abs=1e-9, rel=1e-9)
            else:
                assert tr["mu_min"] == ""

    # 2) Compare against CPU evaluate_one (status, counts, best G_ω)
    for cfg, (best_gpu, t_gpu) in zip(configs, gpu_out):
        best_cpu, t_cpu = opt.evaluate_one(cfg, task, include_task_rows=True)
        assert best_gpu["status"] == best_cpu["status"]
        assert best_gpu["n_task_ok"] == best_cpu["n_task_ok"]
        assert best_gpu["n_task_total"] == best_cpu["n_task_total"]
        assert len(t_gpu) == len(t_cpu)
        if best_cpu["status"] == "ok":
            assert float(best_gpu["G_omega"]) == pytest.approx(
                float(best_cpu["G_omega"]), abs=5e-3, rel=1e-2
            )

    # 3) include_task_rows=False omits per-pose dicts while keeping identical best rows
    gpu_no_tasks = ev.evaluate_configs(configs, include_task_rows=False)
    for (b1, _), (b2, t2) in zip(gpu_out, gpu_no_tasks):
        assert t2 == []
        assert b1 == b2
