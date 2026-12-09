"""Regression: Numba tip-grid dexterity vs reference implementation."""

from __future__ import annotations

import numpy as np
import pytest

from spherical_five_bar import SphericalFiveBar, global_dexterity_omega
from spherical_five_bar.dexterity_fast import (
    evaluate_design_deg,
    global_dexterity_omega_fast,
)
from spherical_five_bar.workspace import base_bisector_axis, task_cone_grid


def test_fast_matches_reference_small_cone():
    m = SphericalFiveBar()
    u6 = base_bisector_axis(m.u1, m.u4)
    tips = task_cone_grid(u6, np.deg2rad(15.0), d_gamma_deg=15.0, d_lambda_deg=90.0)
    ref = global_dexterity_omega(m, tips, assembly_mode=+1)
    fast = global_dexterity_omega_fast(m, tips, assembly_mode=+1)
    assert fast.N == ref.N == len(tips)
    assert fast.n_reachable == ref.n_reachable
    assert fast.n_zero_mu == ref.n_zero_mu
    assert fast.G == pytest.approx(ref.G, abs=1e-6, rel=1e-6)
    if ref.n_reachable > 0:
        assert fast.mu_min == pytest.approx(ref.mu_min, abs=1e-6, rel=1e-6)
    else:
        assert not np.isfinite(fast.mu_min)


def test_fast_matches_reference_finer_grid():
    m = SphericalFiveBar()
    u6 = base_bisector_axis(m.u1, m.u4)
    tips = task_cone_grid(u6, np.deg2rad(20.0), d_gamma_deg=5.0, d_lambda_deg=30.0)
    ref = global_dexterity_omega(m, tips, assembly_mode=+1)
    fast = global_dexterity_omega_fast(m, tips, assembly_mode=+1)
    assert fast.n_reachable == ref.n_reachable
    assert fast.G == pytest.approx(ref.G, abs=1e-6, rel=1e-6)
    if ref.n_reachable > 0:
        assert fast.mu_min == pytest.approx(ref.mu_min, abs=1e-6, rel=1e-6)


def test_evaluate_design_deg_ok():
    r = evaluate_design_deg(60, 60, 60, 60, 90, 0, 45, half_deg=15.0, d_gamma_deg=15.0, d_lambda_deg=90.0)
    assert r.status == "ok"
    assert r.G >= 0.0
    assert r.N > 0
