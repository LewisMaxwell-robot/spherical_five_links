"""Global angular dexterity G_ω tests."""

import numpy as np
import pytest

from spherical_five_bar import SphericalFiveBar, analyze_state
from spherical_five_bar.manipulability import (
    condition_index_omega,
    global_dexterity_omega,
    pick_solution_nearest_zero,
)
from spherical_five_bar.workspace import base_bisector_axis, task_cone_grid


def test_condition_index_is_reciprocal():
    assert condition_index_omega(2.0) == 0.5
    assert condition_index_omega(float("inf")) == 0.0
    assert condition_index_omega(0.0) == 0.0
    assert condition_index_omega(float("nan")) == 0.0


def test_pick_nearest_zero():
    m = SphericalFiveBar()
    tip = m.u30
    sols = m.inverse_from_tip(tip, assembly_mode=+1)
    assert sols
    sol = pick_solution_nearest_zero(sols)
    assert sol is not None
    # Zero pose tip should admit a near-zero joint solution
    assert abs(sol.theta1) + abs(sol.theta4) < 1e-5


def test_mu_matches_analyze_at_zero():
    m = SphericalFiveBar()
    st = m.forward(0.0, 0.0, assembly_mode=+1)
    an = analyze_state(m, st)
    assert an is not None and an.valid
    mu = condition_index_omega(an.kappa_omega)
    assert mu == pytest.approx(1.0 / an.kappa_omega)
    assert 0.0 < mu <= 1.0


def test_global_dexterity_on_small_cone():
    m = SphericalFiveBar()
    u6 = base_bisector_axis(m.u1, m.u4)
    tips = task_cone_grid(u6, np.deg2rad(15.0), d_gamma_deg=15.0, d_lambda_deg=90.0)
    report = global_dexterity_omega(m, tips, assembly_mode=+1)
    assert report.N == len(tips)
    assert report.valid
    assert 0.0 <= report.G <= 1.0
    assert report.n_reachable <= report.N
    assert report.n_zero_mu <= report.N


def test_global_dexterity_pads_unreachable_with_zero():
    m = SphericalFiveBar()
    tips = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    report = global_dexterity_omega(m, tips, assembly_mode=+1)
    assert report.N == 3
    assert 0.0 <= report.G <= 1.0
    # Unreachable tips count as μ=0, so G ≤ reachable fraction
    assert report.G <= report.n_reachable / report.N + 1e-12
    if report.n_reachable == 0:
        assert report.G == 0.0
        assert report.n_zero_mu == 3
