"""Task workspace cone / u6 / tip reachability tests."""

import numpy as np

from spherical_five_bar import SphericalFiveBar
from spherical_five_bar.workspace import (
    TASK_CONE_HALF_ANGLE_DEG,
    base_bisector_axis,
    task_cone_grid,
    task_cone_small_circle,
    verify_tip_reachability,
)


def test_u6_bisects_u1_u4():
    m = SphericalFiveBar()
    u6 = base_bisector_axis(m.u1, m.u4)
    assert np.isclose(np.linalg.norm(u6), 1.0)
    a1 = np.arccos(np.clip(np.dot(u6, m.u1), -1.0, 1.0))
    a4 = np.arccos(np.clip(np.dot(u6, m.u4), -1.0, 1.0))
    assert np.isclose(a1, a4, atol=1e-12)
    assert np.isclose(a1 + a4, m.params.beta, atol=1e-12)


def test_small_circle_angular_radius():
    m = SphericalFiveBar()
    u6 = base_bisector_axis(m.u1, m.u4)
    x, y, z = task_cone_small_circle(u6)
    pts = np.column_stack((x, y, z))
    assert np.allclose(np.linalg.norm(pts, axis=1), 1.0, atol=1e-12)
    alpha = np.deg2rad(TASK_CONE_HALF_ANGLE_DEG)
    dots = pts @ u6
    assert np.allclose(dots, np.cos(alpha), atol=1e-12)


def test_task_cone_grid_inside_cone():
    m = SphericalFiveBar()
    u6 = base_bisector_axis(m.u1, m.u4)
    alpha = np.deg2rad(35.0)
    pts = task_cone_grid(u6, alpha, d_gamma_deg=10.0, d_lambda_deg=30.0)
    assert pts.ndim == 2 and pts.shape[1] == 3
    assert np.allclose(np.linalg.norm(pts, axis=1), 1.0, atol=1e-12)
    ang = np.arccos(np.clip(pts @ u6, -1.0, 1.0))
    assert np.all(ang <= alpha + 1e-10)


def test_verify_tip_reachability_runs():
    m = SphericalFiveBar()
    u6 = base_bisector_axis(m.u1, m.u4)
    pts = task_cone_grid(u6, np.deg2rad(20.0), d_gamma_deg=10.0, d_lambda_deg=45.0)
    report = verify_tip_reachability(m, pts, assembly_modes=(+1,))
    assert report.total == len(pts)
    assert report.n_ok + report.n_fail == report.total
    # Default geometry should cover a modest cone around the bisector
    assert report.n_ok > 0
