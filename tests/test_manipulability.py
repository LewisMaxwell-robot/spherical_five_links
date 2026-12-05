"""Reduced Jacobian and tip linear-velocity manipulability tests."""

import numpy as np

from spherical_five_bar import SphericalFiveBar
from spherical_five_bar.manipulability import (
    analyze_jacobian,
    analyze_state,
    ellipsoid_boundary,
    ellipsoid_mesh,
    linear_velocity_jacobian,
    reduced_jacobian,
)


def test_reduced_jacobian_at_home():
    m = SphericalFiveBar()
    st = m.forward(0.0, 0.0)
    assert st.reachable
    Jx, Jq = m.jacobians_at(st)
    J = reduced_jacobian(Jx, Jq)
    assert J is not None
    assert J.shape == (3, 2)
    assert np.allclose(Jx @ J, Jq, atol=1e-10)


def test_analyze_state_tip_linear_velocity():
    m = SphericalFiveBar()
    st = m.forward(0.0, 0.0)
    an = analyze_state(m, st)
    assert an is not None
    assert an.valid
    assert an.p is not None
    assert an.Jv is not None
    assert an.Jv.shape == (3, 2)
    assert len(an.sigma) == 2
    assert an.w > 0
    # v directions orthogonal to tip
    assert abs(np.dot(an.U[:, 0], an.p)) < 1e-9
    assert abs(np.dot(an.U[:, 1], an.p)) < 1e-9
    # Jv rows: v = w × p
    J = an.J
    Jv_ref = linear_velocity_jacobian(J, an.p)
    assert np.allclose(an.Jv, Jv_ref, atol=1e-12)
    rim = ellipsoid_boundary(an.U, an.sigma, center=an.p)
    assert rim is not None
    bx, by, bz = rim
    # rim points roughly at distance ~r_vis from p in tangent plane
    pts = np.column_stack((bx, by, bz))
    radial = pts - an.p
    assert np.max(np.abs(radial @ an.p)) < 1e-8


def test_singular_jx_returns_invalid():
    Jx = np.zeros((3, 3))
    Jq = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    an = analyze_jacobian(Jx, Jq, tip=np.array([0.0, 0.0, 1.0]))
    assert not an.valid
    assert an.J is None
    assert an.Jv is None
    assert ellipsoid_mesh(an.U, an.sigma) is None


def test_analyze_unreachable_is_none():
    m = SphericalFiveBar()
    st = m.forward(np.pi, np.pi, assembly_mode=+1)
    if not st.reachable:
        assert analyze_state(m, st) is None
    else:
        an = analyze_state(m, st)
        assert an is not None
