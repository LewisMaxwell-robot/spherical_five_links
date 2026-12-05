"""Tip-direction IK and spherical parameterization."""

import numpy as np
import pytest

from spherical_five_bar import SphericalFiveBar, spherical_to_tip, tip_to_spherical


def test_spherical_roundtrip():
    for phi in (-2.0, -0.3, 0.0, 1.2, np.pi):
        for psi in (-1.0, -0.2, 0.0, 0.7, 1.2):
            t = spherical_to_tip(phi, psi)
            assert np.isclose(np.linalg.norm(t), 1.0)
            p2, s2 = tip_to_spherical(t)
            t2 = spherical_to_tip(p2, s2)
            assert np.allclose(t, t2, atol=1e-12)


@pytest.mark.parametrize(
    "th1_deg,th4_deg,mode",
    [(0, 0, 1), (25, -20, 1), (-30, 40, -1)],
)
def test_inverse_from_tip_recovers_fk(th1_deg, th4_deg, mode):
    m = SphericalFiveBar()
    st = m.forward(np.deg2rad(th1_deg), np.deg2rad(th4_deg), assembly_mode=mode)
    if not st.reachable:
        pytest.skip("unreachable")
    sols = m.inverse_from_tip(st.u3, assembly_mode=mode)
    assert sols
    th1 = np.deg2rad(th1_deg)
    th4 = np.deg2rad(th4_deg)
    ok = False
    for s in sols:
        d1 = abs(np.arctan2(np.sin(s.theta1 - th1), np.cos(s.theta1 - th1)))
        d4 = abs(np.arctan2(np.sin(s.theta4 - th4), np.cos(s.theta4 - th4)))
        if d1 < 1e-6 and d4 < 1e-6:
            ok = True
    assert ok, f"FK joints not in tip-IK set: {[(s.theta1, s.theta4) for s in sols]}"


def test_inverse_from_tip_branches_sorted():
    m = SphericalFiveBar()
    st = m.forward(0.4, -0.3, assembly_mode=+1)
    assert st.reachable
    sols = m.inverse_from_tip(st.u3, assembly_mode=+1)
    assert sols == sorted(sols, key=lambda s: (s.theta1, s.theta4))
    for i, s in enumerate(sols):
        assert s.branch == i
