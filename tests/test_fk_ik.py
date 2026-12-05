"""FK/IK roundtrip and multi-branch tests."""

import numpy as np
import pytest

from spherical_five_bar import SphericalFiveBar


@pytest.mark.parametrize(
    "th1_deg,th4_deg,mode",
    [
        (0, 0, 1),
        (20, -15, 1),
        (-35, 40, 1),
        (10, 25, -1),
        (-50, -30, -1),
    ],
)
def test_fk_ik_roundtrip(th1_deg, th4_deg, mode):
    m = SphericalFiveBar()
    th1 = np.deg2rad(th1_deg)
    th4 = np.deg2rad(th4_deg)
    st = m.forward(th1, th4, assembly_mode=mode)
    if not st.reachable:
        pytest.skip("configuration unreachable")
    sols = m.inverse(st.R, assembly_mode=mode)
    assert sols, "expected at least one IK solution"
    # One solution should match commanded angles (within branch set)
    ok = False
    for s in sols:
        d1 = abs(np.arctan2(np.sin(s.theta1 - th1), np.cos(s.theta1 - th1)))
        d4 = abs(np.arctan2(np.sin(s.theta4 - th4), np.cos(s.theta4 - th4)))
        if d1 < 1e-6 and d4 < 1e-6:
            ok = True
            st2 = m.forward(s.theta1, s.theta4, assembly_mode=mode)
            fro = np.linalg.norm(st2.R @ st.R.T - np.eye(3), ord="fro")
            assert fro < 1e-8
    assert ok, f"no IK branch matched command; sols={[s.theta1 for s in sols]}"


def test_ik_branches_sorted():
    m = SphericalFiveBar()
    st = m.forward(np.deg2rad(25), np.deg2rad(-20), assembly_mode=+1)
    assert st.reachable
    sols = m.inverse(st.R, assembly_mode=+1)
    assert sols == sorted(sols, key=lambda s: s.theta1)
    for i, s in enumerate(sols):
        assert s.branch == i


def test_unit_axes_preserved():
    m = SphericalFiveBar()
    st = m.forward(0.3, -0.4, assembly_mode=+1)
    assert st.reachable
    for u in (st.u1, st.u2, st.u3, st.u4, st.u5):
        assert np.isclose(np.linalg.norm(u), 1.0)
    assert np.isclose(np.dot(st.u2, st.u3), np.cos(m.params.alpha2), atol=1e-10)
    assert np.isclose(np.dot(st.u3, st.u5), np.cos(m.params.alpha4), atol=1e-10)
    assert np.isclose(np.dot(st.u4, st.u5), np.cos(m.params.alpha3), atol=1e-10)
