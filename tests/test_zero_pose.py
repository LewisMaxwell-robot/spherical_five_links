"""Zero-pose consistency checks."""

import numpy as np

from spherical_five_bar import SphericalFiveBar


def test_zero_pose_angles():
    m = SphericalFiveBar()
    p = m.params
    assert np.isclose(np.dot(m.u1, m.u4), np.cos(p.beta))
    assert np.isclose(np.dot(m.u1, m.u20), np.cos(p.alpha1))
    assert np.isclose(np.dot(m.u4, m.u50), np.cos(p.alpha3))
    assert np.isclose(np.dot(m.u20, m.u30), np.cos(p.alpha2))
    assert np.isclose(np.dot(m.u30, m.u50), np.cos(p.alpha4))


def test_forward_at_zero():
    m = SphericalFiveBar()
    st = m.forward(0.0, 0.0, assembly_mode=+1)
    assert st.reachable
    assert np.allclose(st.u2, m.u20, atol=1e-12)
    assert np.allclose(st.u5, m.u50, atol=1e-12)
    assert np.allclose(st.u3, m.u30, atol=1e-12)
    assert np.allclose(st.R, np.eye(3), atol=1e-10)
    assert abs(st.theta2) < 1e-10
    assert abs(st.theta5) < 1e-10


def test_E0_orthonormal():
    m = SphericalFiveBar()
    assert np.allclose(m.E0.T @ m.E0, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(m.E0), 1.0)
