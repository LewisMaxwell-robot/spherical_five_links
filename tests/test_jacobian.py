"""Jacobian shape and singularity metrics at home."""

import numpy as np

from spherical_five_bar import SphericalFiveBar


def test_jacobian_shapes_at_home():
    m = SphericalFiveBar()
    st = m.forward(0.0, 0.0)
    Jx, Jq = m.jacobians_at(st)
    assert Jx.shape == (3, 3)
    assert Jq.shape == (3, 2)
    assert np.isfinite(Jx).all()
    assert np.isfinite(Jq).all()
    # Structural row: (u4×u5)·ω = 0 → RHS column for that row is zero
    assert np.allclose(Jq[1, :], 0.0)
    # θ̇4 column last row = sin² α3
    assert np.isclose(Jq[2, 1], np.sin(m.params.alpha3) ** 2)


def test_home_not_input_singular():
    m = SphericalFiveBar()
    st = m.forward(0.0, 0.0)
    assert st.reachable
    assert not st.singularity.input_singular
    assert st.singularity.tau > 1e-3
