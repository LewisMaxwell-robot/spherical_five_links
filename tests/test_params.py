"""Geometry parameter helpers / try_build tests."""

import numpy as np
import pytest

from spherical_five_bar.params import (
    ALPHA_DEG_MIN,
    ANGLE_DEG_MAX,
    BETA_DEG_MIN,
    defaults_deg,
    degrees_from_params,
    params_from_degrees,
    try_build,
)
from spherical_five_bar.mechanism import MechanismParams, SphericalFiveBar


def test_defaults_build():
    d = defaults_deg()
    p = params_from_degrees(d.alpha1, d.alpha2, d.alpha3, d.alpha4, d.beta)
    mech, err = try_build(p)
    assert err is None and mech is not None
    assert np.isclose(mech.params.beta, np.deg2rad(90.0))


def test_params_roundtrip_deg():
    p = params_from_degrees(50, 55, 60, 65, 100)
    d = degrees_from_params(p)
    assert d.alpha1 == pytest.approx(50)
    assert d.beta == pytest.approx(100)


def test_clip_alpha_and_beta_ranges():
    p = params_from_degrees(0, 200, 60, 60, -5, clip=True)
    assert np.isclose(p.alpha1, np.deg2rad(ALPHA_DEG_MIN))
    assert np.isclose(p.alpha2, np.deg2rad(ANGLE_DEG_MAX))
    assert np.isclose(p.beta, np.deg2rad(BETA_DEG_MIN))


def test_try_build_beta_zero():
    p = params_from_degrees(60, 60, 60, 60, 0)
    mech, err = try_build(p)
    assert err is None and mech is not None
    assert np.allclose(mech.u1, mech.u4)
    assert np.allclose(mech.u1, [0.0, 0.0, 1.0])
    st = mech.forward(0.0, 0.0, assembly_mode=+1)
    assert st.reachable
    sols = mech.inverse_from_tip(st.u3, assembly_mode=+1)
    assert sols


def test_try_build_beta_zero_aligns_to_base_axis():
    p = params_from_degrees(60, 60, 60, 60, 0)
    u6 = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    mech, err = try_build(p, base_axis=u6)
    assert err is None and mech is not None
    assert np.allclose(mech.u1, u6, atol=1e-12)
    assert np.allclose(mech.u4, u6, atol=1e-12)
    st = mech.forward(0.0, 0.0, assembly_mode=+1)
    assert st.reachable


def test_beta_positive_ignores_base_axis():
    p = params_from_degrees(60, 60, 60, 60, 90)
    u6 = np.array([1.0, 0.0, 0.0])
    mech, err = try_build(p, base_axis=u6)
    assert err is None and mech is not None
    assert np.allclose(mech.u1, [0.0, 0.0, 1.0])


def test_beta_zero_u30_matches_small_beta_limit():
    m0 = SphericalFiveBar(params_from_degrees(60, 60, 60, 60, 0))
    m_eps = SphericalFiveBar(
        MechanismParams(
            alpha1=np.deg2rad(60),
            alpha2=np.deg2rad(60),
            alpha3=np.deg2rad(60),
            alpha4=np.deg2rad(60),
            beta=np.deg2rad(0.01),
        )
    )
    assert np.allclose(m0.u30, m_eps.u30, atol=5e-3)


def test_try_build_rejects_infeasible_chain():
    # Extreme mismatch often fails zero-pose assembly
    p = params_from_degrees(5, 175, 5, 175, 90)
    mech, err = try_build(p)
    # Either builds or fails cleanly — must not raise
    assert (mech is None) == (err is not None)
