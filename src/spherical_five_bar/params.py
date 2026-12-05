"""Mechanism link-angle parameters: UI degrees, validation, try-build."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from spherical_five_bar.mechanism import MechanismParams, SphericalFiveBar

ALPHA_DEG_MIN = 5.0
BETA_DEG_MIN = 0.0
ANGLE_DEG_MAX = 175.0
ANGLE_DEG_STEP = 1.0
# Backward-compatible alias (alphas)
ANGLE_DEG_MIN = ALPHA_DEG_MIN


@dataclass(frozen=True)
class DegreesParams:
    alpha1: float
    alpha2: float
    alpha3: float
    alpha4: float
    beta: float

    def as_dict(self) -> dict[str, float]:
        return {
            "alpha1": float(self.alpha1),
            "alpha2": float(self.alpha2),
            "alpha3": float(self.alpha3),
            "alpha4": float(self.alpha4),
            "beta": float(self.beta),
        }


def defaults_deg() -> DegreesParams:
    return DegreesParams(60.0, 60.0, 60.0, 60.0, 90.0)


def clip_alpha_deg(value: float) -> float:
    return float(np.clip(float(value), ALPHA_DEG_MIN, ANGLE_DEG_MAX))


def clip_beta_deg(value: float) -> float:
    return float(np.clip(float(value), BETA_DEG_MIN, ANGLE_DEG_MAX))


def clip_deg(value: float) -> float:
    """Clip an α-type angle (not β)."""
    return clip_alpha_deg(value)


def params_from_degrees(
    alpha1: float,
    alpha2: float,
    alpha3: float,
    alpha4: float,
    beta: float,
    *,
    clip: bool = True,
) -> MechanismParams:
    """Build radian MechanismParams from degree inputs."""
    if clip:
        a1 = clip_alpha_deg(alpha1)
        a2 = clip_alpha_deg(alpha2)
        a3 = clip_alpha_deg(alpha3)
        a4 = clip_alpha_deg(alpha4)
        b = clip_beta_deg(beta)
    else:
        a1, a2, a3, a4, b = (
            float(alpha1),
            float(alpha2),
            float(alpha3),
            float(alpha4),
            float(beta),
        )
        for name, v, lo in (
            ("alpha1", a1, ALPHA_DEG_MIN),
            ("alpha2", a2, ALPHA_DEG_MIN),
            ("alpha3", a3, ALPHA_DEG_MIN),
            ("alpha4", a4, ALPHA_DEG_MIN),
            ("beta", b, BETA_DEG_MIN),
        ):
            if not (lo <= v <= ANGLE_DEG_MAX):
                raise ValueError(
                    f"{name}={v}° outside [{lo}, {ANGLE_DEG_MAX}]°"
                )
    return MechanismParams(
        alpha1=np.deg2rad(a1),
        alpha2=np.deg2rad(a2),
        alpha3=np.deg2rad(a3),
        alpha4=np.deg2rad(a4),
        beta=np.deg2rad(b),
    )


def degrees_from_params(params: MechanismParams) -> DegreesParams:
    return DegreesParams(
        alpha1=float(np.rad2deg(params.alpha1)),
        alpha2=float(np.rad2deg(params.alpha2)),
        alpha3=float(np.rad2deg(params.alpha3)),
        alpha4=float(np.rad2deg(params.alpha4)),
        beta=float(np.rad2deg(params.beta)),
    )


def format_params_deg(params: MechanismParams, *, applied: bool = True) -> str:
    d = degrees_from_params(params)
    prefix = "当前几何" if applied else "几何"
    return (
        f"{prefix}: α1={d.alpha1:.0f}°  α2={d.alpha2:.0f}°  "
        f"α3={d.alpha3:.0f}°  α4={d.alpha4:.0f}°  β={d.beta:.0f}°"
    )


def try_build(
    params: MechanismParams,
    base_axis: np.ndarray | None = None,
) -> tuple[SphericalFiveBar | None, str | None]:
    """
    Attempt to construct a mechanism.

    ``base_axis`` is used only when |β|≈0 (coincident bases u1=u4).

    Returns (mech, None) on success, or (None, error_message) on failure.
    """
    try:
        return SphericalFiveBar(params, base_axis=base_axis), None
    except ValueError as exc:
        return None, str(exc)
    except Exception as exc:  # noqa: BLE001 — surface any build failure to UI
        return None, f"{type(exc).__name__}: {exc}"
