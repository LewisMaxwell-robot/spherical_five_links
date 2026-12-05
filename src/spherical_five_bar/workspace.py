"""Task workspace: cone about u6 ∩ sphere, grid sampling, tip reachability check."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from spherical_five_bar.geometry import normalize
from spherical_five_bar.mechanism import SphericalFiveBar

Array = np.ndarray

TASK_CONE_HALF_ANGLE_DEG = 35.0


def base_bisector_axis(u1: Array, u4: Array) -> Array:
    """u6 = normalize(u1 + u4): chord midpoint of tips → center."""
    u1 = np.asarray(u1, dtype=float).reshape(3)
    u4 = np.asarray(u4, dtype=float).reshape(3)
    s = u1 + u4
    if np.linalg.norm(s) < 1e-14:
        raise ValueError("u1 and u4 are antipodal; bisector undefined")
    return normalize(s)


def _frame_about_u6(u6: Array) -> tuple[Array, Array, Array]:
    u6 = normalize(u6)
    if abs(u6[2]) < 0.9:
        a = np.array([0.0, 0.0, 1.0])
    else:
        a = np.array([1.0, 0.0, 0.0])
    e1 = normalize(np.cross(a, u6))
    e2 = np.cross(u6, e1)
    return u6, e1, e2


def task_cone_small_circle(
    u6: Array,
    half_angle_rad: float | None = None,
    n: int = 96,
) -> tuple[Array, Array, Array]:
    """
    Intersection of cone (axis u6, half-angle) with unit sphere: a small circle.

    Returns x,y,z sample arrays of the closed curve on +u6 side.
    """
    if half_angle_rad is None:
        half_angle_rad = np.deg2rad(TASK_CONE_HALF_ANGLE_DEG)
    u6, e1, e2 = _frame_about_u6(u6)
    ca, sa = np.cos(half_angle_rad), np.sin(half_angle_rad)
    theta = np.linspace(0.0, 2.0 * np.pi, n)
    pts = (
        ca * u6
        + sa * (np.cos(theta)[:, None] * e1 + np.sin(theta)[:, None] * e2)
    )
    return pts[:, 0], pts[:, 1], pts[:, 2]


def task_cone_grid(
    u6: Array,
    half_angle_rad: float,
    d_gamma_deg: float = 5.0,
    d_lambda_deg: float = 10.0,
) -> Array:
    """
    Local (λ, γ) grid on the spherical cap about u6.

    γ ∈ [0, half_angle], λ ∈ [0, 2π). Returns (N, 3) unit vectors.
    """
    u6, e1, e2 = _frame_about_u6(u6)
    half_angle_rad = float(half_angle_rad)
    d_g = np.deg2rad(max(float(d_gamma_deg), 0.1))
    d_l = np.deg2rad(max(float(d_lambda_deg), 0.1))

    gammas = list(np.arange(0.0, half_angle_rad + 1e-12, d_g))
    if not gammas or gammas[-1] < half_angle_rad - 1e-10:
        gammas.append(half_angle_rad)

    lambdas = np.arange(0.0, 2.0 * np.pi, d_l)
    pts: list[Array] = []
    for g in gammas:
        if g < 1e-14:
            pts.append(u6.copy())
            continue
        cg, sg = np.cos(g), np.sin(g)
        for lam in lambdas:
            t = cg * u6 + sg * (np.cos(lam) * e1 + np.sin(lam) * e2)
            pts.append(normalize(t))
    return np.asarray(pts, dtype=float)


@dataclass(frozen=True)
class TipReachabilityReport:
    total: int
    n_ok: int
    n_fail: int
    ok_points: Array  # (n_ok, 3)
    fail_points: Array  # (n_fail, 3)
    modes: tuple[int, ...]

    @property
    def all_reachable(self) -> bool:
        return self.n_fail == 0 and self.total > 0


def tip_is_reachable(
    mech: SphericalFiveBar,
    tip: Array,
    assembly_modes: tuple[int, ...] = (+1,),
    align_tol: float = 1e-5,
) -> bool:
    """True if tip-IK finds a solution for any mode in ``assembly_modes``."""
    t = normalize(tip)
    for mode in assembly_modes:
        if mech.inverse_from_tip(t, assembly_mode=int(mode), align_tol=align_tol):
            return True
    return False


def verify_tip_reachability(
    mech: SphericalFiveBar,
    tips: Array,
    assembly_modes: tuple[int, ...] = (+1,),
    align_tol: float = 1e-5,
) -> TipReachabilityReport:
    """
    For each tip direction, succeed if inverse_from_tip finds a solution
    for any mode in ``assembly_modes``.
    """
    tips = np.asarray(tips, dtype=float).reshape(-1, 3)
    modes = tuple(int(m) for m in assembly_modes)
    ok_list: list[Array] = []
    fail_list: list[Array] = []
    for t in tips:
        t = normalize(t)
        if tip_is_reachable(mech, t, modes, align_tol=align_tol):
            ok_list.append(t)
        else:
            fail_list.append(t)
    ok = np.asarray(ok_list, dtype=float).reshape(-1, 3) if ok_list else np.zeros((0, 3))
    fail = (
        np.asarray(fail_list, dtype=float).reshape(-1, 3)
        if fail_list
        else np.zeros((0, 3))
    )
    return TipReachabilityReport(
        total=int(tips.shape[0]),
        n_ok=int(ok.shape[0]),
        n_fail=int(fail.shape[0]),
        ok_points=ok,
        fail_points=fail,
        modes=modes,
    )
