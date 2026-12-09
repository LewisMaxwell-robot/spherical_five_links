"""Reduced Jacobian, tip linear-velocity manipulability, and tangent ellipse."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from spherical_five_bar.geometry import hat, normalize
from spherical_five_bar.mechanism import IKSolution, MechanismState, SphericalFiveBar
from spherical_five_bar.singularity import jacobians

Array = np.ndarray

JX_DET_EPS = 1e-8
R_VIS_TANGENT = 0.35


def _ang_dist(a: float, b: float) -> float:
    return float(abs(np.arctan2(np.sin(a - b), np.cos(a - b))))


def condition_index_omega(kappa_omega: float) -> float:
    """Angular condition index μ_ω = 1/κ_ω ∈ [0, 1]; invalid/inf → 0."""
    k = float(kappa_omega)
    if not np.isfinite(k) or k <= 0.0:
        return 0.0
    return float(1.0 / k)


def pick_solution_nearest_zero(sols: list[IKSolution]) -> IKSolution | None:
    """Among tip-IK solutions, pick the one closest to (θ1,θ4)=(0,0)."""
    if not sols:
        return None
    return min(
        sols,
        key=lambda s: _ang_dist(s.theta1, 0.0) + _ang_dist(s.theta4, 0.0),
    )


@dataclass(frozen=True)
class GlobalDexterityReport:
    """G_ω = mean(μ_ω) over the full tip grid (unreachable → μ=0).

    mu_min = min(μ_ω) over reachable tips only (NaN if none reachable).
    """

    G: float  # NaN if N == 0 (empty grid)
    N: int  # grid size (denominator)
    n_reachable: int
    n_zero_mu: int  # tips with μ_ω == 0 (incl. unreachable / singular)
    assembly_mode: int
    mu_min: float = float("nan")  # min μ_ω on reachable tips only

    @property
    def valid(self) -> bool:
        return self.N > 0 and np.isfinite(self.G)


def angular_condition_index_at_state(
    mech: SphericalFiveBar,
    state: MechanismState,
    det_eps: float = JX_DET_EPS,
) -> float:
    """μ_ω at a configuration; 0 if unreachable / J invalid / singular."""
    an = analyze_state(mech, state, det_eps=det_eps)
    if an is None or not an.valid:
        return 0.0
    return condition_index_omega(an.kappa_omega)


def global_dexterity_omega(
    mech: SphericalFiveBar,
    tips: Array,
    assembly_mode: int = +1,
    det_eps: float = JX_DET_EPS,
) -> GlobalDexterityReport:
    """
    Global dexterity on a discrete tip set.

    For each tip: if tip-IK fails under ``assembly_mode``, contribute μ=0;
    else pick the solution nearest joint zero and use μ_ω = σ2/σ1 of J
    (invalid/singular → 0). Average over **all** grid tips.

    Also reports ``mu_min`` = minimum μ_ω among reachable tips only
    (unreachable tips excluded; NaN if none reachable).
    """
    tips = np.asarray(tips, dtype=float).reshape(-1, 3)
    mode = int(assembly_mode)
    total = int(tips.shape[0])
    mus: list[float] = []
    reachable_mus: list[float] = []
    n_zero = 0
    n_reachable = 0
    for t in tips:
        sols = mech.inverse_from_tip(t, assembly_mode=mode)
        sol = pick_solution_nearest_zero(sols)
        if sol is None:
            mus.append(0.0)
            n_zero += 1
            continue
        st = mech.forward(sol.theta1, sol.theta4, assembly_mode=mode)
        if not st.reachable:
            mus.append(0.0)
            n_zero += 1
            continue
        n_reachable += 1
        mu = angular_condition_index_at_state(mech, st, det_eps=det_eps)
        if mu <= 0.0:
            n_zero += 1
        mus.append(mu)
        reachable_mus.append(mu)
    g = float(np.mean(mus)) if total else float("nan")
    mu_min = float(np.min(reachable_mus)) if reachable_mus else float("nan")
    return GlobalDexterityReport(
        G=g,
        N=total,
        n_reachable=n_reachable,
        n_zero_mu=n_zero,
        assembly_mode=mode,
        mu_min=mu_min,
    )


@dataclass(frozen=True)
class ManipulabilityAnalysis:
    Jx: Array
    Jq: Array
    J: Array | None
    det_Jx: float
    valid: bool
    # Tip point on unit sphere (e1) and linear-velocity map v = Jv q_dot
    p: Array | None
    Jv: Array | None
    sigma: tuple[float, ...]  # singular values of Jv (primary display)
    w: float
    kappa: float
    U: Array | None  # left singular vectors of Jv
    # Angular map w_ang = J q_dot (secondary reference)
    sigma_omega: tuple[float, ...]
    w_omega: float
    kappa_omega: float


def reduced_jacobian(
    Jx: Array, Jq: Array, det_eps: float = JX_DET_EPS
) -> Array | None:
    """J = Jx^{-1} Jq if Jx is well-conditioned enough; else None."""
    Jx = np.asarray(Jx, dtype=float).reshape(3, 3)
    Jq = np.asarray(Jq, dtype=float).reshape(3, 2)
    det = float(np.linalg.det(Jx))
    if abs(det) < det_eps:
        return None
    try:
        return np.linalg.solve(Jx, Jq)
    except np.linalg.LinAlgError:
        return None


def linear_velocity_jacobian(J: Array, p: Array) -> Array:
    """Jv such that v = w × p = Jv q_dot, with w = J q_dot."""
    p = normalize(p)
    J = np.asarray(J, dtype=float).reshape(3, 2)
    # v = -p × w = -hat(p) @ w
    return -hat(p) @ J


def _svd_metrics(M: Array) -> tuple[tuple[float, ...], float, float, Array]:
    U, s, _Vt = np.linalg.svd(M, full_matrices=True)
    s = s[s > 1e-15]
    sigma = tuple(float(x) for x in s)
    if len(sigma) >= 2:
        w = float(sigma[0] * sigma[1])
        kappa = float(sigma[0] / sigma[1]) if sigma[1] > 1e-15 else float("inf")
    elif len(sigma) == 1:
        w = 0.0
        kappa = float("inf")
    else:
        w = 0.0
        kappa = float("inf")
    return sigma, w, kappa, U


def analyze_jacobian(
    Jx: Array,
    Jq: Array,
    tip: Array | None = None,
    det_eps: float = JX_DET_EPS,
) -> ManipulabilityAnalysis:
    Jx = np.asarray(Jx, dtype=float).reshape(3, 3)
    Jq = np.asarray(Jq, dtype=float).reshape(3, 2)
    det_Jx = float(np.linalg.det(Jx))
    J = reduced_jacobian(Jx, Jq, det_eps=det_eps)
    if J is None:
        return ManipulabilityAnalysis(
            Jx=Jx,
            Jq=Jq,
            J=None,
            det_Jx=det_Jx,
            valid=False,
            p=None,
            Jv=None,
            sigma=(),
            w=0.0,
            kappa=float("inf"),
            U=None,
            sigma_omega=(),
            w_omega=0.0,
            kappa_omega=float("inf"),
        )

    sigma_w, w_w, kappa_w, _Uw = _svd_metrics(J)

    if tip is None:
        return ManipulabilityAnalysis(
            Jx=Jx,
            Jq=Jq,
            J=J,
            det_Jx=det_Jx,
            valid=True,
            p=None,
            Jv=None,
            sigma=sigma_w,
            w=w_w,
            kappa=kappa_w,
            U=None,
            sigma_omega=sigma_w,
            w_omega=w_w,
            kappa_omega=kappa_w,
        )

    p = normalize(tip)
    Jv = linear_velocity_jacobian(J, p)
    sigma, w, kappa, U = _svd_metrics(Jv)
    return ManipulabilityAnalysis(
        Jx=Jx,
        Jq=Jq,
        J=J,
        det_Jx=det_Jx,
        valid=True,
        p=p,
        Jv=Jv,
        sigma=sigma,
        w=w,
        kappa=kappa,
        U=U,
        sigma_omega=sigma_w,
        w_omega=w_w,
        kappa_omega=kappa_w,
    )


def analyze_state(
    mech: SphericalFiveBar,
    state: MechanismState,
    det_eps: float = JX_DET_EPS,
) -> ManipulabilityAnalysis | None:
    """Manipulability at tip e1 (= u3) on the unit sphere."""
    if not state.reachable or not np.all(np.isfinite(state.u3)):
        return None
    Jx, Jq = jacobians(
        state.u1, state.u2, state.u3, state.u4, state.u5, mech.params.alpha3
    )
    return analyze_jacobian(Jx, Jq, tip=state.u3, det_eps=det_eps)


def _ellipse_semi_axes(
    U: Array,
    sigma: tuple[float, ...],
    r_vis: float = R_VIS_TANGENT,
) -> tuple[Array, Array, float, float] | None:
    if U is None or len(sigma) < 1:
        return None
    U = np.asarray(U, dtype=float).reshape(3, 3)
    s1 = float(sigma[0])
    s2 = float(sigma[1]) if len(sigma) >= 2 else 0.0
    s_ref = max(s1, 1e-6)
    a = r_vis * (s1 / s_ref)
    b = r_vis * (s2 / s_ref)
    return U[:, 0].copy(), U[:, 1].copy(), a, b


def ellipsoid_mesh(
    U: Array,
    sigma: tuple[float, ...],
    r_vis: float = R_VIS_TANGENT,
    n_theta: int = 24,
    n_radial: int = 8,
    center: Array | None = None,
) -> tuple[Array, Array, Array] | None:
    """Filled disk mesh in the u1–u2 plane, optionally centered at ``center``."""
    axes = _ellipse_semi_axes(U, sigma, r_vis=r_vis)
    if axes is None:
        return None
    u1, u2, a, b = axes
    c = np.zeros(3) if center is None else np.asarray(center, dtype=float).reshape(3)
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta)
    rho = np.linspace(0.0, 1.0, n_radial)
    Th, Rh = np.meshgrid(theta, rho)
    cx = a * np.cos(Th)
    cy = b * np.sin(Th)
    x = c[0] + Rh * (cx * u1[0] + cy * u2[0])
    y = c[1] + Rh * (cx * u1[1] + cy * u2[1])
    z = c[2] + Rh * (cx * u1[2] + cy * u2[2])
    return x, y, z


def ellipsoid_boundary(
    U: Array,
    sigma: tuple[float, ...],
    r_vis: float = R_VIS_TANGENT,
    n_theta: int = 64,
    center: Array | None = None,
) -> tuple[Array, Array, Array] | None:
    """Ellipse rim in the σ1–σ2 plane, centered at ``center`` (default origin)."""
    axes = _ellipse_semi_axes(U, sigma, r_vis=r_vis)
    if axes is None:
        return None
    u1, u2, a, b = axes
    c = np.zeros(3) if center is None else np.asarray(center, dtype=float).reshape(3)
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta)
    pts = c + (a * np.cos(theta))[:, None] * u1 + (b * np.sin(theta))[:, None] * u2
    return pts[:, 0], pts[:, 1], pts[:, 2]


def principal_axes(
    U: Array,
    sigma: tuple[float, ...],
    r_vis: float = R_VIS_TANGENT,
) -> list[tuple[Array, float]]:
    """Return [(direction_unit, display_half_length), ...] for σ1,σ2."""
    axes = _ellipse_semi_axes(U, sigma, r_vis=r_vis)
    if axes is None:
        return []
    u1, u2, a, b = axes
    out: list[tuple[Array, float]] = [(u1, a)]
    if len(sigma) >= 2:
        out.append((u2, b))
    return out


def format_matrix(M: Array | None, prec: int = 4) -> str:
    if M is None:
        return "  (不可用 / Jx 近奇异)"
    M = np.asarray(M, dtype=float)
    rows = []
    for row in M:
        rows.append("  " + "  ".join(f"{v:+.{prec}e}" for v in row))
    return "\n".join(rows)
