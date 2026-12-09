"""Numba-accelerated tip-grid global dexterity (μ_ω / G_ω).

Python ``try_build`` still constructs the mechanism; the tip loop
(tip-IK → nearest-zero → μ_ω) runs under ``@njit``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from spherical_five_bar.manipulability import GlobalDexterityReport, JX_DET_EPS
from spherical_five_bar.mechanism import SphericalFiveBar

Array = np.ndarray


@njit(cache=True)
def _norm3(v: Array) -> float:
    return float(np.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]))


@njit(cache=True)
def _normalize3(v: Array, out: Array) -> bool:
    n = _norm3(v)
    if n < 1e-14:
        out[0] = 0.0
        out[1] = 0.0
        out[2] = 0.0
        return False
    inv = 1.0 / n
    out[0] = v[0] * inv
    out[1] = v[1] * inv
    out[2] = v[2] * inv
    return True


@njit(cache=True)
def _dot3(a: Array, b: Array) -> float:
    return float(a[0] * b[0] + a[1] * b[1] + a[2] * b[2])


@njit(cache=True)
def _cross3(a: Array, b: Array, out: Array) -> None:
    out[0] = a[1] * b[2] - a[2] * b[1]
    out[1] = a[2] * b[0] - a[0] * b[2]
    out[2] = a[0] * b[1] - a[1] * b[0]


@njit(cache=True)
def _project_perp(v: Array, axis: Array, out: Array) -> None:
    d = _dot3(v, axis)
    out[0] = v[0] - d * axis[0]
    out[1] = v[1] - d * axis[1]
    out[2] = v[2] - d * axis[2]


@njit(cache=True)
def _rodrigues(axis: Array, angle: float, v: Array, out: Array) -> None:
    k = np.empty(3)
    if not _normalize3(axis, k):
        out[0] = v[0]
        out[1] = v[1]
        out[2] = v[2]
        return
    c = np.cos(angle)
    s = np.sin(angle)
    kv = _dot3(k, v)
    cx = np.empty(3)
    _cross3(k, v, cx)
    out[0] = v[0] * c + cx[0] * s + k[0] * kv * (1.0 - c)
    out[1] = v[1] * c + cx[1] * s + k[1] * kv * (1.0 - c)
    out[2] = v[2] * c + cx[2] * s + k[2] * kv * (1.0 - c)


@njit(cache=True)
def _ang_dist(a: float, b: float) -> float:
    return abs(np.arctan2(np.sin(a - b), np.cos(a - b)))


@njit(cache=True)
def _solve_a_cos_b_sin(A: float, B: float, C: float, out: Array) -> int:
    eps = 1e-12
    n = 0
    disc = A * A + B * B - C * C
    if disc >= -eps:
        if disc < 0.0:
            disc = 0.0
        root = np.sqrt(disc)
        for sign in (1.0, -1.0):
            y = -B + sign * root
            x = C - A
            if abs(x) < eps and abs(y) < eps:
                continue
            theta = 2.0 * np.arctan2(y, x)
            theta = np.arctan2(np.sin(theta), np.cos(theta))
            dup = False
            for i in range(n):
                if abs(theta - out[i]) < 1e-10:
                    dup = True
                    break
            if (not dup) and n < 2:
                out[n] = theta
                n += 1
    if n == 0 and A * A + B * B > eps:
        R = np.sqrt(A * A + B * B)
        if abs(C) <= R + eps:
            alpha = np.arctan2(B, A)
            acos_arg = -C / R
            if acos_arg < -1.0:
                acos_arg = -1.0
            elif acos_arg > 1.0:
                acos_arg = 1.0
            d = np.arccos(acos_arg)
            for th0 in (alpha + d, alpha - d):
                th = np.arctan2(np.sin(th0), np.cos(th0))
                dup = False
                for i in range(n):
                    if abs(th - out[i]) < 1e-10:
                        dup = True
                        break
                if (not dup) and n < 2:
                    out[n] = th
                    n += 1
    if n == 2 and out[0] > out[1]:
        tmp = out[0]
        out[0] = out[1]
        out[1] = tmp
    return n


@njit(cache=True)
def _solve_u3(
    u2: Array,
    u5: Array,
    alpha2: float,
    alpha4: float,
    assembly_mode: int,
    preferred_perp: Array,
    out_u3: Array,
) -> bool:
    gamma = _dot3(u2, u5)
    denom = 1.0 - gamma * gamma
    ca2 = np.cos(alpha2)
    ca4 = np.cos(alpha4)
    if abs(denom) < 1e-14:
        # Parallel / anti-parallel degenerate case
        if gamma >= 0.0:
            if abs(ca2 - ca4) > 1e-8:
                return False
            ca = ca2
            sa = np.sin(alpha2)
            # preferred_perp, then +y, +x, +z
            refs = np.empty((4, 3))
            refs[0, 0] = preferred_perp[0]
            refs[0, 1] = preferred_perp[1]
            refs[0, 2] = preferred_perp[2]
            refs[1, 0] = 0.0
            refs[1, 1] = 1.0
            refs[1, 2] = 0.0
            refs[2, 0] = 1.0
            refs[2, 1] = 0.0
            refs[2, 2] = 0.0
            refs[3, 0] = 0.0
            refs[3, 1] = 0.0
            refs[3, 2] = 1.0
            perp = np.empty(3)
            found = False
            for i in range(4):
                w = np.empty(3)
                d = _dot3(refs[i], u2)
                w[0] = refs[i, 0] - d * u2[0]
                w[1] = refs[i, 1] - d * u2[1]
                w[2] = refs[i, 2] - d * u2[2]
                if _normalize3(w, perp):
                    found = True
                    break
            if not found:
                return False
            mode = float(assembly_mode)
            tmp = np.empty(3)
            tmp[0] = ca * u2[0] + mode * sa * perp[0]
            tmp[1] = ca * u2[1] + mode * sa * perp[1]
            tmp[2] = ca * u2[2] + mode * sa * perp[2]
            return _normalize3(tmp, out_u3)
        return False

    c1 = (ca2 - gamma * ca4) / denom
    c2 = (ca4 - gamma * ca2) / denom
    rad = 1.0 - (c1 * c1 + c2 * c2 + 2.0 * c1 * c2 * gamma)
    if rad < -1e-12:
        return False
    if rad < 0.0:
        rad = 0.0
    c3 = float(assembly_mode) * np.sqrt(rad / denom)
    cx = np.empty(3)
    _cross3(u2, u5, cx)
    tmp = np.empty(3)
    tmp[0] = c1 * u2[0] + c2 * u5[0] + c3 * cx[0]
    tmp[1] = c1 * u2[1] + c2 * u5[1] + c3 * cx[1]
    tmp[2] = c1 * u2[2] + c2 * u5[2] + c3 * cx[2]
    return _normalize3(tmp, out_u3)


@njit(cache=True)
def _forward_axes(
    u1: Array,
    u4: Array,
    u20: Array,
    u50: Array,
    preferred_perp: Array,
    alpha2: float,
    alpha4: float,
    theta1: float,
    theta4: float,
    assembly_mode: int,
    out_u2: Array,
    out_u3: Array,
    out_u5: Array,
) -> bool:
    _rodrigues(u1, theta1, u20, out_u2)
    _rodrigues(u4, theta4, u50, out_u5)
    u2n = np.empty(3)
    u5n = np.empty(3)
    if not _normalize3(out_u2, u2n):
        return False
    if not _normalize3(out_u5, u5n):
        return False
    out_u2[0] = u2n[0]
    out_u2[1] = u2n[1]
    out_u2[2] = u2n[2]
    out_u5[0] = u5n[0]
    out_u5[1] = u5n[1]
    out_u5[2] = u5n[2]
    return _solve_u3(
        out_u2, out_u5, alpha2, alpha4, assembly_mode, preferred_perp, out_u3
    )


@njit(cache=True)
def _mu_omega_at(
    u1: Array,
    u2: Array,
    u3: Array,
    u4: Array,
    u5: Array,
    alpha3: float,
    det_eps: float,
) -> float:
    # Jx rows
    r1 = np.empty(3)
    r2 = np.empty(3)
    r3 = np.empty(3)
    tmp = np.empty(3)
    _cross3(u3, u2, r1)
    _cross3(u4, u5, r2)
    _cross3(u4, u5, tmp)
    _cross3(u5, tmp, r3)
    Jx = np.empty((3, 3))
    Jx[0, 0] = r1[0]
    Jx[0, 1] = r1[1]
    Jx[0, 2] = r1[2]
    Jx[1, 0] = r2[0]
    Jx[1, 1] = r2[1]
    Jx[1, 2] = r2[2]
    Jx[2, 0] = r3[0]
    Jx[2, 1] = r3[1]
    Jx[2, 2] = r3[2]
    det = (
        Jx[0, 0] * (Jx[1, 1] * Jx[2, 2] - Jx[1, 2] * Jx[2, 1])
        - Jx[0, 1] * (Jx[1, 0] * Jx[2, 2] - Jx[1, 2] * Jx[2, 0])
        + Jx[0, 2] * (Jx[1, 0] * Jx[2, 1] - Jx[1, 1] * Jx[2, 0])
    )
    if abs(det) < det_eps:
        return 0.0
    _cross3(u2, u1, tmp)
    Jq = np.empty((3, 2))
    Jq[0, 0] = _dot3(tmp, u3)
    Jq[0, 1] = 0.0
    Jq[1, 0] = 0.0
    Jq[1, 1] = 0.0
    Jq[2, 0] = 0.0
    s2 = np.sin(alpha3)
    Jq[2, 1] = s2 * s2
    # J = Jx^{-1} Jq via solve
    J = np.linalg.solve(Jx, Jq)
    # SVD of 3x2
    _U, s, _Vt = np.linalg.svd(J, full_matrices=False)
    # keep positive singular values
    n_s = 0
    s1 = 0.0
    s2v = 0.0
    for i in range(s.shape[0]):
        if s[i] > 1e-15:
            if n_s == 0:
                s1 = s[i]
            elif n_s == 1:
                s2v = s[i]
            n_s += 1
    if n_s < 2 or s2v <= 1e-15:
        return 0.0
    kappa = s1 / s2v
    if (not np.isfinite(kappa)) or kappa <= 0.0:
        return 0.0
    return 1.0 / kappa


@njit(cache=True)
def _global_dexterity_kernel(
    u1: Array,
    u4: Array,
    u20: Array,
    u50: Array,
    preferred_perp: Array,
    alpha2: float,
    alpha3: float,
    alpha4: float,
    tips: Array,
    assembly_mode: int,
    det_eps: float,
    align_tol: float,
) -> Array:
    """Return [G, N, n_reachable, n_zero_mu, mu_min]."""
    n_tips = tips.shape[0]
    out = np.empty(5)
    if n_tips == 0:
        out[0] = np.nan
        out[1] = 0.0
        out[2] = 0.0
        out[3] = 0.0
        out[4] = np.nan
        return out

    sum_mu = 0.0
    n_reach = 0
    n_zero = 0
    mu_min = np.inf
    has_reach = False

    th1s = np.empty(2)
    th4s = np.empty(2)
    sol_th1 = np.empty(4)
    sol_th4 = np.empty(4)
    u2 = np.empty(3)
    u3 = np.empty(3)
    u5 = np.empty(3)
    t = np.empty(3)
    perp_u20 = np.empty(3)
    perp_u50 = np.empty(3)
    cross_tmp = np.empty(3)

    for i in range(n_tips):
        t[0] = tips[i, 0]
        t[1] = tips[i, 1]
        t[2] = tips[i, 2]
        tn = np.empty(3)
        if not _normalize3(t, tn):
            sum_mu += 0.0
            n_zero += 1
            continue
        t[0] = tn[0]
        t[1] = tn[1]
        t[2] = tn[2]

        _project_perp(u20, u1, perp_u20)
        _cross3(u1, u20, cross_tmp)
        A1 = _dot3(perp_u20, t)
        B1 = _dot3(cross_tmp, t)
        C1 = _dot3(u1, u20) * _dot3(u1, t) - np.cos(alpha2)
        n1 = _solve_a_cos_b_sin(A1, B1, C1, th1s)

        _project_perp(u50, u4, perp_u50)
        _cross3(u4, u50, cross_tmp)
        A4 = _dot3(perp_u50, t)
        B4 = _dot3(cross_tmp, t)
        C4 = _dot3(u4, u50) * _dot3(u4, t) - np.cos(alpha4)
        n4 = _solve_a_cos_b_sin(A4, B4, C4, th4s)

        n_sol = 0
        for a in range(n1):
            for b in range(n4):
                ok = _forward_axes(
                    u1,
                    u4,
                    u20,
                    u50,
                    preferred_perp,
                    alpha2,
                    alpha4,
                    th1s[a],
                    th4s[b],
                    assembly_mode,
                    u2,
                    u3,
                    u5,
                )
                if not ok:
                    continue
                if _dot3(u3, t) >= 1.0 - align_tol:
                    # dedup near-identical joints
                    dup = False
                    for k in range(n_sol):
                        d1 = _ang_dist(th1s[a], sol_th1[k])
                        d4 = _ang_dist(th4s[b], sol_th4[k])
                        if d1 < 1e-8 and d4 < 1e-8:
                            dup = True
                            break
                    if (not dup) and n_sol < 4:
                        sol_th1[n_sol] = th1s[a]
                        sol_th4[n_sol] = th4s[b]
                        n_sol += 1

        if n_sol == 0:
            sum_mu += 0.0
            n_zero += 1
            continue

        # nearest to (0,0)
        best = 0
        best_d = _ang_dist(sol_th1[0], 0.0) + _ang_dist(sol_th4[0], 0.0)
        for k in range(1, n_sol):
            d = _ang_dist(sol_th1[k], 0.0) + _ang_dist(sol_th4[k], 0.0)
            if d < best_d:
                best_d = d
                best = k

        ok = _forward_axes(
            u1,
            u4,
            u20,
            u50,
            preferred_perp,
            alpha2,
            alpha4,
            sol_th1[best],
            sol_th4[best],
            assembly_mode,
            u2,
            u3,
            u5,
        )
        if not ok:
            sum_mu += 0.0
            n_zero += 1
            continue

        mu = _mu_omega_at(u1, u2, u3, u4, u5, alpha3, det_eps)
        n_reach += 1
        sum_mu += mu
        if mu <= 0.0:
            n_zero += 1
        if (not has_reach) or mu < mu_min:
            mu_min = mu
            has_reach = True

    out[0] = sum_mu / float(n_tips)
    out[1] = float(n_tips)
    out[2] = float(n_reach)
    out[3] = float(n_zero)
    out[4] = mu_min if has_reach else np.nan
    return out


def global_dexterity_omega_fast(
    mech: SphericalFiveBar,
    tips: Array,
    assembly_mode: int = +1,
    det_eps: float = JX_DET_EPS,
    align_tol: float = 1e-5,
) -> GlobalDexterityReport:
    """Same report as ``global_dexterity_omega``, tip loop under Numba."""
    tips_arr = np.ascontiguousarray(np.asarray(tips, dtype=np.float64).reshape(-1, 3))
    n14 = mech.n14_zero
    if n14 is None:
        preferred = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        preferred = np.ascontiguousarray(np.asarray(n14, dtype=np.float64).reshape(3))
    stats = _global_dexterity_kernel(
        np.ascontiguousarray(np.asarray(mech.u1, dtype=np.float64).reshape(3)),
        np.ascontiguousarray(np.asarray(mech.u4, dtype=np.float64).reshape(3)),
        np.ascontiguousarray(np.asarray(mech.u20, dtype=np.float64).reshape(3)),
        np.ascontiguousarray(np.asarray(mech.u50, dtype=np.float64).reshape(3)),
        preferred,
        float(mech.params.alpha2),
        float(mech.params.alpha3),
        float(mech.params.alpha4),
        tips_arr,
        int(assembly_mode),
        float(det_eps),
        float(align_tol),
    )
    return GlobalDexterityReport(
        G=float(stats[0]),
        N=int(stats[1]),
        n_reachable=int(stats[2]),
        n_zero_mu=int(stats[3]),
        assembly_mode=int(assembly_mode),
        mu_min=float(stats[4]),
    )


@dataclass(frozen=True)
class FastEvalResult:
    G: float
    mu_min: float
    N: int
    n_reachable: int
    reach_pct: float
    status: str


def evaluate_design_deg(
    alpha1_deg: float,
    alpha2_deg: float,
    alpha3_deg: float,
    alpha4_deg: float,
    beta_deg: float,
    task_phi_deg: float,
    task_psi_deg: float,
    *,
    half_deg: float = 35.0,
    d_gamma_deg: float = 1.0,
    d_lambda_deg: float = 5.0,
    assembly_mode: int = +1,
) -> FastEvalResult:
    """Build mechanism + task cone and return Numba G_ω metrics."""
    from spherical_five_bar.geometry import spherical_to_tip
    from spherical_five_bar.params import params_from_degrees, try_build
    from spherical_five_bar.workspace import task_cone_grid

    params = params_from_degrees(
        alpha1_deg, alpha2_deg, alpha3_deg, alpha4_deg, beta_deg, clip=True
    )
    u6 = spherical_to_tip(np.deg2rad(task_phi_deg), np.deg2rad(task_psi_deg))
    base_axis = u6 if abs(params.beta) < 1e-12 else None
    mech, err = try_build(params, base_axis=base_axis)
    if mech is None:
        return FastEvalResult(
            G=-1.0,
            mu_min=float("nan"),
            N=0,
            n_reachable=0,
            reach_pct=0.0,
            status=f"build_fail:{err}",
        )
    tips = task_cone_grid(
        u6,
        np.deg2rad(half_deg),
        d_gamma_deg=d_gamma_deg,
        d_lambda_deg=d_lambda_deg,
    )
    if tips.shape[0] == 0:
        return FastEvalResult(
            G=-1.0,
            mu_min=float("nan"),
            N=0,
            n_reachable=0,
            reach_pct=0.0,
            status="empty_grid",
        )
    report = global_dexterity_omega_fast(mech, tips, assembly_mode=assembly_mode)
    n_tot = int(report.N)
    n_reach = int(report.n_reachable)
    reach_pct = 100.0 * n_reach / n_tot if n_tot > 0 else 0.0
    g = float(report.G) if report.valid else -1.0
    return FastEvalResult(
        G=g,
        mu_min=float(report.mu_min),
        N=n_tot,
        n_reachable=n_reach,
        reach_pct=float(reach_pct),
        status="ok",
    )
