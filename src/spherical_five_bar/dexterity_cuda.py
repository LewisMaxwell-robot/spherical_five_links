"""CUDA tip-grid G_ω: one GPU thread per (design, tip)."""

from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np

from spherical_five_bar.cuda_env import configure_cuda_runtime, cuda_is_usable
from spherical_five_bar.dexterity_fast import FastEvalResult
from spherical_five_bar.manipulability import GlobalDexterityReport, JX_DET_EPS
from spherical_five_bar.mechanism import SphericalFiveBar

configure_cuda_runtime()
from numba import cuda  # noqa: E402
from numba.types import float64, int32  # noqa: E402

Array = np.ndarray
_SWEEP_TPB = 256


@cuda.jit(device=True, inline=True)
def _n3(x, y, z):
    return math.sqrt(x * x + y * y + z * z)


@cuda.jit(device=True, inline=True)
def _d3(ax, ay, az, bx, by, bz):
    return ax * bx + ay * by + az * bz


@cuda.jit(device=True, inline=True)
def _ang_dist(a, b):
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


@cuda.jit(device=True)
def _solve_trig(A, B, C, out0, out1):
    """Write up to 2 solutions into out0/out1; return count. Dummy out arrays of 1."""
    eps = 1e-12
    n = 0
    t0 = 0.0
    t1 = 0.0
    disc = A * A + B * B - C * C
    if disc >= -eps:
        if disc < 0.0:
            disc = 0.0
        root = math.sqrt(disc)
        for sign in (1.0, -1.0):
            y = -B + sign * root
            x = C - A
            if abs(x) < eps and abs(y) < eps:
                continue
            theta = 2.0 * math.atan2(y, x)
            theta = math.atan2(math.sin(theta), math.cos(theta))
            dup = False
            if n >= 1 and abs(theta - t0) < 1e-10:
                dup = True
            if n >= 2 and abs(theta - t1) < 1e-10:
                dup = True
            if not dup:
                if n == 0:
                    t0 = theta
                    n = 1
                elif n == 1:
                    t1 = theta
                    n = 2
    if n == 0 and A * A + B * B > eps:
        R = math.sqrt(A * A + B * B)
        if abs(C) <= R + eps:
            alpha = math.atan2(B, A)
            acos_arg = -C / R
            if acos_arg < -1.0:
                acos_arg = -1.0
            elif acos_arg > 1.0:
                acos_arg = 1.0
            d = math.acos(acos_arg)
            for th0 in (alpha + d, alpha - d):
                th = math.atan2(math.sin(th0), math.cos(th0))
                dup = False
                if n >= 1 and abs(th - t0) < 1e-10:
                    dup = True
                if n >= 2 and abs(th - t1) < 1e-10:
                    dup = True
                if not dup:
                    if n == 0:
                        t0 = th
                        n = 1
                    elif n == 1:
                        t1 = th
                        n = 2
    if n == 2 and t0 > t1:
        tmp = t0
        t0 = t1
        t1 = tmp
    out0[0] = t0
    out1[0] = t1
    return n


@cuda.jit(device=True)
def _rodrigues(kx, ky, kz, angle, vx, vy, vz):
    n = _n3(kx, ky, kz)
    if n < 1e-14:
        return vx, vy, vz
    inv = 1.0 / n
    kx *= inv
    ky *= inv
    kz *= inv
    c = math.cos(angle)
    s = math.sin(angle)
    kv = kx * vx + ky * vy + kz * vz
    cx = ky * vz - kz * vy
    cy = kz * vx - kx * vz
    cz = kx * vy - ky * vx
    omc = 1.0 - c
    return (
        vx * c + cx * s + kx * kv * omc,
        vy * c + cy * s + ky * kv * omc,
        vz * c + cz * s + kz * kv * omc,
    )


@cuda.jit(device=True)
def _solve_u3(
    u2x, u2y, u2z, u5x, u5y, u5z, alpha2, alpha4, mode, ppx, ppy, ppz
):
    gamma = _d3(u2x, u2y, u2z, u5x, u5y, u5z)
    denom = 1.0 - gamma * gamma
    ca2 = math.cos(alpha2)
    ca4 = math.cos(alpha4)
    if abs(denom) < 1e-14:
        if gamma < 0.0:
            return False, 0.0, 0.0, 0.0
        if abs(ca2 - ca4) > 1e-8:
            return False, 0.0, 0.0, 0.0
        ca = ca2
        sa = math.sin(alpha2)
        # preferred, +y, +x, +z
        rx = ppx
        ry = ppy
        rz = ppz
        found = False
        px = py = pz = 0.0
        for k in range(4):
            if k == 1:
                rx, ry, rz = 0.0, 1.0, 0.0
            elif k == 2:
                rx, ry, rz = 1.0, 0.0, 0.0
            elif k == 3:
                rx, ry, rz = 0.0, 0.0, 1.0
            d = _d3(rx, ry, rz, u2x, u2y, u2z)
            wx = rx - d * u2x
            wy = ry - d * u2y
            wz = rz - d * u2z
            nn = _n3(wx, wy, wz)
            if nn > 1e-10:
                inv = 1.0 / nn
                px, py, pz = wx * inv, wy * inv, wz * inv
                found = True
                break
        if not found:
            return False, 0.0, 0.0, 0.0
        mf = float(mode)
        tx = ca * u2x + mf * sa * px
        ty = ca * u2y + mf * sa * py
        tz = ca * u2z + mf * sa * pz
        nn = _n3(tx, ty, tz)
        if nn < 1e-14:
            return False, 0.0, 0.0, 0.0
        inv = 1.0 / nn
        return True, tx * inv, ty * inv, tz * inv

    c1 = (ca2 - gamma * ca4) / denom
    c2 = (ca4 - gamma * ca2) / denom
    rad = 1.0 - (c1 * c1 + c2 * c2 + 2.0 * c1 * c2 * gamma)
    if rad < -1e-12:
        return False, 0.0, 0.0, 0.0
    if rad < 0.0:
        rad = 0.0
    c3 = float(mode) * math.sqrt(rad / denom)
    cx = u2y * u5z - u2z * u5y
    cy = u2z * u5x - u2x * u5z
    cz = u2x * u5y - u2y * u5x
    tx = c1 * u2x + c2 * u5x + c3 * cx
    ty = c1 * u2y + c2 * u5y + c3 * cy
    tz = c1 * u2z + c2 * u5z + c3 * cz
    nn = _n3(tx, ty, tz)
    if nn < 1e-14:
        return False, 0.0, 0.0, 0.0
    inv = 1.0 / nn
    return True, tx * inv, ty * inv, tz * inv


@cuda.jit(device=True)
def _forward(
    u1x, u1y, u1z, u4x, u4y, u4z, u20x, u20y, u20z, u50x, u50y, u50z,
    ppx, ppy, ppz, alpha2, alpha4, th1, th4, mode,
):
    u2x, u2y, u2z = _rodrigues(u1x, u1y, u1z, th1, u20x, u20y, u20z)
    u5x, u5y, u5z = _rodrigues(u4x, u4y, u4z, th4, u50x, u50y, u50z)
    n2 = _n3(u2x, u2y, u2z)
    n5 = _n3(u5x, u5y, u5z)
    if n2 < 1e-14 or n5 < 1e-14:
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    inv2 = 1.0 / n2
    inv5 = 1.0 / n5
    u2x, u2y, u2z = u2x * inv2, u2y * inv2, u2z * inv2
    u5x, u5y, u5z = u5x * inv5, u5y * inv5, u5z * inv5
    ok, u3x, u3y, u3z = _solve_u3(
        u2x, u2y, u2z, u5x, u5y, u5z, alpha2, alpha4, mode, ppx, ppy, ppz
    )
    if not ok:
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    return True, u2x, u2y, u2z, u3x, u3y, u3z, u5x, u5y, u5z


@cuda.jit(device=True)
def _mu_omega(
    u1x, u1y, u1z, u2x, u2y, u2z, u3x, u3y, u3z,
    u4x, u4y, u4z, u5x, u5y, u5z, alpha3, det_eps,
):
    # Jx rows: u3×u2, u4×u5, u5×(u4×u5)
    r1x = u3y * u2z - u3z * u2y
    r1y = u3z * u2x - u3x * u2z
    r1z = u3x * u2y - u3y * u2x
    r2x = u4y * u5z - u4z * u5y
    r2y = u4z * u5x - u4x * u5z
    r2z = u4x * u5y - u4y * u5x
    txx = u4y * u5z - u4z * u5y
    txy = u4z * u5x - u4x * u5z
    txz = u4x * u5y - u4y * u5x
    r3x = u5y * txz - u5z * txy
    r3y = u5z * txx - u5x * txz
    r3z = u5x * txy - u5y * txx
    det = (
        r1x * (r2y * r3z - r2z * r3y)
        - r1y * (r2x * r3z - r2z * r3x)
        + r1z * (r2x * r3y - r2y * r3x)
    )
    if abs(det) < det_eps:
        return 0.0
    inv = 1.0 / det
    i00 = (r2y * r3z - r2z * r3y) * inv
    i01 = (r1z * r3y - r1y * r3z) * inv
    i02 = (r1y * r2z - r1z * r2y) * inv
    i10 = (r2z * r3x - r2x * r3z) * inv
    i11 = (r1x * r3z - r1z * r3x) * inv
    i12 = (r1z * r2x - r1x * r2z) * inv
    i20 = (r2x * r3y - r2y * r3x) * inv
    i21 = (r1y * r3x - r1x * r3y) * inv
    i22 = (r1x * r2y - r1y * r2x) * inv
    cx = u2y * u1z - u2z * u1y
    cy = u2z * u1x - u2x * u1z
    cz = u2x * u1y - u2y * u1x
    jq00 = cx * u3x + cy * u3y + cz * u3z
    s = math.sin(alpha3)
    jq21 = s * s
    j00 = i00 * jq00
    j10 = i10 * jq00
    j20 = i20 * jq00
    j01 = i02 * jq21
    j11 = i12 * jq21
    j21 = i22 * jq21
    g00 = j00 * j00 + j10 * j10 + j20 * j20
    g01 = j00 * j01 + j10 * j11 + j20 * j21
    g11 = j01 * j01 + j11 * j11 + j21 * j21
    tr = g00 + g11
    detg = g00 * g11 - g01 * g01
    disc = tr * tr - 4.0 * detg
    if disc < 0.0:
        disc = 0.0
    root = math.sqrt(disc)
    l1 = 0.5 * (tr + root)
    l2 = 0.5 * (tr - root)
    if l1 < 0.0:
        l1 = 0.0
    if l2 < 0.0:
        l2 = 0.0
    s1 = math.sqrt(l1)
    s2 = math.sqrt(l2)
    if s2 > s1:
        tmp = s1
        s1 = s2
        s2 = tmp
    if s1 <= 1e-15 or s2 <= 1e-15:
        return 0.0
    kappa = s1 / s2
    if (not math.isfinite(kappa)) or kappa <= 0.0:
        return 0.0
    return 1.0 / kappa


@cuda.jit(device=True)
def _eval_tip_mu(
    u1x, u1y, u1z,
    u4x, u4y, u4z,
    u20x, u20y, u20z,
    u50x, u50y, u50z,
    ppx, ppy, ppz,
    a2, a3, a4,
    tx, ty, tz,
    mode, det_eps, align_tol,
):
    """Evaluate single tip (tx, ty, tz); return (mu, reachable_flag)."""
    nn = _n3(tx, ty, tz)
    if nn < 1e-14:
        return 0.0, 0
    inv = 1.0 / nn
    tx, ty, tz = tx * inv, ty * inv, tz * inv

    # project_perp(u20, u1)
    du = _d3(u20x, u20y, u20z, u1x, u1y, u1z)
    p20x, p20y, p20z = u20x - du * u1x, u20y - du * u1y, u20z - du * u1z
    c1x = u1y * u20z - u1z * u20y
    c1y = u1z * u20x - u1x * u20z
    c1z = u1x * u20y - u1y * u20x
    A1 = _d3(p20x, p20y, p20z, tx, ty, tz)
    B1 = _d3(c1x, c1y, c1z, tx, ty, tz)
    C1 = _d3(u1x, u1y, u1z, u20x, u20y, u20z) * _d3(u1x, u1y, u1z, tx, ty, tz) - math.cos(a2)

    du4 = _d3(u50x, u50y, u50z, u4x, u4y, u4z)
    p50x, p50y, p50z = u50x - du4 * u4x, u50y - du4 * u4y, u50z - du4 * u4z
    c4x = u4y * u50z - u4z * u50y
    c4y = u4z * u50x - u4x * u50z
    c4z = u4x * u50y - u4y * u50x
    A4 = _d3(p50x, p50y, p50z, tx, ty, tz)
    B4 = _d3(c4x, c4y, c4z, tx, ty, tz)
    C4 = _d3(u4x, u4y, u4z, u50x, u50y, u50z) * _d3(u4x, u4y, u4z, tx, ty, tz) - math.cos(a4)

    o0 = cuda.local.array(1, float64)
    o1 = cuda.local.array(1, float64)
    n1 = _solve_trig(A1, B1, C1, o0, o1)
    th10 = o0[0]
    th11 = o1[0]
    n4 = _solve_trig(A4, B4, C4, o0, o1)
    th40 = o0[0]
    th41 = o1[0]

    n_sol = 0
    s10 = s11 = s12 = s13 = 0.0
    s40 = s41 = s42 = s43 = 0.0
    for ia in range(n1):
        th1 = th10 if ia == 0 else th11
        for ib in range(n4):
            th4 = th40 if ib == 0 else th41
            ok, _u2x, _u2y, _u2z, u3x, u3y, u3z, _u5x, _u5y, _u5z = _forward(
                u1x, u1y, u1z, u4x, u4y, u4z, u20x, u20y, u20z, u50x, u50y, u50z,
                ppx, ppy, ppz, a2, a4, th1, th4, mode,
            )
            if not ok:
                continue
            if _d3(u3x, u3y, u3z, tx, ty, tz) < 1.0 - align_tol:
                continue
            dup = False
            if n_sol >= 1 and _ang_dist(th1, s10) < 1e-8 and _ang_dist(th4, s40) < 1e-8:
                dup = True
            if n_sol >= 2 and _ang_dist(th1, s11) < 1e-8 and _ang_dist(th4, s41) < 1e-8:
                dup = True
            if n_sol >= 3 and _ang_dist(th1, s12) < 1e-8 and _ang_dist(th4, s42) < 1e-8:
                dup = True
            if n_sol >= 4 and _ang_dist(th1, s13) < 1e-8 and _ang_dist(th4, s43) < 1e-8:
                dup = True
            if dup or n_sol >= 4:
                continue
            if n_sol == 0:
                s10, s40 = th1, th4
            elif n_sol == 1:
                s11, s41 = th1, th4
            elif n_sol == 2:
                s12, s42 = th1, th4
            else:
                s13, s43 = th1, th4
            n_sol += 1

    if n_sol == 0:
        return 0.0, 0

    best = 0
    best_d = _ang_dist(s10, 0.0) + _ang_dist(s40, 0.0)
    if n_sol > 1:
        dd = _ang_dist(s11, 0.0) + _ang_dist(s41, 0.0)
        if dd < best_d:
            best_d = dd
            best = 1
    if n_sol > 2:
        dd = _ang_dist(s12, 0.0) + _ang_dist(s42, 0.0)
        if dd < best_d:
            best_d = dd
            best = 2
    if n_sol > 3:
        dd = _ang_dist(s13, 0.0) + _ang_dist(s43, 0.0)
        if dd < best_d:
            best = 3
    if best == 0:
        b1, b4 = s10, s40
    elif best == 1:
        b1, b4 = s11, s41
    elif best == 2:
        b1, b4 = s12, s42
    else:
        b1, b4 = s13, s43

    ok, u2x, u2y, u2z, u3x, u3y, u3z, u5x, u5y, u5z = _forward(
        u1x, u1y, u1z, u4x, u4y, u4z, u20x, u20y, u20z, u50x, u50y, u50z,
        ppx, ppy, ppz, a2, a4, b1, b4, mode,
    )
    if not ok:
        return 0.0, 0
    mu = _mu_omega(
        u1x, u1y, u1z, u2x, u2y, u2z, u3x, u3y, u3z,
        u4x, u4y, u4z, u5x, u5y, u5z, a3, det_eps,
    )
    return mu, 1


@cuda.jit
def _tip_mu_kernel(
    u1, u4, u20, u50, perp, alpha2, alpha3, alpha4,
    tips, assembly_mode, det_eps, align_tol, mu_out, reach_out,
):
    """u1 etc (n_des, 3), alphas (n_des,), tips (n_des, n_tips, 3)."""
    idx = cuda.grid(1)
    n_des = tips.shape[0]
    n_tips = tips.shape[1]
    total = n_des * n_tips
    if idx >= total:
        return
    d = idx // n_tips
    t = idx - d * n_tips
    mu, r = _eval_tip_mu(
        u1[d, 0], u1[d, 1], u1[d, 2],
        u4[d, 0], u4[d, 1], u4[d, 2],
        u20[d, 0], u20[d, 1], u20[d, 2],
        u50[d, 0], u50[d, 1], u50[d, 2],
        perp[d, 0], perp[d, 1], perp[d, 2],
        alpha2[d], alpha3[d], alpha4[d],
        tips[d, t, 0], tips[d, t, 1], tips[d, t, 2],
        assembly_mode, det_eps, align_tol,
    )
    mu_out[d, t] = mu
    reach_out[d, t] = r


@cuda.jit
def _pose_sweep_reduce_kernel(
    u1, u4, u20, u50, perp, alpha2, alpha3, alpha4,
    mech_idx, pose_idx, pose_tips,
    assembly_mode, det_eps, align_tol,
    out_sum, out_min, out_reach, out_zero,
):
    """One CUDA block per (mech_idx[m], pose_idx[m]) pair; reduces over n_tips."""
    m = cuda.blockIdx.x
    tid = cuda.threadIdx.x
    if m >= mech_idx.shape[0]:
        return

    mi = mech_idx[m]
    pi = pose_idx[m]
    n_tips = pose_tips.shape[1]

    u1x, u1y, u1z = u1[mi, 0], u1[mi, 1], u1[mi, 2]
    u4x, u4y, u4z = u4[mi, 0], u4[mi, 1], u4[mi, 2]
    u20x, u20y, u20z = u20[mi, 0], u20[mi, 1], u20[mi, 2]
    u50x, u50y, u50z = u50[mi, 0], u50[mi, 1], u50[mi, 2]
    ppx, ppy, ppz = perp[mi, 0], perp[mi, 1], perp[mi, 2]
    a2 = alpha2[mi]
    a3 = alpha3[mi]
    a4 = alpha4[mi]

    acc_sum = 0.0
    acc_min = 1.0e30
    acc_reach = 0
    acc_zero = 0

    t = tid
    while t < n_tips:
        mu, r = _eval_tip_mu(
            u1x, u1y, u1z,
            u4x, u4y, u4z,
            u20x, u20y, u20z,
            u50x, u50y, u50z,
            ppx, ppy, ppz,
            a2, a3, a4,
            pose_tips[pi, t, 0], pose_tips[pi, t, 1], pose_tips[pi, t, 2],
            assembly_mode, det_eps, align_tol,
        )
        acc_sum += mu
        if mu <= 0.0:
            acc_zero += 1
        if r == 1:
            acc_reach += 1
            if mu < acc_min:
                acc_min = mu
        t += _SWEEP_TPB

    sh_sum = cuda.shared.array(_SWEEP_TPB, float64)
    sh_min = cuda.shared.array(_SWEEP_TPB, float64)
    sh_reach = cuda.shared.array(_SWEEP_TPB, int32)
    sh_zero = cuda.shared.array(_SWEEP_TPB, int32)

    sh_sum[tid] = acc_sum
    sh_min[tid] = acc_min
    sh_reach[tid] = acc_reach
    sh_zero[tid] = acc_zero
    cuda.syncthreads()

    stride = _SWEEP_TPB // 2
    while stride > 0:
        if tid < stride:
            sh_sum[tid] += sh_sum[tid + stride]
            if sh_min[tid + stride] < sh_min[tid]:
                sh_min[tid] = sh_min[tid + stride]
            sh_reach[tid] += sh_reach[tid + stride]
            sh_zero[tid] += sh_zero[tid + stride]
        cuda.syncthreads()
        stride //= 2

    if tid == 0:
        out_sum[m] = sh_sum[0]
        out_reach[m] = sh_reach[0]
        out_zero[m] = sh_zero[0]
        out_min[m] = sh_min[0] if sh_reach[0] > 0 else -1.0


def _pack_mech(mech: SphericalFiveBar) -> tuple:
    n14 = mech.n14_zero
    if n14 is None:
        perp = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        perp = np.ascontiguousarray(np.asarray(n14, dtype=np.float64).reshape(3))
    return (
        np.ascontiguousarray(np.asarray(mech.u1, dtype=np.float64).reshape(3)),
        np.ascontiguousarray(np.asarray(mech.u4, dtype=np.float64).reshape(3)),
        np.ascontiguousarray(np.asarray(mech.u20, dtype=np.float64).reshape(3)),
        np.ascontiguousarray(np.asarray(mech.u50, dtype=np.float64).reshape(3)),
        perp,
        float(mech.params.alpha2),
        float(mech.params.alpha3),
        float(mech.params.alpha4),
    )


def _launch(u1, u4, u20, u50, perp, a2, a3, a4, tips, mode, det_eps, align_tol):
    n_des, n_tips, _ = tips.shape
    total = n_des * n_tips
    if total == 0:
        return (
            np.zeros((n_des, n_tips), dtype=np.float64),
            np.zeros((n_des, n_tips), dtype=np.int32),
        )
    d_u1 = cuda.to_device(np.ascontiguousarray(u1, dtype=np.float64))
    d_u4 = cuda.to_device(np.ascontiguousarray(u4, dtype=np.float64))
    d_u20 = cuda.to_device(np.ascontiguousarray(u20, dtype=np.float64))
    d_u50 = cuda.to_device(np.ascontiguousarray(u50, dtype=np.float64))
    d_perp = cuda.to_device(np.ascontiguousarray(perp, dtype=np.float64))
    d_a2 = cuda.to_device(np.ascontiguousarray(a2, dtype=np.float64))
    d_a3 = cuda.to_device(np.ascontiguousarray(a3, dtype=np.float64))
    d_a4 = cuda.to_device(np.ascontiguousarray(a4, dtype=np.float64))
    d_tips = cuda.to_device(np.ascontiguousarray(tips, dtype=np.float64))
    d_mu = cuda.device_array((n_des, n_tips), dtype=np.float64)
    d_reach = cuda.device_array((n_des, n_tips), dtype=np.int32)
    threads = 128
    blocks = (total + threads - 1) // threads
    _tip_mu_kernel[blocks, threads](
        d_u1, d_u4, d_u20, d_u50, d_perp, d_a2, d_a3, d_a4,
        d_tips, int(mode), float(det_eps), float(align_tol), d_mu, d_reach,
    )
    mu = d_mu.copy_to_host()
    reach = d_reach.copy_to_host()
    return mu, reach


def global_dexterity_omega_cuda(
    mech: SphericalFiveBar,
    tips: Array,
    assembly_mode: int = +1,
    det_eps: float = JX_DET_EPS,
    align_tol: float = 1e-5,
) -> GlobalDexterityReport:
    tips_arr = np.ascontiguousarray(np.asarray(tips, dtype=np.float64).reshape(-1, 3))
    u1, u4, u20, u50, perp, a2, a3, a4 = _pack_mech(mech)
    tips_b = tips_arr.reshape(1, tips_arr.shape[0], 3)
    mu, reach = _launch(
        u1.reshape(1, 3),
        u4.reshape(1, 3),
        u20.reshape(1, 3),
        u50.reshape(1, 3),
        perp.reshape(1, 3),
        np.array([a2], dtype=np.float64),
        np.array([a3], dtype=np.float64),
        np.array([a4], dtype=np.float64),
        tips_b,
        assembly_mode,
        det_eps,
        align_tol,
    )
    n_tips = int(tips_arr.shape[0])
    if n_tips == 0:
        return GlobalDexterityReport(
            G=float("nan"), N=0, n_reachable=0, n_zero_mu=0,
            assembly_mode=int(assembly_mode), mu_min=float("nan"),
        )
    reach_m = reach[0] == 1
    n_reach = int(np.count_nonzero(reach_m))
    mus = mu[0]
    g = float(np.mean(mus))
    n_zero = int(np.count_nonzero(mus <= 0.0))
    if n_reach == 0:
        mu_min = float("nan")
    else:
        mu_min = float(np.min(mus[reach_m]))
    return GlobalDexterityReport(
        G=g,
        N=n_tips,
        n_reachable=n_reach,
        n_zero_mu=n_zero,
        assembly_mode=int(assembly_mode),
        mu_min=mu_min,
    )


def evaluate_batch_deg_gpu(
    xs: Array,
    *,
    half_deg: float = 35.0,
    d_gamma_deg: float = 1.0,
    d_lambda_deg: float = 5.0,
    assembly_mode: int = +1,
) -> list[FastEvalResult]:
    """Evaluate many (α1..α4, β, φ, ψ) designs in one GPU launch."""
    from spherical_five_bar.geometry import spherical_to_tip
    from spherical_five_bar.params import params_from_degrees, try_build
    from spherical_five_bar.workspace import task_cone_grid

    xs = np.asarray(xs, dtype=np.float64).reshape(-1, 7)
    n = xs.shape[0]
    results: list[FastEvalResult | None] = [None] * n
    packed: list[int] = []
    u1s, u4s, u20s, u50s, perps = [], [], [], [], []
    a2s, a3s, a4s = [], [], []
    tips_list = []

    for i, x in enumerate(xs):
        params = params_from_degrees(x[0], x[1], x[2], x[3], x[4], clip=True)
        u6 = spherical_to_tip(np.deg2rad(x[5]), np.deg2rad(x[6]))
        base_axis = u6 if abs(params.beta) < 1e-12 else None
        mech, err = try_build(params, base_axis=base_axis)
        if mech is None:
            results[i] = FastEvalResult(
                G=-1.0, mu_min=float("nan"), N=0, n_reachable=0,
                reach_pct=0.0, status=f"build_fail:{err}",
            )
            continue
        tips = task_cone_grid(
            u6, np.deg2rad(half_deg),
            d_gamma_deg=d_gamma_deg, d_lambda_deg=d_lambda_deg,
        )
        if tips.shape[0] == 0:
            results[i] = FastEvalResult(
                G=-1.0, mu_min=float("nan"), N=0, n_reachable=0,
                reach_pct=0.0, status="empty_grid",
            )
            continue
        u1, u4, u20, u50, perp, a2, a3, a4 = _pack_mech(mech)
        packed.append(i)
        u1s.append(u1)
        u4s.append(u4)
        u20s.append(u20)
        u50s.append(u50)
        perps.append(perp)
        a2s.append(a2)
        a3s.append(a3)
        a4s.append(a4)
        tips_list.append(np.ascontiguousarray(tips, dtype=np.float64))

    if packed:
        n_tips = tips_list[0].shape[0]
        tips_b = np.stack(tips_list, axis=0)
        mu, reach = _launch(
            np.stack(u1s), np.stack(u4s), np.stack(u20s), np.stack(u50s),
            np.stack(perps),
            np.asarray(a2s, dtype=np.float64),
            np.asarray(a3s, dtype=np.float64),
            np.asarray(a4s, dtype=np.float64),
            tips_b,
            assembly_mode,
            JX_DET_EPS,
            1e-5,
        )
        for k, i in enumerate(packed):
            reach_m = reach[k] == 1
            n_reach = int(np.count_nonzero(reach_m))
            mus = mu[k]
            g = float(np.mean(mus))
            n_tot = int(n_tips)
            reach_pct = 100.0 * n_reach / n_tot if n_tot else 0.0
            if n_reach == 0:
                mu_min = float("nan")
            else:
                mu_min = float(np.min(mus[reach_m]))
            results[i] = FastEvalResult(
                G=g, mu_min=mu_min, N=n_tot, n_reachable=n_reach,
                reach_pct=reach_pct, status="ok",
            )

    return [r if r is not None else FastEvalResult(-1.0, float("nan"), 0, 0, 0.0, "error") for r in results]


def _fail_cfg_row(
    a1: float, a2: float, a3: float, a4: float, b: float,
    n_task_total: int, status: str,
) -> dict[str, object]:
    return {
        "alpha1_deg": a1,
        "alpha2_deg": a2,
        "alpha3_deg": a3,
        "alpha4_deg": a4,
        "beta_deg": b,
        "G_omega": "",
        "mu_min": "",
        "N": 0,
        "n_reachable": 0,
        "reach_pct": "",
        "n_zero_mu": 0,
        "task_phi_deg": "",
        "task_psi_deg": "",
        "n_task_ok": 0,
        "n_task_total": int(n_task_total),
        "status": status,
    }


def _fail_task_row(
    a1: float, a2: float, a3: float, a4: float, b: float,
    phi_deg: float, psi_deg: float, status: str,
) -> dict[str, object]:
    return {
        "alpha1_deg": a1,
        "alpha2_deg": a2,
        "alpha3_deg": a3,
        "alpha4_deg": a4,
        "beta_deg": b,
        "G_omega": "",
        "mu_min": "",
        "N": 0,
        "n_reachable": 0,
        "reach_pct": "",
        "n_zero_mu": 0,
        "task_phi_deg": float(phi_deg),
        "task_psi_deg": float(psi_deg),
        "status": status,
    }


class GpuPoseSweepEvaluator:
    """Resident-grid CUDA evaluator for sweeping P task-cone poses per design."""

    def __init__(
        self,
        poses_deg: Sequence[tuple[float, float]] | Array,
        pose_tips: Array,
        *,
        assembly_mode: int = +1,
        det_eps: float = JX_DET_EPS,
        align_tol: float = 1e-5,
        max_items_per_launch: int = 32768,
    ) -> None:
        from spherical_five_bar.geometry import spherical_to_tip
        from spherical_five_bar.mechanism import _local_base_frame

        poses_arr = np.asarray(poses_deg, dtype=np.float64)
        if poses_arr.size == 0:
            self.poses_deg = np.zeros((0, 2), dtype=np.float64)
        else:
            self.poses_deg = np.ascontiguousarray(poses_arr.reshape(-1, 2))
        self.n_poses = int(self.poses_deg.shape[0])
        self._neg_phi = np.ascontiguousarray(-self.poses_deg[:, 0])
        self._neg_psi = np.ascontiguousarray(-self.poses_deg[:, 1])

        tips_arr = np.asarray(pose_tips, dtype=np.float64)
        if self.n_poses > 0 and tips_arr.ndim == 3 and tips_arr.shape[1] > 0:
            tips_c = np.ascontiguousarray(tips_arr)
            self.n_tips = int(tips_c.shape[1])
            self.d_pose_tips = cuda.to_device(tips_c)
        else:
            self.n_tips = 0
            self.d_pose_tips = None

        frames = np.zeros((self.n_poses, 3, 3), dtype=np.float64)
        for p in range(self.n_poses):
            u6 = spherical_to_tip(
                np.deg2rad(self.poses_deg[p, 0]),
                np.deg2rad(self.poses_deg[p, 1]),
            )
            ex, ey, ez = _local_base_frame(u6)
            frames[p] = np.column_stack((ex, ey, ez))
        self.beta0_frames = np.ascontiguousarray(frames)

        self.assembly_mode = int(assembly_mode)
        self.det_eps = float(det_eps)
        self.align_tol = float(align_tol)
        self.max_items_per_launch = max(1, int(max_items_per_launch))

    def evaluate_configs(
        self,
        configs_deg: Sequence[tuple[float, float, float, float, float]],
        *,
        include_task_rows: bool = False,
    ) -> list[tuple[dict[str, object], list[dict[str, object]]]]:
        """Evaluate a batch of (α1..α4, β) configs across all P resident task poses."""
        from spherical_five_bar.params import params_from_degrees, try_build

        n_cfg = len(configs_deg)
        out: list[tuple[dict[str, object], list[dict[str, object]]] | None] = [None] * n_cfg
        n_poses = self.n_poses
        n_tips = self.n_tips
        pose_arange = np.arange(n_poses, dtype=np.int32)

        valid_cfgs: list[tuple[int, float, float, float, float, float]] = []
        u1_chunks: list[Array] = []
        u4_chunks: list[Array] = []
        u20_chunks: list[Array] = []
        u50_chunks: list[Array] = []
        perp_chunks: list[Array] = []
        a2_chunks: list[Array] = []
        a3_chunks: list[Array] = []
        a4_chunks: list[Array] = []
        mech_idx_chunks: list[Array] = []
        pose_idx_chunks: list[Array] = []
        n_mechs = 0

        for cfg_i, angles in enumerate(configs_deg):
            a1, a2, a3, a4, b = (float(v) for v in angles)
            params = params_from_degrees(a1, a2, a3, a4, b)
            is_beta0 = abs(params.beta) < 1e-12
            mech, err = try_build(params, base_axis=None)
            if mech is None:
                if not is_beta0:
                    out[cfg_i] = (
                        _fail_cfg_row(a1, a2, a3, a4, b, 0, f"build_fail:{err}"),
                        [],
                    )
                else:
                    t_rows = (
                        [
                            _fail_task_row(
                                a1, a2, a3, a4, b,
                                float(self.poses_deg[p, 0]),
                                float(self.poses_deg[p, 1]),
                                f"build_fail:{err}",
                            )
                            for p in range(n_poses)
                        ]
                        if include_task_rows
                        else []
                    )
                    out[cfg_i] = (
                        _fail_cfg_row(
                            a1, a2, a3, a4, b, n_poses,
                            "build_fail:no_valid_task_workspace",
                        ),
                        t_rows,
                    )
                continue

            if n_poses == 0:
                out[cfg_i] = (
                    _fail_cfg_row(a1, a2, a3, a4, b, 0, "build_fail:no_valid_task_workspace"),
                    [],
                )
                continue

            if n_tips == 0:
                t_rows = (
                    [
                        _fail_task_row(
                            a1, a2, a3, a4, b,
                            float(self.poses_deg[p, 0]),
                            float(self.poses_deg[p, 1]),
                            "empty_grid",
                        )
                        for p in range(n_poses)
                    ]
                    if include_task_rows
                    else []
                )
                out[cfg_i] = (
                    _fail_cfg_row(
                        a1, a2, a3, a4, b, n_poses,
                        "build_fail:no_valid_task_workspace",
                    ),
                    t_rows,
                )
                continue

            u1, u4, u20, u50, perp, ma2, ma3, ma4 = _pack_mech(mech)
            if not is_beta0:
                mi = n_mechs
                n_mechs += 1
                u1_chunks.append(u1.reshape(1, 3))
                u4_chunks.append(u4.reshape(1, 3))
                u20_chunks.append(u20.reshape(1, 3))
                u50_chunks.append(u50.reshape(1, 3))
                perp_chunks.append(perp.reshape(1, 3))
                a2_chunks.append(np.array([ma2], dtype=np.float64))
                a3_chunks.append(np.array([ma3], dtype=np.float64))
                a4_chunks.append(np.array([ma4], dtype=np.float64))
                mech_idx_chunks.append(np.full(n_poses, mi, dtype=np.int32))
                pose_idx_chunks.append(pose_arange)
            else:
                mi0 = n_mechs
                n_mechs += n_poses
                q = self.beta0_frames
                u1_chunks.append(q @ u1)
                u4_chunks.append(q @ u4)
                u20_chunks.append(q @ u20)
                u50_chunks.append(q @ u50)
                perp_chunks.append(q @ perp)
                a2_chunks.append(np.full(n_poses, ma2, dtype=np.float64))
                a3_chunks.append(np.full(n_poses, ma3, dtype=np.float64))
                a4_chunks.append(np.full(n_poses, ma4, dtype=np.float64))
                mech_idx_chunks.append(np.arange(mi0, mi0 + n_poses, dtype=np.int32))
                pose_idx_chunks.append(pose_arange)

            valid_cfgs.append((cfg_i, a1, a2, a3, a4, b))

        if valid_cfgs:
            assert self.d_pose_tips is not None
            d_u1 = cuda.to_device(np.ascontiguousarray(np.concatenate(u1_chunks, axis=0)))
            d_u4 = cuda.to_device(np.ascontiguousarray(np.concatenate(u4_chunks, axis=0)))
            d_u20 = cuda.to_device(np.ascontiguousarray(np.concatenate(u20_chunks, axis=0)))
            d_u50 = cuda.to_device(np.ascontiguousarray(np.concatenate(u50_chunks, axis=0)))
            d_perp = cuda.to_device(np.ascontiguousarray(np.concatenate(perp_chunks, axis=0)))
            d_a2 = cuda.to_device(np.ascontiguousarray(np.concatenate(a2_chunks, axis=0)))
            d_a3 = cuda.to_device(np.ascontiguousarray(np.concatenate(a3_chunks, axis=0)))
            d_a4 = cuda.to_device(np.ascontiguousarray(np.concatenate(a4_chunks, axis=0)))

            mech_idx_all = np.ascontiguousarray(np.concatenate(mech_idx_chunks, axis=0))
            pose_idx_all = np.ascontiguousarray(np.concatenate(pose_idx_chunks, axis=0))
            total_items = int(mech_idx_all.shape[0])

            sum_h = np.empty(total_items, dtype=np.float64)
            min_h = np.empty(total_items, dtype=np.float64)
            reach_h = np.empty(total_items, dtype=np.int32)
            zero_h = np.empty(total_items, dtype=np.int32)

            for start in range(0, total_items, self.max_items_per_launch):
                end = min(start + self.max_items_per_launch, total_items)
                chunk_n = end - start
                d_mi = cuda.to_device(mech_idx_all[start:end])
                d_pi = cuda.to_device(pose_idx_all[start:end])
                d_sum = cuda.device_array(chunk_n, dtype=np.float64)
                d_min = cuda.device_array(chunk_n, dtype=np.float64)
                d_reach = cuda.device_array(chunk_n, dtype=np.int32)
                d_zero = cuda.device_array(chunk_n, dtype=np.int32)
                _pose_sweep_reduce_kernel[chunk_n, _SWEEP_TPB](
                    d_u1, d_u4, d_u20, d_u50, d_perp, d_a2, d_a3, d_a4,
                    d_mi, d_pi, self.d_pose_tips,
                    self.assembly_mode, self.det_eps, self.align_tol,
                    d_sum, d_min, d_reach, d_zero,
                )
                sum_h[start:end] = d_sum.copy_to_host()
                min_h[start:end] = d_min.copy_to_host()
                reach_h[start:end] = d_reach.copy_to_host()
                zero_h[start:end] = d_zero.copy_to_host()

            n_valid = len(valid_cfgs)
            g_mat = (sum_h / float(n_tips)).reshape(n_valid, n_poses)
            min_mat = min_h.reshape(n_valid, n_poses)
            reach_mat = reach_h.reshape(n_valid, n_poses)
            zero_mat = zero_h.reshape(n_valid, n_poses)
            reach_pct_mat = 100.0 * reach_mat.astype(np.float64) / float(n_tips)

            for k, (cfg_i, a1, a2, a3, a4, b) in enumerate(valid_cfgs):
                g_k = g_mat[k]
                min_k = min_mat[k]
                reach_k = reach_mat[k]
                zero_k = zero_mat[k]
                rp_k = reach_pct_mat[k]

                mu_tie = np.where(reach_k > 0, min_k, -np.inf)
                best_p = int(
                    np.lexsort(
                        (self._neg_psi, self._neg_phi, mu_tie, rp_k, g_k)
                    )[-1]
                )
                best_mu: object = float(min_k[best_p]) if reach_k[best_p] > 0 else ""
                best_row: dict[str, object] = {
                    "alpha1_deg": a1,
                    "alpha2_deg": a2,
                    "alpha3_deg": a3,
                    "alpha4_deg": a4,
                    "beta_deg": b,
                    "G_omega": float(g_k[best_p]),
                    "mu_min": best_mu,
                    "N": n_tips,
                    "n_reachable": int(reach_k[best_p]),
                    "reach_pct": float(rp_k[best_p]),
                    "n_zero_mu": int(zero_k[best_p]),
                    "task_phi_deg": float(self.poses_deg[best_p, 0]),
                    "task_psi_deg": float(self.poses_deg[best_p, 1]),
                    "n_task_ok": n_poses,
                    "n_task_total": n_poses,
                    "status": "ok",
                }
                if include_task_rows:
                    t_rows = [
                        {
                            "alpha1_deg": a1,
                            "alpha2_deg": a2,
                            "alpha3_deg": a3,
                            "alpha4_deg": a4,
                            "beta_deg": b,
                            "G_omega": float(g_k[p]),
                            "mu_min": float(min_k[p]) if reach_k[p] > 0 else "",
                            "N": n_tips,
                            "n_reachable": int(reach_k[p]),
                            "reach_pct": float(rp_k[p]),
                            "n_zero_mu": int(zero_k[p]),
                            "task_phi_deg": float(self.poses_deg[p, 0]),
                            "task_psi_deg": float(self.poses_deg[p, 1]),
                            "status": "ok",
                        }
                        for p in range(n_poses)
                    ]
                else:
                    t_rows = []
                out[cfg_i] = (best_row, t_rows)

        return [
            item
            if item is not None
            else (_fail_cfg_row(0.0, 0.0, 0.0, 0.0, 0.0, 0, "error"), [])
            for item in out
        ]
