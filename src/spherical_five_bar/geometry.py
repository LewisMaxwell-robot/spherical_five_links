"""SO(3) helpers: hat map, Rodrigues, projections, Paden-Kahan subproblem 1."""

from __future__ import annotations

import numpy as np

Array = np.ndarray


def hat(w: Array) -> Array:
    """Skew-symmetric matrix such that hat(w) @ v = w × v."""
    x, y, z = np.asarray(w, dtype=float).reshape(3)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def normalize(v: Array, eps: float = 1e-14) -> Array:
    v = np.asarray(v, dtype=float).reshape(3)
    n = np.linalg.norm(v)
    if n < eps:
        raise ValueError("Cannot normalize near-zero vector")
    return v / n


def project_perp(v: Array, axis: Array) -> Array:
    """Component of v orthogonal to unit axis."""
    axis = np.asarray(axis, dtype=float).reshape(3)
    v = np.asarray(v, dtype=float).reshape(3)
    return v - np.dot(v, axis) * axis


def rodrigues(axis: Array, angle: float, v: Array) -> Array:
    """Rotate vector v about unit axis by angle (radians)."""
    k = normalize(axis)
    c = np.cos(angle)
    s = np.sin(angle)
    return v * c + np.cross(k, v) * s + k * np.dot(k, v) * (1.0 - c)


def paden_kahan_1(axis: Array, v_from: Array, v_to: Array, eps: float = 1e-12) -> float:
    """
    Angle θ about `axis` taking v_from -> v_to (projections onto plane ⟂ axis).

    θ = atan2(axis · (a × b), a · b) with a,b the projected vectors.
    """
    k = normalize(axis)
    a = project_perp(v_from, k)
    b = project_perp(v_to, k)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < eps or nb < eps:
        return 0.0
    a = a / na
    b = b / nb
    return float(np.arctan2(np.dot(k, np.cross(a, b)), np.dot(a, b)))


def solve_a_cos_b_sin_eq_c(
    A: float, B: float, C: float, eps: float = 1e-12
) -> list[float]:
    """
    Solve A cos θ + B sin θ + C = 0 via Weierstrass t = tan(θ/2).

    θ = 2 atan2(-B ± √(A²+B²-C²), C-A), with phase-form fallback.
    Returns up to two solutions in (-π, π], sorted ascending.
    """
    disc = A * A + B * B - C * C
    if disc < -eps:
        return []
    disc = max(0.0, disc)
    root = np.sqrt(disc)
    solutions: list[float] = []
    for sign in (1.0, -1.0):
        y = -B + sign * root
        x = C - A
        if abs(x) < eps and abs(y) < eps:
            continue
        theta = 2.0 * np.arctan2(y, x)
        theta = float(np.arctan2(np.sin(theta), np.cos(theta)))
        if not any(abs(theta - s) < 1e-10 for s in solutions):
            solutions.append(theta)

    if not solutions and A * A + B * B > eps:
        R = np.sqrt(A * A + B * B)
        if abs(C) <= R + eps:
            alpha = np.arctan2(B, A)
            acos_arg = float(np.clip(-C / R, -1.0, 1.0))
            d = np.arccos(acos_arg)
            for th in (alpha + d, alpha - d):
                th = float(np.arctan2(np.sin(th), np.cos(th)))
                if not any(abs(th - s) < 1e-10 for s in solutions):
                    solutions.append(th)

    solutions.sort()
    return solutions


def orthonormal_frame_from_u3_u5(u3: Array, u5: Array) -> Array:
    """Platform frame columns [e1, e2, e3]: e1=u3, e2∥u3×u5, e3=e1×e2."""
    e1 = normalize(u3)
    e2 = normalize(np.cross(e1, u5))
    e3 = np.cross(e1, e2)
    return np.column_stack((e1, e2, e3))


def spherical_to_tip(phi: float, psi: float) -> Array:
    """
    Tip direction from azimuth φ and elevation ψ (radians).

    t = [cosψ cosφ, cosψ sinφ, sinψ]
    """
    cp, sp = np.cos(psi), np.sin(psi)
    return np.array([cp * np.cos(phi), cp * np.sin(phi), sp], dtype=float)


def tip_to_spherical(t: Array) -> tuple[float, float]:
    """Inverse of spherical_to_tip; ψ ∈ [-π/2, π/2], φ ∈ (-π, π]."""
    t = normalize(t)
    psi = float(np.arcsin(np.clip(t[2], -1.0, 1.0)))
    phi = float(np.arctan2(t[1], t[0]))
    return phi, psi


def great_circle_arc(
    a: Array, b: Array, n: int = 24
) -> tuple[Array, Array, Array]:
    """Sample the shorter unit-sphere great-circle arc from a to b."""
    a = normalize(a)
    b = normalize(b)
    cos_ang = float(np.clip(np.dot(a, b), -1.0, 1.0))
    ang = np.arccos(cos_ang)
    if ang < 1e-12:
        pts = np.repeat(a.reshape(1, 3), n, axis=0)
        return pts[:, 0], pts[:, 1], pts[:, 2]
    # slerp
    t = np.linspace(0.0, 1.0, n)
    # If nearly opposite, pick an arbitrary plane
    if abs(np.pi - ang) < 1e-8:
        arb = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        w = normalize(np.cross(a, arb))
        pts = np.array([np.cos(np.pi * ti) * a + np.sin(np.pi * ti) * w for ti in t])
        return pts[:, 0], pts[:, 1], pts[:, 2]
    so = np.sin(ang)
    pts = np.array(
        [(np.sin((1 - ti) * ang) * a + np.sin(ti * ang) * b) / so for ti in t]
    )
    return pts[:, 0], pts[:, 1], pts[:, 2]
