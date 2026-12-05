"""Singularity metrics and thresholds for the spherical five-bar."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Array = np.ndarray


@dataclass(frozen=True)
class SingularityThresholds:
    tau: float = 1e-3
    sigma_q: float = 1e-3
    sigma_x: float = 1e-3


DEFAULT_THRESHOLDS = SingularityThresholds()


@dataclass(frozen=True)
class SingularityFlags:
    tau: float
    sigma_q: float
    sigma_x: float
    near_workspace_boundary: bool
    input_singular: bool
    output_singular: bool

    @property
    def any_singular(self) -> bool:
        return (
            self.near_workspace_boundary
            or self.input_singular
            or self.output_singular
        )


def compute_tau(c1: float, c2: float, gamma: float) -> float:
    """Assembly margin |c3| (0 if discriminant negative)."""
    denom = 1.0 - gamma * gamma
    if abs(denom) < 1e-14:
        return 0.0
    num = 1.0 - (c1 * c1 + c2 * c2 + 2.0 * c1 * c2 * gamma)
    # |c3| = sqrt(num / denom) with denom = 1-γ²; equivalently under radical:
    # c3² = num / denom, and ||u3||² expansion uses factor (1-γ²) in num of radical form
    # Agreed: c3 = ±sqrt( (1 - (c1²+c2²+2 c1 c2 γ)) / (1-γ²) )
    if num < 0.0:
        return 0.0
    return float(np.sqrt(num / denom))


def jacobians(
    u1: Array,
    u2: Array,
    u3: Array,
    u4: Array,
    u5: Array,
    alpha3: float,
) -> tuple[Array, Array]:
    """
    Jx (3×3) ω_p = Jq (3×2) [θ̇1, θ̇4]^T

    Rows:
      (u3×u2)^T ω = ((u2×u1)·u3) θ̇1
      (u4×u5)^T ω = 0
      [u5×(u4×u5)]^T ω = sin²(α3) θ̇4
    """
    u1 = np.asarray(u1, dtype=float).reshape(3)
    u2 = np.asarray(u2, dtype=float).reshape(3)
    u3 = np.asarray(u3, dtype=float).reshape(3)
    u4 = np.asarray(u4, dtype=float).reshape(3)
    u5 = np.asarray(u5, dtype=float).reshape(3)

    row1 = np.cross(u3, u2)
    row2 = np.cross(u4, u5)
    row3 = np.cross(u5, np.cross(u4, u5))
    Jx = np.vstack((row1, row2, row3))

    s2 = np.sin(alpha3) ** 2
    Jq = np.array(
        [
            [float(np.dot(np.cross(u2, u1), u3)), 0.0],
            [0.0, 0.0],
            [0.0, float(s2)],
        ]
    )
    return Jx, Jq


def evaluate_singularity(
    u1: Array,
    u2: Array,
    u3: Array,
    u4: Array,
    u5: Array,
    alpha3: float,
    tau: float,
    thresholds: SingularityThresholds = DEFAULT_THRESHOLDS,
) -> SingularityFlags:
    Jx, _Jq = jacobians(u1, u2, u3, u4, u5, alpha3)
    sigma_q = abs(float(np.dot(np.cross(u2, u1), u3)))
    det_x = float(np.linalg.det(Jx))
    # Normalize by product of row norms to get a scale-aware metric
    row_norms = np.linalg.norm(Jx, axis=1)
    scale = float(np.prod(np.maximum(row_norms, 1e-15)))
    sigma_x = abs(det_x) / scale if scale > 0 else 0.0

    return SingularityFlags(
        tau=float(tau),
        sigma_q=sigma_q,
        sigma_x=sigma_x,
        near_workspace_boundary=tau < thresholds.tau,
        input_singular=sigma_q < thresholds.sigma_q,
        output_singular=sigma_x < thresholds.sigma_x,
    )
