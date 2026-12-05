"""Spherical five-bar mechanism: zero pose, FK, IK, passive joints, Jacobian."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from spherical_five_bar.geometry import (
    normalize,
    orthonormal_frame_from_u3_u5,
    paden_kahan_1,
    project_perp,
    rodrigues,
    solve_a_cos_b_sin_eq_c,
)
from spherical_five_bar.singularity import (
    DEFAULT_THRESHOLDS,
    SingularityFlags,
    SingularityThresholds,
    compute_tau,
    evaluate_singularity,
    jacobians,
)

Array = np.ndarray


@dataclass(frozen=True)
class IKSolution:
    theta1: float
    theta4: float
    branch: int


@dataclass(frozen=True)
class MechanismState:
    theta1: float
    theta2: float
    theta4: float
    theta5: float
    u1: Array
    u2: Array
    u3: Array
    u4: Array
    u5: Array
    R: Array
    assembly_mode: int
    reachable: bool
    singularity: SingularityFlags


def _nan_vec() -> Array:
    return np.full(3, np.nan)


def _nan_mat() -> Array:
    return np.full((3, 3), np.nan)


@dataclass(frozen=True)
class MechanismParams:
    alpha1: float
    alpha2: float
    alpha3: float
    alpha4: float
    beta: float

    @staticmethod
    def defaults() -> MechanismParams:
        d = np.deg2rad(60.0)
        return MechanismParams(
            alpha1=d,
            alpha2=d,
            alpha3=d,
            alpha4=d,
            beta=np.deg2rad(90.0),
        )


def _local_base_frame(u1: Array) -> tuple[Array, Array, Array]:
    """Orthonormal (e_x, e_y, u1); for u1=+z recovers e_x=+x, e_y=+y."""
    u1 = normalize(u1)
    for ref in (
        np.array([0.0, 1.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
    ):
        ex = np.cross(ref, u1)
        n = float(np.linalg.norm(ex))
        if n > 1e-8:
            ex = ex / n
            ey = np.cross(u1, ex)
            return ex, ey, u1
    raise ValueError("cannot build local frame about base axis")


class SphericalFiveBar:
    """2-DOF spherical five-bar with unit-vector geometric kinematics."""

    def __init__(
        self,
        params: MechanismParams | None = None,
        thresholds: SingularityThresholds = DEFAULT_THRESHOLDS,
        base_axis: Array | None = None,
    ) -> None:
        self.params = params or MechanismParams.defaults()
        self.thresholds = thresholds
        # Used only when |β|≈0: coincident bases u1=u4=normalize(base_axis)
        self.base_axis = (
            normalize(base_axis)
            if base_axis is not None
            else np.array([0.0, 0.0, 1.0])
        )
        self.n14_zero: Array | None = None
        self.u1, self.u4, self.u20, self.u50, self.u30, self.E0 = self._build_zero_pose()

    def _build_zero_pose(
        self,
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        p = self.params
        # β→0: u1=u4=base_axis (default +z); local frame replaces world xz/y
        if abs(float(p.beta)) < 1e-12:
            u1 = normalize(self.base_axis)
            u4 = u1.copy()
            ex, ey, _ = _local_base_frame(u1)
            n14 = ey
            u20 = np.cos(p.alpha1) * u1 + np.sin(p.alpha1) * ex
        else:
            u1 = np.array([0.0, 0.0, 1.0])
            u4 = np.array([np.sin(p.beta), 0.0, np.cos(p.beta)])
            # u20: rotate u1 about +y by α1
            u20 = np.array([np.sin(p.alpha1), 0.0, np.cos(p.alpha1)])
            n14 = np.cross(u1, u4)
            n14_norm = np.linalg.norm(n14)
            if n14_norm < 1e-14:
                raise ValueError("u1 and u4 are parallel; invalid beta")
            n14 = n14 / n14_norm
        self.n14_zero = n14
        u50 = rodrigues(n14, p.alpha3, u4)

        u30 = self._solve_u3(
            u20,
            u50,
            assembly_mode=+1,
            require_real=True,
            preferred_perp=n14,
        )
        E0 = orthonormal_frame_from_u3_u5(u30, u50)

        # Sanity: fixed angles (1e-8: near β→0 the u2∥u5 solve is mildly ill-conditioned)
        _ang_eps = 1e-8
        if abs(np.dot(u1, u4) - np.cos(p.beta)) > _ang_eps:
            raise ValueError("Zero pose violates base angle beta")
        if abs(np.dot(u1, u20) - np.cos(p.alpha1)) > _ang_eps:
            raise ValueError("Zero pose violates alpha1")
        if abs(np.dot(u4, u50) - np.cos(p.alpha3)) > _ang_eps:
            raise ValueError("Zero pose violates alpha3")
        if abs(np.dot(u20, u30) - np.cos(p.alpha2)) > _ang_eps:
            raise ValueError("Zero pose violates alpha2")
        if abs(np.dot(u30, u50) - np.cos(p.alpha4)) > _ang_eps:
            raise ValueError("Zero pose violates alpha4")

        return u1, u4, u20, u50, u30, E0

    def _solve_u3(
        self,
        u2: Array,
        u5: Array,
        assembly_mode: int,
        require_real: bool = False,
        preferred_perp: Array | None = None,
    ) -> Array | None:
        """Solve u3 from u2·u3=cos α2, u5·u3=cos α4, ||u3||=1."""
        if assembly_mode not in (+1, -1):
            raise ValueError("assembly_mode must be +1 or -1")
        p = self.params
        u2 = normalize(u2)
        u5 = normalize(u5)
        gamma = float(np.dot(u2, u5))
        denom = 1.0 - gamma * gamma
        if abs(denom) < 1e-14:
            return self._solve_u3_parallel_u2_u5(
                u2,
                gamma,
                assembly_mode,
                require_real=require_real,
                preferred_perp=preferred_perp,
            )
        c1 = (np.cos(p.alpha2) - gamma * np.cos(p.alpha4)) / denom
        c2 = (np.cos(p.alpha4) - gamma * np.cos(p.alpha2)) / denom
        tau = compute_tau(c1, c2, gamma)
        # tau == |c3|; radical must be non-negative
        rad = 1.0 - (c1 * c1 + c2 * c2 + 2.0 * c1 * c2 * gamma)
        if rad < -1e-12:
            if require_real:
                raise ValueError("Zero pose not assemblable: negative discriminant")
            return None
        rad = max(0.0, rad)
        c3 = float(assembly_mode) * np.sqrt(rad / denom)
        u3 = c1 * u2 + c2 * u5 + c3 * np.cross(u2, u5)
        return normalize(u3)

    def _solve_u3_parallel_u2_u5(
        self,
        u2: Array,
        gamma: float,
        assembly_mode: int,
        require_real: bool = False,
        preferred_perp: Array | None = None,
    ) -> Array | None:
        """
        Degenerate cone intersection when u2 ∥ u5.

        Same-sense (γ≈+1, α2≈α4): circle; pick the β→0⁺ continuous branch
        u3 = cosα2·u2 ± sinα2·ê with ê from n14 / +y (then +x) off u2.
        """
        p = self.params
        ca2, ca4 = float(np.cos(p.alpha2)), float(np.cos(p.alpha4))
        if gamma >= 0.0:
            if abs(ca2 - ca4) > 1e-8:
                if require_real:
                    raise ValueError(
                        "Zero pose not assemblable: u2∥u5 but α2/α4 incompatible"
                    )
                return None
            ca, sa = ca2, float(np.sin(p.alpha2))
            refs: list[Array] = []
            if preferred_perp is not None:
                refs.append(np.asarray(preferred_perp, dtype=float).reshape(3))
            elif self.n14_zero is not None:
                refs.append(np.asarray(self.n14_zero, dtype=float).reshape(3))
            refs.extend(
                [
                    np.array([0.0, 1.0, 0.0]),
                    np.array([1.0, 0.0, 0.0]),
                    np.array([0.0, 0.0, 1.0]),
                ]
            )
            perp = None
            for ref in refs:
                w = ref - float(np.dot(ref, u2)) * u2
                n = float(np.linalg.norm(w))
                if n > 1e-10:
                    perp = w / n
                    break
            if perp is None:
                if require_real:
                    raise ValueError("Zero pose not assemblable: cannot span cone")
                return None
            return normalize(ca * u2 + float(assembly_mode) * sa * perp)

        # Anti-parallel u2 ≈ -u5
        if abs(ca2 + ca4) > 1e-8:
            if require_real:
                raise ValueError(
                    "Zero pose not assemblable: u2∥−u5 but α2/α4 incompatible"
                )
            return None
        if require_real:
            raise ValueError("Zero pose not assemblable: antiparallel u2/u5")
        return None

    def _u3_coefficients(self, u2: Array, u5: Array) -> tuple[float, float, float, float]:
        p = self.params
        gamma = float(np.dot(u2, u5))
        denom = 1.0 - gamma * gamma
        if abs(denom) < 1e-14:
            return gamma, np.nan, np.nan, 0.0
        c1 = (np.cos(p.alpha2) - gamma * np.cos(p.alpha4)) / denom
        c2 = (np.cos(p.alpha4) - gamma * np.cos(p.alpha2)) / denom
        tau = compute_tau(c1, c2, gamma)
        return gamma, c1, c2, tau

    def forward(
        self,
        theta1: float,
        theta4: float,
        assembly_mode: int = +1,
    ) -> MechanismState:
        u1 = self.u1
        u4 = self.u4
        u2 = rodrigues(u1, theta1, self.u20)
        u5 = rodrigues(u4, theta4, self.u50)
        gamma, c1, c2, tau = self._u3_coefficients(u2, u5)

        u3 = self._solve_u3(u2, u5, assembly_mode=assembly_mode, require_real=False)
        if u3 is None:
            sing = SingularityFlags(
                tau=0.0 if not np.isfinite(tau) else float(tau),
                sigma_q=0.0,
                sigma_x=0.0,
                near_workspace_boundary=True,
                input_singular=False,
                output_singular=False,
            )
            return MechanismState(
                theta1=float(theta1),
                theta2=float("nan"),
                theta4=float(theta4),
                theta5=float("nan"),
                u1=u1.copy(),
                u2=u2,
                u3=_nan_vec(),
                u4=u4.copy(),
                u5=u5,
                R=_nan_mat(),
                assembly_mode=int(assembly_mode),
                reachable=False,
                singularity=sing,
            )

        E = orthonormal_frame_from_u3_u5(u3, u5)
        R = E @ self.E0.T

        theta2 = self._theta2(theta1, u2, u3)
        theta5 = self._theta5(u5)

        sing = evaluate_singularity(
            u1, u2, u3, u4, u5, self.params.alpha3, tau, self.thresholds
        )
        return MechanismState(
            theta1=float(theta1),
            theta2=float(theta2),
            theta4=float(theta4),
            theta5=float(theta5),
            u1=u1.copy(),
            u2=u2,
            u3=u3,
            u4=u4.copy(),
            u5=u5,
            R=R,
            assembly_mode=int(assembly_mode),
            reachable=True,
            singularity=sing,
        )

    def _theta2(self, theta1: float, u2: Array, u3: Array) -> float:
        u3_ref = rodrigues(self.u1, theta1, self.u30)
        return paden_kahan_1(u2, u3_ref, u3)

    def _theta5(self, u5: Array) -> float:
        # Agreed PK1 using u4 projections; project a0 onto ⟂u5 for robustness
        a0 = project_perp(self.u4, self.u50)
        a = project_perp(self.u4, u5)
        a0_on_plane = project_perp(a0, u5)
        return paden_kahan_1(u5, a0_on_plane, a)

    def inverse(self, R: Array, assembly_mode: int = +1) -> list[IKSolution]:
        """
        IK from platform attitude R.

        θ4 unique (PK1); θ1 up to two branches, sorted ascending and numbered 0,1.
        """
        R = np.asarray(R, dtype=float).reshape(3, 3)
        u3 = R @ self.u30
        u5 = R @ self.u50
        u3 = normalize(u3)
        u5 = normalize(u5)

        # Verify platform angle
        # θ4: PK1 about u4 taking u50 -> u5
        theta4 = paden_kahan_1(self.u4, self.u50, u5)

        # θ1 from A cos + B sin + C = 0
        u1 = self.u1
        u20 = self.u20
        A = float(np.dot(project_perp(u20, u1), u3))
        B = float(np.dot(np.cross(u1, u20), u3))
        C = float(np.dot(u1, u20) * np.dot(u1, u3) - np.cos(self.params.alpha2))
        theta1_list = solve_a_cos_b_sin_eq_c(A, B, C)

        # Keep only solutions consistent with assembly_mode (FK check)
        solutions: list[IKSolution] = []
        for th1 in theta1_list:
            st = self.forward(th1, theta4, assembly_mode=assembly_mode)
            if not st.reachable:
                continue
            # Attitude match
            err = np.linalg.norm(st.R @ R.T - np.eye(3), ord="fro")
            if err < 1e-5:
                solutions.append(IKSolution(theta1=th1, theta4=theta4, branch=-1))

        # If assembly filter emptied but raw θ1 exist, still return raw PK/trig solutions
        if not solutions and theta1_list:
            for th1 in theta1_list:
                solutions.append(IKSolution(theta1=th1, theta4=theta4, branch=-1))

        solutions.sort(key=lambda s: s.theta1)
        return [
            IKSolution(theta1=s.theta1, theta4=s.theta4, branch=i)
            for i, s in enumerate(solutions)
        ]

    def inverse_from_tip(
        self,
        tip: Array,
        assembly_mode: int = +1,
        align_tol: float = 1e-5,
    ) -> list[IKSolution]:
        """
        IK from moving-platform tip direction t ≈ u3 (2-DOF command).

        Solves θ1 from u2(θ1)·t = cos α2, then θ4 from u5(θ4)·t = cos α4,
        filters with FK + assembly_mode so reconstructed u3 aligns with tip.
        """
        t = normalize(tip)
        u1, u20 = self.u1, self.u20
        u4, u50 = self.u4, self.u50
        ca2 = np.cos(self.params.alpha2)
        ca4 = np.cos(self.params.alpha4)

        A1 = float(np.dot(project_perp(u20, u1), t))
        B1 = float(np.dot(np.cross(u1, u20), t))
        C1 = float(np.dot(u1, u20) * np.dot(u1, t) - ca2)
        theta1_list = solve_a_cos_b_sin_eq_c(A1, B1, C1)

        A4 = float(np.dot(project_perp(u50, u4), t))
        B4 = float(np.dot(np.cross(u4, u50), t))
        C4 = float(np.dot(u4, u50) * np.dot(u4, t) - ca4)
        theta4_list = solve_a_cos_b_sin_eq_c(A4, B4, C4)

        raw: list[IKSolution] = []
        for th1 in theta1_list:
            for th4 in theta4_list:
                st = self.forward(th1, th4, assembly_mode=assembly_mode)
                if not st.reachable:
                    continue
                if float(np.dot(st.u3, t)) >= 1.0 - align_tol:
                    raw.append(IKSolution(theta1=th1, theta4=th4, branch=-1))

        raw.sort(key=lambda s: (s.theta1, s.theta4))
        # Deduplicate near-identical joint pairs
        unique: list[IKSolution] = []
        for s in raw:
            if any(
                abs(np.arctan2(np.sin(s.theta1 - u.theta1), np.cos(s.theta1 - u.theta1)))
                < 1e-8
                and abs(
                    np.arctan2(np.sin(s.theta4 - u.theta4), np.cos(s.theta4 - u.theta4))
                )
                < 1e-8
                for u in unique
            ):
                continue
            unique.append(s)

        return [
            IKSolution(theta1=s.theta1, theta4=s.theta4, branch=i)
            for i, s in enumerate(unique)
        ]

    def jacobians_at(self, state: MechanismState) -> tuple[Array, Array]:
        if not state.reachable:
            raise ValueError("Cannot form Jacobians for unreachable state")
        return jacobians(
            state.u1, state.u2, state.u3, state.u4, state.u5, self.params.alpha3
        )
