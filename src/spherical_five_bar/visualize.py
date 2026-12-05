"""Build Plotly figure data from MechanismState (no Dash dependency)."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from spherical_five_bar.geometry import great_circle_arc
from spherical_five_bar.manipulability import (
    ManipulabilityAnalysis,
    ellipsoid_boundary,
    principal_axes,
)
from spherical_five_bar.mechanism import MechanismState, SphericalFiveBar
from spherical_five_bar.workspace import (
    base_bisector_axis,
    task_cone_small_circle,
)

# Colors
COLOR_PLATFORM = "#27ae60"
COLOR_BASE = "#f1c40f"  # yellow
COLOR_ALPHA12 = "#2980b9"  # blue
COLOR_ALPHA3 = "#e67e22"  # orange
COLOR_SPHERE = "#ecf0f1"
COLOR_TARGET = "#e67e22"
COLOR_ELLIPSE = "#8e44ad"
COLOR_AXIS1 = "#9b59b6"
COLOR_AXIS2 = "#af7ac5"
COLOR_E1 = "#e74c3c"
COLOR_TASK = "#1abc9c"  # teal task workspace
COLOR_U6 = "#16a085"

# Line widths
WIDTH_ARC_DEFAULT = 5.0
WIDTH_BASE = WIDTH_ARC_DEFAULT * 5.0  # 5× previous base arc


def _sphere_mesh(radius: float = 1.0, density: int = 16) -> tuple[np.ndarray, ...]:
    u = np.linspace(0, 2 * np.pi, density)
    v = np.linspace(0, np.pi, max(density // 2, 8))
    x = radius * np.outer(np.cos(u), np.sin(v)).T
    y = radius * np.outer(np.sin(u), np.sin(v)).T
    z = radius * np.outer(np.ones_like(u), np.cos(v)).T
    return x, y, z


def _line_segment(
    p0: np.ndarray,
    p1: np.ndarray,
    name: str,
    color: str,
    width: float = 5.0,
) -> go.Scatter3d:
    return go.Scatter3d(
        x=[p0[0], p1[0]],
        y=[p0[1], p1[1]],
        z=[p0[2], p1[2]],
        mode="lines",
        line=dict(color=color, width=width),
        name=name,
        hoverinfo="name",
    )


def _arc_trace(
    a: np.ndarray,
    b: np.ndarray,
    name: str,
    color: str,
    width: float = WIDTH_ARC_DEFAULT,
) -> go.Scatter3d:
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return go.Scatter3d(
            x=[None], y=[None], z=[None], mode="lines", name=name, visible=False
        )
    x, y, z = great_circle_arc(a, b)
    return go.Scatter3d(
        x=x,
        y=y,
        z=z,
        mode="lines",
        line=dict(color=color, width=width),
        name=name,
        hoverinfo="name",
    )


def build_figure(
    mech: SphericalFiveBar,
    state: MechanismState,
    alert: bool = False,
    target_tip: np.ndarray | None = None,
    manip: ManipulabilityAnalysis | None = None,
    task_u6: np.ndarray | None = None,
    task_half_angle_deg: float | None = None,
    verify_fail_points: np.ndarray | None = None,
    verify_ok_points: np.ndarray | None = None,
    show_verify_ok: bool = False,
) -> go.Figure:
    """Compose the 3D verification figure.

    Tip e1 arrow sits on the unit sphere and points toward the center.
    Manipulability is shown as a tangent linear-velocity ellipse at e1.
    Task workspace is a cone∩sphere small circle about ``task_u6``.
    Optional tip-reachability overlay from discrete task-grid check.
    """
    fig = go.Figure()
    sx, sy, sz = _sphere_mesh()
    fig.add_trace(
        go.Surface(
            x=sx,
            y=sy,
            z=sz,
            opacity=0.18,
            showscale=False,
            colorscale=[[0, COLOR_SPHERE], [1, COLOR_SPHERE]],
            name="单位球面",
            hoverinfo="skip",
        )
    )

    if state.reachable and np.all(np.isfinite(state.u3)):
        fig.add_trace(
            _arc_trace(state.u2, state.u3, "连杆 α2", COLOR_ALPHA12)
        )
        fig.add_trace(
            _arc_trace(
                state.u3, state.u5, "动平台 α4", COLOR_PLATFORM, width=WIDTH_BASE
            )
        )
        # e1: origin on unit sphere, arrow pointing toward center
        E = state.R @ mech.E0
        e1 = np.asarray(E[:, 0], dtype=float)
        n1 = np.linalg.norm(e1)
        if n1 > 1e-12:
            e1 = e1 / n1
            base = e1  # r = 1 on sphere
            tip = np.zeros(3)  # arrow tip at sphere center
            inward = -e1
            fig.add_trace(
                go.Scatter3d(
                    x=[base[0], tip[0]],
                    y=[base[1], tip[1]],
                    z=[base[2], tip[2]],
                    mode="lines",
                    line=dict(color=COLOR_E1, width=8),
                    name="平台 e1",
                    hoverinfo="name",
                    showlegend=True,
                )
            )
            fig.add_trace(
                go.Cone(
                    x=[tip[0]],
                    y=[tip[1]],
                    z=[tip[2]],
                    u=[inward[0]],
                    v=[inward[1]],
                    w=[inward[2]],
                    sizemode="absolute",
                    sizeref=0.12,
                    anchor="tip",
                    colorscale=[[0, COLOR_E1], [1, COLOR_E1]],
                    showscale=False,
                    name="平台 e1 箭头",
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
    else:
        fig.add_trace(
            go.Scatter3d(
                x=[None],
                y=[None],
                z=[None],
                mode="markers",
                name="不可达",
                marker=dict(size=1),
            )
        )

    if target_tip is not None and np.all(np.isfinite(target_tip)):
        t = np.asarray(target_tip, dtype=float).reshape(3)
        n = np.linalg.norm(t)
        if n > 1e-12:
            t = t / n
            fig.add_trace(
                go.Scatter3d(
                    x=[0.0, t[0]],
                    y=[0.0, t[1]],
                    z=[0.0, t[2]],
                    mode="lines+markers",
                    line=dict(color=COLOR_TARGET, width=7, dash="dash"),
                    marker=dict(size=[2, 7], color=COLOR_TARGET),
                    name="目标 t (IK)",
                    hoverinfo="name",
                    opacity=0.85,
                )
            )

    # Tangent linear-velocity manipulability ellipse at tip p = e1
    if (
        manip is not None
        and manip.valid
        and manip.U is not None
        and manip.p is not None
        and manip.Jv is not None
    ):
        p = np.asarray(manip.p, dtype=float).reshape(3)
        rim = ellipsoid_boundary(manip.U, manip.sigma, center=p)
        if rim is not None:
            bx, by, bz = rim
            fig.add_trace(
                go.Scatter3d(
                    x=bx,
                    y=by,
                    z=bz,
                    mode="lines",
                    line=dict(color=COLOR_ELLIPSE, width=4),
                    name="线速度可操纵性椭圆",
                    hoverinfo="name",
                )
            )
        for i, (direction, half_len) in enumerate(
            principal_axes(manip.U, manip.sigma)
        ):
            p0 = p - half_len * direction
            p1 = p + half_len * direction
            fig.add_trace(
                _line_segment(
                    p0,
                    p1,
                    f"线速度主轴 s{i+1}",
                    COLOR_AXIS1 if i == 0 else COLOR_AXIS2,
                    width=5,
                )
            )

    fig.add_trace(
        _arc_trace(state.u1, state.u4, "基座 β", COLOR_BASE, width=WIDTH_BASE)
    )
    fig.add_trace(
        _arc_trace(state.u1, state.u2, "连杆 α1", COLOR_ALPHA12)
    )
    fig.add_trace(
        _arc_trace(state.u4, state.u5, "连杆 α3", COLOR_ALPHA3)
    )

    # Task workspace: cone about u6 ∩ unit sphere → small circle (+u6 side)
    if task_u6 is None:
        u6 = base_bisector_axis(mech.u1, mech.u4)
    else:
        u6 = np.asarray(task_u6, dtype=float).reshape(3)
        n6 = np.linalg.norm(u6)
        u6 = u6 / n6 if n6 > 1e-12 else base_bisector_axis(mech.u1, mech.u4)
    half_deg = (
        float(task_half_angle_deg)
        if task_half_angle_deg is not None
        else 35.0
    )
    half_deg = float(np.clip(half_deg, 0.5, 89.5))
    fig.add_trace(
        go.Scatter3d(
            x=[0.0, u6[0]],
            y=[0.0, u6[1]],
            z=[0.0, u6[2]],
            mode="lines+markers",
            line=dict(color=COLOR_U6, width=6),
            marker=dict(size=[2, 5], color=COLOR_U6),
            name="任务轴 u6",
            hoverinfo="name",
        )
    )
    sx_c, sy_c, sz_c = task_cone_small_circle(
        u6, half_angle_rad=np.deg2rad(half_deg)
    )
    fig.add_trace(
        go.Scatter3d(
            x=sx_c,
            y=sy_c,
            z=sz_c,
            mode="lines",
            line=dict(color=COLOR_TASK, width=5),
            name=f"任务工作空间 ({half_deg:.1f}°)",
            hoverinfo="name",
        )
    )

    if verify_fail_points is not None and len(verify_fail_points) > 0:
        fp = np.asarray(verify_fail_points, dtype=float).reshape(-1, 3)
        fig.add_trace(
            go.Scatter3d(
                x=fp[:, 0],
                y=fp[:, 1],
                z=fp[:, 2],
                mode="markers",
                marker=dict(size=4, color="#c0392b", symbol="circle"),
                name=f"校核失败 ({len(fp)})",
                hoverinfo="name",
            )
        )
    if (
        show_verify_ok
        and verify_ok_points is not None
        and len(verify_ok_points) > 0
    ):
        op = np.asarray(verify_ok_points, dtype=float).reshape(-1, 3)
        fig.add_trace(
            go.Scatter3d(
                x=op[:, 0],
                y=op[:, 1],
                z=op[:, 2],
                mode="markers",
                marker=dict(size=3, color="#27ae60", opacity=0.55, symbol="circle"),
                name=f"校核可达 ({len(op)})",
                hoverinfo="name",
            )
        )

    bg = "#fdecea" if alert else "#ffffff"
    fig.update_layout(
        scene=dict(
            xaxis=dict(range=[-1.4, 1.4], title="X"),
            yaxis=dict(range=[-1.4, 1.4], title="Y"),
            zaxis=dict(range=[-1.4, 1.4], title="Z"),
            aspectmode="cube",
            bgcolor=bg,
        ),
        margin=dict(l=0, r=0, t=30, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        paper_bgcolor=bg,
        uirevision="mech-scene",
    )
    return fig
