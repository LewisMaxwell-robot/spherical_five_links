"""Dash interactive verification app (Chinese UI).

FK mode: drag θ1,θ4. IK mode: drag tip (φ,ψ). Sliders use updatemode=drag
with a ~16.7 ms clientside throttle (target 60 Hz).

Slider values are never written by the callback that consumes drag-cmd, so
there is no Dash dependency cycle (drag-cmd ↔ slider.value).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from dash import Dash, Input, Output, State, callback_context, dcc, html, no_update
from dash.exceptions import PreventUpdate

_ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"

from spherical_five_bar import (
    SphericalFiveBar,
    analyze_state,
    format_matrix,
    global_dexterity_omega,
    spherical_to_tip,
    tip_to_spherical,
)
from spherical_five_bar.params import (
    ALPHA_DEG_MIN,
    ANGLE_DEG_MAX,
    ANGLE_DEG_STEP,
    BETA_DEG_MIN,
    defaults_deg,
    format_params_deg,
    params_from_degrees,
    try_build,
)
from spherical_five_bar.visualize import build_figure
from spherical_five_bar.workspace import (
    TASK_CONE_HALF_ANGLE_DEG,
    base_bisector_axis,
    task_cone_grid,
    verify_tip_reachability,
)

_PROGRESS_WRAP_HIDDEN = {"display": "none", "marginTop": "8px"}
_PROGRESS_WRAP_VISIBLE = {"display": "block", "marginTop": "8px"}
_PROGRESS_TRACK_STYLE = {
    "background": "#e8e8e8",
    "borderRadius": "4px",
    "height": "10px",
    "overflow": "hidden",
}
_PROGRESS_FILL_BASE = {
    "height": "100%",
    "width": "0%",
    "background": "#2980b9",
    "borderRadius": "4px",
}

def _verify_summary(data: dict) -> html.Div:
    n_fail = int(data["n_fail"])
    all_ok = n_fail == 0 and int(data["total"]) > 0
    verdict = "全部可达" if all_ok else "存在不可达点"
    color = "#1e8449" if all_ok else "#c0392b"
    g = data.get("G_omega")
    n_g = int(data.get("G_N", 0) or 0)
    n_reach = int(data.get("G_n_reachable", 0) or 0)
    n_zero = int(data.get("G_n_zero_mu", 0) or 0)
    g_mode = data.get("G_mode")
    if g is None or n_g <= 0 or not np.isfinite(float(g)):
        g_line = f"全局灵巧度 G_ω: —（空网格, mode={g_mode}）"
    else:
        g_line = (
            f"全局灵巧度 G_ω={float(g):.6f}  "
            f"(全网格 mean(μ_ω), 不可达计 μ=0; μ_ω=σ₂/σ₁; "
            f"N={n_g}, 可达={n_reach}, μ=0 点数={n_zero}, mode={g_mode:+d})"
        )
    return html.Div(
        [
            html.Div(
                f"校核结果: {verdict}",
                style={"color": color, "fontWeight": "bold"},
            ),
            html.Div(
                f"网格点数={data['total']}  可达={data['n_ok']}  "
                f"失败={n_fail}  mode={tuple(data['modes'])}  "
                f"Δγ={data['d_gamma']:g}°  Δλ={data['d_lambda']:g}°  "
                f"α={data['half']:g}°"
            ),
            html.Div(g_line, style={"marginTop": "4px"}),
        ]
    )


MECH = SphericalFiveBar()
_PHI0, _PSI0 = tip_to_spherical(MECH.u30)
_U6_DEFAULT = base_bisector_axis(MECH.u1, MECH.u4)
_U6_PHI0, _U6_PSI0 = tip_to_spherical(_U6_DEFAULT)
_GEOM0 = defaults_deg()


def _zero_tip_deg(mech: SphericalFiveBar) -> tuple[float, float]:
    phi, psi = tip_to_spherical(mech.u30)
    return float(np.rad2deg(phi)), float(np.rad2deg(psi))


def _geom_slider(
    label: str,
    slider_id: str,
    value: float,
    *,
    min_deg: float = ALPHA_DEG_MIN,
    max_deg: float = ANGLE_DEG_MAX,
) -> html.Div:
    marks = {
        int(min_deg): f"{min_deg:.0f}",
        60: "60",
        90: "90",
        120: "120",
        int(max_deg): f"{max_deg:.0f}",
    }
    if min_deg <= 0:
        marks[0] = "0"
    return html.Div(
        [
            html.Label(label),
            dcc.Slider(
                id=slider_id,
                min=min_deg,
                max=max_deg,
                step=ANGLE_DEG_STEP,
                value=float(value),
                marks=marks,
                tooltip={"placement": "bottom", "always_visible": True},
            ),
        ],
        style={"marginBottom": "4px"},
    )


def _fmt_deg(rad: float) -> str:
    if rad is None or not np.isfinite(rad):
        return "—"
    return f"{np.rad2deg(rad):.3f}°"


def _ang_dist(a: float, b: float) -> float:
    return float(abs(np.arctan2(np.sin(a - b), np.cos(a - b))))


def _pick_solution(sols, last_th1: float, last_th4: float, branch: int):
    """Return (solution_or_None, locked_branch_lost)."""
    if not sols:
        return None, branch >= 0
    if branch >= 0:
        if branch < len(sols):
            return sols[branch], False
        dists = [
            _ang_dist(s.theta1, last_th1) + _ang_dist(s.theta4, last_th4) for s in sols
        ]
        return sols[int(np.argmin(dists))], True
    dists = [
        _ang_dist(s.theta1, last_th1) + _ang_dist(s.theta4, last_th4) for s in sols
    ]
    return sols[int(np.argmin(dists))], False


def _status_children(
    state,
    mode: str,
    ik_text: str,
    err_text: str,
    branch: int,
    extra: str | None = None,
) -> list:
    s = state.singularity
    alert = (not state.reachable) or s.any_singular or bool(extra)
    color = "#c0392b" if alert else "#1e8449"
    mode_label = "驱动 FK" if mode == "fk" else "姿态 IK"
    lines = [
        html.Div(
            f"模式: {mode_label}  |  可达: {'是' if state.reachable else '否'}",
            style={"color": color},
        ),
        html.Div(
            f"θ1={_fmt_deg(state.theta1)}  θ2={_fmt_deg(state.theta2)}  "
            f"θ4={_fmt_deg(state.theta4)}  θ5={_fmt_deg(state.theta5)}"
        ),
        html.Div(f"装配 mode={state.assembly_mode:+d}  分支 branch={branch}"),
        html.Div(f"τ={s.tau:.4e}  σq={s.sigma_q:.4e}  σx={s.sigma_x:.4e}"),
        html.Div(ik_text),
        html.Div(err_text, style={"color": color}),
    ]
    flags = []
    if not state.reachable:
        flags.append("不可到达")
    if s.near_workspace_boundary:
        flags.append("工作空间边界")
    if s.input_singular:
        flags.append("输入奇异")
    if s.output_singular:
        flags.append("输出奇异")
    if extra:
        flags.append(extra)
    if flags:
        lines.append(
            html.Div(
                "告警: " + " / ".join(flags),
                style={"color": "#c0392b", "fontWeight": "bold"},
            )
        )
    return lines


def _manip_panel_text(an) -> str:
    if an is None:
        return "可操纵性分析: （构型不可达，无雅可比）"
    lines = [
        "—— 原始雅可比 ——",
        "Jx (3×3):",
        format_matrix(an.Jx),
        "Jq (3×2):",
        format_matrix(an.Jq),
        f"|det(Jx)| = {abs(an.det_Jx):.6e}",
        "",
        "—— 缩减雅可比 J = Jx⁻¹ Jq（角速度，参考）——",
    ]
    if not an.valid or an.J is None:
        lines.append("  (Jx 近奇异，缩减 J / 椭球不可用)")
        return "\n".join(lines)
    lines.append("J (3×2):")
    lines.append(format_matrix(an.J))
    if len(an.sigma_omega) >= 2:
        lines.append(
            f"角速度奇异值: s1={an.sigma_omega[0]:.6e}  "
            f"s2={an.sigma_omega[1]:.6e}  "
            f"w={an.w_omega:.6e}  κ={an.kappa_omega:.6e}"
        )
    lines.append("")
    lines.append("—— 线速度 Jv（e1 落点切平面，主显示）——")
    if an.Jv is None:
        lines.append("  (无 tip / Jv)")
        return "\n".join(lines)
    lines.append("Jv (3×2),  v = w × e1 = Jv q_dot:")
    lines.append(format_matrix(an.Jv))
    if len(an.sigma) >= 2:
        lines.append(f"线速度奇异值: s1={an.sigma[0]:.6e}  s2={an.sigma[1]:.6e}")
        lines.append(
            f"可操纵性 w=s1·s2={an.w:.6e}  条件数 κ=s1/s2={an.kappa:.6e}"
        )
    elif len(an.sigma) == 1:
        lines.append(f"线速度奇异值: s1={an.sigma[0]:.6e}  s2=—")
        lines.append("可操纵性 w=0  条件数 κ=∞")
    else:
        lines.append("线速度奇异值: （无）")
    return "\n".join(lines)


def create_app() -> Dash:
    app = Dash(__name__, assets_folder=str(_ASSETS_DIR))
    p = MECH.params
    app.layout = html.Div(
        [
            html.H2("球面五杆机构 — 运动学交互验证"),
            html.Div(
                id="geom-summary",
                children=format_params_deg(p),
                style={"marginBottom": "12px", "color": "#555"},
            ),
            dcc.Store(
                id="last-reachable",
                data={
                    "theta1": 0.0,
                    "theta4": 0.0,
                    "phi": float(np.rad2deg(_PHI0)),
                    "psi": float(np.rad2deg(_PSI0)),
                },
            ),
            dcc.Store(id="drag-cmd", data=None),
            dcc.Store(id="geom-epoch", data=0),
            html.Div(
                [
                    # Left: controls + status + Jacobian
                    html.Div(
                        [
                            html.H4("机构几何", style={"margin": "0 0 8px"}),
                            _geom_slider("α1 (度)", "alpha1-deg", _GEOM0.alpha1),
                            _geom_slider("α2 (度)", "alpha2-deg", _GEOM0.alpha2),
                            _geom_slider("α3 (度)", "alpha3-deg", _GEOM0.alpha3),
                            _geom_slider("α4 (度)", "alpha4-deg", _GEOM0.alpha4),
                            _geom_slider(
                                "β (度)",
                                "beta-deg",
                                _GEOM0.beta,
                                min_deg=BETA_DEG_MIN,
                            ),
                            html.Div(
                                [
                                    html.Button(
                                        "应用几何",
                                        id="geom-apply-btn",
                                        n_clicks=0,
                                        style={
                                            "padding": "8px 14px",
                                            "cursor": "pointer",
                                            "marginRight": "8px",
                                        },
                                    ),
                                    html.Button(
                                        "恢复默认",
                                        id="geom-reset-btn",
                                        n_clicks=0,
                                        style={
                                            "padding": "8px 14px",
                                            "cursor": "pointer",
                                        },
                                    ),
                                ],
                                style={"marginTop": "8px"},
                            ),
                            html.Div(
                                id="geom-status",
                                children="滑条改完后点「应用几何」生效。",
                                style={
                                    "marginTop": "8px",
                                    "marginBottom": "12px",
                                    "fontSize": "12px",
                                    "color": "#555",
                                    "fontFamily": "monospace",
                                    "whiteSpace": "pre-wrap",
                                },
                            ),
                            html.Div(
                                [
                                    html.Label(
                                        "控制模式", style={"marginRight": "8px"}
                                    ),
                                    dcc.RadioItems(
                                        id="control-mode",
                                        options=[
                                            {
                                                "label": "驱动 FK (θ1,θ4)",
                                                "value": "fk",
                                            },
                                            {
                                                "label": "姿态 IK (φ,ψ)",
                                                "value": "ik",
                                            },
                                        ],
                                        value="fk",
                                        inline=True,
                                    ),
                                ],
                                style={"marginBottom": "12px"},
                            ),
                            html.H4("驱动角", style={"margin": "8px 0"}),
                            html.Label("θ1 (度)"),
                            dcc.Slider(
                                id="theta1-deg",
                                min=-180,
                                max=180,
                                step=0.5,
                                value=0.0,
                                marks={i: str(i) for i in range(-180, 181, 60)},
                                tooltip={
                                    "placement": "bottom",
                                    "always_visible": True,
                                },
                                updatemode="drag",
                            ),
                            html.Label("θ4 (度)"),
                            dcc.Slider(
                                id="theta4-deg",
                                min=-180,
                                max=180,
                                step=0.5,
                                value=0.0,
                                marks={i: str(i) for i in range(-180, 181, 60)},
                                tooltip={
                                    "placement": "bottom",
                                    "always_visible": True,
                                },
                                updatemode="drag",
                            ),
                            html.Div(
                                id="fk-echo",
                                style={
                                    "color": "#666",
                                    "fontSize": "13px",
                                    "marginBottom": "8px",
                                },
                            ),
                            html.H4("动平台指向", style={"margin": "16px 0 8px"}),
                            html.Label("方位角 φ (度)"),
                            dcc.Slider(
                                id="phi-deg",
                                min=-180,
                                max=180,
                                step=0.5,
                                value=float(np.rad2deg(_PHI0)),
                                marks={i: str(i) for i in range(-180, 181, 60)},
                                tooltip={
                                    "placement": "bottom",
                                    "always_visible": True,
                                },
                                updatemode="drag",
                                disabled=True,
                            ),
                            html.Label("仰角 ψ (度)"),
                            dcc.Slider(
                                id="psi-deg",
                                min=-90,
                                max=90,
                                step=0.5,
                                value=float(np.rad2deg(_PSI0)),
                                marks={i: str(i) for i in range(-90, 91, 30)},
                                tooltip={
                                    "placement": "bottom",
                                    "always_visible": True,
                                },
                                updatemode="drag",
                                disabled=True,
                            ),
                            html.Div(
                                id="ik-echo",
                                style={
                                    "color": "#666",
                                    "fontSize": "13px",
                                    "marginBottom": "8px",
                                },
                            ),
                            html.Div(
                                [
                                    html.Label(
                                        "装配构型 assembly_mode",
                                        style={"marginRight": "8px"},
                                    ),
                                    dcc.RadioItems(
                                        id="assembly-mode",
                                        options=[
                                            {"label": "+1", "value": 1},
                                            {"label": "-1", "value": -1},
                                        ],
                                        value=1,
                                        inline=True,
                                    ),
                                ],
                                style={"marginTop": "10px"},
                            ),
                            html.Div(
                                [
                                    html.Label(
                                        "解分支 branch", style={"marginRight": "8px"}
                                    ),
                                    dcc.Dropdown(
                                        id="branch",
                                        options=[
                                            {"label": "自动(连续)", "value": -1}
                                        ],
                                        value=-1,
                                        clearable=False,
                                        style={"width": "100%", "maxWidth": "280px"},
                                    ),
                                ],
                                style={"marginTop": "10px"},
                            ),
                            html.H4("任务工作空间", style={"margin": "16px 0 8px"}),
                            html.Div(
                                f"默认 u6=基座角平分 "
                                f"(φ={np.rad2deg(_U6_PHI0):.1f}°, "
                                f"ψ={np.rad2deg(_U6_PSI0):.1f}°), "
                                f"半角={TASK_CONE_HALF_ANGLE_DEG:.0f}°",
                                style={
                                    "color": "#666",
                                    "fontSize": "12px",
                                    "marginBottom": "6px",
                                },
                            ),
                            html.Label("半角 α_task (度)"),
                            dcc.Slider(
                                id="task-half-deg",
                                min=1,
                                max=89,
                                step=0.5,
                                value=float(TASK_CONE_HALF_ANGLE_DEG),
                                marks={i: str(i) for i in (1, 15, 35, 60, 89)},
                                tooltip={
                                    "placement": "bottom",
                                    "always_visible": True,
                                },
                                updatemode="drag",
                            ),
                            html.Label("u6 方位角 φ (度)"),
                            dcc.Slider(
                                id="task-phi-deg",
                                min=-180,
                                max=180,
                                step=0.5,
                                value=float(np.rad2deg(_U6_PHI0)),
                                marks={i: str(i) for i in range(-180, 181, 60)},
                                tooltip={
                                    "placement": "bottom",
                                    "always_visible": True,
                                },
                                updatemode="drag",
                            ),
                            html.Label("u6 仰角 ψ (度)"),
                            dcc.Slider(
                                id="task-psi-deg",
                                min=-90,
                                max=90,
                                step=0.5,
                                value=float(np.rad2deg(_U6_PSI0)),
                                marks={i: str(i) for i in range(-90, 91, 30)},
                                tooltip={
                                    "placement": "bottom",
                                    "always_visible": True,
                                },
                                updatemode="drag",
                            ),
                            html.Label("网格 Δγ (度，相对 u6)"),
                            dcc.Slider(
                                id="task-dgamma-deg",
                                min=1,
                                max=20,
                                step=1,
                                value=5,
                                marks={i: str(i) for i in (1, 5, 10, 20)},
                                tooltip={
                                    "placement": "bottom",
                                    "always_visible": True,
                                },
                            ),
                            html.Label("网格 Δλ (度，绕 u6)"),
                            dcc.Slider(
                                id="task-dlambda-deg",
                                min=5,
                                max=45,
                                step=5,
                                value=10,
                                marks={i: str(i) for i in (5, 10, 15, 30, 45)},
                                tooltip={
                                    "placement": "bottom",
                                    "always_visible": True,
                                },
                            ),
                            html.Div(
                                [
                                    dcc.Checklist(
                                        id="task-dual-mode",
                                        options=[
                                            {
                                                "label": "装配 ±1 并集（任一可达即过）",
                                                "value": "dual",
                                            }
                                        ],
                                        value=[],
                                        style={"marginRight": "12px"},
                                    ),
                                    dcc.Checklist(
                                        id="task-show-ok",
                                        options=[
                                            {
                                                "label": "显示可达点（绿）",
                                                "value": "show",
                                            }
                                        ],
                                        value=[],
                                    ),
                                ],
                                style={
                                    "display": "flex",
                                    "flexWrap": "wrap",
                                    "gap": "8px",
                                    "marginTop": "8px",
                                },
                            ),
                            html.Button(
                                "运行任务空间校核",
                                id="task-verify-btn",
                                n_clicks=0,
                                style={
                                    "marginTop": "10px",
                                    "padding": "8px 14px",
                                    "cursor": "pointer",
                                },
                            ),
                            html.Div(
                                id="task-verify-progress-wrap",
                                style=dict(_PROGRESS_WRAP_HIDDEN),
                                children=[
                                    html.Div(
                                        style=dict(_PROGRESS_TRACK_STYLE),
                                        children=[
                                            html.Div(
                                                id="task-verify-progress-fill",
                                                className="",
                                                style=dict(_PROGRESS_FILL_BASE),
                                            )
                                        ],
                                    ),
                                    html.Div(
                                        id="task-verify-progress-label",
                                        children="",
                                        style={
                                            "fontSize": "12px",
                                            "marginTop": "4px",
                                            "fontFamily": "monospace",
                                            "color": "#555",
                                        },
                                    ),
                                ],
                            ),
                            html.Div(
                                id="task-verify-summary",
                                style={
                                    "marginTop": "8px",
                                    "fontFamily": "monospace",
                                    "fontSize": "12px",
                                    "whiteSpace": "pre-wrap",
                                },
                            ),
                            dcc.Store(id="task-verify-result", data=None),
                            html.Div(
                                id="status",
                                style={
                                    "margin": "12px 0",
                                    "fontFamily": "monospace",
                                    "fontSize": "12px",
                                },
                            ),
                            html.H4(
                                "雅可比 / 奇异值 / 可操纵性",
                                style={"margin": "8px 0"},
                            ),
                            html.Pre(
                                id="jacobian-panel",
                                style={
                                    "background": "#f7f7f9",
                                    "padding": "12px",
                                    "border": "1px solid #ddd",
                                    "borderRadius": "4px",
                                    "overflowX": "auto",
                                    "fontSize": "12px",
                                    "lineHeight": "1.35",
                                    "maxHeight": "42vh",
                                    "overflowY": "auto",
                                },
                            ),
                        ],
                        style={
                            "flex": "1 1 48%",
                            "minWidth": "320px",
                            "maxWidth": "52%",
                            "paddingRight": "16px",
                            "boxSizing": "border-box",
                            "overflowY": "auto",
                            "maxHeight": "calc(100vh - 120px)",
                        },
                    ),
                    # Right: 3D model
                    html.Div(
                        [
                            dcc.Graph(
                                id="mech-graph",
                                style={"height": "calc(100vh - 120px)", "minHeight": "560px"},
                                config={"displayModeBar": True, "responsive": True},
                            )
                        ],
                        style={
                            "flex": "1 1 48%",
                            "minWidth": "320px",
                            "boxSizing": "border-box",
                        },
                    ),
                ],
                style={
                    "display": "flex",
                    "flexDirection": "row",
                    "flexWrap": "wrap",
                    "alignItems": "flex-start",
                    "gap": "8px",
                    "width": "100%",
                },
            ),
        ],
        style={"padding": "16px", "fontFamily": "sans-serif", "boxSizing": "border-box"},
    )

    # Throttle only — never written back by the consumers of drag-cmd
    app.clientside_callback(
        """
        function(th1, th4, phi, psi, taskHalf, taskPhi, taskPsi) {
            if (!window._sflDebounce) { window._sflDebounce = {}; }
            return new Promise(function(resolve) {
                clearTimeout(window._sflDebounce.timer);
                window._sflDebounce.timer = setTimeout(function() {
                    resolve({
                        th1: th1,
                        th4: th4,
                        phi: phi,
                        psi: psi,
                        taskHalf: taskHalf,
                        taskPhi: taskPhi,
                        taskPsi: taskPsi
                    });
                }, 16.7);
            });
        }
        """,
        Output("drag-cmd", "data"),
        Input("theta1-deg", "value"),
        Input("theta4-deg", "value"),
        Input("phi-deg", "value"),
        Input("psi-deg", "value"),
        Input("task-half-deg", "value"),
        Input("task-phi-deg", "value"),
        Input("task-psi-deg", "value"),
    )

    # Mode switch: sync newly-active sliders from last reachable pose (no drag-cmd)
    @app.callback(
        Output("theta1-deg", "value"),
        Output("theta4-deg", "value"),
        Output("phi-deg", "value"),
        Output("psi-deg", "value"),
        Input("control-mode", "value"),
        State("last-reachable", "data"),
        prevent_initial_call=True,
    )
    def sync_sliders_on_mode(mode, last_reachable):
        last = last_reachable or {}
        # last-reachable: theta in rad, phi/psi in deg
        th1 = float(np.rad2deg(float(last.get("theta1", 0.0))))
        th4 = float(np.rad2deg(float(last.get("theta4", 0.0))))
        phi = float(last.get("phi", np.rad2deg(_PHI0)))
        psi = float(last.get("psi", np.rad2deg(_PSI0)))
        if mode == "fk":
            return th1, th4, no_update, no_update
        return no_update, no_update, phi, psi

    @app.callback(
        Output("geom-summary", "children"),
        Output("geom-status", "children"),
        Output("geom-epoch", "data"),
        Output("alpha1-deg", "value"),
        Output("alpha2-deg", "value"),
        Output("alpha3-deg", "value"),
        Output("alpha4-deg", "value"),
        Output("beta-deg", "value"),
        Output("theta1-deg", "value", allow_duplicate=True),
        Output("theta4-deg", "value", allow_duplicate=True),
        Output("phi-deg", "value", allow_duplicate=True),
        Output("psi-deg", "value", allow_duplicate=True),
        Output("last-reachable", "data", allow_duplicate=True),
        Output("branch", "value"),
        Output("task-verify-result", "data", allow_duplicate=True),
        Output("task-verify-summary", "children", allow_duplicate=True),
        Input("geom-apply-btn", "n_clicks"),
        Input("geom-reset-btn", "n_clicks"),
        State("alpha1-deg", "value"),
        State("alpha2-deg", "value"),
        State("alpha3-deg", "value"),
        State("alpha4-deg", "value"),
        State("beta-deg", "value"),
        State("task-phi-deg", "value"),
        State("task-psi-deg", "value"),
        State("geom-epoch", "data"),
        prevent_initial_call=True,
    )
    def apply_or_reset_geometry(
        _n_apply,
        _n_reset,
        a1,
        a2,
        a3,
        a4,
        beta,
        task_phi,
        task_psi,
        epoch,
    ):
        global MECH
        tid = callback_context.triggered_id
        if tid == "geom-reset-btn":
            d = defaults_deg()
            a1, a2, a3, a4, beta = d.alpha1, d.alpha2, d.alpha3, d.alpha4, d.beta
            slider_vals = (a1, a2, a3, a4, beta)
        elif tid == "geom-apply-btn":
            slider_vals = (no_update,) * 5
        else:
            raise PreventUpdate

        beta_f = float(beta if beta is not None else _GEOM0.beta)
        params = params_from_degrees(
            float(a1 if a1 is not None else _GEOM0.alpha1),
            float(a2 if a2 is not None else _GEOM0.alpha2),
            float(a3 if a3 is not None else _GEOM0.alpha3),
            float(a4 if a4 is not None else _GEOM0.alpha4),
            beta_f,
            clip=True,
        )
        base_axis = None
        if abs(params.beta) < 1e-12 and tid == "geom-apply-btn":
            base_axis = spherical_to_tip(
                np.deg2rad(
                    float(
                        task_phi
                        if task_phi is not None
                        else np.rad2deg(_U6_PHI0)
                    )
                ),
                np.deg2rad(
                    float(
                        task_psi
                        if task_psi is not None
                        else np.rad2deg(_U6_PSI0)
                    )
                ),
            )
        mech, err = try_build(params, base_axis=base_axis)
        if mech is None:
            msg = html.Div(
                f"应用失败（保留当前机构）: {err}",
                style={"color": "#c0392b"},
            )
            return (
                no_update,
                msg,
                no_update,
                *slider_vals,
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
            )

        MECH = mech
        phi0, psi0 = _zero_tip_deg(mech)
        new_last = {
            "theta1": 0.0,
            "theta4": 0.0,
            "phi": phi0,
            "psi": psi0,
        }
        if abs(params.beta) < 1e-12:
            ok = html.Div(
                "已应用几何（β=0）：共轴基座 u1=u4 已对齐当前任务 u6；"
                "姿态已重置到零位；校核已清空。之后改 u6 不改建座。",
                style={"color": "#1e8449"},
            )
        else:
            ok = html.Div(
                "已应用几何，姿态已重置到零位；任务 u6(φ,ψ) 未改；校核已清空。",
                style={"color": "#1e8449"},
            )
        return (
            format_params_deg(mech.params),
            ok,
            int(epoch or 0) + 1,
            *slider_vals,
            0.0,
            0.0,
            phi0,
            psi0,
            new_last,
            -1,
            None,
            "",
        )

    @app.callback(
        Output("task-verify-result", "data"),
        Output("task-verify-summary", "children"),
        Output("task-verify-progress-label", "children"),
        Input("task-verify-btn", "n_clicks"),
        State("task-half-deg", "value"),
        State("task-phi-deg", "value"),
        State("task-psi-deg", "value"),
        State("task-dgamma-deg", "value"),
        State("task-dlambda-deg", "value"),
        State("task-dual-mode", "value"),
        State("assembly-mode", "value"),
        running=[
            (Output("task-verify-btn", "disabled"), True, False),
            (
                Output("task-verify-progress-wrap", "style"),
                dict(_PROGRESS_WRAP_VISIBLE),
                dict(_PROGRESS_WRAP_VISIBLE),
            ),
            (
                Output("task-verify-progress-fill", "className"),
                "sfl-progress-indeterminate",
                "sfl-progress-done",
            ),
        ],
        prevent_initial_call=True,
    )
    def run_task_verify(
        n_clicks,
        task_half,
        task_phi,
        task_psi,
        d_gamma,
        d_lambda,
        dual_mode,
        assembly_mode,
    ):
        if not n_clicks:
            raise PreventUpdate
        half = float(task_half if task_half is not None else TASK_CONE_HALF_ANGLE_DEG)
        half = float(np.clip(half, 0.5, 89.5))
        u6 = spherical_to_tip(
            np.deg2rad(
                float(task_phi if task_phi is not None else np.rad2deg(_U6_PHI0))
            ),
            np.deg2rad(
                float(task_psi if task_psi is not None else np.rad2deg(_U6_PSI0))
            ),
        )
        dg = float(d_gamma if d_gamma is not None else 5.0)
        dl = float(d_lambda if d_lambda is not None else 10.0)
        modes = (
            (1, -1) if dual_mode and "dual" in dual_mode else (int(assembly_mode),)
        )
        tips = task_cone_grid(u6, np.deg2rad(half), d_gamma_deg=dg, d_lambda_deg=dl)
        report = verify_tip_reachability(MECH, tips, assembly_modes=modes)
        dex = global_dexterity_omega(
            MECH, tips, assembly_mode=int(assembly_mode)
        )
        data = {
            "total": report.total,
            "n_ok": report.n_ok,
            "n_fail": report.n_fail,
            "ok": report.ok_points.tolist(),
            "fail": report.fail_points.tolist(),
            "modes": list(report.modes),
            "half": half,
            "d_gamma": dg,
            "d_lambda": dl,
            "G_omega": None if not dex.valid else float(dex.G),
            "G_N": int(dex.N),
            "G_n_reachable": int(dex.n_reachable),
            "G_n_zero_mu": int(dex.n_zero_mu),
            "G_mode": int(dex.assembly_mode),
        }
        label = f"完成 {report.total} / {report.total} (100%)"
        return data, _verify_summary(data), label

    @app.callback(
        Output("mech-graph", "figure"),
        Output("status", "children"),
        Output("jacobian-panel", "children"),
        Output("fk-echo", "children"),
        Output("ik-echo", "children"),
        Output("branch", "options"),
        Output("theta1-deg", "disabled"),
        Output("theta4-deg", "disabled"),
        Output("phi-deg", "disabled"),
        Output("psi-deg", "disabled"),
        Output("last-reachable", "data"),
        Input("control-mode", "value"),
        Input("drag-cmd", "data"),
        Input("assembly-mode", "value"),
        Input("branch", "value"),
        Input("task-verify-result", "data"),
        Input("task-show-ok", "value"),
        Input("geom-epoch", "data"),
        State("theta1-deg", "value"),
        State("theta4-deg", "value"),
        State("phi-deg", "value"),
        State("psi-deg", "value"),
        State("task-half-deg", "value"),
        State("task-phi-deg", "value"),
        State("task-psi-deg", "value"),
        State("last-reachable", "data"),
    )
    def update(
        mode,
        drag_cmd,
        assembly_mode,
        branch,
        verify_result,
        show_ok_flags,
        _geom_epoch,
        th1_state,
        th4_state,
        phi_state,
        psi_state,
        task_half_state,
        task_phi_state,
        task_psi_state,
        last_reachable,
    ):
        if drag_cmd is None and callback_context.triggered_id == "drag-cmd":
            raise PreventUpdate

        mode = mode or "fk"
        asm = int(assembly_mode)
        br = int(branch) if branch is not None else -1
        last = last_reachable or {
            "theta1": 0.0,
            "theta4": 0.0,
            "phi": float(np.rad2deg(_PHI0)),
            "psi": float(np.rad2deg(_PSI0)),
        }
        last_th1 = float(last["theta1"])
        last_th4 = float(last["theta4"])

        if drag_cmd is not None:
            th1_deg = float(drag_cmd.get("th1", th1_state or 0.0))
            th4_deg = float(drag_cmd.get("th4", th4_state or 0.0))
            phi_deg = float(
                drag_cmd.get(
                    "phi",
                    phi_state if phi_state is not None else np.rad2deg(_PHI0),
                )
            )
            psi_deg = float(
                drag_cmd.get(
                    "psi",
                    psi_state if psi_state is not None else np.rad2deg(_PSI0),
                )
            )
            task_half = float(
                drag_cmd.get(
                    "taskHalf",
                    task_half_state
                    if task_half_state is not None
                    else TASK_CONE_HALF_ANGLE_DEG,
                )
            )
            task_phi = float(
                drag_cmd.get(
                    "taskPhi",
                    task_phi_state
                    if task_phi_state is not None
                    else np.rad2deg(_U6_PHI0),
                )
            )
            task_psi = float(
                drag_cmd.get(
                    "taskPsi",
                    task_psi_state
                    if task_psi_state is not None
                    else np.rad2deg(_U6_PSI0),
                )
            )
        else:
            th1_deg = float(th1_state or 0.0)
            th4_deg = float(th4_state or 0.0)
            phi_deg = float(
                phi_state if phi_state is not None else np.rad2deg(_PHI0)
            )
            psi_deg = float(
                psi_state if psi_state is not None else np.rad2deg(_PSI0)
            )
            task_half = float(
                task_half_state
                if task_half_state is not None
                else TASK_CONE_HALF_ANGLE_DEG
            )
            task_phi = float(
                task_phi_state
                if task_phi_state is not None
                else np.rad2deg(_U6_PHI0)
            )
            task_psi = float(
                task_psi_state
                if task_psi_state is not None
                else np.rad2deg(_U6_PSI0)
            )

        task_u6 = spherical_to_tip(np.deg2rad(task_phi), np.deg2rad(task_psi))

        fk_disabled = mode == "ik"
        ik_disabled = mode == "fk"
        target_tip = None
        extra = None
        selected_branch = br
        sol = None
        ik_sols = []
        ik_text = "IK 解: —"
        err_text = "—"

        if mode == "fk":
            th1 = np.deg2rad(th1_deg)
            th4 = np.deg2rad(th4_deg)
            state = MECH.forward(th1, th4, assembly_mode=asm)
            draw_state = state
            err_text = "往返误差: —"

            if state.reachable:
                last_th1, last_th4 = state.theta1, state.theta4
                phi_e, psi_e = tip_to_spherical(state.u3)
                phi_deg = float(np.rad2deg(phi_e))
                psi_deg = float(np.rad2deg(psi_e))

                ik_sols = MECH.inverse(state.R, assembly_mode=asm)
                ik_text = "IK(R) θ1: " + (
                    ", ".join(f"[{s.branch}] {_fmt_deg(s.theta1)}" for s in ik_sols)
                    or "无"
                )
                sol, lost = _pick_solution(ik_sols, th1, th4, br)
                if lost:
                    extra = "锁定分支丢失"
                if sol is not None:
                    selected_branch = sol.branch if br < 0 else br
                    st2 = MECH.forward(sol.theta1, sol.theta4, assembly_mode=asm)
                    if st2.reachable:
                        fro = float(
                            np.linalg.norm(st2.R @ state.R.T - np.eye(3), ord="fro")
                        )
                        err_text = (
                            f"往返误差: ‖R R̂ᵀ−I‖F={fro:.3e}  "
                            f"|Δθ1|={np.rad2deg(_ang_dist(sol.theta1, th1)):.4e}°  "
                            f"|Δθ4|={np.rad2deg(_ang_dist(sol.theta4, th4)):.4e}°"
                        )
            else:
                draw_state = MECH.forward(last_th1, last_th4, assembly_mode=asm)
                if not draw_state.reachable:
                    draw_state = state

            status_state = state
            fk_echo = "（FK 模式：拖动上方 θ1/θ4）"
            ik_echo = f"回显 φ={phi_deg:.2f}°  ψ={psi_deg:.2f}°"

        else:
            tip = spherical_to_tip(np.deg2rad(phi_deg), np.deg2rad(psi_deg))
            target_tip = tip
            ik_sols = MECH.inverse_from_tip(tip, assembly_mode=asm)
            ik_text = "tip-IK 解: " + (
                ", ".join(
                    f"[{s.branch}] (θ1={_fmt_deg(s.theta1)}, θ4={_fmt_deg(s.theta4)})"
                    for s in ik_sols
                )
                or "无"
            )
            sol, lost = _pick_solution(ik_sols, last_th1, last_th4, br)
            if lost:
                extra = "锁定分支丢失"

            if sol is None:
                extra = (extra + " / " if extra else "") + "姿态不可达"
                draw_state = MECH.forward(last_th1, last_th4, assembly_mode=asm)
                state = draw_state
                th1_deg = float(np.rad2deg(last_th1))
                th4_deg = float(np.rad2deg(last_th4))
                err_text = "指令与实际分离（保持上一可达构型）"
            else:
                selected_branch = sol.branch if br < 0 else br
                state = MECH.forward(sol.theta1, sol.theta4, assembly_mode=asm)
                draw_state = state
                last_th1, last_th4 = state.theta1, state.theta4
                th1_deg = float(np.rad2deg(state.theta1))
                th4_deg = float(np.rad2deg(state.theta4))
                align = float(np.dot(state.u3, tip))
                err_text = f"指向对齐: u3·t={align:.8f}"

            status_state = draw_state
            fk_echo = f"回显 θ1={th1_deg:.2f}°  θ4={th4_deg:.2f}°"
            ik_echo = "（IK 模式：拖动上方 φ/ψ）"

        options = [{"label": "自动(连续)", "value": -1}] + [
            {
                "label": (
                    f"分支 {s.branch}: θ1={_fmt_deg(s.theta1)}, θ4={_fmt_deg(s.theta4)}"
                ),
                "value": s.branch,
            }
            for s in ik_sols
        ]

        alert = (
            (not draw_state.reachable)
            or draw_state.singularity.any_singular
            or bool(extra)
        )
        manip = analyze_state(MECH, draw_state)
        if manip is not None and not manip.valid:
            extra = (extra + " / " if extra else "") + "Jx近奇异(椭球隐藏)"
            alert = True
        fail_pts = None
        ok_pts = None
        if verify_result:
            fail_pts = np.asarray(verify_result.get("fail") or [], dtype=float)
            ok_pts = np.asarray(verify_result.get("ok") or [], dtype=float)
            if fail_pts.size == 0:
                fail_pts = None
            if ok_pts.size == 0:
                ok_pts = None
        show_ok = bool(show_ok_flags and "show" in show_ok_flags)
        fig = build_figure(
            MECH,
            draw_state,
            alert=alert,
            target_tip=target_tip if mode == "ik" else None,
            manip=manip,
            task_u6=task_u6,
            task_half_angle_deg=task_half,
            verify_fail_points=fail_pts,
            verify_ok_points=ok_pts,
            show_verify_ok=show_ok,
        )
        disp_branch = selected_branch
        if br < 0 and sol is not None:
            disp_branch = sol.branch
        status = _status_children(
            status_state,
            mode,
            ik_text,
            err_text,
            disp_branch,
            extra=extra,
        )
        jac_text = _manip_panel_text(manip)

        new_last = {
            "theta1": last_th1,
            "theta4": last_th4,
            "phi": float(phi_deg),
            "psi": float(psi_deg),
        }
        return (
            fig,
            status,
            jac_text,
            fk_echo,
            ik_echo,
            options,
            fk_disabled,
            fk_disabled,
            ik_disabled,
            ik_disabled,
            new_last,
        )

    return app


def main() -> None:
    app = create_app()
    app.run(debug=True, host="0.0.0.0", port=8050)


if __name__ == "__main__":
    main()
