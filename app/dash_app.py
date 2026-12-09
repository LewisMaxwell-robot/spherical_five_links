"""Dash interactive verification app (Chinese UI).

FK mode: drag θ1,θ4. IK mode: drag tip (φ,ψ). Sliders use updatemode=drag
with a ~16.7 ms clientside throttle (target 60 Hz).

Slider values are never written by the callback that consumes drag-cmd, so
there is no Dash dependency cycle (drag-cmd ↔ slider.value).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from dash import ALL, Dash, Input, Output, State, callback_context, dash_table, dcc, html, no_update
from dash.exceptions import PreventUpdate

_ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"
_ROOT = Path(__file__).resolve().parents[1]

from .opt_jobs import (  # noqa: E402
    JOB,
    PSO_INIT_FIELDS,
    PSO_PARAM_BOUNDS,
    build_grid_argv,
    build_pso_argv,
    normalize_init_ranges,
)
from .opt_results import (  # noqa: E402
    FILTER_FIELDS,
    SORT_COLUMNS,
    default_ranges,
    effective_ranges,
    list_grid_csvs,
    list_result_csvs,
    query_top,
)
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

_OPT_TABLE_COLUMNS = [
    {"name": "#", "id": "rank"},
    {"name": "α1", "id": "alpha1_deg", "type": "numeric"},
    {"name": "α2", "id": "alpha2_deg", "type": "numeric"},
    {"name": "α3", "id": "alpha3_deg", "type": "numeric"},
    {"name": "α4", "id": "alpha4_deg", "type": "numeric"},
    {"name": "β", "id": "beta_deg", "type": "numeric"},
    {"name": "G_ω", "id": "G_omega", "type": "numeric"},
    {"name": "最低μ", "id": "mu_min", "type": "numeric"},
    {"name": "任务φ", "id": "task_phi_deg", "type": "numeric"},
    {"name": "任务ψ", "id": "task_psi_deg", "type": "numeric"},
    {"name": "可达%", "id": "reach_pct", "type": "numeric"},
    {"name": "可达", "id": "n_reachable", "type": "numeric"},
    {"name": "N", "id": "N", "type": "numeric"},
]


def _opt_source_options() -> list[dict]:
    paths = list_result_csvs(_ROOT / "outputs")
    opts = []
    for p in paths:
        label = f"{p.parent.name}/{p.name}"
        opts.append({"label": label, "value": str(p)})
    return opts


def _opt_float(x) -> float | None:
    if x is None or x == "":
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


# Metric defaults are arbitrary floats (full data range) → step="any" avoids
# browser step-mismatch validation.
_OPT_RANGE_STEP = {
    "g_omega": "any",
    "mu_min": "any",
    "reach_pct": "any",
}


def _pso_init_options() -> list[dict]:
    """PSO seed sources: random, or any grid-search results.csv (newest first)."""
    opts = [{"label": "随机初始化", "value": ""}]
    for p in list_grid_csvs(_ROOT / "outputs"):
        opts.append({"label": f"网格结果 {p.parent.name}/{p.name}", "value": str(p)})
    return opts


def _pso_init_range_rows() -> list:
    """Label + [下限, 上限] inputs for the 7 PSO parameters (default = full range)."""
    cells: list = []
    for name, label in PSO_INIT_FIELDS:
        lo, hi = PSO_PARAM_BOUNDS[name]
        cells.append(html.Span(label, style={"fontSize": "12px", "whiteSpace": "nowrap"}))
        for side, val in (("lo", lo), ("hi", hi)):
            cells.append(
                dcc.Input(
                    id={"type": f"pso-init-{side}", "field": name},
                    type="number",
                    step=1,
                    value=val,
                    debounce=True,
                    placeholder="下限" if side == "lo" else "上限",
                    style={"width": "100%", "minWidth": "0", "boxSizing": "border-box"},
                )
            )
    return cells


def _pso_init_ranges_from_inputs(lo_vals, hi_vals) -> dict:
    """Pair ALL-pattern lo/hi values with the PSO parameter names (layout order)."""
    return {
        name: (lo, hi)
        for (name, _label), lo, hi in zip(PSO_INIT_FIELDS, lo_vals or [], hi_vals or [])
    }


# PSO seed-filter name → opt_results column key
_PSO_TO_OPT_KEY = {
    "alpha1": "alpha1",
    "alpha2": "alpha2",
    "alpha3": "alpha3",
    "alpha4": "alpha4",
    "beta": "beta",
    "phi": "task_phi",
    "psi": "task_psi",
}


def _opt_range_rows() -> list:
    """Label + [下限, 上限] inputs for every filterable field (grid cells)."""
    cells: list = []
    for key, (_attr, label) in FILTER_FIELDS.items():
        step = _OPT_RANGE_STEP.get(key, 1)
        cells.append(html.Span(label, style={"fontSize": "12px", "whiteSpace": "nowrap"}))
        for side in ("lo", "hi"):
            cells.append(
                dcc.Input(
                    id={"type": f"opt-{side}", "field": key},
                    type="number",
                    step=step,
                    value=None,
                    debounce=True,
                    placeholder="下限" if side == "lo" else "上限",
                    style={"width": "100%", "minWidth": "0", "boxSizing": "border-box"},
                )
            )
    return cells


def _opt_range_defaults(
    csv_path: str | None,
) -> tuple[list, list, dict]:
    """Default (full-data) lo/hi per field in FILTER_FIELDS order + store payload."""
    ranges = {}
    if csv_path:
        try:
            ranges = default_ranges(Path(csv_path))
        except OSError:
            ranges = {}
    lo_vals: list = []
    hi_vals: list = []
    store: dict[str, list[float]] = {}
    for key in FILTER_FIELDS:
        r = ranges.get(key)
        if r is None:
            lo_vals.append(None)
            hi_vals.append(None)
        else:
            lo_vals.append(r[0])
            hi_vals.append(r[1])
            store[key] = [r[0], r[1]]
    return lo_vals, hi_vals, store


_RUN_ROW = {
    "display": "flex",
    "flexWrap": "wrap",
    "gap": "8px",
    "marginBottom": "8px",
}


def _run_num(label: str, input_id: str, value, lo, hi, step) -> html.Div:
    return html.Div(
        [
            html.Label(label),
            dcc.Input(
                id=input_id,
                type="number",
                value=value,
                min=lo,
                max=hi,
                step=step,
                style={"width": "100%"},
            ),
        ],
        style={"flex": "1 1 22%", "minWidth": "110px"},
    )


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
    mu_min = data.get("mu_min")
    if g is None or n_g <= 0 or not np.isfinite(float(g)):
        g_line = f"全局灵巧度 G_ω: —（空网格, mode={g_mode}）"
    else:
        g_line = (
            f"全局灵巧度 G_ω={float(g):.6f}  "
            f"(全网格 mean(μ_ω), 不可达计 μ=0; μ_ω=σ₂/σ₁; "
            f"N={n_g}, 可达={n_reach}, μ=0 点数={n_zero}, mode={g_mode:+d})"
        )
    if mu_min is None or not np.isfinite(float(mu_min)):
        mu_line = "最低灵活度 μ_min: —（无可达点）"
    else:
        mu_line = (
            f"最低灵活度 μ_min={float(mu_min):.6f}  "
            f"（可达点中条件指数 μ_ω 的最小值）"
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
            html.Div(mu_line, style={"marginTop": "2px"}),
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
    opt_sources = _opt_source_options()
    opt_default = opt_sources[0]["value"] if opt_sources else None
    pso_init_opts = _pso_init_options()
    app.layout = html.Div(
        [
            html.H2("球面五杆机构 — 运动学交互验证", className="sfl-title"),
            html.Div(
                id="geom-summary",
                className="sfl-subtitle",
                children=format_params_deg(p),
                style={"color": "#555"},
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
                        className="sfl-left",
                        children=[
                          html.Div(className="sfl-card", children=[
                            html.H4("机构几何"),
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
                          ]),
                          html.Div(className="sfl-card", children=[
                            html.H4("启动优化"),
                            dcc.RadioItems(
                                id="run-kind",
                                options=[
                                    {"label": "网格遍历", "value": "grid"},
                                    {"label": "粒子群 PSO", "value": "pso"},
                                ],
                                value="pso",
                                inline=True,
                                style={"marginBottom": "8px"},
                            ),
                            html.Div(
                                id="run-grid-params",
                                children=[
                                    html.Div(
                                        "对每个构型扫描任务轴 φ,ψ∈[0°,180°]，"
                                        "以最优任务空间的 G_ω 排序。GPU 可用时自动驻留任务网格批量归约；"
                                        "CPU进程数仅 CPU 模式生效。",
                                        style={
                                            "color": "#666",
                                            "fontSize": "12px",
                                            "marginBottom": "6px",
                                        },
                                    ),
                                    html.Div(
                                        [
                                            _run_num("设计步长°", "run-grid-step", 30, 5, 90, 1),
                                            _run_num("任务步长°", "run-grid-task-step", 15, 5, 90, 1),
                                            _run_num("GPU批大小", "run-grid-batch", 128, 1, 2048, 16),
                                            _run_num(
                                                "CPU进程数",
                                                "run-grid-workers",
                                                max(1, (os.cpu_count() or 2) - 1),
                                                1,
                                                64,
                                                1,
                                            ),
                                            _run_num("最多构型(0=全部)", "run-grid-max", 0, 0, 1_000_000, 1),
                                        ],
                                        style=_RUN_ROW,
                                    ),
                                    html.Label("计算设备"),
                                    dcc.Dropdown(
                                        id="run-grid-device",
                                        options=[
                                            {"label": "自动", "value": "auto"},
                                            {"label": "GPU", "value": "gpu"},
                                            {"label": "CPU", "value": "cpu"},
                                        ],
                                        value="auto",
                                        clearable=False,
                                        style={"marginBottom": "6px", "maxWidth": "220px"},
                                    ),
                                    dcc.Checklist(
                                        id="run-grid-beta0",
                                        options=[
                                            {"label": "固定 β=0", "value": "beta0"},
                                            {
                                                "label": "保存全姿态明细 (task_results.csv)",
                                                "value": "save_poses",
                                            },
                                        ],
                                        value=[],
                                        inline=True,
                                        style={"marginBottom": "6px"},
                                    ),
                                ],
                            ),
                            html.Div(
                                id="run-pso-params",
                                children=[
                                    html.Div(
                                        "连续搜索 (α1..α4, β, φ, ψ)，目标是该任务姿态的 G_ω。"
                                        "勾选「固定 β=0」时 β 全程锁死为 0（搜索维数变为 6）。"
                                        "GPU 可用时 --device auto 会整群上卡；workers 仅 CPU 模式生效。",
                                        style={
                                            "color": "#666",
                                            "fontSize": "12px",
                                            "marginBottom": "6px",
                                        },
                                    ),
                                    html.Div(
                                        [
                                            _run_num("粒子数", "run-pso-swarm", 48, 2, 512, 1),
                                            _run_num("迭代", "run-pso-iters", 40, 1, 500, 1),
                                            _run_num("w", "run-pso-w", 0.7, 0, 2, 0.05),
                                            _run_num("c1", "run-pso-c1", 1.5, 0, 4, 0.1),
                                            _run_num("c2", "run-pso-c2", 1.5, 0, 4, 0.1),
                                            _run_num("速度上限比例", "run-pso-vmax", 0.2, 0.01, 1, 0.05),
                                            _run_num(
                                                "CPU进程数",
                                                "run-pso-workers",
                                                max(1, (os.cpu_count() or 2) - 1),
                                                1,
                                                64,
                                                1,
                                            ),
                                            _run_num("随机种子(0=随机)", "run-pso-seed", 0, 0, 1_000_000, 1),
                                        ],
                                        style=_RUN_ROW,
                                    ),
                                    dcc.Checklist(
                                        id="run-pso-beta0",
                                        options=[{"label": "固定 β=0（全程）", "value": "beta0"}],
                                        value=[],
                                        style={"marginBottom": "8px"},
                                    ),
                                    html.Label("计算设备"),
                                    dcc.Dropdown(
                                        id="run-pso-device",
                                        options=[
                                            {"label": "自动", "value": "auto"},
                                            {"label": "GPU", "value": "gpu"},
                                            {"label": "CPU", "value": "cpu"},
                                        ],
                                        value="auto",
                                        clearable=False,
                                        style={"marginBottom": "8px", "maxWidth": "220px"},
                                    ),
                                    html.Label("初始粒子来源"),
                                    dcc.Dropdown(
                                        id="run-pso-init",
                                        options=pso_init_opts,
                                        value=pso_init_opts[1]["value"]
                                        if len(pso_init_opts) > 1
                                        else "",
                                        clearable=False,
                                        style={"marginBottom": "4px"},
                                    ),
                                    html.Div(
                                        "选网格结果时，先按下方区间筛选网格行，再取 G_ω 最高的前 N 个设计"
                                        "（N = 粒子数）作为初始粒子，不足则随机补齐；"
                                        "选「随机初始化」则全部随机（区间不生效）。",
                                        style={
                                            "color": "#666",
                                            "fontSize": "12px",
                                            "marginBottom": "8px",
                                        },
                                    ),
                                    html.Div(
                                        [
                                            html.Label(
                                                "初始粒子区间筛选（闭区间；7 个参数可任意组合，默认 = 全范围）",
                                                style={"fontWeight": "bold"},
                                            ),
                                            html.Button(
                                                "重置",
                                                id="run-pso-init-reset",
                                                n_clicks=0,
                                                style={
                                                    "marginLeft": "8px",
                                                    "padding": "2px 8px",
                                                    "cursor": "pointer",
                                                    "fontSize": "12px",
                                                },
                                            ),
                                        ],
                                        className="sfl-sub",
                                        style={"marginBottom": "4px"},
                                    ),
                                    html.Div(
                                        _pso_init_range_rows(),
                                        style={
                                            "display": "grid",
                                            "gridTemplateColumns": "auto 1fr 1fr",
                                            "columnGap": "8px",
                                            "rowGap": "4px",
                                            "alignItems": "center",
                                            "marginBottom": "6px",
                                        },
                                    ),
                                    html.Div(
                                        id="run-pso-init-info",
                                        style={
                                            "fontSize": "12px",
                                            "color": "#555",
                                            "fontFamily": "monospace",
                                            "marginBottom": "8px",
                                        },
                                    ),
                                ],
                            ),
                            html.Div(
                                [
                                    _run_num("导出前 N", "run-top", 10, 1, 100, 1),
                                    html.Div(
                                        [
                                            html.Label("输出子目录（outputs/ 下）"),
                                            dcc.Input(
                                                id="run-out-name",
                                                type="text",
                                                value="ui_pso",
                                                style={"width": "100%"},
                                            ),
                                        ],
                                        style={"flex": "1 1 40%", "minWidth": "140px"},
                                    ),
                                ],
                                style=_RUN_ROW,
                                className="sfl-sub",
                            ),
                            html.Div(
                                [
                                    html.Button(
                                        "开始优化",
                                        id="run-start-btn",
                                        n_clicks=0,
                                        style={"padding": "8px 14px", "cursor": "pointer"},
                                    ),
                                    html.Button(
                                        "停止",
                                        id="run-stop-btn",
                                        n_clicks=0,
                                        disabled=True,
                                        style={"padding": "8px 14px", "cursor": "pointer"},
                                    ),
                                ],
                                style={"display": "flex", "gap": "8px", "marginBottom": "6px"},
                            ),
                            html.Div(
                                id="run-status",
                                children="空闲",
                                style={
                                    "fontSize": "12px",
                                    "fontFamily": "monospace",
                                    "color": "#333",
                                    "marginBottom": "4px",
                                },
                            ),
                            html.Pre(
                                id="run-log",
                                children="",
                                style={
                                    "background": "#f7f7f9",
                                    "border": "1px solid #ddd",
                                    "borderRadius": "4px",
                                    "padding": "8px",
                                    "fontSize": "11px",
                                    "maxHeight": "140px",
                                    "overflowY": "auto",
                                    "whiteSpace": "pre-wrap",
                                    "marginBottom": "12px",
                                },
                            ),
                            dcc.Interval(id="run-poll", interval=1500, n_intervals=0),
                            dcc.Store(id="run-job", data={"running": False}),
                          ]),
                          html.Div(className="sfl-card", children=[
                            html.H4("优化结果"),
                            html.Div(
                                "从 outputs/*/results.csv 组合筛选后排序取前 10 "
                                "（G_ω/μ 等为该构型最优任务工作空间上的指标）；"
                                "选中一行可填入几何与任务 u6，再点「应用几何」生效。",
                                style={
                                    "color": "#666",
                                    "fontSize": "12px",
                                    "marginBottom": "6px",
                                },
                            ),
                            html.Label("数据源"),
                            dcc.Dropdown(
                                id="opt-source",
                                options=opt_sources,
                                value=opt_default,
                                clearable=False,
                                placeholder="未找到 results.csv",
                                style={"marginBottom": "8px"},
                            ),
                            html.Div(
                                [
                                    html.Label(
                                        "区间筛选（闭区间；默认 = 当前数据源的最大范围，清空 = 不限）",
                                        style={"fontWeight": "bold"},
                                    ),
                                    html.Button(
                                        "重置筛选",
                                        id="opt-range-reset",
                                        n_clicks=0,
                                        style={
                                            "marginLeft": "8px",
                                            "padding": "2px 8px",
                                            "cursor": "pointer",
                                            "fontSize": "12px",
                                        },
                                    ),
                                ],
                                style={"marginBottom": "4px"},
                                className="sfl-sub",
                            ),
                            dcc.Store(id="opt-range-default", data={}),
                            html.Div(
                                _opt_range_rows(),
                                style={
                                    "display": "grid",
                                    "gridTemplateColumns": "auto 1fr 1fr",
                                    "columnGap": "8px",
                                    "rowGap": "4px",
                                    "alignItems": "center",
                                    "marginBottom": "8px",
                                },
                            ),
                            html.Div(
                                [
                                    html.Div(
                                        [
                                            html.Label("排序字段"),
                                            dcc.Dropdown(
                                                id="opt-sort-by",
                                                options=[
                                                    {
                                                        "label": "G_ω",
                                                        "value": "G_omega",
                                                    },
                                                    {
                                                        "label": "最低μ",
                                                        "value": "mu_min",
                                                    },
                                                    {
                                                        "label": "β",
                                                        "value": "beta",
                                                    },
                                                    {
                                                        "label": "可达度%",
                                                        "value": "reach_pct",
                                                    },
                                                    {
                                                        "label": "任务φ",
                                                        "value": "task_phi",
                                                    },
                                                    {
                                                        "label": "任务ψ",
                                                        "value": "task_psi",
                                                    },
                                                    {"label": "α1", "value": "alpha1"},
                                                    {"label": "α2", "value": "alpha2"},
                                                    {"label": "α3", "value": "alpha3"},
                                                    {"label": "α4", "value": "alpha4"},
                                                ],
                                                value="G_omega",
                                                clearable=False,
                                            ),
                                        ],
                                        style={
                                            "flex": "1 1 45%",
                                            "minWidth": "140px",
                                        },
                                    ),
                                    html.Div(
                                        [
                                            html.Label("排序方向"),
                                            dcc.RadioItems(
                                                id="opt-sort-dir",
                                                options=[
                                                    {
                                                        "label": "最大→最小",
                                                        "value": "desc",
                                                    },
                                                    {
                                                        "label": "最小→最大",
                                                        "value": "asc",
                                                    },
                                                ],
                                                value="desc",
                                                inline=True,
                                                style={"marginTop": "6px"},
                                            ),
                                        ],
                                        style={
                                            "flex": "1 1 45%",
                                            "minWidth": "140px",
                                        },
                                    ),
                                ],
                                style={
                                    "display": "flex",
                                    "flexWrap": "wrap",
                                    "gap": "8px",
                                    "marginBottom": "8px",
                                    "alignItems": "flex-start",
                                },
                                className="sfl-sub",
                            ),
                            html.Div(
                                id="opt-summary",
                                className="sfl-sub",
                                style={
                                    "fontSize": "12px",
                                    "color": "#555",
                                    "fontFamily": "monospace",
                                    "marginBottom": "6px",
                                },
                            ),
                            dash_table.DataTable(
                                id="opt-table",
                                columns=_OPT_TABLE_COLUMNS,
                                data=[],
                                row_selectable="single",
                                selected_rows=[],
                                page_action="none",
                                style_table={
                                    "overflowX": "auto",
                                    "maxHeight": "260px",
                                    "overflowY": "auto",
                                    "border": "1px solid #dfe3e8",
                                    "borderRadius": "4px",
                                },
                                style_cell={
                                    "fontFamily": "monospace",
                                    "fontSize": "11px",
                                    "padding": "4px 6px",
                                    "textAlign": "right",
                                },
                                style_header={
                                    "fontWeight": "bold",
                                    "background": "#f0f0f0",
                                },
                                style_data_conditional=[
                                    {
                                        "if": {"state": "selected"},
                                        "backgroundColor": "#d6eaf8",
                                        "border": "1px solid #2980b9",
                                    }
                                ],
                            ),
                            html.Div(
                                [
                                    html.Button(
                                        "填入几何滑条",
                                        id="opt-apply-btn",
                                        n_clicks=0,
                                        style={
                                            "marginTop": "8px",
                                            "padding": "8px 14px",
                                            "cursor": "pointer",
                                            "marginRight": "8px",
                                        },
                                    ),
                                    html.Span(
                                        id="opt-apply-status",
                                        style={
                                            "fontSize": "12px",
                                            "color": "#555",
                                            "fontFamily": "monospace",
                                        },
                                    ),
                                ],
                                style={"marginBottom": "0"},
                            ),
                          ]),
                          html.Div(className="sfl-card", children=[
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
                            html.H4("驱动角"),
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
                          ]),
                          html.Div(className="sfl-card", children=[
                            html.H4("动平台指向"),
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
                          ]),
                          html.Div(className="sfl-card", children=[
                            html.H4("任务工作空间"),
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
                          ]),
                          html.Div(className="sfl-card", children=[
                            html.Div(
                                id="status",
                                style={
                                    "marginBottom": "10px",
                                    "fontFamily": "monospace",
                                    "fontSize": "12px",
                                },
                            ),
                            html.H4("雅可比 / 奇异值 / 可操纵性"),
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
                          ]),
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
                        className="sfl-card sfl-graph-card",
                        children=[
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

    @app.callback(
        Output("run-grid-params", "style"),
        Output("run-pso-params", "style"),
        Output("run-out-name", "value"),
        Input("run-kind", "value"),
        State("run-out-name", "value"),
    )
    def toggle_run_params(kind, out_name):
        hide = {"display": "none"}
        show = {"display": "block"}
        name = (out_name or "").strip()
        if kind == "grid":
            if name in ("", "ui_pso"):
                name = "ui_grid"
            return show, hide, name
        if name in ("", "ui_grid"):
            name = "ui_pso"
        return hide, show, name

    @app.callback(
        Output("run-status", "children", allow_duplicate=True),
        Input("run-start-btn", "n_clicks"),
        Input("run-stop-btn", "n_clicks"),
        State("run-kind", "value"),
        State("run-grid-step", "value"),
        State("run-grid-task-step", "value"),
        State("run-grid-batch", "value"),
        State("run-grid-workers", "value"),
        State("run-grid-max", "value"),
        State("run-grid-device", "value"),
        State("run-grid-beta0", "value"),
        State("run-pso-swarm", "value"),
        State("run-pso-iters", "value"),
        State("run-pso-w", "value"),
        State("run-pso-c1", "value"),
        State("run-pso-c2", "value"),
        State("run-pso-vmax", "value"),
        State("run-pso-workers", "value"),
        State("run-pso-seed", "value"),
        State("run-pso-device", "value"),
        State("run-pso-beta0", "value"),
        State("run-pso-init", "value"),
        State({"type": "pso-init-lo", "field": ALL}, "value"),
        State({"type": "pso-init-hi", "field": ALL}, "value"),
        State("run-top", "value"),
        State("run-out-name", "value"),
        prevent_initial_call=True,
    )
    def start_or_stop_opt(
        _n_start,
        _n_stop,
        kind,
        g_step,
        g_task,
        g_batch,
        g_workers,
        g_max,
        g_device,
        g_beta0,
        swarm,
        iters,
        w,
        c1,
        c2,
        vmax,
        p_workers,
        seed,
        device,
        p_beta0,
        init_from,
        init_lo,
        init_hi,
        top_n,
        out_name,
    ):
        tid = callback_context.triggered_id
        if tid == "run-stop-btn":
            return JOB.stop()
        if tid != "run-start-btn":
            raise PreventUpdate
        try:
            if kind == "grid":
                argv, out = build_grid_argv(
                    step=float(g_step if g_step is not None else 30),
                    task_step=float(g_task if g_task is not None else 15),
                    workers=int(g_workers if g_workers is not None else 1),
                    beta_fixed=bool(g_beta0 and "beta0" in g_beta0),
                    max_configs=int(g_max if g_max is not None else 0),
                    top=int(top_n if top_n is not None else 10),
                    out_name=str(out_name or ""),
                    device=str(g_device or "auto"),
                    batch_size=int(g_batch if g_batch is not None else 128),
                    save_task_poses=bool(g_beta0 and "save_poses" in g_beta0),
                )
                label = "网格遍历"
            else:
                argv, out = build_pso_argv(
                    swarm=int(swarm if swarm is not None else 48),
                    iters=int(iters if iters is not None else 40),
                    w=float(w if w is not None else 0.7),
                    c1=float(c1 if c1 is not None else 1.5),
                    c2=float(c2 if c2 is not None else 1.5),
                    vmax_frac=float(vmax if vmax is not None else 0.2),
                    workers=int(p_workers if p_workers is not None else 1),
                    device=str(device or "auto"),
                    seed=int(seed if seed is not None else 0),
                    top=int(top_n if top_n is not None else 10),
                    out_name=str(out_name or ""),
                    init_from=init_from or None,
                    init_ranges=_pso_init_ranges_from_inputs(init_lo, init_hi),
                    beta_fixed=bool(p_beta0 and "beta0" in p_beta0),
                )
                label = "PSO"
            JOB.start(argv, out, label)
        except (ValueError, RuntimeError, OSError) as exc:
            return f"未能启动: {exc}"
        return f"已启动 {label} → outputs/{out.name}"

    @app.callback(
        Output("run-log", "children"),
        Output("run-status", "children", allow_duplicate=True),
        Output("run-start-btn", "disabled"),
        Output("run-stop-btn", "disabled"),
        Output("opt-source", "options"),
        Output("opt-source", "value"),
        Output("run-job", "data"),
        Output("run-pso-init", "options"),
        Input("run-poll", "n_intervals"),
        State("opt-source", "value"),
        State("run-job", "data"),
        prevent_initial_call="initial_duplicate",
    )
    def poll_opt_job(_n, current_source, job_state):
        running = JOB.running()
        prev = job_state or {}
        opts = _opt_source_options()
        values = {o["value"] for o in opts}
        src = current_source if current_source in values else (
            opts[0]["value"] if opts else None
        )
        finished = bool(prev.get("running")) and not running
        if finished and JOB.out_dir is not None:
            csv_path = JOB.out_dir / "results.csv"
            if csv_path.is_file():
                opts = _opt_source_options()
                src = str(csv_path.resolve())
        return (
            JOB.tail(),
            JOB.status_line(),
            running,
            not running,
            opts,
            src,
            {"running": running},
            _pso_init_options(),
        )

    @app.callback(
        Output({"type": "pso-init-lo", "field": ALL}, "value"),
        Output({"type": "pso-init-hi", "field": ALL}, "value"),
        Input("run-pso-init-reset", "n_clicks"),
        prevent_initial_call=True,
    )
    def reset_pso_init_ranges(_n):
        los = [PSO_PARAM_BOUNDS[n][0] for n, _ in PSO_INIT_FIELDS]
        his = [PSO_PARAM_BOUNDS[n][1] for n, _ in PSO_INIT_FIELDS]
        return los, his

    @app.callback(
        Output("run-pso-init-info", "children"),
        Input("run-pso-init", "value"),
        Input({"type": "pso-init-lo", "field": ALL}, "value"),
        Input({"type": "pso-init-hi", "field": ALL}, "value"),
        Input("run-pso-swarm", "value"),
    )
    def preview_pso_init(source, lo_vals, hi_vals, swarm):
        if not source:
            return "随机初始化（区间筛选不生效）"
        try:
            n_part = max(2, int(swarm if swarm is not None else 48))
            ranges = normalize_init_ranges(_pso_init_ranges_from_inputs(lo_vals, hi_vals))
        except (TypeError, ValueError) as exc:
            return f"⚠ {exc}"
        opt_ranges = {_PSO_TO_OPT_KEY[k]: v for k, v in ranges.items()}
        try:
            _rows, n_match = query_top(Path(source), ranges=opt_ranges, n=0)
        except OSError as exc:
            return f"⚠ 无法读取网格结果: {exc}"
        used = min(n_match, n_part)
        txt = f"网格结果中 {n_match} 条满足区间；取前 {used} 个作初始粒子"
        if used < n_part:
            txt += f"，其余 {n_part - used} 个随机"
        return txt

    @app.callback(
        Output({"type": "opt-lo", "field": ALL}, "value"),
        Output({"type": "opt-hi", "field": ALL}, "value"),
        Output("opt-range-default", "data"),
        Input("opt-source", "value"),
        Input("opt-range-reset", "n_clicks"),
    )
    def init_opt_ranges(source, _n_reset):
        # New data source or "重置筛选" → every field back to its full range.
        lo_vals, hi_vals, store = _opt_range_defaults(source)
        return lo_vals, hi_vals, store

    @app.callback(
        Output("opt-table", "data"),
        Output("opt-table", "selected_rows"),
        Output("opt-summary", "children"),
        Input("opt-source", "value"),
        Input({"type": "opt-lo", "field": ALL}, "value"),
        Input({"type": "opt-hi", "field": ALL}, "value"),
        Input("opt-sort-by", "value"),
        Input("opt-sort-dir", "value"),
        State("opt-range-default", "data"),
    )
    def refresh_opt_table(source, lo_vals, hi_vals, sort_by, sort_dir, defaults):
        if not source:
            return [], [], "无数据源（outputs/*/results.csv）"
        raw: dict[str, tuple[float | None, float | None]] = {}
        for key, lo, hi in zip(FILTER_FIELDS, lo_vals or [], hi_vals or []):
            raw[key] = (_opt_float(lo), _opt_float(hi))
        # Bounds that just restate the full data range count as "no filter".
        ranges = effective_ranges(
            Path(source),
            raw,
            {k: tuple(v) for k, v in (defaults or {}).items()},
        )
        active: list[str] = []
        empty_range = False
        for key, (lo_f, hi_f) in ranges.items():
            if lo_f is not None and hi_f is not None and lo_f > hi_f:
                empty_range = True
            name = FILTER_FIELDS[key][1].split(" (")[0]
            lo_t = "-∞" if lo_f is None else f"{lo_f:g}"
            hi_t = "+∞" if hi_f is None else f"{hi_f:g}"
            active.append(f"{name}∈[{lo_t},{hi_t}]")
        sort_key = sort_by if sort_by in SORT_COLUMNS else "G_omega"
        ascending = sort_dir == "asc"
        rows, n_match = query_top(
            Path(source),
            ranges=ranges,
            n=10,
            sort_by=sort_key,
            ascending=ascending,
        )
        sort_label = {
            "G_omega": "G_ω",
            "mu_min": "最低μ",
            "beta": "β",
            "reach_pct": "可达%",
            "task_phi": "任务φ",
            "task_psi": "任务ψ",
            "alpha1": "α1",
            "alpha2": "α2",
            "alpha3": "α3",
            "alpha4": "α4",
        }.get(sort_key, sort_key)
        dir_label = "最小→最大" if ascending else "最大→最小"
        filt_txt = "，".join(active) if active else "无（全范围）"
        if empty_range:
            filt_txt += "（注意：存在 下限>上限 的区间）"
        summary = (
            f"匹配 {n_match} 条  |  筛选: {filt_txt}  |  "
            f"排序: {sort_label} {dir_label}  |  "
            f"展示前 {len(rows)}"
        )
        return rows, [], summary

    @app.callback(
        Output("alpha1-deg", "value", allow_duplicate=True),
        Output("alpha2-deg", "value", allow_duplicate=True),
        Output("alpha3-deg", "value", allow_duplicate=True),
        Output("alpha4-deg", "value", allow_duplicate=True),
        Output("beta-deg", "value", allow_duplicate=True),
        Output("task-phi-deg", "value"),
        Output("task-psi-deg", "value"),
        Output("opt-apply-status", "children"),
        Input("opt-apply-btn", "n_clicks"),
        State("opt-table", "data"),
        State("opt-table", "selected_rows"),
        prevent_initial_call=True,
    )
    def fill_geom_from_opt(n_clicks, table_data, selected_rows):
        if not n_clicks:
            raise PreventUpdate
        if not table_data or not selected_rows:
            return (
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
                "请先在表中选中一行",
            )
        row = table_data[int(selected_rows[0])]
        a1 = float(row["alpha1_deg"])
        a2 = float(row["alpha2_deg"])
        a3 = float(row["alpha3_deg"])
        a4 = float(row["alpha4_deg"])
        beta = float(row["beta_deg"])
        try:
            tphi = float(row["task_phi_deg"])
            tpsi = float(row["task_psi_deg"])
            if not (np.isfinite(tphi) and np.isfinite(tpsi)):
                raise ValueError("non-finite task angles")
            task_vals = (tphi, tpsi)
            task_note = f" u6=({tphi:g}°,{tpsi:g}°)"
        except (TypeError, ValueError, KeyError):
            task_vals = (no_update, no_update)
            task_note = ""
        msg = (
            f"已填入 α=({a1:g},{a2:g},{a3:g},{a4:g}) β={beta:g}°{task_note}；"
            "请点「应用几何」生效"
        )
        return a1, a2, a3, a4, beta, task_vals[0], task_vals[1], msg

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
            "mu_min": (
                None
                if not np.isfinite(float(dex.mu_min))
                else float(dex.mu_min)
            ),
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
