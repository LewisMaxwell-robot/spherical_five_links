"""Launch grid-search or PSO optimizers as a background process."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_GRID = _ROOT / "scripts" / "optimize_dexterity_grid.py"
_PSO = _ROOT / "scripts" / "optimize_dexterity_pso.py"
_NAME_OK = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")


def sanitize_out_name(name: str, default: str) -> str:
    raw = (name or "").strip() or default
    if not raw or any(c not in _NAME_OK for c in raw) or raw in (".", ".."):
        raise ValueError("输出目录名只能含字母、数字、下划线和连字符")
    return raw


def build_grid_argv(
    *,
    step: float,
    task_step: float,
    workers: int,
    beta_fixed: bool,
    max_configs: int,
    top: int,
    out_name: str,
    device: str = "auto",
    batch_size: int = 128,
    save_task_poses: bool = False,
) -> tuple[list[str], Path]:
    if device not in ("auto", "gpu", "cpu"):
        raise ValueError("device 只能是 auto / gpu / cpu")
    name = sanitize_out_name(out_name, "ui_grid")
    out = _ROOT / "outputs" / name
    argv = [
        sys.executable,
        str(_GRID),
        "--step",
        str(float(step)),
        "--task-step",
        str(float(task_step)),
        "--device",
        device,
        "--batch-size",
        str(max(1, int(batch_size))),
        "--workers",
        str(max(1, int(workers))),
        "--max-configs",
        str(max(0, int(max_configs))),
        "--top",
        str(max(1, int(top))),
        "--out-dir",
        str(out),
    ]
    if beta_fixed:
        argv.extend(["--beta-fixed", "0"])
    if save_task_poses:
        argv.append("--save-task-poses")
    return argv, out


# PSO decision variables that can constrain the seed selection: (CLI name, UI label).
PSO_INIT_FIELDS: tuple[tuple[str, str], ...] = (
    ("alpha1", "α1 (°)"),
    ("alpha2", "α2 (°)"),
    ("alpha3", "α3 (°)"),
    ("alpha4", "α4 (°)"),
    ("beta", "β (°)"),
    ("phi", "任务φ (°)"),
    ("psi", "任务ψ (°)"),
)
# PSO search bounds (mirrors BOUNDS in scripts/optimize_dexterity_pso.py; a test
# keeps them in sync). Used as the "full range" defaults of the seed filter.
PSO_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "alpha1": (5.0, 175.0),
    "alpha2": (5.0, 175.0),
    "alpha3": (5.0, 175.0),
    "alpha4": (5.0, 175.0),
    "beta": (0.0, 175.0),
    "phi": (0.0, 180.0),
    "psi": (0.0, 180.0),
}
_LABELS = dict(PSO_INIT_FIELDS)


def _num(x) -> float | None:
    if x is None or x == "":
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v and abs(v) != float("inf") else None


def normalize_init_ranges(
    ranges: dict[str, tuple] | None,
) -> dict[str, tuple[float | None, float | None]]:
    """Keep only real constraints from UI (lo, hi) pairs.

    A side that is empty or already covers the whole search range of that
    parameter is open, so the default full-range inputs filter nothing (rows
    lacking φ/ψ are then kept too). lo > hi raises ValueError.
    """
    out: dict[str, tuple[float | None, float | None]] = {}
    for name, _label in PSO_INIT_FIELDS:
        if not ranges or name not in ranges:
            continue
        lo, hi = _num(ranges[name][0]), _num(ranges[name][1])
        b_lo, b_hi = PSO_PARAM_BOUNDS[name]
        if lo is not None and lo <= b_lo:
            lo = None
        if hi is not None and hi >= b_hi:
            hi = None
        if lo is not None and hi is not None and lo > hi:
            raise ValueError(
                f"初始粒子筛选 {_LABELS[name]}: 下限 {lo:g} > 上限 {hi:g}"
            )
        if lo is not None or hi is not None:
            out[name] = (lo, hi)
    return out


def resolve_init_csv(path: str | os.PathLike | None) -> Path | None:
    """Validate a PSO seed CSV: an existing outputs/*/results.csv (else ValueError)."""
    if path is None or str(path).strip() == "":
        return None
    p = Path(path).resolve()
    outputs = (_ROOT / "outputs").resolve()
    if p.name != "results.csv" or outputs not in p.parents:
        raise ValueError("初始粒子来源必须是 outputs/*/results.csv")
    if not p.is_file():
        raise ValueError(f"初始粒子来源不存在: {p.relative_to(outputs.parent)}")
    return p


def build_pso_argv(
    *,
    swarm: int,
    iters: int,
    w: float,
    c1: float,
    c2: float,
    vmax_frac: float,
    workers: int,
    device: str,
    seed: int,
    top: int,
    out_name: str,
    init_from: str | os.PathLike | None = None,
    init_ranges: dict[str, tuple] | None = None,
    beta_fixed: bool = False,
) -> tuple[list[str], Path]:
    if device not in ("auto", "gpu", "cpu"):
        raise ValueError("device 只能是 auto / gpu / cpu")
    init_csv = resolve_init_csv(init_from)
    seed_ranges = normalize_init_ranges(init_ranges) if init_csv is not None else {}
    if beta_fixed:
        # Match script: freeze β=0 for the whole run and for seed selection.
        seed_ranges["beta"] = (0.0, 0.0)
    name = sanitize_out_name(out_name, "ui_pso")
    out = _ROOT / "outputs" / name
    argv = [
        sys.executable,
        str(_PSO),
        "--swarm",
        str(max(2, int(swarm))),
        "--iters",
        str(max(1, int(iters))),
        "--w",
        str(float(w)),
        "--c1",
        str(float(c1)),
        "--c2",
        str(float(c2)),
        "--vmax-frac",
        str(float(vmax_frac)),
        "--workers",
        str(max(1, int(workers))),
        "--device",
        device,
        "--seed",
        str(int(seed)),
        "--top",
        str(max(1, int(top))),
        "--out-dir",
        str(out),
    ]
    if beta_fixed:
        argv.extend(["--beta-fixed", "0"])
    if init_csv is not None:
        argv.extend(["--init-from", str(init_csv)])
        for name, (lo, hi) in seed_ranges.items():
            lo_s = "" if lo is None else repr(float(lo))
            hi_s = "" if hi is None else repr(float(hi))
            argv.extend(["--init-range", f"{name}={lo_s}:{hi_s}"])
    return argv, out


class JobManager:
    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None
        self.log_path: Path | None = None
        self.kind: str = ""
        self.out_dir: Path | None = None
        self._log_file = None

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, argv: list[str], out_dir: Path, kind: str) -> None:
        if self.running():
            raise RuntimeError("已有优化任务在运行，请先停止")
        self._close_log()
        out_dir.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / "run.log"
        log_file = log_path.open("a", encoding="utf-8")
        log_file.write(
            f"\n--- start {time.strftime('%Y-%m-%d %H:%M:%S')} {kind} ---\n"
        )
        log_file.flush()
        self.proc = subprocess.Popen(
            argv,
            cwd=str(_ROOT),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self._log_file = log_file
        self.log_path = log_path
        self.kind = kind
        self.out_dir = out_dir

    def stop(self) -> str:
        if not self.running():
            return "当前没有在运行的优化"
        assert self.proc is not None
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                self.proc.kill()
            self.proc.wait(timeout=5)
        return "已发送停止信号"

    def tail(self, n: int = 12) -> str:
        if self.log_path is None or not self.log_path.is_file():
            return ""
        lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-n:])

    def status_line(self) -> str:
        if self.proc is None:
            return "空闲"
        code = self.proc.poll()
        where = ""
        if self.out_dir is not None:
            where = f"  → {self.out_dir.relative_to(_ROOT)}"
        if code is None:
            return f"运行中 ({self.kind}){where}"
        if code == 0:
            return f"已完成 ({self.kind}, exit 0){where}"
        if code < 0:
            return f"已停止 ({self.kind}, signal {-code}){where}"
        return f"已结束 ({self.kind}, exit {code}){where}"

    def _close_log(self) -> None:
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None


JOB = JobManager()
