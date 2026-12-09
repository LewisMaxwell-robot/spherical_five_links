"""Load / filter optimization grid CSVs for the Dash results panel."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_OUTPUTS = _ROOT / "outputs"

# path -> (mtime_ns, OptTable)
_CACHE: dict[Path, tuple[int, "OptTable"]] = {}


@dataclass(frozen=True)
class OptTable:
    """Column-oriented ok-rows from a results.csv."""

    alpha1: np.ndarray
    alpha2: np.ndarray
    alpha3: np.ndarray
    alpha4: np.ndarray
    beta: np.ndarray
    g_omega: np.ndarray
    mu_min: np.ndarray
    n_total: np.ndarray
    n_reachable: np.ndarray
    reach_pct: np.ndarray
    n_zero_mu: np.ndarray
    task_phi: np.ndarray
    task_psi: np.ndarray

    @property
    def n_rows(self) -> int:
        return int(self.g_omega.shape[0])


def list_result_csvs(outputs_dir: Path | None = None) -> list[Path]:
    """Discover outputs/*/results.csv, newest first."""
    root = outputs_dir if outputs_dir is not None else _DEFAULT_OUTPUTS
    if not root.is_dir():
        return []
    paths = sorted(
        (p for p in root.glob("*/results.csv") if p.is_file()),
        key=lambda p: p.stat().st_mtime_ns,
        reverse=True,
    )
    return paths


def is_grid_results(csv_path: Path) -> bool:
    """True for grid-search results (header has ``n_task_ok``; PSO ones don't)."""
    try:
        with Path(csv_path).open(newline="") as f:
            header = next(csv.reader(f), [])
    except OSError:
        return False
    return "n_task_ok" in header and "G_omega" in header


def list_grid_csvs(outputs_dir: Path | None = None) -> list[Path]:
    """outputs/*/results.csv written by the grid search, newest first."""
    return [p for p in list_result_csvs(outputs_dir) if is_grid_results(p)]


def _parse_float(val: str | None, default: float | None = None) -> float | None:
    if val is None or val == "":
        return default
    try:
        x = float(val)
    except (TypeError, ValueError):
        return default
    return x


def _empty_table() -> OptTable:
    empty_f = np.array([], dtype=float)
    empty_i = np.array([], dtype=int)
    return OptTable(
        alpha1=empty_f.copy(),
        alpha2=empty_f.copy(),
        alpha3=empty_f.copy(),
        alpha4=empty_f.copy(),
        beta=empty_f.copy(),
        g_omega=empty_f.copy(),
        mu_min=empty_f.copy(),
        n_total=empty_i.copy(),
        n_reachable=empty_i.copy(),
        reach_pct=empty_f.copy(),
        n_zero_mu=empty_i.copy(),
        task_phi=empty_f.copy(),
        task_psi=empty_f.copy(),
    )


def load_ok_rows(csv_path: Path, *, use_cache: bool = True) -> OptTable:
    """Load status==ok rows with finite G_omega; cache by mtime."""
    path = Path(csv_path).resolve()
    if not path.is_file():
        return _empty_table()
    mtime = path.stat().st_mtime_ns
    if use_cache and path in _CACHE and _CACHE[path][0] == mtime:
        return _CACHE[path][1]

    a1: list[float] = []
    a2: list[float] = []
    a3: list[float] = []
    a4: list[float] = []
    beta: list[float] = []
    g: list[float] = []
    mu_min: list[float] = []
    n_tot: list[int] = []
    n_reach: list[int] = []
    reach: list[float] = []
    n_zero: list[int] = []
    task_phi: list[float] = []
    task_psi: list[float] = []

    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if row.get("status") != "ok":
                continue
            gv = _parse_float(row.get("G_omega"))
            if gv is None or not np.isfinite(gv):
                continue
            n_t = int(_parse_float(row.get("N"), 0.0) or 0)
            n_r = int(_parse_float(row.get("n_reachable"), 0.0) or 0)
            rp = _parse_float(row.get("reach_pct"))
            if rp is None:
                rp = 100.0 * n_r / n_t if n_t > 0 else 0.0
            mv = _parse_float(row.get("mu_min"))
            if mv is None or not np.isfinite(mv):
                mv = float("nan")
            tp = _parse_float(row.get("task_phi_deg"))
            ts = _parse_float(row.get("task_psi_deg"))
            if tp is None or not np.isfinite(tp):
                tp = float("nan")
            if ts is None or not np.isfinite(ts):
                ts = float("nan")
            a1.append(float(_parse_float(row.get("alpha1_deg"), 0.0) or 0.0))
            a2.append(float(_parse_float(row.get("alpha2_deg"), 0.0) or 0.0))
            a3.append(float(_parse_float(row.get("alpha3_deg"), 0.0) or 0.0))
            a4.append(float(_parse_float(row.get("alpha4_deg"), 0.0) or 0.0))
            beta.append(float(_parse_float(row.get("beta_deg"), 0.0) or 0.0))
            g.append(float(gv))
            mu_min.append(float(mv))
            n_tot.append(n_t)
            n_reach.append(n_r)
            reach.append(float(rp))
            n_zero.append(int(_parse_float(row.get("n_zero_mu"), 0.0) or 0))
            task_phi.append(float(tp))
            task_psi.append(float(ts))

    table = OptTable(
        alpha1=np.asarray(a1, dtype=float),
        alpha2=np.asarray(a2, dtype=float),
        alpha3=np.asarray(a3, dtype=float),
        alpha4=np.asarray(a4, dtype=float),
        beta=np.asarray(beta, dtype=float),
        g_omega=np.asarray(g, dtype=float),
        mu_min=np.asarray(mu_min, dtype=float),
        n_total=np.asarray(n_tot, dtype=int),
        n_reachable=np.asarray(n_reach, dtype=int),
        reach_pct=np.asarray(reach, dtype=float),
        n_zero_mu=np.asarray(n_zero, dtype=int),
        task_phi=np.asarray(task_phi, dtype=float),
        task_psi=np.asarray(task_psi, dtype=float),
    )
    if use_cache:
        _CACHE[path] = (mtime, table)
    return table


def clear_cache() -> None:
    _CACHE.clear()


def unique_betas(csv_path: Path) -> list[float]:
    table = load_ok_rows(csv_path)
    if table.n_rows == 0:
        return []
    return sorted({float(x) for x in np.unique(table.beta)})


_SORT_COLUMNS = {
    "G_omega": "g_omega",
    "mu_min": "mu_min",
    "beta": "beta",
    "reach_pct": "reach_pct",
    "task_phi": "task_phi",
    "task_psi": "task_psi",
    "alpha1": "alpha1",
    "alpha2": "alpha2",
    "alpha3": "alpha3",
    "alpha4": "alpha4",
}
SORT_COLUMNS = _SORT_COLUMNS


def _sort_indices(values: np.ndarray, ascending: bool) -> np.ndarray:
    """Argsort with non-finite values always at the end."""
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    finite_idx = np.flatnonzero(finite)
    other_idx = np.flatnonzero(~finite)
    if finite_idx.size == 0:
        return other_idx
    order = np.argsort(values[finite_idx], kind="mergesort")
    if not ascending:
        order = order[::-1]
    return np.concatenate([finite_idx[order], other_idx])


# Filterable fields: key -> (OptTable attribute, UI label). Order = UI order.
FILTER_FIELDS: dict[str, tuple[str, str]] = {
    "alpha1": ("alpha1", "α1 (°)"),
    "alpha2": ("alpha2", "α2 (°)"),
    "alpha3": ("alpha3", "α3 (°)"),
    "alpha4": ("alpha4", "α4 (°)"),
    "beta": ("beta", "β (°)"),
    "task_phi": ("task_phi", "任务φ (°)"),
    "task_psi": ("task_psi", "任务ψ (°)"),
    "g_omega": ("g_omega", "全局灵巧度 G_ω"),
    "mu_min": ("mu_min", "最低灵巧度 μ"),
    "reach_pct": ("reach_pct", "可达度 (%)"),
}

Range = tuple[float | None, float | None]

# Float tolerance so integer-valued bounds (e.g. 30 ≤ α ≤ 60) are inclusive.
_RANGE_EPS = 1e-9


def _clean_bound(x) -> float | None:
    if x is None or x == "":
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _range_mask(values: np.ndarray, lo: float | None, hi: float | None, key: str) -> np.ndarray:
    """Inclusive [lo, hi] mask; NaN passes only when the range is effectively open.

    ``mu_min`` is NaN for designs with no reachable tip, so a pure lower
    bound ≤ 0 keeps them (unchanged legacy semantics).
    """
    finite = np.isfinite(values)
    mask = np.ones(values.shape, dtype=bool)
    if lo is not None:
        mask &= finite & (values >= lo - _RANGE_EPS)
    if hi is not None:
        mask &= finite & (values <= hi + _RANGE_EPS)
    nan_ok = hi is None and (lo is None or (key == "mu_min" and lo <= 0.0))
    if nan_ok:
        mask |= ~finite
    return mask


def data_bounds(csv_path: Path) -> dict[str, tuple[float, float] | None]:
    """Per-field (min, max) over finite ok-row values; None when no finite data."""
    table = load_ok_rows(csv_path)
    out: dict[str, tuple[float, float] | None] = {}
    for key, (attr, _label) in FILTER_FIELDS.items():
        vals = getattr(table, attr)
        vals = vals[np.isfinite(vals)] if vals.size else vals
        out[key] = (float(vals.min()), float(vals.max())) if vals.size else None
    return out


def default_ranges(csv_path: Path) -> dict[str, tuple[float, float] | None]:
    """Full-data range per field, rounded outward to 6 decimals (None = no data)."""
    out: dict[str, tuple[float, float] | None] = {}
    for key, b in data_bounds(csv_path).items():
        if b is None:
            out[key] = None
        else:
            out[key] = (math.floor(b[0] * 1e6) / 1e6, math.ceil(b[1] * 1e6) / 1e6)
    return out


def effective_ranges(
    csv_path: Path,
    ranges: dict[str, Range],
    defaults: dict[str, tuple[float, float] | None] | None = None,
) -> dict[str, Range]:
    """Drop bounds that merely restate the full data range.

    A side is treated as open when it is empty, equals the remembered default
    for that field (``defaults``, possibly stale if the CSV has grown), or
    already covers the current data min/max. Fields with both sides open are
    removed, so the default view keeps every row (including NaN-μ rows).
    """
    bounds = data_bounds(csv_path)
    out: dict[str, Range] = {}
    for key, rng in ranges.items():
        if key not in FILTER_FIELDS:
            continue
        lo = _clean_bound(rng[0])
        hi = _clean_bound(rng[1])
        d = (defaults or {}).get(key)
        b = bounds.get(key)
        if lo is not None:
            if (d is not None and abs(lo - float(d[0])) <= _RANGE_EPS) or (
                b is not None and lo <= b[0] + _RANGE_EPS
            ):
                lo = None
        if hi is not None:
            if (d is not None and abs(hi - float(d[1])) <= _RANGE_EPS) or (
                b is not None and hi >= b[1] - _RANGE_EPS
            ):
                hi = None
        if lo is not None or hi is not None:
            out[key] = (lo, hi)
    return out


def query_top(
    csv_path: Path,
    *,
    g_min: float = 0.0,
    beta: float | None = None,
    reach_min: float = 0.0,
    mu_min: float = 0.0,
    ranges: dict[str, Range] | None = None,
    n: int = 10,
    sort_by: str = "G_omega",
    ascending: bool = False,
) -> tuple[list[dict], int]:
    """Filter ok-rows and return (first n after sort, match_count).

    ``ranges`` maps a ``FILTER_FIELDS`` key to an inclusive ``(lo, hi)``;
    either bound may be None (open). It combines (AND) with the legacy
    scalar filters ``g_min`` / ``beta`` / ``reach_min`` / ``mu_min``.

    sort_by: any key of ``SORT_COLUMNS`` (G_omega, mu_min, beta, reach_pct,
    task_phi, task_psi, alpha1..alpha4)
    ascending: True = min→max, False = max→min
    """
    table = load_ok_rows(csv_path)
    if table.n_rows == 0:
        return [], 0

    g0 = float(g_min)
    r0 = float(reach_min)
    m0 = float(mu_min)
    mask = (table.g_omega >= g0) & (table.reach_pct >= r0)
    # Missing mu_min (NaN) only passes when threshold ≤ 0
    mask &= ((~np.isfinite(table.mu_min)) & (m0 <= 0.0)) | (
        np.isfinite(table.mu_min) & (table.mu_min >= m0)
    )
    if beta is not None:
        mask &= np.isclose(table.beta, float(beta), rtol=0.0, atol=1e-9)
    for key, bounds in (ranges or {}).items():
        if key not in FILTER_FIELDS:
            continue
        lo = _clean_bound(bounds[0])
        hi = _clean_bound(bounds[1])
        if lo is None and hi is None:
            continue
        values = getattr(table, FILTER_FIELDS[key][0])
        mask &= _range_mask(values, lo, hi, key)

    idx = np.flatnonzero(mask)
    match_count = int(idx.size)
    if match_count == 0:
        return [], 0

    col_attr = _SORT_COLUMNS.get(sort_by, "g_omega")
    values = getattr(table, col_attr)[idx]
    order = idx[_sort_indices(values, ascending)]
    top_idx = order[: max(0, int(n))]

    rows: list[dict] = []
    for i, j in enumerate(top_idx, 1):
        mv = float(table.mu_min[j])
        tp = float(table.task_phi[j])
        ts = float(table.task_psi[j])
        rows.append(
            {
                "rank": i,
                "alpha1_deg": float(table.alpha1[j]),
                "alpha2_deg": float(table.alpha2[j]),
                "alpha3_deg": float(table.alpha3[j]),
                "alpha4_deg": float(table.alpha4[j]),
                "beta_deg": float(table.beta[j]),
                "G_omega": round(float(table.g_omega[j]), 6),
                "mu_min": None if not np.isfinite(mv) else round(mv, 6),
                "task_phi_deg": None if not np.isfinite(tp) else round(tp, 1),
                "task_psi_deg": None if not np.isfinite(ts) else round(ts, 1),
                "N": int(table.n_total[j]),
                "n_reachable": int(table.n_reachable[j]),
                "reach_pct": round(float(table.reach_pct[j]), 2),
                "n_zero_mu": int(table.n_zero_mu[j]),
            }
        )
    return rows, match_count
