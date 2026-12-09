"""Unit tests for optimization CSV load / filter helpers."""

from __future__ import annotations

from pathlib import Path

from app.opt_results import (
    FILTER_FIELDS,
    clear_cache,
    data_bounds,
    list_result_csvs,
    load_ok_rows,
    query_top,
    unique_betas,
)


def _write_csv(
    path: Path,
    rows: list[dict],
    *,
    with_reach: bool,
    with_mu_min: bool = False,
) -> None:
    fields = [
        "alpha1_deg",
        "alpha2_deg",
        "alpha3_deg",
        "alpha4_deg",
        "beta_deg",
        "G_omega",
        "N",
        "n_reachable",
        "n_zero_mu",
        "status",
    ]
    if with_mu_min:
        fields.insert(fields.index("N"), "mu_min")
    if with_reach:
        fields.insert(fields.index("n_zero_mu"), "reach_pct")
    lines = [",".join(fields)]
    for r in rows:
        vals = []
        for k in fields:
            v = r.get(k, "")
            vals.append("" if v is None else str(v))
        lines.append(",".join(vals))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_list_result_csvs(tmp_path: Path):
    a = tmp_path / "run_a"
    b = tmp_path / "run_b"
    a.mkdir()
    b.mkdir()
    (a / "results.csv").write_text("x\n", encoding="utf-8")
    (b / "results.csv").write_text("x\n", encoding="utf-8")
    paths = list_result_csvs(tmp_path)
    assert len(paths) == 2
    assert all(p.name == "results.csv" for p in paths)


def test_reach_pct_backfill_and_filters(tmp_path: Path):
    clear_cache()
    csv_path = tmp_path / "results.csv"
    _write_csv(
        csv_path,
        [
            # no reach_pct column → 50%
            dict(
                alpha1_deg=10,
                alpha2_deg=20,
                alpha3_deg=30,
                alpha4_deg=40,
                beta_deg=0,
                G_omega=0.4,
                N=100,
                n_reachable=50,
                n_zero_mu=50,
                status="ok",
            ),
            dict(
                alpha1_deg=11,
                alpha2_deg=21,
                alpha3_deg=31,
                alpha4_deg=41,
                beta_deg=30,
                G_omega=0.5,
                N=100,
                n_reachable=90,
                n_zero_mu=10,
                status="ok",
            ),
            dict(
                alpha1_deg=12,
                alpha2_deg=22,
                alpha3_deg=32,
                alpha4_deg=42,
                beta_deg=0,
                G_omega=0.6,
                N=100,
                n_reachable=80,
                n_zero_mu=20,
                status="ok",
            ),
            dict(
                alpha1_deg=1,
                alpha2_deg=1,
                alpha3_deg=1,
                alpha4_deg=1,
                beta_deg=0,
                G_omega="",
                N=0,
                n_reachable=0,
                n_zero_mu=0,
                status="build_fail:x",
            ),
        ],
        with_reach=False,
    )

    table = load_ok_rows(csv_path, use_cache=False)
    assert table.n_rows == 3
    assert abs(float(table.reach_pct[0]) - 50.0) < 1e-9

    betas = unique_betas(csv_path)
    assert betas == [0.0, 30.0]

    rows, n_match = query_top(csv_path, g_min=0.45, beta=0.0, reach_min=70.0, n=10)
    assert n_match == 1
    assert len(rows) == 1
    assert rows[0]["G_omega"] == 0.6
    assert rows[0]["beta_deg"] == 0.0
    assert rows[0]["rank"] == 1


def test_query_top_sorts_by_g(tmp_path: Path):
    clear_cache()
    csv_path = tmp_path / "results.csv"
    _write_csv(
        csv_path,
        [
            dict(
                alpha1_deg=1,
                alpha2_deg=1,
                alpha3_deg=1,
                alpha4_deg=1,
                beta_deg=0,
                G_omega=0.1,
                N=10,
                n_reachable=5,
                reach_pct=50,
                n_zero_mu=5,
                status="ok",
            ),
            dict(
                alpha1_deg=2,
                alpha2_deg=2,
                alpha3_deg=2,
                alpha4_deg=2,
                beta_deg=0,
                G_omega=0.3,
                N=10,
                n_reachable=9,
                reach_pct=90,
                n_zero_mu=1,
                status="ok",
            ),
            dict(
                alpha1_deg=3,
                alpha2_deg=3,
                alpha3_deg=3,
                alpha4_deg=3,
                beta_deg=0,
                G_omega=0.2,
                N=10,
                n_reachable=7,
                reach_pct=70,
                n_zero_mu=3,
                status="ok",
            ),
        ],
        with_reach=True,
    )
    rows, n_match = query_top(csv_path, n=2)
    assert n_match == 3
    assert [r["G_omega"] for r in rows] == [0.3, 0.2]
    assert [r["rank"] for r in rows] == [1, 2]

    rows_asc, _ = query_top(csv_path, n=2, sort_by="G_omega", ascending=True)
    assert [r["G_omega"] for r in rows_asc] == [0.1, 0.2]

    rows_reach, _ = query_top(
        csv_path,
        n=3,
        sort_by="reach_pct",
        ascending=False,
    )
    assert [r["reach_pct"] for r in rows_reach] == [90.0, 70.0, 50.0]

    rows_reach_asc, _ = query_top(
        csv_path,
        n=2,
        sort_by="reach_pct",
        ascending=True,
    )
    assert [r["reach_pct"] for r in rows_reach_asc] == [50.0, 70.0]


def test_mu_min_filter_and_sort(tmp_path: Path):
    clear_cache()
    csv_path = tmp_path / "results.csv"
    _write_csv(
        csv_path,
        [
            dict(
                alpha1_deg=1,
                alpha2_deg=1,
                alpha3_deg=1,
                alpha4_deg=1,
                beta_deg=0,
                G_omega=0.4,
                mu_min=0.1,
                N=10,
                n_reachable=8,
                reach_pct=80,
                n_zero_mu=2,
                status="ok",
            ),
            dict(
                alpha1_deg=2,
                alpha2_deg=2,
                alpha3_deg=2,
                alpha4_deg=2,
                beta_deg=0,
                G_omega=0.5,
                mu_min=0.3,
                N=10,
                n_reachable=9,
                reach_pct=90,
                n_zero_mu=1,
                status="ok",
            ),
            dict(
                alpha1_deg=3,
                alpha2_deg=3,
                alpha3_deg=3,
                alpha4_deg=3,
                beta_deg=0,
                G_omega=0.45,
                mu_min=0.2,
                N=10,
                n_reachable=9,
                reach_pct=90,
                n_zero_mu=1,
                status="ok",
            ),
        ],
        with_reach=True,
        with_mu_min=True,
    )
    rows, n_match = query_top(csv_path, mu_min=0.25, n=10)
    assert n_match == 1
    assert rows[0]["mu_min"] == 0.3

    rows_desc, _ = query_top(csv_path, sort_by="mu_min", ascending=False, n=3)
    assert [r["mu_min"] for r in rows_desc] == [0.3, 0.2, 0.1]

    rows_asc, _ = query_top(csv_path, sort_by="mu_min", ascending=True, n=2)
    assert [r["mu_min"] for r in rows_asc] == [0.1, 0.2]


def _range_fixture(tmp_path: Path) -> Path:
    clear_cache()
    csv_path = tmp_path / "results.csv"
    base = dict(N=10, n_zero_mu=0, status="ok")
    rows = [
        dict(alpha1_deg=10, alpha2_deg=20, alpha3_deg=30, alpha4_deg=40, beta_deg=0,
             G_omega=0.2, mu_min=0.05, n_reachable=5, reach_pct=50, **base),
        dict(alpha1_deg=30, alpha2_deg=60, alpha3_deg=90, alpha4_deg=120, beta_deg=60,
             G_omega=0.5, mu_min=0.30, n_reachable=9, reach_pct=90, **base),
        dict(alpha1_deg=60, alpha2_deg=60, alpha3_deg=60, alpha4_deg=60, beta_deg=90,
             G_omega=0.4, mu_min=0.20, n_reachable=8, reach_pct=80, **base),
        # no reachable tip → mu_min NaN
        dict(alpha1_deg=90, alpha2_deg=90, alpha3_deg=90, alpha4_deg=90, beta_deg=30,
             G_omega=0.0, mu_min="", n_reachable=0, reach_pct=0, **base),
    ]
    fields = [
        "alpha1_deg", "alpha2_deg", "alpha3_deg", "alpha4_deg", "beta_deg",
        "G_omega", "mu_min", "N", "n_reachable", "reach_pct", "n_zero_mu", "status",
    ]
    lines = [",".join(fields)]
    for r in rows:
        lines.append(",".join(str(r.get(k, "")) for k in fields))
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path


def test_range_filters_each_field_inclusive(tmp_path: Path):
    p = _range_fixture(tmp_path)

    def g_of(**ranges):
        rows, n = query_top(p, ranges=ranges, n=10, sort_by="G_omega")
        return [r["G_omega"] for r in rows], n

    # inclusive on both ends; each optimization parameter
    assert g_of(alpha1=(30, 60))[0] == [0.5, 0.4]
    assert g_of(alpha2=(None, 20))[0] == [0.2]
    assert g_of(alpha3=(90, None))[0] == [0.5, 0.0]
    assert g_of(alpha4=(50, 100))[0] == [0.4, 0.0]
    assert g_of(alpha4=(40, 120))[1] == 4  # endpoints inclusive
    assert g_of(beta=(30, 60))[0] == [0.5, 0.0]
    # metrics
    assert g_of(g_omega=(0.3, 0.45))[0] == [0.4]
    assert g_of(mu_min=(0.1, 0.25))[0] == [0.4]
    assert g_of(reach_pct=(80, 90))[0] == [0.5, 0.4]
    # combined (AND)
    vals, n = g_of(alpha1=(10, 60), reach_pct=(60, 100), g_omega=(None, 0.45))
    assert vals == [0.4] and n == 1
    # open / empty ranges are ignored; lo > hi matches nothing
    assert g_of(alpha1=(None, None))[1] == 4
    assert g_of(alpha1=(60, 30))[1] == 0
    # unknown keys ignored
    assert g_of(bogus=(1, 2))[1] == 4


def test_range_nan_mu_min_and_task_angles(tmp_path: Path):
    p = _range_fixture(tmp_path)
    # NaN μ passes only for open / lower bound ≤ 0 (legacy semantics)
    _, n_open = query_top(p, ranges={"mu_min": (0.0, None)})
    assert n_open == 4
    _, n_pos = query_top(p, ranges={"mu_min": (0.01, None)})
    assert n_pos == 3
    _, n_hi = query_top(p, ranges={"mu_min": (None, 0.25)})
    assert n_hi == 2  # NaN row excluded by an upper bound
    # fixture lacks task φ/ψ → NaN → excluded once a bound is set
    _, n_phi = query_top(p, ranges={"task_phi": (0, 180)})
    assert n_phi == 0
    _, n_phi_open = query_top(p, ranges={"task_phi": (None, None)})
    assert n_phi_open == 4


def test_sort_by_alpha_and_data_bounds(tmp_path: Path):
    p = _range_fixture(tmp_path)
    rows, _ = query_top(p, sort_by="alpha1", ascending=True, n=2)
    assert [r["alpha1_deg"] for r in rows] == [10.0, 30.0]
    b = data_bounds(p)
    assert b["alpha1"] == (10.0, 90.0)
    assert b["mu_min"] == (0.05, 0.30)
    assert b["task_phi"] is None
    assert set(b) == set(FILTER_FIELDS)


def test_default_ranges_cover_everything(tmp_path: Path):
    from app.opt_results import default_ranges, effective_ranges

    p = _range_fixture(tmp_path)
    d = default_ranges(p)
    assert d["alpha1"] == (10.0, 90.0)
    assert d["mu_min"] == (0.05, 0.3)
    assert d["task_phi"] is None

    # Using every field's default range filters nothing (NaN-μ row stays)
    full = {k: v for k, v in d.items() if v is not None}
    assert effective_ranges(p, full, d) == {}
    rows, n = query_top(p, ranges=effective_ranges(p, full, d), n=10)
    assert n == 4

    # Tightening one side keeps only that side
    tight = dict(full, alpha1=(30.0, 90.0), mu_min=(0.05, 0.25))
    eff = effective_ranges(p, tight, d)
    assert eff == {"alpha1": (30.0, None), "mu_min": (None, 0.25)}

    # Stale defaults (CSV grew / shrank since) still count as open
    stale = {"alpha1": (20.0, 80.0)}
    assert effective_ranges(p, {"alpha1": (20.0, 80.0)}, stale) == {}
    # user range wider than data → open
    assert effective_ranges(p, {"beta": (-5.0, 999.0)}, d) == {}
    # single-point selection survives
    assert effective_ranges(p, {"beta": (30.0, 30.0)}, d) == {"beta": (30.0, 30.0)}
