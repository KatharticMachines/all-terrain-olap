#!/usr/bin/env python3
"""Generate the four publication figures (vector PDF) directly from the raw JSON files.

  figures/fig1_coverage_gap.pdf       coverage audit: six SQL corpora + Redset telemetry
  figures/fig2_incumbent_cliffs.pdf   (a) paved-road geomeans, (b) core off-road queries per class, (c) fastest engine
  figures/fig3_scaling_cliffs.pdf     scaling curves of the three engines on five off-road query shapes
  figures/fig4_escape_hatches.pdf     (a-c) flat SQL vs workaround latency, time split and code size; (d-g) traps

Every label, legend entry and annotation is plain English: no artifact ID is ever drawn.

No number is hard-coded: every plotted value is read from benchmarks/*.json. Only the three
official incumbents are plotted (allow-lists in atdata.py). Engine colors are fixed slots of a
validated categorical palette; every series also carries a second encoding (marker or hatch)
so the figures survive grayscale print.

Run:  python3 scripts/generate_figures.py
"""
from __future__ import annotations

from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from atdata import (
    CATEGORY_ORDER, CLASS_ORDER, CLASS_SHORT, ENGINE_COLOR, ENGINE_HATCH, ENGINE_LABEL, ENGINE_MARKER,
    ENGINES, F_AT, F_CH_MT, F_FREQ, F_PAVED, F_PAVED_SUM, F_REDSET, F_SWEEP, F_WA, FIG, GROUP_SHORT, GROUPS,
    FIG3_ROWS, STRATEGIES, STRATEGY_OF, STRATEGY_SHORT, SWEEP_ENGINES, best_flat, fastest_engine, geomean,
    group_of, load, short_id, task_fig,
)

INK = "#1a1a1a"
MUTED = "#6b6b6b"
GRID = "#d9d9d9"
BAND = "#f3f1ec"
BLUE = "#2a78d6"     # non-engine series 1 (export / ingest; z-score)
ORANGE = "#eb6834"   # non-engine series 2 (compute; min-max)
SEQ = "Blues"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "hatch.linewidth": 0.5,
})

at = load(F_AT)
psum = load(F_PAVED_SUM)
chmt = load(F_CH_MT)
wa = load(F_WA)
freq = load(F_FREQ)
redset = load(F_REDSET)
sweep = load(F_SWEEP)
TIMEOUT_MS = at["timeout_s"] * 1000.0
W = wa["workarounds"]
BY_ID = {w["workaround_id"]: w for w in W}
FIG.mkdir(exist_ok=True)


def soft_grid(ax, axis="y"):
    ax.grid(True, axis=axis, color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


# =============================================================================
# Figure 1: coverage gap
# =============================================================================
def fig1() -> None:
    corp = ["public_bi", "clickbench", "tpch", "tpcds", "job_imdb", "sqlstorm"]
    corp_lab = ["Public BI", "ClickBench", "TPC-H", "TPC-DS", "JOB", "SQLStorm\n(LLM-written)"]
    paved = [
        ("op_agg_any", "Aggregation (any)"),
        ("op_filter_where", "WHERE filter"),
        ("op_group_by", "GROUP BY"),
        ("op_join_equi", "Equi-join"),
        ("pred_range_inequality", "Range predicate"),
        ("op_order_by", "ORDER BY"),
        ("op_topk_order_limit", "Top-k (ORDER BY + LIMIT)"),
        ("op_count_distinct", "COUNT(DISTINCT)"),
    ]
    off = [
        ("offroad_having_threshold", "Thresholded HAVING"),
        ("offroad_cube_rootcause", "CUBE / ROLLUP / GROUPING SETS"),
        ("offroad_cyclic_join", "Cyclic multi-way join"),
        ("offroad_recursive_reachability", "WITH RECURSIVE"),
        ("offroad_funnel_asof", "Funnel / ASOF / MATCH_RECOGNIZE"),
        ("offroad_factorized_gram_mul", "Aggregates of products over joins"),
        ("offroad_interval_overlap", "Interval overlap join"),
        ("offroad_pareto_dominance", "Skyline / dominance (NOT EXISTS)"),
        ("offroad_fuzzy_spatial_join", "Fuzzy / similarity join"),
    ]

    def mat(keys):
        return np.array([[freq["corpora"][c]["pcts"].get(k, 0.0) for c in corp] for k, _ in keys])

    mp, mo = mat(paved), mat(off)
    fig = plt.figure(figsize=(7.1, 2.75))
    gs = fig.add_gridspec(2, 2, width_ratios=[3.0, 1.25], height_ratios=[len(paved), len(off)],
                          hspace=0.12, wspace=0.42)
    ax_p = fig.add_subplot(gs[0, 0])
    ax_o = fig.add_subplot(gs[1, 0])
    ax_r = fig.add_subplot(gs[:, 1])

    for ax, m, keys, title in ((ax_p, mp, paved, "Paved-road constructs"), (ax_o, mo, off, "Off-road primitives")):
        ax.imshow(m, cmap=SEQ, vmin=0, vmax=100, aspect="auto")
        ax.set_yticks(range(len(keys)))
        ax.set_yticklabels([lab for _, lab in keys])
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m[i, j]
                txt = "0" if v == 0 else ("<0.1" if v < 0.05 else (f"{v:.1f}" if v < 10 else f"{v:.0f}"))
                ax.text(j, i, txt, ha="center", va="center", fontsize=6.8,
                        color="white" if v >= 55 else (MUTED if v == 0 else INK))
        ax.set_xticks(np.arange(-0.5, m.shape[1], 1), minor=True)
        ax.set_yticks(np.arange(-0.5, m.shape[0], 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.2)
        ax.tick_params(which="both", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_ylabel(title, fontsize=7.5, color=MUTED)
        ax.axvline(4.5, color=INK, linewidth=0.8)
    ax_p.set_xticks(range(len(corp)))
    ax_p.set_xticklabels(corp_lab)
    ax_p.xaxis.tick_top()
    ax_p.tick_params(axis="x", pad=1)
    ax_o.set_xticks([])
    ax_p.set_title("(a) Share of parsed statements using each construct (%)", loc="left", pad=22)

    cats = [("pct_has_agg", "Has aggregation"), ("pct_has_join", "Has join"),
            ("pct_joins_3plus", "3+ joins"), ("pct_joins_5plus", "5+ joins")]
    y = np.arange(len(cats))
    h = 0.36
    for k, (kind, lab, col, hatch) in enumerate((("provisioned", "Provisioned", BLUE, ""),
                                                  ("serverless", "Serverless", ORANGE, "///"))):
        vals = [redset[kind]["select_stats"][c] for c, _ in cats]
        bars = ax_r.barh(y + (k - 0.5) * (h + 0.04), vals, height=h, color=col, hatch=hatch,
                         edgecolor="white", linewidth=0.6, label=f"{lab} (n={redset[kind]['select_stats']['n_sel']:,})",
                         zorder=3)
        for b, v in zip(bars, vals):
            ax_r.text(v + 1.5, b.get_y() + b.get_height() / 2, f"{v:.1f}", va="center", fontsize=6.8)
    ax_r.set_yticks(y)
    ax_r.set_yticklabels([lab for _, lab in cats])
    ax_r.invert_yaxis()
    ax_r.set_xlim(0, 112)
    ax_r.set_xlabel("% of sampled SELECTs")
    ax_r.set_title("(b) Redset telemetry\n(no SQL text available)", loc="left")
    soft_grid(ax_r, "x")
    ax_r.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.42, -0.14), handlelength=1.2, borderaxespad=0.2)
    fig.savefig(FIG / "fig1_coverage_gap.pdf")
    plt.close(fig)


# =============================================================================
# Figure 2: incumbents on the paved road and off it
# =============================================================================
def fig2() -> None:
    fig = plt.figure(figsize=(7.1, 2.15))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.95, 2.6, 0.95], wspace=0.36)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # (a) paved-road geomeans
    eng3 = ["duckdb_pypi", "chdb_mergetree", "datafusion"]
    suites = [("tpch", "TPC-H\nSF 10"), ("clickbench", "ClickBench\n10M")]
    w = 0.24
    for si, (su, _) in enumerate(suites):
        for ei, e in enumerate(eng3):
            if e == "chdb_mergetree":
                q = chmt["suites"][su]["queries"]
                assert all(x["status"] == "OK" for x in q)
                v = geomean([x["hot_ms"] for x in q])
            else:
                v = psum["suites"][su]["engines"][e]["geomean_completed_ms"]
            x = si + (ei - 1) * w
            ax_a.bar(x, v, width=w * 0.92, color=ENGINE_COLOR[e], hatch=ENGINE_HATCH[e], edgecolor="white",
                     linewidth=0.5, zorder=3)
            ax_a.text(x, v * 1.08, f"{v:.1f}", ha="center", va="bottom", fontsize=6.2, rotation=90)
    ax_a.set_yscale("log")
    ax_a.set_ylim(5, 900)
    ax_a.set_xticks(range(len(suites)))
    ax_a.set_xticklabels([lab for _, lab in suites], fontsize=7)
    ax_a.set_ylabel("Geomean hot latency (ms, log)")
    ax_a.set_title("(a) Paved road", loc="left")
    soft_grid(ax_a)

    # (b) core off-road queries per class: geomean of completed queries + failure counts
    core = [t for t in at["tasks"] if t["track"] == "core"]
    w = 0.26
    for ci, cl in enumerate(CLASS_ORDER):
        ts = [t for t in core if t["class"] == cl]
        for ei, e in enumerate(ENGINES):
            ok = [t["engines"][e]["hot_ms"] for t in ts if t["engines"][e]["status"] == "OK"]
            st = Counter(t["engines"][e]["status"] for t in ts)
            nfail = st.get("TIMEOUT", 0) + st.get("OOM", 0)
            nuns = st.get("UNSUPPORTED", 0)
            x = ci + (ei - 1) * w
            if ok:
                ax_b.bar(x, geomean(ok), width=w * 0.92, color=ENGINE_COLOR[e], hatch=ENGINE_HATCH[e],
                         edgecolor="white", linewidth=0.5, zorder=3)
            elif nfail or nuns:
                ax_b.bar(x, TIMEOUT_MS, width=w * 0.92, facecolor="none", edgecolor=ENGINE_COLOR[e],
                         linewidth=0.9, linestyle="--", zorder=3)
            if nfail or nuns:
                lab = (f"{nfail}F" if nfail else "") + (f"{nuns}U" if nuns else "")
                ax_b.text(x, TIMEOUT_MS * 1.25, lab, ha="center", va="bottom", fontsize=5.8, rotation=90, color=INK)
    ax_b.axhline(TIMEOUT_MS, color=INK, linewidth=0.7, linestyle=":", zorder=2)
    ax_b.text(-0.5, TIMEOUT_MS * 0.86, "30 s timeout", ha="left", va="top", fontsize=6.5, color=MUTED)
    ax_b.set_yscale("log")
    ax_b.set_ylim(50, 4e5)
    ax_b.set_xticks(range(len(CLASS_ORDER)))
    ax_b.set_xticklabels([CLASS_SHORT[c] for c in CLASS_ORDER], fontsize=6.6)
    ax_b.set_xlim(-0.55, len(CLASS_ORDER) - 0.45)
    ax_b.set_ylabel("Geomean, completed queries (ms, log)")
    ax_b.set_title("(b) Off-road: the 32 core queries, by class", loc="left")
    soft_grid(ax_b)

    # (c) fastest engine per task, by task group
    rows = [("Paved\nroad", None)] + [(GROUP_SHORT[g], g) for g in GROUPS]
    ylab = []
    for ri, (lab, g) in enumerate(rows):
        if g is None:
            c: Counter = Counter()
            for su in ("tpch", "clickbench"):
                cq = chmt["suites"][su]["queries"]
                pv = load(F_PAVED)["suites"][su]
                for i, x in enumerate(cq):
                    lat = {"duckdb_pypi": pv["duckdb_pypi"]["queries"][i]["hot_ms"], "chdb": x["hot_ms"],
                           "datafusion": pv["datafusion"]["queries"][i]["hot_ms"]}
                    c[min(lat, key=lat.get)] += 1
        else:
            c = Counter(fastest_engine(t) for t in at["tasks"] if group_of(t) == g)
        n = sum(c.values())
        left = 0.0
        for e in ENGINES + [None]:
            v = c.get(e, 0)
            if not v:
                continue
            if e is None:
                ax_c.barh(ri, v / n * 100, left=left, height=0.62, facecolor="white", edgecolor=MUTED,
                          linewidth=0.8, linestyle="--", zorder=3)
            else:
                ax_c.barh(ri, v / n * 100, left=left, height=0.62, color=ENGINE_COLOR[e], hatch=ENGINE_HATCH[e],
                          edgecolor="white", linewidth=0.5, zorder=3)
            ax_c.text(left + v / n * 50, ri, str(v), ha="center", va="center", fontsize=6.5, color=INK,
                      bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.85), zorder=4)
            left += v / n * 100
        ylab.append(f"{lab} ({n})")
    ax_c.set_yticks(range(len(rows)))
    ax_c.set_yticklabels(ylab, fontsize=6.4)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, 100)
    ax_c.set_xlabel("% of queries")
    ax_c.set_title("(c) Fastest engine", loc="left")
    ax_c.tick_params(axis="y", length=0)

    handles = [Patch(facecolor=ENGINE_COLOR[e], hatch=ENGINE_HATCH[e], edgecolor="white",
                     label=ENGINE_LABEL[e]) for e in ENGINES]
    handles.append(Patch(facecolor="none", edgecolor=MUTED, linestyle="--", label="no engine completes"))
    fig.subplots_adjust(bottom=0.27)
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handlelength=1.6, columnspacing=1.4, handletextpad=0.5)
    fig.savefig(FIG / "fig2_incumbent_cliffs.pdf")
    plt.close(fig)


# =============================================================================
# Figure 3: scaling cliffs of the three engines (separate sweep study)
# =============================================================================
def fig3() -> None:
    groups = [
        ("sweep_c6", "(a) 6-cycle count", "node-ID cutoff", False),
        ("sweep_blast", "(b) $H$-hop blast radius", "hop bound $H$", True),
        ("sweep_funnel3", "(c) 3-step funnel", "input rows $N$", False),
        ("sweep_cube8d", "(d) 8-column cube", "input rows $N$", False),
        ("sweep_fuzzy_url", "(e) Fuzzy self-join", "strings $N$", False),
    ]
    fig = plt.figure(figsize=(7.1, 1.88))
    gs = fig.add_gridspec(1, 5, wspace=0.12)
    axes = []
    for gi, (g, title, xlabel, linear_x) in enumerate(groups):
        ax = fig.add_subplot(gs[0, gi], sharey=axes[0] if axes else None)
        axes.append(ax)
        ts = sorted((t for t in sweep["tasks"] if t["group"] == g), key=lambda t: t["x_val"])
        for e in SWEEP_ENGINES:
            xs_ok, ys_ok, fail_x, fail_measured = [], [], [], []
            for t in ts:
                r = t["engines"][e]
                if r["status"] == "OK":
                    xs_ok.append(t["x_val"])
                    ys_ok.append(r["hot_ms"])
                else:
                    fail_x.append(t["x_val"])
                    fail_measured.append(not r.get("skipped_monotonic", False))
            col = ENGINE_COLOR[e]
            ax.plot(xs_ok, ys_ok, color=col, marker=ENGINE_MARKER[e], markersize=4, linewidth=1.2,
                    markeredgecolor="white", markeredgewidth=0.5, zorder=3)
            if fail_x and xs_ok:
                ax.plot([xs_ok[-1], fail_x[0]], [ys_ok[-1], TIMEOUT_MS], color=col, linewidth=1.0, linestyle=":", zorder=2)
            for xv, measured in zip(fail_x, fail_measured):
                ax.plot([xv], [TIMEOUT_MS], marker="x" if measured else "+", color=col, markersize=5,
                        markeredgewidth=1.1, linestyle="none", zorder=5, clip_on=False)
        ax.axhline(TIMEOUT_MS, color=INK, linewidth=0.6, linestyle=":", zorder=1)
        ax.set_yscale("log")
        if not linear_x:
            ax.set_xscale("log")
        else:
            ax.set_xticks([t["x_val"] for t in ts])
        ax.set_title(title, loc="left", fontsize=7.5)
        ax.set_xlabel(xlabel, fontsize=7.5, labelpad=1)
        soft_grid(ax, "both")
        if gi:
            plt.setp(ax.get_yticklabels(), visible=False)
    axes[0].set_ylabel("Hot latency (ms, log)")
    axes[0].set_ylim(1, 6e4)
    axes[0].set_xticks([40, 60, 80, 120])
    axes[0].set_xticklabels(["40", "60", "80", "120"])
    axes[0].minorticks_off()
    axes[0].text(41, TIMEOUT_MS * 0.8, "30 s limit", ha="left", va="top", fontsize=6.3, color=MUTED)
    handles = [Line2D([0], [0], color=ENGINE_COLOR[e], marker=ENGINE_MARKER[e], markersize=4, linewidth=1.2,
                      markeredgecolor="white", label=ENGINE_LABEL[e]) for e in SWEEP_ENGINES]
    handles.append(Line2D([0], [0], color=MUTED, marker="x", markersize=5, linestyle="none", markeredgewidth=1.1,
                          label="timeout / out of memory (measured)"))
    handles.append(Line2D([0], [0], color=MUTED, marker="+", markersize=5, linestyle="none", markeredgewidth=1.1,
                          label="not run after a smaller point failed"))
    fig.subplots_adjust(bottom=0.30)
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handlelength=1.6, columnspacing=1.2)
    fig.savefig(FIG / "fig3_scaling_cliffs.pdf")
    plt.close(fig)


# =============================================================================
# Figure 4: escape hatches -- the two-world split tax (a-c) and the quantified traps (d-g)
# =============================================================================
def fig4() -> None:
    rows = [(BY_ID[i], lab) for i, lab in FIG3_ROWS]
    n = len(rows)
    fig = plt.figure(figsize=(7.1, 5.26))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.75, 1.45, 0.95], wspace=0.06, left=0.262, right=0.995, top=0.972,
                          bottom=0.398)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1], sharey=ax_a)
    ax_c = fig.add_subplot(gs[0, 2], sharey=ax_a)

    # class bands
    start = 0
    band_i = 0
    while start < n:
        cl = rows[start][0]["cliff_class"]
        end = start
        while end < n and rows[end][0]["cliff_class"] == cl:
            end += 1
        if band_i % 2 == 0:
            for ax in (ax_a, ax_b, ax_c):
                ax.axhspan(start - 0.5, end - 0.5, color=BAND, zorder=0)
        ax_c.text(0.99, (start + end - 1) / 2, CLASS_SHORT[cl], ha="right", va="center",
                  fontsize=6.3, color=MUTED, fontweight="bold", linespacing=0.95)
        band_i += 1
        start = end

    for yi, (w, lab) in enumerate(rows):
        # (a) flat SQL in each engine and workaround end-to-end latency
        inc = w["incumbent_flat_sql_ms"]
        for e in ENGINES:
            v = inc[e]
            if isinstance(v, (int, float)):
                ax_a.plot([v], [yi], marker=ENGINE_MARKER[e], color=ENGINE_COLOR[e], markersize=4.4,
                          markeredgecolor="white", markeredgewidth=0.4, linestyle="none", zorder=4)
            elif v in ("TIMEOUT", "OOM"):
                ax_a.plot([TIMEOUT_MS], [yi + (ENGINES.index(e) - 1) * 0.24], marker=ENGINE_MARKER[e],
                          markerfacecolor="white", markeredgecolor=ENGINE_COLOR[e], markersize=4.0,
                          markeredgewidth=0.9, linestyle="none", zorder=4, clip_on=False)
        bf = best_flat(w)
        tot = w["total_ms"]
        ax_a.plot([tot, bf if bf is not None else TIMEOUT_MS], [yi, yi], color=INK, linewidth=0.7, zorder=2)
        ax_a.plot([tot], [yi], marker="o", color=INK, markersize=4.6, markeredgecolor="white", markeredgewidth=0.5,
                  linestyle="none", zorder=5)
        # (b) export / ingest vs compute share
        exp, cmp_ = w["export_ingest_ms"], w["compute_ms"]
        sh = 100.0 * exp / (exp + cmp_)
        if exp > 0:
            ax_b.barh(yi, sh, height=0.66, color=BLUE, hatch="////", edgecolor="white", linewidth=0.4, zorder=3)
            ax_b.barh(yi, 100 - sh, left=sh, height=0.66, color=ORANGE, edgecolor="white", linewidth=0.4, zorder=3)
            txt = f"{sh:.0f}%" if sh >= 9.5 else f"{sh:.1f}%"
            if sh >= 30:
                ax_b.text(sh / 2, yi, txt, ha="center", va="center", fontsize=6.2, color=INK,
                          bbox=dict(boxstyle="round,pad=0.06", facecolor="white", edgecolor="none", alpha=0.9), zorder=4)
            else:
                ax_b.text(sh + 3, yi, txt, ha="left", va="center", fontsize=6.2, color="white", zorder=4)
        else:
            ax_b.barh(yi, 100, height=0.66, color=ORANGE, edgecolor="white", linewidth=0.4, zorder=3)
            ax_b.text(50, yi, "stays in engine", ha="center", va="center", fontsize=6.0, color="white", zorder=4)
        # (c) lines of code
        ax_c.text(0.03, yi, f"{w['loc_flat_sql']}→{w['loc_workaround']}", ha="left", va="center", fontsize=6.8)

    ax_a.axvline(TIMEOUT_MS, color=INK, linewidth=0.7, linestyle=":", zorder=1)
    ax_a.set_xscale("log")
    ax_a.set_xlim(2, 6e4)
    ax_a.set_ylim(n - 0.5, -0.5)
    ax_a.set_yticks(range(n))
    ax_a.set_yticklabels([f"{task_fig(w['task_id'])} · {lab}" for w, lab in rows], fontsize=6.6)
    ax_a.tick_params(axis="y", length=0)
    ax_a.set_xlabel("Latency (ms, log); 30 s limit dotted", labelpad=1)
    ax_a.set_title("(a) Flat SQL in each engine vs. workaround", loc="left")
    soft_grid(ax_a, "x")
    ax_b.set_xlim(0, 100)
    ax_b.set_xlabel("Share of workaround time (%)", labelpad=1)
    ax_b.set_title("(b) Where the time goes", loc="left")
    plt.setp(ax_b.get_yticklabels(), visible=False)
    ax_b.tick_params(axis="y", length=0)
    ax_c.set_xlim(0, 1)
    ax_c.set_xticks([])
    ax_c.set_title("(c) Lines of code", loc="left")
    plt.setp(ax_c.get_yticklabels(), visible=False)
    ax_c.tick_params(axis="y", length=0)
    for sp in ("bottom", "left"):
        ax_c.spines[sp].set_visible(False)
        ax_b.spines["left"].set_visible(False)

    handles = [Line2D([0], [0], marker=ENGINE_MARKER[e], color=ENGINE_COLOR[e], markersize=4.6, linestyle="none",
                      markeredgecolor="white", label=f"{ENGINE_LABEL[e]}, flat SQL") for e in ENGINES]
    handles.append(Line2D([0], [0], marker="s", markerfacecolor="white", markeredgecolor=MUTED, markersize=4.2,
                          linestyle="none", label="hollow at limit: timeout / OOM"))
    handles.append(Line2D([0], [0], marker="o", color=INK, markersize=4.8, linestyle="none", markeredgecolor="white",
                          label="workaround, export + compute"))
    handles.append(Patch(facecolor=BLUE, hatch="////", edgecolor="white", label="export / ingest"))
    handles.append(Patch(facecolor=ORANGE, edgecolor="white", label="compute"))
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.318),
               handlelength=1.5, columnspacing=1.2, handletextpad=0.5, fontsize=6.8, borderaxespad=0.0)

    # ---- bottom row: the quantified traps ------------------------------------
    bot = fig.add_gridspec(1, 4, width_ratios=[1.0, 1.0, 1.15, 1.15], wspace=0.62, left=0.062, right=0.985,
                           top=0.208, bottom=0.060)

    # (d) weighted-sum proxy recall
    ax = fig.add_subplot(bot[0, 0])
    px = [w for w in W if w.get("is_proxy")]
    px_lab = {"C6_01": "product", "C6_02": "user\nprofile", "ROB4": "per\ncategory", "NC08": "straight\nline"}
    x = np.arange(len(px))
    zr = [w["extra_metrics"]["zscore_recall_pct"] for w in px]
    mr = [w["extra_metrics"]["minmax_recall_pct"] for w in px]
    b1 = ax.bar(x - 0.2, zr, width=0.38, color=BLUE, edgecolor="white", linewidth=0.5, zorder=3, label="$z$-score sum")
    b2 = ax.bar(x + 0.2, mr, width=0.38, color=ORANGE, hatch="///", edgecolor="white", linewidth=0.5, zorder=3,
                label="min-max sum")
    for bars in (b1, b2):
        for b in bars:
            if b.get_height() < 99.95:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{b.get_height():.0f}", ha="center",
                        va="bottom", fontsize=5.8)
    ax.axhline(100, color=INK, linewidth=0.7, linestyle=":")
    ax.set_xticks(x)
    ax.set_xticklabels([px_lab[short_id(w["task_id"])] for w in px], fontsize=5.6, linespacing=0.9)
    ax.set_ylim(0, 150)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Skyline recall (%)", labelpad=1)
    ax.set_title("(d) Top-$K$ proxy", loc="left")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, handlelength=0.9,
              borderaxespad=0.1, columnspacing=0.6, handletextpad=0.3, fontsize=5.8)
    soft_grid(ax)

    # (e) windowFunnel variants: returned / reference
    ax = fig.add_subplot(bot[0, 1])
    wf = [("ROB3__chdb_windowfunnel_strict_once", "total\nspan\n2 flags"),
          ("ROB3__chdb_windowfunnel_strict_inc_only", "total\nspan\n1 flag"),
          ("C3_03__chdb_windowfunnel_strict_once", "adjacent\nsteps\n2 flags"),
          ("C3_03__chdb_windowfunnel_default", "adjacent\nsteps\ndefault")]
    vals = []
    for wid, _ in wf:
        w = BY_ID[wid]
        m = w.get("extra_metrics")
        vals.append(100.0 * m["got_scalar"] / m["ref_scalar"] if m else 100.0)
    cols = [MUTED if abs(v - 100.0) < 1e-9 else ORANGE for v in vals]
    bars = ax.bar(range(len(wf)), vals, width=0.62, color=cols, edgecolor="white", linewidth=0.5, zorder=3)
    for b, v in zip(bars, vals):
        b.set_hatch("" if abs(v - 100.0) < 1e-9 else "///")
        ax.text(b.get_x() + b.get_width() / 2, v * 1.07, "exact" if abs(v - 100.0) < 1e-9 else f"{v:.0f}%",
                ha="center", va="bottom", fontsize=6)
    ax.axhline(100, color=INK, linewidth=0.7, linestyle=":")
    ax.set_yscale("log")
    ax.set_ylim(20, 900)
    ax.set_yticks([25, 50, 100, 200, 400])
    ax.set_yticklabels(["25", "50", "100", "200", "400"])
    ax.minorticks_off()
    ax.set_xticks(range(len(wf)))
    ax.set_xticklabels([lab for _, lab in wf], fontsize=5.2, linespacing=0.9)
    ax.set_ylabel("Users returned (% of true)", labelpad=1)
    ax.set_title("(e) windowFunnel flags", loc="left")
    soft_grid(ax)

    # (f) bucket / grid width sensitivity
    ax = fig.add_subplot(bot[0, 2])
    fallback = {"C5_01__bucket_sql_too_small_60": 60, "C5_03__bucket_sql_too_small": 10}
    series = [("C5_01", BLUE, "o", "session overlap", (5.0e3, 1.3e4)), ("C5_03", ORANGE, "s", "dense overlap", (2.0e3, 1.75e2)),
              ("ROB1", INK, "P", "2D band join", (1.6e2, 1.0e1))]
    for sid, col, mk, name, (tx, ty) in series:
        pts = []
        for w in W:
            if short_id(w["task_id"]) != sid or w["workaround_category"] != "manual_sql_rewrite":
                continue
            cfg = w.get("extra_config")
            if cfg is None and w["workaround_id"] not in fallback:
                continue
            width = cfg.get("bucket_width", cfg.get("grid_width")) if cfg else fallback[w["workaround_id"]]
            pts.append((width, w["compute_ms"], w["status"]))
        pts.sort()
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, linewidth=1.1, zorder=3)
        for wd, ms, st in pts:
            if st == "OK":
                ax.plot([wd], [ms], marker=mk, color=col, markersize=4.2, markeredgecolor="white",
                        markeredgewidth=0.5, linestyle="none", zorder=4)
            else:
                ax.plot([wd], [TIMEOUT_MS], marker="x", color=col, markersize=5, markeredgewidth=1.2,
                        linestyle="none", zorder=5)
        flat = next(w for w in W if short_id(w["task_id"]) == sid and w["workaround_category"] == "manual_sql_rewrite"
                    )["incumbent_flat_sql_ms"]["duckdb_pypi"]
        ax.axhline(flat, color=col, linewidth=0.8, linestyle="--", zorder=2)
        ax.text(tx, ty, name, color=col, fontsize=6.0, ha="left", va="center")
    ax.axhline(TIMEOUT_MS, color=INK, linewidth=0.6, linestyle=":", zorder=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(5, 9e4)
    ax.set_xlabel("Bucket / grid width", labelpad=1)
    ax.set_ylabel("DuckDB latency (ms, log)", labelpad=1)
    ax.set_title("(f) Width sensitivity", loc="left")
    ax.set_xlim(5, 4e6)
    soft_grid(ax, "both")

    # (g) code size by tool
    ax = fig.add_subplot(bot[0, 3])
    lab = {"graph_db_kuzu": "Kùzu", "graph_lib_igraph_scipy": "SciPy / igraph",
           "python_export_numpy_funnel": "NumPy funnel", "python_export_numpy_sweep": "NumPy sweep",
           "python_export_rapidfuzz": "RapidFuzz", "manual_sql_rewrite": "SQL rewrite",
           "dialect_windowfunnel": "windowFunnel", "proxy_approx_analysis": "Top-K proxy"}
    scol = {"S1": ORANGE, "S2": MUTED, "S3": BLUE, "S4": INK}
    shatch = {"S1": "", "S2": "", "S3": "////", "S4": "..."}
    cats = sorted(CATEGORY_ORDER, key=lambda c: wa["summary"]["by_category"][c]["avg_loc_multiplier"])
    for yi, c in enumerate(cats):
        j = wa["summary"]["by_category"][c]
        st = STRATEGY_OF[c]
        ax.barh(yi, j["avg_loc_multiplier"], height=0.64, color=scol[st], hatch=shatch[st], edgecolor="white",
                linewidth=0.5, zorder=3)
        ax.text(j["avg_loc_multiplier"] * 1.12, yi, f"{j['avg_loc_multiplier']:.1f}×", ha="left", va="center", fontsize=6.2)
    ax.axvline(1.0, color=INK, linewidth=0.7, linestyle=":")
    ax.set_xscale("log")
    ax.set_xlim(0.8, 90)
    ax.set_xticks([1, 10])
    ax.set_xticklabels(["1", "10"])
    ax.minorticks_off()
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels([lab[c] for c in cats], fontsize=6.2)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Lines vs. flat SQL (×, log)", labelpad=1)
    ax.set_title("(g) Code size", loc="left")
    soft_grid(ax, "x")
    ax.legend(handles=[Patch(facecolor=scol[st], hatch=shatch[st], edgecolor="white", label=STRATEGY_SHORT[st])
                       for st in STRATEGIES],
              frameon=False, loc="lower right", ncol=1, handlelength=1.0, handletextpad=0.3, borderaxespad=0.1,
              labelspacing=0.2, fontsize=5.8)
    fig.savefig(FIG / "fig4_escape_hatches.pdf", bbox_inches=None)
    plt.close(fig)


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
    for p in sorted(FIG.glob("fig*.pdf")):
        print("wrote", p.relative_to(FIG.parent), f"{p.stat().st_size/1024:.0f} kB")
