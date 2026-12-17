#!/usr/bin/env python3
"""Generate every data-bearing LaTeX fragment of the paper from the raw JSON files.

Outputs (all under paper_allterrain_olap/generated/):
  numbers.tex            \\N{key} macros used for every measured number in the prose
  tab_corpora.tex        SQL corpora in the coverage audit
  tab_track1.tex         paved-road results (TPC-H, ClickBench)
  tab_track2_summary.tex off-road status counts and geomeans per query group
  tab_core_class.tex     core off-road queries per class
  tab_zero.tex           the eight queries no engine completes: oracle + best workaround
  tab_strategy.tex       63 workaround evaluations by strategy and category
  tab_rewrite.tex        in-engine manual rewrites (factorized CTEs, Apriori cubes)
  tab_bucket.tex         bucket / grid width sensitivity
  tab_dialect.tex        ClickHouse windowFunnel flag variants
  tab_proxy.tex          weighted-sum top-K proxy recall
  tab_app_core.tex       appendix: 32 core off-road queries
  tab_app_other.tex      appendix: 20 incumbent-strength / control / rephrasing queries
  tab_app_wa.tex         appendix: all 63 workaround evaluations

Main-body tables print plain-English workload names only. The raw artifact IDs are printed in a
single "Artifact ID" column of the three appendix tables (tab_app_*.tex), so that every row can
be matched 1-to-1 with the result files.

Run:  python3 scripts/generate_tables.py
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional

from atdata import (
    CATEGORY_LABEL, CATEGORY_ORDER, CLASS_LABEL, CLASS_ORDER, EKEY, ENGINE_LABEL, ENGINES, F_AT, F_CH_MT, FIG3_ROWS,
    F_FREQ, F_GT, F_PAVED, F_PAVED_SUM, F_REDSET, F_SWEEP, F_WA, GEN, GROUP_KEY, GROUP_LABEL, GROUPS,
    RUNNER_ENGINE, STATUS_ABBR, STRATEGIES, STRATEGY_LABEL, STRATEGY_OF, SWEEP_ENGINES, best_flat,
    fastest_engine, flat_cell, fmt_ms, fmt_x, geomean, group_of, load, median, short_id, status_cell,
    task_name, tex_id, wa_key,
)

at = load(F_AT)
gt = load(F_GT)
paved = load(F_PAVED)
psum = load(F_PAVED_SUM)
chmt = load(F_CH_MT)
wa = load(F_WA)
freq = load(F_FREQ)
redset = load(F_REDSET)
sweep = load(F_SWEEP)

N: Dict[str, str] = {}


def put(key: str, val: Any) -> None:
    assert key not in N, f"duplicate macro key {key}"
    N[key] = str(val)


def i_(v: float) -> str:
    return f"{int(v):,}"


PENALTY = at["timeout_s"] * 1000.0

# ----------------------------------------------------------------------------
# 1. Off-road track: per-query, per-group and whole-suite macros
# ----------------------------------------------------------------------------
TASKS = at["tasks"]
tm = {short_id(t["id"]): t for t in TASKS}
put("cfg.threads", at["threads"])
put("cfg.timeout", at["timeout_s"])
put("cfg.membytes", i_(at["mem_limit_bytes"]))
put("cfg.memgib", at["mem_limit_bytes"] // 1024 ** 3)
put("n.total", len(TASKS))


def ref_digest(t: Dict[str, Any]) -> Dict[str, Any]:
    """Digest of the reference result: DuckDB when it completes, else the standalone oracle."""
    if t["reference_source"] == "independent_oracle":
        return gt["tasks"][t["id"]]["digest"]
    return t["engines"][t["reference_source"]]["digest"]


for t in TASKS:
    sid = short_id(t["id"])
    put(f"rows.{sid}", i_(ref_digest(t)["row_count"]))
    for e in ENGINES:
        put(f"ms.{sid}.{EKEY[e]}", status_cell(t["engines"][e]))

S = at["summary"]["tracks"]
BY_GROUP: Dict[str, List[Dict[str, Any]]] = {g: [t for t in TASKS if group_of(t) == g] for g in GROUPS}
for g in GROUPS:
    gk, blk = GROUP_KEY[g], S[g]
    put(f"n.{gk}", blk["total_tasks"])
    for e in ENGINES:
        eb, ek = blk["engines"][e], EKEY[e]
        put(f"ok.{gk}.{ek}", eb["counts"]["OK"])
        put(f"to.{gk}.{ek}", eb["counts"]["TIMEOUT"])
        put(f"oom.{gk}.{ek}", eb["counts"]["OOM"])
        put(f"uns.{gk}.{ek}", eb["counts"]["UNSUPPORTED"])
        put(f"fail.{gk}.{ek}", eb["counts"]["TIMEOUT"] + eb["counts"]["OOM"])
        put(f"gm.{gk}.{ek}", fmt_ms(eb["geomean_completed_ms"]))
        put(f"pen.{gk}.{ek}", fmt_ms(eb["geomean_timeout_oom_penalized_ms"]))
        put(f"penn.{gk}.{ek}", eb["n_included_timeout_oom_penalized"])
    # tasks every incumbent completes: geomean on that common set
    common = [t for t in BY_GROUP[g] if all(t["engines"][e]["status"] == "OK" for e in ENGINES)]
    put(f"common.{gk}.n", len(common))
    for e in ENGINES:
        put(f"common.{gk}.{EKEY[e]}.gm", fmt_ms(round(geomean([t["engines"][e]["hot_ms"] for t in common]), 2)))
    # fastest engine per task
    w = Counter(fastest_engine(t) for t in BY_GROUP[g])
    for e in ENGINES:
        put(f"win.{gk}.{EKEY[e]}", w.get(e, 0))
    put(f"win.{gk}.none", w.get(None, 0))
w_all = Counter(fastest_engine(t) for t in TASKS)
for e in ENGINES:
    put(f"win.all.{EKEY[e]}", w_all.get(e, 0))
put("win.all.none", w_all.get(None, 0))
put("common.all.n", sum(1 for t in TASKS if all(t["engines"][e]["status"] == "OK" for e in ENGINES)))

core = BY_GROUP["core"]
allfail = [t for t in core if fastest_engine(t) is None]
put("core.allfail", len(allfail))
put("core.allfail.pct", f"{100.0 * len(allfail) / len(core):.0f}")
put("core.anyfail", sum(1 for t in core if any(t["engines"][e]["status"] != "OK" for e in ENGINES)))
put("core.anyfail.tofail", sum(1 for t in core if any(t["engines"][e]["status"] in ("TIMEOUT", "OOM") for e in ENGINES)))
common_core = [t for t in core if all(t["engines"][e]["status"] == "OK" for e in ENGINES)]
spreads = sorted((max(t["engines"][e]["hot_ms"] for e in ENGINES) / min(t["engines"][e]["hot_ms"] for e in ENGINES),
                  short_id(t["id"])) for t in common_core)
put("core.spread.med", fmt_x(median([s for s, _ in spreads])))
put("core.spread.max", fmt_x(spreads[-1][0]))
put("core.spread.maxtask", spreads[-1][1])
put("core.spread.min", fmt_x(spreads[0][0]))
put("core.spread.mintask", spreads[0][1])
put("core.spread.ge10", sum(1 for s, _ in spreads if s >= 10.0))
for e in ENGINES:
    v = [t["engines"][e]["vmhwm_mb"] for t in core if t["engines"][e]["status"] == "OK"]
    put(f"core.{EKEY[e]}.rssgm", f"{geomean(v):,.0f}")
    put(f"core.{EKEY[e]}.rssmax", f"{max(v):,.0f}")

# Result parity over the three incumbents (canonical sorted-row SHA-256 against the reference).
cells = [(t, e) for t in TASKS for e in ENGINES]
put("parity.cells", len(cells))
put("parity.completed", sum(1 for t, e in cells if t["engines"][e]["status"] == "OK"))
put("parity.exact", sum(1 for t, e in cells if t["engines"][e]["status"] == "OK"
                        and t["engines"][e]["exact_row_hash"] == t["reference_exact_row_hash"]))
put("parity.mismatch", int(N["parity.completed"]) - int(N["parity.exact"]))
put("parity.to", sum(1 for t, e in cells if t["engines"][e]["status"] == "TIMEOUT"))
put("parity.oom", sum(1 for t, e in cells if t["engines"][e]["status"] == "OOM"))
put("parity.uns", sum(1 for t, e in cells if t["engines"][e]["status"] == "UNSUPPORTED"))
put("audit.viaduckdb", at["summary"]["audit"]["verified_via_duckdb"])
put("audit.viaoracle", at["summary"]["audit"]["verified_via_independent_oracle"])
put("audit.unverified", at["summary"]["audit"]["unverified_tasks_count"])

# Per-class geomeans on the core group.
for cl in CLASS_ORDER:
    ts = [t for t in core if t["class"] == cl]
    put(f"class.{cl[0]}.n", len(ts))
    put(f"class.{cl[0]}.allfail", sum(1 for t in ts if fastest_engine(t) is None))
    for e in ENGINES:
        okv = [t["engines"][e]["hot_ms"] for t in ts if t["engines"][e]["status"] == "OK"]
        put(f"class.{cl[0]}.{EKEY[e]}.gm", fmt_ms(round(geomean(okv), 2)) if okv else "--")
        put(f"class.{cl[0]}.{EKEY[e]}.ok", len(okv))

# C7_03 and ROB6 are the same statement on the same tables, run in separate processes:
# the difference between the two measurements is a run-to-run repeatability indicator.
reps = []
for e in ENGINES:
    a, b = tm["C7_03"]["engines"][e]["hot_ms"], tm["ROB6"]["engines"][e]["hot_ms"]
    reps.append(100.0 * abs(b - a) / a)
    put(f"rep.{EKEY[e]}.pct", f"{reps[-1]:.1f}")
put("rep.max.pct", f"{max(reps):.1f}")

# Answers quoted in the text (from the reference digests).
for sid in ("C3_01", "C3_02", "C3_03", "ROB3", "NC08", "NC09", "C6_01", "ROB1"):
    put(f"ans.{sid}", i_(float(ref_digest(tm[sid])["sample"][0][0])))
put("ans.NC08.pct", f"{100.0 * float(ref_digest(tm['NC08'])['sample'][0][0]) / 5000:.1f}")
put("ans.NC09.pct", f"{100.0 * float(ref_digest(tm['NC09'])['sample'][0][0]) / (2000 * 2000):.1f}")

# ----------------------------------------------------------------------------
# 2. Standalone ground-truth oracles
# ----------------------------------------------------------------------------
put("gt.n", len(gt["tasks"]))
for tid, o in gt["tasks"].items():
    sid = short_id(tid)
    assert o["exact_row_hash"] == tm[sid]["reference_exact_row_hash"], f"oracle/reference mismatch {tid}"
    put(f"gt.{sid}.ms", fmt_ms(o["elapsed_ms"]))
    put(f"gt.{sid}.hash", o["exact_row_hash"][:12])
gt_ms = sorted(o["elapsed_ms"] for o in gt["tasks"].values())
put("gt.min.ms", fmt_ms(gt_ms[0]))
put("gt.max.s", f"{gt_ms[-1] / 1000.0:.1f}")
put("gt.sub1s", sum(1 for v in gt_ms if v < 1000.0))

# ----------------------------------------------------------------------------
# 3. Paved-road track
# ----------------------------------------------------------------------------
SUITE_KEY = {"tpch": "tpch", "clickbench": "cb"}
P1 = ["duckdb_pypi", "chdb_mergetree", "datafusion"]
put("p1.timeout", psum["timeout_s"])
p1_total = 0
for su, sk in SUITE_KEY.items():
    blk = psum["suites"][su]
    nq = blk["total_queries"]
    p1_total += nq
    put(f"p1.{sk}.n", nq)
    for e in ("duckdb_pypi", "datafusion"):
        eb, ek = blk["engines"][e], EKEY[e]
        put(f"p1.{sk}.{ek}.gm", fmt_ms(eb["geomean_completed_ms"]))
        put(f"p1.{sk}.{ek}.sum", fmt_ms(eb["total_completed_ms"]))
        put(f"p1.{sk}.{ek}.ram", f"{eb['vmhwm_mb']:,.0f}")
        put(f"p1.{sk}.{ek}.ok", eb["completed"])
    cblk = chmt["suites"][su]
    cq = cblk["queries"]
    assert all(x["status"] == "OK" for x in cq)
    cgm = round(geomean([x["hot_ms"] for x in cq]), 2)
    put(f"p1.{sk}.ch.gm", fmt_ms(cgm))
    put(f"p1.{sk}.ch.sum", fmt_ms(cblk["total_hot_ms"]))
    put(f"p1.{sk}.ch.ram", f"{cblk['vmhwm_mb']:,.0f}")
    put(f"p1.{sk}.ch.ok", cblk["completed"])
    put(f"p1.{sk}.ch.load", f"{cblk['load_ms'] / 1000.0:.1f}")
    dgm = blk["engines"]["duckdb_pypi"]["geomean_completed_ms"]
    put(f"p1x.{sk}.ch", fmt_x(cgm / dgm))
    put(f"p1x.{sk}.df", fmt_x(blk["engines"]["datafusion"]["geomean_completed_ms"] / dgm))
    # fastest engine per task
    dq = paved["suites"][su]["duckdb_pypi"]["queries"]
    fq = paved["suites"][su]["datafusion"]["queries"]
    wins: Counter = Counter()
    for a, b, c in zip(dq, cq, fq):
        assert a["q"] == b["q"] == c["q"]
        lat = {"duckdb_pypi": a["hot_ms"], "chdb_mergetree": b["hot_ms"], "datafusion": c["hot_ms"]}
        wins[min(lat, key=lat.get)] += 1
    for e in P1:
        put(f"p1.{sk}.{EKEY[e]}.win", wins.get(e, 0))
    # Digest agreement DuckDB vs DataFusion (row count + numeric checksum, as stored).
    d9, d4 = [], []
    for a, c in zip(dq, fq):
        da, dc = a["digest"], c["digest"]
        rel = abs(da["num_sum"] - dc["num_sum"]) / max(1.0, abs(da["num_sum"]))
        if da["row_count"] != dc["row_count"] or rel > 1e-9:
            d9.append(a["q"])
        if da["row_count"] != dc["row_count"] or rel > 1e-4:
            d4.append(a["q"])
    put(f"p1.{sk}.df.agree", nq - len(d9))
    put(f"p1.{sk}.df.ndiff", len(d9))
    put(f"p1.{sk}.df.diff", ", ".join(d9) if d9 else "none")
    put(f"p1.{sk}.df.ndiff4", len(d4))
    put(f"p1.{sk}.df.diff4", ", ".join(d4) if d4 else "none")
    put(f"p1.{sk}.df.nsmall", len(d9) - len(d4))
    put(f"p1.{sk}.df.small", ", ".join(q for q in d9 if q not in d4) if len(d9) > len(d4) else "none")
    # ClickHouse: only row counts were recorded.
    bad = [(b["q"], b["row_count"], a["digest"]["row_count"]) for a, b in zip(dq, cq)
           if b["row_count"] != a["digest"]["row_count"]]
    put(f"p1.{sk}.ch.rowmatch", nq - len(bad))
    put(f"p1.{sk}.ch.rowdiff", "; ".join(f"{q}: {x} vs {y}" for q, x, y in bad) if bad else "none")
put("p1.n", p1_total)
put("n.grand", p1_total + len(TASKS))

# ----------------------------------------------------------------------------
# 4. Coverage audit
# ----------------------------------------------------------------------------
CORP = ["public_bi", "clickbench", "tpch", "tpcds", "job_imdb", "sqlstorm"]
CORP_LABEL = {"public_bi": "Public BI", "clickbench": "ClickBench", "tpch": "TPC-H", "tpcds": "TPC-DS",
              "job_imdb": "JOB", "sqlstorm": "SQLStorm"}
tot_q = sum(freq["corpora"][c]["total_queries"] for c in CORP)
put("freq.total", i_(tot_q))
put("freq.parsed", i_(freq["pooled_all_6_n"]))
put("freq.parsed.human", i_(freq["pooled_human_5_n"]))
put("freq.ncorpora", len(CORP))
for c in CORP:
    cb = freq["corpora"][c]
    put(f"freq.{c}.total", i_(cb["total_queries"]))
    put(f"freq.{c}.parsed", i_(cb["parsed_ok"]))
OFFROAD = ["offroad_cyclic_join", "offroad_recursive_reachability", "offroad_funnel_asof", "offroad_cube_rootcause",
           "offroad_interval_overlap", "offroad_pareto_dominance", "offroad_factorized_gram_mul",
           "offroad_fuzzy_spatial_join", "offroad_having_threshold"]
for k in OFFROAD + ["op_agg_any", "op_filter_where", "op_group_by", "op_join_equi", "op_order_by",
                    "op_topk_order_limit"]:
    put(f"freq.{k}.macro5", f"{freq['macro_human_5'].get(k, 0.0):.1f}")
    for c in CORP:
        put(f"freq.{k}.{c}", f"{freq['corpora'][c]['pcts'].get(k, 0.0):.1f}")
        put(f"freq.{k}.{c}.count", i_(freq["corpora"][c]["counts"].get(k, 0)))
zero5 = [k for k in OFFROAD if freq["macro_human_5"].get(k, 0.0) == 0.0]
put("freq.offroad.n", len(OFFROAD))
put("freq.offroad.zero5", len(zero5))
put("freq.offroad.zeroall", sum(1 for k in OFFROAD if all(freq["corpora"][c]["counts"].get(k, 0) == 0 for c in CORP)))
for kind in ("provisioned", "serverless"):
    r = redset[kind]
    ss = r["select_stats"]
    sel = next(x for x in r["query_types"] if x[0] == "select")
    put(f"redset.{kind}.n", i_(r["n_total"]))
    put(f"redset.{kind}.selpct", f"{sel[2]:.1f}")
    put(f"redset.{kind}.nsel", i_(ss["n_sel"]))
    put(f"redset.{kind}.agg", f"{ss['pct_has_agg']:.1f}")
    put(f"redset.{kind}.join", f"{ss['pct_has_join']:.1f}")
    put(f"redset.{kind}.join3", f"{ss['pct_joins_3plus']:.1f}")
    put(f"redset.{kind}.p50", f"{ss['p50_ms']:,.0f}")
    put(f"redset.{kind}.p95s", f"{ss['p95_ms'] / 1000.0:.2f}")
    put(f"redset.{kind}.p99s", f"{ss['p99_ms'] / 1000.0:.2f}")
put("redset.n", i_(redset["provisioned"]["n_total"] + redset["serverless"]["n_total"]))

# ----------------------------------------------------------------------------
# 5. Scaling sweeps (separate study; three incumbents only)
# ----------------------------------------------------------------------------
sw = [t for t in sweep["tasks"] if t["group"].startswith("sweep_")]
put("sw.points", len(sw))
put("sw.curves", len({t["group"] for t in sw}))
for t in sw:
    key = t["id"].replace("SWEEP_", "")
    for e in SWEEP_ENGINES:
        r = t["engines"][e]
        put(f"sw.{key}.{EKEY[e]}", fmt_ms(r["hot_ms"]) if r["status"] == "OK" else STATUS_ABBR[r["status"]])
put("sw.skipped", sum(1 for t in sw for e in SWEEP_ENGINES if t["engines"][e].get("skipped_monotonic")))
put("sw.cells", len(sw) * len(SWEEP_ENGINES))
for g, k in [("sweep_c6", "c6"), ("sweep_blast", "blast"), ("sweep_funnel3", "funnel"), ("sweep_cube8d", "cube"),
             ("sweep_fuzzy_url", "fuzzy")]:
    for e in SWEEP_ENGINES:
        pts = sorted((t["x_val"], t["engines"][e]["hot_ms"]) for t in sw
                     if t["group"] == g and t["engines"][e]["status"] == "OK")
        put(f"sw.{k}.{EKEY[e]}.growth", fmt_x(pts[-1][1] / pts[0][1]))
        put(f"sw.{k}.{EKEY[e]}.lastok", i_(pts[-1][0]))

# ----------------------------------------------------------------------------
# 6. Practitioner escape hatches (63 workaround evaluations)
# ----------------------------------------------------------------------------
W = wa["workarounds"]
WS = wa["summary"]
put("wa.n", WS["total_workarounds"])
put("wa.ok", WS["status_counts"]["OK"])
put("wa.to", WS["status_counts"]["TIMEOUT"])
put("wa.uns", WS["status_counts"]["UNSUPPORTED"])
put("wa.exact", WS["exact_parity_count"])
put("wa.div", WS["expected_semantic_divergence_count"])
put("wa.proxy", WS["proxy_audit_count"])
put("wa.unexpected", WS["unexpected_mismatch_count"])
put("wa.tasks", len({w["task_id"] for w in W}))
put("fig3.rows", len(FIG3_ROWS))
put("wa.classes", len({w["cliff_class"] for w in W}))
put("wa.threads", wa["threads"])
put("wa.timeout", wa["timeout_s"])
for p, v in wa["packages"].items():
    put(f"pkg.{p}", v)


def share(w: Dict[str, Any]) -> float:
    return 100.0 * w["export_ingest_ms"] / w["total_ms"]


def self_flat(w: Dict[str, Any]) -> Any:
    """Flat-SQL latency (or failure status) of the engine that runs an in-engine SQL workaround."""
    return w["incumbent_flat_sql_ms"][RUNNER_ENGINE[w["runner"]]]


for w in W:
    k = wa_key(w["workaround_id"])
    put(f"wa.{k}.locflat", w["loc_flat_sql"])
    put(f"wa.{k}.status", "OK" if w["status"] == "OK" else STATUS_ABBR[w["status"]])
    if w["status"] != "OK":
        continue
    put(f"wa.{k}.exp", fmt_ms(w["export_ingest_ms"]))
    put(f"wa.{k}.cmp", fmt_ms(w["compute_ms"]))
    put(f"wa.{k}.tot", fmt_ms(w["total_ms"]))
    put(f"wa.{k}.tots", f"{w['total_ms'] / 1000.0:.2f}")
    put(f"wa.{k}.loc", w["loc_workaround"])
    put(f"wa.{k}.locx", fmt_x(w["loc_workaround"] / w["loc_flat_sql"]))
    if w["export_ingest_ms"] > 0:
        put(f"wa.{k}.share", f"{share(w):.1f}")
    bf = best_flat(w)
    if bf is not None:
        put(f"wa.{k}.bestflat", fmt_ms(bf))
        if w["compute_ms"] < bf:
            put(f"wa.{k}.xcmp", fmt_x(bf / w["compute_ms"]))
        if w["total_ms"] <= bf:
            put(f"wa.{k}.x", fmt_x(bf / w["total_ms"]))
        else:
            put(f"wa.{k}.slow", fmt_x(w["total_ms"] / bf))
    if w["runner"] in RUNNER_ENGINE and isinstance(self_flat(w), (int, float)):
        sf = self_flat(w)
        put(f"wa.{k}.selfflat", fmt_ms(sf))
        if w["compute_ms"] <= sf:
            put(f"wa.{k}.xself", fmt_x(sf / w["compute_ms"]))
        else:
            put(f"wa.{k}.slowself", fmt_x(w["compute_ms"] / sf))

# Category and strategy roll-ups.
EXACT = [w for w in W if w["parity_status"] == "EXACT"]


def vs_flat(ws: List[Dict[str, Any]]) -> Counter:
    c: Counter = Counter()
    for w in ws:
        if w["parity_status"] != "EXACT":
            continue
        bf = best_flat(w)
        c["only" if bf is None else ("faster" if w["total_ms"] < bf else "slower")] += 1
    return c


def rollup(key: str, ws: List[Dict[str, Any]]) -> None:
    st = Counter(w["status"] for w in ws)
    ps = Counter(w["parity_status"] for w in ws)
    put(f"{key}.n", len(ws))
    put(f"{key}.ok", st.get("OK", 0))
    put(f"{key}.to", st.get("TIMEOUT", 0))
    put(f"{key}.uns", st.get("UNSUPPORTED", 0))
    put(f"{key}.exact", ps.get("EXACT", 0))
    put(f"{key}.div", ps.get("EXPECTED_SEMANTIC_DIVERGENCE", 0))
    put(f"{key}.proxy", ps.get("APPROXIMATE_PROXY", 0))
    okw = [w for w in ws if w["status"] == "OK"]
    lf, lw = sum(w["loc_flat_sql"] for w in okw), sum(w["loc_workaround"] for w in okw)
    put(f"{key}.locflat", i_(lf))
    put(f"{key}.locwa", i_(lw))
    put(f"{key}.locx", f"{lw / lf:.2f}")
    v = vs_flat(ws)
    put(f"{key}.faster", v.get("faster", 0))
    put(f"{key}.slower", v.get("slower", 0))
    put(f"{key}.only", v.get("only", 0))


for c in CATEGORY_ORDER:
    ws = [w for w in W if w["workaround_category"] == c]
    rollup(f"cat.{c}", ws)
    j = WS["by_category"][c]
    assert (j["total"], j["ok"], j["exact_parity"], j["loc_flat_sum"], j["loc_wa_sum"]) == (
        int(N[f"cat.{c}.n"]), int(N[f"cat.{c}.ok"]), int(N[f"cat.{c}.exact"]), int(N[f"cat.{c}.locflat"].replace(",", "")),
        int(N[f"cat.{c}.locwa"].replace(",", ""))), c
    assert f"{j['avg_loc_multiplier']:.2f}" == N[f"cat.{c}.locx"], c
for s in STRATEGIES:
    rollup(f"st.{s}", [w for w in W if STRATEGY_OF[w["workaround_category"]] == s])
rollup("wa.all", W)

# Export / ingest share of end-to-end time, for workarounds that leave the engine.
EXPORTED = [w for w in W if w["status"] == "OK" and w["export_ingest_ms"] > 0]
LIGHT_MS = 10.0
light = [w for w in EXPORTED if w["compute_ms"] < LIGHT_MS]
heavy = [w for w in EXPORTED if w["compute_ms"] >= LIGHT_MS]
put("tax.n", len(EXPORTED))
put("tax.min", f"{min(share(w) for w in EXPORTED):.1f}")
put("tax.max", f"{max(share(w) for w in EXPORTED):.1f}")
put("tax.med", f"{median([share(w) for w in EXPORTED]):.1f}")
put("tax.lightms", f"{LIGHT_MS:.0f}")
put("tax.light.n", len(light))
put("tax.light.min", f"{min(share(w) for w in light):.1f}")
put("tax.light.max", f"{max(share(w) for w in light):.1f}")
put("tax.light.med", f"{median([share(w) for w in light]):.1f}")
put("tax.light.ge95", sum(1 for w in light if share(w) >= 95.0))
put("tax.heavy.n", len(heavy))
put("tax.heavy.max", f"{max(share(w) for w in heavy):.1f}")
put("tax.heavy.med", f"{median([share(w) for w in heavy]):.1f}")
exp_ms = sorted(w["export_ingest_ms"] for w in EXPORTED)
put("tax.exp.min", fmt_ms(exp_ms[0]))
put("tax.exp.max", fmt_ms(exp_ms[-1]))
put("tax.exp.med", fmt_ms(median(exp_ms)))

# The eight tasks no incumbent completes: best exact workaround, end to end.
WA_LABEL_SHORT = {
    "kuzu": "K\\`uzu", "scipy_graph": "SciPy", "igraph": "igraph", "numpy_funnel": "NumPy", "numpy_skyline": "NumPy",
    "rapidfuzz": "RapidFuzz", "jaccard_prefix": "Python prefix filter", "duckdb_sql": "DuckDB rewrite",
    "chdb_sql": "ClickHouse rewrite", "datafusion_sql": "DataFusion rewrite", "skyline_proxy": "proxy",
}
zero_best: Dict[str, Optional[Dict[str, Any]]] = {}
for t in allfail:
    cands = [w for w in EXACT if w["task_id"] == t["id"]]
    zero_best[short_id(t["id"])] = min(cands, key=lambda w: w["total_ms"]) if cands else None
    put(f"zero.{short_id(t['id'])}.nwa", len(cands))
put("zero.solved", sum(1 for v in zero_best.values() if v is not None))
put("zero.unsolved", ", ".join(k for k, v in zero_best.items() if v is None).replace("_", "\\_") or "none")
put("zero.nunsolved", sum(1 for v in zero_best.values() if v is None))
put("zero.oraclefaster", sum(1 for k, v in zero_best.items() if v is not None
                             and gt["tasks"][v["task_id"]]["elapsed_ms"] < v["total_ms"]))
zb = [v["total_ms"] for v in zero_best.values() if v is not None]
put("zero.best.min", fmt_ms(min(zb)))
put("zero.best.max", fmt_ms(max(zb)))

# RapidFuzz deduplication.
by_id = {w["workaround_id"]: w for w in W}
for sid in ("C8_05", "NC09"):
    d, n = by_id[f"{sid}__rapidfuzz_dedup"], by_id[f"{sid}__rapidfuzz_naive_nodedup"]
    put(f"rf.{sid}.penalty", fmt_x(n["total_ms"] / d["total_ms"]))
    put(f"rf.{sid}.cmp.penalty", fmt_x(n["compute_ms"] / d["compute_ms"]))
    put(f"rf.{sid}.ua", i_(d["extra_metrics"]["unique_strings_a"]))
    put(f"rf.{sid}.ub", i_(d["extra_metrics"]["unique_strings_b"]))
    put(f"rf.{sid}.raw", i_(d["extra_metrics"]["raw_rows_a"]))
rf_tot = sorted(by_id[f"C8_0{i}__{s}"]["total_ms"] for i, s in
                ((1, "rapidfuzz_dedup"), (2, "rapidfuzz_dedup"), (3, "rapidfuzz_dedup"),
                 (4, "python_jaccard_prefix"), (5, "rapidfuzz_dedup")))
put("rf.core.min.s", f"{rf_tot[0] / 1000.0:.2f}")
put("rf.core.max.s", f"{rf_tot[-1] / 1000.0:.2f}")
for sid in ("NC01", "NC09"):
    put(f"rf.{sid}.u", i_(by_id[f"{sid}__rapidfuzz_dedup"]["extra_metrics"]["unique_strings_a"]))

# Weighted-sum proxies.
for w in W:
    if not w.get("is_proxy"):
        continue
    sid, m = short_id(w["task_id"]), w["extra_metrics"]
    put(f"px.{sid}.K", i_(m["true_skyline_size_K"]))
    put(f"px.{sid}.zrec", f"{m['zscore_recall_pct']:.1f}")
    put(f"px.{sid}.zloss", f"{100.0 - m['zscore_recall_pct']:.1f}")
    put(f"px.{sid}.zmiss", i_(m["zscore_proxy_missed_pareto"]))
    put(f"px.{sid}.zfp", i_(m["zscore_proxy_false_positives_dominated"]))
    put(f"px.{sid}.mmrec", f"{m['minmax_recall_pct']:.1f}")
    put(f"px.{sid}.mmloss", f"{100.0 - m['minmax_recall_pct']:.1f}")
px_ms = sorted(w["compute_ms"] for w in W if w.get("is_proxy"))
put("px.ms.min", fmt_ms(px_ms[0]))
put("px.ms.max", fmt_ms(px_ms[-1]))

# Dialect divergence (ClickHouse windowFunnel).
for w in W:
    if w["workaround_category"] != "dialect_windowfunnel" or "extra_metrics" not in w:
        continue
    k, m = wa_key(w["workaround_id"]), w["extra_metrics"]
    put(f"wf.{k}.got", i_(m["got_scalar"]))
    put(f"wf.{k}.ref", i_(m["ref_scalar"]))
    put(f"wf.{k}.rel", f"{m['rel_diff_pct']:+.1f}".replace("+", "$+$").replace("-", "$-$"))
    put(f"wf.{k}.absrel", f"{abs(m['rel_diff_pct']):.1f}")
    put(f"wf.{k}.factor", f"{m['got_scalar'] / m['ref_scalar']:.2f}")

# Bucket / grid sensitivity.
put("grid.ROB1.degrade", fmt_x(by_id["ROB1__grid2d_sql_too_large"]["compute_ms"] / by_id["ROB1__grid2d_sql_tuned_25"]["compute_ms"]))
for w in W:
    if "extra_config" in w or w["status"] == "TIMEOUT":
        cfg = w.get("extra_config", {})
        if cfg:
            put(f"wa.{wa_key(w['workaround_id'])}.width", i_(cfg.get("bucket_width", cfg.get("grid_width"))))
c7 = [w for w in W if w["cliff_class"] == "7_Factorized_BI" and w["task_id"].startswith(("C7_02", "C7_03"))]
c703 = sorted(by_id[f"C7_03__factorized_cte_{s}"]["incumbent_flat_sql_ms"][e] / by_id[f"C7_03__factorized_cte_{s}"]["compute_ms"]
              for s, e in (("duckdb", "duckdb_pypi"), ("chdb", "chdb"), ("datafusion", "datafusion")))
put("c7.C7_03.x.min", fmt_x(c703[0]))
put("c7.C7_03.x.max", fmt_x(c703[-1]))
ap = sorted(by_id[f"{s}__apriori_sql_duckdb"]["incumbent_flat_sql_ms"]["duckdb_pypi"] / by_id[f"{s}__apriori_sql_duckdb"]["compute_ms"]
            for s in ("C4_01", "C4_02", "ROB5"))
put("apriori.x.min", fmt_x(ap[0]))
put("apriori.x.max", fmt_x(ap[-1]))
ap_loc = sorted(by_id[f"{s}__apriori_sql_duckdb"]["loc_workaround"] for s in ("C4_01", "C4_02", "ROB5"))
put("apriori.loc.min", ap_loc[0])
put("apriori.loc.max", ap_loc[-1])

GEN.mkdir(exist_ok=True)


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------
def write(name: str, body: str) -> None:
    (GEN / name).write_text("% AUTO-GENERATED by scripts/generate_tables.py. DO NOT EDIT.\n" + body)
    print("wrote", name)


def cells3(t: Dict[str, Any]) -> List[str]:
    best = fastest_engine(t)
    out = []
    for e in ENGINES:
        c = status_cell(t["engines"][e])
        out.append(f"\\textbf{{{c}}}" if e == best else c)
    return out


# --- corpora -----------------------------------------------------------------
rows = []
for c in CORP:
    cb = freq["corpora"][c]
    rows.append(f"{CORP_LABEL[c]} & {cb['total_queries']:,} & {cb['parsed_ok']:,} & {cb['avg_joins']:.2f} & {cb['max_joins']} \\\\")
write("tab_corpora.tex",
      "\\begin{tabular}{lrrrr}\n\\toprule\nCorpus & Statements & Parsed & Avg.\\ joins & Max joins \\\\\n\\midrule\n"
      + "\n".join(rows[:5]) + "\n\\midrule\n" + rows[5]
      + f"\n\\midrule\nTotal & {tot_q:,} & {freq['pooled_all_6_n']:,} & & \\\\\n\\bottomrule\n\\end{{tabular}}\n")

# --- Paved road --------------------------------------------------------------
T1ROWS = [("duck", "DuckDB (native file)"), ("ch", "ClickHouse (MergeTree)"), ("df", "DataFusion (Parquet)")]
body = ("\\begin{tabular}{@{}llrrrrr@{}}\n\\toprule\n"
        "Suite & Engine (layout) & Done & Sum & Geomean & RSS & Fastest \\\\\n"
        " & & & (ms) & (ms) & (MB) & on \\\\\n\\midrule\n")
for su, sk, label in [("tpch", "tpch", "TPC-H"), ("clickbench", "cb", "ClickB."), ]:
    n = N[f"p1.{sk}.n"]
    for i, (ek, lab) in enumerate(T1ROWS):
        first = label if i == 0 else ("SF\\,10" if (i == 1 and sk == "tpch") else ("10M" if i == 1 else ""))
        body += (f"{first} & {lab} & {N[f'p1.{sk}.{ek}.ok']}/{n} & {N[f'p1.{sk}.{ek}.sum']} & {N[f'p1.{sk}.{ek}.gm']} & "
                 f"{N[f'p1.{sk}.{ek}.ram']} & {N[f'p1.{sk}.{ek}.win']} \\\\\n")
    body += "\\midrule\n" if su == "tpch" else ""
body += "\\bottomrule\n\\end{tabular}\n"
write("tab_track1.tex", body)

# --- Off-road summary --------------------------------------------------------
body = ("\\begin{tabular}{@{}lr" + "lrr" * 3 + "rrr@{}}\n\\toprule\n"
        " & & \\multicolumn{3}{c}{DuckDB} & \\multicolumn{3}{c}{ClickHouse} & \\multicolumn{3}{c}{DataFusion} & "
        "\\multicolumn{3}{c}{Fastest on} \\\\\n"
        "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}\\cmidrule(l){12-14}\n"
        "Query group & Queries & OK/TO/OOM/n.s. & gm & pen. & OK/TO/OOM/n.s. & gm & pen. & OK/TO/OOM/n.s. & gm & pen. & "
        "Duck & CH & DF \\\\\n\\midrule\n")
for g in GROUPS:
    gk = GROUP_KEY[g]
    row = f"{GROUP_LABEL[g]} & {N[f'n.{gk}']}"
    for e in ENGINES:
        ek = EKEY[e]
        row += (f" & {N[f'ok.{gk}.{ek}']}/{N[f'to.{gk}.{ek}']}/{N[f'oom.{gk}.{ek}']}/{N[f'uns.{gk}.{ek}']}"
                f" & {N[f'gm.{gk}.{ek}']} & {N[f'pen.{gk}.{ek}']}")
    row += "".join(f" & {N[f'win.{gk}.{EKEY[e]}']}" for e in ENGINES)
    body += row + " \\\\\n"
body += "\\midrule\n"
row = f"Core, completed by all three & {N['common.core.n']}"
for e in ENGINES:
    row += f" & & {N[f'common.core.{EKEY[e]}.gm']} &"
body += row + " & & & \\\\\n\\bottomrule\n\\end{tabular}\n"
write("tab_track2_summary.tex", body)

# --- Core queries per class---------------------------------------------------
body = ("\\begin{tabular}{@{}lr" + "l" * 3 + "r@{}}\n\\toprule\n"
        "Query class & Queries & DuckDB & ClickHouse & DataFusion & No engine completes \\\\\n\\midrule\n")
for cl in CLASS_ORDER:
    ts = [t for t in core if t["class"] == cl]
    row = f"{CLASS_LABEL[cl]} & {len(ts)}"
    for e in ENGINES:
        st = Counter(t["engines"][e]["status"] for t in ts)
        fails = [f"{st[code]}\\,{lab}" for code, lab in STATUS_ABBR.items() if st.get(code)]
        gm_txt = N[f"class.{cl[0]}.{EKEY[e]}.gm"]
        row += f" & {gm_txt}" + (f" ({st.get('OK', 0)} OK; " + ", ".join(fails) + ")" if fails else "")
    body += row + f" & {N[f'class.{cl[0]}.allfail']} \\\\\n"
row = "\\midrule\nAll core queries & " + N["n.core"]
for e in ENGINES:
    ek = EKEY[e]
    extra = [f"{N[f'{code}.core.{ek}']}\\,{lab}" for code, lab in (("to", "TO"), ("oom", "OOM"), ("uns", "n/s"))
             if int(N[f"{code}.core.{ek}"])]
    row += f" & {N[f'gm.core.{ek}']}" + (f" ({N[f'ok.core.{ek}']} OK; " + ", ".join(extra) + ")" if extra else "")
body += row + f" & {N['core.allfail']} \\\\\n\\bottomrule\n\\end{{tabular}}\n"
write("tab_core_class.tex", body)

# --- Zero-incumbent tasks: oracle + best workaround ---------------------------
ORACLE_METHOD = {
    "pure_python_bellman_ford_5hop": "Python, 5-round Bellman--Ford",
    "standalone_cpp_two_pointer_int128_dp": "C++, two-pointer DP (128-bit)",
    "pure_python_hashset_semijoin": "Python, hash-set semijoin",
    "standalone_cpp_openmp_bruteforce_lev": "C++/OpenMP, Wagner--Fischer",
    "standalone_cpp_openmp_bruteforce_damerau": "C++/OpenMP, Lowrance--Wagner",
    "standalone_cpp_openmp_bruteforce_jaccard": "C++/OpenMP, set Jaccard",
}
# Row labels of this table add the input size that distinguishes the five fuzzy joins.
ZERO_NAME = {
    "C2_02": "5-hop blast radius",
    "C3_02": "4-step funnel, path count",
    "C7_02": "4-table fan-out distinct join",
    "C8_01": "URL deduplication, Levenshtein $\\le 2$",
    "C8_02": "Search-phrase deduplication, Levenshtein $\\le 2$",
    "C8_03": "URL deduplication, Damerau--Levenshtein $\\le 2$",
    "C8_04": "Search-phrase matching, Jaccard $\\ge 85\\%$",
    "C8_05": "Phrase cross-match, Levenshtein $\\le 1$",
}
body = ("\\begin{tabular}{@{}llllrlrr@{}}\n\\toprule\n"
        " & \\multicolumn{3}{c}{Flat SQL (30\\,s limit)} & \\multicolumn{2}{c}{Standalone oracle} & "
        "\\multicolumn{2}{c}{Fastest exact workaround} \\\\\n"
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(l){7-8}\n"
        "Query & DuckDB & ClickHouse & DataFusion & ms & Implementation & Tool & End-to-end ms \\\\\n\\midrule\n")
for tid, o in gt["tasks"].items():
    sid = short_id(tid)
    t = tm[sid]
    b = zero_best[sid]
    tool = WA_LABEL_SHORT[b["runner"]] if b else "none measured"
    tot = fmt_ms(b["total_ms"]) if b else "--"
    body += (f"{ZERO_NAME[sid]} & " + " & ".join(status_cell(t["engines"][e]) for e in ENGINES)
             + f" & {fmt_ms(o['elapsed_ms'])} & {ORACLE_METHOD[o['method']]} & {tool} & {tot} \\\\\n")
body += "\\bottomrule\n\\end{tabular}\n"
write("tab_zero.tex", body)

# --- Strategy / category roll-up ----------------------------------------------
body = ("\\begin{tabular}{@{}lrrrrrrrrrrrr@{}}\n\\toprule\n"
        " & & \\multicolumn{3}{c}{Status} & \\multicolumn{3}{c}{Result vs.\\ reference} & "
        "\\multicolumn{2}{c}{Lines of code} & \\multicolumn{3}{c}{Exact, end to end vs.\\ best flat SQL} \\\\\n"
        "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-10}\\cmidrule(l){11-13}\n"
        "Strategy / tool & Evals & OK & TO & n/s & Exact & Diverges & Proxy & flat $\\rightarrow$ workaround & "
        "ratio & faster & slower & only finisher \\\\\n\\midrule\n")


def roll_row(label: str, key: str, bold: bool = False) -> str:
    f = (lambda s: f"\\textbf{{{s}}}") if bold else (lambda s: s)
    vals = [N[f"{key}.{x}"] for x in ("n", "ok", "to", "uns", "exact", "div", "proxy")]
    loc = f"{N[f'{key}.locflat']} $\\rightarrow$ {N[f'{key}.locwa']}"
    tail = [N[f"{key}.{x}"] for x in ("faster", "slower", "only")]
    ratio = N[f"{key}.locx"] + "$\\times$"
    return (f(label) + " & " + " & ".join(f(v) for v in vals) + " & " + f(loc) + " & " + f(ratio) + " & "
            + " & ".join(f(v) for v in tail) + " \\\\\n")


for s in STRATEGIES:
    body += roll_row(STRATEGY_LABEL[s], f"st.{s}", bold=True)
    cats = [c for c in CATEGORY_ORDER if STRATEGY_OF[c] == s]
    if len(cats) > 1:
        for c in cats:
            body += roll_row("\\quad " + CATEGORY_LABEL[c], f"cat.{c}")
body += "\\midrule\n" + roll_row("All", "wa.all", bold=True) + "\\bottomrule\n\\end{tabular}\n"
write("tab_strategy.tex", body)

# --- In-engine manual rewrites -------------------------------------------------
# One header row per query (plain-English name), then one row per engine.
body = ("\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\n"
        "Query / engine & Flat (ms) & Rewrite (ms) & Factor & LOC \\\\\n\\midrule\n")
REWRITE_IDS = [f"{s}__factorized_cte_{e}" for s in ("C7_01", "C7_02", "C7_03") for e in ("duckdb", "chdb", "datafusion")]
REWRITE_IDS += [f"{s}__apriori_sql_duckdb" for s in ("C4_01", "C4_02", "ROB5")]


def rewrite_cells(wid: str) -> str:
    w = by_id[wid]
    sf = self_flat(w)
    k = wa_key(wid)
    factor = (N[f"wa.{k}.xself"] + "$\\times$") if isinstance(sf, (int, float)) else f"$>${fmt_x(PENALTY / w['compute_ms'])}$\\times$"
    return (f"{flat_cell(sf)} & {fmt_ms(w['compute_ms'])} & {factor} & "
            f"{w['loc_flat_sql']} $\\rightarrow$ {w['loc_workaround']} \\\\\n")


body += "\\multicolumn{5}{@{}l}{\\textbf{Semijoin and pre-aggregation rewrites, all three engines}} \\\\\n"
last = None
for wid in REWRITE_IDS[:9]:
    w = by_id[wid]
    sid = short_id(w["task_id"])
    if sid != last:
        body += ("\\addlinespace[2pt]\n" if last is not None else "") + f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{task_name(w['task_id'])}}}}} \\\\\n"
    last = sid
    body += f"\\quad {ENGINE_LABEL[RUNNER_ENGINE[w['runner']]]} & " + rewrite_cells(wid)
body += "\\midrule\n\\multicolumn{5}{@{}l}{\\textbf{Two-pass Apriori cube rewrite, DuckDB}} \\\\\n"
for wid in REWRITE_IDS[9:]:
    body += f"\\quad {task_name(by_id[wid]['task_id'])} & " + rewrite_cells(wid)
body += "\\bottomrule\n\\end{tabular}\n"
write("tab_rewrite.tex", body)
for wid in REWRITE_IDS:
    w = by_id[wid]
    if not isinstance(self_flat(w), (int, float)):
        put(f"wa.{wa_key(wid)}.xlower", fmt_x(PENALTY / w["compute_ms"]))

# --- Bucket / grid sensitivity --------------------------------------------------
BUCKET_IDS = ["C5_01__bucket_sql_too_small_60", "C5_01__bucket_sql_tuned_3600", "C5_01__bucket_sql_too_large_1M",
              "C5_02__bucket_sql_tuned_3600",
              "C5_03__bucket_sql_too_small", "C5_03__bucket_sql_tuned", "C5_03__bucket_sql_too_large",
              "ROB1__grid2d_sql_tuned_25", "ROB1__grid2d_sql_too_large"]
# Widths of the two timed-out variants are not stored in the result file (no extra_config on
# failure); they are the constants of the harness (c5_small = 60, c5_dense_small = 10).
WIDTH_FALLBACK = {"C5_01__bucket_sql_too_small_60": 60, "C5_03__bucket_sql_too_small": 10}
REGIME = {"tuned": "tuned", "too_small": "too small", "too_large": "too large"}
PARAM = {"C5_01": "bucket width $B$", "C5_02": "bucket width $B$", "C5_03": "bucket width $B$", "ROB1": "grid cell width $G$"}
body = ("\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\n"
        "Query / width regime & Width & Rewrite (ms) & Flat (ms) & Rewrite vs.\\ flat \\\\\n\\midrule\n")
last = None
for wid in BUCKET_IDS:
    w = by_id[wid]
    sid = short_id(w["task_id"])
    if sid != last:
        body += ("\\addlinespace[2pt]\n" if last is not None else "")
        body += f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{task_name(w['task_id'])}}} ({PARAM[sid]})}} \\\\\n"
    last = sid
    cfg = w.get("extra_config")
    width = cfg.get("bucket_width", cfg.get("grid_width")) if cfg else WIDTH_FALLBACK[wid]
    regime = REGIME[cfg["sensitivity_regime"]] if cfg else "too small"
    sf = self_flat(w)
    if w["status"] == "OK":
        if w["compute_ms"] > sf:
            ratio = f"{fmt_x(w['compute_ms'] / sf)}$\\times$ slower"
        else:
            ratio = f"{fmt_x(sf / w['compute_ms'])}$\\times$ faster"
        cmp_cell = fmt_ms(w["compute_ms"])
    else:
        ratio = f"$>${fmt_x(PENALTY / sf)}$\\times$ slower"
        cmp_cell = "timeout"
    body += f"\\quad {regime} & {width:,} & {cmp_cell} & {fmt_ms(sf)} & {ratio} \\\\\n"
body += "\\bottomrule\n\\end{tabular}\n"
write("tab_bucket.tex", body)

# --- windowFunnel variants -------------------------------------------------------
WF_ROWS = [("ROB3__chdb_windowfunnel_strict_once", "\\texttt{strict\\_increase}, \\texttt{strict\\_once}"),
           ("ROB3__chdb_windowfunnel_strict_inc_only", "\\texttt{strict\\_increase} only"),
           ("C3_03__chdb_windowfunnel_strict_once", "\\texttt{strict\\_increase}, \\texttt{strict\\_once}"),
           ("C3_03__chdb_windowfunnel_default", "none (default)")]
WF_HEAD = {"ROB3": "Total-span 3-step funnel (all three events within 600\\,s)",
           "C3_03": "Adjacent-step 3-step funnel (each consecutive pair within 600\\,s)"}
body = ("\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\n"
        "Funnel / mode flags & Returned & Reference & Diff.\\ (\\%) & ms \\\\\n\\midrule\n")
last = None
for wid, flags in WF_ROWS:
    w = by_id[wid]
    k = wa_key(wid)
    sid = short_id(w["task_id"])
    if sid != last:
        body += ("\\addlinespace[2pt]\n" if last is not None else "")
        body += f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{WF_HEAD[sid]}}}}} \\\\\n"
    last = sid
    if "extra_metrics" in w:
        got, ref, rel = N[f"wf.{k}.got"], N[f"wf.{k}.ref"], N[f"wf.{k}.rel"]
    else:
        got = ref = i_(float(w["digest"]["sample"][0][0]))
        rel = "exact"
    body += f"\\quad {flags} & {got} & {ref} & {rel} & {fmt_ms(w['compute_ms'])} \\\\\n"
body += "\\bottomrule\n\\end{tabular}\n"
write("tab_dialect.tex", body)

# --- weighted-sum proxies ---------------------------------------------------------
PROXY_NAME = {"C6_01": "2D product skyline (30k)", "C6_02": "User-profile skyline (30k)",
              "ROB4": "Per-category skyline (30k)", "NC08": "Straight-line frontier (5k)"}
body = ("\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule\n"
        " & Skyline & \\multicolumn{2}{c}{Recall (\\%)} & Dominated & \\\\\n"
        "\\cmidrule(lr){3-4}\n"
        "Input (rows) & size $K$ & $z$-score & min--max & rows returned & ms \\\\\n\\midrule\n")
for w in W:
    if not w.get("is_proxy"):
        continue
    sid = short_id(w["task_id"])
    body += (f"{PROXY_NAME[sid]} & {N[f'px.{sid}.K']} & {N[f'px.{sid}.zrec']} & {N[f'px.{sid}.mmrec']} & "
             f"{N[f'px.{sid}.zfp']} & {fmt_ms(w['compute_ms'])} \\\\\n")
body += "\\bottomrule\n\\end{tabular}\n"
write("tab_proxy.tex", body)

# --- Appendix: full 52-task specification -------------------------------------
SPEC = {
    "C1_01": ("soc-Epinions1 edges", "3-way self-join, directed triangle; \\texttt{COUNT(*)}"),
    "C1_02": ("wiki-Vote edges", "4-way self-join, directed 4-cycle; \\texttt{COUNT(*)}"),
    "C1_03": ("email-Eu-core, node IDs $<120$", "6-way self-join, directed 6-cycle; \\texttt{COUNT(*)}"),
    "C1_04": ("email-Eu-core, node IDs $<45$", "7-cycle; \\texttt{SELECT DISTINCT e1.src, e4.src}"),
    "C2_01": ("soc-Epinions1 + 128 seed nodes", "\\texttt{WITH RECURSIVE} \\ldots \\texttt{UNION} reachability; count and sums"),
    "C2_02": ("email-Eu-core edges", "\\texttt{UNION ALL}, \\texttt{hop < 5}; \\texttt{MIN(d)} per node"),
    "C2_03": ("soc-sign-bitcoin-otc (signed weights)", "\\texttt{UNION ALL}, \\texttt{hop < 4}; \\texttt{MIN(d)} per node"),
    "C3_01": ("\\texttt{hits}, 10M rows", "3-step funnel self-join on \\texttt{UserID}, gaps $\\le 600$\\,s; path \\texttt{COUNT(*)}"),
    "C3_02": ("\\texttt{hits}, 10M rows", "4-step funnel, gaps $\\le 600$\\,s; path \\texttt{COUNT(*)}"),
    "C3_03": ("\\texttt{hits}, 10M rows", "3-step funnel; \\texttt{COUNT(DISTINCT UserID)}"),
    "C3_04": ("\\texttt{hits}, 10M rows", "3-step funnel; paths and distinct users \\texttt{GROUP BY RegionID}"),
    "C4_01": ("\\texttt{hits}, 10M rows", "\\texttt{CUBE} over 6 columns, \\texttt{HAVING COUNT(*) > 5000}"),
    "C4_02": ("\\texttt{hits}, 10M rows", "\\texttt{CUBE} over 8 columns, \\texttt{HAVING COUNT(*) > 10000}"),
    "C4_03": ("\\texttt{hits}, 10M rows", "\\texttt{CUBE} over 6 columns, $\\ge 2$ bound columns, top 20 by count"),
    "C4_04": ("\\texttt{hits}, 10M rows", "\\texttt{CUBE} over 5 columns, no \\texttt{HAVING}"),
    "C5_01": ("sessions from \\texttt{hits}, 40k $\\times$ 40k", "interval overlap join; \\texttt{COUNT(*)}"),
    "C5_02": ("sessions from \\texttt{hits}, 40k $\\times$ 40k", "overlap join with key equality; \\texttt{GROUP BY}"),
    "C5_03": ("synthetic lattice, 50k $\\times$ 50k", "interval overlap join; \\texttt{COUNT(*)}"),
    "C6_01": ("synthetic catalog, 30k rows", "2D skyline via \\texttt{NOT EXISTS}; \\texttt{COUNT(*)}"),
    "C6_02": ("user profiles from \\texttt{hits}, 30k", "2D skyline (max, max); \\texttt{COUNT(*)}"),
    "C6_03": ("user profiles from \\texttt{hits}, 30k", "2D skyline; rows \\texttt{ORDER BY id}"),
    "C6_04": ("synthetic catalog, 25k rows", "3D skyline via \\texttt{NOT EXISTS}; \\texttt{COUNT(*)}"),
    "C6_05": ("synthetic points, 50k $\\times$ 50k", "2D band, \\texttt{ABS(dx) <= 25 AND ABS(dy) <= 25}; \\texttt{COUNT(*)}"),
    "C6_06": ("synthetic points, 25k $\\times$ 25k", "3D dominance pairs; \\texttt{COUNT(*)}"),
    "C7_01": ("synthetic, 100k $\\bowtie$ 60k $\\bowtie$ 40k", "\\texttt{COUNT(DISTINCT val) GROUP BY g} over join fan-out"),
    "C7_02": ("synthetic, 100k $\\bowtie$ 60k $\\bowtie$ 40k $\\bowtie$ 30k", "\\texttt{SELECT DISTINCT pk, val} over 4-way join; count, sum"),
    "C7_03": ("synthetic, 100k $\\bowtie$ 60k $\\bowtie$ 40k", "count, 3 sums, 3 sums of products over 3-way join"),
    "C8_01": ("10k distinct URLs from \\texttt{hits}", "self-join, \\texttt{levenshtein(a.s, b.s) <= 2}; \\texttt{COUNT(*)}"),
    "C8_02": ("15k distinct search phrases (UTF-8)", "self-join, \\texttt{levenshtein <= 2}; \\texttt{COUNT(*)}"),
    "C8_03": ("10k distinct URLs from \\texttt{hits}", "self-join, \\texttt{damerau\\_levenshtein <= 2}; \\texttt{COUNT(*)}"),
    "C8_04": ("15k distinct search phrases (UTF-8)", "self-join, character-set \\texttt{jaccard} at least 85\\%; \\texttt{COUNT(*)}"),
    "C8_05": ("raw phrases, 50k $\\times$ 50k (duplicates)", "cross join, \\texttt{levenshtein <= 1}; \\texttt{COUNT(*)}"),
    "CH01": ("\\texttt{hits} slice, 1M rows", "exact sliding \\texttt{MEDIAN} over 100-row window per region"),
    "CH02": ("clicks $\\times$ views, ${\\approx}$1M each", "\\texttt{ASOF JOIN} on \\texttt{UserID}, \\texttt{EventTime}"),
    "CH03": ("200k JSON events, 1k tags", "JSON array unnest, join, \\texttt{GROUP BY category}"),
    "CH04": ("\\texttt{hits}, 10M rows", "4 regular expressions in \\texttt{CASE}; count, distinct users"),
    "NC01": ("2,000 strings of length 4", "self-join, \\texttt{levenshtein <= 2}"),
    "NC02": ("\\texttt{hits}, 10M rows", "\\texttt{CUBE} over 4 columns, \\texttt{HAVING COUNT(*) > 1}"),
    "NC03": ("100k rows, high-cardinality key", "range filter; count, sum"),
    "NC04": ("\\texttt{hits}, 10M rows", "3-step funnel on one rare event type"),
    "NC05": ("email-Eu-core edges", "\\texttt{UNION ALL}, \\texttt{hop < 2}; \\texttt{MIN(d)} per node"),
    "NC06": ("\\texttt{hits}, 10M rows", "\\texttt{CUBE} over 5 columns, \\texttt{HAVING COUNT(*) > 20}"),
    "NC07": ("\\texttt{hits}, 10M rows", "\\texttt{CUBE} over 6 columns, \\texttt{HAVING COUNT(*) > 1}"),
    "NC08": ("5,000 anti-correlated points", "2D skyline via \\texttt{NOT EXISTS}; \\texttt{COUNT(*)}"),
    "NC09": ("2,000 $\\times$ 2,000 near-identical strings", "cross join, \\texttt{levenshtein <= 2}"),
    "NC10": ("1M events on 10 user IDs", "3-step funnel, gaps $\\le 60$\\,s; path \\texttt{COUNT(*)}"),
    "ROB1": ("synthetic points, 50k $\\times$ 50k", "C6\\_05 rewritten with \\texttt{BETWEEN a.x - 25 AND a.x + 25}"),
    "ROB2": ("email-Eu-core with synthetic timestamps", "triangle with \\texttt{e1.ts < e2.ts < e3.ts}"),
    "ROB3": ("\\texttt{hits}, 10M rows", "3-step funnel, total span \\texttt{e3.t <= e1.t + 600\\,s}; distinct users"),
    "ROB4": ("synthetic catalog, 30k rows, 10 categories", "2D skyline with \\texttt{b.cat = a.cat}"),
    "ROB5": ("\\texttt{hits}, 10M rows", "\\texttt{CUBE} over 6 columns incl.\\ \\texttt{URL}, \\texttt{SearchPhrase}; \\texttt{HAVING > 5000}"),
    "ROB6": ("synthetic, 100k $\\bowtie$ 60k $\\bowtie$ 40k", "same statement as C7\\_03"),
}
assert set(SPEC) == set(tm), "SPEC must cover all 52 tasks"


def app_table(tasks: List[Dict[str, Any]], by_class: bool) -> str:
    b = ("\\begin{tabular}{@{}l>{\\raggedright\\arraybackslash}p{3.3cm}>{\\raggedright\\arraybackslash}p{2.9cm}"
         ">{\\raggedright\\arraybackslash}p{4.5cm}rrrrl@{}}\n\\toprule\n"
         "Artifact ID & Workload & Input & Statement shape & Out rows & DuckDB & ClickHouse & DataFusion & Reference \\\\\n\\midrule\n")
    last = None
    for t in tasks:
        sid = short_id(t["id"])
        grp = t["class"] if by_class else group_of(t)
        if last is not None and grp != last:
            b += "\\addlinespace[2pt]\n"
        last = grp
        inp, shape = SPEC[sid]
        ref = "oracle" if t["reference_source"] == "independent_oracle" else "DuckDB"
        b += (f"{tex_id(t['id'])} & {task_name(t['id'])} & {inp} & {shape} & {N[f'rows.{sid}']} & "
              + " & ".join(cells3(t)) + f" & {ref} \\\\\n")
    return b + "\\bottomrule\n\\end{tabular}\n"


write("tab_app_core.tex", app_table(core, True))
write("tab_app_other.tex", app_table([t for t in TASKS if group_of(t) != "core"], False))

# --- Appendix: all 63 workaround evaluations -----------------------------------
WA_METHOD = {
    "kuzu": "K\\`uzu: Parquet export, \\texttt{COPY}, Cypher",
    "scipy_graph": "SciPy sparse matrices / \\texttt{csgraph}",
    "igraph": "igraph BFS",
    "numpy_funnel": "NumPy \\texttt{searchsorted} funnel",
    "numpy_skyline": "NumPy Kung staircase sweep",
    "skyline_proxy": "\\texttt{ORDER BY} $z_x + z_y$ \\texttt{LIMIT} $K$ (DuckDB)",
    "jaccard_prefix": "Python prefix filter + set verification",
}


def wa_method(w: Dict[str, Any]) -> str:
    wid, r = w["workaround_id"], w["runner"]
    if r == "rapidfuzz":
        return "RapidFuzz \\texttt{cdist}, " + ("deduplicated" if "nodedup" not in wid else "no deduplication")
    if "windowfunnel" in wid:
        flags = {"strict_once": "both flags", "strict_inc_only": "\\texttt{strict\\_increase} only", "default": "default mode"}
        return "\\texttt{windowFunnel}, " + next(v for k, v in flags.items() if wid.endswith(k))
    if "apriori" in wid:
        return "2-pass Apriori SQL (DuckDB)"
    if "bucket_sql" in wid or "grid2d" in wid:
        cfg = w.get("extra_config")
        width = cfg.get("bucket_width", cfg.get("grid_width")) if cfg else WIDTH_FALLBACK[wid]
        return ("Grid-hash SQL (DuckDB), $G$=" if "grid2d" in wid else "Bucket SQL (DuckDB), $B$=") + f"{width:,}"
    if "factorized_cte" in wid:
        return f"Semijoin / pre-aggregation CTE ({ENGINE_LABEL[RUNNER_ENGINE[r]]})"
    return WA_METHOD[r]


PARITY = {"EXACT": "exact", "EXPECTED_SEMANTIC_DIVERGENCE": "diverges", "APPROXIMATE_PROXY": "proxy",
          "N/A_TIMEOUT": "--", "N/A_UNSUPPORTED": "--"}
body = ("\\begin{tabular}{@{}l>{\\raggedright\\arraybackslash}p{3.0cm}>{\\raggedright\\arraybackslash}p{4.0cm}lrrrrlrrr@{}}\n\\toprule\n"
        " & & & & \\multicolumn{3}{c}{Workaround (ms)} & & & \\multicolumn{3}{c}{Flat SQL (ms)} \\\\\n"
        "\\cmidrule(lr){5-7}\\cmidrule(l){10-12}\n"
        "Artifact ID & Workload & Workaround & Str. & Export/ingest & Compute & End to end & LOC & Result & DuckDB & ClickHouse & DataFusion \\\\\n"
        "\\midrule\n")
last = None
# Rows in the order the paper discusses the strategies (stable within a strategy).
for w in sorted(W, key=lambda w: STRATEGIES.index(STRATEGY_OF[w["workaround_category"]])):
    cat = w["workaround_category"]
    if last is not None and cat != last:
        body += "\\addlinespace[2pt]\n"
    last = cat
    if w["status"] == "OK":
        e_, c_, t_ = fmt_ms(w["export_ingest_ms"]), fmt_ms(w["compute_ms"]), fmt_ms(w["total_ms"])
        loc = f"{w['loc_flat_sql']} $\\rightarrow$ {w['loc_workaround']}"
    else:
        e_, c_, t_ = "--", STATUS_ABBR[w["status"]], STATUS_ABBR[w["status"]]
        loc = f"{w['loc_flat_sql']} $\\rightarrow$ --"
    flat = " & ".join(flat_cell(w["incumbent_flat_sql_ms"][e]) for e in ENGINES)
    body += (f"{tex_id(w['task_id'])} & {task_name(w['task_id'])} & {wa_method(w)} & {STRATEGY_OF[cat]} & {e_} & {c_} & {t_} & {loc} & "
             f"{PARITY[w['parity_status']]} & {flat} \\\\\n")
body += "\\bottomrule\n\\end{tabular}\n"
write("tab_app_wa.tex", body)

# ----------------------------------------------------------------------------
# Write numbers.tex (last, so macros defined while building tables are included)
# ----------------------------------------------------------------------------
with open(GEN / "numbers.tex", "w") as f:
    f.write("% AUTO-GENERATED by scripts/generate_tables.py from the raw JSON files. DO NOT EDIT.\n")
    f.write("\\makeatletter\n")
    f.write("\\DeclareRobustCommand{\\N}[1]{\\@ifundefined{atn@#1}{\\PackageError{allterrain}{Undefined number key: #1}{}\\textbf{??}}{\\csname atn@#1\\endcsname}}\n")
    for k in sorted(N):
        v = N[k]
        if "\\" not in v and "$" not in v:
            v = v.replace("_", "\\_").replace("%", "\\%")
        f.write(f"\\expandafter\\def\\csname atn@{k}\\endcsname{{{v}}}\n")
    f.write("\\makeatother\n")
print(f"numbers.tex: {len(N)} macros")
