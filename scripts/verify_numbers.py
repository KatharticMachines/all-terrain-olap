#!/usr/bin/env python3
"""Verify every number of the All-Terrain OLAP paper against the raw JSON files on disk.

This script is deliberately independent of generate_tables.py and atdata.py: it has its own
loaders, its own aggregation code and its own formatting code. It checks, in order:

  A. Internal consistency of the raw results (three official incumbents only)
       - status counts, completed and penalized geomeans recomputed from per-task rows == JSON summary
       - SHA-256 parity: every engine that completes a task matches the reference hash
       - the 8 standalone oracle hashes are the reference hashes of the 8 zero-finisher tasks
       - Track 1 geomeans / sums recomputed from raw rows == summary JSON
       - workaround suite: totals, per-category counts, LOC sums, total = export + compute,
         parity status vs hash equality, flat-SQL latencies copied faithfully from the Track 2 file
  B. Headline metrics stated in the writing brief == JSON (hard checks)
  C. Brief values that do NOT reproduce from the JSON (reported, not failed; the paper uses the
     JSON-derived value in each case)
  D. Paper macros: every \\N{key} used in main.tex is defined, and every macro value in
     generated/numbers.tex is re-derived here from the JSON and compared
  E. Generated tables: every decimal token traces to a JSON-derived value
  F. Literal decimals typed in main.tex are on a short allow-list (versions, protocol constants)
  G. Statements of order made in the prose (who is fastest, which range is min..max)
  H. Neutrality gate: zero occurrences of the two forbidden project tokens in main.tex,
     references.bib, generated/*.tex and scripts/*.py (and in the PDF text when available)
  I. Build artifacts: four figures exist; main.log (when present) has no error, undefined
     citation/reference, missing figure, or overfull hbox above 10pt
  J. Prose hygiene gate: no internal harness ID (C1_01..C8_05, ROB1..ROB6, NC01..NC10, CH01..CH04,
     "Track 2A..2D") and no internal run label in
       - the visible text of main.tex before \\appendix (comments and the arguments of \\N{},
         \\label{}, \\ref{} are stripped; the VALUES of the \\N macros used there are checked)
       - any generated table that is not an appendix table (tab_app_*.tex)
       - the text of every figure PDF
       - the text of main.pdf on all pages strictly before the appendix page
     The raw artifact IDs must appear in the appendix tables, and only there.

Exit code 0 iff all hard checks pass.

Run:  python3 scripts/verify_numbers.py
"""
from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
B = (PAPER / "data") if (PAPER / "data").is_dir() else (PAPER.parent / "benchmarks")
AT = json.load(open(B / "allterrain_v2_1_audited_jarvis_results.json"))
GT = json.load(open(B / "groundtruth_8_timeout_v2_1_jarvis.json"))
PV = json.load(open(B / "paved_road_v2_1_audited_jarvis_results.json"))
PS = json.load(open(B / "paved_road_v2_1_audited_summary.json"))
CM = json.load(open(B / "chdb_mergetree_paved_v2_1_jarvis_results.json"))
WA = json.load(open(B / "specialist_workarounds_v1_jarvis_results.json"))
FQ = json.load(open(B / "olap_operator_frequency_audit.json"))
RS = json.load(open(B / "redset_empirical_audit.json"))
SW = json.load(open(B / "offroad_expansion_and_sweeps_results.json"))

ENG = ["duckdb_pypi", "chdb", "datafusion"]            # the three official incumbents
EK = {"duckdb_pypi": "duck", "chdb": "ch", "datafusion": "df", "duckdb": "duck"}
SWENG = ["duckdb", "chdb", "datafusion"]
PENALTY = 30000.0
ABBR = {"TIMEOUT": "TO", "OOM": "OOM", "UNSUPPORTED": "n/s"}

n_pass = 0
fails: list[str] = []
notes: list[str] = []


def ok(cond: bool, label: str, detail: str = "") -> None:
    global n_pass
    if cond:
        n_pass += 1
    else:
        fails.append(f"{label} {detail}")


def eq(label: str, got, exp, tol: float = 0.0) -> None:
    if isinstance(got, (int, float)) and isinstance(exp, (int, float)) and not isinstance(got, bool):
        ok(abs(got - exp) <= tol, label, f"got={got} expected={exp}")
    else:
        ok(str(got) == str(exp), label, f"got={got!r} expected={exp!r}")


def gmean(v):
    v = [x for x in v if x and x > 0]
    return math.exp(sum(math.log(x) for x in v) / len(v)) if v else None


def med(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def sid(task_id: str) -> str:
    return re.match(r"^(C\d_\d\d|CH\d\d|NC\d\d|ROB\d)", task_id).group(1)


def f_ms(v: float) -> str:
    return f"{v:,.2f}"


def f_x(v: float) -> str:
    return f"{v:,.0f}" if v >= 100 else (f"{v:.1f}" if v >= 10 else f"{v:.2f}")


def f_i(v) -> str:
    return f"{int(v):,}"


def cell(r: dict) -> str:
    return f_ms(r["hot_ms"]) if r["status"] == "OK" else ABBR[r["status"]]


TASKS = AT["tasks"]
T = {sid(t["id"]): t for t in TASKS}
GROUPS = {
    "core": [t for t in TASKS if t["track"] == "core"],
    "challenge": [t for t in TASKS if t["track"] == "challenge"],
    "control_all": [t for t in TASKS if t["track"] in ("control", "control_heldout")],
    "robustness": [t for t in TASKS if t["track"] == "robustness"],
}
GK = {"core": "core", "challenge": "chal", "control_all": "ctrl", "robustness": "reph"}
SUM = AT["summary"]["tracks"]
W = WA["workarounds"]
WID = {w["workaround_id"]: w for w in W}


def fastest(t):
    okv = {e: t["engines"][e]["hot_ms"] for e in ENG if t["engines"][e]["status"] == "OK"}
    return min(okv, key=okv.get) if okv else None


# =============================================================================
# A. Internal consistency
# =============================================================================
print("A. Internal consistency of raw results")
eq("A.total_tasks", len(TASKS), 52)
ok(all(e in AT["engines"] for e in ENG), "A.three incumbents present in the Track 2 file")
eq("A.mem_limit_bytes", AT["mem_limit_bytes"], 48 * 1024 ** 3)
eq("A.timeout_s", AT["timeout_s"], 30)
eq("A.threads", AT["threads"], 16)
eq("A.group sizes sum", sum(len(v) for v in GROUPS.values()), 52)

for g, ts in GROUPS.items():
    eq(f"A.n[{g}]", len(ts), SUM[g]["total_tasks"])
    for e in ENG:
        J = SUM[g]["engines"][e]
        st = Counter(t["engines"][e]["status"] for t in ts)
        for code in ("OK", "TIMEOUT", "OOM", "UNSUPPORTED"):
            eq(f"A.count[{g},{e},{code}]", st.get(code, 0), J["counts"][code])
        eq(f"A.completed[{g},{e}]", st.get("OK", 0), J["completed"])
        okv = [t["engines"][e]["hot_ms"] for t in ts if t["engines"][e]["status"] == "OK"]
        eq(f"A.gm_completed[{g},{e}]", round(gmean(okv), 2), J["geomean_completed_ms"], 1e-9)
        pen = [t["engines"][e]["hot_ms"] if t["engines"][e]["status"] == "OK" else PENALTY
               for t in ts if t["engines"][e]["status"] != "UNSUPPORTED"]
        eq(f"A.gm_penalized[{g},{e}]", round(gmean(pen), 2), J["geomean_timeout_oom_penalized_ms"], 1e-9)
        eq(f"A.n_penalized[{g},{e}]", len(pen), J["n_included_timeout_oom_penalized"])

# SHA-256 parity over the three incumbents
n_exact = n_done = 0
for t in TASKS:
    ref = t["reference_exact_row_hash"]
    ok(isinstance(ref, str) and len(ref) == 64, f"A.reference hash present[{t['id']}]")
    for e in ENG:
        r = t["engines"][e]
        if r["status"] == "OK":
            n_done += 1
            good = r["exact_row_hash"] == ref and r["digest"]["exact_row_hash"] == ref
            n_exact += good
            ok(good, f"A.parity[{t['id']},{e}]", "completed result does not match the reference hash")
            eq(f"A.parity_label[{t['id']},{e}]", t["parity_by_engine"][e], "EXACT")
        else:
            eq(f"A.parity_label[{t['id']},{e}]", t["parity_by_engine"][e], "N/A_" + r["status"])
    if t["reference_source"] != "independent_oracle":
        eq(f"A.reference_source[{t['id']}]", t["reference_source"], "duckdb_pypi")
        eq(f"A.reference==DuckDB hash[{t['id']}]", t["engines"]["duckdb_pypi"]["exact_row_hash"], ref)
eq("A.completed cells", n_done, 125)
eq("A.exact cells", n_exact, 125)

# Oracles: exactly the tasks without a finisher
zero_tasks = [t for t in GROUPS["core"] if fastest(t) is None]
eq("A.zero-finisher core tasks", len(zero_tasks), 8)
eq("A.zero-finisher tasks outside core", sum(1 for t in TASKS if fastest(t) is None and t["track"] != "core"), 0)
eq("A.oracle task set", sorted(GT["tasks"]), sorted(t["id"] for t in zero_tasks))
for t in zero_tasks:
    o = GT["tasks"][t["id"]]
    eq(f"A.oracle source[{t['id']}]", t["reference_source"], "independent_oracle")
    eq(f"A.oracle hash == reference[{t['id']}]", o["exact_row_hash"], t["reference_exact_row_hash"])
    eq(f"A.oracle digest hash[{t['id']}]", o["digest"]["exact_row_hash"], o["exact_row_hash"])
eq("A.audit.verified_via_duckdb", AT["summary"]["audit"]["verified_via_duckdb"], 44)
eq("A.audit.verified_via_oracle", AT["summary"]["audit"]["verified_via_independent_oracle"], 8)
eq("A.audit.unverified", AT["summary"]["audit"]["unverified_tasks_count"], 0)

# Track 1
P1 = {}
for su, n in (("tpch", 22), ("clickbench", 43)):
    for e in ("duckdb_pypi", "datafusion"):
        q = PV["suites"][su][e]["queries"]
        J = PS["suites"][su]["engines"][e]
        eq(f"A.p1.n[{su},{e}]", len(q), n)
        ok(all(x["status"] == "OK" for x in q), f"A.p1.all OK[{su},{e}]")
        eq(f"A.p1.gm[{su},{e}]", round(gmean([x["hot_ms"] for x in q]), 2), J["geomean_completed_ms"], 1e-9)
        eq(f"A.p1.sum[{su},{e}]", round(sum(x["hot_ms"] for x in q), 2), J["total_completed_ms"], 0.011)
        eq(f"A.p1.completed[{su},{e}]", J["completed"], n)
        P1[(su, e)] = {x["q"]: x for x in q}
    cq = CM["suites"][su]["queries"]
    eq(f"A.p1.n[{su},mergetree]", len(cq), n)
    ok(all(x["status"] == "OK" for x in cq), f"A.p1.all OK[{su},mergetree]")
    eq(f"A.p1.sum[{su},mergetree]", round(sum(x["hot_ms"] for x in cq), 2), CM["suites"][su]["total_hot_ms"], 0.011)
    eq(f"A.p1.completed[{su},mergetree]", CM["suites"][su]["completed"], n)
    eq(f"A.p1.engine label[{su}]", CM["suites"][su]["engine"], "chdb_mergetree")
    P1[(su, "chmt")] = {x["q"]: x for x in cq}

# Workaround suite
WS = WA["summary"]
eq("A.wa.total", len(W), WS["total_workarounds"])
eq("A.wa.threads", WA["threads"], 16)
eq("A.wa.timeout", WA["timeout_s"], 30)
eq("A.wa.mem", WA["mem_limit_bytes"], 48 * 1024 ** 3)
st = Counter(w["status"] for w in W)
for code, n in WS["status_counts"].items():
    eq(f"A.wa.status[{code}]", st.get(code, 0), n)
ps = Counter(w["parity_status"] for w in W)
eq("A.wa.exact", ps["EXACT"], WS["exact_parity_count"])
eq("A.wa.divergence", ps["EXPECTED_SEMANTIC_DIVERGENCE"], WS["expected_semantic_divergence_count"])
eq("A.wa.proxy", ps["APPROXIMATE_PROXY"], WS["proxy_audit_count"])
eq("A.wa.unexpected", WS["unexpected_mismatch_count"], 0)
eq("A.wa.unexpected list", len(WS["unexpected_mismatches"]), 0)
unexpected = 0
for w in W:
    t = next(t for t in TASKS if t["id"] == w["task_id"])
    eq(f"A.wa.ref hash copied[{w['workaround_id']}]", w["ref_exact_row_hash"], t["reference_exact_row_hash"])
    for e in ENG:
        r = t["engines"][e]
        eq(f"A.wa.flat copied[{w['workaround_id']},{e}]", w["incumbent_flat_sql_ms"][e],
           r["hot_ms"] if r["status"] == "OK" else r["status"])
    if w["status"] == "OK":
        eq(f"A.wa.total=export+compute[{w['workaround_id']}]", w["total_ms"], w["export_ingest_ms"] + w["compute_ms"], 0.011)
        same = w["exact_row_hash"] == w["ref_exact_row_hash"]
        if w["is_proxy"]:
            # A proxy is never counted as a parity match, whatever it returns. Its hash equals the
            # reference exactly when its recall of the true skyline is 100%.
            eq(f"A.wa.proxy label[{w['workaround_id']}]", (w["parity_status"], bool(w["parity_match_ref"])), ("APPROXIMATE_PROXY", False))
            eq(f"A.wa.proxy hash equal iff full recall[{w['workaround_id']}]", same, w["extra_metrics"]["zscore_recall_pct"] == 100.0)
            continue
        eq(f"A.wa.parity flag[{w['workaround_id']}]", bool(w["parity_match_ref"]), same)
        if w["parity_status"] == "EXACT":
            ok(same, f"A.wa.exact means equal hash[{w['workaround_id']}]")
        else:
            ok(not same, f"A.wa.non-exact means different hash[{w['workaround_id']}]")
            ok(bool(w["expected_semantic_divergence"]) or bool(w["is_proxy"]), f"A.wa.divergence was declared[{w['workaround_id']}]")
        if not same and not (w["expected_semantic_divergence"] or w["is_proxy"]):
            unexpected += 1
    else:
        eq(f"A.wa.parity N/A[{w['workaround_id']}]", w["parity_status"], "N/A_" + w["status"])
eq("A.wa.unexpected recomputed", unexpected, 0)
CATS = list(WS["by_category"])
for c in CATS:
    ws = [w for w in W if w["workaround_category"] == c]
    J = WS["by_category"][c]
    eq(f"A.wa.cat.total[{c}]", len(ws), J["total"])
    eq(f"A.wa.cat.ok[{c}]", sum(w["status"] == "OK" for w in ws), J["ok"])
    eq(f"A.wa.cat.exact[{c}]", sum(w["parity_status"] == "EXACT" for w in ws), J["exact_parity"])
    eq(f"A.wa.cat.timeout[{c}]", sum(w["status"] == "TIMEOUT" for w in ws), J["timeout"])
    eq(f"A.wa.cat.unsupported[{c}]", sum(w["status"] == "UNSUPPORTED" for w in ws), J["unsupported"])
    lf = sum(w["loc_flat_sql"] for w in ws if w["status"] == "OK")
    lw = sum(w["loc_workaround"] for w in ws if w["status"] == "OK")
    eq(f"A.wa.cat.loc_flat[{c}]", lf, J["loc_flat_sum"])
    eq(f"A.wa.cat.loc_wa[{c}]", lw, J["loc_wa_sum"])
    eq(f"A.wa.cat.loc_mult[{c}]", round(lw / lf, 2), J["avg_loc_multiplier"], 1e-9)
eq("A.wa.categories cover all", sum(WS["by_category"][c]["total"] for c in CATS), 63)

# =============================================================================
# B. Headline metrics of the writing brief (hard) / C. brief values that do not reproduce (notes)
# =============================================================================
print("B. Headline metrics of the brief")
C = GROUPS["core"]


def ms_(s, e):
    return T[s]["engines"][e]["hot_ms"]


def brief(label: str, brief_val, json_val, tol: float = 0.0) -> None:
    """Hard check when the brief reproduces; otherwise a note (the paper uses the JSON value)."""
    global n_pass
    if isinstance(brief_val, (int, float)) and isinstance(json_val, (int, float)):
        good = abs(brief_val - json_val) <= tol
    else:
        good = brief_val == json_val
    if good:
        n_pass += 1
    else:
        notes.append(f"{label}: brief={brief_val} JSON={json_val}")


eq("B.parsed statements", FQ["pooled_all_6_n"], 62435)
OFF = ["offroad_cyclic_join", "offroad_recursive_reachability", "offroad_funnel_asof", "offroad_cube_rootcause",
       "offroad_interval_overlap", "offroad_pareto_dominance", "offroad_factorized_gram_mul",
       "offroad_fuzzy_spatial_join", "offroad_having_threshold"]
eq("B.off-road primitives at 0.0% in the five human/standard corpora", sum(1 for k in OFF if FQ["macro_human_5"].get(k, 0.0) == 0.0), 6)
ok(all("offroad_fuzzy_spatial_join" not in FQ["corpora"][c]["counts"] for c in FQ["corpora"]),
   "B.similarity-join primitive has zero matches in every corpus (key absent from counts)")
eq("B.total tasks 117", 65 + len(TASKS), 117)
for su, e, gm_, sm in (("tpch", "duckdb_pypi", 42.57, 1182.5), ("clickbench", "duckdb_pypi", 10.27, 1185.6),
                       ("tpch", "datafusion", 219.25, None), ("clickbench", "datafusion", 37.03, None)):
    eq(f"B.T1 gm[{su},{e}]", PS["suites"][su]["engines"][e]["geomean_completed_ms"], gm_, 1e-9)
    if sm:
        eq(f"B.T1 sum[{su},{e}]", PS["suites"][su]["engines"][e]["total_completed_ms"], sm, 0.05)
eq("B.T1 MergeTree gm TPC-H", round(gmean([x["hot_ms"] for x in CM["suites"]["tpch"]["queries"]]), 2), 174.96, 1e-9)
eq("B.T1 MergeTree gm ClickBench", round(gmean([x["hot_ms"] for x in CM["suites"]["clickbench"]["queries"]]), 2), 17.29, 1e-9)
eq("B.T1 Q13 ClickHouse rows", P1[("tpch", "chmt")]["Q13"]["row_count"], 45)
eq("B.T1 Q13 DuckDB rows", P1[("tpch", "duckdb_pypi")]["Q13"]["digest"]["row_count"], 46)
for e, okn, to, oom, uns, gm_ in (("duckdb_pypi", 24, 8, 0, 0, 591.78), ("chdb", 22, 7, 2, 1, 1122.11),
                                  ("datafusion", 23, 5, 2, 2, 711.76)):
    J = SUM["core"]["engines"][e]
    eq(f"B.core counts[{e}]", (J["counts"]["OK"], J["counts"]["TIMEOUT"], J["counts"]["OOM"], J["counts"]["UNSUPPORTED"]),
       (okn, to, oom, uns))
    eq(f"B.core gm[{e}]", J["geomean_completed_ms"], gm_, 1e-9)
eq("B.DuckDB timeouts", sorted(sid(t["id"]) for t in C if t["engines"]["duckdb_pypi"]["status"] == "TIMEOUT"),
   ["C2_02", "C3_02", "C7_02", "C8_01", "C8_02", "C8_03", "C8_04", "C8_05"])
eq("B.ClickHouse unsupported", [sid(t["id"]) for t in C if t["engines"]["chdb"]["status"] == "UNSUPPORTED"], ["C2_01"])
eq("B.DataFusion OOM", [sid(t["id"]) for t in C if t["engines"]["datafusion"]["status"] == "OOM"], ["C2_02", "C4_02"])
eq("B.DataFusion unsupported", [sid(t["id"]) for t in C if t["engines"]["datafusion"]["status"] == "UNSUPPORTED"], ["C8_03", "C8_04"])
eq("B.zero-incumbent core tasks", len(zero_tasks), 8)
gts = sorted(o["elapsed_ms"] for o in GT["tasks"].values())
ok(gts[0] < 1000 and 3000 < gts[-1] < 5000, "B.oracles: sub-second to about 4 s", str(gts))
for s_, e, v in (("C4_04", "chdb", 239.2), ("CH03", "chdb", 16.3), ("CH04", "chdb", 299.2), ("CH01", "duckdb_pypi", 42.0),
                 ("CH02", "duckdb_pypi", 28.8), ("C1_01", "datafusion", 65.3), ("C2_03", "datafusion", 58.5),
                 ("C5_02", "datafusion", 99.9), ("C6_01", "datafusion", 734.0), ("C7_01", "datafusion", 22.4),
                 ("C7_03", "datafusion", 815.0)):
    eq(f"B.win[{s_}] fastest engine", fastest(T[s_]), e)
    eq(f"B.win[{s_}] latency", ms_(s_, e), v, 0.06 if v < 700 else 0.5)
for s_, e in (("NC02", "chdb"), ("NC07", "chdb"), ("C4_01", "duckdb_pypi"), ("C4_02", "duckdb_pypi"), ("C4_03", "duckdb_pypi"),
              ("NC06", "duckdb_pypi"), ("ROB1", "datafusion"), ("ROB2", "datafusion"), ("ROB4", "datafusion"), ("ROB6", "datafusion")):
    eq(f"B.win[{s_}] fastest engine", fastest(T[s_]), e)
eq("B.wa 63/52/3/4/0", (WS["total_workarounds"], WS["exact_parity_count"], WS["expected_semantic_divergence_count"],
                        WS["proxy_audit_count"], WS["unexpected_mismatch_count"]), (63, 52, 3, 4, 0))
k = WID["C2_02__kuzu"]
eq("B.Kuzu C2_02 compute/ingest/total", (k["compute_ms"], k["export_ingest_ms"], k["total_ms"]), (3.13, 109.48, 112.61))
eq("B.Kuzu C2_02 ingest share 97.2%", round(100 * k["export_ingest_ms"] / k["total_ms"], 1), 97.2, 1e-9)
eq("B.Kuzu C2_03 unsupported", WID["C2_03__kuzu"]["status"], "UNSUPPORTED")
ok("negative weight" in WID["C2_03__kuzu"]["error"], "B.Kuzu C2_03 error names negative weight")
eq("B.Kuzu C1_04 timeout", WID["C1_04__kuzu"]["status"], "TIMEOUT")
for w_, v in (("C1_01__kuzu", 5.6), ("C1_02__kuzu", 14.1), ("C1_03__kuzu", 28.4)):
    eq(f"B.Kuzu compute s[{w_}]", round(WID[w_]["compute_ms"] / 1000, 1), v, 1e-9)
    ok(WID[w_]["compute_ms"] > max(ms_(sid(WID[w_]["task_id"]), e) for e in ENG), f"B.Kuzu slower than every SQL engine[{w_}]")
rf5 = [WID[f"C8_0{i}__{s}"]["total_ms"] for i, s in ((1, "rapidfuzz_dedup"), (2, "rapidfuzz_dedup"), (3, "rapidfuzz_dedup"),
                                                    (4, "python_jaccard_prefix"), (5, "rapidfuzz_dedup"))]
eq("B.RapidFuzz range min 0.58 s", round(min(rf5) / 1000, 2), 0.58, 1e-9)
eq("B.RapidFuzz range max 8.23 s", round(max(rf5) / 1000, 2), 8.23, 1e-9)
eq("B.RapidFuzz LOC multiplier ~26x", round(WS["by_category"]["python_export_rapidfuzz"]["avg_loc_multiplier"]), 26)
eq("B.SciPy C2_02 compute 0.3 ms", round(WID["C2_02__scipy"]["compute_ms"], 1), 0.3, 1e-9)
eq("B.NumPy C6_01 export/compute", (round(WID["C6_01__numpy_kung_sweep"]["export_ingest_ms"], 1), round(WID["C6_01__numpy_kung_sweep"]["compute_ms"], 1)), (48.9, 2.5))
eq("B.NumPy NC08 export/compute", (round(WID["NC08__numpy_kung_sweep"]["export_ingest_ms"], 1), round(WID["NC08__numpy_kung_sweep"]["compute_ms"], 1)), (45.6, 0.2))
for s_, vals in (("C7_02", (7.1, 11.8, 9.1)), ("C7_03", (6.0, 40.5, 7.0))):
    got = tuple(round(WID[f"{s_}__factorized_cte_{x}"]["compute_ms"] + 1e-9, 1) for x in ("duckdb", "chdb", "datafusion"))
    eq(f"B.factorized CTE ms[{s_}]", got, vals)
ok(all(not isinstance(v, (int, float)) for v in WID["C7_02__factorized_cte_duckdb"]["incumbent_flat_sql_ms"].values()),
   "B.C7_02 flat statement fails in all three engines")
for s_, a, b_ in (("C4_01", 926, 176), ("C4_02", 3525, 658), ("ROB5", 7335, 575)):
    w_ = WID[f"{s_}__apriori_sql_duckdb"]
    eq(f"B.Apriori flat->rewrite[{s_}]", (round(w_["incumbent_flat_sql_ms"]["duckdb_pypi"]), round(w_["compute_ms"])), (a, b_))
    eq(f"B.Apriori flat LOC[{s_}]", w_["loc_flat_sql"], 6)
apx = sorted(WID[f"{s_}__apriori_sql_duckdb"]["incumbent_flat_sql_ms"]["duckdb_pypi"] / WID[f"{s_}__apriori_sql_duckdb"]["compute_ms"] for s_ in ("C4_01", "C4_02", "ROB5"))
eq("B.Apriori factor range 5.3x-12.8x", (round(apx[0], 1), round(apx[-1], 1)), (5.3, 12.8))
eq("B.Apriori LOC range 41-51", sorted({WID[f"{s_}__apriori_sql_duckdb"]["loc_workaround"] for s_ in ("C4_01", "C4_02", "ROB5")}), [41, 51])
g1, g2 = WID["ROB1__grid2d_sql_tuned_25"], WID["ROB1__grid2d_sql_too_large"]
eq("B.ROB1 grid tuned 12.4 ms", round(g1["compute_ms"], 1), 12.4, 1e-9)
eq("B.ROB1 grid factor 156x", round(g1["incumbent_flat_sql_ms"]["duckdb_pypi"] / g1["compute_ms"]), 156)
eq("B.ROB1 grid G=2500 120.5 ms", round(g2["compute_ms"], 1), 120.5, 1e-9)
eq("B.ROB1 grid degrades ~10x", round(g2["compute_ms"] / g1["compute_ms"]), 10)
eq("B.bucket too-small timeouts", (WID["C5_01__bucket_sql_too_small_60"]["status"], WID["C5_03__bucket_sql_too_small"]["status"]), ("TIMEOUT", "TIMEOUT"))
for w_ in ("C5_01__bucket_sql_tuned_3600", "C5_03__bucket_sql_tuned"):
    ok(WID[w_]["compute_ms"] > WID[w_]["incumbent_flat_sql_ms"]["duckdb_pypi"], f"B.tuned bucket slower than flat SQL[{w_}]")
eq("B.windowFunnel ROB3 both flags exact", WID["ROB3__chdb_windowfunnel_strict_once"]["parity_status"], "EXACT")
eq("B.windowFunnel ROB3 without strict_once diverges", WID["ROB3__chdb_windowfunnel_strict_inc_only"]["parity_status"], "EXPECTED_SEMANTIC_DIVERGENCE")
eq("B.windowFunnel C3_03 diverges", WID["C3_03__chdb_windowfunnel_strict_once"]["parity_status"], "EXPECTED_SEMANTIC_DIVERGENCE")
for s_, z, m in (("C6_01", 49.2, 80.7), ("ROB4", 28.8, 62.7)):
    em = WID[f"{s_}__weighted_sum_proxy"]["extra_metrics"]
    eq(f"B.proxy loss z-score[{s_}]", round(100 - em["zscore_recall_pct"], 1), z, 1e-9)
    eq(f"B.proxy loss min-max[{s_}]", round(100 - em["minmax_recall_pct"], 1), m, 1e-9)
pxm = [w["compute_ms"] for w in W if w.get("is_proxy")]
ok(2.5 <= min(pxm) and max(pxm) <= 6.5, "B.proxy runs in about 3-6 ms", str(pxm))

print("C. Brief values that do not reproduce from the JSON (notes, not failures)")
n_before = n_pass
brief("C.C8_05 no-dedup end-to-end s", 18.99, round(WID["C8_05__rapidfuzz_naive_nodedup"]["total_ms"] / 1000, 2), 0.005)
brief("C.C8_05 dedup end-to-end s", 4.97, round(WID["C8_05__rapidfuzz_dedup"]["total_ms"] / 1000, 2), 0.005)
brief("C.C8_05 no-dedup penalty x", 3.8, round(WID["C8_05__rapidfuzz_naive_nodedup"]["total_ms"] / WID["C8_05__rapidfuzz_dedup"]["total_ms"], 1), 0.05)
for s_ in ("C1_03", "C1_04"):
    v_ = WID[f"{s_}__scipy"]["compute_ms"]
    brief(f"C.SciPy {s_} compute ms", "0.9-1.3", "0.9-1.3" if 0.9 <= v_ <= 1.3 else v_)
brief("C.SciPy C2_02 export ms", 29.7, WID["C2_02__scipy"]["export_ingest_ms"], 0.05)
brief("C.NC01 RapidFuzz export share %", 98.7, round(100 * WID["NC01__rapidfuzz_dedup"]["export_ingest_ms"] / WID["NC01__rapidfuzz_dedup"]["total_ms"], 1), 0.05)
brief("C.NC09 RapidFuzz export share %", 98.7, round(100 * WID["NC09__rapidfuzz_dedup"]["export_ingest_ms"] / WID["NC09__rapidfuzz_dedup"]["total_ms"], 1), 0.05)
c703 = [WID[f"C7_03__factorized_cte_{x}"]["incumbent_flat_sql_ms"][e] / WID[f"C7_03__factorized_cte_{x}"]["compute_ms"]
        for x, e in (("duckdb", "duckdb_pypi"), ("chdb", "chdb"), ("datafusion", "datafusion"))]
brief("C.C7_03 largest rewrite factor", 1863, round(max(c703)), 0.5)
brief("C.C7_03 smallest rewrite factor", 116, round(min(c703)), 0.5)
brief("C.windowFunnel ROB3 exact ms", 119.0, WID["ROB3__chdb_windowfunnel_strict_once"]["compute_ms"], 0.5)
brief("C.ClickHouse core OOM tasks", ["C2_02", "C4_02"], [sid(t["id"]) for t in C if t["engines"]["chdb"]["status"] == "OOM"])
zero_wa = {sid(t["id"]): sum(1 for w in W if w["task_id"] == t["id"] and w["parity_status"] == "EXACT") for t in zero_tasks}
brief("C.zero-incumbent tasks with an exact workaround (brief: every one)", 8, sum(1 for v in zero_wa.values() if v))
d5 = []
for q_, a in P1[("clickbench", "duckdb_pypi")].items():
    b_ = P1[("clickbench", "datafusion")][q_]
    rel = abs(a["digest"]["num_sum"] - b_["digest"]["num_sum"]) / max(1.0, abs(a["digest"]["num_sum"]))
    if a["digest"]["row_count"] != b_["digest"]["row_count"] or rel > 1e-9:
        d5.append(q_)
brief("C.ClickBench tasks whose DuckDB/DataFusion digest differs (brief: 5; 5 at 1e-4 tolerance)", 5, len(d5))
print(f"   {len(notes)} brief values differ from the JSON (listed at the end); {n_pass - n_before} re-checked here reproduce")

# =============================================================================
# D. Paper macros
# =============================================================================
print("D. Paper macros")
main_src = (PAPER / "main.tex").read_text()
num_src = (PAPER / "generated" / "numbers.tex").read_text()
mac = {}
for m in re.finditer(r"\\expandafter\\def\\csname atn@(.+?)\\endcsname\{(.*)\}\s*$", num_src, re.M):
    mac[m.group(1)] = m.group(2)
used = set(re.findall(r"\\N\{([^}]+)\}", re.sub(r"(?m)^%.*$", "", main_src)))
ok(len(mac) > 1000, "D.numbers.tex parsed", str(len(mac)))
missing = sorted(k for k in used if k not in mac)
ok(not missing, "D.every \\N{key} used in main.tex is defined", str(missing[:8]))

exp: dict[str, str] = {}


def put(key: str, val) -> None:
    assert key not in exp, key
    exp[key] = str(val)


def refdig(t):
    return GT["tasks"][t["id"]]["digest"] if t["reference_source"] == "independent_oracle" else t["engines"]["duckdb_pypi"]["digest"]


put("cfg.threads", AT["threads"])
put("cfg.timeout", AT["timeout_s"])
put("cfg.membytes", f_i(AT["mem_limit_bytes"]))
put("cfg.memgib", AT["mem_limit_bytes"] // 2 ** 30)
put("n.total", len(TASKS))
for t in TASKS:
    s_ = sid(t["id"])
    put(f"rows.{s_}", f_i(refdig(t)["row_count"]))
    for e in ENG:
        put(f"ms.{s_}.{EK[e]}", cell(t["engines"][e]))
for g, ts in GROUPS.items():
    gk = GK[g]
    put(f"n.{gk}", len(ts))
    for e in ENG:
        ek = EK[e]
        stc = Counter(t["engines"][e]["status"] for t in ts)
        okv = [t["engines"][e]["hot_ms"] for t in ts if t["engines"][e]["status"] == "OK"]
        pen = [t["engines"][e]["hot_ms"] if t["engines"][e]["status"] == "OK" else PENALTY for t in ts
               if t["engines"][e]["status"] != "UNSUPPORTED"]
        put(f"ok.{gk}.{ek}", stc.get("OK", 0))
        put(f"to.{gk}.{ek}", stc.get("TIMEOUT", 0))
        put(f"oom.{gk}.{ek}", stc.get("OOM", 0))
        put(f"uns.{gk}.{ek}", stc.get("UNSUPPORTED", 0))
        put(f"fail.{gk}.{ek}", stc.get("TIMEOUT", 0) + stc.get("OOM", 0))
        put(f"gm.{gk}.{ek}", f_ms(round(gmean(okv), 2)))
        put(f"pen.{gk}.{ek}", f_ms(round(gmean(pen), 2)))
        put(f"penn.{gk}.{ek}", len(pen))
    com = [t for t in ts if all(t["engines"][e]["status"] == "OK" for e in ENG)]
    put(f"common.{gk}.n", len(com))
    for e in ENG:
        put(f"common.{gk}.{EK[e]}.gm", f_ms(round(gmean([t["engines"][e]["hot_ms"] for t in com]), 2)))
    wc = Counter(fastest(t) for t in ts)
    for e in ENG:
        put(f"win.{gk}.{EK[e]}", wc.get(e, 0))
    put(f"win.{gk}.none", wc.get(None, 0))
wc = Counter(fastest(t) for t in TASKS)
for e in ENG:
    put(f"win.all.{EK[e]}", wc.get(e, 0))
put("win.all.none", wc.get(None, 0))
put("common.all.n", sum(1 for t in TASKS if all(t["engines"][e]["status"] == "OK" for e in ENG)))
put("core.allfail", len(zero_tasks))
put("core.allfail.pct", f"{100 * len(zero_tasks) / len(C):.0f}")
put("core.anyfail", sum(1 for t in C if any(t["engines"][e]["status"] != "OK" for e in ENG)))
put("core.anyfail.tofail", sum(1 for t in C if any(t["engines"][e]["status"] in ("TIMEOUT", "OOM") for e in ENG)))
comc = [t for t in C if all(t["engines"][e]["status"] == "OK" for e in ENG)]
spr = sorted((max(t["engines"][e]["hot_ms"] for e in ENG) / min(t["engines"][e]["hot_ms"] for e in ENG), sid(t["id"])) for t in comc)
put("core.spread.med", f_x(med([a for a, _ in spr])))
put("core.spread.max", f_x(spr[-1][0]))
put("core.spread.maxtask", spr[-1][1])
put("core.spread.min", f_x(spr[0][0]))
put("core.spread.mintask", spr[0][1])
put("core.spread.ge10", sum(1 for a, _ in spr if a >= 10))
for e in ENG:
    v = [t["engines"][e]["vmhwm_mb"] for t in C if t["engines"][e]["status"] == "OK"]
    put(f"core.{EK[e]}.rssgm", f"{gmean(v):,.0f}")
    put(f"core.{EK[e]}.rssmax", f"{max(v):,.0f}")
put("parity.cells", len(TASKS) * len(ENG))
put("parity.completed", n_done)
put("parity.exact", n_exact)
put("parity.mismatch", n_done - n_exact)
for code, key in (("TIMEOUT", "to"), ("OOM", "oom"), ("UNSUPPORTED", "uns")):
    put(f"parity.{key}", sum(1 for t in TASKS for e in ENG if t["engines"][e]["status"] == code))
put("audit.viaduckdb", sum(1 for t in TASKS if t["reference_source"] == "duckdb_pypi"))
put("audit.viaoracle", sum(1 for t in TASKS if t["reference_source"] == "independent_oracle"))
put("audit.unverified", sum(1 for t in TASKS if not t["reference_exact_row_hash"]))
for cl in sorted({t["class"] for t in C}):
    ts = [t for t in C if t["class"] == cl]
    put(f"class.{cl[0]}.n", len(ts))
    put(f"class.{cl[0]}.allfail", sum(1 for t in ts if fastest(t) is None))
    for e in ENG:
        okv = [t["engines"][e]["hot_ms"] for t in ts if t["engines"][e]["status"] == "OK"]
        put(f"class.{cl[0]}.{EK[e]}.gm", f_ms(round(gmean(okv), 2)) if okv else "--")
        put(f"class.{cl[0]}.{EK[e]}.ok", len(okv))
rp = []
for e in ENG:
    a, b_ = ms_("C7_03", e), ms_("ROB6", e)
    rp.append(100 * abs(b_ - a) / a)
    put(f"rep.{EK[e]}.pct", f"{rp[-1]:.1f}")
put("rep.max.pct", f"{max(rp):.1f}")
for s_ in ("C3_01", "C3_02", "C3_03", "ROB3", "NC08", "NC09", "C6_01", "ROB1"):
    put(f"ans.{s_}", f_i(float(refdig(T[s_])["sample"][0][0])))
put("ans.NC08.pct", f"{100 * float(refdig(T['NC08'])['sample'][0][0]) / 5000:.1f}")
put("ans.NC09.pct", f"{100 * float(refdig(T['NC09'])['sample'][0][0]) / 4000000:.1f}")
put("gt.n", len(GT["tasks"]))
for tid, o in GT["tasks"].items():
    put(f"gt.{sid(tid)}.ms", f_ms(o["elapsed_ms"]))
    put(f"gt.{sid(tid)}.hash", o["exact_row_hash"][:12])
put("gt.min.ms", f_ms(gts[0]))
put("gt.max.s", f"{gts[-1] / 1000:.1f}")
put("gt.sub1s", sum(1 for v in gts if v < 1000))

# Track 1
put("p1.timeout", PS["timeout_s"])
tot1 = 0
for su, sk in (("tpch", "tpch"), ("clickbench", "cb")):
    d, f, c = P1[(su, "duckdb_pypi")], P1[(su, "datafusion")], P1[(su, "chmt")]
    n = len(d)
    tot1 += n
    put(f"p1.{sk}.n", n)
    for ek, rows_, ram in (("duck", d, PV["suites"][su]["duckdb_pypi"]["vmhwm_mb"]), ("df", f, PV["suites"][su]["datafusion"]["vmhwm_mb"]),
                           ("ch", c, CM["suites"][su]["vmhwm_mb"])):
        put(f"p1.{sk}.{ek}.gm", f_ms(round(gmean([x["hot_ms"] for x in rows_.values()]), 2)))
        put(f"p1.{sk}.{ek}.sum", f_ms(round(sum(x["hot_ms"] for x in rows_.values()), 2)))
        put(f"p1.{sk}.{ek}.ram", f"{ram:,.0f}")
        put(f"p1.{sk}.{ek}.ok", sum(1 for x in rows_.values() if x["status"] == "OK"))
    put(f"p1.{sk}.ch.load", f"{CM['suites'][su]['load_ms'] / 1000:.1f}")
    dg = round(gmean([x["hot_ms"] for x in d.values()]), 2)
    put(f"p1x.{sk}.ch", f_x(round(gmean([x["hot_ms"] for x in c.values()]), 2) / dg))
    put(f"p1x.{sk}.df", f_x(round(gmean([x["hot_ms"] for x in f.values()]), 2) / dg))
    wn = Counter()
    for q_ in d:
        lat = {"duck": d[q_]["hot_ms"], "ch": c[q_]["hot_ms"], "df": f[q_]["hot_ms"]}
        wn[min(lat, key=lat.get)] += 1
    for ek in ("duck", "ch", "df"):
        put(f"p1.{sk}.{ek}.win", wn.get(ek, 0))
    d9, d4 = [], []
    for q_ in d:
        a, b_ = d[q_]["digest"], f[q_]["digest"]
        rel = abs(a["num_sum"] - b_["num_sum"]) / max(1.0, abs(a["num_sum"]))
        if a["row_count"] != b_["row_count"] or rel > 1e-9:
            d9.append(q_)
        if a["row_count"] != b_["row_count"] or rel > 1e-4:
            d4.append(q_)
    put(f"p1.{sk}.df.agree", n - len(d9))
    put(f"p1.{sk}.df.ndiff", len(d9))
    put(f"p1.{sk}.df.diff", ", ".join(d9) or "none")
    put(f"p1.{sk}.df.ndiff4", len(d4))
    put(f"p1.{sk}.df.diff4", ", ".join(d4) or "none")
    put(f"p1.{sk}.df.nsmall", len(d9) - len(d4))
    put(f"p1.{sk}.df.small", ", ".join(q_ for q_ in d9 if q_ not in d4) or "none")
    bad = [(q_, c[q_]["row_count"], d[q_]["digest"]["row_count"]) for q_ in d if c[q_]["row_count"] != d[q_]["digest"]["row_count"]]
    put(f"p1.{sk}.ch.rowmatch", n - len(bad))
    put(f"p1.{sk}.ch.rowdiff", "; ".join(f"{q_}: {x} vs {y}" for q_, x, y in bad) or "none")
put("p1.n", tot1)
put("n.grand", tot1 + len(TASKS))

# Coverage audit
CORP = ["public_bi", "clickbench", "tpch", "tpcds", "job_imdb", "sqlstorm"]
put("freq.total", f_i(sum(FQ["corpora"][c]["total_queries"] for c in CORP)))
put("freq.parsed", f_i(sum(FQ["corpora"][c]["parsed_ok"] for c in CORP)))
put("freq.parsed.human", f_i(sum(FQ["corpora"][c]["parsed_ok"] for c in CORP[:5])))
put("freq.ncorpora", len(FQ["corpora"]))
eq("D.pooled n == sum of parsed", sum(FQ["corpora"][c]["parsed_ok"] for c in CORP), FQ["pooled_all_6_n"])
for c in CORP:
    put(f"freq.{c}.total", f_i(FQ["corpora"][c]["total_queries"]))
    put(f"freq.{c}.parsed", f_i(FQ["corpora"][c]["parsed_ok"]))
for k_ in OFF + ["op_agg_any", "op_filter_where", "op_group_by", "op_join_equi", "op_order_by", "op_topk_order_limit"]:
    m5 = round(sum(FQ["corpora"][c]["pcts"].get(k_, 0.0) for c in CORP[:5]) / 5, 2)
    eq(f"D.macro_human_5 recomputed[{k_}]", m5, FQ["macro_human_5"].get(k_, 0.0), 1e-9)
    put(f"freq.{k_}.macro5", f"{m5:.1f}")
    for c in CORP:
        cnt = FQ["corpora"][c]["counts"].get(k_, 0)
        pct = round(100 * cnt / FQ["corpora"][c]["parsed_ok"], 2)
        eq(f"D.pct recomputed[{k_},{c}]", pct, FQ["corpora"][c]["pcts"].get(k_, 0.0), 1e-9)
        put(f"freq.{k_}.{c}", f"{pct:.1f}")
        put(f"freq.{k_}.{c}.count", f_i(cnt))
put("freq.offroad.n", len(OFF))
put("freq.offroad.zero5", sum(1 for k_ in OFF if all(FQ["corpora"][c]["counts"].get(k_, 0) == 0 for c in CORP[:5])))
put("freq.offroad.zeroall", sum(1 for k_ in OFF if all(FQ["corpora"][c]["counts"].get(k_, 0) == 0 for c in CORP)))
for kind in ("provisioned", "serverless"):
    r = RS[kind]
    ss = r["select_stats"]
    sel = [x for x in r["query_types"] if x[0] == "select"][0]
    eq(f"D.redset select pct recomputed[{kind}]", round(100 * sel[1] / r["n_total"], 2), sel[2], 0.006)
    eq(f"D.redset n_sel[{kind}]", sel[1], ss["n_sel"])
    put(f"redset.{kind}.n", f_i(r["n_total"]))
    put(f"redset.{kind}.selpct", f"{sel[2]:.1f}")
    put(f"redset.{kind}.nsel", f_i(ss["n_sel"]))
    put(f"redset.{kind}.agg", f"{ss['pct_has_agg']:.1f}")
    put(f"redset.{kind}.join", f"{ss['pct_has_join']:.1f}")
    put(f"redset.{kind}.join3", f"{ss['pct_joins_3plus']:.1f}")
    put(f"redset.{kind}.p50", f"{ss['p50_ms']:,.0f}")
    put(f"redset.{kind}.p95s", f"{ss['p95_ms'] / 1000:.2f}")
    put(f"redset.{kind}.p99s", f"{ss['p99_ms'] / 1000:.2f}")
put("redset.n", f_i(RS["provisioned"]["n_total"] + RS["serverless"]["n_total"]))

# Sweeps (three incumbents)
ok(all(e in SW["engines"] for e in SWENG), "D.three incumbents present in the sweep file")
sw = [t for t in SW["tasks"] if t["group"].startswith("sweep_")]
put("sw.points", len(sw))
put("sw.curves", len({t["group"] for t in sw}))
for t in sw:
    for e in SWENG:
        r = t["engines"][e]
        put(f"sw.{t['id'].replace('SWEEP_', '')}.{EK[e]}", f_ms(r["hot_ms"]) if r["status"] == "OK" else ABBR[r["status"]])
put("sw.skipped", sum(1 for t in sw for e in SWENG if t["engines"][e].get("skipped_monotonic")))
put("sw.cells", len(sw) * len(SWENG))
for g, k_ in (("sweep_c6", "c6"), ("sweep_blast", "blast"), ("sweep_funnel3", "funnel"), ("sweep_cube8d", "cube"), ("sweep_fuzzy_url", "fuzzy")):
    for e in SWENG:
        pts = sorted((t["x_val"], t["engines"][e]["hot_ms"]) for t in sw if t["group"] == g and t["engines"][e]["status"] == "OK")
        put(f"sw.{k_}.{EK[e]}.growth", f_x(pts[-1][1] / pts[0][1]))
        put(f"sw.{k_}.{EK[e]}.lastok", f_i(pts[-1][0]))

# Workarounds
put("wa.n", len(W))
put("wa.ok", st["OK"])
put("wa.to", st["TIMEOUT"])
put("wa.uns", st["UNSUPPORTED"])
put("wa.exact", ps["EXACT"])
put("wa.div", ps["EXPECTED_SEMANTIC_DIVERGENCE"])
put("wa.proxy", ps["APPROXIMATE_PROXY"])
put("wa.unexpected", unexpected)
put("wa.tasks", len({w["task_id"] for w in W}))
put("wa.classes", len({w["cliff_class"] for w in W}))
put("wa.threads", WA["threads"])
put("wa.timeout", WA["timeout_s"])
fig3 = re.search(r"FIG3_ROWS = \[(.*?)\n\]", (PAPER / "scripts" / "atdata.py").read_text(), re.S).group(1)
fig3_ids = re.findall(r'\("([A-Z0-9_]+__[a-z0-9_A-Z]+)",', fig3)
ok(all(i in WID and WID[i]["parity_status"] == "EXACT" for i in fig3_ids), "D.every Figure 3 row is an exact workaround")
eq("D.Figure 3 covers all eight classes", len({WID[i]["cliff_class"] for i in fig3_ids}), 8)
put("fig3.rows", len(fig3_ids))
for p_, v in WA["packages"].items():
    put(f"pkg.{p_}", v)
RUNENG = {"duckdb_sql": "duckdb_pypi", "chdb_sql": "chdb", "datafusion_sql": "datafusion"}


def bestflat(w):
    v = [x for e, x in w["incumbent_flat_sql_ms"].items() if e in ENG and isinstance(x, (int, float))]
    return min(v) if v else None


def wk(i):
    return i.replace("__", ".")


for w in W:
    k_ = wk(w["workaround_id"])
    put(f"wa.{k_}.locflat", w["loc_flat_sql"])
    put(f"wa.{k_}.status", "OK" if w["status"] == "OK" else ABBR[w["status"]])
    if w["status"] != "OK":
        continue
    put(f"wa.{k_}.exp", f_ms(w["export_ingest_ms"]))
    put(f"wa.{k_}.cmp", f_ms(w["compute_ms"]))
    put(f"wa.{k_}.tot", f_ms(w["total_ms"]))
    put(f"wa.{k_}.tots", f"{w['total_ms'] / 1000:.2f}")
    put(f"wa.{k_}.loc", w["loc_workaround"])
    put(f"wa.{k_}.locx", f_x(w["loc_workaround"] / w["loc_flat_sql"]))
    if w["export_ingest_ms"] > 0:
        put(f"wa.{k_}.share", f"{100 * w['export_ingest_ms'] / w['total_ms']:.1f}")
    bf = bestflat(w)
    if bf is not None:
        put(f"wa.{k_}.bestflat", f_ms(bf))
        if w["compute_ms"] < bf:
            put(f"wa.{k_}.xcmp", f_x(bf / w["compute_ms"]))
        if w["total_ms"] <= bf:
            put(f"wa.{k_}.x", f_x(bf / w["total_ms"]))
        else:
            put(f"wa.{k_}.slow", f_x(w["total_ms"] / bf))
    if w["runner"] in RUNENG:
        sf = w["incumbent_flat_sql_ms"][RUNENG[w["runner"]]]
        if isinstance(sf, (int, float)):
            put(f"wa.{k_}.selfflat", f_ms(sf))
            if w["compute_ms"] <= sf:
                put(f"wa.{k_}.xself", f_x(sf / w["compute_ms"]))
            else:
                put(f"wa.{k_}.slowself", f_x(w["compute_ms"] / sf))
        elif "factorized_cte" in w["workaround_id"] or "apriori" in w["workaround_id"]:
            put(f"wa.{k_}.xlower", f_x(PENALTY / w["compute_ms"]))
    if "extra_config" in w:
        cfg = w["extra_config"]
        put(f"wa.{k_}.width", f_i(cfg.get("bucket_width", cfg.get("grid_width"))))
STRAT = {"manual_sql_rewrite": "S1", "graph_db_kuzu": "S2", "graph_lib_igraph_scipy": "S3",
         "python_export_numpy_funnel": "S3", "python_export_numpy_sweep": "S3", "python_export_rapidfuzz": "S3",
         "dialect_windowfunnel": "S4", "proxy_approx_analysis": "S4"}
eq("D.strategy map covers all categories", sorted(STRAT), sorted(CATS))


def roll(key, ws):
    stc = Counter(w["status"] for w in ws)
    psc = Counter(w["parity_status"] for w in ws)
    put(f"{key}.n", len(ws))
    put(f"{key}.ok", stc.get("OK", 0))
    put(f"{key}.to", stc.get("TIMEOUT", 0))
    put(f"{key}.uns", stc.get("UNSUPPORTED", 0))
    put(f"{key}.exact", psc.get("EXACT", 0))
    put(f"{key}.div", psc.get("EXPECTED_SEMANTIC_DIVERGENCE", 0))
    put(f"{key}.proxy", psc.get("APPROXIMATE_PROXY", 0))
    lf = sum(w["loc_flat_sql"] for w in ws if w["status"] == "OK")
    lw = sum(w["loc_workaround"] for w in ws if w["status"] == "OK")
    put(f"{key}.locflat", f_i(lf))
    put(f"{key}.locwa", f_i(lw))
    put(f"{key}.locx", f"{lw / lf:.2f}")
    fa = sl = on = 0
    for w in ws:
        if w["parity_status"] != "EXACT":
            continue
        bf = bestflat(w)
        if bf is None:
            on += 1
        elif w["total_ms"] < bf:
            fa += 1
        else:
            sl += 1
    put(f"{key}.faster", fa)
    put(f"{key}.slower", sl)
    put(f"{key}.only", on)


for c in CATS:
    roll(f"cat.{c}", [w for w in W if w["workaround_category"] == c])
for s_ in ("S1", "S2", "S3", "S4"):
    roll(f"st.{s_}", [w for w in W if STRAT[w["workaround_category"]] == s_])
roll("wa.all", W)
EXP_ = [w for w in W if w["status"] == "OK" and w["export_ingest_ms"] > 0]
sh = lambda w: 100 * w["export_ingest_ms"] / w["total_ms"]  # noqa: E731
LIGHT = 10.0
lt, hv = [w for w in EXP_ if w["compute_ms"] < LIGHT], [w for w in EXP_ if w["compute_ms"] >= LIGHT]
put("tax.n", len(EXP_))
put("tax.min", f"{min(map(sh, EXP_)):.1f}")
put("tax.max", f"{max(map(sh, EXP_)):.1f}")
put("tax.med", f"{med(list(map(sh, EXP_))):.1f}")
put("tax.lightms", f"{LIGHT:.0f}")
put("tax.light.n", len(lt))
put("tax.light.min", f"{min(map(sh, lt)):.1f}")
put("tax.light.max", f"{max(map(sh, lt)):.1f}")
put("tax.light.med", f"{med(list(map(sh, lt))):.1f}")
put("tax.light.ge95", sum(1 for w in lt if sh(w) >= 95))
put("tax.heavy.n", len(hv))
put("tax.heavy.max", f"{max(map(sh, hv)):.1f}")
put("tax.heavy.med", f"{med(list(map(sh, hv))):.1f}")
ex = sorted(w["export_ingest_ms"] for w in EXP_)
put("tax.exp.min", f_ms(ex[0]))
put("tax.exp.max", f_ms(ex[-1]))
put("tax.exp.med", f_ms(med(ex)))
zb = {}
for t in zero_tasks:
    cands = [w for w in W if w["task_id"] == t["id"] and w["parity_status"] == "EXACT"]
    zb[sid(t["id"])] = min(cands, key=lambda w: w["total_ms"]) if cands else None
    put(f"zero.{sid(t['id'])}.nwa", len(cands))
put("zero.solved", sum(1 for v in zb.values() if v))
put("zero.unsolved", ", ".join(k_ for k_, v in zb.items() if not v) or "none")
put("zero.nunsolved", sum(1 for v in zb.values() if not v))
put("zero.oraclefaster", sum(1 for k_, v in zb.items() if v and GT["tasks"][v["task_id"]]["elapsed_ms"] < v["total_ms"]))
put("zero.best.min", f_ms(min(v["total_ms"] for v in zb.values() if v)))
put("zero.best.max", f_ms(max(v["total_ms"] for v in zb.values() if v)))
for s_ in ("C8_05", "NC09"):
    d_, n_ = WID[f"{s_}__rapidfuzz_dedup"], WID[f"{s_}__rapidfuzz_naive_nodedup"]
    ok(d_["exact_row_hash"] == n_["exact_row_hash"], f"D.dedup and no-dedup return the same hash[{s_}]")
    put(f"rf.{s_}.penalty", f_x(n_["total_ms"] / d_["total_ms"]))
    put(f"rf.{s_}.cmp.penalty", f_x(n_["compute_ms"] / d_["compute_ms"]))
    put(f"rf.{s_}.ua", f_i(d_["extra_metrics"]["unique_strings_a"]))
    put(f"rf.{s_}.ub", f_i(d_["extra_metrics"]["unique_strings_b"]))
    put(f"rf.{s_}.raw", f_i(d_["extra_metrics"]["raw_rows_a"]))
put("rf.core.min.s", f"{min(rf5) / 1000:.2f}")
put("rf.core.max.s", f"{max(rf5) / 1000:.2f}")
for s_ in ("NC01", "NC09"):
    put(f"rf.{s_}.u", f_i(WID[f"{s_}__rapidfuzz_dedup"]["extra_metrics"]["unique_strings_a"]))
for w in W:
    if w.get("is_proxy"):
        s_, m = sid(w["task_id"]), w["extra_metrics"]
        eq(f"D.proxy recall recomputed[{s_}]", round(100 * m["zscore_proxy_recovered"] / m["true_skyline_size_K"], 2), m["zscore_recall_pct"], 1e-9)
        eq(f"D.proxy min-max recall recomputed[{s_}]", round(100 * m["minmax_proxy_recovered"] / m["true_skyline_size_K"], 2), m["minmax_recall_pct"], 1e-9)
        eq(f"D.proxy missed + recovered = K[{s_}]", m["zscore_proxy_recovered"] + m["zscore_proxy_missed_pareto"], m["true_skyline_size_K"])
        put(f"px.{s_}.K", f_i(m["true_skyline_size_K"]))
        put(f"px.{s_}.zrec", f"{m['zscore_recall_pct']:.1f}")
        put(f"px.{s_}.zloss", f"{100 - m['zscore_recall_pct']:.1f}")
        put(f"px.{s_}.zmiss", f_i(m["zscore_proxy_missed_pareto"]))
        put(f"px.{s_}.zfp", f_i(m["zscore_proxy_false_positives_dominated"]))
        put(f"px.{s_}.mmrec", f"{m['minmax_recall_pct']:.1f}")
        put(f"px.{s_}.mmloss", f"{100 - m['minmax_recall_pct']:.1f}")
put("px.ms.min", f_ms(min(pxm)))
put("px.ms.max", f_ms(max(pxm)))
for w in W:
    if w["workaround_category"] == "dialect_windowfunnel" and "extra_metrics" in w:
        k_, m = wk(w["workaround_id"]), w["extra_metrics"]
        eq(f"D.windowFunnel rel diff recomputed[{k_}]", round(100 * (m["got_scalar"] - m["ref_scalar"]) / m["ref_scalar"], 2), m["rel_diff_pct"], 1e-9)
        eq(f"D.windowFunnel returned == digest[{k_}]", float(w["digest"]["sample"][0][0]), m["got_scalar"])
        eq(f"D.windowFunnel reference == task answer[{k_}]", float(refdig(T[sid(w['task_id'])])["sample"][0][0]), m["ref_scalar"])
        put(f"wf.{k_}.got", f_i(m["got_scalar"]))
        put(f"wf.{k_}.ref", f_i(m["ref_scalar"]))
        put(f"wf.{k_}.rel", ("$+$" if m["rel_diff_pct"] >= 0 else "$-$") + f"{abs(m['rel_diff_pct']):.1f}")
        put(f"wf.{k_}.absrel", f"{abs(m['rel_diff_pct']):.1f}")
        put(f"wf.{k_}.factor", f"{m['got_scalar'] / m['ref_scalar']:.2f}")
put("grid.ROB1.degrade", f_x(g2["compute_ms"] / g1["compute_ms"]))
put("c7.C7_03.x.min", f_x(min(c703)))
put("c7.C7_03.x.max", f_x(max(c703)))
put("apriori.x.min", f_x(apx[0]))
put("apriori.x.max", f_x(apx[-1]))
apl = sorted(WID[f"{s_}__apriori_sql_duckdb"]["loc_workaround"] for s_ in ("C4_01", "C4_02", "ROB5"))
put("apriori.loc.min", apl[0])
put("apriori.loc.max", apl[-1])


def norm(v: str) -> str:
    return v.replace("\\_", "_").replace("\\%", "%")


n_cmp = 0
for k_, v in mac.items():
    if k_ in exp:
        n_cmp += 1
        eq(f"D.macro[{k_}]", norm(v), norm(exp[k_]))
unchecked_used = sorted(k_ for k_ in used if k_ not in exp)
ok(not unchecked_used, "D.every macro used in main.tex is independently re-derived", str(unchecked_used[:8]))
unchecked_all = sorted(k_ for k_ in mac if k_ not in exp)
ok(not unchecked_all, "D.every macro defined in numbers.tex is independently re-derived", str(unchecked_all[:8]))
extra = sorted(k_ for k_ in exp if k_ not in mac)
ok(not extra, "D.no re-derived key is missing from numbers.tex", str(extra[:8]))
print(f"   macros defined: {len(mac)}; used in main.tex: {len(used)}; re-derived and compared: {n_cmp}")

# =============================================================================
# E. Generated tables: every decimal token traces to a JSON-derived value
# =============================================================================
print("E. Generated tables")
universe = set(norm(v) for v in exp.values())
for c in CORP:
    universe.add(f"{FQ['corpora'][c]['avg_joins']:.2f}")
for w in W:
    for key in ("export_ingest_ms", "compute_ms", "total_ms"):
        if isinstance(w.get(key), (int, float)):
            universe.add(f_ms(w[key]))
    for v in w["incumbent_flat_sql_ms"].values():
        if isinstance(v, (int, float)):
            universe.add(f_ms(v))
    if w["runner"] in RUNENG and isinstance(w["incumbent_flat_sql_ms"][RUNENG[w["runner"]]], (int, float)):
        sf = w["incumbent_flat_sql_ms"][RUNENG[w["runner"]]]
        universe.add(f_x(PENALTY / sf))
        if w["status"] == "OK":
            universe.add(f_x(max(sf, w["compute_ms"]) / min(sf, w["compute_ms"])))
NUM = re.compile(r"(?<![A-Za-z\\{_\d.,])\d[\d,]*\.\d+(?![\d])")
n_tok = 0
tabs = sorted((PAPER / "generated").glob("tab_*.tex"))
eq("E.number of generated tables", len(tabs), 13)
for f in tabs:
    body = f.read_text()
    body = re.sub(r"p\{[\d.]+cm\}", "", body)
    for tok in NUM.findall(body):
        n_tok += 1
        ok(tok in universe, f"E.table_token[{f.name}]", tok)
# Row-level checks on the two appendix task tables: every latency cell equals the JSON cell.
for name, tasks in (("tab_app_core.tex", C), ("tab_app_other.tex", [t for t in TASKS if t["track"] != "core"])):
    body = (PAPER / "generated" / name).read_text()
    for t in tasks:
        row = next((ln for ln in body.splitlines() if ln.startswith(sid(t["id"]).replace("_", "\\_") + " &")), None)
        ok(row is not None, f"E.row present[{name},{t['id']}]")
        if row:
            got = [re.sub(r"\\textbf\{(.*)\}", r"\1", c_.strip()) for c_ in row.rstrip("\\ ").split("&")][-4:-1]
            eq(f"E.row cells[{name},{t['id']}]", got, [cell(t["engines"][e]) for e in ENG])
body = (PAPER / "generated" / "tab_app_wa.tex").read_text()
eq("E.workaround appendix rows", sum(1 for ln in body.splitlines() if re.search(r"& S[1-4] &", ln)), 63)
print(f"   {n_tok} decimal tokens in generated tables" + (", all traced" if not any(x.startswith("E.") for x in fails) else ", NOT all traced"))

# =============================================================================
# F. Literal decimals typed in main.tex
# =============================================================================
print("F. Literal decimals in main.tex")
ALLOW = {"26.11": "ClickHouse version embedded in chDB (not stored in the result files)",
         "0.0": "zero share of statements", "1.1": "threshold stated in the two-node limitation"}
body = re.sub(r"(?m)^%.*$", "", main_src)
lits = re.findall(r"(?<![A-Za-z\\{_\d.])\d+(?:\.\d+)+(?![\d])", body)
bad = sorted({x for x in lits if x not in ALLOW})
ok(not bad, "F.literal decimals outside the allow-list", str(bad))
print(f"   {len(lits)} literal decimals, all on the allow-list: {not bad}")
eq("F.chDB docstring names ClickHouse 26.11", "ClickHouse 26.11" in (B / "bench_chdb_mergetree_paved.py").read_text(), True)

# =============================================================================
# G. Statements of order made in the prose
# =============================================================================
print("G. Order statements in the prose")
cg = {e: SUM["core"]["engines"][e] for e in ENG}
ok(cg["datafusion"]["geomean_completed_ms"] < cg["chdb"]["geomean_completed_ms"]
   and cg["datafusion"]["geomean_timeout_oom_penalized_ms"] < cg["chdb"]["geomean_timeout_oom_penalized_ms"]
   and float(exp["common.core.df.gm"].replace(",", "")) < float(exp["common.core.ch.gm"].replace(",", "")),
   "G.DataFusion ahead of ClickHouse on all three core measures")
ok(int(exp["win.core.ch"]) == min(int(exp[f"win.core.{k_}"]) for k_ in ("duck", "ch", "df")), "G.ClickHouse has the fewest core wins")
ok(int(exp["win.all.duck"]) > int(exp["win.all.df"]) > int(exp["win.all.ch"]), "G.overall win order DuckDB > DataFusion > ClickHouse")
for su in ("tpch", "clickbench"):
    g_ = {e: PS["suites"][su]["engines"][e]["geomean_completed_ms"] for e in ("duckdb_pypi", "datafusion")}
    cgm_ = gmean([x["hot_ms"] for x in CM["suites"][su]["queries"]])
    ok(g_["duckdb_pypi"] < cgm_ < g_["datafusion"], f"G.Track 1 order DuckDB < ClickHouse < DataFusion[{su}]")
eq("G.ClickHouse fastest on three of four core funnels", sum(1 for s_ in ("C3_01", "C3_02", "C3_03", "C3_04") if fastest(T[s_]) == "chdb"), 3)
eq("G.only DuckDB completes C4_02", [e for e in ENG if T["C4_02"]["engines"][e]["status"] == "OK"], ["duckdb_pypi"])
eq("G.only DuckDB completes ROB5", [e for e in ENG if T["ROB5"]["engines"][e]["status"] == "OK"], ["duckdb_pypi"])
eq("G.ClickHouse and DataFusion complete the same number of rephrasings", exp["ok.reph.ch"], exp["ok.reph.df"])
eq("G.DataFusion rejects CH02", T["CH02"]["engines"]["datafusion"]["status"], "UNSUPPORTED")
ok("UNION ALL" in T["C2_01"]["engines"]["chdb"]["error"], "G.ClickHouse C2_01 error is the UNION mode of the recursive CTE")
ok("damerau" in T["C8_03"]["engines"]["datafusion"]["error"] and "jaccard" in T["C8_04"]["engines"]["datafusion"]["error"],
   "G.DataFusion lacks the two string functions")


def rng(task, lo, hi):
    v = {e: ms_(task, e) for e in ENG if T[task]["engines"][e]["status"] == "OK"}
    ok(min(v, key=v.get) == lo and max(v, key=v.get) == hi, f"G.range endpoints[{task}]", str(v))


rng("NC01", "datafusion", "chdb")
rng("NC05", "duckdb_pypi", "chdb")
rng("NC09", "datafusion", "duckdb_pypi")
rng("C2_03", "datafusion", "chdb")
rng("C1_01", "datafusion", "duckdb_pypi")
for s_ in ("C1_03", "C1_04", "ROB3", "C5_01", "C5_03"):
    eq(f"G.DuckDB is the fastest flat engine[{s_}]", fastest(T[s_]), "duckdb_pypi")
cte = [WID[f"C7_02__factorized_cte_{x}"]["compute_ms"] for x in ("duckdb", "datafusion", "chdb")]
ok(cte[0] < cte[1] < cte[2], "G.C7_02 rewrite range is DuckDB (min) .. ClickHouse (max)")
ok(WID["ROB3__chdb_windowfunnel_strict_once"]["compute_ms"] < min(ms_("ROB3", e) for e in ENG), "G.windowFunnel faster than every flat ROB3 statement")
for s_ in ("C3_01", "C3_03", "ROB3"):
    ok(WID[f"{s_}__numpy_export"]["total_ms"] > bestflat(WID[f"{s_}__numpy_export"]), f"G.NumPy funnel slower than the fastest flat statement[{s_}]")
ok(all(WID[i]["compute_ms"] > WID[i]["incumbent_flat_sql_ms"]["duckdb_pypi"] for i in WID if "bucket_sql" in i and WID[i]["status"] == "OK"),
   "G.no bucket rewrite of an interval task beats the flat statement in DuckDB")
ok(abs(WID["C2_01__kuzu"]["total_ms"] / ms_("C2_01", "duckdb_pypi") - 1) < 0.1, "G.Kuzu C2_01 is a tie within 10%")
eq("G.C3_02 has no workaround in the suite", sum(1 for w in W if w["task_id"].startswith("C3_02")), 0)
eq("G.weights of the loc lines: RapidFuzz workarounds span 18..45 lines",
   (WID["C8_05__rapidfuzz_naive_nodedup"]["loc_workaround"], WID["C8_04__python_jaccard_prefix"]["loc_workaround"]), (18, 45))
ok(all(w["loc_workaround"] in range(18, 46) for w in W if w["workaround_category"] == "python_export_rapidfuzz"), "G.all fuzzy workarounds within 18..45 lines")
proxy_bad = sorted(sid(w["task_id"]) for w in W if w.get("is_proxy") and w["extra_metrics"]["zscore_recall_pct"] < 100)
eq("G.proxy loses recall on exactly two inputs", proxy_bad, ["C6_01", "ROB4"])
eq("G.Kuzu exact evaluations slower than or equal to the best flat statement", exp["st.S2.slower"], "5")
eq("G.strategy 1 is the in-engine rewrite (21 evaluations, no export)", (exp["st.S1.n"], sum(1 for w in W if STRAT[w["workaround_category"]] == "S1" and w["status"] == "OK" and w["export_ingest_ms"] > 0)), ("21", 0))
eq("G.strategy 3 (libraries): all evaluations exact", exp["st.S3.n"], exp["st.S3.exact"])
# Plain-English names used in the prose for values that the macros carry as artifact IDs.
eq("G.largest engine spread is on the dense interval-overlap join", exp["core.spread.maxtask"], "C5_03")
eq("G.the one zero-finisher query without a workaround is the four-step funnel", exp["zero.unsolved"], "C3_02")
p1x = {k_: float(exp[k_]) for k_ in ("p1x.tpch.ch", "p1x.tpch.df", "p1x.cb.ch", "p1x.cb.df")}
ok(min(p1x, key=p1x.get) == "p1x.cb.ch" and max(p1x, key=p1x.get) == "p1x.tpch.df", "G.paved-road slowdown range is ClickBench/ClickHouse (min) .. TPC-H/DataFusion (max)", str(p1x))
ok(ms_("ROB1", "duckdb_pypi") < ms_("C6_05", "duckdb_pypi") and ms_("ROB1", "chdb") > ms_("C6_05", "chdb"),
   "G.BETWEEN form of the band join is faster in DuckDB and slower in ClickHouse than the ABS form")
ok(ms_("ROB3", "datafusion") > 3 * ms_("C3_03", "datafusion") and abs(ms_("ROB3", "duckdb_pypi") / ms_("C3_03", "duckdb_pypi") - 1) < 0.1,
   "G.total-span funnel: DataFusion much slower, DuckDB unchanged, against the adjacent-step funnel")
eq("G.fastest exact workaround of the fan-out distinct join stays in the engine", zb["C7_02"]["runner"], "duckdb_sql")
eq("G.in-engine rewrites among the zero-finisher queries", sorted(k_ for k_, t_ in ((sid(t["id"]), t) for t in zero_tasks)
   if any(w["task_id"] == t_["id"] and w["workaround_category"] == "manual_sql_rewrite" and w["parity_status"] == "EXACT" for w in W)), ["C7_02"])
ok(all(ms_(s_, "chdb") == min(ms_(s_, e) for e in ENG) for s_ in ("NC02", "NC07")) and fastest(T["NC06"]) == "duckdb_pypi",
   "G.ClickHouse fastest on two low-threshold cube controls, DuckDB on the third")
# The fan-out distinct join of Listing 1: size of the unreduced four-table join, recomputed from
# the table definitions in the benchmark harness (the paper states 576 billion rows).
hsrc = (B / "bench_allterrain_v2_1_audited.py").read_text()
gen = {}
for name in ("dr", "dm", "dl", "dn"):
    m_ = re.search(r"CREATE TABLE %s AS SELECT (.*?) FROM range\((\d+)\)" % name, hsrc)
    gen[name] = (m_.group(1), int(m_.group(2)))
mod = lambda expr, col: int(re.search(r"\(i %% (\d+)\)::BIGINT AS %s\b" % col, expr).group(1))  # noqa: E731
c_n = Counter(i % mod(gen["dn"][0], "k3") for i in range(gen["dn"][1]))
c_l = Counter()
for i in range(gen["dl"][1]):
    c_l[i % mod(gen["dl"][0], "k2")] += c_n[i % mod(gen["dl"][0], "k3")]
c_m = Counter()
for i in range(gen["dm"][1]):
    c_m[i % mod(gen["dm"][0], "k1")] += c_l[i % mod(gen["dm"][0], "k2")]
eq("G.fan-out join size is 576 billion rows", sum(c_m[i % mod(gen["dr"][0], "k1")] for i in range(gen["dr"][1])), 576_000_000_000)
paved_all = [x["hot_ms"] for (su_, e_), rows_ in P1.items() for x in rows_.values()]
ok(len(paved_all) == 3 * 65 and max(paved_all) < 1000.0, "G.every paved-road query completes in under a second in every engine", str(max(paved_all)))
xl = {x: PENALTY / WID[f"C7_02__factorized_cte_{x}"]["compute_ms"] for x in ("duckdb", "chdb", "datafusion")}
ok(min(xl, key=xl.get) == "chdb" and xl["chdb"] > 1000, "G.smallest lower-bound factor of the distinct-join rewrite is ClickHouse's, above 1000x", str(xl))
ok(all(c703_ >= 100 for c703_ in c703), "G.covariance-join rewrite is at least 100x in every engine", str(c703))
chal = [ms_(sid(t["id"]), e) for t in GROUPS["challenge"] for e in ENG if t["engines"][e]["status"] == "OK"]
ok(10.0 <= min(chal) and max(chal) < 1000.0, "G.incumbent-strength queries are answered in tens to hundreds of ms", f"{min(chal)}..{max(chal)}")
count_thr = [sid(t["id"]) for t in C if t["class"].startswith("4_") and re.search(r"HAVING COUNT\(\*\) > \d+", re.search(r'"id": "%s".*?"sql": """(.*?)"""' % t["id"], hsrc, re.S).group(1))]
eq("G.two core cubes have a HAVING count threshold", count_thr, ["C4_01", "C4_02"])
eq("G.fan-out join inputs are 100k, 60k, 40k and 30k rows", [gen[n_][1] for n_ in ("dr", "dm", "dl", "dn")], [100000, 60000, 40000, 30000])
print("   done")

# =============================================================================
# H. Neutrality gate
# =============================================================================
print("H. Neutrality gate")
FORBIDDEN = ["nes" + "sey", "same" + "bin"]
gate_files = [PAPER / "main.tex", PAPER / "references.bib"] + sorted((PAPER / "generated").glob("*.tex")) \
    + sorted((PAPER / "scripts").glob("*.py"))
hits = 0
for f in gate_files:
    low = f.read_text().lower()
    for tok in FORBIDDEN:
        c_ = low.count(tok)
        hits += c_
        ok(c_ == 0, f"H.neutrality[{f.name}]", f"{c_} occurrence(s) of a forbidden token")
pdf = PAPER / "main.pdf"
if pdf.exists() and shutil.which("pdftotext"):
    txt = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True, text=True).stdout.lower()
    for tok in FORBIDDEN:
        hits += txt.count(tok)
        ok(txt.count(tok) == 0, "H.neutrality[main.pdf text]", "forbidden token in the PDF")
    for f in sorted((PAPER / "figures").glob("*.pdf")):
        ftxt = subprocess.run(["pdftotext", str(f), "-"], capture_output=True, text=True).stdout.lower()
        ok(all(tok not in ftxt for tok in FORBIDDEN), f"H.neutrality[{f.name} text]")
print(f"   {len(gate_files)} source files scanned, {hits} forbidden occurrences")

# =============================================================================
# I. Build artifacts
# =============================================================================
print("I. Build artifacts")
FIG_NAMES = ("fig1_coverage_gap.pdf", "fig2_incumbent_cliffs.pdf", "fig3_scaling_cliffs.pdf", "fig4_escape_hatches.pdf")
eq("I.exactly the four figures exist", sorted(f.name for f in (PAPER / "figures").glob("*.pdf")), sorted(FIG_NAMES))
for name in FIG_NAMES:
    p_ = PAPER / "figures" / name
    ok(p_.exists() and p_.stat().st_size > 5000, f"I.figure exists[{name}]")
    ok(name in main_src, f"I.figure included in main.tex[{name}]")
ok("Anonymous Author(s)" in main_src, "I.author block is anonymous")
ok("\\documentclass[sigconf,nonacm]{acmart}" in main_src, "I.acmart sigconf,nonacm")
cited = set()
for m in re.finditer(r"\\cite\{([^}]+)\}", main_src):
    cited.update(k_.strip() for k_ in m.group(1).split(","))
bibkeys = set(re.findall(r"(?m)^@\w+\{([^,]+),", (PAPER / "references.bib").read_text()))
ok(cited <= bibkeys, "I.every cited key exists in references.bib", str(sorted(cited - bibkeys)))
log = PAPER / "main.log"
if log.exists():
    L = log.read_text(errors="replace")
    eq("I.LaTeX errors", len(re.findall(r"(?m)^! ", L)), 0)
    eq("I.undefined citations", len(re.findall(r"Citation `[^']+' .* undefined", L)), 0)
    eq("I.undefined references", len(re.findall(r"Reference `[^']+' .* undefined", L)), 0)
    eq("I.missing files", len(re.findall(r"File `[^']+' not found", L)), 0)
    over = [float(x) for x in re.findall(r"Overfull \\hbox \(([\d.]+)pt too wide\)", L)]
    ok(all(x <= 10.0 for x in over), "I.no overfull hbox above 10pt", str(sorted(over, reverse=True)[:5]))
    print(f"   main.log: {len(over)} overfull hbox(es), widest {max(over) if over else 0:.1f}pt")
else:
    notes.append("main.log not found: build checks skipped (run latexmk first)")

# =============================================================================
# J. Prose hygiene gate
# =============================================================================
print("J. Prose hygiene gate")
ID_RE = re.compile(r"\b(C[1-8]_0[1-6]|C[1-8]0[1-6]|ROB[1-6]|NC0[1-9]|NC10|CH0[1-4]|Track\s+2[A-D])\b")
# Internal run labels that must not be visible either (built by concatenation so that this file
# itself passes the neutrality gate H).
LABEL_RE = re.compile("|".join([r"\bjar" + r"vis\b", r"\bv2\.1\b"] + FORBIDDEN), re.I)
n_hyg = 0


def hygiene(label: str, text: str) -> None:
    """Hard-fail on every internal ID or run label visible in `text`."""
    global n_hyg
    n_hyg += 1
    hits_ = sorted(set(m.group(0) for m in ID_RE.finditer(text)) | set(m.group(0) for m in LABEL_RE.finditer(text)))
    ok(not hits_, f"J.hygiene[{label}]", "internal token(s) visible: " + ", ".join(hits_[:12]))


def visible_tex(src: str) -> str:
    """LaTeX source as a reader sees it: comments and macro-key arguments removed."""
    src = re.sub(r"(?<!\\)%.*", "", src)
    src = re.sub(r"\\(?:N|label|ref|pageref|cite|input|includegraphics)\s*(?:\[[^\]]*\])?\{[^}]*\}", " ", src)
    src = re.sub(r"label=\{[^}]*\}", " ", src)
    return src.replace("\\_", "_")


parts = re.split(r"(?m)^\\appendix\b", main_src, maxsplit=1)
ok(len(parts) == 2, "J.main.tex has an \\appendix command")
body_src = parts[0]
hygiene("main.tex before \\appendix", visible_tex(body_src))
ok(re.search(r"\\task\b", re.sub(r"(?<!\\)%.*", "", main_src)) is None, "J.the \\task macro is gone from main.tex")
# The values of the number macros used in the main body are visible text as well.
body_keys = sorted(set(re.findall(r"\\N\{([^}]+)\}", re.sub(r"(?<!\\)%.*", "", body_src))))
for k_ in body_keys:
    if k_ in mac:
        hits_ = ID_RE.findall(norm(mac[k_])) + LABEL_RE.findall(norm(mac[k_]))
        ok(not hits_, f"J.hygiene[value of \\N{{{k_}}} used before \\appendix]", norm(mac[k_]))
n_hyg += 1
main_tabs = [f for f in tabs if not f.name.startswith("tab_app_")]
app_tabs = [f for f in tabs if f.name.startswith("tab_app_")]
eq("J.three appendix tables carry the artifact IDs", sorted(f.name for f in app_tabs), ["tab_app_core.tex", "tab_app_other.tex", "tab_app_wa.tex"])
for f in main_tabs:
    hygiene(f"generated/{f.name}", visible_tex(f.read_text()))
for f in app_tabs:
    ok("Artifact ID &" in f.read_text() and ID_RE.search(visible_tex(f.read_text())) is not None, f"J.appendix table has an Artifact ID column[{f.name}]")
# Every appendix row pairs the artifact ID with the plain-English workload name.
for name in ("tab_app_core.tex", "tab_app_other.tex"):
    rows_ = [ln for ln in (PAPER / "generated" / name).read_text().splitlines() if re.match(r"^(C\d\\_\d\d|CH\d\d|NC\d\d|ROB\d) &", ln)]
    ok(all(len(ln.split("&")[1].strip()) >= 8 and ID_RE.search(ln.split("&")[1].replace("\\_", "_")) is None for ln in rows_),
       f"J.every appendix row has a plain-English workload name[{name}]")
if shutil.which("pdftotext"):
    figs = sorted((PAPER / "figures").glob("fig*.pdf"))
    for f in figs:
        ftxt = subprocess.run(["pdftotext", str(f), "-"], capture_output=True, text=True).stdout
        ok(len(ftxt.strip()) > 50, f"J.figure text extracted[{f.name}]")
        hygiene(f"figures/{f.name}", ftxt)
    aux = PAPER / "main.aux"
    if pdf.exists() and aux.exists():
        app_pages = [int(x) for x in re.findall(r"\\newlabel\{app:[^}]*\}\{\{[^}]*\}\{(\d+)\}", aux.read_text())]
        ok(bool(app_pages), "J.appendix labels found in main.aux")
        if app_pages:
            first_app = min(app_pages)
            ok(first_app > 1, "J.appendix starts after page 1", str(first_app))
            body_txt = subprocess.run(["pdftotext", "-f", "1", "-l", str(first_app - 1), str(pdf), "-"],
                                      capture_output=True, text=True).stdout
            ok(len(body_txt) > 20000, "J.main.pdf body text extracted", str(len(body_txt)))
            hygiene(f"main.pdf pages 1-{first_app - 1} (before the appendix page)", body_txt)
            app_txt = subprocess.run(["pdftotext", "-f", str(first_app), str(pdf), "-"], capture_output=True, text=True).stdout
            ok(all(x in app_txt.replace("_", "_") for x in ("C7_02", "ROB3", "NC08", "CH04")), "J.artifact IDs are printed in the appendix of main.pdf")
            print(f"   main.pdf: appendix starts on page {first_app}; pages 1-{first_app - 1} scanned")
    else:
        ok(False, "J.main.pdf and main.aux exist (run latexmk before this script)")
else:
    ok(False, "J.pdftotext is available (required for the figure and PDF hygiene checks)")
print(f"   {n_hyg} texts scanned ({len(main_tabs)} main-body tables, {len(body_keys)} macro values)")

# =============================================================================
print()
print(f"RESULT: {n_pass} checks passed, {len(fails)} failed, {len(notes)} brief-vs-JSON notes")
for n_ in notes:
    print("  NOTE", n_)
for f in fails[:60]:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
