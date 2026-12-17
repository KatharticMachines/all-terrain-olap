#!/usr/bin/env python3
"""Shared loaders for the All-Terrain OLAP paper scripts.

Every number used by generate_tables.py and generate_figures.py is read from the raw
JSON files below. Nothing is hard-coded. verify_numbers.py does NOT import this module,
so its checks are independent.

Only the three official incumbent engines are ever read from the result files
(allow-list ENGINES below); any other key present in a raw file is ignored.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

PAPER_DIR = Path(__file__).resolve().parents[1]
BENCH = (PAPER_DIR / "data") if (PAPER_DIR / "data").is_dir() else (PAPER_DIR.parent / "benchmarks")
GEN = PAPER_DIR / "generated"
FIG = PAPER_DIR / "figures"

F_AT = BENCH / "allterrain_v2_1_audited_jarvis_results.json"
F_GT = BENCH / "groundtruth_8_timeout_v2_1_jarvis.json"
F_PAVED = BENCH / "paved_road_v2_1_audited_jarvis_results.json"
F_PAVED_SUM = BENCH / "paved_road_v2_1_audited_summary.json"
F_CH_MT = BENCH / "chdb_mergetree_paved_v2_1_jarvis_results.json"
F_WA = BENCH / "specialist_workarounds_v1_jarvis_results.json"
F_FREQ = BENCH / "olap_operator_frequency_audit.json"
F_REDSET = BENCH / "redset_empirical_audit.json"
F_SWEEP = BENCH / "offroad_expansion_and_sweeps_results.json"

# Allow-list: the three official incumbent engines (keys as stored in the off-road result file).
ENGINES = ["duckdb_pypi", "chdb", "datafusion"]
# Keys of the same three engines in the scaling-sweep file.
SWEEP_ENGINES = ["duckdb", "chdb", "datafusion"]
# Short macro/table key per engine.
EKEY = {"duckdb_pypi": "duck", "chdb": "ch", "datafusion": "df", "duckdb": "duck", "chdb_mergetree": "ch"}
ENGINE_LABEL = {
    "duckdb_pypi": "DuckDB",
    "duckdb": "DuckDB",
    "chdb": "ClickHouse",
    "chdb_mergetree": "ClickHouse",
    "datafusion": "DataFusion",
}
# Validated categorical palette (three fixed slots) + second encoding (hatch / marker).
ENGINE_COLOR = {
    "duckdb_pypi": "#1baf7a", "duckdb": "#1baf7a",
    "chdb": "#eda100", "chdb_mergetree": "#eda100",
    "datafusion": "#e87ba4",
}
ENGINE_HATCH = {"duckdb_pypi": "\\\\\\", "duckdb": "\\\\\\", "chdb": "...", "chdb_mergetree": "...", "datafusion": "xxx"}
ENGINE_MARKER = {"duckdb_pypi": "^", "duckdb": "^", "chdb": "D", "chdb_mergetree": "D", "datafusion": "v"}

CLASS_LABEL = {
    "1_Cyclic_Patterns": "Cyclic joins",
    "2_Recursive_ANSI": "Recursive traversal",
    "3_Behavioral_Funnels": "Behavioral funnels",
    "4_ANSI_Cube": "Iceberg cubes",
    "5_Temporal_Overlap": "Interval joins",
    "6_Pareto_Spatial": "Skylines and dominance",
    "7_Factorized_BI": "Fan-out joins",
    "8_Fuzzy_Text": "Fuzzy joins",
}
# Two-line class labels for figure axes.
CLASS_SHORT = {
    "1_Cyclic_Patterns": "Cyclic\njoins",
    "2_Recursive_ANSI": "Recursion",
    "3_Behavioral_Funnels": "Funnels",
    "4_ANSI_Cube": "Iceberg\ncubes",
    "5_Temporal_Overlap": "Interval\njoins",
    "6_Pareto_Spatial": "Skylines",
    "7_Factorized_BI": "Fan-out\njoins",
    "8_Fuzzy_Text": "Fuzzy\njoins",
}
CLASS_ORDER = list(CLASS_LABEL.keys())

# Track groups reported in the paper. The raw file stores the ten controls in two halves;
# the paper reports them as one group ("control_all" in the raw summary block).
GROUPS = ["core", "challenge", "control_all", "robustness"]
GROUP_KEY = {"core": "core", "challenge": "chal", "control_all": "ctrl", "robustness": "reph"}
GROUP_LABEL = {
    "core": "Core off-road",
    "challenge": "Incumbent-strength",
    "control_all": "Negative controls",
    "robustness": "SQL rephrasings",
}
GROUP_SHORT = {
    "core": "Core\noff-road",
    "challenge": "Incumbent\nstrength",
    "control_all": "Negative\ncontrols",
    "robustness": "SQL\nrephrasings",
}


def group_of(task: Dict[str, Any]) -> str:
    return "control_all" if task["track"].startswith("control") else task["track"]


# The four escape-hatch strategies of Section 5, as a partition of the eight raw categories.
# Numbered in the order the paper discusses them.
STRATEGY_OF = {
    "manual_sql_rewrite": "S1",
    "graph_db_kuzu": "S2",
    "graph_lib_igraph_scipy": "S3",
    "python_export_numpy_funnel": "S3",
    "python_export_numpy_sweep": "S3",
    "python_export_rapidfuzz": "S3",
    "dialect_windowfunnel": "S4",
    "proxy_approx_analysis": "S4",
}
STRATEGY_LABEL = {
    "S1": "1. Hand rewrite in the same engine",
    "S2": "2. Dedicated graph DBMS (K\\`uzu)",
    "S3": "3. Export to Python / C++ libraries",
    "S4": "4. Vendor dialect or approximate proxy",
}
STRATEGY_SHORT = {"S1": "Hand rewrite", "S2": "Graph DBMS", "S3": "Libraries", "S4": "Dialect / proxy"}
STRATEGIES = ["S1", "S2", "S3", "S4"]
CATEGORY_LABEL = {
    "manual_sql_rewrite": "Manual SQL rewrite",
    "graph_db_kuzu": "K\\`uzu (Cypher)",
    "graph_lib_igraph_scipy": "SciPy / igraph",
    "python_export_numpy_funnel": "NumPy funnel",
    "python_export_numpy_sweep": "NumPy skyline sweep",
    "python_export_rapidfuzz": "RapidFuzz / prefix filter",
    "dialect_windowfunnel": "\\texttt{windowFunnel}",
    "proxy_approx_analysis": "Weighted-sum proxy",
}
CATEGORY_ORDER = list(CATEGORY_LABEL.keys())
# Engine that executes an in-engine SQL workaround, by runner.
RUNNER_ENGINE = {"duckdb_sql": "duckdb_pypi", "chdb_sql": "chdb", "datafusion_sql": "datafusion"}


def load(path: Path) -> Any:
    with open(path) as f:
        return json.load(f)


def geomean(vals: Sequence[float]) -> Optional[float]:
    pos = [v for v in vals if v is not None and v > 0]
    if not pos:
        return None
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def median(vals: Sequence[float]) -> float:
    s = sorted(vals)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def short_id(task_id: str) -> str:
    """C1_01_Triangle_Epinions -> C1_01 ; NC06_Cube_5D_Thr20 -> NC06 ; ROB1_BandBetween -> ROB1."""
    m = re.match(r"^(C\d_\d\d|CH\d\d|NC\d\d|ROB\d)", task_id)
    return m.group(1) if m else task_id


# Plain-English workload names. The raw artifact IDs (the dictionary keys) appear only in the
# appendix tables; every main-body table, figure and sentence uses these names.
TASK_NAME = {
    "C1_01": "Triangle count",
    "C1_02": "4-cycle count",
    "C1_03": "6-cycle count",
    "C1_04": "7-cycle distinct endpoint pairs",
    "C2_01": "128-seed reachability",
    "C2_02": "5-hop blast radius",
    "C2_03": "4-hop signed shortest path",
    "C3_01": "3-step funnel, path count",
    "C3_02": "4-step funnel, path count",
    "C3_03": "Adjacent-step 3-step funnel",
    "C3_04": "3-step funnel by region",
    "C4_01": "6-column iceberg cube",
    "C4_02": "8-column iceberg cube",
    "C4_03": "Root-cause top-20 cube",
    "C4_04": "Unpruned 5-column cube",
    "C5_01": "Session-overlap join",
    "C5_02": "Keyed session-overlap join",
    "C5_03": "Dense interval-overlap join",
    "C6_01": "2D product skyline",
    "C6_02": "2D user-profile skyline (count)",
    "C6_03": "2D user-profile skyline (rows)",
    "C6_04": "3D product skyline",
    "C6_05": "2D band join, ABS form",
    "C6_06": "3D dominance-pair count",
    "C7_01": "3-table grouped distinct count",
    "C7_02": "4-table fan-out distinct join",
    "C7_03": "3-table covariance join",
    "C8_01": "URL deduplication, Levenshtein",
    "C8_02": "Search-phrase deduplication, Levenshtein",
    "C8_03": "URL deduplication, Damerau--Levenshtein",
    "C8_04": "Search-phrase matching, Jaccard",
    "C8_05": "Phrase cross-match with duplicates",
    "CH01": "Exact sliding median",
    "CH02": "ASOF join",
    "CH03": "JSON unnest-and-join",
    "CH04": "Multi-pattern regex classification",
    "NC01": "Fuzzy join on short strings",
    "NC02": "4-column cube, threshold 1",
    "NC03": "Range filter, high-cardinality key",
    "NC04": "Funnel on a rare event type",
    "NC05": "2-hop blast radius",
    "NC06": "5-column cube, threshold 20",
    "NC07": "6-column cube, threshold 1",
    "NC08": "Straight-line-frontier skyline",
    "NC09": "Fuzzy join, near-identical strings",
    "NC10": "Hot-key funnel",
    "ROB1": "2D band join, BETWEEN form",
    "ROB2": "Time-ordered triangle",
    "ROB3": "Total-span 3-step funnel",
    "ROB4": "Per-category 2D skyline",
    "ROB5": "String-key iceberg cube",
    "ROB6": "3-table covariance join (repeat run)",
}


def task_name(task_id: str) -> str:
    """Plain-English name of a task (LaTeX form)."""
    return TASK_NAME[short_id(task_id)]


def task_name_plain(task_id: str) -> str:
    """Plain-English name of a task for figure text (no LaTeX markup)."""
    return TASK_NAME[short_id(task_id)].replace("--", "\u2013")


# Shorter forms of the workload names for figure row labels (same wording, abbreviated).
TASK_FIG = {
    "C1_04": "7-cycle endpoint pairs",
    "C2_03": "Signed shortest path",
    "C3_01": "3-step funnel paths",
    "C3_03": "Adjacent-step funnel",
    "ROB3": "Total-span funnel",
    "ROB5": "String-key iceberg cube",
    "C5_01": "Session-overlap join",
    "C5_03": "Dense interval overlap",
    "ROB1": "2D band join (BETWEEN)",
    "C7_02": "4-table fan-out distinct",
    "C8_01": "URL dedup, Levenshtein",
    "C8_03": "URL dedup, Damerau\u2013Lev.",
    "C8_04": "Phrase match, Jaccard",
    "C8_05": "Phrase cross-match",
}


def task_fig(task_id: str) -> str:
    """Workload name for a figure label."""
    sid = short_id(task_id)
    return TASK_FIG.get(sid, TASK_NAME[sid].replace("--", "\u2013"))


def tex_id(task_id: str) -> str:
    return short_id(task_id).replace("_", r"\_")


def wa_key(workaround_id: str) -> str:
    """C7_02__factorized_cte_duckdb -> C7_02.factorized_cte_duckdb (macro key stem)."""
    return workaround_id.replace("__", ".")


def fmt_ms(v: float) -> str:
    """Latency printed verbatim at the JSON's two-decimal precision, with thousands separators."""
    return f"{v:,.2f}"


def fmt_x(v: float) -> str:
    """Derived ratio: integer >= 100, one decimal >= 10, two decimals below."""
    if v >= 100:
        return f"{v:,.0f}"
    if v >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


STATUS_ABBR = {"TIMEOUT": "TO", "OOM": "OOM", "UNSUPPORTED": "n/s"}


def status_cell(rec: Dict[str, Any]) -> str:
    st = rec.get("status")
    if st == "OK":
        return fmt_ms(rec["hot_ms"])
    return STATUS_ABBR.get(st, st or "?")


def flat_cell(v: Any) -> str:
    """Cell for an entry of a workaround's incumbent_flat_sql_ms block (number or status string)."""
    if isinstance(v, (int, float)):
        return fmt_ms(v)
    return STATUS_ABBR.get(v, str(v))


def fastest_engine(task: Dict[str, Any]) -> Optional[str]:
    ok = {e: task["engines"][e]["hot_ms"] for e in ENGINES if task["engines"][e]["status"] == "OK"}
    return min(ok, key=ok.get) if ok else None


def best_flat(w: Dict[str, Any]) -> Optional[float]:
    """Fastest completed flat-SQL incumbent latency recorded for a workaround's task (None if none completes)."""
    vals = [v for e, v in w["incumbent_flat_sql_ms"].items() if e in ENGINES and isinstance(v, (int, float))]
    return min(vals) if vals else None


# Rows of the escape-hatch figure (workaround id, short tool label): a fixed presentation choice,
# at least three exact workarounds per class, every tool represented. The row label printed in
# the figure is the plain-English workload name followed by the tool.
FIG3_ROWS = [
    ("C1_01__kuzu", "Kùzu"), ("C1_03__kuzu", "Kùzu"), ("C1_03__scipy", "SciPy"), ("C1_04__scipy", "SciPy"),
    ("C2_02__kuzu", "Kùzu"), ("C2_02__scipy", "SciPy"), ("C2_01__igraph", "igraph"), ("C2_03__scipy", "SciPy"),
    ("ROB3__chdb_windowfunnel_strict_once", "windowFunnel"), ("C3_01__numpy_export", "NumPy"),
    ("C3_03__numpy_export", "NumPy"),
    ("C4_01__apriori_sql_duckdb", "Apriori SQL"), ("C4_02__apriori_sql_duckdb", "Apriori SQL"),
    ("ROB5__apriori_sql_duckdb", "Apriori SQL"),
    ("C5_01__bucket_sql_tuned_3600", "bucket SQL"), ("C5_03__bucket_sql_tuned", "bucket SQL"),
    ("ROB1__grid2d_sql_tuned_25", "grid SQL"),
    ("C6_01__numpy_kung_sweep", "NumPy sweep"), ("C6_04__numpy_kung_sweep", "NumPy sweep"),
    ("ROB4__numpy_kung_sweep", "NumPy sweep"),
    ("C7_02__factorized_cte_duckdb", "rewrite, DuckDB"), ("C7_02__factorized_cte_chdb", "rewrite, ClickHouse"),
    ("C7_02__factorized_cte_datafusion", "rewrite, DataFusion"), ("C7_03__factorized_cte_duckdb", "rewrite, DuckDB"),
    ("C8_01__rapidfuzz_dedup", "RapidFuzz"), ("C8_03__rapidfuzz_dedup", "RapidFuzz"),
    ("C8_04__python_jaccard_prefix", "prefix filter"), ("C8_05__rapidfuzz_dedup", "RapidFuzz"),
    ("C8_05__rapidfuzz_naive_nodedup", "RapidFuzz, no dedup"),
]
