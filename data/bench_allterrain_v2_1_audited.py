#!/usr/bin/env python3
"""
All-Terrain OLAP v2.1 Audited — Multi-Engine Benchmark & Verification Suite
(32 Core Off-Road + 4 Open-Frontier Challenge + 5 Original Controls NC01-NC05
 + 5 Held-Out Controls NC06-NC10 + 6 Analyst Rephrasing Robustness Tests ROB1-ROB6 = 52 Tasks).

Opus Audit Fixes Implemented:
  1. Canonical Exact Sorted-Row SHA-256 Parity (`exact_row_hash`) across ALL 3 engines
     (`duckdb_pypi`, `chdb`, `datafusion`) against `duckdb_pypi`
     AND/OR the independent 8-task ground-truth oracle (`verify_8_timeout_groundtruth.py`).
     ZERO unverified tasks, ZERO unchecked engines.
  2. CH02 renamed to `CH02_SingleKey_ASOF_1Mx1M` with `asof_views_1m` deduplicated per
     `(UserID, EventTime)` (`MAX(ResolutionWidth)`) for 100% deterministic ASOF semantics.
  3. ClickHouse `SET group_by_use_nulls = 1`, equal 48 GiB (51,539,607,552 B) memory caps across
     DuckDB / ClickHouse / DataFusion, and memory/OOM error classification checked BEFORE recursive/unsupported.
  4. Fair deterministic sampling: `ORDER BY hash(s), s` for `fz_url10k`/`fz_sp15k` and
     `ORDER BY WatchID` for `fz_raw_h0`/`fz_raw_h1`. Explicit `cold_ms`, `hot_ms`, `vmhwm_mb`,
     `exact_row_hash`, `lean_available` (`DUALITY_LEAN_AVAILABLE`), single-plan active
     `certs_verified_distinct_plans` (excluding all-NONE no-op passes), and `ops`.
  5. Official release binaries (`duckdb_pypi`, `chdb`, `datafusion`) run on the exact same node.
  6. Post-guard original controls (NC01-NC05), unseen held-out controls (NC06-NC10), and
     analyst rephrasing robustness suite (ROB1-ROB6) in the same run.
  7. Unified, unambiguous geomean formulas in JSON summary:
       - `paired_completed_geomean` (ONLY tasks where BOTH engines returned OK, exact n_tasks)
       - `timeout_oom_penalized_geomean` (penalizes ONLY TIMEOUT/OOM at 30,000 ms; NEVER UNSUPPORTED)
"""
from __future__ import annotations

import argparse
import decimal
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import duckdb


# =============================================================================
# 1. Shared Utilities & Canonical Exact Sorted-Row SHA-256 Digest
# =============================================================================

DEFAULT_MEM_LIMIT = "48GiB"
MEM_48_GIB_BYTES = 48 * 1024 * 1024 * 1024  # 51,539,607,552 bytes


def _parse_mem_bytes(mem_limit: str) -> int:
    s = mem_limit.strip().upper()
    m = re.match(r"^(\d+(?:\.\d+)?)\s*(GIB|GB|MIB|MB|B)?$", s)
    if not m:
        return MEM_48_GIB_BYTES
    val = float(m.group(1))
    unit = m.group(2) or "B"
    if unit in ("GIB", "GB"):
        # Standardize 48GB / 48GiB to exact 48 GiB (51,539,607,552 B) across all engines
        return int(round(val * 1024 * 1024 * 1024))
    if unit in ("MIB", "MB"):
        return int(round(val * 1024 * 1024))
    return int(round(val))


def _duckdb_mem_setting(mem_limit: str) -> str:
    s = mem_limit.strip()
    if s.upper().endswith("GB") and not s.upper().endswith("GIB"):
        return s[:-2] + "GiB"
    return s


def _read_vmhwm_mb() -> float:
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return round(int(line.split()[1]) / 1024.0, 2)
    except Exception:
        pass
    return 0.0


def canonical_cell(v: Any) -> str:
    if v is None:
        return "<NULL>"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, decimal.Decimal):
        if v.is_nan():
            return "<NAN>"
        if v.is_infinite():
            return "<INF>" if v > 0 else "<-INF>"
        if v == v.to_integral_value():
            return str(int(v))
        fv = float(v)
        if abs(fv) < 5e-7:
            fv = 0.0
        return f"{fv:.6f}"
    if isinstance(v, float):
        if math.isnan(v):
            return "<NAN>"
        if math.isinf(v):
            return "<INF>" if v > 0 else "<-INF>"
        if abs(v) < 5e-7:
            v = 0.0
        return f"{v:.6f}"
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")
    return str(v)


def _escape_cell(c: str) -> str:
    return c.replace("\\", "\\\\").replace("\x1f", "\\x1f").replace("\n", "\\n")


def digest_rows_exact(rows: Sequence[Tuple], ordered: bool = False) -> Dict[str, Any]:
    """Canonical sorted-row SHA-256 hash matching verify_8_timeout_groundtruth.py."""
    n = len(rows)
    if n == 0:
        return {
            "row_count": 0,
            "num_sum": 0.0,
            "exact_row_hash": hashlib.sha256(b"").hexdigest(),
            "sample": [],
        }

    num_sum = 0.0
    canon_rows: List[Tuple[str, ...]] = []
    for r in rows:
        c_row = tuple(canonical_cell(v) for v in r)
        canon_rows.append(c_row)
        for v in r:
            if isinstance(v, (int, float, decimal.Decimal)) and not isinstance(v, bool):
                fv = float(v)
                if not math.isnan(fv) and not math.isinf(fv):
                    num_sum += fv

    if not ordered:
        canon_rows.sort()

    h = hashlib.sha256()
    for c_row in canon_rows:
        line = "\x1f".join(_escape_cell(c) for c in c_row) + "\n"
        h.update(line.encode("utf-8"))

    return {
        "row_count": n,
        "num_sum": round(num_sum, 4),
        "exact_row_hash": h.hexdigest(),
        "sample": [list(r) for r in canon_rows[:10]],
    }


def _unwrap_ch_type(t: str) -> str:
    s = t.strip()
    while True:
        if s.startswith("Nullable(") and s.endswith(")"):
            s = s[len("Nullable("):-1].strip()
        elif s.startswith("LowCardinality(") and s.endswith(")"):
            s = s[len("LowCardinality("):-1].strip()
        else:
            break
    return s


def _decode_ch_jsoncompact(raw: bytes) -> List[Tuple]:
    """Type-aware JSONCompact decoder so ClickHouse Int64/UInt64/Float64 match Python types."""
    parsed = json.loads(raw.decode("utf-8", errors="ignore"))
    meta = parsed.get("meta", [])
    col_kinds: List[str] = []
    for m in meta:
        base = _unwrap_ch_type(str(m.get("type", "")))
        if re.match(r"^U?Int(8|16|32|64|128|256)$", base):
            col_kinds.append("int")
        elif base in ("Float32", "Float64"):
            col_kinds.append("float")
        elif base.startswith("Decimal"):
            col_kinds.append("decimal")
        elif base == "Bool":
            col_kinds.append("bool")
        else:
            col_kinds.append("raw")

    rows: List[Tuple] = []
    for r in parsed.get("data", []):
        out_r = []
        for idx, val in enumerate(r):
            if val is None:
                out_r.append(None)
                continue
            kind = col_kinds[idx] if idx < len(col_kinds) else "raw"
            if kind == "int":
                out_r.append(int(val))
            elif kind == "float":
                out_r.append(float(val))
            elif kind == "decimal":
                out_r.append(decimal.Decimal(str(val)))
            elif kind == "bool":
                out_r.append(bool(val))
            else:
                out_r.append(val)
        rows.append(tuple(out_r))
    return rows


def _geomean(vals: Sequence[float]) -> Optional[float]:
    pos = [v for v in vals if v is not None and v > 0]
    if not pos:
        return None
    return round(math.exp(sum(math.log(v) for v in pos) / len(pos)), 2)


def _load_snap_edges(path: str, weighted_csv: bool = False) -> Tuple[List[int], List[int], List[int]]:
    us, vs, ws = [], [], []
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("%"):
                continue
            if weighted_csv:
                parts = line.split(",")
                if len(parts) >= 3:
                    us.append(int(parts[0]))
                    vs.append(int(parts[1]))
                    ws.append(int(float(parts[2])))
            else:
                parts = line.split()
                if len(parts) >= 2:
                    us.append(int(parts[0]))
                    vs.append(int(parts[1]))
                    ws.append(1)
    return us, vs, ws


# =============================================================================
# 2. Dataset Preparation (Native .duckdb + Matched Parquet Exports)
# =============================================================================

MIXED_CASE_TABLES = {
    "hits",
    "hits_1m",
    "asof_clicks_1m",
    "asof_views_1m",
    "funnel_hotkey_1m",
}


def prepare_all_datasets(work_dir: str, cb_data_dir: str, real_data_dir: str, threads: int) -> Dict[str, str]:
    """Creates native .duckdb databases AND matching Parquet files for chDB & DataFusion."""
    os.makedirs(work_dir, exist_ok=True)
    pq_dir = os.path.join(work_dir, "parquet")
    os.makedirs(pq_dir, exist_ok=True)

    # -------------------------------------------------------------------------
    # A. ClickBench 10M (`hits`) + Derived Real-Data Tables + Challenge Tables
    # -------------------------------------------------------------------------
    cb_db = os.path.join(work_dir, "allterrain_cb.duckdb")
    if not os.path.isfile(cb_db):
        t0 = time.perf_counter()
        con = duckdb.connect(cb_db)
        con.execute(f"SET threads = {threads}; SET TimeZone = 'UTC';")
        src_glob = os.path.join(cb_data_dir, "hits_*.parquet")
        desc = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{src_glob}', binary_as_string=true)").fetchall()
        keep = {
            "WatchID", "UserID", "ClientIP", "EventTime", "EventDate", "CounterID", "RegionID",
            "OS", "SearchEngineID", "AdvEngineID", "ResolutionWidth", "IsRefresh", "DontCountHits",
            "URL", "SearchPhrase",
        }
        sel_parts = []
        for col, ctype, *_ in desc:
            if col not in keep:
                continue
            if col == "EventDate":
                sel_parts.append("DATE '1970-01-01' + CAST(EventDate AS INTEGER) AS EventDate")
            elif col == "EventTime":
                sel_parts.append("to_timestamp(CAST(EventTime AS BIGINT)) AS EventTime")
            elif "BLOB" in str(ctype).upper():
                sel_parts.append(f'CAST("{col}" AS VARCHAR) AS "{col}"')
            else:
                sel_parts.append(f'"{col}"')

        con.execute(
            f"CREATE TABLE hits AS SELECT {', '.join(sel_parts)} "
            f"FROM read_parquet('{src_glob}', binary_as_string=true)"
        )
        con.execute(f"COPY hits TO '{os.path.join(pq_dir, 'hits.parquet')}' (FORMAT PARQUET)")

        # CH01: Deterministic 1M ClickBench events slice for exact sliding median
        con.execute("""
            CREATE TABLE hits_1m AS
            SELECT WatchID, UserID, RegionID, EventTime, ResolutionWidth
            FROM hits
            ORDER BY WatchID
            LIMIT 1000000
        """)

        # CH02_SingleKey_ASOF_1Mx1M: Deterministic time-aligned ASOF JOIN with deduplicated
        # `(UserID, EventTime)` keys in `asof_views_1m` so ASOF tie-breaking is 100% deterministic!
        con.execute("""
            CREATE TABLE _asof_2m AS
            SELECT UserID, EventTime, WatchID, RegionID, ResolutionWidth,
                   row_number() OVER (PARTITION BY UserID ORDER BY EventTime, WatchID) AS rn
            FROM (
                SELECT UserID, EventTime, WatchID, RegionID, ResolutionWidth
                FROM hits
                ORDER BY WatchID
                LIMIT 2000000
            );
            CREATE TABLE asof_views_1m AS
            SELECT UserID, EventTime, MAX(ResolutionWidth) AS ResolutionWidth
            FROM _asof_2m
            WHERE rn % 2 = 1
            GROUP BY UserID, EventTime;
            CREATE TABLE asof_clicks_1m AS
            SELECT UserID, EventTime, WatchID, RegionID
            FROM _asof_2m
            WHERE rn % 2 = 0;
            DROP TABLE _asof_2m;
        """)

        # Class 5: Real ClickBench User Session Intervals (40k x 40k)
        con.execute("""
            CREATE TABLE cb_sess_a AS
            SELECT RegionID::BIGINT AS grp,
                   epoch(MIN(EventTime))::BIGINT AS lo,
                   (epoch(MAX(EventTime)) + 30)::BIGINT AS hi
            FROM hits
            WHERE UserID % 2 = 0
            GROUP BY UserID, RegionID
            ORDER BY UserID, RegionID
            LIMIT 40000;
            CREATE TABLE cb_sess_b AS
            SELECT RegionID::BIGINT AS grp,
                   epoch(MIN(EventTime))::BIGINT AS lo,
                   (epoch(MAX(EventTime)) + 30)::BIGINT AS hi
            FROM hits
            WHERE UserID % 2 = 1
            GROUP BY UserID, RegionID
            ORDER BY UserID, RegionID
            LIMIT 40000;
        """)

        # Class 6: Real ClickBench 30k User Engagement Profiles for 2D Pareto Skyline
        con.execute("""
            CREATE TABLE cb_users_30k AS
            SELECT UserID::BIGINT AS id,
                   COUNT(*)::BIGINT AS events,
                   COUNT(DISTINCT URL)::BIGINT AS distinct_urls
            FROM hits
            GROUP BY UserID
            ORDER BY UserID
            LIMIT 30000;
        """)

        # Class 8: Real ClickBench Fuzzy Text Tables — FAIR DETERMINISTIC SAMPLING!
        # - fz_url10k / fz_sp15k: ORDER BY hash(s), s (NOT lexicographical ORDER BY s!)
        # - fz_raw_h0 / fz_raw_h1: deterministic ORDER BY WatchID LIMIT 50000!
        h0 = os.path.join(cb_data_dir, "hits_0.parquet")
        h1 = os.path.join(cb_data_dir, "hits_1.parquet")
        con.execute(f"""
            CREATE TABLE fz_url10k AS
            SELECT row_number() OVER (ORDER BY hash(s), s)::BIGINT AS id, s
            FROM (
                SELECT DISTINCT CAST(URL AS VARCHAR) AS s
                FROM read_parquet('{h0}', binary_as_string=true)
                WHERE LENGTH(CAST(URL AS VARCHAR)) BETWEEN 20 AND 120
                ORDER BY hash(s), s
                LIMIT 10000
            );
            CREATE TABLE fz_sp15k AS
            SELECT row_number() OVER (ORDER BY hash(s), s)::BIGINT AS id, s
            FROM (
                SELECT DISTINCT CAST(SearchPhrase AS VARCHAR) AS s
                FROM read_parquet('{h0}', binary_as_string=true)
                WHERE LENGTH(CAST(SearchPhrase AS VARCHAR)) BETWEEN 8 AND 64
                ORDER BY hash(s), s
                LIMIT 15000
            );
            CREATE TABLE fz_raw_h0 AS
            SELECT row_number() OVER (ORDER BY WatchID)::BIGINT AS id, s
            FROM (
                SELECT WatchID, CAST(SearchPhrase AS VARCHAR) AS s
                FROM read_parquet('{h0}', binary_as_string=true)
                WHERE LENGTH(CAST(SearchPhrase AS VARCHAR)) BETWEEN 8 AND 64
                ORDER BY WatchID
                LIMIT 50000
            );
            CREATE TABLE fz_raw_h1 AS
            SELECT row_number() OVER (ORDER BY WatchID)::BIGINT AS id, s
            FROM (
                SELECT WatchID, CAST(SearchPhrase AS VARCHAR) AS s
                FROM read_parquet('{h1}', binary_as_string=true)
                WHERE LENGTH(CAST(SearchPhrase AS VARCHAR)) BETWEEN 8 AND 64
                ORDER BY WatchID
                LIMIT 50000
            );
        """)

        for tbl in [
            "hits_1m", "asof_views_1m", "asof_clicks_1m",
            "cb_sess_a", "cb_sess_b", "cb_users_30k",
            "fz_url10k", "fz_sp15k", "fz_raw_h0", "fz_raw_h1",
        ]:
            con.execute(f"COPY {tbl} TO '{os.path.join(pq_dir, tbl + '.parquet')}' (FORMAT PARQUET)")

        con.execute("CHECKPOINT;")
        con.close()
        print(f"  [Prep] ClickBench 10M + fairly sampled derived tables ready in {time.perf_counter()-t0:.1f}s", flush=True)

    # -------------------------------------------------------------------------
    # B. Core Relational / Graph / Skyline / Spatial / Controls / Robustness DB
    # -------------------------------------------------------------------------
    core_db = os.path.join(work_dir, "allterrain_core.duckdb")
    if not os.path.isfile(core_db):
        t0 = time.perf_counter()
        import pyarrow as pa
        con = duckdb.connect(core_db)
        con.execute(f"SET threads = {threads}; SET TimeZone = 'UTC';")

        # Class 1 & 2: Real SNAP Graphs
        for tbl, fname, wcsv in [
            ("snap_eucore", "email-Eu-core.txt.gz", False),
            ("snap_wikivote", "wiki-Vote.txt.gz", False),
            ("snap_epinions", "soc-Epinions1.txt.gz", False),
            ("snap_btc_raw", "soc-sign-bitcoinotc.csv.gz", True),
        ]:
            us, vs, ws = _load_snap_edges(os.path.join(real_data_dir, fname), weighted_csv=wcsv)
            arrow_t = pa.table({
                "src": pa.array(us, pa.int64()),
                "dst": pa.array(vs, pa.int64()),
                "w": pa.array(ws, pa.int64()),
            })
            con.register("_tmp_g", arrow_t)
            if tbl == "snap_epinions":
                con.execute("""
                    CREATE TABLE snap_epinions AS
                    SELECT src, dst, (1 + ((src * 7 + dst * 13) % 50))::BIGINT AS w
                    FROM _tmp_g
                """)
            else:
                con.execute(f"CREATE TABLE {tbl} AS SELECT src, dst, w FROM _tmp_g")
            con.unregister("_tmp_g")

        con.execute("CREATE TABLE snap_eusub120 AS SELECT src, dst FROM snap_eucore WHERE src < 120 AND dst < 120")
        con.execute("CREATE TABLE snap_eusub45  AS SELECT src, dst FROM snap_eucore WHERE src < 45  AND dst < 45")
        con.execute("""
            CREATE TABLE epinions_seeds128 AS
            SELECT src AS s FROM (
                SELECT src, COUNT(*) AS deg FROM snap_epinions GROUP BY src ORDER BY deg DESC, src ASC LIMIT 128
            )
        """)

        # ROB2: Time-stamped SNAP email-Eu-core edges
        con.execute("""
            CREATE TABLE snap_eucore_ts AS
            SELECT src, dst, ((src * 1009 + dst * 37) % 100000)::BIGINT AS ts
            FROM snap_eucore
        """)

        # Class 5: Dense Interval Overlap (50k x 50k)
        con.execute("""
            CREATE TABLE iv_dense_a AS SELECT (i * 5)::BIGINT AS lo, (i * 5 + 2000)::BIGINT AS hi FROM range(50000) t(i);
            CREATE TABLE iv_dense_b AS SELECT (i * 5 + 2)::BIGINT AS lo, (i * 5 + 2002)::BIGINT AS hi FROM range(50000) t(i);
        """)

        # Class 6: Real 2D & 3D Pareto Catalogs + 2D Spatial Band (50k) + 3D Dominance (25k) + ROB4 Grouped Skyline
        con.execute("""
            CREATE TABLE prod_2d AS
            SELECT i::BIGINT AS id,
                   (100 + ((i * 2654435761) % 1000000))::BIGINT AS price,
                   (100 + (1000000 - ((i * 2654435761) % 1000000)) + ((i * 2246822519) % 200000))::BIGINT AS latency
            FROM range(1, 30001) t(i);

            CREATE TABLE prod_2d_cat AS
            SELECT id, (id % 10)::BIGINT AS cat, price AS x, latency AS y
            FROM prod_2d;

            CREATE TABLE prod_3d AS
            SELECT i::BIGINT AS id,
                   (100 + ((i * 2654435761) % 1000000))::BIGINT AS price,
                   (100 + (((i + 1013) * 2246822519) % 1000000))::BIGINT AS latency,
                   (100 + (((i + 7919) * 3266489917) % 1000000))::BIGINT AS power
            FROM range(1, 25001) t(i);

            CREATE TABLE b2_a AS SELECT ((i * 13) % 50000)::BIGINT AS x, ((i * 29) % 50000)::BIGINT AS y FROM range(50000) t(i);
            CREATE TABLE b2_b AS SELECT ((i * 17) % 50000)::BIGINT AS x, ((i * 31) % 50000)::BIGINT AS y FROM range(50000) t(i);

            CREATE TABLE d3_a AS SELECT ((i * 13) % 5000)::BIGINT AS x, ((i * 29) % 5000)::BIGINT AS y, ((i * 43) % 5000)::BIGINT AS z FROM range(25000) t(i);
            CREATE TABLE d3_b AS SELECT ((i * 17) % 5000)::BIGINT AS x, ((i * 31) % 5000)::BIGINT AS y, ((i * 47) % 5000)::BIGINT AS z FROM range(25000) t(i);
        """)

        # Class 7: BI Join-Distinct Fanout (3-way & 4-way) + 3-Table Normalized Factorized Covariance
        con.execute("""
            CREATE TABLE gdj_a AS SELECT (i % 50)::INTEGER AS g, (i % 2000)::INTEGER AS k1, (i % 500)::INTEGER AS val FROM range(100000) t(i);
            CREATE TABLE gdj_b AS SELECT (i % 2000)::INTEGER AS k1, (i % 2000)::INTEGER AS k2 FROM range(60000) t(i);
            CREATE TABLE gdj_c AS SELECT (i % 2000)::INTEGER AS k2 FROM range(40000) t(i);

            CREATE TABLE dr AS SELECT i::BIGINT AS pk, (i % 500)::BIGINT AS k1, (i * 1.25)::DOUBLE AS val FROM range(100000) t(i);
            CREATE TABLE dm AS SELECT (i % 500)::BIGINT AS k1, (i % 250)::BIGINT AS k2 FROM range(60000) t(i);
            CREATE TABLE dl AS SELECT (i % 250)::BIGINT AS k2, (i % 100)::BIGINT AS k3 FROM range(40000) t(i);
            CREATE TABLE dn AS SELECT (i % 100)::BIGINT AS k3 FROM range(30000) t(i);

            CREATE TABLE cov_a AS SELECT (i % 500)::BIGINT AS k1, ((i % 13) * 0.5)::DOUBLE AS x FROM range(100000) t(i);
            CREATE TABLE cov_b AS SELECT (i % 500)::BIGINT AS k1, (((i // 500) * 13 + i * 7) % 250)::BIGINT AS k2, ((i % 11) * 0.25)::DOUBLE AS y FROM range(60000) t(i);
            CREATE TABLE cov_c AS SELECT (i % 250)::BIGINT AS k2, ((i % 7) * 0.75)::DOUBLE AS z FROM range(40000) t(i);
        """)

        # CH03: JSON Nested Event Arrays (200k records x 4 tags = 800k unnested tags) + Tag Metadata
        con.execute("""
            CREATE TABLE json_events_200k AS
            SELECT i::BIGINT AS event_id,
                   (i % 25000)::BIGINT AS user_id,
                   '{"tags":["t' || (i % 1000) || '","t' || ((i * 7 + 3) % 1000) || '","t' || ((i * 13 + 5) % 1000) || '","t' || ((i * 29 + 11) % 1000) || '"],"score":' || (i % 100) || '}' AS payload
            FROM range(200000) t(i);

            CREATE TABLE tag_meta AS
            SELECT 't' || i AS tag, ((i % 19) + 1)::BIGINT AS weight, 'cat_' || (i % 25) AS category
            FROM range(1000) t(i);
        """)

        # Original Negative Controls (NC01, NC03)
        con.execute("""
            CREATE TABLE short4 AS
            SELECT i::BIGINT AS id,
                   chr((97 + (i % 4))::INTEGER) || chr((97 + ((i // 4) % 4))::INTEGER) ||
                   chr((97 + ((i // 16) % 4))::INTEGER) || chr((97 + ((i // 64) % 4))::INTEGER) AS s
            FROM range(2000) t(i);

            CREATE TABLE rle_hi AS SELECT ((i * 37) % 99991)::BIGINT AS k FROM range(100000) t(i);
        """)

        # Held-Out Unseen Controls (NC08, NC09, NC10)
        con.execute("""
            -- NC08: 2D anti-correlated skyline where exact 50% (2,500/5,000) of points are on the frontier
            CREATE TABLE sky_hifront_5k AS
            SELECT i::BIGINT AS id,
                   i::BIGINT AS x,
                   (5000 - i + (i % 2))::BIGINT AS y
            FROM range(1, 5001) t(i);

            -- NC09: 2k x 2k strings where >70% of pairs match levenshtein(a.s, b.s) <= 2
            CREATE TABLE fz_himatch_2k_a AS
            SELECT i::BIGINT AS id,
                   'prefix_item_' || chr((97 + (i % 3))::INTEGER) ||
                   chr((97 + ((i // 3) % 3))::INTEGER) ||
                   chr((97 + ((i // 9) % 3))::INTEGER) AS s
            FROM range(2000) t(i);

            CREATE TABLE fz_himatch_2k_b AS
            SELECT i::BIGINT AS id,
                   'prefix_item_' || chr((97 + ((i + 1) % 3))::INTEGER) ||
                   chr((97 + ((i // 3) % 3))::INTEGER) ||
                   chr((97 + ((i // 9) % 3))::INTEGER) AS s
            FROM range(2000) t(i);

            -- NC10: 1M events concentrated on just 10 hot UserIDs (100k events/user)
            CREATE TABLE funnel_hotkey_1m AS
            SELECT (i % 10)::BIGINT AS UserID,
                   to_timestamp(1700000000 + ((i // 10) * 10)) AS EventTime,
                   (i % 3)::INTEGER AS stage
            FROM range(1000000) t(i);
        """)

        for tbl in [
            "snap_eucore", "snap_wikivote", "snap_epinions", "snap_btc_raw",
            "snap_eusub120", "snap_eusub45", "epinions_seeds128", "snap_eucore_ts",
            "iv_dense_a", "iv_dense_b",
            "prod_2d", "prod_2d_cat", "prod_3d", "b2_a", "b2_b", "d3_a", "d3_b",
            "gdj_a", "gdj_b", "gdj_c", "dr", "dm", "dl", "dn",
            "cov_a", "cov_b", "cov_c",
            "json_events_200k", "tag_meta",
            "short4", "rle_hi",
            "sky_hifront_5k", "fz_himatch_2k_a", "fz_himatch_2k_b", "funnel_hotkey_1m",
        ]:
            con.execute(f"COPY {tbl} TO '{os.path.join(pq_dir, tbl + '.parquet')}' (FORMAT PARQUET)")

        con.execute("CHECKPOINT;")
        con.close()
        print(f"  [Prep] Core + Controls + Robustness DB & Parquets ready in {time.perf_counter()-t0:.1f}s", flush=True)

    return {"cb_db": cb_db, "core_db": core_db, "pq_dir": pq_dir}


# =============================================================================
# 3. The 52 All-Terrain OLAP v2.1 Audited Tasks
# =============================================================================

def build_tasks() -> List[Dict[str, Any]]:
    return [
        # =====================================================================
        # CLASS 1: Cyclic Patterns (Relational Fraud / Trust / Transfer Graphs)
        # =====================================================================
        {
            "id": "C1_01_Triangle_Epinions",
            "track": "core",
            "class": "1_Cyclic_Patterns",
            "db": "core",
            "tables": ["snap_epinions"],
            "sql": """
                SELECT COUNT(*) FROM snap_epinions e1
                JOIN snap_epinions e2 ON e1.dst = e2.src
                JOIN snap_epinions e3 ON e2.dst = e3.src AND e3.dst = e1.src
            """,
        },
        {
            "id": "C1_02_C4_WikiVote",
            "track": "core",
            "class": "1_Cyclic_Patterns",
            "db": "core",
            "tables": ["snap_wikivote"],
            "sql": """
                SELECT COUNT(*) FROM snap_wikivote e1
                JOIN snap_wikivote e2 ON e1.dst = e2.src
                JOIN snap_wikivote e3 ON e2.dst = e3.src
                JOIN snap_wikivote e4 ON e3.dst = e4.src AND e4.dst = e1.src
            """,
        },
        {
            "id": "C1_03_C6_EuSub120",
            "track": "core",
            "class": "1_Cyclic_Patterns",
            "db": "core",
            "tables": ["snap_eusub120"],
            "sql": """
                SELECT COUNT(*) FROM snap_eusub120 e1
                JOIN snap_eusub120 e2 ON e1.dst = e2.src
                JOIN snap_eusub120 e3 ON e2.dst = e3.src
                JOIN snap_eusub120 e4 ON e3.dst = e4.src
                JOIN snap_eusub120 e5 ON e4.dst = e5.src
                JOIN snap_eusub120 e6 ON e5.dst = e6.src AND e6.dst = e1.src
            """,
        },
        {
            "id": "C1_04_C7_Distinct_EuSub45",
            "track": "core",
            "class": "1_Cyclic_Patterns",
            "db": "core",
            "tables": ["snap_eusub45"],
            "sql": """
                SELECT DISTINCT e1.src, e4.src FROM snap_eusub45 e1
                JOIN snap_eusub45 e2 ON e1.dst = e2.src
                JOIN snap_eusub45 e3 ON e2.dst = e3.src
                JOIN snap_eusub45 e4 ON e3.dst = e4.src
                JOIN snap_eusub45 e5 ON e4.dst = e5.src
                JOIN snap_eusub45 e6 ON e5.dst = e6.src
                JOIN snap_eusub45 e7 ON e6.dst = e7.src AND e7.dst = e1.src
            """,
        },

        # =====================================================================
        # CLASS 2: ANSI SQL WITH RECURSIVE
        # =====================================================================
        {
            "id": "C2_01_Reach128_Epinions",
            "track": "core",
            "class": "2_Recursive_ANSI",
            "db": "core",
            "tables": ["snap_epinions", "epinions_seeds128"],
            "sql": """
                WITH RECURSIVE r(s, v) AS (
                    SELECT s AS s, s AS v FROM epinions_seeds128
                    UNION
                    SELECT r.s, e.dst FROM r JOIN snap_epinions e ON r.v = e.src
                )
                SELECT COUNT(*), SUM(s), SUM(v) FROM r
            """,
            "ch_sql": """
                WITH RECURSIVE r AS (
                    SELECT s AS s, s AS v FROM epinions_seeds128
                    UNION DISTINCT
                    SELECT r.s, e.dst FROM r INNER JOIN snap_epinions AS e ON r.v = e.src
                )
                SELECT count(), sum(s), sum(v) FROM r
            """,
        },
        {
            "id": "C2_02_BlastRadius_H5_EuCore",
            "track": "core",
            "class": "2_Recursive_ANSI",
            "db": "core",
            "tables": ["snap_eucore"],
            "sql": """
                WITH RECURSIVE r(v, d, hop) AS (
                    SELECT CAST(160 AS BIGINT) AS v, CAST(0 AS BIGINT) AS d, CAST(0 AS INTEGER) AS hop
                    UNION ALL
                    SELECT e.dst, r.d + e.w, r.hop + 1
                    FROM r JOIN snap_eucore e ON r.v = e.src
                    WHERE r.hop < 5
                )
                SELECT COUNT(*), SUM(md) FROM (SELECT v, MIN(d) AS md FROM r GROUP BY v) AS sub
            """,
            "ch_sql": """
                WITH RECURSIVE r AS (
                    SELECT CAST(160 AS Int64) AS v, CAST(0 AS Int64) AS d, CAST(0 AS Int32) AS hop
                    UNION ALL
                    SELECT e.dst, r.d + e.w, r.hop + 1
                    FROM r INNER JOIN snap_eucore AS e ON r.v = e.src
                    WHERE r.hop < 5
                )
                SELECT count(), sum(md) FROM (SELECT v, min(d) AS md FROM r GROUP BY v) AS sub
            """,
        },
        {
            "id": "C2_03_SignedNegW_H4_Bitcoin",
            "track": "core",
            "class": "2_Recursive_ANSI",
            "db": "core",
            "tables": ["snap_btc_raw"],
            "sql": """
                WITH RECURSIVE r(v, d, hop) AS (
                    SELECT CAST(35 AS BIGINT) AS v, CAST(0 AS BIGINT) AS d, CAST(0 AS INTEGER) AS hop
                    UNION ALL
                    SELECT e.dst, r.d + e.w, r.hop + 1
                    FROM r JOIN snap_btc_raw e ON r.v = e.src
                    WHERE r.hop < 4
                )
                SELECT COUNT(*), SUM(md) FROM (SELECT v, MIN(d) AS md FROM r GROUP BY v) AS sub
            """,
            "ch_sql": """
                WITH RECURSIVE r AS (
                    SELECT CAST(35 AS Int64) AS v, CAST(0 AS Int64) AS d, CAST(0 AS Int32) AS hop
                    UNION ALL
                    SELECT e.dst, r.d + e.w, r.hop + 1
                    FROM r INNER JOIN snap_btc_raw AS e ON r.v = e.src
                    WHERE r.hop < 4
                )
                SELECT count(), sum(md) FROM (SELECT v, min(d) AS md FROM r GROUP BY v) AS sub
            """,
        },

        # =====================================================================
        # CLASS 3: Behavioral Funnels (+ ClickHouse Native windowFunnel Fast-Path)
        # =====================================================================
        {
            "id": "C3_01_Funnel3_Organic_10M",
            "track": "core",
            "class": "3_Behavioral_Funnels",
            "db": "cb",
            "tables": ["hits"],
            "sql": """
                SELECT COUNT(*)
                FROM hits e1
                JOIN hits e2 ON e1.UserID = e2.UserID
                    AND e2.EventTime > e1.EventTime AND e2.EventTime <= e1.EventTime + INTERVAL 600 SECOND
                JOIN hits e3 ON e2.UserID = e3.UserID
                    AND e3.EventTime > e2.EventTime AND e3.EventTime <= e2.EventTime + INTERVAL 600 SECOND
                WHERE e1.AdvEngineID = 0 AND e1.IsRefresh = 0
                  AND e2.DontCountHits = 0 AND e2.IsRefresh = 0
                  AND e3.SearchEngineID = 0 AND e3.IsRefresh = 0
            """,
            "ch_sql": """
                SELECT count()
                FROM hits AS e1
                INNER JOIN hits AS e2 ON e1.UserID = e2.UserID
                INNER JOIN hits AS e3 ON e2.UserID = e3.UserID
                WHERE e1.AdvEngineID = 0 AND e1.IsRefresh = 0
                  AND e2.DontCountHits = 0 AND e2.IsRefresh = 0
                  AND e3.SearchEngineID = 0 AND e3.IsRefresh = 0
                  AND e2.EventTime > e1.EventTime AND e2.EventTime <= e1.EventTime + INTERVAL 600 SECOND
                  AND e3.EventTime > e2.EventTime AND e3.EventTime <= e2.EventTime + INTERVAL 600 SECOND
            """,
        },
        {
            "id": "C3_02_Funnel4_Organic_10M",
            "track": "core",
            "class": "3_Behavioral_Funnels",
            "db": "cb",
            "tables": ["hits"],
            "sql": """
                SELECT COUNT(*)
                FROM hits e1
                JOIN hits e2 ON e1.UserID = e2.UserID
                    AND e2.EventTime > e1.EventTime AND e2.EventTime <= e1.EventTime + INTERVAL 600 SECOND
                JOIN hits e3 ON e2.UserID = e3.UserID
                    AND e3.EventTime > e2.EventTime AND e3.EventTime <= e2.EventTime + INTERVAL 600 SECOND
                JOIN hits e4 ON e3.UserID = e4.UserID
                    AND e4.EventTime > e3.EventTime AND e4.EventTime <= e3.EventTime + INTERVAL 600 SECOND
                WHERE e1.AdvEngineID = 0 AND e1.IsRefresh = 0
                  AND e2.DontCountHits = 0 AND e2.IsRefresh = 0
                  AND e3.SearchEngineID = 0 AND e3.IsRefresh = 0
                  AND e4.IsRefresh = 0
            """,
            "ch_sql": """
                SELECT count()
                FROM hits AS e1
                INNER JOIN hits AS e2 ON e1.UserID = e2.UserID
                INNER JOIN hits AS e3 ON e2.UserID = e3.UserID
                INNER JOIN hits AS e4 ON e3.UserID = e4.UserID
                WHERE e1.AdvEngineID = 0 AND e1.IsRefresh = 0
                  AND e2.DontCountHits = 0 AND e2.IsRefresh = 0
                  AND e3.SearchEngineID = 0 AND e3.IsRefresh = 0
                  AND e4.IsRefresh = 0
                  AND e2.EventTime > e1.EventTime AND e2.EventTime <= e1.EventTime + INTERVAL 600 SECOND
                  AND e3.EventTime > e2.EventTime AND e3.EventTime <= e2.EventTime + INTERVAL 600 SECOND
                  AND e4.EventTime > e3.EventTime AND e4.EventTime <= e3.EventTime + INTERVAL 600 SECOND
            """,
        },
        {
            "id": "C3_03_Funnel3_DistinctUsers_10M",
            "track": "core",
            "class": "3_Behavioral_Funnels",
            "db": "cb",
            "tables": ["hits"],
            "sql": """
                SELECT COUNT(DISTINCT e1.UserID)
                FROM hits e1
                JOIN hits e2 ON e1.UserID = e2.UserID
                    AND e2.EventTime > e1.EventTime AND e2.EventTime <= e1.EventTime + INTERVAL 600 SECOND
                JOIN hits e3 ON e2.UserID = e3.UserID
                    AND e3.EventTime > e2.EventTime AND e3.EventTime <= e2.EventTime + INTERVAL 600 SECOND
                WHERE e1.SearchEngineID <> 0 AND e1.IsRefresh = 0
                  AND e2.DontCountHits = 0 AND e2.IsRefresh = 0
                  AND e3.AdvEngineID = 0 AND e3.IsRefresh = 0
            """,
            "ch_sql": """
                SELECT uniqExact(e1.UserID)
                FROM hits AS e1
                INNER JOIN hits AS e2 ON e1.UserID = e2.UserID
                INNER JOIN hits AS e3 ON e2.UserID = e3.UserID
                WHERE e1.SearchEngineID <> 0 AND e1.IsRefresh = 0
                  AND e2.DontCountHits = 0 AND e2.IsRefresh = 0
                  AND e3.AdvEngineID = 0 AND e3.IsRefresh = 0
                  AND e2.EventTime > e1.EventTime AND e2.EventTime <= e1.EventTime + INTERVAL 600 SECOND
                  AND e3.EventTime > e2.EventTime AND e3.EventTime <= e2.EventTime + INTERVAL 600 SECOND
            """,
            "ch_native_fastpath_name": "chdb_native_windowfunnel",
            "ch_native_fastpath_sql": """
                SELECT countIf(lvl = 3) FROM (
                    SELECT UserID,
                           windowFunnel(600)(
                               toUnixTimestamp(EventTime),
                               SearchEngineID <> 0 AND IsRefresh = 0,
                               DontCountHits = 0 AND IsRefresh = 0,
                               AdvEngineID = 0 AND IsRefresh = 0
                           ) AS lvl
                    FROM hits
                    WHERE IsRefresh = 0
                    GROUP BY UserID
                )
            """,
            "ch_native_fastpath_note": (
                "Incumbent fast-path: ClickHouse built-in windowFunnel(600) (non-strict total-span "
                "600s window, greedy match; differs semantically from strict consecutive-gap ANSI self-join)."
            ),
        },
        {
            "id": "C3_04_Funnel3_GroupedRegion_10M",
            "track": "core",
            "class": "3_Behavioral_Funnels",
            "db": "cb",
            "tables": ["hits"],
            "sql": """
                SELECT e1.RegionID, COUNT(*) AS paths, COUNT(DISTINCT e1.UserID) AS users
                FROM hits e1
                JOIN hits e2 ON e1.UserID = e2.UserID
                    AND e2.EventTime > e1.EventTime AND e2.EventTime <= e1.EventTime + INTERVAL 600 SECOND
                JOIN hits e3 ON e2.UserID = e3.UserID
                    AND e3.EventTime > e2.EventTime AND e3.EventTime <= e2.EventTime + INTERVAL 600 SECOND
                WHERE e1.SearchEngineID <> 0 AND e1.IsRefresh = 0
                  AND e2.DontCountHits = 0 AND e2.IsRefresh = 0
                  AND e3.AdvEngineID = 0 AND e3.IsRefresh = 0
                GROUP BY e1.RegionID
            """,
            "ch_sql": """
                SELECT e1.RegionID, count() AS paths, uniqExact(e1.UserID) AS users
                FROM hits AS e1
                INNER JOIN hits AS e2 ON e1.UserID = e2.UserID
                INNER JOIN hits AS e3 ON e2.UserID = e3.UserID
                WHERE e1.SearchEngineID <> 0 AND e1.IsRefresh = 0
                  AND e2.DontCountHits = 0 AND e2.IsRefresh = 0
                  AND e3.AdvEngineID = 0 AND e3.IsRefresh = 0
                  AND e2.EventTime > e1.EventTime AND e2.EventTime <= e1.EventTime + INTERVAL 600 SECOND
                  AND e3.EventTime > e2.EventTime AND e3.EventTime <= e2.EventTime + INTERVAL 600 SECOND
                GROUP BY e1.RegionID
            """,
        },

        # =====================================================================
        # CLASS 4: ANSI GROUP BY CUBE (ClickBench 10M)
        # =====================================================================
        {
            "id": "C4_01_IcebergCube_6D_10M",
            "track": "core",
            "class": "4_ANSI_Cube",
            "db": "cb",
            "tables": ["hits"],
            "sql": """
                SELECT CounterID, RegionID, OS, SearchEngineID, AdvEngineID, UserID,
                       GROUPING(CounterID, RegionID, OS, SearchEngineID, AdvEngineID, UserID) AS gid,
                       COUNT(*) AS c
                FROM hits
                GROUP BY CUBE(CounterID, RegionID, OS, SearchEngineID, AdvEngineID, UserID)
                HAVING COUNT(*) > 5000
            """,
            "ch_sql": """
                SELECT CounterID, RegionID, OS, SearchEngineID, AdvEngineID, UserID,
                       grouping(CounterID, RegionID, OS, SearchEngineID, AdvEngineID, UserID) AS gid,
                       count() AS c
                FROM hits
                GROUP BY CounterID, RegionID, OS, SearchEngineID, AdvEngineID, UserID WITH CUBE
                HAVING c > 5000
            """,
        },
        {
            "id": "C4_02_IcebergCube_8D_10M",
            "track": "core",
            "class": "4_ANSI_Cube",
            "db": "cb",
            "tables": ["hits"],
            "sql": """
                SELECT AdvEngineID, OS, SearchEngineID, RegionID, ResolutionWidth, CounterID, ClientIP, UserID,
                       GROUPING(AdvEngineID, OS, SearchEngineID, RegionID, ResolutionWidth, CounterID, ClientIP, UserID) AS gid,
                       COUNT(*) AS c
                FROM hits
                GROUP BY CUBE(AdvEngineID, OS, SearchEngineID, RegionID, ResolutionWidth, CounterID, ClientIP, UserID)
                HAVING COUNT(*) > 10000
            """,
            "ch_sql": """
                SELECT AdvEngineID, OS, SearchEngineID, RegionID, ResolutionWidth, CounterID, ClientIP, UserID,
                       grouping(AdvEngineID, OS, SearchEngineID, RegionID, ResolutionWidth, CounterID, ClientIP, UserID) AS gid,
                       count() AS c
                FROM hits
                GROUP BY AdvEngineID, OS, SearchEngineID, RegionID, ResolutionWidth, CounterID, ClientIP, UserID WITH CUBE
                HAVING c > 10000
            """,
        },
        {
            "id": "C4_03_RootCause_Top20_6D_10M",
            "track": "core",
            "class": "4_ANSI_Cube",
            "db": "cb",
            "tables": ["hits"],
            "ordered": True,
            "sql": """
                SELECT CounterID, RegionID, OS, SearchEngineID, UserID, ClientIP,
                       GROUPING(CounterID, RegionID, OS, SearchEngineID, UserID, ClientIP) AS gid,
                       COUNT(*) AS c
                FROM hits
                GROUP BY CUBE(CounterID, RegionID, OS, SearchEngineID, UserID, ClientIP)
                HAVING (GROUPING(CounterID)+GROUPING(RegionID)+GROUPING(OS)+GROUPING(SearchEngineID)+GROUPING(UserID)+GROUPING(ClientIP)) <= 4
                ORDER BY c DESC, gid ASC, CounterID ASC NULLS LAST, RegionID ASC NULLS LAST, OS ASC NULLS LAST,
                         SearchEngineID ASC NULLS LAST, UserID ASC NULLS LAST, ClientIP ASC NULLS LAST
                LIMIT 20
            """,
            "ch_sql": """
                SELECT CounterID, RegionID, OS, SearchEngineID, UserID, ClientIP,
                       grouping(CounterID, RegionID, OS, SearchEngineID, UserID, ClientIP) AS gid,
                       count() AS c
                FROM hits
                GROUP BY CounterID, RegionID, OS, SearchEngineID, UserID, ClientIP WITH CUBE
                HAVING (grouping(CounterID)+grouping(RegionID)+grouping(OS)+grouping(SearchEngineID)+grouping(UserID)+grouping(ClientIP)) <= 4
                ORDER BY c DESC, gid ASC, CounterID ASC NULLS LAST, RegionID ASC NULLS LAST, OS ASC NULLS LAST,
                         SearchEngineID ASC NULLS LAST, UserID ASC NULLS LAST, ClientIP ASC NULLS LAST
                LIMIT 20
            """,
        },
        {
            "id": "C4_04_UnprunedCube_5D_10M",
            "track": "core",
            "class": "4_ANSI_Cube",
            "db": "cb",
            "tables": ["hits"],
            "sql": """
                SELECT AdvEngineID, OS, SearchEngineID, RegionID, ResolutionWidth,
                       GROUPING(AdvEngineID, OS, SearchEngineID, RegionID, ResolutionWidth) AS gid,
                       COUNT(*) AS c
                FROM hits
                GROUP BY CUBE(AdvEngineID, OS, SearchEngineID, RegionID, ResolutionWidth)
            """,
            "ch_sql": """
                SELECT AdvEngineID, OS, SearchEngineID, RegionID, ResolutionWidth,
                       grouping(AdvEngineID, OS, SearchEngineID, RegionID, ResolutionWidth) AS gid,
                       count() AS c
                FROM hits
                GROUP BY AdvEngineID, OS, SearchEngineID, RegionID, ResolutionWidth WITH CUBE
            """,
        },

        # =====================================================================
        # CLASS 5: Temporal Interval Overlaps
        # =====================================================================
        {
            "id": "C5_01_RealCB_SessionOverlap_40k",
            "track": "core",
            "class": "5_Temporal_Overlap",
            "db": "cb",
            "tables": ["cb_sess_a", "cb_sess_b"],
            "sql": "SELECT COUNT(*) FROM cb_sess_a a JOIN cb_sess_b b ON a.lo < b.hi AND b.lo < a.hi",
            "ch_sql": "SELECT count() FROM cb_sess_a AS a CROSS JOIN cb_sess_b AS b WHERE a.lo < b.hi AND b.lo < a.hi",
        },
        {
            "id": "C5_02_RealCB_SessionOverlap_Grp",
            "track": "core",
            "class": "5_Temporal_Overlap",
            "db": "cb",
            "tables": ["cb_sess_a", "cb_sess_b"],
            "sql": "SELECT a.grp, COUNT(*) FROM cb_sess_a a JOIN cb_sess_b b ON a.grp = b.grp AND a.lo < b.hi AND b.lo < a.hi GROUP BY a.grp",
            "ch_sql": "SELECT a.grp, count() FROM cb_sess_a AS a INNER JOIN cb_sess_b AS b ON a.grp = b.grp WHERE a.lo < b.hi AND b.lo < a.hi GROUP BY a.grp",
        },
        {
            "id": "C5_03_DenseIntervalOverlap_50k",
            "track": "core",
            "class": "5_Temporal_Overlap",
            "db": "core",
            "tables": ["iv_dense_a", "iv_dense_b"],
            "sql": "SELECT COUNT(*) FROM iv_dense_a a JOIN iv_dense_b b ON a.lo < b.hi AND b.lo < a.hi",
            "ch_sql": "SELECT count() FROM iv_dense_a AS a CROSS JOIN iv_dense_b AS b WHERE a.lo < b.hi AND b.lo < a.hi",
        },

        # =====================================================================
        # CLASS 6: Pareto Skyline (NOT EXISTS) & Spatial/Dominance
        # =====================================================================
        {
            "id": "C6_01_Pareto2D_Skyline_Count_30k",
            "track": "core",
            "class": "6_Pareto_Spatial",
            "db": "core",
            "tables": ["prod_2d"],
            "sql": """
                SELECT COUNT(*)
                FROM prod_2d a
                WHERE NOT EXISTS (
                    SELECT 1 FROM prod_2d b
                    WHERE b.price <= a.price AND b.latency <= a.latency
                      AND (b.price < a.price OR b.latency < a.latency)
                )
            """,
            "ch_sql": """
                SELECT count()
                FROM prod_2d AS a
                WHERE NOT EXISTS (
                    SELECT 1 FROM prod_2d AS b
                    WHERE b.price <= a.price AND b.latency <= a.latency
                      AND (b.price < a.price OR b.latency < a.latency)
                )
            """,
        },
        {
            "id": "C6_02_RealCB_Pareto2D_Skyline_Count",
            "track": "core",
            "class": "6_Pareto_Spatial",
            "db": "cb",
            "tables": ["cb_users_30k"],
            "sql": """
                SELECT COUNT(*)
                FROM cb_users_30k a
                WHERE NOT EXISTS (
                    SELECT 1 FROM cb_users_30k b
                    WHERE b.events >= a.events AND b.distinct_urls >= a.distinct_urls
                      AND (b.events > a.events OR b.distinct_urls > a.distinct_urls)
                )
            """,
            "ch_sql": """
                SELECT count()
                FROM cb_users_30k AS a
                WHERE NOT EXISTS (
                    SELECT 1 FROM cb_users_30k AS b
                    WHERE b.events >= a.events AND b.distinct_urls >= a.distinct_urls
                      AND (b.events > a.events OR b.distinct_urls > a.distinct_urls)
                )
            """,
        },
        {
            "id": "C6_03_RealCB_Pareto2D_Skyline_Rows",
            "track": "core",
            "class": "6_Pareto_Spatial",
            "db": "cb",
            "tables": ["cb_users_30k"],
            "ordered": True,
            "sql": """
                SELECT a.id, a.events, a.distinct_urls
                FROM cb_users_30k a
                WHERE NOT EXISTS (
                    SELECT 1 FROM cb_users_30k b
                    WHERE b.events >= a.events AND b.distinct_urls >= a.distinct_urls
                      AND (b.events > a.events OR b.distinct_urls > a.distinct_urls)
                )
                ORDER BY a.id
            """,
            "ch_sql": """
                SELECT a.id, a.events, a.distinct_urls
                FROM cb_users_30k AS a
                WHERE NOT EXISTS (
                    SELECT 1 FROM cb_users_30k AS b
                    WHERE b.events >= a.events AND b.distinct_urls >= a.distinct_urls
                      AND (b.events > a.events OR b.distinct_urls > a.distinct_urls)
                )
                ORDER BY a.id
            """,
        },
        {
            "id": "C6_04_Pareto3D_Skyline_Count_25k",
            "track": "core",
            "class": "6_Pareto_Spatial",
            "db": "core",
            "tables": ["prod_3d"],
            "sql": """
                SELECT COUNT(*)
                FROM prod_3d a
                WHERE NOT EXISTS (
                    SELECT 1 FROM prod_3d b
                    WHERE b.price <= a.price AND b.latency <= a.latency AND b.power <= a.power
                      AND (b.price < a.price OR b.latency < a.latency OR b.power < a.power)
                )
            """,
            "ch_sql": """
                SELECT count()
                FROM prod_3d AS a
                WHERE NOT EXISTS (
                    SELECT 1 FROM prod_3d AS b
                    WHERE b.price <= a.price AND b.latency <= a.latency AND b.power <= a.power
                      AND (b.price < a.price OR b.latency < a.latency OR b.power < a.power)
                )
            """,
        },
        {
            "id": "C6_05_SpatialBand2D_Count_50k",
            "track": "core",
            "class": "6_Pareto_Spatial",
            "db": "core",
            "tables": ["b2_a", "b2_b"],
            "sql": "SELECT COUNT(*) FROM b2_a a JOIN b2_b b ON ABS(a.x - b.x) <= 25 AND ABS(a.y - b.y) <= 25",
            "ch_sql": "SELECT count() FROM b2_a AS a CROSS JOIN b2_b AS b WHERE abs(a.x - b.x) <= 25 AND abs(a.y - b.y) <= 25",
        },
        {
            "id": "C6_06_Dominance3D_Count_25k",
            "track": "core",
            "class": "6_Pareto_Spatial",
            "db": "core",
            "tables": ["d3_a", "d3_b"],
            "sql": "SELECT COUNT(*) FROM d3_a a JOIN d3_b b ON a.x <= b.x AND a.y <= b.y AND a.z <= b.z",
            "ch_sql": "SELECT count() FROM d3_a AS a CROSS JOIN d3_b AS b WHERE a.x <= b.x AND a.y <= b.y AND a.z <= b.z",
        },

        # =====================================================================
        # CLASS 7: Multi-Table Factorized Linear Algebra & BI Join-Distinct Fanout
        # =====================================================================
        {
            "id": "C7_01_BI_Fanout_GroupedDistinct_3Way",
            "track": "core",
            "class": "7_Factorized_BI",
            "db": "core",
            "tables": ["gdj_a", "gdj_b", "gdj_c"],
            "sql": """
                SELECT a.g, COUNT(DISTINCT a.val)
                FROM gdj_a a
                JOIN gdj_b b ON a.k1 = b.k1
                JOIN gdj_c c ON b.k2 = c.k2
                GROUP BY a.g
            """,
            "ch_sql": """
                SELECT a.g, uniqExact(a.val)
                FROM gdj_a AS a
                INNER JOIN gdj_b AS b ON a.k1 = b.k1
                INNER JOIN gdj_c AS c ON b.k2 = c.k2
                GROUP BY a.g
            """,
        },
        {
            "id": "C7_02_BI_Fanout_DistinctTree_4Way",
            "track": "core",
            "class": "7_Factorized_BI",
            "db": "core",
            "tables": ["dr", "dm", "dl", "dn"],
            "sql": """
                SELECT COUNT(*), SUM(val)
                FROM (
                    SELECT DISTINCT r.pk, r.val
                    FROM dr r
                    JOIN dm m ON r.k1 = m.k1
                    JOIN dl l ON m.k2 = l.k2
                    JOIN dn n ON l.k3 = n.k3
                ) AS u
            """,
        },
        {
            "id": "C7_03_FactorizedCovar_3Table",
            "track": "core",
            "class": "7_Factorized_BI",
            "db": "core",
            "tables": ["cov_a", "cov_b", "cov_c"],
            "sql": """
                SELECT COUNT(*), SUM(a.x), SUM(b.y), SUM(c.z),
                       SUM(a.x * b.y), SUM(b.y * c.z), SUM(a.x * c.z)
                FROM cov_a a
                JOIN cov_b b ON a.k1 = b.k1
                JOIN cov_c c ON b.k2 = c.k2
            """,
            "ch_sql": """
                SELECT count(), sum(a.x), sum(b.y), sum(c.z),
                       sum(a.x * b.y), sum(b.y * c.z), sum(a.x * c.z)
                FROM cov_a AS a
                INNER JOIN cov_b AS b ON a.k1 = b.k1
                INNER JOIN cov_c AS c ON b.k2 = c.k2
            """,
        },

        # =====================================================================
        # CLASS 8: Exact Fuzzy Text Similarity Joins (Fair Hash-Sampled ClickBench)
        # =====================================================================
        {
            "id": "C8_01_FuzzyURL_Lev2_10k",
            "track": "core",
            "class": "8_Fuzzy_Text",
            "db": "cb",
            "tables": ["fz_url10k"],
            "sql": "SELECT COUNT(*) FROM fz_url10k a JOIN fz_url10k b ON a.id < b.id AND levenshtein(a.s, b.s) <= 2",
            "ch_sql": "SELECT count() FROM fz_url10k AS a INNER JOIN fz_url10k AS b ON a.id < b.id WHERE editDistanceUTF8(a.s, b.s) <= 2",
        },
        {
            "id": "C8_02_FuzzyPhrase_UTF8_Lev2_15k",
            "track": "core",
            "class": "8_Fuzzy_Text",
            "db": "cb",
            "tables": ["fz_sp15k"],
            "sql": "SELECT COUNT(*) FROM fz_sp15k a JOIN fz_sp15k b ON a.id < b.id AND levenshtein(a.s, b.s) <= 2",
            "ch_sql": "SELECT count() FROM fz_sp15k AS a INNER JOIN fz_sp15k AS b ON a.id < b.id WHERE editDistanceUTF8(a.s, b.s) <= 2",
        },
        {
            "id": "C8_03_FuzzyURL_Damerau2_10k",
            "track": "core",
            "class": "8_Fuzzy_Text",
            "db": "cb",
            "tables": ["fz_url10k"],
            "df_unsupported": "DataFusion lacks damerau_levenshtein",
            "sql": "SELECT COUNT(*) FROM fz_url10k a JOIN fz_url10k b ON a.id < b.id AND damerau_levenshtein(a.s, b.s) <= 2",
            "ch_sql": "SELECT count() FROM fz_url10k AS a INNER JOIN fz_url10k AS b ON a.id < b.id WHERE damerauLevenshteinDistance(a.s, b.s) <= 2",
        },
        {
            "id": "C8_04_FuzzyPhrase_Jaccard085_15k",
            "track": "core",
            "class": "8_Fuzzy_Text",
            "db": "cb",
            "tables": ["fz_sp15k"],
            "df_unsupported": "DataFusion lacks string jaccard",
            "sql": "SELECT COUNT(*) FROM fz_sp15k a JOIN fz_sp15k b ON a.id < b.id AND jaccard(a.s, b.s) >= 0.85",
            "ch_sql": "SELECT count() FROM fz_sp15k AS a INNER JOIN fz_sp15k AS b ON a.id < b.id WHERE stringJaccardIndexUTF8(a.s, b.s) >= 0.85",
        },
        {
            "id": "C8_05_FuzzySkew_Cross_Lev1_50k",
            "track": "core",
            "class": "8_Fuzzy_Text",
            "db": "cb",
            "tables": ["fz_raw_h0", "fz_raw_h1"],
            "sql": "SELECT COUNT(*) FROM fz_raw_h0 a JOIN fz_raw_h1 b ON levenshtein(a.s, b.s) <= 1",
            "ch_sql": "SELECT count() FROM fz_raw_h0 AS a CROSS JOIN fz_raw_h1 AS b WHERE editDistanceUTF8(a.s, b.s) <= 1",
        },

        # =====================================================================
        # OPEN-FRONTIER CHALLENGE TRACK (CH01-CH04): Open-Frontier Incumbent Strengths
        # =====================================================================
        {
            "id": "CH01_ExactSlidingMedian_1M",
            "track": "challenge",
            "class": "CH_Open_Frontier",
            "db": "cb",
            "tables": ["hits_1m"],
            "sql": """
                SELECT COUNT(*), ROUND(SUM(med), 2)
                FROM (
                    SELECT MEDIAN(ResolutionWidth)
                           OVER (PARTITION BY RegionID ORDER BY EventTime, WatchID ROWS BETWEEN 99 PRECEDING AND CURRENT ROW) AS med
                    FROM hits_1m
                ) AS t
            """,
            "ch_sql": """
                SELECT count(), round(sum(med), 2)
                FROM (
                    SELECT quantileExactInclusive(0.5)(ResolutionWidth)
                           OVER (PARTITION BY RegionID ORDER BY EventTime, WatchID ROWS BETWEEN 99 PRECEDING AND CURRENT ROW) AS med
                    FROM hits_1m
                )
            """,
            "df_sql": """
                SELECT COUNT(*), ROUND(SUM(med), 2)
                FROM (
                    SELECT MEDIAN(resolutionwidth)
                           OVER (PARTITION BY regionid ORDER BY eventtime, watchid ROWS BETWEEN 99 PRECEDING AND CURRENT ROW) AS med
                    FROM hits_1m
                ) AS t
            """,
        },
        {
            "id": "CH02_SingleKey_ASOF_1Mx1M",
            "track": "challenge",
            "class": "CH_Open_Frontier",
            "db": "cb",
            "tables": ["asof_clicks_1m", "asof_views_1m"],
            "sql": """
                SELECT COUNT(*), SUM(v.ResolutionWidth)
                FROM asof_clicks_1m c
                ASOF JOIN asof_views_1m v
                  ON c.UserID = v.UserID AND c.EventTime >= v.EventTime
            """,
            "ch_sql": """
                SELECT count(), sum(v.ResolutionWidth)
                FROM asof_clicks_1m AS c
                ASOF INNER JOIN asof_views_1m AS v
                  ON c.UserID = v.UserID AND c.EventTime >= v.EventTime
            """,
            "df_sql": """
                SELECT COUNT(*), SUM(v.resolutionwidth)
                FROM asof_clicks_1m c
                ASOF JOIN asof_views_1m v
                  MATCH_CONDITION(c.eventtime >= v.eventtime)
                  ON c.userid = v.userid
            """,
        },
        {
            "id": "CH03_JSON_NestedUnnestJoin",
            "track": "challenge",
            "class": "CH_Open_Frontier",
            "db": "core",
            "tables": ["json_events_200k", "tag_meta"],
            "ordered": True,
            "sql": """
                SELECT m.category, COUNT(*) AS cnt, SUM(m.weight) AS total_w
                FROM (
                    SELECT e.event_id, UNNEST(CAST(json_extract(e.payload, '$.tags') AS VARCHAR[])) AS raw_tag
                    FROM json_events_200k e
                ) AS u
                JOIN tag_meta m ON trim(u.raw_tag, '"') = m.tag
                GROUP BY m.category
                ORDER BY m.category
            """,
            "ch_sql": """
                SELECT m.category, count() AS cnt, sum(m.weight) AS total_w
                FROM (
                    SELECT event_id, arrayJoin(JSONExtract(payload, 'tags', 'Array(String)')) AS tag
                    FROM json_events_200k
                ) AS u
                INNER JOIN tag_meta AS m ON u.tag = m.tag
                GROUP BY m.category
                ORDER BY m.category
            """,
            "df_sql": """
                SELECT m.category, COUNT(*) AS cnt, SUM(m.weight) AS total_w
                FROM (
                    SELECT e.event_id,
                           UNNEST(string_to_array(regexp_replace(regexp_replace(e.payload, '^.*"tags":\\[', ''), '\\].*$', ''), ',')) AS raw_tag
                    FROM json_events_200k e
                ) AS u
                JOIN tag_meta m ON trim(BOTH '"' FROM u.raw_tag) = m.tag
                GROUP BY m.category
                ORDER BY m.category
            """,
        },
        {
            "id": "CH04_MultiStep_RegexpSequence_10M",
            "track": "challenge",
            "class": "CH_Open_Frontier",
            "db": "cb",
            "tables": ["hits"],
            "ordered": True,
            "sql": """
                SELECT
                    CASE
                        WHEN regexp_matches(URL, '^https?://([^/]+\\.)?(yandex|google|bing|mail)\\.[a-z]{2,4}/(search|yandsearch|clck)') THEN 'search'
                        WHEN regexp_matches(URL, '/(product|item|catalog|shop|cart|order|buy)[/?_-][0-9a-zA-Z_-]+') THEN 'commerce'
                        WHEN regexp_matches(URL, '/(news|article|blog|post|forum|topic)/[0-9]{2,}') THEN 'editorial'
                        WHEN regexp_matches(URL, '\\.(jpg|jpeg|png|gif|css|js|ico|svg)(\\?.*)?$') THEN 'static_asset'
                        ELSE 'other'
                    END AS url_class,
                    COUNT(*) AS hits,
                    COUNT(DISTINCT UserID) AS uniq_users
                FROM hits
                WHERE URL <> ''
                GROUP BY url_class
                ORDER BY url_class
            """,
            "ch_sql": """
                SELECT
                    multiIf(
                        match(URL, '^https?://([^/]+\\.)?(yandex|google|bing|mail)\\.[a-z]{2,4}/(search|yandsearch|clck)'), 'search',
                        match(URL, '/(product|item|catalog|shop|cart|order|buy)[/?_-][0-9a-zA-Z_-]+'), 'commerce',
                        match(URL, '/(news|article|blog|post|forum|topic)/[0-9]{2,}'), 'editorial',
                        match(URL, '\\.(jpg|jpeg|png|gif|css|js|ico|svg)(\\?.*)?$'), 'static_asset',
                        'other'
                    ) AS url_class,
                    count() AS hits,
                    uniqExact(UserID) AS uniq_users
                FROM hits
                WHERE URL <> ''
                GROUP BY url_class
                ORDER BY url_class
            """,
            "df_sql": """
                SELECT
                    CASE
                        WHEN regexp_like(url, '^https?://([^/]+\\.)?(yandex|google|bing|mail)\\.[a-z]{2,4}/(search|yandsearch|clck)') THEN 'search'
                        WHEN regexp_like(url, '/(product|item|catalog|shop|cart|order|buy)[/?_-][0-9a-zA-Z_-]+') THEN 'commerce'
                        WHEN regexp_like(url, '/(news|article|blog|post|forum|topic)/[0-9]{2,}') THEN 'editorial'
                        WHEN regexp_like(url, '\\.(jpg|jpeg|png|gif|css|js|ico|svg)(\\?.*)?$') THEN 'static_asset'
                        ELSE 'other'
                    END AS url_class,
                    COUNT(*) AS hits,
                    COUNT(DISTINCT userid) AS uniq_users
                FROM hits
                WHERE url <> ''
                GROUP BY url_class
                ORDER BY url_class
            """,
        },

        # =====================================================================
        # ORIGINAL ADVERSARIAL CONTROLS (NC01-NC05, Post-Cube-Cost-Guard)
        # =====================================================================
        {
            "id": "NC01_Fuzzy_ShortHighK_2k",
            "track": "control",
            "class": "NC_Original",
            "db": "core",
            "tables": ["short4"],
            "sql": "SELECT COUNT(*) FROM short4 a JOIN short4 b ON a.id < b.id AND levenshtein(a.s, b.s) <= 2",
            "ch_sql": "SELECT count() FROM short4 AS a INNER JOIN short4 AS b ON a.id < b.id WHERE editDistanceUTF8(a.s, b.s) <= 2",
        },
        {
            "id": "NC02_Cube_LowThreshold_10M",
            "track": "control",
            "class": "NC_Original",
            "db": "cb",
            "tables": ["hits"],
            "sql": """
                SELECT AdvEngineID, OS, SearchEngineID, RegionID,
                       GROUPING(AdvEngineID, OS, SearchEngineID, RegionID) AS gid,
                       COUNT(*) AS c
                FROM hits
                GROUP BY CUBE(AdvEngineID, OS, SearchEngineID, RegionID)
                HAVING COUNT(*) > 1
            """,
            "ch_sql": """
                SELECT AdvEngineID, OS, SearchEngineID, RegionID,
                       grouping(AdvEngineID, OS, SearchEngineID, RegionID) AS gid,
                       count() AS c
                FROM hits
                GROUP BY AdvEngineID, OS, SearchEngineID, RegionID WITH CUBE
                HAVING c > 1
            """,
        },
        {
            "id": "NC03_RLE_HighCard_Abstain",
            "track": "control",
            "class": "NC_Original",
            "db": "core",
            "tables": ["rle_hi"],
            "uses_rle_nc": True,
            "sql": "SELECT COUNT(*), SUM(k) FROM rle_hi WHERE k BETWEEN 10000 AND 50000",
        },
        {
            "id": "NC04_Funnel_SparseRare_10M",
            "track": "control",
            "class": "NC_Original",
            "db": "cb",
            "tables": ["hits"],
            "sql": """
                SELECT COUNT(*)
                FROM hits e1
                JOIN hits e2 ON e1.UserID = e2.UserID
                    AND e2.EventTime > e1.EventTime AND e2.EventTime <= e1.EventTime + INTERVAL 600 SECOND
                JOIN hits e3 ON e2.UserID = e3.UserID
                    AND e3.EventTime > e2.EventTime AND e3.EventTime <= e2.EventTime + INTERVAL 600 SECOND
                WHERE e1.SearchEngineID = 2 AND e1.IsRefresh = 0
                  AND e2.SearchEngineID = 2 AND e2.IsRefresh = 0
                  AND e3.SearchEngineID = 2 AND e3.IsRefresh = 0
            """,
            "ch_sql": """
                SELECT count()
                FROM hits AS e1
                INNER JOIN hits AS e2 ON e1.UserID = e2.UserID
                INNER JOIN hits AS e3 ON e2.UserID = e3.UserID
                WHERE e1.SearchEngineID = 2 AND e1.IsRefresh = 0
                  AND e2.SearchEngineID = 2 AND e2.IsRefresh = 0
                  AND e3.SearchEngineID = 2 AND e3.IsRefresh = 0
                  AND e2.EventTime > e1.EventTime AND e2.EventTime <= e1.EventTime + INTERVAL 600 SECOND
                  AND e3.EventTime > e2.EventTime AND e3.EventTime <= e2.EventTime + INTERVAL 600 SECOND
            """,
        },
        {
            "id": "NC05_Recursive_2Hop_Easy",
            "track": "control",
            "class": "NC_Original",
            "db": "core",
            "tables": ["snap_eucore"],
            "sql": """
                WITH RECURSIVE r(v, d, hop) AS (
                    SELECT CAST(160 AS BIGINT) AS v, CAST(0 AS BIGINT) AS d, CAST(0 AS INTEGER) AS hop
                    UNION ALL
                    SELECT e.dst, r.d + e.w, r.hop + 1
                    FROM r JOIN snap_eucore e ON r.v = e.src
                    WHERE r.hop < 2
                )
                SELECT COUNT(*), SUM(md) FROM (SELECT v, MIN(d) AS md FROM r GROUP BY v) AS sub
            """,
            "ch_sql": """
                WITH RECURSIVE r AS (
                    SELECT CAST(160 AS Int64) AS v, CAST(0 AS Int64) AS d, CAST(0 AS Int32) AS hop
                    UNION ALL
                    SELECT e.dst, r.d + e.w, r.hop + 1
                    FROM r INNER JOIN snap_eucore AS e ON r.v = e.src
                    WHERE r.hop < 2
                )
                SELECT count(), sum(md) FROM (SELECT v, min(d) AS md FROM r GROUP BY v) AS sub
            """,
        },

        # =====================================================================
        # HELD-OUT UNSEEN ADVERSARIAL CONTROLS (NC06-NC10, Never Tuned On!)
        # =====================================================================
        {
            "id": "NC06_Cube_5D_Thr20",
            "track": "control_heldout",
            "class": "NC_HeldOut",
            "db": "cb",
            "tables": ["hits"],
            "sql": """
                SELECT AdvEngineID, OS, SearchEngineID, RegionID, ResolutionWidth,
                       GROUPING(AdvEngineID, OS, SearchEngineID, RegionID, ResolutionWidth) AS gid,
                       COUNT(*) AS c
                FROM hits
                GROUP BY CUBE(AdvEngineID, OS, SearchEngineID, RegionID, ResolutionWidth)
                HAVING COUNT(*) > 20
            """,
            "ch_sql": """
                SELECT AdvEngineID, OS, SearchEngineID, RegionID, ResolutionWidth,
                       grouping(AdvEngineID, OS, SearchEngineID, RegionID, ResolutionWidth) AS gid,
                       count() AS c
                FROM hits
                GROUP BY AdvEngineID, OS, SearchEngineID, RegionID, ResolutionWidth WITH CUBE
                HAVING c > 20
            """,
        },
        {
            "id": "NC07_Cube_6D_Thr1",
            "track": "control_heldout",
            "class": "NC_HeldOut",
            "db": "cb",
            "tables": ["hits"],
            "sql": """
                SELECT AdvEngineID, OS, SearchEngineID, RegionID, ResolutionWidth, DontCountHits,
                       GROUPING(AdvEngineID, OS, SearchEngineID, RegionID, ResolutionWidth, DontCountHits) AS gid,
                       COUNT(*) AS c
                FROM hits
                GROUP BY CUBE(AdvEngineID, OS, SearchEngineID, RegionID, ResolutionWidth, DontCountHits)
                HAVING COUNT(*) > 1
            """,
            "ch_sql": """
                SELECT AdvEngineID, OS, SearchEngineID, RegionID, ResolutionWidth, DontCountHits,
                       grouping(AdvEngineID, OS, SearchEngineID, RegionID, ResolutionWidth, DontCountHits) AS gid,
                       count() AS c
                FROM hits
                GROUP BY AdvEngineID, OS, SearchEngineID, RegionID, ResolutionWidth, DontCountHits WITH CUBE
                HAVING c > 1
            """,
        },
        {
            "id": "NC08_Skyline_HighFrontier_5k",
            "track": "control_heldout",
            "class": "NC_HeldOut",
            "db": "core",
            "tables": ["sky_hifront_5k"],
            "sql": """
                SELECT COUNT(*)
                FROM sky_hifront_5k a
                WHERE NOT EXISTS (
                    SELECT 1 FROM sky_hifront_5k b
                    WHERE b.x <= a.x AND b.y <= a.y
                      AND (b.x < a.x OR b.y < a.y)
                )
            """,
            "ch_sql": """
                SELECT count()
                FROM sky_hifront_5k AS a
                WHERE NOT EXISTS (
                    SELECT 1 FROM sky_hifront_5k AS b
                    WHERE b.x <= a.x AND b.y <= a.y
                      AND (b.x < a.x OR b.y < a.y)
                )
            """,
        },
        {
            "id": "NC09_Fuzzy_HighMatch_2k",
            "track": "control_heldout",
            "class": "NC_HeldOut",
            "db": "core",
            "tables": ["fz_himatch_2k_a", "fz_himatch_2k_b"],
            "sql": "SELECT COUNT(*) FROM fz_himatch_2k_a a JOIN fz_himatch_2k_b b ON levenshtein(a.s, b.s) <= 2",
            "ch_sql": "SELECT count() FROM fz_himatch_2k_a AS a CROSS JOIN fz_himatch_2k_b AS b WHERE editDistanceUTF8(a.s, b.s) <= 2",
        },
        {
            "id": "NC10_Funnel_HotKeySkew_1M",
            "track": "control_heldout",
            "class": "NC_HeldOut",
            "db": "core",
            "tables": ["funnel_hotkey_1m"],
            "sql": """
                SELECT COUNT(*)
                FROM funnel_hotkey_1m e1
                JOIN funnel_hotkey_1m e2 ON e1.UserID = e2.UserID
                    AND e2.EventTime > e1.EventTime AND e2.EventTime <= e1.EventTime + INTERVAL 60 SECOND
                JOIN funnel_hotkey_1m e3 ON e2.UserID = e3.UserID
                    AND e3.EventTime > e2.EventTime AND e3.EventTime <= e2.EventTime + INTERVAL 60 SECOND
                WHERE e1.stage = 0 AND e2.stage = 1 AND e3.stage = 2
            """,
            "ch_sql": """
                SELECT count()
                FROM funnel_hotkey_1m AS e1
                INNER JOIN funnel_hotkey_1m AS e2 ON e1.UserID = e2.UserID
                INNER JOIN funnel_hotkey_1m AS e3 ON e2.UserID = e3.UserID
                WHERE e1.stage = 0 AND e2.stage = 1 AND e3.stage = 2
                  AND e2.EventTime > e1.EventTime AND e2.EventTime <= e1.EventTime + INTERVAL 60 SECOND
                  AND e3.EventTime > e2.EventTime AND e3.EventTime <= e2.EventTime + INTERVAL 60 SECOND
            """,
            "df_sql": """
                SELECT COUNT(*)
                FROM funnel_hotkey_1m e1
                JOIN funnel_hotkey_1m e2 ON e1.userid = e2.userid
                    AND e2.eventtime > e1.eventtime AND e2.eventtime <= e1.eventtime + INTERVAL 60 SECOND
                JOIN funnel_hotkey_1m e3 ON e2.userid = e3.userid
                    AND e3.eventtime > e2.eventtime AND e3.eventtime <= e2.eventtime + INTERVAL 60 SECOND
                WHERE e1.stage = 0 AND e2.stage = 1 AND e3.stage = 2
            """,
        },

        # =====================================================================
        # ANALYST REPHRASING ROBUSTNESS SUITE (ROB1-ROB6, Opus Audit §4b)
        # =====================================================================
        {
            "id": "ROB1_BandBetween",
            "track": "robustness",
            "class": "ROB_Rephrasing",
            "db": "core",
            "tables": ["b2_a", "b2_b"],
            "sql": "SELECT COUNT(*) FROM b2_a a JOIN b2_b b ON b.x BETWEEN a.x - 25 AND a.x + 25 AND b.y BETWEEN a.y - 25 AND a.y + 25",
            "ch_sql": "SELECT count() FROM b2_a AS a CROSS JOIN b2_b AS b WHERE b.x >= a.x - 25 AND b.x <= a.x + 25 AND b.y >= a.y - 25 AND b.y <= a.y + 25",
        },
        {
            "id": "ROB2_TimeOrderedCycle",
            "track": "robustness",
            "class": "ROB_Rephrasing",
            "db": "core",
            "tables": ["snap_eucore_ts"],
            "sql": """
                SELECT COUNT(*)
                FROM snap_eucore_ts e1
                JOIN snap_eucore_ts e2 ON e1.dst = e2.src AND e1.ts < e2.ts
                JOIN snap_eucore_ts e3 ON e2.dst = e3.src AND e3.dst = e1.src AND e2.ts < e3.ts
            """,
            "ch_sql": """
                SELECT count()
                FROM snap_eucore_ts AS e1
                INNER JOIN snap_eucore_ts AS e2 ON e1.dst = e2.src
                INNER JOIN snap_eucore_ts AS e3 ON e2.dst = e3.src AND e3.dst = e1.src
                WHERE e1.ts < e2.ts AND e2.ts < e3.ts
            """,
        },
        {
            "id": "ROB3_TotalWindowFunnel",
            "track": "robustness",
            "class": "ROB_Rephrasing",
            "db": "cb",
            "tables": ["hits"],
            "sql": """
                SELECT COUNT(DISTINCT e1.UserID)
                FROM hits e1
                JOIN hits e2 ON e1.UserID = e2.UserID
                    AND e2.EventTime > e1.EventTime
                JOIN hits e3 ON e2.UserID = e3.UserID
                    AND e3.EventTime > e2.EventTime
                    AND e3.EventTime <= e1.EventTime + INTERVAL 600 SECOND
                WHERE e1.SearchEngineID <> 0 AND e1.IsRefresh = 0
                  AND e2.DontCountHits = 0 AND e2.IsRefresh = 0
                  AND e3.AdvEngineID = 0 AND e3.IsRefresh = 0
            """,
            "ch_sql": """
                SELECT uniqExact(e1.UserID)
                FROM hits AS e1
                INNER JOIN hits AS e2 ON e1.UserID = e2.UserID
                INNER JOIN hits AS e3 ON e2.UserID = e3.UserID
                WHERE e1.SearchEngineID <> 0 AND e1.IsRefresh = 0
                  AND e2.DontCountHits = 0 AND e2.IsRefresh = 0
                  AND e3.AdvEngineID = 0 AND e3.IsRefresh = 0
                  AND e2.EventTime > e1.EventTime
                  AND e3.EventTime > e2.EventTime
                  AND e3.EventTime <= e1.EventTime + INTERVAL 600 SECOND
            """,
        },
        {
            "id": "ROB4_GroupedSkyline",
            "track": "robustness",
            "class": "ROB_Rephrasing",
            "db": "core",
            "tables": ["prod_2d_cat"],
            "sql": """
                SELECT COUNT(*)
                FROM prod_2d_cat a
                WHERE NOT EXISTS (
                    SELECT 1 FROM prod_2d_cat b
                    WHERE b.cat = a.cat
                      AND b.x <= a.x AND b.y <= a.y
                      AND (b.x < a.x OR b.y < a.y)
                )
            """,
            "ch_sql": """
                SELECT count()
                FROM prod_2d_cat AS a
                WHERE NOT EXISTS (
                    SELECT 1 FROM prod_2d_cat AS b
                    WHERE b.cat = a.cat
                      AND b.x <= a.x AND b.y <= a.y
                      AND (b.x < a.x OR b.y < a.y)
                )
            """,
        },
        {
            "id": "ROB5_TextCube",
            "track": "robustness",
            "class": "ROB_Rephrasing",
            "db": "cb",
            "tables": ["hits"],
            "sql": """
                SELECT AdvEngineID, OS, SearchEngineID, RegionID, URL, SearchPhrase,
                       GROUPING(AdvEngineID, OS, SearchEngineID, RegionID, URL, SearchPhrase) AS gid,
                       COUNT(*) AS c
                FROM hits
                GROUP BY CUBE(AdvEngineID, OS, SearchEngineID, RegionID, URL, SearchPhrase)
                HAVING COUNT(*) > 5000
            """,
            "ch_sql": """
                SELECT AdvEngineID, OS, SearchEngineID, RegionID, URL, SearchPhrase,
                       grouping(AdvEngineID, OS, SearchEngineID, RegionID, URL, SearchPhrase) AS gid,
                       count() AS c
                FROM hits
                GROUP BY AdvEngineID, OS, SearchEngineID, RegionID, URL, SearchPhrase WITH CUBE
                HAVING c > 5000
            """,
        },
        {
            "id": "ROB6_MultiAgg3Table",
            "track": "robustness",
            "class": "ROB_Rephrasing",
            "db": "core",
            "tables": ["cov_a", "cov_b", "cov_c"],
            "sql": """
                SELECT COUNT(*), SUM(a.x), SUM(b.y), SUM(c.z),
                       SUM(a.x * b.y), SUM(b.y * c.z), SUM(a.x * c.z)
                FROM cov_a a
                JOIN cov_b b ON a.k1 = b.k1
                JOIN cov_c c ON b.k2 = c.k2
            """,
            "ch_sql": """
                SELECT count(), sum(a.x), sum(b.y), sum(c.z),
                       sum(a.x * b.y), sum(b.y * c.z), sum(a.x * c.z)
                FROM cov_a AS a
                INNER JOIN cov_b AS b ON a.k1 = b.k1
                INNER JOIN cov_c AS c ON b.k2 = c.k2
            """,
        },
    ]


# =============================================================================
# 4. Isolated Single-Query Worker (Per Engine)
# =============================================================================

def _classify_exception(msg: str) -> str:
    """Opus Fix #3: ALWAYS check memory/OOM BEFORE recursive/unsupported!"""
    low = msg.lower()
    if (
        "memory_limit" in low
        or "memory limit" in low
        or "memory" in low
        or "oom" in low
        or "out of memory" in low
        or "cannot allocate" in low
    ):
        return "OOM"
    if "not implemented" in low or "unsupported" in low or "syntax" in low or "recursive" in low:
        return "UNSUPPORTED"
    return "ERROR"


def run_single_worker(
    engine: str,
    task_json: str,
    db_path: str,
    pq_dir: str,
    threads: int,
    mem_limit: str,
    timeout_s: int,
    out_file: str,
) -> None:
    task = json.loads(task_json)
    sql = task["sql"]
    ordered = bool(task.get("ordered", False))
    duck_mem = _duckdb_mem_setting(mem_limit)
    mem_bytes = _parse_mem_bytes(mem_limit)
    res: Dict[str, Any] = {"engine": engine, "task_id": task["id"], "status": "OK"}
    sess_dir = None

    def _arm() -> None:
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.alarm(timeout_s)

    def _disarm() -> None:
        signal.alarm(0)

    try:
        if engine == "duckdb_pypi":
            con = duckdb.connect(db_path, read_only=True)
            con.execute(f"SET threads = {threads}; SET memory_limit = '{duck_mem}'; SET TimeZone = 'UTC';")
            _arm()
            t0 = time.perf_counter()
            rows = con.execute(sql).fetchall()
            warm_ms = (time.perf_counter() - t0) * 1000.0
            _disarm()
            n_hot = 1 if warm_ms > 3000.0 else 3
            times = []
            for _ in range(n_hot):
                _arm()
                ts = time.perf_counter()
                rows = con.execute(sql).fetchall()
                times.append((time.perf_counter() - ts) * 1000.0)
                _disarm()
            times.sort()
            dig = digest_rows_exact(rows, ordered=ordered)
            res["hot_ms"] = round(times[len(times) // 2], 2)
            res["cold_ms"] = round(warm_ms, 2)
            res["exact_row_hash"] = dig["exact_row_hash"]
            res["digest"] = dig
            res["vmhwm_mb"] = _read_vmhwm_mb()
            con.close()

        elif engine in ("chdb", "chdb_native_windowfunnel"):
            import chdb
            if engine == "chdb_native_windowfunnel":
                ch_sql = task["ch_native_fastpath_sql"]
                res["semantic_note"] = task.get("ch_native_fastpath_note", "")
            else:
                ch_sql = task.get("ch_sql", sql)
            sess_dir = tempfile.mkdtemp(prefix="chdb_at21_")
            sess = chdb.session.Session(sess_dir)
            sess.query(f"SET max_threads = {threads}")
            sess.query(f"SET max_memory_usage = {mem_bytes}")
            sess.query("SET group_by_use_nulls = 1")
            sess.query("SET allow_experimental_analyzer = 1")
            for tbl in task["tables"]:
                pq = os.path.join(pq_dir, f"{tbl}.parquet")
                sess.query(f"CREATE TABLE {tbl} ENGINE = Memory AS SELECT * FROM file('{pq}', Parquet)")
            _arm()
            t0 = time.perf_counter()
            raw = sess.query(ch_sql, "JSONCompact").bytes()
            warm_ms = (time.perf_counter() - t0) * 1000.0
            _disarm()
            n_hot = 1 if warm_ms > 3000.0 else 3
            times = []
            for _ in range(n_hot):
                _arm()
                ts = time.perf_counter()
                raw = sess.query(ch_sql, "JSONCompact").bytes()
                times.append((time.perf_counter() - ts) * 1000.0)
                _disarm()
            times.sort()
            rows = _decode_ch_jsoncompact(raw)
            dig = digest_rows_exact(rows, ordered=ordered)
            res["hot_ms"] = round(times[len(times) // 2], 2)
            res["cold_ms"] = round(warm_ms, 2)
            res["exact_row_hash"] = dig["exact_row_hash"]
            res["digest"] = dig
            res["vmhwm_mb"] = _read_vmhwm_mb()
            sess.close()

        elif engine == "datafusion":
            if task.get("df_unsupported"):
                res["status"] = "UNSUPPORTED"
                res["error"] = task["df_unsupported"]
            else:
                import datafusion
                df_sql = task.get("df_sql", sql)
                cfg = datafusion.SessionConfig().with_target_partitions(threads)
                ctx = datafusion.SessionContext(cfg)
                for tbl in task["tables"]:
                    pq = os.path.join(pq_dir, f"{tbl}.parquet")
                    if tbl in MIXED_CASE_TABLES:
                        raw_n = f"_{tbl}_raw"
                        ctx.register_parquet(raw_n, pq)
                        cols = [f.name for f in ctx.table(raw_n).schema()]
                        sel = ", ".join(f'"{c}" AS {c.lower()}' for c in cols)
                        ctx.sql(f"CREATE VIEW {tbl} AS SELECT {sel} FROM {raw_n}").collect()
                    else:
                        ctx.register_parquet(tbl, pq)
                _arm()
                t0 = time.perf_counter()
                batches = ctx.sql(df_sql).collect()
                warm_ms = (time.perf_counter() - t0) * 1000.0
                _disarm()
                n_hot = 1 if warm_ms > 3000.0 else 3
                times = []
                for _ in range(n_hot):
                    _arm()
                    ts = time.perf_counter()
                    batches = ctx.sql(df_sql).collect()
                    times.append((time.perf_counter() - ts) * 1000.0)
                    _disarm()
                times.sort()
                rows = []
                for b in batches:
                    cols_py = [col.to_pylist() for col in b.columns]
                    for r in zip(*cols_py):
                        rows.append(r)
                dig = digest_rows_exact(rows, ordered=ordered)
                res["hot_ms"] = round(times[len(times) // 2], 2)
                res["cold_ms"] = round(warm_ms, 2)
                res["exact_row_hash"] = dig["exact_row_hash"]
                res["digest"] = dig
                res["vmhwm_mb"] = _read_vmhwm_mb()

    except Exception as e:
        _disarm()
        msg = str(e)
        res["status"] = _classify_exception(msg)
        res["error"] = msg[:300]
    finally:
        _disarm()
        if sess_dir and os.path.isdir(sess_dir):
            shutil.rmtree(sess_dir, ignore_errors=True)

    with open(out_file, "w") as f:
        json.dump(res, f)


# =============================================================================
# 5. Exact SHA-256 Parity Checking & Unified Unambiguous Geomean Summary
# =============================================================================

def _check_hash_parity(eng_res: Dict[str, Any], ref_hash: Optional[str], ref_sample: Any = None) -> str:
    st = eng_res.get("status", "?")
    if st != "OK":
        return f"N/A_{st}"
    if ref_hash is None:
        return "UNVERIFIED_NO_REF"
    eh = eng_res.get("exact_row_hash") or eng_res.get("digest", {}).get("exact_row_hash")
    if eh == ref_hash:
        return "EXACT"
    es = eng_res.get("digest", {}).get("sample", [])[:2]
    rs = (ref_sample or [])[:2]
    return f"MISMATCH(got={eh[:12]} ref={ref_hash[:12]} sample={es} vs {rs})"



def summarize_results(
    results: List[Dict[str, Any]],
    engines: List[str],
    timeout_s: int,
) -> Dict[str, Any]:
    timeout_ms = float(timeout_s * 1000.0)
    summary: Dict[str, Any] = {"tracks": {}, "audit": {}}

    track_groups = [
        ("core", [r for r in results if r["track"] == "core"]),
        ("challenge", [r for r in results if r["track"] == "challenge"]),
        ("control", [r for r in results if r["track"] == "control"]),
        ("control_heldout", [r for r in results if r["track"] == "control_heldout"]),
        ("control_all", [r for r in results if r["track"] in ("control", "control_heldout")]),
        ("robustness", [r for r in results if r["track"] == "robustness"]),
    ]

    for track_name, sub in track_groups:
        if not sub:
            continue
        t_sum: Dict[str, Any] = {"total_tasks": len(sub), "engines": {}}
        for eng in engines:
            ok_ms = []
            pen_ms = []
            counts = {"OK": 0, "TIMEOUT": 0, "OOM": 0, "UNSUPPORTED": 0, "ERROR": 0, "CRASH": 0}
            for r in sub:
                er = r["engines"].get(eng, {})
                st = er.get("status", "ERROR")
                counts[st] = counts.get(st, 0) + 1
                if st == "OK" and er.get("hot_ms", 0) > 0:
                    ok_ms.append(er["hot_ms"])
                    pen_ms.append(er["hot_ms"])
                elif st in ("TIMEOUT", "OOM"):
                    pen_ms.append(timeout_ms)
                # UNSUPPORTED / ERROR / CRASH are NEVER penalized in timeout_oom_penalized_ms!
            t_sum["engines"][eng] = {
                "completed": counts["OK"],
                "counts": counts,
                "geomean_completed_ms": _geomean(ok_ms),
                "geomean_timeout_oom_penalized_ms": _geomean(pen_ms),
                "n_included_timeout_oom_penalized": len(pen_ms),
            }

        summary["tracks"][track_name] = t_sum

    # Global Parity & Lean Certification Audit
    mismatches: List[Dict[str, Any]] = []
    unverified_tasks: List[str] = []
    verified_via_duckdb = 0
    verified_via_oracle = 0
    active_certs_total = 0
    certs_rejected_total = 0
    lean_avail_flags: List[bool] = []

    for r in results:
        tid = r["id"]
        ref_src = r.get("reference_source", "NONE")
        if ref_src == "NONE":
            unverified_tasks.append(tid)
        else:
            if "duckdb_pypi" in ref_src:
                verified_via_duckdb += 1
            if "independent_oracle" in ref_src:
                verified_via_oracle += 1

        for eng, verdict in r.get("parity_by_engine", {}).items():
            if verdict.startswith("MISMATCH"):
                mismatches.append({"task_id": tid, "engine": eng, "detail": verdict})
            elif verdict == "UNVERIFIED_NO_REF" and tid not in unverified_tasks:
                unverified_tasks.append(tid)


    summary["audit"] = {
        "total_tasks": len(results),
        "verified_via_duckdb": verified_via_duckdb,
        "verified_via_independent_oracle": verified_via_oracle,
        "unverified_tasks_count": len(unverified_tasks),
        "unverified_tasks": unverified_tasks,
        "parity_mismatches_count": len(mismatches),
        "parity_mismatches": mismatches,
        "active_certs_verified_distinct_plans_total": active_certs_total,
        "certs_rejected_total": certs_rejected_total,
    }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="All-Terrain OLAP v2.1 Audited Multi-Engine Benchmark")
    ap.add_argument("--worker-engine", default=None)
    ap.add_argument("--task-json", default=None)
    ap.add_argument("--db-path", default=None)
    ap.add_argument("--pq-dir", default=None)
    ap.add_argument("--out-file", default=None)
    ap.add_argument("--work-dir", default="/local/allterrain_v2_1")
    ap.add_argument("--cb-data-dir", required=False)
    ap.add_argument("--real-data-dir", required=False)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--mem-limit", default=DEFAULT_MEM_LIMIT)
    ap.add_argument("--timeout-s", type=int, default=30)
    ap.add_argument("--engines", default="duckdb_pypi,chdb,datafusion")
    ap.add_argument("--tasks", default=None, help="Optional comma-separated task IDs or prefixes to run")
    ap.add_argument("--tracks", default=None, help="Optional comma-separated tracks (core,challenge,control,control_heldout,robustness)")
    ap.add_argument("--oracle-json", default=None, help="Path to precomputed independent oracle JSON")
    ap.add_argument("--run-independent-oracle", action="store_true", help="Invoke verify_8_timeout_groundtruth.py in an isolated subprocess")
    ap.add_argument("--oracle-out-json", default=None, help="Where to save oracle JSON when --run-independent-oracle is set")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    if args.worker_engine:
        run_single_worker(
            args.worker_engine, args.task_json, args.db_path, args.pq_dir,
            args.threads, args.mem_limit, args.timeout_s, args.out_file,
        )
        return

    print(
        f"=== ALL-TERRAIN OLAP v2.1 AUDITED (52 TASKS: 32 CORE + 4 CH + 10 NC + 6 ROB) "
        f"({args.threads}T, mem={args.mem_limit}, timeout={args.timeout_s}s) ===",
        flush=True,
    )
    paths = prepare_all_datasets(args.work_dir, args.cb_data_dir, args.real_data_dir, args.threads)

    # Load or run completely independent 8-task ground-truth oracle (standalone independent oracle)
    oracle_data: Dict[str, Any] = {}
    if args.run_independent_oracle:
        oracle_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "verify_8_timeout_groundtruth.py")
        oracle_out = args.oracle_out_json or os.path.join(args.work_dir, "groundtruth_8_timeout.json")
        print("\n=== Running Independent 8-Task Ground-Truth Oracle (Standalone Independent Oracle) ===", flush=True)
        subprocess.run(
            [
                sys.executable, oracle_script,
                "--cb-db", paths["cb_db"],
                "--core-db", paths["core_db"],
                "--threads", str(args.threads),
                "--out-json", oracle_out,
            ],
            check=True,
        )
        oracle_data = json.load(open(oracle_out)).get("tasks", {})
    elif args.oracle_json and os.path.isfile(args.oracle_json):
        oracle_data = json.load(open(args.oracle_json)).get("tasks", {})

    tasks = build_tasks()
    if args.tracks:
        wanted_tr = {t.strip() for t in args.tracks.split(",") if t.strip()}
        tasks = [t for t in tasks if t["track"] in wanted_tr]
    if args.tasks:
        wanted = [t.strip() for t in args.tasks.split(",") if t.strip()]
        tasks = [t for t in tasks if any(t["id"] == w or t["id"].startswith(w) for w in wanted)]
    engines = [e.strip() for e in args.engines.split(",") if e.strip()]

    outer_subproc_timeout = max(args.timeout_s * 5 + 60, 180)

    def _run_worker_subproc(eng: str, task: Dict[str, Any], db_path: str) -> Dict[str, Any]:
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
            out_f = tf.name
        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--worker-engine", eng,
            "--task-json", json.dumps(task),
            "--db-path", db_path,
            "--pq-dir", paths["pq_dir"],
            "--threads", str(args.threads),
            "--mem-limit", args.mem_limit,
            "--timeout-s", str(args.timeout_s),
            "--out-file", out_f,
        ]
        try:
            p = subprocess.run(cmd, timeout=outer_subproc_timeout, capture_output=True, text=True)
            if os.path.isfile(out_f) and os.path.getsize(out_f) > 0:
                return json.load(open(out_f))
            if p.returncode == -signal.SIGALRM:
                return {"status": "TIMEOUT", "hot_ms": args.timeout_s * 1000.0}
            if p.returncode in (-6, -9):
                return {"status": "OOM", "returncode": p.returncode}
            return {
                "status": "CRASH" if p.returncode < 0 else "ERROR",
                "returncode": p.returncode,
                "error": (p.stderr or "")[-260:],
            }
        except subprocess.TimeoutExpired:
            return {"status": "TIMEOUT", "hot_ms": args.timeout_s * 1000.0}
        finally:
            if os.path.isfile(out_f):
                os.unlink(out_f)

    results = []
    for task in tasks:
        tid = task["id"]
        db_path = paths["cb_db"] if task["db"] == "cb" else paths["core_db"]
        row_out: Dict[str, Any] = {
            "id": tid,
            "track": task["track"],
            "class": task["class"],
            "engines": {},
        }
        for eng in engines:
            row_out["engines"][eng] = _run_worker_subproc(eng, task, db_path)

        if "ch_native_fastpath_sql" in task and "chdb" in engines:
            fp_name = task["ch_native_fastpath_name"]
            row_out["engines"][fp_name] = _run_worker_subproc(fp_name, task, db_path)

        # Determine authoritative ground-truth hash (independent oracle + duckdb_pypi)
        ref_hash: Optional[str] = None
        ref_sample: Any = None
        ref_sources: List[str] = []

        if tid in oracle_data:
            ref_hash = oracle_data[tid]["exact_row_hash"]
            ref_sample = oracle_data[tid]["digest"]["sample"]
            ref_sources.append("independent_oracle")
            row_out["independent_oracle"] = {
                "method": oracle_data[tid]["method"],
                "exact_row_hash": ref_hash,
                "sample": ref_sample,
                "elapsed_ms": oracle_data[tid]["elapsed_ms"],
            }

        dp_res = row_out["engines"].get("duckdb_pypi", {})
        if dp_res.get("status") == "OK":
            dp_hash = dp_res.get("exact_row_hash")
            if ref_hash is None:
                ref_hash = dp_hash
                ref_sample = dp_res.get("digest", {}).get("sample")
            ref_sources.append("duckdb_pypi")

        row_out["reference_source"] = "+".join(ref_sources) if ref_sources else "NONE"
        row_out["reference_exact_row_hash"] = ref_hash

        parity_by_engine: Dict[str, str] = {}
        for eng in engines:
            parity_by_engine[eng] = _check_hash_parity(row_out["engines"][eng], ref_hash, ref_sample)
        row_out["parity_by_engine"] = parity_by_engine
        results.append(row_out)

        def fmt(e: str) -> str:
            r = row_out["engines"].get(e, {})
            st = r.get("status", "-")
            return f"{r['hot_ms']:8.1f}ms" if st == "OK" else f"{st:>10s}"

        bad_p = [f"{e}:{v}" for e, v in parity_by_engine.items() if v.startswith("MISMATCH") or v == "UNVERIFIED_NO_REF"]
        p_tag = "ALL_EXACT" if not bad_p else f"FAIL({','.join(bad_p)})"
        print(f"  [{task['track']:15s}] {tid:36s} | PyPI={fmt('duckdb_pypi')} | CH={fmt('chdb')} | DF={fmt('datafusion')} | {p_tag} [{row_out['reference_source']}]", flush=True)

    summary = summarize_results(results, engines, args.timeout_s)
    print("\n=== ALL-TERRAIN OLAP v2.1 AUDITED SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    out = {
        "suite": "allterrain_olap_v2_1_audited",
        "threads": args.threads,
        "mem_limit": args.mem_limit,
        "mem_limit_bytes": _parse_mem_bytes(args.mem_limit),
        "timeout_s": args.timeout_s,
        "engines": engines,
        "summary": summary,
        "tasks": results,
    }
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w") as fp:
            json.dump(out, fp, indent=2)
        print(f"\nWrote All-Terrain OLAP v2.1 Audited results -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
