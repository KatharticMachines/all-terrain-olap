#!/usr/bin/env python3
"""Fair ClickHouse (chDB 4.5.1 / ClickHouse 26.11) MergeTree baseline on TPC-H SF=10 & ClickBench 10M."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import duckdb

TPCH_TABLES = ["lineitem", "orders", "customer", "part", "partsupp", "supplier", "nation", "region"]


def _read_vmhwm_mb() -> float:
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return round(int(line.split()[1]) / 1024.0, 2)
    except Exception:
        pass
    return 0.0


def _adapt_cb_sql(sql: str) -> str:
    s = sql.replace("STRLEN(", "char_length(")
    s = s.replace(
        "REGEXP_REPLACE(Referer, '^https?://(?:www\\.)?([^/]+)/.*$', '\\1')",
        "replaceRegexpOne(Referer, '^https?://(?:www\\\\.)?([^/]+)/.*$', '\\\\1')",
    )
    return s


def _run_chdb_suite(suite: str, pq_dir: str, cb_queries: str, threads: int, timeout_s: int, out_file: str) -> None:
    import chdb

    if suite == "tpch":
        qcon = duckdb.connect(":memory:")
        qcon.execute("LOAD tpch;")
        queries = [(f"Q{int(r[0])}", str(r[1])) for r in qcon.execute("SELECT query_nr, query FROM tpch_queries() ORDER BY query_nr").fetchall()]
        qcon.close()
    else:
        with open(cb_queries, "r") as f:
            qs = [line.strip().rstrip(";") for line in f if line.strip() and not line.strip().startswith("--")]
        queries = [(f"Q{i}", _adapt_cb_sql(q)) for i, q in enumerate(qs)]

    sess_dir = tempfile.mkdtemp(prefix=f"ch_mt_{suite}_", dir=os.path.dirname(pq_dir))
    results = []
    try:
        sess = chdb.session.Session(sess_dir)
        sess.query(f"SET max_threads = {threads}")
        sess.query("SET max_memory_usage = 42000000000")
        sess.query("SET max_bytes_before_external_group_by = 20000000000")
        sess.query("SET max_bytes_before_external_sort = 20000000000")
        sess.query("SET join_algorithm = 'auto'")
        sess.query(f"SET max_execution_time = {timeout_s}")
        sess.query("SET allow_experimental_analyzer = 1")

        tl0 = time.perf_counter()
        if suite == "tpch":
            for tbl in TPCH_TABLES:
                pq = os.path.join(pq_dir, f"{tbl}.parquet")
                sess.query(f"CREATE TABLE {tbl} ENGINE = MergeTree ORDER BY tuple() AS SELECT * FROM file('{pq}', Parquet)")
        else:
            sess.query(f"CREATE TABLE hits ENGINE = MergeTree ORDER BY tuple() AS SELECT * FROM file('{pq_dir}', Parquet)")
        load_ms = round((time.perf_counter() - tl0) * 1000.0, 1)
        print(f"  [chdb-MergeTree:{suite}] Loaded MergeTree tables in {load_ms}ms", flush=True)

        for qid, sql in queries:
            row = {"q": qid, "status": "OK"}
            try:
                t0 = time.perf_counter()
                raw = sess.query(sql, "JSONCompact").bytes()
                warm_ms = (time.perf_counter() - t0) * 1000.0
                n_hot = 1 if warm_ms > 5000.0 else 3
                times = []
                for _ in range(n_hot):
                    ts = time.perf_counter()
                    raw = sess.query(sql, "JSONCompact").bytes()
                    times.append((time.perf_counter() - ts) * 1000.0)
                times.sort()
                parsed = json.loads(raw.decode("utf-8", errors="ignore"))
                row["hot_ms"] = round(times[len(times) // 2], 2)
                row["cold_ms"] = round(warm_ms, 2)
                row["row_count"] = len(parsed.get("data", []))
            except Exception as e:
                msg = str(e)
                if "timeout" in msg.lower() or "max_execution_time" in msg.lower():
                    row["status"] = "TIMEOUT"
                    row["hot_ms"] = timeout_s * 1000.0
                elif "memory" in msg.lower():
                    row["status"] = "OOM"
                else:
                    row["status"] = "ERROR"
                row["error"] = msg[:220]
            results.append(row)
            print(f"  [chdb-MergeTree:{suite}] {qid:4s} -> {row.get('hot_ms', row['status'])}ms ({row['status']})", flush=True)
            # Flush incrementally so even an exit crash preserves all query timings!
            ok_ms = [r["hot_ms"] for r in results if r["status"] == "OK"]
            with open(out_file, "w") as f:
                json.dump({
                    "suite": suite,
                    "engine": "chdb_mergetree",
                    "load_ms": load_ms,
                    "vmhwm_mb": _read_vmhwm_mb(),
                    "completed": len(ok_ms),
                    "total_queries": len(results),
                    "total_hot_ms": round(sum(ok_ms), 2),
                    "queries": results,
                }, f, indent=2)
        sess.close()
    finally:
        shutil.rmtree(sess_dir, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-suite", default=None)
    ap.add_argument("--pq-dir", default=None)
    ap.add_argument("--cb-queries", required=True)
    ap.add_argument("--cb-data-dir", required=False)
    ap.add_argument("--work-dir", default="/local/ch_mt_paved")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--timeout-s", type=int, default=60)
    ap.add_argument("--out-file", default=None)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    if args.worker_suite:
        _run_chdb_suite(args.worker_suite, args.pq_dir, args.cb_queries, args.threads, args.timeout_s, args.out_file)
        return

    os.makedirs(args.work_dir, exist_ok=True)
    tpch_pq = os.path.join(args.work_dir, "tpch_pq")
    cb_pq = os.path.join(args.work_dir, "cb_pq")
    os.makedirs(tpch_pq, exist_ok=True)
    os.makedirs(cb_pq, exist_ok=True)

    t0 = time.perf_counter()
    con = duckdb.connect(":memory:")
    con.execute(f"SET threads = {args.threads}; LOAD tpch; CALL dbgen(sf=10);")
    for tbl in TPCH_TABLES:
        con.execute(f"COPY {tbl} TO '{os.path.join(tpch_pq, tbl + '.parquet')}' (FORMAT PARQUET)")
    con.close()
    print(f"  [Prep] TPC-H SF=10 Parquets ready in {time.perf_counter()-t0:.1f}s", flush=True)

    t0 = time.perf_counter()
    hits_pq = os.path.join(cb_pq, "hits.parquet")
    con = duckdb.connect(":memory:")
    con.execute(f"SET threads = {args.threads}; SET TimeZone = 'UTC';")
    src_glob = os.path.join(args.cb_data_dir, "hits_*.parquet")
    desc = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{src_glob}', binary_as_string=true)").fetchall()
    sel = []
    for col, ctype, *_ in desc:
        if col == "EventDate":
            sel.append("DATE '1970-01-01' + CAST(EventDate AS INTEGER) AS EventDate")
        elif col == "EventTime":
            sel.append("to_timestamp(CAST(EventTime AS BIGINT)) AS EventTime")
        elif "BLOB" in str(ctype).upper():
            sel.append(f'CAST("{col}" AS VARCHAR) AS "{col}"')
        else:
            sel.append(f'"{col}"')
    con.execute(f"COPY (SELECT {', '.join(sel)} FROM read_parquet('{src_glob}', binary_as_string=true)) TO '{hits_pq}' (FORMAT PARQUET)")
    con.close()
    print(f"  [Prep] ClickBench 10M Parquet ready in {time.perf_counter()-t0:.1f}s", flush=True)

    out = {"threads": args.threads, "timeout_s": args.timeout_s, "suites": {}}
    for suite, pq_p in (("tpch", tpch_pq), ("clickbench", hits_pq)):
        out_f = os.path.join(args.work_dir, f"ch_mt_{suite}.json")
        cmd = [
            sys.executable, os.path.abspath(__file__),
            "--worker-suite", suite,
            "--pq-dir", pq_p,
            "--cb-queries", args.cb_queries,
            "--threads", str(args.threads),
            "--timeout-s", str(args.timeout_s),
            "--out-file", out_f,
        ]
        subprocess.run(cmd, timeout=600)
        if os.path.isfile(out_f):
            out["suites"][suite] = json.load(open(out_f))
            ed = out["suites"][suite]
            print(f"==> SUMMARY chdb-MergeTree [{suite}]: ok={ed['completed']}/{ed['total_queries']}, total={ed['total_hot_ms']}ms, VmHWM={ed['vmhwm_mb']}MB", flush=True)

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"Wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
