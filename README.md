# All-Terrain OLAP Benchmark

**Beyond the Paved Road: Algorithmic Cliffs, Escape Hatches, and the Two-World Split Tax in Analytical SQL**

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

This repository contains the complete, reproducible artifact for the **All-Terrain OLAP** benchmark study:

- **117 SQL queries across two tracks:**
  - **Paved road (65 queries):** TPC-H SF=10 (22 queries) and ClickBench 10M (43 queries) evaluated on official release binaries of **DuckDB 2.0.1**, **ClickHouse (chDB 4.5.1)**, and **Apache DataFusion 55.0.0**.
  - **Off-road (52 queries):** 32 core queries across 8 standard-SQL analytical classes (cyclic joins, recursive graph traversal, behavioral funnels, iceberg cubes, interval/band joins, Pareto skylines, fan-out/covariance joins, and fuzzy string joins), plus 6 SQL rephrasings, 10 negative controls, and 4 incumbent-strength queries.
- **62,435-statement coverage audit:** Structural AST audit across 6 public SQL corpora (Public BI, ClickBench, TPC-H, TPC-DS, JOB, and SQLStorm) plus Redset telemetry control.
- **8 standalone brute-force reference oracles** for the 8 core tasks defeated by every incumbent at 30 s.
- **63 practitioner escape-hatch evaluations** across 4 strategies (manual SQL rewrites, dedicated graph DBMS Kùzu, Python/C++ library exports via SciPy/NumPy/RapidFuzz/igraph, and vendor dialects/approximate proxies), decomposing export/ingest time, compute time, code bloat, and silent correctness traps.
- **100% macro-verified paper pipeline:** Every single number in `main.pdf` is generated from raw JSONs in `data/` and audited by `scripts/verify_numbers.py` (**4,328 automated checks, 0 failures**).

## Quick Verification

```bash
# Verify every number, table, figure, and prose check against the raw JSONs
python3 scripts/verify_numbers.py

# Regenerate all tables and figures from raw JSONs
python3 scripts/generate_tables.py
python3 scripts/generate_figures.py
```

## Key Files

- `main.pdf` / `main.tex` — Complete paper manuscript
- `data/` — Raw audited benchmark JSONs (16-core Intel Xeon Gold 6444Y)
- `scripts/atdata.py`, `scripts/generate_tables.py`, `scripts/generate_figures.py`, `scripts/verify_numbers.py` — End-to-end reproducible table/figure/verification pipeline
- `figures/` — Publication PDFs (`fig1_coverage_gap.pdf` through `fig4_escape_hatches.pdf`)

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
