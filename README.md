duckdb-performance-test
=======================

This repository implements the full experimental harness described in the benchmark spec.  
It contains everything needed to generate datasets, materialize CSV/JSONL/Parquet files, run
DuckDB ingest/query workloads, capture metrics, and post-process the results with the exact
statistical treatment outlined below.

Key entrypoints
- Benchmark runner: `src/benchmark.py`
- Analysis and plotting: `src/analysis.py`
- Python environment: `requirements.txt` (DuckDB 1.4.0 pinned)

----------------------------------------------------------------------
Section A – Experimental Setup
----------------------------------------------------------------------
Hardware
- Run on a single machine (local PC or VPS). Record the CPU brand/model, #physical/#logical cores,
  base/turbo clocks, RAM capacity, storage type (SATA/NVMe), and cache sizes.
- The benchmark automatically snapshots CPU info, RAM, and process metadata into
  `benchmark_output/meta.json`.

Operating System
- Target OS: Ubuntu 22.04 LTS (Linux kernel 5.15) on 64-bit.
- Before running, set the CPU governor to `performance` and stop background services to reduce jitter.
  Example: `sudo cpupower frequency-set -g performance`.

DuckDB Runtime
- Uses DuckDB 1.4.0 (pinned in `requirements.txt`).
- Multithreading is fixed via the `--threads` flag (defaults to 8). Internally the harness issues both
  `PRAGMA threads=...` and `SET threads TO ...` to keep DuckDB deterministic.

Process Affinity
- Optional pinning through `--cpu-affinity` (e.g., `0-7`). This can be used on systems where isolating
  CPU cores measurably reduces noise.

I/O Cache Policy
- Cold-cache vs. warm-cache is controlled via `--load-runs` and `--drop-cache-cmd`.
- For strict cold-cache loads, pass `--drop-cache-cmd "sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'"`.
  The harness executes the command prior to each load run.

----------------------------------------------------------------------
Section B – Datasets and Schema
----------------------------------------------------------------------
- Synthetic dataset generated per run using `src/benchmark.py::generate_dataset`.
- Schema:
  - `id` BIGINT – monotonically increasing identifier.
  - `ts` TIMESTAMP – uniform over 2024.
  - `category` VARCHAR – {A,B,C,D}.
  - `group_id` INTEGER – [0, 999].
  - `value` DOUBLE – Uniform(0,1).
- Dataset sizes configurable via `--dataset-sizes` (comma-separated). Defaults: 1M, 5M, 10M rows.
- All formats are derived from the same in-memory DataFrame, keeping logical parity.
- (Future extension) You can add public datasets (e.g., NYC Taxi) by replacing `generate_dataset`.

----------------------------------------------------------------------
Section C – File Materialization
----------------------------------------------------------------------
Implemented by `write_materializations`:
- CSV – comma-delimited, UTF-8, header included.
- JSON Lines – UTF-8, ISO 8601 timestamps, written with `orient="records"`.
- Parquet – columnar layout with ZSTD compression, row group size approximated to ~128 MB,
  dictionary encoding on low-cardinality columns.
- Each dataset size lives under `benchmark_output/artifacts/N*/`. Files are placed in a per-format
  directory, e.g., `.../N1000000/csv/data.csv`, `.../N1000000/parquet/data.parquet`.
- After writing, byte sizes are recorded in `artifacts/N*/filesizes.json`.

----------------------------------------------------------------------
Section D – Workloads
----------------------------------------------------------------------
Two experiments per dataset - format (select via `--query-mode`):

1. Query-over-files (format benchmark)
   ```
   SELECT ... FROM read_f('path');
   ```
   where `read_f` is `read_csv_auto`, `read_json_auto`, or `read_parquet`.
   Measures parser/decompression/I/O/scan and pushdown/pruning behavior.
   A view `v` is created once per dataset/format with canonical CASTs to keep schema identical across formats.
   Plans are stored under `artifacts/N*/<format>/plans/over_files`.

2. Ingest + in-memory queries (pipeline benchmark)
   ```
   CREATE OR REPLACE TABLE t AS SELECT * FROM read_f('path');
   SELECT ... FROM t;
   ```
   Load metrics capture elapsed wall time + peak RSS (psutil sampler @10 ms).
   Ingest uses the same canonical CASTs to keep schemas aligned across formats.
   The file is not scanned during queries; they run on the DuckDB table.
   Plans are stored under `artifacts/N*/<format>/plans/in_memory`.

Query workload (same in both experiments)
   - Q1 Aggregation: `GROUP BY category`.
   - Q2 Filter (10% / 1% selectivity) on `value`.
   - Q3 Top-k ordering (`ORDER BY value DESC LIMIT 1000`).
   - Q4 Join against a dimension table `d(group_id, weight)` of ~1k rows.
   - Each query runs once as warm-up, then `--query-runs` timed repetitions with random order
     shuffling to limit temporal bias.
----------------------------------------------------------------------
Section E – Measurement Protocol
----------------------------------------------------------------------
- Timing uses `time.perf_counter_ns()` (nanosecond resolution); stored as milliseconds.
- Memory sampling polls `psutil.Process.rss` every 10 ms to approximate peak usage.
- Cache states:
  - `--load-runs` loops enforce cold cache for ingest (optionally combined with `--drop-cache-cmd`).
  - `--drop-cache-strict` turns cache drops into a hard error instead of a warning.
  - Query-over-files reads directly from the files; cache state depends on the OS and any cache drop policy.
  - In-memory queries run after the final load on the DuckDB table.
- Randomization: query order is reshuffled per repetition with deterministic seeds; format order is shuffled per dataset.
- Threading: bound by `--threads`.
- Outliers: detected during analysis using IQR (1.5× rule) per phase/dataset/format/query group.
- Logging: every measured block emits a JSON line to `benchmark_output/metrics.jsonl`.
- Safety: if `metrics.jsonl` already exists, the run fails unless you use `--append` or `--overwrite`.

----------------------------------------------------------------------
Section F – Statistical Analysis
----------------------------------------------------------------------
`src/analysis.py` produces:
- Record-level augmentation with Cohen's d and speedup vs. CSV baseline.
- Outlier flags (`iqr_outlier`).
- Paired t-tests with Holm-Bonferroni adjusted p-values (`p_value_adj`).
- Run isolation by `run_id`; use `--run-id` to select a single run or get per-run subfolders when multiple run_ids exist.
- Aggregated stats (mean/median/std/95% CI) grouped by run_id, phase, experiment, dataset size, format, query,
  and selectivity.
- Geometric mean speedups (`geomean_speedups.csv`) per run_id/phase/experiment/query/dataset/format.
- Optional plots (bar charts/violin) when Matplotlib/Seaborn are installed (`--plots`).

----------------------------------------------------------------------
Section G – Outputs & Reporting
----------------------------------------------------------------------
Artifacts (per run):
- `benchmark_output/metrics.jsonl` - raw measurements (includes `experiment` and `run_id` labels).
- `benchmark_output/meta.json` - hardware snapshot + CLI args (includes `run_id`).
- `benchmark_output/artifacts/...` - generated files, plan dumps (per experiment), file sizes.
- `benchmark_output/analysis/summary.csv` – aggregated stats.
- `benchmark_output/analysis/metrics_enriched.parquet` – metrics with speedups/effect sizes/outlier flags.
- `benchmark_output/analysis/geomean_speedups.csv` – geometric speedups per group.
- Plot PNGs (if plotting deps installed).

----------------------------------------------------------------------
Windows run guide (PowerShell)
----------------------------------------------------------------------
The harness works on native Windows 10/11 (64-bit) as long as Python 3.12+ is installed. WSL is still
preferred for closer parity with the Ubuntu spec, but native runs are supported.

1) Install Python: Download the x64 installer from python.org, enable “Add python.exe to PATH”, then
   verify with `python --version`.
2) Create and activate a virtualenv:
   ```
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```
3) Run the benchmark (single line for PowerShell/CMD):
   ```
   .\.venv\Scripts\python.exe src\benchmark.py --dataset-sizes 1000000,5000000,10000000 --formats csv,jsonl,parquet --threads 8 --load-runs 3 --query-runs 5 --query-mode both --output-dir benchmark_output
   ```
   - Drop-cache automation is Linux-only; on Windows you typically run without cache flushes or reboot
     between cold-cache repetitions if needed.
   - Set Windows Power Plan to “High performance” to reduce frequency scaling. `--cpu-affinity` still
     works for pinning the process to specific cores.
4) Analyze results:
   ```
   .\.venv\Scripts\python.exe src\analysis.py --metrics benchmark_output --out benchmark_output\analysis --baseline csv --plots
   ```
5) Outputs will appear under `benchmark_output\...` using Windows paths. Keep `meta.json` for hardware
   documentation.

----------------------------------------------------------------------
Section H – Reproducibility Checklist
----------------------------------------------------------------------
1. Install system deps (Ubuntu 22.04, Python 3.12, `python3.12-venv`).
2. Create a virtualenv and install requirements (`python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt`).
3. Configure CPU governor + (optional) affinity per Section A.
4. Run benchmark (example small run):
   ```
   .venv/bin/python src/benchmark.py \
     --dataset-sizes 1000000,5000000,10000000 \
     --formats csv,jsonl,parquet \
     --threads 8 \
     --load-runs 3 \
     --query-runs 5 \
     --query-mode both \
     --output-dir benchmark_output
   ```
5. Analyze:
   ```
   .venv/bin/python src/analysis.py \
     --metrics benchmark_output \
     --out benchmark_output/analysis \
     --baseline csv
   ```
6. Archive `benchmark_output`, `requirements.txt`, `src/`, and this README alongside OS/CPU notes.

Everything above satisfies the experimental spec; adjust CLI knobs (dataset sizes, threads, cache
flush command, affinity) to match the exact environment (local PC vs. VPS). Document storage type
(SATA/NVMe) and any deviations directly in the report using the collected meta.json snapshot.


