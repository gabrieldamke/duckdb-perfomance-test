import argparse
import json
import os
import platform
import random
import subprocess
import threading
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd
import psutil


DEFAULT_DATASET_SIZES = [1_000_000, 5_000_000, 10_000_000]
DEFAULT_FORMATS = ["csv", "jsonl", "parquet"]
QUERY_ORDER = [
    ("Q1_groupby", "SELECT category, AVG(value), COUNT(*) FROM t GROUP BY category", None),
    ("Q2_filter_10pct", "SELECT COUNT(*) FROM t WHERE value > 0.90", 0.10),
    ("Q2_filter_1pct", "SELECT COUNT(*) FROM t WHERE value > 0.99", 0.01),
    ("Q3_topk", "SELECT id, value FROM t ORDER BY value DESC LIMIT 1000", None),
    ("Q4_join", "SELECT SUM(value * weight) FROM t JOIN d USING (group_id) GROUP BY d.group_id", None),
]


@dataclass
class Metric:
    phase: str
    dataset_size: int
    format: str
    run_index: int
    elapsed_ms: float
    peak_rss_mb: float
    started_at: float
    query_id: Optional[str] = None
    query_selectivity: Optional[float] = None
    query_repeat: Optional[int] = None
    query_order: Optional[int] = None
    success: bool = True
    error: Optional[str] = None

    def to_json(self) -> str:
        payload = asdict(self)
        return json.dumps(payload, ensure_ascii=False)


class MemorySampler:
    """Sample RSS every 10 ms to approximate peak memory usage."""

    def __init__(self, interval: float = 0.01, process: Optional[psutil.Process] = None):
        self.interval = interval
        self.process = process or psutil.Process()
        self._peak = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                rss = self.process.memory_info().rss
                if rss > self._peak:
                    self._peak = rss
            except psutil.NoSuchProcess:
                break
            time.sleep(self.interval)

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)

    @property
    def peak_mb(self) -> float:
        return self._peak / (1024 * 1024)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DuckDB performance benchmark harness")
    parser.add_argument("--dataset-sizes", type=str, default=",".join(str(x) for x in DEFAULT_DATASET_SIZES))
    parser.add_argument("--formats", type=str, default=",".join(DEFAULT_FORMATS))
    parser.add_argument("--threads", type=int, default=8, help="Number of DuckDB threads")
    parser.add_argument("--load-runs", type=int, default=3, help="Cold-cache ingest repetitions")
    parser.add_argument("--query-runs", type=int, default=5, help="Warm-cache query repetitions")
    parser.add_argument("--output-dir", type=str, default="benchmark_output")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    parser.add_argument("--drop-cache-cmd", type=str, default=None, help="Optional shell command to clear OS caches")
    parser.add_argument("--cpu-affinity", type=str, default=None, help="CPU core list/range for optional pinning (e.g., 0-7)")
    parser.add_argument("--overwrite", action="store_true", help="Delete previous artifacts in output dir")
    return parser.parse_args()


def ensure_output_dir(path: Path, overwrite: bool) -> None:
    if path.exists() and overwrite:
        import shutil

        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def gather_system_info() -> Dict:
    cpu_info = _read_cpuinfo()
    vm = psutil.virtual_memory()
    return {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "hostname": platform.node(),
        "cpu": cpu_info,
        "memory_gb": round(vm.total / (1024 ** 3), 3),
        "boot_time": psutil.boot_time(),
        "logical_cpus": psutil.cpu_count(logical=True),
        "physical_cpus": psutil.cpu_count(logical=False),
    }


def _read_cpuinfo() -> Dict:
    cpuinfo_path = Path("/proc/cpuinfo")
    if not cpuinfo_path.exists():
        return {}
    model_name = None
    cache_size = None
    with cpuinfo_path.open() as fh:
        for line in fh:
            if line.startswith("model name") and not model_name:
                model_name = line.split(":", 1)[1].strip()
            if line.startswith("cache size") and not cache_size:
                cache_size = line.split(":", 1)[1].strip()
    return {"model": model_name, "cache_size": cache_size}


def generate_dataset(num_rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts_start = np.datetime64("2024-01-01")
    ts_end = np.datetime64("2024-12-31")
    ts_delta = (ts_end - ts_start).astype("timedelta64[s]").astype(int)
    timestamps = ts_start + rng.integers(0, ts_delta, size=num_rows).astype("timedelta64[s]")
    data = {
        "id": np.arange(num_rows, dtype=np.int64),
        "ts": timestamps,
        "category": rng.choice(["A", "B", "C", "D"], size=num_rows),
        "group_id": rng.integers(0, 1000, size=num_rows, dtype=np.int32),
        "value": rng.random(num_rows, dtype=np.float64),
    }
    return pd.DataFrame(data)


def _approx_row_group_size(df: pd.DataFrame, target_bytes: int = 128 * 1024 * 1024) -> int:
    bytes_per_row = max(1, int(df.memory_usage(deep=True).sum() / len(df)))
    return max(1, target_bytes // bytes_per_row)


def write_materializations(df: pd.DataFrame, root: Path, formats: List[str]) -> Dict[str, Path]:
    root.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    if "csv" in formats:
        fmt_dir = root / "csv"
        fmt_dir.mkdir(exist_ok=True)
        path = fmt_dir / "data.csv"
        df.to_csv(path, index=False)
        paths["csv"] = path
    if "jsonl" in formats:
        fmt_dir = root / "jsonl"
        fmt_dir.mkdir(exist_ok=True)
        path = fmt_dir / "data.jsonl"
        df.to_json(path, orient="records", lines=True, date_format="iso")
        paths["jsonl"] = path
    if "parquet" in formats:
        fmt_dir = root / "parquet"
        fmt_dir.mkdir(exist_ok=True)
        path = fmt_dir / "data.parquet"
        row_group_size = _approx_row_group_size(df)
        df.to_parquet(
            path,
            engine="pyarrow",
            compression="zstd",
            index=False,
            row_group_size=row_group_size,
        )
        paths["parquet"] = path
    filesizes = {fmt: paths[fmt].stat().st_size for fmt in paths}
    (root / "filesizes.json").write_text(json.dumps(filesizes, indent=2))
    return paths


def maybe_drop_caches(cmd: Optional[str]) -> None:
    if not cmd:
        return
    try:
        subprocess.run(cmd, shell=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError as exc:
        print(f"[warn] cache drop command failed: {exc}")


def apply_cpu_affinity(affinity: Optional[str]) -> None:
    if not affinity:
        return
    try:
        process = psutil.Process()
        cpus: List[int] = []
        for part in affinity.split(","):
            if "-" in part:
                start, end = part.split("-", 1)
                cpus.extend(range(int(start), int(end) + 1))
            else:
                cpus.append(int(part))
        process.cpu_affinity(cpus)
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] could not set CPU affinity ({affinity}): {exc}")


def timed_block(fn: Callable[[], None]) -> Tuple[float, float]:
    sampler = MemorySampler()
    sampler.start()
    start = time.perf_counter_ns()
    fn()
    elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000
    sampler.stop()
    return elapsed_ms, sampler.peak_mb


def setup_connection(threads: int) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(database=":memory:")
    con.execute(f"PRAGMA threads={threads}")
    con.execute(f"SET threads TO {threads}")
    return con


def load_table(
    fmt: str,
    path: Path,
    dataset_size: int,
    threads: int,
    drop_cache_cmd: Optional[str],
    run_idx: int,
    metrics: List[Metric],
) -> duckdb.DuckDBPyConnection:
    maybe_drop_caches(drop_cache_cmd)
    con = setup_connection(threads)
    read_expr = {
        "csv": "read_csv_auto(?)",
        "jsonl": "read_json_auto(?)",
        "parquet": "read_parquet(?)",
    }[fmt]

    def _execute() -> None:
        con.execute(f"CREATE OR REPLACE TABLE t AS SELECT * FROM {read_expr}", [str(path)])

    started_at = time.time()
    success = True
    error: Optional[str] = None
    elapsed_ms = 0.0
    peak_mb = 0.0
    try:
        elapsed_ms, peak_mb = timed_block(_execute)
    except Exception as exc:  # noqa: BLE001
        success = False
        error = str(exc)
    metrics.append(
        Metric(
            phase="load",
            dataset_size=dataset_size,
            format=fmt,
            run_index=run_idx,
            elapsed_ms=elapsed_ms,
            peak_rss_mb=peak_mb,
            started_at=started_at,
            success=success,
            error=error,
        )
    )
    if not success:
        raise RuntimeError(f"Load failed for {fmt}: {error}")
    return con


def create_dimension_table(con: duckdb.DuckDBPyConnection, seed: int) -> None:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"group_id": np.arange(0, 1000, dtype=np.int32), "weight": rng.random(1000)})
    con.execute("CREATE OR REPLACE TABLE d AS SELECT * FROM df")


def dump_plans(con: duckdb.DuckDBPyConnection, plans_dir: Path) -> None:
    plans_dir.mkdir(parents=True, exist_ok=True)
    for query_id, sql, _ in QUERY_ORDER:
        plan_rows = con.execute(f"EXPLAIN {sql}").fetchall()
        plan_text = "\n".join(str(row[0]) for row in plan_rows)
        (plans_dir / f"{query_id}.txt").write_text(plan_text)


def run_query_workload(
    con: duckdb.DuckDBPyConnection,
    fmt: str,
    dataset_size: int,
    query_runs: int,
    metrics: List[Metric],
    plans_dir: Path,
    seed: int,
) -> None:
    create_dimension_table(con, seed=seed)
    dump_plans(con, plans_dir)
    # Warm-up: execute each query once without timing.
    for _, sql, _ in QUERY_ORDER:
        con.execute(sql).fetchall()

    for repeat_idx in range(query_runs):
        shuffled = QUERY_ORDER.copy()
        random.shuffle(shuffled)
        for order_idx, (query_id, sql, selectivity) in enumerate(shuffled):
            started_at = time.time()
            success = True
            error: Optional[str] = None
            elapsed_ms = 0.0
            peak_mb = 0.0
            try:
                elapsed_ms, peak_mb = timed_block(lambda: con.execute(sql).fetchall())
            except Exception as exc:  # noqa: BLE001
                success = False
                error = str(exc)
            metrics.append(
                Metric(
                    phase="query",
                    dataset_size=dataset_size,
                    format=fmt,
                    run_index=repeat_idx,
                    elapsed_ms=elapsed_ms,
                    peak_rss_mb=peak_mb,
                    started_at=started_at,
                    query_id=query_id,
                    query_selectivity=selectivity,
                    query_repeat=repeat_idx,
                    query_order=order_idx,
                    success=success,
                    error=error,
                )
            )
            if not success:
                raise RuntimeError(f"Query {query_id} failed for {fmt}: {error}")


def write_metrics(metrics: List[Metric], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a") as fh:
        for m in metrics:
            fh.write(m.to_json() + "\n")


def run_benchmark(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    output_dir = Path(args.output_dir)
    ensure_output_dir(output_dir, overwrite=args.overwrite)
    apply_cpu_affinity(args.cpu_affinity)

    meta = {"system": gather_system_info(), "args": vars(args), "duckdb_version": duckdb.__version__}
    (output_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    metrics_buffer: List[Metric] = []

    dataset_sizes = [int(x) for x in args.dataset_sizes.split(",") if x]
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]

    artifact_root = output_dir / "artifacts"
    artifact_root.mkdir(parents=True, exist_ok=True)

    for dataset_size in dataset_sizes:
        print(f"[info] generating dataset with {dataset_size} rows")
        df = generate_dataset(dataset_size, seed=args.seed)
        dataset_dir = artifact_root / f"N{dataset_size}"
        print(f"[info] materializing files under {dataset_dir}")
        materialized = write_materializations(df, dataset_dir, formats)
        for fmt, path in materialized.items():
            print(f"[info] ingesting {fmt} ({path.name}) with {args.load_runs} cold runs")
            con: Optional[duckdb.DuckDBPyConnection] = None
            for run_idx in range(args.load_runs):
                keep_for_queries = run_idx == args.load_runs - 1
                con = load_table(
                    fmt,
                    path,
                    dataset_size=dataset_size,
                    threads=args.threads,
                    drop_cache_cmd=args.drop_cache_cmd,
                    run_idx=run_idx,
                    metrics=metrics_buffer,
                )
                if not keep_for_queries and con:
                    con.close()
            assert con is not None
            plans_dir = dataset_dir / fmt / "plans"
            run_query_workload(
                con,
                fmt=fmt,
                dataset_size=dataset_size,
                query_runs=args.query_runs,
                metrics=metrics_buffer,
                plans_dir=plans_dir,
                seed=args.seed,
            )
            con.close()
    write_metrics(metrics_buffer, output_dir / "metrics.jsonl")
    print(f"[done] metrics written to {output_dir/'metrics.jsonl'}")


if __name__ == "__main__":
    run_benchmark(parse_args())
