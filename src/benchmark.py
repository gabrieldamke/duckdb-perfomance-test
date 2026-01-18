import argparse
import json
import os
import platform
import random
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, asdict
from importlib import metadata
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd
import psutil


DEFAULT_DATASET_SIZES = [1_000_000, 5_000_000, 10_000_000]
DEFAULT_FORMATS = ["csv", "jsonl", "parquet"]
DEFAULT_QUERY_MODE = "both"
READERS = {
    "csv": "read_csv_auto",
    "jsonl": "read_json_auto",
    "parquet": "read_parquet",
}
CANONICAL_SCHEMA = [
    ("id", "BIGINT"),
    ("ts", "TIMESTAMP"),
    ("category", "VARCHAR"),
    ("group_id", "INTEGER"),
    ("value", "DOUBLE"),
]
QUERY_TEMPLATES = [
    ("Q1_groupby", "SELECT category, AVG(value), COUNT(*) FROM {source} GROUP BY category", None),
    ("Q2_filter_10pct", "SELECT COUNT(*) FROM {source} WHERE value > 0.90", 0.10),
    ("Q2_filter_1pct", "SELECT COUNT(*) FROM {source} WHERE value > 0.99", 0.01),
    ("Q3_topk", "SELECT id, value FROM {source} ORDER BY value DESC LIMIT 1000", None),
    ("Q4_join", "SELECT SUM(value * weight) FROM {source} JOIN d USING (group_id) GROUP BY d.group_id", None),
]


def build_queries(source_sql: str) -> List[Tuple[str, str, Optional[float]]]:
    return [(query_id, template.format(source=source_sql), selectivity) for query_id, template, selectivity in QUERY_TEMPLATES]


def normalize_path(path: Path) -> str:
    if os.name == "nt":
        return path.as_posix()
    return str(path)


def sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def reader_sql(fmt: str, path: Path) -> str:
    return f"{READERS[fmt]}({sql_literal(normalize_path(path))})"


def canonical_select(source_sql: str) -> str:
    casts = ", ".join([f"CAST({col} AS {dtype}) AS {col}" for col, dtype in CANONICAL_SCHEMA])
    return f"SELECT {casts} FROM {source_sql}"


@dataclass
class Metric:
    phase: str
    dataset_size: int
    format: str
    run_id: str
    run_index: int
    elapsed_ms: float
    peak_rss_mb: float
    started_at: float
    query_id: Optional[str] = None
    query_selectivity: Optional[float] = None
    query_repeat: Optional[int] = None
    query_order: Optional[int] = None
    experiment: Optional[str] = None
    cache_state: Optional[str] = None
    cache_drop_ok: Optional[bool] = None
    data_profile: Optional[str] = None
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


class MetricsWriter:
    def __init__(self, path: Path, append: bool) -> None:
        mode = "a" if append else "w"
        self._fh = path.open(mode, encoding="utf-8")

    def append(self, metric: Metric) -> None:
        self._fh.write(metric.to_json() + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> "MetricsWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DuckDB performance benchmark harness")
    parser.add_argument("--dataset-sizes", type=str, default=",".join(str(x) for x in DEFAULT_DATASET_SIZES))
    parser.add_argument("--formats", type=str, default=",".join(DEFAULT_FORMATS))
    parser.add_argument("--threads", type=int, default=8, help="Number of DuckDB threads")
    parser.add_argument("--load-runs", type=int, default=3, help="Ingest repetitions; use --drop-cache-cmd for attempted cold")
    parser.add_argument("--query-runs", type=int, default=5, help="Warm-cache query repetitions")
    parser.add_argument(
        "--query-mode",
        type=str,
        default=DEFAULT_QUERY_MODE,
        choices=["in_memory", "over_files", "both"],
        help="Query experiment: in_memory (table t), over_files (read_*), or both",
    )
    parser.add_argument("--output-dir", type=str, default="benchmark_output")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    parser.add_argument(
        "--data-profile",
        type=str,
        default="uniform",
        choices=["uniform", "skew", "messy"],
        help=(
            "Synthetic data profile: uniform (baseline), skew (hot keys + non-uniform values), "
            "messy (nulls in category/value, rare/long categories, bursty timestamps)."
        ),
    )
    parser.add_argument("--drop-cache-cmd", type=str, default=None, help="Optional shell command to clear OS caches")
    parser.add_argument("--drop-cache-strict", action="store_true", help="Fail if the cache drop command fails")
    parser.add_argument("--cpu-affinity", type=str, default=None, help="CPU core list/range for optional pinning (e.g., 0-7)")
    parser.add_argument("--append", action="store_true", help="Append metrics to an existing metrics.jsonl (opt-in)")
    parser.add_argument("--overwrite", action="store_true", help="Delete previous artifacts in output dir")
    return parser.parse_args()


def ensure_output_dir(path: Path, overwrite: bool) -> None:
    if path.exists() and overwrite:
        import shutil

        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _package_version(name: str) -> Optional[str]:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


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


def generate_dataset(num_rows: int, seed: int, profile: str = "uniform") -> pd.DataFrame:
    """Generate synthetic data with controlled distribution profiles.

    Profiles:
        uniform: baseline uniform values and low-cardinality categories.
        skew: hot group_id keys with Zipf-like tail and non-uniform values.
        messy: small null rate (category/value), rare/long categories, and bursty timestamps.
    """
    rng = np.random.default_rng(seed)
    ts_start = np.datetime64("2024-01-01")
    ts_end = np.datetime64("2024-12-31")
    ts_delta = (ts_end - ts_start).astype("timedelta64[s]").astype(int)

    def uniform_timestamps() -> np.ndarray:
        offsets = rng.integers(0, ts_delta, size=num_rows, dtype=np.int64)
        return ts_start + offsets.astype("timedelta64[s]")

    if profile == "uniform":
        timestamps = uniform_timestamps()
        category = rng.choice(["A", "B", "C", "D"], size=num_rows)
        group_id = rng.integers(0, 1000, size=num_rows, dtype=np.int32)
        value = rng.random(num_rows, dtype=np.float64)
    elif profile == "skew":
        timestamps = uniform_timestamps()
        category = rng.choice(
            ["A", "B", "C", "D"],
            size=num_rows,
            p=np.array([0.65, 0.2, 0.1, 0.05], dtype=np.float64),
        )
        hot_ids = np.arange(0, 10, dtype=np.int32)
        hot_mask = rng.random(num_rows) < 0.7
        group_id = np.empty(num_rows, dtype=np.int32)
        hot_count = int(hot_mask.sum())
        if hot_count:
            group_id[hot_mask] = rng.choice(hot_ids, size=hot_count, replace=True)
        cold_count = num_rows - hot_count
        if cold_count:
            cold_pool = np.arange(10, 1000, dtype=np.int32)
            ranks = np.arange(1, len(cold_pool) + 1, dtype=np.float64)
            weights = 1.0 / np.power(ranks, 1.2)
            weights /= weights.sum()
            cold_ids = rng.choice(
                cold_pool,
                size=cold_count,
                replace=True,
                p=weights,
            )
            group_id[~hot_mask] = cold_ids.astype(np.int32)
        value = rng.normal(loc=0.65, scale=0.2, size=num_rows).astype(np.float64)
        value = np.clip(value, 0.0, 1.0)
    elif profile == "messy":
        burst_centers = rng.integers(0, ts_delta, size=5, dtype=np.int64)
        burst_choice = rng.integers(0, len(burst_centers), size=num_rows)
        burst_offsets = burst_centers[burst_choice] + rng.normal(0, 6 * 3600, size=num_rows)
        uniform_offsets = rng.integers(0, ts_delta, size=num_rows, dtype=np.int64)
        use_burst = rng.random(num_rows) < 0.8
        offsets = np.where(use_burst, burst_offsets, uniform_offsets)
        offsets = np.clip(np.rint(offsets), 0, ts_delta - 1).astype(np.int64)
        timestamps = ts_start + offsets.astype("timedelta64[s]")

        categories = np.array(
            [
                "A",
                "B",
                "C",
                "D",
                "category_long_name",
                "category_very_long_name_01",
                "rare_x",
                "rare_y",
            ],
            dtype=object,
        )
        category = rng.choice(
            categories,
            size=num_rows,
            p=np.array([0.24, 0.23, 0.2, 0.2, 0.08, 0.03, 0.01, 0.01], dtype=np.float64),
        )
        group_id = rng.integers(0, 1000, size=num_rows, dtype=np.int32)
        value = rng.random(num_rows, dtype=np.float64)

        null_rate = 0.03
        cat_null = rng.random(num_rows) < null_rate
        val_null = rng.random(num_rows) < null_rate
        if cat_null.any():
            category = category.astype(object)
            category[cat_null] = None
        if val_null.any():
            value = value.astype(np.float64)
            value[val_null] = np.nan
    else:
        raise ValueError(f"Unknown data profile: {profile}")

    data = {
        "id": np.arange(num_rows, dtype=np.int64),
        "ts": timestamps,
        "category": category,
        "group_id": group_id,
        "value": value,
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


def maybe_sync() -> None:
    if hasattr(os, "sync"):
        os.sync()


def maybe_drop_caches(cmd: Optional[str], strict: bool) -> Optional[bool]:
    if not cmd:
        return None
    maybe_sync()
    try:
        subprocess.run(cmd, shell=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except subprocess.CalledProcessError as exc:
        if strict:
            raise RuntimeError(f"cache drop command failed: {exc}") from exc
        print(f"[warn] cache drop command failed: {exc}")
        return False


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
    try:
        fn()
    finally:
        sampler.stop()
    elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000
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
    drop_cache_strict: bool,
    run_id: str,
    run_idx: int,
    metrics: MetricsWriter,
    data_profile: str,
) -> duckdb.DuckDBPyConnection:
    cache_drop_ok = maybe_drop_caches(drop_cache_cmd, drop_cache_strict)
    cache_state = "attempted_cold" if cache_drop_ok is True else "warm_or_unknown"
    con = setup_connection(threads)
    source_sql = canonical_select(reader_sql(fmt, path))

    def _execute() -> None:
        con.execute(f"CREATE OR REPLACE TABLE t AS {source_sql}")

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
            run_id=run_id,
            run_index=run_idx,
            elapsed_ms=elapsed_ms,
            peak_rss_mb=peak_mb,
            started_at=started_at,
            experiment="in_memory",
            cache_state=cache_state,
            cache_drop_ok=cache_drop_ok,
            data_profile=data_profile,
            success=success,
            error=error,
        )
    )
    if not success:
        raise RuntimeError(f"Load failed for {fmt}: {error}")
    return con


def create_over_files_view(con: duckdb.DuckDBPyConnection, fmt: str, path: Path, view_name: str = "v") -> None:
    source_sql = canonical_select(reader_sql(fmt, path))
    con.execute(f"CREATE OR REPLACE VIEW {view_name} AS {source_sql}")


def create_dimension_table(con: duckdb.DuckDBPyConnection, seed: int) -> None:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"group_id": np.arange(0, 1000, dtype=np.int32), "weight": rng.random(1000)})
    con.execute("CREATE OR REPLACE TABLE d AS SELECT * FROM df")


def dump_plans(
    con: duckdb.DuckDBPyConnection,
    plans_dir: Path,
    queries: List[Tuple[str, str, Optional[float]]],
) -> None:
    plans_dir.mkdir(parents=True, exist_ok=True)
    for query_id, sql, _ in queries:
        plan_rows = con.execute(f"EXPLAIN {sql}").fetchall()
        plan_text = "\n".join(str(row[0]) for row in plan_rows)
        (plans_dir / f"{query_id}.txt").write_text(plan_text)


def run_query_workload(
    con: duckdb.DuckDBPyConnection,
    fmt: str,
    dataset_size: int,
    run_id: str,
    query_runs: int,
    metrics: MetricsWriter,
    plans_dir: Path,
    dimension_seed: int,
    shuffle_seed: int,
    queries: List[Tuple[str, str, Optional[float]]],
    experiment: str,
    data_profile: str,
) -> None:
    create_dimension_table(con, seed=dimension_seed)
    dump_plans(con, plans_dir, queries)
    # Warm-up: execute each query once without timing.
    for _, sql, _ in queries:
        con.execute(sql).fetchall()

    rng = random.Random(shuffle_seed)
    for repeat_idx in range(query_runs):
        shuffled = queries.copy()
        rng.shuffle(shuffled)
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
                    run_id=run_id,
                    run_index=repeat_idx,
                    elapsed_ms=elapsed_ms,
                    peak_rss_mb=peak_mb,
                    started_at=started_at,
                    query_id=query_id,
                    query_selectivity=selectivity,
                    query_repeat=repeat_idx,
                    query_order=order_idx,
                    experiment=experiment,
                    data_profile=data_profile,
                    success=success,
                    error=error,
                )
            )
            if not success:
                raise RuntimeError(f"Query {query_id} failed for {fmt}: {error}")


def run_benchmark(args: argparse.Namespace) -> None:
    run_id = uuid.uuid4().hex
    output_dir = Path(args.output_dir)
    metrics_path = output_dir / "metrics.jsonl"
    if output_dir.exists() and metrics_path.exists() and not args.append and not args.overwrite:
        raise RuntimeError(
            f"metrics.jsonl already exists in {output_dir}. Use --append to add a run or --overwrite to start fresh."
        )
    ensure_output_dir(output_dir, overwrite=args.overwrite)
    apply_cpu_affinity(args.cpu_affinity)

    meta = {
        "run_id": run_id,
        "system": gather_system_info(),
        "args": vars(args),
        "data_profile": args.data_profile,
        "duckdb_version": duckdb.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "pyarrow_version": _package_version("pyarrow"),
        "psutil_version": psutil.__version__,
    }
    (output_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    query_mode = args.query_mode
    run_in_memory = query_mode in ("in_memory", "both")
    run_over_files = query_mode in ("over_files", "both")

    dataset_sizes = [int(x) for x in args.dataset_sizes.split(",") if x]
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    if run_in_memory and args.load_runs > 1 and not args.drop_cache_cmd:
        print("[warn] load-runs > 1 without --drop-cache-cmd; ingest cache_state will be warm_or_unknown")

    artifact_root = output_dir / "artifacts"
    artifact_root.mkdir(parents=True, exist_ok=True)

    with MetricsWriter(metrics_path, append=args.append) as metrics:
        for dataset_size in dataset_sizes:
            print(f"[info] generating dataset with {dataset_size} rows")
            df = generate_dataset(dataset_size, seed=args.seed, profile=args.data_profile)
            dataset_dir = artifact_root / f"N{dataset_size}"
            print(f"[info] materializing files under {dataset_dir}")
            materialized = write_materializations(df, dataset_dir, formats)
            maybe_sync()
            materialized_items = list(materialized.items())
            fmt_rng = random.Random(args.seed + dataset_size)
            fmt_rng.shuffle(materialized_items)
            shuffle_seed_over_files = args.seed + dataset_size + 101
            shuffle_seed_in_memory = args.seed + dataset_size + 202
            for fmt, path in materialized_items:
                if run_in_memory:
                    print(f"[info] ingesting {fmt} ({path.name}) with {args.load_runs} runs")
                    con = None
                    for run_idx in range(args.load_runs):
                        keep_for_queries = run_idx == args.load_runs - 1
                        con = load_table(
                            fmt,
                            path,
                            dataset_size=dataset_size,
                            threads=args.threads,
                            drop_cache_cmd=args.drop_cache_cmd,
                            drop_cache_strict=args.drop_cache_strict,
                            run_id=run_id,
                            run_idx=run_idx,
                            metrics=metrics,
                            data_profile=args.data_profile,
                        )
                        if not keep_for_queries and con:
                            con.close()
                    assert con is not None
                    plans_dir = dataset_dir / fmt / "plans" / "in_memory"
                    queries = build_queries("t")
                    run_query_workload(
                        con,
                        fmt=fmt,
                        dataset_size=dataset_size,
                        run_id=run_id,
                        query_runs=args.query_runs,
                        metrics=metrics,
                        plans_dir=plans_dir,
                        dimension_seed=args.seed,
                        shuffle_seed=shuffle_seed_in_memory,
                        queries=queries,
                        experiment="in_memory",
                        data_profile=args.data_profile,
                    )
                    con.close()
                if run_over_files:
                    print(f"[info] querying {fmt} over files with {args.query_runs} warm runs")
                    con = setup_connection(args.threads)
                    plans_dir = dataset_dir / fmt / "plans" / "over_files"
                    create_over_files_view(con, fmt, path, view_name="v")
                    queries = build_queries("v")
                    run_query_workload(
                        con,
                        fmt=fmt,
                        dataset_size=dataset_size,
                        run_id=run_id,
                        query_runs=args.query_runs,
                        metrics=metrics,
                        plans_dir=plans_dir,
                        dimension_seed=args.seed,
                        shuffle_seed=shuffle_seed_over_files,
                        queries=queries,
                        experiment="over_files",
                        data_profile=args.data_profile,
                    )
                    con.close()
    print(f"[done] metrics written to {metrics_path}")


if __name__ == "__main__":
    run_benchmark(parse_args())
