import argparse
import math
from pathlib import Path
from typing import Iterable, List

import numpy as np
import pandas as pd
from scipy import stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Post-process DuckDB benchmark metrics")
    parser.add_argument("--metrics", required=True, help="Path to metrics.jsonl or output directory")
    parser.add_argument("--out", required=True, help="Output directory for analysis artifacts")
    parser.add_argument("--baseline", default="csv", help="Baseline format for speedups/effect sizes")
    parser.add_argument("--plots", action="store_true", help="Emit simple bar/violin plots (requires matplotlib/seaborn)")
    return parser.parse_args()


def load_metrics(path: str) -> pd.DataFrame:
    p = Path(path)
    if p.is_dir():
        p = p / "metrics.jsonl"
    df = pd.read_json(p, lines=True)
    if "query_id" not in df.columns:
        df["query_id"] = np.nan
    return df


def mark_outliers(df: pd.DataFrame, group_cols: List[str], value_col: str = "elapsed_ms") -> pd.Series:
    outlier_flags = pd.Series(False, index=df.index)
    for _, group in df.groupby(group_cols, dropna=False):
        values = group[value_col].dropna()
        if len(values) < 4:
            continue
        q1 = np.percentile(values, 25)
        q3 = np.percentile(values, 75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_flags.loc[group.index] = (group[value_col] < lower) | (group[value_col] > upper)
    return outlier_flags


def cohens_d(a: Iterable[float], b: Iterable[float]) -> float:
    a = np.array(list(a))
    b = np.array(list(b))
    if len(a) < 2 or len(b) < 2:
        return math.nan
    pooled_std = math.sqrt(((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1)) / (a.size + b.size - 2))
    if pooled_std == 0:
        return 0.0
    return (a.mean() - b.mean()) / pooled_std


def paired_ttest(a: Iterable[float], b: Iterable[float]) -> float:
    a = np.array(list(a))
    b = np.array(list(b))
    n = min(len(a), len(b))
    if n < 2:
        return math.nan
    stat = stats.ttest_rel(a[:n], b[:n], nan_policy="omit")
    return float(stat.pvalue)


def add_comparisons(df: pd.DataFrame, baseline: str) -> pd.DataFrame:
    df = df.copy()
    df["speedup_vs_baseline"] = np.nan
    df["cohens_d"] = np.nan
    df["p_value"] = np.nan
    group_cols = ["phase", "dataset_size", "query_id", "query_selectivity"]
    for _, group in df.groupby(group_cols, dropna=False):
        base_vals = group[group["format"] == baseline]["elapsed_ms"]
        if base_vals.empty:
            continue
        base_median = base_vals.median()
        for fmt, sub in group.groupby("format"):
            if fmt == baseline:
                continue
            df.loc[sub.index, "speedup_vs_baseline"] = base_median / sub["elapsed_ms"]
            df.loc[sub.index, "cohens_d"] = cohens_d(base_vals, sub["elapsed_ms"])
            df.loc[sub.index, "p_value"] = paired_ttest(base_vals, sub["elapsed_ms"])
    return df


def aggregate_stats(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    records = []
    for keys, group in df.groupby(group_cols, dropna=False):
        values = group["elapsed_ms"].values
        mean = values.mean()
        median = np.median(values)
        std = values.std(ddof=1) if len(values) > 1 else 0.0
        ci = 1.96 * std / math.sqrt(len(values)) if len(values) > 1 else math.nan
        rec = dict(zip(group_cols, keys if isinstance(keys, tuple) else (keys,)))
        rec.update(
            {
                "count": len(values),
                "mean_ms": mean,
                "median_ms": median,
                "std_ms": std,
                "ci95_ms": ci,
            }
        )
        rec["iqr_outliers"] = int(group.get("iqr_outlier", pd.Series(dtype=bool)).sum())
        rec["speedup_vs_baseline"] = group["speedup_vs_baseline"].dropna().mean() if "speedup_vs_baseline" in group else math.nan
        rec["cohens_d"] = group["cohens_d"].dropna().mean() if "cohens_d" in group else math.nan
        rec["p_value"] = group["p_value"].dropna().mean() if "p_value" in group else math.nan
        records.append(rec)
    return pd.DataFrame(records)


def geometric_mean_speedups(df: pd.DataFrame, baseline: str) -> pd.DataFrame:
    group_cols = ["phase", "query_id", "dataset_size", "query_selectivity"]
    summary_cols = group_cols + ["format"]
    agg = (
        df[df["format"] != baseline]
        .groupby(summary_cols, dropna=False)["speedup_vs_baseline"]
        .apply(lambda s: s.dropna().mean())
        .reset_index(name="speedup_vs_baseline")
    )
    geomean_records = []
    for fmt, group in agg.groupby("format"):
        vals = group["speedup_vs_baseline"].dropna()
        if len(vals) == 0:
            continue
        geomean = float(np.exp(np.log(vals).mean()))
        geomean_records.append({"format": fmt, "geomean_speedup": geomean})
    return pd.DataFrame(geomean_records)


def maybe_plot(df: pd.DataFrame, out_dir: Path, baseline: str) -> None:
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except Exception:
        print("[warn] plotting skipped (matplotlib/seaborn not available)")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------
    # ORDEM CORRETA DAS QUERIES
    # -------------------------
    order = [
        "Q1_groupby",
        "Q2_filter_1pct",
        "Q2_filter_10pct",
        "Q3_topk",
        "Q4_join",
    ]

    # -------------------------
    # 1) LOAD TIMES (barplot)
    # -------------------------
    plt.figure(figsize=(10, 6))
    load_df = df[df["phase"] == "load"]

    sns.barplot(
        data=load_df,
        x="dataset_size",
        y="elapsed_ms",
        hue="format",
        estimator=np.median,
        errorbar="sd",
        hue_order=["parquet", "csv", "jsonl"]
    )

    plt.title("Load time by format (median, ms)")
    plt.tight_layout()
    plt.savefig(out_dir / "load_times.png", dpi=200)
    plt.close()

    # -------------------------
    # 2) QUERY LATENCIES (violinplot)
    # -------------------------
    subset = df[df["phase"] == "query"]

    plt.figure(figsize=(10, 6))
    sns.violinplot(
        data=subset,
        x="query_id",
        y="elapsed_ms",
        hue="format",
        split=True,
        cut=0,
        inner="quartile",
        order=order,
    )
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(out_dir / "query_latencies.png", dpi=200)
    plt.close()

def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_metrics(args.metrics)
    df["iqr_outlier"] = mark_outliers(
        df,
        group_cols=["phase", "dataset_size", "format", "query_id", "query_selectivity"],
    )
    df = add_comparisons(df, baseline=args.baseline)

    summary = aggregate_stats(
        df,
        group_cols=["phase", "dataset_size", "format", "query_id", "query_selectivity"],
    )
    geomean = geometric_mean_speedups(df, baseline=args.baseline)

    df.to_parquet(out_dir / "metrics_enriched.parquet", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    geomean.to_csv(out_dir / "geomean_speedups.csv", index=False)

    if args.plots:
        maybe_plot(df, out_dir, baseline=args.baseline)

    print(f"[done] wrote analysis outputs to {out_dir}")


if __name__ == "__main__":
    main()
