import argparse
import math
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

LEGACY_RUN_ID = "legacy"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Post-process DuckDB benchmark metrics")
    parser.add_argument("--metrics", required=True, help="Path to metrics.jsonl or output directory")
    parser.add_argument("--out", required=True, help="Output directory for analysis artifacts")
    parser.add_argument("--baseline", default="csv", help="Baseline format for speedups/effect sizes")
    parser.add_argument("--run-id", default=None, help="Analyze a single run_id (optional)")
    parser.add_argument("--plots", action="store_true", help="Emit simple bar/violin plots (requires matplotlib/seaborn)")
    return parser.parse_args()


def load_metrics(path: str) -> pd.DataFrame:
    p = Path(path)
    if p.is_dir():
        p = p / "metrics.jsonl"
    df = pd.read_json(p, lines=True)
    if "run_id" not in df.columns:
        df["run_id"] = LEGACY_RUN_ID
    else:
        df["run_id"] = df["run_id"].fillna(LEGACY_RUN_ID)
    if "query_id" not in df.columns:
        df["query_id"] = np.nan
    if "experiment" not in df.columns:
        df["experiment"] = "in_memory"
    else:
        df["experiment"] = df["experiment"].fillna("in_memory")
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


def cohens_d_paired(a: Iterable[float], b: Iterable[float]) -> float:
    a = np.array(list(a), dtype=float)
    b = np.array(list(b), dtype=float)
    if len(a) < 2 or len(b) < 2:
        return math.nan
    diffs = a - b
    std = diffs.std(ddof=1)
    if std == 0:
        return 0.0
    return diffs.mean() / std


def paired_ttest(a: Iterable[float], b: Iterable[float]) -> float:
    a = np.array(list(a), dtype=float)
    b = np.array(list(b), dtype=float)
    if len(a) < 2 or len(b) < 2:
        return math.nan
    if len(a) != len(b):
        n = min(len(a), len(b))
        a = a[:n]
        b = b[:n]
    stat = stats.ttest_rel(a, b, nan_policy="omit")
    return float(stat.pvalue)


def pairing_columns(phase: str, group: pd.DataFrame) -> List[str]:
    if phase == "load":
        return ["run_index"] if "run_index" in group.columns else []
    pair_cols: List[str] = []
    if "query_repeat" in group.columns:
        pair_cols.append("query_repeat")
    if "query_id" in group.columns and group["query_id"].notna().any():
        pair_cols.append("query_id")
    return pair_cols


def paired_values(base: pd.DataFrame, other: pd.DataFrame, pair_cols: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    if not pair_cols:
        return np.array([]), np.array([])
    base_dupes = base.duplicated(subset=pair_cols)
    other_dupes = other.duplicated(subset=pair_cols)
    if base_dupes.any() or other_dupes.any():
        raise ValueError(
            "Duplicate pairing keys detected; cannot do 1:1 pairing. "
            f"keys={pair_cols}, base_duplicates={int(base_dupes.sum())}, other_duplicates={int(other_dupes.sum())}"
        )
    left = base[pair_cols + ["elapsed_ms"]].rename(columns={"elapsed_ms": "elapsed_ms_base"})
    right = other[pair_cols + ["elapsed_ms"]].rename(columns={"elapsed_ms": "elapsed_ms_other"})
    merged = left.merge(right, on=pair_cols, how="inner", validate="one_to_one")
    return merged["elapsed_ms_base"].to_numpy(), merged["elapsed_ms_other"].to_numpy()


def holm_bonferroni(pvals: Iterable[float]) -> np.ndarray:
    pvals = np.asarray(list(pvals), dtype=float)
    adjusted = np.full_like(pvals, np.nan, dtype=float)
    valid_mask = ~np.isnan(pvals)
    valid = pvals[valid_mask]
    if len(valid) == 0:
        return adjusted
    order = np.argsort(valid)
    m = len(valid)
    adj = np.empty_like(valid)
    for i, idx in enumerate(order):
        adj[idx] = min(1.0, (m - i) * valid[idx])
    for i in range(1, m):
        adj[order[i]] = max(adj[order[i]], adj[order[i - 1]])
    adjusted[valid_mask] = adj
    return adjusted


def add_comparisons(df: pd.DataFrame, baseline: str) -> pd.DataFrame:
    df = df.copy()
    df["speedup_vs_baseline"] = np.nan
    df["cohens_d"] = np.nan
    df["p_value"] = np.nan
    df["p_value_adj"] = np.nan
    group_cols = ["run_id", "phase", "experiment", "dataset_size", "query_id", "query_selectivity"]
    comparison_records = []
    for keys, group in df.groupby(group_cols, dropna=False):
        base_group = group[group["format"] == baseline]
        if base_group.empty:
            continue
        base_median = base_group["elapsed_ms"].median()
        phase = group["phase"].iloc[0] if "phase" in group.columns else "query"
        pair_cols = pairing_columns(phase, group)
        for fmt, sub in group.groupby("format"):
            if fmt == baseline:
                continue
            df.loc[sub.index, "speedup_vs_baseline"] = base_median / sub["elapsed_ms"]
            base_vals, sub_vals = paired_values(base_group, sub, pair_cols)
            df.loc[sub.index, "cohens_d"] = cohens_d_paired(base_vals, sub_vals)
            p_value = paired_ttest(base_vals, sub_vals)
            df.loc[sub.index, "p_value"] = p_value
            key_map = dict(zip(group_cols, keys if isinstance(keys, tuple) else (keys,)))
            key_map["format"] = fmt
            key_map["p_value"] = p_value
            comparison_records.append(key_map)

    if comparison_records:
        comp_df = pd.DataFrame(comparison_records)
        comp_df["p_value_adj"] = np.nan
        corr_group_cols = ["run_id", "phase", "experiment", "dataset_size"]
        for _, comp_group in comp_df.groupby(corr_group_cols, dropna=False):
            comp_df.loc[comp_group.index, "p_value_adj"] = holm_bonferroni(comp_group["p_value"].to_numpy())
        df = df.drop(columns=["p_value_adj"])
        df = df.merge(comp_df[group_cols + ["format", "p_value_adj"]], on=group_cols + ["format"], how="left")
    return df


def aggregate_stats(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    records = []
    for keys, group in df.groupby(group_cols, dropna=False):
        values = group["elapsed_ms"].dropna().to_numpy()
        count = len(values)
        mean = float(values.mean()) if count else math.nan
        median = float(np.median(values)) if count else math.nan
        std = float(values.std(ddof=1)) if count > 1 else 0.0
        ci = 1.96 * std / math.sqrt(count) if count > 1 else math.nan
        if count:
            q1 = np.percentile(values, 25)
            q3 = np.percentile(values, 75)
            iqr = q3 - q1
        else:
            iqr = math.nan
        rec = dict(zip(group_cols, keys if isinstance(keys, tuple) else (keys,)))
        rec.update(
            {
                "count": count,
                "mean_ms": mean,
                "median_ms": median,
                "std_ms": std,
                "ci95_ms": ci,
                "iqr_ms": iqr,
            }
        )
        rec["iqr_outliers"] = int(group.get("iqr_outlier", pd.Series(dtype=bool)).sum())
        rec["speedup_vs_baseline"] = group["speedup_vs_baseline"].dropna().mean() if "speedup_vs_baseline" in group else math.nan
        rec["cohens_d"] = group["cohens_d"].dropna().mean() if "cohens_d" in group else math.nan
        rec["p_value"] = group["p_value"].dropna().mean() if "p_value" in group else math.nan
        rec["p_value_adj"] = group["p_value_adj"].dropna().mean() if "p_value_adj" in group else math.nan
        records.append(rec)
    return pd.DataFrame(records)


def geometric_mean(values: Iterable[float]) -> float:
    vals = np.asarray(list(values), dtype=float)
    vals = vals[np.isfinite(vals) & (vals > 0)]
    if len(vals) == 0:
        return math.nan
    return float(np.exp(np.log(vals).mean()))


def geometric_mean_speedups(df: pd.DataFrame, baseline: str) -> pd.DataFrame:
    group_cols = ["run_id", "phase", "experiment", "query_id", "dataset_size", "query_selectivity"]
    summary_cols = group_cols + ["format"]
    agg = (
        df[df["format"] != baseline]
        .groupby(summary_cols, dropna=False)["speedup_vs_baseline"]
        .apply(lambda s: s.dropna().mean())
        .reset_index(name="speedup_vs_baseline")
    )
    geomean_records = []
    for (run_id, fmt), group in agg.groupby(["run_id", "format"], dropna=False):
        vals = group["speedup_vs_baseline"].dropna()
        if len(vals) == 0:
            continue
        geomean = geometric_mean(vals)
        geomean_records.append({"run_id": run_id, "format": fmt, "geomean_speedup": geomean})
    return pd.DataFrame(geomean_records)


def format_order(df: pd.DataFrame, baseline: str) -> List[str]:
    preferred = [baseline, "jsonl", "parquet"]
    present = set(df["format"].dropna().unique().tolist())
    return [f for f in preferred if f in present]


def build_in_memory_table(summary: pd.DataFrame, baseline: str) -> pd.DataFrame:
    columns = [
        "run_id",
        "experiment",
        "dataset_size",
        "format",
        "query_id",
        "query_selectivity",
        "median_ms",
        "iqr_ms",
        "speedup_vs_baseline",
    ]
    if summary.empty or "experiment" not in summary.columns or "phase" not in summary.columns:
        return pd.DataFrame(columns=columns)
    table = summary[(summary["experiment"] == "in_memory") & (summary["phase"] == "query")].copy()
    if table.empty:
        return pd.DataFrame(columns=columns)
    baseline_mask = table["format"] == baseline
    table.loc[baseline_mask, "speedup_vs_baseline"] = table.loc[baseline_mask, "speedup_vs_baseline"].fillna(1.0)
    table = table[columns]
    sort_cols = [col for col in ["dataset_size", "query_id", "format"] if col in table.columns]
    if sort_cols:
        table = table.sort_values(sort_cols)
    return table


def maybe_plot(
    df: pd.DataFrame,
    out_dir: Path,
    baseline: str,
) -> None:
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

    def format_dataset_size(value: int) -> str:
        if value >= 1_000_000 and value % 1_000_000 == 0:
            return f"{value // 1_000_000}M"
        if value >= 1_000 and value % 1_000 == 0:
            return f"{value // 1_000}K"
        return str(value)

    def dataset_range_label(values: np.ndarray) -> str:
        sizes = sorted({int(v) for v in values if not pd.isna(v)})
        if not sizes:
            return ""
        if len(sizes) == 1:
            return f"N={format_dataset_size(sizes[0])}"
        return f"N={format_dataset_size(sizes[0])}-{format_dataset_size(sizes[-1])}"

    baseline_label = baseline.upper()

    # -------------------------
    # FIG 1) IN_MEMORY SPEEDUP (geomean vs CSV)
    # -------------------------
    in_memory_df = df[
        (df["phase"] == "query") & (df["experiment"] == "in_memory") & (df["format"] != baseline)
    ].dropna(subset=["speedup_vs_baseline"])
    if not in_memory_df.empty:
        agg = (
            in_memory_df.groupby(["query_id", "format"], dropna=False)["speedup_vs_baseline"]
            .apply(geometric_mean)
            .reset_index(name="geomean_speedup")
        )
        query_order = [q for q in order if q in agg["query_id"].dropna().unique()]
        formats = format_order(agg, baseline)
        plt.figure(figsize=(10, 6))
        ax = sns.barplot(
            data=agg,
            x="query_id",
            y="geomean_speedup",
            hue="format",
            order=query_order if query_order else None,
            hue_order=formats,
            errorbar=None,
        )
        ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
        range_label = dataset_range_label(in_memory_df["dataset_size"].to_numpy())
        title_suffix = f" ({range_label})" if range_label else ""
        plt.title(f"In-memory speedup vs {baseline_label} (geomean){title_suffix}")
        plt.xticks(rotation=20)
        plt.tight_layout()
        plt.savefig(out_dir / "in_memory_speedup_geomean.png", dpi=200)
        plt.close()

    # -------------------------
    # FIG 2) OVER_FILES QUERY LATENCY (median + CI95, facets)
    # -------------------------
    over_df = df[(df["phase"] == "query") & (df["experiment"] == "over_files")]
    if not over_df.empty:
        sizes = sorted(over_df["dataset_size"].dropna().unique())
        if sizes:
            ncols = len(sizes)
            fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 5), sharey=False)
            if ncols == 1:
                axes = [axes]
            formats = format_order(over_df, baseline)
            query_order = [q for q in order if q in over_df["query_id"].dropna().unique()]
            for idx, (ax, ds) in enumerate(zip(axes, sizes)):
                ds_df = over_df[over_df["dataset_size"] == ds]
                sns.boxplot(
                    data=ds_df,
                    x="query_id",
                    y="elapsed_ms",
                    hue="format",
                    order=query_order if query_order else None,
                    hue_order=formats,
                    showfliers=False,
                    ax=ax,
                )
                ax.set_title(f"N={format_dataset_size(int(ds))}")
                ax.set_xlabel("query")
                if idx == 0:
                    ax.set_ylabel("elapsed_ms")
                else:
                    ax.set_ylabel("")
                ax.tick_params(axis="x", rotation=20)
                if idx != 0 and ax.get_legend() is not None:
                    ax.get_legend().remove()
            fig.suptitle("Over-files query latency (median, CI95)")
            fig.tight_layout(rect=[0, 0, 1, 0.95])
            fig.savefig(out_dir / "over_files_latency_facets.png", dpi=200)
            plt.close(fig)

    # -------------------------
    # FIG 2b) IN_MEMORY QUERY LATENCY (median + CI95, facets)
    # -------------------------
    mem_df = df[(df["phase"] == "query") & (df["experiment"] == "in_memory")]
    if not mem_df.empty:
        sizes = sorted(mem_df["dataset_size"].dropna().unique())
        if sizes:
            ncols = len(sizes)
            fig, axes = plt.subplots(1, ncols, figsize=(5*ncols, 5), sharey=False)
            if ncols == 1:
                axes = [axes]
            formats = format_order(mem_df, baseline)
            query_order = [q for q in order if q in mem_df["query_id"].dropna().unique()]
            for idx, (ax, ds) in enumerate(zip(axes, sizes)):
                ds_df = mem_df[mem_df["dataset_size"] == ds]
                sns.boxplot(
                    data=ds_df,
                    x="query_id",
                    y="elapsed_ms",
                    hue="format",
                    order=query_order if query_order else None,
                    hue_order=formats,
                    showfliers=False,
                    ax=ax,
                )
                ax.set_title(f"N={format_dataset_size(int(ds))}")
                ax.set_xlabel("query")
                ax.tick_params(axis="x", rotation=20)
                ax.set_ylabel("elapsed_ms" if idx == 0 else "")
                if idx != 0 and ax.get_legend() is not None:
                    ax.get_legend().remove()
            fig.suptitle("In-memory query latency (median, CI95)")
            fig.tight_layout(rect=[0, 0, 1, 0.95])
            fig.savefig(out_dir / "in_memory_latency_facets.png", dpi=200)
            plt.close(fig)

    # FIG 4) LOAD TIMES (mean, CI95(t))
    # -------------------------
    load_df = df[df["phase"] == "load"].copy()
    if not load_df.empty:
        load_df["dataset_label"] = load_df["dataset_size"].apply(lambda x: format_dataset_size(int(x)))

        # agrega mean/std/n por (dataset_label, format)
        g = (
            load_df.groupby(["dataset_label", "format"], dropna=False)["elapsed_ms"]
            .agg(["mean", "std", "count"])
            .reset_index()
        )

        # CI95(t): t_{0.975, n-1} * std/sqrt(n)
        def ci95_t(row):
            n = int(row["count"])
            if n <= 1 or not np.isfinite(row["std"]):
                return 0.0
            tcrit = stats.t.ppf(0.975, df=n - 1)
            return float(tcrit * (row["std"] / math.sqrt(n)))

        g["ci95"] = g.apply(ci95_t, axis=1)

        # ordem dos datasets e formatos
        dataset_order = [format_dataset_size(int(s)) for s in sorted(load_df["dataset_size"].dropna().unique())]
        formats = format_order(load_df, baseline)

        # pivot pra facilitar o plot
        pivot_mean = g.pivot(index="dataset_label", columns="format", values="mean").reindex(dataset_order)
        pivot_ci = g.pivot(index="dataset_label", columns="format", values="ci95").reindex(dataset_order)

        import matplotlib.pyplot as plt

        x = np.arange(len(dataset_order))
        width = 0.8 / max(1, len(formats))  # barras lado-a-lado

        plt.figure(figsize=(10, 6))
        ax = plt.gca()

        for i, fmt in enumerate(formats):
            means = pivot_mean[fmt].to_numpy()
            cis = pivot_ci[fmt].to_numpy()
            ax.bar(x + (i - (len(formats) - 1) / 2) * width, means, width, label=fmt)
            ax.errorbar(
                x + (i - (len(formats) - 1) / 2) * width,
                means,
                yerr=cis,
                fmt="none",
                capsize=3,
            )

        ax.set_xticks(x)
        ax.set_xticklabels(dataset_order)
        ax.set_xlabel("dataset_size")
        ax.set_ylabel("elapsed_ms")
        ax.set_title("Load time by format (mean, CI95(t))")
        plt.tight_layout()
        plt.savefig(out_dir / "load_times.png", dpi=200)
        plt.close()



def analyze_run(df: pd.DataFrame, out_dir: Path, baseline: str, plots: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    df["iqr_outlier"] = mark_outliers(
        df,
        group_cols=["run_id", "phase", "experiment", "dataset_size", "format", "query_id", "query_selectivity"],
    )
    df = add_comparisons(df, baseline=baseline)

    summary = aggregate_stats(
        df,
        group_cols=["run_id", "phase", "experiment", "dataset_size", "format", "query_id", "query_selectivity"],
    )
    geomean = geometric_mean_speedups(df, baseline=baseline)
    in_memory_table = build_in_memory_table(summary, baseline=baseline)

    df.to_parquet(out_dir / "metrics_enriched.parquet", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    geomean.to_csv(out_dir / "geomean_speedups.csv", index=False)
    in_memory_table.to_csv(out_dir / "in_memory_query_table.csv", index=False)

    if plots:
        maybe_plot(df, out_dir, baseline=baseline)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)

    df = load_metrics(args.metrics)
    run_ids = sorted(df["run_id"].dropna().unique().tolist())
    if args.run_id:
        if args.run_id not in run_ids:
            raise ValueError(f"run_id '{args.run_id}' not found; available: {', '.join(run_ids)}")
        run_df = df[df["run_id"] == args.run_id].copy()
        analyze_run(run_df, out_dir, baseline=args.baseline, plots=args.plots)
        print(f"[done] wrote analysis outputs to {out_dir}")
        return

    if len(run_ids) <= 1:
        analyze_run(df.copy(), out_dir, baseline=args.baseline, plots=args.plots)
        print(f"[done] wrote analysis outputs to {out_dir}")
        return

    for run_id in run_ids:
        run_df = df[df["run_id"] == run_id].copy()
        run_out = out_dir / run_id
        analyze_run(run_df, run_out, baseline=args.baseline, plots=args.plots)
        print(f"[done] wrote analysis outputs to {run_out}")


if __name__ == "__main__":
    main()
