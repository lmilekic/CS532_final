"""Stage 3 report: summarize cache-simulator results with tables and charts.

Reads output/results.csv (written by scripts/run_pipeline.sh) and writes a
timestamped report directory under output/reports/, so runs can be compared:

    output/reports/<YYYY-MM-DD_HHMMSS>[_label]/
        summary.md      tables + headline numbers (open in any Markdown viewer)
        metrics.csv     every result row plus derived metrics
        results.csv     copy of the raw simulator output for this run
        comparison.csv  per-trace deltas vs the previous report (if any)
        run_info.json   git commit, cache config, pipeline settings
        charts/*.png

By default each report is compared with the most recent earlier one.

Usage:
    python -m mlcache.report                         # report on output/results.csv
    python -m mlcache.report --label assoc4          # tag the directory name
    python -m mlcache.report --compare output/reports/2026-11-27_101500
    python -m mlcache.report --no-compare
    python -m mlcache.report --peak-flops 32         # assumed compute peak for the roofline
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .trace_gen import LOOP_ORDERS, MEMORY_LAYOUTS, PRECISIONS  # noqa: E402

# --- Trace names -> experiment dimensions ------------------------------------

TRACE_RE = re.compile(
    r"gemm_(?P<n>\d+)_(?:tiled_tile(?P<tile>\d+)"
    r"(?:_(?P<tlayout>row_major|col_major|blocked)_(?P<tprecision>\w+?))?"
    r"|(?P<order>[ijk]{3})_(?P<layout>row_major|col_major|blocked)_(?P<precision>\w+?))\.bin$"
)
CONV_TRACE_RE = re.compile(
    r"conv_(?P<n>\d+)_valid_(?P<kh>\d+)x(?P<kw>\d+)_(?P<precision>\w+)\.bin$"
)
MULTICHANNEL_CONV_TRACE_RE = re.compile(
    r"conv_h(?P<h>\d+)_w(?P<w>\d+)_cin(?P<cin>\d+)_cout(?P<cout>\d+)_"
    r"k(?P<kh>\d+)x(?P<kw>\d+)_(?P<layout>nchw|nhwc)_(?P<precision>\w+)\.bin$"
)
BASELINE = {"order": "ijk", "layout": "row_major", "precision": "fp32", "tile": 0}


def parse_trace(path):
    """Return the experiment dimensions encoded in a trace filename."""
    name = Path(path).name
    multichannel_conv = MULTICHANNEL_CONV_TRACE_RE.search(name)
    if multichannel_conv:
        height, width = int(multichannel_conv["h"]), int(multichannel_conv["w"])
        return {
            "trace_name": name,
            "matrix_size": height,
            "input_height": height,
            "input_width": width,
            "input_channels": int(multichannel_conv["cin"]),
            "output_channels": int(multichannel_conv["cout"]),
            "order": "convolution",
            "layout": multichannel_conv["layout"],
            "precision": multichannel_conv["precision"],
            "tile": 0,
            "workload": "convolution",
            "kernel_height": int(multichannel_conv["kh"]),
            "kernel_width": int(multichannel_conv["kw"]),
        }
    conv = CONV_TRACE_RE.search(name)
    if conv:
        size = int(conv["n"])
        return {
            "trace_name": name,
            "matrix_size": size,
            "input_height": size,
            "input_width": size,
            "input_channels": 1,
            "output_channels": 1,
            "order": "convolution",
            "layout": "nchw",
            "precision": conv["precision"],
            "tile": 0,
            "workload": "convolution",
            "kernel_height": int(conv["kh"]),
            "kernel_width": int(conv["kw"]),
        }
    m = TRACE_RE.search(name)
    if not m:
        return {"trace_name": name, "matrix_size": None, "order": None,
                "layout": None, "precision": None, "tile": None,
                "workload": None, "kernel_height": None, "kernel_width": None,
                "input_height": None, "input_width": None,
                "input_channels": None, "output_channels": None}
    if m["tile"]:
        dims = {**BASELINE, "order": "tiled", "tile": int(m["tile"])}
        if m["tlayout"]:  # tiled layout/precision combination, e.g. tiled_tile16_col_major_fp32
            dims.update(layout=m["tlayout"], precision=m["tprecision"])
    else:
        dims = {"order": m["order"], "layout": m["layout"],
                "precision": m["precision"], "tile": 0}
    return {
        "trace_name": name,
        "matrix_size": int(m["n"]),
        "input_height": int(m["n"]),
        "input_width": int(m["n"]),
        "input_channels": 0,
        "output_channels": 0,
        **dims,
        "workload": "gemm",
        "kernel_height": 0,
        "kernel_width": 0,
    }


def short_name(row):
    """Compact label for tables and chart axes, e.g. 'ijk row_major fp32' or 'tiled T=16'."""
    if row["workload"] == "convolution":
        if row["input_channels"] == 1 and row["output_channels"] == 1:
            return (
                f"conv valid {int(row['kernel_height'])}x{int(row['kernel_width'])} "
                f"{row['precision']}"
            )
        return (
            f"conv Cin={int(row['input_channels'])} Cout={int(row['output_channels'])} "
            f"{int(row['kernel_height'])}x{int(row['kernel_width'])} "
            f"{row['layout']} {row['precision']}"
        )
    if pd.isna(row["order"]):
        return row["trace_name"]
    if row["order"] == "tiled":
        if (row["layout"], row["precision"]) != (BASELINE["layout"], BASELINE["precision"]):
            return f"tiled T={int(row['tile'])} {row['layout']} {row['precision']}"
        return f"tiled T={int(row['tile'])}"
    return f"{row['order']} {row['layout']} {row['precision']}"


# Experiment groups. Each varies one dimension from the ijk/row_major/fp32 baseline,
# so the baseline appears in every group. Variants keep a fixed order (and color).
GROUPS = {
    "Loop order": {
        "variants": LOOP_ORDERS,
        "member": lambda r: r["order"] in LOOP_ORDERS and r["layout"] == "row_major"
        and r["precision"] == "fp32",
        "variant": lambda r: r["order"],
    },
    "Memory layout": {
        "variants": MEMORY_LAYOUTS,
        "member": lambda r: r["order"] == "ijk" and r["precision"] == "fp32",
        "variant": lambda r: r["layout"],
    },
    "Precision": {
        "variants": PRECISIONS,
        "member": lambda r: r["order"] == "ijk" and r["layout"] == "row_major",
        "variant": lambda r: r["precision"],
    },
    "Tiling": {
        "variants": None,  # untiled first, then tile sizes ascending
        "member": lambda r: r["layout"] == "row_major" and r["precision"] == "fp32"
        and r["order"] in ("ijk", "tiled"),
        "variant": lambda r: f"tile {int(r['tile'])}" if r["order"] == "tiled" else "untiled (ijk)",
    },
}


def group_rows(df, group):
    """Rows of df belonging to an experiment group, with a 'variant' column, in fixed order."""
    spec = GROUPS[group]
    sub = df[df.apply(spec["member"], axis=1)].copy()
    if sub.empty:
        return sub
    sub["variant"] = sub.apply(spec["variant"], axis=1)
    order = spec["variants"] or (["untiled (ijk)"] + [f"tile {int(t)}" for t in sorted(sub["tile"].unique()) if t])
    sub["variant"] = pd.Categorical(sub["variant"], categories=order, ordered=True)
    return sub.sort_values(["variant", "cache_size"])


# --- Metrics -------------------------------------------------------------------

def add_metrics(df):
    df = df.copy()
    dims = df["trace"].apply(parse_trace).apply(pd.Series)
    df = pd.concat([df, dims], axis=1)
    df["label"] = df.apply(short_name, axis=1)

    line_hits = df["read_hits"] + df["write_hits"]
    line_misses = df["read_misses"] + df["write_misses"]
    df["hit_rate"] = line_hits / df["line_accesses"]
    df["miss_rate"] = 1 - df["hit_rate"]
    df["request_hit_rate"] = df["request_hits"] / df["total_requests"]
    df["read_hit_rate"] = df["read_hits"] / (df["read_hits"] + df["read_misses"])
    df["write_hit_rate"] = df["write_hits"] / (df["write_hits"] + df["write_misses"])
    df["misses_per_1k"] = 1000 * line_misses / df["line_accesses"]
    for kind in ("compulsory", "conflict", "capacity"):
        df[f"{kind}_share"] = df[f"{kind}_misses"] / line_misses.where(line_misses > 0)

    df["dram_bytes"] = df["dram_bytes_read"] + df["dram_bytes_written"]
    # Traffic an infinite cache would need: each touched line read once.
    df["min_dram_bytes"] = df["compulsory_misses"] * df["line_size"]
    df["traffic_vs_min"] = df["dram_bytes_read"] / df["min_dram_bytes"].where(df["min_dram_bytes"] > 0)
    n = df["matrix_size"].astype("float")
    gemm_flops = 2 * n ** 3
    conv_flops = (
        2
        * (df["input_height"] - df["kernel_height"] + 1).clip(lower=0)
        * (df["input_width"] - df["kernel_width"] + 1).clip(lower=0)
        * df["input_channels"]
        * df["output_channels"]
        * df["kernel_height"]
        * df["kernel_width"]
    )
    df["flops"] = gemm_flops.where(df["workload"] != "convolution", conv_flops)
    df["flops_per_dram_byte"] = df["flops"] / df["dram_bytes"].where(df["dram_bytes"] > 0)
    # Cycles come from the simulator, which already charges hit latency, miss penalty,
    # DRAM bandwidth, write-backs and late prefetches.
    df["cycles_per_access"] = df["total_cycles"] / df["line_accesses"]
    df["stall_share"] = df["memory_stall_cycles"] / df["total_cycles"].where(df["total_cycles"] > 0)
    df["attained_flops_per_cycle"] = df["flops"] / df["total_cycles"].where(df["total_cycles"] > 0)
    # The simulator reports 0 for ratios with nothing to divide by; NaN keeps them out of
    # tables and charts instead of showing up as "0% accurate".
    on = df["stride_prefetch_enabled"].astype(bool)
    df["prefetch_accuracy"] = df["prefetch_accuracy"].where(on & (df["prefetches_issued"] > 0))
    df["prefetch_coverage"] = df["prefetch_coverage"].where(on)
    df["prefetch_timeliness_cycles"] = df["prefetch_timeliness_cycles"].where(on & (df["prefetches_useful"] > 0))
    return df


# --- Charts --------------------------------------------------------------------

# Categorical palette in fixed order; markers give a second, non-color encoding.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("blues", ["#eef5fe", "#84b9f3", "#257de0", "#0e3d7e"])

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 9,
})


def fmt_bytes(b):
    b = float(b)
    for unit in ("B", "KB", "MB", "GB"):
        if b < 1024 or unit == "GB":
            return f"{b:g} {unit}" if unit == "B" else f"{b:.3g} {unit}"
        b /= 1024


def _cache_axis(ax, sizes):
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes)
    ax.set_xticklabels([fmt_bytes(s) for s in sizes])
    ax.minorticks_off()
    ax.set_xlabel("Cache size")


def _no_traces(ax):
    ax.text(0.5, 0.5, "no traces", ha="center", va="center", transform=ax.transAxes, color=TEXT_2)


def _variant_style(i):
    return {"color": COLORS[i % len(COLORS)], "marker": MARKERS[i % len(MARKERS)],
            "markeredgecolor": "white", "markeredgewidth": 1.5}


def _group_panel(ax, sub_n, group, metric, sizes, scale=1.0, logy=False, legend=True):
    """One experiment group in one panel: metric vs cache size, a line per variant."""
    g = group_rows(sub_n, group)
    if g.empty:
        _no_traces(ax)
        return
    for i, variant in enumerate(g["variant"].cat.categories):
        v = g[g["variant"] == variant]
        if v.empty:
            continue
        ax.plot(v["cache_size"], v[metric] * scale, markersize=7, linewidth=2, label=str(variant),
                **_variant_style(i))
    _cache_axis(ax, sizes)
    if logy:
        ax.set_yscale("log")
    if legend:
        ax.legend(loc="best")


def chart_groups_vs_cache(df, n, metric, ylabel, title, path, scale=1.0, logy=False):
    """2x2 small multiples: one panel per experiment group, metric vs cache size."""
    sub_n = df[df["matrix_size"] == n]
    sizes = sorted(sub_n["cache_size"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharey=True)
    for ax, group in zip(axes.flat, GROUPS):
        ax.set_title(group, loc="left")
        _group_panel(ax, sub_n, group, metric, sizes, scale, logy)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    fig.suptitle(f"{title} — {n}×{n} GEMM", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_convolution_vs_cache(df, height, width, path):
    """Convolution-only cache results; each line is one channels/layout trace."""
    sub = df[
        (df["workload"] == "convolution")
        & (df["input_height"] == height)
        & (df["input_width"] == width)
    ]
    if sub.empty:
        return False

    sizes = sorted(sub["cache_size"].unique())
    metrics = [
        ("hit_rate", "Hit rate (%)", 100, False),
        ("dram_bytes", "DRAM traffic (KB)", 1 / 1024, True),
        ("cycles_per_access", "Cycles per line access", 1, False),
    ]
    fig, axes = plt.subplots(1, len(metrics), figsize=(16, 5))
    for ax, (metric, ylabel, scale, logy) in zip(axes, metrics):
        for i, (label, rows) in enumerate(sub.groupby("label", sort=False)):
            rows = rows.sort_values("cache_size")
            ax.plot(
                rows["cache_size"],
                rows[metric] * scale,
                marker=MARKERS[i % len(MARKERS)],
                color=COLORS[i % len(COLORS)],
                linewidth=2,
                label=label,
            )
        _cache_axis(ax, sizes)
        if logy:
            ax.set_yscale("log")
        ax.set_ylabel(ylabel)
    axes[0].legend(loc="best", fontsize=8)
    fig.suptitle(
        f"Convolution cache results — {height}×{width} input",
        x=0.01,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


PREFETCH_ROWS = [("prefetch_accuracy", "Accuracy (%)", 100),
                 ("prefetch_coverage", "Coverage (%)", 100),
                 ("prefetch_timeliness_cycles", "Timeliness (cycles,\n+ early / − late)", 1)]


def chart_prefetch(df, n, path):
    """Prefetcher efficiency: a row per metric (accuracy, coverage, timeliness), a column per group."""
    sub_n = df[df["matrix_size"] == n]
    sizes = sorted(sub_n["cache_size"].unique())
    fig, axes = plt.subplots(len(PREFETCH_ROWS), len(GROUPS), figsize=(16, 11), sharey="row")
    for r, (metric, ylabel, scale) in enumerate(PREFETCH_ROWS):
        for c, group in enumerate(GROUPS):
            ax = axes[r, c]
            if r == 0:
                ax.set_title(group, loc="left")
            _group_panel(ax, sub_n, group, metric, sizes, scale, legend=(r == 0))
            if metric == "prefetch_timeliness_cycles":
                ax.axhline(0, color=TEXT_2, linewidth=1)
            if r < len(PREFETCH_ROWS) - 1:
                ax.set_xlabel("")
        axes[r, 0].set_ylabel(ylabel)
    fig.suptitle(f"Prefetcher efficiency — {n}×{n} GEMM", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_roofline(df, n, peak, path):
    """Plot derived FLOPs per modeled cycle against FLOPs per DRAM byte.

    The simulator models memory timing, not arithmetic execution, so this is a
    roofline-style cache-model proxy rather than measured compute throughput.
    """
    sub_n = df[df["matrix_size"] == n].dropna(subset=["flops_per_dram_byte", "attained_flops_per_cycle"])
    sizes = sorted(sub_n["cache_size"].unique())
    msize = {s: 4 + 3 * i for i, s in enumerate(sizes)}
    bws = sorted(sub_n["dram_bandwidth_bytes_per_cycle"].unique())
    ridges = [peak / bw for bw in bws]
    xs = sub_n["flops_per_dram_byte"]
    x_lo = min(xs.min(), min(ridges)) / 4
    x_hi = max(xs.max(), max(ridges)) * 4
    y_lo = sub_n["attained_flops_per_cycle"].min() / 4
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), sharex=True, sharey=True)
    for ax, group in zip(axes.flat, GROUPS):
        ax.set_title(group, loc="left")
        ax.set_xscale("log")
        ax.set_yscale("log")
        for bw, ridge in zip(bws, ridges):
            ax.plot([x_lo, ridge, x_hi], [bw * x_lo, peak, peak], color=TEXT, linewidth=1.5, zorder=1)
            ax.axvline(ridge, color=TEXT_2, linewidth=0.8, linestyle=":", zorder=1)
            ax.annotate(f"ridge {ridge:g} FLOP/B", (ridge, peak), xytext=(4, -12), textcoords="offset points",
                        fontsize=8, color=TEXT_2)
        ax.text(x_hi, peak, f"assumed peak {peak:g} FLOP/cycle ", ha="right", va="bottom", fontsize=8,
                color=TEXT_2)
        g = group_rows(sub_n, group)
        if g.empty:
            _no_traces(ax)
            continue
        for i, variant in enumerate(g["variant"].cat.categories):
            v = g[g["variant"] == variant].sort_values("cache_size")
            if v.empty:
                continue
            style = _variant_style(i)
            ax.plot(v["flops_per_dram_byte"], v["attained_flops_per_cycle"], color=style["color"],
                    linewidth=1, alpha=0.6, zorder=2)
            for _, row in v.iterrows():
                ax.plot(row["flops_per_dram_byte"], row["attained_flops_per_cycle"], linestyle="none",
                        markersize=msize[row["cache_size"]], zorder=3, **style)
            ax.plot([], [], linestyle="none", markersize=7, label=str(variant), **style)
        ax.legend(loc="lower right", fontsize=8)
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, peak * 3)
    for ax in axes[1, :]:
        ax.set_xlabel("Derived operational intensity (FLOPs / DRAM byte)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Derived FLOPs / modeled cycle")
    fig.suptitle(f"Roofline-style cache model — {n}×{n} GEMM (marker size = cache size, "
                 f"{fmt_bytes(sizes[0])} → {fmt_bytes(sizes[-1])})",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_heatmap(df, n, path):
    """Hit rate for every trace x cache size."""
    sub = df[df["matrix_size"] == n]
    table = sub.pivot_table(index="label", columns="cache_size", values="hit_rate")
    table = table.loc[[l for l in label_order(sub) if l in table.index]]
    fig, ax = plt.subplots(figsize=(1.6 * len(table.columns) + 3, 0.42 * len(table) + 1.5))
    im = ax.imshow(table.values * 100, cmap=BLUES, aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(range(len(table.columns)), [fmt_bytes(c) for c in table.columns])
    ax.set_yticks(range(len(table)), table.index)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for (r, c), val in pd.DataFrame(table.values).stack().items():
        ax.text(c, r, f"{val * 100:.1f}%", ha="center", va="center", fontsize=9,
                color="white" if val > 0.6 else TEXT)
    ax.set_xlabel("Cache size")
    ax.set_title(f"Hit rate by trace and cache size — {n}×{n} GEMM", loc="left")
    fig.colorbar(im, ax=ax, label="Hit rate (%)", shrink=0.8)
    fig.savefig(path)
    plt.close(fig)


def chart_miss_breakdown(df, n, path):
    """3C miss breakdown, one panel per cache size, stacked horizontal bars per trace."""
    sub = df[df["matrix_size"] == n]
    sizes = sorted(sub["cache_size"].unique())
    labels = label_order(sub)
    kinds = [("compulsory", COLORS[0]), ("conflict", COLORS[1]), ("capacity", COLORS[2])]
    fig, axes = plt.subplots(1, len(sizes), figsize=(3.4 * len(sizes) + 2, 0.38 * len(labels) + 1.8),
                             sharey=True, sharex=True, squeeze=False)
    for ax, size in zip(axes[0], sizes):
        rows = sub[sub["cache_size"] == size].set_index("label").reindex(labels)
        left = pd.Series(0.0, index=labels)
        for kind, color in kinds:
            vals = rows[f"{kind}_misses"].fillna(0) / 1000
            ax.barh(labels, vals, left=left, color=color, edgecolor="white", linewidth=1.5,
                    height=0.7, label=kind)
            left += vals
        ax.set_title(fmt_bytes(size), loc="left")
        ax.set_xlabel("Misses (thousands)")
        ax.grid(axis="y", visible=False)
    axes[0][0].invert_yaxis()
    axes[0][0].legend(loc="lower right", bbox_to_anchor=(0, 1.08, 1, 0), ncols=3, borderaxespad=0)
    fig.suptitle(f"Miss breakdown (3C) by cache size — {n}×{n} GEMM", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_comparison(cmp, path):
    """Hit-rate change vs the previous report, one bar per trace x cache size."""
    cmp = cmp.dropna(subset=["hit_rate_delta"])
    sizes = sorted(cmp["cache_size"].unique())
    labels = cmp_labels(cmp)
    fig, axes = plt.subplots(1, len(sizes), figsize=(3.2 * len(sizes) + 2, 0.38 * len(labels) + 1.8),
                             sharey=True, sharex=True, squeeze=False)
    for ax, size in zip(axes[0], sizes):
        rows = cmp[cmp["cache_size"] == size].set_index("label").reindex(labels)
        d = rows["hit_rate_delta"].fillna(0) * 100
        ax.barh(labels, d, color=[COLORS[0] if x >= 0 else COLORS[1] for x in d], height=0.7)
        ax.axvline(0, color=TEXT_2, linewidth=1)
        ax.set_title(fmt_bytes(size), loc="left")
        ax.set_xlabel("Δ hit rate (pp)")
        ax.grid(axis="y", visible=False)
    axes[0][0].invert_yaxis()
    fig.suptitle("Hit-rate change vs previous report (blue = better, orange = worse)",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def label_order(df):
    """Trace labels in experiment order: baseline, loop orders, layouts, precisions, tiles."""
    def key(r):
        if r["workload"] == "convolution":
            return (
                5,
                int(r["kernel_height"]),
                int(r["kernel_width"]),
                int(r["input_channels"]),
                int(r["output_channels"]),
                str(r["layout"]),
            )
        if pd.isna(r["order"]):
            return (6, str(r["trace_name"]))
        if r["order"] == "tiled":
            return (4, r["tile"])
        if r["layout"] != "row_major":
            return (2, MEMORY_LAYOUTS.index(r["layout"]))
        if r["precision"] != "fp32":
            return (3, PRECISIONS.index(r["precision"]) if r["precision"] in PRECISIONS else 99)
        return (0 if r["order"] == "ijk" else 1, LOOP_ORDERS.index(r["order"]))
    rows = df.drop_duplicates("label")
    return sorted(rows["label"], key=lambda l: key(rows[rows["label"] == l].iloc[0]))


# --- Comparison ------------------------------------------------------------------

COMPARE_COLS = ["hit_rate", "dram_bytes", "conflict_misses", "capacity_misses", "total_cycles"]


def compare(cur, prev):
    """Join two metrics tables on (trace, cache size); deltas are current - previous.
    Labels get an 'N=<size>' prefix, since the same trace label appears once per matrix size."""
    keys = ["trace_name", "cache_size"]
    info_cols = ["label", "matrix_size"]
    # Reports from before cycle accounting have no total_cycles column.
    p = prev.reindex(columns=keys + info_cols + COMPARE_COLS).rename(
        columns={c: f"{c}_prev" for c in COMPARE_COLS + info_cols})
    m = cur[keys + info_cols + COMPARE_COLS].merge(p, on=keys, how="outer", indicator=True)
    for c in info_cols:
        m[c] = m[c].fillna(m.pop(f"{c}_prev"))
    for c in COMPARE_COLS:
        m[f"{c}_delta"] = m[c] - m[f"{c}_prev"]
    m["total_cycles_pct"] = 100 * m["total_cycles_delta"] / m["total_cycles_prev"].where(m["total_cycles_prev"] > 0)
    m["status"] = m["_merge"].map({"both": "both", "left_only": "new", "right_only": "removed"})
    order = {l: i for i, l in enumerate(label_order(pd.concat([cur, prev])))}
    m["label_order"] = m["label"].map(order)
    m["matrix_size"] = m["matrix_size"].astype(int)
    m["label"] = "N=" + m["matrix_size"].astype(str) + " " + m["label"]
    return m.drop(columns="_merge").sort_values(["matrix_size", "label_order", "cache_size"])


def cmp_labels(cmp):
    """Trace labels of a comparison table, in matrix-size then experiment order."""
    return list(dict.fromkeys(cmp.sort_values(["matrix_size", "label_order"])["label"]))


TIMING_COLS = ("hit_latency_cycles", "miss_penalty_cycles", "dram_bandwidth_bytes_per_cycle")
TENSOR_COLS = ("split_tensor_buffers", "weight_ways", "bypass_output", "stride_prefetch_enabled",
               "prefetch_distance")
BOOL_COLS = {"split_tensor_buffers", "bypass_output", "stride_prefetch_enabled"}
PREFETCH_COLS = ("prefetches_issued", "prefetches_useful", "prefetch_accuracy", "prefetch_coverage",
                 "prefetch_timeliness_cycles")
# Settings recorded in run_info.json and diffed against the previous report.
CONFIG_KEYS = (("cache_sizes", "line_size", "associativity", "policy", "matrix_sizes", "flush")
               + TIMING_COLS + TENSOR_COLS + ("peak_flops_per_cycle",))


def config_summary(df, peak_flops):
    """Run settings: each column's single value, or the sorted list of values seen."""
    out = {}
    for col in ("line_size", "associativity", "policy") + TIMING_COLS + TENSOR_COLS:
        vals = sorted(df[col].unique().tolist())
        if col in BOOL_COLS:
            vals = sorted({bool(v) for v in vals})
        out[col] = vals[0] if len(vals) == 1 else vals
    out["cache_sizes"] = sorted(int(s) for s in df["cache_size"].unique())
    out["matrix_sizes"] = sorted(int(s) for s in df["matrix_size"].dropna().unique())
    out["flush"] = bool(df["flush_at_end"].astype(bool).any())
    out["traces"] = int(df["trace_name"].nunique())
    out["peak_flops_per_cycle"] = peak_flops
    return out


def tensor_options(cfg):
    """One-line description of the simulator's tensor-partitioning and prefetch settings."""
    def on(k):  # a list means the setting varied across rows: on for some of them
        return cfg[k] is True or isinstance(cfg[k], list)
    opts = []
    if on("split_tensor_buffers"):
        opts.append(f"split buffers ({cfg['weight_ways']} weight ways)")
    if on("bypass_output"):
        opts.append("bypass output")
    if on("stride_prefetch_enabled"):
        opts.append(f"stride prefetch (distance {cfg['prefetch_distance']})")
    return ", ".join(opts) or "none"


# --- Markdown helpers --------------------------------------------------------------

def md_table(df, floatfmt="{:.1f}"):
    def cell(v):
        if isinstance(v, float):
            return "" if pd.isna(v) else floatfmt.format(v)
        return str(v)
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |",
             "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [cell(v) for v in row]) + " |")
    return "\n".join(lines)


def pivot(df, value, scale=1.0, index="label"):
    t = df.pivot_table(index=index, columns="cache_size", values=value, observed=True) * scale
    t.columns = [fmt_bytes(c) for c in t.columns]
    return t


def git_info():
    def run(*args):
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    commit = run("rev-parse", "--short", "HEAD")
    status = run("status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "dirty": bool(status) if status is not None else None}


# --- Report ---------------------------------------------------------------------------

def find_previous(reports_dir, current):
    """The most recently written report other than current. Uses file times, not directory
    names: names only have one-second resolution, and the label suffix would decide ties."""
    candidates = [p for p in reports_dir.iterdir()
                  if p.is_dir() and not p.is_symlink() and p != current and (p / "metrics.csv").exists()]
    return max(candidates, key=lambda p: (p / "metrics.csv").stat().st_mtime_ns, default=None)


def build_summary(df, info, cmp, prev_dir, prev_info, charts):
    cfg = info["config"]
    L = [f"# Cache report — {info['created']}", ""]
    L += [f"- Results: `{info['results_source']}` ({len(df)} rows, {cfg['traces']} traces)",
          f"- Cache: {', '.join(fmt_bytes(s) for s in cfg['cache_sizes'])}; "
          f"{cfg['line_size']} B lines, {cfg['associativity']}-way, {cfg['policy']}"
          f"; flush at end: {'yes' if cfg['flush'] else 'no'}",
          f"- Matrix sizes: {', '.join(str(n) for n in cfg['matrix_sizes'])}",
          f"- Git: {info['git']['commit']}{' (uncommitted changes)' if info['git']['dirty'] else ''}"]
    L.append(f"- Timing (from the simulator): {cfg['hit_latency_cycles']}-cycle hit, "
             f"{cfg['miss_penalty_cycles']}-cycle miss penalty, "
             f"{cfg['dram_bandwidth_bytes_per_cycle']} B/cycle DRAM bandwidth")
    L.append(f"- Tensor options: {tensor_options(cfg)}")
    L.append(
        f"- Tensor partitioning: {'enabled' if cfg['split_tensor_buffers'] else 'disabled'}"
        f" (weight ways: {cfg['weight_ways']}); output bypass: "
        f"{'enabled' if cfg['bypass_output'] else 'disabled'}"
    )
    L.append(
        f"- Stride prefetcher: {'enabled' if cfg['stride_prefetch_enabled'] else 'disabled'}"
        f" (distance: {cfg['prefetch_distance']} lines)"
    )
    L.append(f"- Roofline compute peak (assumed; the simulator models no compute): "
             f"{cfg['peak_flops_per_cycle']:g} FLOPs/cycle")
    L.append(
        "- All simulator CSV fields are retained in `metrics.csv`; `results.csv` is the "
        "unaltered simulator output. Summary tables and charts show selected metrics."
    )
    L.append(
        "- Precision variants change modeled input/weight storage widths and trace addresses; "
        "they do not simulate FP16/INT8/INT4 arithmetic. FLOPs are derived from workload dimensions."
    )
    L.append(
        "- Roofline-style plots divide derived FLOPs by modeled memory-system cycles. They are "
        "not measured compute throughput because the simulator models no arithmetic execution."
    )
    for k, v in info.get("meta", {}).items():
        L.append(f"- {k}: `{v}`")
    L.append("")

    if cmp is not None:
        L += [f"## Change vs previous report (`{prev_dir.name}`)", ""]
        diffs = [f"{k}: {prev_info['config'].get(k)} → {cfg.get(k)}"
                 for k in CONFIG_KEYS
                 if prev_info and prev_info["config"].get(k) != cfg.get(k)]
        for k in sorted(set(info.get("meta", {})) | set((prev_info or {}).get("meta", {}))):
            a, b = (prev_info or {}).get("meta", {}).get(k), info.get("meta", {}).get(k)
            if a != b:
                diffs.append(f"{k}: `{a}` → `{b}`")
        if prev_info and prev_info["git"]["commit"] != info["git"]["commit"]:
            diffs.append(f"git: {prev_info['git']['commit']} → {info['git']['commit']}")
        L.append("Settings changed: " + ("; ".join(diffs) if diffs else "none recorded"))
        L.append("")
        both = cmp[cmp["status"] == "both"]
        changed = both[both["hit_rate_delta"].abs() > 1e-9]
        if both.empty:
            L.append("No (trace, cache size) pairs in common with the previous report.")
        else:
            if changed.empty:
                L.append(f"Hit rates unchanged across all {len(both)} common (trace, cache size) pairs.")
            else:
                t = pivot(both, "hit_rate_delta", 100).reindex(cmp_labels(both))
                L += [f"Hit-rate change in percentage points ({len(changed)} of {len(both)} pairs changed):", "",
                      md_table(t, "{:+.2f}")]
            # DRAM traffic can move without hit rates moving, e.g. when --flush adds write-backs.
            if (both["dram_bytes_delta"].abs() > 0).any():
                t = pivot(both, "dram_bytes_delta", 1 / 1024).reindex(cmp_labels(both))
                L += ["", "DRAM traffic change (KB):", "", md_table(t, "{:+.1f}")]
            else:
                L += ["", "DRAM traffic unchanged."]
        if not both.empty and both["total_cycles_pct"].notna().any():
            t = pivot(both, "total_cycles_pct").reindex(cmp_labels(both))
            L += ["", "Total cycle change (%):", "", md_table(t, "{:+.2f}")]
        elif not both.empty:
            L += ["", "No cycle comparison: the previous report has no cycle counts."]
        for status, word in (("new", "New"), ("removed", "No longer present")):
            s = cmp[cmp["status"] == status]
            if not s.empty:
                L += ["", f"{word}: " + ", ".join(sorted(set(s["label"])))]
        L.append("")

    prefetch = bool(df["stride_prefetch_enabled"].astype(bool).any())
    bypass = bool(df["bypass_output"].astype(bool).any())
    for n in cfg["matrix_sizes"]:
        sub = df[(df["matrix_size"] == n) & (df["workload"] == "gemm")]
        if sub.empty:
            continue
        L += [f"## {n}×{n} GEMM", ""]
        # Headline: best/worst per cache size
        L += ["**Best and worst hit rate per cache size**", "",
              "| Cache | Best | Worst | Baseline (ijk row_major fp32) |", "|---|---|---|---|"]
        base_label = "ijk row_major fp32"
        for size in cfg["cache_sizes"]:
            s = sub[sub["cache_size"] == size]
            if s.empty:
                continue
            best, worst = s.loc[s["hit_rate"].idxmax()], s.loc[s["hit_rate"].idxmin()]
            base = s[s["label"] == base_label]["hit_rate"]
            base_txt = f"{base.iloc[0] * 100:.1f}%" if not base.empty else "—"
            L.append(f"| {fmt_bytes(size)} | {best['label']} ({best['hit_rate'] * 100:.1f}%) | "
                     f"{worst['label']} ({worst['hit_rate'] * 100:.1f}%) | {base_txt} |")
        L.append("")
        for group in GROUPS:
            g = group_rows(sub, group)
            if g.empty:
                continue
            L += [f"### {group}", "", "Hit rate (%):", "",
                  md_table(pivot(g, "hit_rate", 100, "variant")), "",
                  "DRAM traffic (KB, read + written):", "",
                  md_table(pivot(g, "dram_bytes", 1 / 1024, "variant")), "",
                  "Cycles per line access:", "",
                  md_table(pivot(g, "cycles_per_access", 1, "variant"), "{:.2f}"), ""]
            if prefetch:
                L += ["Prefetch accuracy (%, useful ÷ issued):", "",
                      md_table(pivot(g, "prefetch_accuracy", 100, "variant")), "",
                      "Prefetch coverage (%, misses avoided by useful prefetches):", "",
                      md_table(pivot(g, "prefetch_coverage", 100, "variant")), ""]
        big = int(sub["cache_size"].max())
        s = sub[sub["cache_size"] == big].set_index("label").reindex(label_order(sub))
        t = pd.DataFrame({
            "hit %": s["hit_rate"] * 100,
            "read hit %": s["read_hit_rate"] * 100,
            "write hit %": s["write_hit_rate"] * 100,
            "compulsory %": s["compulsory_share"] * 100,
            "conflict %": s["conflict_share"] * 100,
            "capacity %": s["capacity_share"] * 100,
            "traffic / min": s["traffic_vs_min"],
            "FLOP / DRAM byte": s["flops_per_dram_byte"],
            "cycles / access": s["cycles_per_access"],
            "stall %": s["stall_share"] * 100,
            "FLOP / cycle": s["attained_flops_per_cycle"],
        })
        if bypass:
            t["bypassed KB"] = s["bypassed_bytes"] / 1024
        if prefetch:
            t["prefetches issued"] = s["prefetches_issued"].astype(float)
            t["pf accuracy %"] = s["prefetch_accuracy"] * 100
            t["pf coverage %"] = s["prefetch_coverage"] * 100
            t["pf timeliness (cycles)"] = s["prefetch_timeliness_cycles"]
        t.index.name = "trace"
        L += [f"### Detail at {fmt_bytes(big)}", "",
              "Miss shares are % of misses. *traffic / min* is DRAM bytes read ÷ compulsory-only traffic "
              "(1.0 = every line fetched exactly once). *cycles / access* and *stall %* (share of cycles "
              "spent waiting on memory) come from the simulator's cycle count. *FLOP / cycle* is 2N³ ÷ total "
              "cycles, the roofline's y-axis." + (" *bypassed KB* is output traffic sent straight to DRAM."
                                                  if bypass else "")
              + (" Prefetch timeliness is the mean lead at first demand use: positive = early, "
                 "negative = the demand waited." if prefetch else ""), "", md_table(t, "{:.2f}"), ""]

    conv = df[df["workload"] == "convolution"]
    for (height, width), sub in conv.groupby(["input_height", "input_width"], sort=True):
        L += [f"## Convolution — {int(height)}×{int(width)} input", "",
              "Each row is a convolution trace variant; labels identify channel counts, filter, "
              "activation layout, and precision.", "",
              "**Hit rate (%) by cache size**", "",
              md_table(pivot(sub, "hit_rate", 100)), "",
              "**DRAM traffic (KB, read + written)**", "",
              md_table(pivot(sub, "dram_bytes", 1 / 1024)), "",
              "**Cycles per line access**", "",
              md_table(pivot(sub, "cycles_per_access"), "{:.2f}"), ""]
        big = int(sub["cache_size"].max())
        detail = sub[sub["cache_size"] == big].set_index("label").reindex(label_order(sub))
        metrics = pd.DataFrame({
            "hit %": detail["hit_rate"] * 100,
            "compulsory misses": detail["compulsory_misses"],
            "conflict misses": detail["conflict_misses"],
            "capacity misses": detail["capacity_misses"],
            "DRAM bytes": detail["dram_bytes"],
            "FLOPs": detail["flops"],
            "FLOPs / DRAM byte": detail["flops_per_dram_byte"],
            "cycles / access": detail["cycles_per_access"],
        })
        metrics.index.name = "convolution trace"
        L += [f"### Convolution detail at {fmt_bytes(big)}", "",
              "FLOPs count two operations per multiply-accumulate. Cache and cycle values are "
              "simulator results for the serialized trace, not GPU execution measurements.", "",
              md_table(metrics, "{:.2f}"), ""]

    L += ["## Charts", "",
          "Roofline-style cache-model plots use an assumed compute ceiling (`--peak-flops`) and "
          "derived FLOPs divided by simulator cycles, including cache lookup and memory-stall costs. "
          "They are useful for comparing modeled memory behavior, not as measured hardware throughput. "
          "The plots use GEMM FLOPs; convolution results are reported separately.",
          ""]
    for c in charts:
        L += [f"![{c.stem}](charts/{c.name})", ""]
    L += ["All rows with derived metrics are in `metrics.csv`.", ""]
    return "\n".join(L)


def parse_meta(items):
    meta = {}
    for item in items or []:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"error: --meta expects KEY=VALUE, got {item!r}")
        meta[key] = value
    return meta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", default="output/results.csv", help="simulator CSV (default: %(default)s)")
    parser.add_argument("--reports-dir", default="output/reports", help="where reports go (default: %(default)s)")
    parser.add_argument("--label", help="suffix for the report directory name, e.g. 'assoc4'")
    cmp_group = parser.add_mutually_exclusive_group()
    cmp_group.add_argument("--compare", metavar="DIR", help="report directory to compare against "
                           "(default: the most recent earlier report)")
    cmp_group.add_argument("--no-compare", action="store_true", help="skip the comparison")
    parser.add_argument("--peak-flops", type=float, default=16.0, metavar="F",
                        help="assumed compute peak in FLOPs/cycle for the roofline (default: %(default)s)")
    parser.add_argument("--meta", action="append", metavar="KEY=VALUE",
                        help="extra run settings to record (repeatable); the pipeline passes its options here")
    args = parser.parse_args(argv)
    if not args.peak_flops > 0:
        parser.error("--peak-flops must be positive")
    # Console output uses ×, Δ and —; Windows pipes default to cp1252, which can't encode Δ.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    results = Path(args.results)
    if not results.exists():
        raise SystemExit(f"error: {results} not found. Run the pipeline first (make pipeline).")
    raw = pd.read_csv(results)
    if raw.empty:
        raise SystemExit(f"error: {results} has no rows.")
    missing = [c for c in ("total_cycles", "memory_stall_cycles", "flush_at_end", "bypassed_bytes")
               + TIMING_COLS + TENSOR_COLS + PREFETCH_COLS if c not in raw]
    if missing:
        raise SystemExit(f"error: {results} has no {', '.join(missing)} columns; it was written by an "
                         "older simulator. Rerun the pipeline (make pipeline).")
    df = add_metrics(raw)
    dup = df[df.duplicated(["trace_name", "cache_size"], keep=False)]
    if not dup.empty:
        raise SystemExit(f"error: {results} has more than one row for the same trace and cache size "
                         f"(e.g. {dup['trace_name'].iloc[0]} at {dup['cache_size'].iloc[0]} B). Tables would "
                         "average them. Report each simulator configuration separately and use --compare.")
    unknown = df[df["matrix_size"].isna()]["trace_name"].unique()
    if len(unknown):
        print(f"warning: unrecognised trace names left out of charts and tables: {', '.join(unknown)}",
              file=sys.stderr)

    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    name = now.strftime("%Y-%m-%d_%H%M%S") + (f"_{re.sub(r'[^A-Za-z0-9._-]+', '-', args.label)}" if args.label else "")
    out = reports_dir / name
    i = 2
    while out.exists():  # two reports within the same second
        out = reports_dir / f"{name}-{i}"
        i += 1
    (out / "charts").mkdir(parents=True)

    info = {
        "created": now.isoformat(timespec="seconds"),
        "results_source": str(results),
        "git": git_info(),
        "config": config_summary(df, args.peak_flops),
        "meta": parse_meta(args.meta),
    }
    if args.label:
        info["meta"] = {"label": args.label, **info["meta"]}

    # Comparison
    prev_dir = None if args.no_compare else (Path(args.compare) if args.compare else find_previous(reports_dir, out))
    cmp = prev_info = None
    if prev_dir is not None:
        if not (prev_dir / "metrics.csv").exists():
            raise SystemExit(f"error: {prev_dir}/metrics.csv not found")
        prev = pd.read_csv(prev_dir / "metrics.csv")
        prev = prev[prev["matrix_size"].notna()]  # unrecognised traces aren't compared
        info_path = prev_dir / "run_info.json"
        prev_info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else None
        cmp = compare(df[df["matrix_size"].notna()], prev)
        cmp.to_csv(out / "comparison.csv", index=False)
        info["compared_with"] = prev_dir.name

    # Charts
    known = df[df["matrix_size"].notna()]
    known_gemm = known[known["workload"] == "gemm"]
    known_conv = known[known["workload"] == "convolution"]
    charts = []
    for n in info["config"]["matrix_sizes"]:
        gemm_n = known_gemm[known_gemm["matrix_size"] == n]
        specs = []
        if not gemm_n.empty:
            specs = [
                (f"hit_rate_by_group_N{n}.png", lambda p: chart_groups_vs_cache(
                    known_gemm, n, "hit_rate", "Hit rate (%)", "Hit rate vs cache size", p, scale=100)),
                (f"dram_traffic_by_group_N{n}.png", lambda p: chart_groups_vs_cache(
                    known_gemm, n, "dram_bytes", "DRAM traffic (KB, log)", "DRAM traffic vs cache size", p,
                    scale=1 / 1024, logy=True)),
                (f"cycles_per_access_by_group_N{n}.png", lambda p: chart_groups_vs_cache(
                    known_gemm, n, "cycles_per_access", "Cycles per line access", "Cycles per access vs cache size", p)),
                (f"hit_rate_heatmap_N{n}.png", lambda p: chart_heatmap(known_gemm, n, p)),
                (f"miss_breakdown_N{n}.png", lambda p: chart_miss_breakdown(known_gemm, n, p)),
                (f"roofline_N{n}.png", lambda p: chart_roofline(known_gemm, n, args.peak_flops, p)),
            ]
            if gemm_n["stride_prefetch_enabled"].astype(bool).any():
                specs.append((f"prefetch_N{n}.png", lambda p: chart_prefetch(known_gemm, n, p)))
        for fname, draw in specs:
            draw(out / "charts" / fname)
            charts.append(out / "charts" / fname)
    for (height, width), _ in known_conv.groupby(
        ["input_height", "input_width"], sort=True
    ):
        path = out / "charts" / f"convolution_cache_H{int(height)}_W{int(width)}.png"
        if chart_convolution_vs_cache(known_conv, height, width, path):
            charts.append(path)
    if cmp is not None and cmp["hit_rate_delta"].notna().any():
        p = out / "charts" / "hit_rate_change_vs_previous.png"
        chart_comparison(cmp, p)
        charts.insert(0, p)

    # Files
    metrics = df.drop(columns=["trace"])
    missing_simulator_fields = set(raw.columns) - set(metrics.columns) - {"trace"}
    if missing_simulator_fields:
        raise RuntimeError(
            "Stage 3 would drop simulator fields: "
            + ", ".join(sorted(missing_simulator_fields))
        )
    metrics.to_csv(out / "metrics.csv", index=False)
    shutil.copy(results, out / "results.csv")
    (out / "run_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    summary = build_summary(known, info, cmp, prev_dir, prev_info, charts)
    (out / "summary.md").write_text(summary, encoding="utf-8")

    # Console summary: headline hit-rate table and comparison, so a rerun shows what moved.
    print(f"Report written to {out}/ (summary.md, metrics.csv, {len(charts)} charts)")
    for n in info["config"]["matrix_sizes"]:
        sub = known_gemm[known_gemm["matrix_size"] == n]
        if not sub.empty:
            t = pivot(sub, "hit_rate", 100).reindex(label_order(sub))
            print(f"\nHit rate (%) — {n}×{n} GEMM\n{t.round(1).to_string()}")
    for (height, width), sub in known_conv.groupby(
        ["input_height", "input_width"], sort=True
    ):
        t = pivot(sub, "hit_rate", 100).reindex(label_order(sub))
        print(
            f"\nHit rate (%) — {int(height)}×{int(width)} convolution\n"
            f"{t.round(1).to_string()}"
        )
    if cmp is not None:
        both = cmp[cmp["status"] == "both"]
        print(f"\nCompared with {prev_dir.name}:")
        if both.empty:
            print("  no (trace, cache size) pairs in common")
        elif (both["hit_rate_delta"].abs() <= 1e-9).all():
            print("  hit rates unchanged")
        else:
            print((pivot(both, "hit_rate_delta", 100).reindex(cmp_labels(both)).round(2)
                   .to_string()).replace("\n", "\n  ").join(["  Δ hit rate (pp)\n  ", ""]))
        for status in ("new", "removed"):
            s = cmp[cmp["status"] == status]
            if not s.empty:
                print(f"  {status}: {', '.join(sorted(set(s['label'])))}")


if __name__ == "__main__":
    main()
