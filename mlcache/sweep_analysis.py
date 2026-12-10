"""Analysis of a parameter sweep (sweep.py): figures and summary.md for each experiment.

Usage:
    python -m mlcache.sweep_analysis output/sweeps/<dir>    # same as: python -m mlcache.sweep --analyze <dir>
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Patch
import pandas as pd
import seaborn as sns

from . import report  # noqa: F401  (sets the Agg backend and chart rcParams)
from .report import BLUES, COLORS, MARKERS, TEXT_2, add_metrics, fmt_bytes, label_order, md_table
from .sweep_experiments import EXPERIMENTS, baseline_cache
from .trace_gen import LOOP_ORDERS, MEMORY_LAYOUTS, PRECISIONS

BASE_LABEL = "ijk row_major fp32"
BASE_HW = "baseline"
KNEE_THRESHOLD = 0.10
KIND_COLORS = {"software": COLORS[0], "hardware": COLORS[1], "combo": COLORS[2]}


# --- Data ------------------------------------------------------------------------

def load(sweep_dir):
    """results.csv with report.add_metrics columns plus experiment, n and hw_change."""
    path = Path(sweep_dir) / "results.csv"
    if not path.exists():
        raise SystemExit(f"error: {path} not found. Run the sweep first (make sweep).")
    raw = pd.read_csv(path)
    raw["hw_change"] = raw["hw_change"].fillna("")
    return add_metrics(raw)


def marginal_gains(values):
    """Fractional improvement of each step over the previous one: 1 - v[i]/v[i-1]."""
    return [1 - b / a if a else 0.0 for a, b in zip(values, values[1:])]


def knee(gains, threshold=KNEE_THRESHOLD):
    """Index of the step from which every remaining gain is below threshold, or None.

    A flat stretch followed by a big drop (the working set finally fits) is not a knee.
    """
    k = len(gains)
    while k > 0 and gains[k - 1] < threshold:
        k -= 1
    return k if k < len(gains) else None


def reductions(df, metric):
    """Per (n, label, hw_change): the metric and its fractional reduction vs the naive baseline.

    kind is baseline, software (only the trace differs), hardware (only the setting differs)
    or combo (both differ). Positive reduction is better.
    """
    out = []
    for n, g in df.groupby("n"):
        base = g[(g["label"] == BASE_LABEL) & (g["hw_change"] == BASE_HW)]
        if base.empty:
            continue
        base_value = float(base[metric].iloc[0])
        for _, r in g.iterrows():
            sw, hw = r["label"] != BASE_LABEL, r["hw_change"] != BASE_HW
            kind = "combo" if sw and hw else "software" if sw else "hardware" if hw else "baseline"
            out.append({"n": n, "label": r["label"], "hw_change": r["hw_change"], "kind": kind,
                        "value": r[metric], "reduction": 1 - r[metric] / base_value if base_value else 0.0})
    r = pd.DataFrame(out, columns=["n", "label", "hw_change", "kind", "value", "reduction"])
    return r.astype({"value": float, "reduction": float})


TIE_TOLERANCE = 0.01


def best(values, tol=TIE_TOLERANCE):
    """Index of the smallest value, or "no difference" if every value is within tol of it."""
    lo = values.min()
    if (values <= lo * (1 + tol)).all():
        return "no difference"
    return values.idxmin()


def diminishing_table(xs, values, fmt_x=str):
    """Markdown rows: each step, its value and its marginal gain; plus the knee sentence."""
    gains = marginal_gains(list(values))
    rows = pd.DataFrame({"value": list(values), "marginal gain %": [float("nan")] + [g * 100 for g in gains]},
                        index=pd.Index([fmt_x(x) for x in xs], name="step"))
    k = knee(gains)
    note = (f"Gains fall below {KNEE_THRESHOLD:.0%} after {fmt_x(xs[k])}." if k is not None
            else f"Every step still gains at least {KNEE_THRESHOLD:.0%}.")
    return rows, note


def _sizes(df):
    return sorted(df["n"].unique())


def _save(fig, path, caption):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path, caption


def _kb(series):
    return series / 1024


# --- sw_vs_hw ----------------------------------------------------------------------

def _bar_label(r):
    if r["kind"] == "software":
        return r["label"]
    if r["kind"] == "hardware":
        return r["hw_change"]
    return f"{r['label']} + {r['hw_change']}"


def fig_sw_vs_hw(df, figdir):
    figs = []
    for n in _sizes(df):
        sub = df[df["n"] == n]
        if reductions(sub, "dram_bytes").empty:
            print(f"warning: sw_vs_hw: no naive baseline run for {n}×{n}; skipping its chart", file=sys.stderr)
            continue
        fig, axes = plt.subplots(1, 2, figsize=(13, 6.5))
        for ax, (metric, title) in zip(axes, [("dram_bytes", "DRAM traffic"),
                                              ("memory_stall_cycles", "Memory stall cycles")]):
            r = reductions(sub, metric)
            singles = r[r["kind"].isin(["software", "hardware"])]
            combos = r[r["kind"] == "combo"].nlargest(5, "reduction")
            bars = pd.concat([singles, combos]).sort_values("reduction")
            # Improvement factor on a log axis: 99% and 99.8% reductions are 100× and 500×.
            factor = 1 / (1 - bars["reduction"])
            ax.barh([_bar_label(b) for _, b in bars.iterrows()], factor - 1, left=1,  # bars grow from 1×
                    color=[KIND_COLORS[k] for k in bars["kind"]])
            ax.set_xscale("log")
            ax.axvline(1, color=TEXT_2, linewidth=0.8)
            ax.set_title(title, loc="left")
            ax.set_xlabel("× less than naive ijk at baseline hardware (log; <1 is worse)")
            ax.tick_params(axis="y", labelsize=8)
        axes[1].legend(handles=[Patch(color=c, label=k if k != "combo" else "best 5 combos")
                                for k, c in KIND_COLORS.items()], loc="lower right")
        fig.suptitle(f"Software vs hardware changes — {n}×{n} GEMM", x=0.01, ha="left",
                     fontsize=13, fontweight="bold")
        figs.append(_save(fig, figdir / f"sw_vs_hw_N{n}.png",
                          f"{n}×{n}: reduction in DRAM bytes and memory stall cycles from each single "
                          "software or hardware change, and the best five pairs"))
    return figs


def notes_sw_vs_hw(df):
    lines = []
    for n in _sizes(df):
        sub = df[df["n"] == n]
        if reductions(sub, "dram_bytes").empty:
            lines += [f"**{n}×{n}**: no naive baseline run, so no comparison.", ""]
            continue
        lines += [f"**{n}×{n}**", ""]
        for metric, name in [("dram_bytes", "DRAM bytes"), ("memory_stall_cycles", "memory stall cycles")]:
            r = reductions(sub, metric)
            singles = r[r["kind"].isin(["software", "hardware"])]
            for kind, what in [("software", "single software"), ("hardware", "single hardware")]:
                k = r[r["kind"] == kind]
                if not k.empty:
                    best_row = k.loc[k["reduction"].idxmax()]
                    lines.append(f"- Largest {what} gain ({name}): {_bar_label(best_row)}, "
                                 f"reduction {best_row['reduction']:.1%}")
            combos = r[r["kind"] == "combo"]
            if combos.empty or singles.empty:
                continue
            pair, single = combos.loc[combos["reduction"].idxmax()], singles.loc[singles["reduction"].idxmax()]
            # Compare remaining traffic, not reductions: 99.8% vs 99.9% is a 2× difference.
            if pair["value"] >= single["value"] * (1 - TIE_TOLERANCE):
                lines.append(f"- Best pair ({name}): no pair beats {_bar_label(single)} alone")
            else:
                lines.append(f"- Best pair ({name}): {_bar_label(pair)}, reduction {pair['reduction']:.1%} "
                             f"({single['value'] / pair['value']:.1f}× less than {_bar_label(single)} alone)")
        lines.append("")
        r = reductions(sub, "dram_bytes")
        t = r.pivot_table(index="label", columns="hw_change", values="reduction") * 100
        hw_order = [h for h in EXPERIMENTS["sw_vs_hw"].hw(n) if h["hw_change"] in t.columns]
        t = t[[h["hw_change"] for h in hw_order]].reindex([l for l in label_order(sub) if l in t.index])
        lines += ["DRAM-byte reduction vs naive baseline (%, positive = less traffic; negative = more):", "",
                  md_table(t), ""]
    return lines


# --- tile_vs_cache -------------------------------------------------------------------

def _tile_key(r):
    return 0 if r["order"] != "tiled" else int(r["tile"])


def _tile_name(t):
    return "untiled" if t == 0 else f"T={t}"


def fig_tile_vs_cache(df, figdir):
    figs = []
    for n in _sizes(df):
        sub = df[df["n"] == n].copy()
        sub["tile_key"] = sub.apply(_tile_key, axis=1)
        tiles = sorted(sub["tile_key"].unique())
        fig, ax = plt.subplots(figsize=(8, 5))
        for i, (size, g) in enumerate(sub.groupby("cache_size")):
            g = g.set_index("tile_key").reindex(tiles)
            ax.plot(range(len(tiles)), _kb(g["dram_bytes"]), color=COLORS[i % len(COLORS)],
                    marker=MARKERS[i % len(MARKERS)], label=fmt_bytes(size))
        ax.set_xticks(range(len(tiles)), [_tile_name(t) for t in tiles])
        ax.set_yscale("log")
        ax.set_xlabel("Tile size")
        ax.set_ylabel("DRAM traffic (KB, log)")
        ax.legend(title="Cache size")
        ax.set_title(f"DRAM traffic vs tile size — {n}×{n}", loc="left")
        figs.append(_save(fig, figdir / f"tile_vs_cache_N{n}.png",
                          f"{n}×{n}: DRAM traffic for each tile size, one line per cache size"))

        table = sub.pivot_table(index="tile_key", columns="cache_size", values="dram_bytes")
        rel = table / table.loc[0]
        fig, ax = plt.subplots(figsize=(1.4 * len(rel.columns) + 2.5, 0.6 * len(rel) + 1.6))
        sns.heatmap(rel, annot=True, fmt=".2f", cmap=BLUES.reversed(), vmin=0, vmax=1, linewidths=0.5,
                    cbar_kws={"label": "DRAM bytes ÷ untiled"}, ax=ax,
                    xticklabels=[fmt_bytes(c) for c in rel.columns], yticklabels=[_tile_name(t) for t in rel.index])
        ax.set_xlabel("Cache size")
        ax.set_ylabel("Tile size")
        ax.set_title(f"Tiling benefit by capacity — {n}×{n}", loc="left")
        figs.append(_save(fig, figdir / f"tile_vs_cache_heatmap_N{n}.png",
                          f"{n}×{n}: DRAM bytes relative to untiled ijk at the same cache size (lower is better)"))
    return figs


def notes_tile_vs_cache(df):
    lines = []
    for n in _sizes(df):
        sub = df[df["n"] == n].copy()
        sub["tile_key"] = sub.apply(_tile_key, axis=1)
        lines += [f"**{n}×{n}**: marginal DRAM-byte gain per tile-size step, by cache size "
                  "(positive = less traffic than the previous step)", ""]
        for size, g in sub.groupby("cache_size"):
            g = g.sort_values("tile_key")
            rows, note = diminishing_table(list(g["tile_key"]), _kb(g["dram_bytes"]), _tile_name)
            lines.append(f"- {fmt_bytes(size)}: " + ", ".join(
                f"{s} {v:+.0f}%" for s, v in rows["marginal gain %"].dropna().items()) + f". {note}")
        lines.append("")
    return lines


# --- sw_vs_cache --------------------------------------------------------------------

SW_PANELS = [
    ("Loop order", lambda r: r["order"] != "tiled" and r["layout"] == "row_major" and r["precision"] == "fp32"),
    ("Layout (ijk)", lambda r: r["order"] == "ijk" and r["precision"] == "fp32"),
    ("Precision (ijk)", lambda r: r["order"] == "ijk" and r["layout"] == "row_major"),
    ("Tiling", lambda r: r["label"] == BASE_LABEL or (r["order"] == "tiled" and r["layout"] == "row_major"
                                                      and r["precision"] == "fp32")),
    ("Tiled T=16 combos", lambda r: r["label"] == BASE_LABEL or (r["order"] == "tiled" and r["tile"] == 16)),
]


def fig_sw_vs_cache(df, figdir):
    figs = []
    for n in _sizes(df):
        sub = df[df["n"] == n]
        sizes = sorted(sub["cache_size"].unique())
        fig, axes = plt.subplots(1, len(SW_PANELS), figsize=(4 * len(SW_PANELS), 4.6), sharey=True)
        for ax, (title, member) in zip(axes, SW_PANELS):
            g = sub[sub.apply(member, axis=1)]
            for i, label in enumerate(l for l in label_order(g)):
                v = g[g["label"] == label].sort_values("cache_size")
                base = label == BASE_LABEL
                ax.plot(v["cache_size"], _kb(v["dram_bytes"]), label=label,
                        color=TEXT_2 if base else COLORS[i % len(COLORS)],
                        linestyle="--" if base else "-", marker=None if base else MARKERS[i % len(MARKERS)],
                        markersize=4)
            report._cache_axis(ax, sizes)
            ax.tick_params(axis="x", labelrotation=45, labelsize=8)
            ax.set_yscale("log")
            ax.set_title(title, loc="left")
            ax.legend(fontsize=7)
        axes[0].set_ylabel("DRAM traffic (KB, log)")
        fig.suptitle(f"DRAM traffic vs cache size by software variant — {n}×{n}", x=0.01, ha="left",
                     fontsize=13, fontweight="bold")
        figs.append(_save(fig, figdir / f"sw_vs_cache_N{n}.png",
                          f"{n}×{n}: DRAM traffic vs cache size; dashed grey is the naive ijk baseline"))
    return figs


def notes_sw_vs_cache(df):
    lines = []
    for n in _sizes(df):
        sub = df[df["n"] == n]
        rows = []
        for label in label_order(sub):
            v = sub[sub["label"] == label].sort_values("cache_size")
            gains = marginal_gains(list(v["dram_bytes"]))
            k = knee(gains)
            rows.append({"variant": label, "smallest cache KB": v["dram_bytes"].iloc[0] / 1024,
                         "largest cache KB": v["dram_bytes"].iloc[-1] / 1024,
                         "capacity stops helping after": fmt_bytes(v["cache_size"].iloc[k]) if k is not None else "—"})
        t = pd.DataFrame(rows).set_index("variant")
        lines += [f"**{n}×{n}**: DRAM traffic at the smallest and largest cache, and the cache size after "
                  f"which doubling capacity cuts traffic by less than {KNEE_THRESHOLD:.0%}", "", md_table(t), ""]
    return lines


# --- Shared helpers for the remaining experiments --------------------------------------

THREE_C = [("compulsory", COLORS[0]), ("conflict", COLORS[1]), ("capacity", COLORS[2])]


def _at_baseline_cache(df, n):
    return df[(df["n"] == n) & (df["cache_size"] == baseline_cache(n))]


def _log2_axis(ax, values, label):
    ax.set_xscale("log", base=2)
    ax.set_xticks(values)
    ax.set_xticklabels([str(v) for v in values])
    ax.minorticks_off()
    ax.set_xlabel(label)


def _three_c_bars(ax, rows, x_labels):
    """Stacked 3C misses (thousands) for rows already ordered like x_labels."""
    bottom = pd.Series(0.0, index=range(len(rows)))
    for kind, color in THREE_C:
        vals = rows[f"{kind}_misses"].reset_index(drop=True).fillna(0) / 1000
        ax.bar(range(len(rows)), vals, bottom=bottom, color=color, edgecolor="white", linewidth=1, label=kind)
        bottom += vals
    ax.set_xticks(range(len(rows)), x_labels)
    ax.grid(axis="x", visible=False)


def _heatmap(table, ax, fmt_cell, cbar_label):
    """DRAM-traffic heatmap on a log colour scale, annotated with readable values."""
    annot = table.map(fmt_cell)
    sns.heatmap(table, annot=annot, fmt="", cmap=BLUES, norm=LogNorm(), linewidths=0.5,
                cbar_kws={"label": cbar_label}, ax=ax)


# --- line_size ---------------------------------------------------------------------

def fig_line_size(df, figdir):
    figs = []
    for n in _sizes(df):
        sub = df[df["n"] == n]
        sizes, lines = sorted(sub["cache_size"].unique()), sorted(sub["line_size"].unique())
        labels = label_order(sub)
        fig, axes = plt.subplots(1, len(sizes), figsize=(3.4 * len(sizes), 4), sharey=True, squeeze=False)
        for ax, size in zip(axes[0], sizes):
            for i, label in enumerate(labels):
                v = sub[(sub["cache_size"] == size) & (sub["label"] == label)].sort_values("line_size")
                ax.plot(v["line_size"], _kb(v["dram_bytes"]), color=COLORS[i], marker=MARKERS[i], label=label)
            _log2_axis(ax, lines, "Line size (B)")
            ax.set_yscale("log")
            ax.set_title(fmt_bytes(size), loc="left")
        axes[0][0].set_ylabel("DRAM traffic (KB, log)")
        axes[0][-1].legend(fontsize=8)
        fig.suptitle(f"DRAM traffic vs line size, by cache size — {n}×{n}", x=0.01, ha="left",
                     fontsize=13, fontweight="bold")
        figs.append(_save(fig, figdir / f"line_size_N{n}.png",
                          f"{n}×{n}: DRAM traffic vs line size; one panel per cache size, one line per trace"))

        base = _at_baseline_cache(sub, n)
        fig, axes = plt.subplots(1, len(labels), figsize=(3.6 * len(labels), 3.8), squeeze=False)
        for ax, label in zip(axes[0], labels):
            rows = base[base["label"] == label].sort_values("line_size")
            _three_c_bars(ax, rows, [str(x) for x in rows["line_size"]])
            ax.set_title(label, loc="left")
            ax.set_xlabel("Line size (B)")
        axes[0][0].set_ylabel("Misses (thousands)")
        axes[0][-1].legend(fontsize=8)
        fig.suptitle(f"3C misses vs line size at {fmt_bytes(baseline_cache(n))} — {n}×{n}", x=0.01, ha="left",
                     fontsize=13, fontweight="bold")
        figs.append(_save(fig, figdir / f"line_size_3c_N{n}.png",
                          f"{n}×{n}: compulsory / conflict / capacity misses vs line size at the baseline cache"))
    return figs


def notes_line_size(df):
    lines = []
    for n in _sizes(df):
        base = _at_baseline_cache(df, n)
        t = base.pivot_table(index="label", columns="line_size", values="dram_bytes") / 1024
        t = t.reindex([l for l in label_order(base) if l in t.index])
        stalls = base.pivot_table(index="label", columns="line_size", values="memory_stall_cycles")

        def fmt(b):
            return b if isinstance(b, str) else f"{b} B"
        picks = [f"{label}: traffic → {fmt(best(t.loc[label]))}, stalls → {fmt(best(stalls.loc[label]))}"
                 for label in t.index]
        t.columns = [f"{c} B" for c in t.columns]
        lines += [f"**{n}×{n}** at {fmt_bytes(baseline_cache(n))}: DRAM traffic (KB) by line size", "",
                  md_table(t), "", f"Best line size (\"no difference\" = all within {TIE_TOLERANCE:.0%}):", ""]
        lines += [f"- {p}" for p in picks] + [""]
    return lines


# --- assoc_policy ----------------------------------------------------------------

def fig_assoc_policy(df, figdir):
    figs = []
    for n in _sizes(df):
        sub = df[df["n"] == n]
        labels, assocs = label_order(sub), sorted(sub["associativity"].unique())
        policies = list(dict.fromkeys(sub["policy"]))
        fig, axes = plt.subplots(1, len(labels), figsize=(3.8 * len(labels), 3.8), squeeze=False)
        for ax, label in zip(axes[0], labels):
            for i, policy in enumerate(policies):
                v = sub[(sub["label"] == label) & (sub["policy"] == policy)].sort_values("associativity")
                ax.plot(v["associativity"], v["miss_rate"] * 100, color=COLORS[i], marker=MARKERS[i], label=policy)
            _log2_axis(ax, assocs, "Associativity (ways)")
            ax.set_title(label, loc="left")
        axes[0][0].set_ylabel("Miss rate (%)")
        axes[0][-1].legend(title="Policy")
        fig.suptitle(f"Miss rate vs associativity and policy at {fmt_bytes(baseline_cache(n))} — {n}×{n}",
                     x=0.01, ha="left", fontsize=13, fontweight="bold")
        figs.append(_save(fig, figdir / f"assoc_policy_N{n}.png",
                          f"{n}×{n}: miss rate vs associativity, one line per replacement policy"))

        lru = sub[sub["policy"] == "LRU"]
        fig, axes = plt.subplots(1, len(labels), figsize=(3.6 * len(labels), 3.8), squeeze=False)
        for ax, label in zip(axes[0], labels):
            rows = lru[lru["label"] == label].sort_values("associativity")
            _three_c_bars(ax, rows, [str(a) for a in rows["associativity"]])
            ax.set_title(label, loc="left")
            ax.set_xlabel("Associativity (ways)")
        axes[0][0].set_ylabel("Misses (thousands)")
        axes[0][-1].legend(fontsize=8)
        fig.suptitle(f"3C misses vs associativity (LRU) — {n}×{n}", x=0.01, ha="left", fontsize=13,
                     fontweight="bold")
        figs.append(_save(fig, figdir / f"assoc_policy_3c_N{n}.png",
                          f"{n}×{n}: compulsory / conflict / capacity misses vs associativity under LRU"))

        tiled_lru = lru[lru["label"] == "tiled T=16"].sort_values("associativity")
        if not tiled_lru.empty:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            _three_c_bars(ax, tiled_lru, [str(a) for a in tiled_lru["associativity"]])
            ax.set_xlabel("Associativity (ways)")
            ax.set_ylabel("Misses (thousands)")
            ax.legend()
            ax.set_title(f"3C miss classification: tiled T=16 — {n}×{n}", loc="left")
            figs.append(_save(fig, figdir / f"assoc_policy_3c_tiled_N{n}.png",
                              f"{n}×{n} tiled GEMM: compulsory, conflict, and capacity misses by associativity under LRU"))
    return figs


def notes_assoc_policy(df):
    lines = []
    for n in _sizes(df):
        sub = df[df["n"] == n]
        hit = sub.pivot_table(index=["label", "associativity"], columns="policy", values="hit_rate")
        lines += [f"**{n}×{n}**", ""]
        if {"LRU", "RANDOM"} <= set(hit.columns):
            gap = (hit["LRU"] - hit["RANDOM"]).reset_index(name="gap")
            gap = gap[gap["associativity"] >= 4]
            if not gap.empty:
                worst = gap.loc[gap["gap"].abs().idxmax()]
                lines.append(f"- Largest LRU − random hit-rate gap at ≥4 ways: {worst['gap'] * 100:+.2f} pp "
                             f"({worst['label']}, {int(worst['associativity'])}-way).")
        lru = sub[sub["policy"] == "LRU"]
        for label in label_order(lru):
            v = lru[lru["label"] == label].sort_values("associativity")
            misses = list(v["read_misses"] + v["write_misses"])
            k = knee(marginal_gains(misses))
            note = (f"more ways stop helping after {int(v['associativity'].iloc[k])}-way" if k is not None
                    else "every doubling of ways still cuts misses by ≥10%")
            lines.append(f"- {label} (LRU): conflict misses {int(v['conflict_misses'].iloc[0]):,} at "
                         f"{int(v['associativity'].iloc[0])}-way → {int(v['conflict_misses'].iloc[-1]):,} at "
                         f"{int(v['associativity'].iloc[-1])}-way; {note}.")
        lines.append("")
    return lines


# --- prefetch ----------------------------------------------------------------------

def _with_distance(df):
    df = df.copy()
    df["distance"] = df["prefetch_distance"].where(df["stride_prefetch_enabled"].astype(bool), 0).astype(int)
    return df


def fig_prefetch(df, figdir):
    figs = []
    for n in _sizes(df):
        base = _with_distance(_at_baseline_cache(df, n))
        labels = label_order(base)
        on = base[base["distance"] > 0]
        dists = sorted(on["distance"].unique())
        fig, axes = plt.subplots(3, 1, figsize=(max(8, 1.2 * len(labels)), 9), sharex=True)
        metrics = [("prefetch_accuracy", "Accuracy (%)", 100), ("prefetch_coverage", "Coverage (%)", 100),
                   ("prefetch_timeliness_cycles", "Timeliness (cycles early)", 1)]
        width = 0.8 / max(len(dists), 1)
        for ax, (col, ylabel, scale) in zip(axes, metrics):
            for j, d in enumerate(dists):
                v = on[on["distance"] == d].set_index("label").reindex(labels)
                ax.bar([i + (j - (len(dists) - 1) / 2) * width for i in range(len(labels))], v[col] * scale,
                       width=width, color=COLORS[j], label=f"distance {d}")
            ax.set_ylabel(ylabel)
            ax.axhline(0, color=TEXT_2, linewidth=0.8)
            ax.grid(axis="x", visible=False)
        axes[0].legend(ncols=len(dists), loc="lower left", bbox_to_anchor=(0, 1.02))
        for i, label in enumerate(labels):  # no bars at all means the prefetcher never triggered
            if on[on["label"] == label]["prefetches_issued"].sum() == 0:
                axes[0].text(i, 2, "none issued", ha="center", va="bottom", fontsize=8, color=TEXT_2, rotation=90)
        axes[-1].set_xticks(range(len(labels)), labels, rotation=30, ha="right")
        fig.suptitle(f"Stride prefetcher efficiency at {fmt_bytes(baseline_cache(n))} — {n}×{n}", x=0.01, y=1.03,
                     ha="left", fontsize=13, fontweight="bold")
        figs.append(_save(fig, figdir / f"prefetch_efficiency_N{n}.png",
                          f"{n}×{n}: prefetch accuracy, coverage and timeliness by access pattern and distance"))

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for ax, (col, ylabel) in zip(axes, [("dram_bytes", "DRAM traffic (KB, log)"),
                                            ("memory_stall_cycles", "Memory stall cycles (log)")]):
            for i, label in enumerate(labels):
                v = base[base["label"] == label].sort_values("distance")
                y = _kb(v[col]) if col == "dram_bytes" else v[col]
                ax.plot(range(len(v)), y, color=COLORS[i % len(COLORS)], marker=MARKERS[i % len(MARKERS)], label=label)
            ax.set_xticks(range(len(dists) + 1), ["off"] + [str(d) for d in dists])
            ax.set_xlabel("Prefetch distance (lines)")
            ax.set_yscale("log")
            ax.set_ylabel(ylabel)
        axes[1].legend(fontsize=8)
        fig.suptitle(f"Effect of prefetch distance at {fmt_bytes(baseline_cache(n))} — {n}×{n}", x=0.01,
                     ha="left", fontsize=13, fontweight="bold")
        figs.append(_save(fig, figdir / f"prefetch_distance_N{n}.png",
                          f"{n}×{n}: DRAM traffic and memory stall cycles vs prefetch distance"))
    return figs


def notes_prefetch(df):
    lines = []
    for n in _sizes(df):
        base = _with_distance(_at_baseline_cache(df, n))
        rows = []
        for label in label_order(base):
            v = base[base["label"] == label].set_index("distance").sort_index()
            stalls = list(v["memory_stall_cycles"])
            k = knee(marginal_gains(stalls))
            rows.append({"trace": label,
                         "stall reduction at best distance %": (1 - v["memory_stall_cycles"].min() / v.loc[0, "memory_stall_cycles"]) * 100,
                         "DRAM reduction at best %": (1 - v.loc[v["memory_stall_cycles"].idxmin(), "dram_bytes"] / v.loc[0, "dram_bytes"]) * 100,
                         "best distance": str(int(v["memory_stall_cycles"].idxmin())) if v["memory_stall_cycles"].idxmin() else "off",
                         "accuracy % (d=2)": v.loc[2, "prefetch_accuracy"] * 100 if 2 in v.index else float("nan"),
                         "coverage % (d=2)": v.loc[2, "prefetch_coverage"] * 100 if 2 in v.index else float("nan"),
                         "gains <10% after": ("off" if k == 0 else str(int(v.index[k]))) if k is not None else "—"})
        t = pd.DataFrame(rows).set_index("trace")
        lines += [f"**{n}×{n}** at {fmt_bytes(baseline_cache(n))} (reductions vs prefetch off; positive = better, negative = worse)",
                  "", md_table(t), ""]
        silent = [l for l in label_order(base)
                  if base[(base["label"] == l) & (base["distance"] > 0)]["prefetches_issued"].sum() == 0]
        if silent:
            lines += [f"No prefetches were issued for {', '.join(silent)}. The simulator's stride detector resets "
                      "on repeated accesses to the same line (block stride 0), so unit-stride streams never "
                      "train it.", ""]
    return lines


# --- layout_order and precision_line ----------------------------------------------------

def fig_layout_order(df, figdir):
    figs = []
    for n in _sizes(df):
        sub = df[df["n"] == n]
        t = sub.pivot_table(index="order", columns="layout", values="dram_bytes") / 1024
        t = t.reindex(index=[o for o in LOOP_ORDERS if o in t.index],
                      columns=[l for l in MEMORY_LAYOUTS if l in t.columns])
        fig, ax = plt.subplots(figsize=(6.5, 5))
        _heatmap(t, ax, lambda v: f"{v:,.0f}", "DRAM traffic (KB, log colour)")
        ax.set_xlabel("Layout")
        ax.set_ylabel("Loop order")
        ax.set_title(f"DRAM traffic: loop order × layout at {fmt_bytes(baseline_cache(n))} — {n}×{n}", loc="left")
        figs.append(_save(fig, figdir / f"layout_order_N{n}.png",
                          f"{n}×{n}: DRAM traffic (KB) for every loop order and layout"))
    return figs


def notes_layout_order(df):
    lines = []
    for n in _sizes(df):
        sub = df[df["n"] == n]
        t = sub.pivot_table(index="order", columns="layout", values="dram_bytes")
        best = {layout: t[layout].idxmin() for layout in t.columns}
        lines.append(f"- {n}×{n}: best loop order per layout: "
                     + ", ".join(f"{layout} → {o} ({t.loc[o, layout] / 1024:,.0f} KB)" for layout, o in best.items())
                     + ".")
    return lines + [""]


def fig_precision_line(df, figdir):
    figs = []
    for n in _sizes(df):
        sub = df[df["n"] == n]
        t = sub.pivot_table(index="precision", columns="line_size", values="dram_bytes") / 1024
        t = t.reindex([p for p in PRECISIONS if p in t.index])
        fig, ax = plt.subplots(figsize=(6.5, 4))
        _heatmap(t, ax, lambda v: f"{v:,.0f}", "DRAM traffic (KB, log colour)")
        ax.set_xlabel("Line size (B)")
        ax.set_ylabel("Precision")
        ax.set_title(f"DRAM traffic: precision × line size at {fmt_bytes(baseline_cache(n))} — {n}×{n}", loc="left")
        figs.append(_save(fig, figdir / f"precision_line_N{n}.png",
                          f"{n}×{n}: DRAM traffic (KB) for every precision and line size (naive ijk)"))
    return figs


def notes_precision_line(df):
    lines = []
    for n in _sizes(df):
        sub = df[df["n"] == n]
        t = sub.pivot_table(index="precision", columns="line_size", values="dram_bytes")
        picks = [(p, best(t.loc[p])) for p in PRECISIONS if p in t.index]
        lines.append(f"- {n}×{n}: lowest-traffic line size per precision: "
                     + ", ".join(f"{p} → {b if isinstance(b, str) else f'{b} B'}" for p, b in picks) + ".")
    return lines + [""]


# --- Roofline (sw_vs_hw) ------------------------------------------------------------

def fig_roofline(df, figdir):
    figs = []
    peak = df.attrs.get("peak_flops", 16.0)
    for n in _sizes(df):
        sub = df[df["n"] == n].dropna(subset=["flops_per_dram_byte", "attained_flops_per_cycle"])
        if sub.empty:
            continue
        labels = label_order(sub)
        changes = list(dict.fromkeys(h["hw_change"] for h in EXPERIMENTS["sw_vs_hw"].hw(n)))
        changes = [c for c in changes if c in set(sub["hw_change"])]
        bw = float(sub["dram_bandwidth_bytes_per_cycle"].iloc[0])
        ridge = peak / bw
        x_lo = min(sub["flops_per_dram_byte"].min(), ridge) / 3
        x_hi = max(sub["flops_per_dram_byte"].max(), ridge) * 3
        fig, ax = plt.subplots(figsize=(10, 6.5))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.plot([x_lo, ridge, x_hi], [bw * x_lo, peak, peak], color="#191919", linewidth=1.5, zorder=1)
        ax.text(x_hi, peak, f"assumed peak {peak:g} FLOP/cycle ", ha="right", va="bottom", fontsize=8, color=TEXT_2)
        ax.text(x_lo * 1.2, bw * x_lo * 1.3, f"{bw:g} B/cycle", fontsize=8, color=TEXT_2, rotation=30)
        for _, r in sub.iterrows():
            ax.plot(r["flops_per_dram_byte"], r["attained_flops_per_cycle"], linestyle="none",
                    marker=MARKERS[labels.index(r["label"]) % len(MARKERS)], markersize=8, alpha=0.85,
                    color=COLORS[changes.index(r["hw_change"]) % len(COLORS)], zorder=3)
        sw_handles = [plt.Line2D([], [], linestyle="none", marker=MARKERS[i % len(MARKERS)], color=TEXT_2,
                                 label=l) for i, l in enumerate(labels)]
        hw_handles = [Patch(color=COLORS[i % len(COLORS)], label=c) for i, c in enumerate(changes)]
        leg = ax.legend(handles=sw_handles, title="Software (marker)", loc="upper left", fontsize=8)
        ax.add_artist(leg)
        ax.legend(handles=hw_handles, title="Hardware (colour)", loc="lower right", fontsize=8)
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(sub["attained_flops_per_cycle"].min() / 3, peak * 3)
        ax.set_xlabel("Operational intensity (FLOPs / DRAM byte)")
        ax.set_ylabel("Attained FLOPs / cycle")
        ax.set_title(f"Roofline: software × hardware changes — {n}×{n}", loc="left")
        figs.append(_save(fig, figdir / f"roofline_N{n}.png",
                          f"{n}×{n}: every software × hardware pair on a roofline. The compute peak is assumed; "
                          "points far below the bandwidth roof are latency-bound (the simulator serializes demand "
                          "misses). Overlapping points mean the hardware change had no effect."))
    return figs


def fig_sw_vs_hw_all(df, figdir):
    return fig_sw_vs_hw(df, figdir) + fig_roofline(df, figdir)


# --- Stage 2 feature comparisons ---------------------------------------------------

FEATURE_METRICS = {
    "split_buffers": [("dram_bytes", "DRAM traffic (B)"),
                      ("memory_stall_cycles", "Memory stall cycles")],
    "output_bypass": [("dram_bytes", "DRAM traffic (B)"),
                      ("memory_stall_cycles", "Memory stall cycles")],
    "flush": [("dram_bytes_written", "DRAM bytes written"),
              ("memory_stall_cycles", "Memory stall cycles")],
    "timing": [("total_cycles", "Total modeled cycles"),
               ("memory_stall_cycles", "Memory stall cycles"),
               ("dram_bytes", "DRAM traffic (B)")],
}


def fig_feature_comparison(df, figdir, experiment):
    figs = []
    metrics = FEATURE_METRICS[experiment]
    for n in _sizes(df):
        subset = df[df["n"] == n]
        for label in label_order(subset):
            rows = subset[subset["label"] == label]
            changes = list(dict.fromkeys(rows["hw_change"]))
            rows = rows.set_index("hw_change").reindex(changes)
            if rows["workload"].iloc[0] == "convolution":
                workload = (f"{int(rows['input_height'].iloc[0])}×"
                            f"{int(rows['input_width'].iloc[0])} convolution")
            else:
                workload = f"{int(rows['matrix_size'].iloc[0])}×{int(rows['matrix_size'].iloc[0])} GEMM"
            fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4.5))
            if len(metrics) == 1:
                axes = [axes]
            for ax, (metric, ylabel) in zip(axes, metrics):
                values = rows[metric]
                bars = ax.bar(range(len(changes)), values, color=COLORS[0])
                ax.set_xticks(range(len(changes)), changes, rotation=35, ha="right")
                ax.set_ylabel(ylabel)
                ax.set_title(ylabel, loc="left")
                if values.max() > 0 and values.min() > 0 and values.max() / values.min() >= 100:
                    ax.set_yscale("log")
                ax.bar_label(bars, labels=[f"{v:,.3g}" for v in values], fontsize=7, padding=2)
            fig.suptitle(f"{experiment.replace('_', ' ').title()} — {label}, {workload}", x=0.01,
                         ha="left", fontsize=13, fontweight="bold")
            safe_label = "".join(c if c.isalnum() else "_" for c in label).strip("_")
            filename = f"{experiment}_N{n}_{safe_label}.png"
            figs.append(_save(fig, figdir / filename,
                              f"{workload} ({label}): measured metrics across {experiment.replace('_', ' ')} settings"))
    return figs


def _feature_figure(experiment):
    return lambda df, figdir: fig_feature_comparison(df, figdir, experiment)


def notes_feature_comparison(df):
    lines = []
    for n in _sizes(df):
        sub = df[df["n"] == n]
        for label in label_order(sub):
            rows = sub[sub["label"] == label]
            if rows["workload"].iloc[0] == "convolution":
                workload = (f"{int(rows['input_height'].iloc[0])}×"
                            f"{int(rows['input_width'].iloc[0])} convolution")
            else:
                workload = f"{int(rows['matrix_size'].iloc[0])}×{int(rows['matrix_size'].iloc[0])} GEMM"
            lines += [f"**{workload} — {label}**", ""]
            for metric, title in FEATURE_METRICS[rows["experiment"].iloc[0]]:
                table = rows.set_index("hw_change")[[metric]].rename(columns={metric: title})
                lines += [f"{title}:", "", md_table(table), ""]
    if not lines:
        return lines
    if "flush" in set(df["experiment"]):
        lines += ["Flush comparison caveat: disabling the final flush excludes dirty lines still resident "
                  "at trace end; it is not a complete writeback-inclusive workload result.", ""]
    return lines


# --- Registry and summary ------------------------------------------------------------

FIGURES = {
    "sw_vs_cache": fig_sw_vs_cache,
    "tile_vs_cache": fig_tile_vs_cache,
    "line_size": fig_line_size,
    "assoc_policy": fig_assoc_policy,
    "prefetch": fig_prefetch,
    "layout_order": fig_layout_order,
    "precision_line": fig_precision_line,
    "sw_vs_hw": fig_sw_vs_hw_all,
    "split_buffers": _feature_figure("split_buffers"),
    "output_bypass": _feature_figure("output_bypass"),
    "flush": _feature_figure("flush"),
    "timing": _feature_figure("timing"),
}
NOTES = {
    "sw_vs_cache": notes_sw_vs_cache,
    "tile_vs_cache": notes_tile_vs_cache,
    "line_size": notes_line_size,
    "assoc_policy": notes_assoc_policy,
    "prefetch": notes_prefetch,
    "layout_order": notes_layout_order,
    "precision_line": notes_precision_line,
    "sw_vs_hw": notes_sw_vs_hw,
    "split_buffers": notes_feature_comparison,
    "output_bypass": notes_feature_comparison,
    "flush": notes_feature_comparison,
    "timing": notes_feature_comparison,
}


def analyze(sweep_dir, peak_flops=16.0):
    """Write figures/ and summary.md for a sweep directory; return the summary path."""
    sweep_dir = Path(sweep_dir)
    df = load(sweep_dir)
    df.attrs["peak_flops"] = peak_flops
    figdir = sweep_dir / "figures"
    figdir.mkdir(exist_ok=True)
    info_path = sweep_dir / "run_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    git = info.get("git") or {}

    L = [f"# Parameter sweep — {sweep_dir.name}", "",
         f"Git commit `{git.get('commit')}`{' (dirty)' if git.get('dirty') else ''}, matrix sizes "
         f"{', '.join(str(n) for n in _sizes(df))}. Baseline hardware: 64 B lines, 8-way, LRU, no prefetch, "
         "cache 2·N² bytes, dirty lines flushed at the end. "
         f"{len(info.get('skipped', []))} runs skipped for invalid cache geometry.", ""]
    present = list(dict.fromkeys(df["experiment"]))
    for name in present:
        if name not in EXPERIMENTS or name not in FIGURES:
            print(f"warning: no analysis for experiment '{name}'; skipping it", file=sys.stderr)
    for name in EXPERIMENTS:
        if name not in present or name not in FIGURES:
            continue
        sub = df[df["experiment"] == name].copy()
        sub.attrs = df.attrs
        L += [f"## {name}", "", f"*{EXPERIMENTS[name].question}*", ""]
        for path, caption in FIGURES[name](sub, figdir):
            L += [f"![{caption}](figures/{path.name})", "", f"*{caption}*", ""]
        L += NOTES.get(name, lambda d: [])(sub)
    summary = sweep_dir / "summary.md"
    summary.write_text("\n".join(L) + "\n", encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("sweep_dir", help="sweep directory containing results.csv")
    parser.add_argument("--peak-flops", type=float, default=16.0, metavar="F",
                        help="assumed compute peak in FLOPs/cycle for the roofline (default: %(default)s)")
    args = parser.parse_args(argv)
    print(f"Summary written to {analyze(Path(args.sweep_dir), args.peak_flops)}")


if __name__ == "__main__":
    main()
