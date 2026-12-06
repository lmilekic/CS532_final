"""Analysis of a parameter sweep (sweep.py): figures and summary.md for each experiment.

Usage:
    python sweep_analysis.py output/sweeps/<dir>    # same as: python sweep.py --analyze <dir>
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd
import seaborn as sns

import report  # noqa: F401  (sets the Agg backend and chart rcParams)
from report import BLUES, COLORS, MARKERS, TEXT_2, add_metrics, fmt_bytes, label_order, md_table
from sweep_experiments import EXPERIMENTS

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
            for kind, what in [("software", "single software"), ("hardware", "single hardware"),
                               ("combo", "pair")]:
                k = r[r["kind"] == kind]
                if k.empty:
                    continue
                best = k.loc[k["reduction"].idxmax()]
                lines.append(f"- Largest {what} gain ({name}): {_bar_label(best)}, "
                             f"{-best['reduction']:+.1%}" if kind != "combo" else
                             f"- Best pair ({name}): {_bar_label(best)}, {-best['reduction']:+.1%}")
        lines.append("")
        r = reductions(sub, "dram_bytes")
        t = r.pivot_table(index="label", columns="hw_change", values="reduction") * 100
        hw_order = [h for h in EXPERIMENTS["sw_vs_hw"].hw(n) if h["hw_change"] in t.columns]
        t = t[[h["hw_change"] for h in hw_order]].reindex([l for l in label_order(sub) if l in t.index])
        lines += ["DRAM-byte reduction vs naive baseline (%):", "", md_table(t), ""]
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


# --- Registry and summary ------------------------------------------------------------

FIGURES = {
    "sw_vs_hw": fig_sw_vs_hw,
    "tile_vs_cache": fig_tile_vs_cache,
    "sw_vs_cache": fig_sw_vs_cache,
}
NOTES = {
    "sw_vs_hw": notes_sw_vs_hw,
    "tile_vs_cache": notes_tile_vs_cache,
    "sw_vs_cache": notes_sw_vs_cache,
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
