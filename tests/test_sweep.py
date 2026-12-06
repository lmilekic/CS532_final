"""Tests for the parameter sweep: trace naming, experiments, runner and analysis.

Run from the repo root: .venv/bin/python -m pytest tests/test_sweep.py
"""

from pathlib import Path

import report
import trace_gen


# --- Trace naming (trace_gen / report) ----------------------------------------

def test_existing_names_unchanged():
    assert trace_gen.trace_filename(32) == "gemm_32_ijk_row_major_fp32.bin"
    assert trace_gen.trace_filename(32, order="ikj", layout="blocked") == "gemm_32_ikj_blocked_fp32.bin"
    assert trace_gen.trace_filename(64, tiled=True, tile_size=16) == "gemm_64_tiled_tile16.bin"
    for name, _ in trace_gen.trace_configs(32):
        assert report.parse_trace(name)["matrix_size"] == 32


def test_tiled_combo_name_roundtrip():
    name = trace_gen.trace_filename(64, layout="col_major", precision="int8", tiled=True, tile_size=8)
    assert name == "gemm_64_tiled_tile8_col_major_int8.bin"
    d = report.parse_trace(name)
    assert (d["order"], d["tile"], d["layout"], d["precision"]) == ("tiled", 8, "col_major", "int8")


def test_generate_trace_writes_named_file(tmp_path):
    p = trace_gen.generate_trace(8, {"tiled": True, "tile_size": 4, "layout": "blocked"}, tmp_path)
    assert p == tmp_path / "gemm_8_tiled_tile4_blocked_fp32.bin"
    assert p.stat().st_size == (2 * 8**3 + 8**2) * trace_gen.RECORD_SIZE


# --- Experiment definitions (sweep_experiments) -------------------------------

import sweep_experiments as se  # noqa: E402


def test_cache_sizes_scale_with_n():
    assert se.cache_sizes(64) == [2048, 4096, 8192, 16384, 32768]
    assert se.cache_sizes(32) == [512, 1024, 2048, 4096, 8192]
    assert se.baseline_cache(64) == 8192


def test_experiment_set():
    assert list(se.EXPERIMENTS) == ["sw_vs_cache", "tile_vs_cache", "line_size", "assoc_policy",
                                    "prefetch", "layout_order", "precision_line", "sw_vs_hw"]
    hw = se.EXPERIMENTS["sw_vs_hw"].hw(64)
    assert [h["hw_change"] for h in hw] == ["baseline", "2× cache", "4× cache", "2× assoc",
                                            "2× line", "prefetch d=2"]


def test_tile_larger_than_n_dropped(capsys):
    specs = se.traces_for(se.EXPERIMENTS["tile_vs_cache"], 16)
    assert all(s.get("tile_size", 0) <= 16 for s in specs if s.get("tiled"))
    assert "tile" in capsys.readouterr().err


# --- Runner (sweep) ------------------------------------------------------------

import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import sweep  # noqa: E402

needs_sim = pytest.mark.skipif(sweep.find_simulator_or_none() is None, reason="simulator not built")
BASE_SETTINGS = {"size": 8192, "line": 64, "assoc": 8, "policy": "lru", "prefetch": 0}


def test_valid_geometry():
    assert sweep.valid_geometry(8192, 64, 8)
    assert not sweep.valid_geometry(512, 128, 8)      # capacity smaller than one set
    assert not sweep.valid_geometry(3 * 1024, 64, 8)  # 6 sets, not a power of two


def test_flags_always_flush():
    f = sweep.sim_flags({**BASE_SETTINGS, "prefetch": 2})
    assert "--flush" in f and "--csv" in f and f[f.index("--prefetch-distance") + 1] == "2"
    assert "--prefetch-distance" not in sweep.sim_flags(BASE_SETTINGS)


def test_expand_skips_invalid(tmp_path):
    rows, skipped = sweep.expand_jobs(["line_size"], [32], tmp_path)
    assert rows and skipped
    assert all(not sweep.valid_geometry(s["settings"]["size"], s["settings"]["line"], s["settings"]["assoc"])
               for s in skipped)


def test_unknown_experiment_errors(capsys):
    with pytest.raises(SystemExit):
        sweep.main(["--experiments", "nope", "--no-analyze"])
    assert "layout_order" in capsys.readouterr().err


def test_stale_trace_regenerated(tmp_path, monkeypatch):
    generator = tmp_path / "trace_gen.py"  # stand-in, so the real file's mtime is untouched
    generator.write_text("")
    monkeypatch.setattr(sweep, "TRACE_GEN", generator)
    rows, _ = sweep.expand_jobs(["layout_order"], [16], tmp_path)  # n=8: baseline cache < one set
    assert sweep.ensure_traces(rows, tmp_path) == 18
    assert sweep.ensure_traces(rows, tmp_path) == 0
    old = time.time() - 3600
    for p in tmp_path.glob("*.bin"):
        os.utime(p, (old, old))
    os.utime(generator)
    assert sweep.ensure_traces(rows, tmp_path) == 18


@needs_sim
def test_small_sweep_end_to_end(tmp_path):
    d = sweep.run_sweep(["layout_order", "sw_vs_hw"], [16], out_root=tmp_path, label="t")
    df = pd.read_csv(d / "results.csv")
    assert set(df["experiment"]) == {"layout_order", "sw_vs_hw"}
    assert (df["flush_at_end"] == 1).all()
    info = json.loads((d / "run_info.json").read_text())
    assert info["rows"] == len(df) and info["jobs_run"] < len(df)  # the ijk baseline job is shared


@needs_sim
def test_sim_failure_leaves_no_results(tmp_path, monkeypatch):
    monkeypatch.setattr(sweep, "sim_flags", lambda s: ["--size", "abc", "--csv"])
    with pytest.raises(SystemExit):
        sweep.run_sweep(["layout_order"], [16], out_root=tmp_path)
    assert not list(tmp_path.glob("*/results.csv*"))


# --- Analysis (sweep_analysis) -------------------------------------------------

import sweep_analysis as sa  # noqa: E402


def test_marginal_gains_and_knee():
    g = sa.marginal_gains([100, 50, 40, 38])
    assert g == pytest.approx([0.5, 0.2, 0.05])
    assert sa.knee(g) == 2
    assert sa.knee([0.5, 0.3]) is None


def test_knee_ignores_plateau_before_a_drop():
    # A flat stretch (still thrashing) followed by a big gain is not diminishing returns.
    assert sa.knee([0.02, 0.9, 0.05, 0.01]) == 2
    assert sa.knee([0.02, 0.9]) is None


def test_reductions_kinds():
    base = dict(n=64, order="ijk", layout="row_major", precision="fp32", tile=0)
    df = pd.DataFrame([
        {**base, "label": "ijk row_major fp32", "hw_change": "baseline", "dram_bytes": 100},
        {**base, "label": "ijk row_major fp32", "hw_change": "2× cache", "dram_bytes": 80},
        {**base, "label": "tiled T=16", "order": "tiled", "tile": 16, "hw_change": "baseline", "dram_bytes": 30},
        {**base, "label": "tiled T=16", "order": "tiled", "tile": 16, "hw_change": "2× cache", "dram_bytes": 25},
    ])
    r = sa.reductions(df, "dram_bytes").set_index(["label", "hw_change"])
    assert r.loc[("ijk row_major fp32", "baseline"), "kind"] == "baseline"
    assert r.loc[("ijk row_major fp32", "2× cache"), "kind"] == "hardware"
    assert r.loc[("tiled T=16", "baseline"), "kind"] == "software"
    assert r.loc[("tiled T=16", "2× cache"), "reduction"] == pytest.approx(0.75)
    assert r.loc[("tiled T=16", "2× cache"), "kind"] == "combo"


@needs_sim
def test_analyze_skips_unknown_experiment(tmp_path, capsys):
    d = sweep.run_sweep(["sw_vs_hw"], [16], out_root=tmp_path, label="t")
    df = pd.read_csv(d / "results.csv")
    df.loc[0, "experiment"] = "retired"
    df.to_csv(d / "results.csv", index=False)
    summary = sa.analyze(d)
    assert "## sw_vs_hw" in summary.read_text(encoding="utf-8")
    assert "retired" in capsys.readouterr().err


# --- Final-review fixes ----------------------------------------------------------

def test_interrupted_generation_leaves_no_trace(tmp_path, monkeypatch):
    def partial_then_fail(filename, **kwargs):
        Path(filename).write_bytes(b"\0" * 32)
        raise KeyboardInterrupt
    monkeypatch.setattr(trace_gen, "generate_memory_trace", partial_then_fail)
    with pytest.raises(KeyboardInterrupt):
        trace_gen.generate_trace(16, {}, tmp_path)
    assert not (tmp_path / "gemm_16_ijk_row_major_fp32.bin").exists()


def test_best_reports_ties():
    assert sa.best(pd.Series([1072.0, 1072.0, 1072.0], index=[16, 32, 64])) == "no difference"
    assert sa.best(pd.Series([135.6, 135.7, 140.0], index=[16, 32, 64])) == 16
    assert sa.best(pd.Series([300.0, 100.0, 101.0], index=[16, 32, 64])) == 32


def _sw_vs_hw_frame():
    base = dict(n=64, order="ijk", layout="row_major", precision="fp32", tile=0)
    int4 = {**base, "precision": "int4", "label": "ijk row_major int4"}
    rows = [{**base, "label": "ijk row_major fp32", "hw_change": "baseline", "dram_bytes": 1000.0},
            {**base, "label": "ijk row_major fp32", "hw_change": "2× line", "dram_bytes": 1997.0},
            {**int4, "hw_change": "baseline", "dram_bytes": 2.0},
            {**int4, "hw_change": "2× line", "dram_bytes": 2.0}]
    df = pd.DataFrame(rows)
    df["memory_stall_cycles"] = df["dram_bytes"]
    return df


def test_best_pair_no_better_than_single_says_so():
    text = "\n".join(sa.notes_sw_vs_hw(_sw_vs_hw_frame()))
    assert "no pair beats ijk row_major int4 alone" in text
    assert "int4 + 2× line" not in text


def test_summary_uses_reduction_convention():
    text = "\n".join(sa.notes_sw_vs_hw(_sw_vs_hw_frame()))
    assert "reduction 99.8%" in text   # int4: 1000 → 2 bytes
    assert "-99.7" in text and "positive = less" in text  # the table says which way is better
