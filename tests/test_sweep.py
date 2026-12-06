"""Tests for the parameter sweep: trace naming, experiments, runner and analysis.

Run from the repo root: .venv/bin/python -m pytest tests/test_sweep.py
"""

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
