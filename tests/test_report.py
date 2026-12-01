"""Tests for report.py. Run with: .venv/bin/python -m pytest tests/"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import report  # noqa: E402


def test_parse_trace_names():
    assert report.parse_trace("output/traces/gemm_32_kij_col_major_int8.bin") == {
        "trace_name": "gemm_32_kij_col_major_int8.bin", "matrix_size": 32,
        "order": "kij", "layout": "col_major", "precision": "int8", "tile": 0}
    tiled = report.parse_trace("gemm_64_tiled_tile16.bin")
    assert (tiled["matrix_size"], tiled["order"], tiled["tile"]) == (64, "tiled", 16)
    assert report.parse_trace("something_else.bin")["matrix_size"] is None


def _row(trace, size, hits, misses, compulsory=0, cycles=None, stall=None):
    """One simulator CSV row. Cycles default to 1 per access plus a 100-cycle stall per miss."""
    if cycles is None:
        stall = 100 * misses
        cycles = hits + misses + stall
    return {"trace": trace, "cache_size": size, "line_size": 64, "associativity": 8,
            "num_sets": 1, "policy": "LRU", "total_requests": hits + misses,
            "request_hits": hits, "request_misses": misses, "line_accesses": hits + misses,
            "split_accesses": 0, "read_hits": hits, "write_hits": 0, "read_misses": misses,
            "write_misses": 0, "line_hit_rate": hits / (hits + misses),
            "compulsory_misses": compulsory, "conflict_misses": 0,
            "capacity_misses": misses - compulsory, "clean_evictions": 0, "dirty_evictions": 0,
            "flushed_dirty_lines": 0, "dram_bytes_read": misses * 64, "dram_bytes_written": 0,
            "flush_at_end": 0, "total_cycles": cycles, "memory_stall_cycles": stall,
            "hit_latency_cycles": 1, "miss_penalty_cycles": 100, "dram_bandwidth_bytes_per_cycle": 16}


def test_metrics_and_groups():
    raw = pd.DataFrame([
        _row("gemm_32_ijk_row_major_fp32.bin", 1024, 75, 25, compulsory=5),
        _row("gemm_32_kij_row_major_fp32.bin", 1024, 90, 10, compulsory=5),
        _row("gemm_32_tiled_tile16.bin", 1024, 80, 20, compulsory=5),
    ])
    df = report.add_metrics(raw)
    base = df[df["label"] == "ijk row_major fp32"].iloc[0]
    assert base["hit_rate"] == 0.75
    assert base["cycles_per_access"] == 26  # (75 + 25 + 25 * 100) cycles / 100 line accesses
    assert base["traffic_vs_min"] == 5  # 25 lines read vs 5 compulsory
    # The baseline belongs to every group; the tiled trace only to Tiling.
    assert list(report.group_rows(df, "Loop order")["variant"]) == ["ijk", "kij"]
    assert list(report.group_rows(df, "Tiling")["variant"]) == ["untiled (ijk)", "tile 16"]
    assert list(report.group_rows(df, "Precision")["variant"]) == ["fp32"]


def test_compare_and_report_dirs(tmp_path):
    rows = [_row("gemm_32_ijk_row_major_fp32.bin", 1024, 75, 25)]
    results = tmp_path / "results.csv"
    reports = tmp_path / "reports"

    pd.DataFrame(rows).to_csv(results, index=False)
    report.main(["--results", str(results), "--reports-dir", str(reports), "--label", "a"])
    rows = [_row("gemm_32_ijk_row_major_fp32.bin", 1024, 80, 20),
            _row("gemm_32_kij_row_major_fp32.bin", 1024, 90, 10)]
    pd.DataFrame(rows).to_csv(results, index=False)
    report.main(["--results", str(results), "--reports-dir", str(reports), "--label", "b"])

    dirs = sorted(p for p in reports.iterdir() if not p.is_symlink())
    assert [d.name.split("_")[-1] for d in dirs] == ["a", "b"]
    assert (reports / "latest").resolve() == dirs[1].resolve()
    cmp = pd.read_csv(dirs[1] / "comparison.csv")
    base = cmp[cmp["label"] == "ijk row_major fp32"].iloc[0]
    assert abs(base["hit_rate_delta"] - 0.05) < 1e-9
    assert set(cmp["status"]) == {"both", "new"}
    assert "Change vs previous report" in (dirs[1] / "summary.md").read_text()


def test_unrecognised_trace(tmp_path):
    rows = [_row("gemm_32_ijk_row_major_fp32.bin", 1024, 75, 25, compulsory=5),
            _row("gemm_32_tiled_tile16.bin", 1024, 80, 20, compulsory=5),
            _row("custom.bin", 1024, 50, 50, compulsory=5)]
    results = tmp_path / "results.csv"
    reports = tmp_path / "reports"
    pd.DataFrame(rows).to_csv(results, index=False)

    df = report.add_metrics(pd.DataFrame(rows))
    assert df["label"].tolist() == ["ijk row_major fp32", "tiled T=16", "custom.bin"]
    assert list(report.group_rows(df, "Tiling")["variant"]) == ["untiled (ijk)", "tile 16"]

    # The second run compares against a report that contains the unrecognised trace.
    report.main(["--results", str(results), "--reports-dir", str(reports), "--label", "a"])
    report.main(["--results", str(results), "--reports-dir", str(reports), "--label", "b"])
    cmp = pd.read_csv(reports / "latest" / "comparison.csv")
    assert set(cmp["status"]) == {"both"}
    assert "custom.bin" not in set(cmp["label"])


def test_simulator_cycles(tmp_path):
    rows = [_row("gemm_32_ijk_row_major_fp32.bin", 1024, 75, 25, cycles=2600, stall=2500),
            _row("gemm_32_kij_row_major_fp32.bin", 1024, 90, 10, cycles=1100, stall=1000)]
    df = report.add_metrics(pd.DataFrame(rows))
    base = df[df["label"] == "ijk row_major fp32"].iloc[0]
    assert base["cycles_per_access"] == 26  # 2600 cycles / 100 line accesses
    assert abs(base["stall_share"] - 2500 / 2600) < 1e-12
    cfg = report.config_summary(df)
    assert (cfg["hit_latency_cycles"], cfg["miss_penalty_cycles"], cfg["flush"]) == (1, 100, False)

    # First a report from before cycle accounting: strip the cycle columns from its metrics.csv.
    results = tmp_path / "results.csv"
    reports = tmp_path / "reports"
    pd.DataFrame(rows).to_csv(results, index=False)
    report.main(["--results", str(results), "--reports-dir", str(reports), "--label", "old"])
    old = reports / "latest" / "metrics.csv"
    pd.read_csv(old).drop(columns=["total_cycles", "memory_stall_cycles"]).to_csv(old, index=False)
    report.main(["--results", str(results), "--reports-dir", str(reports), "--label", "new"])
    summary = (reports / "latest" / "summary.md").read_text()
    assert "previous report has no cycle counts" in summary
    assert "Cycles per line access" in summary
    assert (reports / "latest" / "charts" / "cycles_per_access_by_group_N32.png").exists()

    # Third report compares cycles with the second.
    rows[0] = _row("gemm_32_ijk_row_major_fp32.bin", 1024, 75, 25, cycles=2860, stall=2760)
    pd.DataFrame(rows).to_csv(results, index=False)
    report.main(["--results", str(results), "--reports-dir", str(reports), "--label", "newer"])
    cmp = pd.read_csv(reports / "latest" / "comparison.csv").set_index("label")
    assert abs(cmp.loc["ijk row_major fp32", "total_cycles_pct"] - 10) < 1e-9
    assert "Total cycle change (%)" in (reports / "latest" / "summary.md").read_text()


def test_old_simulator_results_rejected(tmp_path):
    row = _row("gemm_32_ijk_row_major_fp32.bin", 1024, 75, 25)
    old = {k: v for k, v in row.items() if "cycle" not in k and k != "flush_at_end"}
    results = tmp_path / "results.csv"
    pd.DataFrame([old]).to_csv(results, index=False)
    with pytest.raises(SystemExit, match="older simulator"):
        report.main(["--results", str(results), "--reports-dir", str(tmp_path / "reports")])
