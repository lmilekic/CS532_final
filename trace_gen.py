"""Stage 1 trace generator: writes GEMM memory-access traces for the cache simulator.

This is the trace-generation code from Systems_project_Section_1.ipynb, without the
exploration. The notebook imports from this file, so change the code here.

Usage:
    python trace_gen.py                       # writes the trace set to output/traces/
    python trace_gen.py --sizes 32 64         # matrix sizes to export
    python trace_gen.py --out-dir some/dir
"""

import argparse
import os
import struct
from itertools import product
from pathlib import Path

# --- Experiment configuration -------------------------------------------------

LOOP_ORDERS = ["ijk", "ikj", "kij", "jik", "jki", "kji"]
MEMORY_LAYOUTS = ["row_major", "col_major", "blocked"]

# Bytes per element. INT4 is packed two elements per byte.
ELEMENT_SIZES = {"fp32": 4, "fp16": 2, "int8": 1, "int4": 0.5}
PRECISIONS = list(ELEMENT_SIZES)


def get_element_size(precision):
    if precision not in ELEMENT_SIZES:
        raise ValueError("Unsupported precision format")
    return ELEMENT_SIZES[precision]


def get_tile_sizes(matrix_size):
    """Tile sizes to test for a given matrix size."""
    if matrix_size <= 512:
        return [16, 32]
    if matrix_size <= 1024:
        return [16, 32, 64]
    return [32, 64]


# --- Trace record format (matches TraceEntry in src/cache.h) -------------------

# address (u64), op (u8), core_id (u8), size (u16), tensor_tag (u32)
RECORD_FORMAT = "<QBBHI"
RECORD_SIZE = struct.calcsize(RECORD_FORMAT)
assert RECORD_SIZE == 16

READ, WRITE = 0, 1
ACTIVATION, WEIGHT, OUTPUT = 1, 2, 3  # tensor tags for A, B, C
CORE_ID = 0

# Separate simulated base addresses for A, B and C
BASE_A = 0x10000000
BASE_B = 0x20000000
BASE_C = 0x30000000


def write_access(file, operation, core_id, size, tensor_tag, address):
    file.write(struct.pack(RECORD_FORMAT, address, operation, core_id, size, tensor_tag))


def read_trace(filename):
    """Return the trace as a list of (address, op, core_id, size, tensor_tag) tuples."""
    data = Path(filename).read_bytes()
    if len(data) % RECORD_SIZE != 0:
        raise ValueError("Incomplete binary trace record")
    return list(struct.iter_unpack(RECORD_FORMAT, data))


def validate_trace(filename):
    """Check every record's fields; return the number of records."""
    assert os.path.getsize(filename) % RECORD_SIZE == 0
    records = read_trace(filename)
    for address, op, core_id, size, tensor_tag in records:
        assert op in (READ, WRITE)
        assert 0 <= core_id <= 255
        assert size in (1, 2, 4)
        assert tensor_tag in (ACTIVATION, WEIGHT, OUTPUT)
        assert 0 <= address < 2**64
    return len(records)


# --- Address calculation -------------------------------------------------------

def element_index(i, j, rows, cols, layout="row_major", tile_size=16):
    """Linear element index of (i, j) in a rows x cols matrix with the given layout."""
    if not (0 <= i < rows and 0 <= j < cols):
        raise IndexError("Matrix index out of bounds")

    if layout == "row_major":
        return i * cols + j

    if layout == "col_major":
        return j * rows + i

    if layout == "blocked":
        # Tiles in row-major tile order, row-major within each tile.
        # Edge tiles may be partial.
        if tile_size <= 0:
            raise ValueError("Tile size must be positive")
        tile_row, tile_col = i // tile_size, j // tile_size
        current_tile_rows = min(tile_size, rows - tile_row * tile_size)
        current_tile_cols = min(tile_size, cols - tile_col * tile_size)
        preceding = tile_row * tile_size * cols + tile_col * tile_size * current_tile_rows
        return preceding + (i % tile_size) * current_tile_cols + (j % tile_size)

    raise ValueError("Unsupported layout")


def get_access_info(i, j, rows, cols, base, precision, layout, tile_size):
    """Return (byte address, access size, nibble) for one element access."""
    index = element_index(i, j, rows, cols, layout, tile_size)
    if precision == "int4":
        # Two INT4 elements share one byte; nibble 0 = low, 1 = high
        return base + index // 2, 1, index % 2
    size = int(get_element_size(precision))
    return base + index * size, size, 0


# --- Trace generation ----------------------------------------------------------

def generate_memory_trace(
    M, N, K,
    filename,
    order="ijk",
    layout="row_major",
    precision="fp32",
    tile_size=16,
    tiled=False,
    max_trace_bytes=1024**3,
):
    """Write the trace for C = A (MxK) @ B (KxN) and return access counts.

    Model: A and B are read on every multiply-accumulate; C accumulates in
    registers and is written once per element, as FP32.
    """
    if sorted(order) != ["i", "j", "k"]:
        raise ValueError("Invalid loop permutation")
    if layout not in MEMORY_LAYOUTS:
        raise ValueError("Invalid layout")
    if precision not in ELEMENT_SIZES:
        raise ValueError("Invalid precision")
    if tile_size <= 0:
        raise ValueError("Tile size must be positive")

    expected_trace_bytes = (2 * M * N * K + M * N) * RECORD_SIZE
    if max_trace_bytes is not None and expected_trace_bytes > max_trace_bytes:
        raise ValueError(
            f"Trace requires approximately {expected_trace_bytes / 1024**3:.2f} GB, "
            f"exceeding the configured trace limit."
        )

    def coordinates():
        if tiled:
            for ii in range(0, M, tile_size):
                for jj in range(0, N, tile_size):
                    for kk in range(0, K, tile_size):
                        for i in range(ii, min(ii + tile_size, M)):
                            for j in range(jj, min(jj + tile_size, N)):
                                for k in range(kk, min(kk + tile_size, K)):
                                    yield i, j, k
        else:
            dims = {"i": M, "j": N, "k": K}
            for values in product(*(range(dims[axis]) for axis in order)):
                idx = dict(zip(order, values))
                yield idx["i"], idx["j"], idx["k"]

    counts = {"A_reads": 0, "B_reads": 0, "C_writes": 0}

    with open(filename, "wb") as f:
        for i, j, k in coordinates():
            a_addr, a_size, _ = get_access_info(i, k, M, K, BASE_A, precision, layout, tile_size)
            b_addr, b_size, _ = get_access_info(k, j, K, N, BASE_B, precision, layout, tile_size)
            write_access(f, READ, CORE_ID, a_size, ACTIVATION, a_addr)
            write_access(f, READ, CORE_ID, b_size, WEIGHT, b_addr)
            counts["A_reads"] += 1
            counts["B_reads"] += 1

        for i in range(M):
            for j in range(N):
                c_addr, _, _ = get_access_info(i, j, M, N, BASE_C, "fp32", layout, tile_size)
                write_access(f, WRITE, CORE_ID, 4, OUTPUT, c_addr)
                counts["C_writes"] += 1

    counts["total_accesses"] = counts["A_reads"] + counts["B_reads"] + counts["C_writes"]
    counts["trace_bytes"] = counts["total_accesses"] * RECORD_SIZE
    return counts


def trace_filename(n, order="ijk", layout="row_major", precision="fp32", tiled=False, tile_size=16):
    """Filename for an n x n GEMM trace with the given generate_memory_trace options.

    Tiled traces ignore `order`; their blocked layout uses the tile size as block size.
    Plain tiled row_major/fp32 traces keep the short name gemm_<n>_tiled_tile<T>.bin.
    """
    if not tiled:
        return f"gemm_{n}_{order}_{layout}_{precision}.bin"
    if layout == "row_major" and precision == "fp32":
        return f"gemm_{n}_tiled_tile{tile_size}.bin"
    return f"gemm_{n}_tiled_tile{tile_size}_{layout}_{precision}.bin"


def generate_trace(n, spec, out_dir):
    """Write the n x n trace described by spec (generate_memory_trace options); return its path."""
    spec = {"tile_size": 16, **spec}
    path = Path(out_dir) / trace_filename(n, **spec)
    # Write to a temp name and rename, so an interrupted run never leaves a truncated trace
    # that looks complete (and newer than trace_gen.py) to the next sweep.
    tmp = path.with_name(path.name + ".tmp")
    try:
        generate_memory_trace(M=n, N=n, K=n, filename=tmp, **spec)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def trace_configs(matrix_size):
    """Yield (filename, generate_memory_trace kwargs) for the exported trace set."""
    n = matrix_size
    base = {"M": n, "N": n, "K": n}

    def config(**spec):
        return trace_filename(n, **spec), {**base, **spec}

    for order in LOOP_ORDERS:
        yield config(order=order)

    for layout in MEMORY_LAYOUTS:
        yield config(layout=layout, tile_size=16)

    for precision in PRECISIONS:
        yield config(precision=precision)

    for tile in get_tile_sizes(n):
        yield config(tile_size=tile, tiled=True)


def generate_all(out_dir="output/traces", matrix_sizes=(32,)):
    """Write the full trace set to out_dir; return one summary row per file."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    seen = set()
    for n in matrix_sizes:
        for filename, kwargs in trace_configs(n):
            # The ijk/row_major/fp32 baseline appears in several experiment groups
            if filename in seen:
                continue
            seen.add(filename)
            stats = generate_memory_trace(filename=out_dir / filename, **kwargs)
            rows.append({
                "File": filename,
                "Matrix Size": n,
                "Order": kwargs.get("order", "ijk"),
                "Layout": kwargs.get("layout", "row_major"),
                "Precision": kwargs.get("precision", "fp32"),
                "Tile Size": kwargs["tile_size"] if kwargs.get("tiled") else None,
                "Accesses": stats["total_accesses"],
                "File Size (MB)": round(stats["trace_bytes"] / 1024**2, 2),
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out-dir", default="output/traces",
                        help="directory to write traces to (default: output/traces)")
    parser.add_argument("--sizes", type=int, nargs="+", default=[32],
                        help="square matrix sizes to export (default: 32)")
    args = parser.parse_args()

    rows = generate_all(args.out_dir, args.sizes)
    for row in rows:
        print(f"{row['File']:<40} {row['Accesses']:>10,} accesses")
    print(f"Wrote {len(rows)} traces to {args.out_dir}")


if __name__ == "__main__":
    main()
