# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Print plain-function AIE4 MMAC kernels for the Peano test.

Each function computes C = A0 * B0 + A1 * B1 + C for one dense format as two
vector.contract ops over widened operands, with M = 2 rows. B tiles are
stored column-major (B^T rows) and read through a transposed indexing map;
with --b-rows they are stored row-major and read through the plain map.
Operands are loaded row by row from 128-byte-aligned globals, standing in
for core buffers; int4 and fp8 are stored as bytes and bitcast after loading.
"""

M, N = 2, 64
FORMATS = {
    # name: element, K, accumulator, stored element, lhs/rhs extension
    "bf16": ("bf16", 32, "f32", "bf16", ("arith.extf", "arith.extf")),
    "int8": ("i8", 64, "i32", "i8", ("arith.extui", "arith.extsi")),
    "int4": ("i4", 128, "i32", "i8", ("arith.extsi", "arith.extsi")),
    "fp8": ("f8E4M3FN", 64, "f32", "i8", ("arith.extf", "arith.extf")),
}


def kernel(name, elt, k, acc, store, exts, b_rows=False):
    lines, consts, count = [], set(), [0]

    def fresh(p):
        count[0] += 1
        return f"%{p}{count[0]}"

    def c(i):
        consts.add(i)
        return f"%c{i}"

    row_store = k // 2 if elt == "i4" else k
    buf_elems = (2 * M + 2 * N) * row_store

    def load_row(off):
        if store == elt:
            v = fresh("v")
            lines.append(
                f"  {v} = vector.load %in[{c(off)}] : memref<{buf_elems}x{store}>, vector<{k}x{elt}>"
            )
            return v
        raw, v = fresh("raw"), fresh("v")
        lines.append(
            f"  {raw} = vector.load %in[{c(off)}] : memref<{buf_elems}x{store}>, vector<{row_store}xi8>"
        )
        lines.append(
            f"  {v} = vector.bitcast {raw} : vector<{row_store}xi8> to vector<{k}x{elt}>"
        )
        return v

    def load_matrix(off, rows):
        cur = fresh("p")
        lines.append(f"  {cur} = ub.poison : vector<{rows}x{k}x{elt}>")
        for r in range(rows):
            v, nxt = load_row(off + r * row_store), fresh("m")
            lines.append(
                f"  {nxt} = vector.insert {v}, {cur} [{r}] : vector<{k}x{elt}> into vector<{rows}x{k}x{elt}>"
            )
            cur = nxt
        return cur

    def widen(v, shape, ext):
        w = fresh("w")
        lines.append(
            f"  {w} = {ext} {v} : vector<{shape}x{elt}> to vector<{shape}x{acc}>"
        )
        return w

    a = [load_matrix(i * M * row_store, M) for i in range(2)]
    if b_rows:
        # K rows of N elements; only byte-sized formats have whole-byte rows.
        assert store == elt
        bt = []
        for i in range(2):
            cur = fresh("p")
            lines.append(f"  {cur} = ub.poison : vector<{k}x{N}x{elt}>")
            for r in range(k):
                v, nxt = fresh("v"), fresh("m")
                off = (2 * M + i * N) * row_store + r * N
                lines.append(
                    f"  {v} = vector.load %in[{c(off)}] : memref<{buf_elems}x{store}>, vector<{N}x{elt}>"
                )
                lines.append(
                    f"  {nxt} = vector.insert {v}, {cur} [{r}] : vector<{N}x{elt}> into vector<{k}x{N}x{elt}>"
                )
                cur = nxt
            bt.append(cur)
    else:
        bt = [load_matrix((2 * M + i * N) * row_store, N) for i in range(2)]
    b_map = "(k, n)" if b_rows else "(n, k)"
    b_shape = f"{k}x{N}" if b_rows else f"{N}x{k}"
    cur = fresh("p")
    lines.append(f"  {cur} = ub.poison : vector<{M}x{N}x{acc}>")
    for r in range(M):
        v, nxt = fresh("v"), fresh("m")
        lines.append(
            f"  {v} = vector.load %acc[{c(r * N)}] : memref<{M * N}x{acc}>, vector<{N}x{acc}>"
        )
        lines.append(
            f"  {nxt} = vector.insert {v}, {cur} [{r}] : vector<{N}x{acc}> into vector<{M}x{N}x{acc}>"
        )
        cur = nxt
    fm = ", fastmath = #arith.fastmath<afn>" if acc == "f32" else ""
    for i in range(2):
        aw = widen(a[i], f"{M}x{k}", exts[0])
        bw = widen(bt[i], b_shape, exts[1])
        r = fresh("r")
        lines.append(
            f"  {r} = vector.contract {{indexing_maps = [affine_map<(m, n, k) -> (m, k)>, "
            f"affine_map<(m, n, k) -> {b_map}>, affine_map<(m, n, k) -> (m, n)>], "
            f'iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>{fm}}} '
            f"{aw}, {bw}, {cur} : vector<{M}x{k}x{acc}>, vector<{b_shape}x{acc}> into vector<{M}x{N}x{acc}>"
        )
        cur = r
    for r in range(M):
        v = fresh("v")
        lines.append(
            f"  {v} = vector.extract {cur}[{r}] : vector<{N}x{acc}> from vector<{M}x{N}x{acc}>"
        )
        lines.append(
            f"  vector.store {v}, %acc[{c(r * N)}] : memref<{M * N}x{acc}>, vector<{N}x{acc}>"
        )
    print(
        f"memref.global @{name}_in : memref<{buf_elems}x{store}> = "
        "uninitialized alignment = 128"
    )
    print(
        f"memref.global @{name}_acc : memref<{M * N}x{acc}> = "
        "uninitialized alignment = 128"
    )
    print(f"func.func @{name}() {{")
    print(f"  %in = memref.get_global @{name}_in : memref<{buf_elems}x{store}>")
    print(f"  %acc = memref.get_global @{name}_acc : memref<{M * N}x{acc}>")
    for i in sorted(consts):
        print(f"  %c{i} = arith.constant {i} : index")
    print("\n".join(lines))
    print("  return\n}")


import argparse

parser = argparse.ArgumentParser()
# Checked by hand: Python 3.10 argparse rejects an empty list for a "*"
# positional with choices.
parser.add_argument("formats", nargs="*", help=f"any of {', '.join(FORMATS)}")
parser.add_argument("--b-rows", action="store_true")
args = parser.parse_args()
for name in args.formats:
    if name not in FORMATS:
        parser.error(f"unknown format {name!r}; choose from {', '.join(FORMATS)}")
for name, spec in FORMATS.items():
    if not args.formats or name in args.formats:
        kernel(name, *spec, b_rows=args.b_rows)
