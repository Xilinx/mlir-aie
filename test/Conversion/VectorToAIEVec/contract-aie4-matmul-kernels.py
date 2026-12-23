# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# vector.contract through XLLVM and, with Peano, to object code for each
# dense MMAC format: two contractions per kernel, each becoming an
# aievec.aie4.matmul that stages, commits and issues one MMAC per row.

# RUN: rm -rf contract_aie4_matmul_kernels && mkdir -p contract_aie4_matmul_kernels

# B column-major, loaded by column: inserts concatenate two columns, with
# no transpose and no warning.
# RUN: %python %s > contract_aie4_matmul_kernels/columns.mlir
# RUN: aie-opt contract_aie4_matmul_kernels/columns.mlir \
# RUN:   --convert-vector-to-aievec="aie-target=aie4 aie4-flush-subnormals" \
# RUN:   --convert-aievec-to-llvm="aie-target=aie4" -canonicalize -cse \
# RUN:   2> contract_aie4_matmul_kernels/columns.diag \
# RUN:   | FileCheck %s --check-prefix=COLUMNS
# RUN: FileCheck %s --check-prefix=NOWARN --allow-empty < contract_aie4_matmul_kernels/columns.diag

# B stored row-major: each matmul transposes its B tile by 384 byte zips,
# with no element-wise transpose and no warning.
# RUN: %python %s int8 --b-rows > contract_aie4_matmul_kernels/rows.mlir
# RUN: aie-opt contract_aie4_matmul_kernels/rows.mlir \
# RUN:   --convert-vector-to-aievec="aie-target=aie4 aie4-flush-subnormals" \
# RUN:   --convert-aievec-to-llvm="aie-target=aie4" -canonicalize -cse \
# RUN:   2> contract_aie4_matmul_kernels/rows.diag \
# RUN:   | FileCheck %s --check-prefix=ROWS
# RUN: FileCheck %s --check-prefix=NOWARN --allow-empty < contract_aie4_matmul_kernels/rows.diag

# The column-major kernels to LLVM IR, then through Peano if available.
# RUN: aie-opt contract_aie4_matmul_kernels/columns.mlir \
# RUN:   --convert-vector-to-aievec="aie-target=aie4 aie4-flush-subnormals" \
# RUN:   --convert-aievec-to-llvm="aie-target=aie4" -canonicalize -cse \
# RUN:   --convert-vector-to-llvm --convert-to-llvm --reconcile-unrealized-casts \
# RUN:   2> contract_aie4_matmul_kernels/llvm.diag \
# RUN:   | aie-translate --mlir-to-llvmir -o contract_aie4_matmul_kernels/in.ll
# RUN: FileCheck %s --check-prefix=NOWARN --allow-empty < contract_aie4_matmul_kernels/llvm.diag

# RUN: %if peano %{ %PEANO_INSTALL_DIR/bin/opt -S -O2 -mtriple=aie4 contract_aie4_matmul_kernels/in.ll -o contract_aie4_matmul_kernels/opt.ll %}
# RUN: %if peano %{ FileCheck %s --check-prefix=IR < contract_aie4_matmul_kernels/opt.ll %}
# RUN: %if peano %{ %PEANO_INSTALL_DIR/bin/llc -O2 -mtriple=aie4 -mcpu=aie4b -filetype=obj contract_aie4_matmul_kernels/opt.ll -o contract_aie4_matmul_kernels/out.o %}
# RUN: %if peano %{ %PEANO_INSTALL_DIR/bin/llvm-objdump -d --no-show-raw-insn contract_aie4_matmul_kernels/out.o | FileCheck %s --check-prefix=ASM %}

# COLUMNS-NOT: vector.transpose
# COLUMNS-NOT: vector.from_elements
# COLUMNS-NOT: vector.to_elements
# COLUMNS-LABEL: func.func @bf16()
# COLUMNS-COUNT-64: = vector.load %{{.*}} : memref<4224xbf16>, vector<32xbf16>
# COLUMNS: %[[C0:.*]] = vector.shuffle %{{.*}}, %{{.*}} [0, 1, {{.*}}, 63] : vector<32xbf16>, vector<32xbf16>
# COLUMNS: "xllvm.intr.aie4.insert.staging.bf16.I1024"(%[[C0]], %{{.*}})
# COLUMNS-COUNT-63: "xllvm.intr.aie4.insert.staging.bf16.I1024"(

# COLUMNS-LABEL: func.func @int8()
# COLUMNS-COUNT-64: "xllvm.intr.aie4.insert.staging.int.I1024"(
# COLUMNS-LABEL: func.func @int4()
# COLUMNS-COUNT-64: "xllvm.intr.aie4.insert.staging.int.I1024"(
# COLUMNS-LABEL: func.func @fp8()
# COLUMNS-COUNT-64: "xllvm.intr.aie4.insert.staging.fp8.I1024"(
# COLUMNS-NOT: vector.transpose
# COLUMNS-NOT: vector.from_elements
# COLUMNS-NOT: vector.to_elements

# NOWARN-NOT: warning

# ROWS-NOT: vector.transpose
# ROWS-NOT: vector.from_elements
# ROWS-COUNT-768: "xllvm.intr.aie4.vshuffle"({{.*}}) <{mode = {{98|99}} : i32}>
# ROWS-NOT: "xllvm.intr.aie4.vshuffle"

# The staging inserts take the loaded columns directly, in slot order.
# IR-LABEL: define void @bf16()
# IR: %[[C0:.*]] = shufflevector <32 x bfloat> %{{.*}}, <32 x bfloat> %{{.*}}, <64 x i32> <i32 0,
# IR: call void @llvm.aie4.insert.staging.bf16.I1024(<64 x bfloat> %[[C0]], i32 0, i32 2)
# IR-COUNT-31: call void @llvm.aie4.insert.staging.bf16.I1024(<64 x bfloat> %{{.*}}, i32 {{[0-9]+}}, i32 2)
# IR: call void @llvm.aie4.staging.to.matrix.I32768()
# IR-COUNT-2: call <64 x float> @llvm.aie4.bf16.I512.ACC2048.mmac(<64 x float> %{{.*}}, <32 x bfloat> %{{.*}}, i32 0)
# IR-COUNT-32: call void @llvm.aie4.insert.staging.bf16.I1024(
# IR: call void @llvm.aie4.staging.to.matrix.I32768()
# IR-COUNT-2: call <64 x float> @llvm.aie4.bf16.I512.ACC2048.mmac(
# IR-NOT: call
# IR: ret void

# int8, unsigned A (extui) and signed B (extsi): crIntMMode int8 (3) and
# conf 0x108 (bmode int8x8, Z signed).
# IR-LABEL: define void @int8()
# IR-COUNT-32: call void @llvm.aie4.insert.staging.int.I1024(<128 x i8> %{{.*}}, i32 {{[0-9]+}}, i32 3)
# IR: call void @llvm.aie4.staging.to.matrix.I32768()
# IR-COUNT-2: call <64 x i32> @llvm.aie4.I512.ACC2048.mmac(<64 x i32> %{{.*}}, <64 x i8> %{{.*}}, i32 264)
# IR-COUNT-32: call void @llvm.aie4.insert.staging.int.I1024(<128 x i8> %{{.*}}, i32 {{[0-9]+}}, i32 3)
# IR: call void @llvm.aie4.staging.to.matrix.I32768()
# IR-COUNT-2: call <64 x i32> @llvm.aie4.I512.ACC2048.mmac(<64 x i32> %{{.*}}, <64 x i8> %{{.*}}, i32 264)
# IR-NOT: call
# IR: ret void

# int4, both signed: rows and columns stay byte images; crIntMMode int4 (1),
# the I4 commit and conf 0x300.
# IR-LABEL: define void @int4()
# IR-NOT: i4>
# IR-COUNT-32: call void @llvm.aie4.insert.staging.int.I1024(<128 x i8> %{{.*}}, i32 {{[0-9]+}}, i32 1)
# IR: call void @llvm.aie4.staging.to.matrix.I4.I32768()
# IR-COUNT-2: call <64 x i32> @llvm.aie4.I512.ACC2048.mmac(<64 x i32> %{{.*}}, <64 x i8> %{{.*}}, i32 768)
# IR-COUNT-32: call void @llvm.aie4.insert.staging.int.I1024(<128 x i8> %{{.*}}, i32 {{[0-9]+}}, i32 1)
# IR: call void @llvm.aie4.staging.to.matrix.I4.I32768()
# IR-COUNT-2: call <64 x i32> @llvm.aie4.I512.ACC2048.mmac(<64 x i32> %{{.*}}, <64 x i8> %{{.*}}, i32 768)
# IR-NOT: call
# IR: ret void

# fp8: byte images, the fp8 insert and commit, conf 0 (emode all).
# IR-LABEL: define void @fp8()
# IR-COUNT-32: call void @llvm.aie4.insert.staging.fp8.I1024(<128 x i8> %{{.*}}, i32 {{[0-9]+}})
# IR: call void @llvm.aie4.staging.to.matrix.FP32768()
# IR-COUNT-2: call <64 x float> @llvm.aie4.fp8.I512.ACC2048.mmac(<64 x float> %{{.*}}, <64 x i8> %{{.*}}, i32 0)
# IR-COUNT-32: call void @llvm.aie4.insert.staging.fp8.I1024(<128 x i8> %{{.*}}, i32 {{[0-9]+}})
# IR: call void @llvm.aie4.staging.to.matrix.FP32768()
# IR-COUNT-2: call <64 x float> @llvm.aie4.fp8.I512.ACC2048.mmac(<64 x float> %{{.*}}, <64 x i8> %{{.*}}, i32 0)
# IR-NOT: call
# IR: ret void

# The staging mode, the per-format commit and four MMACs; no accumulator
# spills.
# ASM-LABEL: <bf16>:
# ASM-DAG: movx{{[[:blank:]]+}}crintmmode, #0x2{{([[:blank:]]|;|$)}}
# ASM-DAG: vmov{{[[:blank:]]+}}za[i{{[0-9]+}}], y{{[0-9]+}}
# ASM-DAG: vmov{{[[:blank:]]+}}zb, za{{([[:blank:]]|;|$)}}
# ASM-COUNT-4: mmac.f{{[[:blank:]]+}}dm{{[a-z]*[0-9]+}}, dm{{[a-z]*[0-9]+}}, x{{[0-9]+}}, zb, r{{[0-9]+}}
# ASM-NOT: vst{{.*}}[sp

# ASM-LABEL: <int8>:
# ASM-DAG: movx{{[[:blank:]]+}}crintmmode, #0x3{{([[:blank:]]|;|$)}}
# ASM-DAG: mov{{[a-z]*}}{{[[:blank:]]+}}r{{[0-9]+}}, #0x108{{([[:blank:]]|;|$)}}
# ASM-DAG: vmov{{[[:blank:]]+}}zb, za{{([[:blank:]]|;|$)}}
# ASM-COUNT-4: mmac.i{{[[:blank:]]+}}dm{{[a-z]*[0-9]+}}, dm{{[a-z]*[0-9]+}}, x{{[0-9]+}}, zb, r{{[0-9]+}}
# ASM-NOT: vst{{.*}}[sp

# ASM-LABEL: <int4>:
# ASM-DAG: movx{{[[:blank:]]+}}crintmmode, #0x1{{([[:blank:]]|;|$)}}
# ASM-DAG: mov{{[a-z]*}}{{[[:blank:]]+}}r{{[0-9]+}}, #0x300{{([[:blank:]]|;|$)}}
# ASM-DAG: vmov{{[[:blank:]]+}}i4_zb, i4_za{{([[:blank:]]|;|$)}}
# ASM-COUNT-4: mmac.i{{[[:blank:]]+}}dm{{[a-z]*[0-9]+}}, dm{{[a-z]*[0-9]+}}, x{{[0-9]+}}, zb, r{{[0-9]+}}
# ASM-NOT: vst{{.*}}[sp

# ASM-LABEL: <fp8>:
# ASM-NOT: crintmmode
# ASM-DAG: vmov{{[[:blank:]]+}}f_za[i{{[0-9]+}}], y{{[0-9]+}}
# ASM-DAG: vmov{{[[:blank:]]+}}f_zb, f_za{{([[:blank:]]|;|$)}}
# ASM-COUNT-4: mmac.f{{[[:blank:]]+}}dm{{[a-z]*[0-9]+}}, dm{{[a-z]*[0-9]+}}, x{{[0-9]+}}, f_zb, r{{[0-9]+}}
# ASM-NOT: crintmmode
# ASM-NOT: vst{{.*}}[sp

# The generator prints one plain-function kernel per dense format (or the
# formats named on the command line). Each computes C = A0 * B0 + A1 * B1 + C
# as two vector.contract ops over widened operands, with M = 2 rows. B tiles
# are stored column-major (B^T rows) and read through a transposed indexing
# map; with --b-rows they are stored row-major and read through the plain
# map. Operands are loaded row by row from 128-byte-aligned globals, standing
# in for core buffers; int4 and fp8 are stored as bytes and bitcast after
# loading.

import argparse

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
