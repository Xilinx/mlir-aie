# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# A flat int8 K loop through Peano (last tile peeled). The poison
# accumulators are zeroed by the kt == 0 bit `or`ed into the MMAC
# configuration, so the first iteration is not peeled. No accumulator spill,
# no post-incremented staging index, and no bundle reads the stream twice
# (a fatal error on hardware).

# REQUIRES: peano_aie4
# RUN: rm -rf aievec_aie4_flat_kloop_peano && mkdir -p aievec_aie4_flat_kloop_peano
# RUN: %python %s > aievec_aie4_flat_kloop_peano/in.mlir
# RUN: aie-opt aievec_aie4_flat_kloop_peano/in.mlir --aievec-aie4-check-staging -o /dev/null
# RUN: aie-opt aievec_aie4_flat_kloop_peano/in.mlir \
# RUN:   --convert-aievec-to-llvm="aie-target=aie4" -canonicalize -cse \
# RUN:   -convert-scf-to-cf --convert-vector-to-llvm --convert-to-llvm --reconcile-unrealized-casts \
# RUN:   | aie-translate --mlir-to-llvmir -o aievec_aie4_flat_kloop_peano/in.ll
# RUN: %PEANO_INSTALL_DIR/bin/opt -S -O2 -mtriple=aie4 aievec_aie4_flat_kloop_peano/in.ll -o aievec_aie4_flat_kloop_peano/opt.ll
# RUN: FileCheck %s --check-prefix=IR < aievec_aie4_flat_kloop_peano/opt.ll

# RUN: %PEANO_INSTALL_DIR/bin/llc -O2 -mtriple=aie4 -mcpu=aie4b -filetype=obj aievec_aie4_flat_kloop_peano/opt.ll -o aievec_aie4_flat_kloop_peano/out.o
# RUN: %PEANO_INSTALL_DIR/bin/llvm-objdump -d --no-show-raw-insn aievec_aie4_flat_kloop_peano/out.o > aievec_aie4_flat_kloop_peano/out.s
# RUN: FileCheck %s --check-prefix=ASM < aievec_aie4_flat_kloop_peano/out.s
# RUN: grep -cE "mmac\.i[[:space:]]" aievec_aie4_flat_kloop_peano/out.s | FileCheck %s --check-prefix=MMACS
# RUN: grep -cE "vmov[[:space:]]+za\[" aievec_aie4_flat_kloop_peano/out.s | FileCheck %s --check-prefix=INSERTS
# RUN: grep -cE "ss\[" aievec_aie4_flat_kloop_peano/out.s | FileCheck %s --check-prefix=INSERTS
# RUN: grep -cE "vmov[[:space:]]+zb, za" aievec_aie4_flat_kloop_peano/out.s | FileCheck %s --check-prefix=COMMITS
# RUN: not grep -E "\[sp|za\[i[0-9]+\+\+" aievec_aie4_flat_kloop_peano/out.s
# RUN: not grep -E "ss\[.*ss\[" aievec_aie4_flat_kloop_peano/out.s

# IR-COUNT-64: phi <64 x i32> [ poison
# IR-NOT:      phi <64 x i32> [ poison
# IR-NOT:      phi <64 x i32> [ zeroinitializer

# ASM: {{eqz?}}{{[[:space:]]+}}[[Z:r[0-9]+]],
# ASM: or{{[[:space:]]+}}[[CONF:r[0-9]+]], {{(r[0-9]+, )?}}[[Z]]
# ASM: mmac.i{{.*}}, zb, [[CONF]]

# MMACS: {{^}}128{{$}}
# INSERTS: {{^}}64{{$}}
# COMMITS: {{^}}2{{$}}

# The function primes the 32 staging slots from input stream 1, then runs a
# loop over K tiles 0..KT-2 whose ROWS accumulators start as ub.poison. Each
# iteration commits the staged tile, issues one MMAC per row with
# `zero_if (kt == 0)`, so the poison is never read, and pops the next tile
# after every odd row. The last K tile is peeled (no zero_if, no pops) and
# stored. A rows are loaded from a 128-byte-aligned global.

from aie.dialects import arith, func, memref, scf, ub, vector
from aie.helpers.dialects.aievec_aie4 import INT8, commit, mmac_active, stage_stream
from aie.ir import (
    Context,
    FunctionType,
    IndexType,
    InsertionPoint,
    IntegerType,
    Location,
    MemRefType,
    Module,
    UnitAttr,
    VectorType,
)

ROWS = 64
KT = 4
TILE = ROWS * 64
SLOTS = 32


def ktile(a, base, rows, accs, first=None, port=None, slots=None):
    """Commit the staged tile and issue one MMAC per row of the K tile at
    `base`. With `port`, pop the next tile into `slots`, one slot after
    every odd row."""
    a_row = VectorType.get([64], IntegerType.get_signless(8))
    commit(INT8, rhs_signed=True)
    results = []
    for r in range(ROWS):
        off = arith.addi(base, rows[r])
        x = vector.load(a_row, a, [off], alignment=64)
        results.append(
            mmac_active(
                INT8, x, accs[r], zero_if=first, lhs_signed=True, rhs_signed=True
            )
        )
        if port is not None and r % 2:
            stage_stream(INT8, port, slots[r // 2], rhs_signed=True)
    return results


with Context(), Location.unknown():
    module = Module.create()
    index = IndexType.get()
    i8, i32 = IntegerType.get_signless(8), IntegerType.get_signless(32)
    acc_ty = VectorType.get([64], i32)
    a_ty = MemRefType.get([KT * TILE], i8)
    c_ty = MemRefType.get([TILE], i32)

    with InsertionPoint(module.body):
        memref.global_("a", a_ty, initial_value=UnitAttr.get(), alignment=128)
        memref.global_("c", c_ty, initial_value=UnitAttr.get(), alignment=128)
        kloop = func.FuncOp("kloop", FunctionType.get([], []))

    with InsertionPoint(kloop.add_entry_block()):
        a = memref.get_global(a_ty, "a")
        c = memref.get_global(c_ty, "c")
        c0 = arith.constant(index, 0)
        c1 = arith.constant(index, 1)
        clast = arith.constant(index, KT - 1)
        ctile = arith.constant(index, TILE)
        port = arith.constant(i32, 1)
        rows = [arith.constant(index, r * 64) for r in range(ROWS)]
        slots = [arith.constant(i32, s) for s in range(SLOTS)]

        for s in slots:
            stage_stream(INT8, port, s, rhs_signed=True)
        poison = ub.poison(acc_ty)

        loop = scf.ForOp(c0, clast, c1, [poison] * ROWS)
        with InsertionPoint(loop.body):
            kt = loop.induction_variable
            first = arith.cmpi(arith.CmpIPredicate.eq, kt, c0)
            base = arith.muli(kt, ctile)
            ys = ktile(a, base, rows, loop.inner_iter_args, first, port, slots)
            scf.yield_(ys)

        lastbase = arith.muli(clast, ctile)
        last = ktile(a, lastbase, rows, loop.results)
        for r, y in enumerate(last):
            vector.store(y, c, [rows[r]], alignment=64)
        func.return_([])

    assert module.operation.verify()
    print(module)
