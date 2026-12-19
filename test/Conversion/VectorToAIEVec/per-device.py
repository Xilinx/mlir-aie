# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# convert-vector-to-aievec nested under aie.device, as aiecc runs it: each
# thread's pass instances convert one device after another, in parallel with
# the other threads, so a pass keeps no state from one device to the next and
# touches nothing outside the device it converts.

# RUN: rm -rf %t && mkdir -p %t

# The copy removal forgets the copies of the previous device.
# RUN: %python %s copy > %t/copy.mlir
# RUN: aie-opt --mlir-disable-threading \
# RUN:   --pass-pipeline='builtin.module(aie.device(convert-vector-to-aievec{aie-target=aie2p}))' \
# RUN:   %t/copy.mlir | FileCheck %s --check-prefix=COPY --implicit-check-not=memref.copy
# COPY-COUNT-16: aie.core

# The convolution MAC chains of each device are built with its own analysis
# manager.
# RUN: %python %s conv > %t/conv.mlir
# RUN: aie-opt \
# RUN:   --pass-pipeline='builtin.module(aie.device(convert-vector-to-aievec{aie-target=aie2 shift=10}))' \
# RUN:   %t/conv.mlir | FileCheck %s --check-prefix=CONV
# CONV-COUNT-16: aievec.mul_conv

# Each device includes the headers of its LUT functions; the module is not
# written.
# RUN: %python %s lut > %t/lut.mlir
# RUN: aie-opt \
# RUN:   --pass-pipeline='builtin.module(aie.device(convert-vector-to-aievec{aie-target=aie2}))' \
# RUN:   %t/lut.mlir | FileCheck %s --check-prefix=LUT

# LUT:      module {
# LUT-NEXT:   aie.device(npu1_1col) @d0 {
# LUT-NEXT:     emitc.include "vec_math.h"
# LUT-NEXT:     emitc.include "lut_based_ops.h"
# LUT-NOT:      emitc.include
# LUT:        aie.device(npu1_1col) @d1 {
# LUT-NEXT:     emitc.include "vec_math.h"
# LUT-NEXT:     emitc.include "lut_based_ops.h"
# LUT-COUNT-28: emitc.include
# LUT-NOT:      emitc.include

import sys

DEVICES = 16

COPY = """\
    %t = aie.tile(0, 2)
    %buf = aie.buffer(%t) : memref<16xi32>
    %core = aie.core(%t) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : i32
      %from = memref.alloc() : memref<16xi32>
      memref.store %c1, %from[%c0] : memref<16xi32>
      %to = memref.alloc() : memref<16xi32>
      memref.copy %from, %to : memref<16xi32> to memref<16xi32>
      memref.dealloc %from : memref<16xi32>
      %v = memref.load %to[%c0] : memref<16xi32>
      memref.store %v, %buf[%c0] : memref<16xi32>
      aie.end
    }"""

CONV = """\
    func.func @conv(%in: memref<18x288xi16>, %filter: memref<9xi16>, %out: memref<16x256xi16>) {
      %c0 = arith.constant 0 : index
      %c2_i32 = arith.constant 2 : i32
      %c4_i32 = arith.constant 4 : i32
      affine.for %i = 0 to 16 {
        affine.for %j = 0 to 256 step 16 {
          %0 = aievec.upd %in[%i, %j] {index = 0 : i8, offset = 0 : i32} : memref<18x288xi16>, vector<32xi16>
          %lo = aievec.ext %0 {index = 0 : i8} : vector<32xi16>, vector<16xi16>
          %hi = aievec.ext %0 {index = 1 : i8} : vector<32xi16>, vector<16xi16>
          %1 = aievec.upd %filter[%c0] {index = 0 : i8, offset = 0 : i32} : memref<9xi16>, vector<16xi16>
          %2 = aievec.broadcast %1 {idx = 0 : i8} : vector<16xi16>, vector<16xi16>
          %3 = arith.muli %lo, %2 : vector<16xi16>
          %4 = aievec.shift %lo, %hi, %c2_i32 {isAcc = false} : vector<16xi16>, vector<16xi16>, i32, vector<16xi16>
          %5 = aievec.broadcast %1 {idx = 1 : i8} : vector<16xi16>, vector<16xi16>
          %6 = arith.muli %4, %5 : vector<16xi16>
          %7 = arith.addi %3, %6 : vector<16xi16>
          %8 = aievec.shift %lo, %hi, %c4_i32 {isAcc = false} : vector<16xi16>, vector<16xi16>, i32, vector<16xi16>
          %9 = aievec.broadcast %1 {idx = 2 : i8} : vector<16xi16>, vector<16xi16>
          %10 = arith.muli %8, %9 : vector<16xi16>
          %11 = arith.addi %7, %10 : vector<16xi16>
          vector.transfer_write %11, %out[%i, %j] {in_bounds = [true]} : vector<16xi16>, memref<16x256xi16>
        }
      }
      return
    }"""


def lut():
    ops = ["math.tanh", "math.absf", "math.erf", "math.ceil", "math.floor"]
    lines = ["    func.func @lut(%a: vector<16xbf16>) -> vector<16xbf16> {"]
    v = "%a"
    for i in range(40):
        lines.append(f"      %v{i} = {ops[i % len(ops)]} {v} : vector<16xbf16>")
        v = f"%v{i}"
    lines += [f"      return {v} : vector<16xbf16>", "    }"]
    return "\n".join(lines)


kind = sys.argv[1]
body = {"copy": COPY, "conv": CONV, "lut": lut()}[kind]
print("module {")
for d in range(DEVICES):
    print(f"  aie.device({'npu2' if kind == 'copy' else 'npu1_1col'}) @d{d} {{")
    print(body)
    print("  }")
print("}")
