//===- peano_compat_signed_special_floats.mlir -----------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// LLVM 23 prints a special float with its sign and kind ('+inf', '-qnan',
// '+snan(0x1)'), also where an operand has no type of its own, as the second
// operand of an fcmp. Peano's opt takes none of these: downgradeIRForPeano
// must give each the hex form of its type, with no sign left in front.

// REQUIRES: peano

// RUN: aiecc --tmpdir %t %s
// RUN: FileCheck %s --input-file %t/peano-compat_main_core_0_2.ll \
// RUN:   --implicit-check-not="{{[+-](inf|qnan|snan|nan)}}"

// CHECK: define void @core_0_2()
// CHECK-DAG: fcmp oeq float %{{.*}}, 0x7FF0000000000000
// CHECK-DAG: float 0xFFF8000000000000
// CHECK-DAG: float 0x7FF0000020000000
// CHECK-DAG: bfloat 0xR7F80
// CHECK-DAG: half 0xHFE00

module {
  aie.device(npu2) {
    %tile = aie.tile(0, 2)
    %in = aie.buffer(%tile) {sym_name = "in"} : memref<4xf32>
    %out = aie.buffer(%tile) {sym_name = "out"} : memref<4xi32>
    %f32s = aie.buffer(%tile) {sym_name = "f32s"} : memref<2xf32>
    %bf16s = aie.buffer(%tile) {sym_name = "bf16s"} : memref<1xbf16>
    %f16s = aie.buffer(%tile) {sym_name = "f16s"} : memref<1xf16>

    %core = aie.core(%tile) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      // +inf as an fcmp's second operand: printed with no type before it
      %pinf = arith.constant 0x7F800000 : f32
      %v = memref.load %in[%c0] : memref<4xf32>
      %is_inf = arith.cmpf oeq, %v, %pinf : f32
      %flag = arith.extui %is_inf : i1 to i32
      memref.store %flag, %out[%c0] : memref<4xi32>
      // -qnan and +snan(0x1), stored
      %nqnan = arith.constant 0xFFC00000 : f32
      %snan = arith.constant 0x7F800001 : f32
      memref.store %nqnan, %f32s[%c0] : memref<2xf32>
      memref.store %snan, %f32s[%c1] : memref<2xf32>
      // +inf in bfloat and -qnan in half
      %binf = arith.constant 0x7F80 : bf16
      %hnan = arith.constant 0xFE00 : f16
      memref.store %binf, %bf16s[%c0] : memref<1xbf16>
      memref.store %hnan, %f16s[%c0] : memref<1xf16>
      aie.end
    }
  }
}
