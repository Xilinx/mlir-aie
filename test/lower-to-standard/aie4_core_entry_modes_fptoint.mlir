//===- aie4_core_entry_modes_fptoint.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// arith.fptosi of an integral input states no rounding, so it sits next to
// bf16 arithmetic, which needs crRnd = 12. Of any other input, it states
// crRnd = 2 (toward zero).
//
// RUN: aie-opt --convert-vector-to-aievec="aie-target=aie4" %s | FileCheck %s --check-prefix=VEC
// RUN: aie-opt --convert-vector-to-aievec="aie-target=aie4" --aie-standard-lowering %s | FileCheck %s
// RUN: aie-opt --convert-vector-to-aievec="aie-target=aie4" --aie-standard-lowering --convert-aievec-to-llvm="aie-target=aie4" %s | FileCheck %s --check-prefix=LLVM

// VEC:         %[[RE:.*]] = math.roundeven %{{.*}} : vector<32xf32>
// VEC-NEXT:    aievec.aie4.conv_f32_i32 %[[RE]] : vector<32xf32>, vector<32xi32>
// VEC:         arith.truncf %{{[0-9a-z_]+}} : vector<32xf32> to vector<32xbf16>
// VEC:         aievec.aie4.conv_f32_i32 %{{[0-9a-z_]+}} {rounding = #aievec.aie4_rnd<sym_floor>} : vector<32xf32>, vector<32xi32>

// CHECK:       func.func @core_0_3() {
// CHECK:         arith.constant 46 : i32
// CHECK-NEXT:    arith.constant 2 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg
// CHECK:         aievec.aie4.conv_f32_i32 %{{[0-9a-z_]+}} : vector<32xf32>, vector<32xi32>
// CHECK:       func.func @core_0_2() {
// CHECK:         arith.constant 46 : i32
// CHECK-NEXT:    arith.constant 12 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg
// CHECK:         %[[RE:.*]] = math.roundeven %{{.*}} : vector<32xf32>
// CHECK:         aievec.aie4.conv_f32_i32 %[[RE]] : vector<32xf32>, vector<32xi32>
// CHECK:         arith.truncf %{{[0-9a-z_]+}} : vector<32xf32> to vector<32xbf16>

// LLVM:        func.func @core_0_3() {
// LLVM:          "xllvm.intr.aie4.v32float.to.v32int32"(%{{.*}}) <{scale = 0 : i32, sign = 1 : i32}>
// LLVM:        func.func @core_0_2() {
// LLVM:          "xllvm.intr.aie4.v32float.to.v32int32"(%{{.*}}) <{scale = 0 : i32, sign = 1 : i32}>
module {
  aie.device(npu3) {
    %t2 = aie.tile(0, 2)
    %t3 = aie.tile(0, 3)
    %f2 = aie.buffer(%t2) {sym_name = "f2"} : memref<32xf32>
    %i2 = aie.buffer(%t2) {sym_name = "i2"} : memref<32xi32>
    %h2 = aie.buffer(%t2) {sym_name = "h2"} : memref<64xbf16>
    %f3 = aie.buffer(%t3) {sym_name = "f3"} : memref<32xf32>
    %i3 = aie.buffer(%t3) {sym_name = "i3"} : memref<32xi32>
    aie.core(%t2) {
      %c0 = arith.constant 0 : index
      %c32 = arith.constant 32 : index
      %x = vector.load %f2[%c0] : memref<32xf32>, vector<32xf32>
      %r = math.roundeven %x : vector<32xf32>
      %i = arith.fptosi %r : vector<32xf32> to vector<32xi32>
      vector.store %i, %i2[%c0] : memref<32xi32>, vector<32xi32>
      %a = vector.load %h2[%c0] : memref<64xbf16>, vector<32xbf16>
      %b = vector.load %h2[%c32] : memref<64xbf16>, vector<32xbf16>
      %s = arith.addf %a, %b : vector<32xbf16>
      vector.store %s, %h2[%c0] : memref<64xbf16>, vector<32xbf16>
      aie.end
    }
    aie.core(%t3) {
      %c0 = arith.constant 0 : index
      %x = vector.load %f3[%c0] : memref<32xf32>, vector<32xf32>
      %i = arith.fptosi %x : vector<32xf32> to vector<32xi32>
      vector.store %i, %i3[%c0] : memref<32xi32>, vector<32xi32>
      aie.end
    }
  }
}
