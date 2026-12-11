//===- aie4_core_entry_modes_shared_rne.mlir -------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Core lowering checks every core, then drops the stated modes from the
// device's code: a helper shared by two cores keeps its statements until both
// are checked. A bf16/f16 truncation that named to_nearest_even then lowers
// to a plain fptrunc. A caller that no core reaches does not stop the strip:
// it does not run.
//
// RUN: aie-opt %s --aie-standard-lowering | FileCheck %s
// RUN: aie-opt %s --aie-standard-lowering --convert-aievec-to-llvm="aie-target=aie4" \
// RUN:   --canonicalize --finalize-memref-to-llvm \
// RUN:   --convert-func-to-llvm="use-bare-ptr-memref-call-conv" \
// RUN:   --convert-to-llvm=dynamic=true --convert-vector-to-llvm \
// RUN:   --reconcile-unrealized-casts \
// RUN:   | aie-translate --mlir-to-llvmir | FileCheck %s --check-prefix=LLVM

// CHECK-NOT:   to_nearest_even : f32
// CHECK:       func.func private @half(%{{.*}}: f32, %{{.*}}: vector<32xi32>) -> (bf16, vector<32xi16>) {
// CHECK-NEXT:    arith.truncf %{{[0-9a-z_]+}} : f32 to bf16
// CHECK-NEXT:    aievec.aie4.srs %{{[0-9a-z_]+}} {isSigned = true, shift = 2 : i32} : vector<32xi32> -> vector<32xi16>
// CHECK:       func.func @caller(
// CHECK:         call @half(
// Both cores take crSat = 1 from the helper.
// CHECK:       func.func @core_0_3() {
// CHECK:         arith.constant 45 : i32
// CHECK-NEXT:    arith.constant 1 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg
// CHECK-NEXT:    arith.constant 46 : i32
// CHECK-NEXT:    arith.constant 12 : i32
// CHECK:       func.func @core_0_2() {
// CHECK:         arith.constant 45 : i32
// CHECK-NEXT:    arith.constant 1 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg
// CHECK-NEXT:    arith.constant 46 : i32
// CHECK-NEXT:    arith.constant 12 : i32
// CHECK:         arith.truncf %{{[0-9a-z_]+}} : f32 to bf16
// CHECK:         arith.truncf %{{[0-9a-z_]+}} : f32 to f16
// CHECK:         arith.truncf %{{[0-9a-z_]+}} to_nearest_even : f64 to f32

// LLVM-LABEL: define {{.*}} @half(
// LLVM-NOT:     constrained
// LLVM:         fptrunc float %{{.*}} to bfloat
// LLVM-LABEL: define {{.*}} @caller(
// LLVM:         call {{.*}} @half(
// LLVM-LABEL: define void @core_0_2()
// LLVM-NOT:     constrained
// LLVM:         fptrunc float %{{.*}} to bfloat
// LLVM-NOT:     constrained
// LLVM:         fptrunc float %{{.*}} to half
// The rounding of a truncation to f32 is not a mode statement.
// LLVM:         call float @llvm.experimental.constrained.fptrunc.f32.f64(double %{{.*}}, metadata !"round.tonearest"
module {
  aie.device(npu3) {
    %t2 = aie.tile(0, 2)
    %t3 = aie.tile(0, 3)
    %f = aie.buffer(%t2) {sym_name = "f"} : memref<16xf32>
    %d = aie.buffer(%t2) {sym_name = "d"} : memref<16xf64>
    %h = aie.buffer(%t2) {sym_name = "h"} : memref<16xbf16>
    %g = aie.buffer(%t2) {sym_name = "g"} : memref<16xf16>
    %o = aie.buffer(%t2) {sym_name = "o"} : memref<16xf32>
    %a = aie.buffer(%t2) {sym_name = "a"} : memref<32xi32>
    %f3 = aie.buffer(%t3) {sym_name = "f3"} : memref<16xf32>
    %h3 = aie.buffer(%t3) {sym_name = "h3"} : memref<16xbf16>
    %a3 = aie.buffer(%t3) {sym_name = "a3"} : memref<32xi32>
    func.func private @half(%x : f32, %acc : vector<32xi32>) -> (bf16, vector<32xi16>) {
      %y = arith.truncf %x to_nearest_even : f32 to bf16
      %n = aievec.aie4.srs %acc {shift = 2 : i32, isSigned = true, saturation = #aievec.aie4_sat<saturate>} : vector<32xi32> -> vector<32xi16>
      return %y, %n : bf16, vector<32xi16>
    }
    // No core reaches it.
    func.func @caller(%x : f32, %acc : vector<32xi32>) -> bf16 {
      %y:2 = func.call @half(%x, %acc) : (f32, vector<32xi32>) -> (bf16, vector<32xi16>)
      return %y#0 : bf16
    }
    aie.core(%t2) {
      %c0 = arith.constant 0 : index
      %x = memref.load %f[%c0] : memref<16xf32>
      %acc = vector.load %a[%c0] : memref<32xi32>, vector<32xi32>
      %b = arith.truncf %x to_nearest_even : f32 to bf16
      memref.store %b, %h[%c0] : memref<16xbf16>
      %e = arith.truncf %x to_nearest_even : f32 to f16
      memref.store %e, %g[%c0] : memref<16xf16>
      %w = memref.load %d[%c0] : memref<16xf64>
      %n = arith.truncf %w to_nearest_even : f64 to f32
      memref.store %n, %o[%c0] : memref<16xf32>
      %z:2 = func.call @half(%x, %acc) : (f32, vector<32xi32>) -> (bf16, vector<32xi16>)
      memref.store %z#0, %h[%c0] : memref<16xbf16>
      aie.end
    }
    aie.core(%t3) {
      %c0 = arith.constant 0 : index
      %x = memref.load %f3[%c0] : memref<16xf32>
      %acc = vector.load %a3[%c0] : memref<32xi32>, vector<32xi32>
      %z:2 = func.call @half(%x, %acc) : (f32, vector<32xi32>) -> (bf16, vector<32xi16>)
      memref.store %z#0, %h3[%c0] : memref<16xbf16>
      aie.end
    }
  }
}
