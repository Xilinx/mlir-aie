// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// aievec.aie4.add_f32 and sub_f32 lower to the intrinsics that round by
// crVecRnd.
//
// RUN: aie-opt %s -convert-aievec-to-llvm="aie-target=aie4" | FileCheck %s

// CHECK-LABEL: func.func @add_sub
// CHECK: "xllvm.intr.aie4.add.fp32"(%arg0, %arg1) : (f32, f32) -> f32
// CHECK: "xllvm.intr.aie4.sub.fp32"(%arg0, %arg1) : (f32, f32) -> f32
// CHECK: "xllvm.intr.aie4.vadd32f.I1024.I1024"(%arg2, %arg3) : (vector<32xf32>, vector<32xf32>) -> vector<32xf32>
// CHECK: "xllvm.intr.aie4.vsub32f.I1024.I1024"(%arg2, %arg3) : (vector<32xf32>, vector<32xf32>) -> vector<32xf32>
func.func @add_sub(%a: f32, %b: f32, %v: vector<32xf32>, %w: vector<32xf32>)
    -> (f32, f32, vector<32xf32>, vector<32xf32>) {
  %0 = aievec.aie4.add_f32 %a, %b : f32
  %1 = aievec.aie4.sub_f32 %a, %b : f32
  %2 = aievec.aie4.add_f32 %v, %w : vector<32xf32>
  %3 = aievec.aie4.sub_f32 %v, %w : vector<32xf32>
  return %0, %1, %2, %3 : f32, f32, vector<32xf32>, vector<32xf32>
}
