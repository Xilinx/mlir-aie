// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt %s -convert-aievec-to-llvm="aie-target=aie4" | FileCheck %s --check-prefixes=CHECK,STRICT
// RUN: aie-opt %s -convert-aievec-to-llvm="aie-target=aie4 aie4-flush-subnormals" | FileCheck %s --check-prefixes=CHECK,FLUSH

// At the bf16 midpoint 1.00390625, upward gives 1.0078125 and downward
// gives 1. The caller's crRnd is unknown and must survive both conversions.
// CHECK-LABEL: func.func @opposite
// CHECK-NEXT: %[[OLD:.*]] = "xllvm.intr.aie4.get.ctrl.reg"() <{reg = 46 : i32}>
// CHECK-NEXT: %[[UP:.*]] = arith.constant 1 : i32
// CHECK-NEXT: "xllvm.intr.aie4.set.ctrl.reg"(%[[UP]]) <{reg = 46 : i32}>
// CHECK-NEXT: %[[A:.*]] = "xllvm.intr.aie4.v32accfloat.to.v32bfloat16"(%arg0)
// CHECK-NEXT: "xllvm.intr.aie4.set.ctrl.reg"(%[[OLD]]) <{reg = 46 : i32}>
// CHECK-NEXT: %[[OLD2:.*]] = "xllvm.intr.aie4.get.ctrl.reg"() <{reg = 46 : i32}>
// CHECK-NEXT: %[[DOWN:.*]] = arith.constant 0 : i32
// CHECK-NEXT: "xllvm.intr.aie4.set.ctrl.reg"(%[[DOWN]]) <{reg = 46 : i32}>
// CHECK-NEXT: %[[B:.*]] = "xllvm.intr.aie4.v32accfloat.to.v32bfloat16"(%arg0)
// CHECK-NEXT: "xllvm.intr.aie4.set.ctrl.reg"(%[[OLD2]]) <{reg = 46 : i32}>
// CHECK-NEXT: return %[[A]], %[[B]]
func.func @opposite(%v: vector<32xf32>) -> (vector<32xbf16>, vector<32xbf16>) {
  %a = arith.truncf %v upward : vector<32xf32> to vector<32xbf16>
  %b = arith.truncf %v downward : vector<32xf32> to vector<32xbf16>
  return %a, %b : vector<32xbf16>, vector<32xbf16>
}

// A named scalar conversion temporarily overrides a known, different mode.
// CHECK-LABEL: func.func @scalar
// CHECK: "xllvm.intr.aie4.set.ctrl.reg"
// CHECK: %[[OLD:.*]] = "xllvm.intr.aie4.get.ctrl.reg"() <{reg = 46 : i32}>
// CHECK-NEXT: %[[RNE:.*]] = arith.constant 12 : i32
// CHECK-NEXT: "xllvm.intr.aie4.set.ctrl.reg"(%[[RNE]]) <{reg = 46 : i32}>
// CHECK-NEXT: "xllvm.intr.aie4.v64accfloat.to.v64float16"
// CHECK-NEXT: "xllvm.intr.aie4.set.ctrl.reg"(%[[OLD]]) <{reg = 46 : i32}>
// CHECK: vector.extract
// CHECK: arith.constant 11 : i32
// CHECK: "xllvm.intr.aie4.v64accfloat.to.v64bfloat16"
// CHECK-NEXT: "xllvm.intr.aie4.set.ctrl.reg"
// CHECK: arith.truncf %arg0 : f32 to bf16
func.func @scalar(%x: f32) -> (f16, bf16, bf16) {
  %floor = arith.constant 0 : i32
  aievec.aie4.set_ctrl_reg crRnd, %floor : i32
  %a = arith.truncf %x to_nearest_even : f32 to f16
  %b = arith.truncf %x to_nearest_away : f32 to bf16
  %c = arith.truncf %x : f32 to bf16
  return %a, %b, %c : f16, bf16, bf16
}

// Subtracting f32 bit patterns 0x00800001 and 0x00800000 produces the
// smallest subnormal. Native add/sub would flush it to zero.
// CHECK-LABEL: func.func @add_sub
// STRICT-NEXT: arith.subf %arg0, %arg1 to_nearest_even : f32
// STRICT-NEXT: arith.addf %arg0, %arg1 upward : f32
// STRICT-NEXT: arith.addf %arg2, %arg3 toward_zero : vector<32xf32>
// STRICT-NEXT: arith.subf %arg2, %arg3 downward : vector<32xf32>
// FLUSH-NEXT: %[[OLD:.*]] = "xllvm.intr.aie4.get.ctrl.reg"() <{reg = 24 : i32}>
// FLUSH-NEXT: %[[RNE:.*]] = arith.constant 12 : i32
// FLUSH-NEXT: "xllvm.intr.aie4.set.ctrl.reg"(%[[RNE]]) <{reg = 24 : i32}>
// FLUSH-NEXT: "xllvm.intr.aie4.sub.fp32"
// FLUSH-NEXT: "xllvm.intr.aie4.set.ctrl.reg"(%[[OLD]]) <{reg = 24 : i32}>
// FLUSH: "xllvm.intr.aie4.add.fp32"
// FLUSH: %[[ZERO:.*]] = arith.constant 2 : i32
// FLUSH-NEXT: "xllvm.intr.aie4.set.ctrl.reg"(%[[ZERO]]) <{reg = 24 : i32}>
// FLUSH-NEXT: "xllvm.intr.aie4.vadd32f.I1024.I1024"
// FLUSH: "xllvm.intr.aie4.vsub32f.I1024.I1024"
// FLUSH-NEXT: "xllvm.intr.aie4.set.ctrl.reg"
// CHECK-NEXT: arith.addf %arg0, %arg1 : f32
// STRICT-NEXT: arith.subf %arg2, %arg3 : vector<32xf32>
// FLUSH-NEXT: "xllvm.intr.aie4.vsub32f.I1024.I1024"(%arg2, %arg3) : (vector<32xf32>, vector<32xf32>) -> vector<32xf32>
// FLUSH-NOT: xllvm.intr.aie4.set.ctrl.reg
// CHECK-NEXT: return
func.func @add_sub(%x: f32, %y: f32, %v: vector<32xf32>, %w: vector<32xf32>)
    -> (f32, f32, vector<32xf32>, vector<32xf32>, f32, vector<32xf32>) {
  %a = arith.subf %x, %y to_nearest_even : f32
  %b = arith.addf %x, %y upward : f32
  %c = arith.addf %v, %w toward_zero : vector<32xf32>
  %d = arith.subf %v, %w downward : vector<32xf32>
  %e = arith.addf %x, %y : f32
  %f = arith.subf %v, %w : vector<32xf32>
  return %a, %b, %c, %d, %e, %f : f32, f32, vector<32xf32>, vector<32xf32>, f32, vector<32xf32>
}

// Other named ops keep their mode.
// CHECK-LABEL: func.func @kept
// CHECK: arith.truncf %{{.*}} upward : vector<16xf32> to vector<16xbf16>
// CHECK: arith.truncf %{{.*}} toward_zero : vector<32xf32> to vector<32xf16>
// CHECK: arith.mulf %{{.*}}, %{{.*}} to_nearest_even : f32
// CHECK: arith.addf %{{.*}}, %{{.*}} upward : vector<16xf32>
// CHECK: arith.addf %{{.*}}, %{{.*}} to_nearest_even : bf16
func.func @kept(%v: vector<16xf32>, %s: f32, %w: vector<32xf32>, %h: bf16) -> (vector<16xbf16>, vector<32xf16>, f32, vector<16xf32>, bf16) {
  %floor = arith.constant 0 : i32
  aievec.aie4.set_ctrl_reg crRnd, %floor : i32
  aievec.aie4.set_ctrl_reg crVecRnd, %floor : i32
  %0 = arith.truncf %v upward : vector<16xf32> to vector<16xbf16>
  %2 = arith.truncf %w toward_zero : vector<32xf32> to vector<32xf16>
  %3 = arith.mulf %s, %s to_nearest_even : f32
  %4 = arith.addf %v, %v upward : vector<16xf32>
  %5 = arith.addf %h, %h to_nearest_even : bf16
  return %0, %2, %3, %4, %5 : vector<16xbf16>, vector<32xf16>, f32, vector<16xf32>, bf16
}
