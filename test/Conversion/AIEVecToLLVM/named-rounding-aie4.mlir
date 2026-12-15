// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// arith ops that name a rounding mode and lower to an intrinsic that rounds by
// a mode register read the register; a warning suggests an override where its
// value is known to differ. Other named ops keep their mode.
//
// RUN: aie-opt %s -split-input-file -convert-aievec-to-llvm="aie-target=aie4" -verify-diagnostics | FileCheck %s

func.func private @llvm.aie4.set.ctrl.reg(i32, i32)
func.func private @llvm.aie4.acquire(i32, i32)

// After the core-entry writes, crRnd is 12.
// CHECK-LABEL: func.func @after_entry_writes
// CHECK:       "xllvm.intr.aie4.v32accfloat.to.v32bfloat16"
// CHECK:       "xllvm.intr.aie4.v32accfloat.to.v32bfloat16"
func.func @after_entry_writes(%v: vector<32xf32>) -> (vector<32xbf16>, vector<32xbf16>) {
  %reg = arith.constant 46 : i32
  %rne = arith.constant 12 : i32
  func.call @llvm.aie4.set.ctrl.reg(%reg, %rne) : (i32, i32) -> ()
  // expected-warning @+1 {{names rounding mode upward, but rounds by crRnd, which is 12 (conv_even) here; to round upward, set crRnd to 1 (ceil) around it (see aievec.aie4.set_ctrl_reg)}}
  %0 = arith.truncf %v upward : vector<32xf32> to vector<32xbf16>
  // An LLVM intrinsic keeps the modes.
  func.call @llvm.aie4.acquire(%reg, %reg) : (i32, i32) -> ()
  %1 = arith.truncf %v to_nearest_even : vector<32xf32> to vector<32xbf16>
  return %0, %1 : vector<32xbf16>, vector<32xbf16>
}

// -----

// Other named ops keep their mode and are not checked.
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

// -----

// A scalar truncf that names a mode is lane 0 of the 64-lane narrowing, the
// input padded with 1.0; one without a mode stays generic.
// CHECK-LABEL: func.func @scalar_truncf
// CHECK:       %[[ONES16:.*]] = arith.constant dense<1.000000e+00> : vector<16xf32>
// CHECK-NEXT:  %[[L16:.*]] = vector.insert %arg0, %[[ONES16]] [0] : f32 into vector<16xf32>
// CHECK-NEXT:  arith.constant dense<1.000000e+00> : vector<16xf32>
// CHECK-NEXT:  %[[L32:.*]] = vector.shuffle %[[L16]], %{{.*}} [0, 1, {{.*}}, 31] : vector<16xf32>, vector<16xf32>
// CHECK-NEXT:  arith.constant dense<1.000000e+00> : vector<32xf32>
// CHECK-NEXT:  %[[L64:.*]] = vector.shuffle %[[L32]], %{{.*}} [0, 1, {{.*}}, 63] : vector<32xf32>, vector<32xf32>
// CHECK-NEXT:  %[[N:.*]] = "xllvm.intr.aie4.v64accfloat.to.v64bfloat16"(%[[L64]]) : (vector<64xf32>) -> vector<64xbf16>
// CHECK-NEXT:  vector.extract %[[N]][0] : bf16 from vector<64xbf16>
// CHECK:       "xllvm.intr.aie4.v64accfloat.to.v64float16"(%{{.*}}) : (vector<64xf32>) -> vector<64xf16>
// CHECK:       arith.truncf %arg0 : f32 to bf16
func.func @scalar_truncf(%s: f32) -> (bf16, f16, bf16) {
  %floor = arith.constant 0 : i32
  aievec.aie4.set_ctrl_reg crRnd, %floor : i32
  %0 = arith.truncf %s downward : f32 to bf16
  // expected-warning @+1 {{names rounding mode to_nearest_even, but rounds by crRnd, which is 0 (floor) here}}
  %1 = arith.truncf %s to_nearest_even : f32 to f16
  %2 = arith.truncf %s : f32 to bf16
  return %0, %1, %2 : bf16, f16, bf16
}

// -----

// f32 and vector<32xf32> addf and subf that name a mode use the intrinsics,
// which round by crVecRnd; plain ones stay generic.
// CHECK-LABEL: func.func @add_sub
// CHECK: "xllvm.intr.aie4.add.fp32"(%{{.*}}, %{{.*}}) : (f32, f32) -> f32
// CHECK: "xllvm.intr.aie4.sub.fp32"(%{{.*}}, %{{.*}}) : (f32, f32) -> f32
// CHECK: "xllvm.intr.aie4.vadd32f.I1024.I1024"(%{{.*}}, %{{.*}}) : (vector<32xf32>, vector<32xf32>) -> vector<32xf32>
// CHECK: "xllvm.intr.aie4.vsub32f.I1024.I1024"(%{{.*}}, %{{.*}}) : (vector<32xf32>, vector<32xf32>) -> vector<32xf32>
// CHECK: arith.addf %{{.*}}, %{{.*}} : vector<32xf32>
func.func @add_sub(%s: f32, %v: vector<32xf32>) -> (f32, f32, vector<32xf32>, vector<32xf32>, vector<32xf32>) {
  %floor = arith.constant 0 : i32
  "xllvm.intr.aie4.set.ctrl.reg"(%floor) <{reg = 24 : i32}> : (i32) -> ()
  %0 = arith.addf %s, %s downward : f32
  // expected-warning @+1 {{names rounding mode upward, but rounds by crVecRnd, which is 0 (floor) here}}
  %1 = arith.subf %s, %s upward : f32
  // expected-warning @+1 {{names rounding mode to_nearest_even, but rounds by crVecRnd, which is 0 (floor) here}}
  %2 = arith.addf %v, %v to_nearest_even : vector<32xf32>
  %3 = arith.subf %v, %v downward : vector<32xf32>
  %4 = arith.addf %v, %v : vector<32xf32>
  return %0, %1, %2, %3, %4 : f32, f32, vector<32xf32>, vector<32xf32>, vector<32xf32>
}

// -----

// Nothing is known at function entry, after an override's restore of a saved
// value, after a call, after inline assembly, after a write that does not
// fit the register, or after a set.ctrl.reg call that cannot be decoded.
// CHECK-LABEL: func.func @unknown
func.func private @kernel()
func.func @unknown(%v: vector<32xf32>, %r: i32) -> (vector<32xbf16>, vector<32xbf16>, vector<32xbf16>, vector<32xbf16>, vector<32xbf16>, vector<32xbf16>, vector<32xbf16>) {
  %0 = arith.truncf %v upward : vector<32xf32> to vector<32xbf16>
  %old = aievec.aie4.get_ctrl_reg crRnd : i32
  %ceil = arith.constant 1 : i32
  aievec.aie4.set_ctrl_reg crRnd, %ceil : i32
  %1 = arith.truncf %v upward : vector<32xf32> to vector<32xbf16>
  aievec.aie4.set_ctrl_reg crRnd, %old : i32
  %2 = arith.truncf %v downward : vector<32xf32> to vector<32xbf16>
  aievec.aie4.set_ctrl_reg crRnd, %ceil : i32
  func.call @kernel() : () -> ()
  %3 = arith.truncf %v downward : vector<32xf32> to vector<32xbf16>
  aievec.aie4.set_ctrl_reg crRnd, %ceil : i32
  llvm.inline_asm has_side_effects "nop", "" : () -> ()
  %4 = arith.truncf %v downward : vector<32xf32> to vector<32xbf16>
  %wide = arith.constant 33 : i32
  aievec.aie4.set_ctrl_reg crRnd, %wide : i32
  %5 = arith.truncf %v downward : vector<32xf32> to vector<32xbf16>
  %reg = arith.constant 46 : i32
  aievec.aie4.set_ctrl_reg crRnd, %ceil : i32
  llvm.call_intrinsic "llvm.aie4.set.ctrl.reg"(%reg) : (i32) -> ()
  %6 = arith.truncf %v downward : vector<32xf32> to vector<32xbf16>
  return %0, %1, %2, %3, %4, %5, %6 : vector<32xbf16>, vector<32xbf16>, vector<32xbf16>, vector<32xbf16>, vector<32xbf16>, vector<32xbf16>, vector<32xbf16>
}

// -----

// A setter's operand bundle is not one of its arguments.
// CHECK-LABEL: func.func @bundle
func.func @bundle(%v: vector<32xf32>, %x: i32) -> vector<32xbf16> {
  %reg = arith.constant 46 : i32
  %floor = arith.constant 0 : i32
  llvm.call_intrinsic "llvm.aie4.set.ctrl.reg"(%reg, %floor) ["tag"(%x : i32)] : (i32, i32) -> ()
  // expected-warning @+1 {{names rounding mode upward, but rounds by crRnd, which is 0 (floor) here}}
  %0 = arith.truncf %v upward : vector<32xf32> to vector<32xbf16>
  return %0 : vector<32xbf16>
}

// -----

// Only i32 setter arguments are decoded: another value type leaves its
// register unknown, another id type every register.
// CHECK-LABEL: func.func @setter_types
func.func @setter_types(%s: f32) -> (f32, bf16) {
  %vec_rnd = arith.constant 24 : i32
  %rnd64 = arith.constant 46 : i64
  %ceil = arith.constant 1 : i32
  %wide = arith.constant 4294967296 : i64
  aievec.aie4.set_ctrl_reg crVecRnd, %ceil : i32
  aievec.aie4.set_ctrl_reg crRnd, %ceil : i32
  llvm.call_intrinsic "llvm.aie4.set.ctrl.reg"(%vec_rnd, %wide) : (i32, i64) -> ()
  %0 = arith.addf %s, %s upward : f32
  // expected-warning @+1 {{names rounding mode downward, but rounds by crRnd, which is 1 (ceil) here}}
  %1 = arith.truncf %s downward : f32 to bf16
  llvm.call_intrinsic "llvm.aie4.set.ctrl.reg"(%rnd64, %ceil) : (i64, i32) -> ()
  %2 = arith.truncf %s downward : f32 to bf16
  return %0, %2 : f32, bf16
}

// -----

// A region that may write a register loses it inside and after; a register
// it does not write keeps its value.
// CHECK-LABEL: func.func @loop
func.func @loop(%s: f32, %v: vector<32xf32>, %n: index, %m: i32) -> f32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %ceil = arith.constant 1 : i32
  aievec.aie4.set_ctrl_reg crRnd, %ceil : i32
  aievec.aie4.set_ctrl_reg crVecRnd, %ceil : i32
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %s) -> f32 {
    %t = arith.truncf %v downward : vector<32xf32> to vector<32xbf16>
    aievec.aie4.set_ctrl_reg crRnd, %m : i32
    // expected-warning @+1 {{names rounding mode downward, but rounds by crVecRnd, which is 1 (ceil) here}}
    %u = arith.addf %acc, %acc downward : f32
    scf.yield %u : f32
  }
  %t = arith.truncf %v downward : vector<32xf32> to vector<32xbf16>
  // expected-warning @+1 {{names rounding mode toward_zero, but rounds by crVecRnd, which is 1 (ceil) here}}
  %u = arith.addf %r, %r toward_zero : f32
  return %u : f32
}

// -----

// Blocks keep the values all their predecessors agree on.
// CHECK-LABEL: func.func @blocks
func.func private @llvm.aie4.set.ctrl.reg(i32, i32)
func.func @blocks(%v: vector<32xf32>, %c: i1) -> vector<32xbf16> {
  %reg = arith.constant 46 : i32
  %rne = arith.constant 12 : i32
  %floor = arith.constant 0 : i32
  func.call @llvm.aie4.set.ctrl.reg(%reg, %rne) : (i32, i32) -> ()
  cf.br ^loop
^loop:
  // expected-warning @+1 {{names rounding mode upward, but rounds by crRnd, which is 12 (conv_even) here}}
  %0 = arith.truncf %v upward : vector<32xf32> to vector<32xbf16>
  cf.cond_br %c, ^loop, ^split
^split:
  cf.cond_br %c, ^a, ^b
^a:
  aievec.aie4.set_ctrl_reg crRnd, %floor : i32
  cf.br ^join
^b:
  cf.br ^join
^join:
  %1 = arith.truncf %v upward : vector<32xf32> to vector<32xbf16>
  return %1 : vector<32xbf16>
}
