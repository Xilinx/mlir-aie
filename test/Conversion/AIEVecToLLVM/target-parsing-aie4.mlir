//===- target-parsing-aie4.mlir --------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// AIE4 (and its alias "aie4b") has no AIEVec-to-LLVM lowering: AIEVec ops are
// diagnosed, and a module without them is left unchanged.

// RUN: aie-opt %s --split-input-file --verify-diagnostics --convert-aievec-to-llvm="aie-target=aie4" | FileCheck %s
// RUN: aie-opt %s --split-input-file --verify-diagnostics --convert-aievec-to-llvm="aie-target=aie4b" | FileCheck %s

// "aie4a" is not accepted.
// RUN: not aie-opt %s --split-input-file --convert-aievec-to-llvm="aie-target=aie4a" 2>&1 | FileCheck %s --check-prefix=AIE4A
// AIE4A: error: unknown AIE target 'aie4a'

func.func @ups(%arg0 : vector<16xi16>) -> vector<16xi32> {
  // expected-error @+1 {{'aievec.ups' op has no LLVM lowering for target 'aie4'}}
  %0 = aievec.ups %arg0 {shift = 0 : i8} : vector<16xi16>, vector<16xi32>
  return %0 : vector<16xi32>
}

// -----

func.func @add_elem(%a : vector<32xi32>, %b : vector<32xi32>) -> vector<32xi32> {
  // expected-error @+1 {{'aievec.add_elem' op has no LLVM lowering for target 'aie4'}}
  %0 = aievec.add_elem %a, %b : vector<32xi32>
  return %0 : vector<32xi32>
}

// -----

func.func @aie1_mac(%a : vector<32xi16>, %b : vector<16xi16>, %acc : vector<16xi48>) -> vector<16xi48> {
  // expected-error @+1 {{'aievec_aie1.mac' op has no LLVM lowering for target 'aie4'}}
  %0 = aievec_aie1.mac %a, %b, %acc : vector<32xi16>, vector<16xi16>, vector<16xi48>
  return %0 : vector<16xi48>
}

// -----

// The vector divf, which the AIE2 patterns unroll into helper calls, is kept.
// CHECK-LABEL: func.func @no_aievec
// CHECK-NEXT: arith.divf %{{.*}}, %{{.*}} : vector<4xf32>
// CHECK-NEXT: return
// CHECK-NOT: llvm.
func.func @no_aievec(%a : vector<4xf32>, %b : vector<4xf32>) -> vector<4xf32> {
  %0 = arith.divf %a, %b : vector<4xf32>
  return %0 : vector<4xf32>
}

// -----

// AIE4 XLLVM intrinsic ops are already lowered, and are kept.
// CHECK-LABEL: func.func @xllvm
// CHECK-NEXT: "xllvm.intr.aie4.add.reduce.FP1024"
// CHECK-NEXT: return
func.func @xllvm(%a : vector<32xf32>) -> f32 {
  %0 = "xllvm.intr.aie4.add.reduce.FP1024"(%a) : (vector<32xf32>) -> f32
  return %0 : f32
}
