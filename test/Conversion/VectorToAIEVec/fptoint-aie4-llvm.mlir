// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Outside an aie.device, fptosi/fptoui on vector<32xf32> compile through
// convert-aievec-to-llvm: a signed conversion, or one of a non-integral input,
// goes lane by lane, and an unsigned one of an integral input becomes the
// native conversion, which states no mode.
//
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie4" --convert-aievec-to-llvm="aie-target=aie4" | FileCheck %s

// CHECK-LABEL: func.func @fptoint
// CHECK-NOT:      xllvm.intr.aie4.v32float.to.v32int32
// CHECK-COUNT-32: arith.fptosi %{{.*}} : f32 to i32
// CHECK:          math.roundeven
// CHECK-NOT:      xllvm.intr.aie4.v32float.to.v32int32
// CHECK-COUNT-32: arith.fptosi %{{.*}} : f32 to i32
// CHECK:          %[[TR:.*]] = math.trunc
// CHECK-NEXT:     "xllvm.intr.aie4.v32float.to.v32int32"(%[[TR]]) <{scale = 0 : i32, sign = 0 : i32}>
// CHECK-NOT:      xllvm.intr.aie4.v32float.to.v32int32
func.func @fptoint(%a: vector<32xf32>) -> (vector<32xi32>, vector<32xi32>, vector<32xi32>) {
  %0 = arith.fptosi %a : vector<32xf32> to vector<32xi32>
  %r = math.roundeven %a : vector<32xf32>
  %1 = arith.fptosi %r : vector<32xf32> to vector<32xi32>
  %t = math.trunc %a : vector<32xf32>
  %2 = arith.fptoui %t : vector<32xf32> to vector<32xi32>
  return %0, %1, %2 : vector<32xi32>, vector<32xi32>, vector<32xi32>
}
