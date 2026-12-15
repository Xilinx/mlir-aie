// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// fptosi/fptoui on vector<32xf32> compile through convert-aievec-to-llvm to
// native ops only, with no mode-register access.
//
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie4" --convert-aievec-to-llvm="aie-target=aie4" | FileCheck %s --implicit-check-not=ctrl.reg --implicit-check-not=arith.fpto

// CHECK-LABEL: func.func @fptoint
// CHECK: "xllvm.intr.aie4.vadd32.1024"
// CHECK: "xllvm.intr.aie4.v32float.to.v32int32"(%{{.*}}) <{scale = 0 : i32, sign = 0 : i32}>
// CHECK: "xllvm.intr.aie4.v32float.to.v32int32"(%{{.*}}) <{scale = 0 : i32, sign = 1 : i32}>
// CHECK: "xllvm.intr.aie4.v32float.to.v32int32"(%{{.*}}) <{scale = 0 : i32, sign = 0 : i32}>
// CHECK: "xllvm.intr.aie4.v32float.to.v32int32"(%{{.*}}) <{scale = 0 : i32, sign = 0 : i32}>
// CHECK: return
func.func @fptoint(%a: vector<32xf32>) -> (vector<32xi32>, vector<32xi32>) {
  %0 = arith.fptosi %a : vector<32xf32> to vector<32xi32>
  %1 = arith.fptoui %a : vector<32xf32> to vector<32xi32>
  return %0, %1 : vector<32xi32>, vector<32xi32>
}
