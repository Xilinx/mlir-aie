// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// aievec.aie4.add_f32 and sub_f32: round trip, and effects that keep them
// apart from each other and inside an override.
//
// RUN: aie-opt %s -split-input-file | FileCheck %s
// RUN: aie-opt %s -split-input-file | aie-opt -split-input-file | FileCheck %s
// RUN: aie-opt %s -split-input-file -cse -loop-invariant-code-motion | FileCheck %s --check-prefix=OPT

// CHECK-LABEL: func.func @round_trip
// CHECK: aievec.aie4.add_f32 %{{.*}}, %{{.*}} : f32
// CHECK: aievec.aie4.sub_f32 %{{.*}}, %{{.*}} : f32
// CHECK: aievec.aie4.add_f32 %{{.*}}, %{{.*}} : vector<32xf32>
// CHECK: aievec.aie4.sub_f32 %{{.*}}, %{{.*}} : vector<32xf32>
func.func @round_trip(%a: f32, %b: f32, %v: vector<32xf32>, %w: vector<32xf32>)
    -> (f32, f32, vector<32xf32>, vector<32xf32>) {
  %0 = aievec.aie4.add_f32 %a, %b : f32
  %1 = aievec.aie4.sub_f32 %a, %b : f32
  %2 = aievec.aie4.add_f32 %v, %w : vector<32xf32>
  %3 = aievec.aie4.sub_f32 %v, %w : vector<32xf32>
  return %0, %1, %2, %3 : f32, f32, vector<32xf32>, vector<32xf32>
}

// -----

// They read crVecRnd and write the float status, so identical ops are not
// merged and a loop-invariant one stays inside its override.
// OPT-LABEL: func.func @effects
// OPT-COUNT-2: aievec.aie4.add_f32
// OPT:      scf.for
// OPT-NEXT:   aievec.aie4.get_ctrl_reg crVecRnd
// OPT-NEXT:   aievec.aie4.set_ctrl_reg crVecRnd
// OPT-NEXT:   aievec.aie4.add_f32
// OPT-NEXT:   aievec.aie4.set_ctrl_reg crVecRnd
func.func @effects(%a: f32, %b: f32, %n: index, %m: i32, %out: memref<?xf32>) -> (f32, f32) {
  %0 = aievec.aie4.add_f32 %a, %b : f32
  %1 = aievec.aie4.add_f32 %a, %b : f32
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    %t = aievec.aie4.get_ctrl_reg crVecRnd : i32
    aievec.aie4.set_ctrl_reg crVecRnd, %m : i32
    %s = aievec.aie4.add_f32 %a, %b : f32
    aievec.aie4.set_ctrl_reg crVecRnd, %t : i32
    memref.store %s, %out[%i] : memref<?xf32>
  }
  return %0, %1 : f32, f32
}
