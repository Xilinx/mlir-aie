// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// fptosi/fptoui on vector<32xf32> -> vector<32xi32> become the native
// conversion stating toward-zero rounding; other shapes and int -> float are
// scalarized, as Peano legalizes only the scalar (libcall) forms.
//
// RUN: aie-opt %s -split-input-file --convert-vector-to-aievec="aie-target=aie4" | FileCheck %s
// RUN: aie-opt %s -split-input-file --convert-vector-to-aievec="aie-target=aie4" --convert-aievec-to-llvm="aie-target=aie4 aie4-assume-modes=rnd:2" | FileCheck %s --check-prefix=LLVM

// CHECK-LABEL: func.func @fptosi_native
// CHECK: aievec.aie4.conv_f32_i32 %{{.*}} {rounding = #aievec.aie4_rnd<sym_floor>} : vector<32xf32>, vector<32xi32>
// CHECK-NOT: arith.fptosi
// LLVM-LABEL: func.func @fptosi_native
// LLVM: "xllvm.intr.aie4.v32float.to.v32int32"(%{{.*}}) <{scale = 0 : i32, sign = 1 : i32}>
func.func @fptosi_native(%a: vector<32xf32>) -> vector<32xi32> {
  %0 = arith.fptosi %a : vector<32xf32> to vector<32xi32>
  return %0 : vector<32xi32>
}

// -----

// CHECK-LABEL: func.func @fptoui_native
// CHECK: aievec.aie4.conv_f32_i32 %{{.*}} {isSigned = false, rounding = #aievec.aie4_rnd<sym_floor>} : vector<32xf32>, vector<32xi32>
// LLVM-LABEL: func.func @fptoui_native
// LLVM: "xllvm.intr.aie4.v32float.to.v32int32"(%{{.*}}) <{scale = 0 : i32, sign = 0 : i32}>
func.func @fptoui_native(%a: vector<32xf32>) -> vector<32xi32> {
  %0 = arith.fptoui %a : vector<32xf32> to vector<32xi32>
  return %0 : vector<32xi32>
}

// -----

// Other float -> int shapes go lane by lane.
// CHECK-LABEL: func.func @fptosi_scalarized
// CHECK-NOT: aievec.aie4.conv_f32_i32
// CHECK-COUNT-16: arith.fptosi %{{.*}} : f32 to i32
// CHECK-COUNT-32: arith.fptoui %{{.*}} : f32 to i16
// CHECK-NOT: arith.fptosi %{{.*}} : vector
func.func @fptosi_scalarized(%a: vector<16xf32>, %b: vector<32xf32>) -> (vector<16xi32>, vector<32xi16>) {
  %0 = arith.fptosi %a : vector<16xf32> to vector<16xi32>
  %1 = arith.fptoui %b : vector<32xf32> to vector<32xi16>
  return %0, %1 : vector<16xi32>, vector<32xi16>
}

// -----

// int -> float has no vector instruction.
// CHECK-LABEL: func.func @int_to_float
// CHECK-COUNT-32: arith.sitofp %{{.*}} : i32 to f32
// CHECK-COUNT-32: arith.uitofp %{{.*}} : i16 to f32
func.func @int_to_float(%a: vector<32xi32>, %b: vector<32xi16>) -> (vector<32xf32>, vector<32xf32>) {
  %0 = arith.sitofp %a : vector<32xi32> to vector<32xf32>
  %1 = arith.uitofp %b : vector<32xi16> to vector<32xf32>
  return %0, %1 : vector<32xf32>, vector<32xf32>
}

// -----

// CHECK-LABEL: func.func @unclaimed
// CHECK: arith.fptosi %{{.*}} : f32 to i32
// CHECK: arith.fptosi %{{.*}} : vector<2x16xf32> to vector<2x16xi32>
// CHECK: arith.sitofp %{{.*}} : vector<[4]xi32> to vector<[4]xf32>
func.func @unclaimed(%s: f32, %m: vector<2x16xf32>, %v: vector<[4]xi32>) -> (i32, vector<2x16xi32>, vector<[4]xf32>) {
  %0 = arith.fptosi %s : f32 to i32
  %1 = arith.fptosi %m : vector<2x16xf32> to vector<2x16xi32>
  %2 = arith.sitofp %v : vector<[4]xi32> to vector<[4]xf32>
  return %0, %1, %2 : i32, vector<2x16xi32>, vector<[4]xf32>
}
