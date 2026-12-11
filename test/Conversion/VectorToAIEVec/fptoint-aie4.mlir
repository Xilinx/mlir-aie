// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// fptosi/fptoui on vector<32xf32> -> vector<32xi32> become the native
// conversion. Of an integral input, it states no rounding. Of any other
// input, it states toward-zero rounding inside an aie.device, where core
// lowering consumes the statement, and is scalarized outside one. Other
// shapes and int -> float are scalarized, as Peano legalizes only the scalar
// (libcall) forms.
//
// RUN: aie-opt %s -split-input-file --convert-vector-to-aievec="aie-target=aie4" | FileCheck %s

// CHECK-LABEL: aie.device(npu3)
// CHECK-LABEL: func.func @fptosi_native
// CHECK: aievec.aie4.conv_f32_i32 %{{[0-9a-z_]+}} {rounding = #aievec.aie4_rnd<sym_floor>} : vector<32xf32>, vector<32xi32>
// CHECK-NOT: arith.fptosi
// CHECK-LABEL: func.func @fptoui_native
// CHECK: aievec.aie4.conv_f32_i32 %{{[0-9a-z_]+}} {isSigned = false, rounding = #aievec.aie4_rnd<sym_floor>} : vector<32xf32>, vector<32xi32>
// CHECK-NOT: arith.fptoui
aie.device(npu3) {
  func.func @fptosi_native(%a: vector<32xf32>) -> vector<32xi32> {
    %0 = arith.fptosi %a : vector<32xf32> to vector<32xi32>
    return %0 : vector<32xi32>
  }
  func.func @fptoui_native(%a: vector<32xf32>) -> vector<32xi32> {
    %0 = arith.fptoui %a : vector<32xf32> to vector<32xi32>
    return %0 : vector<32xi32>
  }
}

// -----

// Outside an aie.device nothing consumes a statement, so a non-integral input
// goes lane by lane, which is correct in any mode.
// CHECK-LABEL: func.func @fptoint_standalone
// CHECK-NOT: aievec.aie4.conv_f32_i32
// CHECK-COUNT-32: arith.fptosi %{{.*}} : f32 to i32
// CHECK-COUNT-32: arith.fptoui %{{.*}} : f32 to i32
// CHECK-NOT: aievec.aie4.conv_f32_i32
// CHECK: return
func.func @fptoint_standalone(%a: vector<32xf32>) -> (vector<32xi32>, vector<32xi32>) {
  %0 = arith.fptosi %a : vector<32xf32> to vector<32xi32>
  %1 = arith.fptoui %a : vector<32xf32> to vector<32xi32>
  return %0, %1 : vector<32xi32>, vector<32xi32>
}

// -----

// An integral input converts exactly in any crRnd, so no rounding is stated.
// CHECK-LABEL: func.func @integral_input
// CHECK-NOT: rounding
// CHECK: %[[RE:.*]] = math.roundeven
// CHECK: aievec.aie4.conv_f32_i32 %[[RE]] : vector<32xf32>, vector<32xi32>
// CHECK: %[[RO:.*]] = math.round
// CHECK: aievec.aie4.conv_f32_i32 %[[RO]] : vector<32xf32>, vector<32xi32>
// CHECK: %[[FL:.*]] = math.floor
// CHECK: aievec.aie4.conv_f32_i32 %[[FL]] : vector<32xf32>, vector<32xi32>
// CHECK: %[[CE:.*]] = math.ceil
// CHECK: aievec.aie4.conv_f32_i32 %[[CE]] {isSigned = false} : vector<32xf32>, vector<32xi32>
// CHECK: %[[TR:.*]] = math.trunc
// CHECK: aievec.aie4.conv_f32_i32 %[[TR]] {isSigned = false} : vector<32xf32>, vector<32xi32>
// CHECK-NOT: rounding
// CHECK: return
aie.device(npu3) {
  func.func @integral_input(%a: vector<32xf32>) -> (vector<32xi32>, vector<32xi32>, vector<32xi32>, vector<32xi32>, vector<32xi32>) {
    %re = math.roundeven %a : vector<32xf32>
    %0 = arith.fptosi %re : vector<32xf32> to vector<32xi32>
    %ro = math.round %a : vector<32xf32>
    %1 = arith.fptosi %ro : vector<32xf32> to vector<32xi32>
    %fl = math.floor %a : vector<32xf32>
    %2 = arith.fptosi %fl : vector<32xf32> to vector<32xi32>
    %ce = math.ceil %a : vector<32xf32>
    %3 = arith.fptoui %ce : vector<32xf32> to vector<32xi32>
    %tr = math.trunc %a : vector<32xf32>
    %4 = arith.fptoui %tr : vector<32xf32> to vector<32xi32>
    return %0, %1, %2, %3, %4 : vector<32xi32>, vector<32xi32>, vector<32xi32>, vector<32xi32>, vector<32xi32>
  }
}

// -----

// So is the result of an int -> float conversion, which is scalarized first.
// CHECK-LABEL: func.func @integral_int_to_float
// CHECK-NOT: rounding
// CHECK-COUNT-32: arith.sitofp %{{.*}} : i32 to f32
// CHECK: aievec.aie4.conv_f32_i32 %{{[0-9a-z_]+}} : vector<32xf32>, vector<32xi32>
// CHECK-COUNT-32: arith.uitofp %{{.*}} : i16 to f32
// CHECK: aievec.aie4.conv_f32_i32 %{{[0-9a-z_]+}} {isSigned = false} : vector<32xf32>, vector<32xi32>
// CHECK-NOT: rounding
// CHECK: return
aie.device(npu3) {
  func.func @integral_int_to_float(%a: vector<32xi32>, %b: vector<32xi16>) -> (vector<32xi32>, vector<32xi32>) {
    %fa = arith.sitofp %a : vector<32xi32> to vector<32xf32>
    %0 = arith.fptosi %fa : vector<32xf32> to vector<32xi32>
    %fb = arith.uitofp %b : vector<32xi16> to vector<32xf32>
    %1 = arith.fptoui %fb : vector<32xf32> to vector<32xi32>
    return %0, %1 : vector<32xi32>, vector<32xi32>
  }
}

// -----

// Outside an aie.device nothing checks the caller's crSat, whose bit 1 would
// clip a signed conversion's in-range -2^31 (e.g. after a crSat = 3 write), so
// only an unsigned conversion of an integral input becomes the native op.
// CHECK-LABEL: func.func @integral_standalone
// CHECK:          math.roundeven
// CHECK-NOT:      aievec.aie4.conv_f32_i32
// CHECK-COUNT-32: arith.fptosi %{{.*}} : f32 to i32
// CHECK:          %[[TR:.*]] = math.trunc
// CHECK:          aievec.aie4.conv_f32_i32 %[[TR]] {isSigned = false} : vector<32xf32>, vector<32xi32>
func.func @integral_standalone(%a: vector<32xf32>) -> (vector<32xi32>, vector<32xi32>) {
  %re = math.roundeven %a : vector<32xf32>
  %0 = arith.fptosi %re : vector<32xf32> to vector<32xi32>
  %tr = math.trunc %a : vector<32xf32>
  %1 = arith.fptoui %tr : vector<32xf32> to vector<32xi32>
  return %0, %1 : vector<32xi32>, vector<32xi32>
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
