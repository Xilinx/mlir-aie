// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// fptosi/fptoui on vector<32xf32> -> vector<32xi32> become integer ops that
// clear the fraction and the native conversion, which then converts exactly
// in any mode; the signed form maps the -2^31 + 1 that symmetric saturation
// gives back to -2^31. Other shapes and int -> float are scalarized, as Peano
// legalizes only the scalar (libcall) forms.
//
// RUN: aie-opt %s -split-input-file --convert-vector-to-aievec="aie-target=aie4" | FileCheck %s

// CHECK-LABEL: func.func @fptosi
// CHECK-DAG:  %[[INT_MIN:.*]] = arith.constant dense<-2147483648> : vector<32xi32>
// CHECK-DAG:  %[[INT_MIN_2:.*]] = arith.constant dense<-2147483646> : vector<32xi32>
// CHECK-DAG:  %[[ZERO:.*]] = arith.constant dense<0> : vector<32xi32>
// CHECK-DAG:  %[[TWO_31:.*]] = arith.constant dense<1325400064> : vector<32xi32>
// CHECK-DAG:  %[[ONE:.*]] = arith.constant dense<1065353216> : vector<32xi32>
// CHECK-DAG:  %[[EXP_277:.*]] = arith.constant dense<-1971322880> : vector<32xi32>
// CHECK-DAG:  %[[TWO_23:.*]] = arith.constant dense<1258291200> : vector<32xi32>
// CHECK-DAG:  %[[EXP_MASK:.*]] = arith.constant dense<2139095040> : vector<32xi32>
// CHECK:      %[[BITS:.*]] = vector.bitcast %[[X:.*]] : vector<32xf32> to vector<32xi32>
// CHECK-NEXT: %[[EXP:.*]] = arith.andi %[[BITS]], %[[EXP_MASK]] : vector<32xi32>
// CHECK-NEXT: %[[CAP:.*]] = aievec.aie4.minmax %[[EXP]], %[[TWO_23]][kind = <min>, signed = true] : vector<32xi32>
// CHECK-NEXT: %[[POW:.*]] = arith.subi %[[EXP_277]], %[[CAP]] : vector<32xi32>
// CHECK-NEXT: %[[SMALL:.*]] = aievec.aie4.cmp %[[EXP]], %[[ONE]][pred = <lt>, signed = true] : vector<32xi32>, ui32
// CHECK-NEXT: %[[POW2:.*]] = aievec.aie4.sel %[[POW]], %[[TWO_31]], %[[SMALL]] : vector<32xi32>, ui32, vector<32xi32>
// CHECK-NEXT: %[[POWF:.*]] = vector.bitcast %[[POW2]] : vector<32xi32> to vector<32xf32>
// CHECK-NEXT: %[[SCALE:.*]] = aievec.aie4.conv_f32_i32 %[[POWF]] {isSigned = false} : vector<32xf32>, vector<32xi32>
// CHECK-NEXT: %[[KEEP:.*]] = arith.subi %[[ZERO]], %[[SCALE]] : vector<32xi32>
// CHECK-NEXT: %[[TBITS:.*]] = arith.andi %[[BITS]], %[[KEEP]] : vector<32xi32>
// CHECK-NEXT: %[[T:.*]] = vector.bitcast %[[TBITS]] : vector<32xi32> to vector<32xf32>
// CHECK-NEXT: %[[R:.*]] = aievec.aie4.conv_f32_i32 %[[T]] : vector<32xf32>, vector<32xi32>
// CHECK-NEXT: %[[CLIP:.*]] = aievec.aie4.cmp %[[R]], %[[INT_MIN_2]][pred = <lt>, signed = true] : vector<32xi32>, ui32
// CHECK-NEXT: %[[RES:.*]] = aievec.aie4.sel %[[R]], %[[INT_MIN]], %[[CLIP]] : vector<32xi32>, ui32, vector<32xi32>
// CHECK-NEXT: return %[[RES]]
func.func @fptosi(%a: vector<32xf32>) -> vector<32xi32> {
  %0 = arith.fptosi %a : vector<32xf32> to vector<32xi32>
  return %0 : vector<32xi32>
}

// -----

// The unsigned conversion ignores crSat.
// CHECK-LABEL: func.func @fptoui
// CHECK-NOT:  rounding
// CHECK:      aievec.aie4.conv_f32_i32 %{{.*}} {isSigned = false} : vector<32xf32>, vector<32xi32>
// CHECK:      %[[T:.*]] = vector.bitcast %{{.*}} : vector<32xi32> to vector<32xf32>
// CHECK-NEXT: %[[R:.*]] = aievec.aie4.conv_f32_i32 %[[T]] {isSigned = false} : vector<32xf32>, vector<32xi32>
// CHECK-NEXT: return %[[R]]
func.func @fptoui(%a: vector<32xf32>) -> vector<32xi32> {
  %0 = arith.fptoui %a : vector<32xf32> to vector<32xi32>
  return %0 : vector<32xi32>
}

// -----

// An integral input needs no clearing.
// CHECK-LABEL: func.func @integral_input
// CHECK: %[[RE:.*]] = math.roundeven
// CHECK-NEXT: %[[R0:.*]] = aievec.aie4.conv_f32_i32 %[[RE]] : vector<32xf32>, vector<32xi32>
// CHECK-NEXT: aievec.aie4.cmp %[[R0]]
// CHECK-NEXT: aievec.aie4.sel %[[R0]]
// CHECK: %[[RO:.*]] = math.round
// CHECK-NEXT: aievec.aie4.conv_f32_i32 %[[RO]] : vector<32xf32>, vector<32xi32>
// CHECK: %[[FL:.*]] = math.floor
// CHECK-NEXT: aievec.aie4.conv_f32_i32 %[[FL]] : vector<32xf32>, vector<32xi32>
// CHECK: %[[CE:.*]] = math.ceil
// CHECK-NEXT: aievec.aie4.conv_f32_i32 %[[CE]] {isSigned = false} : vector<32xf32>, vector<32xi32>
// CHECK: %[[TR:.*]] = math.trunc
// CHECK-NEXT: %[[R4:.*]] = aievec.aie4.conv_f32_i32 %[[TR]] {isSigned = false} : vector<32xf32>, vector<32xi32>
// CHECK-NOT: arith.andi
// CHECK: return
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

// -----

// So is the result of an int -> float conversion, which is scalarized first.
// CHECK-LABEL: func.func @integral_int_to_float
// CHECK-COUNT-32: arith.sitofp %{{.*}} : i32 to f32
// CHECK: %[[FA:.*]] = vector.from_elements
// CHECK-NEXT: %[[R0:.*]] = aievec.aie4.conv_f32_i32 %[[FA]] : vector<32xf32>, vector<32xi32>
// CHECK-NEXT: aievec.aie4.cmp %[[R0]]
// CHECK-COUNT-32: arith.uitofp %{{.*}} : i16 to f32
// CHECK: %[[FB:.*]] = vector.from_elements
// CHECK-NEXT: aievec.aie4.conv_f32_i32 %[[FB]] {isSigned = false} : vector<32xf32>, vector<32xi32>
// CHECK-NOT: arith.andi
// CHECK: return
func.func @integral_int_to_float(%a: vector<32xi32>, %b: vector<32xi16>) -> (vector<32xi32>, vector<32xi32>) {
  %fa = arith.sitofp %a : vector<32xi32> to vector<32xf32>
  %0 = arith.fptosi %fa : vector<32xf32> to vector<32xi32>
  %fb = arith.uitofp %b : vector<32xi16> to vector<32xf32>
  %1 = arith.fptoui %fb : vector<32xf32> to vector<32xi32>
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
