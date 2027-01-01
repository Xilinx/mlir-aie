// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt %s --canonicalize-vector-for-aievec="aie-target=aie4" --convert-vector-to-aievec="aie-target=aie4 aie4-flush-subnormals" | FileCheck %s
// RUN: aie-opt %s --canonicalize-vector-for-aievec="aie-target=aie4" --convert-vector-to-aievec="aie-target=aie4" | FileCheck %s --check-prefix=STRICT

// Only fastmath<afn> f32 1.0 / x, scalar or 1-D vector, uses the approximate
// INV instruction, and only with aie4-flush-subnormals, since INV flushes
// subnormals.
// Other divisions retain their existing lowering.

// STRICT-LABEL: @recip_afn
// STRICT: arith.divf %{{.*}}, %{{.*}} fastmath<afn> : f32
// STRICT-NOT: aievec.aie4.inv

// CHECK-LABEL: @recip_afn
// CHECK-SAME: (%[[X:.*]]: f32)
// CHECK-NEXT: %[[R:.*]] = aievec.aie4.inv %[[X]] : f32
// CHECK-NEXT: return %[[R]]
func.func @recip_afn(%x: f32) -> f32 {
  %one = arith.constant 1.0 : f32
  %0 = arith.divf %one, %x fastmath<afn> : f32
  return %0 : f32
}

// CHECK-LABEL: @recip_fast
// CHECK: aievec.aie4.inv
func.func @recip_fast(%x: f32) -> f32 {
  %one = arith.constant 1.0 : f32
  %0 = arith.divf %one, %x fastmath<fast> : f32
  return %0 : f32
}

// CHECK-LABEL: @recip_strict
// CHECK: arith.divf %{{.*}}, %{{.*}} : f32
// CHECK-NOT: aievec.aie4.inv
func.func @recip_strict(%x: f32) -> f32 {
  %one = arith.constant 1.0 : f32
  %0 = arith.divf %one, %x : f32
  return %0 : f32
}

// A directed rounding mode stays a real division.
// CHECK-LABEL: @recip_afn_upward
// CHECK: arith.divf %{{.*}}, %{{.*}} upward fastmath<afn> : f32
// CHECK-NOT: aievec.aie4.inv
func.func @recip_afn_upward(%x: f32) -> f32 {
  %one = arith.constant 1.0 : f32
  %0 = arith.divf %one, %x upward fastmath<afn> : f32
  return %0 : f32
}

// arcp alone does not grant approximation here.
// CHECK-LABEL: @recip_arcp
// CHECK: arith.divf %{{.*}}, %{{.*}} fastmath<arcp,contract> : f32
// CHECK-NOT: aievec.aie4.inv
func.func @recip_arcp(%x: f32) -> f32 {
  %one = arith.constant 1.0 : f32
  %0 = arith.divf %one, %x fastmath<arcp,contract> : f32
  return %0 : f32
}

// CHECK-LABEL: @div_afn_not_one
// CHECK: arith.divf %{{.*}}, %{{.*}} fastmath<afn> : f32
// CHECK-NOT: aievec.aie4.inv
func.func @div_afn_not_one(%x: f32) -> f32 {
  %two = arith.constant 2.0 : f32
  %0 = arith.divf %two, %x fastmath<afn> : f32
  return %0 : f32
}

// CHECK-LABEL: @div_afn_variable
// CHECK: arith.divf %{{.*}}, %{{.*}} fastmath<afn> : f32
func.func @div_afn_variable(%x: f32, %y: f32) -> f32 {
  %0 = arith.divf %y, %x fastmath<afn> : f32
  return %0 : f32
}

// A vector takes one INV a lane.
// STRICT-LABEL: @recip_afn_vector
// STRICT: arith.divf %{{.*}}, %{{.*}} fastmath<afn> : vector<32xf32>
// STRICT-NOT: aievec.aie4.inv

// CHECK-LABEL: @recip_afn_vector
// CHECK-SAME: (%[[X:.*]]: vector<32xf32>)
// CHECK: %[[X0:.*]] = vector.extract %[[X]][0] : f32 from vector<32xf32>
// CHECK-NEXT: %[[R0:.*]] = aievec.aie4.inv %[[X0]] : f32
// CHECK-COUNT-31: aievec.aie4.inv
// CHECK-NOT: aievec.aie4.inv
// CHECK: %[[R:.*]] = vector.from_elements %[[R0]], {{.*}} : vector<32xf32>
// CHECK-NOT: arith.divf
// CHECK: return %[[R]]
func.func @recip_afn_vector(%x: vector<32xf32>) -> vector<32xf32> {
  %one = arith.constant dense<1.0> : vector<32xf32>
  %0 = arith.divf %one, %x fastmath<afn> : vector<32xf32>
  return %0 : vector<32xf32>
}

// CHECK-LABEL: @recip_afn_v16
// CHECK-COUNT-16: aievec.aie4.inv
// CHECK-NOT: aievec.aie4.inv
// CHECK: vector.from_elements {{.*}} : vector<16xf32>
func.func @recip_afn_v16(%x: vector<16xf32>) -> vector<16xf32> {
  %one = arith.constant dense<1.0> : vector<16xf32>
  %0 = arith.divf %one, %x fastmath<afn> : vector<16xf32>
  return %0 : vector<16xf32>
}

// CHECK-LABEL: @recip_strict_vector
// CHECK: arith.divf %{{.*}}, %{{.*}} : vector<32xf32>
// CHECK-NOT: aievec.aie4.inv
func.func @recip_strict_vector(%x: vector<32xf32>) -> vector<32xf32> {
  %one = arith.constant dense<1.0> : vector<32xf32>
  %0 = arith.divf %one, %x : vector<32xf32>
  return %0 : vector<32xf32>
}

// CHECK-LABEL: @div_afn_vector_not_one
// CHECK: arith.divf %{{.*}}, %{{.*}} fastmath<afn> : vector<32xf32>
// CHECK-NOT: aievec.aie4.inv
func.func @div_afn_vector_not_one(%x: vector<32xf32>) -> vector<32xf32> {
  %two = arith.constant dense<2.0> : vector<32xf32>
  %0 = arith.divf %two, %x fastmath<afn> : vector<32xf32>
  return %0 : vector<32xf32>
}

// CHECK-LABEL: @recip_afn_vector_upward
// CHECK: arith.divf %{{.*}}, %{{.*}} upward fastmath<afn> : vector<32xf32>
// CHECK-NOT: aievec.aie4.inv
func.func @recip_afn_vector_upward(%x: vector<32xf32>) -> vector<32xf32> {
  %one = arith.constant dense<1.0> : vector<32xf32>
  %0 = arith.divf %one, %x upward fastmath<afn> : vector<32xf32>
  return %0 : vector<32xf32>
}

// Only 1-D vectors.
// CHECK-LABEL: @recip_afn_vector_2d
// CHECK: arith.divf %{{.*}}, %{{.*}} fastmath<afn> : vector<2x16xf32>
// CHECK-NOT: aievec.aie4.inv
func.func @recip_afn_vector_2d(%x: vector<2x16xf32>) -> vector<2x16xf32> {
  %one = arith.constant dense<1.0> : vector<2x16xf32>
  %0 = arith.divf %one, %x fastmath<afn> : vector<2x16xf32>
  return %0 : vector<2x16xf32>
}

// CHECK-LABEL: @recip_afn_bf16
// CHECK: arith.divf %{{.*}}, %{{.*}} fastmath<afn> : bf16
func.func @recip_afn_bf16(%x: bf16) -> bf16 {
  %one = arith.constant 1.0 : bf16
  %0 = arith.divf %one, %x fastmath<afn> : bf16
  return %0 : bf16
}
