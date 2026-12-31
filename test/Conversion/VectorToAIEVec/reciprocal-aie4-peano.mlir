// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// afn reciprocals (scalar or vector), arcp+afn vector divisions and afn rsqrt
// compile with Peano
// to the scalar INV and INVSQRT instructions. Strict divisions keep a real
// division, which Peano calls __divsf3 for.
// REQUIRES: peano
// RUN: rm -rf reciprocal_aie4_peano && mkdir -p reciprocal_aie4_peano
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie4 aie4-flush-subnormals" \
// RUN:   --convert-aievec-to-llvm="aie-target=aie4 aie4-flush-subnormals" --convert-to-llvm \
// RUN:   --reconcile-unrealized-casts \
// RUN:   | aie-translate --mlir-to-llvmir \
// RUN:   | %PEANO_INSTALL_DIR/bin/opt -S -O2 -mtriple=aie4 \
// RUN:   | %PEANO_INSTALL_DIR/bin/llc -O2 -mtriple=aie4 -mcpu=aie4b -filetype=obj -o reciprocal_aie4_peano/out.o
// RUN: %PEANO_INSTALL_DIR/bin/llvm-objdump -dr --no-show-raw-insn reciprocal_aie4_peano/out.o | FileCheck %s

// The helper bodies come first: a real division, and a * INV(b) for
// arcp+afn.
// CHECK-LABEL: <__aie4_scalar_fdiv>:
// CHECK-NOT: inv
// CHECK: R_AIE{{.*}}__divsf3
// CHECK-LABEL: <__aie4_scalar_fdiv_inv>:
// CHECK: inv r{{[0-9]+}}, r{{[0-9]+}}
// CHECK: mul.f

// CHECK-LABEL: <recip_afn>:
// CHECK-NOT: R_AIE
// CHECK: inv r{{[0-9]+}}, r{{[0-9]+}}
func.func @recip_afn(%x: f32) -> f32 {
  %one = arith.constant 1.0 : f32
  %0 = arith.divf %one, %x fastmath<afn> : f32
  return %0 : f32
}

// A vector reciprocal is one INV a lane, in line: no helper call.
// CHECK-LABEL: <recip_v4_afn>:
// CHECK-NOT: R_AIE
// CHECK-COUNT-4: inv r{{[0-9]+}}, r{{[0-9]+}}
// CHECK-NOT: R_AIE
func.func @recip_v4_afn(%x: vector<4xf32>) -> vector<4xf32> {
  %one = arith.constant dense<1.0> : vector<4xf32>
  %0 = arith.divf %one, %x fastmath<afn> : vector<4xf32>
  return %0 : vector<4xf32>
}

// CHECK-LABEL: <recip_strict>:
// CHECK-NOT: inv
// CHECK: R_AIE{{.*}}__divsf3
func.func @recip_strict(%x: f32) -> f32 {
  %one = arith.constant 1.0 : f32
  %0 = arith.divf %one, %x : f32
  return %0 : f32
}

// CHECK-LABEL: <div_v4_arcp_afn>:
// CHECK-COUNT-4: R_AIE{{.*}}__aie4_scalar_fdiv_inv
func.func @div_v4_arcp_afn(%a: vector<4xf32>, %b: vector<4xf32>) -> vector<4xf32> {
  %0 = arith.divf %a, %b fastmath<arcp,afn> : vector<4xf32>
  return %0 : vector<4xf32>
}

// CHECK-LABEL: <div_v4_strict>:
// CHECK-COUNT-4: R_AIE{{.*}}__aie4_scalar_fdiv{{$}}
func.func @div_v4_strict(%a: vector<4xf32>, %b: vector<4xf32>) -> vector<4xf32> {
  %0 = arith.divf %a, %b : vector<4xf32>
  return %0 : vector<4xf32>
}

// CHECK-LABEL: <rsqrt_f32>:
// CHECK: invsqrt r{{[0-9]+}}, r{{[0-9]+}}
func.func @rsqrt_f32(%a: f32) -> f32 {
  %0 = math.rsqrt %a fastmath<afn> : f32
  return %0 : f32
}

// CHECK-LABEL: <rsqrt_v4f32>:
// CHECK-COUNT-4: invsqrt r{{[0-9]+}}, r{{[0-9]+}}
// CHECK-NOT: invsqrt
func.func @rsqrt_v4f32(%a: vector<4xf32>) -> vector<4xf32> {
  %0 = math.rsqrt %a fastmath<fast> : vector<4xf32>
  return %0 : vector<4xf32>
}
