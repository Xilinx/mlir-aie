// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// AIE4 reductions, explicit and matched from vector.reduction, compile with
// Peano to the native reduce instructions.
// REQUIRES: peano_aie4
// RUN: rm -rf reduce_aie4_peano && mkdir -p reduce_aie4_peano
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie4" \
// RUN:   --convert-aievec-to-llvm="aie-target=aie4" --convert-to-llvm \
// RUN:   --reconcile-unrealized-casts \
// RUN:   | aie-translate --mlir-to-llvmir \
// RUN:   | %PEANO_INSTALL_DIR/bin/opt -S -O2 -mtriple=aie4 \
// RUN:   | %PEANO_INSTALL_DIR/bin/llc -O2 -mtriple=aie4 -mcpu=aie4b -filetype=obj -o reduce_aie4_peano/out.o
// RUN: %PEANO_INSTALL_DIR/bin/llvm-objdump -d --no-show-raw-insn reduce_aie4_peano/out.o | FileCheck %s

// CHECK-LABEL: <add_i32>:
// CHECK: vaddr r0, y2{{$}}
func.func @add_i32(%a: vector<32xi32>) -> i32 {
  %0 = aievec.aie4.reduce <add> %a : vector<32xi32> -> i32
  return %0 : i32
}

// CHECK-LABEL: <add_i32_seeded>:
// CHECK: vaddr r0, y2, r1
func.func @add_i32_seeded(%a: vector<32xi32>, %s: i32) -> i32 {
  %0 = aievec.aie4.reduce <add> %a, %s : vector<32xi32>, i32 -> i32
  return %0 : i32
}

// A zero seed is not dropped from a signed min: the seed applies as a scalar.
// CHECK-LABEL: <min_i32_zero_seed>:
// CHECK: vminr r0, y2{{$}}
// CHECK: min r0, r0, [[ZERO:r[0-9]+]]
func.func @min_i32_zero_seed(%a: vector<32xi32>) -> i32 {
  %c0 = arith.constant 0 : i32
  %0 = aievec.aie4.reduce <min> %a, %c0 : vector<32xi32>, i32 -> i32
  return %0 : i32
}

// CHECK-LABEL: <max_f32_seeded>:
// CHECK: vmaxr.f r0, y2, r1
func.func @max_f32_seeded(%a: vector<32xf32>, %s: f32) -> f32 {
  %0 = aievec.aie4.reduce <max> %a, %s : vector<32xf32>, f32 -> f32
  return %0 : f32
}

// CHECK-LABEL: <maxsi_i32_seeded>:
// CHECK: vmaxr r0, y2{{$}}
// CHECK: max r0, r0, r1
func.func @maxsi_i32_seeded(%a: vector<32xi32>, %s: i32) -> i32 {
  %0 = vector.reduction <maxsi>, %a, %s : vector<32xi32> into i32
  return %0 : i32
}

// CHECK-LABEL: <minimumf_f32>:
// CHECK: vminr.f r0, y2{{$}}
func.func @minimumf_f32(%a: vector<32xf32>) -> f32 {
  %0 = vector.reduction <minimumf>, %a : vector<32xf32> into f32
  return %0 : f32
}

// CHECK-LABEL: <add_f32_reassoc>:
// CHECK: vaddr.f r0, y2{{$}}
func.func @add_f32_reassoc(%a: vector<32xf32>) -> f32 {
  %0 = vector.reduction <add>, %a fastmath<reassoc> : vector<32xf32> into f32
  return %0 : f32
}

// bf16 widens with the native conversion and reduces in f32.
// CHECK-LABEL: <maximumf_bf16>:
// CHECK: vconv.fp32.bf16
// CHECK: vmaxr.f
// CHECK-NOT: jl
func.func @maximumf_bf16(%a: vector<32xbf16>) -> bf16 {
  %0 = vector.reduction <maximumf>, %a : vector<32xbf16> into bf16
  return %0 : bf16
}
