//===- linear-approx-invalid.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -split-input-file -verify-diagnostics

func.func @tables_differ(%x: vector<16xbf16>, %ab: memref<256xf32>, %cd: memref<128xf32>) -> vector<16xf32> {
  // expected-error @+1 {{lut_ab and lut_cd must have the same type}}
  %0 = aievec.linear_approx %x, %ab, %cd {step_bits = -2 : i32, bias = 32 : i32} : vector<16xbf16>, memref<256xf32>, memref<128xf32> -> vector<16xf32>
  return %0 : vector<16xf32>
}

// -----

func.func @partial_segment(%x: vector<16xbf16>, %ab: memref<254xf32>, %cd: memref<254xf32>) -> vector<16xf32> {
  // expected-error @+1 {{tables must have a static, nonzero multiple of 4 words, four per segment}}
  %0 = aievec.linear_approx %x, %ab, %cd {step_bits = -2 : i32, bias = 32 : i32} : vector<16xbf16>, memref<254xf32>, memref<254xf32> -> vector<16xf32>
  return %0 : vector<16xf32>
}

// -----

func.func @dynamic_table(%x: vector<16xbf16>, %ab: memref<?xf32>, %cd: memref<?xf32>) -> vector<16xf32> {
  // expected-error @+1 {{tables must have a static, nonzero multiple of 4 words, four per segment}}
  %0 = aievec.linear_approx %x, %ab, %cd {step_bits = -2 : i32, bias = 32 : i32} : vector<16xbf16>, memref<?xf32>, memref<?xf32> -> vector<16xf32>
  return %0 : vector<16xf32>
}

// -----

func.func @bias_past_table(%x: vector<16xbf16>, %ab: memref<256xf32>, %cd: memref<256xf32>) -> vector<16xf32> {
  // expected-error @+1 {{bias must be a segment of the table, in [0, 64)}}
  %0 = aievec.linear_approx %x, %ab, %cd {step_bits = -2 : i32, bias = 64 : i32} : vector<16xbf16>, memref<256xf32>, memref<256xf32> -> vector<16xf32>
  return %0 : vector<16xf32>
}

// -----

func.func @wide_source(%x: vector<32xbf16>, %ab: memref<256xf32>, %cd: memref<256xf32>) -> vector<16xf32> {
  // expected-error @+1 {{operand #0 must be vector of bfloat16 type values of length 16}}
  %0 = aievec.linear_approx %x, %ab, %cd {step_bits = -2 : i32, bias = 32 : i32} : vector<32xbf16>, memref<256xf32>, memref<256xf32> -> vector<16xf32>
  return %0 : vector<16xf32>
}

// -----

func.func @strided_table(%x: vector<16xbf16>, %ab: memref<256xf32, strided<[2]>>, %cd: memref<256xf32, strided<[2]>>) -> vector<16xf32> {
  // expected-error @+1 {{tables must be contiguous}}
  %0 = aievec.linear_approx %x, %ab, %cd {step_bits = -2 : i32, bias = 32 : i32} : vector<16xbf16>, memref<256xf32, strided<[2]>>, memref<256xf32, strided<[2]>> -> vector<16xf32>
  return %0 : vector<16xf32>
}

// -----

func.func @dynamic_stride(%x: vector<16xbf16>, %ab: memref<256xf32, strided<[?]>>, %cd: memref<256xf32, strided<[?]>>) -> vector<16xf32> {
  // expected-error @+1 {{tables must be contiguous}}
  %0 = aievec.linear_approx %x, %ab, %cd {step_bits = -2 : i32, bias = 32 : i32} : vector<16xbf16>, memref<256xf32, strided<[?]>>, memref<256xf32, strided<[?]>> -> vector<16xf32>
  return %0 : vector<16xf32>
}

// -----

func.func @two_d_source(%x: vector<4x4xbf16>, %ab: memref<256xf32>, %cd: memref<256xf32>) -> vector<16xf32> {
  // expected-error @+1 {{source and result must be 1-D vectors}}
  %0 = aievec.linear_approx %x, %ab, %cd {step_bits = -2 : i32, bias = 32 : i32} : vector<4x4xbf16>, memref<256xf32>, memref<256xf32> -> vector<16xf32>
  return %0 : vector<16xf32>
}
