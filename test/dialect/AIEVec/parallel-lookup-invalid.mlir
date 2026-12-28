//===- parallel-lookup-invalid.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -split-input-file -verify-diagnostics

func.func @tables_differ(%x: vector<16xbf16>, %ab: memref<512xbf16>, %cd: memref<256xbf16>) -> vector<16xbf16> {
  // expected-error @+1 {{lut_ab and lut_cd must have the same type}}
  %0 = aievec.parallel_lookup %x, %ab, %cd {fixed_bits = 8 : i32, step_bits = 8 : i32} : vector<16xbf16>, memref<512xbf16>, memref<256xbf16> -> vector<16xbf16>
  return %0 : vector<16xbf16>
}

// -----

func.func @not_a_power_of_two(%x: vector<16xbf16>, %ab: memref<96xbf16>, %cd: memref<96xbf16>) -> vector<16xbf16> {
  // expected-error @+1 {{tables must have a static number of elements that is twice a power of two, at least 32}}
  %0 = aievec.parallel_lookup %x, %ab, %cd {fixed_bits = 8 : i32, step_bits = 8 : i32} : vector<16xbf16>, memref<96xbf16>, memref<96xbf16> -> vector<16xbf16>
  return %0 : vector<16xbf16>
}

// -----

func.func @dynamic_table(%x: vector<16xbf16>, %ab: memref<?xbf16>, %cd: memref<?xbf16>) -> vector<16xbf16> {
  // expected-error @+1 {{tables must have a static number of elements that is twice a power of two, at least 32}}
  %0 = aievec.parallel_lookup %x, %ab, %cd {fixed_bits = 8 : i32, step_bits = 8 : i32} : vector<16xbf16>, memref<?xbf16>, memref<?xbf16> -> vector<16xbf16>
  return %0 : vector<16xbf16>
}

// -----

func.func @strided_table(%x: vector<16xbf16>, %ab: memref<512xbf16, strided<[2]>>, %cd: memref<512xbf16, strided<[2]>>) -> vector<16xbf16> {
  // expected-error @+1 {{tables must be contiguous}}
  %0 = aievec.parallel_lookup %x, %ab, %cd {fixed_bits = 8 : i32, step_bits = 8 : i32} : vector<16xbf16>, memref<512xbf16, strided<[2]>>, memref<512xbf16, strided<[2]>> -> vector<16xbf16>
  return %0 : vector<16xbf16>
}

// -----

func.func @step_past_index(%x: vector<16xbf16>, %ab: memref<512xbf16>, %cd: memref<512xbf16>) -> vector<16xbf16> {
  // expected-error @+1 {{step_bits must be in [0, 16)}}
  %0 = aievec.parallel_lookup %x, %ab, %cd {fixed_bits = 8 : i32, step_bits = 16 : i32} : vector<16xbf16>, memref<512xbf16>, memref<512xbf16> -> vector<16xbf16>
  return %0 : vector<16xbf16>
}

// -----

func.func @wide_source(%x: vector<32xbf16>, %ab: memref<512xbf16>, %cd: memref<512xbf16>) -> vector<16xbf16> {
  // expected-error @+1 {{operand #0 must be vector of bfloat16 type or 16-bit signless integer or 8-bit signless integer values of length 16}}
  %0 = aievec.parallel_lookup %x, %ab, %cd {fixed_bits = 8 : i32, step_bits = 8 : i32} : vector<32xbf16>, memref<512xbf16>, memref<512xbf16> -> vector<16xbf16>
  return %0 : vector<16xbf16>
}

// -----

func.func @two_d_source(%x: vector<4x4xbf16>, %ab: memref<512xbf16>, %cd: memref<512xbf16>) -> vector<16xbf16> {
  // expected-error @+1 {{source and result must be 1-D vectors}}
  %0 = aievec.parallel_lookup %x, %ab, %cd {fixed_bits = 8 : i32, step_bits = 8 : i32} : vector<4x4xbf16>, memref<512xbf16>, memref<512xbf16> -> vector<16xbf16>
  return %0 : vector<16xbf16>
}

// -----

func.func @two_d_result(%x: vector<16xbf16>, %ab: memref<512xbf16>, %cd: memref<512xbf16>) -> vector<4x4xbf16> {
  // expected-error @+1 {{source and result must be 1-D vectors}}
  %0 = aievec.parallel_lookup %x, %ab, %cd {fixed_bits = 8 : i32, step_bits = 8 : i32} : vector<16xbf16>, memref<512xbf16>, memref<512xbf16> -> vector<4x4xbf16>
  return %0 : vector<4x4xbf16>
}

// -----

func.func @index_with_fixed_bits(%i: vector<16xi16>, %ab: memref<512xbf16>, %cd: memref<512xbf16>) -> vector<16xbf16> {
  // expected-error @+1 {{an integer source takes fixed_bits 0}}
  %0 = aievec.parallel_lookup %i, %ab, %cd {fixed_bits = 8 : i32, step_bits = 0 : i32} : vector<16xi16>, memref<512xbf16>, memref<512xbf16> -> vector<16xbf16>
  return %0 : vector<16xbf16>
}

// -----

func.func @i32_source(%i: vector<16xi32>, %ab: memref<512xbf16>, %cd: memref<512xbf16>) -> vector<16xbf16> {
  // expected-error @+1 {{operand #0 must be vector of bfloat16 type or 16-bit signless integer or 8-bit signless integer values of length 16}}
  %0 = aievec.parallel_lookup %i, %ab, %cd {fixed_bits = 0 : i32, step_bits = 0 : i32} : vector<16xi32>, memref<512xbf16>, memref<512xbf16> -> vector<16xbf16>
  return %0 : vector<16xbf16>
}

// -----

func.func @u8_bf16_table(%i: vector<16xi8>, %ab: memref<512xbf16>, %cd: memref<512xbf16>) -> vector<16xbf16> {
  // expected-error @+1 {{an i8 source takes i32 tables and result, the others bf16}}
  %0 = aievec.parallel_lookup %i, %ab, %cd {fixed_bits = 0 : i32, step_bits = 0 : i32} : vector<16xi8>, memref<512xbf16>, memref<512xbf16> -> vector<16xbf16>
  return %0 : vector<16xbf16>
}

// -----

func.func @bf16_i32_table(%x: vector<16xbf16>, %ab: memref<512xi32>, %cd: memref<512xi32>) -> vector<16xi32> {
  // expected-error @+1 {{an i8 source takes i32 tables and result, the others bf16}}
  %0 = aievec.parallel_lookup %x, %ab, %cd {fixed_bits = 8 : i32, step_bits = 0 : i32} : vector<16xbf16>, memref<512xi32>, memref<512xi32> -> vector<16xi32>
  return %0 : vector<16xi32>
}

// -----

func.func @u8_short_table(%i: vector<16xi8>, %ab: memref<8xi32>, %cd: memref<8xi32>) -> vector<16xi32> {
  // expected-error @+1 {{tables must have a static number of elements that is twice a power of two, at least 16}}
  %0 = aievec.parallel_lookup %i, %ab, %cd {fixed_bits = 0 : i32, step_bits = 0 : i32} : vector<16xi8>, memref<8xi32>, memref<8xi32> -> vector<16xi32>
  return %0 : vector<16xi32>
}
