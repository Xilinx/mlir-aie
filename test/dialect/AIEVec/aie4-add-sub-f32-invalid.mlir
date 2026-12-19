// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt %s -split-input-file -verify-diagnostics

func.func @v16(%a: vector<16xf32>) -> vector<16xf32> {
  // expected-error @+1 {{operand #0 must be 32-bit float or fixed-length vector of 32-bit float values of length 32 of ranks 1, but got 'vector<16xf32>'}}
  %0 = aievec.aie4.add_f32 %a, %a : vector<16xf32>
  return %0 : vector<16xf32>
}

// -----

func.func @bf16(%a: bf16) -> bf16 {
  // expected-error @+1 {{operand #0 must be 32-bit float or fixed-length vector}}
  %0 = aievec.aie4.sub_f32 %a, %a : bf16
  return %0 : bf16
}

// -----

func.func @mixed(%a: f32, %v: vector<32xf32>) -> f32 {
  // expected-error @+1 {{all of {lhs, rhs, result} have same type}}
  %0 = "aievec.aie4.add_f32"(%a, %v) : (f32, vector<32xf32>) -> f32
  return %0 : f32
}
