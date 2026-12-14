//===- concat-rank.mlir ----------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -verify-diagnostics

func.func @concat_rank2(%a: vector<2x8xi32>, %b: vector<2x8xi32>) -> vector<4x8xi32> {
  // expected-error@+2 {{sources must be rank-1 vectors, but one is 'vector<2x8xi32>'}}
  // expected-error@+1 {{failed to infer returned types}}
  %0 = aievec.concat %a, %b : vector<2x8xi32>, vector<4x8xi32>
  return %0 : vector<4x8xi32>
}
