// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// An explicit matmul or matrix_region in a scope with flat matrix-state ops
// would replace the matrix those ops use; the expansions reject it.
// RUN: aie-opt %s -split-input-file -convert-aievec-to-llvm="aie-target=aie4" -verify-diagnostics
// RUN: aie-opt %s -split-input-file -aievec-aie4-expand-matmul -aievec-aie4-expand-matrix-region -verify-diagnostics

func.func @matmul_between_commit_and_mmac(%chunk: vector<128xi8>, %x: vector<64xi8>, %a: vector<2x64xi8>, %bt: vector<64x64xi8>, %c: vector<2x64xi32>) -> (vector<64xi32>, vector<2x64xi32>) {
  %s = arith.constant 0 : i32
  aievec.aie4.stage int8 %chunk, %s {rhs_signed = true} : vector<128xi8>, i32
  aievec.aie4.commit int8 {rhs_signed = true}
  %b = vector.transpose %bt, [1, 0] : vector<64x64xi8> to vector<64x64xi8>
  // expected-error @+1 {{'aievec.aie4.matmul' op stages and commits its own B tile, which would replace the active matrix used by aievec.aie4.stage, commit or mmac_active operations in the same scope}}
  %r = aievec.aie4.matmul %a, %b, %c {lhs_signed = true, rhs_signed = true} : vector<2x64xi8>, vector<64x64xi8> into vector<2x64xi32>
  %y = aievec.aie4.mmac_active int8 %x {lhs_signed = true, rhs_signed = true} : vector<64xi8> -> vector<64xi32>
  return %y, %r : vector<64xi32>, vector<2x64xi32>
}

// -----

func.func @region_after_commit(%x: vector<64xi8>, %bt: vector<64x64xi8>) -> (vector<64xi32>, vector<64xi32>) {
  aievec.aie4.commit int8 {rhs_signed = true}
  %b = vector.transpose %bt, [1, 0] : vector<64x64xi8> to vector<64x64xi8>
  // expected-error @+1 {{'aievec.aie4.matrix_region' op stages and commits its own B tile}}
  %r = aievec.aie4.matrix_region int8 %b : vector<64x64xi8> -> vector<64xi32> attributes {rhs_signed = true} {
    %m = aievec.aie4.mmac int8 %x {lhs_signed = true, rhs_signed = true} : vector<64xi8> -> vector<64xi32>
    aievec.aie4.matrix_yield %m : vector<64xi32>
  }
  %y = aievec.aie4.mmac_active int8 %x {lhs_signed = true, rhs_signed = true} : vector<64xi8> -> vector<64xi32>
  return %y, %r : vector<64xi32>, vector<64xi32>
}
