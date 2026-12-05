// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// A matmul stages and commits its own B tile, so in a scope already using
// flat matrix state (AIEVec or XLLVM) a contraction stays generic.
// RUN: aie-opt %s -split-input-file --convert-vector-to-aievec="aie-target=aie4" | FileCheck %s
// RUN: aie-opt %s -split-input-file --lower-vector-to-aievec="aie-target=aie4" | FileCheck %s

// CHECK-LABEL: func.func @flat_commit_then_contract(
// CHECK: aievec.aie4.commit int8
// CHECK-NOT: aievec.aie4.matmul
// CHECK: vector.contract
// CHECK-NOT: aievec.aie4.matmul
// CHECK: aievec.aie4.mmac_active int8
func.func @flat_commit_then_contract(%chunk: vector<128xi8>, %x: vector<64xi8>, %a: vector<2x64xi8>, %bt: vector<64x64xi8>, %c: vector<2x64xi32>) -> (vector<64xi32>, vector<2x64xi32>) {
  %s = arith.constant 0 : i32
  aievec.aie4.stage int8 %chunk, %s {rhs_signed = true} : vector<128xi8>, i32
  aievec.aie4.commit int8 {rhs_signed = true}
  %ae = arith.extsi %a : vector<2x64xi8> to vector<2x64xi32>
  %be = arith.extsi %bt : vector<64x64xi8> to vector<64x64xi32>
  %r = vector.contract {indexing_maps = [affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (n, k)>, affine_map<(m, n, k) -> (m, n)>], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %ae, %be, %c : vector<2x64xi32>, vector<64x64xi32> into vector<2x64xi32>
  %y = aievec.aie4.mmac_active int8 %x {lhs_signed = true, rhs_signed = true} : vector<64xi8> -> vector<64xi32>
  return %y, %r : vector<64xi32>, vector<2x64xi32>
}

// -----

// A raw XLLVM MMAC reads the committed matrix too, anywhere in the function.
// CHECK-LABEL: func.func @xllvm_mmac_elsewhere(
// CHECK-NOT: aievec.aie4.matmul
// CHECK: vector.contract
func.func @xllvm_mmac_elsewhere(%cond: i1, %x: vector<64xi8>, %acc: vector<64xi32>, %a: vector<2x64xi8>, %b: vector<64x64xi8>, %c: vector<2x64xi32>) -> vector<2x64xi32> {
  scf.if %cond {
    %y = "xllvm.intr.aie4.I512.ACC2048.mmac"(%acc, %x) {bmode = 1 : i32, xSign = 1 : i32, zSign = 1 : i32} : (vector<64xi32>, vector<64xi8>) -> vector<64xi32>
  }
  %ae = arith.extsi %a : vector<2x64xi8> to vector<2x64xi32>
  %be = arith.extsi %b : vector<64x64xi8> to vector<64x64xi32>
  %r = vector.contract {indexing_maps = [affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (k, n)>, affine_map<(m, n, k) -> (m, n)>], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %ae, %be, %c : vector<2x64xi32>, vector<64x64xi32> into vector<2x64xi32>
  return %r : vector<2x64xi32>
}

// -----

// Flat ops in another function do not matter: the scope is the function.
// CHECK-LABEL: func.func @flat_elsewhere(
// CHECK: aievec.aie4.commit
// CHECK-LABEL: func.func @contract_alone(
// CHECK: aievec.aie4.matmul
// CHECK-NOT: vector.contract
func.func @flat_elsewhere() {
  aievec.aie4.commit int8 {rhs_signed = true}
  return
}
func.func @contract_alone(%a: vector<2x64xi8>, %b: vector<64x64xi8>, %c: vector<2x64xi32>) -> vector<2x64xi32> {
  %ae = arith.extsi %a : vector<2x64xi8> to vector<2x64xi32>
  %be = arith.extsi %b : vector<64x64xi8> to vector<64x64xi32>
  %r = vector.contract {indexing_maps = [affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (k, n)>, affine_map<(m, n, k) -> (m, n)>], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %ae, %be, %c : vector<2x64xi32>, vector<64x64xi32> into vector<2x64xi32>
  return %r : vector<2x64xi32>
}

// -----

// A matrix_region alone is not flat state: the contraction next to it
// converts, since each stages its own tile before use.
// CHECK-LABEL: func.func @region_then_contract(
// CHECK: aievec.aie4.matrix_region
// CHECK: aievec.aie4.matmul
func.func @region_then_contract(%x: vector<64xi8>, %b: vector<64x64xi8>, %a: vector<2x64xi8>, %c: vector<2x64xi32>) -> (vector<64xi32>, vector<2x64xi32>) {
  %y = aievec.aie4.matrix_region int8 %b : vector<64x64xi8> -> vector<64xi32> attributes {rhs_signed = true} {
    %m = aievec.aie4.mmac int8 %x {lhs_signed = true, rhs_signed = true} : vector<64xi8> -> vector<64xi32>
    aievec.aie4.matrix_yield %m : vector<64xi32>
  }
  %ae = arith.extsi %a : vector<2x64xi8> to vector<2x64xi32>
  %be = arith.extsi %b : vector<64x64xi8> to vector<64x64xi32>
  %r = vector.contract {indexing_maps = [affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (k, n)>, affine_map<(m, n, k) -> (m, n)>], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %ae, %be, %c : vector<2x64xi32>, vector<64x64xi32> into vector<2x64xi32>
  return %y, %r : vector<64xi32>, vector<2x64xi32>
}
