// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// A matmul in a scope with flat matrix-state ops could replace the matrix
// they use and is rejected; a matrix_region there must pass the staging
// check and is never allowed next to raw matrix-state intrinsics (XLLVM
// ops or calls to their LLVM intrinsics).
// RUN: aie-opt %s -split-input-file -convert-aievec-to-llvm="aie-target=aie4" -verify-diagnostics
// RUN: aie-opt %s -split-input-file -aievec-aie4-expand-matmul -aievec-aie4-expand-matrix-region -verify-diagnostics

func.func @matmul_between_commit_and_mmac(%chunk: vector<128xi8>, %x: vector<64xi8>, %a: vector<2x64xi8>, %bt: vector<64x64xi8>, %c: vector<2x64xi32>) -> (vector<64xi32>, vector<2x64xi32>) {
  %s = arith.constant 0 : i32
  aievec.aie4.stage int8 %chunk, %s {rhs_signed = true} : vector<128xi8>, i32
  aievec.aie4.commit int8 {rhs_signed = true}
  %b = vector.transpose %bt, [1, 0] : vector<64x64xi8> to vector<64x64xi8>
  // expected-error @+1 {{'aievec.aie4.matmul' op stages and commits its own B tile, which would replace the active matrix used by flat staging, commit or mmac_active operations in the same scope; use aievec.aie4.matrix_region there}}
  %r = aievec.aie4.matmul %a, %b, %c {lhs_signed = true, rhs_signed = true} : vector<2x64xi8>, vector<64x64xi8> into vector<2x64xi32>
  %y = aievec.aie4.mmac_active int8 %x {lhs_signed = true, rhs_signed = true} : vector<64xi8> -> vector<64xi32>
  return %y, %r : vector<64xi32>, vector<2x64xi32>
}

// -----

// A matmul in a core with stream staging: the scope is the core.
aie.device(npu3) {
  %t0 = aie.tile(0, 2)
  %core0 = aie.core(%t0) {
    %p = arith.constant 0 : i32
    %a = arith.constant dense<1> : vector<2x64xi8>
    %b = arith.constant dense<2> : vector<64x64xi8>
    %c = arith.constant dense<0> : vector<2x64xi32>
    aievec.aie4.stage_stream int8 %p, %p {rhs_signed = true} : i32, i32
    // expected-error @+1 {{'aievec.aie4.matmul' op stages and commits its own B tile}}
    %r = aievec.aie4.matmul %a, %b, %c {lhs_signed = true, rhs_signed = true} : vector<2x64xi8>, vector<64x64xi8> into vector<2x64xi32>
    aie.end
  }
}

// -----

// The region's scope is checked: the flat commit reads unwritten staging.
func.func @region_and_unprimed_commit(%x: vector<64xi8>, %bt: vector<64x64xi8>) -> (vector<64xi32>, vector<64xi32>) {
  // expected-error @+1 {{'aievec.aie4.commit' reads staging slot 0, which may be unwritten or clobbered on some path}}
  aievec.aie4.commit int8 {rhs_signed = true}
  %b = vector.transpose %bt, [1, 0] : vector<64x64xi8> to vector<64x64xi8>
  %r = aievec.aie4.matrix_region int8 %b : vector<64x64xi8> -> vector<64xi32> attributes {rhs_signed = true} {
    %m = aievec.aie4.mmac int8 %x {lhs_signed = true, rhs_signed = true} : vector<64xi8> -> vector<64xi32>
    aievec.aie4.matrix_yield %m : vector<64xi32>
  }
  %y = aievec.aie4.mmac_active int8 %x {lhs_signed = true, rhs_signed = true} : vector<64xi8> -> vector<64xi32>
  return %y, %r : vector<64xi32>, vector<64xi32>
}

// -----

// A region would overwrite a primed tile before the commit that expects it.
func.func @region_over_primed_tile(%chunk: vector<128xi8>, %x: vector<64xi8>, %bt: vector<64x64xi8>) -> vector<64xi32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c32 = arith.constant 32 : i32
  scf.for %slot = %c0 to %c32 step %c1 : i32 {
    // expected-note @+1 {{written here}}
    aievec.aie4.stage int8 %chunk, %slot {rhs_signed = true} : vector<128xi8>, i32
  }
  %b = vector.transpose %bt, [1, 0] : vector<64x64xi8> to vector<64x64xi8>
  // expected-error @+1 {{'aievec.aie4.matrix_region' stages its own tile over staging slot 0, which holds a flat staging write that no commit has read}}
  aievec.aie4.matrix_region int8 %b : vector<64x64xi8> attributes {rhs_signed = true} {
    aievec.aie4.matrix_yield
  }
  aievec.aie4.commit int8 {rhs_signed = true}
  %y = aievec.aie4.mmac_active int8 %x {lhs_signed = true, rhs_signed = true} : vector<64xi8> -> vector<64xi32>
  return %y : vector<64xi32>
}

// -----

func.func @region_next_to_xllvm(%x: vector<64xi8>, %acc: vector<64xi32>, %bt: vector<64x64xi8>) -> vector<64xi32> {
  // expected-note @+1 {{raw matrix-state intrinsic here}}
  "xllvm.intr.aie4.staging.to.matrix.I32768"() : () -> ()
  %b = vector.transpose %bt, [1, 0] : vector<64x64xi8> to vector<64x64xi8>
  // expected-error @+1 {{'aievec.aie4.matrix_region' op stages and commits its own B tile next to raw staging, commit or MMAC intrinsics, whose matrix state is not checked}}
  %r = aievec.aie4.matrix_region int8 %b : vector<64x64xi8> -> vector<64xi32> attributes {rhs_signed = true} {
    %m = aievec.aie4.mmac int8 %x {lhs_signed = true, rhs_signed = true} : vector<64xi8> -> vector<64xi32>
    aievec.aie4.matrix_yield %m : vector<64xi32>
  }
  return %r : vector<64xi32>
}

// -----

// Flat state reached through calls: an explicit matmul or matrix_region
// between the call that commits and the one that reads is rejected.
aie.device(npu3) {
  %t = aie.tile(0, 2)
  func.func @load_b() {
    aievec.aie4.commit int8 {rhs_signed = true}
    return
  }
  func.func @row(%x: vector<64xi8>) -> vector<64xi32> {
    %y = aievec.aie4.mmac_active int8 %x {lhs_signed = true, rhs_signed = true} : vector<64xi8> -> vector<64xi32>
    return %y : vector<64xi32>
  }
  func.func private @sink(vector<64xi32>, vector<64xi32>)
  %core = aie.core(%t) {
    %x = arith.constant dense<2> : vector<64xi8>
    %bt = arith.constant dense<1> : vector<64x64xi8>
    // expected-note @+1 {{call here}}
    func.call @load_b() : () -> ()
    %b = vector.transpose %bt, [1, 0] : vector<64x64xi8> to vector<64x64xi8>
    // expected-error @+1 {{'aievec.aie4.matrix_region' op stages and commits its own B tile next to a call to a function that uses flat matrix state, which is not checked across calls}}
    %r = aievec.aie4.matrix_region int8 %b : vector<64x64xi8> -> vector<64xi32> attributes {rhs_signed = true} {
      %m = aievec.aie4.mmac int8 %x {lhs_signed = true, rhs_signed = true} : vector<64xi8> -> vector<64xi32>
      aievec.aie4.matrix_yield %m : vector<64xi32>
    }
    %y = func.call @row(%x) : (vector<64xi8>) -> vector<64xi32>
    func.call @sink(%r, %y) : (vector<64xi32>, vector<64xi32>) -> ()
    aie.end
  }
}

// -----

func.func @commit_b() {
  aievec.aie4.commit int8 {rhs_signed = true}
  return
}
func.func @matmul_after_call(%a: vector<2x64xi8>, %b: vector<64x64xi8>, %c: vector<2x64xi32>) -> vector<2x64xi32> {
  // expected-note @+1 {{call to a function that uses flat matrix state}}
  func.call @commit_b() : () -> ()
  // expected-error @+1 {{'aievec.aie4.matmul' op stages and commits its own B tile}}
  %r = aievec.aie4.matmul %a, %b, %c {lhs_signed = true, rhs_signed = true} : vector<2x64xi8>, vector<64x64xi8> into vector<2x64xi32>
  return %r : vector<2x64xi32>
}

// -----

// Calls to the LLVM matrix intrinsics are raw matrix state like XLLVM ops.
func.func @matmul_next_to_intrinsic_mmac(%acc: vector<64xi32>, %row: vector<64xi8>, %a: vector<2x64xi8>, %b: vector<64x64xi8>, %c: vector<2x64xi32>) -> (vector<2x64xi32>, vector<64xi32>) {
  // expected-error @+1 {{'aievec.aie4.matmul' op stages and commits its own B tile}}
  %r = aievec.aie4.matmul %a, %b, %c {lhs_signed = true, rhs_signed = true} : vector<2x64xi8>, vector<64x64xi8> into vector<2x64xi32>
  %s = arith.constant 0 : i32
  %m = llvm.call_intrinsic "llvm.aie4.I512.ACC2048.mmac"(%acc, %row, %s) : (vector<64xi32>, vector<64xi8>, i32) -> vector<64xi32>
  return %r, %m : vector<2x64xi32>, vector<64xi32>
}

// -----

func.func private @llvm.aie4.insert.staging.int.I1024(vector<128xi8>, i32, i32)
func.func @region_next_to_declared_insert(%chunk: vector<128xi8>, %x: vector<64xi8>, %bt: vector<64x64xi8>) -> vector<64xi32> {
  %s = arith.constant 0 : i32
  // expected-note @+1 {{raw matrix-state intrinsic here}}
  func.call @llvm.aie4.insert.staging.int.I1024(%chunk, %s, %s) : (vector<128xi8>, i32, i32) -> ()
  %b = vector.transpose %bt, [1, 0] : vector<64x64xi8> to vector<64x64xi8>
  // expected-error @+1 {{'aievec.aie4.matrix_region' op stages and commits its own B tile next to raw staging, commit or MMAC intrinsics}}
  %r = aievec.aie4.matrix_region int8 %b : vector<64x64xi8> -> vector<64xi32> attributes {rhs_signed = true} {
    %m = aievec.aie4.mmac int8 %x {lhs_signed = true, rhs_signed = true} : vector<64xi8> -> vector<64xi32>
    aievec.aie4.matrix_yield %m : vector<64xi32>
  }
  return %r : vector<64xi32>
}
