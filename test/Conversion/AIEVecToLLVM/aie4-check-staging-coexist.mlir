// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: not aie-opt %s -split-input-file -aievec-aie4-check-staging 2>&1 | FileCheck %s --check-prefix=ERROR
// RUN: aie-opt %s -split-input-file -aievec-aie4-check-staging="strict=false" 2>&1 | FileCheck %s --check-prefix=WARN --implicit-check-not=error:

// A matmul must not share an execution scope with flat ops.

// WARN: warning: 'aievec.aie4.matmul' must not share an execution scope with flat matrix-state operations
// WARN-NOT: error:
func.func @matmul_with_stage(%chunk: vector<64xbf16>, %s: i32, %a: vector<2x32xbf16>, %b: vector<32x64xbf16>, %c: vector<2x64xf32>) -> vector<2x64xf32> {
  aievec.aie4.stage bf16 %chunk, %s : vector<64xbf16>, i32
  // ERROR: error: 'aievec.aie4.matmul' must not share an execution scope with flat matrix-state operations; a moved matmul could replace a primed or committed tile. Use 'aievec.aie4.matrix_region' here
  // ERROR: note: flat matrix-state operation here
  %r = aievec.aie4.matmul %a, %b, %c : vector<2x32xbf16>, vector<32x64xbf16> into vector<2x64xf32>
  return %r : vector<2x64xf32>
}

// -----

// Different cores are different scopes.
aie.device(npu3) {
  %t0 = aie.tile(0, 2)
  %t1 = aie.tile(0, 3)
  %core0 = aie.core(%t0) {
    %a = arith.constant dense<0.0> : vector<2x32xbf16>
    %b = arith.constant dense<0.0> : vector<32x64xbf16>
    %c = arith.constant dense<0.0> : vector<2x64xf32>
    %r = aievec.aie4.matmul %a, %b, %c : vector<2x32xbf16>, vector<32x64xbf16> into vector<2x64xf32>
    aie.end
  }
  %core1 = aie.core(%t1) {
    %p = arith.constant 0 : i32
    aievec.aie4.stage_stream bf16 %p, %p : i32, i32
    aie.end
  }
}

// -----

// A helper function called from a core is its own scope.
aie.device(npu3) {
  func.func @helper(%a: vector<2x32xbf16>, %b: vector<32x64xbf16>, %c: vector<2x64xf32>) -> vector<2x64xf32> {
    %r = aievec.aie4.matmul %a, %b, %c : vector<2x32xbf16>, vector<32x64xbf16> into vector<2x64xf32>
    return %r : vector<2x64xf32>
  }
  %t0 = aie.tile(0, 2)
  %core0 = aie.core(%t0) {
    %p = arith.constant 0 : i32
    %a = arith.constant dense<0.0> : vector<2x32xbf16>
    %b = arith.constant dense<0.0> : vector<32x64xbf16>
    %c = arith.constant dense<0.0> : vector<2x64xf32>
    aievec.aie4.stage_stream bf16 %p, %p : i32, i32
    %r = func.call @helper(%a, %b, %c) : (vector<2x32xbf16>, vector<32x64xbf16>, vector<2x64xf32>) -> vector<2x64xf32>
    aie.end
  }
}

// -----

// A raw XLLVM MMAC is flat matrix state too.
// WARN: warning: 'aievec.aie4.matmul' must not share an execution scope with flat matrix-state operations
func.func @matmul_with_raw_mmac(%a: vector<2x32xbf16>, %b: vector<32x64xbf16>, %c: vector<2x64xf32>, %row: vector<32xbf16>, %acc: vector<64xf32>) -> (vector<2x64xf32>, vector<64xf32>) {
  // ERROR: error: 'aievec.aie4.matmul' must not share an execution scope with flat matrix-state operations
  %r = aievec.aie4.matmul %a, %b, %c : vector<2x32xbf16>, vector<32x64xbf16> into vector<2x64xf32>
  // ERROR: note: flat matrix-state operation here
  %x = "xllvm.intr.aie4.bf16.I512.ACC2048.mmac"(%acc, %row) : (vector<64xf32>, vector<32xbf16>) -> vector<64xf32>
  return %r, %x : vector<2x64xf32>, vector<64xf32>
}

// -----

// A matrix_region next to XLLVM matrix-state ops is rejected: they are not
// analysed.
// WARN: warning: 'aievec.aie4.matrix_region' must not share an execution scope with raw staging, commit or MMAC intrinsics
func.func @region_with_raw_commit(%b: vector<32x64xbf16>) {
  "xllvm.intr.aie4.staging.to.matrix.I32768"() : () -> ()
  // ERROR: error: 'aievec.aie4.matrix_region' must not share an execution scope with raw staging, commit or MMAC intrinsics, whose matrix state is not checked
  // ERROR: note: flat matrix-state operation here
  aievec.aie4.matrix_region bf16 %b : vector<32x64xbf16> {
    aievec.aie4.matrix_yield
  }
  return
}

// -----

// So is a matrix_region next to a call to an LLVM matrix intrinsic.
// WARN: warning: 'aievec.aie4.matrix_region' must not share an execution scope with raw staging, commit or MMAC intrinsics
func.func @region_with_intrinsic_commit(%b: vector<32x64xbf16>) {
  llvm.call_intrinsic "llvm.aie4.staging.to.matrix.I32768"() : () -> ()
  // ERROR: error: 'aievec.aie4.matrix_region' must not share an execution scope with raw staging, commit or MMAC intrinsics
  // ERROR: note: flat matrix-state operation here
  aievec.aie4.matrix_region bf16 %b : vector<32x64xbf16> {
    aievec.aie4.matrix_yield
  }
  return
}

// -----

// A matrix_region next to flat AIEVec ops is allowed.
// ERROR-NOT: matrix_region' must not
// WARN-NOT: warning
func.func @region_with_flat(%b: vector<32x64xbf16>, %a: vector<32xbf16>, %c: vector<64xf32>) -> vector<64xf32> {
  aievec.aie4.matrix_region bf16 %b : vector<32x64xbf16> {
    aievec.aie4.matrix_yield
  }
  %x = aievec.aie4.mmac_active bf16 %a, %c : vector<32xbf16>, vector<64xf32> -> vector<64xf32>
  return %x : vector<64xf32>
}

// -----

// Flat state reached through a call counts too.
// WARN: warning: 'aievec.aie4.matmul' must not share an execution scope with a call to a function that uses flat matrix state
// WARN: warning: 'aievec.aie4.matrix_region' must not share an execution scope with a call to a function that uses flat matrix state
func.func @commit_b() {
  aievec.aie4.commit bf16
  return
}
func.func @matmul_after_flat_call(%a: vector<2x32xbf16>, %b: vector<32x64xbf16>, %c: vector<2x64xf32>) -> vector<2x64xf32> {
  // ERROR: error: 'aievec.aie4.matmul' must not share an execution scope with a call to a function that uses flat matrix state; its tile could replace the one that function leaves committed
  // ERROR: note: call here
  func.call @commit_b() : () -> ()
  %r = aievec.aie4.matmul %a, %b, %c : vector<2x32xbf16>, vector<32x64xbf16> into vector<2x64xf32>
  return %r : vector<2x64xf32>
}
func.func @region_after_flat_call(%b: vector<32x64xbf16>) {
  // ERROR: error: 'aievec.aie4.matrix_region' must not share an execution scope with a call to a function that uses flat matrix state
  // ERROR: note: call here
  func.call @commit_b() : () -> ()
  aievec.aie4.matrix_region bf16 %b : vector<32x64xbf16> {
    aievec.aie4.matrix_yield
  }
  return
}
