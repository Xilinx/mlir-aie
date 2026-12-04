// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Contractions in an execution scope (the aie.core) with flat matrix-state
// ops stay generic. See also contract-aie4-matmul-flat-state.mlir.
// RUN: aie-opt %s -split-input-file --convert-vector-to-aievec="aie-target=aie4" | FileCheck %s
// RUN: aie-opt %s -split-input-file --lower-vector-to-aievec="aie-target=aie4" | FileCheck %s
// RUN: aie-opt %s -split-input-file --aievec-aie4-check-staging -o /dev/null

// A partial prime is enough, even without a later commit.
// CHECK-LABEL: func.func @partial_prime(
// CHECK-NOT: aievec.aie4.matmul
// CHECK: vector.contract
// CHECK-NOT: aievec.aie4.matmul
// CHECK: return
func.func @partial_prime(%chunk: vector<128xi8>, %slot: i32, %a: vector<2x64xi8>, %b: vector<64x64xi8>, %c: vector<2x64xi32>) -> vector<2x64xi32> {
  aievec.aie4.stage int8 %chunk, %slot {rhs_signed = true} : vector<128xi8>, i32
  %aw = arith.extsi %a : vector<2x64xi8> to vector<2x64xi32>
  %bw = arith.extsi %b : vector<64x64xi8> to vector<64x64xi32>
  %r = vector.contract {indexing_maps = [
                          affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (k, n)>, affine_map<(m, n, k) -> (m, n)>],
                        iterator_types = ["parallel", "parallel", "reduction"],
                        kind = #vector.kind<add>}
       %aw, %bw, %c : vector<2x64xi32>, vector<64x64xi32> into vector<2x64xi32>
  return %r : vector<2x64xi32>
}

// -----

// B0 fully primed across a contraction using B1, then committed and used.
// CHECK-LABEL: func.func @primed_tile(
// CHECK-NOT: aievec.aie4.matmul
// CHECK: vector.contract
// CHECK-NOT: aievec.aie4.matmul
// CHECK: aievec.aie4.commit int8
// CHECK: return
func.func @primed_tile(%chunk: vector<128xi8>, %a: vector<2x64xi8>, %b: vector<64x64xi8>, %c: vector<2x64xi32>) -> (vector<2x64xi32>, vector<64xi32>) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c32 = arith.constant 32 : i32
  scf.for %slot = %c0 to %c32 step %c1 : i32 {
    aievec.aie4.stage int8 %chunk, %slot {rhs_signed = true} : vector<128xi8>, i32
  }
  %aw = arith.extsi %a : vector<2x64xi8> to vector<2x64xi32>
  %bw = arith.extsi %b : vector<64x64xi8> to vector<64x64xi32>
  %r = vector.contract {indexing_maps = [
                          affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (k, n)>, affine_map<(m, n, k) -> (m, n)>],
                        iterator_types = ["parallel", "parallel", "reduction"],
                        kind = #vector.kind<add>}
       %aw, %bw, %c : vector<2x64xi32>, vector<64x64xi32> into vector<2x64xi32>
  aievec.aie4.commit int8 {rhs_signed = true}
  %row = vector.extract %a[0] : vector<64xi8> from vector<2x64xi8>
  %flat = aievec.aie4.mmac_active int8 %row {lhs_signed = true, rhs_signed = true} : vector<64xi8> -> vector<64xi32>
  return %r, %flat : vector<2x64xi32>, vector<64xi32>
}

// -----

// A committed B0 live across a contraction using B1, with stream staging,
// a float format and the contraction nested in control flow.
// CHECK-LABEL: func.func @committed_tile(
// CHECK: aievec.aie4.commit bf16
// CHECK: scf.if
// CHECK-NOT: aievec.aie4.matmul
// CHECK: vector.contract
// CHECK-NOT: aievec.aie4.matmul
// CHECK: aievec.aie4.mmac_active bf16
func.func @committed_tile(%port: i32, %cond: i1, %a: vector<2x32xbf16>, %b: vector<32x64xbf16>, %c: vector<2x64xf32>) -> (vector<2x64xf32>, vector<64xf32>) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c32 = arith.constant 32 : i32
  scf.for %slot = %c0 to %c32 step %c1 : i32 {
    aievec.aie4.stage_stream bf16 %port, %slot : i32, i32
  }
  aievec.aie4.commit bf16
  %r = scf.if %cond -> (vector<2x64xf32>) {
    %aw = arith.extf %a : vector<2x32xbf16> to vector<2x32xf32>
    %bw = arith.extf %b : vector<32x64xbf16> to vector<32x64xf32>
    %contract = vector.contract {indexing_maps = [
                                  affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (k, n)>, affine_map<(m, n, k) -> (m, n)>],
                                iterator_types = ["parallel", "parallel", "reduction"],
                                kind = #vector.kind<add>, fastmath = #arith.fastmath<afn>}
         %aw, %bw, %c : vector<2x32xf32>, vector<32x64xf32> into vector<2x64xf32>
    scf.yield %contract : vector<2x64xf32>
  } else {
    scf.yield %c : vector<2x64xf32>
  }
  %row = vector.extract %a[0] : vector<32xbf16> from vector<2x32xbf16>
  %flat = aievec.aie4.mmac_active bf16 %row : vector<32xbf16> -> vector<64xf32>
  return %r, %flat : vector<2x64xf32>, vector<64xf32>
}

// -----

// Each core has its own matrix unit: flat ops in one core leave the
// contraction in another core free to convert.
// CHECK-LABEL: aie.device(npu3)
// CHECK: aie.core
// CHECK: aievec.aie4.commit int8
// CHECK: aie.core
// CHECK: aievec.aie4.matmul
// CHECK-NOT: vector.contract
// CHECK: aie.end
aie.device(npu3) {
  %t0 = aie.tile(0, 2)
  %t1 = aie.tile(0, 3)
  %core0 = aie.core(%t0) {
    %p = arith.constant 0 : i32
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c32 = arith.constant 32 : i32
    scf.for %slot = %c0 to %c32 step %c1 : i32 {
      aievec.aie4.stage_stream int8 %p, %slot {rhs_signed = true} : i32, i32
    }
    aievec.aie4.commit int8 {rhs_signed = true}
    aie.end
  }
  %abuf = aie.buffer(%t1) : memref<2x64xi8>
  %bbuf = aie.buffer(%t1) : memref<64x64xi8>
  %buf = aie.buffer(%t1) : memref<64xi32>
  %core1 = aie.core(%t1) {
    %i0 = arith.constant 0 : index
    %a = vector.load %abuf[%i0, %i0] : memref<2x64xi8>, vector<2x64xi8>
    %b = vector.load %bbuf[%i0, %i0] : memref<64x64xi8>, vector<64x64xi8>
    %c = arith.constant dense<0> : vector<2x64xi32>
    %ae = arith.extsi %a : vector<2x64xi8> to vector<2x64xi32>
    %be = arith.extsi %b : vector<64x64xi8> to vector<64x64xi32>
    %r = vector.contract {indexing_maps = [affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (k, n)>, affine_map<(m, n, k) -> (m, n)>], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %ae, %be, %c : vector<2x64xi32>, vector<64x64xi32> into vector<2x64xi32>
    %row = vector.extract %r[0] : vector<64xi32> from vector<2x64xi32>
    vector.store %row, %buf[%i0] : memref<64xi32>, vector<64xi32>
    aie.end
  }
}
