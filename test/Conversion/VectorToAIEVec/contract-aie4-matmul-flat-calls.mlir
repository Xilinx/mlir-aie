// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Flat matrix state can cross calls: a contraction between the call that
// commits and the one that reads stays generic. Calls are followed
// transitively; declarations are not, but direct calls to the LLVM matrix
// intrinsics are matrix state themselves.
// RUN: aie-opt %s -split-input-file --convert-vector-to-aievec="aie-target=aie4" | FileCheck %s
// RUN: aie-opt %s -split-input-file --lower-vector-to-aievec="aie-target=aie4" | FileCheck %s

// CHECK-LABEL: aie.device(npu3)
// CHECK: aie.core
// CHECK: call @load_b
// CHECK-NOT: aievec.aie4.matmul
// CHECK: vector.contract
// CHECK-NOT: aievec.aie4.matmul
// CHECK: call @row
aie.device(npu3) {
  %t = aie.tile(0, 2)
  %ba = aie.buffer(%t) : memref<2x64xi8>
  %bb = aie.buffer(%t) : memref<64x64xi8>
  func.func @load_b(%chunk: vector<128xi8>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    scf.for %i = %c0 to %c32 step %c1 {
      %s = arith.index_cast %i : index to i32
      aievec.aie4.stage int8 %chunk, %s {rhs_signed = true} : vector<128xi8>, i32
    }
    aievec.aie4.commit int8 {rhs_signed = true}
    return
  }
  func.func @row(%x: vector<64xi8>) -> vector<64xi32> {
    %y = aievec.aie4.mmac_active int8 %x {lhs_signed = true, rhs_signed = true} : vector<64xi8> -> vector<64xi32>
    return %y : vector<64xi32>
  }
  func.func private @sink(vector<2x64xi32>, vector<64xi32>)
  %core = aie.core(%t) {
    %chunk = arith.constant dense<1> : vector<128xi8>
    %x = arith.constant dense<2> : vector<64xi8>
    %i0 = arith.constant 0 : index
    %a = vector.load %ba[%i0, %i0] : memref<2x64xi8>, vector<2x64xi8>
    %bt = vector.load %bb[%i0, %i0] : memref<64x64xi8>, vector<64x64xi8>
    %c = arith.constant dense<0> : vector<2x64xi32>
    func.call @load_b(%chunk) : (vector<128xi8>) -> ()
    %ae = arith.extsi %a : vector<2x64xi8> to vector<2x64xi32>
    %be = arith.extsi %bt : vector<64x64xi8> to vector<64x64xi32>
    %r = vector.contract {indexing_maps = [affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (n, k)>, affine_map<(m, n, k) -> (m, n)>], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %ae, %be, %c : vector<2x64xi32>, vector<64x64xi32> into vector<2x64xi32>
    %y = func.call @row(%x) : (vector<64xi8>) -> vector<64xi32>
    func.call @sink(%r, %y) : (vector<2x64xi32>, vector<64xi32>) -> ()
    aie.end
  }
}

// -----

// Through a wrapper: the function that commits is two calls away.
// CHECK-LABEL: func.func @transitive(
// CHECK-NOT: aievec.aie4.matmul
// CHECK: vector.contract
// CHECK-NOT: aievec.aie4.matmul
// CHECK: return
func.func @commit_b() {
  aievec.aie4.commit int8 {rhs_signed = true}
  return
}
func.func @wrapper() {
  func.call @commit_b() : () -> ()
  return
}
func.func @transitive(%a: vector<2x64xi8>, %b: vector<64x64xi8>, %c: vector<2x64xi32>) -> vector<2x64xi32> {
  func.call @wrapper() : () -> ()
  %ae = arith.extsi %a : vector<2x64xi8> to vector<2x64xi32>
  %be = arith.extsi %b : vector<64x64xi8> to vector<64x64xi32>
  %r = vector.contract {indexing_maps = [affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (k, n)>, affine_map<(m, n, k) -> (m, n)>], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %ae, %be, %c : vector<2x64xi32>, vector<64x64xi32> into vector<2x64xi32>
  return %r : vector<2x64xi32>
}

// -----

// Recursive helpers without matrix state, and external declarations
// including other AIE4 intrinsics, do not affect the contraction.
// CHECK-LABEL: func.func @no_state_calls(
// CHECK: aievec.aie4.matmul
// CHECK-NOT: vector.contract
// CHECK: return
func.func private @external_kernel()
func.func private @llvm.aie4.get.ss(i32) -> vector<32xi32>
func.func @recursive(%n: i32) {
  func.call @recursive(%n) : (i32) -> ()
  return
}
func.func @no_state_calls(%n: i32, %a: vector<2x64xi8>, %b: vector<64x64xi8>, %c: vector<2x64xi32>) -> vector<2x64xi32> {
  func.call @external_kernel() : () -> ()
  %ss = func.call @llvm.aie4.get.ss(%n) : (i32) -> vector<32xi32>
  llvm.call_intrinsic "llvm.aie4.set.ctrl.reg"(%n, %n) : (i32, i32) -> ()
  func.call @recursive(%n) : (i32) -> ()
  %ae = arith.extsi %a : vector<2x64xi8> to vector<2x64xi32>
  %be = arith.extsi %b : vector<64x64xi8> to vector<64x64xi32>
  %r = vector.contract {indexing_maps = [affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (k, n)>, affine_map<(m, n, k) -> (m, n)>], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %ae, %be, %c : vector<2x64xi32>, vector<64x64xi32> into vector<2x64xi32>
  return %r : vector<2x64xi32>
}

// -----

// Staging and committing through declared intrinsics, then reading with a
// raw MMAC: a matmul between them would replace the committed tile.
// CHECK-LABEL: func.func @declared_intrinsics(
// CHECK-NOT: aievec.aie4.matmul
// CHECK: vector.contract
// CHECK-NOT: aievec.aie4.matmul
// CHECK: call @llvm.aie4.I512.ACC2048.mmac
func.func private @llvm.aie4.insert.staging.int.I1024(vector<128xi8>, i32, i32)
func.func private @llvm.aie4.staging.to.matrix.I32768()
func.func private @llvm.aie4.I512.ACC2048.mmac(vector<64xi32>, vector<64xi8>, i32) -> vector<64xi32>
func.func @declared_intrinsics(%chunk: vector<128xi8>, %row: vector<64xi8>, %acc: vector<64xi32>, %a: vector<4x64xi8>, %b: vector<64x64xi8>, %c: vector<4x64xi32>) -> (vector<4x64xi32>, vector<64xi32>) {
  %s = arith.constant 0 : i32
  func.call @llvm.aie4.insert.staging.int.I1024(%chunk, %s, %s) : (vector<128xi8>, i32, i32) -> ()
  func.call @llvm.aie4.staging.to.matrix.I32768() : () -> ()
  %ae = arith.extsi %a : vector<4x64xi8> to vector<4x64xi32>
  %be = arith.extsi %b : vector<64x64xi8> to vector<64x64xi32>
  %r = vector.contract {indexing_maps = [affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (k, n)>, affine_map<(m, n, k) -> (m, n)>], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %ae, %be, %c : vector<4x64xi32>, vector<64x64xi32> into vector<4x64xi32>
  %m = func.call @llvm.aie4.I512.ACC2048.mmac(%acc, %row, %s) : (vector<64xi32>, vector<64xi8>, i32) -> vector<64xi32>
  return %r, %m : vector<4x64xi32>, vector<64xi32>
}

// -----

// The same through llvm.call_intrinsic and llvm.call.
// CHECK-LABEL: func.func @call_intrinsic_commit(
// CHECK-NOT: aievec.aie4.matmul
// CHECK: vector.contract
// CHECK-LABEL: func.func @llvm_call_mmac(
// CHECK-NOT: aievec.aie4.matmul
// CHECK: vector.contract
func.func @call_intrinsic_commit(%a: vector<2x64xi8>, %b: vector<64x64xi8>, %c: vector<2x64xi32>) -> vector<2x64xi32> {
  llvm.call_intrinsic "llvm.aie4.staging.to.matrix.I32768"() : () -> ()
  %ae = arith.extsi %a : vector<2x64xi8> to vector<2x64xi32>
  %be = arith.extsi %b : vector<64x64xi8> to vector<64x64xi32>
  %r = vector.contract {indexing_maps = [affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (k, n)>, affine_map<(m, n, k) -> (m, n)>], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %ae, %be, %c : vector<2x64xi32>, vector<64x64xi32> into vector<2x64xi32>
  return %r : vector<2x64xi32>
}
llvm.func @llvm.aie4.bf16.I512.ACC2048.mmac(vector<64xf32>, vector<32xbf16>, i32) -> vector<64xf32>
func.func @llvm_call_mmac(%acc: vector<64xf32>, %row: vector<32xbf16>, %a: vector<2x64xi8>, %b: vector<64x64xi8>, %c: vector<2x64xi32>) -> (vector<2x64xi32>, vector<64xf32>) {
  %ae = arith.extsi %a : vector<2x64xi8> to vector<2x64xi32>
  %be = arith.extsi %b : vector<64x64xi8> to vector<64x64xi32>
  %r = vector.contract {indexing_maps = [affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (k, n)>, affine_map<(m, n, k) -> (m, n)>], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %ae, %be, %c : vector<2x64xi32>, vector<64x64xi32> into vector<2x64xi32>
  %conf = arith.constant 0 : i32
  %m = llvm.call @llvm.aie4.bf16.I512.ACC2048.mmac(%acc, %row, %conf) : (vector<64xf32>, vector<32xbf16>, i32) -> vector<64xf32>
  return %r, %m : vector<2x64xi32>, vector<64xf32>
}

// -----

// MX, sparse and wider variants of the matrix intrinsics count too: here an
// MMAC reads a tile the caller committed.
// CHECK-LABEL: func.func @i1024_mmac(
// CHECK-NOT: aievec.aie4.matmul
// CHECK: vector.contract
func.func private @llvm.aie4.I1024.ACC2048.mmac(vector<64xi32>, vector<128xi8>, i32) -> vector<64xi32>
func.func @i1024_mmac(%row: vector<128xi8>, %acc: vector<64xi32>, %a: vector<2x64xi8>, %b: vector<64x64xi8>, %c: vector<2x64xi32>) -> (vector<2x64xi32>, vector<64xi32>) {
  %s = arith.constant 0 : i32
  %ae = arith.extsi %a : vector<2x64xi8> to vector<2x64xi32>
  %be = arith.extsi %b : vector<64x64xi8> to vector<64x64xi32>
  %r = vector.contract {indexing_maps = [affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (k, n)>, affine_map<(m, n, k) -> (m, n)>], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %ae, %be, %c : vector<2x64xi32>, vector<64x64xi32> into vector<2x64xi32>
  %m = func.call @llvm.aie4.I1024.ACC2048.mmac(%acc, %row, %s) : (vector<64xi32>, vector<128xi8>, i32) -> vector<64xi32>
  return %r, %m : vector<2x64xi32>, vector<64xi32>
}
