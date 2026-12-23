//===- split-wide-loads-aie2p.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s --aievec-split-load-ups-chains="wide-loads=true" | FileCheck %s
// RUN: aie-opt %s --aievec-split-load-ups-chains | FileCheck %s --check-prefix=OFF
// RUN: aie-opt %s --aievec-split-load-ups-chains="chains=false wide-loads=true" | FileCheck %s --check-prefix=NOCHAIN

// With wide-loads, a 1024- or 2048-bit load becomes 512-bit ones, consecutive
// runs of its elements in row-major order. Stores are left whole, except one
// into a buffer that a wide load of the same block reads (directly or through
// a view): it is split like the load, its parts stored in the order they are
// loaded. The ups chains are split first,
// as chains.

// OFF-LABEL: func.func @load_store_1024
// OFF: vector.load {{.*}} vector<32xf32>
// OFF: vector.store {{.*}} vector<32xf32>

// CHECK-LABEL: func.func @load_store_1024
// CHECK-SAME: (%[[A:.*]]: memref<64xf32>, %[[I:.*]]: index)
// CHECK: %[[L0:.*]] = vector.load %[[A]][%[[I]]] : memref<64xf32>, vector<16xf32>
// CHECK: %[[I16:.*]] = arith.addi %[[I]], %[[C16:.*]] : index
// CHECK: %[[L1:.*]] = vector.load %[[A]][%[[I16]]] : memref<64xf32>, vector<16xf32>
// CHECK: %[[V:.*]] = vector.shuffle %[[L0]], %[[L1]] [0, 1, {{.*}}, 31] : vector<16xf32>, vector<16xf32>
// CHECK: %[[W:.*]] = arith.addf %[[V]], %[[V]] : vector<32xf32>
// CHECK: %[[S0:.*]] = vector.extract_strided_slice %[[W]] offsets = [0], sizes = [16], strides = [1]
// CHECK: vector.store %[[S0]], %[[A]][%[[I]]] : memref<64xf32>, vector<16xf32>
// CHECK: %[[J16:.*]] = arith.addi %[[I]], %{{.*}} : index
// CHECK: %[[S1:.*]] = vector.extract_strided_slice %[[W]] offsets = [16], sizes = [16], strides = [1]
// CHECK: vector.store %[[S1]], %[[A]][%[[J16]]] : memref<64xf32>, vector<16xf32>
// CHECK-NOT: vector.store

// CHECK-LABEL: func.func @load_store_2048
// CHECK-COUNT-4: vector.load {{.*}} : memref<64xf32>, vector<16xf32>
// CHECK: vector.extract_strided_slice {{.*}} offsets = [0], sizes = [16], strides = [1]
// CHECK: vector.store {{.*}} : memref<64xf32>, vector<16xf32>
// CHECK: vector.extract_strided_slice {{.*}} offsets = [16], sizes = [16], strides = [1]
// CHECK: vector.store {{.*}} : memref<64xf32>, vector<16xf32>
// CHECK: vector.extract_strided_slice {{.*}} offsets = [32], sizes = [16], strides = [1]
// CHECK: vector.store {{.*}} : memref<64xf32>, vector<16xf32>
// CHECK: vector.extract_strided_slice {{.*}} offsets = [48], sizes = [16], strides = [1]
// CHECK: vector.store {{.*}} : memref<64xf32>, vector<16xf32>
// CHECK-NOT: vector.store

// A store into another buffer, or in another block than the load, is left
// whole.
// CHECK-LABEL: func.func @store_other_buffer
// CHECK-COUNT-2: vector.load {{.*}} : memref<64xf32>, vector<16xf32>
// CHECK: vector.store {{.*}} : memref<64xf32>, vector<32xf32>
// CHECK-NOT: vector.store
// CHECK-LABEL: func.func @store_other_block
// CHECK-COUNT-2: vector.load {{.*}} : memref<64xf32>, vector<16xf32>
// CHECK: scf.for
// CHECK: vector.store {{.*}} : memref<64xf32>, vector<32xf32>
// CHECK-NOT: vector.store

// An accumulator read through a view of its buffer and stored into the buffer
// itself: the store is split.
// CHECK-LABEL: func.func @load_through_view
// CHECK-COUNT-2: vector.load {{.*}} : memref<32xf32, strided<[1], offset: 32>>, vector<16xf32>
// CHECK-COUNT-2: vector.store {{.*}} : memref<64xf32>, vector<16xf32>
// CHECK-NOT: vector.store

// A 2-D tile: each part is inserted at its offset.
// CHECK-LABEL: func.func @tile_2d
// CHECK: %[[T0:.*]] = vector.load %[[B:.*]][%[[C0:.*]], %[[C0]]] : memref<4x8xf32>, vector<2x8xf32>
// CHECK: %[[T1:.*]] = vector.load %[[B]][%[[C2:.*]], %[[C0]]] : memref<4x8xf32>, vector<2x8xf32>
// CHECK: vector.insert_strided_slice %[[T0]], {{.*}} offsets = [0, 0]
// CHECK: vector.insert_strided_slice %[[T1]], {{.*}} offsets = [2, 0]
// CHECK: %[[U0:.*]] = vector.extract_strided_slice %{{.*}} offsets = [0, 0], sizes = [2, 8], strides = [1, 1]
// CHECK: vector.store %[[U0]], %[[B]][%[[C0]], %[[C0]]] : memref<4x8xf32>, vector<2x8xf32>
// CHECK: %[[U1:.*]] = vector.extract_strided_slice %{{.*}} offsets = [2, 0], sizes = [2, 8], strides = [1, 1]
// CHECK: vector.store %[[U1]], %[[B]][%{{.*}}, %[[C0]]] : memref<4x8xf32>, vector<2x8xf32>

// A bf16 tile widened half by half.
// CHECK-LABEL: func.func @bf16_widen_halves
// CHECK: %[[H0:.*]] = vector.load {{.*}} : memref<64xbf16>, vector<32xbf16>
// CHECK: %[[H1:.*]] = vector.load {{.*}} : memref<64xbf16>, vector<32xbf16>
// CHECK: vector.shuffle %[[H0]], %[[H1]]

// A 2048-bit 2x32 tile: four 1x16 runs, two a row.
// CHECK-LABEL: func.func @rows_2x32
// CHECK: vector.load %[[M:.*]][%[[C0:.*]], %[[C0]]] : memref<2x32xf32>, vector<1x16xf32>
// CHECK: vector.load %[[M]][%[[C0]], %[[C16:.*]]] : memref<2x32xf32>, vector<1x16xf32>
// CHECK: vector.load %[[M]][%[[C1:.*]], %[[C0]]] : memref<2x32xf32>, vector<1x16xf32>
// CHECK: vector.load %[[M]][%[[C1]], %[[C16]]] : memref<2x32xf32>, vector<1x16xf32>
// CHECK-NOT: vector.load

// With the chains, the ups chain's halves go to two ups; without, the load is
// split and joined as any other.
// CHECK-LABEL: func.func @ups_chain
// CHECK: %[[P0:.*]] = vector.load {{.*}} : memref<64xi16>, vector<32xi16>
// CHECK: %[[P1:.*]] = vector.load {{.*}} : memref<64xi16>, vector<32xi16>
// CHECK: aievec.ups %[[P0]] {{.*}} : vector<32xi16>, vector<32xi32>
// CHECK: aievec.ups %[[P1]] {{.*}} : vector<32xi16>, vector<32xi32>
// NOCHAIN-LABEL: func.func @ups_chain
// NOCHAIN: %[[J:.*]] = vector.shuffle {{.*}} : vector<32xi16>, vector<32xi16>
// NOCHAIN: aievec.ups %[[J]] {{.*}} : vector<64xi16>, vector<64xi32>

// CHECK-LABEL: func.func @narrow
// CHECK: vector.load {{.*}} : memref<64xf32>, vector<16xf32>
// CHECK-NOT: vector.load

// Scalable and index vectors are left alone.
// CHECK-LABEL: func.func @scalable
// CHECK: vector.load {{.*}} : memref<?xf32>, vector<[32]xf32>
// CHECK-LABEL: func.func @index_elements
// CHECK: vector.load {{.*}} : memref<64xindex>, vector<16xindex>

// The buffer taken as a global once for the load and once for the store.
// CHECK-LABEL: func.func @global_twice
// CHECK-COUNT-2: vector.load {{.*}} : memref<64xf32>, vector<16xf32>
// CHECK-COUNT-2: vector.store {{.*}} : memref<64xf32>, vector<16xf32>
// CHECK-NOT: vector.store

module {
  memref.global "private" @acc : memref<64xf32>
  func.func @load_store_1024(%a: memref<64xf32>, %i: index) {
    %v = vector.load %a[%i] : memref<64xf32>, vector<32xf32>
    %w = arith.addf %v, %v : vector<32xf32>
    vector.store %w, %a[%i] : memref<64xf32>, vector<32xf32>
    return
  }
  func.func @load_store_2048(%a: memref<64xf32>) {
    %c0 = arith.constant 0 : index
    %v = vector.load %a[%c0] : memref<64xf32>, vector<64xf32>
    vector.store %v, %a[%c0] : memref<64xf32>, vector<64xf32>
    return
  }
  func.func @store_other_buffer(%a: memref<64xf32>, %b: memref<64xf32>, %i: index) {
    %v = vector.load %a[%i] : memref<64xf32>, vector<32xf32>
    vector.store %v, %b[%i] : memref<64xf32>, vector<32xf32>
    return
  }
  func.func @store_other_block(%a: memref<64xf32>, %n: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %v = vector.load %a[%c0] : memref<64xf32>, vector<32xf32>
    scf.for %i = %c0 to %n step %c1 {
      vector.store %v, %a[%c0] : memref<64xf32>, vector<32xf32>
    }
    return
  }
  func.func @load_through_view(%a: memref<64xf32>) {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %hi = memref.reinterpret_cast %a to offset: [32], sizes: [32], strides: [1] : memref<64xf32> to memref<32xf32, strided<[1], offset: 32>>
    %v = vector.load %hi[%c0] : memref<32xf32, strided<[1], offset: 32>>, vector<32xf32>
    %w = arith.addf %v, %v : vector<32xf32>
    vector.store %w, %a[%c32] : memref<64xf32>, vector<32xf32>
    return
  }
  func.func @tile_2d(%b: memref<4x8xf32>) {
    %c0 = arith.constant 0 : index
    %v = vector.load %b[%c0, %c0] : memref<4x8xf32>, vector<4x8xf32>
    %w = arith.addf %v, %v : vector<4x8xf32>
    vector.store %w, %b[%c0, %c0] : memref<4x8xf32>, vector<4x8xf32>
    return
  }
  func.func @bf16_widen_halves(%a: memref<64xbf16>) -> (vector<32xf32>, vector<32xf32>) {
    %c0 = arith.constant 0 : index
    %v = vector.load %a[%c0] : memref<64xbf16>, vector<64xbf16>
    %lo = vector.extract_strided_slice %v offsets = [0], sizes = [32], strides = [1] : vector<64xbf16> to vector<32xbf16>
    %hi = vector.extract_strided_slice %v offsets = [32], sizes = [32], strides = [1] : vector<64xbf16> to vector<32xbf16>
    %wlo = arith.extf %lo : vector<32xbf16> to vector<32xf32>
    %whi = arith.extf %hi : vector<32xbf16> to vector<32xf32>
    return %wlo, %whi : vector<32xf32>, vector<32xf32>
  }
  func.func @rows_2x32(%a: memref<2x32xf32>) -> vector<2x32xf32> {
    %c0 = arith.constant 0 : index
    %v = vector.load %a[%c0, %c0] : memref<2x32xf32>, vector<2x32xf32>
    return %v : vector<2x32xf32>
  }
  func.func @ups_chain(%in: memref<64xi16>) -> vector<64xi32> {
    %c0 = arith.constant 0 : index
    %v = vector.load %in[%c0] : memref<64xi16>, vector<64xi16>
    %u = aievec.ups %v {shift = 0 : i8} : vector<64xi16>, vector<64xi32>
    return %u : vector<64xi32>
  }
  func.func @narrow(%a: memref<64xf32>) {
    %c0 = arith.constant 0 : index
    %v = vector.load %a[%c0] : memref<64xf32>, vector<16xf32>
    vector.store %v, %a[%c0] : memref<64xf32>, vector<16xf32>
    return
  }
  func.func @scalable(%a: memref<?xf32>) -> vector<[32]xf32> {
    %c0 = arith.constant 0 : index
    %v = vector.load %a[%c0] : memref<?xf32>, vector<[32]xf32>
    return %v : vector<[32]xf32>
  }
  func.func @index_elements(%a: memref<64xindex>) -> vector<16xindex> {
    %c0 = arith.constant 0 : index
    %v = vector.load %a[%c0] : memref<64xindex>, vector<16xindex>
    return %v : vector<16xindex>
  }
  func.func @global_twice(%i: index) {
    %g0 = memref.get_global @acc : memref<64xf32>
    %v = vector.load %g0[%i] : memref<64xf32>, vector<32xf32>
    %w = arith.addf %v, %v : vector<32xf32>
    %g1 = memref.get_global @acc : memref<64xf32>
    vector.store %w, %g1[%i] : memref<64xf32>, vector<32xf32>
    return
  }
}

// The parts keep what alignment their offset leaves of the access's.

// CHECK-LABEL: func.func @aligned_load_store_1024
// CHECK: vector.load {{.*}} alignment = 128 : memref<64xf32>, vector<16xf32>
// CHECK: vector.load {{.*}} alignment = 64 : memref<64xf32>, vector<16xf32>
// CHECK: vector.store {{.*}} alignment = 128 : memref<64xf32>, vector<16xf32>
// CHECK: vector.store {{.*}} alignment = 64 : memref<64xf32>, vector<16xf32>
func.func @aligned_load_store_1024(%a: memref<64xf32>, %i: index) {
  %v = vector.load %a[%i] alignment = 128 : memref<64xf32>, vector<32xf32>
  %w = arith.addf %v, %v : vector<32xf32>
  vector.store %w, %a[%i] alignment = 128 : memref<64xf32>, vector<32xf32>
  return
}

// The second half of an access aligned to 32 bytes is 64 bytes on.
// CHECK-LABEL: func.func @aligned_load_32
// CHECK: vector.load {{.*}} alignment = 32 : memref<64xf32>, vector<16xf32>
// CHECK: vector.load {{.*}} alignment = 32 : memref<64xf32>, vector<16xf32>
func.func @aligned_load_32(%a: memref<64xf32>, %i: index) -> vector<32xf32> {
  %v = vector.load %a[%i] alignment = 32 : memref<64xf32>, vector<32xf32>
  return %v : vector<32xf32>
}

// Only the parts the split creates get the alignment of the store they come
// from: stores of slices of the same value at another index keep theirs.
// CHECK-LABEL: func.func @other_slice_stores
// CHECK: vector.store {{.*}}[%[[J:.*]]] : memref<128xf32>, vector<16xf32>
// CHECK: vector.store {{.*}}[%[[J]]] : memref<128xf32>, vector<16xf32>
func.func @other_slice_stores(%a: memref<128xf32>, %i: index, %j: index) {
  %v = vector.load %a[%i] alignment = 128 : memref<128xf32>, vector<32xf32>
  %w = arith.addf %v, %v : vector<32xf32>
  vector.store %w, %a[%i] alignment = 128 : memref<128xf32>, vector<32xf32>
  %s = vector.extract_strided_slice %w offsets = [16], sizes = [16], strides = [1] : vector<32xf32> to vector<16xf32>
  vector.store %s, %a[%j] : memref<128xf32>, vector<16xf32>
  %s0 = vector.extract_strided_slice %w offsets = [0], sizes = [16], strides = [1] : vector<32xf32> to vector<16xf32>
  vector.store %s0, %a[%j] : memref<128xf32>, vector<16xf32>
  return
}
