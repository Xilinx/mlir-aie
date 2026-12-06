// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// A multi-dimensional transfer becomes a 1-D transfer on the collapsed memref
// only when the elements it accesses are contiguous and its out-of-bounds
// lanes keep their meaning. Other transfers stay as they are.

// RUN: aie-opt %s -canonicalize-vector-for-aievec=aie-target=aie2 -split-input-file | FileCheck %s
// RUN: aie-opt %s -canonicalize-vector-for-aievec=aie-target=aie2p -split-input-file | FileCheck %s

// A 2x4 tile of a 4x8 memref reads offsets 0-3 and 8-11, not 0-7.
// CHECK-LABEL: func.func @read_partial_rows
// CHECK-NOT: memref.collapse_shape
// CHECK: vector.transfer_read %{{.*}}[%{{.*}}, %{{.*}}], %{{.*}} {in_bounds = [true, true]} : memref<4x8xi32>, vector<2x4xi32>
func.func @read_partial_rows(%m: memref<4x8xi32>) -> vector<2x4xi32> {
  %c0 = arith.constant 0 : index
  %p = arith.constant 0 : i32
  %v = vector.transfer_read %m[%c0, %c0], %p {in_bounds = [true, true]} : memref<4x8xi32>, vector<2x4xi32>
  return %v : vector<2x4xi32>
}

// -----

// CHECK-LABEL: func.func @write_partial_rows
// CHECK-NOT: memref.collapse_shape
// CHECK: vector.transfer_write %{{.*}}, %{{.*}}[%{{.*}}, %{{.*}}] {in_bounds = [true, true]} : vector<2x4xi32>, memref<4x8xi32>
func.func @write_partial_rows(%m: memref<4x8xi32>, %v: vector<2x4xi32>) {
  %c0 = arith.constant 0 : index
  vector.transfer_write %v, %m[%c0, %c0] {in_bounds = [true, true]} : vector<2x4xi32>, memref<4x8xi32>
  return
}

// -----

// A masked transfer is left alone rather than rejected.
// CHECK-LABEL: func.func @read_masked
// CHECK-NOT: memref.collapse_shape
// CHECK: vector.transfer_read %{{.*}}, %{{.*}}, %{{.*}} {in_bounds = [true, true]} : memref<4x8xi32>, vector<2x8xi32>
func.func @read_masked(%m: memref<4x8xi32>, %mask: vector<2x8xi1>) -> vector<2x8xi32> {
  %c0 = arith.constant 0 : index
  %p = arith.constant 0 : i32
  %v = vector.transfer_read %m[%c0, %c0], %p, %mask {in_bounds = [true, true]} : memref<4x8xi32>, vector<2x8xi32>
  return %v : vector<2x8xi32>
}

// -----

// Whole rows are contiguous.
// CHECK-LABEL: func.func @read_full_rows
// CHECK: %[[M:.*]] = memref.collapse_shape %{{.*}} {{\[}}[0, 1]] : memref<4x8xi32> into memref<32xi32>
// CHECK: %[[R:.*]] = vector.transfer_read %[[M]][%{{.*}}], %{{.*}} {in_bounds = [true]} : memref<32xi32>, vector<16xi32>
// CHECK: vector.shape_cast %[[R]] : vector<16xi32> to vector<2x8xi32>
func.func @read_full_rows(%m: memref<4x8xi32>, %i: index) -> vector<2x8xi32> {
  %c0 = arith.constant 0 : index
  %p = arith.constant 0 : i32
  %v = vector.transfer_read %m[%i, %c0], %p {in_bounds = [true, true]} : memref<4x8xi32>, vector<2x8xi32>
  return %v : vector<2x8xi32>
}

// -----

// Part of one row is contiguous too.
// CHECK-LABEL: func.func @write_unit_leading_dim
// CHECK: %[[M:.*]] = memref.collapse_shape %{{.*}} {{\[}}[0, 1]] : memref<4x8xi32> into memref<32xi32>
// CHECK: vector.transfer_write %{{.*}}, %[[M]][%{{.*}}] {in_bounds = [true]} : vector<4xi32>, memref<32xi32>
func.func @write_unit_leading_dim(%m: memref<4x8xi32>, %v: vector<1x4xi32>, %i: index, %j: index) {
  vector.transfer_write %v, %m[%i, %j] {in_bounds = [true, true]} : vector<1x4xi32>, memref<4x8xi32>
  return
}

// -----

// Rows past the end are padded with the original padding value.
// CHECK-LABEL: func.func @read_padding
// CHECK-SAME: %[[P:[a-zA-Z0-9]+]]: i32
// CHECK: %[[M:.*]] = memref.collapse_shape
// CHECK: vector.transfer_read %[[M]][%{{.*}}], %[[P]] : memref<32xi32>, vector<16xi32>
func.func @read_padding(%m: memref<4x8xi32>, %i: index, %p: i32) -> vector<2x8xi32> {
  %c0 = arith.constant 0 : index
  %v = vector.transfer_read %m[%i, %c0], %p : memref<4x8xi32>, vector<2x8xi32>
  return %v : vector<2x8xi32>
}

// -----

// With an unknown column offset, a row may run past its end, which a
// collapsed read would take from the next row instead of padding.
// CHECK-LABEL: func.func @read_unknown_column
// CHECK-NOT: memref.collapse_shape
// CHECK: vector.transfer_read %{{.*}}[%{{.*}}, %{{.*}}], %{{.*}} : memref<4x8xi32>, vector<2x8xi32>
func.func @read_unknown_column(%m: memref<4x8xi32>, %j: index) -> vector<2x8xi32> {
  %c0 = arith.constant 0 : index
  %p = arith.constant 0 : i32
  %v = vector.transfer_read %m[%c0, %j], %p : memref<4x8xi32>, vector<2x8xi32>
  return %v : vector<2x8xi32>
}

// -----

// Rows past the end of dim 1 would run into the next dim 0 entry, which the
// original read pads, so it is left alone.
// CHECK-LABEL: func.func @read_past_inner_collapsed_dim
// CHECK-NOT: memref.collapse_shape
// CHECK: vector.transfer_read %{{.*}}[%{{.*}}, %{{.*}}, %{{.*}}], %{{.*}} : memref<2x4x8xi32>, vector<1x2x8xi32>
func.func @read_past_inner_collapsed_dim(%m: memref<2x4x8xi32>, %i: index) -> vector<1x2x8xi32> {
  %c0 = arith.constant 0 : index
  %p = arith.constant 0 : i32
  %v = vector.transfer_read %m[%c0, %i, %c0], %p : memref<2x4x8xi32>, vector<1x2x8xi32>
  return %v : vector<1x2x8xi32>
}

// -----

// The collapsed shape needs static sizes.
// CHECK-LABEL: func.func @read_dynamic_dim
// CHECK-NOT: memref.collapse_shape
// CHECK: vector.transfer_read %{{.*}}[%{{.*}}, %{{.*}}], %{{.*}} {in_bounds = [true, true]} : memref<?x8xi32>, vector<2x8xi32>
func.func @read_dynamic_dim(%m: memref<?x8xi32>, %i: index) -> vector<2x8xi32> {
  %c0 = arith.constant 0 : index
  %p = arith.constant 0 : i32
  %v = vector.transfer_read %m[%i, %c0], %p {in_bounds = [true, true]} : memref<?x8xi32>, vector<2x8xi32>
  return %v : vector<2x8xi32>
}
