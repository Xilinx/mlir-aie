//===- parallel-lookup.mlir ------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s | aie-opt | FileCheck %s

// CHECK-LABEL: func.func @parallel_lookup
// CHECK: aievec.parallel_lookup %{{.*}}, %{{.*}}, %{{.*}} {fixed_bits = 8 : i32, step_bits = 8 : i32} : vector<16xbf16>, memref<512xbf16>, memref<512xbf16> -> vector<16xbf16>
func.func @parallel_lookup(%x: vector<16xbf16>, %ab: memref<512xbf16>, %cd: memref<512xbf16>) -> vector<16xbf16> {
  %0 = aievec.parallel_lookup %x, %ab, %cd {fixed_bits = 8 : i32, step_bits = 8 : i32} : vector<16xbf16>, memref<512xbf16>, memref<512xbf16> -> vector<16xbf16>
  return %0 : vector<16xbf16>
}

// CHECK-LABEL: func.func @parallel_lookup_index
// CHECK: aievec.parallel_lookup %{{.*}}, %{{.*}}, %{{.*}} {fixed_bits = 0 : i32, step_bits = 0 : i32} : vector<16xi16>, memref<8192xbf16>, memref<8192xbf16> -> vector<16xbf16>
func.func @parallel_lookup_index(%i: vector<16xi16>, %ab: memref<8192xbf16>, %cd: memref<8192xbf16>) -> vector<16xbf16> {
  %0 = aievec.parallel_lookup %i, %ab, %cd {fixed_bits = 0 : i32, step_bits = 0 : i32} : vector<16xi16>, memref<8192xbf16>, memref<8192xbf16> -> vector<16xbf16>
  return %0 : vector<16xbf16>
}

// CHECK-LABEL: func.func @parallel_lookup_i32
// CHECK: aievec.parallel_lookup %{{.*}}, %{{.*}}, %{{.*}} {fixed_bits = 0 : i32, step_bits = 0 : i32} : vector<16xi16>, memref<512xi32>, memref<512xi32> -> vector<16xi32>
func.func @parallel_lookup_i32(%i: vector<16xi16>, %ab: memref<512xi32>, %cd: memref<512xi32>) -> vector<16xi32> {
  %0 = aievec.parallel_lookup %i, %ab, %cd {fixed_bits = 0 : i32, step_bits = 0 : i32} : vector<16xi16>, memref<512xi32>, memref<512xi32> -> vector<16xi32>
  return %0 : vector<16xi32>
}

// Eight i32 entries, each stored twice: the smallest i32 table.
// CHECK-LABEL: func.func @parallel_lookup_i32_eight
// CHECK: aievec.parallel_lookup %{{.*}}, %{{.*}}, %{{.*}} {fixed_bits = 0 : i32, step_bits = 0 : i32} : vector<16xi16>, memref<16xi32>, memref<16xi32> -> vector<16xi32>
func.func @parallel_lookup_i32_eight(%i: vector<16xi16>, %ab: memref<16xi32>, %cd: memref<16xi32>) -> vector<16xi32> {
  %0 = aievec.parallel_lookup %i, %ab, %cd {fixed_bits = 0 : i32, step_bits = 0 : i32} : vector<16xi16>, memref<16xi32>, memref<16xi32> -> vector<16xi32>
  return %0 : vector<16xi32>
}
