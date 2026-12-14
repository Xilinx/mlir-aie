//===- linear-approx.mlir --------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s | aie-opt | FileCheck %s

// CHECK-LABEL: func.func @linear_approx
// CHECK: aievec.linear_approx %{{.*}}, %{{.*}}, %{{.*}} {bias = 32 : i32, step_bits = -2 : i32} : vector<16xbf16>, memref<256xf32>, memref<256xf32> -> vector<16xf32>
func.func @linear_approx(%x: vector<16xbf16>, %ab: memref<256xf32>, %cd: memref<256xf32>) -> vector<16xf32> {
  %0 = aievec.linear_approx %x, %ab, %cd {step_bits = -2 : i32, bias = 32 : i32} : vector<16xbf16>, memref<256xf32>, memref<256xf32> -> vector<16xf32>
  return %0 : vector<16xf32>
}
