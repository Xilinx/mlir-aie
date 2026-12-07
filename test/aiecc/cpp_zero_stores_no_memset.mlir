//===- cpp_zero_stores_no_memset.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: peano

// An AIE2P core zeroes a 2048-bit buffer with four 512-bit stores, which opt
// keeps as stores instead of merging them into a memset.

// RUN: rm -rf %t && mkdir -p %t && cd %t
// RUN: %aiecc -O 3 --get-core-elfs --verbose --tmpdir=%t/prj --output-dir=%t/out %s 2>&1 | FileCheck %s --check-prefix=OPT
// RUN: cat %t/prj/peano-opted_*.ll | FileCheck %s

// OPT: opt{{.*}} -disable-builtin=memset

// CHECK-NOT: llvm.memset
// CHECK-COUNT-4: store <16 x float> zeroinitializer
// CHECK-NOT: llvm.memset

module {
  aie.device(npu2) {
    %tile = aie.tile(0, 2)
    %acc = aie.buffer(%tile) {sym_name = "acc"} : memref<64xf32>
    %core = aie.core(%tile) {
      %c0 = arith.constant 0 : index
      %c16 = arith.constant 16 : index
      %c32 = arith.constant 32 : index
      %c48 = arith.constant 48 : index
      %z = arith.constant dense<0.0> : vector<16xf32>
      vector.transfer_write %z, %acc[%c0] {in_bounds = [true]} : vector<16xf32>, memref<64xf32>
      vector.transfer_write %z, %acc[%c16] {in_bounds = [true]} : vector<16xf32>, memref<64xf32>
      vector.transfer_write %z, %acc[%c32] {in_bounds = [true]} : vector<16xf32>, memref<64xf32>
      vector.transfer_write %z, %acc[%c48] {in_bounds = [true]} : vector<16xf32>, memref<64xf32>
      aie.end
    }
  }
}
