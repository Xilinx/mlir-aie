//===- aie-core-int-range-narrowing-npu3.mlir ------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// AIE4 cores get the same loop narrowing as earlier cores: a loop whose
// bounds fit in i32 gets an i32 induction variable, inside an INT64_MAX
// "forever" loop too, and a loop whose final increment would pass INT32_MAX
// keeps `index`.

// RUN: aie-opt --aie-core-int-range-narrowing %s | FileCheck %s

// CHECK-LABEL: aie.device(npu3)
// CHECK: aie.core
// CHECK:   scf.for %{{.*}} = %{{.*}} to %c9223372036854775807 step %{{.*}} {
// CHECK:     scf.for %[[I:.*]] = %c0_i32 to %c1024_i32 step %c16_i32 : i32 {
// CHECK:       %[[IDX:.*]] = arith.index_castui %[[I]] : i32 to index
// CHECK:       memref.load %{{.*}}[%[[IDX]]]
// CHECK:   scf.for %{{.*}} = %c0 to %c2147483647 step %c2 {
// CHECK: aie.end
aie.device(npu3) {
  %tile = aie.tile(0, 2)
  %buf = aie.buffer(%tile) {sym_name = "buf"} : memref<1024xi32>
  %core = aie.core(%tile) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c16 = arith.constant 16 : index
    %c1024 = arith.constant 1024 : index
    %cintmax = arith.constant 2147483647 : index
    %cmax = arith.constant 9223372036854775807 : index
    %x = arith.constant 1 : i32
    scf.for %outer = %c0 to %cmax step %c1 {
      scf.for %i = %c0 to %c1024 step %c16 {
        %v = memref.load %buf[%i] : memref<1024xi32>
        memref.store %v, %buf[%i] : memref<1024xi32>
      }
    }
    // 0 to INT32_MAX step 2 increments past INT32_MAX.
    scf.for %i = %c0 to %cintmax step %c2 {
      memref.store %x, %buf[%c0] : memref<1024xi32>
    }
    aie.end
  }
}
