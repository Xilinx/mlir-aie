//===- nested_memref.mlir --------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// A core that uses an object FIFO of more than one object keeps them in slots,
// which are memrefs of memrefs. The memory space of the objects is removed from
// the element type of the slots too, or the slots no longer match the objects.

// RUN: aie-opt %s -aie-normalize-address-spaces | FileCheck %s

// CHECK-LABEL: func.func @slots
// CHECK:   %[[BUF:.*]] = memref.get_global @buffer : memref<64xi32>
// CHECK:   %[[SLOT:.*]] = memref.alloca() : memref<memref<64xi32>>
// CHECK:   memref.store %[[BUF]], %[[SLOT]][] : memref<memref<64xi32>>
// CHECK:   %[[OBJ:.*]] = memref.load %[[SLOT]][] : memref<memref<64xi32>>
// CHECK:   memref.load %[[OBJ]][%{{.*}}] : memref<64xi32>
aie.device(npu2) {
  memref.global "public" @buffer : memref<64xi32, 7>
  func.func @slots() -> i32 {
    %c0 = arith.constant 0 : index
    %buffer = memref.get_global @buffer : memref<64xi32, 7>
    %slot = memref.alloca() : memref<memref<64xi32, 7>>
    memref.store %buffer, %slot[] : memref<memref<64xi32, 7>>
    %object = memref.load %slot[] : memref<memref<64xi32, 7>>
    %value = memref.load %object[%c0] : memref<64xi32, 7>
    return %value : i32
  }
}
