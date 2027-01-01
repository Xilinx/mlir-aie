//===- buffer_global_alignment.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// A buffer's global carries the alignment assign-buffer-addresses gives the
// buffer: the vector alignment (64 bytes on AIE2P, 32 on AIE2) for a buffer
// that holds a full vector, the bus width (32 bytes) otherwise, and nothing
// beyond its sections' alignment when it is not `aligned`. A pinned address
// may be aligned to the bus width only, or less when the buffer is not
// `aligned`: it promises what it is divisible by, up to the same alignment.

// RUN: aie-opt --split-input-file --aie-standard-lowering="tilecol=0 tilerow=2" %s | FileCheck %s

// CHECK-LABEL: module @npu2
// CHECK-DAG: memref.global "public" @big : memref<256xi32> alignment = 64
// CHECK-DAG: memref.global "public" @pinned32 : memref<256xi32> alignment = 32
// CHECK-DAG: memref.global "public" @small : memref<4xi32> alignment = 32
// CHECK-DAG: memref.global "public" @at0 : memref<64xi32> alignment = 64
// CHECK-DAG: memref.global "public" @packed : memref<16xi32> alignment = 4
// CHECK-DAG: memref.global "public" @unplaced : memref<256xi32> alignment = 64
// CHECK-DAG: memref.global "public" @unplaced_packed : memref<256xi32>{{$}}
module @npu2 {
  aie.device(npu2) {
    %t = aie.tile(0, 2)
    %at0 = aie.buffer(%t) {sym_name = "at0", address = 0 : i32} : memref<64xi32>
    %big = aie.buffer(%t) {sym_name = "big", address = 1024 : i32} : memref<256xi32>
    %pinned = aie.buffer(%t) {sym_name = "pinned32", address = 2080 : i32} : memref<256xi32>
    %small = aie.buffer(%t) {sym_name = "small", address = 3072 : i32} : memref<4xi32>
    %packed = aie.buffer(%t) {sym_name = "packed", address = 3092 : i32, aligned = false} : memref<16xi32>
    %unplaced = aie.buffer(%t) {sym_name = "unplaced"} : memref<256xi32>
    %unplaced_packed = aie.buffer(%t) {sym_name = "unplaced_packed", aligned = false} : memref<256xi32>
    %c = aie.core(%t) {
      %c0 = arith.constant 0 : index
      %v = arith.constant 1 : i32
      memref.store %v, %at0[%c0] : memref<64xi32>
      memref.store %v, %big[%c0] : memref<256xi32>
      memref.store %v, %pinned[%c0] : memref<256xi32>
      memref.store %v, %small[%c0] : memref<4xi32>
      memref.store %v, %packed[%c0] : memref<16xi32>
      memref.store %v, %unplaced[%c0] : memref<256xi32>
      memref.store %v, %unplaced_packed[%c0] : memref<256xi32>
      aie.end
    }
  }
}

// -----

// CHECK-LABEL: module @npu1
// CHECK-DAG: memref.global "public" @big : memref<256xi32> alignment = 32
// CHECK-DAG: memref.global "public" @pinned16 : memref<256xi32> alignment = 16
module @npu1 {
  aie.device(npu1) {
    %t = aie.tile(0, 2)
    %big = aie.buffer(%t) {sym_name = "big", address = 1024 : i32} : memref<256xi32>
    %pinned = aie.buffer(%t) {sym_name = "pinned16", address = 2064 : i32, aligned = false} : memref<256xi32>
    %c = aie.core(%t) {
      %c0 = arith.constant 0 : index
      %v = arith.constant 1 : i32
      memref.store %v, %big[%c0] : memref<256xi32>
      memref.store %v, %pinned[%c0] : memref<256xi32>
      aie.end
    }
  }
}
