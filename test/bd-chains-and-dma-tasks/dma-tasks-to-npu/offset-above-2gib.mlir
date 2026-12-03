//===- offset-above-2gib.mlir ----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-substitute-shim-dma-allocations --aie-dma-tasks-to-npu %s | FileCheck %s

// A dma_bd offset of 2^31 elements or more into a host buffer is stored as a
// negative int32 but is an unsigned offset. Its arg_plus is the 32-bit byte
// offset 2341785600 (0x8B6A5000) as an i32, which address_patch reads
// zero-extended, and never an i64 with the sign bits set. An offset below
// 2^31 lowers the same way it always has.

// CHECK-LABEL: aie.device(npu1)
// CHECK-NOT: : i64
// CHECK: %[[BIG:.*]] = arith.constant -1953181696 : i32
// CHECK: aiex.npu.address_patch(%[[BIG]] : i32) {addr = 119012 : ui32, arg_idx = 0 : i32}
// CHECK: %[[SMALL:.*]] = arith.constant 4096 : i32
// CHECK: aiex.npu.address_patch(%[[SMALL]] : i32) {addr = 119044 : ui32, arg_idx = 0 : i32}
module {
  aie.device(npu1) {
    %tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @alloc0 (%tile_0_0, MM2S, 0)
    aie.runtime_sequence(%arg0: memref<3000000000xi8>) {
      %t0 = aiex.dma_configure_task_for @alloc0 {
        aie.dma_bd(%arg0 : memref<3000000000xi8> offset = 2341785600 len = 64) {bd_id = 7 : i32}
        aie.end
      }
      aiex.dma_start_task(%t0)
      %t1 = aiex.dma_configure_task_for @alloc0 {
        aie.dma_bd(%arg0 : memref<3000000000xi8> offset = 4096 len = 64) {bd_id = 8 : i32}
        aie.end
      }
      aiex.dma_start_task(%t1)
    }
  }
}

// -----

// The offset is in elements: element 1170892800 of an i16 buffer is the same
// byte offset.

// CHECK-LABEL: aie.device(npu2)
// CHECK-NOT: : i64
// CHECK: %[[BIG2:.*]] = arith.constant -1953181696 : i32
// CHECK: aiex.npu.address_patch(%[[BIG2]] : i32) {addr = 119012 : ui32, arg_idx = 0 : i32}
module {
  aie.device(npu2) {
    %tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @alloc0 (%tile_0_0, MM2S, 0)
    aie.runtime_sequence(%arg0: memref<1500000000xi16>) {
      %t0 = aiex.dma_configure_task_for @alloc0 {
        aie.dma_bd(%arg0 : memref<1500000000xi16> offset = 1170892800 len = 64) {bd_id = 7 : i32}
        aie.end
      }
      aiex.dma_start_task(%t0)
    }
  }
}

// -----

// With a runtime length, the transfer is bounds-checked at dispatch from the
// same unsigned offset: the guard adds 2341785600 to the last element of the
// transfer, and the patch carries the same offset.

// CHECK-LABEL: aie.device(npu1)
// CHECK: %[[OFF:.*]] = arith.constant 2341785600 : i64
// CHECK: arith.addi %{{.*}}, %[[OFF]] : i64
// CHECK: cf.assert %{{.*}}, "a runtime DMA access runs past the end of its 3000000000-element host buffer"
// CHECK: %[[PATCH:.*]] = arith.constant -1953181696 : i32
// CHECK: aiex.npu.address_patch(%[[PATCH]] : i32) {addr = 118788 : ui32, arg_idx = 0 : i32}
module {
  aie.device(npu1) {
    %tile_0_0 = aie.tile(0, 0)
    aie.runtime_sequence(%arg0: memref<3000000000xi8>, %len: i32) {
      %t0 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
        aie.dma_bd(%arg0 : memref<3000000000xi8> offset = 2341785600 len = %len) {bd_id = 0 : i32}
        aie.end
      }
    }
  }
}

// -----

// The same offset given as an SSA constant: an i32 constant is read unsigned
// like the attribute, and an i64 constant keeps its value. Both patch the BD
// with 2341785600.

// CHECK-LABEL: aie.device(npu1)
// CHECK-NOT: arith.constant -1953181696 : i64
// CHECK: %[[A:.*]] = arith.constant -1953181696 : i32
// CHECK: aiex.npu.address_patch(%[[A]] : i32) {addr = 119012 : ui32, arg_idx = 0 : i32}
// CHECK: %[[B:.*]] = arith.constant -1953181696 : i32
// CHECK: aiex.npu.address_patch(%[[B]] : i32) {addr = 119044 : ui32, arg_idx = 0 : i32}
module {
  aie.device(npu1) {
    %tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @alloc0 (%tile_0_0, MM2S, 0)
    aie.runtime_sequence(%arg0: memref<3000000000xi8>) {
      %off32 = arith.constant -1953181696 : i32
      %off64 = arith.constant 2341785600 : i64
      %t0 = aiex.dma_configure_task_for @alloc0 {
        aie.dma_bd(%arg0 : memref<3000000000xi8> offset = %off32 : i32 len = 64) {bd_id = 7 : i32}
        aie.end
      }
      aiex.dma_start_task(%t0)
      %t1 = aiex.dma_configure_task_for @alloc0 {
        aie.dma_bd(%arg0 : memref<3000000000xi8> offset = %off64 : i64 len = 64) {bd_id = 8 : i32}
        aie.end
      }
      aiex.dma_start_task(%t1)
    }
  }
}

// -----

// An i32 SSA constant offset with a runtime length is bounds-checked from its
// unsigned value as well.

// CHECK-LABEL: aie.device(npu1)
// CHECK: %[[OFF2:.*]] = arith.constant 2341785600 : i64
// CHECK: arith.addi %{{.*}}, %[[OFF2]] : i64
// CHECK: cf.assert %{{.*}}, "a runtime DMA access runs past the end of its 3000000000-element host buffer"
// CHECK: %[[PATCH2:.*]] = arith.constant -1953181696 : i32
// CHECK: aiex.npu.address_patch(%[[PATCH2]] : i32) {addr = 118788 : ui32, arg_idx = 0 : i32}
module {
  aie.device(npu1) {
    %tile_0_0 = aie.tile(0, 0)
    aie.runtime_sequence(%arg0: memref<3000000000xi8>, %len: i32) {
      %off = arith.constant -1953181696 : i32
      %t0 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
        aie.dma_bd(%arg0 : memref<3000000000xi8> offset = %off : i32 len = %len) {bd_id = 0 : i32}
        aie.end
      }
    }
  }
}
