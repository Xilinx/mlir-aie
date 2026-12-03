//===- shim_bd_pool_limit_aie4.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --canonicalize %s | FileCheck %s
// CHECK: aie.device

// AIE4 shim MM2S 0 and 1 share BDs 0-15: 8 + 8 = 16, at the limit.
aie.device(npu3) {
  %t1 = aie.tile(0, 0)
  %buf = aie.external_buffer : memref<256xi32>
  %mem = aie.shim_dma(%t1) {
    %dma0 = aie.dma_start("MM2S", 0, ^a0, ^ch1_start)
    ^a0:
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.next_bd ^a1
    ^a1:
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.next_bd ^a2
    ^a2:
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.next_bd ^a3
    ^a3:
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.next_bd ^a4
    ^a4:
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.next_bd ^a5
    ^a5:
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.next_bd ^a6
    ^a6:
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.next_bd ^a7
    ^a7:
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.next_bd ^a7
    ^ch1_start:
      %dma1 = aie.dma_start("MM2S", 1, ^b0, ^end)
    ^b0:
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.next_bd ^b1
    ^b1:
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.next_bd ^b2
    ^b2:
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.next_bd ^b3
    ^b3:
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.next_bd ^b4
    ^b4:
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.next_bd ^b5
    ^b5:
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.next_bd ^b6
    ^b6:
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.next_bd ^b7
    ^b7:
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.next_bd ^b7
    ^end:
      aie.end
  }
}
