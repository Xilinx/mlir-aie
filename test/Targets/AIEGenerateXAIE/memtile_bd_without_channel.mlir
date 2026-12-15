//===- memtile_bd_without_channel.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: not aie-translate --aie-generate-xaie %s 2>&1 | FileCheck %s

// A memtile BD takes its BD number range from the channel that starts it.

// CHECK: error: 'aie.dma_bd' op is not reached from any aie.dma_start, so it has no channel
module {
  aie.device(xcve2802) {
    %t21 = aie.tile(2, 1)
    %buf = aie.buffer(%t21) {address = 1024 : i32, sym_name = "buf"} : memref<256xi32>
    %m = aie.memtile_dma(%t21) {
      %d = aie.dma_start(S2MM, 0, ^end, ^end)
    ^bd0:
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.next_bd ^end
    ^end:
      aie.end
    }
  }
}
