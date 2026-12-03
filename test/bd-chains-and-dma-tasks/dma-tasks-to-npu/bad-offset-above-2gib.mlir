//===- bad-offset-above-2gib.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --verify-diagnostics --aie-dma-tasks-to-npu %s

// An unsigned offset of 2^31 elements or more is still bounds-checked: one at
// the end of the host buffer is refused at compile time.

module {
  aie.device(npu1) {
    %tile_0_0 = aie.tile(0, 0)
    aie.runtime_sequence(%arg0: memref<3000000000xi8>, %len: i32) {
      %t0 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
        // expected-error @+1 {{a runtime DMA access runs past the end of its 3000000000-element host buffer}}
        aie.dma_bd(%arg0 : memref<3000000000xi8> offset = 3000000000 len = %len) {bd_id = 0 : i32}
        aie.end
      }
    }
  }
}
