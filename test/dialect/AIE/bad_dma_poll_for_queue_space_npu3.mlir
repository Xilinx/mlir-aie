//===- bad_dma_poll_for_queue_space_npu3.mlir ------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --verify-diagnostics %s

// npu3 channels have task queues, but its cores cannot push to them.
module {
  aie.device(npu3) {
    %tile = aie.tile(0, 2)
    %core = aie.core(%tile) {
      // expected-error@+1 {{waits on a task queue, but the cores of this device cannot push DMA tasks}}
      aie.dma_poll_for_queue_space(S2MM : 0)
      aie.end
    }
  }
}
