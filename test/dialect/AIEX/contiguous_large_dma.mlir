//===- contiguous_large_dma.mlir --------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Positive tests: verify that contiguous ND accesses with d0 or d1 > 1023
// are accepted and lowered to linear mode.
//
// Contiguous patterns are those where innermost stride == 1 and each outer
// stride equals the product of inner sizes; they are linearized by the
// compiler so the 10-bit ND wrap-size limit does not apply.
//
//===----------------------------------------------------------------------===//

// After aie-dma-tasks-to-npu, a contiguous shim BD with d0/d1 > 1023
// is lowered to linear mode (d0_size=d1_size=0).
//
// RUN: aie-opt --pass-pipeline='any(aie.device(aie-dma-tasks-to-npu))' \
// RUN:   --split-input-file %s | FileCheck %s --check-prefix=LOWER

// LOWER-LABEL: aie.device(npu1)
// LOWER:         aie.runtime_sequence @tasks_to_npu_large
// -- aiex.npu.writebd is emitted (the BD was lowered to hardware registers):
// LOWER:           aiex.npu.writebd
// -- Linear mode: d0_size and d1_size must both be 0 (unused in linear mode);
// -- buffer_length carries the full 2073600-element transfer count.
// LOWER-SAME:        buffer_length = 2073600
// LOWER-SAME:        d0_size = 0
// LOWER-SAME:        d1_size = 0
module {
  aie.device(npu1) {
    %shim_noc_tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @of_fromMem (%shim_noc_tile_0_0, MM2S, 0)
    aie.runtime_sequence @tasks_to_npu_large(%arg0: memref<2073600xi32>) {
      %0 = aiex.dma_configure_task(%shim_noc_tile_0_0, MM2S, 0) {
        // 1080 x 1920 i32: d0=1920 > 1023, d1=1080 > 1023, contiguous.
        // aie-dma-tasks-to-npu must lower to linear mode (d0_size=d1_size=0).
        aie.dma_bd(%arg0 : memref<2073600xi32> offset = 0 len = 2073600 sizes = [1080, 1920] strides = [1920, 1])
          {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%0)
      aiex.dma_await_task(%0)
    }
  }
}
