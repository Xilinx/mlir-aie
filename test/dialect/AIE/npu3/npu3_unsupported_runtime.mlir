//===- npu3_unsupported_runtime.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Unsupported AIE4 runtime lowerings: control/trace BDs in DMA tasks.

// RUN: not aie-opt --split-input-file --aie-dma-tasks-to-npu %s 2>&1 | FileCheck %s --check-prefix=TASK
// TASK: error: 'aie.dma_bd' op cannot write a buffer descriptor for a ControlMM2S channel from the runtime sequence yet

aie.device(npu3) {
  %shim = aie.tile(0, 0)
  aie.runtime_sequence @control_task(%arg0 : memref<256xi32>) {
    %task = aiex.dma_configure_task(%shim, ControlMM2S, 0) {
      aie.dma_bd(%arg0 : memref<256xi32> offset = 0 len = 256) {bd_id = 0 : i32}
      aie.end
    }
  }
}
