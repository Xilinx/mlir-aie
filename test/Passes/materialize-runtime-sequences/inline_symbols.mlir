//===- inline_symbols.mlir -------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2025 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-materialize-runtime-sequences %s | FileCheck %s

// Test that symbol definitions (like shim_dma_allocation) are properly preserved
// when inlining runtime sequences from other devices

module {
  aie.device(npu2) @main {
    %tile00 = aie.tile(0, 0)
    
    // CHECK-LABEL: aie.runtime_sequence @main_seq
    aie.runtime_sequence @main_seq(%arg0: memref<64xi32>) {
      // CHECK: aiex.npu.load_pdi {device_ref = @config_with_symbols}
      // CHECK: %[[TASK:.*]] = aiex.dma_configure_task_for @buffer_in {
      // CHECK:   aie.dma_bd(%[[ARG0:.*]] : memref<64xi32> offset = 0 len = 64) {bd_id = 0 : i32}
      // CHECK:   aie.end
      // CHECK: }
      // CHECK: aiex.dma_start_task(%[[TASK]])
      // CHECK: aiex.dma_free_task(%[[TASK]])
      aiex.configure @config_with_symbols {
        aiex.run @seq_with_dma(%arg0) : (memref<64xi32>)
      }
    }
  }
  
  // CHECK: aie.device(npu2) @config_with_symbols
  aie.device(npu2) @config_with_symbols {
    %tile20 = aie.tile(2, 0)
    // CHECK: aie.shim_dma_allocation @buffer_in
    aie.shim_dma_allocation @buffer_in(%tile20, S2MM, 0)
    
    aie.runtime_sequence @seq_with_dma(%arg0: memref<64xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @buffer_in {
        aie.dma_bd(%arg0 : memref<64xi32> offset = 0 len = 64) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_0)
    }
  }
}
