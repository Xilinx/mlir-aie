//===- hoist-tile.mlir -----------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-substitute-shim-dma-allocations %s | FileCheck %s

// A shim tile defined after the sequence is moved to the start of the device
// body so the new configure op can use it. Its other uses keep the same op.

// CHECK-LABEL: aie.device(npu1_1col) @after
// CHECK-NEXT:    %[[T:.*]] = aie.tile(0, 0)
// CHECK-NEXT:    aie.runtime_sequence
// CHECK:           aiex.dma_configure_task(%[[T]], MM2S, 0)
// CHECK:         %[[C:.*]] = aie.tile(0, 2)
// CHECK:         aie.flow(%[[T]], DMA : 0, %[[C]], DMA : 0)
// CHECK:         aie.shim_dma_allocation @alloc(%[[T]], MM2S, 0)
module {
  aie.device(npu1_1col) @after {
    aie.runtime_sequence(%arg0: memref<64xi32>) {
      %t = aiex.dma_configure_task_for @alloc {
        aie.dma_bd(%arg0 : memref<64xi32> offset = 0 len = 64)
        aie.end
      }
      aiex.dma_start_task(%t)
      aiex.dma_free_task(%t)
    }
    %tile = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    aie.flow(%tile, DMA : 0, %core, DMA : 0)
    aie.shim_dma_allocation @alloc (%tile, MM2S, 0)
  }
}

// -----

// A shim tile that already dominates the sequence stays where it is.

// CHECK-LABEL: aie.device(npu1_1col) @before
// CHECK-NEXT:    aie.tile(0, 2)
// CHECK-NEXT:    %[[T:.*]] = aie.tile(0, 0)
// CHECK-NEXT:    aie.runtime_sequence
// CHECK:           aiex.dma_configure_task(%[[T]], MM2S, 0)
module {
  aie.device(npu1_1col) @before {
    %core = aie.tile(0, 2)
    %tile = aie.tile(0, 0)
    aie.runtime_sequence(%arg0: memref<64xi32>) {
      %t = aiex.dma_configure_task_for @alloc {
        aie.dma_bd(%arg0 : memref<64xi32> offset = 0 len = 64)
        aie.end
      }
      aiex.dma_start_task(%t)
      aiex.dma_free_task(%t)
    }
    aie.shim_dma_allocation @alloc (%tile, MM2S, 0)
  }
}

// -----

// A configure op nested in a loop inside the sequence.

// CHECK-LABEL: aie.device(npu1_1col) @nested
// CHECK-NEXT:    %[[T:.*]] = aie.tile(0, 0)
// CHECK-NEXT:    aie.runtime_sequence
// CHECK:           scf.for
// CHECK:             aiex.dma_configure_task(%[[T]], MM2S, 0)
module {
  aie.device(npu1_1col) @nested {
    aie.runtime_sequence(%arg0: memref<64xi32>) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      scf.for %i = %c0 to %c4 step %c1 {
        %t = aiex.dma_configure_task_for @alloc {
          aie.dma_bd(%arg0 : memref<64xi32> offset = 0 len = 64)
          aie.end
        }
        aiex.dma_start_task(%t)
        aiex.dma_free_task(%t)
      }
    }
    %tile = aie.tile(0, 0)
    aie.shim_dma_allocation @alloc (%tile, MM2S, 0)
  }
}

// -----

// Two sequences share the tile; both configure ops use the one moved op.

// CHECK-LABEL: aie.device(npu1_1col) @two_sequences
// CHECK-NEXT:    %[[T:.*]] = aie.tile(0, 0)
// CHECK:         aie.runtime_sequence @seq_a
// CHECK:           aiex.dma_configure_task(%[[T]], MM2S, 0)
// CHECK:         aie.runtime_sequence @seq_b
// CHECK:           aiex.dma_configure_task(%[[T]], S2MM, 0)
// CHECK-NOT:     aie.tile
module {
  aie.device(npu1_1col) @two_sequences {
    aie.runtime_sequence @seq_a(%arg0: memref<64xi32>) {
      %t = aiex.dma_configure_task_for @out {
        aie.dma_bd(%arg0 : memref<64xi32> offset = 0 len = 64)
        aie.end
      }
      aiex.dma_start_task(%t)
      aiex.dma_free_task(%t)
    }
    aie.runtime_sequence @seq_b(%arg0: memref<64xi32>) {
      %t = aiex.dma_configure_task_for @in {
        aie.dma_bd(%arg0 : memref<64xi32> offset = 0 len = 64)
        aie.end
      }
      aiex.dma_start_task(%t)
      aiex.dma_free_task(%t)
    }
    %tile = aie.tile(0, 0)
    aie.shim_dma_allocation @out (%tile, MM2S, 0)
    aie.shim_dma_allocation @in (%tile, S2MM, 0)
  }
}
