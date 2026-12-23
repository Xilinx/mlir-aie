//===- aie4-queue-depth.mlir -----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// AIE4 task queues: 16 on shim MM2S, 8 on Ctrl MM2S. The overflowing push
// reuses BD 0 via dma_free_task.

// RUN: aie-opt --aie-assign-runtime-sequence-bd-ids='enforce-queue-depth=false warn-unreleased-transfers=false warn-unsafe-bd-reuse=false' \
// RUN:         --verify-diagnostics --split-input-file %s

// Sixteen pushes fill a shim MM2S queue without overflowing it.
aie.device(npu3) {
  %tile_0_0 = aie.tile(0, 0)
  aie.runtime_sequence @mm2s_at_limit(%arg0: memref<1024xi32>) {
    %t0 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 0 : i32}
      aie.end
    }
    aiex.dma_start_task(%t0)
    %t1 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 1 : i32}
      aie.end
    }
    aiex.dma_start_task(%t1)
    %t2 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 2 : i32}
      aie.end
    }
    aiex.dma_start_task(%t2)
    %t3 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 3 : i32}
      aie.end
    }
    aiex.dma_start_task(%t3)
    %t4 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 4 : i32}
      aie.end
    }
    aiex.dma_start_task(%t4)
    %t5 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 5 : i32}
      aie.end
    }
    aiex.dma_start_task(%t5)
    %t6 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 6 : i32}
      aie.end
    }
    aiex.dma_start_task(%t6)
    %t7 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 7 : i32}
      aie.end
    }
    aiex.dma_start_task(%t7)
    %t8 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 8 : i32}
      aie.end
    }
    aiex.dma_start_task(%t8)
    %t9 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 9 : i32}
      aie.end
    }
    aiex.dma_start_task(%t9)
    %t10 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 10 : i32}
      aie.end
    }
    aiex.dma_start_task(%t10)
    %t11 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 11 : i32}
      aie.end
    }
    aiex.dma_start_task(%t11)
    %t12 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 12 : i32}
      aie.end
    }
    aiex.dma_start_task(%t12)
    %t13 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 13 : i32}
      aie.end
    }
    aiex.dma_start_task(%t13)
    %t14 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 14 : i32}
      aie.end
    }
    aiex.dma_start_task(%t14)
    %t15 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 15 : i32}
      aie.end
    }
    aiex.dma_start_task(%t15)
  }
}

// -----

// The seventeenth push on a shim MM2S channel finds the 16-deep queue full.
aie.device(npu3) {
  %tile_0_0 = aie.tile(0, 0)
  aie.runtime_sequence @mm2s_past_limit(%arg0: memref<1024xi32>) {
    %t0 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 0 : i32}
      aie.end
    }
    aiex.dma_start_task(%t0)
    %t1 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 1 : i32}
      aie.end
    }
    aiex.dma_start_task(%t1)
    %t2 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 2 : i32}
      aie.end
    }
    aiex.dma_start_task(%t2)
    %t3 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 3 : i32}
      aie.end
    }
    aiex.dma_start_task(%t3)
    %t4 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 4 : i32}
      aie.end
    }
    aiex.dma_start_task(%t4)
    %t5 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 5 : i32}
      aie.end
    }
    aiex.dma_start_task(%t5)
    %t6 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 6 : i32}
      aie.end
    }
    aiex.dma_start_task(%t6)
    %t7 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 7 : i32}
      aie.end
    }
    aiex.dma_start_task(%t7)
    %t8 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 8 : i32}
      aie.end
    }
    aiex.dma_start_task(%t8)
    %t9 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 9 : i32}
      aie.end
    }
    aiex.dma_start_task(%t9)
    %t10 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 10 : i32}
      aie.end
    }
    aiex.dma_start_task(%t10)
    %t11 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 11 : i32}
      aie.end
    }
    aiex.dma_start_task(%t11)
    %t12 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 12 : i32}
      aie.end
    }
    aiex.dma_start_task(%t12)
    %t13 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 13 : i32}
      aie.end
    }
    aiex.dma_start_task(%t13)
    %t14 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 14 : i32}
      aie.end
    }
    aiex.dma_start_task(%t14)
    %t15 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 15 : i32}
      aie.end
    }
    aiex.dma_start_task(%t15)
    aiex.dma_free_task(%t0)
    %t16 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 0 : i32}
      aie.end
    }
    // expected-warning@+1 {{whose task queue is only 16 deep, with 16 push(es) not yet known to have completed}}
    aiex.dma_start_task(%t16)
  }
}

// -----

// Eight pushes fill the Ctrl MM2S queue without overflowing it.
aie.device(npu3) {
  %tile_0_0 = aie.tile(0, 0)
  aie.runtime_sequence @ctrl_at_limit(%arg0: memref<1024xi32>) {
    %t0 = aiex.dma_configure_task(%tile_0_0, ControlMM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 0 : i32}
      aie.end
    }
    aiex.dma_start_task(%t0)
    %t1 = aiex.dma_configure_task(%tile_0_0, ControlMM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 1 : i32}
      aie.end
    }
    aiex.dma_start_task(%t1)
    %t2 = aiex.dma_configure_task(%tile_0_0, ControlMM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 2 : i32}
      aie.end
    }
    aiex.dma_start_task(%t2)
    %t3 = aiex.dma_configure_task(%tile_0_0, ControlMM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 3 : i32}
      aie.end
    }
    aiex.dma_start_task(%t3)
    %t4 = aiex.dma_configure_task(%tile_0_0, ControlMM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 4 : i32}
      aie.end
    }
    aiex.dma_start_task(%t4)
    %t5 = aiex.dma_configure_task(%tile_0_0, ControlMM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 5 : i32}
      aie.end
    }
    aiex.dma_start_task(%t5)
    %t6 = aiex.dma_configure_task(%tile_0_0, ControlMM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 6 : i32}
      aie.end
    }
    aiex.dma_start_task(%t6)
    %t7 = aiex.dma_configure_task(%tile_0_0, ControlMM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 7 : i32}
      aie.end
    }
    aiex.dma_start_task(%t7)
  }
}

// -----

// The ninth push on Ctrl MM2S finds its 8-deep queue full.
aie.device(npu3) {
  %tile_0_0 = aie.tile(0, 0)
  aie.runtime_sequence @ctrl_past_limit(%arg0: memref<1024xi32>) {
    %t0 = aiex.dma_configure_task(%tile_0_0, ControlMM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 0 : i32}
      aie.end
    }
    aiex.dma_start_task(%t0)
    %t1 = aiex.dma_configure_task(%tile_0_0, ControlMM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 1 : i32}
      aie.end
    }
    aiex.dma_start_task(%t1)
    %t2 = aiex.dma_configure_task(%tile_0_0, ControlMM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 2 : i32}
      aie.end
    }
    aiex.dma_start_task(%t2)
    %t3 = aiex.dma_configure_task(%tile_0_0, ControlMM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 3 : i32}
      aie.end
    }
    aiex.dma_start_task(%t3)
    %t4 = aiex.dma_configure_task(%tile_0_0, ControlMM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 4 : i32}
      aie.end
    }
    aiex.dma_start_task(%t4)
    %t5 = aiex.dma_configure_task(%tile_0_0, ControlMM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 5 : i32}
      aie.end
    }
    aiex.dma_start_task(%t5)
    %t6 = aiex.dma_configure_task(%tile_0_0, ControlMM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 6 : i32}
      aie.end
    }
    aiex.dma_start_task(%t6)
    %t7 = aiex.dma_configure_task(%tile_0_0, ControlMM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 7 : i32}
      aie.end
    }
    aiex.dma_start_task(%t7)
    aiex.dma_free_task(%t0)
    %t8 = aiex.dma_configure_task(%tile_0_0, ControlMM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 64) {bd_id = 0 : i32}
      aie.end
    }
    // expected-warning@+1 {{whose task queue is only 8 deep, with 8 push(es) not yet known to have completed}}
    aiex.dma_start_task(%t8)
  }
}
