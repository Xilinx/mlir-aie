// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt --split-input-file --aie-objectfifo-split --aie-generate-column-control-overlay="configuration=true adaptive=false" --aie-import-overlay --aie-annotate-shim-sharing %s | FileCheck %s

// CHECK-LABEL: @synced
// CHECK: aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan0
// CHECK-SAME: aie.shareable_with = [@a__prod__dma, @b__prod__dma]
// CHECK-LABEL: @unsynced
// CHECK: aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan0
// CHECK-SAME: aie.shareable_with = []

module {
  aie.device(npu2_1col) @transport {
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan0(%shim, MM2S, 0) {aie.is_ctrl_pkt_overlay}
  } {aie.is_ctrl_pkt_overlay}
  aie.device(npu2_1col) @synced {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan0(%shim, MM2S, 0) {aie.is_ctrl_pkt_overlay}
    aie.objectfifo @a(%shim, {%core}, 1 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @b(%shim, {%core}, 1 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%core) {
      %a = aie.objectfifo.acquire @a(Consume, 1) : memref<16xi32>
      %b = aie.objectfifo.acquire @b(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @a(Consume, 1)
      aie.objectfifo.release @b(Consume, 1)
      aie.end
    }
    aie.runtime_sequence @run(%input : memref<16xi32>) {
      %t_ctrl = aiex.dma_configure_task_for @ctrlpkt_col0_mm2s_chan0 {
        aie.dma_bd(%input : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t_ctrl)
      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      aiex.npu.sync(%c0, %c0, %c1, %c0, %c1, %c1) : i32, i32, i32, i32, i32, i32
      %t_a = aiex.dma_configure_task_for @a {
        aie.dma_bd(%input : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%t_a)
      %t_b = aiex.dma_configure_task_for @b {
        aie.dma_bd(%input : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%t_b)
    }
  } {overlay = @transport}
}


// -----

module {
  aie.device(npu2_1col) @transport {
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan0(%shim, MM2S, 0) {aie.is_ctrl_pkt_overlay}
  } {aie.is_ctrl_pkt_overlay}
  aie.device(npu2_1col) @unsynced {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan0(%shim, MM2S, 0) {aie.is_ctrl_pkt_overlay}
    aie.objectfifo @a(%shim, {%core}, 1 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @b(%shim, {%core}, 1 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%core) {
      %a = aie.objectfifo.acquire @a(Consume, 1) : memref<16xi32>
      %b = aie.objectfifo.acquire @b(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @a(Consume, 1)
      aie.objectfifo.release @b(Consume, 1)
      aie.end
    }
    aie.runtime_sequence @run(%input : memref<16xi32>) {
      %t_ctrl = aiex.dma_configure_task_for @ctrlpkt_col0_mm2s_chan0 {
        aie.dma_bd(%input : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t_ctrl)
      %t_a = aiex.dma_configure_task_for @a {
        aie.dma_bd(%input : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%t_a)
      %t_b = aiex.dma_configure_task_for @b {
        aie.dma_bd(%input : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%t_b)
    }
  } {overlay = @transport}
}

// -----

// CHECK-LABEL: @partially_synced
// CHECK: aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan0
// CHECK-SAME: aie.shareable_with = []

module {
  aie.device(npu2_1col) @transport {
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan0(%shim, MM2S, 0) {aie.is_ctrl_pkt_overlay}
  } {aie.is_ctrl_pkt_overlay}
  aie.device(npu2_1col) @partially_synced {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan0(%shim, MM2S, 0) {aie.is_ctrl_pkt_overlay}
    aie.objectfifo @a(%shim, {%core}, 1 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @b(%shim, {%core}, 1 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%core) {
      %a = aie.objectfifo.acquire @a(Consume, 1) : memref<16xi32>
      %b = aie.objectfifo.acquire @b(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @a(Consume, 1)
      aie.objectfifo.release @b(Consume, 1)
      aie.end
    }
    aie.runtime_sequence @run(%input : memref<16xi32>) {
      %t_ctrl0 = aiex.dma_configure_task_for @ctrlpkt_col0_mm2s_chan0 {
        aie.dma_bd(%input : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t_ctrl0)
      %t_ctrl1 = aiex.dma_configure_task_for @ctrlpkt_col0_mm2s_chan0 {
        aie.dma_bd(%input : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t_ctrl1)
      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      aiex.npu.sync(%c0, %c0, %c1, %c0, %c1, %c1) : i32, i32, i32, i32, i32, i32
      %t_a = aiex.dma_configure_task_for @a {
        aie.dma_bd(%input : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%t_a)
      %t_b = aiex.dma_configure_task_for @b {
        aie.dma_bd(%input : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%t_b)
    }
  } {overlay = @transport}
}
