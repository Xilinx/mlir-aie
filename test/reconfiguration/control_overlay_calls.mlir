// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt --split-input-file --aie-generate-column-control-overlay="configuration=true " --aie-import-overlay --aie-annotate-shim-sharing --aie-assign-packet-ids --aie-objectfifo-allocate %s | FileCheck %s

// CHECK-LABEL: module @separate_configurations
// CHECK: aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan1
// CHECK: aie.shim_dma_allocation @a__shim_alloc(%{{.*}}, MM2S, 1, <pkt_id = {{[0-9]+}}>)
// CHECK: aie.shim_dma_allocation @b__shim_alloc(%{{.*}}, MM2S, 1, <pkt_id = {{[0-9]+}}>)
// CHECK-LABEL: module @one_configuration
// CHECK: aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan1
// CHECK: aie.shim_dma_allocation @a__shim_alloc(%{{.*}}, MM2S, 1, <pkt_id = {{[0-9]+}}>)
// CHECK: aie.shim_dma_allocation @b__shim_alloc(%{{.*}}, MM2S, 1, <pkt_id = {{[0-9]+}}>)

module @separate_configurations {
  aie.device(npu2_1col) @main {
    aie.runtime_sequence @dispatch(%input : memref<16xi32>) {
      aiex.configure @cfg {
        aiex.run @run_a(%input) : (memref<16xi32>)
      }
      aiex.configure @cfg {
        aiex.run @run_b(%input) : (memref<16xi32>)
        aiex.run @run_a(%input) : (memref<16xi32>)
      }
    }
  }
  aie.device(npu2_1col) @cfg {
    %shim = aie.tile(0, 0)
    %t2 = aie.tile(0, 2)
    %t3 = aie.tile(0, 3)
    aie.shim_dma_allocation @reserved(%shim, MM2S, 0)
    aie.route_endpoint @a(%shim) DMA
    aie.route_endpoint @a_out(%t2) Core {channelIndex = 0 : i32}
    aie.route from @a to [@a_out]
    aie.runtime_sequence @run_a(%input : memref<16xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @a {
        aie.dma_bd(%input : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      aiex.dma_await_task(%mcpy_task_0)
    }
    aie.route_endpoint @b(%shim) DMA
    aie.route_endpoint @b_out(%t3) Core {channelIndex = 0 : i32}
    aie.route from @b to [@b_out]
    aie.runtime_sequence @run_b(%input : memref<16xi32>) {
      %mcpy_task_1 = aiex.dma_configure_task_for @b {
        aie.dma_bd(%input : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_await_task(%mcpy_task_1)
    }
  }
}

// -----

module @one_configuration {
  aie.device(npu2_1col) @main {
    aie.runtime_sequence @dispatch(%input : memref<16xi32>) {
      aiex.configure @cfg {
        aiex.run @run_a(%input) : (memref<16xi32>)
        aiex.run @run_b(%input) : (memref<16xi32>)
        aiex.run @run_a(%input) : (memref<16xi32>)
      }
    }
  }
  aie.device(npu2_1col) @cfg {
    %shim = aie.tile(0, 0)
    %t2 = aie.tile(0, 2)
    %t3 = aie.tile(0, 3)
    aie.shim_dma_allocation @reserved(%shim, MM2S, 0)
    aie.route_endpoint @a(%shim) DMA
    aie.route_endpoint @a_out(%t2) Core {channelIndex = 0 : i32}
    aie.route from @a to [@a_out]
    aie.runtime_sequence @run_a(%input : memref<16xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @a {
        aie.dma_bd(%input : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      aiex.dma_await_task(%mcpy_task_0)
    }
    aie.route_endpoint @b(%shim) DMA
    aie.route_endpoint @b_out(%t3) Core {channelIndex = 0 : i32}
    aie.route from @b to [@b_out]
    aie.runtime_sequence @run_b(%input : memref<16xi32>) {
      %mcpy_task_1 = aiex.dma_configure_task_for @b {
        aie.dma_bd(%input : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_await_task(%mcpy_task_1)
    }
  }
}
