// RUN: aie-opt --aie-objectfifo-split %s | FileCheck %s

// Copyright (C) 2025 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// The runtime sequence issues the transfers at a shim end that registers no
// external buffers, so nothing is pooled there and the end is left dangling for
// the flow to reach.

module @shim {
  aie.device(npu1) {
    %shim = aie.tile(0, 0)
    %tile02 = aie.tile(0, 2)

    aie.objectfifo @of_in (%shim, {%tile02}, 2 : i32) : !aie.objectfifo<memref<16xi32>>

    aie.runtime_sequence(%arg0: memref<16xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @of_in {
        aie.dma_bd(%arg0 : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      aiex.dma_await_task(%mcpy_task_0)
    }
  }
}

// CHECK-LABEL: @shim
// CHECK-DAG:   %[[SHIM:.*]] = aie.tile(0, 0)
// CHECK-DAG:   %[[T02:.*]] = aie.tile(0, 2)
// CHECK-NOT: aie.objectfifo.pool @of_in__pool
// CHECK:   aie.route_endpoint @of_in__prod__dma(%[[SHIM]]) DMA {fifoName = "of_in"}
// CHECK:   aie.objectfifo.pool @of_in__cons__pool(%[[T02]]) {depth = 2 : i32, fifoName = "of_in"} : memref<16xi32>
// CHECK: aie.objectfifo.segment @s0 {offset = 0 : i32, size = 16 : i32}
// CHECK:   aie.objectfifo.dma_endpoint @of_in__cons__dma(%[[T02]]) fills @of_in__cons__pool
// CHECK:   aie.route from @of_in__prod__dma to [@of_in__cons__dma]
// CHECK:   aie.runtime_sequence
// CHECK:     %[[TASK:.*]] = aiex.dma_configure_task_for @of_in__prod__dma {
// CHECK:     aiex.dma_start_task(%[[TASK]])
// CHECK:     aiex.dma_await_task(%[[TASK]])
