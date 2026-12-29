//===- broadcast_to_two_shim_tiles.mlir ---------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-objectFifo-stateful-transform="skip-verify=true" --aie-objectFifo-unroll --split-input-file %s | FileCheck %s

// A compute tile broadcasting to two shim tiles. Each shim consumer is a
// different tile and channel, so each needs its own aie.shim_dma_allocation
// for the runtime to address.

// CHECK-LABEL: @twoShimConsumers
// Routing reaches both shim tiles.
// CHECK-DAG:     aie.flow(%{{.*}}tile_0_2, DMA : 0, %{{.*}}shim_noc_tile_2_0, DMA : 0)
// CHECK-DAG:     aie.flow(%{{.*}}tile_0_2, DMA : 0, %{{.*}}shim_noc_tile_3_0, DMA : 0)

// The first shim end keeps the fifo's own record name; the second gets one of
// its own rather than being folded into the first, which named the wrong tile.
// CHECK-DAG:     aie.shim_dma_allocation @of__shim_alloc(%{{.*}}shim_noc_tile_2_0, S2MM, 0)
// CHECK-DAG:     aie.shim_dma_allocation @of__shim_alloc1(%{{.*}}shim_noc_tile_3_0, S2MM, 0)

module @twoShimConsumers {
 aie.device(xcve2302) {
    %tile20 = aie.tile(2, 0)
    %tile30 = aie.tile(3, 0)
    %tile02 = aie.tile(0, 2)

    aie.objectfifo @of (%tile02, {%tile20, %tile30}, 2 : i32) : !aie.objectfifo<memref<16xi32>>

    %core02 = aie.core(%tile02) {
      %c0 = arith.constant 0 : index
      %v = arith.constant 7 : i32
      %e = aie.objectfifo.acquire @of (Produce, 1) : memref<16xi32>
      memref.store %v, %e[%c0] : memref<16xi32>
      aie.objectfifo.release @of (Produce, 1)
      aie.end
    }
 }
}

// -----

// A runtime sequence names the fifo, and the split points it at the fifo's
// last shim end. That end must resolve to the record for its own tile; before
// each shim end had its own record it was redirected to the first one, which
// named a different tile.

// CHECK-LABEL: @twoShimConsumersRuntime
// CHECK-DAG:     aie.shim_dma_allocation @of__shim_alloc(%{{.*}}shim_noc_tile_0_0, S2MM, 0)
// CHECK-DAG:     aie.shim_dma_allocation @of__shim_alloc1(%{{.*}}shim_noc_tile_1_0, S2MM, 0)
// CHECK-DAG:     %[[TASK:.*]] = aiex.dma_configure_task_for @of__shim_alloc1 {
// CHECK-DAG:     aiex.dma_start_task(%[[TASK]])
// CHECK-DAG:     aiex.dma_await_task(%[[TASK]])

module @twoShimConsumersRuntime {
 aie.device(npu1) {
    %shim0 = aie.tile(0, 0)
    %shim1 = aie.tile(1, 0)
    %tile02 = aie.tile(0, 2)

    aie.objectfifo @of (%tile02, {%shim0, %shim1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>

    %core02 = aie.core(%tile02) {
      %c0 = arith.constant 0 : index
      %v = arith.constant 7 : i32
      %e = aie.objectfifo.acquire @of (Produce, 1) : memref<16xi32>
      memref.store %v, %e[%c0] : memref<16xi32>
      aie.objectfifo.release @of (Produce, 1)
      aie.end
    }

    aie.runtime_sequence(%out : memref<16xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @of {
        aie.dma_bd(%out : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      aiex.dma_await_task(%mcpy_task_0)
    }
 }
}
