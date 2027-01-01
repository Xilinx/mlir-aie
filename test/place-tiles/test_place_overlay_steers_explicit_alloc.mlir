// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt --split-input-file --aie-place-tiles='ctrl-pkt-overlay=true' %s | FileCheck %s
// RUN: aie-opt --split-input-file --aie-place-tiles='ctrl-pkt-overlay=true' --aie-objectfifo-split --aie-generate-column-control-overlay=configuration=true %s | FileCheck %s --check-prefix=OVERLAY

// The input pins channel 1, so in column 0 the overlay needs @a's channel 0.
// The sequential placer keeps the input there only if the overlay can share it.

// CHECK-LABEL: aie.device(npu2) @shareable
// CHECK: aie.objectfifo @in(%shim_noc_tile_0_0,
// OVERLAY-LABEL: aie.device(npu2) @shareable
// OVERLAY: aie.shim_dma_allocation @a(%{{.*}}, MM2S, 0, <pkt_id = 0>)
// OVERLAY: aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan0

module {
  aie.device(npu2) @shareable {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    %c3 = aie.tile(0, 3)
    %s = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.flow(%shim, DMA : 0, %c3, DMA : 0)
    aie.shim_dma_allocation @a(%shim, MM2S, 0)
    aie.objectfifo @in(%s, {%c2}, 2 : i32) {prod_port = #aie.end_port<DMA : 1>} : !aie.objectfifo<memref<16xi32>>
    aie.core(%c2) {
      %x = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in(Consume, 1)
      aie.end
    }
    aie.runtime_sequence(%x: memref<16xi32>) {
      %t = aiex.dma_configure_task_for @a {
        aie.dma_bd(%x : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%t)

      aiex.dma_free_task(%t)
      aiex.npu.dma_memcpy_nd(%x[0, 0, 0, 0][1, 1, 1, 16][0, 0, 0, 1]) {metadata = @in, id = 1 : i64, issue_token = true} : memref<16xi32>
      aiex.npu.dma_wait {symbol = @in}
    }
  }
}

// -----

// @a's transfer is in flight when the overlay sends, so the input moves to
// column 1.

// CHECK-LABEL: aie.device(npu2) @in_flight
// CHECK: aie.objectfifo @in(%shim_noc_tile_1_0,

module {
  aie.device(npu2) @in_flight {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    %c3 = aie.tile(0, 3)
    %s = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.flow(%shim, DMA : 0, %c3, DMA : 0)
    aie.shim_dma_allocation @a(%shim, MM2S, 0)
    aie.objectfifo @in(%s, {%c2}, 2 : i32) {prod_port = #aie.end_port<DMA : 1>} : !aie.objectfifo<memref<16xi32>>
    aie.core(%c2) {
      %x = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in(Consume, 1)
      aie.end
    }
    aie.runtime_sequence(%x: memref<16xi32>) {
      %t = aiex.dma_configure_task_for @a {
        aie.dma_bd(%x : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%t)
      aiex.control_packet {address = 126976 : ui32, data = array<i32: 0>, opcode = 0 : i32, stream_id = 0 : i32}
      aiex.dma_free_task(%t)
      aiex.npu.dma_memcpy_nd(%x[0, 0, 0, 0][1, 1, 1, 16][0, 0, 0, 1]) {metadata = @in, id = 1 : i64, issue_token = true} : memref<16xi32>
      aiex.npu.dma_wait {symbol = @in}
    }
  }
}
