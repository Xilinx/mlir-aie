// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt --split-input-file --aie-place-tiles='ctrl-pkt-overlay=true' %s | FileCheck %s
// RUN: aie-opt --split-input-file --verify-diagnostics --aie-place-tiles='placer=sa_placer sa-seed=1 ctrl-pkt-overlay=true' %s | FileCheck %s
// RUN: aie-opt --split-input-file --aie-place-tiles='ctrl-pkt-overlay=true' --aie-objectfifo-split --aie-generate-column-control-overlay=configuration=true %s | FileCheck %s --check-prefix=OVERLAY
// RUN: aie-opt --split-input-file --aie-place-tiles='placer=sa_placer sa-seed=1 ctrl-pkt-overlay=true' --aie-objectfifo-split --aie-generate-column-control-overlay=configuration=true %s | FileCheck %s --check-prefix=OVERLAY

// Each case then gets the overlay channel the placers predicted.

// Unpacketed allocations hold both MM2S channels of the only shim tile, and
// the overlay can share one, so the placers put the output's shim end there.
// CHECK: aie.objectfifo @out(%{{.*}}, {%shim_noc_tile_0_0}
// OVERLAY: aie.shim_dma_allocation @a(%{{.*}}, MM2S, 0, <pkt_id = 0>)
// OVERLAY: aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan0

module {
  aie.device(npu2_1col) {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    %s = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.flow(%shim, DMA : 0, %c2, DMA : 0)
    aie.flow(%shim, DMA : 1, %c2, DMA : 1)
    aie.shim_dma_allocation @a(%shim, MM2S, 0)
    aie.shim_dma_allocation @b(%shim, MM2S, 1)
    aie.objectfifo @out(%c2, {%s}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.core(%c2) {
      %o = aie.objectfifo.acquire @out(Produce, 1) : memref<8xi32>
      aie.objectfifo.release @out(Produce, 1)
      aie.end
    }
    aie.runtime_sequence(%x: memref<8xi32>, %z: memref<8xi32>) {
      %a = aiex.dma_configure_task_for @a {
        aie.dma_bd(%x : memref<8xi32> offset = 0 len = 8)
        aie.end
      }
      aiex.dma_start_task(%a)
      aiex.dma_free_task(%a)
      %b = aiex.dma_configure_task_for @b {
        aie.dma_bd(%x : memref<8xi32> offset = 0 len = 8)
        aie.end
      }
      aiex.dma_start_task(%b)
      aiex.dma_free_task(%b)
      aiex.npu.dma_memcpy_nd(%z[0, 0, 0, 0][1, 1, 1, 8][0, 0, 0, 1]) {metadata = @out, id = 2 : i64, issue_token = true} : memref<8xi32>
      aiex.npu.dma_wait {symbol = @out}
    }
  }
}

// -----

// Packet-switched allocations hold both MM2S channels, and the overlay shares
// one with them.
// CHECK: aie.objectfifo @out(%{{.*}}, {%shim_noc_tile_0_0}
// OVERLAY: aie.shim_dma_allocation @a(%{{.*}}, MM2S, 0, <pkt_id = 1>)
// OVERLAY: aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan0

module {
  aie.device(npu2_1col) {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    %s = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.shim_dma_allocation @a(%shim, MM2S, 0, <pkt_type = 0, pkt_id = 1>)
    aie.shim_dma_allocation @b(%shim, MM2S, 1, <pkt_type = 0, pkt_id = 2>)
    aie.objectfifo @out(%c2, {%s}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.core(%c2) {
      %o = aie.objectfifo.acquire @out(Produce, 1) : memref<8xi32>
      aie.objectfifo.release @out(Produce, 1)
      aie.end
    }
    aie.runtime_sequence(%x: memref<8xi32>, %z: memref<8xi32>) {
      %a = aiex.dma_configure_task_for @a {
        aie.dma_bd(%x : memref<8xi32> offset = 0 len = 8)
        aie.end
      }
      aiex.dma_start_task(%a)
      aiex.dma_free_task(%a)
      %b = aiex.dma_configure_task_for @b {
        aie.dma_bd(%x : memref<8xi32> offset = 0 len = 8)
        aie.end
      }
      aiex.dma_start_task(%b)
      aiex.dma_free_task(%b)
      aiex.npu.dma_memcpy_nd(%z[0, 0, 0, 0][1, 1, 1, 8][0, 0, 0, 1]) {metadata = @out, id = 2 : i64, issue_token = true} : memref<8xi32>
      aiex.npu.dma_wait {symbol = @out}
    }
  }
}

// -----

// Another configuration's flow on channel 0 can be merged, so the placers put
// a packet-switched input there.
// CHECK: aie.objectfifo @in(%shim_noc_tile_0_0, {%{{.*}}}
// OVERLAY: aie.shim_dma_allocation @x(%{{.*}}, MM2S, 0, <pkt_id = 0>)
// OVERLAY: aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan0

module {
  aie.device(npu2_1col) @merges {
    %shim = aie.tile(0, 0)
    %c3 = aie.tile(0, 3)
    aie.flow(%shim, DMA : 0, %c3, DMA : 0)
    aie.shim_dma_allocation @x(%shim, MM2S, 0)
    aie.shim_dma_allocation @p(%shim, MM2S, 1) {plio = true}
  }
  aie.device(npu2_1col) @places {
    %s = aie.logical_tile<ShimNOCTile>(?, ?)
    %c = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @in(%s, {%c}, 2 : i32) {transport = #aie.transport<dma, packet = #aie.packet_info<>>, prod_port = #aie.end_port<DMA : 0>} : !aie.objectfifo<memref<16xi32>>
    aie.core(%c) {
      %a = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in(Consume, 1)
      aie.end
    }
    aie.runtime_sequence(%x : memref<16xi32>) {
      aiex.npu.dma_memcpy_nd(%x[0, 0, 0, 0][1, 1, 1, 16][0, 0, 0, 1]) {metadata = @in, id = 0 : i64, issue_token = true} : memref<16xi32>
      aiex.npu.dma_wait {symbol = @in}
    }
  }
}
