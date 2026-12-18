//===- aie.mlir ------------------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// A memtile BD's fourth addressing dimension (d3) in a runtime task. Each
// 192-word frame is NCHW with shape [2][4][3][8]. The memtile MM2S BD, sizes
// [2, 2, 3, 8, 4] and strides [192, 96, 8, 1, 24], sends it in NHWC order: d0
// steps over C, d1 over W, d2 over H and d3 over N, below an iteration over
// the two frames.

module {
  aie.device(NPUDEVICE) {
    %tile_0_0 = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_type = 0, pkt_id = 2>}
    %tile_0_1 = aie.tile(0, 1) {controller_id = #aie.packet_info<pkt_type = 0, pkt_id = 1>}

    %buff = aie.buffer(%tile_0_1) {sym_name = "buff"} : memref<384xi32>

    aie.flow(%tile_0_0, DMA : 0, %tile_0_1, DMA : 0)
    aie.flow(%tile_0_1, DMA : 0, %tile_0_0, DMA : 0)

    // Task-completion tokens
    aie.packet_flow(0x1) {
      aie.packet_source<%tile_0_1, "TileControl" : 0>
      aie.packet_dest<%tile_0_0, "South" : 0>
    } {keep_pkt_header = true, priority_route = true}

    aie.packet_flow(0x2) {
      aie.packet_source<%tile_0_0, "TileControl" : 0>
      aie.packet_dest<%tile_0_0, "South" : 0>
    } {keep_pkt_header = true, priority_route = true}

    aie.runtime_sequence(%arg0: memref<384xi32>, %arg1: memref<384xi32>) {
      %t0 = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
        aie.dma_bd(%arg0 : memref<384xi32> offset = 0 len = 384) {bd_id = 0 : i32}
        aie.end
      }
      %t1 = aiex.dma_configure_task(%tile_0_1, S2MM, 0) {
        aie.dma_bd(%buff : memref<384xi32> offset = 0 len = 384) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t0)
      aiex.dma_start_task(%t1)
      aiex.dma_await_task(%t1)
      aiex.dma_free_task(%t0)

      // One BD execution per frame.
      %t2 = aiex.dma_configure_task(%tile_0_1, MM2S, 0) {
        aie.dma_bd(%buff : memref<384xi32> offset = 0 len = 192 sizes = [2, 2, 3, 8, 4] strides = [192, 96, 8, 1, 24]) {bd_id = 1 : i32}
        aie.end
      } {repeat_count = 1 : i32}
      %t3 = aiex.dma_configure_task(%tile_0_0, S2MM, 0) {
        aie.dma_bd(%arg1 : memref<384xi32> offset = 0 len = 192 sizes = [2, 1, 1, 192] strides = [192, 0, 0, 1]) {bd_id = 1 : i32}
        aie.end
      } {issue_token = true, repeat_count = 1 : i32}
      aiex.dma_start_task(%t2)
      aiex.dma_start_task(%t3)
      aiex.dma_await_task(%t3)
      aiex.dma_free_task(%t2)
    }
  }
}
