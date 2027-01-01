// RUN: aie-opt --split-input-file --aie-objectfifo-allocate --verify-diagnostics %s -o /dev/null

// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// A receiving endpoint takes the channel of a runtime task that configures it
// by index only if no static program holds the channel: here an aie.dma_start
// of the tile's program does, so the endpoint's channel is still in use.
module @static_program {
  // expected-remark @+1 {{could not find a spill-aware allocation}}
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mt = aie.tile(0, 1)
    %b = aie.buffer(%mt) {sym_name = "b"} : memref<64xi32>
    %l = aie.lock(%mt, 0) {init = 1 : i32}
    aie.route_endpoint @in(%shim) DMA {channelIndex = 0 : i32, fifoName = "in"}
    // expected-error @+1 {{pinned S2MM DMA channel 0 is out of range or already in use on this tile}}
    aie.route_endpoint @rx(%mt) DMA {channelIndex = 0 : i32}
    aie.route from @in to [@rx] {packet = #aie.packet_info<pkt_id = 2>}
    aie.memtile_dma(%mt) {
      %c1 = arith.constant 1 : i32
      // expected-note @+1 {{pre-existing aie.dma_start reserves DMA channel 0}}
      aie.dma_start(S2MM, 0, ^bd0, ^end)
    ^bd0:
      aie.use_lock(%l, AcquireGreaterEqual, %c1)
      aie.dma_bd(%b : memref<64xi32> offset = 0 len = 64)
      aie.use_lock(%l, Release, %c1)
      aie.next_bd ^bd0
    ^end:
      aie.end
    }
    aie.runtime_sequence @seq(%a: memref<64xi32>) {
      %c1 = arith.constant 1 : i32
      %t = aiex.dma_configure_task(%mt, S2MM, 0) {
        aie.use_lock(%l, AcquireGreaterEqual, %c1)
        aie.dma_bd(%b : memref<64xi32> offset = 0 len = 64)
        aie.use_lock(%l, Release, %c1)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
    }
  }
}

// -----

// A sending task carries no route's packet header, so a source endpoint on the
// channel of a task that sends by index does not take it.
module @sending_task {
  // expected-remark @+1 {{could not find a spill-aware allocation}}
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mt = aie.tile(0, 1)
    %b = aie.buffer(%mt) {sym_name = "b"} : memref<64xi32>
    %l = aie.lock(%mt, 0) {init = 1 : i32}
    // expected-error @+1 {{pinned MM2S DMA channel 0 is out of range or already in use on this tile}}
    aie.route_endpoint @tx(%mt) DMA {channelIndex = 0 : i32}
    aie.route_endpoint @out(%shim) DMA {channelIndex = 0 : i32, fifoName = "out"}
    aie.route from @tx to [@out] {packet = #aie.packet_info<pkt_id = 2>}
    aie.runtime_sequence @seq(%a: memref<64xi32>) {
      %c1 = arith.constant 1 : i32
      // expected-note @+1 {{pre-existing aiex.dma_configure_task reserves DMA channel 0}}
      %t = aiex.dma_configure_task(%mt, MM2S, 0) {
        aie.use_lock(%l, AcquireGreaterEqual, %c1)
        aie.dma_bd(%b : memref<64xi32> offset = 0 len = 64)
        aie.use_lock(%l, Release, %c1)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
    }
  }
}
