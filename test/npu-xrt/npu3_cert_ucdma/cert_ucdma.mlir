// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Check chained asynchronous and single-descriptor synchronous uC-DMA writes.
// Tail words sampled by the uC distinguish wait ordering from eventual delivery.
// The tile buffer starts at array address 0x600400; lock 0 is at 0x6AE000.

module {
  aie.device(npu3) {
    memref.global "private" constant @ucdma_big : memref<256xi32> = dense<0xA5A5A501>

    memref.global "private" constant @ucdma_tail : memref<16xi32> = dense<[
      0x11110001, 0x11110002, 0x11110003, 0x11110004,
      0x11110005, 0x11110006, 0x11110007, 0x11110008,
      0x11110009, 0x1111000A, 0x1111000B, 0x1111000C,
      0x1111000D, 0x1111000E, 0x1111000F, 0x11110010]>

    memref.global "private" constant @ucdma_sync : memref<16xi32> = dense<[
      0x22220001, 0x22220002, 0x22220003, 0x22220004,
      0x22220005, 0x22220006, 0x22220007, 0x22220008,
      0x22220009, 0x2222000A, 0x2222000B, 0x2222000C,
      0x2222000D, 0x2222000E, 0x2222000F, 0x22220010]>

    // Chain two transfers from control-page constants into tile data memory.
    aiex.cert.uc_dma_chain @chain_async {
      aiex.cert.uc_dma_bd @ucdma_big, 0x600500, 256, true
      aiex.cert.uc_dma_bd @ucdma_tail, 0x600900, 16, false
    }
    aiex.cert.uc_dma_chain @chain_sync {
      aiex.cert.uc_dma_bd @ucdma_sync, 0x600A00, 16, false
    }

    %shim = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_type = 0, pkt_id = 0>}
    %core = aie.tile(0, 2)

    aie.packet_flow(0) {
      aie.packet_source<%shim, Control32 : 0>
      aie.packet_dest<%shim, Controller32 : 0>
    } {keep_pkt_header = true, priority_route = true}

    %obuf = aie.buffer(%core) {sym_name = "obuf", address = 1024 : i32} : memref<512xi32> = dense<0>

    %lock_go = aie.lock(%core, 0) {init = 0 : i32, sym_name = "lock_go"}
    %lock_done = aie.lock(%core, 1) {init = 0 : i32, sym_name = "lock_done"}

    %c1_lock = arith.constant 1 : i32
    aie.mem(%core) {
      %0 = aie.dma_start(MM2S, 0, ^bb1, ^bb2)
    ^bb1:
      aie.use_lock(%lock_go, AcquireGreaterEqual, %c1_lock)
      aie.dma_bd(%obuf : memref<512xi32> offset = 0 len = 512)
      aie.use_lock(%lock_done, Release, %c1_lock)
      aie.next_bd ^bb2
    ^bb2:
      aie.end
    }

    aie.flow(%core, DMA : 0, %shim, DMA : 0)
    aie.shim_dma_allocation @out (%shim, S2MM, 0)

    aiex.cert.job(7) {
      // Mark each destination before the transfers so a skipped write is visible.
      aiex.cert.write32(0x600500, 0x0BAD0001)   // obuf[64],  @chain_async BD0
      aiex.cert.write32(0x600900, 0x0BAD0002)   // obuf[320], @chain_async BD1
      aiex.cert.write32(0x600A00, 0x0BAD0003)   // obuf[384], @chain_sync

      aiex.cert.uc_dma_write_des(0, @chain_async)
      aiex.cert.wait_uc_dma(0)

      // Read both tails immediately after the wait, before polling either destination.
      aiex.cert.read32(1, 0x6008FC)
      aiex.cert.write32_d(0x600400, 1) {value_is_reg}
      aiex.cert.read32(2, 0x60093C)
      aiex.cert.write32_d(0x600404, 2) {value_is_reg}

      aiex.cert.maskpoll32(0x600500, 0xFFFFFFFF, 0xA5A5A501)
      aiex.cert.maskpoll32(0x600900, 0xFFFFFFFF, 0x11110001)

      // Sample the final word as soon as the blocking transfer returns.
      aiex.cert.uc_dma_write_des_sync(@chain_sync)
      aiex.cert.read32(3, 0x600A3C)
      aiex.cert.write32_d(0x600408, 3) {value_is_reg}
      aiex.cert.maskpoll32(0x600A00, 0xFFFFFFFF, 0x22220001)

      // Release lock 0 so the tile DMA can send the whole buffer to the host.
      aiex.cert.write32(0x6AE000, 1)
    }

    aie.runtime_sequence @sequence(%out: memref<512xi32>) {
      %t = aiex.dma_configure_task_for @out {
        aie.dma_bd(%out : memref<512xi32> offset = 0 len = 512) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
    }
  }
}
