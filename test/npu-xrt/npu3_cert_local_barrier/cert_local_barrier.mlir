// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Check that cert.local_barrier holds three jobs on one microcontroller until
// all three arrive. Each job logs one event before the barrier and one after
// it on tile (0, 2): it copies the id of the latest event from word 0 into its
// own link word, then writes its own id to word 0. None of these ops yields,
// so the host can follow the links back from word 0 to recover the order of
// all six events.
// The tile buffer starts at array address 0x600400; lock 0 is at 0x6AE000.

module {
  aie.device(npu3) {
    %shim = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_type = 0, pkt_id = 0>}
    %core = aie.tile(0, 2)

    aie.packet_flow(0) {
      aie.packet_source<%shim, Control32 : 0>
      aie.packet_dest<%shim, Controller32 : 0>
    } {keep_pkt_header = true, priority_route = true}

    %obuf = aie.buffer(%core) {sym_name = "obuf", address = 1024 : i32} : memref<16xi32> = dense<0>

    %lock_go = aie.lock(%core, 0) {init = 0 : i32, sym_name = "lock_go"}
    %lock_done = aie.lock(%core, 1) {init = 0 : i32, sym_name = "lock_done"}

    %c1_lock = arith.constant 1 : i32
    aie.mem(%core) {
      %0 = aie.dma_start(MM2S, 0, ^bb1, ^bb2)
    ^bb1:
      aie.use_lock(%lock_go, AcquireGreaterEqual, %c1_lock)
      aie.dma_bd(%obuf : memref<16xi32> offset = 0 len = 16)
      aie.use_lock(%lock_done, Release, %c1_lock)
      aie.next_bd ^bb2
    ^bb2:
      aie.end
    }

    aie.flow(%core, DMA : 0, %shim, DMA : 0)
    aie.shim_dma_allocation @out (%shim, S2MM, 0)

    // Jobs A, B and C share one page. Event ids are 0xA1/0xA2 for job A's
    // pre/post events, and so on; the links are in words 1..6.
    aiex.cert.page {
      aiex.cert.job(10) {
        aiex.cert.read32(0, 0x600400)
        aiex.cert.write32_d(0x600404, 0) {value_is_reg}
        aiex.cert.write32(0x600400, 0xA1)
        aiex.cert.local_barrier(lb0, 3)
        aiex.cert.read32(0, 0x600400)
        aiex.cert.write32_d(0x600410, 0) {value_is_reg}
        aiex.cert.write32(0x600400, 0xA2)
      }
      aiex.cert.job(11) {
        aiex.cert.read32(0, 0x600400)
        aiex.cert.write32_d(0x600408, 0) {value_is_reg}
        aiex.cert.write32(0x600400, 0xB1)
        aiex.cert.local_barrier(lb0, 3)
        aiex.cert.read32(0, 0x600400)
        aiex.cert.write32_d(0x600414, 0) {value_is_reg}
        aiex.cert.write32(0x600400, 0xB2)
      }
      aiex.cert.job(12) {
        aiex.cert.read32(0, 0x600400)
        aiex.cert.write32_d(0x60040C, 0) {value_is_reg}
        aiex.cert.write32(0x600400, 0xC1)
        aiex.cert.local_barrier(lb0, 3)
        aiex.cert.read32(0, 0x600400)
        aiex.cert.write32_d(0x600418, 0) {value_is_reg}
        aiex.cert.write32(0x600400, 0xC2)
      }
    }

    // Pages run in order, so lock 0 is released only after all three barrier
    // jobs have finished, and the tile DMA then sends the log to the host.
    aiex.cert.job(13) {
      aiex.cert.write32(0x6AE000, 1)
    }

    aie.runtime_sequence @sequence(%out: memref<16xi32>) {
      %t = aiex.dma_configure_task_for @out {
        aie.dma_bd(%out : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
    }
  }
}
