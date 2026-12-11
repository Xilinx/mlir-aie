// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Check direct and register-indirect CERT reads, all four combinations of
// immediate and register operands for WRITE_32_D, and MASK_WRITE_32 on tile
// (0, 2).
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

    aiex.cert.job(7) {
      // Seed two source words. Poll the first with full and partial masks.
      aiex.cert.write32(0x600400, 0x11112222)
      aiex.cert.maskpoll32(0x600400, 0xFFFFFFFF, 0x11112222)
      aiex.cert.maskpoll32(0x600400, 0xFFFF0000, 0x11110000)

      aiex.cert.write32(0x600404, 0x33334444)
      aiex.cert.maskpoll32(0x600404, 0xFFFFFFFF, 0x33334444)

      // Store addresses in words 8..11 so READ_32 can load them into registers.
      aiex.cert.write32(0x600420, 0x600404)
      aiex.cert.write32(0x600424, 0x600410)
      aiex.cert.write32(0x600428, 0x600414)
      aiex.cert.write32(0x60042C, 0x6AE010)

      // Echo a direct read and an indirect read into words 2 and 3.
      aiex.cert.read32(0, 0x600400)
      aiex.cert.write32_d(0x600408, 0) {value_is_reg}

      aiex.cert.read32(1, 0x600420)
      aiex.cert.read32_d(1, 2)
      aiex.cert.write32_d(0x60040C, 2) {value_is_reg}

      // Exercise the remaining WRITE_32_D operand modes in words 4..6.
      aiex.cert.read32(3, 0x600424)
      aiex.cert.write32_d(3, 1) {address_is_reg, value_is_reg}

      aiex.cert.read32(4, 0x600428)
      aiex.cert.write32_d(4, 0x55556666) {address_is_reg}

      aiex.cert.write32_d(0x600418, 0x77778888)

      // Overwrite lock 1 through a register-held address and echo its value.
      aiex.cert.write32(0x6AE010, 5)
      aiex.cert.maskpoll32(0x6AE010, 0xFFFFFFFF, 5)
      aiex.cert.read32(5, 0x60042C)
      aiex.cert.write32_d(5, 21) {address_is_reg}
      aiex.cert.read32(6, 0x6AE010)
      aiex.cert.write32_d(0x60041C, 6) {value_is_reg}

      // Mask-write word 12. The old word has bits inside the mask and the value
      // has bits outside it, so ignoring the mask, dropping the old bits, or
      // swapping mask and value all change the result.
      aiex.cert.write32(0x600430, 0x12345678)
      aiex.cert.maskwrite32(0x600430, 0x0FF00FF0, 0xABCDEF01)

      // Release lock 0 so the tile DMA can send the whole buffer to the host.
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
