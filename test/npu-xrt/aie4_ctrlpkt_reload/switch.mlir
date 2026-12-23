// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Core-free A -> B program delivered by control-packet reloads: each
// configuration initializes core-tile memory, whose DMA streams one 16-word
// slice of it to the host, so the output is [101 x 16, 202 x 16]. The shim
// holds the stream back until the host transfer is issued. All DMA work is
// drained before the next configuration. The DMA consumes lock 1 on every
// reload, so the second lock initialization in a batch must take effect.
// B selects a different source tile to exercise switch reprogramming.

module {
  aie.device(npu3_1col) @main {
    aie.runtime_sequence @sequence(%out: memref<32xi32>) {
      aiex.configure @a {
        aiex.run @run(%out) : (memref<32xi32>)
      }
      aiex.configure @b {
        aiex.run @run(%out) : (memref<32xi32>)
      }
    }
  }
  aie.device(npu3_1col) @a {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)

    %cbuf = aie.buffer(%core) {sym_name = "cbuf", address = 1024 : i32, initial_value = dense<101> : tensor<32xi32>} : memref<32xi32>

    %done = aie.lock(%core, 0) {init = 0 : i32}
    %ready = aie.lock(%core, 1) {init = 1 : i32}
    aie.mem(%core) {
      %0 = aie.dma_start(MM2S, 0, ^bb1, ^bb2)
    ^bb1:
      %one = arith.constant 1 : i32
      aie.use_lock(%ready, AcquireGreaterEqual, %one)
      aie.dma_bd(%cbuf : memref<32xi32> offset = 0 len = 16)
      aie.use_lock(%done, Release, %one)
      aie.next_bd ^bb2
    ^bb2:
      aie.end
    }

    aie.flow(%core, DMA : 0, %shim, DMA : 0)
    aie.shim_dma_allocation @out (%shim, S2MM, 0)

    aie.runtime_sequence @run(%out: memref<32xi32>) {
      aiex.npu.dma_memcpy_nd(%out[0, 0, 0, 0][1, 1, 1, 16][0, 0, 0, 1]) {id = 0 : i64, issue_token = true, metadata = @out} : memref<32xi32>
      aiex.npu.dma_wait {symbol = @out}
    }
  }
  aie.device(npu3_1col) @b {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 3)

    %cbuf = aie.buffer(%core) {sym_name = "cbuf", address = 1024 : i32, initial_value = dense<202> : tensor<32xi32>} : memref<32xi32>

    %done = aie.lock(%core, 0) {init = 0 : i32}
    %ready = aie.lock(%core, 1) {init = 1 : i32}
    aie.mem(%core) {
      %0 = aie.dma_start(MM2S, 0, ^bb1, ^bb2)
    ^bb1:
      %one = arith.constant 1 : i32
      aie.use_lock(%ready, AcquireGreaterEqual, %one)
      aie.dma_bd(%cbuf : memref<32xi32> offset = 0 len = 16)
      aie.use_lock(%done, Release, %one)
      aie.next_bd ^bb2
    ^bb2:
      aie.end
    }

    aie.flow(%core, DMA : 0, %shim, DMA : 0)
    aie.shim_dma_allocation @out (%shim, S2MM, 0)

    aie.runtime_sequence @run(%out: memref<32xi32>) {
      aiex.npu.dma_memcpy_nd(%out[0, 0, 0, 16][1, 1, 1, 16][0, 0, 0, 1]) {id = 0 : i64, issue_token = true, metadata = @out} : memref<32xi32>
      aiex.npu.dma_wait {symbol = @out}
    }
  }
}
