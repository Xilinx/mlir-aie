// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Two configurations of one pipeline, memtile (1, 1) -> core (1, 2) -> host,
// differing only in the four words the memtile holds. The memtile streams its
// buffer without a lock, forever, as a buffer kept on chip does, so when a run
// ends the stream switches still hold words the core never took. Configuration
// @second must return its own words, not @first's, and on the next dispatch
// @first its own, not @second's.

module {
  aie.device(npu2) @main {
    aie.runtime_sequence @sequence(%arg : memref<8xi32>) {
      aiex.configure @first {
        %sub = memref.subview %arg[0] [4] [1] : memref<8xi32> to memref<4xi32, strided<[1], offset: 0>>
        %out = memref.reinterpret_cast %sub to offset: [0], sizes: [4], strides: [1] : memref<4xi32, strided<[1], offset: 0>> to memref<4xi32>
        aiex.run @run(%out) : (memref<4xi32>)
      }
      aiex.configure @second {
        %sub = memref.subview %arg[4] [4] [1] : memref<8xi32> to memref<4xi32, strided<[1], offset: 4>>
        %out = memref.reinterpret_cast %sub to offset: [0], sizes: [4], strides: [1] : memref<4xi32, strided<[1], offset: 4>> to memref<4xi32>
        aiex.run @run(%out) : (memref<4xi32>)
      }
    }
  }

  aie.device(npu2) @first {
    %t00 = aie.tile(0, 0)
    %t11 = aie.tile(1, 1)
    %t12 = aie.tile(1, 2)
    %src = aie.buffer(%t11) {initial_value = dense<[11, 22, 33, 44]> : tensor<4xi32>} : memref<4xi32>
    aie.memtile_dma(%t11) {
      %0 = aie.dma_start(MM2S, 0, ^bd0, ^end)
    ^bd0:
      aie.dma_bd(%src : memref<4xi32> offset = 0 len = 4)
      aie.next_bd ^bd0
    ^end:
      aie.end
    }
    %in = aie.buffer(%t12) : memref<4xi32>
    %out = aie.buffer(%t12) : memref<4xi32>
    %in_full = aie.lock(%t12) {init = 0 : i32}
    %in_empty = aie.lock(%t12) {init = 1 : i32}
    %out_full = aie.lock(%t12) {init = 0 : i32}
    %out_empty = aie.lock(%t12) {init = 1 : i32}
    aie.mem(%t12) {
      %one = arith.constant 1 : i32
      %0 = aie.dma_start(S2MM, 0, ^in, ^mm2s)
    ^in:
      aie.use_lock(%in_empty, AcquireGreaterEqual, %one)
      aie.dma_bd(%in : memref<4xi32> offset = 0 len = 4)
      aie.use_lock(%in_full, Release, %one)
      aie.next_bd ^in
    ^mm2s:
      %1 = aie.dma_start(MM2S, 0, ^out, ^end)
    ^out:
      aie.use_lock(%out_full, AcquireGreaterEqual, %one)
      aie.dma_bd(%out : memref<4xi32> offset = 0 len = 4)
      aie.use_lock(%out_empty, Release, %one)
      aie.next_bd ^out
    ^end:
      aie.end
    }
    aie.flow(%t11, DMA : 0, %t12, DMA : 0)
    aie.flow(%t12, DMA : 0, %t00, DMA : 0)
    aie.core(%t12) {
      %one = arith.constant 1 : i32
      %true = arith.constant true
      scf.while : () -> () {
        scf.condition(%true)
      } do {
        aie.use_lock(%in_full, AcquireGreaterEqual, %one)
        aie.use_lock(%out_empty, AcquireGreaterEqual, %one)
        memref.copy %in, %out : memref<4xi32> to memref<4xi32>
        aie.use_lock(%in_empty, Release, %one)
        aie.use_lock(%out_full, Release, %one)
        scf.yield
      }
      aie.end
    }
    aie.runtime_sequence @run(%a : memref<4xi32>) {
      %t = aiex.dma_configure_task(%t00, S2MM, 0) {
        aie.dma_bd(%a : memref<4xi32> offset = 0 len = 4)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
    }
  }

  aie.device(npu2) @second {
    %t00 = aie.tile(0, 0)
    %t11 = aie.tile(1, 1)
    %t12 = aie.tile(1, 2)
    %src = aie.buffer(%t11) {initial_value = dense<[55, 66, 77, 88]> : tensor<4xi32>} : memref<4xi32>
    aie.memtile_dma(%t11) {
      %0 = aie.dma_start(MM2S, 0, ^bd0, ^end)
    ^bd0:
      aie.dma_bd(%src : memref<4xi32> offset = 0 len = 4)
      aie.next_bd ^bd0
    ^end:
      aie.end
    }
    %in = aie.buffer(%t12) : memref<4xi32>
    %out = aie.buffer(%t12) : memref<4xi32>
    %in_full = aie.lock(%t12) {init = 0 : i32}
    %in_empty = aie.lock(%t12) {init = 1 : i32}
    %out_full = aie.lock(%t12) {init = 0 : i32}
    %out_empty = aie.lock(%t12) {init = 1 : i32}
    aie.mem(%t12) {
      %one = arith.constant 1 : i32
      %0 = aie.dma_start(S2MM, 0, ^in, ^mm2s)
    ^in:
      aie.use_lock(%in_empty, AcquireGreaterEqual, %one)
      aie.dma_bd(%in : memref<4xi32> offset = 0 len = 4)
      aie.use_lock(%in_full, Release, %one)
      aie.next_bd ^in
    ^mm2s:
      %1 = aie.dma_start(MM2S, 0, ^out, ^end)
    ^out:
      aie.use_lock(%out_full, AcquireGreaterEqual, %one)
      aie.dma_bd(%out : memref<4xi32> offset = 0 len = 4)
      aie.use_lock(%out_empty, Release, %one)
      aie.next_bd ^out
    ^end:
      aie.end
    }
    aie.flow(%t11, DMA : 0, %t12, DMA : 0)
    aie.flow(%t12, DMA : 0, %t00, DMA : 0)
    aie.core(%t12) {
      %one = arith.constant 1 : i32
      %true = arith.constant true
      scf.while : () -> () {
        scf.condition(%true)
      } do {
        aie.use_lock(%in_full, AcquireGreaterEqual, %one)
        aie.use_lock(%out_empty, AcquireGreaterEqual, %one)
        memref.copy %in, %out : memref<4xi32> to memref<4xi32>
        aie.use_lock(%in_empty, Release, %one)
        aie.use_lock(%out_full, Release, %one)
        scf.yield
      }
      aie.end
    }
    aie.runtime_sequence @run(%a : memref<4xi32>) {
      %t = aiex.dma_configure_task(%t00, S2MM, 0) {
        aie.dma_bd(%a : memref<4xi32> offset = 0 len = 4)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
    }
  }
}
