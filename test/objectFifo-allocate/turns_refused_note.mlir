//===- turns_refused_note.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: not aie-opt --aie-objectFifo-stateful-transform %s 2>&1 | FileCheck %s

// Placed by hand, @a and @b share a mem tile, but the host waits on @a_in
// before it moves @b_in, so allocation gives them no turns: the channel
// shortage says why.

// CHECK: error: 'aie.tile' op number of input DMA channel exceeded! requires at least 3 S2MM channels, but capacity is 2
// CHECK: note: @a__cons__dma and @b__cons__dma take no turns on one channel: the host waits before it moves a peer fed by the shim

module @host_waits_placed {
  aie.device(npu2) {
    %s0 = aie.tile(0, 0)
    %s1 = aie.tile(1, 0)
    %s2 = aie.tile(2, 0)
    %m1 = aie.tile(0, 1)
    %m2 = aie.tile(0, 1)
    %core = aie.tile(0, 2)
    aie.objectfifo @a_in(%s0, {%m1}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @a(%m1, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@a_in] -> [@a] ([] [])
    aie.objectfifo @b_in(%s1, {%m2}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @b(%m2, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@b_in] -> [@b] ([] [])
    aie.objectfifo @c(%s2, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.core(%core) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      scf.for %i = %c0 to %c4 step %c1 {
        %0 = aie.objectfifo.acquire @a(Consume, 1) : memref<64xi32>
        aie.objectfifo.release @a(Consume, 1)
        %1 = aie.objectfifo.acquire @b(Consume, 1) : memref<64xi32>
        aie.objectfifo.release @b(Consume, 1)
        %2 = aie.objectfifo.acquire @c(Consume, 1) : memref<64xi32>
        aie.objectfifo.release @c(Consume, 1)
      }
      aie.end
    }
    aie.runtime_sequence(%x: memref<256xi32>, %y: memref<256xi32>, %z: memref<256xi32>) {
      aiex.npu.dma_memcpy_nd(%x[0, 0, 0, 0][1, 1, 1, 256][0, 0, 0, 1]) {id = 0 : i64, metadata = @a_in, issue_token = true} : memref<256xi32>
      aiex.npu.dma_wait {symbol = @a_in}
      aiex.npu.dma_memcpy_nd(%y[0, 0, 0, 0][1, 1, 1, 256][0, 0, 0, 1]) {id = 1 : i64, metadata = @b_in} : memref<256xi32>
      aiex.npu.dma_memcpy_nd(%z[0, 0, 0, 0][1, 1, 1, 256][0, 0, 0, 1]) {id = 2 : i64, metadata = @c} : memref<256xi32>
    }
  }
}
