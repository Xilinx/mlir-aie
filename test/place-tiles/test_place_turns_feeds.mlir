//===- test_place_turns_feeds.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --verify-diagnostics --aie-place-tiles %s

// A core reads @a and @b, each through a mem tile of its own, and @c from
// the shim, through two S2MM channels. @a and @b would take turns on one
// channel with their mem tiles placed as one, but allocation refuses those
// turns where their peers lead (turnFeedRefusal), so the placer counts none
// and refuses the core, saying why. Before, it placed the core and
// allocation failed with "number of input DMA channel exceeded!".

// @broadcast_feeds_two_peers: one core broadcasts @x to both mem tiles,
// so one far end feeds both peers.
module @broadcast_feeds_two_peers {
  aie.device(npu2) {
    %shim = aie.logical_tile<ShimNOCTile>(?, ?)
    %m1 = aie.logical_tile<MemTile>(?, ?)
    %m2 = aie.logical_tile<MemTile>(?, ?)
    %p = aie.logical_tile<CoreTile>(?, ?)
    // expected-error@+3 {{requires 3 input/0 output DMA channels}}
    // expected-note@+2 {{placer selected this tile}}
    // expected-note@+1 {{its objectFIFOs take no turns on one DMA channel: a peer's feeding core is not known, or feeds two peers}}
    %core = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @x(%p, {%m1, %m2}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @a(%m1, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@x] -> [@a] ([] [])
    aie.objectfifo @b(%m2, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@x] -> [@b] ([] [])
    aie.objectfifo @c(%shim, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.core(%p) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      scf.for %i = %c0 to %c4 step %c1 {
        %0 = aie.objectfifo.acquire @x(Produce, 1) : memref<64xi32>
        aie.objectfifo.release @x(Produce, 1)
      }
      aie.end
    }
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
  }
}

// -----

// @join_fed_peer: @a's mem tile joins two inputs, so its peer has two
// ends across.
module @join_fed_peer {
  aie.device(npu2) {
    %s0 = aie.logical_tile<ShimNOCTile>(?, ?)
    %s1 = aie.logical_tile<ShimNOCTile>(?, ?)
    %s2 = aie.logical_tile<ShimNOCTile>(?, ?)
    %s3 = aie.logical_tile<ShimNOCTile>(?, ?)
    %m1 = aie.logical_tile<MemTile>(?, ?)
    %m2 = aie.logical_tile<MemTile>(?, ?)
    // expected-error@+3 {{requires 3 input/0 output DMA channels}}
    // expected-note@+2 {{placer selected this tile}}
    // expected-note@+1 {{its objectFIFOs take no turns on one DMA channel: a peer's feeding core is not known, or feeds two peers}}
    %core = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @x0(%s0, {%m1}, 2 : i32) : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo @x1(%s1, {%m1}, 2 : i32) : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo @a(%m1, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@x0, @x1] -> [@a] ([0, 32] [])
    aie.objectfifo @b_in(%s2, {%m2}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @b(%m2, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@b_in] -> [@b] ([] [])
    aie.objectfifo @c(%s3, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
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
  }
}

// -----

// @host_waits: the host waits on @a_in before it moves @b_in.
module @host_waits {
  aie.device(npu2) {
    %s0 = aie.logical_tile<ShimNOCTile>(?, ?)
    %s1 = aie.logical_tile<ShimNOCTile>(?, ?)
    %s2 = aie.logical_tile<ShimNOCTile>(?, ?)
    %m1 = aie.logical_tile<MemTile>(?, ?)
    %m2 = aie.logical_tile<MemTile>(?, ?)
    // expected-error@+3 {{requires 3 input/0 output DMA channels}}
    // expected-note@+2 {{placer selected this tile}}
    // expected-note@+1 {{its objectFIFOs take no turns on one DMA channel: the host waits before it moves a peer fed by the shim}}
    %core = aie.logical_tile<CoreTile>(?, ?)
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

// -----

// @deep_walk: @a and @b's pools, 5 and 7 deep, unroll their turns to 70
// descriptors, past a mem tile channel's; @a's pool could be walked whole,
// but @b's drain walks dimensions, and @a's 5 objects do not divide among
// the 7 passes.
module @deep_walk {
  aie.device(npu2) {
    %s0 = aie.logical_tile<ShimNOCTile>(?, ?)
    %s1 = aie.logical_tile<ShimNOCTile>(?, ?)
    %s2 = aie.logical_tile<ShimNOCTile>(?, ?)
    %m = aie.logical_tile<MemTile>(?, ?)
    // expected-error@+3 {{requires 3 input/0 output DMA channels}}
    // expected-note@+2 {{placer selected this tile}}
    // expected-note@+1 {{its objectFIFOs take no turns on one DMA channel: a contiguous pool's objects do not divide among its turns}}
    %core = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @a_in(%s0, {%m}, 5 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @a(%m, {%core}, 5 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@a_in] -> [@a] ([] [])
    aie.objectfifo @b_in(%s1, {%m}, 7 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @b(%m dimensionsToStream [<size = 8, stride = 8>, <size = 8, stride = 1>], {%core}, 7 : i32) : !aie.objectfifo<memref<64xi32>>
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
  }
}

// -----

// @deep_walk2: both drains walk dimensions, so neither pool can be walked
// whole, and the 70 descriptors stay past the channel's.
module @deep_walk2 {
  aie.device(npu2) {
    %s0 = aie.logical_tile<ShimNOCTile>(?, ?)
    %s1 = aie.logical_tile<ShimNOCTile>(?, ?)
    %s2 = aie.logical_tile<ShimNOCTile>(?, ?)
    %m = aie.logical_tile<MemTile>(?, ?)
    // expected-error@+3 {{requires 3 input/0 output DMA channels}}
    // expected-note@+2 {{placer selected this tile}}
    // expected-note@+1 {{its objectFIFOs take no turns on one DMA channel: unrolled to whole passes over their pools, the turns take more buffer descriptors than the channel has}}
    %core = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @a_in(%s0, {%m}, 5 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @a(%m dimensionsToStream [<size = 8, stride = 8>, <size = 8, stride = 1>], {%core}, 5 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@a_in] -> [@a] ([] [])
    aie.objectfifo @b_in(%s1, {%m}, 7 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @b(%m dimensionsToStream [<size = 8, stride = 8>, <size = 8, stride = 1>], {%core}, 7 : i32) : !aie.objectfifo<memref<64xi32>>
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
  }
}
