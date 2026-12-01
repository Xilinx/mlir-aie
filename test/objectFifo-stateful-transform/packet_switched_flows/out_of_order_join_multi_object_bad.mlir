//===- out_of_order_join_multi_object_bad.mlir ------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --verify-diagnostics --aie-objectFifo-stateful-transform %s

// A source giving two objects a round into a one-buffer join fills two
// receiving descriptors, so each of its descriptors has to name one: a
// sender of one buffer is refused.
module @sender_too_shallow {
  aie.device(npu2) {
    %tile_0_2 = aie.tile(0, 2)
    %tile_1_3 = aie.tile(1, 3)
    %tile_2_5 = aie.tile(2, 5)
    // expected-error@+1 {{sends out of order from 1 buffers of 64 bytes into 2 of 64; an out-of-order fifo needs as many descriptors at both ends, each moving as many bytes, because one descriptor names one whole receiving descriptor. Its join takes 2 of its objects a round, one receiving descriptor each, into 1 buffers, so the sender needs a depth of 2}}
    aie.objectfifo @a(%tile_0_2, {%tile_2_5}, 1 : i32) {cons_ports = [#aie.end_port<DMA : 0>], transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @b(%tile_1_3, {%tile_2_5}, 2 : i32) {cons_ports = [#aie.end_port<DMA : 0>], transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @j(%tile_2_5, {%tile_2_5}, 1 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.allocate @j(%tile_2_5)
    aie.objectfifo.link [@a, @b] -> [@j]([0, 32] [])
    %core_0_2 = aie.core(%tile_0_2) {
      %1 = aie.objectfifo.acquire @a(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @a(Produce, 1)
      aie.end
    }
    %core_1_3 = aie.core(%tile_1_3) {
      %1 = aie.objectfifo.acquire @b(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @b(Produce, 1)
      aie.end
    }
    %core_2_5 = aie.core(%tile_2_5) {
      %1 = aie.objectfifo.acquire @j(Consume, 1) : memref<64xi32>
      aie.objectfifo.release @j(Consume, 1)
      aie.end
    }
  }
}

// -----

// A slot that is not a whole number of the source's objects.
module @slot_not_whole_objects {
  aie.device(npu2) {
    %tile_0_2 = aie.tile(0, 2)
    %tile_1_3 = aie.tile(1, 3)
    %tile_2_5 = aie.tile(2, 5)
    aie.objectfifo @a(%tile_0_2, {%tile_2_5}, 2 : i32) {cons_ports = [#aie.end_port<DMA : 0>], transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @b(%tile_1_3, {%tile_2_5}, 2 : i32) {cons_ports = [#aie.end_port<DMA : 0>], transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @j(%tile_2_5, {%tile_2_5}, 1 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.allocate @j(%tile_2_5)
    // expected-error@+1 {{input @a has 64 B objects, but its 96 B slot in @j from offsets [0, 24] is not a whole number of them}}
    aie.objectfifo.link [@a, @b] -> [@j]([0, 24] [])
  }
}

// -----

// A target with binary locks has no counts for a source's objects to share.
module @binary_locks {
  aie.device(xcvc1902) {
    %tile_0_2 = aie.tile(0, 2)
    %tile_1_3 = aie.tile(1, 3)
    %tile_2_5 = aie.tile(2, 5)
    aie.objectfifo @a(%tile_0_2, {%tile_2_5}, 2 : i32) {cons_ports = [#aie.end_port<DMA : 0>], transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @b(%tile_1_3, {%tile_2_5}, 2 : i32) {cons_ports = [#aie.end_port<DMA : 0>], transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @j(%tile_2_5, {%tile_2_5}, 1 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.allocate @j(%tile_2_5)
    // expected-error@+1 {{ObjectFifoLinkOp join and distribute require semaphore locks, which this device lacks}}
    aie.objectfifo.link [@a, @b] -> [@j]([0, 32] [])
  }
}
