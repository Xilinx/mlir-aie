// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// An out-of-order channel stalls whole on a packet whose descriptor still
// holds the last round's object. Where senders share the channel, one bounded
// past a single pass over its descriptors can get a round ahead and block,
// behind its stalled packet, the slower sender's packet the reader waits on.

// RUN: aie-opt --split-input-file --aie-objectfifo-split --aie-objectfifo-verify --verify-diagnostics %s

// Two lanes join beside their reader, one object a round into a pool of one,
// for four rounds.
module @join_beside_one_object {
  aie.device(npu2) {
    %reader = aie.tile(0, 2)
    %pool = aie.tile(0, 3)
    %ta = aie.tile(1, 2)
    %tb = aie.tile(1, 3)
    // expected-error@+1 {{can run a round ahead and stall the channel on a full slot: @a sends 4 rounds of 1 object into @j__pool, which holds 1 round}}
    aie.objectfifo @a(%ta, {%pool}, 1 : i32) {cons_ports = [#aie.end_port<DMA : 0>], iter_count = 4 : i32, transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @b(%tb, {%pool}, 1 : i32) {cons_ports = [#aie.end_port<DMA : 0>], iter_count = 4 : i32, transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @j(%pool, {%reader}, 1 : i32) : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo.allocate @j(%pool)
    aie.objectfifo.link [@a, @b] -> [@j]([0, 16] [])
    %core_a = aie.core(%ta) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      scf.for %i = %c0 to %c4 step %c1 {
        %o = aie.objectfifo.acquire @a(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @a(Produce, 1)
      }
      aie.end
    }
    %core_b = aie.core(%tb) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      scf.for %i = %c0 to %c4 step %c1 {
        %o = aie.objectfifo.acquire @b(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @b(Produce, 1)
      }
      aie.end
    }
    %core_r = aie.core(%reader) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      scf.for %i = %c0 to %c4 step %c1 {
        %o = aie.objectfifo.acquire @j(Consume, 1) : memref<32xi32>
        aie.objectfifo.release @j(Consume, 1)
      }
      aie.end
    }
  }
}

// -----

// Each lane gives two objects a round, one receiving descriptor each, into a
// pool of one, for four rounds.
module @join_beside_two_objects {
  aie.device(npu2) {
    %reader = aie.tile(0, 2)
    %pool = aie.tile(0, 3)
    %ta = aie.tile(1, 2)
    %tb = aie.tile(1, 3)
    // expected-error@+1 {{can run a round ahead and stall the channel on a full slot: @a sends 4 rounds of 2 objects into @j__pool, which holds 1 round}}
    aie.objectfifo @a(%ta, {%pool}, 2 : i32) {cons_ports = [#aie.end_port<DMA : 0>], iter_count = 4 : i32, transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @b(%tb, {%pool}, 2 : i32) {cons_ports = [#aie.end_port<DMA : 0>], iter_count = 4 : i32, transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @j(%pool, {%reader}, 1 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.allocate @j(%pool)
    aie.objectfifo.link [@a, @b] -> [@j]([0, 32] [])
    %core_a = aie.core(%ta) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      scf.for %i = %c0 to %c8 step %c1 {
        %o = aie.objectfifo.acquire @a(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @a(Produce, 1)
      }
      aie.end
    }
    %core_b = aie.core(%tb) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      scf.for %i = %c0 to %c8 step %c1 {
        %o = aie.objectfifo.acquire @b(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @b(Produce, 1)
      }
      aie.end
    }
    %core_r = aie.core(%reader) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      scf.for %i = %c0 to %c4 step %c1 {
        %o = aie.objectfifo.acquire @j(Consume, 1) : memref<64xi32>
        aie.objectfifo.release @j(Consume, 1)
      }
      aie.end
    }
  }
}

// -----

// Not a join: two fifos with pools of their own share the channel, and the
// reader takes one object of each in turn.
module @shared_channel_two_pools {
  aie.device(npu2) {
    %ta = aie.tile(0, 2)
    %tb = aie.tile(0, 3)
    %reader = aie.tile(0, 5)
    // expected-error@+1 {{can run a round ahead and stall the channel on a full slot: @a sends 4 rounds of 1 object into @a__cons__pool, which holds 2 rounds}}
    aie.objectfifo @a(%ta, {%reader}, 2 : i32) {cons_ports = [#aie.end_port<DMA : 1>], iter_count = 2 : i32, transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @b(%tb, {%reader}, 2 : i32) {cons_ports = [#aie.end_port<DMA : 1>], iter_count = 2 : i32, transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    %core_a = aie.core(%ta) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      scf.for %i = %c0 to %c4 step %c1 {
        %o = aie.objectfifo.acquire @a(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @a(Produce, 1)
      }
      aie.end
    }
    %core_b = aie.core(%tb) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      scf.for %i = %c0 to %c4 step %c1 {
        %o = aie.objectfifo.acquire @b(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @b(Produce, 1)
      }
      aie.end
    }
    %core_r = aie.core(%reader) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      scf.for %i = %c0 to %c4 step %c1 {
        %oa = aie.objectfifo.acquire @a(Consume, 1) : memref<16xi32>
        aie.objectfifo.release @a(Consume, 1)
        %ob = aie.objectfifo.acquire @b(Consume, 1) : memref<16xi32>
        aie.objectfifo.release @b(Consume, 1)
      }
      aie.end
    }
  }
}
