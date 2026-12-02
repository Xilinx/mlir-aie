//===- out_of_order_join_rounds.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Out-of-order channels the verifier keeps. Lanes bounded to one pass over
// their descriptors never wait on a full slot, and a lone sender is held back
// by its own descriptors' locks. Lanes without an iteration count are kept
// too: the IR does not show how many rounds a run sends.

// RUN: aie-opt --split-input-file --aie-objectFifo-stateful-transform %s | FileCheck %s

// Two lanes join beside their reader, two objects each into a pool of one,
// for one round: four packets.
// CHECK-LABEL: module @join_beside_one_round
// CHECK: aie.dma_start(S2MM, 0, ^{{.*}}, ^{{.*}}, repeat_count = 3) {out_of_order}
module @join_beside_one_round {
  aie.device(npu2) {
    %reader = aie.tile(0, 2)
    %pool = aie.tile(0, 3)
    %ta = aie.tile(1, 2)
    %tb = aie.tile(1, 3)
    aie.objectfifo @a(%ta, {%pool}, 2 : i32) {cons_ports = [#aie.end_port<DMA : 0>], iter_count = 1 : i32, transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @b(%tb, {%pool}, 2 : i32) {cons_ports = [#aie.end_port<DMA : 0>], iter_count = 1 : i32, transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @j(%pool, {%reader}, 1 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.allocate @j(%pool)
    aie.objectfifo.link [@a, @b] -> [@j]([0, 32] [])
    %core_a = aie.core(%ta) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      scf.for %i = %c0 to %c2 step %c1 {
        %o = aie.objectfifo.acquire @a(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @a(Produce, 1)
      }
      aie.end
    }
    %core_b = aie.core(%tb) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      scf.for %i = %c0 to %c2 step %c1 {
        %o = aie.objectfifo.acquire @b(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @b(Produce, 1)
      }
      aie.end
    }
    %core_r = aie.core(%reader) {
      %o = aie.objectfifo.acquire @j(Consume, 1) : memref<64xi32>
      aie.objectfifo.release @j(Consume, 1)
      aie.end
    }
  }
}

// -----

// One lane alone on its out-of-order channel, four rounds through a pool of
// one: four packets.
// CHECK-LABEL: module @lone_sender_rounds
// CHECK: aie.dma_start(S2MM, 0, ^{{.*}}, ^{{.*}}, repeat_count = 3) {out_of_order}
module @lone_sender_rounds {
  aie.device(npu2) {
    %reader = aie.tile(0, 2)
    %ta = aie.tile(1, 2)
    aie.objectfifo @a(%ta, {%reader}, 1 : i32) {cons_ports = [#aie.end_port<DMA : 0>], iter_count = 4 : i32, transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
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
    %core_r = aie.core(%reader) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      scf.for %i = %c0 to %c4 step %c1 {
        %o = aie.objectfifo.acquire @a(Consume, 1) : memref<16xi32>
        aie.objectfifo.release @a(Consume, 1)
      }
      aie.end
    }
  }
}

// -----

// Lanes without an iteration count join on their reader's own tile, a pool
// deep enough for the four rounds each sends: the reader's releases
// replenish the channel, and how many rounds a run sends is the program's
// to bound.
// CHECK-LABEL: module @join_unbounded_on_reader
// CHECK: aie.dma_push_queue(S2MM : 0)
// CHECK: aie.dma_start(S2MM, 0, ^{{.*}}, ^{{.*}}, repeat_count = 255) {out_of_order}
module @join_unbounded_on_reader {
  aie.device(npu2) {
    %reader = aie.tile(2, 5)
    %ta = aie.tile(0, 2)
    %tb = aie.tile(1, 3)
    aie.objectfifo @a(%ta, {%reader}, 4 : i32) {cons_ports = [#aie.end_port<DMA : 0>], transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @b(%tb, {%reader}, 4 : i32) {cons_ports = [#aie.end_port<DMA : 0>], transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @j(%reader, {%reader}, 4 : i32) : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo.allocate @j(%reader)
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
