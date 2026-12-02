// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Two lanes, two objects a round each, broadcast out of order into two joins:
// a mem tile's of one buffer, and one beside its reader, whose pool the
// reader's depth of two deepens. A packet names one receiving descriptor at
// every destination, so the refusal names both pools and what each takes.

// RUN: aie-opt --aie-objectfifo-split --aie-objectfifo-verify --verify-diagnostics %s

module {
  aie.device(npu2) {
    %mem = aie.tile(0, 1)
    %reader = aie.tile(0, 2)
    %beside = aie.tile(0, 3)
    %ta = aie.tile(1, 2)
    %tb = aie.tile(1, 3)
    %far = aie.tile(2, 2)
    // expected-error@+1 {{out-of-order broadcast destinations require matching buffer counts and object sizes: @jm__pool, a pool of 1, takes 2 descriptors of 64 bytes, but @jb__pool, a pool of 2, takes 4 descriptors of 64 bytes}}
    aie.objectfifo @a(%ta, {%mem, %beside}, [2 : i32, 2 : i32, 2 : i32]) {cons_ports = [#aie.end_port<DMA : 0>, #aie.end_port<DMA : 0>], iter_count = 1 : i32, transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @b(%tb, {%mem, %beside}, [2 : i32, 2 : i32, 2 : i32]) {cons_ports = [#aie.end_port<DMA : 0>, #aie.end_port<DMA : 0>], iter_count = 1 : i32, transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @jm(%mem, {%far}, 1 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@a, @b] -> [@jm]([0, 32] [])
    aie.objectfifo @jb(%beside, {%reader}, [1 : i32, 2 : i32]) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.allocate @jb(%beside)
    aie.objectfifo.link [@a, @b] -> [@jb]([0, 32] [])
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
      %o = aie.objectfifo.acquire @jb(Consume, 1) : memref<64xi32>
      aie.objectfifo.release @jb(Consume, 1)
      aie.end
    }
    %core_f = aie.core(%far) {
      %o = aie.objectfifo.acquire @jm(Consume, 1) : memref<64xi32>
      aie.objectfifo.release @jm(Consume, 1)
      aie.end
    }
  }
}
