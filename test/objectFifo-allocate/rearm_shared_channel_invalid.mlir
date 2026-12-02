// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// aiex.dma_channel_rearm_for pushes a channel its fifos share once, so it has
// to name every fifo on it: re-arming one lane of an out-of-order join would
// re-arm the shared receiving channel but leave the other lane's sender idle.

// RUN: aie-opt --aie-objectfifo-split --aie-assign-packet-ids --aie-objectfifo-allocate --verify-diagnostics %s

module @rearms_one_lane_of_a_shared_channel {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %shim1 = aie.tile(1, 0)
    %mem = aie.tile(0, 1)
    %c1 = aie.tile(0, 2)
    %c2 = aie.tile(1, 2)
    aie.objectfifo @in_a(%shim, {%c1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_b(%shim1, {%c2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @a(%c1, {%mem}, 1 : i32) {cons_ports = [#aie.end_port<DMA : 0>], iter_count = 1 : i32, transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @b(%c2, {%mem}, 1 : i32) {cons_ports = [#aie.end_port<DMA : 0>], iter_count = 1 : i32, transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @j(%mem, {%shim}, 1 : i32) : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo.link [@a, @b] -> [@j]([0, 16] [])
    %core1 = aie.core(%c1) {
      %c0 = arith.constant 0 : index
      %c1i = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %cmax = arith.constant 0xFFFFFFFF : index
      %k = arith.constant 1000 : i32
      scf.for %n = %c0 to %cmax step %c1i {
        %i = aie.objectfifo.acquire @in_a(Consume, 1) : memref<16xi32>
        %o = aie.objectfifo.acquire @a(Produce, 1) : memref<16xi32>
        scf.for %e = %c0 to %c16 step %c1i {
          %v = memref.load %i[%e] : memref<16xi32>
          %w = arith.addi %v, %k : i32
          memref.store %w, %o[%e] : memref<16xi32>
        }
        aie.objectfifo.release @in_a(Consume, 1)
        aie.objectfifo.release @a(Produce, 1)
      }
      aie.end
    }
    %core2 = aie.core(%c2) {
      %c0 = arith.constant 0 : index
      %c1i = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %cmax = arith.constant 0xFFFFFFFF : index
      %k = arith.constant 2000 : i32
      scf.for %n = %c0 to %cmax step %c1i {
        %i = aie.objectfifo.acquire @in_b(Consume, 1) : memref<16xi32>
        %o = aie.objectfifo.acquire @b(Produce, 1) : memref<16xi32>
        scf.for %e = %c0 to %c16 step %c1i {
          %v = memref.load %i[%e] : memref<16xi32>
          %w = arith.addi %v, %k : i32
          memref.store %w, %o[%e] : memref<16xi32>
        }
        aie.objectfifo.release @in_b(Consume, 1)
        aie.objectfifo.release @b(Produce, 1)
      }
      aie.end
    }
    aie.runtime_sequence @seq(%x: memref<32xi32>, %y: memref<32xi32>) {
      %ta = aiex.dma_configure_task_for @in_a {
        aie.dma_bd(%x : memref<32xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      %tb = aiex.dma_configure_task_for @in_b {
        aie.dma_bd(%x : memref<32xi32> offset = 16 len = 16)
        aie.end
      } {issue_token = true}
      %tj = aiex.dma_configure_task_for @j {
        aie.dma_bd(%y : memref<32xi32> offset = 0 len = 32)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%tj)
      aiex.dma_start_task(%ta)
      aiex.dma_start_task(%tb)
      aiex.dma_await_task(%tj)
      aiex.dma_await_task(%ta)
      aiex.dma_await_task(%tb)
      // expected-error@+1 {{re-arms S2MM channel 0 of @a, which @b also uses; name @b too}}
      aiex.dma_channel_rearm_for [@a]
    }
  }
}
