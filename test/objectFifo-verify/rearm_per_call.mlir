// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// A fifo bounded by iter_count stops its channels after that many passes. One
// that every runtime sequence re-arms (aiex.dma_channel_rearm_for) is bounded
// per call instead, so a core serving call after call releases past the
// bound over the run. A sequence that does not re-arm it leaves the bound
// over the run, which the core's endless loop then breaks.

// A sequence re-arms a fifo once, after every wait and free it makes. Armed
// twice, or before its transfers are done, the channels are a call ahead, and
// a sender can run a round past what its pool holds, which the out-of-order
// channel stalls on.

// The wait it follows is on the fifo's own transfers or those of a fifo its
// objects reach (here the join's drain, @j); a wait on an input only does not
// show the call's lanes done. Waits under a branch count, as the waits and
// frees after a re-arm do, but not one in a loop of no passes.

// RUN: aie-opt --split-input-file --aie-objectfifo-split --aie-objectfifo-verify --verify-diagnostics %s

module @rearmed_in_every_sequence {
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
      aiex.dma_channel_rearm_for [@a, @b]
    }
  }
}

// -----

module @rearmed_in_one_sequence_of_two {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %shim1 = aie.tile(1, 0)
    %mem = aie.tile(0, 1)
    %c1 = aie.tile(0, 2)
    %c2 = aie.tile(1, 2)
    aie.objectfifo @in_a(%shim, {%c1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_b(%shim1, {%c2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    // expected-note@+1 {{the DMA endpoint is here}}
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
        // expected-error@+1 {{releases 4294967295 objects through @a__prod over the run, but the pool's DMA endpoint stops after 1}}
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
      aiex.dma_channel_rearm_for [@a, @b]
    }
    aie.runtime_sequence @seq_unarmed(%x: memref<32xi32>, %y: memref<32xi32>) {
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
    }
  }
}

// -----

module @rearmed_twice_a_call {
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
      // expected-note@+1 {{first re-armed here}}
      aiex.dma_channel_rearm_for [@a, @b]
      // expected-error@+1 {{re-arms @a a second time in one call}}
      aiex.dma_channel_rearm_for [@a, @b]
    }
  }
}

// -----

module @rearmed_before_the_call_s_transfers {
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
      // expected-error@+1 {{re-arms its fifos before the call's transfers are done (a wait or free follows it)}}
      aiex.dma_channel_rearm_for [@a, @b]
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
      // expected-note@+1 {{this follows it}}
      aiex.dma_await_task(%tj)
      aiex.dma_await_task(%ta)
      aiex.dma_await_task(%tb)
    }
  }
}

// -----

module @rearmed_between_the_call_s_waits {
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
      // expected-error@+1 {{re-arms its fifos before the call's transfers are done (a wait or free follows it)}}
      aiex.dma_channel_rearm_for [@a, @b]
      // expected-note@+1 {{this follows it}}
      aiex.dma_await_task(%ta)
      aiex.dma_await_task(%tb)
    }
  }
}

// -----

module @rearmed_in_either_order {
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
      aiex.dma_channel_rearm_for [@b, @a]
    }
  }
}

// -----

// A runtime sequence with nothing in it re-arms nothing.
module @empty_sequence {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    aie.objectfifo @in(%shim, {%core}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%core) {
      %0 = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in(Consume, 1)
      aie.end
    }
    aie.runtime_sequence @run() {
    }
  }
}

// -----

module @rearmed_after_waits_under_a_branch {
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
      %always = arith.constant true
      scf.if %always {
        aiex.dma_await_task(%tj)
        aiex.dma_await_task(%ta)
        aiex.dma_await_task(%tb)
      }
      aiex.dma_channel_rearm_for [@a, @b]
    }
  }
}

// -----

module @rearmed_after_waiting_on_an_input_only {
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
      aiex.dma_await_task(%ta)
      // expected-error@+1 {{re-arms @a before the call's transfers are done (no wait before it is on @a or a fifo its objects reach)}}
      aiex.dma_channel_rearm_for [@a, @b]
    }
  }
}

// -----

module @rearmed_after_a_wait_that_never_runs {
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
      %z0 = arith.constant 0 : index
      %z1 = arith.constant 1 : index
      scf.for %q = %z0 to %z0 step %z1 {
        aiex.dma_await_task(%tj)
      }
      // expected-error@+1 {{re-arms @a before the call's transfers are done (no wait before it is on @a or a fifo its objects reach)}}
      aiex.dma_channel_rearm_for [@a, @b]
    }
  }
}
