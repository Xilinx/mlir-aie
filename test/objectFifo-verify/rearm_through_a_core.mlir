// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// A join's objects may reach no DMA the runtime sequence waits on: a core
// reads the join, and only what that core fills reaches the host. The core
// carries the objects it takes on to what it fills where its program takes
// them before it fills any, so a wait on its fill shows every object it took
// landed, and the join's senders may be re-armed after it. Holding what it
// took across its fill keeps that true; filling before taking, or no wait on
// what the core fills, leaves the re-arm refused.

// A core filling only on some passes (a release under an scf.if) carries
// nothing: its fill's wait can return with objects it took still to land.
// A fifo sent to several pools needs every one of them to reach a wait: one
// pool's wait shows nothing of another's.

// RUN: aie-opt --split-input-file --aie-objectfifo-split --aie-objectfifo-verify --verify-diagnostics %s

module @rearmed_after_the_reading_core_s_drain {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %shim1 = aie.tile(1, 0)
    %mem = aie.tile(0, 1)
    %c1 = aie.tile(0, 2)
    %c2 = aie.tile(1, 2)
    %c0 = aie.tile(0, 3)
    aie.objectfifo @in_a(%shim, {%c1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_b(%shim1, {%c2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @a(%c1, {%mem}, 1 : i32) {cons_ports = [#aie.end_port<DMA : 0>], iter_count = 1 : i32, transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @b(%c2, {%mem}, 1 : i32) {cons_ports = [#aie.end_port<DMA : 0>], iter_count = 1 : i32, transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @j(%mem, {%c0}, 1 : i32) : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo.link [@a, @b] -> [@j]([0, 16] [])
    aie.objectfifo @out(%c0, {%shim}, 1 : i32) : !aie.objectfifo<memref<32xi32>>
    %core1 = aie.core(%c1) {
      %c0i = arith.constant 0 : index
      %c1i = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %cmax = arith.constant 0xFFFFFFFF : index
      %k = arith.constant 1000 : i32
      scf.for %n = %c0i to %cmax step %c1i {
        %i = aie.objectfifo.acquire @in_a(Consume, 1) : memref<16xi32>
        %o = aie.objectfifo.acquire @a(Produce, 1) : memref<16xi32>
        scf.for %e = %c0i to %c16 step %c1i {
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
      %c0i = arith.constant 0 : index
      %c1i = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %cmax = arith.constant 0xFFFFFFFF : index
      %k = arith.constant 2000 : i32
      scf.for %n = %c0i to %cmax step %c1i {
        %i = aie.objectfifo.acquire @in_b(Consume, 1) : memref<16xi32>
        %o = aie.objectfifo.acquire @b(Produce, 1) : memref<16xi32>
        scf.for %e = %c0i to %c16 step %c1i {
          %v = memref.load %i[%e] : memref<16xi32>
          %w = arith.addi %v, %k : i32
          memref.store %w, %o[%e] : memref<16xi32>
        }
        aie.objectfifo.release @in_b(Consume, 1)
        aie.objectfifo.release @b(Produce, 1)
      }
      aie.end
    }
    %core0 = aie.core(%c0) {
      %c0i = arith.constant 0 : index
      %c1i = arith.constant 1 : index
      %c32 = arith.constant 32 : index
      %cmax = arith.constant 0xFFFFFFFF : index
      scf.for %n = %c0i to %cmax step %c1i {
        %i = aie.objectfifo.acquire @j(Consume, 1) : memref<32xi32>
        %o = aie.objectfifo.acquire @out(Produce, 1) : memref<32xi32>
        scf.for %e = %c0i to %c32 step %c1i {
          %v = memref.load %i[%e] : memref<32xi32>
          memref.store %v, %o[%e] : memref<32xi32>
        }
        aie.objectfifo.release @j(Consume, 1)
        aie.objectfifo.release @out(Produce, 1)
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
      %to = aiex.dma_configure_task_for @out {
        aie.dma_bd(%y : memref<32xi32> offset = 0 len = 32)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to)
      aiex.dma_start_task(%ta)
      aiex.dma_start_task(%tb)
      aiex.dma_await_task(%to)
      aiex.dma_await_task(%ta)
      aiex.dma_await_task(%tb)
      aiex.dma_channel_rearm_for [@a, @b]
    }
  }
}

// -----

module @rearmed_after_the_drain_of_a_core_holding_its_take_across_its_fill {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %shim1 = aie.tile(1, 0)
    %mem = aie.tile(0, 1)
    %c1 = aie.tile(0, 2)
    %c2 = aie.tile(1, 2)
    %c0 = aie.tile(0, 3)
    aie.objectfifo @in_a(%shim, {%c1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_b(%shim1, {%c2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @a(%c1, {%mem}, 1 : i32) {cons_ports = [#aie.end_port<DMA : 0>], iter_count = 1 : i32, transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @b(%c2, {%mem}, 1 : i32) {cons_ports = [#aie.end_port<DMA : 0>], iter_count = 1 : i32, transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @j(%mem, {%c0}, 1 : i32) : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo.link [@a, @b] -> [@j]([0, 16] [])
    aie.objectfifo @out(%c0, {%shim}, 1 : i32) : !aie.objectfifo<memref<32xi32>>
    %core1 = aie.core(%c1) {
      %c0i = arith.constant 0 : index
      %c1i = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %cmax = arith.constant 0xFFFFFFFF : index
      %k = arith.constant 1000 : i32
      scf.for %n = %c0i to %cmax step %c1i {
        %i = aie.objectfifo.acquire @in_a(Consume, 1) : memref<16xi32>
        %o = aie.objectfifo.acquire @a(Produce, 1) : memref<16xi32>
        scf.for %e = %c0i to %c16 step %c1i {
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
      %c0i = arith.constant 0 : index
      %c1i = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %cmax = arith.constant 0xFFFFFFFF : index
      %k = arith.constant 2000 : i32
      scf.for %n = %c0i to %cmax step %c1i {
        %i = aie.objectfifo.acquire @in_b(Consume, 1) : memref<16xi32>
        %o = aie.objectfifo.acquire @b(Produce, 1) : memref<16xi32>
        scf.for %e = %c0i to %c16 step %c1i {
          %v = memref.load %i[%e] : memref<16xi32>
          %w = arith.addi %v, %k : i32
          memref.store %w, %o[%e] : memref<16xi32>
        }
        aie.objectfifo.release @in_b(Consume, 1)
        aie.objectfifo.release @b(Produce, 1)
      }
      aie.end
    }
    %core0 = aie.core(%c0) {
      %c0i = arith.constant 0 : index
      %c1i = arith.constant 1 : index
      %c32 = arith.constant 32 : index
      %cmax = arith.constant 0xFFFFFFFF : index
      scf.for %n = %c0i to %cmax step %c1i {
        %i = aie.objectfifo.acquire @j(Consume, 1) : memref<32xi32>
        %o = aie.objectfifo.acquire @out(Produce, 1) : memref<32xi32>
        scf.for %e = %c0i to %c32 step %c1i {
          %v = memref.load %i[%e] : memref<32xi32>
          memref.store %v, %o[%e] : memref<32xi32>
        }
        aie.objectfifo.release @out(Produce, 1)
        aie.objectfifo.release @j(Consume, 1)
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
      %to = aiex.dma_configure_task_for @out {
        aie.dma_bd(%y : memref<32xi32> offset = 0 len = 32)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to)
      aiex.dma_start_task(%ta)
      aiex.dma_start_task(%tb)
      aiex.dma_await_task(%to)
      aiex.dma_await_task(%ta)
      aiex.dma_await_task(%tb)
      aiex.dma_channel_rearm_for [@a, @b]
    }
  }
}

// -----

module @rearmed_after_the_drain_of_a_core_filling_before_it_takes {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %shim1 = aie.tile(1, 0)
    %mem = aie.tile(0, 1)
    %c1 = aie.tile(0, 2)
    %c2 = aie.tile(1, 2)
    %c0 = aie.tile(0, 3)
    aie.objectfifo @in_a(%shim, {%c1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_b(%shim1, {%c2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @a(%c1, {%mem}, 1 : i32) {cons_ports = [#aie.end_port<DMA : 0>], iter_count = 1 : i32, transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @b(%c2, {%mem}, 1 : i32) {cons_ports = [#aie.end_port<DMA : 0>], iter_count = 1 : i32, transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @j(%mem, {%c0}, 1 : i32) : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo.link [@a, @b] -> [@j]([0, 16] [])
    aie.objectfifo @out(%c0, {%shim}, 1 : i32) : !aie.objectfifo<memref<32xi32>>
    %core1 = aie.core(%c1) {
      %c0i = arith.constant 0 : index
      %c1i = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %cmax = arith.constant 0xFFFFFFFF : index
      %k = arith.constant 1000 : i32
      scf.for %n = %c0i to %cmax step %c1i {
        %i = aie.objectfifo.acquire @in_a(Consume, 1) : memref<16xi32>
        %o = aie.objectfifo.acquire @a(Produce, 1) : memref<16xi32>
        scf.for %e = %c0i to %c16 step %c1i {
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
      %c0i = arith.constant 0 : index
      %c1i = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %cmax = arith.constant 0xFFFFFFFF : index
      %k = arith.constant 2000 : i32
      scf.for %n = %c0i to %cmax step %c1i {
        %i = aie.objectfifo.acquire @in_b(Consume, 1) : memref<16xi32>
        %o = aie.objectfifo.acquire @b(Produce, 1) : memref<16xi32>
        scf.for %e = %c0i to %c16 step %c1i {
          %v = memref.load %i[%e] : memref<16xi32>
          %w = arith.addi %v, %k : i32
          memref.store %w, %o[%e] : memref<16xi32>
        }
        aie.objectfifo.release @in_b(Consume, 1)
        aie.objectfifo.release @b(Produce, 1)
      }
      aie.end
    }
    %core0 = aie.core(%c0) {
      %c0i = arith.constant 0 : index
      %c1i = arith.constant 1 : index
      %cmax = arith.constant 0xFFFFFFFF : index
      scf.for %n = %c0i to %cmax step %c1i {
        %o = aie.objectfifo.acquire @out(Produce, 1) : memref<32xi32>
        aie.objectfifo.release @out(Produce, 1)
        %i = aie.objectfifo.acquire @j(Consume, 1) : memref<32xi32>
        aie.objectfifo.release @j(Consume, 1)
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
      %to = aiex.dma_configure_task_for @out {
        aie.dma_bd(%y : memref<32xi32> offset = 0 len = 32)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to)
      aiex.dma_start_task(%ta)
      aiex.dma_start_task(%tb)
      aiex.dma_await_task(%to)
      aiex.dma_await_task(%ta)
      aiex.dma_await_task(%tb)
      // expected-error@+1 {{re-arms @a before the call's transfers are done (no wait before it is on @a or a fifo its objects reach)}}
      aiex.dma_channel_rearm_for [@a, @b]
    }
  }
}

// -----

module @rearmed_with_no_wait_on_what_the_reading_core_fills {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %shim1 = aie.tile(1, 0)
    %mem = aie.tile(0, 1)
    %c1 = aie.tile(0, 2)
    %c2 = aie.tile(1, 2)
    %c0 = aie.tile(0, 3)
    aie.objectfifo @in_a(%shim, {%c1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_b(%shim1, {%c2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @a(%c1, {%mem}, 1 : i32) {cons_ports = [#aie.end_port<DMA : 0>], iter_count = 1 : i32, transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @b(%c2, {%mem}, 1 : i32) {cons_ports = [#aie.end_port<DMA : 0>], iter_count = 1 : i32, transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @j(%mem, {%c0}, 1 : i32) : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo.link [@a, @b] -> [@j]([0, 16] [])
    aie.objectfifo @out(%c0, {%shim}, 1 : i32) : !aie.objectfifo<memref<32xi32>>
    %core1 = aie.core(%c1) {
      %c0i = arith.constant 0 : index
      %c1i = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %cmax = arith.constant 0xFFFFFFFF : index
      %k = arith.constant 1000 : i32
      scf.for %n = %c0i to %cmax step %c1i {
        %i = aie.objectfifo.acquire @in_a(Consume, 1) : memref<16xi32>
        %o = aie.objectfifo.acquire @a(Produce, 1) : memref<16xi32>
        scf.for %e = %c0i to %c16 step %c1i {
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
      %c0i = arith.constant 0 : index
      %c1i = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %cmax = arith.constant 0xFFFFFFFF : index
      %k = arith.constant 2000 : i32
      scf.for %n = %c0i to %cmax step %c1i {
        %i = aie.objectfifo.acquire @in_b(Consume, 1) : memref<16xi32>
        %o = aie.objectfifo.acquire @b(Produce, 1) : memref<16xi32>
        scf.for %e = %c0i to %c16 step %c1i {
          %v = memref.load %i[%e] : memref<16xi32>
          %w = arith.addi %v, %k : i32
          memref.store %w, %o[%e] : memref<16xi32>
        }
        aie.objectfifo.release @in_b(Consume, 1)
        aie.objectfifo.release @b(Produce, 1)
      }
      aie.end
    }
    %core0 = aie.core(%c0) {
      %c0i = arith.constant 0 : index
      %c1i = arith.constant 1 : index
      %c32 = arith.constant 32 : index
      %cmax = arith.constant 0xFFFFFFFF : index
      scf.for %n = %c0i to %cmax step %c1i {
        %i = aie.objectfifo.acquire @j(Consume, 1) : memref<32xi32>
        %o = aie.objectfifo.acquire @out(Produce, 1) : memref<32xi32>
        scf.for %e = %c0i to %c32 step %c1i {
          %v = memref.load %i[%e] : memref<32xi32>
          memref.store %v, %o[%e] : memref<32xi32>
        }
        aie.objectfifo.release @j(Consume, 1)
        aie.objectfifo.release @out(Produce, 1)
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
      %to = aiex.dma_configure_task_for @out {
        aie.dma_bd(%y : memref<32xi32> offset = 0 len = 32)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to)
      aiex.dma_start_task(%ta)
      aiex.dma_start_task(%tb)
      aiex.dma_await_task(%ta)
      aiex.dma_await_task(%tb)
      // expected-error@+1 {{re-arms @a before the call's transfers are done (no wait before it is on @a or a fifo its objects reach)}}
      aiex.dma_channel_rearm_for [@a, @b]
    }
  }
}

// -----

module @rearmed_where_every_receiving_pool_reaches_the_reading_core_s_drain {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %shim1 = aie.tile(1, 0)
    %mem = aie.tile(0, 1)
    %c1 = aie.tile(0, 2)
    %c2 = aie.tile(1, 2)
    %c0 = aie.tile(0, 3)
    %cb = aie.tile(0, 4)
    aie.objectfifo @in_a(%shim, {%c1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_b(%shim1, {%c2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @a(%c1, {%mem, %cb}, [1 : i32, 1 : i32, 1 : i32]) {cons_ports = [#aie.end_port<DMA : 0>, #aie.end_port<DMA : 0>], iter_count = 1 : i32, transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @b(%c2, {%mem, %cb}, [1 : i32, 1 : i32, 1 : i32]) {cons_ports = [#aie.end_port<DMA : 0>, #aie.end_port<DMA : 0>], iter_count = 1 : i32, transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @j(%mem, {%c0}, 1 : i32) : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo.link [@a, @b] -> [@j]([0, 16] [])
    aie.objectfifo @k(%cb, {%c0}, [1 : i32, 1 : i32]) : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo.allocate @k(%cb)
    aie.objectfifo.link [@a, @b] -> [@k]([0, 16] [])
    aie.objectfifo @out(%c0, {%shim}, 1 : i32) : !aie.objectfifo<memref<32xi32>>
    %core1 = aie.core(%c1) {
      %c0i = arith.constant 0 : index
      %c1i = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %cmax = arith.constant 0xFFFFFFFF : index
      %k = arith.constant 1000 : i32
      scf.for %n = %c0i to %cmax step %c1i {
        %i = aie.objectfifo.acquire @in_a(Consume, 1) : memref<16xi32>
        %o = aie.objectfifo.acquire @a(Produce, 1) : memref<16xi32>
        scf.for %e = %c0i to %c16 step %c1i {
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
      %c0i = arith.constant 0 : index
      %c1i = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %cmax = arith.constant 0xFFFFFFFF : index
      %k = arith.constant 2000 : i32
      scf.for %n = %c0i to %cmax step %c1i {
        %i = aie.objectfifo.acquire @in_b(Consume, 1) : memref<16xi32>
        %o = aie.objectfifo.acquire @b(Produce, 1) : memref<16xi32>
        scf.for %e = %c0i to %c16 step %c1i {
          %v = memref.load %i[%e] : memref<16xi32>
          %w = arith.addi %v, %k : i32
          memref.store %w, %o[%e] : memref<16xi32>
        }
        aie.objectfifo.release @in_b(Consume, 1)
        aie.objectfifo.release @b(Produce, 1)
      }
      aie.end
    }
    %core0 = aie.core(%c0) {
      %c0i = arith.constant 0 : index
      %c1i = arith.constant 1 : index
      %c32 = arith.constant 32 : index
      %cmax = arith.constant 0xFFFFFFFF : index
      scf.for %n = %c0i to %cmax step %c1i {
        %i = aie.objectfifo.acquire @j(Consume, 1) : memref<32xi32>
        %h = aie.objectfifo.acquire @k(Consume, 1) : memref<32xi32>
        %o = aie.objectfifo.acquire @out(Produce, 1) : memref<32xi32>
        scf.for %e = %c0i to %c32 step %c1i {
          %v = memref.load %i[%e] : memref<32xi32>
          %u = memref.load %h[%e] : memref<32xi32>
          %w = arith.addi %v, %u : i32
          memref.store %w, %o[%e] : memref<32xi32>
        }
        aie.objectfifo.release @j(Consume, 1)
        aie.objectfifo.release @k(Consume, 1)
        aie.objectfifo.release @out(Produce, 1)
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
      %to = aiex.dma_configure_task_for @out {
        aie.dma_bd(%y : memref<32xi32> offset = 0 len = 32)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to)
      aiex.dma_start_task(%ta)
      aiex.dma_start_task(%tb)
      aiex.dma_await_task(%to)
      aiex.dma_await_task(%ta)
      aiex.dma_await_task(%tb)
      aiex.dma_channel_rearm_for [@a, @b]
    }
  }
}

// -----

module @rearmed_after_the_drain_of_a_core_filling_on_some_passes {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %shim1 = aie.tile(1, 0)
    %mem = aie.tile(0, 1)
    %c1 = aie.tile(0, 2)
    %c2 = aie.tile(1, 2)
    %c0 = aie.tile(0, 3)
    aie.objectfifo @in_a(%shim, {%c1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_b(%shim1, {%c2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @a(%c1, {%mem}, 1 : i32) {cons_ports = [#aie.end_port<DMA : 0>], iter_count = 1 : i32, transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @b(%c2, {%mem}, 1 : i32) {cons_ports = [#aie.end_port<DMA : 0>], iter_count = 1 : i32, transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @j(%mem, {%c0}, 1 : i32) : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo.link [@a, @b] -> [@j]([0, 16] [])
    aie.objectfifo @out(%c0, {%shim}, 1 : i32) : !aie.objectfifo<memref<32xi32>>
    %core1 = aie.core(%c1) {
      %c0i = arith.constant 0 : index
      %c1i = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %cmax = arith.constant 0xFFFFFFFF : index
      %k = arith.constant 1000 : i32
      scf.for %n = %c0i to %cmax step %c1i {
        %i = aie.objectfifo.acquire @in_a(Consume, 1) : memref<16xi32>
        %o = aie.objectfifo.acquire @a(Produce, 1) : memref<16xi32>
        scf.for %e = %c0i to %c16 step %c1i {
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
      %c0i = arith.constant 0 : index
      %c1i = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %cmax = arith.constant 0xFFFFFFFF : index
      %k = arith.constant 2000 : i32
      scf.for %n = %c0i to %cmax step %c1i {
        %i = aie.objectfifo.acquire @in_b(Consume, 1) : memref<16xi32>
        %o = aie.objectfifo.acquire @b(Produce, 1) : memref<16xi32>
        scf.for %e = %c0i to %c16 step %c1i {
          %v = memref.load %i[%e] : memref<16xi32>
          %w = arith.addi %v, %k : i32
          memref.store %w, %o[%e] : memref<16xi32>
        }
        aie.objectfifo.release @in_b(Consume, 1)
        aie.objectfifo.release @b(Produce, 1)
      }
      aie.end
    }
    %core0 = aie.core(%c0) {
      %c0i = arith.constant 0 : index
      %c1i = arith.constant 1 : index
      %c32 = arith.constant 32 : index
      %c4i = arith.constant 4 : index
      %cmax = arith.constant 0xFFFFFFFF : index
      scf.for %n = %c0i to %cmax step %c1i {
        %i = aie.objectfifo.acquire @j(Consume, 1) : memref<32xi32>
        %r = arith.remui %n, %c4i : index
        %first = arith.cmpi eq, %r, %c0i : index
        scf.if %first {
          %o = aie.objectfifo.acquire @out(Produce, 1) : memref<32xi32>
          scf.for %e = %c0i to %c32 step %c1i {
            %v = memref.load %i[%e] : memref<32xi32>
            memref.store %v, %o[%e] : memref<32xi32>
          }
          aie.objectfifo.release @out(Produce, 1)
        }
        aie.objectfifo.release @j(Consume, 1)
      }
      aie.end
    }
    aie.runtime_sequence @seq(%x: memref<128xi32>, %y: memref<32xi32>) {
      %ta = aiex.dma_configure_task_for @in_a {
        aie.dma_bd(%x : memref<128xi32> offset = 0 len = 64)
        aie.end
      } {issue_token = true}
      %tb = aiex.dma_configure_task_for @in_b {
        aie.dma_bd(%x : memref<128xi32> offset = 64 len = 64)
        aie.end
      } {issue_token = true}
      %to = aiex.dma_configure_task_for @out {
        aie.dma_bd(%y : memref<32xi32> offset = 0 len = 32)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to)
      aiex.dma_start_task(%ta)
      aiex.dma_start_task(%tb)
      aiex.dma_await_task(%to)
      aiex.dma_await_task(%ta)
      aiex.dma_await_task(%tb)
      // expected-error@+1 {{re-arms @a before the call's transfers are done (no wait before it is on @a or a fifo its objects reach)}}
      aiex.dma_channel_rearm_for [@a, @b]
    }
  }
}

// -----

module @rearmed_where_a_second_receiving_pool_reaches_no_wait {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %shim1 = aie.tile(1, 0)
    %mem = aie.tile(0, 1)
    %c1 = aie.tile(0, 2)
    %c2 = aie.tile(1, 2)
    %c0 = aie.tile(0, 3)
    %c3 = aie.tile(1, 3)
    aie.objectfifo @in_a(%shim, {%c1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_b(%shim1, {%c2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @a(%c1, {%mem, %c3}, [1 : i32, 1 : i32, 1 : i32]) {cons_ports = [#aie.end_port<DMA : 0>, #aie.end_port<DMA : 0>], iter_count = 1 : i32, transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @b(%c2, {%mem}, 1 : i32) {cons_ports = [#aie.end_port<DMA : 0>], iter_count = 1 : i32, transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @j(%mem, {%c0}, 1 : i32) : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo.link [@a, @b] -> [@j]([0, 16] [])
    aie.objectfifo @out(%c0, {%shim}, 1 : i32) : !aie.objectfifo<memref<32xi32>>
    %core1 = aie.core(%c1) {
      %c0i = arith.constant 0 : index
      %c1i = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %cmax = arith.constant 0xFFFFFFFF : index
      %k = arith.constant 1000 : i32
      scf.for %n = %c0i to %cmax step %c1i {
        %i = aie.objectfifo.acquire @in_a(Consume, 1) : memref<16xi32>
        %o = aie.objectfifo.acquire @a(Produce, 1) : memref<16xi32>
        scf.for %e = %c0i to %c16 step %c1i {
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
      %c0i = arith.constant 0 : index
      %c1i = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %cmax = arith.constant 0xFFFFFFFF : index
      %k = arith.constant 2000 : i32
      scf.for %n = %c0i to %cmax step %c1i {
        %i = aie.objectfifo.acquire @in_b(Consume, 1) : memref<16xi32>
        %o = aie.objectfifo.acquire @b(Produce, 1) : memref<16xi32>
        scf.for %e = %c0i to %c16 step %c1i {
          %v = memref.load %i[%e] : memref<16xi32>
          %w = arith.addi %v, %k : i32
          memref.store %w, %o[%e] : memref<16xi32>
        }
        aie.objectfifo.release @in_b(Consume, 1)
        aie.objectfifo.release @b(Produce, 1)
      }
      aie.end
    }
    %core0 = aie.core(%c0) {
      %c0i = arith.constant 0 : index
      %c1i = arith.constant 1 : index
      %c32 = arith.constant 32 : index
      %cmax = arith.constant 0xFFFFFFFF : index
      scf.for %n = %c0i to %cmax step %c1i {
        %i = aie.objectfifo.acquire @j(Consume, 1) : memref<32xi32>
        %o = aie.objectfifo.acquire @out(Produce, 1) : memref<32xi32>
        scf.for %e = %c0i to %c32 step %c1i {
          %v = memref.load %i[%e] : memref<32xi32>
          memref.store %v, %o[%e] : memref<32xi32>
        }
        aie.objectfifo.release @j(Consume, 1)
        aie.objectfifo.release @out(Produce, 1)
      }
      aie.end
    }
    %core3 = aie.core(%c3) {
      %c0i = arith.constant 0 : index
      %c1i = arith.constant 1 : index
      %cmax = arith.constant 0xFFFFFFFF : index
      %sum = aie.buffer(%c3) {sym_name = "sum"} : memref<16xi32>
      scf.for %n = %c0i to %cmax step %c1i {
        %i = aie.objectfifo.acquire @a(Consume, 1) : memref<16xi32>
        %v = memref.load %i[%c0i] : memref<16xi32>
        memref.store %v, %sum[%c0i] : memref<16xi32>
        aie.objectfifo.release @a(Consume, 1)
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
      %to = aiex.dma_configure_task_for @out {
        aie.dma_bd(%y : memref<32xi32> offset = 0 len = 32)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to)
      aiex.dma_start_task(%ta)
      aiex.dma_start_task(%tb)
      aiex.dma_await_task(%to)
      aiex.dma_await_task(%ta)
      aiex.dma_await_task(%tb)
      // expected-error@+1 {{re-arms @a before the call's transfers are done (no wait before it is on @a or a fifo its objects reach)}}
      aiex.dma_channel_rearm_for [@a, @b]
    }
  }
}
