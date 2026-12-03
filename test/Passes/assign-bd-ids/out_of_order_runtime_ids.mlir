//===- out_of_order_runtime_ids.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --verify-diagnostics --aie-objectFifo-stateful-transform --aie-assign-bd-ids %s | FileCheck %s

// A runtime transfer into an out-of-order flow names, in each packet's
// header, the receiving descriptor the packet fills. B, a host fill two cores
// read, and b, a second fifo, share core (0, 2)'s DMA 0, out of order: B's
// packets fill descriptor 0 there and b's descriptor 1. An
// aiex.npu.dma_memcpy_nd names 0, so b's lands in B's descriptor and the
// design hangs on the device; it is refused.

module @memcpy_names_zero {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %shim1 = aie.tile(1, 0)
    %x = aie.tile(0, 2)
    %y = aie.tile(1, 2)
    aie.objectfifo @A(%shim, {%x}, 2 : i32) {cons_ports = [#aie.end_port<DMA : 1>]} : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @B(%shim, {%x, %y}, 1 : i32) {cons_ports = [#aie.end_port<DMA : 0>, #aie.end_port<DMA : 0>], transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<32xi32>>
    // expected-note@+1 {{the flow's shim allocation}}
    aie.objectfifo @b(%shim1, {%x}, 1 : i32) {cons_ports = [#aie.end_port<DMA : 0>], transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo @o0(%x, {%shim}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @o1(%y, {%shim1}, 2 : i32) : !aie.objectfifo<memref<32xi32>>
    %cx = aie.core(%x) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c32 = arith.constant 32 : index
      %c64 = arith.constant 64 : index
      %cmax = arith.constant 2147483647 : index
      scf.for %it = %c0 to %cmax step %c1 {
        %vb = aie.objectfifo.acquire @b(Consume, 1) : memref<32xi32>
        %vB = aie.objectfifo.acquire @B(Consume, 1) : memref<32xi32>
        scf.for %k = %c0 to %c4 step %c1 {
          %va = aie.objectfifo.acquire @A(Consume, 1) : memref<64xi32>
          %vo = aie.objectfifo.acquire @o0(Produce, 1) : memref<64xi32>
          scf.for %i = %c0 to %c64 step %c1 {
            %j = arith.remui %i, %c32 : index
            %ea = memref.load %va[%i] : memref<64xi32>
            %eB = memref.load %vB[%j] : memref<32xi32>
            %eb = memref.load %vb[%j] : memref<32xi32>
            %s0 = arith.addi %ea, %eB : i32
            %s1 = arith.addi %s0, %eb : i32
            memref.store %s1, %vo[%i] : memref<64xi32>
          }
          aie.objectfifo.release @A(Consume, 1)
          aie.objectfifo.release @o0(Produce, 1)
        }
        aie.objectfifo.release @B(Consume, 1)
        aie.objectfifo.release @b(Consume, 1)
      }
      aie.end
    }
    %cy = aie.core(%y) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c32 = arith.constant 32 : index
      %cmax = arith.constant 2147483647 : index
      scf.for %it = %c0 to %cmax step %c1 {
        %vB = aie.objectfifo.acquire @B(Consume, 1) : memref<32xi32>
        %vo = aie.objectfifo.acquire @o1(Produce, 1) : memref<32xi32>
        scf.for %i = %c0 to %c32 step %c1 {
          %e = memref.load %vB[%i] : memref<32xi32>
          memref.store %e, %vo[%i] : memref<32xi32>
        }
        aie.objectfifo.release @o1(Produce, 1)
        aie.objectfifo.release @B(Consume, 1)
      }
      aie.end
    }
    aie.runtime_sequence(%A_in : memref<256xi32>, %B_in : memref<32xi32>, %b_in : memref<32xi32>, %o0_out : memref<256xi32>, %o1_out : memref<32xi32>) {
      aiex.npu.dma_memcpy_nd(%A_in[0, 0, 0, 0][1, 1, 1, 256][0, 0, 0, 1]) {id = 0 : i64, metadata = @A, issue_token = true} : memref<256xi32>
      aiex.npu.dma_memcpy_nd(%B_in[0, 0, 0, 0][1, 1, 1, 32][0, 0, 0, 1]) {id = 1 : i64, metadata = @B, issue_token = true} : memref<32xi32>
      // expected-error@+1 {{sends packets naming receiving buffer descriptor 0 into out-of-order flow @b__shim_alloc, whose receivers hold its packets in descriptor 1}}
      aiex.npu.dma_memcpy_nd(%b_in[0, 0, 0, 0][1, 1, 1, 32][0, 0, 0, 1]) {id = 2 : i64, metadata = @b, issue_token = true} : memref<32xi32>
      aiex.npu.dma_memcpy_nd(%o0_out[0, 0, 0, 0][1, 1, 1, 256][0, 0, 0, 1]) {id = 3 : i64, metadata = @o0, issue_token = true} : memref<256xi32>
      aiex.npu.dma_memcpy_nd(%o1_out[0, 0, 0, 0][1, 1, 1, 32][0, 0, 0, 1]) {id = 4 : i64, metadata = @o1, issue_token = true} : memref<32xi32>
      aiex.npu.dma_wait {symbol = @A}
      aiex.npu.dma_wait {symbol = @B}
      aiex.npu.dma_wait {symbol = @b}
      aiex.npu.dma_wait {symbol = @o0}
      aiex.npu.dma_wait {symbol = @o1}
    }
  }
}

// -----

// The same flows as tasks naming each fifo's own receiving descriptor
// (out_of_order_id 0 for B, 1 for b): accepted, and each shim allocation
// records the descriptors its packets may name.

// CHECK-LABEL: module @tasks_name_their_descriptors
// CHECK-DAG: aie.shim_dma_allocation @B__shim_alloc({{.*}}out_of_order_ids = array<i32: 0>
// CHECK-DAG: aie.shim_dma_allocation @b__shim_alloc({{.*}}out_of_order_ids = array<i32: 1>

module @tasks_name_their_descriptors {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %shim1 = aie.tile(1, 0)
    %x = aie.tile(0, 2)
    %y = aie.tile(1, 2)
    aie.objectfifo @A(%shim, {%x}, 2 : i32) {cons_ports = [#aie.end_port<DMA : 1>]} : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @B(%shim, {%x, %y}, 1 : i32) {cons_ports = [#aie.end_port<DMA : 0>, #aie.end_port<DMA : 0>], transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo @b(%shim1, {%x}, 1 : i32) {cons_ports = [#aie.end_port<DMA : 0>], transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo @o0(%x, {%shim}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @o1(%y, {%shim1}, 2 : i32) : !aie.objectfifo<memref<32xi32>>
    %cx = aie.core(%x) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c32 = arith.constant 32 : index
      %c64 = arith.constant 64 : index
      %cmax = arith.constant 2147483647 : index
      scf.for %it = %c0 to %cmax step %c1 {
        %vb = aie.objectfifo.acquire @b(Consume, 1) : memref<32xi32>
        %vB = aie.objectfifo.acquire @B(Consume, 1) : memref<32xi32>
        scf.for %k = %c0 to %c4 step %c1 {
          %va = aie.objectfifo.acquire @A(Consume, 1) : memref<64xi32>
          %vo = aie.objectfifo.acquire @o0(Produce, 1) : memref<64xi32>
          scf.for %i = %c0 to %c64 step %c1 {
            %j = arith.remui %i, %c32 : index
            %ea = memref.load %va[%i] : memref<64xi32>
            %eB = memref.load %vB[%j] : memref<32xi32>
            %eb = memref.load %vb[%j] : memref<32xi32>
            %s0 = arith.addi %ea, %eB : i32
            %s1 = arith.addi %s0, %eb : i32
            memref.store %s1, %vo[%i] : memref<64xi32>
          }
          aie.objectfifo.release @A(Consume, 1)
          aie.objectfifo.release @o0(Produce, 1)
        }
        aie.objectfifo.release @B(Consume, 1)
        aie.objectfifo.release @b(Consume, 1)
      }
      aie.end
    }
    %cy = aie.core(%y) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c32 = arith.constant 32 : index
      %cmax = arith.constant 2147483647 : index
      scf.for %it = %c0 to %cmax step %c1 {
        %vB = aie.objectfifo.acquire @B(Consume, 1) : memref<32xi32>
        %vo = aie.objectfifo.acquire @o1(Produce, 1) : memref<32xi32>
        scf.for %i = %c0 to %c32 step %c1 {
          %e = memref.load %vB[%i] : memref<32xi32>
          memref.store %e, %vo[%i] : memref<32xi32>
        }
        aie.objectfifo.release @o1(Produce, 1)
        aie.objectfifo.release @B(Consume, 1)
      }
      aie.end
    }
    aie.runtime_sequence(%A_in : memref<256xi32>, %B_in : memref<32xi32>, %b_in : memref<32xi32>, %o0_out : memref<256xi32>, %o1_out : memref<32xi32>) {
      %tA = aiex.dma_configure_task_for @A {
        aie.dma_bd(%A_in : memref<256xi32> offset = 0 len = 256)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%tA)
      %tB = aiex.dma_configure_task_for @B {
        aie.dma_bd(%B_in : memref<32xi32> offset = 0 len = 32) {out_of_order_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%tB)
      %tb = aiex.dma_configure_task_for @b {
        aie.dma_bd(%b_in : memref<32xi32> offset = 0 len = 32) {out_of_order_id = 1 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%tb)
      %to0 = aiex.dma_configure_task_for @o0 {
        aie.dma_bd(%o0_out : memref<256xi32> offset = 0 len = 256)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to0)
      %to1 = aiex.dma_configure_task_for @o1 {
        aie.dma_bd(%o1_out : memref<32xi32> offset = 0 len = 32)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to1)
      aiex.dma_await_task(%tA)
      aiex.dma_await_task(%tB)
      aiex.dma_await_task(%tb)
      aiex.dma_await_task(%to0)
      aiex.dma_await_task(%to1)
    }
  }
}

// -----

// Two senders whose flows carry no record of their receiving descriptors,
// both naming descriptor 0 on one out-of-order channel: refused.
module @hand_written_collision {
  aie.device(npu2) {
    %s0 = aie.tile(0, 0)
    %s1 = aie.tile(1, 0)
    %t = aie.tile(0, 2)
    %b0 = aie.buffer(%t) : memref<8xi32>
    %b1 = aie.buffer(%t) : memref<8xi32>
    aie.packet_flow(0) {
      aie.packet_source<%s0, DMA : 0>
      aie.packet_dest<%t, DMA : 0>
    }
    aie.packet_flow(1) {
      aie.packet_source<%s1, DMA : 0>
      aie.packet_dest<%t, DMA : 0>
    }
    aie.shim_dma_allocation @in0(%s0, MM2S, 0, <pkt_id = 0>)
    aie.shim_dma_allocation @in1(%s1, MM2S, 0, <pkt_id = 1>)
    aie.mem(%t) {
        aie.dma_start(S2MM, 0, ^bd0, ^end, repeat_count = 1) { out_of_order }
      ^bd0:
        aie.dma_bd_packet(0, 0)
        aie.dma_bd(%b0 : memref<8xi32> offset = 0 len = 8) { bd_id = 0 : i32 }
        aie.next_bd ^bd1
      ^bd1:
        aie.dma_bd_packet(0, 1)
        aie.dma_bd(%b1 : memref<8xi32> offset = 0 len = 8) { bd_id = 1 : i32 }
        aie.next_bd ^end
      ^end:
        aie.end
    }
    aie.runtime_sequence(%a : memref<8xi32>, %c : memref<8xi32>) {
      // expected-note@+1 {{the other sender}}
      aiex.npu.dma_memcpy_nd(%a[0, 0, 0, 0][1, 1, 1, 8][0, 0, 0, 1]) {id = 0 : i64, metadata = @in0} : memref<8xi32>
      // expected-error@+1 {{sends packets naming receiving buffer descriptor 0 on tile (0,2) S2MM channel 0, which @in0's packets also name there}}
      aiex.npu.dma_memcpy_nd(%c[0, 0, 0, 0][1, 1, 1, 8][0, 0, 0, 1]) {id = 0 : i64, metadata = @in1} : memref<8xi32>
    }
  }
}
