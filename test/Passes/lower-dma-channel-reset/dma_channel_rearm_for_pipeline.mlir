//===- dma_channel_rearm_for_pipeline.mlir ---------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Two cores each send a line out of order (iter_count = 1) into their segment
// of a mem tile join the host drains. Each call re-arms the bounded channels
// for the next with aiex.dma_channel_rearm_for: aie-objectfifo-verify takes
// their bound per call, and the op becomes one START_QUEUE write per channel,
// with the head BD and repeat count each was armed with at load. The mem tile's
// out-of-order channel, which both lanes share, is pushed once. No reset and
// no lock write: the cores' objects for the next call stay as they are.

// RUN: aie-opt --aie-objectFifo-stateful-transform --aie-assign-lock-ids --aie-assign-bd-ids \
// RUN:   --aie-materialize-runtime-sequences --aie-lower-dma-channel-reset \
// RUN:   --aie-dma-to-npu %s | FileCheck %s

// CHECK-LABEL: aie.runtime_sequence @seq
// CHECK:       aiex.dma_await_task
// CHECK-NOT:   aiex.npu.maskwrite32
// CHECK-NOT:   aiex.set_lock
// Core (0, 2) MM2S 0 (0x0021de14): BD 2, one object.
// CHECK:       %[[AV:.*]] = arith.constant 2 : i32
// CHECK-NEXT:  %[[A:.*]] = arith.constant 2219540 : i32
// CHECK-NEXT:  aiex.npu.write32(%[[A]], %[[AV]]) : i32, i32
// Mem tile (0, 1) S2MM 0 (0x001a0604): BD 0, two packets (repeat 1), pushed
// once for both lanes.
// CHECK-NEXT:  %[[MV:.*]] = arith.constant 65536 : i32
// CHECK-NEXT:  %[[M:.*]] = arith.constant 1705476 : i32
// CHECK-NEXT:  aiex.npu.write32(%[[M]], %[[MV]]) : i32, i32
// Core (1, 2) MM2S 0 (0x0221de14): BD 2.
// CHECK-NEXT:  %[[BV:.*]] = arith.constant 2 : i32
// CHECK-NEXT:  %[[B:.*]] = arith.constant 35773972 : i32
// CHECK-NEXT:  aiex.npu.write32(%[[B]], %[[BV]]) : i32, i32
// CHECK-NEXT:  }
// CHECK-NOT:   aiex.dma_channel_rearm_for
// CHECK-NOT:   aie.objectfifo_rearm_binding

module @join_rearmed_per_call {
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
