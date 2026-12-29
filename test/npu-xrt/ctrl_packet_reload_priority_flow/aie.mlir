//===- aie.mlir ------------------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Loads by control packets a design whose data travels on prioritized packet
// flows, one of them from the shim DMA channel the control overlay also sends
// control packets from. The reload keeps only the overlay's switch settings,
// so it must configure these flows itself (#3837). Core (0,2) adds 2.

module {
  aie.device(npu2) @main {
    aie.runtime_sequence @sequence(%arg : memref<16xi32>) {
      aiex.configure @pd {
        aiex.run @pd_sequence (%arg) : (memref<16xi32>)
      }
    }
  }
  aie.device(npu2) @pd {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    %bin = aie.buffer(%t02) {sym_name = "bin"} : memref<16xi32>
    %bout = aie.buffer(%t02) {sym_name = "bout"} : memref<16xi32>
    %in_prod = aie.lock(%t02, 0) {init = 1 : i32, sym_name = "in_prod"}
    %in_cons = aie.lock(%t02, 1) {init = 0 : i32, sym_name = "in_cons"}
    %out_prod = aie.lock(%t02, 2) {init = 1 : i32, sym_name = "out_prod"}
    %out_cons = aie.lock(%t02, 3) {init = 0 : i32, sym_name = "out_cons"}
    aie.packet_flow(5) {
      aie.packet_source<%t00, DMA : 0>
      aie.packet_dest<%t02, DMA : 0>
    } {priority_route = true}
    aie.packet_flow(6) {
      aie.packet_source<%t02, DMA : 0>
      aie.packet_dest<%t00, DMA : 0>
    } {priority_route = true}
    aie.core(%t02) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %k = arith.constant 2 : i32
      %one = arith.constant 1 : i32
      aie.use_lock(%in_cons, AcquireGreaterEqual, %one)
      aie.use_lock(%out_prod, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c16 step %c1 {
        %x = memref.load %bin[%i] : memref<16xi32>
        %y = arith.addi %x, %k : i32
        memref.store %y, %bout[%i] : memref<16xi32>
      }
      aie.use_lock(%in_prod, Release, %one)
      aie.use_lock(%out_cons, Release, %one)
      aie.end
    }
    aie.mem(%t02) {
      %0 = aie.dma(S2MM, 0) [{
        %c1 = arith.constant 1 : i32
        aie.use_lock(%in_prod, AcquireGreaterEqual, %c1)
        aie.dma_bd(%bin : memref<16xi32>)
        aie.use_lock(%in_cons, Release, %c1)
      }]
      %1 = aie.dma(MM2S, 0) [{
        %c1 = arith.constant 1 : i32
        aie.use_lock(%out_cons, AcquireGreaterEqual, %c1)
        aie.dma_bd(%bout : memref<16xi32>) {packet = #aie.packet_info<pkt_type = 0, pkt_id = 6>}
        aie.use_lock(%out_prod, Release, %c1)
      }]
      aie.end
    }
    aie.shim_dma_allocation @pin (%t00, MM2S, 0)
    aie.shim_dma_allocation @pout (%t00, S2MM, 0)
    aie.runtime_sequence @pd_sequence(%a : memref<16xi32>) {
      %c0 = arith.constant 0 : i64
      %c1 = arith.constant 1 : i64
      %c16 = arith.constant 16 : i64
      %mcpy_task_0 = aiex.dma_configure_task_for @pin {
        aie.dma_bd(%a : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32, packet = #aie.packet_info<pkt_id = 5>}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @pout {
        aie.dma_bd(%a : memref<16xi32> offset = 0 len = 16) {bd_id = 1 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_await_task(%mcpy_task_1)
      aiex.dma_free_task(%mcpy_task_0)
    }
  }
}
