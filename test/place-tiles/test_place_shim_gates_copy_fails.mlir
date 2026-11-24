//===- test_place_shim_gates_copy_fails.mlir -------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: not aie-opt --aie-place-tiles %s 2>&1 | FileCheck %s --check-prefix=SEQ
// RUN: aie-opt --aie-place-tiles="placer=sa_placer sa-seed=1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SA

// Three cores each relay a shim input to the host in a sequence of their own,
// as in test_place_shim_gates_proven.mlir, but c0's loop releases more than it
// acquires, so the copy the placers prove shim gates on fails
// aie-objectfifo-verify. With no gate the three receiving ends cannot take
// turns on the shim's two channels, and the refusal says why.
// SEQ: error: no ShimNOCTile on the device has 3 input/3 output DMA channel(s) free
// SEQ: note: receiving ends share by no proven gate: the copy proving them does not verify: 'aie.objectfifo.acquire' op cannot release more elements
// SA:  warning: SA placer's resource estimate is over capacity
// SA:  note: receiving shim ends share by no proven gate: the copy proving them does not verify: 'aie.objectfifo.acquire' op cannot release more elements

module @copy_fails {
  aie.device(npu2_1col) {
    %c0 = aie.logical_tile<CoreTile>(0, 2)
    %c1 = aie.logical_tile<CoreTile>(0, 3)
    %c2 = aie.logical_tile<CoreTile>(0, 4)
    %shim = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.objectfifo @in0(%shim, {%c0}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out0(%c0, {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in1(%shim, {%c1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out1(%c1, {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in2(%shim, {%c2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out2(%c2, {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%c0) {
      %lo = arith.constant 0 : index
      %hi = arith.constant 4 : index
      %step = arith.constant 1 : index
      scf.for %j = %lo to %hi step %step {
        %i = aie.objectfifo.acquire @in0(Consume, 1) : memref<16xi32>
        %o = aie.objectfifo.acquire @out0(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @in0(Consume, 1)
        aie.objectfifo.release @in0(Consume, 1)
        aie.objectfifo.release @out0(Produce, 1)
      }
      aie.end
    }
    aie.core(%c1) {
      %i = aie.objectfifo.acquire @in1(Consume, 1) : memref<16xi32>
      %o = aie.objectfifo.acquire @out1(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @in1(Consume, 1)
      aie.objectfifo.release @out1(Produce, 1)
      aie.end
    }
    aie.core(%c2) {
      %i = aie.objectfifo.acquire @in2(Consume, 1) : memref<16xi32>
      %o = aie.objectfifo.acquire @out2(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @in2(Consume, 1)
      aie.objectfifo.release @out2(Produce, 1)
      aie.end
    }
    aie.runtime_sequence @seq0(%a: memref<16xi32>, %b: memref<16xi32>) {
      %ti = aiex.dma_configure_task_for @in0 {
        aie.dma_bd(%a : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      %to = aiex.dma_configure_task_for @out0 {
        aie.dma_bd(%b : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to)
      aiex.dma_start_task(%ti)
      aiex.dma_await_task(%to)
      aiex.dma_await_task(%ti)
    }
    aie.runtime_sequence @seq1(%a: memref<16xi32>, %b: memref<16xi32>) {
      %ti = aiex.dma_configure_task_for @in1 {
        aie.dma_bd(%a : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      %to = aiex.dma_configure_task_for @out1 {
        aie.dma_bd(%b : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to)
      aiex.dma_start_task(%ti)
      aiex.dma_await_task(%to)
      aiex.dma_await_task(%ti)
    }
    aie.runtime_sequence @seq2(%a: memref<16xi32>, %b: memref<16xi32>) {
      %ti = aiex.dma_configure_task_for @in2 {
        aie.dma_bd(%a : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      %to = aiex.dma_configure_task_for @out2 {
        aie.dma_bd(%b : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to)
      aiex.dma_start_task(%ti)
      aiex.dma_await_task(%to)
      aiex.dma_await_task(%ti)
    }
  }
}
