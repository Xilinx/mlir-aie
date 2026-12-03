//===- shim_gates_dispatch_refused.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: not aie-opt --aie-resource-stages %s 2>&1 | FileCheck %s

// shim_gates_dispatch.mlir with @narrow_b setting each core's lock before
// writing its word: no proof holds within @narrow_b's dispatches, and so none
// within any sequence's (each dispatching sequence has one, or none does).
// @out0 and @out1 share with nothing, and three receiving ends need three
// channels.
// CHECK: error: no ShimNOCTile on the device has 3 input/3 output DMA channel(s) free

module @one_sequence_writes_after_set {
  aie.device(npu2_1col) {
    %t0 = aie.logical_tile<CoreTile>(0, 2)
    %t1 = aie.logical_tile<CoreTile>(0, 3)
    %t2 = aie.logical_tile<CoreTile>(0, 4)
    %shim = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.objectfifo @in0(%shim, {%t0}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out0(%t0, {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in1(%shim, {%t1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out1(%t1, {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in2(%shim, {%t2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out2(%t2, {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    %rtp0 = aie.buffer(%t0) {sym_name = "rtp0"} : memref<1xi32>
    %lock0 = aie.lock(%t0)
    %rtp1 = aie.buffer(%t1) {sym_name = "rtp1"} : memref<1xi32>
    %lock1 = aie.lock(%t1)
    aie.core(%t0) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %wait = arith.constant 1 : i32
      %give = arith.constant 1 : i32
      scf.while : () -> () {
        %true = arith.constant true
        scf.condition(%true)
      } do {
        aie.use_lock(%lock0, Acquire, %wait)
        %n = memref.load %rtp0[%c0] : memref<1xi32>
        aie.use_lock(%lock0, Release, %give)
        %rows = arith.index_cast %n : i32 to index
        %h = aie.objectfifo.acquire @in0(Consume, 1) : memref<16xi32>
        aie.objectfifo.release @in0(Consume, 1)
        scf.for %j = %c0 to %rows step %c1 {
          %o = aie.objectfifo.acquire @out0(Produce, 1) : memref<16xi32>
          scf.for %k = %c0 to %c4 step %c1 {
            %i = aie.objectfifo.acquire @in0(Consume, 1) : memref<16xi32>
            aie.objectfifo.release @in0(Consume, 1)
          }
          aie.objectfifo.release @out0(Produce, 1)
        }
        scf.yield
      }
      aie.end
    }
    aie.core(%t1) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %wait = arith.constant 1 : i32
      %give = arith.constant 1 : i32
      scf.while : () -> () {
        %true = arith.constant true
        scf.condition(%true)
      } do {
        aie.use_lock(%lock1, Acquire, %wait)
        %n = memref.load %rtp1[%c0] : memref<1xi32>
        aie.use_lock(%lock1, Release, %give)
        %rows = arith.index_cast %n : i32 to index
        %h = aie.objectfifo.acquire @in1(Consume, 1) : memref<16xi32>
        aie.objectfifo.release @in1(Consume, 1)
        scf.for %j = %c0 to %rows step %c1 {
          %o = aie.objectfifo.acquire @out1(Produce, 1) : memref<16xi32>
          scf.for %k = %c0 to %c4 step %c1 {
            %i = aie.objectfifo.acquire @in1(Consume, 1) : memref<16xi32>
            aie.objectfifo.release @in1(Consume, 1)
          }
          aie.objectfifo.release @out1(Produce, 1)
        }
        scf.yield
      }
      aie.end
    }
    aie.core(%t2) {
      %i = aie.objectfifo.acquire @in2(Consume, 1) : memref<16xi32>
      %o = aie.objectfifo.acquire @out2(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @in2(Consume, 1)
      aie.objectfifo.release @out2(Produce, 1)
      aie.end
    }
    aie.runtime_sequence @wide_a(%a: memref<528xi32>, %b: memref<128xi32>) {
      %rows = arith.constant 8 : i32
      %go = arith.constant 1 : i32
      aiex.npu.rtp_write(@rtp0, 0, %rows) : i32
      aiex.set_lock(%lock0, %go)
      %ti0 = aiex.dma_configure_task_for @in0 {
        aie.dma_bd(%a : memref<528xi32> offset = 0 len = 528)
        aie.end
      } {issue_token = true}
      %to0 = aiex.dma_configure_task_for @out0 {
        aie.dma_bd(%b : memref<128xi32> offset = 0 len = 128)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to0)
      aiex.dma_start_task(%ti0)
      aiex.npu.rtp_write(@rtp1, 0, %rows) : i32
      aiex.set_lock(%lock1, %go)
      %ti1 = aiex.dma_configure_task_for @in1 {
        aie.dma_bd(%a : memref<528xi32> offset = 0 len = 528)
        aie.end
      } {issue_token = true}
      %to1 = aiex.dma_configure_task_for @out1 {
        aie.dma_bd(%b : memref<128xi32> offset = 0 len = 128)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to1)
      aiex.dma_start_task(%ti1)
      aiex.dma_await_task(%to0)
      aiex.dma_await_task(%ti0)
      aiex.dma_await_task(%to1)
      aiex.dma_await_task(%ti1)
    }
    aie.runtime_sequence @wide_b(%a: memref<528xi32>, %b: memref<128xi32>) {
      %rows = arith.constant 8 : i32
      %go = arith.constant 1 : i32
      aiex.npu.rtp_write(@rtp0, 0, %rows) : i32
      aiex.set_lock(%lock0, %go)
      %ti0 = aiex.dma_configure_task_for @in0 {
        aie.dma_bd(%a : memref<528xi32> offset = 0 len = 528)
        aie.end
      } {issue_token = true}
      %to0 = aiex.dma_configure_task_for @out0 {
        aie.dma_bd(%b : memref<128xi32> offset = 0 len = 128)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to0)
      aiex.dma_start_task(%ti0)
      aiex.npu.rtp_write(@rtp1, 0, %rows) : i32
      aiex.set_lock(%lock1, %go)
      %ti1 = aiex.dma_configure_task_for @in1 {
        aie.dma_bd(%a : memref<528xi32> offset = 0 len = 528)
        aie.end
      } {issue_token = true}
      %to1 = aiex.dma_configure_task_for @out1 {
        aie.dma_bd(%b : memref<128xi32> offset = 0 len = 128)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to1)
      aiex.dma_start_task(%ti1)
      aiex.dma_await_task(%to0)
      aiex.dma_await_task(%ti0)
      aiex.dma_await_task(%to1)
      aiex.dma_await_task(%ti1)
    }
    aie.runtime_sequence @narrow_a(%a: memref<144xi32>, %b: memref<32xi32>) {
      %rows = arith.constant 2 : i32
      %go = arith.constant 1 : i32
      aiex.npu.rtp_write(@rtp0, 0, %rows) : i32
      aiex.set_lock(%lock0, %go)
      %ti0 = aiex.dma_configure_task_for @in0 {
        aie.dma_bd(%a : memref<144xi32> offset = 0 len = 144)
        aie.end
      } {issue_token = true}
      %to0 = aiex.dma_configure_task_for @out0 {
        aie.dma_bd(%b : memref<32xi32> offset = 0 len = 32)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to0)
      aiex.dma_start_task(%ti0)
      aiex.npu.rtp_write(@rtp1, 0, %rows) : i32
      aiex.set_lock(%lock1, %go)
      %ti1 = aiex.dma_configure_task_for @in1 {
        aie.dma_bd(%a : memref<144xi32> offset = 0 len = 144)
        aie.end
      } {issue_token = true}
      %to1 = aiex.dma_configure_task_for @out1 {
        aie.dma_bd(%b : memref<32xi32> offset = 0 len = 32)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to1)
      aiex.dma_start_task(%ti1)
      aiex.dma_await_task(%to0)
      aiex.dma_await_task(%ti0)
      aiex.dma_await_task(%to1)
      aiex.dma_await_task(%ti1)
    }
    aie.runtime_sequence @narrow_b(%a: memref<144xi32>, %b: memref<32xi32>) {
      %rows = arith.constant 2 : i32
      %go = arith.constant 1 : i32
      aiex.set_lock(%lock0, %go)
      aiex.npu.rtp_write(@rtp0, 0, %rows) : i32
      %ti0 = aiex.dma_configure_task_for @in0 {
        aie.dma_bd(%a : memref<144xi32> offset = 0 len = 144)
        aie.end
      } {issue_token = true}
      %to0 = aiex.dma_configure_task_for @out0 {
        aie.dma_bd(%b : memref<32xi32> offset = 0 len = 32)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to0)
      aiex.dma_start_task(%ti0)
      aiex.set_lock(%lock1, %go)
      aiex.npu.rtp_write(@rtp1, 0, %rows) : i32
      %ti1 = aiex.dma_configure_task_for @in1 {
        aie.dma_bd(%a : memref<144xi32> offset = 0 len = 144)
        aie.end
      } {issue_token = true}
      %to1 = aiex.dma_configure_task_for @out1 {
        aie.dma_bd(%b : memref<32xi32> offset = 0 len = 32)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to1)
      aiex.dma_start_task(%ti1)
      aiex.dma_await_task(%to0)
      aiex.dma_await_task(%ti0)
      aiex.dma_await_task(%to1)
      aiex.dma_await_task(%ti1)
    }
    aie.runtime_sequence @add(%a: memref<16xi32>, %b: memref<16xi32>) {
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
