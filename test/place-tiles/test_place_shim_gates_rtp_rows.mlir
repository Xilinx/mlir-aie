//===- test_place_shim_gates_rtp_rows.mlir ---------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --pass-pipeline='builtin.module(aie-place-tiles,aie.device(aie-objectFifo-stateful-transform))' %s | FileCheck %s

// Three GEMV-shaped cores, each in a sequence of its own: an IRON barrier
// (an Acquire that leaves the lock) guards the row count the sequence
// writes, and each output takes a head object (GEMV's vector) and that many
// rows from the core's one shim input. The proof counts the head with the
// rows, 5 objects in for each out, so it covers every byte a sequence fills,
// and the three receiving ends take turns on the shim's two channels, as the
// three sending ends do. Unproven rows would leave the head's bytes in excess
// and the third receiving end without a channel.

// CHECK-LABEL: @rtp_rows_take_turns
// CHECK-COUNT-6: aie.shim_dma_allocation @{{(in|out)[0-2]}}__shim_alloc(%shim_noc_tile_0_0,

module @rtp_rows_take_turns {
  aie.device(npu2_1col) {
    %t0 = aie.logical_tile<CoreTile>(0, 2)
    %t1 = aie.logical_tile<CoreTile>(0, 3)
    %t2 = aie.logical_tile<CoreTile>(0, 4)
    %shim = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.objectfifo @in0(%shim, {%t0}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out0(%t0, {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    %rtp0 = aie.buffer(%t0) {sym_name = "rtp0"} : memref<1xi32>
    %lock0 = aie.lock(%t0)
    aie.objectfifo @in1(%shim, {%t1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out1(%t1, {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    %rtp1 = aie.buffer(%t1) {sym_name = "rtp1"} : memref<1xi32>
    %lock1 = aie.lock(%t1)
    aie.objectfifo @in2(%shim, {%t2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out2(%t2, {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    %rtp2 = aie.buffer(%t2) {sym_name = "rtp2"} : memref<1xi32>
    %lock2 = aie.lock(%t2)
    aie.core(%t0) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %one = arith.constant 1 : i32
      scf.while : () -> () {
        %true = arith.constant true
        scf.condition(%true)
      } do {
        aie.use_lock(%lock0, Acquire, %one)
        %n = memref.load %rtp0[%c0] : memref<1xi32>
        aie.use_lock(%lock0, Release, %one)
        %rows = arith.index_cast %n : i32 to index
        %h = aie.objectfifo.acquire @in0(Consume, 1) : memref<16xi32>
        aie.objectfifo.release @in0(Consume, 1)
        %o = aie.objectfifo.acquire @out0(Produce, 1) : memref<16xi32>
        scf.for %j = %c0 to %rows step %c1 {
          %i = aie.objectfifo.acquire @in0(Consume, 1) : memref<16xi32>
          aie.objectfifo.release @in0(Consume, 1)
        }
        aie.objectfifo.release @out0(Produce, 1)
        scf.yield
      }
      aie.end
    }
    aie.core(%t1) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %one = arith.constant 1 : i32
      scf.while : () -> () {
        %true = arith.constant true
        scf.condition(%true)
      } do {
        aie.use_lock(%lock1, Acquire, %one)
        %n = memref.load %rtp1[%c0] : memref<1xi32>
        aie.use_lock(%lock1, Release, %one)
        %rows = arith.index_cast %n : i32 to index
        %h = aie.objectfifo.acquire @in1(Consume, 1) : memref<16xi32>
        aie.objectfifo.release @in1(Consume, 1)
        %o = aie.objectfifo.acquire @out1(Produce, 1) : memref<16xi32>
        scf.for %j = %c0 to %rows step %c1 {
          %i = aie.objectfifo.acquire @in1(Consume, 1) : memref<16xi32>
          aie.objectfifo.release @in1(Consume, 1)
        }
        aie.objectfifo.release @out1(Produce, 1)
        scf.yield
      }
      aie.end
    }
    aie.core(%t2) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %one = arith.constant 1 : i32
      scf.while : () -> () {
        %true = arith.constant true
        scf.condition(%true)
      } do {
        aie.use_lock(%lock2, Acquire, %one)
        %n = memref.load %rtp2[%c0] : memref<1xi32>
        aie.use_lock(%lock2, Release, %one)
        %rows = arith.index_cast %n : i32 to index
        %h = aie.objectfifo.acquire @in2(Consume, 1) : memref<16xi32>
        aie.objectfifo.release @in2(Consume, 1)
        %o = aie.objectfifo.acquire @out2(Produce, 1) : memref<16xi32>
        scf.for %j = %c0 to %rows step %c1 {
          %i = aie.objectfifo.acquire @in2(Consume, 1) : memref<16xi32>
          aie.objectfifo.release @in2(Consume, 1)
        }
        aie.objectfifo.release @out2(Produce, 1)
        scf.yield
      }
      aie.end
    }
    aie.runtime_sequence @seq0(%a: memref<80xi32>, %b: memref<16xi32>) {
      %rows = arith.constant 4 : i32
      aiex.npu.rtp_write(@rtp0, 0, %rows) : i32
      %go = arith.constant 1 : i32
      aiex.set_lock(%lock0, %go)
      %ti = aiex.dma_configure_task_for @in0 {
        aie.dma_bd(%a : memref<80xi32> offset = 0 len = 80)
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
    aie.runtime_sequence @seq1(%a: memref<80xi32>, %b: memref<16xi32>) {
      %rows = arith.constant 4 : i32
      aiex.npu.rtp_write(@rtp1, 0, %rows) : i32
      %go = arith.constant 1 : i32
      aiex.set_lock(%lock1, %go)
      %ti = aiex.dma_configure_task_for @in1 {
        aie.dma_bd(%a : memref<80xi32> offset = 0 len = 80)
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
    aie.runtime_sequence @seq2(%a: memref<80xi32>, %b: memref<16xi32>) {
      %rows = arith.constant 4 : i32
      aiex.npu.rtp_write(@rtp2, 0, %rows) : i32
      %go = arith.constant 1 : i32
      aiex.set_lock(%lock2, %go)
      %ti = aiex.dma_configure_task_for @in2 {
        aie.dma_bd(%a : memref<80xi32> offset = 0 len = 80)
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
