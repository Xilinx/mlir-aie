//===- test_place_turns_data_trips_refused.mlir ----------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: not aie-opt --split-input-file --aie-place-tiles %s 2>&1 | FileCheck %s

// test_place_turns_data_trips.mlir's core, with the loop whose trip count a
// runtime parameter sets changed so that its trips no longer keep @a_l1 and
// @b_l1 in turn on one channel.

// Each trip takes @a_l1 alone: with one trip @a_l1, @a_l1, @b_l1 repeat, with
// none @a_l1, @b_l1 do.
// CHECK: error: tile ({{.*}}) requires 3 input/1 output DMA channels
// CHECK: note: its objectFIFOs take no turns on one DMA channel: the core's order through them changes with the trip count of a loop that depends on data
module {
  aie.device(npu2) {
    %logical_core = aie.logical_tile<CoreTile>(?, ?)
    %logical_shim_noc = aie.logical_tile<ShimNOCTile>(?, ?)
    %logical_mem = aie.logical_tile<MemTile>(?, ?)
    %logical_shim_noc_0 = aie.logical_tile<ShimNOCTile>(?, ?)
    %logical_mem_1 = aie.logical_tile<MemTile>(?, ?)
    %logical_shim_noc_2 = aie.logical_tile<ShimNOCTile>(?, ?)
    %logical_shim_noc_3 = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.objectfifo @a(%logical_shim_noc, {%logical_mem}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @a_l1(%logical_mem, {%logical_core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@a] -> [@a_l1]([] [0])
    aie.objectfifo @b(%logical_shim_noc_0, {%logical_mem_1}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @b_l1(%logical_mem_1, {%logical_core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@b] -> [@b_l1]([] [0])
    aie.objectfifo @c(%logical_shim_noc_2, {%logical_core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @out(%logical_core, {%logical_shim_noc_3}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    %trips = aie.buffer(%logical_core) {sym_name = "trips"} : memref<1xi32>
    %0 = aie.lock(%logical_core)
    %1 = aie.core(%logical_core) {
      scf.while : () -> () {
        %true = arith.constant true
        scf.condition(%true)
      } do {
        %c1_i32 = arith.constant 1 : i32
        aie.use_lock(%0, Acquire, %c1_i32)
        %c0 = arith.constant 0 : index
        %2 = memref.load %trips[%c0] : memref<1xi32>
        %c0_4 = arith.constant 0 : index
        %c2 = arith.constant 2 : index
        %c1 = arith.constant 1 : index
        scf.for %arg0 = %c0_4 to %c2 step %c1 {
          %c0_5 = arith.constant 0 : index
          %3 = arith.index_cast %2 : i32 to index
          %c1_6 = arith.constant 1 : index
          scf.for %arg1 = %c0_5 to %3 step %c1_6 {
            %8 = aie.objectfifo.acquire @a_l1(Consume, 1) : memref<64xi32>
            aie.objectfifo.release @a_l1(Consume, 1)
          }
          %4 = aie.objectfifo.acquire @a_l1(Consume, 1) : memref<64xi32>
          %5 = aie.objectfifo.acquire @b_l1(Consume, 1) : memref<64xi32>
          %6 = aie.objectfifo.acquire @c(Consume, 1) : memref<64xi32>
          aie.objectfifo.release @a_l1(Consume, 1)
          aie.objectfifo.release @b_l1(Consume, 1)
          %7 = aie.objectfifo.acquire @out(Produce, 1) : memref<64xi32>
          aie.objectfifo.release @c(Consume, 1)
          aie.objectfifo.release @out(Produce, 1)
        }
        scf.yield
      }
      aie.end
    }
    aie.runtime_sequence(%arg0: memref<512xi32>, %arg1: memref<512xi32>, %arg2: memref<512xi32>, %arg3: memref<512xi32>) {
      %c7_i32 = arith.constant 7 : i32
      aiex.npu.rtp_write(@trips, 0, %c7_i32) : i32
      %c1_i32 = arith.constant 1 : i32
      aiex.set_lock(%0, %c1_i32)
      %2 = aiex.dma_configure_task_for @a {
        aie.dma_bd(%arg0 : memref<512xi32> offset = 0 len = 512 sizes = [1, 1, 1, 512] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%2)
      %3 = aiex.dma_configure_task_for @b {
        aie.dma_bd(%arg1 : memref<512xi32> offset = 0 len = 512 sizes = [1, 1, 1, 512] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%3)
      %4 = aiex.dma_configure_task_for @c {
        aie.dma_bd(%arg2 : memref<512xi32> offset = 0 len = 512 sizes = [1, 1, 1, 512] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%4)
      %5 = aiex.dma_configure_task_for @out {
        aie.dma_bd(%arg3 : memref<512xi32> offset = 0 len = 512 sizes = [1, 1, 1, 512] strides = [0, 0, 0, 1])
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%5)
      aiex.dma_await_task(%5)
      aiex.dma_free_task(%2)
      aiex.dma_free_task(%3)
      aiex.dma_free_task(%4)
      aiex.dma_free_task(%5)
    }
  }
}

// -----

// Each trip acquires two objects of @a_l1 and releases one: after the first
// trip the core holds one more, so later trips take one @a_l1 fewer.
// CHECK: error: tile ({{.*}}) requires 3 input/1 output DMA channels
// CHECK: note: its objectFIFOs take no turns on one DMA channel: the core holds more or fewer of them after a trip of a loop whose trip count depends on data
module {
  aie.device(npu2) {
    %logical_core = aie.logical_tile<CoreTile>(?, ?)
    %logical_shim_noc = aie.logical_tile<ShimNOCTile>(?, ?)
    %logical_mem = aie.logical_tile<MemTile>(?, ?)
    %logical_shim_noc_0 = aie.logical_tile<ShimNOCTile>(?, ?)
    %logical_mem_1 = aie.logical_tile<MemTile>(?, ?)
    %logical_shim_noc_2 = aie.logical_tile<ShimNOCTile>(?, ?)
    %logical_shim_noc_3 = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.objectfifo @a(%logical_shim_noc, {%logical_mem}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @a_l1(%logical_mem, {%logical_core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@a] -> [@a_l1]([] [0])
    aie.objectfifo @b(%logical_shim_noc_0, {%logical_mem_1}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @b_l1(%logical_mem_1, {%logical_core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@b] -> [@b_l1]([] [0])
    aie.objectfifo @c(%logical_shim_noc_2, {%logical_core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @out(%logical_core, {%logical_shim_noc_3}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    %trips = aie.buffer(%logical_core) {sym_name = "trips"} : memref<1xi32>
    %0 = aie.lock(%logical_core)
    %1 = aie.core(%logical_core) {
      scf.while : () -> () {
        %true = arith.constant true
        scf.condition(%true)
      } do {
        %c1_i32 = arith.constant 1 : i32
        aie.use_lock(%0, Acquire, %c1_i32)
        %c0 = arith.constant 0 : index
        %2 = memref.load %trips[%c0] : memref<1xi32>
        %c0_4 = arith.constant 0 : index
        %c2 = arith.constant 2 : index
        %c1 = arith.constant 1 : index
        scf.for %arg0 = %c0_4 to %c2 step %c1 {
          %c0_5 = arith.constant 0 : index
          %3 = arith.index_cast %2 : i32 to index
          %c1_6 = arith.constant 1 : index
          scf.for %arg1 = %c0_5 to %3 step %c1_6 {
            %8:2 = aie.objectfifo.acquire @a_l1(Consume, 2) : memref<64xi32>, memref<64xi32>
            %9 = aie.objectfifo.acquire @b_l1(Consume, 1) : memref<64xi32>
            aie.objectfifo.release @a_l1(Consume, 1)
            aie.objectfifo.release @b_l1(Consume, 1)
          }
          %4 = aie.objectfifo.acquire @a_l1(Consume, 1) : memref<64xi32>
          %5 = aie.objectfifo.acquire @b_l1(Consume, 1) : memref<64xi32>
          %6 = aie.objectfifo.acquire @c(Consume, 1) : memref<64xi32>
          aie.objectfifo.release @a_l1(Consume, 1)
          aie.objectfifo.release @b_l1(Consume, 1)
          %7 = aie.objectfifo.acquire @out(Produce, 1) : memref<64xi32>
          aie.objectfifo.release @c(Consume, 1)
          aie.objectfifo.release @out(Produce, 1)
        }
        scf.yield
      }
      aie.end
    }
    aie.runtime_sequence(%arg0: memref<512xi32>, %arg1: memref<512xi32>, %arg2: memref<512xi32>, %arg3: memref<512xi32>) {
      %c7_i32 = arith.constant 7 : i32
      aiex.npu.rtp_write(@trips, 0, %c7_i32) : i32
      %c1_i32 = arith.constant 1 : i32
      aiex.set_lock(%0, %c1_i32)
      %2 = aiex.dma_configure_task_for @a {
        aie.dma_bd(%arg0 : memref<512xi32> offset = 0 len = 512 sizes = [1, 1, 1, 512] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%2)
      %3 = aiex.dma_configure_task_for @b {
        aie.dma_bd(%arg1 : memref<512xi32> offset = 0 len = 512 sizes = [1, 1, 1, 512] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%3)
      %4 = aiex.dma_configure_task_for @c {
        aie.dma_bd(%arg2 : memref<512xi32> offset = 0 len = 512 sizes = [1, 1, 1, 512] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%4)
      %5 = aiex.dma_configure_task_for @out {
        aie.dma_bd(%arg3 : memref<512xi32> offset = 0 len = 512 sizes = [1, 1, 1, 512] strides = [0, 0, 0, 1])
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%5)
      aiex.dma_await_task(%5)
      aiex.dma_free_task(%2)
      aiex.dma_free_task(%3)
      aiex.dma_free_task(%4)
      aiex.dma_free_task(%5)
    }
  }
}
