//===- good-reserved-ids.mlir ----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-lower-dynamic-bd-pool %s | FileCheck %s
// RUN: aie-opt --aie-lower-dynamic-bd-pool --aie-assign-runtime-sequence-bd-ids %s | FileCheck %s --check-prefix=ASSIGNED

// BD ids the sequence programs itself (aiex.reserve_bd_ids) leave its pool
// for the sequence, as a static program's do, so no pop draws one; another
// sequence's pool keeps them, and the reservation emits nothing once ids
// are assigned.

// CHECK-LABEL: @pingpong
// CHECK-DAG: aiex.dma_bd_pool_pop(0, 0) partition [0, 16) {id = 0 : i32} : i32
// CHECK-DAG: aiex.dma_bd_pool_pop(0, 0) partition [0, 16) {id = 1 : i32} : i32
// CHECK-DAG: aiex.dma_bd_pool_pop(0, 0) partition [0, 16) {id = 2 : i32} : i32
// CHECK: scf.for
// CHECK-LABEL: @other
// CHECK-NOT: {id =
// CHECK: scf.for
// ASSIGNED-LABEL: @pingpong
// ASSIGNED-NOT: aiex.reserve_bd_ids

aie.device(npu1) {
  %tile_0_0 = aie.tile(0, 0)
  aie.runtime_sequence @pingpong(%arg0: memref<1024xi32>, %n: index) {
    %c1 = arith.constant 1 : index
    aiex.reserve_bd_ids(%tile_0_0) [0, 1, 2]
    %init = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 256)
      aie.end
    } {issue_token = true}
    aiex.dma_start_task(%init)
    %last = scf.for %i = %c1 to %n step %c1 iter_args(%prev = %init) -> (index) {
      %t = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
        aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 256)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%prev)
      aiex.dma_free_task(%prev)
      scf.yield %t : index
    }
    aiex.dma_await_task(%last)
    aiex.dma_free_task(%last)
  }
  aie.runtime_sequence @other(%arg0: memref<1024xi32>, %n: index) {
    %c1 = arith.constant 1 : index
    %init = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 256)
      aie.end
    } {issue_token = true}
    aiex.dma_start_task(%init)
    %last = scf.for %i = %c1 to %n step %c1 iter_args(%prev = %init) -> (index) {
      %t = aiex.dma_configure_task(%tile_0_0, MM2S, 0) {
        aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 256)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%prev)
      aiex.dma_free_task(%prev)
      scf.yield %t : index
    }
    aiex.dma_await_task(%last)
    aiex.dma_free_task(%last)
  }
}
