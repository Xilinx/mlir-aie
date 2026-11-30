//===- reserve_bd_ids_whole_sequence_twice.mlir ----------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --verify-diagnostics --pass-pipeline='builtin.module(aie.device(aie-objectFifo-stateful-transform,aie-materialize-bd-chains,aie-substitute-shim-dma-allocations,aie-decompose-large-dma-bd),aie-assign-runtime-sequence-bd-ids)' %s | FileCheck %s

// A reservation promises its owner programs those BDs itself, so two held
// for the whole sequence on one tile would both program the ids they share:
// refused by name, whoever owns them, as two Gathers merged onto one shim
// tile lower. One nests inside the other only where its span is released,
// as aie-materialize-runtime-sequences scopes an inlined callee's.
module @merged {
  aie.device(npu2_2col) {
    %c0 = aie.tile(0, 2)
    %c1 = aie.tile(0, 3)
    %g0 = aie.tile(0, 0)
    aie.objectfifo @a(%g0, {%c0}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @b(%g0, {%c1}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.core(%c0) {
      %0 = aie.objectfifo.acquire @a(Consume, 1) : memref<64xi32>
      aie.objectfifo.release @a(Consume, 1)
      aie.end
    }
    aie.core(%c1) {
      %0 = aie.objectfifo.acquire @b(Consume, 1) : memref<64xi32>
      aie.objectfifo.release @b(Consume, 1)
      aie.end
    }
    aie.runtime_sequence(%x: memref<64xi32>) {
      // expected-note@+1 {{the earlier reservation is here}}
      aiex.reserve_bd_ids(%g0) [0, 1, 2, 3]
      // expected-error@+1 {{reserves buffer descriptor id 0 on tile (0,0) for the whole sequence, which an earlier aiex.reserve_bd_ids holds for all of it too}}
      aiex.reserve_bd_ids(%g0) [0, 1, 2, 3]
      %t = aiex.dma_configure_task_for @a {
        aie.dma_bd(%x : memref<64xi32> offset = 0 len = 64) {bd_id = 4 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
      %u = aiex.dma_configure_task_for @b {
        aie.dma_bd(%x : memref<64xi32> offset = 0 len = 64) {bd_id = 5 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%u)
      aiex.dma_await_task(%u)
    }
  }
}

// -----

// CHECK-LABEL: module @nested_own
// CHECK: aie.dma_bd({{.*}}) {bd_id = 4 : i32}
// CHECK: aie.dma_bd({{.*}}) {bd_id = 5 : i32}
module @nested_own {
  aie.device(npu2_2col) {
    %c0 = aie.tile(0, 2)
    %c1 = aie.tile(0, 3)
    %g0 = aie.tile(0, 0)
    aie.objectfifo @a(%g0, {%c0}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @b(%g0, {%c1}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.core(%c0) {
      %0 = aie.objectfifo.acquire @a(Consume, 1) : memref<64xi32>
      aie.objectfifo.release @a(Consume, 1)
      aie.end
    }
    aie.core(%c1) {
      %0 = aie.objectfifo.acquire @b(Consume, 1) : memref<64xi32>
      aie.objectfifo.release @b(Consume, 1)
      aie.end
    }
    aie.runtime_sequence(%x: memref<64xi32>) {
      aiex.reserve_bd_ids(%g0) [0, 1, 2, 3]
      aiex.reserve_bd_ids(%g0) [0, 1, 2, 3]
      aiex.release_bd_ids(%g0) [0, 1, 2, 3]
      %t = aiex.dma_configure_task_for @a {
        aie.dma_bd(%x : memref<64xi32> offset = 0 len = 64) {bd_id = 4 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
      %u = aiex.dma_configure_task_for @b {
        aie.dma_bd(%x : memref<64xi32> offset = 0 len = 64) {bd_id = 5 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%u)
      aiex.dma_await_task(%u)
    }
  }
}
