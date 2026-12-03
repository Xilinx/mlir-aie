//===- decompose_large_dma_task_chain.mlir --------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// aie-decompose-large-dma-bd decomposes a descriptor of a chain in its place,
// between the descriptors around it. The chain shares its task's repeat count,
// so the descriptor keeps its iteration count: it factors into the dimensions
// it has, and what only the iteration dimension takes goes in as one
// descriptor per index of it.
//
// RUN: aie-opt --pass-pipeline='any(aie.device(aie-decompose-large-dma-bd))' \
// RUN:   --split-input-file %s | FileCheck %s
// RUN: aie-opt --pass-pipeline='any(aie.device(aie-substitute-shim-dma-allocations,aie-decompose-large-dma-bd),aie-assign-runtime-sequence-bd-ids,aie.device(aie-dma-tasks-to-npu))' \
// RUN:   --split-input-file %s | FileCheck %s --check-prefix=LOWERED

// CHECK-LABEL: @chain_refactored_in_place
// CHECK:         aie.dma_bd(%{{.*}} offset = 0 len = 4096 sizes = [1, 2, 4, 512] strides = [0, 4096, 1024, 2])
// CHECK-NEXT:    aie.next_bd ^[[B1:.*]]
// CHECK:       ^[[B1]]:
// CHECK-NEXT:    aie.dma_bd(%{{.*}} offset = 1 len = 4096 sizes = [1, 2, 4, 512] strides = [0, 4096, 1024, 2])
// CHECK-NEXT:    aie.end
// CHECK-NOT:   repeat_count
// LOWERED-LABEL: @chain_refactored_in_place
// LOWERED:       aiex.npu.writebd {{{.*}}bd_id = 0 : i32{{.*}}next_bd = 1 : i32{{.*}}use_next_bd = 1 : i32
// LOWERED:       aiex.npu.writebd {{{.*}}bd_id = 1 : i32{{.*}}use_next_bd = 0 : i32
// LOWERED:       aiex.npu.push_queue(0, 0, MM2S : 0) bd_id %{{.*}} repeat %{{.*}} {issue_token = true}

// CHECK-LABEL: @chain_sliced_in_place
// CHECK:         aie.dma_bd(%{{.*}} offset = 0 len = 1023 sizes = [1, 1, 1, 1023] strides = [0, 0, 0, 3])
// CHECK-NEXT:    aie.next_bd
// CHECK:         aie.dma_bd(%{{.*}} offset = 3069 len = 1023
// CHECK-NEXT:    aie.next_bd
// CHECK:         aie.dma_bd(%{{.*}} offset = 6138 len = 1023
// CHECK-NEXT:    aie.next_bd
// CHECK:         aie.dma_bd(%{{.*}} offset = 9207 len = 1023
// CHECK-NEXT:    aie.next_bd
// CHECK:         aie.dma_bd(%{{.*}} offset = 12276 len = 7 sizes = [1, 1, 1, 7] strides = [0, 0, 0, 3])
// CHECK-NEXT:    aie.next_bd
// CHECK:         aie.dma_bd(%{{.*}} offset = 1 len = 64
// CHECK-NEXT:    aie.end
// LOWERED-LABEL: @chain_sliced_in_place
// LOWERED:       bd_id = 4 : i32, buffer_length = 7 : i32{{.*}}next_bd = 5 : i32{{.*}}use_next_bd = 1 : i32
// LOWERED:       bd_id = 5 : i32, buffer_length = 64 : i32{{.*}}use_next_bd = 0 : i32

// CHECK-LABEL: @chain_peeled_in_place
// CHECK:         aie.dma_bd(%{{.*}} offset = 0 len = 10220 sizes = [1, 5, 2, 1022] strides = [0, 4096, 2044, 2])
// CHECK-NEXT:    aie.next_bd
// CHECK:         aie.dma_bd(%{{.*}} offset = 20480 len = 10220 sizes = [1, 5, 2, 1022] strides = [0, 4096, 2044, 2])
// CHECK-NEXT:    aie.next_bd
// CHECK:         aie.dma_bd(%{{.*}} offset = 1 len = 64
// CHECK-NEXT:    aie.end
// LOWERED-LABEL: @chain_peeled_in_place
// LOWERED:       bd_id = 1 : i32, buffer_length = 10220 : i32, buffer_offset = 81920 : i32{{.*}}next_bd = 2 : i32{{.*}}use_next_bd = 1 : i32

// Even elements, then odd: each descriptor of the chain walks 4096 elements
// at stride 2, past a shim descriptor's d0 wrap, and is refactored in place.
module @chain_refactored_in_place {
  aie.device(npu2_1col) {
    %shim = aie.tile(0, 0)
    %t = aie.tile(0, 2)
    aie.shim_dma_allocation @in(%shim, MM2S, 0)
    aie.runtime_sequence(%a: memref<8192xi32>) {
      %t1 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<8192xi32> offset = 0 len = 4096 sizes = [1, 1, 1, 4096] strides = [0, 0, 0, 2])
        aie.next_bd ^bb1
      ^bb1:
        aie.dma_bd(%a : memref<8192xi32> offset = 1 len = 4096 sizes = [1, 1, 1, 4096] strides = [0, 0, 0, 2])
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t1)
      aiex.dma_await_task(%t1)
    }
  }
}

// -----

// The first descriptor of a chain walks a prime run at stride 3, which no
// refactoring fits: it is sliced in its place, and the last slice goes on to
// the chain's second descriptor.
module @chain_sliced_in_place {
  aie.device(npu2_1col) {
    %shim = aie.tile(0, 0)
    %t = aie.tile(0, 2)
    aie.shim_dma_allocation @in(%shim, MM2S, 0)
    aie.runtime_sequence(%a: memref<16384xi32>) {
      %t1 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<16384xi32> offset = 0 len = 4099 sizes = [1, 1, 1, 4099] strides = [0, 0, 0, 3])
        aie.next_bd ^bb1
      ^bb1:
        aie.dma_bd(%a : memref<16384xi32> offset = 1 len = 64 sizes = [1, 1, 1, 64] strides = [0, 0, 0, 1])
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t1)
      aiex.dma_await_task(%t1)
    }
  }
}

// -----

// A walk whose run is too long for d0 and whose other dimensions are taken
// factors only into the iteration dimension, which a chain shares: it goes
// in as one descriptor per index of that dimension.
module @chain_peeled_in_place {
  aie.device(npu2_1col) {
    %shim = aie.tile(0, 0)
    %t = aie.tile(0, 2)
    aie.shim_dma_allocation @in(%shim, MM2S, 0)
    aie.runtime_sequence(%a: memref<65536xi32>) {
      %t1 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<65536xi32> offset = 0 len = 20440 sizes = [1, 2, 5, 2044] strides = [0, 20480, 4096, 2])
        aie.next_bd ^bb1
      ^bb1:
        aie.dma_bd(%a : memref<65536xi32> offset = 1 len = 64 sizes = [1, 1, 1, 64] strides = [0, 0, 0, 1])
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t1)
      aiex.dma_await_task(%t1)
    }
  }
}

