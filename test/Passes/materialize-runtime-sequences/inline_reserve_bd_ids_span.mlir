//===- inline_reserve_bd_ids_span.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-materialize-runtime-sequences %s | FileCheck %s
// RUN: aie-opt --pass-pipeline='builtin.module(aie-materialize-runtime-sequences,aie.device(aie-substitute-shim-dma-allocations),aie-assign-runtime-sequence-bd-ids)' %s | FileCheck %s --check-prefix=IDS

// A sequence's BD id reservation holds for that sequence only, as the placers
// count it: inlined, it opens the sequence's span, wherever in the sequence it
// stood, and an aiex.release_bd_ids closes it. A sequence reserving nothing
// gets no release.

// CHECK-LABEL: aie.runtime_sequence @main_seq
// CHECK:       aiex.npu.load_pdi {device_ref = @dev}
// CHECK-NEXT:  aiex.reserve_bd_ids(%[[SHIM:.*]]) [0, 1, 2]
// CHECK-NEXT:  aiex.dma_configure_task_for @in
// CHECK:       aiex.dma_await_task
// CHECK-NEXT:  aiex.release_bd_ids(%[[SHIM]]) [0, 1, 2]
// CHECK-NEXT:  aiex.reserve_bd_ids(%[[SHIM]]) [0]
// CHECK-NEXT:  aiex.dma_configure_task_for @in
// CHECK:       aiex.dma_await_task
// CHECK-NEXT:  aiex.release_bd_ids(%[[SHIM]]) [0]
// CHECK-NEXT:  aiex.dma_configure_task_for @in
// CHECK:       aiex.dma_await_task
// CHECK-NOT:   aiex.release_bd_ids
// CHECK:       }

// The gather's task takes 3, past its reservation; the next sequence's takes
// 1, past its own 0 alone; the add's, after both spans, takes 0.
// IDS-LABEL: aie.runtime_sequence @main_seq
// IDS-NOT:   aiex.{{(reserve|release)}}_bd_ids
// IDS:       aie.dma_bd({{.*}}) {bd_id = 3 : i32}
// IDS-NOT:   aiex.{{(reserve|release)}}_bd_ids
// IDS:       aie.dma_bd({{.*}}) {bd_id = 1 : i32}
// IDS-NOT:   aiex.{{(reserve|release)}}_bd_ids
// IDS:       aie.dma_bd({{.*}}) {bd_id = 0 : i32}
// IDS-NOT:   aiex.{{(reserve|release)}}_bd_ids
// IDS-LABEL: aie.runtime_sequence @gather

module {
  aie.device(npu2) @main {
    aie.runtime_sequence @main_seq(%a: memref<16xi32>) {
      aiex.configure @dev {
        aiex.run @gather(%a) : (memref<16xi32>)
        aiex.run @mid(%a) : (memref<16xi32>)
        aiex.run @add(%a) : (memref<16xi32>)
      }
    }
  }

  aie.device(npu2) @dev {
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @in(%shim, MM2S, 0)
    aie.runtime_sequence @gather(%a: memref<16xi32>) {
      %t = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.reserve_bd_ids(%shim) [0, 1, 2]
      aiex.dma_await_task(%t)
    }
    aie.runtime_sequence @mid(%a: memref<16xi32>) {
      %t = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
      aiex.reserve_bd_ids(%shim) [0]
    }
    aie.runtime_sequence @add(%a: memref<16xi32>) {
      %t = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
    }
  }
}
