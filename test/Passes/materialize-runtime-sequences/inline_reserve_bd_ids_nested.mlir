//===- inline_reserve_bd_ids_nested.mlir -----------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-materialize-runtime-sequences %s | FileCheck %s
// RUN: aie-opt --pass-pipeline='builtin.module(aie-materialize-runtime-sequences,aie.device(aie-substitute-shim-dma-allocations),aie-assign-runtime-sequence-bd-ids)' %s | FileCheck %s --check-prefix=IDS

// The caller reserves the same ids as the sequence it inlines, for all of
// its own sequence. The inlined span's release closes the span's own
// reservation, the nearest open one, so the caller's still holds after it.

// CHECK-LABEL: aie.runtime_sequence @main_seq
// CHECK:       aiex.reserve_bd_ids(%[[SHIM:.*]]) [0, 1, 2]
// CHECK:       aiex.npu.load_pdi {device_ref = @dev}
// CHECK-NEXT:  aiex.reserve_bd_ids(%[[SHIM]]) [0, 1, 2]
// CHECK-NEXT:  aiex.dma_configure_task_for @in
// CHECK:       aiex.dma_await_task
// CHECK-NEXT:  aiex.release_bd_ids(%[[SHIM]]) [0, 1, 2]
// CHECK-NEXT:  aiex.dma_configure_task_for @in
// CHECK-NOT:   aiex.release_bd_ids

// The add's task, after the span, still keeps off the caller's 0, 1 and 2.
// IDS-LABEL: aie.runtime_sequence @main_seq
// IDS:       aie.dma_bd({{.*}}) {bd_id = 3 : i32}
// IDS:       aie.dma_bd({{.*}}) {bd_id = 3 : i32}
// IDS-LABEL: aie.runtime_sequence @gather

module {
  aie.device(npu2) @main {
    %shim = aie.tile(0, 0)
    aie.runtime_sequence @main_seq(%a: memref<16xi32>) {
      aiex.reserve_bd_ids(%shim) [0, 1, 2]
      aiex.configure @dev {
        aiex.run @gather(%a) : (memref<16xi32>)
        aiex.run @add(%a) : (memref<16xi32>)
      }
    }
  }

  aie.device(npu2) @dev {
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @in(%shim, MM2S, 0)
    aie.runtime_sequence @gather(%a: memref<16xi32>) {
      aiex.reserve_bd_ids(%shim) [0, 1, 2]
      %t = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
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
