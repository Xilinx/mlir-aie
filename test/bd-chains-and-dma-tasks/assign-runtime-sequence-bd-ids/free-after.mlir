//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

// RUN: aie-opt --aie-assign-runtime-sequence-bd-ids='warn-unsafe-bd-reuse=true warn-unreleased-transfers=false' \
// RUN:         --verify-diagnostics --split-input-file %s | FileCheck %s

// A free after dependencies its channel's tokens show finished counts its
// task finished: a mem tile chain whose completion only the drain of the
// output its cores compute shows is freed, and its id reused without a
// warning.

// CHECK-LABEL: @after_drain
// CHECK:       aiex.dma_configure_task(%{{.*}}, MM2S, 0) {
// CHECK-NEXT:    aie.dma_bd({{.*}} offset = 0 len = 64) {bd_id = 0 : i32
// CHECK:       aiex.dma_configure_task(%{{.*}}, MM2S, 0) {
// CHECK-NEXT:    aie.dma_bd({{.*}} offset = 64 len = 64) {bd_id = 0 : i32
// CHECK-NOT:   aiex.dma_free_task
module {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %buf = aie.buffer(%mem) {sym_name = "staged"} : memref<128xi32>
    aie.shim_dma_allocation @out(%shim, S2MM, 0)
    aie.runtime_sequence @after_drain(%c: memref<512xi32>) {
      %chain0 = aiex.dma_configure_task(%mem, MM2S, 0) {
        aie.dma_bd(%buf : memref<128xi32> offset = 0 len = 64)
        aie.end
      }
      aiex.dma_start_task(%chain0)
      %drain = aiex.dma_configure_task(%shim, S2MM, 0) {
        aie.dma_bd(%c : memref<512xi32> offset = 0 len = 64)
        aie.end
      } {alloc = @out, issue_token = true}
      aiex.dma_start_task(%drain)
      aiex.dma_await_task(%drain)
      aiex.dma_free_task(%chain0) after [%drain]
      %chain1 = aiex.dma_configure_task(%mem, MM2S, 0) {
        aie.dma_bd(%buf : memref<128xi32> offset = 64 len = 64)
        aie.end
      }
      aiex.dma_start_task(%chain1)
      aiex.dma_free_task(%chain1)
    }
  }
}

// -----

// Without `after` the same reuse is warned about.
module {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %buf = aie.buffer(%mem) {sym_name = "staged"} : memref<128xi32>
    aie.shim_dma_allocation @out(%shim, S2MM, 0)
    aie.runtime_sequence @no_dependency(%c: memref<512xi32>) {
      %chain0 = aiex.dma_configure_task(%mem, MM2S, 0) {
        aie.dma_bd(%buf : memref<128xi32> offset = 0 len = 64)
        aie.end
      }
      aiex.dma_start_task(%chain0)
      %drain = aiex.dma_configure_task(%shim, S2MM, 0) {
        aie.dma_bd(%c : memref<512xi32> offset = 0 len = 64)
        aie.end
      } {alloc = @out, issue_token = true}
      aiex.dma_start_task(%drain)
      aiex.dma_await_task(%drain)
      // expected-note@+1 {{released here}}
      aiex.dma_free_task(%chain0)
      %chain1 = aiex.dma_configure_task(%mem, MM2S, 0) {
        // expected-warning@+2 {{reuses buffer descriptor ID 0 on tile (0,1)}}
        // expected-note@+1 {{not proven finished}}
        aie.dma_bd(%buf : memref<128xi32> offset = 64 len = 64)
        aie.end
      }
      aiex.dma_start_task(%chain1)
      aiex.dma_free_task(%chain1)
    }
  }
}

// -----

// An await of the dependency precedes the free, but takes the token of an
// earlier drain on its channel: the dependency's own transfer is not shown
// finished.
module {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %buf = aie.buffer(%mem) {sym_name = "staged"} : memref<128xi32>
    aie.shim_dma_allocation @out(%shim, S2MM, 0)
    aie.runtime_sequence @earlier_token(%c: memref<512xi32>) {
      %chain0 = aiex.dma_configure_task(%mem, MM2S, 0) {
        aie.dma_bd(%buf : memref<128xi32> offset = 0 len = 64)
        aie.end
      }
      aiex.dma_start_task(%chain0)
      %first = aiex.dma_configure_task(%shim, S2MM, 0) {
        aie.dma_bd(%c : memref<512xi32> offset = 0 len = 64)
        aie.end
      } {alloc = @out, issue_token = true}
      aiex.dma_start_task(%first)
      // expected-note@+1 {{the task is configured here}}
      %drain = aiex.dma_configure_task(%shim, S2MM, 0) {
        aie.dma_bd(%c : memref<512xi32> offset = 64 len = 64)
        aie.end
      } {alloc = @out, issue_token = true}
      aiex.dma_start_task(%drain)
      aiex.dma_await_task(%drain)
      // expected-error@+1 {{whose transfers its channel's tokens do not show finished at the free}}
      aiex.dma_free_task(%chain0) after [%drain]
      aiex.dma_await_task(%first)
    }
  }
}
