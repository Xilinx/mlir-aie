//===- reserve_bd_ids_static.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-reserve-runtime-bd-ids --aie-assign-bd-ids %s | FileCheck %s

// BD ids a runtime sequence programs itself (aiex.reserve_bd_ids) are pinned
// runtime ids: the static allocator numbers a static BD on that tile past
// them, as it does past a runtime task's pinned id.

module {
  aie.device(npu2) {
    // CHECK: %[[SHIM:.*]] = aie.tile(0, 0) {aiex.reserved_bd_ids = array<i32: 0, 1>}
    %shim = aie.tile(0, 0)
    %sb = aie.external_buffer {sym_name = "sb"} : memref<8xi32>
    // CHECK: aie.shim_dma
    // CHECK: aie.dma_bd({{.*}}) {bd_id = 2 : i32}
    aie.shim_dma(%shim) {
        aie.dma_start(MM2S, 0, ^bd0, ^end)
      ^bd0:
        aie.dma_bd(%sb : memref<8xi32> offset = 0 len = 4)
        aie.next_bd ^end
      ^end:
        aie.end
    }
    aie.runtime_sequence @seq() {
      aiex.reserve_bd_ids(%shim) [0, 1]
    }
  }
}
