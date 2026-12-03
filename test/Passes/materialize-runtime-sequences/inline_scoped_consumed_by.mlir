//===- inline_scoped_consumed_by.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-materialize-runtime-sequences %s | FileCheck %s

// A proof scoped to one of @a's sequences counts from that sequence's
// dispatch, which inlined into @main's is no dispatch of its own: the cloned
// allocation keeps only the unscoped proof, and the sequence the scoped one
// names is no definition to copy into @main.

// CHECK-LABEL: aie.device(npu2) {
// CHECK: aie.shim_dma_allocation @in(%{{.*}}, MM2S, 0) {consumed_by = [#aie.consumed_by<output = @out, input_bytes = 4, output_bytes = 1, device = @a>]}
// CHECK-NOT: aie.runtime_sequence @seq
// CHECK: aiex.npu.load_pdi {device_ref = @a}
// CHECK-LABEL: aie.device(npu2) @a
// CHECK: aie.shim_dma_allocation @in(%{{.*}}, MM2S, 0) {consumed_by = [#aie.consumed_by<output = @out, input_bytes = 4, output_bytes = 1>, #aie.consumed_by<output = @out, input_bytes = 33, output_bytes = 8, sequence = @seq>]}
module {
  aie.device(npu2) @main {
    %tile00 = aie.tile(0, 0)
    aie.runtime_sequence @main_seq(%arg0: memref<64xi32>) {
      aiex.configure @a {
        aiex.run @seq(%arg0) : (memref<64xi32>)
      }
    }
  }

  aie.device(npu2) @a {
    %tile00 = aie.tile(0, 0)
    aie.shim_dma_allocation @in(%tile00, MM2S, 0) {consumed_by = [#aie.consumed_by<output = @out, input_bytes = 4, output_bytes = 1>, #aie.consumed_by<output = @out, input_bytes = 33, output_bytes = 8, sequence = @seq>]}
    aie.shim_dma_allocation @out(%tile00, S2MM, 0)
    aie.runtime_sequence @seq(%arg0: memref<64xi32>) {
      %t = aiex.dma_configure_task_for @in {
        aie.dma_bd(%arg0 : memref<64xi32> offset = 0 len = 64)
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}
