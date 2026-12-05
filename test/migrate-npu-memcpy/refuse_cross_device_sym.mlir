// refuse_cross_device_sym.mlir -*- MLIR -*-
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// When the metadata symbol is declared by aie.shim_dma_allocation in a SIBLING
// aie.device (not the one containing the runtime_sequence), the migration tool
// refuses that op.  The lowering pipeline cannot resolve cross-device symbol
// references for dma_configure_task_for.
//
// RUN: not %python %S/../../python/utils/migrate_npu_memcpy.py --report text %s > %t.mlir 2> %t.err
// RUN: FileCheck %s --input-file=%t.err --check-prefix=REPORT
// RUN: FileCheck %s --input-file=%t.mlir --check-prefix=PRESERVED

// REPORT: REFUSE
// REPORT: defined outside the enclosing aie.device
// PRESERVED: aiex.npu.dma_memcpy_nd

module {
  aie.device(npu2_1col) @transport {
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @remote_alloc (%shim, MM2S, 0)
  }
  aie.device(npu2_1col) @compute {
    aie.runtime_sequence(%arg0: memref<64xi32>) {
      // metadata references @remote_alloc which is in @transport, not @compute
      aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @remote_alloc} : memref<64xi32>
    }
  }
}
