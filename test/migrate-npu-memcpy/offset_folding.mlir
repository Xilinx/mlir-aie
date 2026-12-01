// offset_folding.mlir -*- MLIR -*-
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// offset = o3*t3 + o0*t0 = 1*64 + 4*1 = 68
// arith.constant SSA also folded: %c16 * stride=1 = 16
//
// RUN: %python %S/../../python/utils/migrate_npu_memcpy.py %s > %t.mlir
// RUN: aie-opt --split-input-file %t.mlir | FileCheck %s

// CHECK: aie.dma_bd(%{{.*}} : memref<256xi32> offset = 68 len = 64)
// CHECK: aie.dma_bd(%{{.*}} : memref<128xi32> offset = 16 len = 64)

aie.device(npu1_1col) @static_offset {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @alloc2 (%shim, MM2S, 0)
  aie.runtime_sequence(%arg0: memref<256xi32>) {
    aiex.npu.dma_memcpy_nd(%arg0[1, 0, 0, 4][1, 1, 1, 64][64, 0, 0, 1]) {id = 0 : i64, metadata = @alloc2} : memref<256xi32>
    aiex.npu.dma_wait {symbol = @alloc2}
  }
}

// -----

aie.device(npu1_1col) @ssa_offset {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @alloc3 (%shim, MM2S, 0)
  aie.runtime_sequence(%arg0: memref<128xi32>) {
    %c16 = arith.constant 16 : index
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, %c16][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @alloc3} : memref<128xi32>
    aiex.npu.dma_wait {symbol = @alloc3}
  }
}
