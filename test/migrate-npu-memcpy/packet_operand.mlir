// packet_operand.mlir -*- MLIR -*-
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// pkt_type=0 is omitted; pkt_type!=0 is emitted explicitly.
//
// RUN: %python %S/../../python/utils/migrate_npu_memcpy.py %s > %t.mlir
// RUN: aie-opt --split-input-file %t.mlir | FileCheck %s

// CHECK: packet = #aie.packet_info<pkt_id = 3>
// CHECK: packet = #aie.packet_info<pkt_type = 1, pkt_id = 2>

aie.device(npu1_1col) @pkt_op {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @alloc (%shim, MM2S, 0)
  aie.runtime_sequence(%arg0: memref<64xi32>) {
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1], packet = <pkt_id = 3, pkt_type = 0>) {id = 0 : i64, metadata = @alloc} : memref<64xi32>
    aiex.npu.dma_wait {symbol = @alloc}
  }
}

// -----

aie.device(npu1_1col) @pkt_nonzero_type {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @alloc (%shim, MM2S, 0)
  aie.runtime_sequence(%arg0: memref<64xi32>) {
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1], packet = <pkt_id = 2, pkt_type = 1>) {id = 0 : i64, metadata = @alloc} : memref<64xi32>
    aiex.npu.dma_wait {symbol = @alloc}
  }
}
