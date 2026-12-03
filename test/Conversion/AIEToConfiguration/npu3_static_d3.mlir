//===- npu3_static_d3.mlir -------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Static AIE4 memtile and shim BDs with four addressing dimensions: the BD
// wraps d2 and steps d3. aie-codegen writes them; the words equal those of the
// same descriptors lowered from the runtime sequence (npu3_d3.mlir), except
// for fields the BD does not use (aie-codegen defaults unused steps to 1).

// RUN: aie-opt --convert-aie-to-transaction %s | FileCheck %s

// CHECK-LABEL: aie.device(npu3)
// Memtile (1,1) MM2S 3 BD 5: word 5 is the d3 step (256), word 10 the d2
// wrap (3 << 14); word 6, the unused iteration step, is aie-codegen's 1.
// CHECK: memref.global "private" constant @[[MEM:.*]] : memref<11xi32> = dense<[8388608, 384, 0, 32, 64, 256, 1, 0, 0, 1049088, 49152]>
// Shim S2MM 0 BD 0: word 3 holds the d1 and d2 wraps, word 8 the d3 step
// (5120 << 10).
// CHECK: memref.global "private" constant @[[SHIM:.*]] : memref<9xi32> = dense<[0, 0, 5529600, 50339843, 671088640, 2560, 3686400, 1, 5242880]>
// CHECK: memref.get_global @[[MEM]]
// CHECK-NEXT: aiex.npu.blockwrite(%{{.*}}) {address = 34641392 : ui32}
// CHECK: memref.get_global @[[SHIM]]
// CHECK-NEXT: aiex.npu.blockwrite(%{{.*}}) {address = 98304 : ui32}
aie.device(npu3) {
  %shim = aie.tile(0, 0)
  %mem = aie.tile(1, 1)
  %ext = aie.external_buffer {sym_name = "ext"} : memref<11059200xi32>
  %buf = aie.buffer(%mem) {address = 0 : i32, sym_name = "buf"} : memref<4096xi32>

  aie.memtile_dma(%mem) {
    %0 = aie.dma_start(MM2S, 3, ^bd0, ^end)
  ^bd0:
    aie.dma_bd(%buf : memref<4096xi32> offset = 0 len = 384 sizes = [4, 3, 2, 16] strides = [256, 64, 32, 1]) {bd_id = 5 : i32}
    aie.next_bd ^end
  ^end:
    aie.end
  }

  aie.shim_dma(%shim) {
    %0 = aie.dma_start(S2MM, 0, ^bd0, ^end)
  ^bd0:
    aie.dma_bd(%ext : memref<11059200xi32> offset = 0 len = 5529600 sizes = [720, 3, 2, 1280] strides = [5120, 3686400, 2560, 1]) {bd_id = 0 : i32}
    aie.next_bd ^end
  ^end:
    aie.end
  }
}
