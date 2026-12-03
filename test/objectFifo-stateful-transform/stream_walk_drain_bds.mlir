//===- stream_walk_drain_bds.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-objectFifo-stateful-transform %s | FileCheck %s

// A link whose output walks the stream drains each forwarded object as one
// memtile BD of the walk's inner volume in the pool's i32 elements, whatever
// the output's own element type: rows {0, 1, 4, 5} of each 8x8 i32 object,
// 32 elements (128 bytes) a BD. The runtime sequences' drains (three i32
// objects, 384 bytes; two i16 objects, 256 bytes) end on those BDs.

// CHECK-LABEL: module @drain_three
// CHECK: aie.dma_bd(%arg0 : memref<96xi32> offset = 0 len = 96
// CHECK: aie.memtile_dma
// CHECK: aie.dma_start(MM2S, 0
// CHECK: aie.dma_bd(%made__cons__buf0 : memref<128xi32> offset = 0 len = 32 sizes = [2, 2, 8] strides = [32, 8, 1])
// CHECK: aie.dma_bd(%made__cons__buf0 : memref<128xi32> offset = 64 len = 32 sizes = [2, 2, 8] strides = [32, 8, 1])
module @drain_three {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t01 = aie.tile(0, 1)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @kept(%t01 dimensionsToStream [<size = 2, stride = 64>, <size = 2, stride = 32>, <size = 2, stride = 8>, <size = 8, stride = 1>], {%t00}, 2 : i32) : !aie.objectfifo<memref<4x8xi32>>
    aie.objectfifo @made(%t02, {%t01}, 1 : i32) : !aie.objectfifo<memref<8x8xi32>>
    aie.objectfifo.link [@made] -> [@kept]([] [0])
    aie.core(%t02) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c3 = arith.constant 3 : index
      scf.for %i = %c0 to %c3 step %c1 {
        %0 = aie.objectfifo.acquire @made(Produce, 1) : memref<8x8xi32>
        aie.objectfifo.release @made(Produce, 1)
      }
      aie.end
    }
    aie.runtime_sequence(%arg0: memref<96xi32>) {
      %t = aiex.dma_configure_task_for @kept {
        aie.dma_bd(%arg0 : memref<96xi32> offset = 0 len = 96 sizes = [1, 1, 1, 96] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// CHECK-LABEL: module @drain_i16
// CHECK: aie.dma_bd(%arg0 : memref<128xi16> offset = 0 len = 128
// CHECK: aie.memtile_dma
// CHECK: aie.dma_start(MM2S, 0
// CHECK: aie.dma_bd(%made__cons__buf0 : memref<128xi32> offset = 0 len = 32 sizes = [2, 2, 8] strides = [32, 8, 1])
// CHECK: aie.dma_bd(%made__cons__buf0 : memref<128xi32> offset = 64 len = 32 sizes = [2, 2, 8] strides = [32, 8, 1])
module @drain_i16 {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t01 = aie.tile(0, 1)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @kept(%t01 dimensionsToStream [<size = 2, stride = 64>, <size = 2, stride = 32>, <size = 2, stride = 8>, <size = 8, stride = 1>], {%t00}, 2 : i32) : !aie.objectfifo<memref<32xi16>>
    aie.objectfifo @made(%t02, {%t01}, 1 : i32) : !aie.objectfifo<memref<8x8xi32>>
    aie.objectfifo.link [@made] -> [@kept]([] [0])
    aie.core(%t02) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      scf.for %i = %c0 to %c2 step %c1 {
        %0 = aie.objectfifo.acquire @made(Produce, 1) : memref<8x8xi32>
        aie.objectfifo.release @made(Produce, 1)
      }
      aie.end
    }
    aie.runtime_sequence(%arg0: memref<128xi16>) {
      %t = aiex.dma_configure_task_for @kept {
        aie.dma_bd(%arg0 : memref<128xi16> offset = 0 len = 128 sizes = [1, 1, 1, 128] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}
