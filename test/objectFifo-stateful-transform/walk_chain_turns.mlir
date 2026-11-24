//===- walk_chain_turns.mlir -----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --pass-pipeline='builtin.module(aie-resource-stages{placer=sequential_placer})' %s | FileCheck %s

// A core sends three fifos to one mem tile through its two MM2S channels, so
// two take turns on one. @c moves each object as a chain of BDs (its walk is
// deeper than a core's BD), which takes no turns: @a and @b take turns on one
// channel, and @c runs its chain on the other.

// CHECK:       aie.mem(
// CHECK:         aie.dma_start(MM2S, [[C:[0-9]]], ^[[CB:bb[0-9]+]], ^{{bb[0-9]+}})
// CHECK:       ^[[CB]]:
// CHECK:         aie.dma_bd(%c__buf0 : memref<1024xbf16> offset = 0 len = 256 sizes = [8, 4, 8] strides = [8, 64, 1])
// CHECK:         aie.dma_start(MM2S, {{[0-9]}}, ^[[AB:bb[0-9]+]], ^{{bb[0-9]+}})
// CHECK:       ^[[AB]]:
// CHECK:         aie.dma_bd(%a__buf0 : memref<1024xbf16> offset = 0 len = 1024)
// CHECK:         aie.dma_bd(%b__buf0 : memref<1024xbf16> offset = 0 len = 1024)

module @deep_walk_turns {
  aie.device(npu2) {
    %shim0 = aie.logical_tile<ShimNOCTile>(?, ?)
    %shim1 = aie.logical_tile<ShimNOCTile>(?, ?)
    %shim2 = aie.logical_tile<ShimNOCTile>(?, ?)
    %mem = aie.logical_tile<MemTile>(?, ?)
    %core = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @a(%core, {%mem}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    aie.objectfifo @b(%core, {%mem}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    aie.objectfifo @c(%core dimensionsToStream [<size = 4, stride = 256>, <size = 8, stride = 8>, <size = 4, stride = 64>, <size = 8, stride = 1>], {%mem}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    aie.objectfifo @a_out(%mem, {%shim0}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    aie.objectfifo @b_out(%mem, {%shim1}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    aie.objectfifo @c_out(%mem, {%shim2}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    aie.objectfifo.link [@a] -> [@a_out] ([] [])
    aie.objectfifo.link [@b] -> [@b_out] ([] [])
    aie.objectfifo.link [@c] -> [@c_out] ([] [])
    aie.core(%core) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      scf.for %i = %c0 to %c4 step %c1 {
        %0 = aie.objectfifo.acquire @a(Produce, 1) : memref<1024xbf16>
        aie.objectfifo.release @a(Produce, 1)
        %1 = aie.objectfifo.acquire @b(Produce, 1) : memref<1024xbf16>
        aie.objectfifo.release @b(Produce, 1)
        %2 = aie.objectfifo.acquire @c(Produce, 1) : memref<1024xbf16>
        aie.objectfifo.release @c(Produce, 1)
      }
      aie.end
    }
  }
}
