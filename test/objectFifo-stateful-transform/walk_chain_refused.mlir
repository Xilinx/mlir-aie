//===- walk_chain_refused.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --verify-diagnostics --aie-objectFifo-stateful-transform %s -o /dev/null

// A walk deeper than its core's BD is a chain of BDs an object: eight here,
// 2 x 8 with A's and B's 2 + 2 more than the core's 16 BD ids.
module @past_budget {
  // expected-remark@+1 {{could not find a spill-aware allocation}}
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %core = aie.tile(0, 2)
    aie.objectfifo @a(%mem, {%core}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    aie.objectfifo @b(%mem, {%core}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    // expected-error@+1 {{needs 16 buffer descriptors, but the tile's 3 unpinned DMA ends need 20 in all}}
    aie.objectfifo @c(%core dimensionsToStream [<size = 8, stride = 128>, <size = 4, stride = 8>, <size = 4, stride = 32>, <size = 8, stride = 1>], {%mem}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    aie.objectfifo @a_in(%shim, {%mem}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    aie.objectfifo.link [@a_in] -> [@a] ([] [])
    aie.objectfifo @b_in(%shim, {%mem}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    aie.objectfifo.link [@b_in] -> [@b] ([] [])
    aie.objectfifo @c_out(%mem, {%shim}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    aie.objectfifo.link [@c] -> [@c_out] ([] [])
    aie.core(%core) {
      %0 = aie.objectfifo.acquire @a(Consume, 1) : memref<1024xbf16>
      %1 = aie.objectfifo.acquire @b(Consume, 1) : memref<1024xbf16>
      %2 = aie.objectfifo.acquire @c(Produce, 1) : memref<1024xbf16>
      aie.objectfifo.release @a(Consume, 1)
      aie.objectfifo.release @b(Consume, 1)
      aie.objectfifo.release @c(Produce, 1)
      aie.end
    }
  }
}

// -----

// A core pushing one task per object (push_queue) names one BD an object, so
// it cannot chain a walk deeper than its BD.
module @pushed {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %core = aie.tile(0, 2)
    aie.objectfifo @a(%mem, {%core}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    aie.objectfifo @b(%mem, {%core}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    // expected-error@+1 {{walks selected segment 's0' in 4 dimensions, more than one buffer descriptor on its tile walks, in one descriptor: its core pushes one task per object (push_queue)}}
    aie.objectfifo @c(%core dimensionsToStream [<size = 4, stride = 256>, <size = 8, stride = 8>, <size = 4, stride = 64>, <size = 8, stride = 1>], {%mem}, 2 : i32) {release_strategy = #aie.release_strategy<push_queue>} : !aie.objectfifo<memref<1024xbf16>>
    aie.objectfifo @a_in(%shim, {%mem}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    aie.objectfifo.link [@a_in] -> [@a] ([] [])
    aie.objectfifo @b_in(%shim, {%mem}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    aie.objectfifo.link [@b_in] -> [@b] ([] [])
    aie.objectfifo @c_out(%mem, {%shim}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    aie.objectfifo.link [@c] -> [@c_out] ([] [])
    aie.core(%core) {
      %0 = aie.objectfifo.acquire @a(Consume, 1) : memref<1024xbf16>
      %1 = aie.objectfifo.acquire @b(Consume, 1) : memref<1024xbf16>
      %2 = aie.objectfifo.acquire @c(Produce, 1) : memref<1024xbf16>
      aie.objectfifo.release @a(Consume, 1)
      aie.objectfifo.release @b(Consume, 1)
      aie.objectfifo.release @c(Produce, 1)
      aie.end
    }
  }
}
