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

// -----

// A chain moves only what its BDs walk, so a walk it splits covers its
// object; one BD would run its outermost dimension on instead.
module @short_chain {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    // expected-error@+1 {{@c's walk covers 512 elements, but each transfer moves a whole 1024-element object}}
    aie.objectfifo @c(%core dimensionsToStream [<size = 4, stride = 256>, <size = 8, stride = 8>, <size = 4, stride = 64>, <size = 4, stride = 1>], {%shim}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    aie.core(%core) {
      %0 = aie.objectfifo.acquire @c(Produce, 1) : memref<1024xbf16>
      aie.objectfifo.release @c(Produce, 1)
      aie.end
    }
  }
}

// -----

// A dimension of 1031 steps, a prime past a mem tile's 1023 (the walk's
// depth leaves it a wrapped field), which no split in two fits and no
// peeling leaves.
module @prime_past_wrap {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    aie.objectfifo @in(%shim, {%mem}, 1 : i32) : !aie.objectfifo<memref<2062xi32>>
    // expected-error@+1 {{which no chain of buffer descriptors on its tile walks: its dimension of 1031 steps is past one descriptor's 1023, and no split of it into two fits}}
    aie.objectfifo @out(%mem dimensionsToStream [<size = 2, stride = 1>, <size = 1031, stride = 2>], {%shim}, 1 : i32) : !aie.objectfifo<memref<2062xi32>>
    aie.objectfifo.link [@in] -> [@out] ([] [])
  }
}

// -----

// Padding keeps a walk's rank, so a padded walk past its tile's BD is not
// cut down, its size-1 dimension padded like any other.
module @padded_deep {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    aie.objectfifo @in(%shim, {%mem}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    // expected-error@+1 {{walks selected segment 's0' in 5 dimensions, more than one buffer descriptor on its tile walks, in one descriptor: it pads the segment}}
    aie.objectfifo @out(%mem dimensionsToStream [<size = 1, stride = 0>, <size = 2, stride = 32>, <size = 2, stride = 16>, <size = 2, stride = 8>, <size = 8, stride = 1>], {%shim}, 2 : i32) {padDimensions = #aie<bd_pad_layout_array[<const_pad_before = 0, const_pad_after = 0>, <const_pad_before = 0, const_pad_after = 0>, <const_pad_before = 0, const_pad_after = 0>, <const_pad_before = 0, const_pad_after = 0>, <const_pad_before = 0, const_pad_after = 1>]>} : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@in] -> [@out] ([] [])
  }
}
