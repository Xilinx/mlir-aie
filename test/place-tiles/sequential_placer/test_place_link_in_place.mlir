//===- test_place_link_in_place.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --verify-diagnostics --aie-place-tiles %s | FileCheck %s

// A link on a core's tile keeps its pool there, so a fifo between the link and
// a core on the same tile meets it in that pool and takes no channel. The
// joining core takes its own fill and the other core's lane, two inputs, and
// sends one output: it fits a core tile's two and two.

// CHECK-LABEL: module @join_in_place
// CHECK:         aie.objectfifo.link [@mine, @theirs] -> [@joined]
// CHECK-NOT:     aie.logical_tile<CoreTile>
module @join_in_place {
  aie.device(npu2) {
    %shim0 = aie.logical_tile<ShimNOCTile>(?, ?)
    %shim1 = aie.logical_tile<ShimNOCTile>(?, ?)
    %shim2 = aie.logical_tile<ShimNOCTile>(?, ?)
    %joining = aie.logical_tile<CoreTile>(?, ?)
    %other = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @in0 (%shim0, {%joining}, 2 : i32) : !aie.objectfifo<memref<256xbf16>>
    aie.objectfifo @in1 (%shim1, {%other}, 2 : i32) : !aie.objectfifo<memref<256xbf16>>
    aie.objectfifo @out (%joining, {%shim2}, 2 : i32) : !aie.objectfifo<memref<512xbf16>>
    aie.objectfifo @mine (%joining, {%joining}, 2 : i32) : !aie.objectfifo<memref<256xbf16>>
    aie.objectfifo.allocate @mine(%joining)
    aie.objectfifo @theirs (%other, {%joining}, 2 : i32) : !aie.objectfifo<memref<256xbf16>>
    aie.objectfifo @joined (%joining, {%joining}, 2 : i32) : !aie.objectfifo<memref<512xbf16>>
    aie.objectfifo.allocate @joined(%joining)
    aie.objectfifo.link [@mine, @theirs] -> [@joined]([0, 256] [])
  }
}

// -----

// The same on the sending side: a core's lane distributed on its own tile, the
// piece it keeps read in place, takes one output channel a piece another core
// reads, beside its fill.

// CHECK-LABEL: module @distribute_in_place
// CHECK:         aie.objectfifo.link [@lane] -> [@kept, @sent]
// CHECK-NOT:     aie.logical_tile<CoreTile>
module @distribute_in_place {
  aie.device(npu2) {
    %shim0 = aie.logical_tile<ShimNOCTile>(?, ?)
    %shim1 = aie.logical_tile<ShimNOCTile>(?, ?)
    %splitting = aie.logical_tile<CoreTile>(?, ?)
    %other = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @in (%shim0, {%splitting}, 2 : i32) : !aie.objectfifo<memref<512xbf16>>
    aie.objectfifo @out (%other, {%shim1}, 2 : i32) : !aie.objectfifo<memref<256xbf16>>
    aie.objectfifo @lane (%splitting, {%splitting}, 2 : i32) : !aie.objectfifo<memref<512xbf16>>
    aie.objectfifo.allocate @lane(%splitting)
    aie.objectfifo @kept (%splitting, {%splitting}, 2 : i32) : !aie.objectfifo<memref<256xbf16>>
    aie.objectfifo.allocate @kept(%splitting)
    aie.objectfifo @sent (%splitting, {%other}, 2 : i32) : !aie.objectfifo<memref<256xbf16>>
    aie.objectfifo.link [@lane] -> [@kept, @sent]([] [0, 256])
  }
}

// -----

// A fifo forced onto the DMA between the link and its own tile's core still
// takes a channel each way: @mine and @joined each loop back out and in, so
// the joining core takes four inputs and three outputs.

module @forced_dma_takes_a_channel {
  aie.device(npu2) {
    %shim0 = aie.logical_tile<ShimNOCTile>(?, ?)
    %shim1 = aie.logical_tile<ShimNOCTile>(?, ?)
    %shim2 = aie.logical_tile<ShimNOCTile>(?, ?)
    // expected-error@+2 {{requires 4 input/3 output DMA channels, but only 2 input/2 output available}}
    // expected-note@+1 {{placer selected this tile}}
    %joining = aie.logical_tile<CoreTile>(?, ?)
    %other = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @in0 (%shim0, {%joining}, 2 : i32) : !aie.objectfifo<memref<256xbf16>>
    aie.objectfifo @in1 (%shim1, {%other}, 2 : i32) : !aie.objectfifo<memref<256xbf16>>
    aie.objectfifo @out (%joining, {%shim2}, 2 : i32) : !aie.objectfifo<memref<512xbf16>>
    aie.objectfifo @mine (%joining, {%joining}, 2 : i32) {transport = #aie.transport<dma>} : !aie.objectfifo<memref<256xbf16>>
    aie.objectfifo @theirs (%other, {%joining}, 2 : i32) : !aie.objectfifo<memref<256xbf16>>
    aie.objectfifo @joined (%joining, {%joining}, 2 : i32) {transport = #aie.transport<dma>} : !aie.objectfifo<memref<512xbf16>>
    aie.objectfifo.link [@mine, @theirs] -> [@joined]([0, 256] [])
  }
}

// -----

// A fifo between the link and its own tile's core whose objects are kept on
// another tile's memory does not meet the link in its pool: each end moves
// it by DMA, so the joining core takes three inputs and two outputs.

module @kept_elsewhere_takes_a_channel {
  aie.device(npu2) {
    %shim0 = aie.logical_tile<ShimNOCTile>(?, ?)
    %shim1 = aie.logical_tile<ShimNOCTile>(?, ?)
    %shim2 = aie.logical_tile<ShimNOCTile>(?, ?)
    // expected-error@+2 {{requires 3 input/2 output DMA channels, but only 2 input/2 output available}}
    // expected-note@+1 {{placer selected this tile}}
    %joining = aie.logical_tile<CoreTile>(?, ?)
    %other = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @in0 (%shim0, {%joining}, 2 : i32) : !aie.objectfifo<memref<256xbf16>>
    aie.objectfifo @in1 (%shim1, {%other}, 2 : i32) : !aie.objectfifo<memref<256xbf16>>
    aie.objectfifo @out (%joining, {%shim2}, 2 : i32) : !aie.objectfifo<memref<512xbf16>>
    aie.objectfifo @mine (%joining, {%joining}, 2 : i32) : !aie.objectfifo<memref<256xbf16>>
    aie.objectfifo.allocate @mine(%other)
    aie.objectfifo @theirs (%other, {%joining}, 2 : i32) : !aie.objectfifo<memref<256xbf16>>
    aie.objectfifo @joined (%joining, {%joining}, 2 : i32) : !aie.objectfifo<memref<512xbf16>>
    aie.objectfifo.allocate @joined(%joining)
    aie.objectfifo.link [@mine, @theirs] -> [@joined]([0, 256] [])
  }
}
