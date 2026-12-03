//===- test_place_resident_settle.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// A global's resident buffers, given no address, take the highest one free on
// their tile, the next resident there below it. Every other configuration
// with that tile holds the same bytes, unused, so its allocation keeps off
// them; a configuration without the tile gets nothing.

// RUN: aie-opt --split-input-file --aie-place-tiles %s | FileCheck %s
// RUN: aie-opt --split-input-file --aie-place-tiles --aie-assign-buffer-addresses %s | FileCheck %s --check-prefix=ALLOC

// 64 KiB of core memory: 256 words at 64512, 16 words below them at 64448.
// CHECK-LABEL: module @core_tile
// CHECK: aie.device(npu2) @a
// CHECK-DAG: aie.buffer(%{{.*}}) {address = 64512 : i32, resident = @w, sym_name = "wa"}
// CHECK-DAG: aie.buffer(%{{.*}}) {address = 64448 : i32, resident = @v, sym_name = "va"}
// CHECK: aie.device(npu2) @b
// CHECK-DAG: aie.buffer(%{{.*}}) {address = 64512 : i32, resident = @w, sym_name = "wb"}
// CHECK-DAG: aie.buffer(%{{.*}}) {address = 64448 : i32, resident = @v, sym_name = "v_resident0"}
module @core_tile {
  memref.global "private" @w : memref<256xi32>
  memref.global "private" @v : memref<16xi32>
  aie.device(npu2) @a {
    %t = aie.logical_tile<CoreTile>(3, 4)
    %buf = aie.buffer(%t) {sym_name = "wa", resident = @w} : memref<256xi32>
    %other = aie.buffer(%t) {sym_name = "va", resident = @v} : memref<16xi32>
    aie.core(%t) {
      aie.end
    }
  }
  aie.device(npu2) @b {
    %t = aie.logical_tile<CoreTile>(?, ?)
    %buf = aie.buffer(%t) {sym_name = "wb", resident = @w} : memref<256xi32>
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %v = memref.load %buf[%c0] : memref<256xi32>
      aie.end
    }
  }
}

// -----

// A memtile's 512 KiB: 1024 words at 520192. @fill and @read hold it; @other
// uses the memtile for its own buffers, which fill it up to the resident bytes
// (test_place_resident_reserved_full.mlir has one more); @far has no memtile
// there, nor one that may spill there (test_place_resident_spill.mlir has
// one), and is left alone.
// CHECK-LABEL: module @memtile
// CHECK: aie.device(npu2) @fill
// CHECK: aie.buffer(%{{.*}}) {address = 520192 : i32, resident = @r, sym_name = "filled"}
// CHECK: aie.device(npu2) @read
// CHECK: aie.buffer(%{{.*}}) {address = 520192 : i32, resident = @r, sym_name = "read"}
// CHECK: aie.device(npu2) @other
// CHECK: %[[MEM:.*]] = aie.tile(0, 1)
// CHECK-NEXT: aie.buffer(%[[MEM]]) {address = 520192 : i32, resident = @r, sym_name = "r_resident0"} : memref<1024xi32>
// CHECK: aie.device(npu2) @far
// CHECK-NOT: resident
// CHECK: aiex.npu.load_pdi {device_ref = @fill}
// ALLOC-LABEL: module @memtile
// ALLOC: aie.device(npu2) @other
// ALLOC-DAG: aie.buffer(%{{.*}}) {address = 520192 : i32, mem_bank = 7 : i32, resident = @r, sym_name = "r_resident0"}
// ALLOC-DAG: aie.buffer(%{{.*}}) {address = 0 : i32, mem_bank = 0 : i32, sym_name = "big"} : memref<130048xi32>
module @memtile {
  memref.global "private" @r : memref<1024xi32>
  aie.device(npu2) @fill {
    %m = aie.tile(0, 1)
    %buf = aie.buffer(%m) {sym_name = "filled", resident = @r} : memref<1024xi32>
  }
  aie.device(npu2) @read {
    %m = aie.tile(0, 1)
    %buf = aie.buffer(%m) {sym_name = "read", resident = @r} : memref<1024xi32>
  }
  aie.device(npu2) @other {
    %m = aie.tile(0, 1)
    %big = aie.buffer(%m) {sym_name = "big"} : memref<130048xi32>
  }
  aie.device(npu2) @far {
    %m = aie.tile(3, 1)
    %buf = aie.buffer(%m) {sym_name = "elsewhere"} : memref<1024xi32>
  }
  aie.device(npu2) @main {
    aie.runtime_sequence @run() {
      aiex.npu.load_pdi {device_ref = @fill}
      aiex.npu.load_pdi {device_ref = @other}
      aiex.npu.load_pdi {device_ref = @read}
    }
  }
}

// -----

// A resident given an address keeps its bytes from one given none, which
// settles below it, whichever global comes first.
// CHECK-LABEL: module @named_above
// CHECK-DAG: aie.buffer(%{{.*}}) {address = 64448 : i32, resident = @free, sym_name = "settled"}
// CHECK-DAG: aie.buffer(%{{.*}}) {address = 64512 : i32, resident = @pinned, sym_name = "named"}
module @named_above {
  memref.global "private" @free : memref<16xi32>
  memref.global "private" @pinned : memref<256xi32>
  aie.device(npu2) {
    %t = aie.logical_tile<CoreTile>(3, 4)
    %free = aie.buffer(%t) {sym_name = "settled", resident = @free} : memref<16xi32>
    %pinned = aie.buffer(%t) {sym_name = "named", address = 64512 : i32, resident = @pinned} : memref<256xi32>
    aie.core(%t) {
      aie.end
    }
  }
}

// -----

// A resident named low on the tile, just above the core's stack, leaves the
// room above it to one given none, which takes the highest free run there
// rather than the stack's bytes below it.
// CHECK-LABEL: module @named_low
// CHECK-DAG: aie.buffer(%{{.*}}) {address = 65472 : i32, resident = @free, sym_name = "settled"}
// CHECK-DAG: aie.buffer(%{{.*}}) {address = 1024 : i32, resident = @pinned, sym_name = "named"}
module @named_low {
  memref.global "private" @free : memref<16xi32>
  memref.global "private" @pinned : memref<256xi32>
  aie.device(npu2) {
    %t = aie.logical_tile<CoreTile>(3, 4)
    %free = aie.buffer(%t) {sym_name = "settled", resident = @free} : memref<16xi32>
    %pinned = aie.buffer(%t) {sym_name = "named", address = 1024 : i32, resident = @pinned} : memref<256xi32>
    aie.core(%t) {
      aie.end
    }
  }
}

// -----

// A buffer another configuration pins to the tile, resident for nothing,
// keeps its bytes too: the resident settles below it.
// CHECK-LABEL: module @pinned_elsewhere
// CHECK: aie.device(npu2) @a
// CHECK: aie.buffer(%{{.*}}) {address = 65408 : i32, resident = @free, sym_name = "settled"}
// CHECK: aie.device(npu2) @b
// CHECK-DAG: aie.buffer(%{{.*}}) {address = 65472 : i32, sym_name = "pinned"}
// CHECK-DAG: aie.buffer(%{{.*}}) {address = 65408 : i32, resident = @free, sym_name = "free_resident0"}
module @pinned_elsewhere {
  memref.global "private" @free : memref<16xi32>
  aie.device(npu2) @a {
    %t = aie.logical_tile<CoreTile>(3, 4)
    %free = aie.buffer(%t) {sym_name = "settled", resident = @free} : memref<16xi32>
    aie.core(%t) {
      aie.end
    }
  }
  aie.device(npu2) @b {
    %t = aie.tile(3, 4)
    %pinned = aie.buffer(%t) {sym_name = "pinned", address = 65472 : i32} : memref<16xi32>
    aie.core(%t) {
      aie.end
    }
  }
}
