//===- inline_locks_existing_tile.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-materialize-runtime-sequences %s | FileCheck %s

// A lock inlined onto a tile the caller already declares, which
// aie-import-overlay leaves in every device under --load-pdi-to-ctrl-pkt:
// the lock goes after the tile, which moves up where other ops precede it.

// CHECK-LABEL: aie.device(npu2_1col) {
// CHECK-NEXT:  %[[TILE:.*]] = aie.tile(0, 2)
// CHECK-NEXT:  %[[LOCK:.*]] = aie.lock(%[[TILE]], 6) {init = 0 : i32, sym_name = "gate"}
// CHECK:       aie.runtime_sequence
// CHECK:       aiex.set_lock(%[[LOCK]],
module {
  aie.device(npu2_1col) @main {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.runtime_sequence @sequence(%in : memref<16xi32>) {
      aiex.configure @design {
        aiex.run @run(%in) : (memref<16xi32>)
      }
    }
  }
  aie.device(npu2_1col) @design {
    %t02 = aie.tile(0, 2)
    %l = aie.lock(%t02, 6) {init = 0 : i32, sym_name = "gate"}
    aie.runtime_sequence @run(%in : memref<16xi32>) {
      %one = arith.constant 1 : i32
      aiex.set_lock(%l, %one)
    }
  }
}

// -----

// The tile is the caller's first op: the lock still follows it.
// CHECK-LABEL: aie.device(npu2_1col) {
// CHECK-NEXT:  %[[TILE:.*]] = aie.tile(0, 2)
// CHECK-NEXT:  aie.lock(%[[TILE]], 6) {init = 0 : i32, sym_name = "gate"}
module {
  aie.device(npu2_1col) @design {
    %t02 = aie.tile(0, 2)
    %l = aie.lock(%t02, 6) {init = 0 : i32, sym_name = "gate"}
    aie.runtime_sequence @run(%in : memref<16xi32>) {
      %one = arith.constant 1 : i32
      aiex.set_lock(%l, %one)
    }
  }
  aie.device(npu2_1col) @main {
    %t02 = aie.tile(0, 2)
    aie.runtime_sequence @sequence(%in : memref<16xi32>) {
      aiex.configure @design {
        aiex.run @run(%in) : (memref<16xi32>)
      }
    }
  }
}

// -----

// The caller declares the callee's tile itself, after other ops, as the control
// overlay's import does; the lock cloned in uses that tile, so it must follow it.

module {
  // CHECK-LABEL: aie.device(npu2) {
  // CHECK: %[[TILE:.*]] = aie.tile(0, 2)
  // CHECK-NEXT: aie.lock(%[[TILE]], 4)
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.runtime_sequence(%arg0: memref<64xi32>) {
      aiex.configure @callee {
        aiex.run @sequence(%arg0) : (memref<64xi32>)
      }
    }
  }

  aie.device(npu2) @callee {
    %tile_0_2 = aie.tile(0, 2)
    %lock = aie.lock(%tile_0_2, 4) {init = 0 : i32}
    aie.runtime_sequence (%arg0: memref<64xi32>) {
      %one = arith.constant 1 : i32
      aiex.set_lock(%lock, %one)
    }
  }
}
