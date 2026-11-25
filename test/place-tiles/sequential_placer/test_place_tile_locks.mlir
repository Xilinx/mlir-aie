//===- test_place_tile_locks.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-place-tiles --aie-objectFifo-stateful-transform %s | FileCheck %s

// The compute tile at (0, 2) holds 14 of its 16 locks already. A core whose
// two fifos' pools take two locks each would leave aie-objectfifo-allocate no
// room there ("could not place locks within tile lock capacity"), so the
// placer counts them and puts the core at (0, 3).
// CHECK: %[[C:.*]] = aie.tile(0, 3)
// CHECK: aie.core(%[[C]])
module {
  aie.device(npu2_1col) {
    %shim = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    %l0 = aie.lock(%t02, 0) {sym_name = "held0"}
    %l1 = aie.lock(%t02, 1) {sym_name = "held1"}
    %l2 = aie.lock(%t02, 2) {sym_name = "held2"}
    %l3 = aie.lock(%t02, 3) {sym_name = "held3"}
    %l4 = aie.lock(%t02, 4) {sym_name = "held4"}
    %l5 = aie.lock(%t02, 5) {sym_name = "held5"}
    %l6 = aie.lock(%t02, 6) {sym_name = "held6"}
    %l7 = aie.lock(%t02, 7) {sym_name = "held7"}
    %l8 = aie.lock(%t02, 8) {sym_name = "held8"}
    %l9 = aie.lock(%t02, 9) {sym_name = "held9"}
    %l10 = aie.lock(%t02, 10) {sym_name = "held10"}
    %l11 = aie.lock(%t02, 11) {sym_name = "held11"}
    %l12 = aie.lock(%t02, 12) {sym_name = "held12"}
    %l13 = aie.lock(%t02, 13) {sym_name = "held13"}
    %c = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @in(%shim, {%c}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out(%c, {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%c) {
      %0 = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
      %1 = aie.objectfifo.acquire @out(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @in(Consume, 1)
      aie.objectfifo.release @out(Produce, 1)
      aie.end
    }
  }
}
