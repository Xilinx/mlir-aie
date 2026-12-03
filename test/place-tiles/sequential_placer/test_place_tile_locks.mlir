//===- test_place_tile_locks.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-place-tiles --aie-objectFifo-stateful-transform %s | FileCheck %s

// The compute tile at (0, 2) holds 14 of its 16 locks already. A core whose
// two fifos' pools take two locks each would leave aie-objectfifo-allocate no
// room there ("could not place locks within tile lock capacity"), so the
// placer counts them and puts the core at (0, 3).
// CHECK-LABEL: module @pools_on_their_tile
// CHECK: %[[C:.*]] = aie.tile(0, 3)
// CHECK: aie.core(%[[C]])
module @pools_on_their_tile {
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

// -----

// A fifo between compute peers placed in reach of each other moves through
// shared memory, its locks used by the two cores alone and free to sit on any
// tile both reach. At (0, 3), beside its producer at (0, 2), the core's
// fifos pin only @g's two locks there, 15 of 16 with the 13 held.
// CHECK-LABEL: module @compute_peers_in_reach
// CHECK: aie.core(%tile_0_3)
module @compute_peers_in_reach {
  aie.device(npu2_1col) {
    %shim = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    %t03 = aie.tile(0, 3)
    %h0 = aie.lock(%t03, 0) {sym_name = "held0"}
    %h1 = aie.lock(%t03, 1) {sym_name = "held1"}
    %h2 = aie.lock(%t03, 2) {sym_name = "held2"}
    %h3 = aie.lock(%t03, 3) {sym_name = "held3"}
    %h4 = aie.lock(%t03, 4) {sym_name = "held4"}
    %h5 = aie.lock(%t03, 5) {sym_name = "held5"}
    %h6 = aie.lock(%t03, 6) {sym_name = "held6"}
    %h7 = aie.lock(%t03, 7) {sym_name = "held7"}
    %h8 = aie.lock(%t03, 8) {sym_name = "held8"}
    %h9 = aie.lock(%t03, 9) {sym_name = "held9"}
    %h10 = aie.lock(%t03, 10) {sym_name = "held10"}
    %h11 = aie.lock(%t03, 11) {sym_name = "held11"}
    %h12 = aie.lock(%t03, 12) {sym_name = "held12"}
    %c1 = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @in(%shim, {%t02}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @f(%t02, {%c1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @g(%c1, {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%t02) {
      %0 = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
      %1 = aie.objectfifo.acquire @f(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @in(Consume, 1)
      aie.objectfifo.release @f(Produce, 1)
      aie.end
    }
    aie.core(%c1) {
      %0 = aie.objectfifo.acquire @f(Consume, 1) : memref<16xi32>
      %1 = aie.objectfifo.acquire @g(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @f(Consume, 1)
      aie.objectfifo.release @g(Produce, 1)
      aie.end
    }
  }
}

// -----

// A reader of an in-place distribute's input that reads the pool in place
// pins no locks of its own: it lands at (0, 3), 15 locks held there, rather
// than out of reach.
// CHECK-LABEL: module @in_place_reader_takes_no_locks
// CHECK: aie.core(%tile_0_3)
module @in_place_reader_takes_no_locks {
  aie.device(npu2_1col) {
    %t03 = aie.tile(0, 3)
    %h0 = aie.lock(%t03, 0) {sym_name = "held0"}
    %h1 = aie.lock(%t03, 1) {sym_name = "held1"}
    %h2 = aie.lock(%t03, 2) {sym_name = "held2"}
    %h3 = aie.lock(%t03, 3) {sym_name = "held3"}
    %h4 = aie.lock(%t03, 4) {sym_name = "held4"}
    %h5 = aie.lock(%t03, 5) {sym_name = "held5"}
    %h6 = aie.lock(%t03, 6) {sym_name = "held6"}
    %h7 = aie.lock(%t03, 7) {sym_name = "held7"}
    %h8 = aie.lock(%t03, 8) {sym_name = "held8"}
    %h9 = aie.lock(%t03, 9) {sym_name = "held9"}
    %h10 = aie.lock(%t03, 10) {sym_name = "held10"}
    %h11 = aie.lock(%t03, 11) {sym_name = "held11"}
    %h12 = aie.lock(%t03, 12) {sym_name = "held12"}
    %h13 = aie.lock(%t03, 13) {sym_name = "held13"}
    %h14 = aie.lock(%t03, 14) {sym_name = "held14"}
    %t = aie.logical_tile<CoreTile>(0, 2)
    %link = aie.logical_tile<CoreTile>(0, 2)
    %b = aie.logical_tile<CoreTile>(0, 4)
    %f = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @l(%t, {%link, %f}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @o0(%link, {%t}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo.allocate @o0 (%link)
    aie.objectfifo @o1(%link, {%b}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo.link [@l] -> [@o0, @o1] ([] [0, 8])
    aie.objectfifo.allocate @l (%link)
    aie.core(%t) {
      %0 = aie.objectfifo.acquire @l(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @l(Produce, 1)
      %1 = aie.objectfifo.acquire @o0(Consume, 1) : memref<8xi32>
      aie.objectfifo.release @o0(Consume, 1)
      aie.end
    }
    aie.core(%b) {
      %0 = aie.objectfifo.acquire @o1(Consume, 1) : memref<8xi32>
      aie.objectfifo.release @o1(Consume, 1)
      aie.end
    }
    aie.core(%f) {
      %0 = aie.objectfifo.acquire @l(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @l(Consume, 1)
      aie.end
    }
  }
}

// -----

// A core waiting for the host's scratchpad parameters gets a lock of its own
// on its tile (aiex-lower-scratchpad-parameters): with 12 held at (0, 2) and
// its fifos' four, that one would be the 17th. Allocation homes it on a free
// tile the core reaches, which placement declares, so the core stays at
// (0, 2).
// CHECK-LABEL: module @parameter_sync_lock
// CHECK: aie.tile(0, 3)
// CHECK: %[[C:.*]] = aie.tile(0, 2)
// CHECK: aie.core(%[[C]])
module @parameter_sync_lock {
  aiex.scratchpad_parameter @n : i32
  aie.device(npu2_1col) {
    %shim = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    %h0 = aie.lock(%t02, 0) {sym_name = "held0"}
    %h1 = aie.lock(%t02, 1) {sym_name = "held1"}
    %h2 = aie.lock(%t02, 2) {sym_name = "held2"}
    %h3 = aie.lock(%t02, 3) {sym_name = "held3"}
    %h4 = aie.lock(%t02, 4) {sym_name = "held4"}
    %h5 = aie.lock(%t02, 5) {sym_name = "held5"}
    %h6 = aie.lock(%t02, 6) {sym_name = "held6"}
    %h7 = aie.lock(%t02, 7) {sym_name = "held7"}
    %h8 = aie.lock(%t02, 8) {sym_name = "held8"}
    %h9 = aie.lock(%t02, 9) {sym_name = "held9"}
    %h10 = aie.lock(%t02, 10) {sym_name = "held10"}
    %h11 = aie.lock(%t02, 11) {sym_name = "held11"}
    %c = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @in(%shim, {%c}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out(%c, {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%c) {
      %v = aiex.read_scratchpad_parameter @n : i32
      %0 = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
      %1 = aie.objectfifo.acquire @out(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @in(Consume, 1)
      aie.objectfifo.release @out(Produce, 1)
      aie.end
    }
    aie.runtime_sequence @run() {
    }
  }
}
