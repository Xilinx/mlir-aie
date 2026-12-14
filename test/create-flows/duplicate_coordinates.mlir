//===- duplicate_coordinates.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s --aie-create-pathfinder-flows -split-input-file -verify-diagnostics
// RUN: aie-opt %s --aie-generate-column-control-overlay="configuration=true adaptive=true" -split-input-file -verify-diagnostics

// The router keys tiles, switchboxes and shim muxes by their coordinates.

aie.device(npu1_1col) {
  // expected-note@+1 {{the first is here}}
  %t0 = aie.tile(0, 2)
  // expected-error@+1 {{'aie.tile' op is a second tile at (0, 2)}}
  %t1 = aie.tile(0, 2)
  %t2 = aie.tile(0, 3)
  aie.flow(%t0, DMA : 0, %t2, DMA : 0)
}

// -----

aie.device(npu1_1col) {
  %t00 = aie.tile(0, 0)
  %t02 = aie.tile(0, 2)
  // expected-note@+1 {{the first is here}}
  %m0 = aie.shim_mux(%t00) {
  }
  // expected-error@+1 {{'aie.shim_mux' op is a second shim mux at (0, 0)}}
  %m1 = aie.shim_mux(%t00) {
  }
  aie.flow(%t00, DMA : 0, %t02, DMA : 0)
}
