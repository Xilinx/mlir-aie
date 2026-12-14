//===- assign_controller_ids_too_many_rows.mlir ----------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -aie-assign-tile-controller-ids="column-wise-unique-ids=false" -verify-diagnostics

// Globally unique controller IDs cover at most 6 rows.

// expected-error@+1 {{'aie.device' op has 11 rows, more than the 6 that globally unique controller IDs cover; use column-wise-unique-ids=true}}
aie.device(xcve2802) {
  %tile_0_2 = aie.tile(0, 2)
}
