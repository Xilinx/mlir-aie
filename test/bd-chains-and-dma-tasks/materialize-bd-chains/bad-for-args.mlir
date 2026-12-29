//===- bad-for-args.mlir ---------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-materialize-bd-chains -split-input-file -verify-diagnostics %s | FileCheck %s

// dma_start_bd_chain_for has no verifier; the arguments are checked against
// the chain before it is inlined.

// CHECK-LABEL: aie.device(npu1)
aie.device(npu1) {
  %tile_0_0 = aie.tile(0, 0)
  aie.shim_dma_allocation @alloc0 (%tile_0_0, MM2S, 0)
  aie.bd_chain @chain(%arg0: memref<8xi16>, %arg1: memref<8xi16>) {
    aie.dma_bd(%arg0 : memref<8xi16> offset = 0 len = 8)
    aie.next_bd ^bd1
  ^bd1:
    aie.dma_bd(%arg1 : memref<8xi16> offset = 0 len = 8)
    aie.end
  }
  aie.runtime_sequence(%arg0: memref<8xi16>) {
    // expected-error@+1 {{'aiex.dma_start_bd_chain_for' op Number of arguments mismatches.}}
    %t = aiex.dma_start_bd_chain_for @chain(%arg0) : (memref<8xi16>) for @alloc0
    aiex.dma_await_task(%t)
  }
}

// -----

// CHECK-LABEL: aie.device(npu1)
aie.device(npu1) {
  %tile_0_0 = aie.tile(0, 0)
  aie.shim_dma_allocation @alloc0 (%tile_0_0, MM2S, 0)
  aie.bd_chain @chain(%arg0: memref<8xi16>) {
    aie.dma_bd(%arg0 : memref<8xi16> offset = 0 len = 8)
    aie.end
  }
  aie.runtime_sequence(%arg0: memref<8xi32>) {
    // expected-error@+1 {{'aiex.dma_start_bd_chain_for' op Argument 1 types mismatch: expected 'memref<8xi16>' but got 'memref<8xi32>'}}
    %t = aiex.dma_start_bd_chain_for @chain(%arg0) : (memref<8xi32>) for @alloc0
    aiex.dma_await_task(%t)
  }
}

// -----

// CHECK-LABEL: aie.device(npu1)
// CHECK-NOT: aie.tile(0, 0)
// CHECK: aie.runtime_sequence
// CHECK: aie.tile(0, 0)
aie.device(npu1) {
  aie.bd_chain @chain(%arg0: memref<8xi16>) {
    aie.dma_bd(%arg0 : memref<8xi16> offset = 0 len = 8)
    aie.end
  }
  aie.runtime_sequence(%arg0: memref<8xi32>) {
    // expected-error@+1 {{'aiex.dma_start_bd_chain_for' op Argument 1 types mismatch: expected 'memref<8xi16>' but got 'memref<8xi32>'}}
    %t = aiex.dma_start_bd_chain_for @chain(%arg0) : (memref<8xi32>) for @alloc0
    aiex.dma_await_task(%t)
  }
  %tile_0_0 = aie.tile(0, 0)
  aie.shim_dma_allocation @alloc0 (%tile_0_0, MM2S, 0)
}
