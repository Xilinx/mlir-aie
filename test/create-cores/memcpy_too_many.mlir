//===- memcpy_too_many.mlir ------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-lower-memcpy %s -verify-diagnostics

// Each memcpy into a tile takes its own S2MM channel.

aie.device(xcvc1902) {
  %t11 = aie.tile(1, 1)
  %t22 = aie.tile(2, 2)
  %buf0 = memref.alloc() : memref<256xi32>
  %buf1 = memref.alloc() : memref<256xi32>
  aiex.token(0) { sym_name="token0" }
  aiex.memcpy @token0(1, 2) (%t11 : <%buf0, 0, 256>, %t22 : <%buf1, 0, 256>) : (memref<256xi32>, memref<256xi32>)
  aiex.memcpy @token0(3, 4) (%t11 : <%buf0, 0, 256>, %t22 : <%buf1, 0, 256>) : (memref<256xi32>, memref<256xi32>)
  aiex.memcpy @token0(5, 6) (%t11 : <%buf0, 0, 256>, %t22 : <%buf1, 0, 256>) : (memref<256xi32>, memref<256xi32>)
  // expected-error@+1 {{'aiex.memcpy' op targets tile (2, 2), which has no DMA channel left for another memcpy}}
  aiex.memcpy @token0(7, 8) (%t11 : <%buf0, 0, 256>, %t22 : <%buf1, 0, 256>) : (memref<256xi32>, memref<256xi32>)
}
