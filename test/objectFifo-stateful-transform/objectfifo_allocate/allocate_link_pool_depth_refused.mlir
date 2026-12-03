//===- allocate_link_pool_depth_refused.mlir -------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: not aie-opt --split-input-file --aie-place-tiles --aie-objectFifo-stateful-transform %s 2>&1 | FileCheck %s
// RUN: not aie-opt --split-input-file --aie-place-tiles="placer=sa_placer sa-seed=1" --aie-objectFifo-stateful-transform %s 2>&1 | FileCheck %s

// A depth given per end is that end's pool, though its core acquires less.
// in0's producer end shares the link's pool through its allocate, so the pool
// keeps the 17 objects it asks for, one BD each for out to drain: past a
// compute tile's 16.
// CHECK: error: 'aie.objectfifo.dma_endpoint' op needs 17 buffer descriptors, but
// CHECK-NEXT: aie.objectfifo @out(%l, {%s}, 2 : i32)
module @owner_declared_17 {
  aie.device(npu2_1col) {
    %s = aie.logical_tile<ShimNOCTile>(0, 0)
    %a = aie.logical_tile<CoreTile>(0, 2)
    %l = aie.logical_tile<CoreTile>(0, 3)
    aie.objectfifo @in0(%a, {%l}, [17, 2]) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out(%l, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@in0] -> [@out] ([] [])
    aie.objectfifo.allocate @in0 (%l)
    aie.core(%a) {
      %0 = aie.objectfifo.acquire @in0(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @in0(Produce, 1)
      aie.end
    }
  }
}

// -----

// A time dispatch to four outputs walks lcm(depth, 4) BDs: 20 for the five
// in0's producer end asks for, past the link tile's 16.
// CHECK: error: 'aie.objectfifo.dma_endpoint' op needs 20 buffer descriptors, but
// CHECK-NEXT: aie.objectfifo.link [@in0] -> [@o0, @o1, @o2, @o3]
module @dispatch_declared_5 {
  aie.device(npu2) {
    %s0 = aie.logical_tile<ShimNOCTile>(0, 0)
    %s1 = aie.logical_tile<ShimNOCTile>(1, 0)
    %s2 = aie.logical_tile<ShimNOCTile>(2, 0)
    %s3 = aie.logical_tile<ShimNOCTile>(3, 0)
    %a = aie.logical_tile<CoreTile>(0, 2)
    %l = aie.logical_tile<CoreTile>(0, 3)
    aie.objectfifo @in0(%a, {%l}, [5, 2]) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @o0(%l, {%s0}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @o1(%l, {%s1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @o2(%l, {%s2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @o3(%l, {%s3}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@in0] -> [@o0, @o1, @o2, @o3] ([] []) {mode = #aie.link_mode<time>}
    aie.objectfifo.allocate @in0 (%l)
    aie.core(%a) {
      %0 = aie.objectfifo.acquire @in0(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @in0(Produce, 1)
      aie.end
    }
  }
}
