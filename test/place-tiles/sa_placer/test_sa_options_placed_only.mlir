//===- test_sa_options_placed_only.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: not aie-opt --split-input-file --aie-place-tiles="placer=sa_placer sa-effort=-1" %s 2>&1 | FileCheck %s --check-prefix=EFFORT
// RUN: not aie-opt --split-input-file --aie-place-tiles="placer=sa_placer placement-budget=0" %s 2>&1 | FileCheck %s --check-prefix=BUDGET
// RUN: not aie-opt --split-input-file --aie-place-tiles="placer=sa_placer sa-walked-fifos=@placed::@y" %s 2>&1 | FileCheck %s --check-prefix=FIFO
// RUN: not aie-opt --split-input-file --aie-place-tiles="placer=sa_placer sa-core-data-sizes=@placed:1=8" %s 2>&1 | FileCheck %s --check-prefix=CORE
// RUN: not aie-opt --split-input-file --aie-place-tiles="placer=sa_placer sa-walked-fifos=@dx::@f" %s 2>&1 | FileCheck %s --check-prefix=DEVICE
// RUN: aie-opt --split-input-file --aie-place-tiles="placer=sa_placer sa-walked-fifos=@placed::@f sa-core-data-sizes=@placed:0=8" %s -o /dev/null

// SA leaves @placed, a device of placed tiles only, to the sequential placer,
// but its options are still checked there, each refused by name on @placed.
// EFFORT: error: sa-effort must be positive and finite, got -1
// EFFORT-NEXT: aie.device(npu2_1col) @placed
// BUDGET: error: placement-budget must be positive, got 0
// BUDGET-NEXT: aie.device(npu2_1col) @placed
// FIFO: error: sa-walked-fifos names no objectFIFO @y in @placed
// FIFO-NEXT: aie.device(npu2_1col) @placed
// CORE: error: sa-core-data-sizes names core 1 of @placed, which has 1 cores
// CORE-NEXT: aie.device(npu2_1col) @placed
module {
  aie.device(npu2_1col) @placed {
    %s = aie.tile(0, 0)
    %t = aie.tile(0, 2)
    aie.objectfifo @f(%s, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%t) {
      %a = aie.objectfifo.acquire @f(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @f(Consume, 1)
      aie.end
    }
  }
}

// -----

// As the module's first device, @placed refuses an entry naming no device,
// though SA places only @logical.
// DEVICE: error: sa-walked-fifos or sa-core-data-sizes names no device @dx
// DEVICE-NEXT: aie.device(npu2_1col) @placed
module {
  aie.device(npu2_1col) @placed {
    %s = aie.tile(0, 0)
    %t = aie.tile(0, 2)
    aie.objectfifo @f(%s, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%t) {
      %a = aie.objectfifo.acquire @f(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @f(Consume, 1)
      aie.end
    }
  }
  aie.device(npu2_1col) @logical {
    %s = aie.logical_tile<ShimNOCTile>(?, ?)
    %t = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @g(%s, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%t) {
      %a = aie.objectfifo.acquire @g(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @g(Consume, 1)
      aie.end
    }
  }
}
