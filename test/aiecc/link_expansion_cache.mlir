//===- link_expansion_cache.mlir -------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Under --device-cache, the linker command `clang -###` expands a core's link
// to is kept: a later compile of another design links without running the
// driver and gets the ELF it gets without the cache. An entry whose linker is
// gone is not used. Each compile is of a different design, so that the device
// cache itself has nothing to reuse.

// REQUIRES: peano

// RUN: rm -rf %t && mkdir -p %t/first %t/second %t/own %t/stale
// RUN: cd %t/first && aiecc --verbose --device-cache=%t/cache --tmpdir %t/first %s > %t/first.log 2>&1
// RUN: FileCheck %s --check-prefix=EXPAND < %t/first.log

// RUN: sed 's/arith.constant 16 : index/arith.constant 8 : index/' %s > %t/eight.mlir
// RUN: cd %t/second && aiecc --verbose --device-cache=%t/cache --tmpdir %t/second %t/eight.mlir > %t/second.log 2>&1
// RUN: FileCheck %s --check-prefix=CACHED < %t/second.log
// RUN: cd %t/own && aiecc --tmpdir %t/own %t/eight.mlir
// RUN: cmp %t/second/elfs_main_core_0_2/elfs_main_core_0_2.elf %t/own/elfs_main_core_0_2/elfs_main_core_0_2.elf

// The environment the driver consults for a link is part of the key.
// RUN: mkdir -p %t/env1 %t/env2
// RUN: sed 's/arith.constant 16 : index/arith.constant 2 : index/' %s > %t/two.mlir
// RUN: cd %t/env1 && env LIBRARY_PATH=%t/libs aiecc --verbose --device-cache=%t/cache --tmpdir %t/env1 %t/two.mlir > %t/env1.log 2>&1
// RUN: FileCheck %s --check-prefix=EXPAND < %t/env1.log
// RUN: sed 's/arith.constant 16 : index/arith.constant 3 : index/' %s > %t/three.mlir
// RUN: cd %t/env2 && env LIBRARY_PATH=%t/libs aiecc --verbose --device-cache=%t/cache --tmpdir %t/env2 %t/three.mlir > %t/env2.log 2>&1
// RUN: FileCheck %s --check-prefix=CACHED < %t/env2.log

// RUN: %python -c "import pathlib, sys; [p.write_text('/nonexistent/ld.lld\n<aiecc-object>\n<aiecc-script>\n-o\naiecc-expanded-link-output\n') for p in pathlib.Path(sys.argv[1]).glob('link-expansions/*')]" %t/cache
// RUN: sed 's/arith.constant 16 : index/arith.constant 4 : index/' %s > %t/four.mlir
// RUN: cd %t/stale && aiecc --verbose --device-cache=%t/cache --tmpdir %t/stale %t/four.mlir > %t/stale.log 2>&1
// RUN: FileCheck %s --check-prefix=EXPAND < %t/stale.log

// EXPAND: clang -###
// EXPAND-NOT: linker command from
// CACHED-NOT: clang -###
// CACHED: linker command from {{.*}}link-expansions{{[/\\]}}
// CACHED-NOT: clang -###

module {
  aie.device(npu2) {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.objectfifo @in0(%tile_0_0, {%tile_0_2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out0(%tile_0_2, {%tile_0_0}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    %core_0_2 = aie.core(%tile_0_2) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %elem_in = aie.objectfifo.acquire @in0(Consume, 1) : memref<16xi32>
      %elem_out = aie.objectfifo.acquire @out0(Produce, 1) : memref<16xi32>
      scf.for %i = %c0 to %c16 step %c1 {
        %val = memref.load %elem_in[%i] : memref<16xi32>
        memref.store %val, %elem_out[%i] : memref<16xi32>
      }
      aie.objectfifo.release @in0(Consume, 1)
      aie.objectfifo.release @out0(Produce, 1)
      aie.end
    }
  }
}
