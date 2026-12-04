//===- xclbinutil_unwrapped.mlir --------------------------------*- MLIR -*-===//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: system-windows

// An XRT layout: bin/xclbinutil is the wrapper, bin/unwrapped/xclbinutil the
// tool. Each records that it ran; the wrapper fails. bin/bootgen stands in for
// an external bootgen, which the replaced PATH would otherwise hide.
// RUN: rm -rf %t && mkdir -p %t/bin/unwrapped
// RUN: printf '#!/bin/sh\necho wrapper >> %t/calls\nexit 1\n' > %t/bin/xclbinutil
// RUN: printf '#!/bin/sh\necho unwrapped >> %t/calls\nfor a; do [ "$p" = --output ] && : > "$a"; p=$a; done\n' > %t/bin/unwrapped/xclbinutil
// RUN: printf '#!/bin/sh\nfor a; do [ "$p" = -o ] && : > "$a"; p=$a; done\n' > %t/bin/bootgen
// RUN: chmod +x %t/bin/xclbinutil %t/bin/unwrapped/xclbinutil %t/bin/bootgen

// Found on PATH, the wrapper is skipped for the tool behind it.
// RUN: cd %t && env -u AIE_XCLBINUTIL PATH=%t/bin:/usr/bin:/bin %aiecc --get-xclbin %s
// RUN: FileCheck %s --check-prefix=FOUND < %t/calls
// FOUND: unwrapped
// FOUND-NOT: wrapper

// An xclbinutil the user names is run as named.
// RUN: rm %t/calls
// RUN: cd %t && not %aiecc --xclbinutil-path=%t/bin/xclbinutil --get-xclbin %s
// RUN: FileCheck %s --check-prefix=NAMED < %t/calls
// NAMED: wrapper
// NAMED-NOT: unwrapped

// Without an unwrapped tool beside it, the xclbinutil found is run as before.
// RUN: rm %t/calls %t/bin/unwrapped/xclbinutil
// RUN: cd %t && not env -u AIE_XCLBINUTIL PATH=%t/bin:/usr/bin:/bin %aiecc --get-xclbin %s
// RUN: FileCheck %s --check-prefix=PLAIN < %t/calls
// PLAIN: wrapper

module {
  aie.device(npu1) {
    %tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @in0 (%tile_0_0, S2MM, 0)
    aie.shim_dma_allocation @out0 (%tile_0_0, MM2S, 0)
    aie.runtime_sequence(%arg0: memref<1024xi32>, %arg1: memref<1024xi32>) {
      aiex.npu.dma_memcpy_nd (%arg0[0, 0, 0, 0][1, 1, 1, 1024][0, 0, 0, 1]) {id = 0 : i64, metadata = @in0} : memref<1024xi32>
      aiex.npu.dma_memcpy_nd (%arg1[0, 0, 0, 0][1, 1, 1, 1024][0, 0, 0, 1]) {id = 1 : i64, metadata = @out0} : memref<1024xi32>
      aiex.npu.dma_wait {symbol = @in0}
    }
  }
}
