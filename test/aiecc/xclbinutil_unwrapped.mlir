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
      %mcpy_task_0 = aiex.dma_configure_task_for @in0 {
        aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 1024) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @out0 {
        aie.dma_bd(%arg1 : memref<1024xi32> offset = 0 len = 1024) {bd_id = 1 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_await_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_1)
    }
  }
}
