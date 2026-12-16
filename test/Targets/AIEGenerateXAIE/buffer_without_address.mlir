//===- buffer_without_address.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: not aie-translate --aie-generate-xaie %s 2>&1 | FileCheck %s
// RUN: not aie-translate --aie-generate-ldscript --tilecol=3 --tilerow=3 %s 2>&1 | FileCheck %s
// RUN: not aie-translate --aie-generate-bcf --tilecol=3 --tilerow=3 %s 2>&1 | FileCheck %s
// RUN: not aie-translate --aie-generate-mmap %s 2>&1 | FileCheck %s

// These translations read every buffer's address.

// CHECK: error: 'aie.buffer' op has no address; run --aie-assign-buffer-addresses first
module {
  aie.device(xcvc1902) {
    %t33 = aie.tile(3, 3)
    %buf = aie.buffer(%t33) {sym_name = "buf"} : memref<256xi32>
  }
}
