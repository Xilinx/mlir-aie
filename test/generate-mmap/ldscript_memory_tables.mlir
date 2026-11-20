//===- ldscript_memory_tables.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Peano emits memory tables (.tctmemstrtab, .tctmemtabl, .tctmemtab) into core
// objects. The core ld script gives each an output section, since the link runs
// with --orphan-handling=error.

// RUN: aie-translate --aie-generate-ldscript --tilecol=0 --tilerow=2 %s | FileCheck %s
// RUN: sed 's/npu2/npu1/' %s | aie-translate --aie-generate-ldscript --tilecol=0 --tilerow=2 | FileCheck %s

// CHECK:      .stack_sizes : {
// CHECK:      .tctmemstrtab : {
// CHECK-NEXT:    *(.tctmemstrtab)
// CHECK-NEXT: }
// CHECK-NEXT: .tctmemtabl : {
// CHECK-NEXT:    *(.tctmemtabl)
// CHECK-NEXT: }
// CHECK-NEXT: .tctmemtab : {
// CHECK-NEXT:    *(.tctmemtab)
// CHECK-NEXT: }
// CHECK:      /DISCARD/ : {

module {
  aie.device(npu2) {
    %tile = aie.tile(0, 2)
    %core = aie.core(%tile) {
      aie.end
    }
  }
}
