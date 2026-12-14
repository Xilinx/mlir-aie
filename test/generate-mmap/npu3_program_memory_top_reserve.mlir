//===- npu3_program_memory_top_reserve.mlir --------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// An AIE4 core that executes code close to the end of its 32 KiB program
// memory faults the hardware context, so the linker script's program region
// stops 256 bytes short of it. Other targets keep their whole program memory.

// RUN: rm -rf npu3_program_memory_top_reserve
// RUN: split-file %s npu3_program_memory_top_reserve
// RUN: aie-translate --aie-generate-ldscript --tilecol=0 --tilerow=2 npu3_program_memory_top_reserve/npu3.mlir | FileCheck %s --check-prefix=NPU3
// RUN: aie-translate --aie-generate-ldscript --tilecol=0 --tilerow=2 npu3_program_memory_top_reserve/npu2.mlir | FileCheck %s --check-prefix=NPU2

// NPU3: MEMORY
// NPU3-NEXT: {
// NPU3-NEXT:    program (RX) : ORIGIN = 0, LENGTH = 0x7F00

// NPU2: MEMORY
// NPU2-NEXT: {
// NPU2-NEXT:    program (RX) : ORIGIN = 0, LENGTH = 0x4000

//--- npu3.mlir
aie.device(npu3) {
  %t = aie.tile(0, 2)
  %c = aie.core(%t) {
    aie.end
  }
}

//--- npu2.mlir
aie.device(npu2) {
  %t = aie.tile(0, 2)
  %c = aie.core(%t) {
    aie.end
  }
}
