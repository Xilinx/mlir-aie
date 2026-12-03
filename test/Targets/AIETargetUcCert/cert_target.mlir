//===- cert_target.mlir -----------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// The assembly starts with a `.target` directive naming the architecture on
// AIE4, where the assembler needs it. Other architectures get none.

// RUN: aie-translate -aie-cert-to-asm --split-input-file %s | FileCheck %s

// CHECK: .target aie4
// CHECK-NEXT: .partition 3column
module {
  aie.device(npu3) {
    aiex.cert.job(0) {
      aiex.cert.nop
    }
  }
}

// -----

// CHECK-NOT: .target
// CHECK: .partition 36column
module {
  aie.device(xcve3858) {
    aiex.cert.job(0) {
      aiex.cert.nop
    }
  }
}

// -----

// CHECK-NOT: .target
// CHECK: .partition 8column
// CHECK-NOT: .target
module {
  aie.device(npu2) {
    aiex.cert.job(0) {
      aiex.cert.nop
    }
  }
}
