//===- cert_nop_invalid.mlir -----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --verify-diagnostics %s

aie.device(xcve3858) {
  // expected-error@+1 {{'aiex.cert.nop' op expects parent op 'aiex.cert.job'}}
  aiex.cert.nop
}
