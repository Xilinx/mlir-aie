//===- implicit_page_tct_boundary.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt -cert-legalize-pages --split-input-file --verify-diagnostics %s

// Shared TCT actors require the author to choose where cooperating jobs finish.
module {
  aie.device(xcve3858) {
    aiex.cert.job(1) { aiex.cert.wait_tcts(0, 6, 1) }
    // expected-error@+1 {{jobs waiting on the same TCT actor need explicit page boundaries}}
    aiex.cert.job(2) { aiex.cert.wait_tcts(0, 6, 1) }
    aiex.cert.job(3) { aiex.cert.wait_tcts(0, 7, 1) }
  }
}
// -----

// An explicit boundary resolves the conflict; the distinct actor following it can share that page.
aie.device(xcve3858) {
  aiex.cert.page { aiex.cert.job(1) { aiex.cert.wait_tcts(0, 6, 1) } }
  aiex.cert.job(2) { aiex.cert.wait_tcts(0, 6, 1) }
  aiex.cert.job(3) { aiex.cert.wait_tcts(0, 7, 1) }
}
