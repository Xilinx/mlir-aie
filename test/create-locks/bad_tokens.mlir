//===- bad_tokens.mlir -----------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-create-locks %s -split-input-file -verify-diagnostics

aie.device(xcvc1902) {
  %t33 = aie.tile(3, 3)
  %m33 = aie.mem(%t33) {
    aie.end
  }
  %c33 = aie.core(%t33) {
    // expected-error@+1 {{'aiex.useToken' op names token 'missing', which no aiex.token defines}}
    aiex.useToken @missing(Acquire, 0)
    aiex.useToken @missing(Release, 1)
    aie.end
  }
}

// -----

aie.device(xcvc1902) {
  %t33 = aie.tile(3, 3)
  aiex.token(0) {sym_name = "token0"}
  %m33 = aie.mem(%t33) {
    aie.end
  }
  %c33 = aie.core(%t33) {
    // expected-error@+1 {{'aiex.useToken' op acquires token 'token0', but nothing releases it afterwards}}
    aiex.useToken @token0(Acquire, 0)
    aie.end
  }
}

// -----

// Cores at (3, 3) and (5, 5) share no memory, so no lock reaches both.

aie.device(xcvc1902) {
  %t33 = aie.tile(3, 3)
  %t55 = aie.tile(5, 5)
  aiex.token(0) {sym_name = "token0"}
  %c33 = aie.core(%t33) {
    aiex.useToken @token0(Acquire, 0)
    aiex.useToken @token0(Release, 1)
    aie.end
  }
  %c55 = aie.core(%t55) {
    // expected-error@+1 {{'aiex.useToken' op acquires a token value released on a tile that shares no memory with this one, so no lock can link them}}
    aiex.useToken @token0(Acquire, 1)
    aiex.useToken @token0(Release, 2)
    aie.end
  }
}

// -----

aie.device(xcvc1902) {
  %t33 = aie.tile(3, 3)
  %t55 = aie.tile(5, 5)
  aiex.token(0) {sym_name = "token0"}
  %m33 = aie.mem(%t33) {
    aiex.useToken @token0(Acquire, 0)
    aiex.useToken @token0(Release, 1)
    aie.end
  }
  %m55 = aie.mem(%t55) {
    // expected-error@+1 {{'aiex.useToken' op acquires a token value that only another DMA releases; a lock cannot link two DMAs}}
    aiex.useToken @token0(Acquire, 1)
    aiex.useToken @token0(Release, 2)
    aie.end
  }
}

// -----

// Each acquire below links to a release on the other core, and all of those
// links need a lock on tile (3, 4), more than it has.

aie.device(xcvc1902) {
  %t33 = aie.tile(3, 3)
  %t34 = aie.tile(3, 4)
  aiex.token(0) {sym_name = "tk"}
  %c33 = aie.core(%t33) {
    aiex.useToken @tk(Acquire, 0)
    aiex.useToken @tk(Release, 1)
    aiex.useToken @tk(Acquire, 2)
    aiex.useToken @tk(Release, 3)
    aiex.useToken @tk(Acquire, 4)
    aiex.useToken @tk(Release, 5)
    aiex.useToken @tk(Acquire, 6)
    aiex.useToken @tk(Release, 7)
    aiex.useToken @tk(Acquire, 8)
    aiex.useToken @tk(Release, 9)
    aiex.useToken @tk(Acquire, 10)
    aiex.useToken @tk(Release, 11)
    aiex.useToken @tk(Acquire, 12)
    aiex.useToken @tk(Release, 13)
    aiex.useToken @tk(Acquire, 14)
    aiex.useToken @tk(Release, 15)
    aiex.useToken @tk(Acquire, 16)
    aiex.useToken @tk(Release, 17)
    aiex.useToken @tk(Acquire, 18)
    aiex.useToken @tk(Release, 19)
    aiex.useToken @tk(Acquire, 20)
    aiex.useToken @tk(Release, 21)
    aiex.useToken @tk(Acquire, 22)
    aiex.useToken @tk(Release, 23)
    aiex.useToken @tk(Acquire, 24)
    aiex.useToken @tk(Release, 25)
    aiex.useToken @tk(Acquire, 26)
    aiex.useToken @tk(Release, 27)
    aiex.useToken @tk(Acquire, 28)
    aiex.useToken @tk(Release, 29)
    aiex.useToken @tk(Acquire, 30)
    aiex.useToken @tk(Release, 31)
    aiex.useToken @tk(Acquire, 32)
    aiex.useToken @tk(Release, 33)
    aie.end
  }
  %c34 = aie.core(%t34) {
    aiex.useToken @tk(Acquire, 1)
    aiex.useToken @tk(Release, 2)
    aiex.useToken @tk(Acquire, 3)
    aiex.useToken @tk(Release, 4)
    aiex.useToken @tk(Acquire, 5)
    aiex.useToken @tk(Release, 6)
    aiex.useToken @tk(Acquire, 7)
    aiex.useToken @tk(Release, 8)
    aiex.useToken @tk(Acquire, 9)
    aiex.useToken @tk(Release, 10)
    aiex.useToken @tk(Acquire, 11)
    aiex.useToken @tk(Release, 12)
    aiex.useToken @tk(Acquire, 13)
    aiex.useToken @tk(Release, 14)
    aiex.useToken @tk(Acquire, 15)
    aiex.useToken @tk(Release, 16)
    aiex.useToken @tk(Acquire, 17)
    aiex.useToken @tk(Release, 18)
    aiex.useToken @tk(Acquire, 19)
    aiex.useToken @tk(Release, 20)
    aiex.useToken @tk(Acquire, 21)
    aiex.useToken @tk(Release, 22)
    aiex.useToken @tk(Acquire, 23)
    aiex.useToken @tk(Release, 24)
    aiex.useToken @tk(Acquire, 25)
    aiex.useToken @tk(Release, 26)
    aiex.useToken @tk(Acquire, 27)
    aiex.useToken @tk(Release, 28)
    aiex.useToken @tk(Acquire, 29)
    aiex.useToken @tk(Release, 30)
    aiex.useToken @tk(Acquire, 31)
    aiex.useToken @tk(Release, 32)
    // expected-error@+1 {{'aiex.useToken' op needs a lock on tile (3, 4), which has none left}}
    aiex.useToken @tk(Acquire, 33)
    aiex.useToken @tk(Release, 34)
    aie.end
  }
}
