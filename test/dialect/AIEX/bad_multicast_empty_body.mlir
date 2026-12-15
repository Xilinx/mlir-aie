//===- bad_multicast_empty_body.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -split-input-file -verify-diagnostics

// The generic form can give these ops a region with no block.

aie.device(npu1) {
  %t = aie.tile(0, 0)
  // expected-error@+1 {{'aiex.multicast' op must have a body block}}
  "aiex.multicast"(%t) <{bundle = 1 : i32, channel = 0 : i32}> ({}) : (index) -> ()
}

// -----

aie.device(npu1) {
  %t = aie.tile(0, 0)
  // expected-error@+1 {{'aiex.broadcast_packet' op must have a body block}}
  "aiex.broadcast_packet"(%t) <{bundle = 1 : i32, channel = 0 : i32}> ({}) : (index) -> ()
}
