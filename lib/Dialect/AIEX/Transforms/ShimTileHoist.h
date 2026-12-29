//===- ShimTileHoist.h ------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef AIEX_TRANSFORMS_SHIMTILEHOIST_H
#define AIEX_TRANSFORMS_SHIMTILEHOIST_H

#include "aie/Dialect/AIE/IR/AIEDialect.h"

#include "mlir/IR/Block.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"

namespace xilinx::AIEX {

// Moves `tile` to the start of the device body unless it already dominates
// `user`. aie.tile has no operands, so moving it earlier is always legal and
// keeps one tile op per coordinate.
inline void hoistTileIfNeeded(mlir::RewriterBase &rewriter, AIE::TileOp tile,
                              mlir::Operation *user) {
  mlir::Block *body = tile->getBlock();
  mlir::Operation *ancestor = body->findAncestorOpInBlock(*user);
  if (ancestor && ancestor != tile && !tile->isBeforeInBlock(ancestor))
    rewriter.moveOpBefore(tile, body, body->begin());
}

} // namespace xilinx::AIEX

#endif // AIEX_TRANSFORMS_SHIMTILEHOIST_H
