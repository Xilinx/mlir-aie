//===- AIETokenAnalysis.h ---------------------------------------*- C++ -*-===//
//
// Copyright (C) 2019-2022 Xilinx, Inc.
// Copyright (C) 2023 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef AIEX_TOKENANALYSIS_H
#define AIEX_TOKENANALYSIS_H

#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"

namespace mlir {
class Operation;
} // namespace mlir

namespace xilinx::AIE {
class DeviceOp;
struct TileID;
} // namespace xilinx::AIE

namespace xilinx::AIEX {

class TokenAnalysis {
  AIE::DeviceOp &device;
  llvm::DenseMap<llvm::StringRef, int> tokenSymbols;
  std::vector<std::pair<llvm::StringRef, std::vector<mlir::Operation *>>>
      tokenAcqMap;
  std::vector<std::pair<llvm::StringRef, std::vector<mlir::Operation *>>>
      tokenRelMap;
  llvm::SmallVector<std::pair<mlir::Operation *, mlir::Operation *>, 4>
      tokenChains;
  llvm::SmallVector<std::pair<mlir::Operation *, mlir::Operation *>, 4>
      tokenPairs;
  llvm::DenseMap<xilinx::AIE::TileID, mlir::Operation *> tiles;

public:
  TokenAnalysis(AIE::DeviceOp &d) : device(d) {}

  // Fails, with a diagnostic, on a token use that names no aiex.token or an
  // acquire that nothing releases later.
  mlir::LogicalResult runAnalysis();

  auto getTokenSymbols() const { return tokenSymbols; }

  auto getTokenChains() const { return tokenChains; }

  auto getTokenPairs() const { return tokenPairs; }

  auto getTiles() const { return tiles; }

  // CoreOp or MemOp
  mlir::Operation *getTokenUserOp(mlir::Operation *Op);
  mlir::Operation *getShareableTileOp(mlir::Operation *Op1,
                                      mlir::Operation *Op2);
  xilinx::AIE::TileID getCoord(mlir::Operation *Op);

  void print(llvm::raw_ostream &os);
};

} // namespace xilinx::AIEX

#endif
