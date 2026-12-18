//===- AIENormalizeDmaBdDims.cpp --------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIE/Transforms/AIEPasses.h"
#include "aie/Dialect/AIEX/IR/AIEXDialect.h"

#include "mlir/Pass/Pass.h"

namespace xilinx::AIE {
#define GEN_PASS_DEF_AIENORMALIZEDMABDDIMS
#include "aie/Dialect/AIE/Transforms/AIEPasses.h.inc"
} // namespace xilinx::AIE

#define DEBUG_TYPE "aie-normalize-dma-bd-dims"

using namespace mlir;
using namespace xilinx;
using namespace xilinx::AIE;

struct AIENormalizeDmaBdDimsPass
    : xilinx::AIE::impl::AIENormalizeDmaBdDimsBase<AIENormalizeDmaBdDimsPass> {

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<AIEDialect>();
  }

  void runOnOperation() override {
    DeviceOp device = getOperation();
    const AIETargetModel &targetModel = device.getTargetModel();
    // With a d3 dimension, runtime BD dims are [iteration, d3, d2, d1, d0];
    // dropping a unit entry would change which entry is the iteration. Where
    // the shim BDs have a d3, every such BD keeps its entries. Elsewhere only a
    // BD that runs on a tile with a d3 has them: a task's, or a chain's whose
    // every start is on one.
    const DmaBdLayout *shimLayout =
        targetModel.getDmaBdLayout(AIETileType::ShimNOCTile);
    bool shimD3 = shimLayout && shimLayout->d3Stride.exists();
    auto tileHasD3 = [&](TileOp tile) {
      return tile &&
             targetModel.hasBdD3AddressDim(tile.getCol(), tile.getRow());
    };
    auto allocTile = [&](StringRef alloc) {
      ShimDMAAllocationOp op = ShimDMAAllocationOp::getForSymbol(device, alloc);
      return op ? op.getTileOp() : TileOp();
    };
    DenseMap<Operation *, bool> chainHasD3;
    auto runsOnD3Tile = [&](DMABDOp op) {
      if (auto task = op->getParentOfType<AIEX::DMAConfigureTaskOp>())
        return tileHasD3(task.tryGetTileOp());
      if (auto taskFor = op->getParentOfType<AIEX::DMAConfigureTaskForOp>())
        return tileHasD3(allocTile(taskFor.getAlloc().getRootReference()));
      auto chain = op->getParentOfType<BDChainOp>();
      if (!chain)
        return false;
      auto [it, inserted] = chainHasD3.try_emplace(chain, false);
      if (!inserted)
        return it->second;
      bool started = false, allD3 = true;
      device.walk([&](Operation *start) {
        TileOp tile;
        if (auto s = dyn_cast<AIEX::DMAStartBdChainOp>(start)) {
          if (s.getSymbol() != chain.getSymName())
            return;
          tile = cast<TileElement>(start).tryGetTileOp();
        } else if (auto s = dyn_cast<AIEX::DMAStartBdChainForOp>(start)) {
          if (s.getSymbol() != chain.getSymName())
            return;
          tile = allocTile(s.getAlloc());
        } else {
          return;
        }
        started = true;
        allD3 &= tileHasD3(tile);
      });
      return it->second = started && allD3;
    };

    device.walk([&](DMABDOp op) {
      if (op.getMixedSizes().empty())
        return;

      size_t numDims = op.getMixedSizes().size();
      bool runtimeBd = op->getParentOfType<RuntimeSequenceOp>() ||
                       op->getParentOfType<BDChainOp>();
      bool mayHaveD3 =
          runtimeBd && (numDims == 5 || (op.getIteration() && numDims == 4));
      if (mayHaveD3 && shimD3)
        return;
      mayHaveD3 = mayHaveD3 && runsOnD3Tile(op);

      for (OpFoldResult s : op.getMixedSizes())
        if (!getConstantIntValue(s))
          return;
      for (OpFoldResult s : op.getMixedStrides())
        if (!getConstantIntValue(s))
          return;

      if (op.getPadDimensions() && !op.getPadDimensions()->empty())
        return;

      std::optional<SmallVector<BDDimLayoutAttr>> maybeDims =
          op.getConstantDimensions();
      if (!maybeDims || maybeDims->empty())
        return;

      int64_t product = 1;
      for (BDDimLayoutAttr dim : *maybeDims)
        product *= dim.getSize();

      if (!op.hasLen() && !op.getBuffer().getType().hasStaticShape())
        return;
      std::optional<int32_t> lenVal = op.getConstantLen();
      if (op.getLen() && !lenVal)
        return;
      std::optional<SmallVector<BDDimLayoutAttr>> newDims =
          normalizedBDDims(*maybeDims, lenVal ? *lenVal : product);
      if (!newDims)
        return;
      // Normalizing a len covering every entry keeps the transfer, unless it
      // drops only a unit iteration from five entries: the remaining four
      // would read as [iteration, d2, d1, d0] while the length covers d3.
      if (mayHaveD3 && numDims == 5 && newDims->size() == 4 &&
          (*maybeDims)[0].getSize() == 1)
        return;

      if (newDims->empty()) {
        int32_t len = static_cast<int32_t>(product);
        op.getLenMutable().clear();
        op.setStaticLen(len);
        op.getSizesMutable().clear();
        op.getStridesMutable().clear();
        op.setStaticSizes(std::nullopt);
        op.setStaticStrides(std::nullopt);
        return;
      }

      SmallVector<int64_t> sizes, strides;
      sizes.reserve(newDims->size());
      strides.reserve(newDims->size());
      for (BDDimLayoutAttr dim : *newDims) {
        sizes.push_back(static_cast<int64_t>(dim.getSize()));
        strides.push_back(static_cast<int64_t>(dim.getStride()));
      }

      op.getSizesMutable().clear();
      op.getStridesMutable().clear();
      op.setStaticSizes(sizes);
      op.setStaticStrides(strides);
    });
  }
};

std::unique_ptr<OperationPass<DeviceOp>>
AIE::createAIENormalizeDmaBdDimsPass() {
  return std::make_unique<AIENormalizeDmaBdDimsPass>();
}
