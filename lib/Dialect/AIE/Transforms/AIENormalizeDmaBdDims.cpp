//===- AIENormalizeDmaBdDims.cpp --------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIE/Transforms/AIEPasses.h"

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
    // Where memtile or shim BDs have a fourth addressing dimension, a runtime
    // BD's five entries (or four alongside the iteration attribute) are
    // [iteration, d3, d2, d1, d0]: dropping a unit entry would change which
    // entry is the iteration.
    auto hasD3 = [&](AIETileType tileType) {
      const DmaBdLayout *layout = targetModel.getDmaBdLayout(tileType);
      return layout && layout->d3Stride.exists();
    };
    bool runtimeD3 =
        hasD3(AIETileType::MemTile) || hasD3(AIETileType::ShimNOCTile);

    device.walk([&](DMABDOp op) {
      if (op.getMixedSizes().empty())
        return;

      size_t numDims = op.getMixedSizes().size();
      if (runtimeD3 && (numDims == 5 || (op.getIteration() && numDims == 4)) &&
          (op->getParentOfType<RuntimeSequenceOp>() ||
           op->getParentOfType<BDChainOp>()))
        return;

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
