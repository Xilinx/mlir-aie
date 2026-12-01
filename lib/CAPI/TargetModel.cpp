//===- TargetModel.cpp - C API for AIE TargetModel ------------------------===//
//
// Copyright (C) 2024 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "aie-c/TargetModel.h"

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIE/IR/AIETargetModel.h"
#include "aie/Dialect/AIEX/IR/AIEXDialect.h"
#include "aie/Dialect/AIEX/Utils/DmaDecomposition.h"

#include "mlir/CAPI/IR.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"

#include "llvm/Support/MathExtras.h"

#include <tuple>

using namespace mlir;

static inline AieTargetModel wrap(const xilinx::AIE::AIETargetModel &tm) {
  return AieTargetModel{reinterpret_cast<std::uintptr_t>(&tm)};
}

static inline const xilinx::AIE::AIETargetModel &unwrap(AieTargetModel tm) {
  return *reinterpret_cast<const xilinx::AIE::AIETargetModel *>(tm.d);
}

AieTargetModel aieGetTargetModel(uint32_t device) {
  return wrap(
      xilinx::AIE::getTargetModel(static_cast<xilinx::AIE::AIEDevice>(device)));
}

uint32_t aieGetTargetModelAddressGenGranularity(AieTargetModel targetModel) {
  return unwrap(targetModel).getAddressGenGranularity();
}

int aieTargetModelColumns(AieTargetModel targetModel) {
  return unwrap(targetModel).columns();
}

int aieTargetModelRows(AieTargetModel targetModel) {
  return unwrap(targetModel).rows();
}

uint32_t aieTargetModelGetTileType(AieTargetModel targetModel, int col,
                                   int row) {
  return static_cast<uint32_t>(unwrap(targetModel).getTileType(col, row));
}

bool aieTargetModelIsCoreTile(AieTargetModel targetModel, int col, int row) {
  return unwrap(targetModel).isCoreTile(col, row);
}

bool aieTargetModelIsMemTile(AieTargetModel targetModel, int col, int row) {
  return unwrap(targetModel).isMemTile(col, row);
}

bool aieTargetModelIsShimNOCTile(AieTargetModel targetModel, int col, int row) {
  return unwrap(targetModel).isShimNOCTile(col, row);
}

bool aieTargetModelIsShimPLTile(AieTargetModel targetModel, int col, int row) {
  return unwrap(targetModel).isShimPLTile(col, row);
}

bool aieTargetModelIsShimNOCorPLTile(AieTargetModel targetModel, int col,
                                     int row) {
  return unwrap(targetModel).isShimNOCorPLTile(col, row);
}

bool aieTargetModelIsInternal(AieTargetModel targetModel, int src_col,
                              int src_row, int dst_col, int dst_row) {
  return unwrap(targetModel).isInternal(src_col, src_row, dst_col, dst_row);
}

bool aieTargetModelIsWest(AieTargetModel targetModel, int src_col, int src_row,
                          int dst_col, int dst_row) {
  return unwrap(targetModel).isWest(src_col, src_row, dst_col, dst_row);
}

bool aieTargetModelIsEast(AieTargetModel targetModel, int src_col, int src_row,
                          int dst_col, int dst_row) {
  return unwrap(targetModel).isEast(src_col, src_row, dst_col, dst_row);
}

bool aieTargetModelIsNorth(AieTargetModel targetModel, int src_col, int src_row,
                           int dst_col, int dst_row) {
  return unwrap(targetModel).isNorth(src_col, src_row, dst_col, dst_row);
}

bool aieTargetModelIsSouth(AieTargetModel targetModel, int src_col, int src_row,
                           int dst_col, int dst_row) {
  return unwrap(targetModel).isSouth(src_col, src_row, dst_col, dst_row);
}

bool aieTargetModelIsMemWest(AieTargetModel targetModel, int src_col,
                             int src_row, int dst_col, int dst_row) {
  return unwrap(targetModel).isMemWest(src_col, src_row, dst_col, dst_row);
}

bool aieTargetModelIsMemEast(AieTargetModel targetModel, int src_col,
                             int src_row, int dst_col, int dst_row) {
  return unwrap(targetModel).isMemEast(src_col, src_row, dst_col, dst_row);
}

bool aieTargetModelIsMemNorth(AieTargetModel targetModel, int src_col,
                              int src_row, int dst_col, int dst_row) {
  return unwrap(targetModel).isMemNorth(src_col, src_row, dst_col, dst_row);
}

bool aieTargetModelIsMemSouth(AieTargetModel targetModel, int src_col,
                              int src_row, int dst_col, int dst_row) {
  return unwrap(targetModel).isMemSouth(src_col, src_row, dst_col, dst_row);
}

bool aieTargetModelIsLegalMemAffinity(AieTargetModel targetModel, int src_col,
                                      int src_row, int dst_col, int dst_row) {
  return unwrap(targetModel)
      .isLegalMemAffinity(src_col, src_row, dst_col, dst_row);
}

uint32_t aieTargetModelGetMemSouthBaseAddress(AieTargetModel targetModel) {
  return unwrap(targetModel).getMemSouthBaseAddress();
}

uint32_t aieTargetModelGetMemNorthBaseAddress(AieTargetModel targetModel) {
  return unwrap(targetModel).getMemNorthBaseAddress();
}

uint32_t aieTargetModelGetMemEastBaseAddress(AieTargetModel targetModel) {
  return unwrap(targetModel).getMemEastBaseAddress();
}

uint32_t aieTargetModelGetMemWestBaseAddress(AieTargetModel targetModel) {
  return unwrap(targetModel).getMemWestBaseAddress();
}

uint32_t aieTargetModelGetLocalMemorySize(AieTargetModel targetModel) {
  return unwrap(targetModel).getLocalMemorySize();
}

uint32_t aieTargetModelGetProgramMemorySize(AieTargetModel targetModel) {
  return unwrap(targetModel).getProgramMemorySize();
}

uint32_t aieTargetModelGetProgramMemoryAddress(AieTargetModel targetModel) {
  return unwrap(targetModel).getProgramMemoryAddress();
}

uint32_t
aieTargetModelGetComputeTileMaxVectorAlignBits(AieTargetModel targetModel) {
  return unwrap(targetModel).getComputeTileMaxVectorAlignBits();
}

uint32_t aieTargetModelGetDefaultCoreStackSize(AieTargetModel targetModel) {
  return unwrap(targetModel).getDefaultCoreStackSize();
}

uint32_t aieTargetModelGetNumLocks(AieTargetModel targetModel, int col,
                                   int row) {
  return unwrap(targetModel).getNumLocks(col, row);
}

uint32_t aieTargetModelGetNumBDs(AieTargetModel targetModel, int col, int row) {
  return unwrap(targetModel).getNumBDs(col, row);
}

bool aieTargetModelGetBdIdRangeForChannel(AieTargetModel targetModel, int col,
                                          int row, int channel, uint32_t *first,
                                          uint32_t *last) {
  const xilinx::AIE::AIETargetModel &tm = unwrap(targetModel);
  using xilinx::AIE::DMAChannelDir;
  // A PL shim tile has no DMA, though its shim mux counts as channels.
  if (!tm.isValidTile({col, row}) || tm.isShimPLTile(col, row) ||
      channel < 0 ||
      static_cast<uint32_t>(channel) >=
          std::max(tm.getNumDMAChannels(col, row, DMAChannelDir::MM2S),
                   tm.getNumDMAChannels(col, row, DMAChannelDir::S2MM)))
    return false;
  // The ids the channel submits in every direction it has, as the
  // direction-free isBdChannelAccessible counts them.
  std::optional<std::pair<uint32_t, uint32_t>> range;
  for (DMAChannelDir dir : {DMAChannelDir::MM2S, DMAChannelDir::S2MM}) {
    if (!tm.isDmaChannelSupported({col, row}, dir, channel))
      continue;
    auto [lo, hi] = tm.getBdIdRangeForChannel(col, row, channel, dir);
    range = range ? std::pair(std::max(range->first, lo),
                              std::min(range->second, hi))
                  : std::pair(lo, hi);
  }
  if (!range)
    return false;
  *first = range->first;
  *last = std::max(range->first, range->second);
  return true;
}

uint32_t aieTargetModelGetMaxLockValue(AieTargetModel targetModel) {
  return unwrap(targetModel).getMaxLockValue();
}

uint32_t aieTargetModelGetMaxRepeatCount(AieTargetModel targetModel) {
  return unwrap(targetModel).getMaxRepeatCount();
}

uint32_t aieTargetModelGetDmaTaskQueueDepth(AieTargetModel targetModel) {
  return unwrap(targetModel).getDmaTaskQueueDepth();
}

uint32_t aieTargetModelGetNumShimBurstLengths(AieTargetModel targetModel) {
  return unwrap(targetModel).getShimBurstEncodingsAndLengths().size();
}

uint32_t aieTargetModelGetShimBurstLength(AieTargetModel targetModel,
                                          uint32_t index) {
  return unwrap(targetModel).getShimBurstEncodingsAndLengths().at(index).second;
}

uint32_t aieTargetModelGetDmaBdWrapBits(AieTargetModel targetModel, int col,
                                        int row) {
  return unwrap(targetModel).getDmaBdWrapBits(col, row);
}

uint32_t aieTargetModelGetDmaBdStepBits(AieTargetModel targetModel, int col,
                                        int row) {
  return unwrap(targetModel).getDmaBdStepBits(col, row);
}

uint32_t aieTargetModelGetDmaBdIterBits(AieTargetModel targetModel, int col,
                                        int row) {
  return unwrap(targetModel).getDmaBdIterBits(col, row);
}

uint32_t aieTargetModelGetNumMemTileRows(AieTargetModel targetModel) {
  return unwrap(targetModel).getNumMemTileRows();
}

uint32_t aieTargetModelGetMemTileSize(AieTargetModel targetModel) {
  return unwrap(targetModel).getMemTileSize();
}

uint32_t aieTargetModelGetNumBanks(AieTargetModel targetModel, int col,
                                   int row) {
  return unwrap(targetModel).getNumBanks(col, row);
}

bool aieDmaBdFits(uint32_t device, int col, int row, MlirType elementType,
                  int64_t offset, const int64_t *sizes, const int64_t *strides,
                  int64_t len, bool iteration) {
  Type elemType = unwrap(elementType);
  MLIRContext *ctx = elemType.getContext();
  ctx->getOrLoadDialect<xilinx::AIE::AIEDialect>();
  OpBuilder builder(ctx);
  Location loc = builder.getUnknownLoc();
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  builder.setInsertionPointToStart(module->getBody());
  auto dev = xilinx::AIE::DeviceOp::create(
      builder, loc, static_cast<xilinx::AIE::AIEDevice>(device),
      xilinx::AIE::DeviceOp::getDefaultDeviceName(), nullptr);
  const xilinx::AIE::AIETargetModel &tm = dev.getTargetModel();

  int64_t elemBits = DataLayout::closest(dev).getTypeSizeInBits(elemType);
  if (offset * elemBits % tm.getAddressGenGranularity())
    return false;

  SmallVector<xilinx::AIE::BDDimLayoutAttr> dims;
  for (unsigned d = 0; d < xilinx::AIEX::kNdDmaDims; d++) {
    if (sizes[d] < 0 || sizes[d] > UINT32_MAX || strides[d] < 0 ||
        strides[d] > UINT32_MAX)
      return false;
    dims.push_back(
        xilinx::AIE::BDDimLayoutAttr::get(ctx, sizes[d], strides[d]));
  }
  // The dimensions the lowerings see: a descriptor the normalize pass makes
  // one linear transfer is held to its length alone.
  if (std::optional<SmallVector<xilinx::AIE::BDDimLayoutAttr>> normalized =
          xilinx::AIE::normalizedBDDims(dims, len)) {
    if (normalized->empty()) {
      int64_t bits;
      return !llvm::MulOverflow(len, elemBits, bits) &&
             static_cast<uint64_t>(bits / tm.getAddressGenGranularity()) <=
                 tm.getDmaBdMaxLen(col, row);
    }
    dims = *normalized;
  }
  // An objectfifo's walk drops its leading unit dimensions and takes the rest
  // in the tile's descriptor dimensions; only a runtime-sequence task hoists
  // the outermost into the iteration.
  if (!iteration) {
    ArrayRef<xilinx::AIE::BDDimLayoutAttr> held = dims;
    size_t most = tm.getBDMaxDims(col, row);
    while (held.size() > most && held.front().getSize() == 1)
      held = held.drop_front();
    if (held.size() > most)
      return false;
  }
  // Innermost first, the dimensions the descriptor lacks filled with units.
  xilinx::AIEX::NdDmaPattern pattern;
  for (unsigned d = 0; d < xilinx::AIEX::kNdDmaDims; d++) {
    bool held = d < dims.size();
    pattern.offsets.push_back(0);
    pattern.sizes.push_back(held ? dims[dims.size() - 1 - d].getSize() : 1);
    pattern.strides.push_back(held ? dims[dims.size() - 1 - d].getStride() : 0);
  }
  // Without the iteration, a descriptor walking all four of a mem tile's
  // dimensions holds the outermost in D3, which has a step but no wrap: the
  // length bounds it, not the iteration's.
  xilinx::AIEX::NdDmaPattern checked = pattern;
  if (!iteration && tm.getBDMaxDims(col, row) == xilinx::AIEX::kNdDmaDims &&
      pattern.sizes[3] > 1) {
    int64_t step = pattern.strides[3] * elemBits;
    if (step % tm.getAddressGenGranularity() ||
        step / tm.getAddressGenGranularity() >
            (int64_t(1) << tm.getDmaBdStepBits(col, row)))
      return false;
    checked.sizes[3] = 1;
    checked.strides[3] = 0;
  }
  bool linear = xilinx::AIEX::isLinearModeTransfer(tm, col, row, checked.sizes,
                                                   checked.strides);
  if (!xilinx::AIEX::patternPassesVerification(
          dev, MemRefType::get({ShapedType::kDynamic}, elemType), tm, col, row,
          checked, linear))
    return false;

  // The wrap checks leave the length field to NpuWriteBdOp's verifier:
  // d0 * d1 * d2 in address granules, the iteration outside it; without the
  // iteration, every dimension the descriptor holds.
  int64_t lenBits = elemBits;
  for (unsigned d = 0; d < (iteration ? 3u : xilinx::AIEX::kNdDmaDims); d++)
    if (llvm::MulOverflow(lenBits, pattern.sizes[d], lenBits))
      return false;
  return static_cast<uint64_t>(lenBits / tm.getAddressGenGranularity()) <=
         tm.getDmaBdMaxLen(col, row);
}

int64_t aieObjectFifoWalkBDs(uint32_t device, int col, int row,
                             MlirType elementType, const int64_t *sizes,
                             const int64_t *strides, size_t rank,
                             int64_t length) {
  Type elemType = unwrap(elementType);
  MLIRContext *ctx = elemType.getContext();
  ctx->getOrLoadDialect<xilinx::AIE::AIEDialect>();
  OpBuilder builder(ctx);
  Location loc = builder.getUnknownLoc();
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  builder.setInsertionPointToStart(module->getBody());
  auto dev = xilinx::AIE::DeviceOp::create(
      builder, loc, static_cast<xilinx::AIE::AIEDevice>(device),
      xilinx::AIE::DeviceOp::getDefaultDeviceName(), nullptr);
  const xilinx::AIE::AIETargetModel &tm = dev.getTargetModel();
  xilinx::AIE::AIETileType type = tm.getTileType(col, row);
  // A chain's pieces release the object's lock but on its last, which a
  // binary lock cannot hold to.
  bool chains =
      tm.hasProperty(xilinx::AIE::AIETargetModel::UsesSemaphoreLocks);

  // A walk-less end moves its object in order, in equal pieces where it is
  // past one descriptor's length (the chain the lowering builds).
  if (rank == 0) {
    int64_t pieces =
        xilinx::AIE::descriptorChain(tm, type, length, elemType).second;
    return pieces > 1 && !chains ? -1 : pieces;
  }
  SmallVector<xilinx::AIE::BDDimLayoutAttr> dims;
  for (size_t d = 0; d < rank; d++) {
    if (sizes[d] < 0 || sizes[d] > UINT32_MAX || strides[d] < 0 ||
        strides[d] > UINT32_MAX)
      return 0;
    dims.push_back(
        xilinx::AIE::BDDimLayoutAttr::get(ctx, sizes[d], strides[d]));
  }
  std::optional<xilinx::AIE::WalkChain> chain =
      xilinx::AIE::walkChain(tm, type, dims, elemType, length);
  if (chain && chain->offsets.empty())
    return -2;
  SmallVector<int64_t> offsets =
      chain ? chain->offsets : SmallVector<int64_t>{0};
  ArrayRef<xilinx::AIE::BDDimLayoutAttr> inner = chain ? chain->inner : dims;
  if (offsets.size() > 1 && !chains)
    return -1;
  // In order, each descriptor within its length (walkChain checked it).
  if (chain && inner.empty())
    return static_cast<int64_t>(offsets.size());
  if (inner.size() > xilinx::AIEX::kNdDmaDims)
    return 0;
  // Each descriptor's walk padded in front with unit dimensions: a piece's
  // length all of its walk, a lone descriptor's the object's, as
  // getSegmentChain takes them.
  SmallVector<int64_t> padSizes(xilinx::AIEX::kNdDmaDims, 1);
  SmallVector<int64_t> padStrides(xilinx::AIEX::kNdDmaDims, 0);
  int64_t walked = 1;
  for (size_t d = 0; d < inner.size(); d++) {
    size_t at = xilinx::AIEX::kNdDmaDims - inner.size() + d;
    padSizes[at] = inner[d].getSize();
    padStrides[at] = inner[d].getStride();
    walked *= inner[d].getSize();
  }
  for (int64_t offset : offsets)
    if (!aieDmaBdFits(device, col, row, elementType, offset, padSizes.data(),
                      padStrides.data(), offsets.size() > 1 ? walked : length,
                      /*iteration=*/false))
      return 0;
  return static_cast<int64_t>(offsets.size());
}

uint32_t aieTargetModelGetNumDestSwitchboxConnections(
    AieTargetModel targetModel, int col, int row, uint32_t bundle) {
  xilinx::AIE::WireBundle wireBundle =
      static_cast<xilinx::AIE::WireBundle>(bundle);
  return unwrap(targetModel)
      .getNumDestSwitchboxConnections(col, row, wireBundle);
}

uint32_t aieTargetModelGetNumSourceSwitchboxConnections(
    AieTargetModel targetModel, int col, int row, uint32_t bundle) {
  xilinx::AIE::WireBundle wireBundle =
      static_cast<xilinx::AIE::WireBundle>(bundle);
  return unwrap(targetModel)
      .getNumSourceSwitchboxConnections(col, row, wireBundle);
}

uint32_t aieTargetModelGetNumDestShimMuxConnections(AieTargetModel targetModel,
                                                    int col, int row,
                                                    uint32_t bundle) {
  xilinx::AIE::WireBundle wireBundle =
      static_cast<xilinx::AIE::WireBundle>(bundle);
  return unwrap(targetModel).getNumDestShimMuxConnections(col, row, wireBundle);
}

uint32_t aieTargetModelGetNumSourceShimMuxConnections(
    AieTargetModel targetModel, int col, int row, uint32_t bundle) {
  xilinx::AIE::WireBundle wireBundle =
      static_cast<xilinx::AIE::WireBundle>(bundle);
  return unwrap(targetModel)
      .getNumSourceShimMuxConnections(col, row, wireBundle);
}

uint32_t aieTargetModelGetNumDMAChannels(AieTargetModel targetModel, int col,
                                         int row, uint32_t dir) {
  return unwrap(targetModel)
      .getNumDMAChannels(col, row,
                         static_cast<xilinx::AIE::DMAChannelDir>(dir));
}

bool aieTargetModelIsNPU(AieTargetModel targetModel) {
  return unwrap(targetModel).hasProperty(xilinx::AIE::AIETargetModel::IsNPU);
}

bool aieTargetModelResetKeepsDataMemory(AieTargetModel targetModel) {
  return unwrap(targetModel)
      .hasProperty(xilinx::AIE::AIETargetModel::ResetKeepsDataMemory);
}

uint32_t aieTargetModelGetTargetArch(AieTargetModel targetModel) {
  return static_cast<uint32_t>(unwrap(targetModel).getTargetArch());
}

uint32_t aieTargetModelGetColumnShift(AieTargetModel targetModel) {
  return unwrap(targetModel).getColumnShift();
}

uint32_t aieTargetModelGetRowShift(AieTargetModel targetModel) {
  return unwrap(targetModel).getRowShift();
}

uint32_t aieTargetModelGetTileAddress(AieTargetModel targetModel, int col,
                                      int row) {
  return unwrap(targetModel).getTileAddress(col, row);
}

uint32_t aieTargetModelGetColumnFromAddress(AieTargetModel targetModel,
                                            uint32_t address) {
  return unwrap(targetModel).getColumnFromAddress(address);
}

uint32_t aieTargetModelGetRowFromAddress(AieTargetModel targetModel,
                                         uint32_t address) {
  return unwrap(targetModel).getRowFromAddress(address);
}

uint32_t aieTargetModelGetDataMemoryOffset(AieTargetModel targetModel, int col,
                                           int row) {
  return unwrap(targetModel).getDataMemoryOffset(col, row);
}
