//===- AIEDialect.cpp -------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2019-2022 Xilinx, Inc.
// Copyright (C) 2022-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "aie/Dialect/AIE/IR/AIEDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/FoldInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Transforms/InliningUtils.h"
#include "llvm/ADT/STLExtras.h"

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/CheckedArithmetic.h"
#include "llvm/Support/MathExtras.h"

#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace mlir;
using namespace xilinx::AIE;

// Add TableGen'erated dialect definitions (including constructor)
// We implement the initialize() function further below
#include "aie/Dialect/AIE/IR/AIEDialect.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "aie/Dialect/AIE/IR/AIETypes.cpp.inc"

namespace {

struct AIEInlinerInterface : DialectInlinerInterface {
  using DialectInlinerInterface::DialectInlinerInterface;
  // We don't have any special restrictions on what can be inlined into
  // destination regions. Always allow it.
  bool isLegalToInline(Region *dest, Region *src, bool wouldBeCloned,
                       IRMapping &valueMapping) const final {
    return true;
  }

  // Operations in aie dialect are always legal to inline since they are
  // pure.
  bool isLegalToInline(Operation *op, Region *, bool wouldBeCloned,
                       IRMapping &) const final {
    return true;
  }

  // Handle the given inlined terminator by replacing it with a new operation
  // as necessary. Required when the inlined region has more than one block.
  void handleTerminator(Operation *op, Block *newDest) const final {}

  // Handle the given inlined terminator by replacing it with a new operation
  // as necessary. Required when the region has only one block.
  void handleTerminator(Operation *op, ValueRange valuesToRepl) const final {}
};

struct AIEDialectFoldInterface : DialectFoldInterface {
  using DialectFoldInterface::DialectFoldInterface;

  /// Registered hook to check if the given region, which is attached to an
  /// operation that is *not* isolated from above, should be used when
  /// materializing constants.
  bool shouldMaterializeInto(Region *region) const final {
    // Materialize constants into the op that "owns" them rather than letting
    // them hoist up to the enclosing IsolatedFromAbove aie.device:
    //  - aie.core bodies are outlined into standalone funcs, so their
    //    constants must stay local for the func to be self-contained.
    //  - aie.runtime_sequence bodies carry constant operands (e.g. the scalar
    //    fields of npu.* ops). Hoisting them to the device body lets CSE merge
    //    them with a core's identical constants, which would leave the core
    //    referencing a device-level value that is erased when the core is
    //    outlined.
    //  - Make sure SSA values for aie.use_lock operands in
    //    aie.mem/aie.memtile_dma/aie.shim_dma bodies do not get
    //    hoisted.
    return isa<CoreOp, RuntimeSequenceOp, MemOp, MemTileDMAOp, ShimDMAOp>(
        region->getParentOp());
  }
};

} // end anonymous namespace

void AIEDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "aie/Dialect/AIE/IR/AIETypes.cpp.inc"
      >();
  addAttributes<
#define GET_ATTRDEF_LIST
#include "aie/Dialect/AIE/IR/AIEAttrs.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "aie/Dialect/AIE/IR/AIEOps.cpp.inc"
      >();
  addInterfaces<AIEInlinerInterface, AIEDialectFoldInterface>();
}

// Helper methods to retrieve the encoding associated to a burst length,
// or to find the highest available burst length if the requested one is 0
// (default value).

static std::pair<uint32_t, uint32_t>
getShimBurstLength(const xilinx::AIE::AIETargetModel &tm,
                   uint32_t burstLength) {

  std::vector<std::pair<uint32_t, uint32_t>> bel =
      tm.getShimBurstEncodingsAndLengths();

  // If we have the default burst length (no burst length was specified),
  // use the highest one available on our target model
  if (burstLength == 0) {
    return *llvm::max_element(bel, [](auto pair1, auto pair2) {
      return pair1.second < pair2.second;
    });
  }

  // Note that if we are given a burst size, we are checking its existence in
  // the pass verification already, so we can safely assume it exists.
  return *llvm::find_if(bel, [=](auto p) { return p.second == burstLength; });
}

uint32_t xilinx::AIE::getShimBurstLengthBytes(const AIE::AIETargetModel &tm,
                                              uint32_t burstLength) {

  return getShimBurstLength(tm, burstLength).second;
}

uint32_t xilinx::AIE::getShimBurstLengthEncoding(const AIE::AIETargetModel &tm,
                                                 uint32_t burstLength) {

  return getShimBurstLength(tm, burstLength).first;
}

Operation *xilinx::AIE::lookupNamedOpIn(Operation *symbolTableOp,
                                        StringAttr name) {
  if (!symbolTableOp->hasTrait<mlir::OpTrait::SymbolTable>() ||
      symbolTableOp->getRegion(0).empty()) {
    return nullptr;
  }
  // One walk finds both kinds: a symbol op's name is its `sym_name`, and
  // `getAttr` reads it whether it is inherent or discardable.
  for (Operation &op : symbolTableOp->getRegion(0).front()) {
    if (op.getAttrOfType<StringAttr>(mlir::SymbolTable::getSymbolAttrName()) ==
        name) {
      return &op;
    }
  }
  return nullptr;
}

xilinx::AIE::NamedOpTable::NamedOpTable(Operation *symbolTableOp)
    : context(symbolTableOp->getContext()) {
  if (!symbolTableOp->hasTrait<mlir::OpTrait::SymbolTable>() ||
      symbolTableOp->getRegion(0).empty()) {
    return;
  }
  for (Operation &op : symbolTableOp->getRegion(0).front()) {
    if (auto name = op.getAttrOfType<StringAttr>(
            mlir::SymbolTable::getSymbolAttrName())) {
      ops.try_emplace(name, &op);
    }
  }
}

Operation *xilinx::AIE::lookupNamedOpIn(Operation *symbolTableOp,
                                        StringRef name) {
  return lookupNamedOpIn(symbolTableOp,
                         StringAttr::get(symbolTableOp->getContext(), name));
}

Operation *xilinx::AIE::lookupNamedOp(Operation *from, StringAttr name) {
  Operation *symbolTableOp = mlir::SymbolTable::getNearestSymbolTable(from);
  return symbolTableOp ? lookupNamedOpIn(symbolTableOp, name) : nullptr;
}

Operation *xilinx::AIE::lookupNamedOp(Operation *from, StringRef name) {
  return lookupNamedOp(from, StringAttr::get(from->getContext(), name));
}

std::string xilinx::AIE::NamedOpTable::uniqueName(llvm::StringRef prefix,
                                                  unsigned &counter) const {
  std::string name;
  do {
    name = (prefix + llvm::Twine(counter++)).str();
  } while (ops.count(StringAttr::get(context, name)));
  return name;
}

LogicalResult
xilinx::AIE::myVerifyOffsetSizeAndStrideOp(OffsetSizeAndStrideOpInterface op) {
  std::array<unsigned, 3> maxRanks = op.getArrayAttrMaxRanks();
  // Count checks FIRST, matching mlir::detail::verifyOffsetSizeAndStrideOp.
  // getMixedOffsets()/getMixedSizes() assert that the number of dynamic
  // operands equals the number of kDynamic sentinels in the static list, so
  // running the rank comparison before these validates nothing and aborts on
  // malformed input instead of diagnosing it.
  if (failed(verifyListOfOperandsOrIntegers(
          op, "offset", maxRanks[0], op.getStaticOffsets(), op.getOffsets())))
    return failure();
  if (failed(verifyListOfOperandsOrIntegers(
          op, "size", maxRanks[1], op.getStaticSizes(), op.getSizes())))
    return failure();
  if (failed(verifyListOfOperandsOrIntegers(
          op, "stride", maxRanks[2], op.getStaticStrides(), op.getStrides())))
    return failure();
  // Each getMixed* call rebuilds its list, so read them once.
  const size_t numMixedOffsets = op.getMixedOffsets().size();
  const size_t numMixedSizes = op.getMixedSizes().size();
  if (!(numMixedOffsets == 1 && maxRanks[0] == 1) && // NOLINT
      numMixedOffsets != numMixedSizes)
    return op->emitError(
               "expected mixed offsets rank to match mixed sizes rank (")
           << numMixedOffsets << " vs " << numMixedSizes
           << ") so the rank of the result type is well-formed.";
  for (int64_t offset : op.getStaticOffsets())
    if (offset < 0 && !ShapedType::isDynamic(offset))
      return op->emitError("expected offsets to be non-negative, but got ")
             << offset;
  for (int64_t size : op.getStaticSizes())
    if (size < 0 && !ShapedType::isDynamic(size))
      return op->emitError("expected sizes to be non-negative, but got ")
             << size;

  return success();
}

static VC1902TargetModel VC1902model;
static VE2302TargetModel VE2302model;
static VE2802TargetModel VE2802model;
static VE3858TargetModel VE3858model;
static VirtualizedNPU1TargetModel NPUmodel1col(1);
static VirtualizedNPU1TargetModel NPUmodel2col(2);
static VirtualizedNPU1TargetModel NPUmodel3col(3);
static VirtualizedNPU1TargetModel NPUmodel4col(4);
static NPU2TargetModel NPU2model;
static VirtualizedNPU2TargetModel NPU2model1col(1);
static VirtualizedNPU2TargetModel NPU2model2col(2);
static VirtualizedNPU2TargetModel NPU2model3col(3);
static VirtualizedNPU2TargetModel NPU2model4col(4);
static VirtualizedNPU2TargetModel NPU2model5col(5);
static VirtualizedNPU2TargetModel NPU2model6col(6);
static VirtualizedNPU2TargetModel NPU2model7col(7);
static NPU3TargetModel NPU3model;
static VirtualizedNPU3TargetModel NPU3model1col(1);
static VirtualizedNPU3TargetModel NPU3model2col(2);

const AIETargetModel &xilinx::AIE::getTargetModel(Operation *op) {
  if (auto t = dyn_cast<AIETarget>(op))
    return t.getTargetModel();
  if (auto t = op->getParentOfType<AIETarget>())
    return t.getTargetModel();

  // For backward compatibility, return a basic device model compatible with
  // the VCK190
  return VC1902model;
}

AIETargetModel::SharedMemory xilinx::AIE::sharedMemory(TileOp a, TileOp b) {
  return getTargetModel(a.getOperation())
      .getSharedMemory({a.getCol(), a.getRow()}, {b.getCol(), b.getRow()});
}

const AIETargetModel &xilinx::AIE::getTargetModel(AIEDevice device) {
  switch (device) {
  case AIEDevice::xcvc1902:
    return VC1902model;
  case AIEDevice::xcve2302:
    return VE2302model;
  case AIEDevice::xcve2802:
    return VE2802model;
  case AIEDevice::npu1:
    return NPUmodel4col;
  case AIEDevice::npu1_1col:
    return NPUmodel1col;
  case AIEDevice::npu1_2col:
    return NPUmodel2col;
  case AIEDevice::npu1_3col:
    return NPUmodel3col;
  case AIEDevice::npu2:
    return NPU2model;
  case AIEDevice::npu2_1col:
    return NPU2model1col;
  case AIEDevice::npu2_2col:
    return NPU2model2col;
  case AIEDevice::npu2_3col:
    return NPU2model3col;
  case AIEDevice::npu2_4col:
    return NPU2model4col;
  case AIEDevice::npu2_5col:
    return NPU2model5col;
  case AIEDevice::npu2_6col:
    return NPU2model6col;
  case AIEDevice::npu2_7col:
    return NPU2model7col;
  case AIEDevice::xcve3858:
    return VE3858model;
  case AIEDevice::npu3:
    return NPU3model;
  case AIEDevice::npu3_1col:
    return NPU3model1col;
  case AIEDevice::npu3_2col:
    return NPU3model2col;
  }
  // No default: label above, so -Wswitch still reports a newly added device.
  // This handles values that are not enumerators at all, which
  // aieGetTargetModel admits by casting an unchecked uint32_t.
  llvm::report_fatal_error("getTargetModel: unknown AIEDevice value " +
                           llvm::Twine(static_cast<uint32_t>(device)));
}

// Walk the operation hierarchy until we find a containing TileElement.
// If no parent is a TileElement, then return null.
static TileElement getParentTileElement(Operation *op) {
  auto *parent = op->getParentOp();
  while (!llvm::isa_and_nonnull<DeviceOp, ModuleOp>(parent)) {
    if (auto element = llvm::dyn_cast<TileElement>(parent))
      return element;
    parent = parent->getParentOp();
  }
  return llvm::dyn_cast<TileElement>(parent);
}

// Returns the maximum index described by the input dimensions.
static int64_t getDimsMaxIdx(ArrayRef<BDDimLayoutAttr> dims) {
  int64_t maxIdx = 0;
  for (BDDimLayoutAttr dim : dims) {
    maxIdx += dim.getStride() * (dim.getSize() - 1);
  }
  return maxIdx;
}

int64_t xilinx::AIE::StreamWindow::transfer() const {
  int64_t elements = 1;
  for (BDDimLayoutAttr dim : inner)
    elements *= dim.getSize();
  return elements;
}

LogicalResult xilinx::AIE::inferStreamWindow(
    ArrayRef<BDDimLayoutAttr> dims, ArrayRef<BDPadLayoutAttr> pads,
    int64_t objectSize, function_ref<InFlightDiagnostic()> emitError,
    StreamWindow &window) {
  if (dims.size() < 2)
    return emitError() << "a walk over a stream needs an outer dimension of "
                          "outputs and at least one inner dimension";
  StreamWindow w;
  w.objectSize = objectSize;
  w.outputs = dims.front().getSize();
  int64_t outerStride = dims.front().getStride();
  if (outerStride % objectSize)
    return emitError() << "a walk over a stream steps whole objects between "
                          "outputs, but its outer stride "
                       << outerStride << " is not a multiple of the "
                       << objectSize << "-element object";
  w.advance = outerStride / objectSize;
  w.inner.assign(dims.begin() + 1, dims.end());
  w.rowDim = -1;
  int64_t reach = 0;
  for (auto [index, dim] : llvm::enumerate(w.inner)) {
    if (dim.getSize() > 1 && dim.getStride() >= objectSize) {
      if (w.rowDim >= 0 || dim.getStride() != objectSize)
        return emitError() << "a walk over a stream may step one inner "
                              "dimension by exactly one "
                           << objectSize << "-element object";
      w.rowDim = index;
      continue;
    }
    reach += dim.getStride() * (dim.getSize() - 1);
  }
  if (reach >= objectSize)
    return emitError() << "a walk over a stream reads " << reach + 1
                       << " elements of each object, past the " << objectSize
                       << "-element object";
  w.span = w.rowDim >= 0 ? w.inner[w.rowDim].getSize() : 1;
  w.top = w.bottom = 0;
  for (auto [index, pad] : llvm::enumerate(pads)) {
    if (index == 0) {
      w.top = pad.getConstPadBefore();
      w.bottom = pad.getConstPadAfter();
    } else if (pad.getConstPadBefore() || pad.getConstPadAfter()) {
      return emitError() << "a walk over a stream pads only its outer "
                            "dimension, with the objects before and after "
                            "the stream";
    }
  }
  w.objects = (w.outputs - 1) * w.advance + w.span - w.top - w.bottom;
  if (w.objects < w.span || w.top >= w.span || w.bottom >= w.span)
    return emitError() << "a walk over a stream of " << w.objects
                       << " objects with " << w.top << " and " << w.bottom
                       << " padding objects leaves an output without data";
  window = w;
  return success();
}

SmallVector<StreamWindowStep>
xilinx::AIE::streamWindowSteps(const StreamWindow &w) {
  SmallVector<StreamWindowStep> steps;
  int64_t acquired = 0, released = 0;
  for (int64_t j = 0; j < w.outputs; j++) {
    int64_t start = j * w.advance - w.top;
    int64_t newest = std::max(
        acquired, start + std::clamp<int64_t>(w.objects - start, 0, w.span));
    int64_t next =
        j + 1 < w.outputs
            ? std::clamp<int64_t>((j + 1) * w.advance - w.top, 0, newest)
            : w.objects;
    next = std::max(released, next);
    steps.push_back({j * w.advance, newest - acquired, next - released});
    acquired = newest;
    released = next;
  }
  return steps;
}

namespace {

struct UsesAreAccessible {
  static LogicalResult verifyTrait(Operation *op) {
    auto thisElement = cast<TileElement>(op);

    // Skip accessibility checks for logical tiles as we cannot tell until tile
    // is placed
    if (!isa<TileOp>(thisElement.getTile().getDefiningOp()))
      return success();

    auto thisID = thisElement.getTileID();
    auto users = op->getResult(0).getUsers();
    const auto &targetModel = getTargetModel(op);
    for (auto *user : users) {
      // AIE.useLock may be used in a device to set the lock's default value
      // Allow in a toplevel module for backward compatibility
      if (llvm::isa_and_nonnull<DeviceOp, ModuleOp>(user->getParentOp())) {
        continue;
      }
      // If any parent or the user itself prescribe that accessibility checks be
      // skipped, skip the check for that user.
      if (user->getParentWithTrait<SkipAccessibilityCheckTrait>() ||
          user->hasTrait<SkipAccessibilityCheckTrait>()) {
        continue;
      }
      TileElement element = llvm::dyn_cast<TileElement>(user);
      if (!element) {
        element = getParentTileElement(user);
      }
      if (!element) {
        // This should probably be caught elsewhere as well.
        return op->emitOpError("is accessed outside of a tile")
                   .attachNote(user->getLoc())
               << "user";
      }
      auto tileID = element.getTileID();
      if (!targetModel.isLegalMemAffinity(tileID.col, tileID.row, thisID.col,
                                          thisID.row)) {
        return (op->emitOpError("in Column ")
                << thisID.col << " and Row " << thisID.row
                << " is accessed from an unreachable tile in Column "
                << tileID.col << " and Row " << tileID.row)
                   .attachNote(user->getLoc())
               << "user";
      }
    }
    return success();
  }
};

} // namespace

// Check that the operation only contains terminators in
// TerminatorOpTypes.
template <typename... TerminatorOpTypes>
struct HasSomeTerminator {
  static LogicalResult verifyTrait(Operation *op) {
    for (auto &region : op->getRegions()) {
      for (auto &block : region) {
        if (!block.empty()) {
          if (Operation *operation = &block.back();
              !llvm::isa_and_nonnull<TerminatorOpTypes...>(operation))
            return operation->emitOpError("is not an allowed terminator")
                .attachNote(op->getLoc())
                .append("in this context: ");
        }
      }
    }
    return success();
  }
};

// AIE4 channels draw from small BD pools that may reuse ids. Check each pool's
// BDs fit, pinned ids lie in the chain's pool, and no BD is reached from two
// pools.
static LogicalResult verifyBdPools(Operation *op, Region &body, TileLike tile,
                                   const AIETargetModel &targetModel) {
  std::optional<int> col = tile.tryGetCol();
  std::optional<int> row = tile.tryGetRow();
  if (!col || !row)
    return success();

  DenseMap<Block *, SmallVector<DMAChannel, 1>> blockChannels;
  for (Block &block : body) {
    for (auto dmaStart : block.getOps<DMAStartOp>()) {
      // No channel index until --aie-objectfifo-allocate.
      if (dmaStart.getEndpoint())
        continue;
      DMAChannel chan = {dmaStart.getChannelDir(), dmaStart.getChannelIndex()};
      if (chan.channel < 0 || !targetModel.isDmaChannelSupported(
                                  {*col, *row}, chan.direction, chan.channel))
        continue;
      SmallPtrSet<Block *, 16> visited;
      SmallVector<Block *> worklist = {dmaStart.getDest()};
      while (!worklist.empty()) {
        Block *bdBlock = worklist.pop_back_val();
        if (!visited.insert(bdBlock).second)
          continue;
        blockChannels[bdBlock].push_back(chan);
        if (bdBlock->mightHaveTerminator())
          llvm::append_range(worklist,
                             bdBlock->getTerminator()->getSuccessors());
      }
    }
  }

  // Channels sharing a pool compete for it, so both forms share the counters.
  DenseMap<uint32_t, uint32_t> poolBdCount;
  auto checkBds = [&](DMAChannel chan, uint32_t pool,
                      MutableArrayRef<DMABDOp> bdOps) -> LogicalResult {
    uint32_t poolSize = targetModel.getNumBDsInPool(*col, *row, pool);
    if (++poolBdCount[pool] > poolSize)
      return (op->emitOpError("BD pool for channel (")
              << stringifyDMAChannelDir(chan.direction) << ", " << chan.channel
              << ") exceeds limit of " << poolSize << " BDs")
          .attachNote(bdOps.front().getLoc())
          .append("no space for this BD");

    uint32_t poolStart = targetModel.getBdPoolStartId(*col, *row, pool);
    auto checkBdId = [&](DMABDOp bdOp, std::optional<int32_t> id,
                         StringRef what) -> LogicalResult {
      if (!id || *id < 0 ||
          targetModel.isBdChannelAccessible(*col, *row,
                                            static_cast<uint32_t>(*id),
                                            chan.channel, chan.direction))
        return success();
      return (op->emitOpError(what)
              << " " << *id << " is not accessible from channel ("
              << stringifyDMAChannelDir(chan.direction) << ", " << chan.channel
              << "), whose BD pool spans ids " << poolStart << " to "
              << (poolStart + poolSize - 1))
          .attachNote(bdOp.getLoc())
          .append("this BD");
    };
    for (DMABDOp bdOp : bdOps) {
      if (failed(checkBdId(bdOp, bdOp.getBdId(), "bd_id")) ||
          failed(checkBdId(bdOp, bdOp.getNextBdId(), "next_bd_id")))
        return failure();
    }
    return success();
  };

  for (Block &block : body) {
    auto it = blockChannels.find(&block);
    if (it == blockChannels.end())
      continue;
    auto bdOps = llvm::to_vector_of<DMABDOp>(block.getOps<DMABDOp>());
    if (bdOps.empty())
      continue;
    DMAChannel chan = it->second.front();
    uint32_t pool =
        targetModel.getBdPoolId(*col, *row, chan.channel, chan.direction);
    for (DMAChannel other : llvm::drop_begin(it->second))
      if (targetModel.getBdPoolId(*col, *row, other.channel, other.direction) !=
          pool)
        return (op->emitOpError("BD is reached from channels (")
                << stringifyDMAChannelDir(chan.direction) << ", "
                << chan.channel << ") and ("
                << stringifyDMAChannelDir(other.direction) << ", "
                << other.channel
                << "), which draw from different BD pools; one BD cannot "
                   "serve both")
            .attachNote(bdOps.front().getLoc())
            .append("this BD");
    if (failed(checkBds(chan, pool, bdOps)))
      return failure();
  }

  // Region form: each aie.dma region is one BD of that op's channel.
  for (auto dma : body.getOps<DMAOp>()) {
    DMAChannel chan = {dma.getChannelDir(),
                       static_cast<int>(dma.getChannelIndex())};
    if (chan.channel < 0 || !targetModel.isDmaChannelSupported(
                                {*col, *row}, chan.direction, chan.channel))
      continue;
    uint32_t pool =
        targetModel.getBdPoolId(*col, *row, chan.channel, chan.direction);
    for (Region &bdRegion : dma.getBds()) {
      auto bdOps = llvm::to_vector_of<DMABDOp>(bdRegion.getOps<DMABDOp>());
      if (!bdOps.empty() && failed(checkBds(chan, pool, bdOps)))
        return failure();
    }
  }
  return success();
}

// Check that the given DMA-like op (e.g. MemOp, ShimDMAOp)
// has valid BDs.
template <typename ConcreteType>
LogicalResult HasValidBDs<ConcreteType>::verifyTrait(Operation *op) {
  auto element = cast<ConcreteType>(op);
  const auto &targetModel = getTargetModel(op);

  TileLike tile = element.getTileLike();
  if (!tile)
    return op->emitOpError("tile must implement TileLike interface");

  if (isa<AIE4TargetModel>(targetModel) &&
      failed(verifyBdPools(op, element.getBody(), tile, targetModel)))
    return failure();

  int bdMax = targetModel.getTotalNumBDs(tile.getTileType());

  int bdNum = 0;
  for (auto &block : element.getBody()) {
    auto bdOps = llvm::to_vector_of<DMABDOp>(block.template getOps<DMABDOp>());

    // Skip entry/end block
    if (bdOps.empty())
      continue;

    // Check BD count limit
    if (bdNum >= bdMax) {
      return (op->emitOpError("has more than ") << bdMax << " blocks")
          .attachNote(bdOps.front().getLoc())
          .append("no space for this BD");
    }
    bdNum++;

    // Check exactly 1 DMABDOp per BD block
    if (bdOps.size() != 1) {
      return (op->emitOpError("BD block must have exactly one DMABDOp, found ")
              << bdOps.size())
          .attachNote(block.front().getLoc())
          .append("in this BD block");
    }

    // Check at most 2 UseLockOps per BD block (1 acquire, 1 release)
    auto useLockOps =
        llvm::to_vector_of<UseLockOp>(block.template getOps<UseLockOp>());
    int acquireCount = 0;
    int releaseCount = 0;
    for (auto useLock : useLockOps) {
      if (useLock.acquire() || useLock.acquireGE())
        acquireCount++;
      else if (useLock.release())
        releaseCount++;
    }

    if (acquireCount > 1) {
      return (op->emitOpError(
                  "BD block must have at most one acquire UseLockOp, found ")
              << acquireCount)
          .attachNote(block.front().getLoc())
          .append("in this BD block");
    }
    if (releaseCount > 1) {
      return (op->emitOpError(
                  "BD block must have at most one release UseLockOp, found ")
              << releaseCount)
          .attachNote(block.front().getLoc())
          .append("in this BD block");
    }
  }
  return success();
}

// Check that the given DMA-like op (e.g. MemOp, ShimDMAOp)
// has valid DMA channels.
template <typename ConcreteType>
LogicalResult HasValidDMAChannels<ConcreteType>::verifyTrait(Operation *op) {
  DenseSet<DMAChannel> inputChannels;
  DenseSet<DMAChannel> outputChannels;
  DenseSet<std::pair<DMAChannelDir, StringAttr>> namedChannels;
  auto element = cast<ConcreteType>(op);
  Region &body = element.getBody();
  if (body.empty())
    return op->emitOpError("should have non-empty body");
  for (auto &bodyOp : body.getOps()) {
    // check for duplicate DMA channels within the same ShimDMAOp
    if (auto dmaStart = dyn_cast<DMAStartOp>(bodyOp)) {
      if (FlatSymbolRefAttr endpoint = dmaStart.getEndpoint()) {
        namedChannels.insert({dmaStart.getChannelDir(), endpoint.getAttr()});
        continue;
      }
      DMAChannel dmaChan = {dmaStart.getChannelDir(),
                            dmaStart.getChannelIndex()};
      // Control/trace channels are verified by aie.dma_start.
      if (getDMAChannelBundle(dmaChan.direction) != WireBundle::DMA)
        continue;
      // check if number of input and output channels is more than available
      // hardware
      if (dmaChan.direction == DMAChannelDir::S2MM)
        inputChannels.insert(dmaChan);
      else
        outputChannels.insert(dmaChan);
    }
  }

  TileLike tile = element.getTileLike();
  if (!tile)
    return op->emitOpError("tile must implement TileLike interface");

  auto named = [&](DMAChannelDir dir) -> size_t {
    return llvm::count_if(namedChannels,
                          [&](auto channel) { return channel.first == dir; });
  };
  if (inputChannels.size() + named(DMAChannelDir::S2MM) >
      tile.getNumSourceConnections(WireBundle::DMA))
    return op->emitOpError(
        "uses more input channels than available on this tile");

  if (outputChannels.size() + named(DMAChannelDir::MM2S) >
      tile.getNumDestConnections(WireBundle::DMA))
    return op->emitOpError(
        "uses more output channels than available on this tile");
  return success();
}

LogicalResult
LockAcquireAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                        int32_t column, int32_t row, int32_t lock_id,
                        LockAction action, int32_t value) {
  if (column < 0 || row < 0 || lock_id < 0)
    return emitError() << "lock column, row, and ID must be non-negative";
  if (action != LockAction::Acquire &&
      action != LockAction::AcquireGreaterEqual)
    return emitError() << "expected Acquire or AcquireGreaterEqual, got "
                       << stringifyLockAction(action);
  return success();
}

//===----------------------------------------------------------------------===//
// ObjectFifoTransportAttr
//===----------------------------------------------------------------------===//

LogicalResult
ObjectFifoTransportAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                                ObjectFifoTransportMode mode,
                                PacketInfoAttr packet, bool out_of_order) {
  // A packet header rides a stream-switch connection the DMAs drive, so only
  // the paths that may use the DMAs can honour one.
  if (packet && mode == ObjectFifoTransportMode::SharedMem)
    return emitError() << "`packet` belongs to a dma or auto transport, not "
                       << stringifyObjectFifoTransportMode(mode);
  if (out_of_order && !packet)
    return emitError() << "`out_of_order` requires a packet transport";
  return success();
}

//===----------------------------------------------------------------------===//
// ConsumedByAttr
//===----------------------------------------------------------------------===//

LogicalResult
ConsumedByAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                       FlatSymbolRefAttr output, int64_t input_bytes,
                       int64_t output_bytes, int64_t granule_bytes,
                       FlatSymbolRefAttr device, FlatSymbolRefAttr sequence) {
  if (input_bytes <= 0 || output_bytes <= 0)
    return emitError() << "consumed_by needs positive byte counts, got "
                       << input_bytes << " and " << output_bytes;
  if (granule_bytes < 0)
    return emitError() << "consumed_by needs a granule of 0 or more bytes, got "
                       << granule_bytes;
  return success();
}

//===----------------------------------------------------------------------===//
// ObjectFifoEndPortAttr
//===----------------------------------------------------------------------===//

LogicalResult
ObjectFifoEndPortAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                              WireBundle bundle,
                              std::optional<uint32_t> channel) {
  if (bundle != WireBundle::DMA && bundle != WireBundle::Core)
    return emitError() << "an objectFifo end is driven by a DMA channel or a "
                          "Core stream port, not "
                       << stringifyWireBundle(bundle);
  if (bundle == WireBundle::Core) {
    if (!channel)
      return emitError() << "a Core end needs its stream port";
    if (*channel > 1)
      return emitError() << "a Core end's stream port is 0 or 1, not "
                         << *channel;
  }
  return success();
}

//===----------------------------------------------------------------------===//
// ObjectFifoCreateOp
//===----------------------------------------------------------------------===//

// Each initial value is one object's dense contents, in the object's shape
// and element type: that is all a buffer can be loaded with.
static LogicalResult verifyInitValues(Operation *op, ArrayAttr initValues,
                                      MemRefType object) {
  for (Attribute value : initValues) {
    auto dense = dyn_cast<DenseElementsAttr>(value);
    if (!dense)
      return op->emitOpError("initial value ")
             << value << " is not a dense elements attribute";
    if (dense.getType().getShape() != object.getShape() ||
        dense.getElementType() != object.getElementType())
      return op->emitOpError("initial value of type ")
             << dense.getType() << " does not match the object type " << object;
  }
  return success();
}

static bool atOnePosition(Value a, Value b);

LogicalResult ObjectFifoCreateOp::verify() {
  for (Type fifoType : {Type(getElemType()), getConsumerElemTypeOrDefault()})
    if (MemRefType memref = cast<AIEObjectFifoType>(fifoType).getElementType();
        !memref.hasStaticShape())
      return emitOpError("type should be static shaped memref, but got ")
             << memref;

  // MLIR carries an attribute it does not know about rather than rejecting it,
  // so IR written against the switches these replaced would keep parsing and
  // quietly take the default path instead. Name them to fail that loudly.
  static constexpr std::pair<llvm::StringLiteral, llvm::StringLiteral>
      replaced[] = {
          {"out_of_order", "transport = #aie.transport<dma, packet = "
                           "#aie.packet_info<>, out_of_order = true>"},
          {"via_DMA", "transport = #aie.transport<dma>"},
          {"packet", "transport = #aie.transport<dma, packet = "
                     "#aie.packet_info<>>"},
          {"packet_id", "transport = #aie.transport<dma, packet = "
                        "#aie.packet_info<pkt_id = 3>>"},
          {"aie_stream", "prod_port = #aie.end_port<Core : 0> or cons_ports "
                         "= [#aie.end_port<Core : 0>]"},
          {"aie_stream_port", "prod_port = #aie.end_port<Core : 0> or "
                              "cons_ports = [#aie.end_port<Core : 0>]"},
          {"prod_dma_channel", "prod_port = #aie.end_port<DMA : 1>"},
          {"cons_dma_channels", "cons_ports = [#aie.end_port<DMA : 1>]"}};
  for (auto [gone, replacement] : replaced)
    if ((*this)->hasAttr(gone))
      return emitOpError("`")
             << gone << "` has been replaced; write " << replacement;

  if (auto depths = dyn_cast<ArrayAttr>(getElemNumber())) {
    if (depths.size() != getConsumerTiles().size() + 1) // +1 for producer
      return emitOpError("does not have enough depths specified for producer "
                         "and for each consumer.");
    // A 0 is spread by the end's core acquires, which shim and mem tiles
    // have none of, nor a link's end.
    for (auto [index, depth] : llvm::enumerate(depths)) {
      if (cast<IntegerAttr>(depth).getInt() != 0)
        continue;
      Value tile =
          index ? getConsumerTiles()[index - 1] : Value(getProducerTile());
      auto end = dyn_cast<TileLike>(tile.getDefiningOp());
      std::string which = index ? "consumer " + std::to_string(index - 1)
                                : std::string("producer");
      if (end && (end.isShimTile() || end.isMemTile()))
        return emitOpError("a depth of 0 is spread by the end's core "
                           "acquires; the ")
               << which << " end is on a "
               << (end.isShimTile() ? "shim" : "mem") << " tile";
      if (index ? getConsumerLink(index - 1) : getProducerLink())
        return emitOpError("a depth of 0 is spread by the end's core "
                           "acquires; the ")
               << which << " end is a link's";
    }
  }

  if (ArrayAttr consPorts = getConsPortsAttr();
      consPorts && consPorts.size() != getConsumerTiles().size())
    return emitOpError("`cons_ports` has ")
           << consPorts.size() << " entries for " << getConsumerTiles().size()
           << " consumers";

  // Helper to get tile interface from Value. A block argument has no defining
  // op.
  auto getTileLikeFromValue = [](Value v) -> TileLike {
    return llvm::dyn_cast_or_null<TileLike>(v.getDefiningOp());
  };

  TileLike producerTile = getTileLikeFromValue(getProducerTile());
  if (!producerTile)
    return emitError("producer tile must implement TileLike interface");

  // data layout transformations on shim tiles are handled by runtime operations
  if (producerTile.isShimTile() && !getDimensionsToStream().empty()) {
    return emitError(
        "`dimensionsToStream` data layout transformations are not supported "
        "on shim tile producers");
  }
  for (auto consTileVal : getConsumerTiles()) {
    TileLike consTile = getTileLikeFromValue(consTileVal);
    if (!consTile)
      return emitError("consumer tile must implement TileLike interface");
    if (consTile.isShimTile() &&
        !getDimensionsFromStream(consTileVal).empty()) {
      return emitError(
          "`dimensionsFromStreamPerConsumer` data layout transformations are "
          "not supported on shim tile consumers");
    }
  }

  // A core takes its consumer accesses from the first of its tile's ends
  // a link does not already claim; a link on the tile reads one end each
  // (getConsumerLink), in the order its own aie.objectfifo.link ops appear.
  for (auto [index, consumer] : llvm::enumerate(getConsumerTiles())) {
    TileLike tile = getTileLikeFromValue(consumer);
    if (tile.getTileType() != AIETileType::CoreTile || getConsumerLink(index))
      continue;
    size_t first = index;
    for (size_t earlier = 0; earlier < index; ++earlier)
      if (atOnePosition(getConsumerTiles()[earlier], consumer) &&
          !getConsumerLink(earlier)) {
        first = earlier;
        break;
      }
    if (first == index)
      continue;
    InFlightDiagnostic diag = emitOpError("lists core tile ");
    if (std::optional<int> col = tile.tryGetCol(), row = tile.tryGetRow();
        col && row)
      diag << "(" << *col << ", " << *row << ") ";
    diag << "as consumers " << first << " and " << index
         << "; its core reads only the first of those ends, so the other "
            "would never be drained";
    diag.attachNote(consumer.getLoc()) << "the tile";
    return diag;
  }

  if (getRepeatCount().has_value()) {
    if (producerTile.isShimTile())
      return emitError("`repeat_count` unavailable for shim tiles");
  }

  if (getPadValue() != 0) {
    if (!getPadDimensions().has_value())
      return emitError("`padValue` requires `padDimensions`");
    if (!getTargetModel(getOperation()).isMemTilePadValueSupported())
      return emitError("`padValue` requires the CONSTANT_PAD_VALUE register, "
                       "unavailable on this target");
  }

  if (usesStream()) {
    if (getConsumerTiles().size() > 1)
      return emitError("a Core stream port end can only be used in 1-to-1 "
                       "object FIFOs");

    if (forcesSharedMemory())
      return emitError("a Core stream port end sends over the stream, not "
                       "through shared memory");

    if (streamsFromProducer()) {
      if (producerTile.isShimTile() || producerTile.isMemTile())
        return emitError(
            "a Core stream port end is not available for shim and mem tiles");

      if (getRepeatCount().has_value())
        return emitError("`repeat_count` unavailable on stream end");

      if (getInitValues().has_value())
        return emitError("`init_values` unavailable on stream end");

      if (getIterCount().has_value())
        return emitError("`iter_count` unavailable on stream end");

      if (!getDimensionsToStream().empty())
        return emitError("`dimensionsToStream` data layout transformations are "
                         "unavailable on stream end");
    }

    if (streamsToConsumer(0)) {
      TileLike consTile = getTileLikeFromValue(getConsumerTiles()[0]);
      if (consTile && (consTile.isShimTile() || consTile.isMemTile()))
        return emitError(
            "a Core stream port end is not available for shim and mem tiles");
    }

    if (!getDimensionsFromStreamPerConsumer()[0].empty())
      return emitError("`dimensionsFromStreamPerConsumer` data layout "
                       "transformations are unavailable on stream end");
  }

  if (getInitValues().has_value()) {
    if (producerTile.isShimTile())
      return emitError("`init_values` unavailable for shim tiles");
  }

  if (auto initValues = getInitValues()) {
    if ((int)initValues->size() != size())
      return emitError("`init_values` does not initialize all objects");
    if (failed(verifyInitValues(
            *this, *initValues,
            cast<AIEObjectFifoType>(getElemType()).getElementType())))
      return failure();
  }

  if (FlatSymbolRefAttr resident = getResidentAttr()) {
    if (getInitValues())
      return emitError("`resident` and `init_values` both fill the "
                       "producer's objects");
    if (producerTile.isShimTile())
      return emitError("`resident` unavailable for shim tiles");
    if (size() != 1)
      return emitError("a resident fifo's producer keeps one object");
    auto module = (*this)->getParentOfType<mlir::ModuleOp>();
    auto global = dyn_cast_or_null<memref::GlobalOp>(
        module ? SymbolTable::lookupSymbolIn(module, resident.getValue())
               : nullptr);
    if (!global)
      return emitError("`resident` names no memref.global ")
             << resident << " at module scope";
    if (global.getType() !=
        cast<AIEObjectFifoType>(getElemType()).getElementType())
      return emitError("`resident` ")
             << resident << "'s type " << global.getType()
             << " does not match the fifo's objects";
    auto device = (*this)->getParentOfType<DeviceOp>();
    if (device && llvm::none_of(device.getOps<BufferOp>(), [&](BufferOp b) {
          return b.getResidentAttr() == resident &&
                 b.getTile() == getProducerTile();
        }))
      return emitError("`resident` needs a buffer resident for ")
             << resident << " on the producer's tile";
  }

  if (auto iterCountAttr = getIterCount()) {
    int iterCount = *iterCountAttr;
    if (iterCount < 1 || iterCount > 256)
      return emitError("`iter_count` must be between 1 and 256");
  }

  if (auto consumerElemType = getConsumerElemType()) {
    auto consType = llvm::dyn_cast<AIEObjectFifoType>(*consumerElemType);
    if (!consType)
      return emitError("consumer element type must be an "
                       "!aie.objectfifo<memref<...>> type");
    auto prodType = llvm::cast<AIEObjectFifoType>(getElemType());
    auto prodMemref = prodType.getElementType();
    auto consMemref = consType.getElementType();
    if (prodMemref.getElementType() != consMemref.getElementType())
      return emitError("producer and consumer must have the same scalar "
                       "element type, but got ")
             << prodMemref.getElementType() << " vs "
             << consMemref.getElementType();
    int64_t prodSize = prodMemref.getNumElements();
    int64_t consSize = consMemref.getNumElements();
    if (consSize <= 0)
      return emitError("consumer element count must be positive");
    if (prodSize % consSize != 0 && consSize % prodSize != 0)
      return emitError("producer element size (")
             << prodSize << ") and consumer element size (" << consSize
             << ") must be an integer multiple of one another";
  }

  return success();
}

TileOp ObjectFifoCreateOp::getProducerTileOp() {
  return cast<TileOp>(getProducerTile().getDefiningOp());
}

//===----------------------------------------------------------------------===//
// ObjectFifoPoolOp
//===----------------------------------------------------------------------===//

namespace {
/// Resolve a list of symbol names to the ops they name, skipping any that are
/// not yet declared.
template <typename OpTy>
SmallVector<OpTy> lookupAll(Operation *from, std::optional<ArrayAttr> names) {
  SmallVector<OpTy> ops;
  if (names) {
    for (auto name : names->getAsRange<FlatSymbolRefAttr>()) {
      if (auto op =
              dyn_cast_or_null<OpTy>(lookupNamedOp(from, name.getAttr()))) {
        ops.push_back(op);
      }
    }
  }
  return ops;
}

} // namespace

TileLike ObjectFifoPoolOp::getTileLike() {
  return dyn_cast_or_null<TileLike>(getTile().getDefiningOp());
}

int64_t ObjectFifoPoolOp::getObjectSize() {
  return llvm::cast<MemRefType>(getElemType()).getNumElements();
}

// Whether two tile ops name one tile: the same op, or two placed at the same
// coordinates (IRON gives each worker and link a tile op of its own).
// Placement unifies logical tiles there into one aie.tile, but never merges
// hand-written duplicate aie.tile ops, which these link lookups then still
// match by position where checks keyed by the tile Value do not.
static bool atOnePosition(Value a, Value b) {
  if (a == b)
    return true;
  auto first = dyn_cast_or_null<TileLike>(a.getDefiningOp());
  auto second = dyn_cast_or_null<TileLike>(b.getDefiningOp());
  if (!first || !second)
    return false;
  std::optional<int> col = first.tryGetCol(), row = first.tryGetRow();
  return col && row && col == second.tryGetCol() && row == second.tryGetRow();
}

bool ObjectFifoPoolOp::hasReaderSegments() {
  std::vector<ObjectFifoSegmentOp> segments = getSegmentOps();
  return segments.size() > 1 && segments.front().getOffset() == 0 &&
         static_cast<int64_t>(segments.front().getSize()) == getObjectSize();
}

int ObjectFifoPoolOp::initialObjects() {
  if (getResident())
    return getDepth();
  std::optional<ArrayAttr> values = getInitValues();
  return values ? values->size() : 0;
}

int ObjectFifoCreateOp::initialObjects() {
  if (getResident())
    return size();
  std::optional<ArrayAttr> values = getInitValues();
  return values ? values->size() : 0;
}

int64_t ObjectFifoPoolOp::getObjectsPerBuffer() {
  if (!getContiguous())
    return 1;
  int64_t objects = getDepth();
  if (auto zeros = getZeroObjects())
    objects += (*zeros)[0] + (*zeros)[1];
  return objects;
}

LogicalResult ObjectFifoPoolOp::verify() {
  if (!getTileLike())
    return emitOpError("tile operand is not an aie.tile or aie.logical_tile");
  auto &target = (*this)->getParentOfType<DeviceOp>().getTargetModel();
  bool semaphoreLocks = target.hasProperty(AIETargetModel::UsesSemaphoreLocks);

  // A binary lock travels with the buffer it guards; a semaphore lock counts
  // objects for a whole segment.
  if (auto locks = getLocks()) {
    if (semaphoreLocks) {
      return emitOpError("'locks' names binary locks, which this device has "
                         "no use for");
    }
    if (static_cast<int64_t>(locks->size()) != getDepth()) {
      return emitOpError("expects one lock per buffer");
    }
  }

  if (auto zeros = getZeroObjects()) {
    if (!getContiguous() || zeros->size() != 2 ||
        llvm::any_of(*zeros, [](int32_t count) { return count < 0; }))
      return emitOpError("'zeroObjects' expects [before, after] counts on a "
                         "contiguous pool");
  }

  if (auto buffers = getBuffers()) {
    if (getContiguous() && buffers->size() != 1) {
      return emitOpError("expects one buffer holding its objects side by side");
    }
    if (!getContiguous() &&
        static_cast<int64_t>(buffers->size()) != getDepth()) {
      return emitOpError("expects 'depth' buffers");
    }
  }

  if (getResident() && (getInitValues() || !getBuffers()))
    return emitOpError("a resident pool holds the buffers it names, with no "
                       "'init_values'");

  if (auto initValues = getInitValues()) {
    if (static_cast<int64_t>(initValues->size()) > getDepth()) {
      return emitOpError("has more 'init_values' than 'depth' objects");
    }
    if (failed(verifyInitValues(*this, *initValues, getElemType())))
      return failure();
  }

  std::vector<ObjectFifoSegmentOp> segments = getSegmentOps();
  if (segments.empty()) {
    return emitOpError("expects at least one segment");
  }

  // Several readers of one object each hold a whole-object segment, ahead of
  // any pieces tiling it.
  size_t readers = 0;
  while (readers + 1 < segments.size() &&
         segments[readers].getOffset() == 0 &&
         static_cast<int64_t>(segments[readers].getSize()) == getObjectSize())
    ++readers;
  int64_t previous = -1;
  int64_t covered = 0;
  for (ObjectFifoSegmentOp segment : llvm::drop_begin(segments, readers)) {
    if (static_cast<int64_t>(segment.getOffset()) <= previous) {
      return emitOpError("segments must be ordered by increasing offset");
    }
    if (static_cast<int64_t>(segment.getOffset()) != covered) {
      return segment.emitOpError("leaves a gap or overlaps the segment before "
                                 "it; segments must tile the object");
    }
    previous = segment.getOffset();
    covered = segment.getOffset() + segment.getSize();
    if (!semaphoreLocks &&
        (segment.getProduceLock() || segment.getConsumeLock())) {
      return emitOpError("segment locks are counting locks, which this "
                         "device has no use for");
    }
  }

  if (covered != getObjectSize()) {
    return emitOpError("segments cover ")
           << covered << " of " << getObjectSize() << " elements";
  }

  if (segments.size() > 1 && !semaphoreLocks) {
    return emitOpError(
        "multi-segment pools are unsupported on binary lock architectures");
  }

  return success();
}

int64_t xilinx::AIE::getMemRefSizeInBytes(MemRefType type,
                                          const DataLayout &layout) {
  return type.getNumElements() * layout.getTypeSize(type.getElementType());
}

int64_t ObjectFifoPoolOp::getObjectSizeInBytes() {
  return getMemRefSizeInBytes(getElemType(), DataLayout::closest(*this));
}

std::pair<int64_t, int64_t>
xilinx::AIE::descriptorChain(const AIETargetModel &target, AIETileType type,
                             int64_t elements, Type element) {
  if (!element.isIntOrFloat())
    return {elements, 1};
  int64_t bits = element.getIntOrFloatBitWidth();
  int64_t granularity = target.getAddressGenGranularity();
  int64_t granule = std::max<int64_t>(granularity / bits, 1);
  int64_t most = llvm::alignDown(
      static_cast<int64_t>(target.getDmaBdMaxLen(type)) * granularity / bits,
      granule);
  if (most <= 0 || elements <= most)
    return {elements, 1};
  int64_t piece = std::min<int64_t>(
      llvm::alignTo(
          llvm::divideCeil(elements, llvm::divideCeil(elements, most)),
          granule),
      most);
  return {piece, llvm::divideCeil(elements, piece)};
}

std::optional<WalkChain>
xilinx::AIE::walkChain(const AIETargetModel &target, AIETileType type,
                       ArrayRef<BDDimLayoutAttr> dims, Type element,
                       int64_t length) {
  size_t most = target.getBDMaxDims(type);
  int64_t maxWrap = (int64_t(1) << target.getDmaBdWrapBits(type)) - 1;
  int64_t bits = element.isIntOrFloat() ? element.getIntOrFloatBitWidth() : 32;
  // The steps a dimension at `at` of `walk` holds: its wrap field's, the
  // innermost's counted in 32-bit words; none bound the tile's last
  // dimension, which the length does, where the walk fills every field.
  auto steps = [&](ArrayRef<BDDimLayoutAttr> walk, size_t at) {
    if (walk.size() == most && at == 0)
      return std::numeric_limits<int64_t>::max();
    return at + 1 == walk.size() ? maxWrap * 32 / bits : maxWrap;
  };
  auto fits = [&](ArrayRef<BDDimLayoutAttr> walk, int64_t elements) {
    for (auto [at, dim] : llvm::enumerate(walk))
      if (dim.getSize() > steps(walk, at))
        return false;
    return walk.size() <= most &&
           descriptorChain(target, type, elements, element).second == 1;
  };
  MLIRContext *context = element.getContext();
  if (!dims.empty() && length > 1 &&
      llvm::all_of(dims, [](BDDimLayoutAttr dim) {
        return dim.getSize() == 1;
      })) {
    int64_t stride = dims.front().getStride();
    if (stride <= 1) {
      auto [piece, count] = descriptorChain(target, type, length, element);
      if (count == 1)
        return WalkChain{{0}, {}, ""};
      if (length % piece == 0) {
        WalkChain chain{{}, {BDDimLayoutAttr::get(context, piece, 1)}, ""};
        for (int64_t k = 0; k < count; ++k)
          chain.offsets.push_back(k * piece);
        return chain;
      }
    }
    std::string why;
    if (stride > 1)
      llvm::raw_string_ostream(why)
          << "its dimensions are all of size one, so it moves its " << length
          << " elements " << stride << " apart, to index "
          << (length - 1) * stride << " of " << length;
    else
      llvm::raw_string_ostream(why)
          << "its dimensions are all of size one, so it moves its " << length
          << " elements in order, which one descriptor on its tile cannot";
    return WalkChain{{}, {}, why};
  }
  SmallVector<BDDimLayoutAttr> kept;
  for (BDDimLayoutAttr dim : dims)
    if (dim.getSize() != 1)
      kept.push_back(dim);
  // As written and as aie-normalize-dma-bd-dims leaves it, size-one
  // dimensions gone: a unit dimension must not make the walk fill every
  // field and so exempt an outermost the normalized walk wraps.
  if (fits(dims, length) && fits(kept, length))
    return std::nullopt;
  // A walk in order over its whole length is a linear transfer: one BD, or
  // equal pieces of one past its length.
  int64_t walked = 1;
  for (BDDimLayoutAttr dim : kept)
    walked *= dim.getSize();
  if (walked == length && isContiguousBDTransfer(kept)) {
    auto [piece, count] = descriptorChain(target, type, length, element);
    if (count == 1)
      return WalkChain{{0}, {}, ""};
    if (length % piece == 0) {
      WalkChain chain{{}, {BDDimLayoutAttr::get(context, piece, 1)}, ""};
      for (int64_t k = 0; k < count; ++k)
        chain.offsets.push_back(k * piece);
      return chain;
    }
  }
  std::optional<WalkChain> peeled;
  for (size_t outer = 0; outer < kept.size() && !peeled; ++outer) {
    ArrayRef<BDDimLayoutAttr> inner = ArrayRef(kept).drop_front(outer);
    int64_t elements = 1;
    for (BDDimLayoutAttr dim : inner)
      elements *= dim.getSize();
    if (!fits(inner, outer ? elements : length))
      continue;
    SmallVector<int64_t> offsets{0};
    for (BDDimLayoutAttr dim : ArrayRef(kept).take_front(outer)) {
      SmallVector<int64_t> next;
      for (int64_t base : offsets)
        for (int64_t i = 0; i < dim.getSize(); ++i)
          next.push_back(base + i * dim.getStride());
      offsets = std::move(next);
    }
    peeled = WalkChain{offsets, SmallVector<BDDimLayoutAttr>(inner), ""};
  }
  // A dimension past its field, outermost first, splits in two, its inner
  // part the most steps of it the field holds, for the chain to peel: the
  // fewer descriptors of that or of peeling as it stands.
  for (auto [at, dim] : llvm::enumerate(kept)) {
    int64_t size = dim.getSize(), held = steps(kept, at);
    if (size <= held)
      continue;
    // Each part must stay whole 32-bit words: the innermost's size and the
    // outer part's stride, which the lowerings count in words.
    bool innermost = at + 1 == kept.size();
    for (int64_t part = std::min(held, size - 1); part > 1; --part) {
      if (size % part || (dim.getStride() * part * bits) % 32 ||
          (innermost && (part * bits) % 32))
        continue;
      SmallVector<BDDimLayoutAttr> split(kept.begin(), kept.begin() + at);
      split.push_back(
          BDDimLayoutAttr::get(context, size / part, dim.getStride() * part));
      split.push_back(BDDimLayoutAttr::get(context, part, dim.getStride()));
      split.append(kept.begin() + at + 1, kept.end());
      std::optional<WalkChain> chain =
          walkChain(target, type, split, element, length);
      if (!chain)
        chain = WalkChain{{0}, split, ""};
      if (chain->offsets.empty())
        continue;
      if (!peeled || chain->offsets.size() < peeled->offsets.size())
        peeled = chain;
      break;
    }
    if (peeled)
      return peeled;
    std::string why;
    llvm::raw_string_ostream(why)
        << "its dimension of " << size << " steps is past one descriptor's "
        << held << ", and no split of it into two fits";
    return WalkChain{{}, {}, why};
  }
  if (peeled)
    return peeled;
  return WalkChain{{}, {}, "its innermost dimension alone is past one "
                           "descriptor's length"};
}

// The furthest index a descriptor walking `dims` reaches as it moves `length`
// elements. Past the product of their sizes, the outermost runs on along its
// stride (one at least, as the lowerings step a stride of 0) where it is the
// tile's last dimension, which has no wrap, or where every dimension is of
// size one (walkChain); elsewhere the dimension after the last given one
// steps by one. A walk deeper than the tile is chained, its pieces covering it
// (verifyWalkCovers).
static int64_t walkReach(const AIETargetModel &target, AIETileType type,
                         ArrayRef<BDDimLayoutAttr> dims, int64_t length) {
  int64_t inner = 1;
  for (BDDimLayoutAttr dim : dims.drop_front())
    inner *= dim.getSize();
  bool ones = llvm::all_of(
      dims, [](BDDimLayoutAttr dim) { return dim.getSize() == 1; });
  int64_t walked = inner * dims.front().getSize();
  if (walked >= length)
    return getDimsMaxIdx(dims);
  if (dims.size() != target.getBDMaxDims(type) && !ones)
    return getDimsMaxIdx(dims) + llvm::divideCeil(length, walked) - 1;
  return getDimsMaxIdx(dims.drop_front()) +
         (llvm::divideCeil(length, inner) - 1) *
             std::max<int64_t>(dims.front().getStride(), 1);
}

// Whether one descriptor on a tile of `type` cannot move `length` `element`s
// by `dims` (linearly where there are none), so they take a chain.
static bool needsChain(const AIETargetModel &target, AIETileType type,
                       ArrayRef<BDDimLayoutAttr> dims, Type element,
                       int64_t length) {
  if (dims.empty())
    return descriptorChain(target, type, length, element).second > 1;
  std::optional<WalkChain> chain =
      walkChain(target, type, dims, element, length);
  return chain && chain->offsets.size() != 1;
}

// A walk moving one whole `object` at a time covers it: one descriptor would
// run its outer dimension on past the walk, and a chain of them
// (ObjectFifoDmaEndpointOp::getSegmentChain) moves only what it walks. One of
// size-one dimensions moves the object in order or is refused (walkChain).
static LogicalResult
verifyWalkCovers(function_ref<InFlightDiagnostic()> emitError, StringRef fifo,
                 ArrayRef<BDDimLayoutAttr> dims, bool padded, int64_t object,
                 StringRef hint = "") {
  int64_t walked = 1;
  for (BDDimLayoutAttr dim : dims)
    walked *= dim.getSize();
  if (dims.empty() || padded || walked == object || walked == 1)
    return success();
  return emitError() << "@" << fifo << "'s walk covers " << walked
                     << " elements, but each transfer moves a whole " << object
                     << "-element object" << hint;
}

// Whether one iterating descriptor could walk a pool of `depth` objects on a
// tile: a mem tile's pool, deeper than one object and no deeper than a lock
// counts (ObjectFifoPoolOp::canWalkWhole, ObjectFifoCreateOp::plannedDmaEnd).
static bool walksWholeDepth(bool isMemTile, int64_t depth,
                            int64_t maxLockValue) {
  return isMemTile && depth > 1 && depth <= maxLockValue;
}

// Whether `fifo`'s producer DMA end pushes a task per object: it asks for
// `push_queue`, or sharesSendChannel().
static bool usesPushQueue(ObjectFifoCreateOp fifo) {
  return fifo.getReleaseStrategy() == ObjectFifoRelease::PushQueue ||
         fifo.sharesSendChannel();
}

std::vector<ObjectFifoSegmentOp> ObjectFifoPoolOp::getSegmentOps() {
  auto ops = getSegments().getOps<ObjectFifoSegmentOp>();
  return {ops.begin(), ops.end()};
}

Value BufferOp::getBufferTile() { return getTile(); }

SmallVector<BufferLike> ObjectFifoPoolOp::getBufferOps() {
  // Buffers and locks live beside the pool, not in the symbol table it opens
  // for its segments.
  return lookupAll<BufferLike>((*this)->getParentOfType<DeviceOp>(),
                               getBuffers());
}

SmallVector<LockOp> ObjectFifoPoolOp::getLockOps() {
  auto device = (*this)->getParentOfType<DeviceOp>();
  SmallVector<LockOp> locks = lookupAll<LockOp>(device, getLocks());
  for (ObjectFifoSegmentOp segment : getSegmentOps()) {
    for (std::optional<FlatSymbolRefAttr> name :
         {segment.getProduceLockAttr(), segment.getConsumeLockAttr()}) {
      if (name && *name) {
        if (auto lock = lookupNamedOp<LockOp>(device, name->getAttr())) {
          locks.push_back(lock);
        }
      }
    }
  }
  return locks;
}

StringRef ObjectFifoPoolOp::getBaseName() {
  StringRef name = getSymName();
  return name.consume_back("__pool") ? name : getSymName();
}

bool ObjectFifoPoolOp::canWalkWhole() {
  auto device = (*this)->getParentOfType<DeviceOp>();
  auto type = llvm::cast<MemRefType>(getElemType());
  return walksWholeDepth(
             getTileLike().isMemTile(), getDepth(),
             static_cast<int64_t>(device.getTargetModel().getMaxLockValue())) &&
         descriptorChain(device.getTargetModel(), getTileLike().getTileType(),
                         type.getNumElements(), type.getElementType())
                 .second == 1 &&
         !getContiguous() && getSegmentOps().size() == 1 && !getRepeatCount() &&
         !getBuffers() &&
         llvm::all_of(
             device.getOps<ObjectFifoDmaEndpointOp>(),
             [&](ObjectFifoDmaEndpointOp end) {
               auto dims = end.getDimensions();
               // A drain walking whole walks no dimensions; a fill's walk
               // fits one descriptor, which a chain would not.
               bool walks = dims && !dims->empty() &&
                            !(*dims)[0].getValue().empty();
               return end.getPool() != getSymName() ||
                      (!end.getDispatch() && !end.getOutOfOrder() &&
                       end.getReleaseStrategy() !=
                           ObjectFifoRelease::PushQueue &&
                       (!walks ||
                        (!end.drains() &&
                         !needsChain(device.getTargetModel(),
                                     getTileLike().getTileType(),
                                     (*dims)[0].getValue(),
                                     type.getElementType(),
                                     type.getNumElements()))));
             });
}

//===----------------------------------------------------------------------===//
// ObjectFifo endpoints
//===----------------------------------------------------------------------===//

namespace {

LogicalResult verifyEndpoint(Operation *op, ObjectFifoPoolOp pool,
                             std::optional<ArrayAttr> segments) {
  std::vector<ObjectFifoSegmentOp> all = pool.getSegmentOps();
  if (!segments) {
    if (all.size() > 1) {
      return op->emitOpError(
          "must list segments explicitly for a multi-segment pool");
    }
    return success();
  }
  if (segments->empty()) {
    return op->emitOpError("expects at least one segment");
  }

  int64_t previous = -1;
  for (auto name : segments->getAsRange<FlatSymbolRefAttr>()) {
    auto segment = SymbolTable::lookupNearestSymbolFrom<ObjectFifoSegmentOp>(
        pool, name.getAttr());
    if (!segment) {
      return op->emitOpError("references undefined segment '")
             << name.getValue() << "' in pool '" << pool.getSymName() << "'";
    }
    // The endpoint's memref is one run of the object, and `dimensions` pairs
    // with this list positionally. A reader's whole-object segment is any
    // reader's; the pieces after them keep their order.
    if (pool.hasReaderSegments() && segment.getOffset() == 0 &&
        static_cast<int64_t>(segment.getSize()) == pool.getObjectSize())
      continue;
    if (static_cast<int64_t>(segment.getOffset()) <= previous) {
      return op->emitOpError("segments must be named in increasing offset "
                             "order");
    }
    previous = segment.getOffset();
  }
  return success();
}

// The pool named `name` in `op`'s device. Only pools are compared: a generic
// symbol lookup asks every op of the device for its name through an interface,
// and endpoints, verifiers and passes look pools up often.
ObjectFifoPoolOp lookupPool(Operation *op, StringRef name) {
  auto device = op->getParentOfType<DeviceOp>();
  if (!device)
    return nullptr;
  for (auto pool : device.getOps<ObjectFifoPoolOp>())
    if (pool.getSymName() == name)
      return pool;
  return nullptr;
}

} // namespace

/// The subset of `pool`'s segments `selected` names. Omission selects the
/// pool's only segment.
static std::vector<ObjectFifoSegmentOp>
selectSegments(ObjectFifoPoolOp pool, std::optional<ArrayAttr> selected) {
  if (!pool) {
    return {};
  }
  std::vector<ObjectFifoSegmentOp> all = pool.getSegmentOps();
  if (!selected) {
    return all.empty() ? std::vector<ObjectFifoSegmentOp>{}
                       : std::vector<ObjectFifoSegmentOp>{all.front()};
  }
  std::vector<ObjectFifoSegmentOp> chosen;
  for (auto name : selected->getAsRange<FlatSymbolRefAttr>()) {
    if (auto segment =
            SymbolTable::lookupNearestSymbolFrom<ObjectFifoSegmentOp>(
                pool, name.getAttr())) {
      chosen.push_back(segment);
    }
  }
  return chosen;
}

TileLike ObjectFifoCoreEndpointOp::getTileLike() {
  return dyn_cast_or_null<TileLike>(getTile().getDefiningOp());
}

ObjectFifoPoolOp ObjectFifoCoreEndpointOp::getPoolOp() {
  return lookupPool(*this, getPool());
}

std::vector<ObjectFifoSegmentOp>
ObjectFifoCoreEndpointOp::getSelectedSegments() {
  return selectSegments(getPoolOp(), getSegments());
}

LogicalResult ObjectFifoCoreEndpointOp::verify() {
  if (!getTileLike())
    return emitOpError("tile operand is not an aie.tile or aie.logical_tile");
  ObjectFifoPoolOp pool = getPoolOp();
  if (!pool) {
    return emitOpError("references undefined pool '") << getPool() << "'";
  }
  if (failed(verifyEndpoint(*this, pool, getSegments()))) {
    return failure();
  }

  if (auto push = getCorePushAttr()) {
    if (drains())
      return emitOpError("core_push requires a filling core endpoint");
    if (pool.initialObjects())
      return emitOpError("core_push does not support initialized objects");
    // A pool several sending endpoints drain, each a segment, pushes one
    // descriptor of each a buffer: its tags grouped by buffer.
    if (push.getBdTags().empty() ||
        push.getBdTags().size() % static_cast<size_t>(pool.getDepth()))
      return emitOpError(
          "core_push requires the same number of BD tags per pool buffer");
    if (llvm::any_of(push.getBdTags(), [](int32_t tag) { return tag < 0; }))
      return emitOpError("core_push requires nonnegative BD tags");
  }

  if (int64_t parts = getNumParts(); parts != 1) {
    auto [offset, size] = getExtent();
    MemRefType elemType = pool.getElemType();
    if (parts < 1)
      return emitOpError("takes at least one part: parts = ") << parts;
    if (elemType.getRank() != 1 || !elemType.getLayout().isIdentity() ||
        elemType.getElementTypeBitWidth() % CHAR_BIT || size % parts)
      return emitOpError(drains() ? "drains" : "fills")
             << " its run of " << size << " elements in " << parts
             << " pieces, which needs a rank-1 run of whole bytes that the "
                "pieces divide";
    if (!getTargetModel(*this).hasProperty(AIETargetModel::UsesSemaphoreLocks))
      return emitOpError(drains() ? "drains" : "fills")
             << " in pieces, which only counting locks hold";
  }

  // The core sees one memref, so the segments it selects have to be a single
  // run of the object: readers' whole-object segments each are, and the
  // pieces after them must run on from one another.
  int64_t next = -1;
  bool readers = pool.hasReaderSegments();
  for (ObjectFifoSegmentOp segment : getSelectedSegments()) {
    if (readers && segment.getOffset() == 0 &&
        static_cast<int64_t>(segment.getSize()) == pool.getObjectSize())
      continue;
    if (next >= 0 && segment.getOffset() != next) {
      return emitOpError("a core endpoint's segments must be contiguous");
    }
    next = segment.getOffset() + segment.getSize();
  }
  return success();
}

std::pair<int64_t, int64_t> ObjectFifoCoreEndpointOp::getExtent() {
  std::vector<ObjectFifoSegmentOp> selected = getSelectedSegments();
  if (selected.empty()) {
    return {0, 0};
  }
  int64_t offset = selected.front().getOffset();
  int64_t end = selected.back().getOffset() + selected.back().getSize();
  return {offset, end - offset};
}

MemRefType ObjectFifoCoreEndpointOp::getAccessType() {
  MemRefType elemType = getPoolOp().getElemType();
  auto [offset, size] = getExtent();
  if (int64_t parts = getNumParts(); parts > 1) {
    return MemRefType::get({size / parts}, elemType.getElementType(),
                           MemRefLayoutAttrInterface{},
                           elemType.getMemorySpace());
  }
  if (offset == 0 && size == elemType.getNumElements()) {
    return elemType;
  }
  // A run is a plain memref of its own, as the fifo's ends declare it: a
  // leading one a view of the pool's buffer, any other a buffer aliasing it.
  return MemRefType::get({size}, elemType.getElementType(),
                         MemRefLayoutAttrInterface{}, elemType.getMemorySpace());
}

TileLike ObjectFifoDmaEndpointOp::getTileLike() {
  return dyn_cast_or_null<TileLike>(getTile().getDefiningOp());
}

ObjectFifoPoolOp ObjectFifoDmaEndpointOp::getPoolOp() {
  return lookupPool(*this, getPool());
}

std::vector<ObjectFifoSegmentOp>
ObjectFifoDmaEndpointOp::getSelectedSegments() {
  return selectSegments(getPoolOp(), getSegments());
}

int64_t ObjectFifoDmaEndpointOp::getNumDescriptors() {
  ObjectFifoPoolOp pool = getPoolOp();
  if (!pool)
    return 0;
  if (pool.getContiguous()) {
    // Taking k turns a pass, k descriptors walk the objects, each k apart.
    if (!walksStream()) {
      SmallVector<ObjectFifoDmaEndpointOp> ends = turnEndpoints(*this);
      if (ends.empty())
        return 1;
      ArrayRef<Attribute> turns = getTurnsAttr().getValue();
      SmallVector<std::pair<int64_t, int64_t>> counts;
      for (ObjectFifoDmaEndpointOp end : ends)
        counts.push_back(
            {llvm::count(turns, FlatSymbolRefAttr::get(end.getSymNameAttr())),
             end.getPoolOp().getContiguous() ? 0 : end.getNumDescriptors()});
      return llvm::count(turns, FlatSymbolRefAttr::get(getSymNameAttr())) *
             turnPasses(counts);
    }
    StreamWindow window;
    return succeeded(getStreamWindow(window)) ? window.outputs : 0;
  }
  int64_t perObject = 0;
  size_t segments = getSelectedSegments().size();
  for (size_t position = 0; position < segments; position++)
    perObject += getSegmentChain(position).size();
  return pool.getDepth() * perObject;
}

SmallVector<SegmentPiece>
ObjectFifoDmaEndpointOp::getSegmentChain(size_t position) {
  int64_t size = getSelectedSegments()[position].getSize();
  auto dims = getDimensions();
  BDDimLayoutArrayAttr walk =
      dims && position < dims->size() ? (*dims)[position] : nullptr;
  SmallVector<SegmentPiece> whole{{0, size, walk}};
  const AIETargetModel &target = getTargetModel(*this);
  AIETileType tileType = getTileLike().getTileType();
  auto type = llvm::dyn_cast<MemRefType>(getPoolOp().getElemType());
  if (!type)
    return whole;
  if (walk && !walk.getValue().empty()) {
    // Padding keeps the walk's rank, so its dimensions stay as written.
    auto pads = getPadDimensions();
    if (pads && position < pads->size() &&
        !(*pads)[position].getValue().empty())
      return whole;
    auto chain = walkChain(target, tileType, walk.getValue(),
                           type.getElementType(), size);
    if (!chain || chain->offsets.empty())
      return whole;
    auto &[offsets, inner, why] = *chain;
    int64_t elements = 1;
    for (BDDimLayoutAttr dim : inner)
      elements *= dim.getSize();
    // A piece walking in order is a linear transfer of its elements.
    auto innerAttr = isContiguousBDTransfer(inner)
                         ? BDDimLayoutArrayAttr()
                         : BDDimLayoutArrayAttr::get(getContext(), inner);
    if (offsets.size() == 1)
      return {{0, size, innerAttr}};
    if (getUnchainedReason(position))
      return whole;
    SmallVector<SegmentPiece> pieces;
    for (int64_t offset : offsets)
      pieces.push_back({offset, elements, innerAttr});
    return pieces;
  }
  auto [piece, count] =
      descriptorChain(target, tileType, size, type.getElementType());
  if (count == 1 || getUnchainedReason(position))
    return whole;
  SmallVector<SegmentPiece> pieces;
  for (int64_t k = 0; k < count; k++)
    pieces.push_back({k * piece, std::min(piece, size - k * piece), nullptr});
  return pieces;
}

std::optional<StringRef>
ObjectFifoDmaEndpointOp::getUnchainedReason(size_t position) {
  ObjectFifoPoolOp pool = getPoolOp();
  auto pads = getPadDimensions();
  // A binary lock has no release that leaves it as it is.
  if (!getTargetModel(*this).hasProperty(AIETargetModel::UsesSemaphoreLocks))
    return StringRef("its tile's locks are binary");
  if (pool.getContiguous())
    return StringRef("its pool lays its objects out in one buffer");
  if (pads && position < pads->size() && !(*pads)[position].getValue().empty())
    return StringRef("it pads the segment");
  if (getOutOfOrder())
    return StringRef("it tags each buffer out of order");
  if (getTurns() && !getTurns()->empty())
    return StringRef("it takes turns on its channel with other ends");
  if (getReleaseStrategy() == ObjectFifoRelease::PushQueue)
    return StringRef("its core pushes one task per object (push_queue)");
  // The packets of a route's other sources can come between a chain's.
  if (drains())
    for (RouteOp route :
         (*this)->getParentOfType<DeviceOp>().getOps<RouteOp>())
      if (route.isFanIn() && route.namesAsSource(getSymName()))
        return StringRef("it is one of several sources of a packet route");
  return std::nullopt;
}

bool ObjectFifoDmaEndpointOp::walksStream() {
  ObjectFifoPoolOp pool = getPoolOp();
  auto dims = getDimensions();
  return pool && pool.getContiguous() && drains() && dims && !dims->empty() &&
         !(*dims)[0].getValue().empty();
}

LogicalResult ObjectFifoDmaEndpointOp::getStreamWindow(StreamWindow &window) {
  auto dims = getDimensions();
  if (!dims || dims->empty())
    return emitOpError("walks no stream: it has no dimensions");
  ArrayRef<BDPadLayoutAttr> pads;
  if (auto padding = getPadDimensions(); padding && !padding->empty())
    pads = (*padding)[0].getValue();
  return inferStreamWindow((*dims)[0].getValue(), pads,
                           getPoolOp().getObjectSize(),
                           [&] { return emitOpError(); }, window);
}

int64_t ObjectFifoDmaEndpointOp::getRepeat() {
  ObjectFifoPoolOp pool = getPoolOp();
  // The filling end covers the batch in one acquire instead.
  return pool && drains() ? pool.getRepeatCount().value_or(1) : 1;
}

bool ObjectFifoDmaEndpointOp::repeatsInHardware() {
  return getRepeat() > 1 &&
         (getReleaseStrategy() == ObjectFifoRelease::PushQueue ||
          (getNumDescriptors() == 1 && !getIterCount()));
}

int64_t ObjectFifoDmaEndpointOp::getDispatchPasses() {
  ObjectFifoPoolOp pool = getPoolOp();
  std::optional<ArrayAttr> turns = getDispatch();
  if (!pool || !turns || turns->empty())
    return 1;
  int64_t depth = std::max<int64_t>(pool.getDepth(), 1);
  return std::lcm(depth, static_cast<int64_t>(turns->size())) / depth;
}

SmallVector<ObjectFifoDmaEndpointOp>
xilinx::AIE::turnEndpoints(ObjectFifoDmaEndpointOp endpoint) {
  SmallVector<ObjectFifoDmaEndpointOp> ends;
  if (std::optional<ArrayAttr> turns = endpoint.getTurns())
    for (auto name : turns->getAsRange<FlatSymbolRefAttr>())
      if (auto end =
              SymbolTable::lookupNearestSymbolFrom<ObjectFifoDmaEndpointOp>(
                  endpoint, name);
          end && !llvm::is_contained(ends, end))
        ends.push_back(end);
  return ends;
}

int64_t xilinx::AIE::turnPasses(ArrayRef<std::pair<int64_t, int64_t>> ends) {
  int64_t passes = 1;
  for (auto [appearances, count] : ends)
    if (count > 0)
      passes = std::lcm(passes, count / std::gcd(count, appearances));
  return passes;
}

int64_t ObjectFifoDmaEndpointOp::getNumBDs() {
  SmallVector<ObjectFifoDmaEndpointOp> ends = turnEndpoints(*this);
  if (ends.empty())
    return getNumDescriptors() * (repeatsInHardware() ? 1 : getRepeat()) *
           getDispatchPasses();
  if (ends.front() != *this)
    return 0;
  ArrayRef<Attribute> turns = getTurnsAttr().getValue();
  SmallVector<std::pair<int64_t, int64_t>> counts;
  for (ObjectFifoDmaEndpointOp end : ends)
    counts.push_back(
        {llvm::count(turns, FlatSymbolRefAttr::get(end.getSymNameAttr())),
         end.getPoolOp().getContiguous() ? 0 : end.getNumDescriptors()});
  return turnPasses(counts) * static_cast<int64_t>(turns.size());
}

DMAChannelDir ObjectFifoDmaEndpointOp::getRouteDirection() {
  return drains() ? DMAChannelDir::MM2S : DMAChannelDir::S2MM;
}

WireBundle ObjectFifoDmaEndpointOp::getRouteBundle() { return WireBundle::DMA; }

std::optional<int> ObjectFifoDmaEndpointOp::getRouteChannel() {
  return getChannelIndex();
}

void ObjectFifoDmaEndpointOp::setRouteChannel(int channel) {
  setChannelIndex(channel);
}

LogicalResult ObjectFifoDmaEndpointOp::verify() {
  if (!getTileLike())
    return emitOpError("tile operand is not an aie.tile or aie.logical_tile");
  ObjectFifoPoolOp pool = getPoolOp();
  if (!pool) {
    return emitOpError("references undefined pool '") << getPool() << "'";
  }

  if (failed(verifyEndpoint(*this, pool, getSegments()))) {
    return failure();
  }
  if (failed(verifyAssignedPacket(*this, getPacketAttr()))) {
    return failure();
  }

  if (getReleaseStrategy() == ObjectFifoRelease::PushQueue) {
    if (!drains() || !getTileLike().isCoreTile() ||
        getTargetModel(*this).getDmaTaskQueueDepth() == 0)
      return emitOpError("push_queue requires a sending DMA on a core tile "
                         "with core-issued task support");
    if (pool.initialObjects())
      return emitOpError("push_queue does not support initialized objects");
    if (getRepeat() - 1 > getTargetModel(*this).getMaxRepeatCount())
      return emitOpError(
          "push_queue repeat_count exceeds the hardware task limit");
    if (getOutOfOrder() && getRepeat() > 1)
      return emitOpError(
          "push_queue cannot repeat out-of-order packets: "
          "each repetition may need a different destination BD ID");
  }

  if (std::optional<ArrayAttr> turns = getDispatch()) {
    if (!drains())
      return emitOpError("only a draining endpoint can dispatch");
    if (turns->empty())
      return emitOpError("dispatch names no destination");
    if (getPacketAttr())
      return emitOpError("a dispatching endpoint carries a header per turn in "
                         "`dispatchPackets`, not one `packet`");
    if (pool.getRepeatCount().value_or(1) > 1)
      return emitOpError("cannot dispatch a pool that repeats its objects");
    if (std::optional<int32_t> iterCount = getIterCount();
        iterCount && *iterCount % std::max<int64_t>(getDispatchPasses(), 1))
      return emitOpError("iterCount ")
             << *iterCount << " is not a whole number of dispatch rounds ("
             << getDispatchPasses() << " passes over the pool)";
  }
  if (std::optional<ArrayAttr> headers = getDispatchPackets()) {
    std::optional<ArrayAttr> turns = getDispatch();
    if (!turns || turns->size() != headers->size())
      return emitOpError("dispatchPackets needs one header per dispatch turn");
    for (auto header : headers->getAsRange<PacketInfoAttr>())
      if (failed(verifyAssignedPacket(*this, header, "dispatchPackets")))
        return failure();
  }
  if (std::optional<ArrayAttr> turns = getTurns()) {
    if (!llvm::is_contained(*turns, FlatSymbolRefAttr::get(getSymNameAttr())))
      return emitOpError("takes no turn of its own in `turns`");
    for (auto name : turns->getAsRange<FlatSymbolRefAttr>())
      if (!SymbolTable::lookupNearestSymbolFrom<ObjectFifoDmaEndpointOp>(*this,
                                                                         name))
        return emitOpError("turns names ")
               << name << ", which is no objectfifo.dma_endpoint";
    if (getDispatch() || getPacketAttr() || getIterCount() || getRepeat() > 1)
      return emitOpError("taking turns on a channel, it cannot also dispatch, "
                         "carry a header, stop after iterCount or repeat");
    for (ObjectFifoDmaEndpointOp end : turnEndpoints(*this))
      if (end.getTile() != getTile() || end.getRole() != getRole() ||
          end.getTurnsAttr() != getTurnsAttr() ||
          end.getChannelIndexAttr() != getChannelIndexAttr())
        return emitOpError("takes turns with ")
               << end.getSymNameAttr()
               << ", which is not on this tile and channel with the same turns";
    if (pool.getContiguous() && !walksStream() &&
        pool.getDepth() % getNumDescriptors())
      return emitOpError("walks a contiguous pool of ")
             << pool.getDepth() << " objects in " << getNumDescriptors()
             << " turns a pass, which do not divide them";
  }

  std::optional<ArrayAttr> segmentNames = getSegments();
  size_t selectedCount = segmentNames ? segmentNames->size() : 1;
  auto dimensions = getDimensions();
  if (dimensions && dimensions->size() != selectedCount) {
    return emitOpError("dimensions has ")
           << dimensions->size() << " entries for " << selectedCount
           << " selected segments";
  }
  auto padding = getPadDimensions();
  if (padding && padding->size() != selectedCount) {
    return emitOpError("padDimensions has ")
           << padding->size() << " entries for " << selectedCount
           << " selected segments";
  }
  if (padding && !drains()) {
    return emitOpError("padDimensions is only valid on a draining endpoint");
  }
  if (getPadValue() != 0 &&
      (!padding || llvm::none_of(*padding, [](BDPadLayoutArrayAttr entry) {
        return !entry.empty();
      }))) {
    return emitOpError("nonzero padValue requires a non-empty padDimensions "
                       "entry");
  }

  // A walk over the stream reads across the pool's objects, outputs apart.
  StreamWindow window;
  if (walksStream())
    return getStreamWindow(window);

  std::vector<ObjectFifoSegmentOp> selected = getSelectedSegments();
  for (size_t position = 0; position < selectedCount; ++position) {
    BDDimLayoutArrayAttr dims =
        dimensions ? (*dimensions)[position] : BDDimLayoutArrayAttr();
    BDPadLayoutArrayAttr pads =
        padding ? (*padding)[position] : BDPadLayoutArrayAttr();
    if (pads && !pads.empty() && (!dims || dims.empty())) {
      return emitOpError("padDimensions entry ")
             << position << " requires dimensions for the same segment";
    }
    if (dims && pads && !pads.empty() && dims.size() != pads.size()) {
      return emitOpError("dimensions and padDimensions entry ")
             << position << " have different ranks";
    }
    if (dims && !dims.empty() &&
        walkReach(getTargetModel(*this), getTileLike().getTileType(),
                  dims.getValue(), selected[position].getSize()) >=
            selected[position].getSize()) {
      return emitOpError("dimensions entry ")
             << position << " exceeds selected segment '"
             << selected[position].getSymName() << "' of size "
             << selected[position].getSize();
    }
    auto type = llvm::dyn_cast<MemRefType>(pool.getElemType());
    if (!type)
      continue;
    const AIETargetModel &target = getTargetModel(*this);
    AIETileType tileType = getTileLike().getTileType();
    SmallVector<SegmentPiece> pieces = getSegmentChain(position);
    if (dims && !dims.empty()) {
      auto chain =
          walkChain(target, tileType, dims.getValue(), type.getElementType(),
                    selected[position].getSize());
      // A chain moves only what its pieces walk; one descriptor moves its
      // length, its outermost dimension running on.
      if (pieces.size() > 1 &&
          failed(verifyWalkCovers([&] { return emitOpError(); },
                                  getFifoName().value_or(getSymName()),
                                  dims.getValue(), /*padded=*/false,
                                  selected[position].getSize())))
        return failure();
      if (chain && chain->offsets.empty())
        return emitOpError("walks selected segment '")
               << selected[position].getSymName() << "' in "
               << dims.getValue().size()
               << " dimensions, which no chain of buffer descriptors on its "
                  "tile walks: "
               << chain->why;
      // Moved whole where one descriptor cannot walk it.
      if (chain && pieces.size() == 1 && pieces.front().dimensions == dims)
        return emitOpError("walks selected segment '")
               << selected[position].getSymName() << "' in "
               << dims.getValue().size()
               << " dimensions, more than one buffer descriptor on its tile "
                  "walks, in one descriptor: "
               << *getUnchainedReason(position);
      continue;
    }
    if (descriptorChain(target, tileType, selected[position].getSize(),
                        type.getElementType())
                .second > 1 &&
        pieces.size() == 1)
      return emitOpError("moves selected segment '")
             << selected[position].getSymName() << "' of "
             << selected[position].getSize()
             << " elements, past one buffer descriptor's length on its "
                "tile, in one descriptor: "
             << *getUnchainedReason(position);
  }
  return success();
}

TileLike RouteEndpointOp::getTileLike() {
  return dyn_cast_or_null<TileLike>(getTile().getDefiningOp());
}

DMAChannelDir RouteEndpointOp::getRouteDirection() {
  // A flow runs from its source, so an end named there sends and every other
  // end receives.
  auto device = getOperation()->getParentOfType<DeviceOp>();
  StringRef name = getSymName();
  bool named = false;
  for (auto flow : device.getOps<RouteOp>()) {
    if (flow.namesAsSource(name)) {
      return DMAChannelDir::MM2S;
    }
    named |= flow.namesAsDestination(name);
  }
  assert(named && "endpoint is named by no flow, so it has no direction to "
                  "read; --aie-objectfifo-verify rejects this");
  (void)named;
  return DMAChannelDir::S2MM;
}

WireBundle RouteEndpointOp::getRouteBundle() { return getBundle(); }

std::optional<int> RouteEndpointOp::getRouteChannel() {
  return getChannelIndex();
}

void RouteEndpointOp::setRouteChannel(int channel) { setChannelIndex(channel); }

// consumed_by sits on a shim input (MM2S) and each of its proofs names a shim
// output (S2MM), the `outputs` kind of op that `namesShimOutput` recognises. A
// route end's direction is its flows', which allocation removes, so there only
// the shim is checked.
static LogicalResult
verifyConsumedBy(Operation *op, ArrayAttr proofs, bool shimInput,
                 StringRef outputs,
                 function_ref<bool(FlatSymbolRefAttr)> namesShimOutput) {
  if (!shimInput)
    return op->emitOpError("consumed_by belongs on a shim input (MM2S)");
  for (auto proof : proofs.getAsRange<ConsumedByAttr>())
    if (!namesShimOutput(proof.getOutput()))
      return op->emitOpError("consumed_by output ")
             << proof.getOutput() << " names no shim output (S2MM " << outputs
             << ")";
  return success();
}

LogicalResult RouteEndpointOp::verify() {
  TileLike tile = getTileLike();
  if (!tile) {
    return emitOpError("tile operand is not an aie.tile or aie.logical_tile");
  }
  if (failed(verifyAssignedPacket(*this, getPacketAttr()))) {
    return failure();
  }
  // getRouteDirection() reads this end's direction off the flows naming it, so
  // they must all name it on the same side. Packet flows can share the channel;
  // a circuit owns it.
  StringRef name = getSymName();
  SmallVector<RouteOp> sources, dests;
  for (auto flow : (*this)->getParentOfType<DeviceOp>().getOps<RouteOp>()) {
    if (flow.namesAsSource(name))
      sources.push_back(flow);
    if (flow.namesAsDestination(name))
      dests.push_back(flow);
  }
  if (!sources.empty() && !dests.empty()) {
    return emitOpError("is named as both a source and a destination, so its "
                       "direction is ambiguous");
  }
  ArrayRef<RouteOp> sharers = sources.empty() ? dests : sources;
  if (sharers.size() > 1) {
    if (llvm::any_of(sharers, [](RouteOp flow) { return !flow.getPacket(); }))
      return emitOpError("drives one channel, which a circuit flow owns, but "
                         "it is named ")
             << sharers.size() << " times";
    llvm::SmallDenseSet<int> ids;
    for (RouteOp flow : sources) {
      std::optional<uint16_t> id = flow.getPacketAttr().getPktId();
      if (!id)
        return emitOpError("sends several packet flows, so each must pin its "
                           "pkt_id for the BDs to state it");
      if (!ids.insert(*id).second)
        return emitOpError("sends several packet flows, two of which pin the "
                           "same pkt_id ")
               << static_cast<int>(*id) << "; each needs its own";
    }
    // The port keeps or drops every header it receives.
    if (llvm::any_of(dests, [&](RouteOp flow) {
          return flow.getKeepPktHeader() != dests[0].getKeepPktHeader();
        }))
      return emitOpError("receives several packet flows, so they must agree "
                         "on keep_pkt_header");
  }
  if (ArrayAttr proofs = getConsumedByAttr()) {
    auto device = (*this)->getParentOfType<DeviceOp>();
    if (failed(verifyConsumedBy(
            *this, proofs, tile.isShimTile(),
            "aie.route_endpoint or aie.shim_dma_allocation",
            [&](FlatSymbolRefAttr symbol) {
              Operation *output = device.lookupSymbol(symbol.getAttr());
              if (auto alloc = dyn_cast_or_null<ShimDMAAllocationOp>(output))
                return alloc.getChannelDir() == DMAChannelDir::S2MM;
              auto end = dyn_cast_or_null<RouteEndpointOp>(output);
              return end && end.getTileLike().isShimTile();
            })))
      return failure();
  }
  switch (getBundle()) {
  case WireBundle::DMA:
    // The runtime drives a shim's DMA, and a DMA program or the runtime
    // sequence any other tile's; either names this op for the channel.
    return success();
  case WireBundle::PLIO:
    if (!tile.isShimTile()) {
      return emitOpError("a PLIO end is on a shim");
    }
    return success();
  case WireBundle::Core:
    return success();
  default:
    return emitOpError("bundle must be DMA, PLIO or Core");
  }
}

//===----------------------------------------------------------------------===//
// RouteOp
//===----------------------------------------------------------------------===//

// A route's sources print bare when there is one, bracketed when there are
// several; both forms parse.
static ParseResult parseRouteSources(OpAsmParser &parser, ArrayAttr &sources) {
  SmallVector<Attribute> names;
  auto parseOne = [&]() -> ParseResult {
    FlatSymbolRefAttr name;
    if (parser.parseAttribute(name))
      return failure();
    names.push_back(name);
    return success();
  };
  if (succeeded(parser.parseOptionalLSquare())) {
    if (failed(parser.parseOptionalRSquare()) &&
        (parser.parseCommaSeparatedList(parseOne) || parser.parseRSquare()))
      return failure();
  } else if (parseOne()) {
    return failure();
  }
  sources = parser.getBuilder().getArrayAttr(names);
  return success();
}

static void printRouteSources(OpAsmPrinter &p, Operation *, ArrayAttr sources) {
  if (sources.size() == 1) {
    p.printAttribute(sources[0]);
    return;
  }
  p << '[';
  llvm::interleaveComma(sources, p,
                        [&](Attribute name) { p.printAttribute(name); });
  p << ']';
}

LogicalResult RouteOp::verify() {
  if (getSources().empty()) {
    return emitOpError("expects at least one source");
  }
  if (getDestinations().empty()) {
    return emitOpError("expects at least one destination");
  }

  if (getKeepPktHeader() && !getPacket()) {
    return emitOpError("keep_pkt_header is only meaningful on a packet flow");
  }

  auto device = (*this)->getParentOfType<DeviceOp>();
  auto lookup = [&](StringRef name) {
    return dyn_cast_or_null<RouteEndpoint>(SymbolTable::lookupNearestSymbolFrom(
        device, StringAttr::get(getContext(), name)));
  };

  llvm::SmallDenseSet<StringRef> seen;
  for (StringRef source : getSourceNames()) {
    if (!lookup(source)) {
      return emitOpError("source '") << source << "' is not an endpoint";
    }
    if (!seen.insert(source).second) {
      return emitOpError("names '@") << source << "' as a source twice";
    }
  }
  for (StringRef destination : getDestinationNames()) {
    if (!lookup(destination)) {
      return emitOpError("destination '")
             << destination << "' is not an endpoint";
    }
    if (!seen.insert(destination).second) {
      return emitOpError("names '@")
             << destination
             << "' more than once; an end is a source or a "
                "destination, and only one of each";
    }
  }

  // A circuit joins one slave port to its master ports, so only packets can
  // share a destination channel between sources.
  if (isFanIn() && !getPacket()) {
    return emitOpError("has several sources, so it needs a `packet` header; "
                       "a circuit cannot merge streams");
  }
  return success();
}

BDDimLayoutArrayAttr
ObjectFifoCreateOp::getDimensionsFromStream(Value consumerTile) {
  int dimsIndex = 0;
  for (auto cons : getConsumerTiles()) {
    if (cons == consumerTile)
      break;
    dimsIndex++;
  }
  return getDimensionsFromStreamPerConsumer()[dimsIndex];
}

ParseResult xilinx::AIE::parseObjectFifoProducerTile(
    OpAsmParser &parser, OpAsmParser::UnresolvedOperand &operand,
    BDDimLayoutArrayAttr &dimensions) {
  std::vector<BDDimLayoutAttr> emptyDims = {};
  if (parser.parseOperand(operand))
    return failure();
  if (succeeded(parser.parseOptionalKeyword("dimensionsToStream"))) {
    if (parser.parseCustomAttributeWithFallback<BDDimLayoutArrayAttr>(
            dimensions)) {
      return failure();
    }
  } else {
    dimensions =
        BDDimLayoutArrayAttr::get(parser.getContext(), ArrayRef(emptyDims));
  }
  return success();
}

void xilinx::AIE::printObjectFifoProducerTile(OpAsmPrinter &printer,
                                              Operation *op, Value operand,
                                              BDDimLayoutArrayAttr dimensions) {
  printer << operand;
  if (!dimensions.empty()) {
    printer << " dimensionsToStream ";
    printer.printStrippedAttrOrType(dimensions);
  }
}

ParseResult xilinx::AIE::parseDMAStartChannel(OpAsmParser &parser,
                                              Attribute &channel) {
  StringAttr name;
  if (succeeded(parser.parseOptionalSymbolName(name))) {
    channel = FlatSymbolRefAttr::get(name);
    return success();
  }
  int32_t index;
  if (parser.parseInteger(index))
    return failure();
  channel = parser.getBuilder().getI32IntegerAttr(index);
  return success();
}

LogicalResult xilinx::AIE::verifyDMAChannelsResolved(DeviceOp device) {
  bool resolved = true;
  device.walkOutsideRuntimeSequences<DMAStartOp>([&](DMAStartOp start) {
    if (FlatSymbolRefAttr endpoint = start.getEndpoint()) {
      start.emitOpError() << "names route endpoint " << endpoint
                          << " in place of a channel index; run "
                             "--aie-objectfifo-allocate to assign one";
      resolved = false;
    }
  });
  return success(resolved);
}

void xilinx::AIE::printDMAStartChannel(OpAsmPrinter &printer, Operation *op,
                                       Attribute channel) {
  if (auto index = dyn_cast<IntegerAttr>(channel))
    printer << index.getInt();
  else
    printer.printAttributeWithoutType(channel);
}

ParseResult
xilinx::AIE::parseObjectFifoAcquireObjects(OpAsmParser &parser,
                                           ObjectFifoPortAttr &port,
                                           SmallVectorImpl<Type> &objects) {
  if (parser.parseLParen())
    return failure();

  StringRef portName;
  SMLoc portLoc = parser.getCurrentLocation();
  if (succeeded(parser.parseOptionalKeyword(&portName))) {
    std::optional<ObjectFifoPort> parsed = symbolizeObjectFifoPort(portName);
    if (!parsed)
      return parser.emitError(portLoc, "invalid objectFifo port: ") << portName;
    port = ObjectFifoPortAttr::get(parser.getContext(), *parsed);
    if (parser.parseComma())
      return failure();
  }

  int64_t count;
  SMLoc countLoc = parser.getCurrentLocation();
  if (parser.parseInteger(count) || parser.parseRParen() ||
      parser.parseColon() || parser.parseTypeList(objects))
    return failure();

  if (count != static_cast<int64_t>(objects.size()))
    return parser.emitError(countLoc, "acquires ")
           << count << " objects but names " << objects.size() << " of them";
  return success();
}

void xilinx::AIE::printObjectFifoAcquireObjects(OpAsmPrinter &printer,
                                                Operation *op,
                                                ObjectFifoPortAttr port,
                                                TypeRange objects) {
  printer << "(";
  if (port)
    printer << stringifyObjectFifoPort(port.getValue()) << ", ";
  printer << objects.size() << ") : ";
  llvm::interleaveComma(objects, printer);
}

ParseResult xilinx::AIE::parseObjectFifoReleaseCount(OpAsmParser &parser,
                                                     ObjectFifoPortAttr &port,
                                                     IntegerAttr &size) {
  if (parser.parseLParen())
    return failure();

  StringRef portName;
  SMLoc portLoc = parser.getCurrentLocation();
  if (succeeded(parser.parseOptionalKeyword(&portName))) {
    std::optional<ObjectFifoPort> parsed = symbolizeObjectFifoPort(portName);
    if (!parsed)
      return parser.emitError(portLoc, "invalid objectFifo port: ") << portName;
    port = ObjectFifoPortAttr::get(parser.getContext(), *parsed);
    if (parser.parseComma())
      return failure();
  }

  int64_t count;
  if (parser.parseInteger(count) || parser.parseRParen())
    return failure();
  size = parser.getBuilder().getI32IntegerAttr(count);
  return success();
}

void xilinx::AIE::printObjectFifoReleaseCount(OpAsmPrinter &printer,
                                              Operation *op,
                                              ObjectFifoPortAttr port,
                                              IntegerAttr size) {
  printer << "(";
  if (port)
    printer << stringifyObjectFifoPort(port.getValue()) << ", ";
  printer << size.getInt() << ")";
}

ParseResult xilinx::AIE::parseObjectFifoConsumerTiles(
    OpAsmParser &parser, SmallVectorImpl<OpAsmParser::UnresolvedOperand> &tiles,
    BDDimLayoutArrayArrayAttr &dimensions) {
  // parseCommaSeparatedList doesn't handle the missing case for "none",
  // so we handle it custom here.
  std::vector<BDDimLayoutArrayAttr> tileDims = {};

  auto parseOneOperand = [&]() -> ParseResult {
    if (parser.parseOperand(tiles.emplace_back(), true)) {
      return failure();
    }
    // By default, create empty dimensions array for each consumer; this way,
    // we can be certain to have as many entries in the dimensions array as
    // there are customer
    BDDimLayoutArrayAttr dimAttr =
        BDDimLayoutArrayAttr::get(parser.getContext(), {});

    if (succeeded(parser.parseOptionalKeyword("dimensionsFromStream"))) {
      // If specified, parse actual data layout transform dimensions
      if (parser.parseCustomAttributeWithFallback<BDDimLayoutArrayAttr>(
              dimAttr)) {
        return failure();
      }
    }
    tileDims.emplace_back(dimAttr);
    return success();
  };

  if (parser.parseCommaSeparatedList(AsmParser::Delimiter::None,
                                     parseOneOperand, " in operand list"))
    return failure();

  dimensions = BDDimLayoutArrayArrayAttr::get(parser.getContext(), tileDims);
  return success();
}

void xilinx::AIE::printObjectFifoConsumerTiles(
    OpAsmPrinter &printer, Operation *op, OperandRange tiles,
    BDDimLayoutArrayArrayAttr dimsPerTileAttr) {
  size_t tileIdx = 0;
  for (auto tile : tiles) {
    printer << tile;
    if (dimsPerTileAttr && tileIdx < dimsPerTileAttr.size() &&
        dimsPerTileAttr[tileIdx] && !dimsPerTileAttr[tileIdx].empty()) {
      printer << " dimensionsFromStream ";
      printer.printStrippedAttrOrType(dimsPerTileAttr[tileIdx]);
    }
    if (tileIdx < tiles.size() - 1) {
      printer << ", ";
    }
    tileIdx++;
  }
}

static void printObjectFifoConsumerElemType(OpAsmPrinter &p,
                                            ObjectFifoCreateOp op,
                                            TypeAttr consumerElemType) {
  if (consumerElemType)
    p << " -> " << consumerElemType;
}

ParseResult xilinx::AIE::parseFlowVias(
    OpAsmParser &parser, SmallVectorImpl<OpAsmParser::UnresolvedOperand> &vias,
    DenseI32ArrayAttr &ingressBundles, DenseI32ArrayAttr &ingressChannels,
    DenseI32ArrayAttr &egressBundles, DenseI32ArrayAttr &egressChannels) {
  SmallVector<int32_t> inBundles, inChannels, egBundles, egChannels;
  auto parseBundle = [&](SmallVectorImpl<int32_t> &out) -> ParseResult {
    StringRef kw;
    if (parser.parseKeyword(&kw)) {
      return failure();
    }
    auto bundle = symbolizeWireBundle(kw);
    if (!bundle) {
      return parser.emitError(parser.getCurrentLocation(),
                              "invalid wire bundle '" + kw + "'");
    }
    out.push_back(static_cast<int32_t>(*bundle));
    return success();
  };
  // via ( %tile : <ingress bundle> : <ch> -> <egress bundle> : <ch>, ... )
  if (succeeded(parser.parseOptionalKeyword("via"))) {
    auto parseOne = [&]() -> ParseResult {
      int32_t inChan, egChan;
      if (parser.parseOperand(vias.emplace_back()) || parser.parseColon() ||
          parseBundle(inBundles) || parser.parseColon() ||
          parser.parseInteger(inChan) || parser.parseArrow() ||
          parseBundle(egBundles) || parser.parseColon() ||
          parser.parseInteger(egChan)) {
        return failure();
      }
      inChannels.push_back(inChan);
      egChannels.push_back(egChan);
      return success();
    };
    if (parser.parseCommaSeparatedList(AsmParser::Delimiter::Paren, parseOne)) {
      return failure();
    }
  }
  if (!vias.empty()) {
    MLIRContext *ctx = parser.getContext();
    ingressBundles = DenseI32ArrayAttr::get(ctx, inBundles);
    ingressChannels = DenseI32ArrayAttr::get(ctx, inChannels);
    egressBundles = DenseI32ArrayAttr::get(ctx, egBundles);
    egressChannels = DenseI32ArrayAttr::get(ctx, egChannels);
  }
  return success();
}

void xilinx::AIE::printFlowVias(OpAsmPrinter &printer, Operation *op,
                                OperandRange vias,
                                DenseI32ArrayAttr ingressBundles,
                                DenseI32ArrayAttr ingressChannels,
                                DenseI32ArrayAttr egressBundles,
                                DenseI32ArrayAttr egressChannels) {
  if (vias.empty()) {
    return;
  }
  printer << "via (";
  for (size_t i = 0; i < vias.size(); i++) {
    if (i) {
      printer << ", ";
    }
    printer << vias[i] << " : "
            << stringifyWireBundle(static_cast<WireBundle>(ingressBundles[i]))
            << " : " << ingressChannels[i] << " -> "
            << stringifyWireBundle(static_cast<WireBundle>(egressBundles[i]))
            << " : " << egressChannels[i];
  }
  printer << ")";
}

static ParseResult parseObjectFifoConsumerElemType(OpAsmParser &parser,
                                                   TypeAttr &consumerElemType) {
  if (failed(parser.parseOptionalArrow()))
    return success(); // no consumer type
  Type type;
  if (parser.parseType(type))
    return failure();
  consumerElemType = TypeAttr::get(type);
  return success();
}

static void printObjectFifoInitValues(OpAsmPrinter &p, ObjectFifoCreateOp op,
                                      Attribute numElem, TypeAttr type,
                                      Attribute initValues) {
  if (op.getInitValues()) {
    p << "= [";
    // `numElem` may be an IntegerAttr (scalar depth) or an ArrayAttr of
    // per-endpoint depths; initValues populates the producer side, which
    // is the first entry of the ArrayAttr.
    int depth;
    if (isa<ArrayAttr>(numElem)) {
      depth =
          llvm::cast<mlir::IntegerAttr>(llvm::cast<mlir::ArrayAttr>(numElem)[0])
              .getInt();
    } else {
      depth = llvm::cast<mlir::IntegerAttr>(numElem).getInt();
    }
    for (int i = 0; i < depth; i++) {
      p.printStrippedAttrOrType(llvm::cast<mlir::ArrayAttr>(initValues)[i]);
      if (i < depth - 1) {
        p << ", ";
      }
    }
    p << "]";
  }
}

static ParseResult parseObjectFifoInitValues(OpAsmParser &parser,
                                             Attribute numElem, TypeAttr type,
                                             Attribute &initValues) {
  int depth;
  if (isa<ArrayAttr>(numElem)) {
    depth =
        llvm::cast<mlir::IntegerAttr>(llvm::cast<mlir::ArrayAttr>(numElem)[0])
            .getInt();
  } else {
    depth = llvm::cast<mlir::IntegerAttr>(numElem).getInt();
  }
  auto objfifoType = llvm::cast<AIEObjectFifoType>(type.getValue());
  auto memrefType = llvm::cast<MemRefType>(objfifoType.getElementType());

  if (!memrefType.hasStaticShape())
    return parser.emitError(parser.getNameLoc())
           << "type should be static shaped memref, but got " << memrefType;

  if (parser.parseOptionalEqual())
    return success();

  Type tensorType = mlir::memref::getTensorTypeFromMemRefType(memrefType);
  if (parser.parseAttribute(initValues, tensorType))
    return failure();
  for (int i = 0; i < depth; i++) {
    auto initialValues = llvm::dyn_cast<mlir::ArrayAttr>(initValues);
    if ((int)initialValues.size() != depth)
      return parser.emitError(parser.getNameLoc())
             << "initial values should initialize all objects";
    if (!llvm::isa<ElementsAttr>(initialValues[i]))
      return parser.emitError(parser.getNameLoc())
             << "initial value should be an elements attribute";
  }

  return success();
}

//===----------------------------------------------------------------------===//
// ObjectFifoCreateOp DMA decision
//===----------------------------------------------------------------------===//

std::optional<ObjectFifoLinkOp> ObjectFifoCreateOp::getLink() {
  auto self = FlatSymbolRefAttr::get(getSymNameAttr());
  for (ObjectFifoLinkOp link :
       (*this)->getParentOfType<DeviceOp>().getOps<ObjectFifoLinkOp>())
    if (llvm::is_contained(link.getFifoIns(), self) ||
        llvm::is_contained(link.getFifoOuts(), self))
      return link;
  return std::nullopt;
}

std::optional<ObjectFifoAllocateOp> ObjectFifoCreateOp::getAllocate() {
  for (ObjectFifoAllocateOp alloc :
       (*this)->getParentOfType<DeviceOp>().getOps<ObjectFifoAllocateOp>())
    if (alloc.getObjFifoName() == name().getValue())
      return alloc;
  return std::nullopt;
}

bool ObjectFifoCreateOp::delegateReaches(const AIETargetModel &target,
                                         TileID delegate, TileID producer,
                                         TileID consumer) {
  using SharedMemory = AIETargetModel::SharedMemory;
  return llvm::all_of(std::array{producer, consumer}, [&](TileID end) {
    SharedMemory s = target.getSharedMemory(delegate, end);
    return s == SharedMemory::First || s == SharedMemory::Either;
  });
}

bool ObjectFifoCreateOp::allocatedHome(const AIETargetModel &target,
                                       TileID producer, TileID consumer,
                                       TileID delegate,
                                       std::optional<TileID> linkTile) {
  TileID home = linkTile.value_or(delegate);
  return delegateReaches(target, delegate, producer, consumer) &&
         delegateReaches(target, home, producer, consumer);
}

bool ObjectFifoCreateOp::allocateFallsBackToDMA() {
  auto self = FlatSymbolRefAttr::get(getSymNameAttr());
  bool linked = false;
  for (ObjectFifoLinkOp link :
       (*this)->getParentOfType<DeviceOp>().getOps<ObjectFifoLinkOp>()) {
    if (!llvm::is_contained(link.getFifoIns(), self) &&
        !llvm::is_contained(link.getFifoOuts(), self))
      continue;
    if (link.getOptionalSharedTile() && link.getPoolOwner() == *this)
      return false;
    linked = true;
  }
  return linked;
}

std::optional<unsigned> ObjectFifoCreateOp::linkedInPlace() {
  std::optional<ObjectFifoAllocateOp> alloc = getAllocate();
  if (getConsumerTiles().size() < 2 || !alloc ||
      !atOnePosition(alloc->getDelegateTile(), getProducerTile()) ||
      dmaReason() || linkPoolMisfit() != LinkPoolMisfit::None)
    return std::nullopt;
  // One link whose pool the fifo owns only: each would take that pool in
  // place, and the producer fills one pool. A link owning its own pool (a
  // join's, its output's) reads the fifo as any other reader does.
  std::optional<unsigned> distributeAt;
  int links = 0;
  for (unsigned consumer = 0, e = getConsumerTiles().size(); consumer < e;
       ++consumer) {
    ObjectFifoLinkOp link = getConsumerLink(consumer);
    if (!link || link.getPoolOwner() != *this)
      continue;
    ++links;
    if (link.isDistribute() &&
        atOnePosition(getConsumerTiles()[consumer], getProducerTile()) &&
        !link.getRepeatCount())
      distributeAt = consumer;
  }
  return links == 1 ? distributeAt : std::nullopt;
}

LinkPoolMisfit ObjectFifoCreateOp::linkPoolMisfit() {
  ObjectFifoLinkOp producerLink = getProducerLink();
  ObjectFifoLinkOp consumerLink =
      getConsumerTiles().empty() ? ObjectFifoLinkOp() : getConsumerLink(0);
  if (producerLink && consumerLink)
    return LinkPoolMisfit::BetweenLinks;
  if (consumerLink && consumerLink.isMerge())
    return LinkPoolMisfit::MergeInput;
  if (producerLink && producerLink.isDispatch())
    return LinkPoolMisfit::DispatchOutput;
  ObjectFifoLinkOp link = producerLink ? producerLink : consumerLink;
  if (!link)
    return LinkPoolMisfit::None;
  ObjectFifoCreateOp owner = link.getPoolOwner();
  if (owner == *this)
    return LinkPoolMisfit::None;
  // A join's input, or a distribute's output, holds a segment of each pool
  // object; one whose objects are that segment, a rank-1 run of a rank-1
  // pool object's elements, can be the pool's there.
  std::vector<ObjectFifoCreateOp> side;
  if (link.isJoin())
    side = link.getInputObjectFifos();
  else if (link.isDistribute())
    side = link.getOutputObjectFifos();
  auto at = llvm::find(side, *this);
  std::optional<std::pair<int64_t, int64_t>> segment;
  if (at != side.end())
    segment = link.getPoolSegments()[at - side.begin()];
  if (owner.getElemType() != getElemType()) {
    MemRefType pool = link.getLinkedElemType(owner).getElementType();
    if (!segment || pool.getRank() != 1 || !pool.getLayout().isIdentity() ||
        link.getLinkedElemType(*this).getElementType() !=
            MemRefType::get({segment->second}, pool.getElementType(),
                            MemRefLayoutAttrInterface{},
                            pool.getMemorySpace()))
      return LinkPoolMisfit::ObjectType;
  }
  return getInitValues() ? LinkPoolMisfit::InitialValues : LinkPoolMisfit::None;
}

std::optional<StringRef> ObjectFifoCreateOp::dmaReason() {
  if (forcesDMA())
    return "it asks for a dma transport";
  if (getRepeatCount())
    return "it repeats objects (`repeat_count`)";
  if (usesStream())
    return "an end is a Core stream port";
  bool fillsInPieces = fillParts() > 1, drainsInPieces = drainParts() > 1;
  if (getConsumerElemType() && !fillsInPieces && !drainsInPieces)
    return "its ends' objects are not pieces of one another the in-place "
           "lowering takes (rank-1 runs of one element type, a whole number "
           "of them, taken one at a time by a core, not a link)";
  // Locks count whole objects; a binary lock cannot wait out the pieces.
  if ((fillsInPieces || drainsInPieces) &&
      !(*this)->getParentOfType<DeviceOp>().getTargetModel().hasProperty(
          AIETargetModel::UsesSemaphoreLocks))
    return fillsInPieces ? "its producer fills its consumer's objects in "
                           "pieces, which only counting locks hold"
                         : "its consumer drains its producer's objects in "
                           "pieces, which only counting locks hold";
  if (getConsumerTiles().size() > 1 && !getAllocate())
    return "it has more than one consumer";
  if (!getDimensionsToStream().empty())
    return "its producer reshapes the data (`dimensionsToStream`)";
  for (BDDimLayoutArrayAttr dims : getDimensionsFromStreamPerConsumer())
    if (!dims.empty())
      return "a consumer reshapes the data (`dimensionsFromStream`)";
  // A link passes objects between two fifos through a tile's DMAs, unless an
  // aie.objectfifo.allocate names a delegate whose memory both ends reach.
  if (getLink() && !getAllocate())
    return "it is linked through a tile's DMAs";
  return std::nullopt;
}

AIETargetModel::SharedMemory ObjectFifoCreateOp::sharedMemoryOf(
    const AIETargetModel &target, TileID producer, TileID consumer,
    std::optional<TileID> delegate, std::optional<TileID> linkTile) {
  using SharedMemory = AIETargetModel::SharedMemory;
  // A delegate both ends reach holds the objects even where the ends share no
  // memory of their own; a link's objects need one.
  if (delegate &&
      allocatedHome(target, producer, consumer, *delegate, linkTile)) {
    SharedMemory own = target.getSharedMemory(producer, consumer);
    return own == SharedMemory::None ? SharedMemory::Either : own;
  }
  if (linkTile)
    return SharedMemory::None;
  return target.getSharedMemory(producer, consumer);
}

static std::optional<TileID> placedAt(Value tile) {
  auto tileLike = dyn_cast_or_null<TileLike>(tile.getDefiningOp());
  if (!tileLike)
    return std::nullopt;
  std::optional<int> col = tileLike.tryGetCol(), row = tileLike.tryGetRow();
  if (!col || !row)
    return std::nullopt;
  return TileID{*col, *row};
}

std::optional<StringRef>
ObjectFifoCreateOp::placedDmaReason(AIETargetModel::SharedMemory &shared) {
  if (std::optional<StringRef> reason = dmaReason())
    return reason;
  // Allocated, its consumers reaching the pool drain it in place, the rest
  // by DMA: the split sorts them one by one.
  if (getConsumerTiles().size() > 1)
    return "it has more than one consumer";
  std::optional<ObjectFifoAllocateOp> alloc = getAllocate();
  std::optional<TileID> producer = placedAt(getProducerTile());
  std::optional<TileID> consumer = placedAt(getConsumerTiles()[0]);
  std::optional<TileID> delegate =
      alloc ? placedAt(alloc->getDelegateTile()) : std::nullopt;
  std::optional<ObjectFifoLinkOp> link = getLink();
  std::optional<Value> linkPoint =
      link ? link->getOptionalSharedTile() : std::nullopt;
  std::optional<TileID> linkTile =
      linkPoint ? placedAt(*linkPoint) : std::nullopt;
  if (!producer || !consumer || (alloc && !delegate) || (link && !linkTile))
    return std::nullopt;
  shared = sharedMemoryOf(getTargetModel(*this), *producer, *consumer, delegate,
                          linkTile);
  if (shared == AIETargetModel::SharedMemory::None)
    return link ? "it is linked through a tile's DMAs"
                : "its ends share no memory module";
  return std::nullopt;
}

std::optional<StringRef> ObjectFifoCreateOp::pushQueueRefusal() {
  if (initialObjects())
    return StringRef("push_queue does not support initialized objects");
  auto tile = cast<TileLike>(getProducerTile().getDefiningOp());
  auto device = (*this)->getParentOfType<DeviceOp>();
  if (!tile.isCoreTile() || streamsFromProducer() ||
      device.getTargetModel().getDmaTaskQueueDepth() == 0)
    return StringRef("push_queue requires a sending DMA on a core tile with "
                     "core-issued task support");
  // A link's output on a core tile is filled in place by the core writing
  // the link's inputs there: its releases of those submit the send tasks.
  SmallVector<ObjectFifoCreateOp> filled = {*this};
  if (ObjectFifoLinkOp link = getProducerLink())
    for (ObjectFifoCreateOp in : link.getInputObjectFifos())
      if (in.getProducerTile() == getProducerTile())
        filled.push_back(in);
  bool hasRelease = false;
  for (Operation *user : getProducerTile().getUsers())
    if (auto core = dyn_cast<CoreOp>(user))
      core.walk([&](ObjectFifoReleaseOp release) {
        hasRelease |= llvm::is_contained(filled, release.getObjectFifo()) &&
                      release.getPort() == ObjectFifoPort::Produce;
      });
  if (!hasRelease)
    return StringRef("push_queue requires producer releases in a local core "
                     "to submit send tasks");
  return std::nullopt;
}

std::optional<StringRef>
ObjectFifoCreateOp::sharedReceiveRefusal(bool shim, bool outOfOrder) {
  if (shim)
    return StringRef("a shim's receiving channel writes into the runtime's "
                     "tasks, which no object header picks");
  if (!outOfOrder)
    return StringRef("a channel its fifos receive in turn holds their order; "
                     "out_of_order puts that order in each object's header");
  return std::nullopt;
}

bool ObjectFifoCreateOp::sharesSendChannel() {
  auto pinned = [](ObjectFifoCreateOp fifo) -> std::optional<int> {
    ObjectFifoEndPortAttr port = fifo.getProdPortAttr();
    return port && !port.isCore() ? port.channelIndex() : std::nullopt;
  };
  auto byDMA = [](ObjectFifoCreateOp fifo) {
    auto shared = AIETargetModel::SharedMemory::None;
    return fifo.placedDmaReason(shared).has_value();
  };
  std::optional<int> channel = pinned(*this);
  Value tile = getProducerTile();
  if (!channel || cast<TileLike>(tile.getDefiningOp()).isShimTile() ||
      !byDMA(*this))
    return false;
  std::optional<TileID> at = placedAt(tile);
  for (ObjectFifoCreateOp other :
       (*this)->getParentOfType<DeviceOp>().getOps<ObjectFifoCreateOp>()) {
    Value otherTile = other.getProducerTile();
    if (other != *this && pinned(other) == channel &&
        (otherTile == tile || (at && placedAt(otherTile) == at)) &&
        byDMA(other))
      return true;
  }
  return false;
}

int ObjectFifoCreateOp::dmaDepth(std::optional<unsigned> consumer) {
  if (consumer ? streamsToConsumer(*consumer) : streamsFromProducer())
    return 0;
  if (!consumer && initialObjects())
    return size();
  bool perEnd = isa<ArrayAttr>(getElemNumber());
  int given = size(perEnd && consumer ? *consumer + 1 : 0);
  // A depth given per end is that end's pool exactly, but on an out-of-order
  // fifo, where it is floored as a single depth of that value is (below); a 0
  // there is spread by the end's acquires, as a single depth is.
  if (perEnd ? given != 0 && !getOutOfOrder() : given == 0)
    return given;
  // Enough objects for the largest acquire the end's core makes, plus one so
  // it can hold an object while the next arrives. A core on the producer's
  // tile may also consume, through another end.
  Value tile = consumer ? getConsumerTiles()[*consumer] : getProducerTile();
  ObjectFifoPort port =
      consumer ? ObjectFifoPort::Consume : ObjectFifoPort::Produce;
  int maxAcquire = 0;
  for (Operation *user : tile.getUsers())
    if (auto core = dyn_cast<CoreOp>(user))
      core.walk([&](ObjectFifoAcquireOp acquire) {
        if (acquire.getObjectFifo() == *this && acquire.getPort() == port)
          maxAcquire = std::max(maxAcquire, acquire.acqNumber());
      });
  // A spread end no core acquires at keeps one object (the verifier refuses a
  // 0 on a shim or mem tile, which no core reaches).
  if (maxAcquire == 0)
    return perEnd && given == 0 ? 1 : given;
  if (maxAcquire == 1 && given == 1)
    return 1;
  // Out of order, each sending buffer names a receiving one, and the depth
  // asked for is what keeps a channel the fifo shares from stalling on a
  // full pool while its core waits on another fifo's packet behind it; the
  // one more than its largest acquire keeps it from stalling with every
  // object held, so a depth given per end gets that floor too.
  if (getOutOfOrder())
    return std::max(given, maxAcquire + 1);
  return maxAcquire + 1;
}

ObjectFifoLinkOp ObjectFifoCreateOp::getProducerLink() {
  auto self = FlatSymbolRefAttr::get(getSymNameAttr());
  for (ObjectFifoLinkOp link :
       (*this)->getParentOfType<DeviceOp>().getOps<ObjectFifoLinkOp>())
    if (std::optional<Value> point = link.getOptionalSharedTile();
        point && llvm::is_contained(link.getFifoOuts(), self) &&
        atOnePosition(*point, getProducerTile()))
      return link;
  return {};
}

std::optional<unsigned> ObjectFifoLinkOp::getInputEnd(ObjectFifoCreateOp in) {
  for (unsigned end = 0, e = in.getConsumerTiles().size(); end < e; ++end)
    if (in.getConsumerLink(end) == *this)
      return end;
  return std::nullopt;
}

ObjectFifoLinkOp ObjectFifoCreateOp::getConsumerLink(unsigned consumer) {
  auto consumers = getConsumerTiles();
  Value tile = consumers[consumer];
  size_t earlier = llvm::count_if(consumers.take_front(consumer), [&](Value v) {
    return atOnePosition(v, tile);
  });
  auto self = FlatSymbolRefAttr::get(getSymNameAttr());
  for (ObjectFifoLinkOp link :
       (*this)->getParentOfType<DeviceOp>().getOps<ObjectFifoLinkOp>())
    if (std::optional<Value> point = link.getOptionalSharedTile();
        point && llvm::is_contained(link.getFifoIns(), self) &&
        atOnePosition(*point, tile) && earlier-- == 0)
      return link;
  return {};
}

std::optional<bool> ObjectFifoCreateOp::drainsInPlace(unsigned consumer) {
  return drainsInPlace(consumer, placedAt);
}

std::optional<bool>
ObjectFifoCreateOp::drainsInPlace(unsigned consumer, TilePositions positions) {
  std::optional<unsigned> linkedAt = linkedInPlace();
  std::optional<ObjectFifoAllocateOp> alloc = getAllocate();
  // An end a link claims is that link's to fill from: a join's input end on
  // the tile, beside the core's own, moves by DMA into the join's pool.
  if (!alloc || getConsumerTiles().size() < 2 || consumer == linkedAt ||
      (!linkedAt && getLink()) || getConsumerLink(consumer))
    return false;
  Value reader = getConsumerTiles()[consumer];
  if (!hasCoreAccess((*this)->getParentOfType<DeviceOp>(), reader, *this,
                     ObjectFifoPort::Consume))
    return false;
  std::optional<TileID> producer = positions(getProducerTile());
  std::optional<TileID> at = positions(reader);
  std::optional<TileID> delegate = positions(alloc->getDelegateTile());
  if (!producer || !at || !delegate)
    return std::nullopt;
  return allocatedHome(getTargetModel(*this), *producer, *at, *delegate,
                       std::nullopt);
}

std::optional<PlannedDmaEnd>
ObjectFifoCreateOp::plannedDmaEnd(std::optional<unsigned> consumer) {
  return plannedDmaEnd(consumer, placedAt);
}

std::optional<PlannedDmaEnd>
ObjectFifoCreateOp::plannedDmaEnd(std::optional<unsigned> consumer,
                                  TilePositions positions) {
  bool drains = !consumer;
  Value tile = drains ? getProducerTile() : getConsumerTiles()[*consumer];
  // Filled in pieces for several readers, the pool holds their whole objects.
  int64_t fill = drains && getAllocate() && getConsumerTiles().size() > 1
                     ? fillParts()
                     : 1;
  Type drained = fill > 1 ? getConsumerElemTypeOrDefault() : getElemType();
  auto tileLike = cast<TileLike>(tile.getDefiningOp());
  std::optional<unsigned> linkedAt = linkedInPlace();
  // Readers in reach of a pool they share drain it in place; the broadcast
  // drains it to the rest, if any. Unplaced, a reader may be either.
  auto inPlace = [&](unsigned reader) {
    return drainsInPlace(reader, positions).value_or(false);
  };
  bool sharesPool = linkedAt || (getAllocate() &&
                                 getConsumerTiles().size() > 1 && !getLink());
  auto readers = llvm::seq<unsigned>(0, getConsumerTiles().size());
  if (tileLike.isShimTile() ||
      (drains ? streamsFromProducer() : streamsToConsumer(*consumer)) ||
      (consumer && (consumer == linkedAt || inPlace(*consumer))) ||
      (drains && sharesPool && llvm::all_of(readers, [&](unsigned reader) {
         return reader == linkedAt || inPlace(reader);
       })))
    return std::nullopt;
  auto device = (*this)->getParentOfType<DeviceOp>();
  int64_t maxLock = device.getTargetModel().getMaxLockValue();
  ObjectFifoEndPortAttr port =
      drains ? getProdPortAttr() : getConsumerPort(*consumer);
  std::optional<int> channel = port ? port.channelIndex() : std::nullopt;
  auto walkable = [&](int64_t depth) {
    return walksWholeDepth(tileLike.isMemTile(), depth, maxLock);
  };

  // Filled in place in its distribute's pool, the fifo's broadcast to its
  // other consumers drains that pool.
  ObjectFifoLinkOp link =
      drains ? (linkedAt ? getConsumerLink(*linkedAt) : getProducerLink())
             : getConsumerLink(*consumer);
  DataLayout layout = DataLayout::closest(*this);
  auto objectBytes = [&](Type fifoType) -> int64_t {
    MemRefType type = cast<AIEObjectFifoType>(fifoType).getElementType();
    return getMemRefSizeInBytes(type, layout);
  };
  auto ordered = [](ObjectFifoCreateOp fifo, bool drains) {
    return !fifo.getOutOfOrder() && (!drains || !usesPushQueue(fifo));
  };
  // Each object or selected segment is a chain of descriptors where one does
  // not walk or hold it, on the ends ObjectFifoDmaEndpointOp::getSegmentChain
  // chains; a merge input's drain, one of the merge's several sources, sends
  // it whole.
  BDDimLayoutArrayAttr from =
      drains ? nullptr : getDimensionsFromStreamPerConsumer()[*consumer];
  int64_t repeat =
      drains ? (link ? link.getRepeatCount() : getRepeatCount()).value_or(1)
             : 1;
  bool mergeInput = llvm::any_of(
      device.getOps<ObjectFifoLinkOp>(), [&](ObjectFifoLinkOp merge) {
        return merge.isMerge() &&
               llvm::is_contained(merge.getInputObjectFifos(), *this);
      });
  // A merge's fill and a dispatch's drain are one end the split makes from
  // the link's first output or input, walking the inputs' or outputs' one
  // layout.
  bool shared = link && (drains ? link.isDispatch() : link.isMerge());
  ObjectFifoCreateOp maker = !shared ? *this
                             : drains ? link.getInputObjectFifos().front()
                                      : link.getOutputObjectFifos().front();
  ObjectFifoCreateOp stream =
      drains && shared ? link.getOutputObjectFifos().front() : *this;
  BDDimLayoutArrayAttr walk =
      drains ? stream.getDimensionsToStreamAttr() : from;
  bool padded = drains && !stream.getPadDimensions()
                               .value_or(ArrayRef<BDPadLayoutAttr>())
                               .empty();
  bool chains =
      device.getTargetModel().hasProperty(AIETargetModel::UsesSemaphoreLocks) &&
      ordered(maker, drains) && !(drains && mergeInput) && !padded &&
      (!link || !link.walksStream());
  auto chain = [&](int64_t elements, Type element) -> int64_t {
    if (!chains)
      return 1;
    if (walk && !walk.getValue().empty()) {
      auto pieces = walkChain(device.getTargetModel(), tileLike.getTileType(),
                              walk.getValue(), element, elements);
      return pieces && !pieces->offsets.empty()
                 ? static_cast<int64_t>(pieces->offsets.size())
                 : 1;
    }
    return descriptorChain(device.getTargetModel(), tileLike.getTileType(),
                           elements, element)
        .second;
  };
  // The broadcast drains a whole-object segment of the distribute's pool,
  // one of several.
  if (drains && linkedAt) {
    int64_t depth = link.getPoolDepth(positions);
    MemRefType object = cast<AIEObjectFifoType>(drained).getElementType();
    return PlannedDmaEnd{
        depth * chain(object.getNumElements(), object.getElementType()),
        link,
        -1,
        depth,
        false,
        objectBytes(drained),
        0,
        channel};
  }
  if (!link) {
    int depth = (dmaDepth(consumer) + fill - 1) / fill;
    // The broadcast's pool also keeps what its readers in place hold.
    if (drains && sharesPool)
      for (unsigned reader : readers)
        if (drainsInPlace(reader, positions).value_or(true))
          depth = std::max(depth, dmaDepth(reader));
    MemRefType type =
        cast<AIEObjectFifoType>(drains ? drained
                                       : getConsumerElemTypeOrDefault())
            .getElementType();
    int64_t descriptors =
        depth * chain(type.getNumElements(), type.getElementType());
    if (!drains)
      return PlannedDmaEnd{descriptors,
                           *this,
                           static_cast<int>(*consumer),
                           depth,
                           walkable(depth) && ordered(*this, false) &&
                               descriptors == depth,
                           objectBytes(getConsumerElemTypeOrDefault()),
                           0,
                           channel};
    bool inHardware = repeat > 1 && (usesPushQueue(*this) ||
                                     (descriptors == 1 && !getIterCount()));
    return PlannedDmaEnd{descriptors * (inHardware ? 1 : repeat),
                         *this,
                         -1,
                         depth,
                         walkable(depth) && ordered(*this, true) &&
                             !getRepeatCount() &&
                             getDimensionsToStream().empty() &&
                             descriptors == depth,
                         objectBytes(drained),
                         0,
                         channel};
  }

  // A merge's participants fill one end, a dispatch's drain one, made by the
  // first of them the split reaches.
  if (drains ? link.isDispatch() : link.isMerge()) {
    std::vector<ObjectFifoCreateOp> sharing =
        drains ? link.getOutputObjectFifos() : link.getInputObjectFifos();
    for (ObjectFifoCreateOp fifo : device.getOps<ObjectFifoCreateOp>())
      if (llvm::is_contained(sharing, fifo)) {
        if (fifo != *this)
          return std::nullopt;
        break;
      }
  }
  int64_t depth = link.getPoolDepth(positions);
  SmallVector<std::pair<int64_t, int64_t>> poolSegments =
      link.getPoolSegments();
  int64_t segments = poolSegments.size();
  Type element = link.getLinkedElemType(link.getPoolOwner())
                     .getElementType()
                     .getElementType();
  int64_t perObject = 0;
  if (drains ? link.isDistribute() : link.isJoin()) {
    std::vector<ObjectFifoCreateOp> side =
        drains ? link.getOutputObjectFifos() : link.getInputObjectFifos();
    size_t index = llvm::find(side, *this) - side.begin();
    // A join input giving several objects a round takes a descriptor each.
    int64_t pieces = drains ? 1 : link.getJoinPieces(*this);
    perObject = index < poolSegments.size()
                    ? pieces * chain(poolSegments[index].second / pieces,
                                     element)
                    : 1;
  } else {
    std::vector<ObjectFifoCreateOp> ins = link.getInputObjectFifos();
    for (auto [index, segment] : llvm::enumerate(poolSegments)) {
      int64_t pieces = link.isJoin() ? link.getJoinPieces(ins[index]) : 1;
      perObject += pieces * chain(segment.second / pieces, element);
    }
  }
  int64_t descriptors = depth * perObject;
  int64_t contiguousObjects = 0;
  if (link.walksStream()) {
    StreamWindow window;
    bool inferred = succeeded(link.getStreamWindow(window));
    descriptors = !drains ? 1 : inferred ? window.outputs : 0;
    if (inferred)
      contiguousObjects = depth + window.top + window.bottom;
  }
  bool inHardware = repeat > 1 && ((drains && usesPushQueue(*this)) ||
                                   (descriptors == 1 && !getIterCount()));
  int64_t passes = 1;
  if (drains && link.isDispatch()) {
    int64_t objects = std::max<int64_t>(depth, 1);
    passes =
        std::lcm(objects, static_cast<int64_t>(link.getFifoOuts().size())) /
        objects;
  }
  bool drainLaysOut =
      llvm::any_of(link.getOutputObjectFifos(), [](ObjectFifoCreateOp out) {
        return !out.getDimensionsToStream().empty();
      });
  // A fill whose walk takes a chain keeps the pool from being walked whole
  // (ObjectFifoPoolOp::canWalkWhole), whichever end this is.
  int64_t poolElements = link.getLinkedElemType(link.getPoolOwner())
                             .getElementType()
                             .getNumElements();
  bool fillChains =
      llvm::any_of(link.getInputObjectFifos(), [&](ObjectFifoCreateOp in) {
        std::optional<unsigned> end = link.getInputEnd(in);
        if (!end)
          return false;
        ArrayRef<BDDimLayoutAttr> dims =
            in.getDimensionsFromStreamPerConsumer()[*end].getValue();
        return !dims.empty() &&
               needsChain(device.getTargetModel(), tileLike.getTileType(), dims,
                          element, poolElements);
      });
  // A merge's one fill end is made for its first output.
  bool linkOrdered =
      llvm::all_of(
          link.getOutputObjectFifos(),
          [&](ObjectFifoCreateOp out) { return ordered(out, true); }) &&
      (link.isMerge() ||
       llvm::all_of(link.getInputObjectFifos(),
                    [&](ObjectFifoCreateOp in) { return ordered(in, false); }));
  return PlannedDmaEnd{descriptors * (inHardware ? 1 : repeat) * passes,
                       link,
                       -1,
                       depth,
                       walkable(depth) && segments == 1 && perObject == 1 &&
                           !link.getRepeatCount() && !link.walksStream() &&
                           !link.isDispatch() && !drainLaysOut &&
                           !fillChains && linkOrdered,
                       objectBytes(link.getLinkedElemType(link.getPoolOwner())),
                       contiguousObjects,
                       channel};
}

bool ObjectFifoCreateOp::canTakeTurns() {
  if (getConsumerTiles().size() != 1)
    return false;
  // A mem tile's turns follow what its link moves across it; an end it is
  // not linked through has nothing across it to follow.
  using LinkedEnd = std::pair<Value, ObjectFifoLinkOp>;
  for (auto [tile, link] :
       {LinkedEnd(getProducerTile(), getProducerLink()),
        LinkedEnd(getConsumerTiles()[0], getConsumerLink(0))})
    if (cast<TileLike>(tile.getDefiningOp()).isMemTile() && !link)
      return false;
  // A turn moves one object in one descriptor, so neither end chains it.
  const AIETargetModel &target = getTargetModel(*this);
  using End = std::tuple<Value, ArrayRef<BDDimLayoutAttr>, Type>;
  for (auto [tile, dims, fifoType] :
       {End(getProducerTile(), getDimensionsToStream(), getElemType()),
        End(getConsumerTiles()[0],
            getDimensionsFromStreamPerConsumer()[0].getValue(),
            getConsumerElemTypeOrDefault())}) {
    auto like = cast<TileLike>(tile.getDefiningOp());
    MemRefType type = cast<AIEObjectFifoType>(fifoType).getElementType();
    if (!like.isShimTile() &&
        needsChain(target, like.getTileType(), dims, type.getElementType(),
                   type.getNumElements()))
      return false;
  }
  auto pinned = [](ObjectFifoEndPortAttr port) {
    return port && (port.isCore() || port.channelIndex());
  };
  bool dispatch = false, walksStream = false;
  int64_t repeat = getRepeatCount().value_or(1);
  for (ObjectFifoLinkOp link :
       (*this)->getParentOfType<DeviceOp>().getOps<ObjectFifoLinkOp>()) {
    if (llvm::is_contained(link.getOutputObjectFifos(), *this)) {
      dispatch |= link.isDispatch();
      walksStream |= link.walksStream();
      repeat = std::max<int64_t>(repeat, link.getRepeatCount().value_or(1));
    }
    if (link.isMerge() && llvm::is_contained(link.getInputObjectFifos(), *this))
      return false;
  }
  return ObjectFifoDmaEndpointOp::canTakeTurns(
      usesPushQueue(*this),
      pinned(getProdPortAttr()) || pinned(getConsumerPort(0)), dispatch,
      packetHeader() != nullptr, getIterCount().has_value(), repeat,
      walksStream);
}

bool ObjectFifoDmaEndpointOp::canTakeTurns() {
  // A turn moves one object in one descriptor.
  auto dims = getDimensions();
  auto type = llvm::dyn_cast<MemRefType>(getPoolOp().getElemType());
  std::vector<ObjectFifoSegmentOp> segments = getSelectedSegments();
  for (auto [position, segment] : llvm::enumerate(segments)) {
    ArrayRef<BDDimLayoutAttr> walk;
    if (dims && position < dims->size())
      walk = (*dims)[position].getValue();
    if (type && needsChain(getTargetModel(*this), getTileLike().getTileType(),
                           walk, type.getElementType(), segment.getSize()))
      return false;
  }
  return canTakeTurns(getReleaseStrategy() == ObjectFifoRelease::PushQueue,
                      getChannelIndex().has_value(), !!getDispatch(),
                      !!getPacketAttr(), getIterCount().has_value(),
                      getRepeat(), walksStream());
}

bool ObjectFifoDmaEndpointOp::canTakeTurns(bool pushQueue, bool pinned,
                                           bool dispatch, bool packet,
                                           bool iterates, int64_t repeat,
                                           bool walksStream) {
  return !pushQueue && !pinned && !dispatch && !packet && !iterates &&
         repeat == 1 && !walksStream;
}

int ObjectFifoCreateOp::sharedDepth() {
  auto depths = dyn_cast<ArrayAttr>(getElemNumber());
  if (!depths)
    return size();
  // The one pool holds what each end keeps, a spread end its acquires' share;
  // an end taking pieces keeps its objects in the pool's, the whole ones.
  int64_t fill = fillParts(), drain = drainParts();
  int depth = (dmaDepth(std::nullopt) + fill - 1) / fill;
  for (unsigned consumer = 0, e = depths.size() - 1; consumer < e; ++consumer)
    depth = std::max<int>(depth, (dmaDepth(consumer) + drain - 1) / drain);
  return depth;
}

// How many of one end's objects make the other end's, where the larger is a
// whole number of the smaller and the fifo may share it in place a piece at a
// time: both plain rank-1 memrefs of one element type, one consumer (or, for
// a producer filling in pieces, several, its pool allocated on its own tile),
// nothing repeated, reshaped, initialized or streamed, and the end taking
// pieces a core's, taking one at a time. `consumerWhole` picks which end is
// the whole one. 1 otherwise.
static int64_t piecesPerObject(ObjectFifoCreateOp fifo, bool consumerWhole) {
  std::optional<Type> consumer = fifo.getConsumerElemType();
  if (!consumer || fifo.getRepeatCount() || fifo.getInitValues() ||
      fifo.usesStream() || !fifo.getDimensionsToStream().empty())
    return 1;
  // Several readers take whole objects from the one pool the producer fills.
  if (fifo.getConsumerTiles().size() != 1) {
    std::optional<ObjectFifoAllocateOp> alloc = fifo.getAllocate();
    if (!consumerWhole || !alloc ||
        !atOnePosition(alloc->getDelegateTile(), fifo.getProducerTile()))
      return 1;
  }
  for (BDDimLayoutArrayAttr dims : fifo.getDimensionsFromStreamPerConsumer())
    if (!dims.empty())
      return 1;
  auto produced = cast<MemRefType>(
      cast<AIEObjectFifoType>(fifo.getElemType()).getElementType());
  auto taken =
      cast<MemRefType>(cast<AIEObjectFifoType>(*consumer).getElementType());
  if (produced.getRank() != 1 || taken.getRank() != 1 ||
      !produced.getLayout().isIdentity() || !taken.getLayout().isIdentity() ||
      produced.getElementType() != taken.getElementType())
    return 1;
  int64_t whole = (consumerWhole ? taken : produced).getNumElements();
  int64_t piece = (consumerWhole ? produced : taken).getNumElements();
  if (whole <= piece || whole % piece)
    return 1;
  // Only a core takes pieces; a link's end takes whole objects by DMA.
  if (consumerWhole ? fifo.getProducerLink() : fifo.getConsumerLink(0))
    return 1;
  // A piece is taken one at a time; the core at the end taking pieces taking
  // several at once keeps the DMA, which the placers, the split and the
  // lowering all ask here.
  ObjectFifoPort port =
      consumerWhole ? ObjectFifoPort::Produce : ObjectFifoPort::Consume;
  Value tile = consumerWhole ? Value(fifo.getProducerTile())
                             : fifo.getConsumerTiles()[0];
  bool several = false;
  for (Operation *user : tile.getUsers())
    if (auto core = dyn_cast<CoreOp>(user))
      core.walk([&](Operation *op) {
        if (auto acquire = dyn_cast<ObjectFifoAcquireOp>(op))
          several |= acquire.getObjectFifo() == fifo &&
                     acquire.getPort() == port && acquire.acqNumber() > 1;
        if (auto release = dyn_cast<ObjectFifoReleaseOp>(op))
          several |= release.getObjectFifo() == fifo &&
                     release.getPort() == port && release.relNumber() > 1;
      });
  return several ? 1 : whole / piece;
}

int64_t ObjectFifoCreateOp::fillParts() {
  return piecesPerObject(*this, /*consumerWhole=*/true);
}

int64_t ObjectFifoCreateOp::drainParts() {
  return piecesPerObject(*this, /*consumerWhole=*/false);
}

//===----------------------------------------------------------------------===//
// ObjectFifoAllocateOp
//===----------------------------------------------------------------------===//

LogicalResult ObjectFifoAllocateOp::verify() {
  ObjectFifoCreateOp objFifo = getObjectFifo();
  if (!objFifo)
    return emitError("cannot retrieve associated object FIFO");
  if (!isa_and_nonnull<TileLike>(getDelegateTile().getDefiningOp()))
    return emitOpError("delegate must be a tile");
  // Several consumers share a pool only on their producer's tile, where
  // each one reaching it drains it in place and the rest by DMA; a linked
  // one only where its distribute reads it there (linkedInPlace).
  if (objFifo.getConsumerTiles().size() != 1 &&
      ((objFifo.getLink() && !objFifo.linkedInPlace()) ||
       !atOnePosition(getDelegateTile(), objFifo.getProducerTile()))) {
    unsigned links = 0;
    for (unsigned consumer = 0, e = objFifo.getConsumerTiles().size();
         consumer < e; ++consumer)
      if (ObjectFifoLinkOp link = objFifo.getConsumerLink(consumer))
        links += link.getPoolOwner() == objFifo;
    if (links > 1)
      return emitError("allocates a fifo ")
             << links << " links read whose pools it owns, which the producer "
             << "cannot fill in place for all of them; one distribute may "
             << "read it in place";
    return emitError("can only be used in 1-to-1 object FIFOs");
  }
  // A linked fifo that shares memory keeps its objects in the link's one
  // pool, which a core fills or drains one pool object per acquire. Whether
  // it shares depends on where its tiles are placed.
  std::optional<ObjectFifoLinkOp> linked = objFifo.getLink();
  if (std::optional<StringRef> reason = objFifo.dmaReason())
    return emitError("cannot allocate a shared memory module to an objectfifo "
                     "that moves by DMA: ")
           << *reason;
  if (LinkPoolMisfit misfit =
          linked ? objFifo.linkPoolMisfit() : LinkPoolMisfit::None;
      linked && misfit != LinkPoolMisfit::None) {
    ObjectFifoLinkOp link = *linked;
    auto producer = dyn_cast<TileOp>(objFifo.getProducerTile().getDefiningOp());
    auto consumer =
        dyn_cast<TileOp>(objFifo.getConsumerTiles()[0].getDefiningOp());
    auto delegate = dyn_cast<TileOp>(getDelegateTile().getDefiningOp());
    // A link without a link point is the link verifier's to report.
    std::optional<Value> linkPoint = link.getOptionalSharedTile();
    auto linkTile =
        linkPoint ? dyn_cast<TileOp>(linkPoint->getDefiningOp()) : TileOp();
    bool shared = producer && consumer && delegate && linkTile &&
                  ObjectFifoCreateOp::allocatedHome(
                      (*this)->getParentOfType<DeviceOp>().getTargetModel(),
                      producer.getTileID(), consumer.getTileID(),
                      delegate.getTileID(), linkTile.getTileID());
    StringRef name = objFifo.name().getValue();
    if (shared) {
      InFlightDiagnostic diag = emitOpError("places @")
                                << name << "'s objects in the link's pool";
      switch (misfit) {
      case LinkPoolMisfit::ObjectType: {
        ObjectFifoCreateOp owner = link.getPoolOwner();
        diag << ", whose objects are @" << owner.name().getValue() << "'s "
             << owner.getElemType().getElementType()
             << "; a fifo that shares memory with a link must have the pool's "
                "object type (@"
             << name << "'s is " << objFifo.getElemType().getElementType()
             << ")";
        if (link.isJoin() || link.isDistribute())
          diag << ", or as a join's input or a distribute's output, its "
                  "segment's";
        break;
      }
      case LinkPoolMisfit::InitialValues:
        diag << ", which starts with @" << link.getPoolOwner().name().getValue()
             << "'s initial objects, "
             << "but @" << name << " has initial objects of its own";
        break;
      case LinkPoolMisfit::MergeInput:
        diag << ", but @" << name
             << " is a merge's input, and a merge's inputs take turns filling "
                "the pool through one DMA end";
        break;
      case LinkPoolMisfit::DispatchOutput:
        diag << ", but @" << name
             << " is a dispatch's output, and a dispatch's outputs take turns "
                "draining the pool through one DMA end";
        break;
      case LinkPoolMisfit::BetweenLinks:
        diag << ", but @" << name
             << " is one link's output and another link's input, so its "
                "objects would be both links' pools";
        break;
      case LinkPoolMisfit::None:
        break;
      }
      return diag;
    }
  }
  for (Operation *op = (*this)->getPrevNode(); op; op = op->getPrevNode())
    if (auto other = dyn_cast<ObjectFifoAllocateOp>(op);
        other && other.getObjFifoName() == getObjFifoName())
      return emitOpError("objectfifo ")
             << getObjFifoNameAttr() << " already has an allocate operation";
  return success();
}

TileOp ObjectFifoAllocateOp::getDelegateTileOp() {
  return cast<TileOp>(getDelegateTile().getDefiningOp());
}

ObjectFifoCreateOp ObjectFifoAllocateOp::getObjectFifo() {
  Operation *parent = getOperation();
  while ((parent = parent->getParentOp())) {
    if (parent->hasTrait<OpTrait::SymbolTable>()) {
      if (auto *st = SymbolTable::lookupSymbolIn(parent, getObjFifoName());
          isa_and_nonnull<ObjectFifoCreateOp>(st))
        return cast<ObjectFifoCreateOp>(st);
    }
  }
  return {};
}

//===----------------------------------------------------------------------===//
// ObjectFifoLinkOp
//===----------------------------------------------------------------------===//

LogicalResult ObjectFifoLinkOp::verify() {
  for (Attribute name : llvm::concat<const Attribute>(
           getFifoIns().getValue(), getFifoOuts().getValue())) {
    auto flat = dyn_cast<FlatSymbolRefAttr>(name);
    if (!flat || !isa_and_nonnull<ObjectFifoCreateOp>(
                     SymbolTable::lookupNearestSymbolFrom(*this, flat)))
      return emitOpError("names no objectfifo ") << name;
  }

  if (isJoin() && isDistribute())
    return emitError("ObjectFifoLinkOp does not support 'join' and "
                     "'distribute' at the same time");

  // A resident fifo's one producer object is the data an earlier
  // configuration left, which a later one reads again.
  for (ObjectFifoCreateOp out : getOutputObjectFifos())
    if (FlatSymbolRefAttr resident = out.getResidentAttr())
      return emitOpError("fills '")
             << out.name().getValue() << "', whose one object is the data "
             << "resident for " << resident << "; nothing may fill it";

  if (isTime()) {
    if (isMerge() && isDispatch())
      return emitOpError("a time link merges or dispatches, not both");
    if (!isMerge() && !isDispatch())
      return emitOpError("a time link takes turns, so it needs several inputs "
                         "or several outputs");
    if (!getSrcOffsets().empty() || !getDstOffsets().empty())
      return emitOpError("a time link moves whole objects and takes no "
                         "offsets");
    std::vector<ObjectFifoCreateOp> fifos = getInputObjectFifos();
    std::vector<ObjectFifoCreateOp> outs = getOutputObjectFifos();
    fifos.insert(fifos.end(), outs.begin(), outs.end());
    for (ObjectFifoCreateOp fifo : fifos) {
      if (fifo.getElemType() != fifos.front().getElemType())
        return emitOpError("a time link's participants carry one object "
                           "type, but '")
               << fifo.name().getValue() << "' carries " << fifo.getElemType()
               << " and '" << fifos.front().name().getValue() << "' carries "
               << fifos.front().getElemType();
    }
    if (isDispatch()) {
      for (ObjectFifoCreateOp out : outs)
        if (out.getConsumerTiles().size() != 1)
          return emitOpError("each turn of a dispatch reaches one consumer, "
                             "but '")
                 << out.name().getValue() << "' has "
                 << out.getConsumerTiles().size();
      ObjectFifoCreateOp first = outs.front();
      for (ObjectFifoCreateOp out : outs)
        if (out.getDimensionsToStream() != first.getDimensionsToStream() ||
            out.getPadDimensions().value_or(ArrayRef<BDPadLayoutAttr>()) !=
                first.getPadDimensions().value_or(
                    ArrayRef<BDPadLayoutAttr>()) ||
            out.getPadValue() != first.getPadValue())
          return emitOpError("a dispatch's outputs take turns through one "
                             "draining end, which walks one layout, but '")
                 << out.name().getValue()
                 << "' streams with other dimensionsToStream, padDimensions "
                    "or padValue than '"
                 << first.name().getValue() << "'";
    }
    if (isMerge()) {
      // Each input's producer sends into one fan-in route, which reaches the
      // merge alone.
      for (ObjectFifoCreateOp in : getInputObjectFifos())
        if (in.getConsumerTiles().size() != 1)
          return emitOpError("a merge's inputs each reach it alone, over its "
                             "one fan-in route, but '")
                 << in.name().getValue() << "' has "
                 << in.getConsumerTiles().size() << " consumers";
      PacketInfoAttr pinned;
      for (ObjectFifoCreateOp in : getInputObjectFifos()) {
        PacketInfoAttr header = in.packetHeader();
        if (!header || !header.isAssigned())
          continue;
        if (pinned && pinned != header)
          return emitOpError("a merge is one route with one header, but its "
                             "inputs pin different ones");
        pinned = header;
      }
    }
  }

  auto sharedTile = getOptionalSharedTile();
  if (!sharedTile)
    return emitError("ObjectFifoLinkOp must have a link point, i.e., a "
                     "shared tile between objectFifos");
  // getOptionalSharedTile reads only the first of a time link's inputs and
  // outputs.
  if (isTime()) {
    for (ObjectFifoCreateOp out : getOutputObjectFifos())
      if (out.getProducerTile() != *sharedTile)
        return emitOpError("a time link's participants meet on its tile, but '")
               << out.name().getValue() << "' is produced on another";
    for (ObjectFifoCreateOp in : getInputObjectFifos())
      if (!llvm::is_contained(in.getConsumerTiles(), *sharedTile))
        return emitOpError("a time link's participants meet on its tile, but '")
               << in.name().getValue() << "' is consumed on others";
    ObjectFifoCreateOp first = getInputObjectFifos().front();
    for (ObjectFifoCreateOp in : getInputObjectFifos())
      if (isMerge() &&
          in.getDimensionsFromStreamPerConsumer()[*getInputEnd(in)] !=
              first.getDimensionsFromStreamPerConsumer()[*getInputEnd(first)])
        return emitOpError("a merge's inputs take turns through one filling "
                           "end, which walks one layout, but '")
               << in.name().getValue()
               << "' streams with other dimensionsFromStream than '"
               << first.name().getValue() << "'";
  }

  // A fifo has one producer, so one link at most fills it; each link reading
  // it takes one of its consumer ends on the link's tile. A fifo out of one
  // link may go into the next, as a chain of mem tile holds does.
  DenseMap<Operation *, size_t> reads;
  for (auto other :
       (*this)->getParentOfType<DeviceOp>().getOps<ObjectFifoLinkOp>()) {
    if (other == *this) {
      break;
    }
    for (ObjectFifoCreateOp fifo : getOutputObjectFifos())
      if (llvm::is_contained(other.getOutputObjectFifos(), fifo))
        return fifo.emitOpError(
            "objectfifo cannot be filled by more than one ObjectFifoLinkOp");
    for (ObjectFifoCreateOp fifo : getInputObjectFifos())
      if (llvm::is_contained(other.getInputObjectFifos(), fifo) &&
          other.getOptionalSharedTile() == sharedTile)
        reads[fifo]++;
  }
  for (ObjectFifoCreateOp fifo : getInputObjectFifos())
    if (reads.lookup(fifo) >=
        static_cast<size_t>(llvm::count(fifo.getConsumerTiles(), *sharedTile)))
      return fifo.emitOpError("objectfifo is read by more ObjectFifoLinkOps "
                              "on a tile than it has consumer ends there");

  TileLike tile =
      llvm::dyn_cast_or_null<TileLike>(sharedTile.value().getDefiningOp());
  if (!tile)
    return emitError("shared tile must implement TileLike interface");
  // Each participant occupies its own slice of the shared object, so the link
  // point needs a memory module to hold that object and one counting lock pair
  // per slice.
  if (isJoin() || isDistribute()) {
    if (tile.isShimTile())
      return emitError("ObjectFifoLinkOp join and distribute are "
                       "unavailable on shim tiles");
    if (!getTargetModel(getOperation())
             .hasProperty(AIETargetModel::UsesSemaphoreLocks))
      return emitError("ObjectFifoLinkOp join and distribute require "
                       "semaphore locks, which this device lacks");
  }
  if (isTime() && tile.isShimTile())
    return emitOpError("a time link holds its objects on the link point, which "
                       "a shim tile has no memory for");

  // A join or distribute slot must hold a whole number of its participant's
  // objects, or one straddles two shared objects and the DMA stalls.
  auto elementsOf = [](Type objectFifoType) {
    return cast<MemRefType>(
               cast<AIEObjectFifoType>(objectFifoType).getElementType())
        .getNumElements();
  };
  // The data layout sizes block-float elements too, which have no bit width.
  DataLayout dataLayout = DataLayout::closest(getOperation());
  auto bytesOf = [&](Type objectFifoType, int64_t elements) {
    return elements *
           static_cast<int64_t>(dataLayout.getTypeSize(
               cast<MemRefType>(
                   cast<AIEObjectFifoType>(objectFifoType).getElementType())
                   .getElementType()));
  };
  auto checkSlot = [&](StringRef role, ObjectFifoCreateOp participant,
                       int64_t object, ObjectFifoCreateOp shared,
                       int64_t slotBytes, ArrayAttr offsets) -> LogicalResult {
    if (object <= 0)
      return emitOpError() << role << " @" << participant.name().getValue()
                           << " has empty objects";
    if (slotBytes % object == 0)
      return success();
    std::string offsetText;
    llvm::raw_string_ostream os(offsetText);
    llvm::interleaveComma(offsets, os, [&](Attribute offset) {
      os << *getConstantIntValue(offset);
    });
    return emitOpError() << role << " @" << participant.name().getValue()
                         << " has " << object << " B objects, but its "
                         << slotBytes << " B slot in @"
                         << shared.name().getValue() << " from offsets ["
                         << offsetText << "] is not a whole number of them";
  };

  if (isJoin()) {
    if (getFifoIns().size() != getSrcOffsets().size())
      return emitOpError("number of provided src offsets must be equal "
                         "to the number of input objectFifos");

    if (!getDstOffsets().empty())
      return emitOpError("dst offsets should be empty for join");

    // Each input's transfer runs to the next input's offset, so the offsets
    // must increase; otherwise the lengths come out wrong and the link hangs.
    for (auto [idx, len] : llvm::enumerate(getJoinTransferLengths()))
      if (len <= 0)
        return emitOpError("src offsets must increase: input objectFifo ")
               << idx << " would transfer " << len << " elements";

    ObjectFifoCreateOp fifoOut = getOutputObjectFifos()[0];
    for (auto [fifoIn, slot] :
         llvm::zip(getInputObjectFifos(), getJoinTransferLengths())) {
      int64_t object =
          fifoIn.getConsumerElemType()
              ? bytesOf(fifoIn.getConsumerElemTypeOrDefault(),
                        elementsOf(fifoIn.getConsumerElemTypeOrDefault()))
              : bytesOf(fifoIn.getElemType(),
                        paddedSize(fifoIn.getDimensionsToStream(),
                                   fifoIn.getPadDimensions().value_or(
                                       ArrayRef<BDPadLayoutAttr>{}),
                                   elementsOf(fifoIn.getElemType())));
      if (failed(checkSlot("input", fifoIn, object, fifoOut,
                           bytesOf(fifoOut.getElemType(), slot),
                           getSrcOffsets())))
        return failure();
    }
    if (!fifoOut.getDimensionsToStream().empty()) {
      int64_t maxIdx = getDimsMaxIdx(fifoOut.getDimensionsToStream());
      int64_t minInputBufferSize = -1;
      for (auto lenIn : getJoinTransferLengths()) {
        if (lenIn <= minInputBufferSize || minInputBufferSize < 0)
          minInputBufferSize = lenIn;
      }
      if (minInputBufferSize <= maxIdx) {
        return emitOpError()
               << "specified output stride(s) and size(s) result in out "
                  "of bounds access in join input, for index "
               << std::to_string(maxIdx) << " in transfer of length "
               << std::to_string(minInputBufferSize) << ".";
      }
    }

  } else if (isDistribute()) {
    if (getFifoOuts().size() != getDstOffsets().size())
      return emitOpError("number of provided dst offsets must be equal "
                         "to the number of output objectFifos");

    if (!getSrcOffsets().empty())
      return emitOpError("src offsets should be empty for distribute");

    for (auto [idx, len] : llvm::enumerate(getDistributeTransferLengths()))
      if (len <= 0)
        return emitOpError("dst offsets must increase: output objectFifo ")
               << idx << " would transfer " << len << " elements";

    ObjectFifoCreateOp fifoIn = getInputObjectFifos()[0];
    for (auto [fifoOut, slot] :
         llvm::zip(getOutputObjectFifos(), getDistributeTransferLengths())) {
      // The memtile sends the slot, padded if the output pads.
      if (failed(checkSlot(
              "output", fifoOut,
              bytesOf(fifoOut.getElemType(), elementsOf(fifoOut.getElemType())),
              fifoIn,
              bytesOf(fifoIn.getElemType(),
                      paddedSize(fifoOut.getDimensionsToStream(),
                                 fifoOut.getPadDimensions().value_or(
                                     ArrayRef<BDPadLayoutAttr>{}),
                                 slot)),
              getDstOffsets())))
        return failure();
    }
    // The end this link reads: the next on its tile after earlier links'.
    size_t end = 0;
    for (size_t seen = 0; end < fifoIn.getConsumerTiles().size(); end++)
      if (fifoIn.getConsumerTiles()[end] == *sharedTile &&
          seen++ == reads.lookup(fifoIn))
        break;
    BDDimLayoutArrayAttr dims =
        fifoIn.getDimensionsFromStreamPerConsumer()[end];
    if (!dims.empty()) {
      int64_t maxIdx = getDimsMaxIdx(dims);
      int64_t minOutputBufferSize = -1;
      for (auto lenOut : getDistributeTransferLengths()) {
        if (lenOut <= minOutputBufferSize || minOutputBufferSize < 0)
          minOutputBufferSize = lenOut;
      }
      if (minOutputBufferSize <= maxIdx) {
        return emitOpError()
               << "specified input stride(s) and size(s) result in out "
                  "of bounds access in distribute output, for index "
               << std::to_string(maxIdx) << " in transfer of length "
               << std::to_string(minOutputBufferSize) << ".";
      }
    }
  } else {
    if (!getSrcOffsets().empty() && !getDstOffsets().empty())
      return emitOpError("all offsets should be empty if there is no "
                         "join or distribute");
    // Each pool object leaves and arrives whole, so a walk at the link's tile
    // covers it.
    if (!walksStream()) {
      int64_t object = elementsOf(getLinkedElemType(getPoolOwner()));
      auto emit = [&] { return emitOpError(); };
      for (ObjectFifoCreateOp out : getOutputObjectFifos()) {
        ArrayRef<BDDimLayoutAttr> dims = out.getDimensionsToStream();
        bool padded = !out.getPadDimensions()
                           .value_or(ArrayRef<BDPadLayoutAttr>())
                           .empty();
        // Past one input object, a walk is over the stream, whose outputs each
        // move its inner dimensions: one that is not names why.
        if (!isTime() && !padded && !dims.empty() &&
            getDimsMaxIdx(dims) >= object) {
          int64_t inner = 1;
          for (BDDimLayoutAttr dim : dims.drop_front())
            inner *= dim.getSize();
          int64_t declared = cast<AIEObjectFifoType>(out.getElemType())
                                 .getElementType()
                                 .getNumElements();
          if (dims.size() < 2 || dims.front().getSize() < 2)
            return emitOpError()
                   << "@" << out.name().getValue()
                   << "'s walk reaches past one " << object
                   << "-element input object, but a walk over the stream "
                      "needs an outer dimension of two or more outputs";
          return emitOpError()
                 << "@" << out.name().getValue() << "'s walk reaches past one "
                 << object
                 << "-element input object, so it walks the stream, each "
                    "output moving its inner dimensions' "
                 << inner << " elements, but @" << out.name().getValue()
                 << "'s object holds " << declared << "; declare it as "
                 << inner << " elements";
        }
        if (failed(verifyWalkCovers(
                emit, out.name().getValue(), dims, padded, object,
                isTime() ? "" : "; to send part of each input object, walk "
                                "the stream (an outer dimension stepping "
                                "whole input objects) into output objects "
                                "of that part's size")))
          return failure();
      }
      for (ObjectFifoCreateOp in : getInputObjectFifos())
        if (std::optional<unsigned> end = getInputEnd(in))
          if (failed(verifyWalkCovers(
                  emit, in.name().getValue(),
                  in.getDimensionsFromStreamPerConsumer()[*end].getValue(),
                  false, object)))
            return failure();
    }
  }

  if (walksStream()) {
    StreamWindow window;
    if (failed(getStreamWindow(window)))
      return failure();
    if (!tile.isMemTile())
      return emitOpError("a walk over a stream needs a MemTile link point");
    ObjectFifoCreateOp in = getInputObjectFifos()[0];
    ObjectFifoCreateOp out = getOutputObjectFifos()[0];
    if (in.getRepeatCount() || out.getRepeatCount())
      return emitOpError("a walk over a stream does not repeat objects");
    if (in.getIterCount() || out.getIterCount())
      return emitOpError("a walk over a stream runs without an iter_count");
    const AIETargetModel &target = getTargetModel(getOperation());
    // Its pool counts the stream's objects on one lock pair, and each output
    // is a descriptor of its own on a MemTile channel.
    if (window.objects > static_cast<int64_t>(target.getMaxLockValue()))
      return emitOpError() << "a walk over a stream of " << window.objects
                           << " objects needs a lock counting that many, "
                              "but locks count to "
                           << target.getMaxLockValue();
    // The output channel is unallocated: use the smallest MemTile MM2S pool
    // (all memtiles alike, so an unplaced tile uses column 0's).
    std::optional<int> col = tile.tryGetCol(), row = tile.tryGetRow();
    for (int r = 0; (!col || !row) && r < target.rows(); ++r) {
      if (target.isMemTile(0, r)) {
        col = 0;
        row = r;
      }
    }
    std::optional<int64_t> poolBds;
    if (col && row)
      for (uint32_t channel = 0, channels = target.getNumDMAChannels(
                                     *col, *row, DMAChannelDir::MM2S);
           channel < channels; ++channel)
        poolBds =
            std::min<int64_t>(poolBds.value_or(INT64_MAX),
                              target.getNumBDsForChannel(*col, *row, channel,
                                                         DMAChannelDir::MM2S));
    int64_t bds = poolBds.value_or(target.getNumBDs(AIETileType::MemTile) / 2);
    if (window.outputs > bds)
      return emitOpError() << "a walk over a stream lowers to one descriptor "
                              "per output, "
                           << window.outputs << ", but a MemTile channel has "
                           << bds;
  }

  // Distribute outputs drain one shared pool with a single repeat count.
  // Join inputs repeat at independent producer pools.
  if (isDistribute()) {
    auto fifos = getOutputObjectFifos();
    for (size_t i = 1; i < fifos.size(); ++i) {
      ObjectFifoCreateOp first = fifos[0], fifo = fifos[i];
      int repeat = first.getRepeatCount().value_or(1);
      int otherRepeat = fifo.getRepeatCount().value_or(1);
      if (repeat != otherRepeat)
        return emitOpError()
               << "distribute outputs must have equal effective repeat counts: "
                  "@"
               << first.name().getValue() << " has " << repeat
               << (first.getRepeatCount() ? "" : " (default)") << ", @"
               << fifo.name().getValue() << " has " << otherRepeat
               << (fifo.getRepeatCount() ? "" : " (default)");
    }
  }

  return success();
}

std::optional<Value> ObjectFifoLinkOp::getOptionalSharedTile() {
  std::vector<ObjectFifoCreateOp> fifoIn = getInputObjectFifos();
  std::vector<ObjectFifoCreateOp> fifoOut = getOutputObjectFifos();
  // A name that resolves to no fifo is the link verifier's to report.
  if (fifoIn.size() < getFifoIns().size() ||
      fifoOut.size() < getFifoOuts().size() || fifoIn.empty() ||
      fifoOut.empty())
    return {};

  // An input read by several links meets each at its consumer end on that
  // link's tile, whichever of its ends that is.
  auto readsAt = [](ObjectFifoCreateOp fifo, Value tile) {
    return llvm::any_of(fifo.getConsumerTiles(), [&](Value consumer) {
      return atOnePosition(consumer, tile);
    });
  };
  Value tile = fifoOut[0].getProducerTile();
  if (isJoin()) {
    for (auto in : fifoIn)
      if (!readsAt(in, tile))
        return {};
    return {tile};
  }

  if (isDistribute()) {
    for (auto out : fifoOut)
      if (!atOnePosition(out.getProducerTile(), tile))
        return {};
    if (!readsAt(fifoIn[0], tile))
      return {};
    return {tile};
  }

  if (readsAt(fifoIn[0], tile))
    return {tile};
  return {};
}

bool ObjectFifoLinkOp::walksStream() {
  if (isJoin() || isDistribute())
    return false;
  std::vector<ObjectFifoCreateOp> outs = getOutputObjectFifos();
  if (outs.empty())
    return false;
  ArrayRef<BDDimLayoutAttr> dims = outs[0].getDimensionsToStream();
  if (dims.size() < 2 || dims.front().getSize() < 2)
    return false;
  int64_t inner = 1;
  for (BDDimLayoutAttr dim : dims.drop_front())
    inner *= dim.getSize();
  int64_t objectSize =
      cast<AIEObjectFifoType>(getInputObjectFifos()[0].getElemType())
          .getElementType()
          .getNumElements();
  // A walk within one input object (rate conversion) is no window.
  return getDimsMaxIdx(dims) >= objectSize &&
         inner == cast<AIEObjectFifoType>(outs[0].getElemType())
                      .getElementType()
                      .getNumElements();
}

LogicalResult ObjectFifoLinkOp::getStreamWindow(StreamWindow &window) {
  ObjectFifoCreateOp in = getInputObjectFifos()[0];
  ObjectFifoCreateOp out = getOutputObjectFifos()[0];
  ArrayRef<BDPadLayoutAttr> pads;
  if (auto padding = out.getPadDimensions())
    pads = *padding;
  return inferStreamWindow(
      out.getDimensionsToStream(), pads,
      cast<AIEObjectFifoType>(in.getElemType())
          .getElementType()
          .getNumElements(),
      [&] { return emitOpError(); }, window);
}

std::optional<unsigned> ObjectFifoLinkOp::getOwnerConsumerIndex() {
  ObjectFifoCreateOp owner = getPoolOwner();
  if (!getOptionalSharedTile() ||
      llvm::is_contained(getOutputObjectFifos(), owner))
    return std::nullopt;
  for (unsigned index = 0, e = owner.getConsumerTiles().size(); index < e;
       ++index)
    if (owner.getConsumerLink(index) == *this)
      return index;
  return std::nullopt;
}

int64_t ObjectFifoLinkOp::getPoolDepth() { return getPoolDepth(placedAt); }

int64_t ObjectFifoLinkOp::getPoolDepth(TilePositions positions) {
  return getPoolPlan().depthAt(getTargetModel(*this), positions);
}

LinkPoolPlan ObjectFifoLinkOp::getPoolPlan() {
  LinkPoolPlan plan{getOptionalSharedTile().value_or(Value()), 0, {}};
  StreamWindow window;
  if (walksStream()) {
    plan.depth = succeeded(getStreamWindow(window)) ? window.objects : 0;
    return plan;
  }
  ObjectFifoCreateOp owner = getPoolOwner();
  if (!owner.getAllocate()) {
    std::optional<unsigned> index = getOwnerConsumerIndex();
    plan.depth = owner.dmaDepth(index);
  }
  // Filled in place for its distribute (linkedInPlace), the owner's other
  // consumers each drain a segment of the pool where they end up reaching it,
  // and size it only then (depthAt); one reading through the broadcast keeps
  // a pool of its own.
  std::optional<unsigned> linkedAt = owner.linkedInPlace();
  if (linkedAt && plan.linkTile)
    for (unsigned index = 0, e = owner.getConsumerTiles().size(); index < e;
         ++index)
      if (index != *linkedAt)
        plan.sharers.push_back({owner.getProducerTile(),
                                owner.getConsumerTiles()[index],
                                owner.getAllocate()->getDelegateTile(),
                                owner.dmaDepth(index)});
  // The owner's allocate puts both its ends in the pool; another
  // participant's puts there only its end off the link's tile, the one its
  // no-allocate twin keeps in a pool of its own (no core acquires on the
  // link's tile). An end taking pieces counts its depth in them; the pool
  // holds whole objects, as sharedDepth counts them.
  std::vector<ObjectFifoCreateOp> ins = getInputObjectFifos();
  std::vector<ObjectFifoCreateOp> outs = getOutputObjectFifos();
  for (ObjectFifoCreateOp fifo : llvm::concat<ObjectFifoCreateOp>(ins, outs)) {
    std::optional<ObjectFifoAllocateOp> alloc = fifo.getAllocate();
    if (!alloc)
      continue;
    int64_t fill = fifo.fillParts(), drain = fifo.drainParts();
    int64_t produced = (fifo.dmaDepth(std::nullopt) + fill - 1) / fill;
    unsigned end = fifo == owner && linkedAt ? *linkedAt : 0;
    int64_t consumed = (fifo.dmaDepth(end) + drain - 1) / drain;
    if (fifo == owner)
      plan.depth = std::max<int64_t>({plan.depth, produced, consumed});
    else if (plan.linkTile && fifo.getConsumerTiles().size() == 1 &&
             fifo.linkPoolMisfit() == LinkPoolMisfit::None)
      plan.sharers.push_back({fifo.getProducerTile(),
                              fifo.getConsumerTiles()[0],
                              alloc->getDelegateTile(),
                              llvm::is_contained(outs, fifo) ? consumed
                                                             : produced});
  }
  return plan;
}

int64_t LinkPoolPlan::depthAt(const AIETargetModel &target,
                              TilePositions positions) const {
  int64_t result = depth;
  std::optional<TileID> link =
      sharers.empty() ? std::nullopt : positions(linkTile);
  for (const LinkPoolSharer &sharer : sharers) {
    std::optional<TileID> producer = positions(sharer.producer);
    std::optional<TileID> consumer = positions(sharer.consumer);
    std::optional<TileID> delegate = positions(sharer.delegate);
    if (link && producer && consumer && delegate &&
        ObjectFifoCreateOp::allocatedHome(target, *producer, *consumer,
                                          *delegate, link))
      result = std::max(result, sharer.depth);
  }
  return result;
}

AIEObjectFifoType
ObjectFifoLinkOp::getLinkedElemType(ObjectFifoCreateOp fifo) {
  if (llvm::is_contained(getInputObjectFifos(), fifo))
    return cast<AIEObjectFifoType>(fifo.getConsumerElemTypeOrDefault());
  return cast<AIEObjectFifoType>(fifo.getElemType());
}

ObjectFifoCreateOp ObjectFifoLinkOp::getPoolOwner() {
  std::vector<ObjectFifoCreateOp> ins = getInputObjectFifos();
  std::vector<ObjectFifoCreateOp> outs = getOutputObjectFifos();
  if (isJoin() || isMerge())
    return outs[0];
  if (isDistribute() || isDispatch())
    return ins[0];
  // A window's pool holds the stream it walks, object by object.
  if (walksStream())
    return ins[0];
  auto count = [&](ObjectFifoCreateOp fifo) {
    return getLinkedElemType(fifo).getElementType().getNumElements();
  };
  // Padding is applied as the objects leave, so the pool holds what arrives.
  if (outs[0].getInitValues() ||
      (count(outs[0]) > count(ins[0]) && !outs[0].getPadDimensions()))
    return outs[0];
  return ins[0];
}

SmallVector<std::pair<int64_t, int64_t>> ObjectFifoLinkOp::getPoolSegments() {
  auto count = [&](ObjectFifoCreateOp fifo) {
    return getLinkedElemType(fifo).getElementType().getNumElements();
  };
  int64_t whole = count(getPoolOwner());
  if (!isJoin() && !isDistribute())
    return {{0, whole}};
  ArrayAttr offsets = isJoin() ? getSrcOffsets() : getDstOffsets();
  std::vector<ObjectFifoCreateOp> side =
      isJoin() ? getInputObjectFifos() : getOutputObjectFifos();
  SmallVector<std::pair<int64_t, int64_t>> segments;
  for (auto [index, participant] : llvm::enumerate(side)) {
    int64_t offset = cast<IntegerAttr>(offsets[index]).getInt();
    int64_t next = index + 1 < side.size()
                       ? cast<IntegerAttr>(offsets[index + 1]).getInt()
                       : whole;
    int64_t size = next - offset;
    if (size <= 0)
      size = count(participant);
    segments.emplace_back(offset, size);
  }
  return segments;
}

int64_t ObjectFifoLinkOp::getJoinPieces(ObjectFifoCreateOp in) {
  // The joined object's drain takes the pieces too, so it may not walk,
  // pad or replay them.
  if (!isJoin() || !in.getOutOfOrder() || in.getConsumerElemType() ||
      in.getRepeatCount() || !in.getDimensionsToStream().empty() ||
      llvm::any_of(in.getDimensionsFromStreamPerConsumer(),
                   [](BDDimLayoutArrayAttr dims) {
                     return dims && !dims.empty();
                   }) ||
      getRepeatCount() ||
      llvm::any_of(getOutputObjectFifos(),
                   [](ObjectFifoCreateOp out) {
                     return out.getRepeatCount() ||
                            !out.getDimensionsToStream().empty() ||
                            out.getPadDimensions();
                   }) ||
      !getTargetModel(*this).hasProperty(AIETargetModel::UsesSemaphoreLocks))
    return 1;
  std::vector<ObjectFifoCreateOp> inputs = getInputObjectFifos();
  size_t index = llvm::find(inputs, in) - inputs.begin();
  SmallVector<std::pair<int64_t, int64_t>> segments = getPoolSegments();
  if (index >= segments.size())
    return 1;
  MemRefType object = cast<AIEObjectFifoType>(in.getElemType()).getElementType();
  if (object.getElementType() != getLinkedElemType(getPoolOwner())
                                     .getElementType()
                                     .getElementType())
    return 1;
  int64_t elements = object.getNumElements();
  int64_t size = segments[index].second;
  return elements > 0 && size % elements == 0 ? size / elements : 1;
}

std::vector<ObjectFifoCreateOp> ObjectFifoLinkOp::getInputObjectFifos() {
  std::vector<ObjectFifoCreateOp> inputObjFifos;
  Operation *parent = getOperation();
  while ((parent = parent->getParentOp())) {
    if (parent->hasTrait<OpTrait::SymbolTable>()) {
      for (auto sym : getFifoIns()) {
        auto name = dyn_cast<FlatSymbolRefAttr>(sym);
        if (!name)
          continue;
        if (auto *st = SymbolTable::lookupSymbolIn(parent, name);
            isa_and_nonnull<ObjectFifoCreateOp>(st))
          inputObjFifos.push_back(cast<ObjectFifoCreateOp>(st));
      }
    }
  }
  return inputObjFifos;
}

std::vector<ObjectFifoCreateOp> ObjectFifoLinkOp::getOutputObjectFifos() {
  std::vector<ObjectFifoCreateOp> outputObjFifos;
  Operation *parent = getOperation();
  while ((parent = parent->getParentOp())) {
    if (parent->hasTrait<OpTrait::SymbolTable>()) {
      for (auto sym : getFifoOuts()) {
        auto name = dyn_cast<FlatSymbolRefAttr>(sym);
        if (!name)
          continue;
        if (auto *st = mlir::SymbolTable::lookupSymbolIn(parent, name);
            isa_and_nonnull<ObjectFifoCreateOp>(st))
          outputObjFifos.push_back(cast<ObjectFifoCreateOp>(st));
      }
    }
  }
  return outputObjFifos;
}

std::vector<int> ObjectFifoLinkOp::getJoinTransferLengths() {
  std::vector<int> lengths;
  if (isJoin()) {
    auto fifoOut =
        llvm::cast<AIEObjectFifoType>(getOutputObjectFifos()[0].getElemType());
    auto elemTypeOut = llvm::cast<MemRefType>(fifoOut.getElementType());
    int lenOut = elemTypeOut.getNumElements();
    // src_offsets is an I64ArrayAttr, so every element is an IntegerAttr and
    // getConstantIntValue always yields a value; assert to keep this fail-fast.
    auto srcOffset = [&](size_t idx) -> int {
      std::optional<int64_t> v = getConstantIntValue(getSrcOffsets()[idx]);
      assert(v && "src_offsets element must be a constant integer");
      return static_cast<int>(*v);
    };
    for (size_t i = 0; i < getFifoIns().size(); i++) {
      int len = 0;
      int offset = srcOffset(i);
      if (i == getFifoIns().size() - 1)
        len = lenOut - offset;
      else
        len = srcOffset(i + 1) - offset;
      lengths.push_back(len);
    }
  }
  return lengths;
}

std::vector<int> ObjectFifoLinkOp::getDistributeTransferLengths() {
  std::vector<int> lengths;
  if (isDistribute()) {
    AIEObjectFifoType fifoIn = getLinkedElemType(getInputObjectFifos()[0]);
    auto elemTypeIn = llvm::cast<MemRefType>(fifoIn.getElementType());
    int lenIn = elemTypeIn.getNumElements();
    // dst_offsets is an I64ArrayAttr, so every element is an IntegerAttr and
    // getConstantIntValue always yields a value; assert to keep this fail-fast.
    auto dstOffset = [&](size_t idx) -> int {
      std::optional<int64_t> v = getConstantIntValue(getDstOffsets()[idx]);
      assert(v && "dst_offsets element must be a constant integer");
      return static_cast<int>(*v);
    };
    for (size_t i = 0; i < getFifoOuts().size(); i++) {
      int offset = dstOffset(i);
      int len = 0;
      if (i == getFifoOuts().size() - 1)
        len = lenIn - offset;
      else
        len = dstOffset(i + 1) - offset;
      lengths.push_back(len);
    }
  }
  return lengths;
}

std::optional<int> ObjectFifoLinkOp::getRepeatCount() {
  for (auto fifoOut : getOutputObjectFifos())
    if (fifoOut.getRepeatCount().has_value())
      return {fifoOut.getRepeatCount()};
  return {};
}

//===----------------------------------------------------------------------===//
// ObjectFifoRegisterExternalBuffersOp
//===----------------------------------------------------------------------===//

TileOp ObjectFifoRegisterExternalBuffersOp::getTileOp() {
  return cast<TileOp>(getTile().getDefiningOp());
}

ObjectFifoCreateOp ObjectFifoRegisterExternalBuffersOp::getObjectFifo() {
  Operation *parent = getOperation();
  while ((parent = parent->getParentOp())) {
    if (parent->hasTrait<OpTrait::SymbolTable>()) {
      if (auto *st = SymbolTable::lookupSymbolIn(parent, getObjFifoName());
          isa_and_nonnull<ObjectFifoCreateOp>(st))
        return cast<ObjectFifoCreateOp>(st);
    }
  }
  return {};
}

//===----------------------------------------------------------------------===//
// ObjectFifoAcquireOp
//===----------------------------------------------------------------------===//

namespace {

/// Symbol an objectFifo access names: the fifo it belongs to, or the core
/// endpoint it works through. Only those two kinds of op are compared (see
/// lookupPool).
Operation *lookupAccessTarget(Operation *op, StringRef name) {
  for (Operation *parent = op->getParentOp(); parent;
       parent = parent->getParentOp()) {
    if (!parent->hasTrait<OpTrait::SymbolTable>() ||
        parent->getNumRegions() != 1 || parent->getRegion(0).empty())
      continue;
    for (Operation &target : parent->getRegion(0).front()) {
      if (auto fifo = dyn_cast<ObjectFifoCreateOp>(target)) {
        if (fifo.getSymName() == name)
          return fifo;
      } else if (auto endpoint = dyn_cast<ObjectFifoCoreEndpointOp>(target)) {
        if (endpoint.getSymName() == name)
          return endpoint;
      }
    }
  }
  return nullptr;
}

/// Element type an access sees, or a null type if the symbol names neither a
/// fifo nor an endpoint.
Type accessElementType(Operation *target) {
  if (auto fifo = dyn_cast_or_null<ObjectFifoCreateOp>(target)) {
    return llvm::cast<AIEObjectFifoType>(fifo.getElemType()).getElementType();
  }
  if (auto endpoint = dyn_cast_or_null<ObjectFifoCoreEndpointOp>(target)) {
    if (endpoint.getPoolOp()) {
      return endpoint.getAccessType();
    }
  }
  return {};
}

/// A core may only reach a fifo end that is placed on its own tile.
LogicalResult verifyAccessPlacement(Operation *op, Operation *target,
                                    std::optional<ObjectFifoPort> port) {
  auto core = op->getParentOfType<CoreOp>();
  Value coreTile = core.getTile();

  if (auto endpoint = dyn_cast_or_null<ObjectFifoCoreEndpointOp>(target)) {
    if (port) {
      return op->emitOpError("port is implied by the endpoint's role");
    }
    if (endpoint.getTile() != coreTile) {
      return core.emitOpError(
          "objectFifo endpoint accessed by core running on another tile");
    }
    return success();
  }

  auto fifo = dyn_cast_or_null<ObjectFifoCreateOp>(target);
  if (!fifo) {
    return op->emitError("cannot retrieve associated object FIFO");
  }
  if (!port) {
    return op->emitOpError("port is required when accessing an objectFifo");
  }

  if (*port == ObjectFifoPort::Produce) {
    if (coreTile != fifo.getProducerTile()) {
      return core.emitOpError(
          "producer port of objectFifo accessed by core running "
          "on non-producer tile");
    }
  } else {
    if (!llvm::is_contained(fifo.getConsumerTiles(), coreTile)) {
      return core.emitOpError(
          "consumer port of objectFifo accessed by core running "
          "on non-consumer tile");
    }
  }
  return success();
}

} // namespace

LogicalResult ObjectFifoAcquireOp::verify() {
  auto parent = getOperation()->getParentOfType<CoreOp>();
  if (parent == nullptr) {
    return emitOpError("must be called from inside a CoreOp");
  }

  Operation *target = lookupAccessTarget(*this, getObjFifoName());
  if (failed(verifyAccessPlacement(*this, target, getPort()))) {
    return failure();
  }

  if (getObjects().empty()) {
    return emitOpError("must acquire at least one object");
  }

  Type elem = accessElementType(target);
  if (!elem) {
    return success();
  }
  auto fifo = dyn_cast<ObjectFifoCreateOp>(target);
  if (fifo && getPort() == ObjectFifoPort::Produce)
    if (FlatSymbolRefAttr resident = fifo.getResidentAttr())
      return emitOpError("fills '")
             << fifo.name().getValue() << "', whose one object is the data "
             << "resident for " << resident << "; nothing may fill it";
  if (fifo) {
    // A fifo may state a depth per endpoint, the producer first.
    int index = 0;
    if (getPort() == ObjectFifoPort::Consume) {
      for (auto [position, consumer] :
           llvm::enumerate(fifo.getConsumerTiles())) {
        if (consumer == parent.getTile()) {
          index = position + 1;
          break;
        }
      }
    }
    // A 0 depth is spread to hold whatever this end acquires.
    int holds = fifo.size(index);
    bool spread = isa<ArrayAttr>(fifo.getElemNumber()) && holds == 0;
    if (!spread && static_cast<int>(getObjects().size()) > holds) {
      return emitOpError("acquires ")
             << getObjects().size() << " objects from an objectFifo that holds "
             << fifo.size(index);
    }
  }
  // An asymmetric fifo hands the consumer a different element type.
  auto consType = fifo ? llvm::dyn_cast<AIEObjectFifoType>(
                             fifo.getConsumerElemTypeOrDefault())
                       : nullptr;
  if (fifo && !consType) {
    return emitOpError("ObjectFifo consumer element type must be an "
                       "!aie.objectfifo<memref<...>> type");
  }

  for (Type object : getObjects().getTypes()) {
    if (object != elem && (!consType || consType.getElementType() != object)) {
      return emitOpError("acquired object type ")
             << object << " does not match the objectFifo's " << elem;
    }
  }

  return success();
}

ObjectFifoCreateOp ObjectFifoAcquireOp::getObjectFifo() {
  Operation *parent = getOperation();
  while ((parent = parent->getParentOp())) {
    if (parent->hasTrait<OpTrait::SymbolTable>()) {
      if (auto *st = SymbolTable::lookupSymbolIn(parent, getObjFifoName());
          isa_and_nonnull<ObjectFifoCreateOp>(st))
        return cast<ObjectFifoCreateOp>(st);
    }
  }
  return {};
}

//===----------------------------------------------------------------------===//
// ObjectFifoReleaseOp
//===----------------------------------------------------------------------===//

LogicalResult ObjectFifoReleaseOp::verify() {
  auto parent = getOperation()->getParentOfType<CoreOp>();
  if (parent == nullptr)
    return emitOpError("must be called from inside a CoreOp");

  Operation *target = lookupAccessTarget(*this, getObjFifoName());
  return verifyAccessPlacement(*this, target, getPort());
}

ObjectFifoCreateOp ObjectFifoReleaseOp::getObjectFifo() {
  Operation *parent = getOperation();
  while ((parent = parent->getParentOp())) {
    if (parent->hasTrait<OpTrait::SymbolTable>()) {
      if (auto *st = SymbolTable::lookupSymbolIn(parent, getObjFifoName());
          isa_and_nonnull<ObjectFifoCreateOp>(st))
        return cast<ObjectFifoCreateOp>(st);
    }
  }
  return {};
}

//===----------------------------------------------------------------------===//
// CascadeFlowOp
//===----------------------------------------------------------------------===//

LogicalResult CascadeFlowOp::verify() {
  TileLike src = getSourceTileLike();
  TileLike dst = getDestTileLike();

  if (!src || !dst)
    return emitOpError("source and dest must be tile-like operations");

  if (src.isShimTile() || dst.isShimTile())
    return emitOpError("shimTile row has no cascade stream interface");
  if (src.isMemTile() || dst.isMemTile())
    return emitOpError("memTile row has no cascade stream interface");

  const auto &t = getTargetModel(*this);
  // Which ways a cascade may run is the target's; an op built outside any
  // device is checked for adjacency alone.
  bool onTarget = (*this)->getParentOfType<AIETarget>() != nullptr;
  if (onTarget && t.getCascadeSteps().empty())
    return emitOpError("cascade not supported in ")
           << stringifyAIEArch(t.getTargetArch());

  std::optional<int> srcCol = src.tryGetCol();
  std::optional<int> srcRow = src.tryGetRow();
  std::optional<int> dstCol = dst.tryGetCol();
  std::optional<int> dstRow = dst.tryGetRow();

  if (srcCol && srcRow && dstCol && dstRow) {
    if (!t.isSouth(*srcCol, *srcRow, *dstCol, *dstRow) &&
        !t.isWest(*srcCol, *srcRow, *dstCol, *dstRow) &&
        !t.isNorth(*srcCol, *srcRow, *dstCol, *dstRow) &&
        !t.isEast(*srcCol, *srcRow, *dstCol, *dstRow)) {
      return emitOpError("tiles must be adjacent");
    }
    if (onTarget && !t.isLegalCascade(*srcCol, *srcRow, *dstCol, *dstRow))
      return emitOpError("source tile must be to the North or West of the "
                         "destination tile");
  }

  return success();
}

TileLike CascadeFlowOp::getSourceTileLike() {
  return dyn_cast_or_null<TileLike>(getSourceTile().getDefiningOp());
}

TileLike CascadeFlowOp::getDestTileLike() {
  return dyn_cast_or_null<TileLike>(getDestTile().getDefiningOp());
}

TileOp CascadeFlowOp::getSourceTileOp() {
  if (auto tileOp = dyn_cast_or_null<TileOp>(getSourceTile().getDefiningOp()))
    return tileOp;
  llvm::report_fatal_error("Calling getSourceTileOp requires TileOp.");
}

TileOp CascadeFlowOp::getDestTileOp() {
  if (auto tileOp = dyn_cast_or_null<TileOp>(getDestTile().getDefiningOp()))
    return tileOp;
  llvm::report_fatal_error("Calling getDestTileOp requires TileOp.");
}

//===----------------------------------------------------------------------===//
// ConfigureCascadeOp
//===----------------------------------------------------------------------===//

// The direction a cascade step (dstCol - srcCol, dstRow - srcRow) leaves the
// source tile on; getCascadeSteps() only ever returns axis-aligned unit steps.
static CascadeDir cascadeStepOutputDir(std::pair<int, int> step) {
  if (step.first == 1)
    return CascadeDir::East;
  if (step.first == -1)
    return CascadeDir::West;
  return step.second == 1 ? CascadeDir::North : CascadeDir::South;
}

static CascadeDir oppositeCascadeDir(CascadeDir dir) {
  switch (dir) {
  case CascadeDir::North:
    return CascadeDir::South;
  case CascadeDir::South:
    return CascadeDir::North;
  case CascadeDir::East:
    return CascadeDir::West;
  case CascadeDir::West:
    return CascadeDir::East;
  }
  llvm_unreachable("unhandled CascadeDir");
}

static std::string describeCascadeDirs(ArrayRef<CascadeDir> dirs) {
  std::string s;
  llvm::raw_string_ostream os(s);
  llvm::interleave(
      dirs, os, [&](CascadeDir d) { os << stringifyCascadeDir(d); }, " or ");
  return s;
}

LogicalResult ConfigureCascadeOp::verify() {
  Operation *tileDef = getTile().getDefiningOp();
  if (!isa_and_nonnull<TileLike>(tileDef))
    return emitOpError("tile operand is not an aie.tile or aie.logical_tile");
  auto tile = dyn_cast<TileOp>(tileDef);
  if (!tile)
    return emitOpError("requires a placed tile (aie.tile), not a logical tile");

  const auto &t = getTargetModel(*this);
  CascadeDir inputDir = getInputDir();
  CascadeDir outputDir = getOutputDir();

  if (tile.isShimTile())
    return emitOpError("shimTile row has no cascade stream interface");
  if (tile.isMemTile())
    return emitOpError("memTile row has no cascade stream interface");

  llvm::ArrayRef<std::pair<int, int>> steps = t.getCascadeSteps();
  if (!steps.empty()) {
    SmallVector<CascadeDir> legalOutputs, legalInputs;
    for (std::pair<int, int> step : steps) {
      legalOutputs.push_back(cascadeStepOutputDir(step));
      legalInputs.push_back(oppositeCascadeDir(legalOutputs.back()));
    }
    if (!llvm::is_contained(legalInputs, inputDir))
      return emitOpError("input direction of cascade must be ")
             << describeCascadeDirs(legalInputs) << " on "
             << stringifyAIEArch(t.getTargetArch());
    if (!llvm::is_contained(legalOutputs, outputDir))
      return emitOpError("output direction of cascade must be ")
             << describeCascadeDirs(legalOutputs) << " on "
             << stringifyAIEArch(t.getTargetArch());
  } else {
    return emitOpError("cascade not supported in ")
           << stringifyAIEArch(t.getTargetArch());
  }
  return success();
}

//===----------------------------------------------------------------------===//
// PutCascadeOp
//===----------------------------------------------------------------------===//

LogicalResult PutCascadeOp::verify() {
  const auto &targetModel = getTargetModel(*this);
  Type type = getCascadeValue().getType();
  DataLayout dataLayout = DataLayout::closest(*this);
  auto bits = dataLayout.getTypeSizeInBits(type);
  auto archbits = targetModel.getAccumulatorCascadeSize();
  if (bits != archbits)
    return emitOpError("type must match architecture cascade width (")
           << archbits << " bits in "
           << stringifyAIEArch(targetModel.getTargetArch()) << ")";
  return success();
}

//===----------------------------------------------------------------------===//
// GetCascadeOp
//===----------------------------------------------------------------------===//

LogicalResult GetCascadeOp::verify() {
  const auto &targetModel = getTargetModel(*this);
  Type type = getCascadeValue().getType();
  DataLayout dataLayout = DataLayout::closest(*this);
  auto bits = dataLayout.getTypeSizeInBits(type);
  auto archbits = targetModel.getAccumulatorCascadeSize();
  if (bits != archbits)
    return emitOpError("must be a ") << archbits << "-bit type";
  return success();
}

//===----------------------------------------------------------------------===//
// GetStreamOp, PutStreamOp
//===----------------------------------------------------------------------===//

// AIE4 cores read two input streams in 512/1024-bit units and write one output
// in 32/256/512-bit units; earlier cores have no vector stream access.

LogicalResult GetStreamOp::verify() {
  Type type = getStreamValue().getType();
  auto vectorType = dyn_cast<VectorType>(type);
  if (!isa<AIE4TargetModel>(getTargetModel(*this))) {
    if (vectorType)
      return emitOpError("vector stream reads are only supported on AIE4");
    return success();
  }
  if (!vectorType)
    return emitOpError("AIE4 cores read streams in 512-bit or 1024-bit units; "
                       "use a vector<16xi32> or vector<32xi32> result instead "
                       "of ")
           << type
           << " (a 32-bit read has no AIE4 equivalent outside the load-FIFO "
              "mode)";
  if (vectorType.getRank() != 1 || vectorType.isScalable())
    return emitOpError("AIE4 stream reads require a fixed rank-1 "
                       "vector<16xi32> or vector<32xi32> result; got ")
           << type;
  APInt channel;
  if (matchPattern(getChannel(), m_ConstantInt(&channel)) && channel.ugt(1))
    return emitOpError("AIE4 cores have input streams 0 and 1 only; got ")
           << llvm::toString(channel, /*Radix=*/10, /*Signed=*/false);
  return success();
}

LogicalResult PutStreamOp::verify() {
  Type type = getStreamValue().getType();
  auto vectorType = dyn_cast<VectorType>(type);
  if (!isa<AIE4TargetModel>(getTargetModel(*this))) {
    if (vectorType)
      return emitOpError("vector stream writes are only supported on AIE4");
    return success();
  }
  if (!type.isSignlessInteger(32) &&
      (!vectorType || vectorType.getRank() != 1 || vectorType.isScalable()))
    return emitOpError("AIE4 stream writes require i32 or a fixed rank-1 "
                       "vector<8xi32> or vector<16xi32> value; got ")
           << type;
  APInt channel;
  if (matchPattern(getChannel(), m_ConstantInt(&channel)) && !channel.isZero())
    return emitOpError("AIE4 cores have output stream 0 only");
  return success();
}

//===----------------------------------------------------------------------===//
// DeviceOp
//===----------------------------------------------------------------------===//

namespace {

// A flow endpoint reduced to a comparable key: resolved tile coordinates plus
// the stream-switch port, as (col, row, bundle, channel). Only used for
// equality and ordering, so the raw WireBundle enum value is a fine component.
using PortKey = std::tuple<int, int, int, int>;

// Returns the key for the port (`tileValue`, `bundle`, `channel`), or nullopt
// when the tile's coordinates are not known yet -- an aie.logical_tile that
// --aie-place-tiles has not placed. Two such endpoints cannot be compared
// until placement runs, at which point the caller's check runs again on the
// resulting aie.tile coordinates.
std::optional<PortKey> tryGetPortKey(Value tileValue, WireBundle bundle,
                                     int channel) {
  auto tile = llvm::dyn_cast_or_null<TileLike>(tileValue.getDefiningOp());
  if (!tile)
    return std::nullopt;
  std::optional<int> col = tile.tryGetCol();
  std::optional<int> row = tile.tryGetRow();
  if (!col || !row)
    return std::nullopt;
  return PortKey{*col, *row, static_cast<int>(bundle), channel};
}

std::string to_string(const PortKey &key) {
  auto [col, row, bundle, channel] = key;
  return "(" + std::to_string(col) + ", " + std::to_string(row) + ") " +
         stringifyWireBundle(static_cast<WireBundle>(bundle)).str() + " : " +
         std::to_string(channel);
}

// Rejects two aie.flow ops that declare the same source and destination port.
// A repeated flow is not a harmless redundancy: Pathfinder::addFlow folds a
// flow into any existing flow with the same source, so the duplicate lands in
// that flow's destination list a second time and the router is asked to
// broadcast to the same endpoint twice.
LogicalResult verifyNoDuplicateFlows(DeviceOp device) {
  std::map<std::pair<PortKey, PortKey>, FlowOp> flowSeen;
  for (FlowOp flow : device.getOps<FlowOp>()) {
    std::optional<PortKey> src = tryGetPortKey(
        flow.getSource(), flow.getSourceBundle(), flow.getSourceChannel());
    std::optional<PortKey> dst = tryGetPortKey(
        flow.getDest(), flow.getDestBundle(), flow.getDestChannel());
    if (!src || !dst)
      continue;
    auto [it, inserted] = flowSeen.try_emplace({*src, *dst}, flow);
    if (!inserted) {
      InFlightDiagnostic diag = flow.emitOpError()
                                << "duplicates an earlier flow; "
                                << to_string(*src) << " -> " << to_string(*dst)
                                << " is already declared";
      diag.attachNote(it->second.getLoc()) << "the other flow is here";
      return failure();
    }
  }
  return success();
}

// Rejects two aie.packet_flow ops that carry the same ID between the same set
// of sources and destinations under the same mask. Declaring the flow twice
// makes the routing problem look more congested than it is and gives the two
// copies conflicting keep_pkt_header/priority_route settings when their
// attributes disagree.
LogicalResult verifyNoDuplicatePacketFlows(DeviceOp device) {
  using PacketFlowKey =
      std::tuple<int, int, std::vector<PortKey>, std::vector<PortKey>>;
  std::map<PacketFlowKey, PacketFlowOp> packetFlowSeen;
  for (PacketFlowOp packetFlow : device.getOps<PacketFlowOp>()) {
    Region &body = packetFlow.getPorts();
    if (body.empty())
      continue;
    // Sources and destinations are unordered within a packet flow, so sort
    // both to give permutations of the same flow the same key.
    std::vector<PortKey> sources, dests;
    bool comparable = true;
    for (Operation &op : body.front()) {
      std::vector<PortKey> *endpoints = nullptr;
      std::optional<PortKey> port;
      if (auto source = dyn_cast<PacketSourceOp>(op)) {
        endpoints = &sources;
        port = tryGetPortKey(source.getTile(), source.getBundle(),
                             source.getChannel());
      } else if (auto dest = dyn_cast<PacketDestOp>(op)) {
        endpoints = &dests;
        port =
            tryGetPortKey(dest.getTile(), dest.getBundle(), dest.getChannel());
      } else {
        continue;
      }
      // One unplaced endpoint makes the whole flow incomparable.
      if (!port) {
        comparable = false;
        break;
      }
      endpoints->push_back(*port);
    }
    if (!comparable || sources.empty() || dests.empty())
      continue;
    llvm::sort(sources);
    llvm::sort(dests);
    int mask = packetFlow.getMask().value_or(
        device.getTargetModel().getPacketIdMask());
    auto [it, inserted] = packetFlowSeen.try_emplace(
        {packetFlow.IDInt(), mask, std::move(sources), std::move(dests)},
        packetFlow);
    if (!inserted) {
      InFlightDiagnostic diag =
          packetFlow.emitOpError()
          << "duplicates an earlier packet flow; ID " << packetFlow.IDInt()
          << " under mask 0x" << llvm::utohexstr(mask)
          << " is already declared between the same sources and destinations";
      diag.attachNote(it->second.getLoc()) << "the other packet flow is here";
      return failure();
    }
  }
  return success();
}

// Rejects two DMA programs on one tile starting the same channel: each would
// queue its own chain on it, and the later never runs behind an endless one.
static LogicalResult verifyNoSharedProgramChannels(DeviceOp device) {
  std::map<std::tuple<Operation *, int, int, DMAChannelDir, int>,
           std::pair<DMAStartOp, Operation *>>
      starts;
  for (DmaBody program : device.getOps<DmaBody>()) {
    Operation *tile = cast<TileElement>(*program).getTile().getDefiningOp();
    auto like = dyn_cast_or_null<TileLike>(tile);
    std::optional<int> col = like ? like.tryGetCol() : std::nullopt;
    std::optional<int> row = like ? like.tryGetRow() : std::nullopt;
    Operation *key = col && row ? nullptr : tile;
    for (DMAStartOp start : program.getDmaBody().getOps<DMAStartOp>()) {
      if (start.getEndpoint())
        continue;
      auto [it, added] =
          starts.try_emplace({key, col.value_or(-1), row.value_or(-1),
                              start.getChannelDir(), start.getChannelIndex()},
                             start, program);
      if (added || it->second.second == program)
        continue;
      InFlightDiagnostic diag =
          start.emitOpError()
          << stringifyDMAChannelDir(start.getChannelDir()) << " channel "
          << start.getChannelIndex()
          << " is started by another DMA program on this tile too";
      diag.attachNote(it->second.first.getLoc()) << "the other start is here";
      return failure();
    }
  }
  return success();
}

// Rejects two aie.flows into one port and a packet flow sharing an endpoint
// with an aie.flow: a circuit sends every word from its source, packets
// included, and its destination takes words from nothing else.
LogicalResult verifyNoSharedCircuitPorts(DeviceOp device) {
  std::map<PortKey, FlowOp> circuitSources, circuitDests;
  for (FlowOp flow : device.getOps<FlowOp>()) {
    std::optional<PortKey> src = tryGetPortKey(
        flow.getSource(), flow.getSourceBundle(), flow.getSourceChannel());
    std::optional<PortKey> dst = tryGetPortKey(
        flow.getDest(), flow.getDestBundle(), flow.getDestChannel());
    if (src)
      circuitSources.try_emplace(*src, flow);
    if (!dst)
      continue;
    auto [it, inserted] = circuitDests.try_emplace(*dst, flow);
    if (inserted)
      continue;
    InFlightDiagnostic diag =
        flow.emitOpError()
        << "ends at " << to_string(*dst)
        << ", where another circuit flow ends; a port takes one circuit";
    diag.attachNote(it->second.getLoc()) << "the other circuit flow is here";
    return failure();
  }
  for (PacketFlowOp packetFlow : device.getOps<PacketFlowOp>()) {
    Region &body = packetFlow.getPorts();
    if (body.empty())
      continue;
    for (Operation &op : body.front()) {
      std::optional<PortKey> port;
      std::map<PortKey, FlowOp> *circuits = nullptr;
      StringRef role;
      if (auto source = dyn_cast<PacketSourceOp>(op)) {
        port = tryGetPortKey(source.getTile(), source.getBundle(),
                             source.getChannel());
        circuits = &circuitSources;
        role = "starts";
      } else if (auto dest = dyn_cast<PacketDestOp>(op)) {
        port =
            tryGetPortKey(dest.getTile(), dest.getBundle(), dest.getChannel());
        circuits = &circuitDests;
        role = "ends";
      }
      if (!port)
        continue;
      auto it = circuits->find(*port);
      if (it == circuits->end())
        continue;
      InFlightDiagnostic diag =
          packetFlow.emitOpError()
          << role << " at " << to_string(*port) << ", where a circuit flow "
          << role << "; a port carries either one circuit or packets";
      diag.attachNote(it->second.getLoc()) << "the circuit flow is here";
      return failure();
    }
  }
  return success();
}

LogicalResult verifyNoSharedCircuitViaEgresses(DeviceOp device) {
  enum class ClaimKind { FlowDest, PacketDest, Connect, MasterSet, Via };
  struct Claim {
    Operation *op;
    ClaimKind kind;
    size_t viaIndex = 0;
  };
  std::map<PortKey, Claim> claimedEgresses;

  auto addInterconnectClaims = [&](auto interconnect) {
    Value tile = interconnect.getTile();
    for (ConnectOp connect :
         interconnect.getConnections().template getOps<ConnectOp>()) {
      Port dest = connect.destPort();
      if (std::optional<PortKey> port =
              tryGetPortKey(tile, dest.bundle, dest.channel))
        claimedEgresses.try_emplace(*port, Claim{connect, ClaimKind::Connect});
    }
    for (MasterSetOp masterSet :
         interconnect.getConnections().template getOps<MasterSetOp>()) {
      Port dest = masterSet.destPort();
      if (std::optional<PortKey> port =
              tryGetPortKey(tile, dest.bundle, dest.channel))
        claimedEgresses.try_emplace(*port,
                                    Claim{masterSet, ClaimKind::MasterSet});
    }
  };
  for (SwitchboxOp switchbox : device.getOps<SwitchboxOp>())
    addInterconnectClaims(switchbox);
  for (ShimMuxOp shimMux : device.getOps<ShimMuxOp>())
    addInterconnectClaims(shimMux);
  for (FlowOp flow : device.getOps<FlowOp>()) {
    if (std::optional<PortKey> dest = tryGetPortKey(
            flow.getDest(), flow.getDestBundle(), flow.getDestChannel()))
      claimedEgresses.try_emplace(*dest, Claim{flow, ClaimKind::FlowDest});
  }
  for (PacketFlowOp packetFlow : device.getOps<PacketFlowOp>()) {
    for (PacketDestOp dest : packetFlow.getPorts().getOps<PacketDestOp>()) {
      if (std::optional<PortKey> port = tryGetPortKey(
              dest.getTile(), dest.getBundle(), dest.getChannel()))
        claimedEgresses.try_emplace(*port, Claim{dest, ClaimKind::PacketDest});
    }
  }

  WalkResult result = device.walk([&](FlowOp flow) {
    ArrayRef<int32_t> bundles =
        flow.getViaEgressBundlesAttr()
            ? flow.getViaEgressBundlesAttr().asArrayRef()
            : ArrayRef<int32_t>();
    ArrayRef<int32_t> channels =
        flow.getViaEgressChannelsAttr()
            ? flow.getViaEgressChannelsAttr().asArrayRef()
            : ArrayRef<int32_t>();
    if (bundles.size() != flow.getVias().size() ||
        channels.size() != flow.getVias().size()) {
      return WalkResult::advance();
    }
    for (auto [index, via] : llvm::enumerate(flow.getVias())) {
      std::optional<PortKey> egress = tryGetPortKey(
          via, static_cast<WireBundle>(bundles[index]), channels[index]);
      if (!egress) {
        continue;
      }
      Claim viaClaim{flow, ClaimKind::Via, index};
      auto [it, inserted] = claimedEgresses.try_emplace(*egress, viaClaim);
      if (inserted)
        continue;
      if (index + 1 == flow.getVias().size() && it->second.op == flow &&
          it->second.kind == ClaimKind::FlowDest) {
        it->second = viaClaim;
        continue;
      }
      InFlightDiagnostic diag = flow.emitOpError()
                                << "via " << index << " claims circuit egress "
                                << to_string(*egress)
                                << ", which another operation already claims";
      Diagnostic &note = diag.attachNote(it->second.op->getLoc());
      switch (it->second.kind) {
      case ClaimKind::FlowDest:
        note << "a circuit flow ends at the same port";
        break;
      case ClaimKind::PacketDest:
        note << "a packet flow ends at the same port";
        break;
      case ClaimKind::Connect:
        note << "a fixed connect drives the same port";
        break;
      case ClaimKind::MasterSet:
        note << "a fixed master set drives the same port";
        break;
      case ClaimKind::Via:
        note << "via " << it->second.viaIndex
             << " claims the same circuit egress";
        break;
      }
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

// `mlir::detail::verifySymbolTable` compares names carried by `Symbol` ops.
// `aie.buffer`, `aie.external_buffer`, `aie.lock` and `aie.dma` name themselves
// with `sym_name` but define an SSA value, so they are not `Symbol` ops and
// their names escape that check. `lookupNamedOpIn` resolves them by name, so a
// repeated name would bind every reference to whichever op comes first.
LogicalResult verifyNoDuplicateNames(Operation *symbolTableOp) {
  if (symbolTableOp->getNumRegions() == 0 ||
      symbolTableOp->getRegion(0).empty()) {
    return success();
  }
  DenseMap<StringAttr, Operation *> nameSeen;
  for (Operation &op : symbolTableOp->getRegion(0).front()) {
    auto name = op.getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName());
    if (!name) {
      continue;
    }
    auto [it, inserted] = nameSeen.try_emplace(name, &op);
    if (inserted) {
      continue;
    }
    // Leave a pair of `Symbol` ops to `verifySymbolTable`, which runs after the
    // body and so lets the body ops report about themselves first.
    if (isa<SymbolOpInterface>(op) && isa<SymbolOpInterface>(it->second)) {
      continue;
    }
    InFlightDiagnostic diag = op.emitError() << "redefinition of symbol named '"
                                             << name.getValue() << "'";
    diag.attachNote(it->second->getLoc())
        << "see existing symbol definition here";
    return failure();
  }
  return success();
}

} // namespace

LogicalResult DeviceOp::verify() {
  // Cores and flows are the device's own ops, as the router and the CDO read
  // them; a walk would also visit every op of the runtime sequences.
  //
  // A compute tile has exactly one core in hardware, so at most one aie.core
  // may resolve to any given (col, row). Cores whose tile is a logical_tile
  // with unspecified coordinates are skipped here — they cannot collide until
  // --aie-place-tiles assigns them a position, at which point this same check
  // runs again on the resulting aie.tile coordinates.
  DenseMap<TileID, CoreOp> coreAtTile;
  for (CoreOp core : getOps<CoreOp>()) {
    auto tile =
        llvm::dyn_cast_or_null<TileLike>(core.getTile().getDefiningOp());
    if (!tile)
      continue;
    std::optional<int> col = tile.tryGetCol();
    std::optional<int> row = tile.tryGetRow();
    if (!col || !row)
      continue;
    TileID id{*col, *row};
    auto [it, inserted] = coreAtTile.try_emplace(id, core);
    if (!inserted) {
      InFlightDiagnostic diag =
          core.emitOpError()
          << "tile (" << *col << ", " << *row
          << ") already has a core; each compute tile can host only one core";
      diag.attachNote(it->second.getLoc()) << "the other core is here";
      return failure();
    }
  }

  // A flow declared twice is always a mistake, and one that is otherwise only
  // noticed (if at all) as unexplained routing pressure much later on.
  if (failed(verifyNoDuplicateFlows(*this)))
    return failure();
  if (failed(verifyNoDuplicatePacketFlows(*this)))
    return failure();
  if (failed(verifyNoSharedCircuitPorts(*this)))
    return failure();
  if (failed(verifyNoSharedProgramChannels(*this)))
    return failure();
  if (failed(verifyNoSharedCircuitViaEgresses(*this))) {
    return failure();
  }

  if (failed(verifyNoDuplicateNames(*this))) {
    return failure();
  }

  return success();
}

LogicalResult DeviceOp::verifyRegions() {
  // Region verification follows all child invariants, including the joined
  // verification of isolated children. Named uses may safely inspect forward
  // definitions here. The collection belongs only to this verification sweep.
  NamedOpTableCollection names;
  WalkResult result = getOperation()->walk<WalkOrder::PreOrder>(
      [&](Operation *op) -> WalkResult {
        if (op != getOperation() && isa<DeviceOp>(op))
          return WalkResult::skip();
        if (auto user = dyn_cast<NamedOpUserOpInterface>(op))
          if (failed(user.verifyNamedOpUses(names)))
            return WalkResult::interrupt();
        return WalkResult::advance();
      });
  return failure(result.wasInterrupted());
}

const AIETargetModel &DeviceOp::getTargetModel() {
  return xilinx::AIE::getTargetModel(getDevice());
}

xilinx::AIE::DeviceOp DeviceOp::getForSymbolInModule(mlir::ModuleOp module,
                                                     llvm::StringRef symbol) {
  DeviceOp deviceOp;
  if (symbol.empty()) {
    // If no device name is given, assume 'main'
    symbol = "main";
  }
  Operation *maybeDeviceOp = mlir::SymbolTable::lookupSymbolIn(module, symbol);
  if (!maybeDeviceOp) {
    return nullptr;
  }
  deviceOp = llvm::dyn_cast<DeviceOp>(maybeDeviceOp);
  return deviceOp;
}

xilinx::AIE::DeviceOp
DeviceOp::getForSymbolInModuleOrError(mlir::ModuleOp module,
                                      llvm::StringRef symbol) {
  DeviceOp deviceOp = getForSymbolInModule(module, symbol);
  if (!deviceOp) {
    if (!symbol.empty()) {
      module.emitError("No such device: ") << symbol;
    } else {
      module.emitError("No 'main' device in module");
    }
  }
  return deviceOp;
}

//===----------------------------------------------------------------------===//
// TileElement
//===----------------------------------------------------------------------===//

TileOp TileElement::tryGetTileOp() {
  auto element = cast<TileElement>(this->getOperation());
  return dyn_cast_or_null<TileOp>(element.getTile().getDefiningOp());
}

TileOp TileElement::getTileOp() {
  if (auto tileOp = tryGetTileOp())
    return tileOp;
  llvm::report_fatal_error("Calling getTileOp requires TileOp.");
}

//===----------------------------------------------------------------------===//
// LogicalTileOp
//===----------------------------------------------------------------------===//

LogicalResult LogicalTileOp::verify() {
  if (failed(verifyAssignedPacket(
          *this, (*this)->getAttrOfType<PacketInfoAttr>("controller_id"),
          "controller_id")))
    return failure();
  const auto &targetModel = getTargetModel(*this);
  int columns = targetModel.columns();
  int rows = targetModel.rows();

  // Only verify col/row bounds if they are specified
  if (auto col = getCol()) {
    if (*col >= columns)
      return emitOpError("column index (")
             << *col
             << ") must be less than the number of columns in the device ("
             << columns << ")";
  }
  if (auto row = getRow()) {
    if (*row >= rows)
      return emitOpError("row index (")
             << *row << ") must be less than the number of rows in the device ("
             << rows << ")";
  }

  // Check that the specified tile type exists on the target device
  AIETileType tileType = getTileType();
  bool tileTypeExists = false;
  for (int col = 0; col < columns && !tileTypeExists; col++) {
    for (int row = 0; row < rows && !tileTypeExists; row++) {
      if (targetModel.getTileType(col, row) == tileType)
        tileTypeExists = true;
    }
  }
  if (!tileTypeExists) {
    return emitOpError("tile type '")
           << stringifyAIETileType(tileType)
           << "' does not exist on the target device";
  }

  // Check logical tile type matches coordinates on device
  // Only validate when both col and row are specified
  if (auto col = tryGetCol()) {
    if (auto row = tryGetRow()) {
      if (targetModel.getTileType(*col, *row) != tileType) {
        return emitOpError("declared logical tile type does not match "
                           "the tile type at coordinates (")
               << *col << ", " << *row << ")";
      }
    }
  }

  return success();
}

TileID LogicalTileOp::getCanonicalTileID() {
  const auto &targetModel = getTargetModel(*this);

  // If col and row are both specified, use them directly
  std::optional<int32_t> col = getCol();
  std::optional<int32_t> row = getRow();
  if (col.has_value() && row.has_value())
    return {*col, *row};

  // Otherwise, find a representative tile of the given type
  AIETileType tileType = getTileType();
  for (int col = 0; col < targetModel.columns(); col++) {
    for (int row = 0; row < targetModel.rows(); row++) {
      if (targetModel.getTileType(col, row) == tileType) {
        return {col, row};
      }
    }
  }
  llvm_unreachable("No tile of matching tile type found in AIE device");
}

size_t LogicalTileOp::getNumSourceConnections(WireBundle bundle) {
  const auto &targetModel = getTargetModel(*this);
  TileID tile = getCanonicalTileID();

  if (bundle == WireBundle::Core || bundle == WireBundle::DMA) {
    // Note dest is correct here, since direction is reversed.
    if (targetModel.hasShimMux(tile.col, tile.row))
      return targetModel.getNumDestShimMuxConnections(tile.col, tile.row,
                                                      bundle);
    return targetModel.getNumDestSwitchboxConnections(tile.col, tile.row,
                                                      bundle);
  }
  return 0;
}

size_t LogicalTileOp::getNumDestConnections(WireBundle bundle) {
  const auto &targetModel = getTargetModel(*this);
  TileID tile = getCanonicalTileID();

  if (bundle == WireBundle::Core || bundle == WireBundle::DMA) {
    // Note source is correct here, since direction is reversed.
    if (targetModel.hasShimMux(tile.col, tile.row))
      return targetModel.getNumSourceShimMuxConnections(tile.col, tile.row,
                                                        bundle);
    return targetModel.getNumSourceSwitchboxConnections(tile.col, tile.row,
                                                        bundle);
  }
  return 0;
}

std::optional<int> LogicalTileOp::tryGetCol() {
  if (auto col = getCol())
    return col;
  return std::nullopt;
}

std::optional<int> LogicalTileOp::tryGetRow() {
  if (auto row = getRow())
    return row;
  return std::nullopt;
}

//===----------------------------------------------------------------------===//
// Custom Printer and Parser for LogicalTileOp
//===----------------------------------------------------------------------===//

ParseResult LogicalTileOp::parse(OpAsmParser &parser, OperationState &result) {
  AIETileType tileType;
  if (parser.parseLess())
    return failure();

  StringRef tileTypeStr;
  if (parser.parseKeyword(&tileTypeStr))
    return failure();

  auto tileTypeOpt = symbolizeAIETileType(tileTypeStr);
  if (!tileTypeOpt)
    return parser.emitError(parser.getCurrentLocation(),
                            "unknown logical tile type: ")
           << tileTypeStr;
  tileType = *tileTypeOpt;

  if (parser.parseGreater())
    return failure();

  if (parser.parseLParen())
    return failure();

  std::optional<int32_t> col;
  if (succeeded(parser.parseOptionalQuestion())) {
    // col is unspecified
  } else {
    int32_t colVal;
    if (parser.parseInteger(colVal))
      return failure();
    col = colVal;
  }

  if (parser.parseComma())
    return failure();

  std::optional<int32_t> row;
  if (succeeded(parser.parseOptionalQuestion())) {
    // row is unspecified
  } else {
    int32_t rowVal;
    if (parser.parseInteger(rowVal))
      return failure();
    row = rowVal;
  }

  if (parser.parseRParen())
    return failure();

  // Parse optional attributes
  if (parser.parseOptionalAttrDict(result.attributes))
    return failure();

  // Add the parsed attributes to the result
  result.getOrAddProperties<LogicalTileOp::Properties>().tile_type =
      AIETileTypeAttr::get(parser.getContext(), tileType);
  if (col)
    result.getOrAddProperties<LogicalTileOp::Properties>().col =
        parser.getBuilder().getI32IntegerAttr(*col);
  if (row)
    result.getOrAddProperties<LogicalTileOp::Properties>().row =
        parser.getBuilder().getI32IntegerAttr(*row);

  // Add result type (index)
  result.addTypes(parser.getBuilder().getIndexType());

  return success();
}

void LogicalTileOp::print(OpAsmPrinter &printer) {
  printer << "<" << stringifyAIETileType(getTileType()) << ">";

  printer << "(";
  if (auto col = getCol())
    printer << *col;
  else
    printer << "?";
  printer << ", ";
  if (auto row = getRow())
    printer << *row;
  else
    printer << "?";
  printer << ")";

  SmallVector<StringRef, 3> elidedAttrs = {"tile_type", "col", "row"};
  printer.printOptionalAttrDict((*this)->getAttrs(), elidedAttrs);
}

//===----------------------------------------------------------------------===//
// TileOp
//===----------------------------------------------------------------------===//

LogicalResult TileOp::verify() {
  if (failed(verifyAssignedPacket(
          *this, (*this)->getAttrOfType<PacketInfoAttr>("controller_id"),
          "controller_id")))
    return failure();
  const auto &targetModel = getTargetModel(*this);
  int columns = targetModel.columns();
  int rows = targetModel.rows();
  if (colIndex() >= columns)
    return emitOpError("column index (")
           << colIndex()
           << ") must be less than the number of columns in the device ("
           << columns << ")";
  if (rowIndex() >= rows)
    return emitOpError("row index (")
           << rowIndex()
           << ") must be less than the number of rows in the device (" << rows
           << ")";

  auto users = getResult().getUsers();
  bool found = false;
  for (auto *user : users) {
    if (llvm::isa<SwitchboxOp>(*user)) {
      if (found)
        return emitOpError("can only have one switchbox");
      found = true;
    }
  }

  return success();
}

size_t TileOp::getNumSourceConnections(WireBundle bundle) {
  const auto &targetModel = getTargetModel(*this);
  if (bundle == WireBundle::Core || bundle == WireBundle::DMA)
  // Note dest is correct here, since direction is reversed.
  {
    // Note dest is correct here, since direction is reversed.
    if (targetModel.hasShimMux(getCol(), getRow()))
      return targetModel.getNumDestShimMuxConnections(getCol(), getRow(),
                                                      bundle);
    return targetModel.getNumDestSwitchboxConnections(getCol(), getRow(),
                                                      bundle);
  }
  return 0;
}

size_t TileOp::getNumDestConnections(WireBundle bundle) {
  const auto &targetModel = getTargetModel(*this);
  if (bundle == WireBundle::Core || bundle == WireBundle::DMA)
  // Note source is correct here, since direction is reversed.
  {
    // Note source is correct here, since direction is reversed.
    if (targetModel.hasShimMux(getCol(), getRow()))
      return targetModel.getNumSourceShimMuxConnections(getCol(), getRow(),
                                                        bundle);
    return targetModel.getNumSourceSwitchboxConnections(getCol(), getRow(),
                                                        bundle);
  }
  return 0;
}

std::optional<int> TileOp::tryGetCol() { return getCol(); }
std::optional<int> TileOp::tryGetRow() { return getRow(); }

AIETileType TileOp::getTileType() {
  const auto &targetModel = getTargetModel(*this);
  return targetModel.getTileType(getCol(), getRow());
}

static bool isLegalTileConnection(TileOp tile,
                                  const AIETargetModel &targetModel,
                                  MasterSetOp masterOp, PacketRulesOp slaveOp) {
  auto srcBundle = slaveOp.sourcePort().bundle;
  auto srcChan = slaveOp.sourcePort().channel;
  auto dstBundle = masterOp.destPort().bundle;
  auto dstChan = masterOp.destPort().channel;
  return targetModel.isLegalTileConnection(
      tile.colIndex(), tile.rowIndex(), srcBundle, srcChan, dstBundle, dstChan);
}

static bool isLegalTileConnection(TileOp tile,
                                  const AIETargetModel &targetModel,
                                  ConnectOp connectOp) {
  auto srcBundle = connectOp.getSourceBundle();
  auto srcChan = connectOp.getSourceChannel();
  auto dstBundle = connectOp.getDestBundle();
  auto dstChan = connectOp.getDestChannel();
  return targetModel.isLegalTileConnection(
      tile.colIndex(), tile.rowIndex(), srcBundle, srcChan, dstBundle, dstChan);
}

TileOp TileOp::getOrCreate(mlir::OpBuilder builder, DeviceOp device, int col,
                           int row, std::optional<mlir::Location> loc) {
  TileOp tile = nullptr;
  // Find matching predefined tile at device top level, ...
  for (auto t : device.getOps<AIE::TileOp>()) {
    if (t.getRow() == row && t.getCol() == col) {
      tile = t;
      break;
    }
  }
  // ... or if undefined, create a new tile op
  if (!tile) {
    OpBuilder::InsertionGuard guard(builder);
    mlir::Block &device_start_block = *device.getBodyRegion().begin();
    builder.setInsertionPointToStart(&device_start_block);
    tile = TileOp::create(builder, loc.value_or(device.getLoc()),
                          builder.getIndexType(), col, row);
  }
  return tile;
}

//===----------------------------------------------------------------------===//
// ShimMuxOp
//===----------------------------------------------------------------------===//

LogicalResult ShimMuxOp::verify() {
  // The port/connection checks below are keyed off the target model for a
  // placed tile. Before --aie-place-tiles the tile is still an
  // aie.logical_tile, so defer those checks to the post-placement re-verify --
  // mirroring SwitchboxOp::verify and the UsesAreAccessible trait.
  if (!isa<TileOp>(getTile().getDefiningOp()))
    return success();

  TileOp tile = getTileOp();
  if (!getTargetModel(*this).hasShimMux(tile.getCol(), tile.getRow()))
    return emitOpError("tile (")
           << tile.getCol() << ", " << tile.getRow()
           << ") has no shim mux: its DMA connects to the switchbox "
              "directly";

  Region &body = getConnections();
  DenseSet<Port> destset;
  if (body.empty())
    return emitOpError("should have non-empty body");

  for (auto &ops : body.front()) {
    if (auto connectOp = dyn_cast<ConnectOp>(ops)) {
      Port dest = {connectOp.getDestBundle(), connectOp.destIndex()};
      if (destset.count(dest))
        return connectOp.emitOpError("targets same destination ")
               << stringifyWireBundle(dest.bundle) << ": " << dest.channel
               << " as another connect operation";
      destset.insert(dest);
    } else if (isa<EndOp>(ops)) {
      // continue;
    } else {
      return ops.emitOpError("cannot be contained in a Switchbox op");
    }
  }
  return success();
}

size_t ShimMuxOp::getNumSourceConnections(WireBundle bundle) {
  auto tile = getTileOp();
  const auto &targetModel = getTargetModel(*this);
  return targetModel.getNumSourceShimMuxConnections(tile.getCol(),
                                                    tile.getRow(), bundle);
}

size_t ShimMuxOp::getNumDestConnections(WireBundle bundle) {
  auto tile = getTileOp();
  const auto &targetModel = getTargetModel(*this);
  return targetModel.getNumDestShimMuxConnections(tile.getCol(), tile.getRow(),
                                                  bundle);
}

//===----------------------------------------------------------------------===//
// ShimDMAOp
//===----------------------------------------------------------------------===//

LogicalResult ShimDMAOp::verify() {
  if (HasSomeTerminator<DMAStartOp, NextBDOp, EndOp>::verifyTrait(*this)
          .failed())
    return failure();
  return success();
}

TileOp ShimDMAOp::getTileOp() {
  return cast<TileElement>(this->getOperation()).getTileOp();
}

LogicalResult PacketRulesOp::verify() {
  if (Region &body = getRules(); body.empty())
    return emitOpError("should have non-empty body");
  return success();
}

LogicalResult MasterSetOp::verify() {
  int arbiter = -1;
  for (auto val : getAmsels()) {
    auto amsel = dyn_cast_if_present<AMSelOp>(val.getDefiningOp());
    if (!amsel)
      return emitOpError("amsel operand must be produced by an 'aie.amsel' op");
    if (arbiter != -1 && arbiter != amsel.arbiterIndex())
      return emitOpError("a master port can only be tied to one arbiter");
    arbiter = amsel.arbiterIndex();
  }
  return success();
}

bool MasterSetOp::keepsPktHeader() {
  return AIE::keepsPktHeader(
      (*this)->getParentOfType<SwitchboxOp>().getTileOp().getTileID(),
      destPort(), getKeepPktHeader());
}

bool xilinx::AIE::keepsPktHeader(TileID tile, Port master,
                                 std::optional<bool> keep) {
  if (keep)
    return *keep;
  return master.bundle != WireBundle::DMA &&
         (tile.row != 0 || master.bundle != WireBundle::South);
}

// A Core or DMA port a flow starts or ends at on a placed tile must exist
// there, as must a NOC or PLIO port on a shim without a shim mux. The placer
// checks logical tiles' channel budgets.
static LogicalResult verifyFlowEndpoint(Operation *op, Value tile, Port port,
                                        bool isSource) {
  if (!isa_and_nonnull<TileLike>(tile.getDefiningOp()))
    return op->emitOpError(
        "tile operand is not an aie.tile or aie.logical_tile");
  bool shimPort =
      port.bundle == WireBundle::NOC || port.bundle == WireBundle::PLIO;
  if (port.bundle != WireBundle::Core && port.bundle != WireBundle::DMA &&
      !shimPort)
    return success();
  auto tileOp = dyn_cast_or_null<TileOp>(tile.getDefiningOp());
  if (!tileOp)
    return success();
  size_t channels;
  if (shimPort) {
    const auto &targetModel = getTargetModel(op);
    int col = tileOp.getCol(), row = tileOp.getRow();
    if (!targetModel.isShimNOCorPLTile(col, row) ||
        targetModel.hasShimMux(col, row))
      return success();
    channels =
        isSource
            ? targetModel.getNumSourceSwitchboxConnections(col, row,
                                                           port.bundle)
            : targetModel.getNumDestSwitchboxConnections(col, row, port.bundle);
  } else {
    channels = isSource ? tileOp.getNumDestConnections(port.bundle)
                        : tileOp.getNumSourceConnections(port.bundle);
  }
  if (static_cast<size_t>(port.channel) < channels)
    return success();
  return op->emitOpError() << (isSource ? "source " : "destination ")
                           << stringifyWireBundle(port.bundle) << ":"
                           << port.channel << " does not exist: tile ("
                           << tileOp.getCol() << ", " << tileOp.getRow()
                           << ") has " << channels << " "
                           << stringifyWireBundle(port.bundle) << " port"
                           << (channels == 1 ? "" : "s")
                           << (isSource ? " into" : " out of")
                           << " its stream switch";
}

static LogicalResult verifyFlowVias(Operation *op, OperandRange vias,
                                    DenseI32ArrayAttr ingressBundles,
                                    DenseI32ArrayAttr ingressChannels,
                                    DenseI32ArrayAttr egressBundles,
                                    DenseI32ArrayAttr egressChannels) {
  size_t numVias = vias.size();
  DenseI32ArrayAttr arrays[] = {ingressBundles, ingressChannels, egressBundles,
                                egressChannels};
  for (DenseI32ArrayAttr array : arrays) {
    size_t size = array ? array.size() : 0;
    if (size != numVias) {
      return op->emitOpError("has ")
             << numVias << " via tile(s) but a via port array of size " << size;
    }
  }
  if (numVias == 0) {
    return success();
  }

  for (auto [index, via] : llvm::enumerate(vias)) {
    if (!isa_and_nonnull<TileLike>(via.getDefiningOp())) {
      return op->emitOpError("has via operand at index ")
             << index << " that is not defined by a tile-like operation";
    }
  }

  auto verifyBundles = [&](DenseI32ArrayAttr bundles,
                           StringRef direction) -> LogicalResult {
    for (auto [index, bundle] : llvm::enumerate(bundles.asArrayRef())) {
      if (bundle < 0 ||
          bundle > static_cast<int32_t>(getMaxEnumValForWireBundle())) {
        return op->emitOpError("has invalid via ")
               << direction << " bundle " << bundle << " at index " << index;
      }
    }
    return success();
  };
  auto verifyChannels = [&](DenseI32ArrayAttr channels,
                            StringRef direction) -> LogicalResult {
    for (auto [index, channel] : llvm::enumerate(channels.asArrayRef())) {
      if (channel < 0) {
        return op->emitOpError("has negative via ")
               << direction << " channel " << channel << " at index " << index;
      }
    }
    return success();
  };
  if (failed(verifyBundles(ingressBundles, "ingress")) ||
      failed(verifyChannels(ingressChannels, "ingress")) ||
      failed(verifyBundles(egressBundles, "egress")) ||
      failed(verifyChannels(egressChannels, "egress"))) {
    return failure();
  }
  return success();
}

LogicalResult FlowOp::verify() {
  if (failed(verifyFlowEndpoint(*this, getSource(),
                                {getSourceBundle(), sourceIndex()}, true)))
    return failure();
  if (failed(verifyFlowEndpoint(*this, getDest(),
                                {getDestBundle(), destIndex()}, false))) {
    return failure();
  }

  return verifyFlowVias(*this, getVias(), getViaIngressBundlesAttr(),
                        getViaIngressChannelsAttr(), getViaEgressBundlesAttr(),
                        getViaEgressChannelsAttr());
}

LogicalResult PacketSourceOp::verify() {
  return verifyFlowEndpoint(*this, getTile(), port(), true);
}

LogicalResult PacketDestOp::verify() {
  return verifyFlowEndpoint(*this, getTile(), port(), false);
}

LogicalResult PacketFlowOp::verify() {
  Region &body = getPorts();
  if (body.empty())
    return emitOpError("should have non-empty body");

  int numSources = 0, numDests = 0;
  for (auto &ops : body.front()) {
    if (!isa<PacketSourceOp, PacketDestOp, EndOp>(ops))
      return ops.emitOpError("cannot be contained in a PacketFlow op");
    if (isa<PacketSourceOp>(ops))
      ++numSources;
    if (isa<PacketDestOp>(ops))
      ++numDests;
  }

  if (numSources < 1)
    return emitOpError("must have at least one aie.packet_source");
  if (numDests < 1)
    return emitOpError("must have at least one aie.packet_dest");
  if (!getVias().empty() && numSources != 1) {
    return emitOpError(
        "with via waypoints must have exactly one aie.packet_source");
  }
  if (!getVias().empty() && numDests != 1) {
    return emitOpError(
        "with via waypoints must have exactly one aie.packet_dest");
  }

  uint8_t id = getID();
  if (uint32_t maxId = getTargetModel(getOperation()).getMaxPacketId();
      id > maxId)
    return emitOpError("packet id ")
           << static_cast<int>(id) << " exceeds the maximum of " << maxId;

  // A slave port accepts a packet when `incoming & mask == ID`, so a bit set
  // in ID and clear in the mask rejects every packet.
  if (std::optional<uint8_t> mask = getMask()) {
    if ((id & *mask) != id) {
      return emitOpError("has ID 0x")
             << llvm::utohexstr(id) << " outside mask 0x"
             << llvm::utohexstr(*mask) << ", which no packet can match";
    }
  }

  return verifyFlowVias(*this, getVias(), getViaIngressBundlesAttr(),
                        getViaIngressChannelsAttr(), getViaEgressBundlesAttr(),
                        getViaEgressChannelsAttr());
}

//===----------------------------------------------------------------------===//
// CoreOp
//===----------------------------------------------------------------------===//

/// The channels a core's own tile has in `direction`.
static uint32_t channelsOfOwnTile(TileOp tile, DMAChannelDir direction,
                                  const AIETargetModel &targetModel) {
  return targetModel.getNumDMAChannels(tile.getCol(), tile.getRow(), direction);
}

LogicalResult DmaPushQueueOp::verify() {
  if (getOutOfOrder() && getDirection() != DMAChannelDir::S2MM)
    return emitOpError("out_of_order is only supported on S2MM channels");
  if (getBdId().has_value() == getBdTag().has_value())
    return emitOpError("names the descriptor it pushes either by bd_id or, "
                       "before aie-assign-bd-ids runs, by bd_tag");
  auto core = (*this)->getParentOfType<CoreOp>();
  const AIETargetModel &targetModel = getTargetModel(*this);
  if (auto tile = core.getTile().getDefiningOp<TileOp>()) {
    uint32_t channels = channelsOfOwnTile(tile, getDirection(), targetModel);
    if (getChannel() >= static_cast<int32_t>(channels))
      return emitOpError("pushes onto ")
             << stringifyDMAChannelDir(getDirection()) << " channel "
             << getChannel() << ", but tile (" << tile.getCol() << ", "
             << tile.getRow() << ") has " << channels;
  }
  uint32_t maxRepeat = targetModel.getMaxRepeatCount();
  if (getRepeatCount() < 0 ||
      static_cast<uint32_t>(getRepeatCount()) > maxRepeat)
    return emitOpError("repeat_count must be in [0, ") << maxRepeat << "]";
  return success();
}

LogicalResult DmaPollForQueueSpaceOp::verify() {
  auto core = (*this)->getParentOfType<CoreOp>();
  const AIETargetModel &targetModel = getTargetModel(*this);
  if (auto tile = core.getTile().getDefiningOp<TileOp>()) {
    uint32_t channels = channelsOfOwnTile(tile, getDirection(), targetModel);
    if (getChannel() >= static_cast<int32_t>(channels))
      return emitOpError("waits on ")
             << stringifyDMAChannelDir(getDirection()) << " channel "
             << getChannel() << ", but tile (" << tile.getCol() << ", "
             << tile.getRow() << ") has " << channels;
  }
  if (targetModel.getDmaTaskQueueDepth() == 0)
    return emitOpError("waits on a task queue, which this device has none of");
  return success();
}

LogicalResult CoreOp::verify() {
  if (getBody().empty())
    return emitOpError("should have non-empty body");
  if (getElfFile()) {
    // If an ELF file is specified, no MLIR body is allowed (to remove
    // ambiguity); the ELF file will fully dictate what runs on the
    // core and any MLIR would be ignored.
    if (!isEmpty()) {
      return emitOpError(
          "When `elf_file` attribute is specified, core body must be empty "
          "(consist of exactly one `aie.end` op).");
    }
  }
  if (getLinkWith() && getLinkFiles())
    return emitOpError(
        "cannot specify both 'link_with' (deprecated) and 'link_files' "
        "on the same core; run aie-assign-core-link-files to migrate");
  if (getLinkWith() && getLinkMergeFiles())
    return emitOpError(
        "cannot specify both 'link_with' (deprecated) and 'link_merge_files' "
        "on the same core; run aie-assign-core-link-files to migrate");
  // An artifact is either merged into the core's LLVM module or handed to the
  // final link, never both: doing both would define its symbols twice.
  if (auto linkFiles = getLinkFiles())
    if (auto mergeFiles = getLinkMergeFiles()) {
      llvm::SmallSet<StringRef, 8> linked;
      for (auto f : linkFiles->getAsRange<StringAttr>())
        linked.insert(f.getValue());
      for (auto f : mergeFiles->getAsRange<StringAttr>())
        if (linked.count(f.getValue()))
          return emitOpError("artifact '")
                 << f.getValue()
                 << "' appears in both 'link_files' and 'link_merge_files'; an "
                    "artifact must be either merged or linked, not both";
    }
  // The core's own sections live in a `core_data` aie.buffer, so the buffer
  // verifier covers their placement. Size and measured alignment belong here.
  if (auto measured = getMeasuredDataSize())
    if (auto declared = getDataSize(); declared && *declared < *measured)
      return emitOpError("data_size ")
             << *declared << " is smaller than the " << *measured
             << " bytes this core's linked sections occupy";
  // Where the stack sits. A pin the allocator could never honor is a user
  // constraint, so it is rejected here rather than at placement.
  const auto &targetModel = getTargetModel(*this);
  if (auto summary = getLockAcquiresAttr()) {
    for (LockAcquireAttr acquire : summary.getAcquires()) {
      int32_t column = acquire.getColumn();
      int32_t row = acquire.getRow();
      if (column >= targetModel.columns() || row >= targetModel.rows())
        return emitOpError(
                   "lock_acquires references a tile outside the device: ")
               << "(" << column << ", " << row << ")";
      if (static_cast<uint32_t>(acquire.getLockId()) >=
          targetModel.getNumLocks(column, row))
        return emitOpError("lock_acquires references an invalid lock ID ")
               << acquire.getLockId() << " on tile (" << column << ", " << row
               << ")";
      if (acquire.getAction() == LockAction::AcquireGreaterEqual &&
          !targetModel.hasProperty(AIETargetModel::UsesSemaphoreLocks))
        return emitOpError(
            "lock_acquires uses AcquireGreaterEqual on a target without "
            "semaphore locks");
    }
  }
  int64_t localMem = targetModel.getLocalMemorySize();
  auto validAlignment = [localMem](int64_t alignment) {
    return alignment > 0 && alignment <= localMem &&
           llvm::isPowerOf2_64(alignment);
  };
  if (auto alignment = getMeasuredDataAlignment();
      alignment && !validAlignment(*alignment))
    return emitOpError("measured_data_alignment must be a power of two between "
                       "1 and ")
           << localMem << " bytes";
  if (auto alignments = getMeasuredBankAlignments())
    if (!llvm::all_of(*alignments, validAlignment))
      return emitOpError("measured_bank_alignments must contain only powers of "
                         "two between 1 and ")
             << localMem << " bytes";
  MemoryRun stackRun = getStackRun();
  auto tile = dyn_cast_if_present<TileOp>(getTile().getDefiningOp());
  int64_t numBanks =
      tile ? targetModel.getNumBanks(tile.getCol(), tile.getRow()) : 0;
  int64_t bankSize =
      numBanks > 0 ? targetModel.getLocalMemorySize() / numBanks : 0;
  if (auto bank = getStackBank()) {
    if (tile && *bank >= numBanks)
      return emitOpError("stack_bank ")
             << *bank << " does not exist; this tile has " << numBanks
             << " banks";
    // Bank-specific stack accesses must stay inside the selected bank.
    if (bankSize > 0 && stackRun.size > bankSize)
      return emitOpError("stack_bank pins a ")
             << stackRun.size << "-byte stack to bank " << *bank
             << ", which holds " << bankSize
             << " bytes; omit stack_bank and stack_address for legacy "
                "placement";
    if (getStackAddress() && bankSize > 0 && stackRun.start / bankSize != *bank)
      return emitOpError("stack_address 0x")
             << llvm::utohexstr(stackRun.start) << " lies in bank "
             << stackRun.start / bankSize << ", but stack_bank requests bank "
             << *bank;
    if (getStackAddress() && bankSize > 0 &&
        stackRun.end() > (*bank + 1) * bankSize)
      return emitOpError("a ")
             << stackRun.size << "-byte stack at 0x"
             << llvm::utohexstr(stackRun.start) << " runs past stack_bank "
             << *bank << " (ending at 0x"
             << llvm::utohexstr((*bank + 1) * bankSize) << ")";
  }
  // Checked last so they do not pre-empt the diagnostics above on an op with
  // more than one defect. Size and placement are separate faults: a stack can
  // fit the tile yet be placed so it runs off the end.
  if (stackRun.size >= localMem)
    return emitOpError(getStackSize() ? "stack_size "
                                      : "measured stack requirement ")
           << stackRun.size
           << " leaves no local memory for this tile's buffers (" << localMem
           << " bytes total)";
  if (stackRun.end() > localMem)
    return emitOpError("a ") << stackRun.size << "-byte stack at 0x"
                             << llvm::utohexstr(stackRun.start)
                             << " runs past this tile's local memory ("
                             << localMem << " bytes total)";
  if (getStackAddress() &&
      stackRun.start % targetModel.getCoreStackAlignment() != 0)
    return emitOpError("stack_address must be aligned to ")
           << targetModel.getCoreStackAlignment()
           << " bytes for this target's stack ABI";
  return success();
}

bool CoreOp::isEmpty() {
  Region &body = getBody();
  // Return iff. core body contains exactly one block with exactly one AIE.EndOp
  return (body.hasOneBlock() && body.front().getOperations().size() == 1 &&
          llvm::isa<AIE::EndOp>(body.front().front()));
}

TileOp CoreOp::getTileOp() {
  return cast<TileElement>(this->getOperation()).getTileOp();
}

uint32_t CoreOp::getEffectiveStackSize() {
  if (auto declared = getStackSize())
    return *declared;
  const auto &targetModel = getTargetModel(*this);
  uint32_t fallback = targetModel.getDefaultCoreStackSize();
  if (auto measured = getMeasuredStackSize())
    return std::max<uint32_t>(
        fallback,
        llvm::alignTo(*measured, targetModel.getCoreStackAlignment()));
  return fallback;
}

MemoryRun CoreOp::getStackRun() {
  return {getStackAddress().value_or(0), getEffectiveStackSize()};
}

int64_t CoreOp::getSectionAlignment(std::optional<int32_t> bank) {
  if (!bank)
    return getMeasuredDataAlignment().value_or(1);
  auto alignments = getMeasuredBankAlignments();
  if (alignments && *bank >= 0 &&
      static_cast<size_t>(*bank) < alignments->size())
    return std::max<int64_t>((*alignments)[*bank], 1);
  return 1;
}

SmallVector<BufferOp> CoreOp::getSectionReservationBuffers(
    ArrayRef<CoreSectionReservation> reservations) {
  using Kind = CoreSectionReservation::Kind;
  SmallVector<BufferOp> onTile;
  (*this)->getParentOp()->walk([&](BufferOp buffer) {
    if (buffer.getTile() == getTile())
      onTile.push_back(buffer);
  });
  SmallVector<BufferOp> holders;
  DenseSet<Operation *> claimed;
  for (const CoreSectionReservation &held : reservations) {
    auto holds = [&](BufferOp buffer) {
      if (claimed.contains(buffer) || buffer.getAllocationSize() != held.bytes)
        return false;
      if (held.kind == Kind::DataRegion)
        return static_cast<bool>(buffer.getCoreData());
      return buffer.getBankReserved() &&
             buffer.getAligned() == held.aligned() &&
             (held.kind == Kind::Bank ? buffer.getMemBank() == held.at
                                      : buffer.getAddress() == held.at);
    };
    auto *it = llvm::find_if(onTile, holds);
    holders.push_back(it == onTile.end() ? BufferOp() : *it);
    if (it != onTile.end())
      claimed.insert(*it);
  }
  return holders;
}

SmallVector<CoreSectionReservation> CoreOp::getSectionReservations() {
  using Kind = CoreSectionReservation::Kind;
  SmallVector<CoreSectionReservation> held;
  // A declared data_size wins over the measurement: it is a reservation the
  // design asked for, and may deliberately exceed what this build measures.
  int64_t data = getDataSize().value_or(getMeasuredDataSize().value_or(0));
  if (data > 0)
    held.push_back(
        {Kind::DataRegion, data, 0, getSectionAlignment(std::nullopt)});
  if (auto sizes = getMeasuredBankSizes())
    for (auto [index, size] : llvm::enumerate(*sizes)) {
      auto bank = static_cast<int32_t>(index);
      if (size > 0)
        held.push_back({Kind::Bank, size, bank, getSectionAlignment(bank)});
    }
  if (auto ranges = getMeasuredDataRanges())
    for (size_t i = 0; i + 1 < ranges->size(); i += 2)
      if ((*ranges)[i + 1] > 0)
        held.push_back({Kind::Prebaked, (*ranges)[i + 1], (*ranges)[i]});
  return held;
}

//===----------------------------------------------------------------------===//
// BufferOp
//===----------------------------------------------------------------------===//

int64_t BufferOp::getSectionAlignment() {
  if (!getCoreData() && !getBankReserved())
    return 1;
  for (Operation *user : getTile().getUsers())
    if (auto core = dyn_cast<CoreOp>(user)) {
      if (getCoreData())
        return core.getSectionAlignment(std::nullopt);
      std::optional<int32_t> bank = getMemBank();
      return bank ? core.getSectionAlignment(bank) : 1;
    }
  return 1;
}

int64_t BufferOp::getAllocationSize() {
  return getMemRefSizeInBytes(llvm::cast<MemRefType>(getType()),
                              DataLayout::closest(getOperation()));
}

LogicalResult BufferOp::verify() {
  if (UsesAreAccessible::verifyTrait(*this).failed()) {
    return failure();
  }

  if (auto init = getInitialValue()) {
    auto initType = cast<ShapedType>(init->getType());
    MemRefType type = getType();
    if (initType.getShape() != type.getShape() ||
        initType.getElementType() != type.getElementType())
      return emitOpError("initial value of type ")
             << initType << " does not cover the buffer's " << type;
  }

  if (FlatSymbolRefAttr resident = getResidentAttr()) {
    auto module = (*this)->getParentOfType<mlir::ModuleOp>();
    auto global = dyn_cast_or_null<memref::GlobalOp>(
        module ? SymbolTable::lookupSymbolIn(module, resident.getValue())
               : nullptr);
    if (!global)
      return emitOpError("resident names no memref.global ")
             << resident << " at module scope";
    if (global.getType() != getType())
      return emitOpError("resident ")
             << resident << "'s type " << global.getType()
             << " does not match this buffer's " << getType();
    // Every buffer resident for one global takes its one address: two in a
    // device would overlap.
    if (auto device = (*this)->getParentOfType<DeviceOp>())
      for (BufferOp other : device.getOps<BufferOp>()) {
        if (other == *this)
          break;
        if (other.getResidentAttr() == resident) {
          InFlightDiagnostic diag =
              emitOpError("is a second buffer resident for ")
              << resident << " in its device, which holds one";
          diag.attachNote(other.getLoc()) << "the first";
          return diag;
        }
      }
  }

  // A view of another buffer's bytes, which it lies within.
  if (getAliasOfAttr() || getAliasOffsetAttr()) {
    if (!getAliasOfAttr() || !getAliasOffsetAttr())
      return emitOpError("alias_of and alias_offset come together");
    if (getCoreData() || getBankReserved() || getInitialValue())
      return emitOpError("an alias holds no memory of its own: no core_data, "
                         "bank_reserved or initial_value");
    auto base = lookupNamedOp<BufferOp>(
        (*this)->getParentOfType<DeviceOp>(), getAliasOfAttr().getAttr());
    if (!base)
      return emitOpError("alias_of names no buffer ") << getAliasOfAttr();
    if (base.getAliasOfAttr())
      return emitOpError("alias_of names ")
             << getAliasOfAttr() << ", itself an alias";
    if (base.getTile() != getTile())
      return emitOpError("alias_of names ")
             << getAliasOfAttr() << " on another tile";
    int64_t offset = *getAliasOffset();
    if (offset < 0 || offset + getAllocationSize() > base.getAllocationSize())
      return emitOpError("alias of ")
             << getAllocationSize() << " bytes at byte " << offset << " runs "
             << "past " << getAliasOfAttr() << "'s "
             << base.getAllocationSize();
  }

  // Each marks space held for a different reservation of the core's sections.
  if (getCoreData() && getBankReserved()) {
    return emitOpError("cannot be both core_data and bank_reserved; a buffer "
                       "holds one reservation of a core's sections");
  }

  // A bank pin no placement can satisfy: one its address space excludes, or
  // one past the banks of its tile type.
  if (std::optional<int32_t> memBank = getMemBank()) {
    SmallVector<int, 2> banks = banksFromMemorySpace(getType());
    if (!banks.empty() && !llvm::is_contained(banks, *memBank)) {
      auto diag = emitOpError("has address space for bank ") << banks.front();
      if (banks.size() > 1)
        diag << " or " << banks.back();
      return diag << " but is pinned to bank " << *memBank
                  << ". These constraints disagree";
    }
    if (auto tileLike =
            dyn_cast_if_present<TileLike>(getTile().getDefiningOp());
        tileLike && (tileLike.isCoreTile() || tileLike.isMemTile())) {
      const AIETargetModel &targetModel = getTargetModel(*this);
      std::optional<int> col = tileLike.tryGetCol();
      std::optional<int> row = tileLike.tryGetRow();
      for (int c = 0; !(col && row) && c < targetModel.columns(); ++c)
        for (int r = 0; !(col && row) && r < targetModel.rows(); ++r)
          if (targetModel.getTileType(c, r) == tileLike.getTileType()) {
            col = c;
            row = r;
          }
      if (col && row &&
          (*memBank < 0 ||
           *memBank >=
               static_cast<int32_t>(targetModel.getNumBanks(*col, *row))))
        return emitOpError("mem_bank attribute value is out of range");
    }
  }

  // A logical tile stands for a placement the compiler has yet to choose, so
  // neither check below has a tile to reason about.
  auto tile = dyn_cast_if_present<TileOp>(getTile().getDefiningOp());
  if (!tile) {
    return success();
  }

  // A tile has one data region, so the code that looks the buffer up takes the
  // first match.
  if (getCoreData()) {
    for (Operation *user : tile.getResult().getUsers()) {
      auto other = dyn_cast<BufferOp>(user);
      if (other && other != *this && other.getCoreData()) {
        return emitOpError("is a second core_data buffer on tile (")
               << tile.getCol() << ", " << tile.getRow()
               << "); the core's data region is one extent";
      }
    }
  }

  // A pin the allocator cannot honor: the address is outside the bank, so one
  // of the two is stale. A zero-sized buffer covers no byte, and one at the top
  // of the tile holds the one-past-the-end address, which is in no bank.
  std::optional<int32_t> address = getAddress();
  std::optional<int32_t> memBank = getMemBank();
  if (address && memBank && getAllocationSize() > 0) {
    const auto &targetModel = getTargetModel(*this);
    int64_t numBanks = targetModel.getNumBanks(tile.getCol(), tile.getRow());
    int64_t memSize = tile.isMemTile() ? targetModel.getMemTileSize()
                                       : targetModel.getLocalMemorySize();
    if (numBanks > 0) {
      int64_t bankSize = memSize / numBanks;
      int64_t bankOfAddress = *address / bankSize;
      if (bankOfAddress != *memBank) {
        return emitOpError("address 0x")
               << llvm::utohexstr(*address) << " lies in bank " << bankOfAddress
               << ", but mem_bank requests bank " << *memBank;
      }
    }
  }
  return success();
}

// Peano models a bank as an address space (`aiebase_resources.h`: a..d are
// 5..8, 9..14 are pairs) and schedules loads on the strength of the qualifier,
// while nothing placed the buffer to match. Reading it here makes that
// assumption true rather than merely asserted.
SmallVector<int, 2> xilinx::AIE::banksFromMemorySpace(Type type) {
  auto memref = dyn_cast<MemRefType>(type);
  if (!memref) {
    return {};
  }
  auto space = dyn_cast_or_null<IntegerAttr>(memref.getMemorySpace());
  if (!space) {
    return {};
  }
  int64_t value = space.getInt();
  if (value >= 5 && value <= 8) {
    return {static_cast<int>(value - 5)};
  }
  switch (value) {
  case 9:
    return {0, 1};
  case 10:
    return {0, 2};
  case 11:
    return {0, 3};
  case 12:
    return {1, 2};
  case 13:
    return {1, 3};
  case 14:
    return {2, 3};
  default:
    return {};
  }
}

// FIXME: make address assignment for buffers explicit and move this function to
// an interface
int32_t xilinx::AIE::getBufferBaseAddress(Operation *bufOp) {
  if (auto buf = dyn_cast<BufferOp>(bufOp)) {
    std::optional<int32_t> address = buf.getAddress();
    assert(address.has_value() && "buffer must have address assigned");
    return *address;
  }
  if (isa_and_nonnull<ExternalBufferOp>(bufOp))
    llvm::report_fatal_error(
        "External buffer addresses are assigned at runtime.");
  llvm::report_fatal_error("unknown buffer type");
}

void xilinx::AIE::collectTiles(DeviceOp &device,
                               DenseMap<TileID, Operation *> &tiles) {
  for (auto tile : device.getOps<TileOp>()) {
    tiles[tile.getTileID()] = tile;
  }
}

void xilinx::AIE::collectBuffers(
    DeviceOp &device,
    DenseMap<Operation *, SmallVector<BufferOp, 4>> &buffers) {
  for (BufferOp buffer : device.getOps<BufferOp>()) {
    Operation *tileOp = buffer.getTile().getDefiningOp();
    buffers[tileOp].push_back(buffer);
  }
}

static void printBufferInitialValue(OpAsmPrinter &p, BufferOp op, Type type,
                                    Attribute initialValue) {
  if (op.getInitialValue()) {
    p << "= ";
    p.printAttributeWithoutType(initialValue);
  }
}

static ParseResult parseBufferInitialValue(OpAsmParser &parser, Type &type,
                                           Attribute &initialValue) {
  auto memrefType = llvm::cast<MemRefType>(type);
  if (!memrefType.hasStaticShape())
    return parser.emitError(parser.getNameLoc())
           << "type should be static shaped memref, but got " << type;

  if (parser.parseOptionalEqual())
    return success();

  Type tensorType = mlir::memref::getTensorTypeFromMemRefType(memrefType);
  if (parser.parseAttribute(initialValue, tensorType))
    return failure();
  if (!llvm::isa<ElementsAttr>(initialValue))
    return parser.emitError(parser.getNameLoc())
           << "initial value should be an elements attribute";
  return success();
}

TileOp BufferOp::getTileOp() {
  return cast<TileElement>(this->getOperation()).getTileOp();
}

//===----------------------------------------------------------------------===//
// MemOp
//===----------------------------------------------------------------------===//

LogicalResult MemOp::verify() {
  Region &body = getBody();
  if (HasSomeTerminator<DMAStartOp, NextBDOp, EndOp>::verifyTrait(*this)
          .failed())
    return failure();

  for (auto &bodyOp : body.getOps()) {
    if (auto allocOp = dyn_cast<memref::AllocOp>(bodyOp))
      if (!allocOp->getAttr("id"))
        return allocOp.emitOpError()
               << "allocOp in MemOp region should have an id attribute";
  }
  return success();
}

TileOp MemOp::getTileOp() {
  return cast<TileElement>(this->getOperation()).getTileOp();
}

//===----------------------------------------------------------------------===//
// MemTileDMAOp
//===----------------------------------------------------------------------===//

LogicalResult MemTileDMAOp::verify() {
  assert(getOperation()->getNumRegions() == 1 &&
         "MemTileDMAOp has zero region!");

  if (HasSomeTerminator<DMAStartOp, NextBDOp, EndOp>::verifyTrait(*this)
          .failed())
    return failure();

  for (auto &bodyOp : getBody().getOps()) {
    if (auto allocOp = dyn_cast<memref::AllocOp>(bodyOp)) {
      if (!allocOp->getAttr("id"))
        return allocOp.emitOpError()
               << "allocOp in MemTileDMAOp region should have an id attribute";
    }
    if (auto startOp = dyn_cast<DMAStartOp>(bodyOp)) {
      // An endpoint's channel is not known yet; allocation keeps one whose
      // BDs reach another tile's memory off the local-only channels.
      if (!startOp.getEndpoint() && startOp.getChannelIndex() > 3) {
        // Channels 4 and 5 in a memtile are restricted to only access local
        // buffers and locks.

        // TODO: Move this code to the dialect
        // Set of blocks found to be reachable within a given region.
        llvm::SmallSet<Block *, 16> reachable;
        SmallVector<Block *, 16> worklist;
        Block *firstBD = startOp.getSuccessor(0);
        reachable.insert(firstBD);
        worklist.push_back(firstBD);
        while (!worklist.empty()) {
          Block *block = worklist.pop_back_val();
          if (block->empty())
            continue;
          auto successors = block->getTerminator()->getSuccessors();
          for (auto *i : successors) {
            if (!reachable.contains(i)) {
              reachable.insert(i);
              worklist.push_back(i);
            }
          }
        }
        // This runs before the BDs' and use_locks' own verifiers, so an
        // operand that is not an aie.buffer, aie.external_buffer or aie.lock
        // (a block argument, say) is left for them to reject.
        for (Block *b : reachable) {
          for (DMABDOp bd : b->getOps<DMABDOp>()) {
            Operation *bufferDef = bd.getBuffer().getDefiningOp();
            if (!isa_and_nonnull<BufferOp, ExternalBufferOp>(bufferDef))
              continue;
            if (auto bufferOp = dyn_cast<BufferOp>(bufferDef);
                !bufferOp || bufferOp.getTile() != getTile()) {
              InFlightDiagnostic err =
                  bd.emitOpError()
                  << "is reachable from DMA channel "
                  << startOp.getChannelIndex()
                  << " and attempts to access a non-local buffer\n";
              err.attachNote(startOp->getLoc()) << "channel";
              err.attachNote(bufferDef->getLoc()) << "buffer";
              return err;
            }
          }
          for (auto useLock : b->getOps<UseLockOp>()) {
            if (auto lockOp = useLock.getLock().getDefiningOp<LockOp>();
                lockOp && lockOp.getTile() != getTile()) {
              InFlightDiagnostic err =
                  useLock.emitOpError()
                  << "is reachable from DMA channel "
                  << startOp.getChannelIndex()
                  << " and attempts to access a non-local lock\n";
              err.attachNote(startOp->getLoc()) << "channel";
              err.attachNote(lockOp->getLoc()) << "lock";
              return err;
            }
          }
        }
      }
    }
  }

  return success();
}

TileOp MemTileDMAOp::getTileOp() {
  return cast<TileElement>(this->getOperation()).getTileOp();
}

//===----------------------------------------------------------------------===//
// DMAOp
//===----------------------------------------------------------------------===//

static bool isBdPacketEnabled(DMABDOp bd) {
  if (bd.getPacket().has_value())
    return true;
  if (Block *blk = bd->getBlock())
    return !blk->getOps<DMABDPACKETOp>().empty();
  return false;
}

// `channel` is below the tile's `channels` DMA channels in `dir`.
static LogicalResult verifyDMAChannelInRange(Operation *op, DMAChannelDir dir,
                                             int64_t channel,
                                             int64_t channels) {
  if (channel >= 0 && channel < channels)
    return success();
  return op->emitOpError() << stringifyDMAChannelDir(dir) << " channel "
                           << channel << " is out of range: the tile has "
                           << channels << " " << stringifyDMAChannelDir(dir)
                           << " channels";
}

LogicalResult xilinx::AIE::verifyDMAChannelIndex(Operation *op, TileLike tile,
                                                 DMAChannelDir dir,
                                                 int64_t channel) {
  if (getDMAChannelBundle(dir) != WireBundle::DMA)
    return verifyControlOrTraceDMAChannel(op, tile, dir, channel);
  int64_t channels = dir == DMAChannelDir::MM2S
                         ? tile.getNumDestConnections(WireBundle::DMA)
                         : tile.getNumSourceConnections(WireBundle::DMA);
  return verifyDMAChannelInRange(op, dir, channel, channels);
}

// A shim PL tile connects the stream switch to the PL and has no DMA, though
// the target model gives it the shim's DMA stream ports.
static LogicalResult emitShimPLTileHasNoDMA(Operation *op,
                                            std::optional<int> col,
                                            std::optional<int> row) {
  if (col && row)
    return op->emitOpError("tile (")
           << *col << ", " << *row << ") is a shim PL tile and has no DMA";
  return op->emitOpError("the tile is a shim PL tile and has no DMA");
}

LogicalResult xilinx::AIE::verifyDMAChannel(Operation *op, TileLike tile,
                                            DMAChannelDir dir,
                                            int64_t channel) {
  if (tile.isShimPLTile())
    return emitShimPLTileHasNoDMA(op, tile.tryGetCol(), tile.tryGetRow());
  return verifyDMAChannelIndex(op, tile, dir, channel);
}

LogicalResult xilinx::AIE::verifyDMAChannel(Operation *op,
                                            const AIETargetModel &targetModel,
                                            int col, int row, DMAChannelDir dir,
                                            int64_t channel) {
  if (targetModel.isShimPLTile(col, row))
    return emitShimPLTileHasNoDMA(op, col, row);
  if (getDMAChannelBundle(dir) != WireBundle::DMA)
    return verifyControlOrTraceDMAChannel(op, targetModel, col, row, dir,
                                          channel);
  return verifyDMAChannelInRange(op, dir, channel,
                                 targetModel.getNumDMAChannels(col, row, dir));
}

LogicalResult xilinx::AIE::verifyAssignedPacket(Operation *op,
                                                PacketInfoAttr packet,
                                                StringRef what) {
  if (packet && !packet.isAssigned())
    return op->emitOpError()
           << what
           << " has no pkt_id; allocation assigns one, so a header at "
              "this level must carry it";
  return success();
}

LogicalResult
xilinx::AIE::verifyDMABDOutOfOrderId(DMABDOp bd, bool packetEnabledByContext) {
  std::optional<int32_t> oooId = bd.getOutOfOrderId();
  if (!oooId.has_value())
    return success();
  const AIETargetModel &targetModel = getTargetModel(bd.getOperation());
  if (!targetModel.hasProperty(AIETargetModel::SupportsOutOfOrderDMA))
    return bd.emitOpError("out_of_order_id is not supported on this device");
  if (!packetEnabledByContext && !isBdPacketEnabled(bd))
    return bd.emitOpError("out_of_order_id requires a packet-enabled BD");
  uint32_t maxOooId = targetModel.getMaxOutOfOrderId();
  if (*oooId < 0 || static_cast<uint32_t>(*oooId) > maxOooId)
    return bd.emitOpError("out_of_order_id must be in [0, ") << maxOooId << "]";
  return success();
}

// BD iteration bounds. Values are true/element (aie-codegen encodes value-1);
// size <= 1 disables iteration (stride ignored). The stride is checked in
// whole 32-bit words against the tile-specific step field. aiex.npu.writebd
// checks the same tile-correct step limit (getDmaBdStepBits) inline in its own
// raw-register terms.
LogicalResult xilinx::AIE::verifyDMABDIteration(DMABDOp bd,
                                                AIETileType tileType) {
  std::optional<BDIterationAttr> iter = bd.getIteration();
  if (!iter)
    return success();
  const AIETargetModel &targetModel = getTargetModel(bd.getOperation());
  if (!targetModel.hasProperty(AIETargetModel::UsesBDIteration))
    return bd.emitOpError("BD iteration is not supported on this target");
  uint32_t size = iter->getSize(), current = iter->getCurrent();
  uint32_t maxSize = 1u << targetModel.getDmaBdIterBits(tileType);
  if (size < 1 || size > maxSize)
    return bd.emitOpError("BD iteration size must be in [1, ")
           << maxSize << "]";
  if (size > 1) {
    int64_t strideInBytes = static_cast<int64_t>(iter->getStride()) *
                            bd.getBufferElementTypeWidthInBytes();
    if (strideInBytes % 4)
      return bd.emitOpError(
          "BD iteration stride must be aligned to 32-bit words");
    int64_t stepInWords = strideInBytes / 4;
    int64_t maxStep = (1LL << targetModel.getDmaBdStepBits(tileType)) - 1 +
                      targetModel.getDmaBdStepBias(tileType);
    if (stepInWords < 1 || stepInWords > maxStep)
      return bd.emitOpError() << "BD iteration stride must be in [1, "
                              << maxStep << "] 32-bit words";
  }
  if (current >= size)
    return bd.emitOpError("BD iteration current must be in [0, size)");
  return success();
}

static LogicalResult verifyDMARepeatCount(Operation *op, int32_t repeatCount) {
  uint32_t maxRepeat = getTargetModel(op).getMaxRepeatCount();
  if (maxRepeat == 0) {
    if (repeatCount != 0)
      return op->emitOpError("repeat_count is not supported on this target");
    return success();
  }
  if (repeatCount < 0 || static_cast<uint32_t>(repeatCount) > maxRepeat)
    return op->emitOpError("repeat_count ")
           << repeatCount << " is out of range [0, " << maxRepeat
           << "] for this target";
  return success();
}

LogicalResult xilinx::AIE::verifyControlOrTraceDMAChannel(
    Operation *op, const AIETargetModel &targetModel, int col, int row,
    DMAChannelDir dir, int64_t channel) {
  if (getDMAChannelBundle(dir) == WireBundle::DMA)
    return success();
  int64_t channels = targetModel.getNumDMAChannels(col, row, dir);
  if (channel >= 0 && channel < channels)
    return success();
  return op->emitOpError() << stringifyDMAChannelDir(dir) << " channel "
                           << channel << " is out of range: the tile has "
                           << channels << " " << stringifyDMAChannelDir(dir)
                           << " channels";
}

LogicalResult xilinx::AIE::verifyControlOrTraceDMAChannel(Operation *op,
                                                          TileLike tile,
                                                          DMAChannelDir dir,
                                                          int64_t channel) {
  std::optional<int> col = tile.tryGetCol();
  std::optional<int> row = tile.tryGetRow();
  if (!col || !row)
    return success();
  return verifyControlOrTraceDMAChannel(op, getTargetModel(op), *col, *row, dir,
                                        channel);
}

LogicalResult
xilinx::AIE::verifyOutOfOrderChannel(Operation *op, DMAChannelDir dir,
                                     bool outOfOrder, ArrayRef<DMABDOp> bds,
                                     bool packetEnabledByContext) {
  if (!outOfOrder)
    return success();
  if (dir != DMAChannelDir::S2MM)
    return op->emitOpError("out_of_order is only valid on an S2MM channel");
  if (!getTargetModel(op).hasProperty(AIETargetModel::SupportsOutOfOrderDMA))
    return op->emitOpError(
        "out-of-order S2MM DMA is not supported on this device");
  if (bds.empty())
    return op->emitOpError("out-of-order S2MM channel must have at least one "
                           "receive buffer descriptor"); // else stall
  for (DMABDOp bd : bds) {
    if (!packetEnabledByContext && !isBdPacketEnabled(bd))
      return bd.emitOpError(
          "out-of-order S2MM receive buffer descriptor must be packet-enabled");
    if (bd.getOutOfOrderId().has_value())
      return bd.emitOpError(
          "out_of_order_id belongs on the sender buffer descriptor, not an "
          "out-of-order S2MM receive buffer descriptor");
  }
  // an inter-BD lock dependency can deadlock because arrival order is unknown
  DenseMap<Operation *, Operation *> releasedByRecvBd;
  for (DMABDOp bd : bds)
    for (auto useLock : bd->getBlock()->getOps<UseLockOp>())
      if (useLock.release())
        if (Operation *lockDef = useLock.getLock().getDefiningOp())
          releasedByRecvBd.try_emplace(lockDef, bd.getOperation());
  for (DMABDOp bd : bds)
    for (auto useLock : bd->getBlock()->getOps<UseLockOp>())
      if (useLock.acquire() || useLock.acquireGE())
        if (Operation *lockDef = useLock.getLock().getDefiningOp()) {
          auto it = releasedByRecvBd.find(lockDef);
          if (it != releasedByRecvBd.end() && it->second != bd.getOperation())
            return bd.emitOpError(
                "out-of-order S2MM prohibits inter-BD lock dependencies; "
                "can deadlock");
        }
  return success();
}

LogicalResult xilinx::AIE::verifyBdLockPair(Block &block, bool outOfOrder,
                                            UseLockOp &acquire,
                                            UseLockOp &release) {
  acquire = nullptr;
  release = nullptr;
  auto reject = [&](UseLockOp at) {
    auto diag = at.emitOpError(
        "does not fit its buffer descriptor, which has one lock-acquire field "
        "and one lock-release field; a buffer descriptor block uses either no "
        "lock or one use_lock(acquire) and one use_lock(release)");
    if (outOfOrder)
      diag << ", or a use_lock(release) alone when out-of-order";
    return diag;
  };
  for (UseLockOp op : block.getOps<UseLockOp>()) {
    UseLockOp &slot = op.release() ? release : acquire;
    if (slot)
      return reject(op);
    slot = op;
  }
  if (!acquire && !release)
    return success();
  if (release && (acquire || outOfOrder))
    return success();
  // A BD that acquires on the first BD of a transfer and releases on the
  // last, or a zero-length BD that only synchronizes, uses one lock alone.
  if (Operation *parent = block.getParentOp())
    if (getTargetModel(parent).hasProperty(
            AIETargetModel::SupportsOneSidedBdLocks))
      return success();
  return reject(acquire ? acquire : release);
}

LogicalResult DMAOp::verify() {
  auto *parentOp = getOperation()->getParentOp();
  if (parentOp->getRegion(0).getBlocks().size() > 1)
    return emitOpError("DMAOp can only appear in single block region");
  if (!parentOp->getRegion(0).getOps<DMAStartOp>().empty())
    return emitOpError("DMAOp is not compatible with DMAStart ops");
  if (auto program = dyn_cast<DmaBody>(parentOp);
      program &&
      failed(verifyDMAChannelIndex(
          getOperation(), cast<TileLike>(program.getTile().getDefiningOp()),
          getChannelDir(), getChannelIndex())))
    return failure();
  auto bdRegions = getBds();
  for (auto &bdRegion : bdRegions) {
    if (!bdRegion.hasOneBlock())
      return emitOpError("DMAOp regions must have only one block");
    auto bds = llvm::to_vector_of<DMABDOp>(bdRegion.front().getOps<DMABDOp>());
    if (bds.size() != 1)
      return emitOpError("DMAOp regions/blocks must have exactly one DMABDOp");
    auto useLocks =
        llvm::to_vector_of<UseLockOp>(bdRegion.front().getOps<UseLockOp>());
    if (useLocks.size() != 2)
      return emitOpError(
          "DMAOp regions/blocks must have exactly two UseLock ops");
  }
  if (getPadValue() != 0) {
    if (!isa<MemTileDMAOp>(parentOp))
      return emitOpError("pad_value is only supported on memtile DMA channels");
    if (getChannelDir() != DMAChannelDir::MM2S)
      return emitOpError("pad_value is only supported on MM2S DMA channels");
    if (!getTargetModel(getOperation()).isMemTilePadValueSupported())
      return emitOpError("pad_value requires the CONSTANT_PAD_VALUE register, "
                         "unavailable on this target");
  }
  if (auto program = dyn_cast<TileElement>(parentOp))
    if (failed(verifyControlOrTraceDMAChannel(
            getOperation(), program.getTileLike(), getChannelDir(),
            getChannelIndex())))
      return failure();
  if (failed(verifyDMARepeatCount(getOperation(), getRepeatCount())))
    return failure();
  SmallVector<DMABDOp> bds;
  for (auto &bdRegion : getBds())
    llvm::append_range(bds, bdRegion.front().getOps<DMABDOp>());
  return verifyOutOfOrderChannel(getOperation(), getChannelDir(),
                                 getOutOfOrder(), bds);
}

//===----------------------------------------------------------------------===//
// DMABDOp
//===----------------------------------------------------------------------===//

BufferOp DMABDOp::getBufferOp() {
  return cast<BufferOp>(getBuffer().getDefiningOp());
}

// The optional `: type` after an SSA operand, defaulting to `defaultType`, so
// the common width keeps its untyped spelling.
static ParseResult parseOptionalOperandType(OpAsmParser &parser, Type &type,
                                            Type defaultType) {
  type = defaultType;
  if (succeeded(parser.parseOptionalColon()))
    return parser.parseType(type);
  return success();
}

static void printOptionallyTypedOperand(OpAsmPrinter &printer, Value operand,
                                        Type defaultType) {
  printer << operand;
  if (operand.getType() != defaultType)
    printer << " : " << operand.getType();
}

// Parse/print hooks for the custom<DynamicScalar>($operand, $static_attr,
// type($operand)) directive: a single scalar that is either an SSA value
// (runtime, `%v` for i32 or `%v : type`) or a compile-time integer constant
// (folded into the attribute), so a constant never materializes an operand.
// The scalar analog of custom<TypedDynamicIndexList>.
static ParseResult
parseDynamicScalar(OpAsmParser &parser,
                   std::optional<OpAsmParser::UnresolvedOperand> &operand,
                   IntegerAttr &staticAttr, Type &type) {
  int64_t intValue;
  OptionalParseResult intResult = parser.parseOptionalInteger(intValue);
  if (intResult.has_value()) {
    if (failed(*intResult))
      return failure();
    staticAttr =
        parser.getBuilder().getI32IntegerAttr(static_cast<int32_t>(intValue));
    return success();
  }
  OpAsmParser::UnresolvedOperand op;
  if (parser.parseOperand(op) ||
      parseOptionalOperandType(parser, type, parser.getBuilder().getI32Type()))
    return failure();
  operand = op;
  return success();
}

static void printDynamicScalar(OpAsmPrinter &printer, Operation *,
                               Value operand, IntegerAttr staticAttr, Type) {
  if (operand)
    printOptionallyTypedOperand(printer, operand,
                                IntegerType::get(operand.getContext(), 32));
  else
    printer << staticAttr.getInt();
}

ParseResult xilinx::AIE::parseTypedDynamicIndexList(
    OpAsmParser &parser,
    SmallVectorImpl<OpAsmParser::UnresolvedOperand> &values,
    DenseI64ArrayAttr &integers, SmallVectorImpl<Type> &types) {
  SmallVector<int64_t> ints;
  auto parseEntry = [&]() -> ParseResult {
    OpAsmParser::UnresolvedOperand operand;
    OptionalParseResult isOperand = parser.parseOptionalOperand(operand);
    if (!isOperand.has_value())
      return parser.parseInteger(ints.emplace_back());
    Type type;
    if (failed(*isOperand) ||
        parseOptionalOperandType(parser, type,
                                 parser.getBuilder().getI64Type()))
      return failure();
    values.push_back(operand);
    types.push_back(type);
    ints.push_back(ShapedType::kDynamic);
    return success();
  };
  if (parser.parseCommaSeparatedList(AsmParser::Delimiter::Square, parseEntry))
    return failure();
  integers = parser.getBuilder().getDenseI64ArrayAttr(ints);
  return success();
}

void xilinx::AIE::printTypedDynamicIndexList(OpAsmPrinter &printer, Operation *,
                                             OperandRange values,
                                             ArrayRef<int64_t> integers,
                                             TypeRange) {
  printer << '[';
  auto value = values.begin();
  llvm::interleaveComma(integers, printer, [&](int64_t i) {
    if (!ShapedType::isDynamic(i)) {
      printer << i;
      return;
    }
    Value v = *value++;
    printOptionallyTypedOperand(printer, v,
                                IntegerType::get(v.getContext(), 64));
  });
  printer << ']';
}

// Split a scalar OpFoldResult into an operand (runtime value) or an i32
// attribute (compile-time constant). A null OpFoldResult leaves both unset.
static void splitScalarOfr(mlir::OpBuilder &builder, mlir::OpFoldResult ofr,
                           mlir::Value &operand, mlir::IntegerAttr &attr) {
  operand = nullptr;
  attr = nullptr;
  if (!ofr)
    return;
  if (auto v = llvm::dyn_cast_if_present<mlir::Value>(ofr)) {
    operand = v;
    return;
  }
  auto intAttr =
      llvm::cast<mlir::IntegerAttr>(llvm::cast<mlir::Attribute>(ofr));
  attr = builder.getI32IntegerAttr(static_cast<int32_t>(intAttr.getInt()));
}

void DMABDOp::buildMixed(mlir::OpBuilder &builder, mlir::OperationState &state,
                         mlir::Value buffer, mlir::OpFoldResult offset,
                         mlir::OpFoldResult len,
                         llvm::ArrayRef<mlir::OpFoldResult> sizes,
                         llvm::ArrayRef<mlir::OpFoldResult> strides,
                         BDPadLayoutArrayAttr padDims, PacketInfoAttr packet) {
  // Split each mixed list into its dynamic operands + static array (with the
  // ShapedType::kDynamic sentinel for the runtime entries).
  llvm::SmallVector<int64_t> staticSizes, staticStrides;
  llvm::SmallVector<mlir::Value> dynSizes, dynStrides;
  mlir::dispatchIndexOpFoldResults(sizes, dynSizes, staticSizes);
  mlir::dispatchIndexOpFoldResults(strides, dynStrides, staticStrides);

  // Leave the static arrays unset when there is no ND layout so they elide
  // from the printed form.
  DenseI64ArrayAttr staticSizesAttr =
      staticSizes.empty() ? DenseI64ArrayAttr{}
                          : builder.getDenseI64ArrayAttr(staticSizes);
  DenseI64ArrayAttr staticStridesAttr =
      staticStrides.empty() ? DenseI64ArrayAttr{}
                            : builder.getDenseI64ArrayAttr(staticStrides);

  // A constant offset/len lands in the static_* attribute; a runtime value
  // becomes the operand (same operand-vs-attr split as sizes/strides).
  mlir::Value offsetVal, lenVal;
  mlir::IntegerAttr offsetAttr, lenAttr;
  splitScalarOfr(builder, offset, offsetVal, offsetAttr);
  splitScalarOfr(builder, len, lenVal, lenAttr);

  build(builder, state, buffer, /*offset=*/offsetVal, /*len=*/lenVal,
        /*static_offset=*/offsetAttr, /*static_len=*/lenAttr,
        /*sizes=*/dynSizes, /*strides=*/dynStrides,
        /*static_sizes=*/staticSizesAttr,
        /*static_strides=*/staticStridesAttr,
        /*pad_dimensions=*/padDims,
        /*bd_id_val=*/nullptr,
        /*bd_id=*/nullptr,
        /*packet=*/packet,
        /*out_of_order_id=*/nullptr,
        /*bd_tag=*/nullptr,
        /*out_of_order_tag=*/nullptr,
        /*burst_length=*/nullptr,
        /*axcache=*/nullptr,
        /*iteration=*/nullptr,
        /*offset_parameter=*/nullptr,
        /*offset_state_table_idx=*/nullptr,
        /*length_parameter=*/nullptr,
        /*length_unit=*/nullptr,
        /*length_state_table_idx=*/nullptr,
        /*length_core_encoded=*/nullptr,
        /*next_bd_id=*/nullptr);
}

void DMABDOp::buildWithConstants(mlir::OpBuilder &builder,
                                 mlir::OperationState &state,
                                 mlir::Value buffer, int32_t offset,
                                 int32_t len, BDDimLayoutArrayAttr dims,
                                 BDPadLayoutArrayAttr padDims,
                                 PacketInfoAttr packet) {
  // Constant offset/len flow to the static_offset/static_len attributes (no
  // arith.constant materialized). i32 matches AIEI32Attr, keeping the cast
  // sign-exact for negative offsets.
  mlir::OpFoldResult offsetOfr = builder.getI32IntegerAttr(offset);
  mlir::OpFoldResult lenOfr = builder.getI32IntegerAttr(len);

  // Turn the outermost-first BDDimLayoutArrayAttr into all-constant
  // OpFoldResults for buildMixed.
  llvm::SmallVector<mlir::OpFoldResult> sizes, strides;
  if (dims) {
    for (BDDimLayoutAttr d : dims) {
      sizes.push_back(builder.getI64IntegerAttr(d.getSize()));
      strides.push_back(builder.getI64IntegerAttr(d.getStride()));
    }
  }
  buildMixed(builder, state, buffer, offsetOfr, lenOfr, sizes, strides, padDims,
             packet);
}

llvm::SmallVector<mlir::OpFoldResult> DMABDOp::getMixedSizes() {
  return ::mlir::getMixedValues(
      getStaticSizes().value_or(llvm::ArrayRef<int64_t>{}), getSizes(),
      getContext());
}

llvm::SmallVector<mlir::OpFoldResult> DMABDOp::getMixedStrides() {
  return ::mlir::getMixedValues(
      getStaticStrides().value_or(llvm::ArrayRef<int64_t>{}), getStrides(),
      getContext());
}

LogicalResult DMABDOp::verifyMixedSizesAndStrides() {
  llvm::ArrayRef<int64_t> staticSizes =
      getStaticSizes().value_or(llvm::ArrayRef<int64_t>{});
  llvm::ArrayRef<int64_t> staticStrides =
      getStaticStrides().value_or(llvm::ArrayRef<int64_t>{});
  if (failed(mlir::verifyListOfOperandsOrIntegers(
          *this, "sizes", staticSizes.size(), staticSizes, getSizes())))
    return failure();
  if (failed(mlir::verifyListOfOperandsOrIntegers(
          *this, "strides", staticStrides.size(), staticStrides, getStrides())))
    return failure();
  if (staticSizes.size() != staticStrides.size())
    return emitOpError("expected the same number of sizes (")
           << staticSizes.size() << ") and strides (" << staticStrides.size()
           << ")";
  return success();
}

std::optional<llvm::SmallVector<BDDimLayoutAttr>> DMABDOp::getFoldedDimensions(
    llvm::function_ref<mlir::InFlightDiagnostic()> emitError) {
  llvm::ArrayRef<int64_t> sizes =
      getStaticSizes().value_or(llvm::ArrayRef<int64_t>{});
  llvm::ArrayRef<int64_t> strides =
      getStaticStrides().value_or(llvm::ArrayRef<int64_t>{});
  if (sizes.size() != strides.size()) {
    emitError() << "expected the same number of sizes (" << sizes.size()
                << ") and strides (" << strides.size() << ")";
    return std::nullopt;
  }
  mlir::OperandRange dynSizes = getSizes(), dynStrides = getStrides();
  unsigned nextSize = 0, nextStride = 0;
  llvm::SmallVector<BDDimLayoutAttr> dims;
  dims.reserve(sizes.size());
  for (auto [s, t] : llvm::zip(sizes, strides)) {
    std::optional<int64_t> sc =
        ShapedType::isDynamic(s)
            ? mlir::getConstantIntValue(dynSizes[nextSize++])
            : s;
    std::optional<int64_t> tc =
        ShapedType::isDynamic(t)
            ? mlir::getConstantIntValue(dynStrides[nextStride++])
            : t;
    if (!sc || !tc) {
      emitError() << "buffer descriptor size/stride is a runtime value; a "
                     "compile-time constant is required on this path";
      return std::nullopt;
    }
    dims.push_back(BDDimLayoutAttr::get(
        getContext(), static_cast<uint32_t>(*sc), static_cast<uint32_t>(*tc)));
  }
  return dims;
}

std::optional<llvm::SmallVector<BDDimLayoutAttr>>
DMABDOp::getConstantDimensions() {
  return getFoldedDimensions([&]() { return emitOpError(); });
}

// With dims the furthest index bounds the access (a stride-0 dim may transfer
// more elements than the buffer holds); without them the length does. A
// runtime-sequence argument's type does not bound the host buffer behind it.
LogicalResult DMABDOp::verifyTransferInBounds() {
  auto buffer = llvm::dyn_cast<MemRefType>(getBuffer().getType());
  if (!buffer || !buffer.hasStaticShape() ||
      llvm::isa<BlockArgument>(getBuffer()))
    return success();
  if ((getOffsetParameterAttr() || getOffsetStateTableIdxAttr()) && !hasLen())
    return emitOpError("offset_parameter requires an explicit `len` on a local "
                       "buffer; the default whole-buffer length runs past the "
                       "end for any nonzero runtime offset");
  std::optional<int32_t> offset = hasOffset() ? getConstantOffset() : 0;
  if (!offset || *offset < 0)
    return success();
  int64_t numElements = buffer.getNumElements();
  SmallVector<OpFoldResult> sizes = getMixedSizes();
  SmallVector<OpFoldResult> strides = getMixedStrides();
  if (sizes.empty()) {
    std::optional<int64_t> len =
        hasLen() ? std::optional<int64_t>(getConstantLen()) : numElements;
    if (!len || *len <= 0 || *offset + *len <= numElements)
      return success();
    InFlightDiagnostic err = emitOpError("transfer of ")
                             << *len << " elements at offset " << *offset
                             << " runs past the end of the " << numElements
                             << "-element buffer";
    if (!hasLen())
      err.attachNote() << "an omitted `len` is the whole buffer; give the "
                          "length to transfer from this offset";
    return err;
  }
  int64_t maxIdx = *offset;
  for (auto [size, stride] : llvm::zip(sizes, strides)) {
    std::optional<int64_t> s = getConstantIntValue(size);
    std::optional<int64_t> t = getConstantIntValue(stride);
    if (!s || !t)
      return success();
    maxIdx += *t * (*s - 1);
  }
  if (maxIdx < numElements)
    return success();
  return emitOpError() << "Specified stride(s) and size(s) result in out of "
                          "bounds access in buffer, for index "
                       << maxIdx << " in memref of length " << numElements
                       << ".";
}

// A BDDimLayoutAttr array (outermost-first) describes a contiguous row-major
// scan when the innermost stride is 1 and each outer stride equals the product
// of all inner sizes.  Used by both DMABDOp verification and canonicalization.
int64_t xilinx::AIE::paddedSize(llvm::ArrayRef<BDDimLayoutAttr> dims,
                                llvm::ArrayRef<BDPadLayoutAttr> pads,
                                int64_t fallback) {
  if (dims.empty() || pads.empty())
    return fallback;
  int64_t size = 1;
  for (auto [dim, pad] : llvm::zip(dims, pads))
    size *= dim.getSize() + pad.getConstPadBefore() + pad.getConstPadAfter();
  return size;
}

bool xilinx::AIE::isContiguousBDTransfer(llvm::ArrayRef<BDDimLayoutAttr> dims) {
  if (dims.empty())
    return true; // no ND layout = trivially contiguous
  // Innermost (last) stride must be 1.
  if (dims.back().getStride() != 1)
    return false;
  // Each outer stride must equal the product of all inner sizes.
  // Use uint64_t throughout to match the unsigned getSize()/getStride() types.
  uint64_t product = 1;
  for (int i = static_cast<int>(dims.size()) - 1; i >= 1; --i) {
    product *= dims[i].getSize();
    // A size-1 dimension's stride is irrelevant (it is never stepped).
    if (dims[i - 1].getSize() > 1 && dims[i - 1].getStride() != product)
      return false;
  }
  return true;
}

std::optional<SmallVector<BDDimLayoutAttr>>
xilinx::AIE::normalizedBDDims(ArrayRef<BDDimLayoutAttr> dims, int64_t len) {
  SmallVector<BDDimLayoutAttr> kept;
  int64_t product = 1;
  for (BDDimLayoutAttr dim : dims) {
    product *= dim.getSize();
    if (dim.getSize() != 1)
      kept.push_back(dim);
  }
  if (kept.size() == dims.size() || len != product)
    return std::nullopt;
  if (isContiguousBDTransfer(kept))
    return SmallVector<BDDimLayoutAttr>{};
  return kept;
}

// The firmware's UPDATE_REG reads the 32-bit length word with its low two bits
// cleared, adds the delta, and writes the sum back with them cleared again.
// The length word counts 32-bit words, so both the static length and every
// added unit must be multiples of four words (16 bytes) to survive.
FailureOr<int64_t> xilinx::AIE::getLengthUnitBytes(Operation *op,
                                                   int64_t lengthUnit,
                                                   BaseMemRefType buffer) {
  uint64_t elemBitWidth = buffer.getElementTypeBitWidth();
  if (elemBitWidth == 0 || (elemBitWidth % 8) != 0)
    return op->emitOpError("length_parameter requires a whole-byte element "
                           "type");
  std::optional<int64_t> unitBytes =
      llvm::checkedMul(lengthUnit, static_cast<int64_t>(elemBitWidth / 8));
  if (!unitBytes || *unitBytes / 4 > std::numeric_limits<uint32_t>::max())
    return op->emitOpError("length_unit (")
           << lengthUnit
           << " elements) exceeds the 32-bit word count of a BD length";
  if (*unitBytes % 16 != 0)
    return op->emitOpError("length_unit must be a multiple of 16 bytes, got ")
           << *unitBytes << " bytes";
  return *unitBytes;
}

LogicalResult xilinx::AIE::verifyLengthParameter(
    Operation *op, std::optional<int64_t> lengthUnit, BaseMemRefType buffer,
    std::optional<int64_t> lenElems, bool contiguous,
    llvm::ArrayRef<int64_t> innerSizes) {
  if (!lengthUnit)
    return op->emitOpError("length_parameter requires length_unit");
  if (failed(getLengthUnitBytes(op, *lengthUnit, buffer)))
    return failure();
  int64_t elemBytes = buffer.getElementTypeBitWidth() / 8;
  if (!lenElems)
    return op->emitOpError("length_parameter requires a constant length");
  if ((*lenElems * elemBytes) % 16 != 0)
    return op->emitOpError("length_parameter requires a static length that is "
                           "a multiple of 16 bytes, got ")
           << *lenElems * elemBytes << " bytes";
  if (contiguous)
    return success();
  llvm::SmallVector<int64_t, 3> sizes(innerSizes);
  llvm::SmallVector<int64_t, 3> strides(3, 0);
  placeRuntimeLengthDimension(sizes, strides);
  if (sizes[2] <= 1)
    return op->emitOpError("length_parameter on a non-contiguous pattern "
                           "requires its second or third dimension to have a "
                           "size above one: the added length continues it");
  int64_t rowElems = sizes[0] * sizes[1];
  if (*lengthUnit % rowElems != 0)
    return op->emitOpError("length_unit (")
           << *lengthUnit << " elements) must be a multiple of the " << rowElems
           << " elements moved per step of the dimension the added length "
              "continues";
  return success();
}

void xilinx::AIE::placeRuntimeLengthDimension(
    llvm::MutableArrayRef<int64_t> sizes,
    llvm::MutableArrayRef<int64_t> strides) {
  if (sizes[2] > 1 || sizes[1] <= 1)
    return;
  sizes[2] = sizes[1];
  strides[2] = strides[1];
  sizes[1] = 1;
  strides[1] = 0;
}

LogicalResult xilinx::AIE::verifyLengthParameterTile(
    Operation *op, const AIETargetModel &targetModel, int col, int row) {
  AIEArch arch = targetModel.getTargetArch();
  if (arch != AIEArch::AIE2 && arch != AIEArch::AIE2p)
    return op->emitOpError("length_parameter is only supported on AIE2 and "
                           "AIE2P devices");
  if (!targetModel.isShimNOCTile(col, row))
    return op->emitOpError("length_parameter is only supported on shim NOC "
                           "tiles, got tile (")
           << col << ", " << row << ")";
  const DmaBdLayout *layout = targetModel.getDmaBdLayout(col, row);
  if (!layout || layout->bufferLength.shift != 0 ||
      layout->bufferLength.width != 32)
    return op->emitOpError("length_parameter requires a BD whose buffer "
                           "length fills a 32-bit register");
  return success();
}

llvm::SmallVector<uint32_t> xilinx::AIE::getAssignedBdIds(DmaBody program) {
  llvm::SmallVector<uint32_t> ids;
  program.getDmaBody().walk([&](DMABDOp bd) {
    if (auto id = bd.getBdId())
      ids.push_back(*id);
  });
  return ids;
}

LogicalResult DMABDOp::verify() {
  if (getOffsetParameterAttr() || getOffsetStateTableIdxAttr()) {
    uint64_t elemBitWidth = llvm::cast<BaseMemRefType>(getBuffer().getType())
                                .getElementTypeBitWidth();
    if (elemBitWidth == 0 || (elemBitWidth % 8) != 0)
      return emitOpError("offset_parameter requires a whole-byte element type");
  }

  if (getLengthParameterAttr() || getLengthStateTableIdxAttr()) {
    // The length is patched by a runtime-sequence instruction, so only a BD
    // the runtime sequence configures can have one.
    if (llvm::isa<MemOp, MemTileDMAOp, ShimDMAOp, DMAOp>(
            (*this)->getParentOp()))
      return emitOpError("length_parameter is only supported on a BD in a "
                         "runtime sequence");
    std::optional<llvm::SmallVector<BDDimLayoutAttr>> dims =
        getFoldedDimensions([&]() {
          return emitOpError("length_parameter requires a static pattern: ");
        });
    if (!dims)
      return failure();
    // aie-decompose-large-dma-bd leaves a runtime-length BD whole.
    if (dims->size() > 4)
      return emitOpError("length_parameter requires at most 4 dimensions, got ")
             << dims->size();
    // The outermost of four dimensions is the iteration, which repeats the
    // whole length.
    llvm::ArrayRef<BDDimLayoutAttr> inner(*dims);
    if (inner.size() == 4)
      inner = inner.drop_front();
    llvm::SmallVector<int64_t, 3> innerSizes(3, 1);
    for (auto [i, dim] : llvm::enumerate(llvm::reverse(inner)))
      innerSizes[i] = dim.getSize();
    auto buffer = llvm::cast<BaseMemRefType>(getBuffer().getType());
    std::optional<int64_t> lenElems;
    if (std::optional<int32_t> len = getConstantLen())
      lenElems = *len;
    else if (!hasLen() && buffer.hasStaticShape())
      lenElems = buffer.getNumElements();
    if (failed(verifyLengthParameter(*this, getLengthUnit(), buffer, lenElems,
                                     isContiguousBDTransfer(inner),
                                     innerSizes)))
      return failure();
  }

  // Skip verification of the BDOp outside of mem operations.
  // BDOps may appear elsewhere and subsequent lowerings will place them in the
  // correct mem ops.
  Operation *p = (*this)->getParentOp();
  if (!llvm::isa<MemOp, MemTileDMAOp, ShimDMAOp, DMAOp>(*p)) {
    return success();
  }

  // Check if buffer is an unranked memref (e.g., from function argument)
  bool isUnrankedMemRef = llvm::isa<UnrankedMemRefType>(getBuffer().getType());

  // For unranked memrefs, we can't verify as strictly since we don't know
  // the buffer's defining op or its full type at compile time
  if (!isUnrankedMemRef) {
    if (!isa_and_nonnull<BufferOp, ExternalBufferOp>(
            getBuffer().getDefiningOp()))
      return emitOpError(
          "BDs only support BufferOp or ExternalBufferOp operands.");
  }

  if (getLenInBytes() % 4)
    return emitOpError("transfer length must be multiple of 4 (i.e., represent "
                       "4 byte aligned address)");

  TileElement parentTileElement = getParentTileElement(getOperation());
  TileLike parentTile = parentTileElement.getTileLike();
  if (!parentTile)
    return emitOpError("parent tile must implement TileLike interface");

  if (!isUnrankedMemRef && getOperation()->getParentOfType<MemOp>() &&
      (!isa<BufferOp>(getBuffer().getDefiningOp()) ||
       getBufferOp().getTile() != parentTileElement.getTile()))
    return emitOpError(
        "Core tile DMAs can only access a buffer in the same tile.");

  const AIETargetModel &targetModel = getTargetModel(getOperation());

  uint32_t maxBds = targetModel.getNumBDs(parentTile.getTileType());
  if (std::optional<int32_t> bdId = getBdId();
      bdId.has_value() && static_cast<uint32_t>(*bdId) >= maxBds)
    return emitOpError("bdId attribute exceeds max: ") << maxBds - 1;
  if (std::optional<int32_t> nextBdId = getNextBdId();
      nextBdId.has_value() && static_cast<uint32_t>(*nextBdId) >= maxBds)
    return emitOpError("nextBdId attribute exceeds max: ") << maxBds - 1;

  if (getBdIdVal() && getBdId().has_value())
    return emitOpError("bd_id and bd_id_val are mutually exclusive");

  // Issue #1097: the buffer_length field of a DMA buffer descriptor has a
  // tile-type-specific bit width (e.g. on AIE2: 32-bit shim, 17-bit mem tile,
  // 14-bit core tile). The hardware field counts address-generation granules
  // (32-bit words), so convert the byte length accordingly and reject
  // transfers that would overflow the field (they would otherwise be silently
  // truncated during lowering). Only checkable when the length is statically
  // known: either an explicit constant `len`, or (when no `len` is given) a
  // statically-shaped buffer whose full size is used.
  {
    bool lenStaticallyKnown = getConstantLen().has_value();
    if (!lenStaticallyKnown && !hasLen()) {
      if (auto shaped = llvm::dyn_cast<mlir::ShapedType>(getBuffer().getType()))
        lenStaticallyKnown = shaped.hasStaticShape();
    }
    // Skip validation for non-positive constant lengths: negative values
    // indicate a separate issue (e.g. distribute-link offset inference) and
    // would wrap to huge values via getLenInBytes().
    if (lenStaticallyKnown) {
      if (auto constLen = getConstantLen();
          constLen.has_value() && *constLen <= 0) {
        // non-positive explicit length — skip overflow check
      } else {
        uint64_t lenInBytes = getLenInBytes();
        uint32_t granularity = targetModel.getAddressGenGranularity();
        if (granularity != 0) {
          uint64_t lenInWords = lenInBytes * 8 / granularity;
          uint64_t maxLen =
              targetModel.getDmaBdMaxLen(parentTile.getTileType());
          if (lenInWords > maxLen)
            return emitOpError()
                   << "buffer descriptor length (" << lenInWords
                   << " 32-bit words) exceeds the maximum of " << maxLen
                   << " words supported by this tile type";
        }
      }
    }
  }

  if (failed(verifyMixedSizesAndStrides()) || failed(verifyTransferInBounds()))
    return failure();

  // Fold the mixed sizes/strides to a constant BDDimLayoutAttr list for
  // verification; a runtime size/stride yields nullopt plus a diagnostic.
  std::optional<llvm::SmallVector<BDDimLayoutAttr>> dims;
  if (!getMixedSizes().empty()) {
    dims = getConstantDimensions();
    if (!dims.has_value())
      return failure();
  }
  if (dims.has_value()) {
    // The per-BD ND access-pattern limit is a hardware property of the tile;
    // query it from the target model by tile type rather than inferring it
    // from the parent op type.
    size_t maxNDims = targetModel.getBDMaxDims(parentTile.getTileType());
    if (dims->size() > maxNDims)
      return emitOpError() << "Cannot give more than "
                           << std::to_string(maxNDims)
                           << " dimensions for step sizes and wraps on this "
                              "tile (got "
                           << std::to_string(dims->size()) << " dimensions).";

    auto buffer = llvm::dyn_cast<MemRefType>(getBuffer().getType());
    if (!buffer)
      return emitOpError() << "dimensions attribute cannot be used with "
                              "unranked memref buffer type.";
    // A contiguous row-major access on a shim tile is lowered to linear mode
    // by aie-dma-tasks-to-npu / aie-dma-to-npu, using the wide buffer_length
    // register which is exempt from the 10-bit ND wrap-size limit.
    // Skip the per-dimension size check when the BD is on a shim tile and the
    // access is contiguous, so the natural ND form can be written without
    // triggering a spurious verifier error before lowering.
    //
    // Note: the verifier early-exit above means we only reach this code when
    // the parent op is MemOp, MemTileDMAOp, ShimDMAOp, or DMAOp -- all of
    // which are TileElements, so parentTile is always non-null here.
    bool skipSizeCheck =
        parentTile.isShimTile() && xilinx::AIE::isContiguousBDTransfer(*dims);

    // The wrap (size) and step (stride) field widths are tile-type specific
    // (e.g. on AIE2: core tiles have an 8-bit wrap, mem/shim tiles 10-bit).
    // Wrap fields are unbiased, so a W-bit wrap field admits sizes up to
    // 2^W - 1. Step fields are hardware-encoded as actual-1, so an S-bit
    // step field admits actual (unbiased, as declared here) strides up to
    // 2^S. Deriving the limits from the target model (instead of a single
    // hardcoded shim-sized constant) keeps this check correct for all tile
    // types, and computing the message from the same value it checks
    // against means the two can never disagree again. Unbiased (AIE4) steps
    // admit up to 2^S - 1.
    uint32_t wrapBits = targetModel.getDmaBdWrapBits(parentTile.getTileType());
    uint32_t stepBits = targetModel.getDmaBdStepBits(parentTile.getTileType());
    uint64_t maxSize = wrapBits > 0 ? (1ULL << wrapBits) - 1 : 0;
    uint64_t maxStride =
        stepBits > 0
            ? (1ULL << stepBits) - 1 +
                  targetModel.getDmaBdStepBias(parentTile.getTileType())
            : 0;

    // The steps and the innermost wrap count 32-bit words, which the
    // lowerings scale them to; where the walk fills every field, the outermost
    // has no wrap, the length bounding it (walkChain counts alike).
    int64_t bits = getBufferElementTypeWidthInBytes() * 8;
    for (auto [at, dim] : llvm::enumerate(*dims)) {
      if (0 == dim.getStride() && dim.getSize() != 1)
        return emitOpError()
               << "Invalid step size; must be a positive integer.";
      if (dim.getStride() > buffer.getNumElements())
        return emitOpError() << "Step size " << std::to_string(dim.getStride())
                             << " exceeds memref size "
                             << std::to_string(buffer.getNumElements());
      bool innermost = at + 1 == dims->size();
      bool unwrapped = at == 0 && dims->size() == maxNDims;
      if (!skipSizeCheck && !unwrapped && !innermost &&
          dim.getSize() > static_cast<int64_t>(maxSize))
        return emitOpError() << "Size may not exceed " << maxSize << ".";
      if (!skipSizeCheck && !unwrapped && innermost &&
          dim.getSize() * bits / 32 > static_cast<int64_t>(maxSize))
        return emitOpError() << "Innermost size may not exceed " << maxSize
                             << " 32-bit words.";
      if (dim.getStride() * bits / 32 > static_cast<int64_t>(maxStride))
        return emitOpError() << "Stride may not exceed " << maxStride
                             << " 32-bit words.";
    }

    // Since streams read 32b words, there's no way to read eg 16b with stride
    // of 2 (ie lower halfs of each 32b). So force it to be 1 (and then in
    // CDODirect/XAIEV2 scale the size by 4/getBufferElementTypeWidthInBytes).
    if (getBufferElementTypeWidthInBytes() < 4 && dims->back().getStride() != 1)
      return emitOpError(
          "For <32b width datatypes, inner-most dim stride must be 1");

    if (getBufferElementTypeWidthInBytes() > 4 && dims->back().getStride() != 1)
      return emitOpError(
          "For >32b width datatypes, inner-most dim stride must be 1");

    // AIE4 BDs have no d0 step field, so a D0 stride would be dropped.
    if (const DmaBdLayout *layout =
            targetModel.getDmaBdLayout(parentTile.getTileType());
        layout && !layout->d0Stride.exists() && dims->back().getSize() > 1 &&
        dims->back().getStride() != 1)
      return emitOpError("AIE4 D0 stride is fixed by hardware and must be 1.");

    // The hardware stepsize/wrap registers are denominated in 32-bit words.
    // lib/Targets/AIERT.cpp's static/CDO lowering converts element-
    // granularity strides/sizes to words by scaling by
    // elementWidthInBytes/4.0 and truncating via an unguarded static_cast;
    // when that scale factor isn't an integer, a declared value that isn't
    // itself a whole number of words is silently replaced by a different,
    // hardware-expressible value instead of being rejected. Reject those
    // values here instead, since they are genuinely inexpressible in the
    // hardware's word-granularity registers. The trigger condition is
    // "element width not a multiple of 4 bytes" rather than "< 4 bytes" so
    // that this also covers the `bfp` block-floating-point types, whose
    // widths (9 and 17 bytes) are >4 bytes but still not word multiples.
    // Dimensions with size == 1 are skipped: the loop runs once so stride is
    // never stepped and that dimension's size/stride do not affect hardware
    // address generation; word alignment is not required for them.
    //
    // Which dim is "innermost" is determined by the last dim with size > 1,
    // not by array position: `dims` is outermost-first, and trailing dims
    // with size == 1 (which never step) do not change which dim actually
    // performs the finest-granularity access. If every dim has size == 1,
    // there is no innermost dim to check and the whole block is skipped.
    int32_t elementWidthInBytes = getBufferElementTypeWidthInBytes();
    if (elementWidthInBytes % 4 != 0) {
      std::optional<size_t> effectiveInnermost;
      for (size_t i = 0; i < dims->size(); i++)
        if ((*dims)[i].getSize() > 1)
          effectiveInnermost = i;
      if (effectiveInnermost.has_value()) {
        for (size_t i = 0; i < dims->size(); i++) {
          BDDimLayoutAttr dim = (*dims)[i];
          if (dim.getSize() <= 1)
            continue;
          if (i == *effectiveInnermost) {
            // Effective innermost dim: the size (element count transferred
            // at this level) must itself be a whole number of 32-bit words.
            if ((dim.getSize() * elementWidthInBytes) % 4)
              return emitOpError()
                     << "Innermost dim size (" << dim.getSize() << ") * "
                     << elementWidthInBytes << "-byte element width = "
                     << (dim.getSize() * elementWidthInBytes)
                     << " bytes: innermost dim size must be a multiple of 4 "
                        "bytes for sub-32b element types (the hardware size "
                        "register is 32-bit-word granularity).";
          } else {
            // Dim outside the effective innermost dim: the stride (address
            // step between elements at this level) must itself be a whole
            // number of 32-bit words.
            if ((dim.getStride() * elementWidthInBytes) % 4)
              return emitOpError()
                     << "Dim " << i << " stride (" << dim.getStride() << ") * "
                     << elementWidthInBytes << "-byte element width = "
                     << (dim.getStride() * elementWidthInBytes)
                     << " bytes: non-innermost dim stride must be a multiple "
                        "of 4 bytes for sub-32b element types (the hardware "
                        "stepsize register is 32-bit-word granularity).";
          }
        }
      }
    }
  }
  if (auto paddims = getPadDimensions(); paddims.has_value()) {
    if (!dims.has_value())
      return emitOpError() << "Padding requires n-d data layouts expressed as"
                           << " wrap(s) and stride(s).";
    const DmaBdLayout *layout =
        targetModel.getDmaBdLayout(parentTile.getTileType());
    llvm::SmallVector<std::pair<DmaBdField, DmaBdField>, 3> padFields;
    if (layout)
      padFields = layout->padFields();
    if (padFields.empty())
      return emitOpError() << "Padding is only supported by memtile dma bds.";
    if (dims->size() != paddims->size())
      return emitOpError() << "Mismatch number of dimensions between padding(s)"
                           << " and wrap(s) and stride(s).";
    size_t numPadded = padFields.size();
    for (auto [d, pad] : llvm::enumerate(llvm::reverse(*paddims)))
      if (d >= numPadded && (pad.getConstPadBefore() || pad.getConstPadAfter()))
        return emitOpError()
               << "a " << paddims->size() << "-dimensional walk pads only its "
               << numPadded << " innermost dimensions";
    int actuallen = 1;
    for (unsigned i = 0; i < paddims->size(); i++) {
      auto dim = (*dims)[i];
      auto paddim = (*paddims)[i];
      actuallen *= paddim.getConstPadBefore() + paddim.getConstPadAfter() +
                   dim.getSize();
      if (std::optional<int32_t> len = getConstantLen(); len.has_value()) {
        if (actuallen > *len)
          return emitOpError() << "Data exceeds len after padding.";
      } else if (getLen()) {
        return emitOpError()
               << "Padding with a runtime len operand is not yet supported; "
                  "use a compile-time constant len with padded BDs.";
      }
    }
    if ((paddims->back().getConstPadBefore() *
         getBufferElementTypeWidthInBytes()) %
        4)
      return emitOpError() << "Inner-most padding-before count must result in"
                           << " padding in 32-bit words.";
    if ((paddims->back().getConstPadAfter() *
         getBufferElementTypeWidthInBytes()) %
        4)
      return emitOpError() << "Inner-most padding-after count must result in"
                           << " padding in 32-bit words.";
    for (auto [d, pad] : llvm::enumerate(llvm::reverse(*paddims))) {
      if (d >= numPadded)
        break;
      int64_t before = pad.getConstPadBefore();
      int64_t after = pad.getConstPadAfter();
      if (d == 0) {
        before = before * getBufferElementTypeWidthInBytes() / 4;
        after = after * getBufferElementTypeWidthInBytes() / 4;
      }
      uint32_t maxBefore = padFields[d].first.mask();
      uint32_t maxAfter = padFields[d].second.mask();
      if (before > maxBefore || after > maxAfter)
        return emitOpError()
               << "D" << d << " pad_before/pad_after exceeds the [0:"
               << (before > maxBefore ? maxBefore : maxAfter) << "] range"
               << (d == 0 ? " of 32-bit words." : ".");
    }
  }
  if (!isUnrankedMemRef &&
      (parentTile.isMemTile() || parentTile.isCoreTile())) {
    // Only a shim DMA reaches an aie.external_buffer.
    auto bufferOp = getBuffer().getDefiningOp<BufferOp>();
    if (!bufferOp)
      return emitOpError("Memtile and core tile DMAs can only access an "
                         "aie.buffer, not an aie.external_buffer.");
    if (auto baseAddr = bufferOp.getAddress(); baseAddr.has_value()) {
      int64_t offsetInBytes = *baseAddr + getOffsetInBytes();
      if (offsetInBytes % 4)
        return emitOpError("bd address must be 4 byte (32b) aligned; got "
                           "base+offset: ")
               << offsetInBytes << " (bytes)";
    }
  }
  if (auto packetInfo = getPacket()) {
    if (failed(verifyAssignedPacket(*this, *packetInfo)))
      return failure();
    if (packetInfo->getPktType() > 7)
      return emitOpError("Packet type field can only hold 3 bits.");
    if (packetInfo->assignedId() >
        getTargetModel(getOperation()).getMaxPacketId())
      return emitOpError("Packet ID field can only hold 5 bits.");
  }

  if (failed(verifyDMABDOutOfOrderId(*this)))
    return failure();

  // A runtime len operand or the static_len attribute both count as having a
  // length here.
  if (!hasLen() && !getBuffer().getType().hasStaticShape())
    return emitOpError() << "buffer with dynamic shape requires static length.";

  if (getBurstLength() != 0 && !parentTile.isShimNOCTile())
    return emitOpError("Burst length is only supported in Shim NOC tiles that "
                       "are connected to the memory-mapped NOC.");

  if (auto axcache = getAxcache()) {
    if (!parentTile.isShimNOCTile()) {
      return emitOpError("AxCACHE is only supported in Shim NOC tiles "
                         "that are connected to the memory-mapped NOC.");
    }
    if (axcache > 0xF) {
      return emitOpError("AxCache value out of 4-bit range.");
    }
  }

  return verifyDMABDIteration(*this, parentTile.getTileType());
}

LogicalResult DMABDPACKETOp::verify() {
  // Both fields read back signed (AIEI32Attr), so the range is two-sided even
  // though the hardware fields are unsigned: aie.dma_bd_packet(-1, -1) parses.
  if (getPacketType() < 0 || getPacketType() > 7)
    return emitOpError("Packet type field can only hold 3 bits.");
  if (getPacketID() < 0 ||
      getPacketID() >
          static_cast<int32_t>(getTargetModel(getOperation()).getMaxPacketId()))
    return emitOpError("Packet ID field can only hold 5 bits.");
  return success();
}

std::optional<int64_t> DMABDOp::getStaticLenInBytes() {
  int64_t elems;
  if (std::optional<int32_t> len = getConstantLen()) {
    elems = static_cast<uint32_t>(*len);
  } else {
    // With runtime sizes/strides, an omitted len is their inner extent
    // (AIEDMATasksToNPU), not the whole buffer.
    if (hasLen() || !getSizes().empty() || !getStrides().empty())
      return std::nullopt;
    auto buffer = dyn_cast<MemRefType>(getBuffer().getType());
    if (!buffer || !buffer.hasStaticShape())
      return std::nullopt;
    elems = buffer.getNumElements();
  }
  return llvm::checkedMul(
      elems, static_cast<int64_t>(getBufferElementTypeWidthInBytes()));
}

uint32_t DMABDOp::getAxcacheOrDefault() {
  return getAxcache().value_or(
      getTargetModel(getOperation()).getDefaultAxCache());
}

//===----------------------------------------------------------------------===//
// DMAStartOp
//===----------------------------------------------------------------------===//

static LogicalResult FoldDMAStartOp(DMAStartOp op, PatternRewriter &rewriter) {

  llvm::SetVector<Block *> reachable;
  SmallVector<Block *, 16> worklist;
  Block *firstBD = op.getSuccessor(0);
  reachable.insert(firstBD);
  worklist.push_back(firstBD);
  while (!worklist.empty()) {
    Block *block = worklist.pop_back_val();
    if (block->empty())
      continue;
    auto successors = block->getTerminator()->getSuccessors();
    for (auto *i : successors) {
      if (!reachable.contains(i)) {
        reachable.insert(i);
        worklist.push_back(i);
      }
    }
  }

  // BD chain ends with an EndOp, indicating non-repeating pattern: BD chain
  // folding not applicable.
  if (isa<EndOp>((reachable.back())->getTerminator()))
    return failure();

  // Check for identical bds.
  auto areEquivalentBDs = [](Block *b1, Block *b2) {
    auto b1OpRange = b1->without_terminator();
    auto b2OpRange = b2->without_terminator();
    if (llvm::range_size(b1OpRange) != llvm::range_size(b2OpRange))
      return false;
    if (!llvm::all_of(llvm::zip_equal(b1OpRange, b2OpRange),
                      [](std::tuple<Operation &, Operation &> pair) {
                        return OperationEquivalence::isEquivalentTo(
                            &std::get<0>(pair), &std::get<1>(pair),
                            OperationEquivalence::IgnoreLocations);
                      }))
      return false;
    return true;
  };

  // Get a vector of unique BDs.
  SmallVector<Block *> uniquePattern;
  const auto *patternIt = reachable.begin();
  while (patternIt != reachable.end() &&
         llvm::none_of(uniquePattern, [patternIt, areEquivalentBDs](Block *b1) {
           return areEquivalentBDs(*patternIt, b1);
         })) {
    uniquePattern.push_back(*patternIt);
    patternIt++;
  }

  // No block repeats, so there is no sub-chain to collapse.
  if (patternIt == reachable.end())
    return failure();

  unsigned idx = 0;
  while (patternIt != reachable.end()) {
    // BD repetition found. Check if repeating pattern.
    if (!areEquivalentBDs(*patternIt, uniquePattern[idx]))
      return failure();
    patternIt++;
    idx = (idx + 1) % uniquePattern.size();
  }

  // Repeating BD chains detected. Erasing repetitions.
  auto lastBDTerm = cast<NextBDOp>(reachable.back()->getTerminator());
  auto lastUniqueBDTerm = cast<NextBDOp>(uniquePattern.back()->getTerminator());
  rewriter.modifyOpInPlace(lastUniqueBDTerm, [&] {
    lastUniqueBDTerm.setSuccessor(lastBDTerm.getSuccessor());
  });

  return success();
}

// Canonicalization pattern for DMABDOp: on shim tiles, fold a contiguous
// row-major ND access pattern into canonical linear form (no dimensions
// attribute), so that the hardware uses the wide buffer_length register.
namespace {
struct LinearizeContiguousBDTransfer : public mlir::OpRewritePattern<DMABDOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(DMABDOp op, mlir::PatternRewriter &rewriter) const override {
    if (op.getStaticSizes().value_or(llvm::ArrayRef<int64_t>{}).empty())
      return mlir::failure();

    // Only fire for shim DMA BDs: ExternalBufferOp buffer
    // (dma_configure_task_for stage), parent TileElement is shim
    // (dma_configure_task stage), or inside ShimDMAOp (after full lowering).
    bool bufferIsExternal =
        isa_and_nonnull<ExternalBufferOp>(op.getBuffer().getDefiningOp());
    TileElement parentElem = getParentTileElement(op.getOperation());
    TileLike parentTileLike =
        parentElem ? parentElem.getTileLike() : TileLike{};
    bool parentIsShim = parentTileLike && parentTileLike.isShimTile();
    bool inShimDMA = (bool)op->getParentOfType<ShimDMAOp>();
    if (!bufferIsExternal && !parentIsShim && !inShimDMA)
      return mlir::failure();

    // Only ND dimensions that are all-constant can be linearized; decline
    // silently on runtime-valued sizes/strides so valid dynamic IR doesn't get
    // a spurious diagnostic.
    auto isConstant = [](mlir::Value v) {
      return mlir::getConstantIntValue(v).has_value();
    };
    if (!llvm::all_of(op.getSizes(), isConstant) ||
        !llvm::all_of(op.getStrides(), isConstant))
      return mlir::failure();
    std::optional<llvm::SmallVector<BDDimLayoutAttr>> dims =
        op.getFoldedDimensions([&]() { return op.emitError(); });
    if (!dims.has_value() || dims->empty())
      return mlir::failure();
    if (!xilinx::AIE::isContiguousBDTransfer(*dims))
      return mlir::failure();
    // Already linear (single dimension with stride 1)?
    if (dims->size() == 1 && dims->front().getStride() == 1)
      return mlir::failure();

    int64_t product = 1;
    for (BDDimLayoutAttr dim : *dims)
      product *= dim.getSize();

    // len < product: the outermost dim describes a hardware BD iteration
    // (preserved downstream as iteration_size/stride). Don't fold it away.
    // A runtime len can't be compared, so bail. Also bail if len is absent but
    // the buffer is unranked (can't safely infer product == full transfer).
    if (!op.hasLen() && !op.getBuffer().getType().hasStaticShape())
      return mlir::failure();
    std::optional<int32_t> lenVal = op.getConstantLen();
    if (lenVal.has_value() && static_cast<int64_t>(*lenVal) != product)
      return mlir::failure();
    int32_t len = static_cast<int32_t>(product);

    // Rewrite to a linear BD: len as the static_len attribute, sizes/strides
    // cleared. Other attributes are preserved.
    rewriter.modifyOpInPlace(op, [&]() {
      op.getLenMutable().clear();
      op.setStaticLen(len);
      op.getSizesMutable().clear();
      op.getStridesMutable().clear();
      op.setStaticSizes(std::nullopt);
      op.setStaticStrides(std::nullopt);
    });
    return mlir::success();
  }
};
} // namespace

// Canonicalization pattern for DMABDOp: fold a constant offset/len/size/stride
// operand back into the corresponding static_* attribute, removing the operand.
namespace {
struct FoldConstantBDDimList : public mlir::OpRewritePattern<DMABDOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(DMABDOp op, mlir::PatternRewriter &rewriter) const override {
    if (op.getSizes().empty() && op.getStrides().empty() && !op.getOffset() &&
        !op.getLen())
      return mlir::failure();
    llvm::SmallVector<mlir::OpFoldResult> sizes = op.getMixedSizes();
    llvm::SmallVector<mlir::OpFoldResult> strides = op.getMixedStrides();
    // foldDynamicIndexList returns success() only if it replaced a dynamic
    // entry with a constant. Bitwise (not logical) OR is deliberate: both
    // calls must run unconditionally, so strides still folds even once
    // sizes already succeeded.
    // NOLINTNEXTLINE(clang-diagnostic-bitwise-instead-of-logical)
    bool changed = succeeded(mlir::foldDynamicIndexList(sizes)) |
                   succeeded(mlir::foldDynamicIndexList(strides));

    // Fold a constant offset/len operand into its static_* attribute.
    std::optional<int32_t> foldOffset, foldLen;
    if (op.getOffset())
      if (auto c = mlir::getConstantIntValue(op.getOffset()))
        foldOffset = static_cast<int32_t>(*c);
    if (op.getLen())
      if (auto c = mlir::getConstantIntValue(op.getLen()))
        foldLen = static_cast<int32_t>(*c);
    changed |= foldOffset.has_value() || foldLen.has_value();

    if (!changed)
      return mlir::failure();

    llvm::SmallVector<int64_t> staticSizes, staticStrides;
    llvm::SmallVector<mlir::Value> dynSizes, dynStrides;
    mlir::dispatchIndexOpFoldResults(sizes, dynSizes, staticSizes);
    mlir::dispatchIndexOpFoldResults(strides, dynStrides, staticStrides);

    // Without `len`, a BD with runtime dims transfers their d0*d1*d2 extent,
    // but a fully static one transfers its whole buffer. Pin the extent
    // before the last runtime dim folds away so the transfer keeps its size.
    bool wasDynamic = !op.getSizes().empty() || !op.getStrides().empty();
    if (!op.hasLen() && wasDynamic && dynSizes.empty() && dynStrides.empty() &&
        !staticSizes.empty()) {
      int64_t extent = 1;
      for (int64_t s : llvm::ArrayRef(staticSizes).take_back(3))
        extent *= s;
      foldLen = static_cast<int32_t>(extent);
    }

    rewriter.modifyOpInPlace(op, [&]() {
      op.getSizesMutable().assign(dynSizes);
      op.getStridesMutable().assign(dynStrides);
      // Leave the static arrays unset when there is no ND layout so they elide.
      if (staticSizes.empty())
        op.removeStaticSizesAttr();
      else
        op.setStaticSizes(staticSizes);
      if (staticStrides.empty())
        op.removeStaticStridesAttr();
      else
        op.setStaticStrides(staticStrides);
      if (foldOffset) {
        op.getOffsetMutable().clear();
        op.setStaticOffset(foldOffset);
      }
      if (foldLen) {
        op.getLenMutable().clear();
        op.setStaticLen(foldLen);
      }
    });
    return mlir::success();
  }
};
} // namespace

void DMABDOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                          MLIRContext *context) {
  results.add<FoldConstantBDDimList, LinearizeContiguousBDTransfer>(context);
}

void DMAStartOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                             MLIRContext *context) {
  results.add(FoldDMAStartOp);
}

RouteEndpointOp DMAStartOp::getEndpointOp() {
  FlatSymbolRefAttr name = getEndpoint();
  if (!name)
    return nullptr;
  return SymbolTable::lookupNearestSymbolFrom<RouteEndpointOp>(*this, name);
}

LogicalResult DMAStartOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  FlatSymbolRefAttr name = getEndpoint();
  if (!name)
    return success();
  auto program = dyn_cast<DmaBody>((*this)->getParentOp());
  auto device = (*this)->getParentOfType<DeviceOp>();
  if (!program || !device)
    return emitOpError("only a tile's DMA program may name its channel by a "
                       "route endpoint");
  auto endpoint = symbolTable.lookupSymbolIn<RouteEndpointOp>(device, name);
  if (!endpoint)
    return emitOpError() << name << " is not an aie.route_endpoint";
  if (endpoint.getBundle() != WireBundle::DMA)
    return emitOpError() << name << " names a "
                         << stringifyWireBundle(endpoint.getBundle())
                         << " port, not a DMA channel";
  auto here = cast<TileLike>(program.getTile().getDefiningOp());
  TileLike there = endpoint.getTileLike();
  bool sameTile = endpoint.getTile() == program.getTile() ||
                  (here.tryGetCol() && here.tryGetRow() &&
                   here.tryGetCol() == there.tryGetCol() &&
                   here.tryGetRow() == there.tryGetRow());
  if (!sameTile)
    return emitOpError() << name
                         << " is on a different tile than this DMA program";
  return success();
}

LogicalResult DMAStartOp::verify() {
  if (getPadValue() != 0) {
    if (!isa<MemTileDMAOp>(getOperation()->getParentOp()))
      return emitOpError("pad_value is only supported on memtile DMA channels");
    if (getChannelDir() != DMAChannelDir::MM2S)
      return emitOpError("pad_value is only supported on MM2S DMA channels");
    if (!getTargetModel(getOperation()).isMemTilePadValueSupported())
      return emitOpError("pad_value requires the CONSTANT_PAD_VALUE register, "
                         "unavailable on this target");
  }
  if (auto program = dyn_cast<TileElement>((*this)->getParentOp());
      program && !getEndpoint())
    if (failed(verifyControlOrTraceDMAChannel(
            getOperation(), program.getTileLike(), getChannelDir(),
            getChannelIndex())))
      return failure();
  if (failed(verifyDMARepeatCount(getOperation(), getRepeatCount())))
    return failure();
  if (auto program = dyn_cast<DmaBody>((*this)->getParentOp());
      program && !getEndpoint() &&
      failed(verifyDMAChannelIndex(
          getOperation(), cast<TileLike>(program.getTile().getDefiningOp()),
          getChannelDir(), getChannelIndex())))
    return failure();
  SmallVector<DMABDOp> bds;
  if (getOutOfOrder()) {
    llvm::SmallPtrSet<Block *, 8> visited;
    for (Block *b = getDest(); b && visited.insert(b).second;
         b = b->getNumSuccessors() > 0 ? b->getSuccessor(0) : nullptr)
      llvm::append_range(bds, b->getOps<DMABDOp>());
  }
  return verifyOutOfOrderChannel(getOperation(), getChannelDir(),
                                 getOutOfOrder(), bds);
}

//===----------------------------------------------------------------------===//
// SwitchboxOp
//===----------------------------------------------------------------------===//

LogicalResult SwitchboxOp::verify() {
  // The remaining checks (port bounds, legal-connection rules) are all keyed
  // off the target model for a placed tile. Before --aie-place-tiles runs the
  // tile is still an aie.logical_tile, so defer those checks to the
  // post-placement re-verify -- mirroring how UsesAreAccessible and FlowOp
  // skip target-model checks on logical tiles.
  if (!isa<TileOp>(getTile().getDefiningOp()))
    return success();

  Region &body = getConnections();
  DenseSet<Port> sourceset;
  DenseSet<Port> destset;
  auto tile = getTileOp();
  const auto &targetModel = getTargetModel(tile);
  if (body.empty())
    return emitOpError("should have non-empty body");
  // A circuit connection claims its source port wherever it appears.
  for (auto connectOp : body.front().getOps<ConnectOp>())
    sourceset.insert({connectOp.getSourceBundle(), connectOp.sourceIndex()});
  for (auto &ops : body.front()) {
    // Would be simpler if this could be templatized.
    auto checkBound = [&ops](StringRef dir, WireBundle bundle, int index,
                             int bound) -> LogicalResult {
      if (index >= bound) {
        if (bound > 0)
          return ops.emitOpError("index ")
                 << index << " for " << dir << " bundle "
                 << stringifyWireBundle(bundle) << " must be less than "
                 << bound;
        return ops.emitOpError()
               << dir << " bundle " << stringifyWireBundle(bundle)
               << " not supported; index: " << index << ", bound: " << bound;
      }
      return success();
    };

    if (auto connectOp = dyn_cast<ConnectOp>(ops)) {
      Port source = {connectOp.getSourceBundle(), connectOp.sourceIndex()};

      Port dest = {connectOp.getDestBundle(), connectOp.destIndex()};
      if (destset.count(dest)) {
        return connectOp.emitOpError()
               << "; connecting " << to_string(source) << " to "
               << to_string(dest) << " on "
               << to_string(this->getTileOp().getTileID())
               << " targets same dst as another connect op; existing "
                  "destinations: "
               << llvm::join(llvm::map_range(
                                 destset, [](auto &p) { return to_string(p); }),
                             ", ");
      }
      destset.insert(dest);

      if (connectOp.sourceIndex() < 0)
        return connectOp.emitOpError("source index cannot be less than zero");

      if (checkBound("source", connectOp.getSourceBundle(),
                     connectOp.sourceIndex(),
                     getNumSourceConnections(connectOp.getSourceBundle()))
              .failed())
        return failure();

      if (connectOp.destIndex() < 0)
        return connectOp.emitOpError("dest index cannot be less than zero");

      if (checkBound("dest", connectOp.getDestBundle(), connectOp.destIndex(),
                     getNumDestConnections(connectOp.getDestBundle()))
              .failed())
        return failure();

      // Stream switch connection constraints
      if (!isLegalTileConnection(tile, targetModel, connectOp))
        return connectOp.emitOpError("illegal stream switch connection");

    } else if (auto connectOp = dyn_cast<MasterSetOp>(ops)) {
      Port dest = {connectOp.getDestBundle(), connectOp.destIndex()};
      if (destset.count(dest))
        return connectOp.emitOpError("targets same destination ")
               << stringifyWireBundle(dest.bundle) << ": " << dest.channel
               << " as another connect or masterset operation";
      destset.insert(dest);

      if (connectOp.destIndex() < 0)
        return connectOp.emitOpError("dest index cannot be less than zero");

      if (checkBound("dest", connectOp.getDestBundle(), connectOp.destIndex(),
                     getNumDestConnections(connectOp.getDestBundle()))
              .failed())
        return failure();

      // The single-arbiter invariant is checked by MasterSetOp::verify.
    } else if (auto connectOp = dyn_cast<PacketRulesOp>(ops)) {
      Port source = {connectOp.getSourceBundle(), connectOp.sourceIndex()};
      if (sourceset.count(source))
        return connectOp.emitOpError("packet switched source ")
               << stringifyWireBundle(source.bundle) << source.channel
               << " cannot match another connect or masterset operation";
      sourceset.insert(source);

    } else if (auto amselOp = dyn_cast<AMSelOp>(ops)) {
      std::vector<MasterSetOp> mstrs;
      std::vector<PacketRulesOp> slvs;
      for (auto *user : amselOp.getResult().getUsers()) {
        if (auto s = dyn_cast<PacketRuleOp>(user)) {
          auto pktRules = cast<PacketRulesOp>(s->getParentOp());
          slvs.push_back(pktRules);
        } else if (auto m = dyn_cast<MasterSetOp>(user))
          mstrs.push_back(m);
      }
      for (auto m : mstrs) {
        for (auto s : slvs) {
          // Stream switch connection constraints
          if (!isLegalTileConnection(tile, targetModel, m, s)) {
            return amselOp->emitOpError("illegal stream switch connection");
          }
        }
      }
    } else if (isa<EndOp>(ops)) {
      // continue;
    } else {
      return ops.emitOpError("cannot be contained in a Switchbox op");
    }
  }

  return success();
}

template <typename... ParentOpTypes>
struct HasSomeParent {
  static LogicalResult verifyTrait(Operation *op) {
    Operation *operation = op->getParentOp();
    while (operation) {
      if (llvm::isa_and_nonnull<ParentOpTypes...>(operation))
        return success();
      operation = operation->getParentOp();
    }
    return failure();
  }
};

TileOp LockOp::getTileOp() {
  return cast<TileElement>(this->getOperation()).getTileOp();
}

LogicalResult LockOp::verify() {
  if (auto result = UsesAreAccessible::verifyTrait(*this); result.failed())
    return result;

  if (auto lockID = getLockID()) {
    TileLike tileLike = getTileLike();
    if (!tileLike)
      return emitOpError("tile operand must implement TileLike interface");
    const auto &targetModel = getTargetModel(*this);
    auto tileType = tileLike.getTileType();
    if (int numLocks = targetModel.getNumLocks(tileType); *lockID >= numLocks)
      return emitOpError("lock assigned invalid id (maximum is ")
             << numLocks - 1 << ")";
  }

  if (std::optional<int32_t> init = getInit()) {
    int64_t max = getTargetModel(*this).getMaxLockValue();
    if (*init < 0 || *init > max)
      return emitOpError("init value ")
             << *init << " is outside the lock's range [0, " << max << "]";
  }

  return success();
}

// Look up for compile-time constant lock values, if any.
// Returns std::nullopt if lock value does not reference an `arith.constant`.
static std::optional<int32_t> getConstantLockValue(UseLockOp op) {
  if (auto constant = op.getValue().getDefiningOp<arith::ConstantOp>())
    if (auto intAttr = llvm::dyn_cast<IntegerAttr>(constant.getValue()))
      return (int32_t)intAttr.getInt();
  return std::nullopt;
}

struct UsesOneLockInDMABlock {
  static LogicalResult verifyTrait(Operation *op) {
    auto *block = op->getBlock();
    int lockID = -1;
    for (auto op : block->getOps<UseLockOp>()) {
      // A sibling whose lock is not an aie.lock is rejected by its own
      // verifier.
      if (auto lock = op.getLock().getDefiningOp<LockOp>();
          lock && lock.getLockID().has_value()) {
        if (lockID != -1 && lockID != lock.getLockIDValue())
          return failure();
        lockID = lock.getLockIDValue();
      }
    }
    return success();
  }
};

struct AcquireReleaseOneStateInDMABlock {
  static LogicalResult verifyTrait(Operation *op) {
    auto *block = op->getBlock();
    int acqValue = -1, relValue = -1;
    for (auto op : block->getOps<UseLockOp>()) {
      // Non-constant lock values cannot be compared here; the passes that
      // require a constant enforce that separately via getConstantValue().
      auto value = getConstantLockValue(op);
      if (!value)
        continue;
      if (op.acquire() || op.acquireGE()) {
        if (acqValue != -1 && acqValue != *value) {
          return failure();
        }
        acqValue = *value;
      } else if (op.release()) {
        if (relValue != -1 && relValue != *value) {
          return failure();
        }
        relValue = *value;
      }
    }
    return success();
  }
};

struct AccessesLocalLocks {
  static LogicalResult verifyTrait(Operation *op) {
    if (auto memOp = op->getParentOfType<MemOp>()) {
      auto useLock = cast<UseLockOp>(op);
      if (auto lock = useLock.getLockOp(); lock.getTile() != memOp.getTile())
        return failure();
    }
    return success();
  }
};

// Whether `op` is in an aiex.dma_configure_task(_for). Checked by name to avoid
// a dependency on the AIEX dialect.
static bool isInRuntimeDmaTask(Operation *op) {
  for (Operation *parent = op->getParentOp(); parent;
       parent = parent->getParentOp()) {
    StringRef name = parent->getName().getStringRef();
    if (name == "aiex.dma_configure_task" ||
        name == "aiex.dma_configure_task_for")
      return true;
  }
  return false;
}

LogicalResult UseLockOp::verify() {
  // AIE.useLock cannot be used at the top level
  if (llvm::isa_and_nonnull<DeviceOp, ModuleOp>((*this)->getParentOp()))
    return (*this)->emitOpError("must be used in a core or memory operation.");

  bool inDmaBlock =
      HasSomeParent<MemOp, MemTileDMAOp, ShimDMAOp>::verifyTrait(*this)
          .succeeded();
  // A BD's lock fields are programmed from the aie.lock. In a core or a
  // function the operand is a lock ID that may be a runtime value
  // (--aie-localize-locks makes it a constant index), so it is not checked.
  if ((inDmaBlock || isInRuntimeDmaTask(*this)) &&
      !getLock().getDefiningOp<LockOp>())
    return (*this)->emitOpError("lock operand is not an aie.lock");

  const auto &targetModel = getTargetModel(*this);
  if (targetModel.getTargetArch() == AIEArch::AIE1 && acquireGE())
    return (*this)->emitOpError(
        "AcquireGreaterEqual is not supported in AIE1.");

  // Locks used inside a DMA/BD block are configured via static register writes
  // and therefore require a compile-time constant value.
  if (inDmaBlock && !getConstantLockValue(*this))
    return (*this)->emitOpError(
        "lock value in a DMA/BD block must be a compile-time constant "
        "(defined by an arith.constant).");

  // Otherwise, AIE.useLock should be inside MemOp, MemTileDMAOp, or
  // ShimDMAOp,
  if (inDmaBlock) {
    if (!(*this)->getBlock())
      return (*this)->emitOpError("is not in a block.");

    if (targetModel.getTargetArch() == AIEArch::AIE1 &&
        UsesOneLockInDMABlock::verifyTrait(*this).failed())
      return (*this)->emitOpError(
          "used in a DMA block that have multiple locks.");

    if (AcquireReleaseOneStateInDMABlock::verifyTrait(*this).failed())
      return (*this)->emitOpError("acquires/releases the lock in a DMA block "
                                  "from/to multiple states.");

    if (HasSomeParent<MemOp>::verifyTrait(*this).succeeded() &&
        AccessesLocalLocks::verifyTrait(*this).failed())
      return (*this)->emitOpError("can only access a lock in the same tile");
    return success();

    // Or it can be in a CoreOp, or some FuncOp called from a CoreOp
  }
  if (HasSomeParent<CoreOp, func::FuncOp>::verifyTrait(*this).succeeded()) {
    return success();
  }
  // Or it can be in a DMAConfigureTaskOp or DMAConfigureTaskForOp (for runtime
  // DMA configuration).
  if (isInRuntimeDmaTask(*this))
    return success();
  return (*this)->emitOpError()
         << "expects some parent op to be one of "
         << "AIE::device, AIE::core, func::func, AIE::mem, AIE::shimDMA, or "
            "AIEX::dma_configure_task";
}

#include "aie/Dialect/AIE/IR/AIEEnums.cpp.inc"
#include "aie/Dialect/AIE/IR/AIEInterfaces.cpp.inc"

//===----------------------------------------------------------------------===//
// TraceEventAttr
//===----------------------------------------------------------------------===//

// Custom parser for TraceEventAttr value (uses shared helper)
static ParseResult parseTraceEventValue(AsmParser &parser, Attribute &value) {
  return xilinx::AIE::parseTraceEvent(parser, value);
}

// Custom printer for TraceEventAttr value (uses shared helper)
static void printTraceEventValue(AsmPrinter &printer, Attribute value) {
  xilinx::AIE::printTraceEventEnum(printer, value);
}

// Custom parser for TraceEventAttr value (uses shared helper)
static ParseResult parseTraceRegValue(OpAsmParser &parser, Attribute &value) {

  // Try to parse as number
  int64_t intValue;
  OptionalParseResult parseResult = parser.parseOptionalInteger(intValue);
  if (parseResult.has_value() && succeeded(parseResult.value())) {
    MLIRContext *ctx = parser.getContext();
    value = IntegerAttr::get(IntegerType::get(ctx, 32), intValue);
    return success();
  }
  return xilinx::AIE::parseTraceEvent(parser, value);
}

// Custom printer for TraceEventAttr value (uses shared helper)
static void printTraceRegValue(OpAsmPrinter &printer, Operation *op,
                               Attribute value) {
  // if it's an intattr
  if (auto intAttr = llvm::dyn_cast<IntegerAttr>(value)) {
    printer << intAttr.getInt();
    return;
  }
  xilinx::AIE::printTraceEventEnum(printer, value);
}

// Helper to parse a LockBlocking enum keyword.
#define GET_OP_CLASSES
#include "aie/Dialect/AIE/IR/AIEOps.cpp.inc"

FailureOr<int32_t> UseLockOp::getConstantValue() {
  if (auto value = getConstantLockValue(*this))
    return *value;
  return emitOpError("expected the lock value to be a compile-time constant "
                     "(defined by an arith.constant).");
}

LogicalResult UseLockOp::canonicalize(UseLockOp op, PatternRewriter &rewriter) {
  // An AcquireGreaterEqual by a compile-time-constant 0 is a no-op: the lock is
  // already >= 0 (semaphore values are non-negative) and it decrements the lock
  // by 0. A buffer descriptor's acquire is kept: its release needs the pair.
  if (op.acquireGE() && op->getBlock()->getOps<DMABDOp>().empty()) {
    if (auto value = getConstantLockValue(op); value && *value == 0) {
      rewriter.eraseOp(op);
      return success();
    }
  }
  return failure();
}

TileOp SwitchboxOp::getTileOp() {
  return cast<TileElement>(this->getOperation()).getTileOp();
}

size_t SwitchboxOp::getNumSourceConnections(WireBundle bundle) {
  auto tile = getTileOp();
  const auto &targetModel = getTargetModel(*this);
  return targetModel.getNumSourceSwitchboxConnections(tile.getCol(),
                                                      tile.getRow(), bundle);
}

size_t SwitchboxOp::getNumDestConnections(WireBundle bundle) {
  auto tile = getTileOp();
  const auto &targetModel = getTargetModel(*this);
  return targetModel.getNumDestSwitchboxConnections(tile.getCol(),
                                                    tile.getRow(), bundle);
}

TileOp ShimMuxOp::getTileOp() {
  return cast<TileElement>(this->getOperation()).getTileOp();
}

WireBundle xilinx::AIE::getConnectingBundle(WireBundle dir) {
  switch (dir) {
  case WireBundle::North:
    return WireBundle::South;
  case WireBundle::South:
    return WireBundle::North;
  case WireBundle::East:
    return WireBundle::West;
  case WireBundle::West:
    return WireBundle::East;
  case WireBundle::North32:
    return WireBundle::South32;
  case WireBundle::South32:
    return WireBundle::North32;
  case WireBundle::East32:
    return WireBundle::West32;
  case WireBundle::West32:
    return WireBundle::East32;
  case WireBundle::NorthControl:
    return WireBundle::SouthControl;
  case WireBundle::SouthControl:
    return WireBundle::NorthControl;
  default:
    return dir;
  }
}

std::optional<std::pair<TileID, Port>>
xilinx::AIE::getLinkedInput(TileID tile, Port output) {
  switch (output.bundle) {
  case WireBundle::North:
  case WireBundle::North32:
  case WireBundle::NorthControl:
    tile.row++;
    break;
  case WireBundle::South:
  case WireBundle::South32:
    tile.row--;
    break;
  case WireBundle::East:
  case WireBundle::East32:
    tile.col++;
    break;
  case WireBundle::West:
  case WireBundle::West32:
    tile.col--;
    break;
  case WireBundle::Switch512:
    return std::pair(tile, Port{WireBundle::Switch32, output.channel});
  case WireBundle::Switch32:
    return std::pair(tile, Port{WireBundle::Switch512, output.channel});
  default:
    return std::nullopt;
  }
  return std::pair(tile,
                   Port{getConnectingBundle(output.bundle), output.channel});
}

std::optional<std::pair<TileID, Port>>
xilinx::AIE::getConnectingWireEndpoint(const AIETargetModel &targetModel,
                                       TileID tile, Port port) {
  auto endpoint = getLinkedInput(tile, port);
  if (!endpoint || !targetModel.isValidTile(endpoint->first))
    return std::nullopt;
  return endpoint;
}

//===----------------------------------------------------------------------===//
// BDChainOp
//===----------------------------------------------------------------------===//

ParseResult BDChainOp::parse(OpAsmParser &parser, OperationState &result) {
  SmallVector<OpAsmParser::Argument> entryArgs;

  // Symbol name, e.g. @my_chain
  StringAttr symNameAttr;
  if (parser.parseSymbolName(symNameAttr, SymbolTable::getSymbolAttrName(),
                             result.attributes)) {
    return failure();
  }

  // Entry arguments (placeholders), e.g. (%addr: memref<1xi32>)
  ParseResult argParseResult = parser.parseCommaSeparatedList(
      OpAsmParser::Delimiter::Paren, [&]() -> ParseResult {
        OpAsmParser::Argument argument;
        if (parser.parseArgument(argument, true, true)) {
          return failure();
        }
        entryArgs.push_back(argument);
        return success();
      });
  if (argParseResult) {
    return argParseResult;
  }

  // BD Chain Body
  auto *body = result.addRegion();
  ParseResult bodyParseResult = parser.parseRegion(*body, entryArgs, false);
  if (bodyParseResult) {
    return bodyParseResult;
  }

  return success();
}

void BDChainOp::print(OpAsmPrinter &printer) {
  auto taskName =
      (*this)
          ->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName())
          .getValue();
  printer << ' ';
  printer.printSymbolName(taskName);

  Region &body = getRegion();
  auto argsIter = body.getArguments();
  printer << '(';
  for (auto *it = argsIter.begin(); it != argsIter.end(); ++it) {
    if (it != argsIter.begin()) {
      printer << ", ";
    }
    printer.printRegionArgument(*it);
  }
  printer << ')';

  printer << ' ';
  printer.printRegion(body, false, true);
}

//===----------------------------------------------------------------------===//
// ShimDMAAllocationOp
//===----------------------------------------------------------------------===//

LogicalResult ShimDMAAllocationOp::verify() {
  // A block argument has no defining op.
  TileLike tileLike =
      llvm::dyn_cast_or_null<TileLike>(getTile().getDefiningOp());
  if (!tileLike) {
    return emitOpError("tile operand must implement TileLike interface");
  }

  if (!tileLike.isShimNOCorPLTile()) {
    // if placed, provide detailed error message
    auto col = tileLike.tryGetCol();
    auto row = tileLike.tryGetRow();
    if (col && row) {
      return emitOpError("tile must be a shim tile, but got tile(")
             << *col << ", " << *row << ")";
    }
    return emitOpError("tile must be a shim tile");
  }

  if (!getPlio()) {
    // Refuse a missing channel here; AIE4 lowering cannot look up its regs.
    if (failed(verifyDMAChannel(getOperation(), tileLike, getChannelDir(),
                                getChannelIndex())))
      return failure();
  } else if (getDMAChannelBundle(getChannelDir()) != WireBundle::DMA) {
    return emitOpError("a PLIO allocation must be MM2S or S2MM");
  }

  if (ArrayAttr proofs = getConsumedByAttr()) {
    auto device = (*this)->getParentOfType<DeviceOp>();
    if (failed(verifyConsumedBy(
            *this, proofs, getChannelDir() == DMAChannelDir::MM2S,
            "aie.shim_dma_allocation", [&](FlatSymbolRefAttr symbol) {
              auto output = getForSymbol(device, symbol.getValue());
              return output && output.getChannelDir() == DMAChannelDir::S2MM;
            })))
      return failure();
  }

  if (failed(verifyAssignedPacket(*this, getPacketAttr())))
    return failure();
  if (!getPlio())
    return success();
  std::optional<int> col = tileLike.tryGetCol();
  std::optional<int> row = tileLike.tryGetRow();
  if (!col || !row)
    return success();
  const AIETargetModel &targetModel = getTargetModel(getOperation());
  // MM2S is a PLIO source of the shim mux, or the switchbox without one.
  bool mm2s = getChannelDir() == DMAChannelDir::MM2S;
  uint32_t ports = targetModel.hasShimMux(*col, *row)
                       ? (mm2s ? targetModel.getNumSourceShimMuxConnections(
                                     *col, *row, WireBundle::PLIO)
                               : targetModel.getNumDestShimMuxConnections(
                                     *col, *row, WireBundle::PLIO))
                       : (mm2s ? targetModel.getNumSourceSwitchboxConnections(
                                     *col, *row, WireBundle::PLIO)
                               : targetModel.getNumDestSwitchboxConnections(
                                     *col, *row, WireBundle::PLIO));
  int64_t channel = getChannelIndex();
  if (channel < 0 || channel >= static_cast<int64_t>(ports))
    return emitOpError("PLIO channel ")
           << channel << " is out of range: the tile has " << ports << " "
           << stringifyDMAChannelDir(getChannelDir()) << " PLIO ports";
  return success();
}

TileOp ShimDMAAllocationOp::getTileOp() {
  return dyn_cast_or_null<TileOp>(getTile().getDefiningOp());
}

ShimDMAAllocationOp ShimDMAAllocationOp::getForSymbol(DeviceOp device,
                                                      llvm::StringRef symbol) {
  Operation *maybeOp = device.lookupSymbol(symbol);
  if (maybeOp) {
    if (ShimDMAAllocationOp op = dyn_cast<ShimDMAAllocationOp>(maybeOp)) {
      return op;
    }
  }
  return nullptr;
}

//===----------------------------------------------------------------------===//
// ObjectFifoRearmBindingOp
//===----------------------------------------------------------------------===//

LogicalResult ObjectFifoRearmBindingOp::verify() {
  if (getChannelDirs().size() != getChannelTiles().size())
    return emitOpError("expected one channel_dirs entry per channel tile (")
           << getChannelTiles().size() << " tiles, " << getChannelDirs().size()
           << " dirs)";
  if (getChannelIndices().size() != getChannelTiles().size())
    return emitOpError("expected one channel_indices entry per channel tile (")
           << getChannelTiles().size() << " tiles, "
           << getChannelIndices().size() << " indices)";
  if (getLockInits().size() != getLocks().size())
    return emitOpError("expected one lock_inits entry per lock (")
           << getLocks().size() << " locks, " << getLockInits().size()
           << " inits)";
  // head_bd_ids / repeat_counts are optional (populated by
  // --aie-assign-bd-ids), but if present they are one-per-channel and travel as
  // a pair: the re-push needs both, so a binding carrying one without the other
  // is malformed.
  if (getHeadBdIds().has_value() != getRepeatCounts().has_value())
    return emitOpError("head_bd_ids and repeat_counts must both be set or both "
                       "be absent");
  if (auto headBdIds = getHeadBdIds();
      headBdIds.has_value() && headBdIds->size() != getChannelTiles().size())
    return emitOpError("expected one head_bd_ids entry per channel tile (")
           << getChannelTiles().size() << " tiles, " << headBdIds->size()
           << " ids)";
  if (auto repeatCounts = getRepeatCounts();
      repeatCounts.has_value() &&
      repeatCounts->size() != getChannelTiles().size())
    return emitOpError("expected one repeat_counts entry per channel tile (")
           << getChannelTiles().size() << " tiles, " << repeatCounts->size()
           << " counts)";
  for (int32_t dir : getChannelDirs())
    if (dir != 0 && dir != 1)
      return emitOpError("channel_dirs entries must be 0 (S2MM) or 1 (MM2S), "
                         "got ")
             << dir;
  // The lowering resolves each operand to its aie.tile / aie.lock, so reject a
  // binding whose operands are not those (otherwise the lowering would cast a
  // non-lock/non-tile operand and abort).
  for (Value tile : getChannelTiles()) {
    auto tileOp = tile.getDefiningOp<TileOp>();
    if (!tileOp)
      return emitOpError("channel_tiles operands must be aie.tile values");
    // A shim DMA endpoint is host-managed: the host re-pushes its BD program
    // and re-arms its locks. Re-arming it here would fight the host, so a
    // re-arm binding only ever records non-shim channels -- reject a shim tile
    // even in a hand-authored binding.
    if (tileOp.isShimTile())
      return emitOpError("channel_tiles must be non-shim tiles; a shim DMA "
                         "endpoint is host-managed and is not re-armed here");
  }
  for (Value lock : getLocks())
    if (!lock.getDefiningOp<LockOp>())
      return emitOpError("locks operands must be aie.lock values");
  // The re-push starts each channel on its head BD, which must be in the
  // channel's BD pool.
  if (std::optional<ArrayRef<int32_t>> headBdIds = getHeadBdIds()) {
    const auto &targetModel = getTargetModel(getOperation());
    for (auto [tile, channel, bdId] :
         llvm::zip(getChannelTiles(), getChannelIndices(), *headBdIds)) {
      auto tileOp = tile.getDefiningOp<TileOp>();
      if (bdId < 0 || !targetModel.isBdChannelAccessible(
                          tileOp.getCol(), tileOp.getRow(), bdId, channel))
        return emitOpError("head BD ")
               << bdId << " is not accessible from channel " << channel
               << " of tile (" << tileOp.getCol() << ", " << tileOp.getRow()
               << ")";
    }
  }
  return success();
}

//===----------------------------------------------------------------------===//
// RuntimeSequenceOp
//===----------------------------------------------------------------------===//

ParseResult RuntimeSequenceOp::parse(OpAsmParser &parser,
                                     OperationState &result) {

  // Name of this runtime sequence
  StringAttr nameAttr;
  (void)parser.parseOptionalSymbolName(
      nameAttr, mlir::SymbolTable::getSymbolAttrName(), result.attributes);

  SmallVector<OpAsmParser::Argument> entryArgs;

  // Entry arguments,  e.g. (%addr: memref<1xi32>)
  ParseResult argParseResult = parser.parseCommaSeparatedList(
      OpAsmParser::Delimiter::Paren, [&]() -> ParseResult {
        OpAsmParser::Argument argument;
        if (parser.parseArgument(argument, true, true)) {
          return failure();
        }
        entryArgs.push_back(argument);
        return success();
      });
  if (argParseResult) {
    return argParseResult;
  }

  // Optional `attributes { ... }` clause (before the body so it does not
  // conflict with the `{` that opens the region).
  if (parser.parseOptionalAttrDictWithKeyword(result.attributes))
    return failure();

  // Body
  auto *body = result.addRegion();
  ParseResult bodyParseResult = parser.parseRegion(*body, entryArgs, false);
  if (bodyParseResult) {
    return bodyParseResult;
  }

  return success();
}

void RuntimeSequenceOp::print(OpAsmPrinter &printer) {
  Region &body = getRegion();

  auto nameAttr = (*this)->getAttrOfType<StringAttr>(
      mlir::SymbolTable::getSymbolAttrName());
  if (nameAttr &&
      nameAttr != ::mlir::OpBuilder((*this)->getContext())
                      .getStringAttr(getDefaultRuntimeSequenceName())) {
    printer << ' ';
    printer.printSymbolName(nameAttr);
  }

  printer << '(';
  for (unsigned i = 0, n = body.getNumArguments(); i < n; i++) {
    if (i > 0) {
      printer << ", ";
    }
    printer.printRegionArgument(body.getArgument(i));
  }
  printer << ')';

  printer.printOptionalAttrDictWithKeyword(
      (*this)->getAttrs(),
      /*elidedAttrs=*/{mlir::SymbolTable::getSymbolAttrName()});

  printer << ' ';
  printer.printRegion(body, false, true);
}

LogicalResult RuntimeSequenceOp::verify() {
  DeviceOp device = (*this)->getParentOfType<DeviceOp>();
  if (!device) {
    // this check is redudnant with the HasParent trait, but can't hurt
    (*this)->emitOpError() << "must be inside AIE device operation.";
    return failure();
  }
  return success();
}

RuntimeSequenceOp
RuntimeSequenceOp::getForSymbolInDevice(DeviceOp deviceOp,
                                        llvm::StringRef symbol) {
  RuntimeSequenceOp runtimeSequenceOp;
  if (symbol.empty()) {
    auto range = deviceOp.getOps<RuntimeSequenceOp>();
    if (range.begin() == range.end()) {
      // No runtime sequence in the device; let the caller emit a diagnostic
      // rather than dereferencing an end iterator (which crashes).
      return nullptr;
    }
    runtimeSequenceOp = *range.begin();
  } else {
    Operation *maybeRuntimeSequenceOp =
        mlir::SymbolTable::lookupSymbolIn(deviceOp, symbol);
    if (!maybeRuntimeSequenceOp) {
      return nullptr;
    }
    runtimeSequenceOp =
        llvm::dyn_cast<RuntimeSequenceOp>(maybeRuntimeSequenceOp);
  }
  return runtimeSequenceOp;
}

RuntimeSequenceOp
RuntimeSequenceOp::getForSymbolInDeviceOrError(DeviceOp deviceOp,
                                               llvm::StringRef symbol) {
  RuntimeSequenceOp runtimeSequenceOp = getForSymbolInDevice(deviceOp, symbol);
  if (!runtimeSequenceOp) {
    if (!symbol.empty()) {
      deviceOp.emitError("No such runtime sequence: ") << symbol;
    } else {
      deviceOp.emitError("No runtime sequence in device");
    }
  }
  return runtimeSequenceOp;
}

LogicalResult RuntimeSequenceOp::verifyBeforeMaterialization() {
  // Check that all symbol references within the runtime sequence
  // are either to ShimDMAAllocationOp, DeviceOp or another RuntimeSequenceOp;
  // these are the only symbols that can be lowered with the NPU passes
  auto result = (*this)->walk([&](Operation *op) {
    for (NamedAttribute namedAttr : op->getAttrs()) {
      Attribute attr = namedAttr.getValue();
      auto walkResult = attr.walk([&](SymbolRefAttr symbolRef) {
        Operation *symbolDefOp =
            SymbolTable::lookupNearestSymbolFrom(*this, symbolRef);
        if (!symbolDefOp) {
          if (auto flat = dyn_cast<FlatSymbolRefAttr>(symbolRef)) {
            symbolDefOp = lookupNamedOp(*this, flat.getAttr());
          }
        }
        if (symbolDefOp) {
          if (!llvm::isa<ShimDMAAllocationOp>(symbolDefOp) &&
              !llvm::isa<DeviceOp>(symbolDefOp) &&
              !llvm::isa<RuntimeSequenceOp>(symbolDefOp) &&
              !llvm::isa<BufferOp>(symbolDefOp) &&
              !llvm::isa<ObjectFifoRearmBindingOp>(symbolDefOp) &&
              !llvm::isa<memref::GlobalOp>(symbolDefOp)) {
            op->emitOpError()
                << "references symbol '"
                << symbolRef.getRootReference().getValue()
                << "' which must be either a ShimDMAAllocationOp, DeviceOp, "
                   "RuntimeSequenceOp, BufferOp, ObjectFifoRearmBindingOp, or "
                   "GlobalOp, but got: "
                << symbolDefOp->getName().getStringRef();
            return WalkResult::interrupt();
          }
          if (BufferOp bufferOp = llvm::dyn_cast<BufferOp>(symbolDefOp)) {
            if (!bufferOp.getAddress()) {
              op->emitOpError()
                  << "Unallocated buffer; fixed addresses are required before "
                     "runtime sequence materialization.";
              return WalkResult::interrupt();
            }
          }
        }
        return WalkResult::advance();
      });
      if (walkResult.wasInterrupted()) {
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });

  if (result.wasInterrupted()) {
    return failure();
  }

  return success();
}

// Include implementations for custom attributes
#define GET_ATTRDEF_CLASSES
#include "aie/Dialect/AIE/IR/AIEAttrs.cpp.inc"

bool xilinx::AIE::hasCoreAccess(DeviceOp device, Value tile,
                                ObjectFifoCreateOp objFifo,
                                ObjectFifoPort port) {
  for (auto coreOp : device.getOps<CoreOp>()) {
    if (coreOp.getTile() != tile) {
      continue;
    }
    bool found = false;
    coreOp.walk([&](Operation *op) {
      if (auto acq = dyn_cast<ObjectFifoAcquireOp>(op)) {
        found |= acq.getObjectFifo() == objFifo && acq.getPort() == port;
      } else if (auto rel = dyn_cast<ObjectFifoReleaseOp>(op)) {
        found |= rel.getObjectFifo() == objFifo && rel.getPort() == port;
      }
    });
    if (found) {
      return true;
    }
  }
  return false;
}
