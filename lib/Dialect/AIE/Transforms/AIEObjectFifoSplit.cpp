//===- AIEObjectFifoSplit.cpp -----------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIE/Transforms/AIEPasses.h"

#include "mlir/IR/Attributes.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"

namespace xilinx::AIE {
#define GEN_PASS_DEF_AIEOBJECTFIFOSPLIT
#include "aie/Dialect/AIE/Transforms/AIEPasses.h.inc"
} // namespace xilinx::AIE

using namespace mlir;
using namespace xilinx;
using namespace xilinx::AIE;

namespace {

/// Where the buffers of a fifo end live, and which of a shared pool's segments
/// that end occupies.
struct PoolRef {
  ObjectFifoPoolOp pool;
  SmallVector<int32_t> segments;
};

struct AIEObjectFifoSplitPass
    : public xilinx::AIE::impl::AIEObjectFifoSplitBase<AIEObjectFifoSplitPass> {

  DeviceOp device;
  OpBuilder builder{static_cast<MLIRContext *>(nullptr)};

  /// Fill `pool`'s body with one segment per extent, named for its position.
  void createSegments(ObjectFifoPoolOp pool, Location loc,
                      ArrayRef<std::pair<int64_t, int64_t>> extents) {
    OpBuilder::InsertionGuard guard(builder);
    builder.createBlock(&pool.getSegments());
    for (auto [index, extent] : llvm::enumerate(extents)) {
      ObjectFifoSegmentOp::create(
          builder, loc, builder.getStringAttr("s" + std::to_string(index)),
          builder.getI32IntegerAttr(extent.first),
          builder.getI32IntegerAttr(extent.second),
          /*produceLock=*/FlatSymbolRefAttr(),
          /*consumeLock=*/FlatSymbolRefAttr(), /*manualFill=*/UnitAttr(),
          /*manualDrain=*/UnitAttr(), /*locksOf=*/FlatSymbolRefAttr());
    }
  }

  /// The names `ref` selects, empty on a single-segment pool.
  ArrayAttr selectedSegmentNames(PoolRef ref) {
    std::vector<ObjectFifoSegmentOp> all = ref.pool.getSegmentOps();
    if (all.size() <= 1) {
      return {};
    }
    SmallVector<Attribute> names;
    for (int32_t index : ref.segments) {
      names.push_back(FlatSymbolRefAttr::get(builder.getContext(),
                                             all[index].getSymName()));
    }
    return builder.getArrayAttr(names);
  }

  ObjectFifoPoolOp createPool(Location loc, StringRef name, Value tile,
                              int depth, MemRefType elemType,
                              ObjectFifoCreateOp from,
                              ArrayRef<std::pair<int64_t, int64_t>> extents,
                              bool holdsInitialContents,
                              std::optional<int> repeatCount,
                              bool disableSynchronization = false) {
    auto pool = ObjectFifoPoolOp::create(
        builder, loc, name, tile, depth, elemType, /*buffers=*/ArrayAttr(),
        /*locks=*/ArrayAttr(),
        repeatCount ? builder.getI32IntegerAttr(*repeatCount) : IntegerAttr(),
        disableSynchronization || from.getDisableSynchronization(),
        builder.getStringAttr(from.name().getValue()),
        holdsInitialContents ? from.getInitValuesAttr() : ArrayAttr(),
        /*contiguous=*/false, /*zeroObjects=*/nullptr, /*resident=*/nullptr);
    createSegments(pool, loc, extents);
    if (FlatSymbolRefAttr resident = from.getResidentAttr();
        resident && holdsInitialContents) {
      auto held = llvm::find_if(device.getOps<BufferOp>(), [&](BufferOp b) {
        return b.getResidentAttr() == resident && b.getTile() == tile;
      });
      if (held == device.getOps<BufferOp>().end()) {
        from.emitError("its producer's pool is not on the tile of the buffer "
                       "resident for ")
            << resident;
        signalPassFailure();
        return pool;
      }
      BufferOp buffer = *held;
      if (!buffer.hasName())
        buffer.setSymNameAttr(builder.getStringAttr(name + "__resident"));
      pool.setBuffersAttr(builder.getArrayAttr(
          {FlatSymbolRefAttr::get(buffer.getSymNameAttr())}));
      pool.setResidentAttr(resident);
    }
    return pool;
  }

  ObjectFifoCoreEndpointOp createCoreEndpoint(Location loc, StringRef name,
                                              Value tile, PoolRef ref,
                                              ObjectFifoRole role,
                                              int64_t parts = 1) {
    return ObjectFifoCoreEndpointOp::create(
        builder, loc, name, tile, role, ref.pool.getSymName(),
        selectedSegmentNames(ref),
        /*core_push=*/ObjectFifoCorePushAttr(),
        parts > 1 ? builder.getI64IntegerAttr(parts) : IntegerAttr());
  }

  ObjectFifoDmaEndpointOp createDmaEndpoint(Location loc, StringRef name,
                                            Value tile, PoolRef ref,
                                            ObjectFifoRole role,
                                            ObjectFifoCreateOp from,
                                            BDDimLayoutArrayAttr dims,
                                            std::optional<int> channelIndex,
                                            ObjectFifoCreateOp padFrom = {}) {
    if (!padFrom)
      padFrom = from;
    // Both ends of the fifo carry `depth * repeat_count * iter_count` objects.
    // The draining end spends `repeat_count` on descriptors, replaying each
    // object in one pass of its chain; the filling end spends it on passes.
    std::optional<int32_t> iterCount;
    if (std::optional<int32_t> fifoIterations = from.getIterCount()) {
      iterCount = role == ObjectFifoRole::Drain
                      ? *fifoIterations
                      : *fifoIterations * from.getRepeatCount().value_or(1);
    }
    ArrayAttr segments = selectedSegmentNames(ref);

    BDDimLayoutArrayArrayAttr dimensions;
    if (dims && !dims.empty()) {
      SmallVector<BDDimLayoutArrayAttr> perSegment(ref.segments.size(), dims);
      dimensions =
          BDDimLayoutArrayArrayAttr::get(builder.getContext(), perSegment);
    }

    BDPadLayoutArrayArrayAttr padding;
    std::optional<ArrayRef<BDPadLayoutAttr>> padDims =
        padFrom.getPadDimensions();
    if (role == ObjectFifoRole::Drain && padDims && !padDims->empty()) {
      SmallVector<BDPadLayoutArrayAttr> perSegment(
          ref.segments.size(), padFrom.getPadDimensionsAttr());
      padding =
          BDPadLayoutArrayArrayAttr::get(builder.getContext(), perSegment);
    }

    return ObjectFifoDmaEndpointOp::create(
        builder, loc, builder.getStringAttr(name), tile,
        ObjectFifoRoleAttr::get(builder.getContext(), role),
        FlatSymbolRefAttr::get(builder.getContext(), ref.pool.getSymName()),
        segments,
        channelIndex ? builder.getI32IntegerAttr(*channelIndex) : IntegerAttr(),
        dimensions, padding,
        padding && padFrom.getPadValue()
            ? builder.getI32IntegerAttr(padFrom.getPadValue())
            : IntegerAttr(),
        iterCount ? builder.getI32IntegerAttr(*iterCount) : IntegerAttr(),
        /*packet=*/PacketInfoAttr(),
        builder.getStringAttr(from.name().getValue()), /*dispatch=*/ArrayAttr(),
        /*dispatchPackets=*/ArrayAttr(), /*turns=*/ArrayAttr(),
        from.getOutOfOrder() ? builder.getUnitAttr() : UnitAttr(),
        /*out_of_order_tags=*/DenseI32ArrayAttr(),
        role == ObjectFifoRole::Drain ? from.getReleaseStrategyAttr()
                                      : ObjectFifoReleaseAttr());
  }

  /// An end with no pool behind it: a shim whose transfers the runtime issues,
  /// a PLIO boundary, or a core's raw stream port.
  RouteEndpointOp createRouteEndpoint(Location loc, StringRef name, Value tile,
                                      WireBundle bundle,
                                      std::optional<int> channelIndex,
                                      ObjectFifoCreateOp from) {
    auto endpoint = RouteEndpointOp::create(
        builder, loc, builder.getStringAttr(name), tile,
        WireBundleAttr::get(builder.getContext(), bundle),
        channelIndex ? builder.getI32IntegerAttr(*channelIndex) : IntegerAttr(),
        /*packet=*/PacketInfoAttr(),
        builder.getStringAttr(from.name().getValue()),
        /*consumed_by=*/ArrayAttr());
    if (bundle == WireBundle::DMA &&
        cast<TileOp>(tile.getDefiningOp()).isShimTile()) {
      AIEDialect::ShareableWithAttrHelper sharing(builder.getContext());
      if (auto allowed = sharing.getAttr(from))
        sharing.setAttr(endpoint, allowed);
    }
    return endpoint;
  }

  /// External buffers registered against a fifo's shim end form a pool in DDR.
  /// An unregistered end receives its address from the runtime at dispatch.
  std::optional<PoolRef> registeredPool(ObjectFifoCreateOp fifo, Value tile,
                                        StringRef name, MemRefType elemType) {
    SmallVector<Attribute> names;
    for (auto regOp : device.getOps<ObjectFifoRegisterExternalBuffersOp>()) {
      if (regOp.getTile() != tile || regOp.getObjectFifo() != fifo) {
        continue;
      }
      for (Value buffer : regOp.getExternalBuffers()) {
        auto external = cast<ExternalBufferOp>(buffer.getDefiningOp());
        names.push_back(SymbolRefAttr::get(external.getSymNameAttr()));
        // The registered buffer's own extent is what the DMA moves, which need
        // not be the fifo's object size.
        elemType = cast<MemRefType>(external.getType());
      }
    }
    if (names.empty()) {
      return std::nullopt;
    }

    auto pool = ObjectFifoPoolOp::create(
        builder, fifo.getLoc(), name, tile, (int)names.size(), elemType,
        builder.getArrayAttr(names),
        /*locks=*/ArrayAttr(), /*repeatCount=*/IntegerAttr(),
        fifo.getDisableSynchronization(),
        builder.getStringAttr(fifo.name().getValue()),
        /*initValues=*/ArrayAttr(), /*contiguous=*/false,
        /*zeroObjects=*/nullptr, /*resident=*/nullptr);
    createSegments(pool, fifo.getLoc(), {{0, elemType.getNumElements()}});
    return PoolRef{pool, {0}};
  }

  /// Point a core's accesses at the endpoint it works through.
  void retargetCoreAccesses(ObjectFifoCreateOp fifo, ObjectFifoPort port,
                            Value tile, StringRef endpointName) {
    auto name = FlatSymbolRefAttr::get(builder.getContext(), endpointName);
    // Each access moves to the endpoint for the port it named, so this cannot
    // be a blanket replaceAllSymbolUses: the two ports of one fifo become two
    // different symbols.
    for (auto coreOp : device.getOps<CoreOp>()) {
      if (coreOp.getTile() != tile) {
        continue;
      }
      coreOp.walk([&](Operation *op) {
        if (auto acq = dyn_cast<ObjectFifoAcquireOp>(op)) {
          if (acq.getObjectFifo() == fifo && acq.getPort() == port) {
            acq.setObjFifoNameAttr(name);
            acq.removePortAttr();
          }
        } else if (auto rel = dyn_cast<ObjectFifoReleaseOp>(op)) {
          if (rel.getObjectFifo() == fifo && rel.getPort() == port) {
            rel.setObjFifoNameAttr(name);
            rel.removePortAttr();
          }
        }
      });
    }
  }

  void runOnOperation() override;

  /// Every pool sits on a concrete tile, so the fifo's ends must be placed.
  LogicalResult verifyTilesArePlaced() {
    auto placed = [](Value tile) {
      return isa_and_nonnull<TileOp>(tile.getDefiningOp());
    };
    for (auto fifo : device.getOps<ObjectFifoCreateOp>()) {
      if (!placed(fifo.getProducerTile())) {
        return fifo.emitOpError("producer tile is not a placed aie.tile; run "
                                "--aie-place-tiles before this pass");
      }
      for (Value consumer : fifo.getConsumerTiles()) {
        if (!placed(consumer)) {
          return fifo.emitOpError("consumer tile is not a placed aie.tile; run "
                                  "--aie-place-tiles before this pass");
        }
      }
    }
    for (auto alloc : device.getOps<ObjectFifoAllocateOp>())
      if (!placed(alloc.getDelegateTile()))
        return alloc.emitOpError("delegate tile is not a placed aie.tile; run "
                                 "--aie-place-tiles before this pass");
    return success();
  }

  /// Sharing a receiving channel requires the author's explicit opt-in to
  /// the ordering constraints of out-of-order packet reception.
  LogicalResult
  verifyOutOfOrderForSharedChannels(ArrayRef<ObjectFifoCreateOp> fifos) {
    DenseMap<std::tuple<int, int, int>, SmallVector<ObjectFifoCreateOp>>
        onChannel;
    DenseMap<std::tuple<int, int, int>, TileOp> tileAt;
    for (ObjectFifoCreateOp fifo : fifos) {
      auto shared = AIETargetModel::SharedMemory::None;
      if (!fifo.placedDmaReason(shared))
        continue;
      for (auto [index, consumer] : llvm::enumerate(fifo.getConsumerTiles())) {
        ObjectFifoEndPortAttr port = fifo.getConsumerPort(index);
        if (!port || port.isCore())
          continue;
        std::optional<int> pinnedChannel = port.channelIndex();
        if (!pinnedChannel)
          continue;
        int channel = *pinnedChannel;
        auto tile = consumer.getDefiningOp<TileOp>();
        if (channel < 0 || !tile)
          continue;
        onChannel[{tile.getCol(), tile.getRow(), channel}].push_back(fifo);
        tileAt[{tile.getCol(), tile.getRow(), channel}] = tile;
      }
    }
    for (auto &[channel, sharing] : onChannel) {
      if (sharing.size() < 2)
        continue;
      TileLike tile = tileAt.lookup(channel);
      for (ObjectFifoCreateOp fifo : sharing) {
        if (!fifo.getOutOfOrder())
          return fifo.emitOpError(
              "shares a receiving channel; explicitly set out_of_order = true "
              "on its packet transport");
        if (std::optional<StringRef> why =
                ObjectFifoCreateOp::sharedReceiveRefusal(tile.isShimTile(),
                                                         true))
          return fifo.emitOpError("shares a receiving channel, but ") << *why;
      }
    }
    return success();
  }

  LogicalResult verifyPushQueueProducers(ArrayRef<ObjectFifoCreateOp> fifos) {
    for (ObjectFifoCreateOp fifo : fifos) {
      if (fifo.getReleaseStrategy() != ObjectFifoRelease::PushQueue)
        continue;
      auto shared = AIETargetModel::SharedMemory::None;
      if (!fifo.placedDmaReason(shared))
        continue;
      if (std::optional<StringRef> why = fifo.pushQueueRefusal())
        return fifo.emitOpError(*why);
    }
    return success();
  }

  /// A delegate tile can only hold a fifo's objects if both ends reach its
  /// memory module, and a linked fifo's objects are the link's pool, so both
  /// ends must reach the link's tile too. A link's participant that does not
  /// own the link's pool moves by DMA instead.
  LogicalResult verifyAllocateDelegates() {
    for (auto fifo : device.getOps<ObjectFifoCreateOp>()) {
      auto alloc = fifo.getAllocate();
      // A consumer of several that does not reach the pool reads by DMA.
      if (!alloc || fifo.allocateFallsBackToDMA() ||
          fifo.getConsumerTiles().size() > 1) {
        continue;
      }
      std::optional<TileID> linkTile;
      if (std::optional<ObjectFifoLinkOp> link = fifo.getLink())
        if (std::optional<Value> point = link->getOptionalSharedTile())
          linkTile = cast<TileOp>(point->getDefiningOp()).getTileID();
      TileID producer = fifo.getProducerTileOp().getTileID();
      TileID consumer =
          cast<TileOp>(fifo.getConsumerTiles()[0].getDefiningOp()).getTileID();
      TileID delegate = alloc->getDelegateTileOp().getTileID();
      if (ObjectFifoCreateOp::allocatedHome(device.getTargetModel(), producer,
                                            consumer, delegate, linkTile)) {
        continue;
      }
      if (!ObjectFifoCreateOp::delegateReaches(device.getTargetModel(),
                                               delegate, producer, consumer)) {
        return alloc->emitOpError("objectfifo has no shared memory access to "
                                  "delegate tile's memory module");
      }
      return alloc->emitOpError("objectfifo has no shared memory access to "
                                "the memory module of its link's tile, which "
                                "holds the link's pool");
    }
    return success();
  }

  /// A fifo end wired to a Core stream port holds no objects, so there is
  /// nothing for a core to acquire or release there.
  LogicalResult verifyStreamPortAccesses() {
    auto check = [&](Operation *op, ObjectFifoCreateOp fifo,
                     std::optional<ObjectFifoPort> port, StringRef verb) {
      if (!fifo || !port || !fifo.usesStream()) {
        return success();
      }
      bool onStreamPort = *port == ObjectFifoPort::Produce
                              ? fifo.streamsFromProducer()
                              : fifo.streamsToConsumer(0);
      if (!onStreamPort) {
        return success();
      }
      return LogicalResult(op->emitOpError("cannot ")
                           << verb << " objectfifo stream port");
    };
    for (auto coreOp : device.getOps<CoreOp>()) {
      auto result = coreOp.walk([&](Operation *op) {
        LogicalResult ok = success();
        if (auto acq = dyn_cast<ObjectFifoAcquireOp>(op)) {
          ok = check(op, acq.getObjectFifo(), acq.getPort(), "acquire from");
        } else if (auto rel = dyn_cast<ObjectFifoReleaseOp>(op)) {
          ok = check(op, rel.getObjectFifo(), rel.getPort(), "release from");
        }
        return failed(ok) ? WalkResult::interrupt() : WalkResult::advance();
      });
      if (result.wasInterrupted()) {
        return failure();
      }
    }
    return success();
  }

  /// The DMAs on either side of a link own the shared pool between them, so a
  /// core sharing the link point has no claim on the objects passing through.
  LogicalResult verifyLinkAccesses() {
    for (auto linkOp : device.getOps<ObjectFifoLinkOp>()) {
      auto sharedTile = linkOp.getOptionalSharedTile();
      if (!sharedTile) {
        continue;
      }
      auto reject = [&](ObjectFifoCreateOp fifo) {
        return LogicalResult(
            linkOp.emitOpError("core on the shared tile cannot access '")
            << fifo.name().getValue() << "': a link moves objects by DMA");
      };
      // A distribute its input's producer fills in place (linkedInPlace)
      // leaves the tile's core the end it has there of its own: one at the
      // tile, by position, that no link claims.
      auto point = cast<TileLike>(sharedTile->getDefiningOp());
      auto atPoint = [&](Value tile) {
        auto like = cast<TileLike>(tile.getDefiningOp());
        std::optional<int> col = like.tryGetCol(), row = like.tryGetRow();
        return tile == *sharedTile ||
               (col && row && col == point.tryGetCol() &&
                row == point.tryGetRow());
      };
      for (ObjectFifoCreateOp in : linkOp.getInputObjectFifos()) {
        bool ownEnd = false;
        if (in.linkedInPlace())
          for (auto [index, tile] : llvm::enumerate(in.getConsumerTiles()))
            ownEnd |= atPoint(tile) && !in.getConsumerLink(index);
        if (!ownEnd &&
            hasCoreAccess(device, *sharedTile, in, ObjectFifoPort::Consume)) {
          return reject(in);
        }
      }
      for (ObjectFifoCreateOp out : linkOp.getOutputObjectFifos()) {
        if (hasCoreAccess(device, *sharedTile, out, ObjectFifoPort::Produce)) {
          return reject(out);
        }
      }
    }
    return success();
  }

  /// Ends of a linked fifo that resolve to the link's shared pool. Each link
  /// reading a fifo takes the next of its consumer ends on the link's tile.
  DenseMap<Operation *, PoolRef> linkedProducerEnd;
  DenseMap<std::pair<Operation *, Value>, SmallVector<PoolRef>>
      linkedConsumerEnd;
  /// Shim endpoint each fifo is driven through, where it has one.
  DenseMap<Operation *, std::string> shimEndpointName;
  /// A fifo filling its distribute's pool in place (linkedInPlace): the pool,
  /// whose leading segments are its other consumers', and each consumer
  /// draining its own segment there in place.
  struct LinkedInPlace {
    ObjectFifoPoolOp pool;
    SmallVector<bool> inPlace;
  };
  DenseMap<Operation *, LinkedInPlace> linkedInPlace;

  /// Each consumer of `fifo` that drains its shared pool in place
  /// (ObjectFifoCreateOp::drainsInPlace).
  static SmallVector<bool> drainsInPlace(ObjectFifoCreateOp fifo) {
    SmallVector<bool> inPlace;
    for (unsigned i = 0, e = fifo.getConsumerTiles().size(); i < e; ++i)
      inPlace.push_back(fifo.drainsInPlace(i).value_or(false));
    return inPlace;
  }

  /// The time link each merging input or dispatched output takes turns in.
  DenseMap<Operation *, ObjectFifoLinkOp> timeLinkOf;
  /// A time link's one shared endpoint on the link point.
  DenseMap<Operation *, ObjectFifoDmaEndpointOp> timeLinkEndpoint;
  /// What each time link gathers while its participants are split: a merge's
  /// sources, and a dispatch's destination per output.
  DenseMap<Operation *, SmallVector<Attribute>> mergeSources;
  DenseMap<Operation *, DenseMap<Operation *, Attribute>> dispatchTurns;
  /// Each fifo end's DMA endpoint, by the fifo and its consumer index (none
  /// for the producer), and ObjectFifoCreateOp::plannedDmaEnd for each end
  /// before the split, by the fifo and consumer index (-1 the producer).
  SmallVector<std::tuple<ObjectFifoCreateOp, std::optional<unsigned>,
                         ObjectFifoDmaEndpointOp>>
      dmaEnds;
  DenseMap<std::pair<Operation *, int>, std::optional<PlannedDmaEnd>>
      plannedEnds;

  /// The endpoint a time link's turns share, made by whichever participant
  /// reaches it first.
  ObjectFifoDmaEndpointOp timeLinkEndpointFor(ObjectFifoLinkOp link,
                                              PoolRef ref,
                                              std::optional<int> channel);
  void createTimeLinkRoutes();
  LogicalResult createLinkPools();
};

// A link's pool and its shared merge or dispatch endpoint hold every
// participant's objects, so they are located at the link and at each fifo.
static Location linkLocation(ObjectFifoLinkOp link) {
  SmallVector<Location> locs{link.getLoc()};
  for (ObjectFifoCreateOp fifo : link.getInputObjectFifos())
    locs.push_back(fifo.getLoc());
  for (ObjectFifoCreateOp fifo : link.getOutputObjectFifos())
    locs.push_back(fifo.getLoc());
  return FusedLoc::get(link.getContext(), locs);
}

/// A link's participants meet on one pool on the shared tile: the fifo carrying
/// whole objects owns its size, and each of the other side's fifos occupies one
/// segment.
LogicalResult AIEObjectFifoSplitPass::createLinkPools() {
  for (auto linkOp : device.getOps<ObjectFifoLinkOp>()) {
    auto sharedTile = linkOp.getOptionalSharedTile();
    if (!sharedTile) {
      continue;
    }

    std::vector<ObjectFifoCreateOp> ins = linkOp.getInputObjectFifos();
    std::vector<ObjectFifoCreateOp> outs = linkOp.getOutputObjectFifos();
    bool isJoin = linkOp.isJoin();
    bool isDistribute = linkOp.isDistribute();

    ObjectFifoCreateOp owner = linkOp.getPoolOwner();
    if (linkOp.isMerge()) {
      for (ObjectFifoCreateOp in : ins)
        timeLinkOf[in] = linkOp;
    }
    if (linkOp.isDispatch()) {
      for (ObjectFifoCreateOp out : outs)
        timeLinkOf[out] = linkOp;
    }

    auto elemType =
        cast<MemRefType>(linkOp.getLinkedElemType(owner).getElementType());
    builder.setInsertionPoint(owner);

    SmallVector<std::pair<int64_t, int64_t>> extents = linkOp.getPoolSegments();
    // An out-of-order join source whose slot holds several of its objects
    // fills them one receiving descriptor each, since a sender's descriptor
    // fills one whole receiving descriptor: its slot becomes that many
    // object-sized segments, counting on the first's lock pair.
    SmallVector<SmallVector<int32_t>> inputSegments;
    SmallVector<std::pair<int32_t, int32_t>> sharedLocks;
    if (isJoin) {
      SmallVector<std::pair<int64_t, int64_t>> split;
      for (auto [index, in] : llvm::enumerate(ins)) {
        auto [offset, size] = extents[index];
        int64_t pieces = linkOp.getJoinPieces(in);
        SmallVector<int32_t> &mine = inputSegments.emplace_back();
        for (int64_t piece = 0; piece < pieces; ++piece) {
          if (piece)
            sharedLocks.push_back(
                {static_cast<int32_t>(split.size()), mine.front()});
          mine.push_back(static_cast<int32_t>(split.size()));
          split.emplace_back(offset + piece * (size / pieces), size / pieces);
        }
      }
      extents = std::move(split);
    }
    // Filled in place, the pool also holds the owner's other consumers' whole
    // objects, ahead of the distribute's pieces: one segment the broadcast to
    // those off it drains, and one for each draining in place.
    std::optional<unsigned> linkedAt = owner.linkedInPlace();
    SmallVector<bool> inPlace;
    int32_t readers = 0;
    if (linkedAt) {
      inPlace = drainsInPlace(owner);
      int sharers = llvm::count(inPlace, true);
      readers = sharers + (sharers + 1 < static_cast<int>(inPlace.size()));
      extents.insert(extents.begin(), readers, {0, elemType.getNumElements()});
    }

    bool ownerIsOutput = llvm::is_contained(outs, owner);
    std::string name;
    // A walk over the stream reads across the objects of one image, so the
    // pool holds the image's objects side by side.
    bool window = linkOp.walksStream();
    StreamWindow walk;
    if (window) {
      if (failed(linkOp.getStreamWindow(walk)))
        return failure();
      name = (owner.name().getValue() + "__cons__pool").str();
    } else if (std::optional<unsigned> index = linkOp.getOwnerConsumerIndex()) {
      name = (owner.name().getValue() +
              (owner.getConsumerTiles().size() > 1
                   ? "__cons" + std::to_string(*index) + "__pool"
                   : "__cons__pool"))
                 .str();
    } else {
      name = (owner.name().getValue() + "__pool").str();
    }
    int depth = linkOp.getPoolDepth();

    // The pool is shared by every participant, but `owner` is only one of them:
    // whether its locks are generated must not depend on which fifo that is.
    auto asksToSkipLocks = [](ObjectFifoCreateOp fifo) {
      return fifo.getDisableSynchronization();
    };
    bool disableSynchronization = llvm::any_of(ins, asksToSkipLocks) ||
                                  llvm::any_of(outs, asksToSkipLocks);

    // The pool starts with the initial objects of the fifo whose producer
    // fills it: the output's, or an input's that shares memory through its
    // allocate.
    bool holdsInitialContents = ownerIsOutput;
    if (std::optional<ObjectFifoAllocateOp> alloc = owner.getAllocate();
        alloc && !ownerIsOutput)
      holdsInitialContents = ObjectFifoCreateOp::allocatedHome(
          device.getTargetModel(), owner.getProducerTileOp().getTileID(),
          cast<TileOp>(owner.getConsumerTiles()[0].getDefiningOp()).getTileID(),
          alloc->getDelegateTileOp().getTileID(),
          cast<TileOp>(sharedTile->getDefiningOp()).getTileID());

    if (linkedAt)
      holdsInitialContents = true;
    auto pool = createPool(linkLocation(linkOp), name, *sharedTile, depth,
                           elemType, owner, extents, holdsInitialContents,
                           linkOp.getRepeatCount(), disableSynchronization);
    if (linkedAt)
      linkedInPlace[owner] = LinkedInPlace{pool, inPlace};
    if (window) {
      pool.setContiguous(true);
      // The padding objects sit in the buffer as zeros, since a MemTile
      // descriptor walking four dimensions cannot pad its outermost one.
      if (walk.top || walk.bottom)
        pool.setZeroObjects(SmallVector<int32_t>{
            static_cast<int32_t>(walk.top), static_cast<int32_t>(walk.bottom)});
    }

    SmallVector<int32_t> allSegments;
    for (int32_t index = 0; index < (int32_t)extents.size(); ++index) {
      allSegments.push_back(index);
    }
    std::vector<ObjectFifoSegmentOp> segmentOps = pool.getSegmentOps();
    for (auto [segment, leader] : sharedLocks)
      segmentOps[segment].setLocksOfAttr(
          FlatSymbolRefAttr::get(segmentOps[leader].getSymNameAttr()));
    for (auto [index, in] : llvm::enumerate(ins)) {
      linkedConsumerEnd[{in, *sharedTile}].push_back(
          PoolRef{pool, isJoin ? inputSegments[index] : allSegments});
    }
    for (auto [index, out] : llvm::enumerate(outs)) {
      int32_t segment = readers + static_cast<int32_t>(index);
      linkedProducerEnd[out] = PoolRef{
          pool, isDistribute ? SmallVector<int32_t>{segment} : allSegments};
    }
  }
  return success();
}

ObjectFifoDmaEndpointOp
AIEObjectFifoSplitPass::timeLinkEndpointFor(ObjectFifoLinkOp link, PoolRef ref,
                                            std::optional<int> channel) {
  ObjectFifoDmaEndpointOp &endpoint = timeLinkEndpoint[link];
  if (!endpoint) {
    ObjectFifoCreateOp owner = link.isMerge() ? link.getOutputObjectFifos()[0]
                                              : link.getInputObjectFifos()[0];
    // A merge's inputs and a dispatch's outputs stream in one layout
    // (ObjectFifoLinkOp::verify), which the shared end walks.
    ObjectFifoCreateOp layout = link.isMerge() ? link.getInputObjectFifos()[0]
                                               : link.getOutputObjectFifos()[0];
    endpoint = createDmaEndpoint(
        linkLocation(link),
        (owner.name().getValue() +
         (link.isMerge() ? "__merge__dma" : "__dispatch__dma"))
            .str(),
        ref.pool.getTile(), ref,
        link.isMerge() ? ObjectFifoRole::Fill : ObjectFifoRole::Drain, owner,
        link.isMerge() ? layout.getDimensionsFromStreamPerConsumer()
                             [*link.getInputEnd(layout)]
                       : layout.getDimensionsToStreamAttr(),
        channel, layout);
  }
  return endpoint;
}

/// A merge becomes one fan-in route into its shared endpoint; a dispatch
/// names its turns on its shared endpoint in the link's output order.
void AIEObjectFifoSplitPass::createTimeLinkRoutes() {
  for (auto link : device.getOps<ObjectFifoLinkOp>()) {
    ObjectFifoDmaEndpointOp endpoint = timeLinkEndpoint.lookup(link);
    if (!endpoint)
      continue;
    MLIRContext *ctx = builder.getContext();
    if (link.isMerge()) {
      PacketInfoAttr header = PacketInfoAttr::get(ctx, 0, std::nullopt);
      for (ObjectFifoCreateOp in : link.getInputObjectFifos())
        if (PacketInfoAttr pinned = in.packetHeader();
            pinned && pinned.isAssigned())
          header = pinned;
      builder.setInsertionPoint(link);
      RouteOp::create(builder, link.getLoc(),
                      builder.getArrayAttr(mergeSources[link]),
                      builder.getArrayAttr(
                          {FlatSymbolRefAttr::get(ctx, endpoint.getSymName())}),
                      header);
      continue;
    }
    SmallVector<Attribute> turns;
    for (ObjectFifoCreateOp out : link.getOutputObjectFifos())
      turns.push_back(dispatchTurns[link].lookup(out));
    endpoint.setDispatchAttr(builder.getArrayAttr(turns));
  }
}

void AIEObjectFifoSplitPass::runOnOperation() {
  // One pass instance splits device after device; ops of an earlier one are
  // gone, and a new op can take a gone one's address.
  linkedProducerEnd.clear();
  linkedConsumerEnd.clear();
  shimEndpointName.clear();
  linkedInPlace.clear();
  timeLinkOf.clear();
  timeLinkEndpoint.clear();
  mergeSources.clear();
  dispatchTurns.clear();
  dmaEnds.clear();
  plannedEnds.clear();
  device = getOperation();
  builder = OpBuilder(device.getContext());
  builder.setInsertionPoint(device.getBody()->getTerminator());

  SmallVector<ObjectFifoCreateOp> fifos(device.getOps<ObjectFifoCreateOp>());

  if (failed(verifyTilesArePlaced()) || failed(verifyStreamPortAccesses()) ||
      failed(verifyLinkAccesses()) ||
      failed(verifyOutOfOrderForSharedChannels(fifos))) {
    return signalPassFailure();
  }

#ifndef NDEBUG
  DenseSet<Operation *> movedByDma;
  for (ObjectFifoCreateOp fifo : fifos) {
    auto shared = AIETargetModel::SharedMemory::None;
    if (fifo.placedDmaReason(shared))
      movedByDma.insert(fifo);
    plannedEnds[{fifo, -1}] = fifo.plannedDmaEnd(std::nullopt);
    for (unsigned consumer = 0, e = fifo.getConsumerTiles().size();
         consumer < e; ++consumer)
      plannedEnds[{fifo, consumer}] = fifo.plannedDmaEnd(consumer);
  }
#endif

  for (ObjectFifoCreateOp fifo : fifos)
    if (fifo.sharesSendChannel())
      fifo.setReleaseStrategy(ObjectFifoRelease::PushQueue);
  if (failed(verifyPushQueueProducers(fifos)))
    return signalPassFailure();

  if (failed(createLinkPools()) || failed(verifyAllocateDelegates())) {
    return signalPassFailure();
  }

  for (ObjectFifoCreateOp fifo : fifos) {
    builder.setInsertionPoint(fifo);
    Location loc = fifo.getLoc();
    StringRef fifoName = fifo.name().getValue();
    auto fifoType = cast<AIEObjectFifoType>(fifo.getElemType());
    auto elemType = cast<MemRefType>(fifoType.getElementType());
    auto consElemType = cast<MemRefType>(
        cast<AIEObjectFifoType>(fifo.getConsumerElemTypeOrDefault())
            .getElementType());

    auto sharedModule = AIETargetModel::SharedMemory::None;
    std::optional<StringRef> needsDMAs = fifo.placedDmaReason(sharedModule);
    if (needsDMAs && fifo.forcesSharedMemory()) {
      fifo.emitOpError("asks for a shared_mem transport, but ") << *needsDMAs;
      return signalPassFailure();
    }
    bool shared = !needsDMAs;

    if (shared) {
      PoolRef ref;
      if (auto linked = linkedProducerEnd.find(fifo);
          linked != linkedProducerEnd.end()) {
        ref = linked->second;
      } else if (auto linked =
                     linkedConsumerEnd.find({fifo, fifo.getConsumerTiles()[0]});
                 linked != linkedConsumerEnd.end()) {
        ref = linked->second.front();
      } else {
        Value tile = sharedModule == AIETargetModel::SharedMemory::Second
                         ? fifo.getConsumerTiles()[0]
                         : fifo.getProducerTile();
        // An aie.objectfifo.allocate names the tile whose memory is to hold the
        // objects, in place of either end's own.
        if (auto alloc = fifo.getAllocate()) {
          if (!ObjectFifoCreateOp::allocatedHome(
                  device.getTargetModel(), fifo.getProducerTileOp().getTileID(),
                  cast<TileOp>(fifo.getConsumerTiles()[0].getDefiningOp())
                      .getTileID(),
                  alloc->getDelegateTileOp().getTileID(), std::nullopt)) {
            alloc->emitOpError("objectfifo has no shared memory access to "
                               "delegate tile's memory module");
            return signalPassFailure();
          }
          tile = alloc->getDelegateTile();
        }
        // Both ends address the one pool, so it needs the deeper end's depth
        // even when init_values fill only the producer's share of it. A
        // producer filling its consumer's objects in pieces fills objects of
        // the consumer's type.
        MemRefType poolType = fifo.fillParts() > 1 ? consElemType : elemType;
        ref = PoolRef{createPool(loc, (fifoName + "__pool").str(), tile,
                                 fifo.sharedDepth(), poolType, fifo,
                                 {{0, poolType.getNumElements()}},
                                 /*holdsInitialContents=*/true,
                                 fifo.getRepeatCount()),
                      {0}};
      }

      if (hasCoreAccess(device, fifo.getProducerTile(), fifo,
                        ObjectFifoPort::Produce)) {
        auto name = (fifoName + "__prod").str();
        createCoreEndpoint(loc, name, fifo.getProducerTile(), ref,
                           ObjectFifoRole::Fill, fifo.fillParts());
        retargetCoreAccesses(fifo, ObjectFifoPort::Produce,
                             fifo.getProducerTile(), name);
      }
      if (hasCoreAccess(device, fifo.getConsumerTiles()[0], fifo,
                        ObjectFifoPort::Consume)) {
        auto name = (fifoName + "__cons").str();
        createCoreEndpoint(loc, name, fifo.getConsumerTiles()[0], ref,
                           ObjectFifoRole::Drain, fifo.drainParts());
        retargetCoreAccesses(fifo, ObjectFifoPort::Consume,
                             fifo.getConsumerTiles()[0], name);
      }
      continue;
    }

    Value prodTile = fifo.getProducerTile();
    // A fifo end wired straight to a Core stream port has no objects of its
    // own: whatever the core writes goes out on the port.
    ObjectFifoEndPortAttr prodPort = fifo.getProdPortAttr();
    std::optional<int> prodChannel =
        prodPort ? prodPort.channelIndex() : std::nullopt;

    bool prodIsShim = cast<TileOp>(prodTile.getDefiningOp()).isShimTile();
    // A fifo of several consumers allocated on its producer's tile keeps its
    // pool there: each consumer reaching it drains it in place, under a
    // whole-object segment of its own; the DMA broadcast drains the first.
    // Filling its distribute's pool in place, it is one of them, the
    // distribute reading it there; its segments lead the distribute's.
    auto inLink = linkedInPlace.find(fifo);
    std::optional<unsigned> linkedAt =
        inLink != linkedInPlace.end() ? fifo.linkedInPlace() : std::nullopt;
    SmallVector<bool> inPlace(fifo.getConsumerTiles().size(), false);
    if (linkedAt)
      inPlace = inLink->second.inPlace;
    else if (fifo.getAllocate() && fifo.getConsumerTiles().size() > 1 &&
             !fifo.getLink())
      inPlace = drainsInPlace(fifo);
    int sharers = llvm::count(inPlace, true);
    bool broadcast = sharers + static_cast<bool>(linkedAt) <
                     static_cast<int>(inPlace.size());
    // Filled in pieces, the shared pool holds the readers' whole objects.
    int64_t fill = fifo.getAllocate() && fifo.getConsumerTiles().size() > 1
                       ? fifo.fillParts()
                       : 1;
    std::optional<PoolRef> prodRef;
    if (linkedAt) {
      SmallVector<int32_t> all;
      for (int32_t i = 0, e = inLink->second.pool.getSegmentOps().size(); i < e;
           ++i)
        all.push_back(i);
      prodRef = PoolRef{inLink->second.pool, all};
    } else if (auto linked = linkedProducerEnd.find(fifo);
               linked != linkedProducerEnd.end()) {
      // Objects entering a repeating link arrive that many at a time.
      prodRef = linked->second;
    } else if (prodIsShim) {
      if (!fifo.getPlio()) {
        prodRef = registeredPool(fifo, prodTile, (fifoName + "__pool").str(),
                                 elemType);
      }
    } else if (!fifo.streamsFromProducer()) {
      MemRefType poolType = fill > 1 ? consElemType : elemType;
      int depth = (fifo.dmaDepth(std::nullopt) + fill - 1) / fill;
      SmallVector<std::pair<int64_t, int64_t>> extents(
          broadcast + sharers, {0, poolType.getNumElements()});
      for (auto [i, shared] : llvm::enumerate(inPlace))
        if (shared)
          depth = std::max(depth, fifo.dmaDepth(i));
      auto pool = createPool(loc, (fifoName + "__pool").str(),
                             sharers ? fifo.getAllocate()->getDelegateTile()
                                     : prodTile,
                             depth, poolType, fifo, extents,
                             /*holdsInitialContents=*/true,
                             fifo.getRepeatCount());
      SmallVector<int32_t> all;
      for (int32_t i = 0; i < static_cast<int32_t>(extents.size()); ++i)
        all.push_back(i);
      prodRef = PoolRef{pool, all};
    }

    if (prodRef &&
        hasCoreAccess(device, prodTile, fifo, ObjectFifoPort::Produce)) {
      auto name = (fifoName + "__prod").str();
      createCoreEndpoint(loc, name, prodTile, *prodRef, ObjectFifoRole::Fill,
                         fill);
      retargetCoreAccesses(fifo, ObjectFifoPort::Produce, prodTile, name);
    }

    std::string prodDmaName = (fifoName + "__prod__dma").str();
    ObjectFifoLinkOp timeLink = timeLinkOf.lookup(fifo);
    if (timeLink && timeLink.isDispatch()) {
      ObjectFifoDmaEndpointOp shared =
          timeLinkEndpointFor(timeLink, *prodRef, prodChannel);
      prodDmaName = shared.getSymName();
      dmaEnds.push_back({fifo, std::nullopt, shared});
    } else if (prodRef && !broadcast) {
      // Every consumer drains the pool in place: nothing leaves the tile.
    } else if (prodRef) {
      dmaEnds.push_back(
          {fifo, std::nullopt,
           createDmaEndpoint(loc, prodDmaName, prodTile,
                             sharers || linkedAt ? PoolRef{prodRef->pool, {0}}
                                                 : *prodRef,
                             ObjectFifoRole::Drain, fifo,
                             fifo.getDimensionsToStreamAttr(), prodChannel)});
    } else {
      createRouteEndpoint(loc, prodDmaName, prodTile,
                          fifo.streamsFromProducer() ? WireBundle::Core
                          : fifo.getPlio()           ? WireBundle::PLIO
                                                     : WireBundle::DMA,
                          prodChannel, fifo);
    }
    if (prodIsShim) {
      shimEndpointName[fifo] = prodDmaName;
    }

    SmallVector<Attribute> destinations;
    ArrayRef<BDDimLayoutArrayAttr> consumerDims =
        fifo.getDimensionsFromStreamPerConsumer();
    int consumerIndex = 0;
    DenseMap<Value, unsigned> linkedOn;
    int32_t sharer = broadcast;
    for (Value consumerTile : fifo.getConsumerTiles()) {
      std::string suffix = fifo.getConsumerTiles().size() > 1
                               ? ("__cons" + std::to_string(consumerIndex))
                               : "__cons";
      // The distribute reads the pool its producer fills: nothing to move.
      if (linkedAt == static_cast<unsigned>(consumerIndex)) {
        linkedOn[consumerTile]++;
        consumerIndex++;
        continue;
      }
      if (inPlace[consumerIndex]) {
        auto name = (fifoName + suffix).str();
        createCoreEndpoint(loc, name, consumerTile,
                           PoolRef{prodRef->pool, {sharer++}},
                           ObjectFifoRole::Drain);
        retargetCoreAccesses(fifo, ObjectFifoPort::Consume, consumerTile,
                             name);
        consumerIndex++;
        continue;
      }
      bool consIsShim = cast<TileOp>(consumerTile.getDefiningOp()).isShimTile();

      std::optional<PoolRef> consRef;
      if (auto linked = linkedConsumerEnd.find({fifo, consumerTile});
          linked != linkedConsumerEnd.end() &&
          linkedOn[consumerTile] < linked->second.size()) {
        consRef = linked->second[linkedOn[consumerTile]++];
      } else if (consIsShim) {
        if (!fifo.getPlio()) {
          consRef = registeredPool(fifo, consumerTile,
                                   (fifoName + suffix + "__pool").str(),
                                   consElemType);
        }
      } else if (!fifo.streamsToConsumer(consumerIndex)) {
        int depth = fifo.dmaDepth(consumerIndex);
        auto pool = createPool(loc, (fifoName + suffix + "__pool").str(),
                               consumerTile, depth, consElemType, fifo,
                               {{0, consElemType.getNumElements()}},
                               /*holdsInitialContents=*/false,
                               /*repeatCount=*/std::nullopt);
        consRef = PoolRef{pool, {0}};
      }

      // A link's end is the link's: the tile's core reads its own end.
      if (consRef && !fifo.getConsumerLink(consumerIndex) &&
          hasCoreAccess(device, consumerTile, fifo, ObjectFifoPort::Consume)) {
        auto name = (fifoName + suffix).str();
        createCoreEndpoint(loc, name, consumerTile, *consRef,
                           ObjectFifoRole::Drain);
        retargetCoreAccesses(fifo, ObjectFifoPort::Consume, consumerTile, name);
      }

      ObjectFifoEndPortAttr consPort = fifo.getConsumerPort(consumerIndex);
      std::optional<int> consChannel =
          consPort ? consPort.channelIndex() : std::nullopt;

      std::string consDmaName = (fifoName + suffix + "__dma").str();
      if (timeLink && timeLink.isMerge()) {
        ObjectFifoDmaEndpointOp shared =
            timeLinkEndpointFor(timeLink, *consRef, consChannel);
        consDmaName = shared.getSymName();
        dmaEnds.push_back({fifo, consumerIndex, shared});
      } else if (consRef) {
        dmaEnds.push_back(
            {fifo, consumerIndex,
             createDmaEndpoint(loc, consDmaName, consumerTile, *consRef,
                               ObjectFifoRole::Fill, fifo,
                               consumerDims.empty()
                                   ? BDDimLayoutArrayAttr()
                                   : consumerDims[consumerIndex],
                               consChannel)});
      } else {
        createRouteEndpoint(loc, consDmaName, consumerTile,
                            fifo.streamsToConsumer(consumerIndex)
                                ? WireBundle::Core
                            : fifo.getPlio() ? WireBundle::PLIO
                                             : WireBundle::DMA,
                            consChannel, fifo);
      }
      destinations.push_back(
          FlatSymbolRefAttr::get(builder.getContext(), consDmaName));
      if (consIsShim) {
        shimEndpointName[fifo] = consDmaName;
      }
      consumerIndex++;
    }

    if (destinations.empty())
      continue;
    FlatSymbolRefAttr source =
        FlatSymbolRefAttr::get(builder.getContext(), prodDmaName);
    if (timeLink && timeLink.isMerge()) {
      mergeSources[timeLink].push_back(source);
      continue;
    }
    // A dispatch tells its turns apart by header, so each of its routes
    // carries one.
    PacketInfoAttr header = fifo.packetHeader();
    if (timeLink && timeLink.isDispatch()) {
      dispatchTurns[timeLink][fifo] = destinations.front();
      if (!header)
        header = PacketInfoAttr::get(builder.getContext(), 0, std::nullopt);
    }
    RouteOp::create(builder, loc, builder.getArrayAttr({source}),
                    builder.getArrayAttr(destinations), header);
  }

  createTimeLinkRoutes();

#ifndef NDEBUG
  // The placers plan BD ids from plannedDmaEnd before any fifo is split: each
  // endpoint off a shim is the one end planned for it, with its BD ids.
  DenseMap<Operation *, int> planned;
  for (auto [fifo, consumer, endpoint] : dmaEnds) {
    std::optional<PlannedDmaEnd> end =
        plannedEnds.lookup({fifo, consumer ? static_cast<int>(*consumer) : -1});
    if (!end)
      continue;
    ObjectFifoPoolOp pool = endpoint.getPoolOp();
    assert(end->bds == endpoint.getNumBDs() && end->depth == pool.getDepth() &&
           end->walkable == pool.canWalkWhole() &&
           end->objectBytes == pool.getObjectSizeInBytes() &&
           end->contiguousObjects ==
               (pool.getContiguous() ? pool.getObjectsPerBuffer() : 0) &&
           end->channel ==
               cast<RouteEndpoint>(endpoint.getOperation()).getRouteChannel() &&
           "plannedDmaEnd disagrees with the endpoint the split made");
    ++planned[endpoint];
  }
  for (auto [fifo, consumer, endpoint] : dmaEnds)
    assert((endpoint.getTileLike().isShimTile() ||
            planned.lookup(endpoint) == 1) &&
           "an endpoint the split made is not planned exactly once");
  // And each end planned for a fifo it moves by DMA is one it made.
  DenseSet<std::pair<Operation *, int>> made;
  for (auto [fifo, consumer, endpoint] : dmaEnds)
    made.insert({fifo, consumer ? static_cast<int>(*consumer) : -1});
  for (auto &[end, plan] : plannedEnds)
    assert((!plan || !movedByDma.contains(end.first) || made.contains(end)) &&
           "plannedDmaEnd plans an end the split did not make");
#endif

  SmallVector<Operation *> toErase;
  for (ObjectFifoCreateOp fifo : fifos) {
    // The runtime sequence drives a fifo through its shim end.
    auto shim = shimEndpointName.find(fifo);
    if (shim != shimEndpointName.end()) {
      (void)SymbolTable::replaceAllSymbolUses(
          fifo, builder.getStringAttr(shim->second), device);
    }
    toErase.push_back(fifo);
  }
  for (auto linkOp : device.getOps<ObjectFifoLinkOp>()) {
    toErase.push_back(linkOp);
  }
  for (auto allocOp : device.getOps<ObjectFifoAllocateOp>()) {
    toErase.push_back(allocOp);
  }
  for (auto regOp : device.getOps<ObjectFifoRegisterExternalBuffersOp>()) {
    toErase.push_back(regOp);
  }
  for (Operation *op : toErase) {
    op->erase();
  }
}

} // namespace

std::unique_ptr<OperationPass<DeviceOp>>
xilinx::AIE::createAIEObjectFifoSplitPass() {
  return std::make_unique<AIEObjectFifoSplitPass>();
}
