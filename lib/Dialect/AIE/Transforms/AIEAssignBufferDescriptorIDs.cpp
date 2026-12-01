//===- AIEAssignBufferDescriptorIDs.cpp -------------------------*- C++ -*-===//
//
// Copyright (C) 2024 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "aie/Dialect/AIE/Transforms/AIEAssignBufferDescriptorIDs.h"
#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIE/IR/AIEEnums.h"
#include "aie/Dialect/AIE/IR/AIETargetModel.h"
#include "aie/Dialect/AIE/Transforms/AIEPasses.h"
#include "aie/Dialect/AIEX/IR/AIEXDialect.h"

#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>

namespace xilinx::AIE {
#define GEN_PASS_DEF_AIEASSIGNBUFFERDESCRIPTORIDS
#include "aie/Dialect/AIE/Transforms/AIEPasses.h.inc"
} // namespace xilinx::AIE

#define DEBUG_TYPE "aie-assign-bd-ids"

using namespace mlir;
using namespace xilinx;
using namespace xilinx::AIE;

BdIdGenerator::BdIdGenerator(int col, int row,
                             const AIETargetModel &targetModel)
    : col(col), row(row), targetModel(targetModel) {}

// The pool key of a BD id that no pool of the tile holds.
static constexpr uint32_t noPool = ~0u;

SmallVector<uint32_t, 2> BdIdGenerator::poolsHolding(uint32_t bdId) const {
  SmallVector<uint32_t, 2> pools;
  for (DMAChannelDir dir :
       {DMAChannelDir::MM2S, DMAChannelDir::S2MM, DMAChannelDir::ControlMM2S,
        DMAChannelDir::TraceS2MM}) {
    int numChannels =
        static_cast<int>(targetModel.getNumDMAChannels(col, row, dir));
    // A tile without a data DMA still answers for channel 0.
    if (getDMAChannelBundle(dir) == WireBundle::DMA)
      numChannels = std::max(1, numChannels);
    for (int channel = 0; channel < numChannels; ++channel) {
      uint32_t pool = targetModel.getBdPoolId(col, row, channel, dir);
      if (targetModel.isBdInChannelPool(col, row, bdId, channel, dir) &&
          !llvm::is_contained(pools, pool))
        pools.push_back(pool);
    }
  }
  if (pools.empty())
    pools.push_back(noPool);
  return pools;
}

std::optional<uint32_t> BdIdGenerator::poolOf(int channelIndex,
                                              DMAChannelDir dir,
                                              uint32_t bdId) const {
  if (!targetModel.isBdChannelAccessible(col, row, bdId, channelIndex, dir))
    return std::nullopt;
  return targetModel.getBdPoolId(col, row, channelIndex, dir);
}

std::optional<uint32_t> BdIdGenerator::nextBdId(int channelIndex,
                                                DMAChannelDir dir,
                                                uint32_t alignment) {
  uint32_t pool = targetModel.getBdPoolId(col, row, channelIndex, dir);
  auto [first, last] =
      targetModel.getBdIdRangeForChannel(col, row, channelIndex, dir);
  // Find the next free BD ID. This is not an efficient algorithm, but doesn't
  // need to be.
  for (uint32_t bdId = llvm::alignTo(first, alignment); bdId < last;
       bdId += alignment) {
    if (alreadyAssigned.count({pool, bdId}) || reserved.count({pool, bdId}))
      continue;
    alreadyAssigned.insert({pool, bdId});
    return bdId;
  }
  return std::nullopt;
}

void BdIdGenerator::assignBdId(int channelIndex, DMAChannelDir dir,
                               uint32_t bdId) {
  std::optional<uint32_t> pool = poolOf(channelIndex, dir, bdId);
  if (!pool)
    return assignBdId(bdId);
  assert(!alreadyAssigned.count({*pool, bdId}) &&
         "bdId has already been assigned");
  alreadyAssigned.insert({*pool, bdId});
}

bool BdIdGenerator::bdIdAlreadyAssigned(int channelIndex, DMAChannelDir dir,
                                        uint32_t bdId) {
  std::optional<uint32_t> pool = poolOf(channelIndex, dir, bdId);
  if (!pool)
    return bdIdAlreadyAssigned(bdId);
  return alreadyAssigned.count({*pool, bdId});
}

void BdIdGenerator::freeBdId(int channelIndex, DMAChannelDir dir,
                             uint32_t bdId) {
  // Ids outside this channel's pool belong to another channel.
  if (std::optional<uint32_t> pool = poolOf(channelIndex, dir, bdId))
    alreadyAssigned.erase({*pool, bdId});
}

void BdIdGenerator::reserveBdId(int channelIndex, DMAChannelDir dir,
                                uint32_t bdId) {
  if (std::optional<uint32_t> pool = poolOf(channelIndex, dir, bdId))
    reserved.insert({*pool, bdId});
  else
    reserveBdId(bdId);
}

void BdIdGenerator::reserveBdId(uint32_t bdId) {
  for (uint32_t pool : poolsHolding(bdId))
    reserved.insert({pool, bdId});
}

bool BdIdGenerator::isReserved(int channelIndex, DMAChannelDir dir,
                               uint32_t bdId) const {
  if (std::optional<uint32_t> pool = poolOf(channelIndex, dir, bdId))
    return reserved.count({*pool, bdId});
  return isReserved(bdId);
}

bool BdIdGenerator::isReserved(uint32_t bdId) const {
  return llvm::any_of(poolsHolding(bdId), [&](uint32_t pool) {
    return reserved.count({pool, bdId});
  });
}

void BdIdGenerator::assignBdId(uint32_t bdId) {
  for (uint32_t pool : poolsHolding(bdId))
    alreadyAssigned.insert({pool, bdId});
}

void BdIdGenerator::freeBdId(uint32_t bdId) {
  for (uint32_t pool : poolsHolding(bdId))
    alreadyAssigned.erase({pool, bdId});
}

bool BdIdGenerator::bdIdAlreadyAssigned(uint32_t bdId) {
  return llvm::any_of(poolsHolding(bdId), [&](uint32_t pool) {
    return alreadyAssigned.count({pool, bdId});
  });
}

bool BdIdGenerator::holdsTileWide(int channelIndex, DMAChannelDir dir,
                                  uint32_t bdId) const {
  if (channelIndex < 0 ||
      channelIndex >=
          static_cast<int>(targetModel.getNumDMAChannels(col, row, dir)))
    return true;
  std::optional<uint32_t> pool = poolOf(channelIndex, dir, bdId);
  if (!pool)
    return true;
  return poolsHolding(bdId) == SmallVector<uint32_t, 2>{*pool};
}

static constexpr StringLiteral reservedBdIdsAttr = "aiex.reserved_bd_ids";
static constexpr StringLiteral reservedChannelBdIdsAttr =
    "aiex.reserved_channel_bd_ids";

bool xilinx::AIE::isReservedBdIdsAttr(StringRef name) {
  return name == reservedBdIdsAttr || name == reservedChannelBdIdsAttr;
}

SmallVector<ReservedBdId> xilinx::AIE::getReservedBdIds(TileOp tile) {
  SmallVector<ReservedBdId> ids;
  if (auto flat = tile->getAttrOfType<DenseI32ArrayAttr>(reservedBdIdsAttr))
    for (int32_t id : flat.asArrayRef())
      ids.push_back({std::nullopt, id});
  if (auto perChannel =
          tile->getAttrOfType<DictionaryAttr>(reservedChannelBdIdsAttr))
    for (NamedAttribute entry : perChannel) {
      auto [dirName, channelName] = entry.getName().getValue().rsplit('_');
      std::optional<DMAChannelDir> dir = symbolizeDMAChannelDir(dirName);
      int channel;
      auto list = dyn_cast<DenseI32ArrayAttr>(entry.getValue());
      if (!dir || channelName.getAsInteger(10, channel) || !list)
        continue;
      for (int32_t id : list.asArrayRef())
        ids.push_back({std::make_pair(channel, *dir), id});
    }
  return ids;
}

void xilinx::AIE::setReservedBdIds(TileOp tile, ArrayRef<ReservedBdId> ids) {
  MLIRContext *ctx = tile->getContext();
  std::set<int32_t> flat;
  std::map<std::string, std::set<int32_t>> perChannel;
  for (const ReservedBdId &r : ids) {
    if (!r.channel) {
      flat.insert(r.id);
      continue;
    }
    auto [channel, dir] = *r.channel;
    perChannel[(stringifyDMAChannelDir(dir) + "_" + Twine(channel)).str()]
        .insert(r.id);
  }
  tile->removeAttr(reservedBdIdsAttr);
  tile->removeAttr(reservedChannelBdIdsAttr);
  if (!flat.empty())
    tile->setAttr(reservedBdIdsAttr,
                  DenseI32ArrayAttr::get(
                      ctx, SmallVector<int32_t>(flat.begin(), flat.end())));
  if (!perChannel.empty()) {
    SmallVector<NamedAttribute> entries;
    for (auto &[key, channelIds] : perChannel)
      entries.emplace_back(
          StringAttr::get(ctx, key),
          DenseI32ArrayAttr::get(
              ctx, SmallVector<int32_t>(channelIds.begin(), channelIds.end())));
    tile->setAttr(reservedChannelBdIdsAttr, DictionaryAttr::get(ctx, entries));
  }
}

// Read the head buffer-descriptor id and (biased) START_QUEUE repeat count of
// the resident DMA channel (dir, channel) on `tile`, off the placed
// aie.mem / aie.memtile_dma chain, exactly as the load-time start-queue push
// does. Returns false if there is no such resident channel or its head BD id is
// not yet assigned. Only the block form (aie.dma_start) is scanned; the
// objectFIFO transform always emits that form.
static bool resolveResidentChannel(DeviceOp device, TileOp tile,
                                   DMAChannelDir dir, int channel,
                                   uint32_t &headBdId, int32_t &repeatCount) {
  auto scanRegion = [&](Region &region) -> bool {
    for (Block &block : region)
      for (DMAStartOp startOp : block.getOps<DMAStartOp>()) {
        if (startOp.getChannelDir() != dir ||
            startOp.getChannelIndex() != channel)
          continue;
        Block *dest = startOp.getDest();
        if (!dest)
          return false;
        auto bds = dest->getOps<DMABDOp>();
        if (bds.empty())
          return false;
        DMABDOp head = *bds.begin();
        if (!head.getBdId().has_value())
          return false;
        headBdId = head.getBdId().value();
        repeatCount = startOp.getRepeatCount();
        return true;
      }
    return false;
  };
  for (MemOp mem : device.getOps<MemOp>())
    if (mem.getTile() == tile.getResult())
      return scanRegion(mem->getRegion(0));
  for (MemTileDMAOp mem : device.getOps<MemTileDMAOp>())
    if (mem.getTile() == tile.getResult())
      return scanRegion(mem->getRegion(0));
  return false;
}

// Populate each objectFIFO re-arm binding's head_bd_ids / repeat_counts now
// that BD ids are assigned, so the later aiex.dma_channel_reset_for lowering
// reads them straight off the binding instead of re-scanning the emitted chain.
// A binding that already carries them (hand-authored) is left untouched; one
// whose endpoints cannot all be resolved is left unpopulated for the lowering
// to diagnose.
static void populateRearmBindings(DeviceOp device) {
  for (auto binding : device.getOps<ObjectFifoRearmBindingOp>()) {
    if (binding.getHeadBdIds().has_value() ||
        binding.getRepeatCounts().has_value())
      continue;
    ValueRange tiles = binding.getChannelTiles();
    ArrayRef<int32_t> dirs = binding.getChannelDirs();
    ArrayRef<int32_t> chans = binding.getChannelIndices();
    SmallVector<int32_t> headBdIds, repeatCounts;
    bool resolvedAll = true;
    for (unsigned i = 0; i < tiles.size(); ++i) {
      auto tileOp = tiles[i].getDefiningOp<TileOp>();
      DMAChannelDir dir =
          dirs[i] == 0 ? DMAChannelDir::S2MM : DMAChannelDir::MM2S;
      uint32_t headBdId = 0;
      int32_t repeatCount = 0;
      if (!tileOp || !resolveResidentChannel(device, tileOp, dir, chans[i],
                                             headBdId, repeatCount)) {
        resolvedAll = false;
        break;
      }
      headBdIds.push_back(static_cast<int32_t>(headBdId));
      repeatCounts.push_back(repeatCount);
    }
    if (!resolvedAll)
      continue;
    OpBuilder b(binding);
    binding.setHeadBdIdsAttr(b.getDenseI32ArrayAttr(headBdIds));
    binding.setRepeatCountsAttr(b.getDenseI32ArrayAttr(repeatCounts));
  }
}

struct AIEAssignBufferDescriptorIDsPass
    : xilinx::AIE::impl::AIEAssignBufferDescriptorIDsBase<
          AIEAssignBufferDescriptorIDsPass> {
  void runOnOperation() override {
    DeviceOp targetOp = getOperation();
    if (failed(verifyDMAChannelsResolved(targetOp)))
      return signalPassFailure();
    const AIETargetModel &targetModel = targetOp.getTargetModel();

    auto memOps = llvm::to_vector_of<TileElement>(targetOp.getOps<MemOp>());
    llvm::append_range(memOps, targetOp.getOps<MemTileDMAOp>());
    llvm::append_range(memOps, targetOp.getOps<ShimDMAOp>());

    // BD IDs are per-tile, but a tile can be described by more than one op
    // here -- key the generator by tile, not by op, or two ops on the same
    // tile hand out the same ids and silently collide.
    std::map<std::pair<int, int>, BdIdGenerator> gens;
    for (TileElement memOp : memOps) {
      int col = memOp.getTileID().col;
      int row = memOp.getTileID().row;

      auto emplaced =
          gens.try_emplace(std::make_pair(col, row), col, row, targetModel);
      BdIdGenerator &gen = emplaced.first->second;
      if (emplaced.second) {
        for (TileOp tile : targetOp.getOps<TileOp>()) {
          if (tile.getCol() != col || tile.getRow() != row)
            continue;
          for (const ReservedBdId &reserved : getReservedBdIds(tile)) {
            auto id = static_cast<uint32_t>(reserved.id);
            if (reserved.channel) {
              auto [channel, dir] = *reserved.channel;
              if (!gen.holdsTileWide(channel, dir, id)) {
                if (!gen.bdIdAlreadyAssigned(channel, dir, id))
                  gen.assignBdId(channel, dir, id);
                continue;
              }
            }
            if (!gen.bdIdAlreadyAssigned(id))
              gen.assignBdId(id);
          }
        }
      }
    }

    struct Assignment {
      DMABDOp bd;
      int col, row, channel;
      DMAChannelDir dir;
    };
    SmallVector<Assignment> assignments;
    std::map<int32_t, SmallVector<size_t>> receiversOfTag;
    for (TileElement memOp : memOps) {
      DenseMap<Block *, std::pair<int, DMAChannelDir>> channels;
      Region &region = memOp->getRegion(0);
      for (Block &block : region)
        for (auto start : block.getOps<DMAStartOp>()) {
          Block *dest = start.getDest();
          while (dest && !channels.contains(dest)) {
            channels[dest] = {start.getChannelIndex(), start.getChannelDir()};
            dest = dest->hasNoSuccessors() ? nullptr : dest->getSuccessor(0);
          }
        }
      memOp->walk([&](DMABDOp bd) {
        std::pair<int, DMAChannelDir> channel = {0, DMAChannelDir::MM2S};
        if (auto dma = bd->getParentOfType<DMAOp>())
          channel = {dma.getChannelIndex(), dma.getChannelDir()};
        else if (auto it = channels.find(bd->getBlock()); it != channels.end())
          channel = it->second;
        if (auto tag = bd.getBdTag())
          receiversOfTag[*tag].push_back(assignments.size());
        assignments.push_back({bd, memOp.getTileID().col, memOp.getTileID().row,
                               channel.first, channel.second});
      });
    }

    for (auto &a : assignments) {
      std::optional<int32_t> id = a.bd.getBdId();
      if (!id)
        continue;
      auto &gen = gens.at({a.col, a.row});
      if (gen.bdIdAlreadyAssigned(a.channel, a.dir, *id)) {
        a.bd.emitOpError() << "assigned bd_id " << *id
                           << " is already used by another BD on this tile";
        return signalPassFailure();
      }
      gen.assignBdId(a.channel, a.dir, *id);
    }

    // Broadcast destinations must agree on a hardware ID. Reserve their
    // common IDs before ordinary allocation can consume them on one tile.
    for (auto &[tag, indices] : receiversOfTag) {
      if (indices.size() < 2)
        continue;
      std::optional<uint32_t> fixed;
      for (size_t i : indices) {
        if (auto id = assignments[i].bd.getBdId()) {
          if (fixed && *fixed != static_cast<uint32_t>(*id)) {
            assignments[i].bd.emitOpError(
                "broadcast receiving buffers must have matching bd_id values "
                "for bd_tag ")
                << tag;
            return signalPassFailure();
          }
          fixed = id;
        }
      }
      auto available = [&, &indices = indices](uint32_t id) {
        std::set<std::pair<int, int>> tiles;
        for (size_t i : indices) {
          auto &a = assignments[i];
          auto tile = std::make_pair(a.col, a.row);
          if (!tiles.insert(tile).second ||
              id >= targetModel.getNumBDs(a.col, a.row) ||
              !targetModel.isBdChannelAccessible(a.col, a.row, id, a.channel,
                                                 a.dir) ||
              (!a.bd.getBdId() &&
               gens.at(tile).bdIdAlreadyAssigned(a.channel, a.dir, id)))
            return false;
        }
        return true;
      };
      uint32_t id = fixed.value_or(0);
      auto &first = assignments[indices.front()];
      uint32_t limit = targetModel.getNumBDs(first.col, first.row);
      if (!fixed)
        while (id < limit && !available(id))
          ++id;
      if (id >= limit || !available(id)) {
        first.bd.emitOpError("cannot allocate a common bd_id for broadcast "
                             "receiving buffers with bd_tag ")
            << tag;
        return signalPassFailure();
      }
      for (size_t i : indices) {
        auto &a = assignments[i];
        if (!a.bd.getBdId()) {
          gens.at({a.col, a.row}).assignBdId(a.channel, a.dir, id);
          a.bd.setBdId(id);
        }
      }
    }
    for (auto &a : assignments) {
      auto &gen = gens.at({a.col, a.row});
      if (auto id = a.bd.getBdId()) {
        if (!targetModel.isBdChannelAccessible(a.col, a.row, *id, a.channel,
                                               a.dir)) {
          a.bd.emitOpError()
              << "assigned bd_id " << *id << " is not accessible from channel "
              << a.channel << " on this tile";
          return signalPassFailure();
        }
      } else {
        auto nextId = gen.nextBdId(a.channel, a.dir);
        if (!nextId) {
          a.bd.emitOpError()
              << "Allocator exhausted available BD IDs (maximum "
              << targetModel.getNumBDsForChannel(a.col, a.row, a.channel, a.dir)
              << " available for channel " << a.channel << ").";
          return signalPassFailure();
        }
        a.bd.setBdId(*nextId);
      }
    }
    for (TileElement memOp : memOps) {
      auto dmaOps = memOp.getOperation()->getRegion(0).getOps<DMAOp>();
      if (!dmaOps.empty()) {
        for (auto dmaOp : dmaOps) {
          auto bdRegions = dmaOp.getBds();
          for (auto *bdRegionIt = bdRegions.begin();
               bdRegionIt != bdRegions.end();) {
            auto &block = bdRegionIt->getBlocks().front();
            DMABDOp bd = *block.getOps<DMABDOp>().begin();
            std::optional<int> nextBdId;
            if (++bdRegionIt != bdRegions.end())
              nextBdId =
                  (*bdRegionIt->getBlocks().front().getOps<DMABDOp>().begin())
                      .getBdId();
            else if (dmaOp.getLoop())
              nextBdId = (*bdRegions.front()
                               .getBlocks()
                               .front()
                               .getOps<DMABDOp>()
                               .begin())
                             .getBdId();
            bd.setNextBdId(nextBdId);
          }
        }
      } else {
        DenseMap<Block *, int> blockBdIdMap;
        for (Block &block : memOp.getOperation()->getRegion(0)) {
          if (block.getOps<DMABDOp>().empty())
            continue;
          DMABDOp bd = *block.getOps<DMABDOp>().begin();
          auto bdId = bd.getBdId();
          assert(bdId.has_value() &&
                 "DMABDOp should have bd_id assigned by now");
          blockBdIdMap[&block] = *bdId;
        }

        for (Block &block : memOp.getOperation()->getRegion(0)) {
          if (block.getOps<DMABDOp>().empty())
            continue;
          DMABDOp bd = *block.getOps<DMABDOp>().begin();
          std::optional<int> nextBdId;
          if (block.getNumSuccessors()) {
            assert(llvm::range_size(block.getSuccessors()) == 1 &&
                   "should have only one successor block");
            Block *nextBlock = block.getSuccessor(0);
            if (blockBdIdMap.contains(nextBlock)) {
              nextBdId = blockBdIdMap[nextBlock];
            } else if (nextBlock->getOperations().size() != 1 ||
                       !isa<EndOp>(nextBlock->getOperations().front())) {
              bd.emitOpError("must be followed by a block with a dma_bd or "
                             "by a block with only aie.end");
              return signalPassFailure();
            }
            bd.setNextBdId(nextBdId);
          }
        }
      }
    }

    if (failed(resolveOutOfOrderTags(targetOp)) ||
        failed(verifyRuntimeOutOfOrderIds(targetOp)))
      return signalPassFailure();
    populateRearmBindings(targetOp);
  }

  /// A runtime transfer into an out-of-order flow names, in each packet's
  /// header, the receiving descriptor the packet fills: an
  /// aiex.npu.dma_memcpy_nd always 0 (aie-dma-to-npu stamps none), a task's
  /// descriptor its out_of_order_id, 0 when unset. Each must name a receiving
  /// descriptor of its own flow, on every receiver alike, and two senders
  /// must not name the same one on one receiving channel.
  LogicalResult verifyRuntimeOutOfOrderIds(DeviceOp device) {
    using Channel = std::tuple<int, int, int>;
    std::set<Channel> outOfOrder;
    device.walk([&](DMAStartOp start) {
      auto element = start->getParentOfType<TileElement>();
      auto tile = element ? element.getTile().getDefiningOp<TileOp>() : nullptr;
      if (tile && start.getChannelDir() == DMAChannelDir::S2MM &&
          start.getOutOfOrder())
        outOfOrder.insert(
            {tile.getCol(), tile.getRow(), start.getChannelIndex()});
    });
    if (outOfOrder.empty())
      return success();
    // Each packet sender's out-of-order receiving channels, by its tile,
    // channel and packet id.
    std::map<std::tuple<int, int, int, int>, SmallVector<Channel>> receiving;
    for (auto flow : device.getOps<PacketFlowOp>()) {
      Block &ports = flow.getPorts().front();
      for (auto source : ports.getOps<PacketSourceOp>()) {
        auto from = source.getTile().getDefiningOp<TileOp>();
        if (!from || source.getBundle() != WireBundle::DMA)
          continue;
        for (auto dest : ports.getOps<PacketDestOp>()) {
          auto to = dest.getTile().getDefiningOp<TileOp>();
          if (!to || dest.getBundle() != WireBundle::DMA)
            continue;
          Channel channel{to.getCol(), to.getRow(), dest.channelIndex()};
          if (outOfOrder.count(channel))
            receiving[{from.getCol(), from.getRow(), source.channelIndex(),
                       flow.getID()}]
                .push_back(channel);
        }
      }
    }
    std::map<std::pair<Channel, int32_t>, std::pair<ShimDMAAllocationOp,
                                                    Operation *>>
        named;
    auto check = [&](Operation *transfer, SymbolRefAttr symbol,
                     ArrayRef<int32_t> ids) -> LogicalResult {
      auto alloc = symbol ? ShimDMAAllocationOp::getForSymbol(
                                device, symbol.getRootReference().getValue())
                          : ShimDMAAllocationOp();
      TileOp tile = alloc ? alloc.getTileOp() : TileOp();
      std::optional<uint16_t> packet =
          alloc && alloc.getPacket() ? alloc.getPacket()->getPktId()
                                     : std::nullopt;
      if (!tile || !packet || alloc.getChannelDir() != DMAChannelDir::MM2S)
        return success();
      auto it = receiving.find(
          {tile.getCol(), tile.getRow(),
           static_cast<int>(alloc.getChannelIndex()), *packet});
      if (it == receiving.end())
        return success();
      std::optional<ArrayRef<int32_t>> allowed = alloc.getOutOfOrderIds();
      for (int32_t id : ids) {
        if (allowed && !llvm::is_contained(*allowed, id)) {
          InFlightDiagnostic diag =
              transfer->emitOpError("sends packets naming receiving buffer "
                                    "descriptor ")
              << id << " into out-of-order flow @" << alloc.getSymName()
              << ", whose receivers hold its packets in descriptor"
              << (allowed->size() > 1 ? "s " : " ");
          llvm::interleaveComma(*allowed, diag);
          diag << "; set out_of_order_id on each aie.dma_bd of an "
                  "aiex.dma_configure_task_for (an aiex.npu.dma_memcpy_nd "
                  "always names 0)";
          diag.attachNote(alloc.getLoc()) << "the flow's shim allocation";
          return diag;
        }
        for (const Channel &channel : it->second) {
          auto [entry, inserted] =
              named.try_emplace({channel, id}, alloc, transfer);
          if (inserted || entry->second.first == alloc)
            continue;
          InFlightDiagnostic diag =
              transfer->emitOpError("sends packets naming receiving buffer "
                                    "descriptor ")
              << id << " on tile (" << std::get<0>(channel) << ","
              << std::get<1>(channel) << ") S2MM channel "
              << std::get<2>(channel) << ", which @"
              << entry->second.first.getSymName()
              << "'s packets also name there; each sender into an "
                 "out-of-order channel needs descriptors of its own";
          diag.attachNote(entry->second.second->getLoc())
              << "the other sender";
          return diag;
        }
      }
      return success();
    };
    WalkResult walked = device.walk([&](Operation *op) {
      if (auto copy = dyn_cast<AIEX::NpuDmaMemcpyNdOp>(op))
        return failed(check(op, copy.getMetadataAttr(), {0}))
                   ? WalkResult::interrupt()
                   : WalkResult::advance();
      auto task = dyn_cast<AIEX::DMAConfigureTaskForOp>(op);
      if (!task)
        return WalkResult::advance();
      SmallVector<int32_t> ids;
      task.walk([&](DMABDOp bd) {
        ids.push_back(bd.getOutOfOrderId().value_or(0));
      });
      return failed(check(op, task.getAllocAttr(), ids))
                 ? WalkResult::interrupt()
                 : WalkResult::advance();
    });
    return failure(walked.wasInterrupted());
  }

  /// Resolve BD tags after hardware ID assignment.
  LogicalResult resolveOutOfOrderTags(DeviceOp device) {
    DenseMap<int32_t, int> idOfTag;
    DenseMap<std::pair<Value, int32_t>, int> localIdOfTag;
    WalkResult receivers = device.walk([&](DMABDOp bd) {
      std::optional<uint32_t> id = bd.getBdId();
      if (std::optional<int32_t> tag = bd.getBdTag(); tag && id) {
        auto tile = bd->getParentOfType<TileElement>();
        if (tile)
          localIdOfTag[{tile.getTile(), *tag}] = *id;
        auto [it, inserted] = idOfTag.try_emplace(*tag, *id);
        if (!inserted && it->second != static_cast<int>(*id)) {
          bd.emitOpError("broadcast receiving buffers must have matching bd_id "
                         "values for bd_tag ")
              << *tag;
          return WalkResult::interrupt();
        }
      }
      bd.removeBdTagAttr();
      return WalkResult::advance();
    });
    if (receivers.wasInterrupted())
      return failure();
    for (auto alloc : device.getOps<ShimDMAAllocationOp>()) {
      DenseI32ArrayAttr tags = alloc.getOutOfOrderTagsAttr();
      if (!tags)
        continue;
      SmallVector<int32_t> ids;
      for (int32_t tag : tags.asArrayRef()) {
        auto it = idOfTag.find(tag);
        if (it == idOfTag.end())
          return alloc.emitOpError("sends out of order into a descriptor that "
                                   "no receiving tile holds");
        ids.push_back(it->second);
      }
      alloc.setOutOfOrderIdsAttr(
          DenseI32ArrayAttr::get(device.getContext(), ids));
      alloc.removeOutOfOrderTagsAttr();
    }
    WalkResult walked = device.walk([&](DMABDOp bd) {
      std::optional<int32_t> tag = bd.getOutOfOrderTag();
      if (!tag)
        return WalkResult::advance();
      auto it = idOfTag.find(*tag);
      if (it == idOfTag.end()) {
        bd.emitOpError("sends out of order into a descriptor that no "
                       "receiving tile holds");
        return WalkResult::interrupt();
      }
      bd.setOutOfOrderId(it->second);
      bd.removeOutOfOrderTagAttr();
      return WalkResult::advance();
    });
    if (walked.wasInterrupted())
      return failure();
    walked = device.walk([&](DmaPushQueueOp push) {
      std::optional<int32_t> tag = push.getBdTag();
      if (!tag)
        return WalkResult::advance();
      Value tile = push->getParentOfType<CoreOp>().getTile();
      auto it = localIdOfTag.find({tile, *tag});
      if (it == localIdOfTag.end()) {
        push.emitOpError("pushes a descriptor that this tile does not hold");
        return WalkResult::interrupt();
      }
      push.setBdId(it->second);
      push.removeBdTagAttr();
      return WalkResult::advance();
    });
    return failure(walked.wasInterrupted());
  }
};

std::unique_ptr<OperationPass<DeviceOp>>
AIE::createAIEAssignBufferDescriptorIDsPass() {
  return std::make_unique<AIEAssignBufferDescriptorIDsPass>();
}
