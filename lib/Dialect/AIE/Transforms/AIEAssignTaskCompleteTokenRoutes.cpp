//===- AIEAssignTaskCompleteTokenRoutes.cpp ---------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIE/Transforms/AIEPacketIdSpace.h"
#include "aie/Dialect/AIE/Transforms/AIEPasses.h"
#include "aie/Dialect/AIEX/AIEUtils.h"

#include <map>
#include <set>

namespace xilinx::AIE {
#define GEN_PASS_DEF_AIEASSIGNTASKCOMPLETETOKENROUTES
#include "aie/Dialect/AIE/Transforms/AIEPasses.h.inc"
} // namespace xilinx::AIE

using namespace mlir;
using namespace xilinx;
using namespace xilinx::AIE;

namespace {

// A tile's Control32 port, as (column, row, channel).
using Source = std::tuple<int, int, int>;

// Existing `Control32 -> Controller32` routes on the device, their matched
// packet ids (`matchedPacketIds`), and per-tile route sets. Non-token packet
// flows go into `otherIds`. An `aie.route` cannot name either port.
struct ExistingRoutes {
  std::set<Source> sources;
  std::set<int> ids;
  std::set<int> otherIds;
  // Per tile, the base ID and matched ids of each of its packet routes.
  std::map<TileID, SmallVector<std::pair<int, std::set<int>>>> tileRoutes;

  ExistingRoutes(DeviceOp device, int maxId) {
    auto tileOf = [](Value tile) -> std::optional<TileID> {
      if (auto op = dyn_cast_or_null<TileOp>(tile.getDefiningOp()))
        return op.getTileID();
      return std::nullopt;
    };
    for (auto flow : device.getOps<PacketFlowOp>()) {
      bool isToken =
          llvm::all_of(flow.getOps<PacketSourceOp>(),
                       [](PacketSourceOp source) {
                         return source.getBundle() == WireBundle::Control32;
                       }) &&
          llvm::all_of(flow.getOps<PacketDestOp>(), [](PacketDestOp dest) {
            return dest.getBundle() == WireBundle::Controller32;
          });
      SmallVector<int> flowIds = matchedPacketIds(flow, maxId);
      std::set<int> matched(flowIds.begin(), flowIds.end());
      if (!isToken) {
        otherIds.insert(matched.begin(), matched.end());
        continue;
      }
      ids.insert(matched.begin(), matched.end());
      for (auto source : flow.getOps<PacketSourceOp>())
        if (auto tile = tileOf(source.getTile())) {
          sources.insert({tile->col, tile->row, source.getChannel()});
          auto &routes = tileRoutes[*tile];
          if (llvm::none_of(routes, [&](const auto &route) {
                return route.first == flow.IDInt() && route.second == matched;
              }))
            routes.push_back({flow.IDInt(), matched});
        }
    }
    for (auto flow : device.getOps<FlowOp>())
      if (auto tile = tileOf(flow.getSource());
          tile && flow.getDestBundle() == WireBundle::Controller32 &&
          flow.getSourceBundle() == WireBundle::Control32)
        sources.insert({tile->col, tile->row, flow.getSourceChannel()});
    // An imported control overlay routes Control32 ports to the controller.
    AIEDialect::IsCtrlPktOverlayAttrHelper overlay(device.getContext());
    for (auto sb : device.getOps<SwitchboxOp>()) {
      TileID tile{sb.colIndex(), sb.rowIndex()};
      for (auto rules : sb.getOps<PacketRulesOp>()) {
        if (rules.sourcePort().bundle != WireBundle::Control32)
          continue;
        for (auto rule : rules.getOps<PacketRuleOp>()) {
          if (!overlay.isAttrPresent(rule))
            continue;
          sources.insert({tile.col, tile.row, rules.sourcePort().channel});
          std::set<int> matched;
          for (int id = 0; id <= maxId; ++id)
            if ((id & rule.maskInt()) == rule.valueInt())
              matched.insert(id);
          ids.insert(matched.begin(), matched.end());
          auto &routes = tileRoutes[tile];
          if (llvm::none_of(routes, [&](const auto &route) {
                return route.first == rule.valueInt() &&
                       route.second == matched;
              }))
            routes.push_back({rule.valueInt(), matched});
        }
      }
    }
  }

  bool routed(TileID tile, int channel) const {
    return sources.count({tile.col, tile.row, channel});
  }

  // The base ID and matched ids of each of the tile's packet routes to a
  // controller.
  ArrayRef<std::pair<int, std::set<int>>> routesOf(TileID tile) const {
    auto it = tileRoutes.find(tile);
    if (it == tileRoutes.end())
      return {};
    return it->second;
  }
};

struct AIEAssignTaskCompleteTokenRoutesPass
    : xilinx::AIE::impl::AIEAssignTaskCompleteTokenRoutesBase<
          AIEAssignTaskCompleteTokenRoutesPass> {
  void runOnOperation() override {
    DeviceOp device = getOperation();
    const AIETargetModel &model = device.getTargetModel();
    if (!isa<AIE4TargetModel>(model) ||
        AIEDialect::IsCtrlPktOverlayAttrHelper(device.getContext())
            .isAttrPresent(device))
      return;
    std::set<TileID> tiles;
    AIEX::forEachTokenIssuingTile(device,
                                  [&](TileID tile) { tiles.insert(tile); });
    // aiecc materializes BD chains after this pass, so a chain started with a
    // token still names its tile here.
    device.walk([&](AIEX::DMAStartBdChainOp start) {
      if (start.getIssueToken())
        if (auto tile =
                dyn_cast_or_null<TileOp>(start.getTile().getDefiningOp()))
          tiles.insert(tile.getTileID());
    });
    if (tiles.empty())
      return;

    ExistingRoutes existing(device, model.getMaxPacketId());
    // Tokens to the one controller may share a packet id, but no other flow
    // may use it.
    PacketIdSpace space(device);
    std::set<int> tokenIds = existing.ids;
    auto isFree = [&](int id) {
      return !existing.otherIds.count(id) &&
             (tokenIds.count(id) || !space.isTaken(id));
    };
    // A configuration overlay reserves each tile's controller id for that
    // tile's control traffic, which includes its tokens.
    auto isFreeForOwnTokens = [&](int id) {
      return !existing.otherIds.count(id) &&
             (tokenIds.count(id) || !space.isHeld(id));
    };
    // The id given in place of a preferred one another flow holds.
    DenseMap<int, int> replaced;
    DenseMap<TileID, int> preferred = model.getTileToControllerIdMap(true);

    MLIRContext *ctx = device.getContext();
    OpBuilder builder(ctx);
    for (TileID id : tiles) {
      // A tile with two control-packet handlers splits its DMA channels
      // between them, and sends each channel's tokens from its handler's port.
      int channels = model.getNumSourceSwitchboxConnections(
          id.col, id.row, WireBundle::Control32);
      SmallVector<int> unrouted;
      for (int channel = 0; channel < channels; ++channel)
        if (!existing.routed(id, channel))
          unrouted.push_back(channel);

      TileOp tile = TileOp::getOrCreate(builder, device, id.col, id.row);
      // A tile's tokens carry its controller_id, so each of its packet routes
      // to the controller must match that id.
      auto routes = existing.routesOf(id);
      std::set<int> accepted;
      if (!routes.empty()) {
        accepted = routes.front().second;
        for (const auto &route : routes.drop_front())
          for (auto it = accepted.begin(); it != accepted.end();)
            it = route.second.count(*it) ? std::next(it) : accepted.erase(it);
        if (accepted.empty()) {
          tile.emitOpError("routes its Control32 ports to a controller with "
                           "different packet ids ")
              << routes[0].first << " and " << routes[1].first;
          return signalPassFailure();
        }
      }
      int pktId;
      auto info = tile->getAttrOfType<PacketInfoAttr>("controller_id");
      if (info && info.isAssigned()) {
        // The design's id is what the tile's DMA channels are given: it cannot
        // be renumbered here.
        pktId = info.assignedId();
        if (!routes.empty() && !accepted.count(pktId)) {
          tile.emitOpError("has controller_id ")
              << pktId << ", but routes its Control32 ports to a controller "
              << "with packet id " << routes.front().first;
          return signalPassFailure();
        }
        if (!isFreeForOwnTokens(pktId)) {
          tile.emitOpError("has controller_id ")
              << pktId
              << ", which another packet flow uses: its task-complete tokens "
                 "would follow that flow";
          return signalPassFailure();
        }
      } else if (!routes.empty()) {
        // The route's own ID where every route matches it, otherwise the
        // lowest id they all match.
        pktId = accepted.count(routes.front().first) ? routes.front().first
                                                     : *accepted.begin();
        if (!isFree(pktId)) {
          tile.emitOpError("routes its Control32 ports to a controller with "
                           "packet id ")
              << pktId
              << ", which another packet flow uses: its task-complete tokens "
                 "would follow that flow";
          return signalPassFailure();
        }
        tile->setAttr("controller_id", PacketInfoAttr::get(ctx, 0, pktId));
      } else {
        pktId = preferred[id];
        if (!isFreeForOwnTokens(pktId)) {
          auto it = replaced.find(pktId);
          if (it == replaced.end()) {
            std::optional<int> free = space.takeLowestFrom(0);
            // Tokens may share an id.
            if (!free)
              for (int tokenId : tokenIds)
                if (isFree(tokenId)) {
                  free = tokenId;
                  break;
                }
            if (!free) {
              tile.emitOpError("has no free packet id for its task-complete "
                               "tokens");
              return signalPassFailure();
            }
            it = replaced.try_emplace(pktId, *free).first;
          }
          pktId = it->second;
        }
        tile->setAttr("controller_id", PacketInfoAttr::get(ctx, 0, pktId));
      }
      space.take(pktId);
      tokenIds.insert(pktId);

      // The runtime sequence runs on the partition's first microcontroller,
      // which receives on Controller32:0 of the shim tile in column 0.
      TileOp controller = TileOp::getOrCreate(builder, device, 0, 0);

      for (int channel : unrouted) {
        builder.setInsertionPoint(device.getBody()->getTerminator());
        auto flow = PacketFlowOp::create(builder, tile.getLoc(), pktId, nullptr,
                                         nullptr);
        OpBuilder::InsertionGuard guard(builder);
        builder.createBlock(&flow.getPorts());
        PacketSourceOp::create(builder, tile.getLoc(), tile,
                               WireBundle::Control32, channel);
        PacketDestOp::create(builder, tile.getLoc(), controller,
                             WireBundle::Controller32, 0);
        EndOp::create(builder, tile.getLoc());
      }
    }
  }
};

} // namespace

std::unique_ptr<OperationPass<DeviceOp>>
AIE::createAIEAssignTaskCompleteTokenRoutesPass() {
  return std::make_unique<AIEAssignTaskCompleteTokenRoutesPass>();
}
