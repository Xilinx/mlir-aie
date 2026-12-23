//===- AIEGenerateColumnControlOverlay.cpp ----------------------*- C++ -*-===//
//
// Copyright (C) 2024 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIE/Transforms/AIEPacketIdSpace.h"
#include "aie/Dialect/AIE/Transforms/AIEPasses.h"
#include "aie/Dialect/AIE/Transforms/AIEPathFinder.h"
#include "aie/Dialect/AIE/Transforms/AIEShimSharing.h"
#include "aie/Dialect/AIEX/AIEUtils.h"
#include "aie/Dialect/AIEX/IR/AIEXDialect.h"

#include "mlir/IR/Attributes.h"
#include "mlir/Pass/PassManager.h"

#include "llvm/ADT/SmallSet.h"

#include <map>
#include <optional>
#include <set>
#include <tuple>

namespace xilinx::AIE {
#define GEN_PASS_DEF_AIEGENERATECOLUMNCONTROLOVERLAY
#define GEN_PASS_DEF_AIEASSIGNTILECTRLIDS
#include "aie/Dialect/AIE/Transforms/AIEPasses.h.inc"
} // namespace xilinx::AIE

#define DEBUG_TYPE "aie-generate-column-control-overlay"

using namespace mlir;
using namespace xilinx;
using namespace xilinx::AIE;

static std::string getCtrlPktAllocName(int col, int chan) {
  return "ctrlpkt_col" + std::to_string(col) + "_mm2s_chan" +
         std::to_string(chan);
}

// An AIE4 TileControl takes the control packet without its stream header.
static bool overlayKeepsHeader(const AIETargetModel &model, Port dest) {
  return !isa<AIE4TargetModel>(model) || dest.bundle != WireBundle::TileControl;
}

struct AIEAssignTileCtrlIDsPass
    : xilinx::AIE::impl::AIEAssignTileCtrlIDsBase<AIEAssignTileCtrlIDsPass> {
  void runOnOperation() override {
    DeviceOp device = getOperation();
    const auto &targetModel = device.getTargetModel();

    if (!targetModel.hasProperty(AIETargetModel::SupportsControlPackets))
      return;

    if (!clColumnWiseUniqueIDs && targetModel.rows() > 6) {
      device.emitOpError("has ")
          << targetModel.rows()
          << " rows, more than the 6 that globally unique controller IDs "
             "cover; use column-wise-unique-ids=true";
      return signalPassFailure();
    }
    auto tileIDMap =
        targetModel.getTileToControllerIdMap(clColumnWiseUniqueIDs);
    for (auto tile : device.getOps<TileOp>()) {
      if (!tile->hasAttr("controller_id"))
        tile->setAttr("controller_id",
                      PacketInfoAttr::get(tile.getContext(), 0,
                                          tileIDMap[tile.getTileID()]));
    }
  }
};

struct AIEGenerateColumnControlOverlayPass
    : xilinx::AIE::impl::AIEGenerateColumnControlOverlayBase<
          AIEGenerateColumnControlOverlayPass> {
  using Base::Base;
  DenseMap<std::pair<int, int>, unsigned> packetDemand;
  DenseMap<int, llvm::SmallSet<int, 2>> fixedCircuits;

  void runOnOperation() override {
    llvm::MapVector<AIEDevice, SmallVector<DeviceOp>> groups;
    for (DeviceOp device : getOperation().getOps<DeviceOp>())
      if (getsColumnControlOverlay(device, configuration))
        groups[device.getDevice()].push_back(device);
    for (auto &[target, users] : groups)
      if (failed(generate(users)))
        return signalPassFailure();
  }

  LogicalResult generate(ArrayRef<DeviceOp> users) {
    ModuleOp module = getOperation();
    AIEDialect::IsCtrlPktOverlayAttrHelper marker(&getContext());
    DeviceOp first = users.front();
    auto target = first.getDevice();
    auto tokenTiles = collectTokenIssuingTiles(users);
    std::set<int> columns;
    if (configuration)
      for (DeviceOp device : users)
        for (TileOp tile : device.getOps<TileOp>())
          columns.insert(tile.colIndex());
    for (TileID tile : tokenTiles)
      columns.insert(tile.col);
    if (configuration) {
      for (DeviceOp device : users)
        device.walk([&](AIEX::NpuControlPacketOp packet) {
          columns.insert(packet.getColumnFromAddr());
        });
      columns.insert(coverColumns.begin(), coverColumns.end());
      collectShimMM2SUses(users);
    }
    SymbolTable symbols(module);
    OpBuilder builder(module.getContext());
    builder.setInsertionPointToEnd(module.getBody());
    DeviceOp overlay =
        DeviceOp::create(builder, module.getLoc(), target,
                         builder.getStringAttr("ctrl_pkt_overlay"), nullptr);
    symbols.insert(overlay);
    overlay.getRegion().emplaceBlock();
    builder.setInsertionPointToEnd(overlay.getBody());
    EndOp::create(builder, overlay.getLoc());
    marker.setAttr(overlay, builder.getUnitAttr());
    builder.setInsertionPointToStart(overlay.getBody());
    for (DeviceOp device : users)
      for (TileOp tile : device.getOps<TileOp>()) {
        TileOp dest = TileOp::getOrCreate(builder, overlay, tile.colIndex(),
                                          tile.rowIndex());
        if (auto id = tile->getAttr("controller_id")) {
          if (auto other = dest->getAttr("controller_id");
              other && other != id) {
            tile.emitOpError(
                "has a different controller ID in another configuration");
            return failure();
          }
          dest->setAttr("controller_id", id);
        }
      }
    const auto &model = overlay.getTargetModel();
    // AIE4 uses a separate ControlMM2S DMA. Its task-complete tokens
    // return over the Control32 ports.
    bool aie4 = isa<AIE4TargetModel>(model);
    auto ids = model.getTileToControllerIdMap(true);
    auto flow = [&](TileOp source, Port src, TileOp dest, Port dst,
                    TileOp controller) {
      builder.setInsertionPoint(overlay.getBody()->getTerminator());
      int id = ids[controller.getTileID()];
      if (auto attr =
              controller->getAttrOfType<PacketInfoAttr>("controller_id"))
        id = attr.assignedId();
      auto packet = PacketFlowOp::create(
          builder, controller.getLoc(), id,
          builder.getBoolAttr(overlayKeepsHeader(model, dst)),
          builder.getBoolAttr(true));
      OpBuilder::InsertionGuard guard(builder);
      builder.createBlock(&packet.getPorts());
      PacketSourceOp::create(builder, packet.getLoc(), source, src.bundle,
                             src.channel);
      PacketDestOp::create(builder, packet.getLoc(), dest, dst.bundle,
                           dst.channel);
      EndOp::create(builder, packet.getLoc());
    };
    // Each column's control channel, as the shim's switchbox source port.
    std::map<int, Port> controlPort;
    for (int col : columns) {
      if (col < 0 || col >= model.columns()) {
        overlay.emitOpError("control coverage column is outside the target");
        return failure();
      }
      builder.setInsertionPointToStart(overlay.getBody());
      TileOp shim = TileOp::getOrCreate(builder, overlay, col, 0);
      if (!aie4) {
        flow(shim, {WireBundle::TileControl, 0}, shim, {WireBundle::South, 0},
             shim);
        for (TileID tile : tokenTiles)
          if (tile.col == col && tile.row != 0) {
            builder.setInsertionPointToStart(overlay.getBody());
            TileOp source =
                TileOp::getOrCreate(builder, overlay, col, tile.row);
            flow(source, {WireBundle::TileControl, 0}, shim,
                 {WireBundle::South, 0}, source);
          }
      }
      if (!configuration)
        continue;
      WireBundle bundle = aie4 ? WireBundle::DMAControl : WireBundle::DMA;
      DMAChannelDir direction =
          aie4 ? DMAChannelDir::ControlMM2S : DMAChannelDir::MM2S;
      int channel = -1;
      unsigned best = std::numeric_limits<unsigned>::max();
      int count = adaptive ? model.getNumDMAChannels(col, 0, direction) : 1;
      for (int ch = 0; ch < count; ++ch)
        if (!fixedCircuits.lookup(col).contains(ch) &&
            packetDemand.lookup({col, ch}) < best) {
          channel = ch;
          best = packetDemand.lookup({col, ch});
        }
      if (channel < 0) {
        overlay.emitOpError("failed to generate control overlay: no available "
                            "shim ")
            << stringifyDMAChannelDir(direction) << " channel in column "
            << col;
        return failure();
      }
      controlPort[col] = {bundle, channel};
      builder.setInsertionPoint(overlay.getBody()->getTerminator());
      auto alloc = ShimDMAAllocationOp::create(
          builder, shim.getLoc(), getCtrlPktAllocName(col, channel), shim,
          direction, channel, false, nullptr, nullptr);
      marker.setAttr(alloc, builder.getUnitAttr());
      // A control-packet reload configures the shim through its own
      // TileControl too, so the shim is a destination on every target.
      for (int row = 0; row < model.rows(); ++row) {
        builder.setInsertionPointToStart(overlay.getBody());
        TileOp dest = TileOp::getOrCreate(builder, overlay, col, row);
        flow(shim, {bundle, channel}, dest, {WireBundle::TileControl, 0}, dest);
      }
    }
    if (configuration && multicastSpan &&
        failed(addMulticasts(builder, overlay, users, controlPort)))
      return failure();
    // A control-packet reload waits for its control DMA's tokens before the
    // application, which would route them, is configured.
    std::set<TileID> tokenSources;
    if (configuration && aie4) {
      if (failed(addTokenRoutes(builder, overlay, users, columns, tokenTiles,
                                ids, tokenSources)))
        return failure();
      if (failed(verifyUnicastIds(overlay, users, ids)))
        return failure();
    }
    for (DeviceOp device : users) {
      device.setOverlayAttr(FlatSymbolRefAttr::get(overlay.getSymNameAttr()));
      if (configuration)
        AIEDialect::ReserveControllerPacketIdsAttrHelper(&getContext())
            .setAttr(device, builder.getUnitAttr());
    }
    if (!configuration)
      return success();
    std::vector<std::pair<TileID, Port>> avoided;
    if (adaptive && failed(applicationPorts(module, avoided)))
      return failure();
    // Detours around the application can fill a control channel's slave port
    // with rules, leaving none for a data flow that shares the channel. Such
    // an overlay routes again without the detours.
    auto routeOverlay = [&]() -> LogicalResult {
      OwningOpRef<Operation *> unrouted;
      if (!avoided.empty())
        unrouted = overlay->clone();
      if (failed(route(overlay, avoided)))
        return failure();
      if (unrouted && !controlChannelsHaveRuleSlots(overlay)) {
        overlay.getRegion().takeBody(unrouted.get()->getRegion(0));
        if (failed(route(overlay, {})))
          return failure();
      }
      return success();
    };
    // On AIE4 the token pass routes the tokens of every shim tile in the
    // application, including the shims the overlay's routes pass through,
    // which import adds. Their port to the controller is the overlay's, so the
    // overlay routes their tokens too, and routes again until it passes
    // through no other shim.
    while (true) {
      OwningOpRef<Operation *> unrouted;
      if (aie4)
        unrouted = overlay->clone();
      if (failed(routeOverlay()))
        return failure();
      if (!aie4)
        break;
      std::set<TileID> transit;
      for (TileOp tile : overlay.getOps<TileOp>())
        if (tile.isShimNOCorPLTile() && !tokenSources.count(tile.getTileID()))
          transit.insert(tile.getTileID());
      if (transit.empty())
        break;
      overlay.getRegion().takeBody(unrouted.get()->getRegion(0));
      addTokenFlows(builder, overlay, transit, ids);
      tokenSources.insert(transit.begin(), transit.end());
    }
    // Reprogramming another master set of an active arbiter can stall control
    // packets.
    for (auto box : overlay.getOps<SwitchboxOp>()) {
      auto amsels = llvm::to_vector(box.getConnections().getOps<AMSelOp>());
      std::set<std::pair<int, int>> slots;
      for (auto amsel : amsels)
        slots.emplace(amsel.arbiterIndex(), amsel.getMselValue());
      builder.setInsertionPoint(box.getConnections().front().getTerminator());
      for (auto amsel : amsels)
        for (unsigned msel = 0; msel < model.getNumMselsPerArbiter(); ++msel)
          if (slots.emplace(amsel.arbiterIndex(), msel).second)
            AMSelOp::create(builder, amsel.getLoc(), amsel.arbiterIndex(),
                            msel);
    }
    overlay.walk([&](Operation *op) {
      op->removeAttr("aie.priority_route");
      if (!isa<DeviceOp, EndOp, PacketRulesOp>(op))
        marker.setAttr(op, builder.getUnitAttr());
    });
    return success();
  }

  LogicalResult route(DeviceOp overlay,
                      ArrayRef<std::pair<TileID, Port>> avoided) {
    OpPassManager routing(DeviceOp::getOperationName());
    routing.addPass(createAIEAssignTileCtrlIDsPass());
    routing.addPass(createAIEPathfinderPass({}, avoided));
    return runPipeline(routing, overlay);
  }

  // Whether the slave port by which each control channel enters its
  // switchbox has a packet rule slot left.
  static bool controlChannelsHaveRuleSlots(DeviceOp overlay) {
    unsigned slots = overlay.getTargetModel().getNumSlaveSlots();
    std::map<TileID, SwitchboxOp> boxes;
    for (auto box : overlay.getOps<SwitchboxOp>())
      boxes[box.getTileOp().getTileID()] = box;
    std::map<std::pair<TileID, int>, Port> entries;
    for (auto mux : overlay.getOps<ShimMuxOp>())
      for (auto connect : mux.getConnections().getOps<ConnectOp>())
        if (connect.getSourceBundle() == WireBundle::DMA)
          entries[{mux.getTileOp().getTileID(), connect.sourceIndex()}] = {
              WireBundle::South, connect.destIndex()};
    for (auto alloc : overlay.getOps<ShimDMAAllocationOp>()) {
      TileID tile = alloc.getTileOp().getTileID();
      auto entry = entries.find({tile, (int)alloc.getChannelIndex()});
      auto box = boxes.find(tile);
      if (entry == entries.end() || box == boxes.end())
        continue;
      for (auto rules : box->second.getConnections().getOps<PacketRulesOp>())
        if (rules.sourcePort() == entry->second &&
            llvm::range_size(rules.getRules().getOps<PacketRuleOp>()) >= slots)
          return false;
    }
    return true;
  }

  // See the pass description's multicast-span. Every group shares one id: the
  // router keeps two trees on one id apart unless they reach the same tiles,
  // as it does the controllers' ids, which repeat in every column.
  LogicalResult addMulticasts(OpBuilder &builder, DeviceOp overlay,
                              ArrayRef<DeviceOp> users,
                              const std::map<int, Port> &controlPort) {
    std::set<TileID> cores;
    for (DeviceOp device : users)
      for (CoreOp core : device.getOps<CoreOp>())
        cores.insert(core.getTileOp().getTileID());
    if (cores.empty())
      return success();
    int base = cores.begin()->col;
    std::map<int, SmallVector<TileID>> groups;
    for (TileID t : cores)
      groups[(t.col - base) / static_cast<int>(multicastSpan)].push_back(t);
    for (auto it = groups.begin(); it != groups.end();)
      it = it->second.size() < 2 ? groups.erase(it) : std::next(it);
    if (groups.empty())
      return success();

    SmallVector<PacketIdSpace> spaces;
    for (DeviceOp device : users)
      spaces.emplace_back(device, /*reserveControllerIds=*/true);
    // The router folds the ids headed for one arbiter into mask/value rules,
    // so the highest free id, among the controllers' where one is free, keeps
    // those masks narrow.
    int id = overlay.getTargetModel().getMaxPacketId();
    for (; id >= 0; --id)
      if (llvm::none_of(spaces, [&](const PacketIdSpace &space) {
            return space.isTaken(id);
          }))
        break;
    if (id < 0)
      return success();

    MLIRContext *ctx = overlay.getContext();
    SmallVector<Attribute> record;
    for (auto &[g, members] : groups) {
      int srcCol = members.front().col;
      auto source = controlPort.find(srcCol);
      if (source == controlPort.end())
        return overlay.emitOpError("has no control channel in column ")
               << srcCol << " for a control multicast";

      builder.setInsertionPointToStart(overlay.getBody());
      TileOp shim = TileOp::getOrCreate(builder, overlay, srcCol, 0);
      SmallVector<TileOp> tiles;
      SmallVector<Attribute> listed;
      for (TileID t : members) {
        tiles.push_back(TileOp::getOrCreate(builder, overlay, t.col, t.row));
        listed.push_back(TileAttr::get(ctx, t.col, t.row));
      }
      builder.setInsertionPoint(overlay.getBody()->getTerminator());
      Port dest{WireBundle::TileControl, 0};
      auto flow = PacketFlowOp::create(builder, shim.getLoc(), id,
                                       builder.getBoolAttr(overlayKeepsHeader(
                                           overlay.getTargetModel(), dest)),
                                       builder.getBoolAttr(true));
      OpBuilder::InsertionGuard guard(builder);
      builder.createBlock(&flow.getPorts());
      PacketSourceOp::create(builder, flow.getLoc(), shim,
                             source->second.bundle, source->second.channel);
      for (TileOp t : tiles)
        PacketDestOp::create(builder, flow.getLoc(), t, dest.bundle,
                             dest.channel);
      EndOp::create(builder, flow.getLoc());
      record.push_back(DictionaryAttr::get(
          ctx,
          {builder.getNamedAttr(
               "allocation",
               FlatSymbolRefAttr::get(
                   ctx, getCtrlPktAllocName(srcCol, source->second.channel))),
           builder.getNamedAttr("packet_id", builder.getI32IntegerAttr(id)),
           builder.getNamedAttr("tiles", ArrayAttr::get(ctx, listed))}));
    }
    AIEDialect::CtrlPktMulticastAttrHelper(ctx).setAttr(
        overlay, ArrayAttr::get(ctx, record));
    return success();
  }

  void collectShimMM2SUses(ArrayRef<DeviceOp> devices) {
    packetDemand.clear();
    fixedCircuits.clear();
    for (DeviceOp device : devices) {
      if (isa<AIE4TargetModel>(device.getTargetModel())) {
        // A resident DMA would overwrite the channel carrying the reload.
        // Choose one free in every configuration, independently of data DMA.
        // A design can also route a control channel without starting it
        // statically. Its source port must remain available after import.
        auto reservePort = [&](Value tile, Port port) {
          if (port.bundle == WireBundle::DMAControl)
            if (auto col = cast<TileLike>(tile.getDefiningOp()).tryGetCol())
              fixedCircuits[*col].insert(port.channel);
        };
        for (auto flow : device.getOps<FlowOp>())
          reservePort(flow.getSource(),
                      {flow.getSourceBundle(), flow.getSourceChannel()});
        for (auto flow : device.getOps<PacketFlowOp>())
          for (auto src : flow.getOps<PacketSourceOp>())
            reservePort(src.getTile(), src.port());
        for (auto box : device.getOps<SwitchboxOp>()) {
          for (auto conn : box.getOps<ConnectOp>())
            reservePort(box.getTile(), conn.sourcePort());
          for (auto rules : box.getOps<PacketRulesOp>())
            reservePort(box.getTile(), rules.sourcePort());
        }
        for (auto dma : device.getOps<ShimDMAOp>()) {
          auto reserve = [&](auto op) {
            if (op.getChannelDir() == DMAChannelDir::ControlMM2S)
              fixedCircuits[dma.getTileID().col].insert(op.getChannelIndex());
          };
          dma.walk([&](DMAStartOp start) {
            // Symbolic starts have no index until endpoint allocation,
            // which also diagnoses incompatible DMA directions.
            if (!start.getEndpoint())
              reserve(start);
          });
          dma.walk([&](DMAOp task) { reserve(task); });
        }
        continue;
      }
      ShimMM2SUses uses = shimMM2SUses(device, packetSwitched);
      for (auto &[tile, channels] : uses.circuits)
        if (std::optional<int> col = cast<TileLike>(tile).tryGetCol())
          fixedCircuits[*col].insert(channels.begin(), channels.end());
      for (auto &[at, ends] : uses.packetEnds)
        if (std::optional<int> col = cast<TileLike>(at.first).tryGetCol())
          packetDemand[{*col, at.second}] += ends.size();
      for (auto &[at, flows] : uses.packetFlows)
        if (std::optional<int> col = cast<TileLike>(at.first).tryGetCol())
          packetDemand[{*col, at.second}] += flows;
    }
  }

  // The controller ID of `tile`: its controller_id, or the target's.
  static int controllerId(TileOp tile, const DenseMap<TileID, int> &ids) {
    if (auto attr = tile->getAttrOfType<PacketInfoAttr>("controller_id"))
      return attr.assignedId();
    return ids.lookup(tile.getTileID());
  }

  // Routes each Control32 port of `sources` to Controller32:0 of column 0's
  // shim, under the tile's controller ID.
  static void addTokenFlows(OpBuilder &builder, DeviceOp overlay,
                            const std::set<TileID> &sources,
                            const DenseMap<TileID, int> &ids) {
    const auto &model = overlay.getTargetModel();
    builder.setInsertionPointToStart(overlay.getBody());
    TileOp controller = TileOp::getOrCreate(builder, overlay, 0, 0);
    for (TileID source : sources) {
      builder.setInsertionPointToStart(overlay.getBody());
      TileOp tile =
          TileOp::getOrCreate(builder, overlay, source.col, source.row);
      int id = controllerId(tile, ids);
      int channels = model.getNumSourceSwitchboxConnections(
          source.col, source.row, WireBundle::Control32);
      for (int channel = 0; channel < channels; ++channel) {
        builder.setInsertionPoint(overlay.getBody()->getTerminator());
        auto packet = PacketFlowOp::create(builder, tile.getLoc(), id, nullptr,
                                           builder.getBoolAttr(true));
        OpBuilder::InsertionGuard guard(builder);
        builder.createBlock(&packet.getPorts());
        PacketSourceOp::create(builder, packet.getLoc(), tile,
                               WireBundle::Control32, channel);
        PacketDestOp::create(builder, packet.getLoc(), controller,
                             WireBundle::Controller32, 0);
        EndOp::create(builder, packet.getLoc());
      }
    }
  }

  // The overlay routes first, regardless of the application's priority hint.
  // It may erase a flow only if it preserves the entire match set and the
  // effective header policy. It cannot preserve explicit waypoints.
  static LogicalResult checkTokenReplacement(PacketFlowOp flow,
                                             PacketSourceOp source,
                                             const AIETargetModel &model) {
    TileID tile = cast<TileOp>(source.getTile().getDefiningOp()).getTileID();
    int channels = model.getNumSourceSwitchboxConnections(
        tile.col, tile.row, WireBundle::Control32);
    if (source.channelIndex() < 0 || source.channelIndex() >= channels)
      return source.emitOpError("the control overlay has no Control32 port ")
             << source.channelIndex() << " on tile (" << tile.col << ", "
             << tile.row << ")";
    if (!flow.getVias().empty())
      return flow.emitOpError("the control overlay cannot preserve explicit "
                              "token route waypoints");
    if (matchedPacketIds(flow, model.getMaxPacketId()).size() != 1)
      return flow.emitOpError("the control overlay cannot replace a token "
                              "route matching multiple packet IDs");
    if (!keepsPktHeader({0, 0}, {WireBundle::Controller32, 0},
                        flow.getKeepPktHeader()))
      return flow.emitOpError("the control overlay keeps token packet headers "
                              "at Controller32:0");
    return success();
  }

  // The overlay owns Controller32:0 of column 0's shim, the uC that runs the
  // runtime sequence, so it routes every token there itself: from the covered
  // shims, column 0's shim and every token-issuing tile, which it puts in
  // `sources`. Applications keep no copy, and any other route from those ports
  // would contend with it.
  LogicalResult addTokenRoutes(OpBuilder &builder, DeviceOp overlay,
                               ArrayRef<DeviceOp> users,
                               const std::set<int> &columns,
                               const llvm::SmallSet<TileID, 4> &tokenTiles,
                               const DenseMap<TileID, int> &ids,
                               std::set<TileID> &sources) {
    sources.insert({0, 0});
    for (int col : columns)
      sources.insert({col, 0});
    sources.insert(tokenTiles.begin(), tokenTiles.end());
    // Not yet materialized BD chains, and tiles the application already
    // routes to a controller, issue tokens too.
    for (DeviceOp device : users) {
      device.walk([&](AIEX::DMAStartBdChainOp start) {
        if (start.getIssueToken())
          if (auto tile =
                  dyn_cast_or_null<TileOp>(start.getTile().getDefiningOp()))
            sources.insert(tile.getTileID());
      });
      for (PacketFlowOp flow : device.getOps<PacketFlowOp>())
        if (llvm::any_of(flow.getOps<PacketDestOp>(), [](PacketDestOp dest) {
              return dest.getBundle() == WireBundle::Controller32;
            }))
          for (PacketSourceOp source : flow.getOps<PacketSourceOp>())
            if (source.getBundle() == WireBundle::Control32)
              sources.insert(
                  cast<TileOp>(source.getTile().getDefiningOp()).getTileID());
    }

    addTokenFlows(builder, overlay, sources, ids);

    auto tileOf = [](Value v) {
      return cast<TileOp>(v.getDefiningOp()).getTileID();
    };
    auto contends = [&](Operation *route) {
      return route->emitOpError(
          "routes completion tokens from a Control32 port the control overlay "
          "routes, other than as the overlay does");
    };
    for (DeviceOp device : users) {
      for (FlowOp flow : device.getOps<FlowOp>())
        if (flow.getSourceBundle() == WireBundle::Control32 &&
            sources.count(tileOf(flow.getSource())))
          return contends(flow);
      for (PacketFlowOp flow :
           llvm::make_early_inc_range(device.getOps<PacketFlowOp>())) {
        auto sourceOps = llvm::to_vector(flow.getOps<PacketSourceOp>());
        if (llvm::none_of(sourceOps, [&](PacketSourceOp source) {
              return source.getBundle() == WireBundle::Control32 &&
                     sources.count(tileOf(source.getTile()));
            }))
          continue;
        auto dests = llvm::to_vector(flow.getOps<PacketDestOp>());
        bool carried = sourceOps.size() == 1 && dests.size() == 1 &&
                       sourceOps[0].getBundle() == WireBundle::Control32 &&
                       dests[0].getBundle() == WireBundle::Controller32 &&
                       tileOf(dests[0].getTile()) == TileID{0, 0} &&
                       dests[0].channelIndex() == 0 &&
                       flow.IDInt() ==
                           controllerId(TileOp::getOrCreate(
                                            builder, overlay,
                                            tileOf(sourceOps[0].getTile()).col,
                                            tileOf(sourceOps[0].getTile()).row),
                                        ids);
        if (!carried)
          return contends(flow);
        if (failed(checkTokenReplacement(flow, sourceOps.front(),
                                         overlay.getTargetModel())))
          return failure();
        flow.erase();
      }
    }
    return success();
  }

  // The overlay routes each tile's control packets by its controller ID, so
  // two destinations in a column with one ID would both apply one packet.
  static LogicalResult verifyUnicastIds(DeviceOp overlay,
                                        ArrayRef<DeviceOp> users,
                                        const DenseMap<TileID, int> &ids) {
    std::set<TileID> dests;
    for (auto flow : overlay.getOps<PacketFlowOp>())
      for (auto dest : flow.getOps<PacketDestOp>())
        if (dest.getBundle() == WireBundle::TileControl)
          dests.insert(
              cast<TileOp>(dest.getTile().getDefiningOp()).getTileID());
    // Only the overlay has the IDs resolved across all configurations. An
    // application may omit an ID that another configuration supplies.
    DenseMap<TileID, TileOp> resolved, locations;
    for (TileOp tile : overlay.getOps<TileOp>())
      resolved[tile.getTileID()] = tile;
    for (DeviceOp device : users)
      for (TileOp tile : device.getOps<TileOp>())
        if (tile->hasAttr("controller_id"))
          locations[tile.getTileID()] = tile;
    std::map<std::pair<int, int>, TileID> owners;
    for (TileID dest : dests) {
      TileOp tile = resolved.lookup(dest);
      int id = controllerId(tile, ids);
      auto [it, inserted] = owners.try_emplace({dest.col, id}, dest);
      if (!inserted) {
        if (TileOp source = locations.lookup(dest))
          tile = source;
        return tile.emitOpError("has controller ID ")
               << id << ", as tile (" << it->second.col << ", "
               << it->second.row
               << ") in its column does: the control overlay would deliver "
                  "each one's control packets to both";
      }
    }
    return success();
  }

  static llvm::SmallSet<AIE::TileID, 4>
  collectTokenIssuingTiles(ArrayRef<DeviceOp> devices) {
    llvm::SmallSet<AIE::TileID, 4> tiles;
    for (DeviceOp device : devices)
      AIEX::forEachTokenIssuingTile(
          device, [&](AIE::TileID tile) { tiles.insert(tile); });
    return tiles;
  }

  LogicalResult
  applicationPorts(ModuleOp module,
                   std::vector<std::pair<TileID, Port>> &avoided) {
    OwningOpRef<ModuleOp> trial = cast<ModuleOp>(module->clone());
    for (DeviceOp device :
         llvm::make_early_inc_range(trial->getOps<DeviceOp>())) {
      if (device->hasAttr("aie.is_ctrl_pkt_overlay"))
        device.erase();
      else
        device.removeOverlayAttr();
    }
    PassManager pm(&getContext());
    auto &dpm = pm.nest<DeviceOp>();
    dpm.addPass(createAIEAssignPacketIdsPass());
    dpm.addPass(createAIEObjectFifoAllocatePass());
    dpm.addPass(createAIEObjectFifoLowerDMAsPass());
    if (failed(pm.run(*trial))) {
      module.emitError("failed to analyze application resources for adaptive "
                       "control overlay");
      return failure();
    }
    std::set<std::pair<TileID, Port>> ports;
    for (DeviceOp device : trial->getOps<DeviceOp>()) {
      for (SwitchboxOp box : device.getOps<SwitchboxOp>()) {
        for (ConnectOp connect : box.getOps<ConnectOp>())
          ports.insert({box.getTileOp().getTileID(), connect.destPort()});
        for (MasterSetOp master : box.getOps<MasterSetOp>())
          ports.insert({box.getTileOp().getTileID(), master.destPort()});
      }
      if (failed(DynamicTileAnalysis::checkCoordinates(device)))
        return failure();
      DynamicTileAnalysis analysis;
      llvm::Error error = analysis.runAnalysis(device);
      if (error) {
        device.emitOpError("cannot plan adaptive control overlay: ")
            << llvm::toString(std::move(error));
        return failure();
      }
      auto collect = [&](const SwitchSettings &settings) {
        for (const auto &[tile, setting] : settings)
          for (Port output : setting.dsts)
            ports.insert({tile, output});
      };
      for (const auto &[_, settings] : analysis.routing.settings)
        collect(settings);
      for (const auto &[_, settings] : analysis.routing.idSettings)
        collect(settings);
    }
    avoided.assign(ports.begin(), ports.end());
    return success();
  }
};

ShimMM2SUses AIE::shimMM2SUses(DeviceOp device, bool packetSwitched) {
  ShimMM2SUses uses;
  auto shim = [](Value tile) -> Operation * {
    auto like = dyn_cast_or_null<TileLike>(tile.getDefiningOp());
    return like && (like.getTileType() == AIETileType::ShimNOCTile ||
                    like.getTileType() == AIETileType::ShimPLTile)
               ? like.getOperation()
               : nullptr;
  };
  for (auto endpoint : device.getOps<RouteEndpointOp>()) {
    Operation *tile = shim(endpoint.getTile());
    std::optional<int> channel = endpoint.getChannelIndex();
    if (!tile || endpoint.getBundle() != WireBundle::DMA ||
        endpoint.getRouteDirection() != DMAChannelDir::MM2S || !channel)
      continue;
    bool packet = llvm::any_of(device.getOps<RouteOp>(), [&](RouteOp route) {
      std::optional<PacketInfoAttr> header = route.getPacket();
      return route.namesAsSource(endpoint.getSymName()) &&
             isPacketSwitched(header.value_or(nullptr), packetSwitched);
    });
    if (packet)
      uses.packetEnds[{tile, *channel}].push_back(endpoint.getSymNameAttr());
    else
      uses.circuits[tile].insert(*channel);
  }
  for (auto alloc : device.getOps<ShimDMAAllocationOp>())
    if (alloc.getChannelDir() == DMAChannelDir::MM2S)
      uses.circuits[alloc.getTile().getDefiningOp()].insert(
          static_cast<int>(alloc.getChannelIndex()));
  for (auto flow : device.getOps<FlowOp>())
    if (flow.getSourceBundle() == WireBundle::DMA)
      if (Operation *tile = shim(flow.getSource()))
        uses.circuits[tile].insert(flow.getSourceChannel());
  for (auto flow : device.getOps<PacketFlowOp>())
    for (auto src : flow.getOps<PacketSourceOp>())
      if (src.getBundle() == WireBundle::DMA)
        if (Operation *tile = shim(src.getTile()))
          ++uses.packetFlows[{tile, src.channelIndex()}];
  for (auto mux : device.getOps<ShimMuxOp>())
    for (auto connect : mux.getConnections().front().getOps<ConnectOp>())
      if (connect.getSourceBundle() == WireBundle::DMA)
        uses.circuits[mux.getTile().getDefiningOp()].insert(
            connect.sourceIndex());
  return uses;
}

bool AIE::getsColumnControlOverlay(DeviceOp device, bool configuration) {
  // Without configuration the overlay only carries task-completion-token
  // flows. On AIE4 --aie-assign-task-complete-token-routes adds those to the
  // device itself, so it needs none.
  if (!configuration && isa<AIE4TargetModel>(device.getTargetModel()))
    return false;
  return !AIEDialect::IsCtrlPktOverlayAttrHelper(device.getContext())
              .isAttrPresent(device) &&
         !device.getOverlayAttr() &&
         device.getTargetModel().hasProperty(
             AIETargetModel::SupportsControlPackets) &&
         (configuration ||
          !AIEGenerateColumnControlOverlayPass::collectTokenIssuingTiles(
               {device})
               .empty());
}

std::unique_ptr<OperationPass<DeviceOp>> AIE::createAIEAssignTileCtrlIDsPass() {
  return std::make_unique<AIEAssignTileCtrlIDsPass>();
}

std::unique_ptr<OperationPass<mlir::ModuleOp>>
AIE::createAIEGenerateColumnControlOverlayPass() {
  return std::make_unique<AIEGenerateColumnControlOverlayPass>();
}

std::unique_ptr<OperationPass<mlir::ModuleOp>>
AIE::createAIEGenerateColumnControlOverlayPass(
    const AIEGenerateColumnControlOverlayOptions &options) {
  return std::make_unique<AIEGenerateColumnControlOverlayPass>(options);
}
