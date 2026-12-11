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

struct AIEAssignTileCtrlIDsPass
    : xilinx::AIE::impl::AIEAssignTileCtrlIDsBase<AIEAssignTileCtrlIDsPass> {
  void runOnOperation() override {
    DeviceOp device = getOperation();
    const auto &targetModel = device.getTargetModel();

    if (!targetModel.hasProperty(AIETargetModel::SupportsControlPackets))
      return;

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
  std::map<std::pair<int, int>, ShimMM2SUses::PacketSwitchable>
      packetSwitchable;

  void runOnOperation() override {
    llvm::MapVector<AIEDevice, SmallVector<DeviceOp>> groups;
    for (DeviceOp device : getOperation().getOps<DeviceOp>())
      if (getsColumnControlOverlay(device, configuration)) {
        // AIE4 configuration overlays are fed by the shim ControlMM2S DMA and
        // differ in packet headers.
        if (isa<AIE4TargetModel>(device.getTargetModel())) {
          device.emitOpError("the column control overlay is not yet "
                             "supported on AIE4");
          return signalPassFailure();
        }
        groups[device.getDevice()].push_back(device);
      }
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
    auto ids = model.getTileToControllerIdMap(true);
    auto flow = [&](TileOp source, Port src, TileOp dest, Port dst,
                    TileOp controller) {
      builder.setInsertionPoint(overlay.getBody()->getTerminator());
      int id = ids[controller.getTileID()];
      if (auto attr =
              controller->getAttrOfType<PacketInfoAttr>("controller_id"))
        id = attr.assignedId();
      auto packet = PacketFlowOp::create(builder, controller.getLoc(), id,
                                         builder.getBoolAttr(true),
                                         builder.getBoolAttr(true));
      OpBuilder::InsertionGuard guard(builder);
      builder.createBlock(&packet.getPorts());
      PacketSourceOp::create(builder, packet.getLoc(), source, src.bundle,
                             src.channel);
      PacketDestOp::create(builder, packet.getLoc(), dest, dst.bundle,
                           dst.channel);
      EndOp::create(builder, packet.getLoc());
    };
    std::map<int, int> controlChannel;
    // The allocations of the channels the overlay may share, which the
    // transfer spans track.
    DenseSet<std::pair<Operation *, StringAttr>> candidates;
    for (auto &[at, shared] : packetSwitchable)
      for (ShimDMAAllocationOp alloc : shared.allocations)
        candidates.insert({alloc->getParentOp(), alloc.getSymNameAttr()});
    std::map<Operation *, ShimTransferSpans> spans;
    // Whether no transfer through `allocations` is in flight while the overlay
    // sends control packets in column `col`.
    auto apartFromOverlay = [&](ArrayRef<ShimDMAAllocationOp> allocations,
                                int col) {
      return llvm::all_of(allocations, [&](ShimDMAAllocationOp alloc) {
        auto device = cast<DeviceOp>(alloc->getParentOp());
        auto endOf =
            [&](StringAttr symbol) -> std::optional<ShimTransferSpans::End> {
          if (!candidates.contains({device, symbol}))
            return std::nullopt;
          return ShimTransferSpans::End{symbol, /*sends=*/true};
        };
        const ShimTransferSpans &deviceSpans =
            spans
                .try_emplace(device, device, endOf, std::nullopt,
                             /*plannedOverlay=*/true)
                .first->second;
        return deviceSpans.apart(deviceSpans.overlayEnd(col),
                                 alloc.getSymNameAttr());
      });
    };
    SmallVector<std::pair<int, int>> switched;
    for (int col : columns) {
      if (col < 0 || col >= model.columns()) {
        overlay.emitOpError("control coverage column is outside the target");
        return failure();
      }
      builder.setInsertionPointToStart(overlay.getBody());
      TileOp shim = TileOp::getOrCreate(builder, overlay, col, 0);
      flow(shim, {WireBundle::TileControl, 0}, shim, {WireBundle::South, 0},
           shim);
      for (TileID tile : tokenTiles)
        if (tile.col == col && tile.row != 0) {
          builder.setInsertionPointToStart(overlay.getBody());
          TileOp source = TileOp::getOrCreate(builder, overlay, col, tile.row);
          flow(source, {WireBundle::TileControl, 0}, shim,
               {WireBundle::South, 0}, source);
        }
      if (!configuration)
        continue;
      int channel = -1;
      unsigned best = std::numeric_limits<unsigned>::max();
      int count =
          adaptive ? model.getNumDMAChannels(col, 0, DMAChannelDir::MM2S) : 1;
      for (int ch = 0; ch < count; ++ch)
        if (!fixedCircuits.lookup(col).contains(ch) &&
            packetDemand.lookup({col, ch}) < best) {
          channel = ch;
          best = packetDemand.lookup({col, ch});
        }
      if (channel < 0 && adaptive) {
        for (int ch = 0; ch < count; ++ch)
          if (auto it = packetSwitchable.find({col, ch});
              it != packetSwitchable.end() && it->second.flows < best &&
              apartFromOverlay(it->second.allocations, col)) {
            channel = ch;
            best = it->second.flows;
          }
        if (channel >= 0)
          switched.emplace_back(col, channel);
      }
      if (channel < 0) {
        overlay.emitOpError("failed to generate control overlay: no available "
                            "shim MM2S channel in column ")
            << col;
        return failure();
      }
      controlChannel[col] = channel;
      builder.setInsertionPoint(overlay.getBody()->getTerminator());
      auto alloc = ShimDMAAllocationOp::create(
          builder, shim.getLoc(), getCtrlPktAllocName(col, channel), shim,
          DMAChannelDir::MM2S, channel, false, nullptr, nullptr);
      marker.setAttr(alloc, builder.getUnitAttr());
      for (int row = 0; row < model.rows(); ++row) {
        builder.setInsertionPointToStart(overlay.getBody());
        TileOp dest = TileOp::getOrCreate(builder, overlay, col, row);
        flow(shim, {WireBundle::DMA, channel}, dest,
             {WireBundle::TileControl, 0}, dest);
      }
    }
    DenseMap<Operation *, std::optional<int>> switchedIds;
    for (auto [col, channel] : switched)
      for (DeviceOp device : users)
        if (failed(makePacketSwitched(overlay, device, col, channel,
                                      switchedIds[device])))
          return failure();
    if (configuration && multicastSpan &&
        failed(addMulticasts(builder, overlay, users, controlChannel)))
      return failure();
    for (DeviceOp device : users) {
      device.setOverlayAttr(FlatSymbolRefAttr::get(overlay.getSymNameAttr()));
      if (configuration)
        AIEDialect::ReserveControllerPacketIdsAttrHelper(&getContext())
            .setAttr(device, builder.getUnitAttr());
    }
    if (!configuration)
      return success();
    AvoidedRouting avoided;
    if (failed(applicationRouting(module, avoided)))
      return failure();
    // Fixed placement does not route around the application.
    if (!adaptive)
      avoided.ports.clear();
    // Detours around the application can fill a control channel's slave port
    // with rules, leaving none for a data flow that shares the channel. Such
    // an overlay routes again without the detours.
    OwningOpRef<Operation *> unrouted;
    if (!avoided.ports.empty())
      unrouted = overlay->clone();
    if (failed(route(overlay, avoided)))
      return failure();
    if (unrouted && !controlChannelsHaveRuleSlots(overlay)) {
      overlay.getRegion().takeBody(unrouted.get()->getRegion(0));
      avoided.ports.clear();
      if (failed(route(overlay, avoided)))
        return failure();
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

  // Merges the logical flows from column `col`'s shim MM2S `channel` into one
  // packet flow, whose header the channel's allocations take. Calls for one
  // device share `id`, as in headShimSharingRoutes: no two channels' flows end
  // at the same port, so the router keeps their packet flows apart.
  LogicalResult makePacketSwitched(DeviceOp overlay, DeviceOp device, int col,
                                   int channel, std::optional<int> &id) {
    SmallVector<FlowOp> flows;
    for (auto flow : device.getOps<FlowOp>()) {
      auto tile = dyn_cast_or_null<TileLike>(flow.getSource().getDefiningOp());
      if (tile && tile.isShimTile() && tile.tryGetCol() == col &&
          flow.getSourceBundle() == WireBundle::DMA &&
          flow.getSourceChannel() == channel)
        flows.push_back(flow);
    }
    if (flows.empty())
      return success();
    PacketIdSpace ids(device, /*reserveControllerIds=*/true);
    // The overlay also sends to controller ids other configurations set.
    for (TileOp tile : overlay.getOps<TileOp>())
      if (auto ctrl = tile->getAttrOfType<PacketInfoAttr>("controller_id");
          ctrl && ctrl.isAssigned())
        ids.take(ctrl.assignedId());
    if (!id)
      id = ids.takeLowestFrom();
    if (!id)
      return flows.front().emitOpError("shares the control overlay's shim "
                                       "channel, but no packet id is left");
    // Every flow's tiles are defined before the last flow.
    OpBuilder builder(flows.back());
    Location loc = flows.front().getLoc();
    // The flows delivered no header, so no destination keeps one.
    auto packet = PacketFlowOp::create(builder, loc, static_cast<uint8_t>(*id),
                                       builder.getBoolAttr(false), nullptr);
    PacketFlowOp::ensureTerminator(packet.getPorts(), builder, loc);
    builder.setInsertionPoint(packet.getPorts().front().getTerminator());
    PacketSourceOp::create(builder, loc, flows.front().getSource(),
                           WireBundle::DMA, channel);
    for (FlowOp flow : flows)
      PacketDestOp::create(builder, flow.getLoc(), flow.getDest(),
                           flow.getDestBundle(), flow.getDestChannel());
    for (FlowOp flow : flows)
      flow.erase();
    for (ShimDMAAllocationOp alloc :
         packetSwitchable[{col, channel}].allocations)
      if (alloc->getParentOp() == device)
        alloc.setPacketAttr(PacketInfoAttr::get(device.getContext(), 0, *id));
    return success();
  }

  LogicalResult route(DeviceOp overlay, const AvoidedRouting &avoided) {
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
                              const std::map<int, int> &controlChannel) {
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
      auto channel = controlChannel.find(srcCol);
      if (channel == controlChannel.end())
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
      auto flow = PacketFlowOp::create(builder, shim.getLoc(), id,
                                       builder.getBoolAttr(true),
                                       builder.getBoolAttr(true));
      OpBuilder::InsertionGuard guard(builder);
      builder.createBlock(&flow.getPorts());
      PacketSourceOp::create(builder, flow.getLoc(), shim, WireBundle::DMA,
                             channel->second);
      for (TileOp t : tiles)
        PacketDestOp::create(builder, flow.getLoc(), t, WireBundle::TileControl,
                             0);
      EndOp::create(builder, flow.getLoc());
      record.push_back(DictionaryAttr::get(
          ctx,
          {builder.getNamedAttr(
               "allocation",
               FlatSymbolRefAttr::get(
                   ctx, getCtrlPktAllocName(srcCol, channel->second))),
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
    packetSwitchable.clear();
    std::set<std::pair<int, int>> held;
    for (DeviceOp device : devices) {
      ShimMM2SUses uses = shimMM2SUses(device, packetSwitched);
      for (auto &[tile, channels] : uses.circuits)
        if (std::optional<int> col = cast<TileLike>(tile).tryGetCol())
          for (int channel : channels) {
            fixedCircuits[*col].insert(channel);
            auto it = uses.packetSwitchable.find({tile, channel});
            if (it == uses.packetSwitchable.end()) {
              held.insert({*col, channel});
              continue;
            }
            ShimMM2SUses::PacketSwitchable &shared =
                packetSwitchable[{*col, channel}];
            shared.flows += it->second.flows;
            llvm::append_range(shared.allocations, it->second.allocations);
          }
      for (auto &[at, ends] : uses.packetEnds)
        if (std::optional<int> col = cast<TileLike>(at.first).tryGetCol())
          packetDemand[{*col, at.second}] += ends.size();
      for (auto &[at, flows] : uses.packetFlows)
        if (std::optional<int> col = cast<TileLike>(at.first).tryGetCol())
          packetDemand[{*col, at.second}] += flows;
    }
    for (std::pair<int, int> at : held)
      packetSwitchable.erase(at);
  }

  static llvm::SmallSet<AIE::TileID, 4>
  collectTokenIssuingTiles(ArrayRef<DeviceOp> devices) {
    llvm::SmallSet<AIE::TileID, 4> tiles;
    for (DeviceOp device : devices)
      AIEX::forEachTokenIssuingTile(
          device, [&](AIE::TileID tile) { tiles.insert(tile); });
    return tiles;
  }

  LogicalResult applicationRouting(ModuleOp module, AvoidedRouting &avoided) {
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
    dpm.addPass(createAIEAssignPacketIdsPass(
        packetSwitched, /*reserveControllerPacketIds=*/true));
    dpm.addPass(createAIEObjectFifoAllocatePass());
    dpm.addPass(createAIEObjectFifoLowerDMAsPass());
    if (failed(pm.run(*trial))) {
      module.emitError("failed to analyze application resources for control "
                       "overlay");
      return failure();
    }
    std::set<std::pair<TileID, Port>> ports;
    std::map<std::pair<TileID, Port>, std::set<int>> ids;
    for (DeviceOp device : trial->getOps<DeviceOp>()) {
      for (SwitchboxOp box : device.getOps<SwitchboxOp>()) {
        for (ConnectOp connect : box.getOps<ConnectOp>())
          ports.insert({box.getTileOp().getTileID(), connect.destPort()});
        for (MasterSetOp master : box.getOps<MasterSetOp>())
          ports.insert({box.getTileOp().getTileID(), master.destPort()});
      }
      DynamicTileAnalysis analysis;
      llvm::Error error = analysis.runAnalysis(device);
      if (error) {
        device.emitOpError("cannot plan control overlay: ")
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
      // The slave ports each packet id enters, as the router lays them out.
      for (PacketFlowOp flow : device.getOps<PacketFlowOp>())
        for (auto src : flow.getPorts().getOps<PacketSourceOp>()) {
          PathEndPoint from{
              cast<TileOp>(src.getTile().getDefiningOp()).getTileID(),
              src.port()};
          const SwitchSettings &tree =
              analysis.routing.settingsOf(from, flow.IDInt());
          for (auto dest : flow.getPorts().getOps<PacketDestOp>()) {
            TileID to =
                cast<TileOp>(dest.getTile().getDefiningOp()).getTileID();
            for (const auto &[tile, setting] : tree)
              for (auto [in, out] : llvm::zip(setting.srcs, setting.dsts))
                if (findPathToDest(tree, tile, out, to, dest.port()))
                  ids[{tile, in}].insert(flow.IDInt());
          }
        }
    }
    avoided.ports.assign(ports.begin(), ports.end());
    for (const auto &[port, portIds] : ids)
      avoided.ids[port].assign(portIds.begin(), portIds.end());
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
  DenseSet<std::pair<Operation *, int>> pinned;
  auto hold = [&](Operation *tile, int channel, bool switchable = false) {
    uses.circuits[tile].insert(channel);
    if (!switchable)
      pinned.insert({tile, channel});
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
      hold(tile, *channel);
  }
  AIEDialect::ShareableWithAttrHelper sharing(device.getContext());
  for (auto alloc : device.getOps<ShimDMAAllocationOp>())
    if (alloc.getChannelDir() == DMAChannelDir::MM2S) {
      Operation *tile = alloc.getTile().getDefiningOp();
      int channel = static_cast<int>(alloc.getChannelIndex());
      bool switchable = !alloc.getPacket() && !alloc.getPlio() &&
                        !alloc.getConsumedBy() && !sharing.isAttrPresent(alloc);
      hold(tile, channel, switchable);
      if (switchable)
        uses.packetSwitchable[{tile, channel}].allocations.push_back(alloc);
    }
  for (auto flow : device.getOps<FlowOp>())
    if (flow.getSourceBundle() == WireBundle::DMA)
      if (Operation *tile = shim(flow.getSource())) {
        bool switchable = flow.getVias().empty();
        hold(tile, flow.getSourceChannel(), switchable);
        if (switchable)
          ++uses.packetSwitchable[{tile, flow.getSourceChannel()}].flows;
      }
  for (auto flow : device.getOps<PacketFlowOp>())
    for (auto src : flow.getOps<PacketSourceOp>())
      if (src.getBundle() == WireBundle::DMA)
        if (Operation *tile = shim(src.getTile()))
          ++uses.packetFlows[{tile, src.channelIndex()}];
  for (auto mux : device.getOps<ShimMuxOp>())
    for (auto connect : mux.getConnections().front().getOps<ConnectOp>())
      if (connect.getSourceBundle() == WireBundle::DMA)
        hold(mux.getTile().getDefiningOp(), connect.sourceIndex());
  uses.packetSwitchable.remove_if([&](const auto &entry) {
    const auto &[at, switchable] = entry;
    return pinned.contains(at) || uses.packetEnds.contains(at) ||
           uses.packetFlows.contains(at) || switchable.allocations.empty() ||
           !switchable.flows;
  });
  if (uses.packetSwitchable.empty())
    return uses;

  // Drop channels that something other than their allocations starts.
  auto drives = [&](Value tile, DMAChannelDir direction, int channel) {
    if (direction == DMAChannelDir::MM2S)
      uses.packetSwitchable.erase({tile.getDefiningOp(), channel});
  };
  auto drivesAt = [&](int col, int row, int channel) {
    uses.packetSwitchable.remove_if([&](const auto &entry) {
      auto tile = cast<TileLike>(entry.first.first);
      return entry.first.second == channel && tile.tryGetCol() == col &&
             tile.tryGetRow() == row;
    });
  };
  for (auto program : device.getOps<DmaBody>())
    for (Block &block : program.getDmaBody()) {
      for (auto start : block.getOps<DMAStartOp>())
        if (!start.getEndpoint())
          drives(program.getTile(), start.getChannelDir(),
                 start.getChannelIndex());
      for (auto dma : block.getOps<DMAOp>())
        drives(program.getTile(), dma.getChannelDir(), dma.getChannelIndex());
    }
  for (auto sequence : device.getOps<RuntimeSequenceOp>())
    sequence.walk([&](Operation *op) {
      if (auto task = dyn_cast<AIEX::DMAConfigureTaskOp>(op))
        drives(task.getTile(), task.getDirection(), task.getChannel());
      else if (auto start = dyn_cast<AIEX::DMAStartBdChainOp>(op))
        drives(start.getTile(), start.getDirection(), start.getChannel());
      else if (auto push = dyn_cast<AIEX::NpuPushQueueOp>(op)) {
        if (push.getDirection() == DMAChannelDir::MM2S)
          drivesAt(push.getColumn(), push.getRow(), push.getChannel());
      } else if (auto bd = dyn_cast<AIEX::NpuWriteBdOp>(op)) {
        if (bd.getChannel() && bd.getDirection() != DMAChannelDir::S2MM)
          drivesAt(bd.getColumn(), bd.getRow(), *bd.getChannel());
      }
    });

  // Drop channels whose allocations are used by anything but a wait or a
  // transfer that sends their header.
  auto headerless = [](Region &body) {
    return !body.walk([](Operation *op) {
                  auto bd = dyn_cast<DMABDOp>(op);
                  return isa<DMABDPACKETOp>(op) || (bd && bd.getPacket())
                             ? WalkResult::interrupt()
                             : WalkResult::advance();
                })
                .wasInterrupted();
  };
  auto takesAllocationHeader = [&](Operation *user) {
    if (isa<AIEX::NpuDmaWaitOp>(user))
      return true;
    if (auto memcpy = dyn_cast<AIEX::NpuDmaMemcpyNdOp>(user))
      return !memcpy.getPacket();
    if (auto task = dyn_cast<AIEX::DMAConfigureTaskForOp>(user))
      return headerless(task.getBody());
    if (auto start = dyn_cast<AIEX::DMAStartBdChainForOp>(user)) {
      auto chain = device.lookupSymbol<BDChainOp>(start.getSymbol());
      return chain && headerless(chain.getBody());
    }
    return false;
  };
  DenseMap<StringAttr, std::pair<Operation *, int>> channelOf;
  for (auto &[at, switchable] : uses.packetSwitchable)
    for (ShimDMAAllocationOp alloc : switchable.allocations)
      channelOf[alloc.getSymNameAttr()] = at;
  std::optional<SymbolTable::UseRange> refs =
      SymbolTable::getSymbolUses(&device.getRegion());
  if (!refs) {
    uses.packetSwitchable.clear();
    return uses;
  }
  for (const SymbolTable::SymbolUse &use : *refs)
    if (auto at = channelOf.find(use.getSymbolRef().getRootReference());
        at != channelOf.end() && !takesAllocationHeader(use.getUser()))
      uses.packetSwitchable.erase(at->second);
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
