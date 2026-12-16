//===- AIEPacketIdSpace.cpp -------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "aie/Dialect/AIE/Transforms/AIEPacketIdSpace.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/ErrorHandling.h"

#include <map>
#include <set>
#include <tuple>
#include <utility>

using namespace mlir;
using namespace xilinx;
using namespace xilinx::AIE;

static StringRef packetIdDomainName(PacketIdDomain domain) {
  switch (domain) {
  case PacketIdDomain::Token:
    return "task-complete token";
  case PacketIdDomain::Trace:
    return "trace";
  case PacketIdDomain::Data:
    return "data";
  }
  llvm_unreachable("unhandled PacketIdDomain");
}

static bool isTransitBundle(WireBundle bundle) {
  switch (bundle) {
  case WireBundle::North:
  case WireBundle::South:
  case WireBundle::East:
  case WireBundle::West:
  case WireBundle::North32:
  case WireBundle::South32:
  case WireBundle::East32:
  case WireBundle::West32:
  case WireBundle::NorthControl:
  case WireBundle::SouthControl:
  case WireBundle::Switch32:
  case WireBundle::Switch512:
    return true;
  default:
    return false;
  }
}

static std::optional<PacketIdDomain> classifyEndpointPair(WireBundle src,
                                                          WireBundle dst) {
  if (src == WireBundle::TileControl || dst == WireBundle::TileControl)
    return std::nullopt;
  if (src == WireBundle::Trace || src == WireBundle::Trace32 ||
      dst == WireBundle::DMATrace)
    return PacketIdDomain::Trace;
  if (src == WireBundle::Control32 && dst == WireBundle::Controller32)
    return PacketIdDomain::Token;
  return PacketIdDomain::Data;
}

static uint8_t domainBit(PacketIdDomain domain) {
  return uint8_t(1) << static_cast<uint8_t>(domain);
}

static constexpr PacketIdDomain allDomains[] = {
    PacketIdDomain::Token, PacketIdDomain::Trace, PacketIdDomain::Data};

// The one domain of a set of endpoint pairs, or nullopt if they mix domains.
// A token route from Control32 sources may also feed a data port.
static std::optional<PacketIdDomain> joinedDomain(uint8_t bits,
                                                  bool allControl32Sources) {
  for (PacketIdDomain domain : allDomains)
    if (bits == domainBit(domain))
      return domain;
  if (allControl32Sources && bits == (domainBit(PacketIdDomain::Token) |
                                      domainBit(PacketIdDomain::Data)))
    return PacketIdDomain::Token;
  return std::nullopt;
}

SmallVector<int> xilinx::AIE::matchedPacketIds(PacketFlowOp flow, int maxId) {
  int id = flow.IDInt();
  std::optional<uint8_t> rawMask = flow.getMask();
  if (!rawMask) {
    if (id < 0 || id > maxId)
      return {};
    return {id};
  }
  uint8_t mask = *rawMask;
  SmallVector<int> ids;
  for (int other = 0; other <= maxId; ++other)
    if ((other & mask) == id)
      ids.push_back(other);
  return ids;
}

// The single domain of `flow` from its concrete endpoints, or nullopt if they
// mix domains or do not fix one. A transit segment has a domain only if all
// its concrete ends are Trace/Trace32 sources or DMATrace sinks.
static std::optional<PacketIdDomain> classifyPacketFlow(PacketFlowOp flow) {
  SmallVector<WireBundle> concreteSources;
  SmallVector<WireBundle> concreteDests;
  bool hasTransitSrc = false;
  bool hasTransitDst = false;

  for (PacketSourceOp src : flow.getOps<PacketSourceOp>()) {
    if (isTransitBundle(src.getBundle()))
      hasTransitSrc = true;
    else
      concreteSources.push_back(src.getBundle());
  }
  for (PacketDestOp dst : flow.getOps<PacketDestOp>()) {
    if (isTransitBundle(dst.getBundle()))
      hasTransitDst = true;
    else
      concreteDests.push_back(dst.getBundle());
  }

  if (!hasTransitSrc && !hasTransitDst) {
    uint8_t bits = 0;
    for (WireBundle src : concreteSources)
      for (WireBundle dst : concreteDests)
        if (std::optional<PacketIdDomain> d = classifyEndpointPair(src, dst))
          bits |= domainBit(*d);
    bool allControl32 = llvm::all_of(concreteSources, [](WireBundle b) {
      return b == WireBundle::Control32;
    });
    return joinedDomain(bits, allControl32);
  }

  // Only pure Trace/Trace32 sources or DMATrace sinks keep an unambiguous
  // domain on an isolated transit segment.
  if (!hasTransitSrc && concreteDests.empty() && !concreteSources.empty() &&
      llvm::all_of(concreteSources, [](WireBundle b) {
        return b == WireBundle::Trace || b == WireBundle::Trace32;
      }))
    return PacketIdDomain::Trace;
  if (!hasTransitDst && concreteSources.empty() && !concreteDests.empty() &&
      llvm::all_of(concreteDests,
                   [](WireBundle b) { return b == WireBundle::DMATrace; }))
    return PacketIdDomain::Trace;

  return std::nullopt;
}

LogicalResult xilinx::AIE::verifyPacketIdDomains(DeviceOp device) {
  const int maxId = static_cast<int>(device.getTargetModel().getMaxPacketId());
  const int idMask = device.getTargetModel().getPacketIdMask();

  struct Owner {
    PacketIdDomain domain;
    Operation *op;
  };
  SmallVector<std::optional<Owner>> owners(maxId + 1);
  llvm::DenseSet<std::pair<Operation *, Operation *>> reportedConflicts;
  SmallPtrSet<Operation *, 4> reportedMixed;
  LogicalResult result = success();

  // A masked rule matches a cube of ids; name the cube, not only the id.
  auto maskedRule = [&](Operation *op) -> PacketRuleOp {
    auto rule = dyn_cast<PacketRuleOp>(op);
    return rule && (rule.maskInt() & idMask) != idMask ? rule : PacketRuleOp();
  };
  auto emitConflict = [&](Operation *op, int id, PacketIdDomain domain,
                          const Owner &prev) {
    auto flow = dyn_cast<PacketFlowOp>(op);
    bool maskedOp = flow && flow.getMask().has_value() && id != flow.IDInt();
    InFlightDiagnostic err = op->emitOpError();
    if (maskedOp) {
      err << "matches packet id " << id << " (base id " << flow.IDInt()
          << ", mask 0x" << llvm::Twine::utohexstr(*flow.getMask()) << ")";
    } else if (PacketRuleOp rule = maskedRule(op)) {
      err << "matches packet id " << id << " (value "
          << (rule.valueInt() & idMask) << ", mask 0x"
          << llvm::Twine::utohexstr(rule.maskInt() & idMask) << ")";
    } else {
      err << "uses packet id " << id;
    }
    err << " for " << packetIdDomainName(domain)
        << " traffic, which conflicts with " << packetIdDomainName(prev.domain)
        << " traffic; packet ids cannot be shared across traffic domains";

    auto prevFlow = dyn_cast<PacketFlowOp>(prev.op);
    bool maskedPrev =
        prevFlow && prevFlow.getMask().has_value() && id != prevFlow.IDInt();
    Diagnostic &note = err.attachNote(prev.op->getLoc());
    if (maskedPrev) {
      note << "packet id " << id << " is already matched here (base id "
           << prevFlow.IDInt() << ", mask 0x"
           << llvm::Twine::utohexstr(*prevFlow.getMask()) << ") for "
           << packetIdDomainName(prev.domain) << " traffic";
    } else if (PacketRuleOp rule = maskedRule(prev.op)) {
      note << "packet id " << id << " is already matched here (value "
           << (rule.valueInt() & idMask) << ", mask 0x"
           << llvm::Twine::utohexstr(rule.maskInt() & idMask) << ") for "
           << packetIdDomainName(prev.domain) << " traffic";
    } else {
      note << "packet id " << id << " is already used here for "
           << packetIdDomainName(prev.domain) << " traffic";
    }
  };

  auto claimId = [&](int id, PacketIdDomain domain, Operation *op) {
    if (id < 0 || id > maxId)
      return;
    if (!owners[id]) {
      owners[id] = Owner{domain, op};
      return;
    }
    if (owners[id]->domain == domain)
      return;
    result = failure();
    if (reportedConflicts.insert({op, owners[id]->op}).second)
      emitConflict(op, id, domain, *owners[id]);
  };

  SmallVector<PacketFlowOp> flows(device.getOps<PacketFlowOp>());
  SmallVector<SmallVector<size_t>> flowsById(maxId + 1);
  SmallVector<bool> hasPacketOpForId(maxId + 1, false);
  for (size_t i = 0; i < flows.size(); ++i) {
    for (int id : matchedPacketIds(flows[i], maxId)) {
      flowsById[id].push_back(i);
      hasPacketOpForId[id] = true;
    }
  }

  using PortKey = std::tuple<int, int, WireBundle, int>;
  auto toKey = [](TileID tid, Port port) -> PortKey {
    return PortKey{tid.col, tid.row, port.bundle, port.channel};
  };

  struct OutEdge {
    TileID dstTile;
    Port dstPort;
    // Non-null when this edge is packet-switched (PacketFlowOp or
    // PacketRuleOp); null for unconditional circuit edges (FlowOp, ConnectOp).
    Operation *packetOp;
  };

  struct SwitchRule {
    int mask;
    int value;
    SmallVector<Port, 2> outPorts;
    Operation *op;
  };

  struct CircuitSeed {
    WireBundle srcBundle;
    std::optional<OutEdge> outEdge;
    std::optional<PortKey> directInput;
  };

  std::map<PortKey, SmallVector<SwitchRule, 4>> transitRuleInputs;
  std::map<PortKey, SmallVector<SwitchRule, 4>> concreteRuleInputs;
  std::map<PortKey, SmallVector<OutEdge, 2>> transitCircuits;
  std::map<PortKey, SmallVector<WireBundle, 2>> shimMuxEgress;
  SmallVector<CircuitSeed> circuitSeeds;

  for (SwitchboxOp sb : device.getOps<SwitchboxOp>()) {
    auto tileOp = dyn_cast_or_null<TileOp>(sb.getTile().getDefiningOp());
    if (!tileOp)
      continue;
    TileID tid = tileOp.getTileID();
    llvm::DenseMap<Value, SmallVector<Port, 2>> amselDests;
    for (MasterSetOp ms : sb.getOps<MasterSetOp>())
      for (Value amsel : ms.getAmsels())
        amselDests[amsel].push_back({ms.getDestBundle(), ms.getDestChannel()});
    for (PacketRulesOp rules : sb.getOps<PacketRulesOp>()) {
      Port inPort{rules.getSourceBundle(), rules.getSourceChannel()};
      auto &slotRules = isTransitBundle(inPort.bundle)
                            ? transitRuleInputs[toKey(tid, inPort)]
                            : concreteRuleInputs[toKey(tid, inPort)];
      for (PacketRuleOp rule : rules.getOps<PacketRuleOp>()) {
        SmallVector<Port, 2> outs;
        if (auto it = amselDests.find(rule.getAmsel()); it != amselDests.end())
          outs = it->second;
        // The i8 mask is sign-extended; only the id field counts.
        int mask = rule.maskInt() & idMask;
        int value = rule.valueInt() & idMask;
        for (int id = 0; id <= maxId; ++id)
          if ((id & mask) == value)
            hasPacketOpForId[id] = true;
        slotRules.push_back({mask, value, std::move(outs), rule});
      }
    }
    for (ConnectOp conn : sb.getOps<ConnectOp>()) {
      Port inPort{conn.getSourceBundle(), conn.getSourceChannel()};
      Port outPort{conn.getDestBundle(), conn.getDestChannel()};
      if (isTransitBundle(inPort.bundle))
        transitCircuits[toKey(tid, inPort)].push_back({tid, outPort, nullptr});
      else
        circuitSeeds.push_back(
            {inPort.bundle, OutEdge{tid, outPort, nullptr}, std::nullopt});
    }
  }

  for (ShimMuxOp mux : device.getOps<ShimMuxOp>()) {
    auto tileOp = dyn_cast_or_null<TileOp>(mux.getTile().getDefiningOp());
    if (!tileOp)
      continue;
    TileID tid = tileOp.getTileID();
    for (ConnectOp conn : mux.getOps<ConnectOp>()) {
      Port src{conn.getSourceBundle(), conn.getSourceChannel()};
      Port dst{conn.getDestBundle(), conn.getDestChannel()};
      if (!isTransitBundle(src.bundle) && dst.bundle == WireBundle::North) {
        // Shim-mux North connects to the shim switchbox's South input.
        circuitSeeds.push_back(
            {src.bundle, std::nullopt,
             toKey(tid, Port{WireBundle::South, dst.channel})});
      } else if (src.bundle == WireBundle::North &&
                 !isTransitBundle(dst.bundle)) {
        // Shim switchbox South output feeds shim-mux North to concrete sink.
        shimMuxEgress[toKey(tid, Port{WireBundle::South, src.channel})]
            .push_back(dst.bundle);
      }
    }
  }

  for (FlowOp flow : device.getOps<FlowOp>()) {
    auto srcTile = dyn_cast_or_null<TileOp>(flow.getSource().getDefiningOp());
    auto dstTile = dyn_cast_or_null<TileOp>(flow.getDest().getDefiningOp());
    if (!srcTile || !dstTile)
      continue;
    Port srcPort{flow.getSourceBundle(), flow.getSourceChannel()};
    Port dstPort{flow.getDestBundle(), flow.getDestChannel()};
    OutEdge edge{dstTile.getTileID(), dstPort, nullptr};
    if (isTransitBundle(srcPort.bundle))
      transitCircuits[toKey(srcTile.getTileID(), srcPort)].push_back(edge);
    else
      circuitSeeds.push_back({srcPort.bundle, edge, std::nullopt});
  }

  // Traverse per packet id so mask overlap stays exact across hops, following
  // only physical wire links (`getLinkedInput`), first-match switchbox packet
  // rules, shim-mux endpoints, and circuit relays.
  for (int id = 0; id <= maxId; ++id) {
    if (!hasPacketOpForId[id])
      continue;

    ArrayRef<size_t> active = flowsById[id];
    std::map<PortKey, SmallVector<OutEdge, 2>> inToOut = transitCircuits;

    for (size_t i : active) {
      PacketFlowOp flow = flows[i];
      SmallVector<OutEdge, 4> destEdges;
      for (PacketDestOp dst : flow.getOps<PacketDestOp>()) {
        if (auto tileOp =
                dyn_cast_or_null<TileOp>(dst.getTile().getDefiningOp()))
          destEdges.push_back(
              {tileOp.getTileID(), {dst.getBundle(), dst.getChannel()}, flow});
      }
      for (PacketSourceOp src : flow.getOps<PacketSourceOp>()) {
        if (!isTransitBundle(src.getBundle()))
          continue;
        if (auto tileOp =
                dyn_cast_or_null<TileOp>(src.getTile().getDefiningOp())) {
          auto &edges = inToOut[toKey(tileOp.getTileID(),
                                      {src.getBundle(), src.getChannel()})];
          edges.append(destEdges.begin(), destEdges.end());
        }
      }
    }

    SmallVector<std::pair<Operation *, bool>> matchedTransitDmaTraceRules;
    for (const auto &[key, slotRules] : transitRuleInputs) {
      TileID tid{std::get<0>(key), std::get<1>(key)};
      for (const SwitchRule &rule : slotRules) {
        if ((id & rule.mask) != rule.value)
          continue;
        if (!rule.outPorts.empty()) {
          auto &edges = inToOut[key];
          bool hasDmaTrace = false;
          bool hasOtherConcrete = false;
          for (Port outPort : rule.outPorts) {
            edges.push_back({tid, outPort, rule.op});
            if (outPort.bundle == WireBundle::DMATrace)
              hasDmaTrace = true;
            else if (!isTransitBundle(outPort.bundle) &&
                     outPort.bundle != WireBundle::TileControl)
              hasOtherConcrete = true;
          }
          if (rule.mask == idMask && hasDmaTrace)
            matchedTransitDmaTraceRules.push_back({rule.op, hasOtherConcrete});
        }
        break;
      }
    }

    SmallPtrSet<Operation *, 8> reachedByTraceSource;
    auto traverseFromSeed = [&](ArrayRef<WireBundle> concreteSources,
                                Operation *initialPacketOp,
                                ArrayRef<OutEdge> seedEdges,
                                std::optional<PortKey> directInput) {
      struct State {
        PortKey inKey;
        Operation *ownerOp;
      };
      SmallVector<State> worklist;
      std::set<std::pair<PortKey, bool>> visited;
      SmallVector<std::pair<WireBundle, Operation *>> reached;
      Operation *seenPacketOp = initialPacketOp;
      bool allTraceSources = llvm::all_of(concreteSources, [](WireBundle b) {
        return b == WireBundle::Trace || b == WireBundle::Trace32;
      });

      auto enqueueInput = [&](PortKey inKey, Operation *ownerOp) {
        if (visited.insert({inKey, ownerOp != nullptr}).second)
          worklist.push_back({inKey, ownerOp});
      };

      auto handleOutEdge = [&](const OutEdge &edge, Operation *ownerOp) {
        Operation *nextOwner = ownerOp ? ownerOp : edge.packetOp;
        if (nextOwner && !seenPacketOp)
          seenPacketOp = nextOwner;
        if (allTraceSources && edge.packetOp)
          reachedByTraceSource.insert(edge.packetOp);
        if (!isTransitBundle(edge.dstPort.bundle)) {
          if (nextOwner)
            reached.push_back({edge.dstPort.bundle, nextOwner});
          return;
        }
        if (auto it = shimMuxEgress.find(toKey(edge.dstTile, edge.dstPort));
            it != shimMuxEgress.end()) {
          if (nextOwner)
            for (WireBundle b : it->second)
              reached.push_back({b, nextOwner});
        }
        if (auto linked = getLinkedInput(edge.dstTile, edge.dstPort))
          enqueueInput(toKey(linked->first, linked->second), nextOwner);
      };

      for (const OutEdge &edge : seedEdges)
        handleOutEdge(edge, initialPacketOp);
      if (directInput)
        enqueueInput(*directInput, initialPacketOp);

      size_t head = 0;
      while (head < worklist.size()) {
        State st = worklist[head++];
        auto it = inToOut.find(st.inKey);
        if (it == inToOut.end())
          continue;
        for (const OutEdge &edge : it->second)
          handleOutEdge(edge, st.ownerOp);
      }

      if (reached.empty()) {
        // Nothing concrete reached (an unfinished relay or unplaced dests):
        // use the flow's own endpoints, else the source alone.
        auto flow = dyn_cast_or_null<PacketFlowOp>(initialPacketOp);
        if (std::optional<PacketIdDomain> d =
                flow ? classifyPacketFlow(flow) : std::nullopt) {
          claimId(id, *d, flow);
          return;
        }
        if (!seenPacketOp)
          return;
        // Without a sink, Trace sources give Trace and the other sources
        // (not Control32 or TileControl) give Data.
        bool hasTrace = false, hasData = false;
        for (WireBundle b : concreteSources) {
          if (b == WireBundle::Trace || b == WireBundle::Trace32)
            hasTrace = true;
          else if (b != WireBundle::Control32 && b != WireBundle::TileControl)
            hasData = true;
        }
        if (hasTrace && hasData) {
          result = failure();
          Operation *op = initialPacketOp ? initialPacketOp : seenPacketOp;
          if (reportedMixed.insert(op).second)
            op->emitOpError()
                << "mixes trace and data traffic in one packet flow; split "
                   "into "
                   "separate packet flows with distinct packet ids";
        } else if (hasTrace || hasData) {
          claimId(id, hasTrace ? PacketIdDomain::Trace : PacketIdDomain::Data,
                  seenPacketOp);
        }
        return;
      }

      Operation *reportOp =
          initialPacketOp ? initialPacketOp : reached.front().second;
      uint8_t bits = 0;
      for (WireBundle src : concreteSources)
        for (auto [dst, _] : reached)
          if (std::optional<PacketIdDomain> d = classifyEndpointPair(src, dst))
            bits |= domainBit(*d);
      if (!bits)
        return;
      bool allControl32 = llvm::all_of(concreteSources, [](WireBundle b) {
        return b == WireBundle::Control32;
      });
      std::optional<PacketIdDomain> domain = joinedDomain(bits, allControl32);
      if (!domain) {
        result = failure();
        if (reportedMixed.insert(reportOp).second) {
          SmallVector<StringRef, 3> names;
          for (PacketIdDomain d : allDomains)
            if (bits & domainBit(d))
              names.push_back(packetIdDomainName(d));
          InFlightDiagnostic err = reportOp->emitOpError() << "mixes ";
          for (auto [i, name] : llvm::enumerate(names))
            err << (i == 0                  ? ""
                    : i + 1 == names.size() ? " and "
                                            : ", ")
                << name;
          err << " traffic in one packet flow; split into separate packet "
                 "flows with distinct packet ids";
        }
        return;
      }
      claimId(id, *domain, reportOp);
    };

    for (size_t i : active) {
      PacketFlowOp flow = flows[i];
      SmallVector<WireBundle> concreteSources;
      for (PacketSourceOp src : flow.getOps<PacketSourceOp>())
        if (!isTransitBundle(src.getBundle()))
          concreteSources.push_back(src.getBundle());
      if (concreteSources.empty())
        continue;
      SmallVector<OutEdge, 4> seedEdges;
      for (PacketDestOp dst : flow.getOps<PacketDestOp>())
        if (auto tileOp =
                dyn_cast_or_null<TileOp>(dst.getTile().getDefiningOp()))
          seedEdges.push_back(
              {tileOp.getTileID(), {dst.getBundle(), dst.getChannel()}, flow});
      traverseFromSeed(concreteSources, flow, seedEdges, std::nullopt);
    }

    for (const auto &[key, slotRules] : concreteRuleInputs) {
      TileID tid{std::get<0>(key), std::get<1>(key)};
      WireBundle srcBundle = std::get<2>(key);
      for (const SwitchRule &rule : slotRules) {
        if ((id & rule.mask) != rule.value)
          continue;
        // A masked rule matches ids its source may never send.
        if (!rule.outPorts.empty() && rule.mask == idMask) {
          SmallVector<OutEdge, 4> seedEdges;
          for (Port p : rule.outPorts)
            seedEdges.push_back({tid, p, rule.op});
          traverseFromSeed({srcBundle}, rule.op, seedEdges, std::nullopt);
        }
        break;
      }
    }

    // Concrete-source circuits (shim_mux, switchbox connect, aie.flow) claim
    // `id` only when traversal crosses a packet-switched op matching `id`.
    for (const CircuitSeed &seed : circuitSeeds) {
      if (seed.outEdge)
        traverseFromSeed({seed.srcBundle}, nullptr, {*seed.outEdge},
                         std::nullopt);
      else
        traverseFromSeed({seed.srcBundle}, nullptr, {}, seed.directInput);
    }

    for (size_t i : active) {
      PacketFlowOp flow = flows[i];
      bool hasConcreteSrc =
          llvm::any_of(flow.getOps<PacketSourceOp>(), [](PacketSourceOp s) {
            return !isTransitBundle(s.getBundle());
          });
      if (hasConcreteSrc)
        continue;
      bool hasDmaTrace = false;
      bool hasOtherConcrete = false;
      for (PacketDestOp d : flow.getOps<PacketDestOp>()) {
        WireBundle b = d.getBundle();
        if (b == WireBundle::DMATrace)
          hasDmaTrace = true;
        else if (!isTransitBundle(b) && b != WireBundle::TileControl)
          hasOtherConcrete = true;
      }
      if (!hasDmaTrace)
        continue;
      if (hasOtherConcrete && !reachedByTraceSource.contains(flow)) {
        result = failure();
        if (reportedMixed.insert(flow).second)
          flow->emitOpError()
              << "mixes trace and data traffic in one packet flow; split into "
                 "separate packet flows with distinct packet ids";
        continue;
      }
      claimId(id, PacketIdDomain::Trace, flow);
    }
    for (auto [ruleOp, hasOtherConcrete] : matchedTransitDmaTraceRules) {
      if (hasOtherConcrete && !reachedByTraceSource.contains(ruleOp)) {
        result = failure();
        if (reportedMixed.insert(ruleOp).second)
          ruleOp->emitOpError()
              << "mixes trace and data traffic in one packet flow; split into "
                 "separate packet flows with distinct packet ids";
        continue;
      }
      claimId(id, PacketIdDomain::Trace, ruleOp);
    }
  }

  for (RouteOp route : device.getOps<RouteOp>()) {
    if (PacketInfoAttr header = route.getPacketAttr();
        header && header.isAssigned())
      claimId(header.assignedId(), PacketIdDomain::Data, route);
  }

  for (ObjectFifoCreateOp fifo : device.getOps<ObjectFifoCreateOp>()) {
    if (PacketInfoAttr header = fifo.packetHeader();
        header && header.isAssigned())
      claimId(header.assignedId(), PacketIdDomain::Data, fifo);
  }

  device.walk([&](TracePacketOp packet) {
    if (std::optional<int32_t> id = packet.getId())
      claimId(*id, PacketIdDomain::Trace, packet);
  });

  return result;
}

PacketIdSpace::PacketIdSpace(DeviceOp device, bool reserveControllerIds)
    : max(static_cast<int>(device.getTargetModel().getMaxPacketId())) {
  if (reserveControllerIds ||
      AIEDialect::ReserveControllerPacketIdsAttrHelper(device.getContext())
          .isAttrPresent(device)) {
    for (auto [tile, id] :
         device.getTargetModel().getTileToControllerIdMap(true))
      reserved.insert(id);
    for (auto tile : device.getOps<TileOp>())
      if (auto id = tile->getAttrOfType<PacketInfoAttr>("controller_id");
          id && id.isAssigned())
        reserved.insert(id.assignedId());
  }
  device.walk([&](PacketFlowOp flow) {
    for (int id : matchedPacketIds(flow, max))
      taken.insert(id);
  });
  // An id a rule already matches would reach that rule's master too, at any
  // slave port the rule's rules sit on; an imported overlay's rules match
  // whole cubes of ids. Those carry control traffic, which uses the
  // controller-id scheme: they set ids aside as the reservation does.
  AIEDialect::IsCtrlPktOverlayAttrHelper overlayMarker(device.getContext());
  device.walk([&](PacketRuleOp rule) {
    auto &holder = overlayMarker.isAttrPresent(rule) ? reserved : taken;
    for (int id = 0; id <= max; ++id)
      if ((id & rule.maskInt()) == rule.valueInt())
        holder.insert(id);
  });
  device.walk([&](TracePacketOp packet) {
    if (std::optional<int32_t> id = packet.getId()) {
      taken.insert(*id);
    }
  });
  auto pinned = [&](PacketInfoAttr header) {
    if (header && header.isAssigned()) {
      taken.insert(header.assignedId());
    }
  };
  for (auto route : device.getOps<RouteOp>()) {
    pinned(route.getPacketAttr());
  }
  for (auto fifo : device.getOps<ObjectFifoCreateOp>()) {
    pinned(fifo.packetHeader());
  }
}

std::optional<int> PacketIdSpace::takeLowestFrom(int from) {
  for (int id = from; id <= max; id++) {
    if (!reserved.contains(id) && taken.insert(id).second) {
      return id;
    }
  }
  return std::nullopt;
}
