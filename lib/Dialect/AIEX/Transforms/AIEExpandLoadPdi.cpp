//===- AIEExpandLoadPdi.cpp -------------------------------------*- C++ -*-===//
//
// Copyright (C) 2025 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass expands `npu.load_pdi` operations that reference a device. There
// are two output modes, controlled by the `ctrl-pkt` option:
//
// 1. Default (ctrl-pkt=false): replaces each `load_pdi @device` with
//    a. an empty device PDI load (`load_pdi @empty_N`), which causes the
//       firmware to reset the device, and
//    b. an `aiex.npu.write_config @device`, whose register writes the NPU
//       translation emits (or, with inline-config, those writes as ops).
//    c. with teardown, an `aiex.npu.write_teardown @device` where it ends.
//    On AIE4 loading a PDI does not reset the array, so an empty device load
//    would reset nothing: an `aiex.npu.write_reset` takes its place.
// 2. With ctrl-pkt=true: replaces each `load_pdi @device` with
//    a. a `load_pdi @ctrl_pkt_overlay`, which configures the NPU to stream
//       further configuration as control packets, and
//    b. a sequence of `aiex.npu.control_packet` ops carrying the device's
//       configuration.
//
//===----------------------------------------------------------------------===//

#include "aie/Conversion/AIEToConfiguration/AIEToConfiguration.h"
#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIEX/AIEUtils.h"
#include "aie/Dialect/AIEX/IR/AIEXDialect.h"
#include "aie/Dialect/AIEX/Transforms/AIEXPasses.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Pass/Pass.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <map>
#include <set>

namespace xilinx::AIEX {
#define GEN_PASS_DEF_AIEEXPANDLOADPDI
#include "aie/Dialect/AIEX/Transforms/AIEXPasses.h.inc"
} // namespace xilinx::AIEX

#define DEBUG_TYPE "aie-expand-load-pdi"

using namespace mlir;
using namespace xilinx;
using namespace xilinx::AIEX;
using namespace xilinx::AIE;

namespace {

static AIE::DeviceOp controlOverlayOf(AIE::DeviceOp device) {
  auto ref = device.getOverlayAttr();
  return ref ? device->getParentOfType<ModuleOp>().lookupSymbol<AIE::DeviceOp>(
                   ref)
             : AIE::DeviceOp{};
}

using OverlayCopies = llvm::DenseMap<AIE::DeviceOp, AIE::DeviceOp>;

// Firmware caches the last PDI address, so consecutive resets alternate copies.
static AIE::DeviceOp overlayPreload(AIE::DeviceOp overlay, unsigned parity,
                                    OverlayCopies &copies) {
  if (!parity)
    return overlay;
  auto [it, inserted] = copies.try_emplace(overlay);
  if (!inserted)
    return it->second;
  auto copy = cast<AIE::DeviceOp>(overlay->clone());
  copy.setSymName((overlay.getSymName() + "_copy").str());
  SymbolTable(overlay->getParentOfType<ModuleOp>()).insert(copy);
  return it->second = copy;
}

// Control packets reach a tile only if `overlay` routes them to its
// TileControl port. `packets` are those of a reload or a teardown at `site`.
static LogicalResult
verifyOverlayReachesTiles(Operation *site, AIE::DeviceOp overlay,
                          iterator_range<Block::iterator> packets) {
  std::set<AIE::TileID> reached;
  overlay.walk([&](AIE::SwitchboxOp sb) {
    for (Operation &op : sb.getConnections().front()) {
      std::optional<AIE::Port> dest;
      if (auto master = dyn_cast<AIE::MasterSetOp>(op))
        dest = master.destPort();
      else if (auto connect = dyn_cast<AIE::ConnectOp>(op))
        dest = connect.destPort();
      if (dest == AIE::Port{AIE::WireBundle::TileControl, 0})
        reached.insert({sb.colIndex(), sb.rowIndex()});
    }
  });
  for (Operation &op : packets) {
    auto packet = dyn_cast<NpuControlPacketOp>(op);
    if (!packet)
      continue;
    AIE::TileID tile = packet.getTileFromAddr();
    if (reached.count(tile))
      continue;
    return site->emitError()
           << "control packets address tile (" << tile.col << ", " << tile.row
           << "), but @" << overlay.getSymName()
           << " routes no control packets to it";
  }
  return success();
}

// The empty device whose PDI load makes the firmware reset the array. `parity`
// alternates so that two consecutive loads never name the same PDI (see
// transformLoadPdi).
static AIE::DeviceOp getOrCreateEmptyDevice(ModuleOp moduleOp,
                                            AIE::AIEDevice deviceType,
                                            unsigned parity, Location loc) {
  std::string emptyName = "empty_" + std::to_string(parity);
  if (auto existing = moduleOp.lookupSymbol<AIE::DeviceOp>(emptyName)) {
    // Shared reset PDIs retain every load and trailing sequence's provenance.
    loc = FusedLoc::get(moduleOp.getContext(), {existing.getLoc(), loc});
    existing->setLoc(loc);
    existing.getRegion().front().getTerminator()->setLoc(loc);
    return existing;
  }

  OpBuilder builder(moduleOp.getContext());
  builder.setInsertionPointToStart(moduleOp.getBody());
  auto emptyDevice = AIE::DeviceOp::create(
      builder, loc, deviceType, builder.getStringAttr(emptyName), nullptr);
  emptyDevice.getRegion().emplaceBlock();
  builder.setInsertionPointToEnd(&emptyDevice.getRegion().front());
  AIE::EndOp::create(builder, loc);
  return emptyDevice;
}

// A control-packet reload: the load_pdi it replaces, the device it streams,
// and the overlay load ahead of it.
struct CtrlPktReload {
  NpuLoadPdiOp load;
  AIE::DeviceOp device;
  NpuLoadPdiOp preload;
  AIE::DeviceOp overlay;
};

// The ops of `block` strictly between `after` and `end`, where null means the
// block's start or end.
static iterator_range<Block::iterator>
opsBetween(Block *block, Operation *after, Operation *end) {
  return llvm::make_range(after ? std::next(after->getIterator())
                                : block->begin(),
                          end ? end->getIterator() : block->end());
}

// Set `builder` at the next load_pdi, or at the block's end if there is none.
static void setInsertionPointToSegmentEnd(OpBuilder &builder,
                                          NpuLoadPdiOp loadPdiOp) {
  Operation *op = loadPdiOp->getNextNode();
  while (op && !isa<NpuLoadPdiOp>(op) && !op->hasTrait<OpTrait::IsTerminator>())
    op = op->getNextNode();
  if (op)
    builder.setInsertionPoint(op);
  else
    builder.setInsertionPointToEnd(loadPdiOp->getBlock());
}

// A placed aiex.npu.write_reset, kept on AIE4 and otherwise lowered to the load
// of empty device `parity` with the replaced load's attributes.
struct PlacedReset {
  NpuWriteResetOp op;
  AIE::AIEDevice device;
  unsigned parity;
  IntegerAttr id, size, address;
};

static void placeReset(OpBuilder &builder, Location loc, AIE::AIEDevice device,
                       unsigned parity, SmallVectorImpl<PlacedReset> &resets,
                       IntegerAttr id = nullptr, IntegerAttr size = nullptr,
                       IntegerAttr address = nullptr) {
  resets.push_back({NpuWriteResetOp::create(builder, loc), device, parity, id,
                    size, address});
}

// Off AIE4, lowers each reset to the load of an empty device.
static void lowerResets(ModuleOp moduleOp, ArrayRef<PlacedReset> resets) {
  for (PlacedReset reset : resets) {
    if (isa<AIE::AIE4TargetModel>(AIE::getTargetModel(reset.device)))
      continue;
    OpBuilder builder(reset.op);
    AIE::DeviceOp emptyDevice = getOrCreateEmptyDevice(
        moduleOp, reset.device, reset.parity, reset.op.getLoc());
    NpuLoadPdiOp::create(builder, reset.op.getLoc(),
                         FlatSymbolRefAttr::get(emptyDevice.getSymNameAttr()),
                         reset.id, reset.size, reset.address,
                         /*expand_mode=*/
                         AIEX::ExpandModeAttr::get(builder.getContext(),
                                                   AIEX::ExpandMode::none));
    reset.op.erase();
  }
}

// Helper to transform a single load_pdi operation. Without `keepPreload` the
// reset or overlay load is left out. With `teardown` the configuration's
// teardown goes where it ends. A control packet configuration under teardown
// goes in here, its writes from `configData` and its teardown's from
// `teardownData`, in program order, since masked writes fold onto the control
// packets before them. Without teardown, control packets go in once every
// load_pdi is known (`ctrlPktReloads`), so a sequence's loads share them.
static LogicalResult
transformLoadPdi(NpuLoadPdiOp loadPdiOp, ModuleOp moduleOp, unsigned index,
                 AIEX::ExpandMode defaultMode, bool keepPreload, bool teardown,
                 AIEX::BlockwriteData *configData,
                 AIEX::BlockwriteData *teardownData,
                 SmallVectorImpl<CtrlPktReload> &ctrlPktReloads,
                 OverlayCopies &copies, SmallVectorImpl<PlacedReset> &resets) {
  OpBuilder builder(loadPdiOp);

  // Only process load_pdi ops that reference a device
  auto deviceRefAttr = loadPdiOp.getDeviceRefAttr();
  if (!deviceRefAttr) {
    return success();
  }

  // Per-op annotation takes precedence; fall back to pass default
  AIEX::ExpandMode mode = loadPdiOp.getExpandMode().value_or(defaultMode);
  bool ctrlPkt = (mode == AIEX::ExpandMode::ctrlpkt);

  // A kept configuration (aiex.configure {keep}) is configured as under
  // teardown but not torn down: later sequences run on it and tear it down.
  // Only control-packet teardown leaves the array as the next sequence finds
  // it; elsewhere a sequence ends on, or starts with, a reset.
  bool keep = loadPdiOp->hasAttr(AIEX::kKeepConfigurationAttr);
  if (keep && !(ctrlPkt && teardown))
    return loadPdiOp.emitError(
        "a kept configuration needs control-packet teardown expansion "
        "(ctrl-pkt=true teardown=true)");
  if (mode == AIEX::ExpandMode::none)
    return success();

  auto referencedDevice = moduleOp.lookupSymbol<AIE::DeviceOp>(deviceRefAttr);
  if (!referencedDevice) {
    loadPdiOp.emitError("Referenced symbol '")
        << deviceRefAttr.getValue() << "' is not a device";
    return failure();
  }

  AIE::DeviceOp overlay;
  if (ctrlPkt) {
    overlay = controlOverlayOf(referencedDevice);
    if (!overlay)
      return referencedDevice.emitOpError(
          "requires an overlay symbol reference for control-packet "
          "configuration");
  }

  // Consecutive preloads alternate between two PDIs with the same contents,
  // since the firmware skips a load of the PDI it loaded last.
  if (keepPreload) {
    if (ctrlPkt) {
      auto preloadRef = FlatSymbolRefAttr::get(
          overlayPreload(overlay, index % 2, copies).getSymNameAttr());
      NpuLoadPdiOp::create(builder, loadPdiOp.getLoc(), preloadRef,
                           /*id=*/nullptr, /*size=*/nullptr,
                           /*address=*/nullptr,
                           AIEX::ExpandModeAttr::get(builder.getContext(),
                                                     AIEX::ExpandMode::none));
    } else {
      placeReset(builder, loadPdiOp.getLoc(), referencedDevice.getDevice(),
                 index % 2, resets, loadPdiOp.getIdAttr(),
                 loadPdiOp.getSizeAttr(), loadPdiOp.getAddressAttr());
    }
  }
  Operation *beforeConfig = loadPdiOp->getPrevNode();

  if (!ctrlPkt) {
    NpuWriteConfigOp::create(builder, loadPdiOp.getLoc(), deviceRefAttr);
    if (teardown) {
      setInsertionPointToSegmentEnd(builder, loadPdiOp);
      NpuWriteTeardownOp::create(builder, loadPdiOp.getLoc(), deviceRefAttr);
    }
    loadPdiOp.erase();
    return success();
  }
  if (!teardown) {
    ctrlPktReloads.push_back({loadPdiOp, referencedDevice,
                              cast<NpuLoadPdiOp>(beforeConfig), overlay});
    return success();
  }

  auto outputType = AIEToConfigurationOutputType::ControlPacket;
  if (failed(xilinx::AIE::generateAndInsertConfigOps(
          builder, referencedDevice, *configData, /*clElfDir=*/"", outputType,
          /*skipCtrlPktOverlay=*/true))) {
    loadPdiOp.emitError("Failed to generate configuration operations");
    return failure();
  }
  auto config = opsBetween(loadPdiOp->getBlock(), beforeConfig, loadPdiOp);
  if (failed(verifyOverlayReachesTiles(loadPdiOp, overlay, config)))
    return failure();
  builder.setInsertionPoint(loadPdiOp->getBlock(), config.begin());
  SetDeviceOp::create(builder, loadPdiOp.getLoc(), deviceRefAttr);

  // Erase the load_pdi before inserting the teardown, so the teardown's masked
  // writes fold onto the configuration's writes instead of stopping at it.
  Location loc = loadPdiOp.getLoc();
  if (keep) {
    // the configuration's packets are through before the next sequence runs
    setInsertionPointToSegmentEnd(builder, loadPdiOp);
    loadPdiOp.erase();
    ControlPacketBarrierOp::create(builder, loc);
    return success();
  }
  setInsertionPointToSegmentEnd(builder, loadPdiOp);
  loadPdiOp.erase();
  if (failed(xilinx::AIE::generateAndInsertTeardownOps(
          builder, referencedDevice, *teardownData, outputType,
          /*skipCtrlPktOverlay=*/true))) {
    emitError(loc, "Failed to generate teardown operations");
    return failure();
  }
  ControlPacketBarrierOp::create(builder, loc);
  return success();
}

// The control-packet expansion relies on the overlay's PDI load to reset the
// array; on AIE4 it does not, and control packets cannot carry write_reset.
static LogicalResult
verifyPdiLoadResets(ModuleOp module, ArrayRef<NpuLoadPdiOp> loadPdiOps,
                    function_ref<AIEX::ExpandMode(NpuLoadPdiOp)> expandMode) {
  for (NpuLoadPdiOp loadPdiOp : loadPdiOps) {
    if (expandMode(loadPdiOp) != AIEX::ExpandMode::ctrlpkt)
      continue;
    auto dev = module.lookupSymbol<AIE::DeviceOp>(loadPdiOp.getDeviceRefAttr());
    if (dev && isa<AIE::AIE4TargetModel>(dev.getTargetModel()))
      return loadPdiOp.emitOpError()
             << "cannot be expanded to control packets on "
             << AIE::stringifyAIEArch(dev.getTargetModel().getTargetArch())
             << ": a PDI load does not reset the array, and control packets "
                "cannot carry the reset";
  }
  return success();
}

// The checks that need no expansion, so the pass fails before it changes the
// IR.
static LogicalResult
verifyExpansion(ModuleOp module, ArrayRef<NpuLoadPdiOp> loadPdiOps,
                function_ref<AIEX::ExpandMode(NpuLoadPdiOp)> expandMode,
                ArrayRef<bool> keepPreloads, bool teardown, bool initEntry) {
  if (initEntry && !teardown)
    return module.emitError(
        "aie-expand-load-pdi: init-entry requires teardown");
  if (initEntry)
    for (auto device : module.getOps<AIE::DeviceOp>())
      if (Operation *existing = device.lookupSymbol(initEntrySequenceName))
        return existing->emitOpError()
               << "is named '" << initEntrySequenceName
               << "', which aie-expand-load-pdi reserves under init-entry";
  for (NpuLoadPdiOp loadPdiOp : loadPdiOps) {
    if (expandMode(loadPdiOp) == AIEX::ExpandMode::none)
      continue;
    auto device = loadPdiOp->getParentOfType<AIE::DeviceOp>();
    if (!device ||
        device.getTargetModel().getTargetArch() != AIE::AIEArch::AIE4)
      continue;
    AIEX::CertPreemptOp preempt;
    device.walk([&](AIEX::CertPreemptOp op) {
      preempt = op;
      return WalkResult::interrupt();
    });
    if (preempt)
      return preempt.emitError(
          "cert.preempt cannot be combined with configuration written in "
          "line: restore replays only the section loaded last");
  }
  // A load left alone is a PDI load; an expanded one resets only through the
  // preload it gets.
  llvm::MapVector<AIE::RuntimeSequenceOp, SmallVector<AIEX::ConfigStep>> steps;
  for (auto [load, keepPreload] : llvm::zip_equal(loadPdiOps, keepPreloads)) {
    NpuLoadPdiOp loadPdiOp = load;
    if (auto seq = loadPdiOp->getParentOfType<AIE::RuntimeSequenceOp>()) {
      FlatSymbolRefAttr ref = loadPdiOp.getDeviceRefAttr();
      bool expanded = expandMode(loadPdiOp) != AIEX::ExpandMode::none;
      steps[seq].push_back(
          {loadPdiOp, expanded ? NpuLoadPdiOp() : loadPdiOp,
           expanded && keepPreload,
           ref ? module.lookupSymbol<AIE::DeviceOp>(ref) : nullptr});
    }
  }
  for (auto &[seq, seqSteps] : steps)
    if (failed(AIEX::checkResidentsSurvive(seq, seqSteps)))
      return failure();
  if (!teardown)
    return success();
  for (NpuLoadPdiOp loadPdiOp : loadPdiOps) {
    // A configuration is torn down before its block's next load_pdi, which a
    // load in a loop or branch may skip or repeat.
    Operation *parent = loadPdiOp->getParentOp();
    if (!isa<AIE::RuntimeSequenceOp>(parent))
      return loadPdiOp.emitOpError("with teardown, must be in the runtime "
                                   "sequence's body, not inside ")
             << parent->getName();
    if (expandMode(loadPdiOp) == AIEX::ExpandMode::none)
      continue;
    // write_teardown's verifier checks this too, but inline-config leaves no
    // write_teardown to verify.
    auto dev = module.lookupSymbol<AIE::DeviceOp>(loadPdiOp.getDeviceRefAttr());
    if (Operation *start = dev ? AIEX::findShimDmaStart(dev) : nullptr)
      return start->emitOpError(
          "starts a shim DMA channel, which teardown cannot stop");
  }
  return success();
}

struct AIEExpandLoadPdiPass
    : public xilinx::AIEX::impl::AIEExpandLoadPdiBase<AIEExpandLoadPdiPass> {
  using AIEExpandLoadPdiBase::AIEExpandLoadPdiBase;

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, memref::MemRefDialect, AIE::AIEDialect,
                    AIEX::AIEXDialect>();
  }

  void runOnOperation() override {
    auto module = getOperation();

    // Collect all load_pdi operations in program order;
    // need to collect once, then transform all collected ops;
    // since the transform inserts a new preload load_pdi, we can't transform
    // as we walk or it'd infinitely recurse.
    SmallVector<NpuLoadPdiOp> loadPdiOps;

    module.walk(
        [&](NpuLoadPdiOp loadPdiOp) { loadPdiOps.push_back(loadPdiOp); });

    // Map the legacy bool option to the new ExpandMode enum.
    AIEX::ExpandMode defaultMode =
        clCtrlPkt ? AIEX::ExpandMode::ctrlpkt : AIEX::ExpandMode::write32;

    auto expandMode = [&](NpuLoadPdiOp loadPdiOp) {
      return loadPdiOp.getDeviceRefAttr()
                 ? loadPdiOp.getExpandMode().value_or(defaultMode)
                 : AIEX::ExpandMode::none;
    };
    if (failed(verifyPdiLoadResets(module, loadPdiOps, expandMode)))
      return signalPassFailure();

    // Per enclosing runtime sequence, the parity of the FIRST and LAST of its
    // empty-device resets and of its overlay loads, plus the device type, and
    // the kind of its last load, which leaves the array as the next dispatch
    // finds it. `transformLoadPdi` picks the preload as `index % 2` over the
    // module-wide op order, and that order includes ops this pass skips, so a
    // sequence's first preload is not necessarily the even one and its parity
    // cannot be recovered from a count. Captured BEFORE transforming, which
    // erases the ops.
    using ArrayState = std::pair<AIEX::ExpandMode, FlatSymbolRefAttr>;
    struct PreloadParity {
      unsigned firstParity = 0;
      unsigned lastParity = 0;
      bool seen = false;
      AIE::AIEDevice device = {};
      AIE::DeviceOp firstOverlay, lastOverlay;
    };
    struct SequenceLoads {
      std::array<PreloadParity, 2> preloads;
      ArrayState last = {AIEX::ExpandMode::none, {}};
    };
    llvm::MapVector<AIE::RuntimeSequenceOp, SequenceLoads> sequences;
    for (auto [index, loadPdiOp] : llvm::enumerate(loadPdiOps)) {
      auto seq = loadPdiOp->getParentOfType<AIE::RuntimeSequenceOp>();
      if (!seq)
        continue;
      SequenceLoads &loads = sequences[seq];
      AIEX::ExpandMode mode = expandMode(loadPdiOp);
      loads.last = {mode, {}};
      if (mode == AIEX::ExpandMode::none)
        continue;
      auto dev =
          module.lookupSymbol<AIE::DeviceOp>(loadPdiOp.getDeviceRefAttr());
      if (!dev)
        continue;
      auto overlay = mode == AIEX::ExpandMode::ctrlpkt ? controlOverlayOf(dev)
                                                       : AIE::DeviceOp{};
      if (mode == AIEX::ExpandMode::ctrlpkt && !overlay) {
        dev.emitOpError("requires an overlay symbol reference for "
                        "control-packet configuration");
        return signalPassFailure();
      }
      loads.last.second = overlay ? dev.getOverlayAttr() : FlatSymbolRefAttr{};
      auto &entry = loads.preloads[mode == AIEX::ExpandMode::ctrlpkt];
      if (!entry.seen) {
        entry.firstParity = index % 2;
        entry.seen = true;
        entry.firstOverlay = overlay;
      }
      entry.lastParity = index % 2;
      entry.lastOverlay = overlay;
      entry.device = dev.getDevice();
    }

    // Teardown leaves the array ready for the next configuration of the same
    // kind, so only a sequence's first load, or one after a load of another
    // kind, needs its preload. A load this pass leaves alone sets up a
    // configuration no teardown undoes, so the load after it keeps its preload.
    // The host may dispatch a device's sequences in any order, so with an init
    // entry they start without a preload only if each ends torn down by the
    // same kind, and `reconfig_init` holds that kind's preload.
    llvm::MapVector<AIE::DeviceOp, ArrayState> initEntries;
    if (clInitEntry) {
      for (auto &[seq, loads] : sequences)
        initEntries.try_emplace(seq->getParentOfType<AIE::DeviceOp>(),
                                loads.last);
      for (auto &[seq, loads] : sequences) {
        auto device = seq->getParentOfType<AIE::DeviceOp>();
        auto *it = initEntries.find(device);
        if (it != initEntries.end() &&
            (loads.last.first == AIEX::ExpandMode::none ||
             loads.last != it->second))
          initEntries.erase(it);
      }
    }

    // A load gets a reset or overlay preload unless a teardown of the same kind
    // left the array ready for it.
    SmallVector<bool> keepPreloads;
    llvm::DenseMap<Operation *, std::optional<ArrayState>> arrayState;
    for (NpuLoadPdiOp loadPdiOp : loadPdiOps) {
      auto seq = loadPdiOp->getParentOfType<AIE::RuntimeSequenceOp>();
      std::optional<ArrayState> start;
      if (seq)
        if (auto *it = initEntries.find(seq->getParentOfType<AIE::DeviceOp>());
            it != initEntries.end())
          start = it->second;
      std::optional<ArrayState> &state =
          arrayState.try_emplace(seq, start).first->second;
      auto dev =
          loadPdiOp.getDeviceRefAttr()
              ? module.lookupSymbol<AIE::DeviceOp>(loadPdiOp.getDeviceRefAttr())
              : AIE::DeviceOp();
      auto mode = expandMode(loadPdiOp);
      ArrayState next = {mode, dev && mode == AIEX::ExpandMode::ctrlpkt
                                   ? dev.getOverlayAttr()
                                   : FlatSymbolRefAttr{}};
      keepPreloads.push_back(!clTeardown || state != next);
      // A kept configuration stays: a later load of the sequence needs its
      // preload. (Across sequences the host tears it down first, with
      // write_teardown {resident}, so the init entry's assumption holds.)
      if (loadPdiOp->hasAttr(AIEX::kKeepConfigurationAttr))
        next = {AIEX::ExpandMode::none, FlatSymbolRefAttr{}};
      state = next;
    }

    if (failed(verifyExpansion(module, loadPdiOps, expandMode, keepPreloads,
                               clTeardown, clInitEntry)))
      return signalPassFailure();

    OverlayCopies copies;
    SmallVector<CtrlPktReload> ctrlPktReloads;
    SmallVector<PlacedReset> resets;
    llvm::DenseMap<AIE::DeviceOp, AIEX::BlockwriteData> configData,
        teardownData;
    for (auto [idx, loadPdiOp] : llvm::enumerate(loadPdiOps)) {
      bool keepPreload = keepPreloads[idx];
      AIEX::BlockwriteData *config = nullptr, *teardown = nullptr;
      if (clTeardown && expandMode(loadPdiOp) == AIEX::ExpandMode::ctrlpkt) {
        auto device = loadPdiOp->getParentOfType<AIE::DeviceOp>();
        config =
            &configData.try_emplace(device, device, "loadpdi_").first->second;
        teardown = &teardownData.try_emplace(device, device, "teardown_")
                        .first->second;
      }
      if (failed(transformLoadPdi(loadPdiOp, module, idx, defaultMode,
                                  keepPreload, clTeardown, config, teardown,
                                  ctrlPktReloads, copies, resets))) {
        signalPassFailure();
        return;
      }
    }
    SmallVector<std::pair<Operation *, AIE::DeviceOp>> ctrlPktSites;
    for (CtrlPktReload &reload : ctrlPktReloads)
      ctrlPktSites.emplace_back(reload.load, reload.device);
    // Under control-packet teardown, a teardown of the configuration a
    // sequence starts on (write_teardown {resident}, after a kept configure)
    // goes as the device's teardown packets too, keeping the overlay's routes
    // as a configuration's own teardown does.
    SmallVector<NpuWriteTeardownOp> residents;
    if (clTeardown && defaultMode == AIEX::ExpandMode::ctrlpkt)
      module.walk([&](NpuWriteTeardownOp op) {
        auto dev = module.lookupSymbol<AIE::DeviceOp>(op.getDeviceRefAttr());
        if (!op.getResident() || !dev || !controlOverlayOf(dev))
          return;
        OpBuilder builder(op);
        SetDeviceOp::create(builder, op.getLoc(), op.getDeviceRefAttr());
        ctrlPktSites.emplace_back(op, dev);
        residents.push_back(op);
      });
    if (failed(AIE::insertConfigOps(
            ctrlPktSites, AIEToConfigurationOutputType::ControlPacket))) {
      signalPassFailure();
      return;
    }
    for (NpuWriteTeardownOp op : residents) {
      auto dev = module.lookupSymbol<AIE::DeviceOp>(op.getDeviceRefAttr());
      Operation *start = op->getPrevNode();
      while (!isa<SetDeviceOp>(start))
        start = start->getPrevNode();
      if (failed(verifyOverlayReachesTiles(
              op, controlOverlayOf(dev),
              opsBetween(op->getBlock(), start, op)))) {
        signalPassFailure();
        return;
      }
      OpBuilder builder(op);
      ControlPacketBarrierOp::create(builder, op.getLoc());
      op.erase();
    }
    for (CtrlPktReload &reload : ctrlPktReloads) {
      auto config =
          opsBetween(reload.load->getBlock(), reload.preload, reload.load);
      if (failed(
              verifyOverlayReachesTiles(reload.load, reload.overlay, config))) {
        signalPassFailure();
        return;
      }
      OpBuilder builder(reload.load->getBlock(), config.begin());
      SetDeviceOp::create(
          builder, reload.load.getLoc(),
          FlatSymbolRefAttr::get(reload.device.getSymNameAttr()));
      reload.load.erase();
    }
    for (auto [device, kind] : initEntries) {
      OpBuilder builder(device.getContext());
      builder.setInsertionPoint(
          *device.getOps<AIE::RuntimeSequenceOp>().begin());
      auto init = AIE::RuntimeSequenceOp::create(
          builder, device.getLoc(),
          builder.getStringAttr(initEntrySequenceName), BoolAttr{},
          AIE::TraceBufferAttr{}, ArrayAttr{}, ArrayAttr{});
      builder.setInsertionPointToStart(&init.getBody().emplaceBlock());
      if (kind.first == AIEX::ExpandMode::ctrlpkt)
        NpuLoadPdiOp::create(builder, device.getLoc(), kind.second,
                             /*id=*/nullptr, /*size=*/nullptr,
                             /*address=*/nullptr,
                             /*expand_mode=*/
                             AIEX::ExpandModeAttr::get(builder.getContext(),
                                                       AIEX::ExpandMode::none));
      else
        placeReset(builder, device.getLoc(), device.getDevice(), 0, resets);
    }

    // Under teardown a skipped preload follows only torn-down configurations
    // (write_config's verifier checks this for resets), so nothing needs the
    // append.
    //
    // The `index % 2` alternation above keeps two consecutive preloads on
    // different PDIs WITHIN a sequence. But the host re-runs the whole sequence
    // on every dispatch, so the alternation has to hold across that boundary
    // too. When a sequence's last preload lands on the same PDI as its first,
    // the firmware caches the address and no-ops the next dispatch's first
    // load, and the configuration that follows lands on a device that was never
    // reset. That is silent -- the first dispatch is correct and later ones
    // return non-deterministic garbage.
    //
    // Append one more preload, of the parity opposite the last one, so the
    // sequence ends somewhere its own start will not repeat. The empty PDI is a
    // few hundred bytes, so the cost is negligible next to the configuration it
    // guards. An AIE4 reset is written, not loaded, so it is never skipped and
    // needs no append.
    if (!clTeardown) {
      for (auto &[seq, loads] : sequences) {
        for (auto [ctrlPkt, info] : llvm::enumerate(loads.preloads)) {
          if (!info.seen || info.firstParity != info.lastParity ||
              info.firstOverlay != info.lastOverlay)
            continue;
          if (!ctrlPkt &&
              isa<AIE::AIE4TargetModel>(AIE::getTargetModel(info.device)))
            continue;
          unsigned parity = 1 - info.lastParity;
          OpBuilder builder(seq.getContext());
          Block &body = seq.getBody().front();
          if (!body.empty() && body.back().hasTrait<OpTrait::IsTerminator>())
            builder.setInsertionPoint(&body.back());
          else
            builder.setInsertionPointToEnd(&body);
          if (ctrlPkt) {
            auto preloadRef = FlatSymbolRefAttr::get(
                overlayPreload(info.lastOverlay, parity, copies)
                    .getSymNameAttr());
            NpuLoadPdiOp::create(builder, seq.getLoc(), preloadRef,
                                 /*id=*/nullptr, /*size=*/nullptr,
                                 /*address=*/nullptr,
                                 /*expand_mode=*/
                                 AIEX::ExpandModeAttr::get(
                                     seq.getContext(), AIEX::ExpandMode::none));
          } else {
            placeReset(builder, seq.getLoc(), info.device, parity, resets);
          }
        }
      }
    }

    lowerResets(module, resets);
    if (clInlineConfig && failed(AIE::inlineWriteConfigs(module)))
      return signalPassFailure();
  }
};

} // namespace

std::unique_ptr<mlir::OperationPass<mlir::ModuleOp>>
xilinx::AIEX::createAIEExpandLoadPdiPass() {
  return std::make_unique<AIEExpandLoadPdiPass>();
}
