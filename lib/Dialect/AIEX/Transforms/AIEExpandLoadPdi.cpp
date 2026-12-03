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
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/CheckedArithmetic.h"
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

// A control-packet reload reaches a tile only if `overlay` routes control
// packets to its TileControl port. `packets` are the reload's.
static LogicalResult
verifyOverlayReachesTiles(NpuLoadPdiOp loadPdiOp, AIE::DeviceOp overlay,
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
    AIE::TileID tile{static_cast<int>(packet.getColumnFromAddr()),
                     static_cast<int>(packet.getRowFromAddr())};
    if (reached.count(tile))
      continue;
    return loadPdiOp.emitError()
           << "a control-packet reload configures tile (" << tile.col << ", "
           << tile.row << "), but @" << overlay.getSymName()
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

// The first `aie.dma_start` or `aie.dma` sending from one of `device`'s tile or
// memtile DMAs whose BD chain loops without end, or null. A loop runs without
// end when no lock it waits on runs short: every lock count it takes, the BDs
// of such loops and the cores' loops without end give back (a lockless loop,
// as a buffer kept on chip streams, takes none; a core looping on what a DMA
// that runs out gives runs out too). When a run ends, the stream switches and
// DMAs still hold words such a loop sent that nothing took, and no teardown
// clears them.
static Operation *findEndlessSend(AIE::DeviceOp device) {
  // `start` is the DMA's sending op; a core's loop has none.
  struct Loop {
    Operation *start;
    llvm::DenseMap<Value, int64_t> net;
  };
  SmallVector<Loop> loops;
  auto count = [](Loop &loop, AIE::UseLockOp use, int64_t times) {
    APInt value;
    if (!matchPattern(use.getValue(), m_ConstantInt(&value)))
      return;
    bool takes = use.acquireGE() && use.getAcqEn();
    if (!use.release() && !takes)
      return;
    std::optional<int64_t> moved =
        llvm::checkedMul(times, takes ? -value.getSExtValue()
                                      : value.getSExtValue());
    int64_t &net = loop.net[use.getLock()];
    if (std::optional<int64_t> sum = moved ? llvm::checkedAdd(net, *moved)
                                           : std::nullopt)
      net = *sum;
  };
  device.walk([&](Operation *op) {
    if (!isa<AIE::MemOp, AIE::MemTileDMAOp>(op->getParentOp()))
      return;
    if (auto dma = dyn_cast<AIE::DMAOp>(op)) {
      if (dma.getChannelDir() != AIE::DMAChannelDir::MM2S || !dma.getLoop())
        return;
      Loop &loop = loops.emplace_back(Loop{op, {}});
      for (Region &bd : dma.getBds())
        for (auto use : bd.front().getOps<AIE::UseLockOp>())
          count(loop, use, 1);
      return;
    }
    auto start = dyn_cast<AIE::DMAStartOp>(op);
    if (!start || start.getChannelDir() != AIE::DMAChannelDir::MM2S)
      return;
    llvm::SetVector<Block *> chain;
    Block *bd = start.getDest();
    while (bd && chain.insert(bd)) {
      auto next = dyn_cast<AIE::NextBDOp>(bd->getTerminator());
      bd = next ? next.getDest() : nullptr;
    }
    if (!bd)
      return;
    Loop &loop = loops.emplace_back(Loop{op, {}});
    for (Block *looped : llvm::make_range(llvm::find(chain, bd), chain.end()))
      for (auto use : looped->getOps<AIE::UseLockOp>())
        count(loop, use, 1);
  });
  // A core loops without end on blocks each branching only to the next, as a
  // BD chain loops, or in an scf.while whose condition is a constant true. One
  // pass runs a use_lock in those blocks once, or as often as the scf.for of
  // constant trips around it say; one under anything else may not run, so it
  // is not counted.
  auto countPass = [&](ArrayRef<Block *> pass) {
    Loop &loop = loops.emplace_back(Loop{nullptr, {}});
    for (Block *block : pass)
      block->walk([&](AIE::UseLockOp use) {
        int64_t times = 1;
        for (Operation *cur = use; !llvm::is_contained(pass, cur->getBlock());
             cur = cur->getParentOp()) {
          auto forOp = dyn_cast<scf::ForOp>(cur->getParentOp());
          std::optional<APInt> trips =
              forOp && cur->getBlock() == forOp.getBody()
                  ? forOp.getStaticTripCount()
                  : std::nullopt;
          std::optional<int64_t> product =
              trips && !trips->isNegative()
                  ? llvm::checkedMul(times, trips->getSExtValue())
                  : std::nullopt;
          if (!product)
            return;
          times = *product;
        }
        count(loop, use, times);
      });
  };
  for (AIE::CoreOp core : device.getOps<AIE::CoreOp>()) {
    llvm::SetVector<Block *> chain;
    Block *block = &core.getBody().front();
    while (block && chain.insert(block))
      block = block->getNumSuccessors() == 1 ? block->getSuccessor(0) : nullptr;
    if (block)
      countPass(SmallVector<Block *>(
          llvm::make_range(llvm::find(chain, block), chain.end())));
    core.walk([&](scf::WhileOp loop) {
      if (matchPattern(loop.getConditionOp().getCondition(), m_One()))
        countPass({&loop.getBefore().front(), &loop.getAfter().front()});
    });
  }
  // Drop each loop that takes more of a lock than the remaining loops give,
  // until every lock the rest take, they give back.
  for (size_t kept = 0; kept != loops.size();) {
    kept = loops.size();
    llvm::DenseMap<Value, int64_t> total;
    for (Loop &loop : loops)
      for (auto [lock, net] : loop.net)
        total[lock] += net;
    llvm::erase_if(loops, [&](Loop &loop) {
      return llvm::any_of(loop.net, [&](auto lockNet) {
        return lockNet.second < 0 && total[lockNet.first] < 0;
      });
    });
  }
  auto sending = llvm::find_if(loops, [](Loop &loop) { return loop.start; });
  return sending == loops.end() ? nullptr : sending->start;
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

// Ends `seq` with a preload the pass leaves alone: a load of `overlayLoad`,
// or without one a reset placed for empty device `parity`.
static void appendPreload(AIE::RuntimeSequenceOp seq,
                          FlatSymbolRefAttr overlayLoad, AIE::AIEDevice device,
                          unsigned parity,
                          SmallVectorImpl<PlacedReset> &resets) {
  OpBuilder builder(seq.getContext());
  Block &body = seq.getBody().front();
  if (!body.empty() && body.back().hasTrait<OpTrait::IsTerminator>())
    builder.setInsertionPoint(&body.back());
  else
    builder.setInsertionPointToEnd(&body);
  if (!overlayLoad) {
    placeReset(builder, seq.getLoc(), device, parity, resets);
    return;
  }
  NpuLoadPdiOp::create(
      builder, seq.getLoc(), overlayLoad, /*id=*/nullptr, /*size=*/nullptr,
      /*address=*/nullptr,
      /*expand_mode=*/
      AIEX::ExpandModeAttr::get(seq.getContext(), AIEX::ExpandMode::none));
}

// Helper to transform a single load_pdi operation. Without `keepPreload` the
// reset or overlay load is left out, and `after` names the torn-down
// configuration the array then holds, whose unchanged core programs stay
// loaded (aiex.npu.write_config's `after`). With `teardown` the configuration's
// teardown goes where it ends, unless `undrained`, where the reset after it
// clears what it left instead. A control packet configuration under teardown
// goes in here, its writes from `configData` and its teardown's from
// `teardownData`, in program order, since masked writes fold onto the control
// packets before them. Without teardown, control packets go in once every
// load_pdi is known (`ctrlPktReloads`), so a sequence's loads share them.
static LogicalResult transformLoadPdi(
    NpuLoadPdiOp loadPdiOp, ModuleOp moduleOp, unsigned parity,
    AIEX::ExpandMode defaultMode, bool keepPreload, AIE::DeviceOp after,
    bool teardown, bool undrained, AIEX::BlockwriteData *configData,
    AIEX::BlockwriteData *teardownData,
    SmallVectorImpl<CtrlPktReload> &ctrlPktReloads, OverlayCopies &copies,
    SmallVectorImpl<PlacedReset> &resets) {
  OpBuilder builder(loadPdiOp);

  // Only process load_pdi ops that reference a device
  auto deviceRefAttr = loadPdiOp.getDeviceRefAttr();
  if (!deviceRefAttr) {
    return success();
  }

  // Per-op annotation takes precedence; fall back to pass default
  AIEX::ExpandMode mode = loadPdiOp.getExpandMode().value_or(defaultMode);
  if (mode == AIEX::ExpandMode::none)
    return success();
  bool ctrlPkt = (mode == AIEX::ExpandMode::ctrlpkt);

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
          overlayPreload(overlay, parity, copies).getSymNameAttr());
      NpuLoadPdiOp::create(builder, loadPdiOp.getLoc(), preloadRef,
                           /*id=*/nullptr, /*size=*/nullptr,
                           /*address=*/nullptr,
                           AIEX::ExpandModeAttr::get(builder.getContext(),
                                                     AIEX::ExpandMode::none));
    } else {
      placeReset(builder, loadPdiOp.getLoc(), referencedDevice.getDevice(),
                 parity, resets, loadPdiOp.getIdAttr(),
                 loadPdiOp.getSizeAttr(), loadPdiOp.getAddressAttr());
    }
  }
  Operation *beforeConfig = loadPdiOp->getPrevNode();

  if (!ctrlPkt) {
    NpuWriteConfigOp::create(
        builder, loadPdiOp.getLoc(), deviceRefAttr,
        after ? FlatSymbolRefAttr::get(after.getSymNameAttr()) : nullptr);
    if (teardown && !undrained) {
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
          /*skipCtrlPktOverlay=*/true, after))) {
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
  setInsertionPointToSegmentEnd(builder, loadPdiOp);
  loadPdiOp.erase();
  if (!undrained && failed(xilinx::AIE::generateAndInsertTeardownOps(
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
                ArrayRef<bool> keepPreloads, ArrayRef<Operation *> undrainedBy,
                const llvm::MapVector<AIE::RuntimeSequenceOp, Operation *>
                    &endsUndrained,
                bool teardown, bool initEntry) {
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
  // preload it gets. A sequence whose last configuration sends without end
  // resets at its end.
  llvm::MapVector<AIE::RuntimeSequenceOp, SmallVector<AIEX::ConfigStep>> steps;
  for (auto [load, keepPreload, undrained] :
       llvm::zip_equal(loadPdiOps, keepPreloads, undrainedBy)) {
    NpuLoadPdiOp loadPdiOp = load;
    if (auto seq = loadPdiOp->getParentOfType<AIE::RuntimeSequenceOp>()) {
      FlatSymbolRefAttr ref = loadPdiOp.getDeviceRefAttr();
      bool expanded = expandMode(loadPdiOp) != AIEX::ExpandMode::none;
      steps[seq].push_back(
          {loadPdiOp, expanded ? NpuLoadPdiOp() : loadPdiOp,
           expanded && keepPreload,
           ref ? module.lookupSymbol<AIE::DeviceOp>(ref) : nullptr,
           undrained});
    }
  }
  for (auto [seq, undrained] : endsUndrained)
    steps[seq].push_back(
        {seq, NpuLoadPdiOp(), true, AIE::DeviceOp(), undrained});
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

    // No teardown clears the words a DMA sending without end left in the stream
    // switches and DMAs, so its configuration is not torn down, and a reset
    // follows it as without teardown.
    llvm::DenseMap<AIE::DeviceOp, Operation *> endlessSends;
    auto endlessSend = [&](AIE::DeviceOp dev) -> Operation * {
      if (!dev)
        return nullptr;
      auto [it, inserted] = endlessSends.try_emplace(dev);
      if (inserted)
        it->second = findEndlessSend(dev);
      return it->second;
    };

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
      AIE::DeviceOp lastDevice;
      // Whether a configuration it loads sends without end, under teardown.
      bool undrained = false;
    };
    llvm::MapVector<AIE::RuntimeSequenceOp, SequenceLoads> sequences;
    for (auto [index, loadPdiOp] : llvm::enumerate(loadPdiOps)) {
      auto seq = loadPdiOp->getParentOfType<AIE::RuntimeSequenceOp>();
      if (!seq)
        continue;
      SequenceLoads &loads = sequences[seq];
      AIEX::ExpandMode mode = expandMode(loadPdiOp);
      loads.last = {mode, {}};
      loads.lastDevice = {};
      if (mode == AIEX::ExpandMode::none)
        continue;
      auto dev =
          module.lookupSymbol<AIE::DeviceOp>(loadPdiOp.getDeviceRefAttr());
      if (!dev)
        continue;
      loads.lastDevice = dev;
      loads.undrained |= clTeardown && endlessSend(dev);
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
    // same kind, and `reconfig_init` holds that kind's preload. A sequence that
    // loads a configuration sending without end keeps a reset after it, which
    // the firmware skips on the next dispatch unless another reset comes
    // between, so its first load keeps its preload.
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
             loads.last != it->second || loads.undrained))
          initEntries.erase(it);
      }
    }

    // A load gets a reset or overlay preload unless a teardown of the same kind
    // left the array ready for it.
    SmallVector<bool> keepPreloads;
    // The preload's PDI of two alternating copies: one the firmware did not
    // load last, where a teardown that cannot drain keeps the preload.
    SmallVector<unsigned> parities;
    // The DMA sending without end in the configuration before, where it keeps
    // the preload.
    SmallVector<Operation *> undrainedBy;
    // Without its preload, a load follows the torn-down configuration of its
    // sequence's load before it, if the sequence has one.
    SmallVector<AIE::DeviceOp> afters;
    llvm::DenseMap<Operation *, AIE::DeviceOp> lastConfigured;
    llvm::DenseMap<Operation *, std::optional<ArrayState>> arrayState;
    llvm::DenseMap<Operation *, unsigned> lastParity;
    for (auto [index, loadPdiOp] : llvm::enumerate(loadPdiOps)) {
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
      AIE::DeviceOp &last = lastConfigured[seq];
      Operation *undrained =
          clTeardown && state == next ? endlessSend(last) : nullptr;
      keepPreloads.push_back(!clTeardown || state != next || undrained);
      undrainedBy.push_back(undrained);
      auto it = lastParity.find(seq);
      parities.push_back(undrained && it != lastParity.end() ? 1 - it->second
                                                             : index % 2);
      if (keepPreloads.back() && mode != AIEX::ExpandMode::none)
        lastParity[seq] = parities.back();
      afters.push_back(keepPreloads.back() ? AIE::DeviceOp() : last);
      last = mode == AIEX::ExpandMode::none ? AIE::DeviceOp() : dev;
      state = next;
    }

    // A sequence whose last configuration sends without end ends in a reset,
    // so the next dispatch finds no word of it, whatever it starts with.
    llvm::MapVector<AIE::RuntimeSequenceOp, Operation *> endsUndrained;
    if (clTeardown)
      for (auto &[seq, loads] : sequences)
        if (Operation *undrained = endlessSend(loads.lastDevice))
          endsUndrained[seq] = undrained;

    if (failed(verifyExpansion(module, loadPdiOps, expandMode, keepPreloads,
                               undrainedBy, endsUndrained, clTeardown,
                               clInitEntry)))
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
      FlatSymbolRefAttr ref = loadPdiOp.getDeviceRefAttr();
      bool undrained =
          clTeardown && ref &&
          endlessSend(module.lookupSymbol<AIE::DeviceOp>(ref));
      if (failed(transformLoadPdi(loadPdiOp, module, parities[idx],
                                  defaultMode, keepPreload, afters[idx],
                                  clTeardown, undrained, config, teardown,
                                  ctrlPktReloads, copies, resets))) {
        signalPassFailure();
        return;
      }
    }
    SmallVector<std::pair<Operation *, AIE::DeviceOp>> ctrlPktSites;
    for (CtrlPktReload &reload : ctrlPktReloads)
      ctrlPktSites.emplace_back(reload.load, reload.device);
    if (failed(AIE::insertConfigOps(
            ctrlPktSites, AIEToConfigurationOutputType::ControlPacket))) {
      signalPassFailure();
      return;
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
    // (write_config's verifier checks this for resets), or the reset that ends
    // a sequence whose last configuration sends without end, of the copy the
    // firmware did not load last.
    if (clTeardown) {
      for (auto [seq, undrained] : endsUndrained) {
        SequenceLoads &loads = sequences[seq];
        unsigned parity = 1 - lastParity.lookup(seq);
        appendPreload(
            seq,
            loads.last.first == AIEX::ExpandMode::ctrlpkt
                ? FlatSymbolRefAttr::get(
                      overlayPreload(controlOverlayOf(loads.lastDevice), parity,
                                     copies)
                          .getSymNameAttr())
                : FlatSymbolRefAttr(),
            loads.lastDevice.getDevice(), parity, resets);
      }
    }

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
          appendPreload(seq,
                        ctrlPkt ? FlatSymbolRefAttr::get(
                                      overlayPreload(info.lastOverlay, parity,
                                                     copies)
                                          .getSymNameAttr())
                                : FlatSymbolRefAttr(),
                        info.device, parity, resets);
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
