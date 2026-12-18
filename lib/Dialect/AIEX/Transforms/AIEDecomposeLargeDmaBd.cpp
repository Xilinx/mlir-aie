//===- AIEDecomposeLargeDmaBd.cpp -------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Decomposes oversized non-contiguous aiex.npu.dma_memcpy_nd ops and task-path
// aie.dma_bd ops into one or more hardware-legal ND transfers before
// aie-dma-to-npu / aie-dma-tasks-to-npu lowering.
//
//===----------------------------------------------------------------------===//

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIEX/IR/AIEXDialect.h"
#include "aie/Dialect/AIEX/Transforms/AIEXPasses.h"
#include "aie/Dialect/AIEX/Utils/DmaDecomposition.h"
#include "aie/Dialect/AIEX/Utils/DmaQueueModel.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/raw_ostream.h"

#include <limits>
#include <numeric>
#include <set>
#include <string>

namespace xilinx::AIEX {
#define GEN_PASS_DEF_AIEDECOMPOSELARGEDMABD
#include "aie/Dialect/AIEX/Transforms/AIEXPasses.h.inc"
} // namespace xilinx::AIEX

using namespace mlir;
using namespace xilinx;
using namespace xilinx::AIEX;

namespace {

// `op`'s pattern, innermost first, when its offsets, sizes and strides are
// constant.
static std::optional<NdDmaPattern> constantPattern(NpuDmaMemcpyNdOp op) {
  std::optional<SmallVector<int64_t>> offsets =
      getConstantIntValues(op.getMixedOffsets());
  std::optional<SmallVector<int64_t>> sizes =
      getConstantIntValues(op.getMixedSizes());
  std::optional<SmallVector<int64_t>> strides =
      getConstantIntValues(op.getMixedStrides());
  if (!offsets || !sizes || !strides)
    return std::nullopt;
  NdDmaPattern pattern;
  pattern.offsets.assign(offsets->rbegin(), offsets->rend());
  pattern.sizes.assign(sizes->rbegin(), sizes->rend());
  pattern.strides.assign(strides->rbegin(), strides->rend());
  return pattern;
}

// `op`'s pattern, innermost first as [d0, d1, d2, d3, iteration], when the BD
// runs it with a d3: on a tile with a d3, five constant entries, or four
// beside the iteration attribute, whose length covers d0..d3 and the d0..d2
// padding. d3 has no pad field.
struct D3Pattern {
  SmallVector<int64_t, 4> sizes, strides;
  int64_t len;
};
static std::optional<D3Pattern>
d3Pattern(AIE::DMABDOp op, const AIE::AIETargetModel &tm, int col, int row) {
  std::optional<AIE::BDIterationAttr> iter = op.getIteration();
  size_t numDims = op.getMixedSizes().size();
  if (!tm.hasBdD3AddressDim(col, row) ||
      (numDims != kNdDmaDims + 1 && (!iter || numDims != kNdDmaDims)) ||
      (op.getOffset() && !op.getConstantOffset()))
    return std::nullopt;
  std::optional<SmallVector<int64_t>> outerSizes =
      getConstantIntValues(op.getMixedSizes());
  std::optional<SmallVector<int64_t>> outerStrides =
      getConstantIntValues(op.getMixedStrides());
  if (!outerSizes || !outerStrides)
    return std::nullopt;
  D3Pattern p;
  p.sizes.assign(outerSizes->rbegin(), outerSizes->rend());
  p.strides.assign(outerStrides->rbegin(), outerStrides->rend());
  if (iter) {
    p.sizes.push_back(iter->getSize());
    p.strides.push_back(iter->getStride());
  }
  auto bufferType = op.getBuffer().getType();
  std::optional<int64_t> len;
  if (op.hasLen())
    len = op.getConstantLen();
  else if (bufferType.hasStaticShape())
    len = bufferType.getNumElements();
  int64_t extent = p.sizes[3];
  ArrayRef<AIE::BDPadLayoutAttr> pads =
      op.getPadDimensions().value_or(ArrayRef<AIE::BDPadLayoutAttr>{});
  for (unsigned i = 0; i < 3; ++i) {
    int64_t padded = p.sizes[i];
    if (i < pads.size()) {
      AIE::BDPadLayoutAttr pad = pads[pads.size() - 1 - i];
      padded += pad.getConstPadBefore() + pad.getConstPadAfter();
    }
    extent *= padded;
  }
  if (!len || *len != extent)
    return std::nullopt;
  p.len = *len;
  // The lowering drops a unit d3, so its stride is never checked or used.
  if (p.sizes[3] == 1)
    p.strides[3] = 0;
  return p;
}

// Whether one BD with a d3 holds `op` as it is. NdDmaPattern has no d3 slot,
// so decomposing makes d3 an iteration.
static bool fitsWithD3(AIE::DMABDOp op, const AIE::AIETargetModel &tm, int col,
                       int row) {
  std::optional<D3Pattern> p = d3Pattern(op, tm, col, row);
  if (!p)
    return false;
  uint64_t lenGranules = static_cast<uint64_t>(p->len) *
                         op.getBufferElementTypeWidthInBytes() * 8 /
                         tm.getAddressGenGranularity();
  if (lenGranules > tm.getDmaBdMaxLen(col, row))
    return false;
  auto bufferType = op.getBuffer().getType();
  SmallVector<int64_t, 4> hwSizes(5), hwStrides(5);
  getHardwareStridesWraps(tm, op, col, row, bufferType, p->sizes, p->strides,
                          hwSizes, hwStrides);
  // A padded BD leaves linear mode, as in the lowering.
  bool linear = !op.getPadDimensions().has_value() &&
                isLinearModeD3Transfer(tm, col, row, p->sizes, p->strides);
  ScopedDiagnosticHandler quiet(op->getContext(),
                                [](Diagnostic &) { return success(); });
  return succeeded(verifyStridesWraps(
      op, [&] { return mlir::emitError(op->getLoc()); }, bufferType, col, row,
      p->sizes, p->strides, hwSizes, hwStrides, linear));
}

static SmallVector<int64_t, 4> toOuter(ArrayRef<int64_t> inner) {
  return llvm::map_to_vector(llvm::reverse(inner), [](int64_t v) { return v; });
}

static int64_t flatOffsetFromPattern(int64_t baseFlatOffset,
                                     const NdDmaPattern &pattern) {
  int64_t flat = baseFlatOffset + pattern.baseOffset;
  for (unsigned k = 0; k < 4; ++k)
    flat += pattern.offsets[k] * pattern.strides[k];
  return flat;
}

static int64_t lenFromInnermost3(ArrayRef<int64_t> sizesInnermostFirst) {
  int64_t len = 1;
  for (unsigned i = 0; i < 3; ++i)
    len *= sizesInnermostFirst[i];
  return len;
}

static AIE::BDDimLayoutArrayAttr outerDimsAttr(MLIRContext *ctx,
                                               ArrayRef<int64_t> outerSizes,
                                               ArrayRef<int64_t> outerStrides) {
  SmallVector<AIE::BDDimLayoutAttr> dims;
  dims.reserve(outerSizes.size());
  for (auto [s, t] : llvm::zip(outerSizes, outerStrides))
    dims.push_back(AIE::BDDimLayoutAttr::get(ctx, static_cast<uint32_t>(s),
                                             static_cast<uint32_t>(t)));
  return AIE::BDDimLayoutArrayAttr::get(ctx, dims);
}

static void updateTaskBdInPlace(AIE::DMABDOp bd, int32_t offset, int32_t len,
                                ArrayRef<int64_t> outerSizes,
                                ArrayRef<int64_t> outerStrides) {
  bd.getOffsetMutable().clear();
  bd.setStaticOffset(offset);
  bd.getLenMutable().clear();
  bd.setStaticLen(len);
  bd.getSizesMutable().clear();
  bd.getStridesMutable().clear();
  bd.setStaticSizes(DenseI64ArrayAttr::get(bd.getContext(), outerSizes));
  bd.setStaticStrides(DenseI64ArrayAttr::get(bd.getContext(), outerStrides));
}

static AIE::DMABDOp createTaskBd(RewriterBase &rewriter, Location loc,
                                 AIE::DMABDOp tmpl, int32_t offset, int32_t len,
                                 ArrayRef<int64_t> outerSizes,
                                 ArrayRef<int64_t> outerStrides) {
  auto dims = outerDimsAttr(rewriter.getContext(), outerSizes, outerStrides);
  auto bd =
      AIE::DMABDOp::create(rewriter, loc, tmpl.getBuffer(), offset, len, dims);
  if (tmpl.getPacketAttr())
    bd.setPacketAttr(tmpl.getPacketAttr());
  if (tmpl.getBurstLengthAttr())
    bd.setBurstLengthAttr(tmpl.getBurstLengthAttr());
  if (tmpl.getAxcacheAttr())
    bd.setAxcacheAttr(tmpl.getAxcacheAttr());
  if (tmpl.getOffsetParameterAttr())
    bd.setOffsetParameterAttr(tmpl.getOffsetParameterAttr());
  // out_of_order_id is not copied because slicing an OoO BD is rejected above.
  return bd;
}

// How many executions one pass over a task BD's pattern takes: one per index
// of its iteration dimensions, all of them past d2.
static int64_t iterationCount(const NdDmaPattern &pattern) {
  int64_t count = 1;
  for (int64_t size : llvm::drop_begin(pattern.sizes, 3))
    count *= size;
  return count;
}

// The factor by which decomposition scaled the executions of a pass, num/den
// in lowest terms: a pass over the original takes `iterations` executions,
// and over `after` one per index of its iteration dimension. Below one, the
// executions merged, `after`'s inner dimensions taking in one the original
// iterated over.
struct IterationScale {
  int64_t num = 1;
  int64_t den = 1;

  bool isOne() const { return num == den; }
  // Whether `runs` executions of the original are whole executions of the
  // rewrite.
  bool divides(int64_t runs) const { return runs % den == 0; }
  int64_t apply(int64_t runs) const { return runs / den * num; }
  std::string str() const {
    return den == 1 ? std::to_string(num)
                    : std::to_string(num) + "/" + std::to_string(den);
  }
};

// `execFactor` is how many executions of the decomposition one execution of
// the original takes beyond the iteration dimensions: its d3 size where it
// runs d0..d3 in one, else 1.
static IterationScale iterationScale(int64_t iterations,
                                     const NdDmaPattern &after,
                                     int64_t execFactor = 1) {
  int64_t executions = after.sizes[3] * execFactor;
  int64_t common = std::gcd(executions, iterations);
  return {executions / common, iterations / common};
}

static unsigned countTaskBds(DMAConfigureTaskLike taskOp) {
  unsigned n = 0;
  taskOp->walk([&](AIE::DMABDOp) { ++n; });
  return n;
}

static bool isUnderRuntimeControlFlow(AIE::DMABDOp op) {
  auto seq = op->getParentOfType<AIE::RuntimeSequenceOp>();
  if (!seq)
    return false;
  for (Operation *parent = op->getParentOp(); parent && parent != seq;
       parent = parent->getParentOp()) {
    if (isa<scf::ForOp, scf::WhileOp, scf::IfOp>(parent))
      return true;
  }
  return false;
}

// The task, tile, channel and direction a runtime descriptor runs on.
static std::optional<
    std::tuple<AIE::TileOp, DMAConfigureTaskLike, int, AIE::DMAChannelDir>>
resolveTaskAndTile(AIE::DMABDOp op) {
  if (auto cfg = op->getParentOfType<DMAConfigureTaskOp>()) {
    // Decomposition is a shape rewrite, so an unplaced tile is not an error
    // here: skip the descriptor until placement has run.
    AIE::TileOp tile = cfg.tryGetTileOp();
    if (!tile)
      return std::nullopt;
    return std::make_tuple(tile, cast<DMAConfigureTaskLike>(*cfg),
                           static_cast<int>(cfg.getChannel()),
                           cfg.getDirection());
  }
  if (auto cfgFor = op->getParentOfType<DMAConfigureTaskForOp>()) {
    AIE::DeviceOp dev = op->getParentOfType<AIE::DeviceOp>();
    if (!dev)
      return std::nullopt;
    auto allocOp = AIE::ShimDMAAllocationOp::getForSymbol(
        dev, cfgFor.getAlloc().getRootReference());
    if (!allocOp)
      return std::nullopt;
    AIE::TileOp tile = allocOp.getTileOp();
    if (!tile)
      return std::nullopt;
    return std::make_tuple(tile, cast<DMAConfigureTaskLike>(*cfgFor),
                           static_cast<int>(allocOp.getChannelIndex()),
                           allocOp.getChannelDir());
  }
  return std::nullopt;
}

static NpuDmaMemcpyNdOp createDecomposedOp(RewriterBase &rewriter,
                                           NpuDmaMemcpyNdOp op,
                                           const NdDmaPattern &pattern,
                                           int64_t id, bool issueToken) {
  if (pattern.baseOffset != 0)
    llvm::reportFatalInternalError("a memcpy pattern has a peeled base offset");
  auto newOp = NpuDmaMemcpyNdOp::create(
      rewriter, op.getLoc(), op, toOuter(pattern.offsets),
      toOuter(pattern.sizes), toOuter(pattern.strides));
  newOp.setIdAttr(rewriter.getI64IntegerAttr(id));
  newOp.setIssueTokenAttr(rewriter.getBoolAttr(issueToken));
  return newOp;
}

static int64_t allocateNextId(NpuDmaMemcpyNdOp op, int64_t startId,
                              llvm::DenseSet<int64_t> &usedIds) {
  int64_t id = startId;
  while (usedIds.contains(id))
    ++id;
  usedIds.insert(id);
  return id;
}

// The starts splitIntoTasks emits, until orderSlices has placed them.
struct Slices {
  struct Start {
    int64_t group, index, count;
  };
  llvm::DenseMap<Operation *, Start> starts;
  // The configures of the slices after the first, which orderSlices moves up
  // to their first start.
  llvm::DenseSet<Operation *> lateTasks;
  llvm::SetVector<Block *> blocks;
  int64_t nextGroup = 0;
};

// Why the slices of `bd` cannot go out as one task each, or nullopt if they
// can. Every use of the task has to be one splitIntoTasks rewrites, and every
// start has to run whole passes over the pattern, a pass being one execution
// per index of the `iterations`-long iteration dimension: the slices of a pass
// are issued in turn, so a partial pass has no slice boundary to stop at. A run
// of the original is `execFactor` executions (see iterationScale).
static std::optional<std::string>
whyNotSeparateTasks(AIE::DMABDOp bd, DMAConfigureTaskLike taskOp,
                    int64_t iterations, int64_t execFactor) {
  int64_t passRuns = iterations / std::gcd(iterations, execFactor);
  std::string why;
  llvm::raw_string_ostream os(why);
  if (bd.getBdIdVal()) {
    os << "the descriptor's bd_id is a runtime value";
    return why;
  }
  if (taskOp.getRepeatCountVal()) {
    os << "the task's repeat count is a runtime value";
    return why;
  }
  for (Operation *user : taskOp->getResult(0).getUsers()) {
    if (!isa<DMAStartTaskOp, DMAAwaitTaskOp, DMAFreeTaskOp>(user)) {
      os << "the task is used by '" << user->getName() << "'";
      return why;
    }
    if (user->getBlock() != taskOp->getBlock()) {
      os << "the task is used outside the block that configures it";
      return why;
    }
    auto start = dyn_cast<DMAStartTaskOp>(user);
    if (!start)
      continue;
    if (start.getRepeatCountVal()) {
      os << "a start's repeat count is a runtime value";
      return why;
    }
    if (start.hasRepeatParameter()) {
      os << "a start's repeat count is a scratchpad parameter";
      return why;
    }
    std::optional<uint32_t> rc = start.getRepeatCount();
    int64_t runs = static_cast<int64_t>(rc ? *rc : taskOp.getRepeatCount());
    ++runs;
    if (runs % passRuns != 0) {
      os << "a start runs it " << runs
         << " times, not a whole number of passes over its " << passRuns
         << "-long iteration dimension";
      return why;
    }
  }
  return std::nullopt;
}

// Issue the slices of `bd` as one single-descriptor task each. The task
// becomes the first slice and the others are configured right after it, until
// orderSlices moves each up to its first start. Only the last slice issues the
// task's token, so an await of the task becomes an await of the last slice,
// and a free frees every slice. Each start becomes a
// group of consecutive starts, every slice once per pass, which orderSlices
// then interleaves with the starts around it.
static void splitIntoTasks(RewriterBase &rewriter, AIE::DMABDOp bd,
                           DMAConfigureTaskLike taskOp,
                           ArrayRef<NdDmaPattern> slices,
                           int64_t baseFlatOffset, int64_t iterations,
                           int64_t execFactor, Slices &state) {
  bool token = taskOp.getIssueToken();
  int64_t taskRuns = static_cast<int64_t>(taskOp.getRepeatCount()) + 1;
  SmallVector<Operation *> users(taskOp->getResult(0).getUsers());

  SmallVector<DMAConfigureTaskLike> tasks{taskOp};
  rewriter.setInsertionPointAfter(taskOp);
  for (size_t i = 1; i < slices.size(); ++i) {
    tasks.push_back(cast<DMAConfigureTaskLike>(rewriter.clone(*taskOp)));
    state.lateTasks.insert(tasks.back());
  }

  for (auto it : llvm::enumerate(slices)) {
    size_t i = it.index();
    const NdDmaPattern &sub = it.value();
    DMAConfigureTaskLike task = tasks[i];
    AIE::DMABDOp sliceBd = bd;
    if (i > 0)
      task->walk([&](AIE::DMABDOp b) { sliceBd = b; });
    int64_t flatOffset = flatOffsetFromPattern(baseFlatOffset, sub);
    int32_t len = static_cast<int32_t>(lenFromInnermost3(sub.sizes));
    rewriter.modifyOpInPlace(sliceBd, [&]() {
      updateTaskBdInPlace(sliceBd, static_cast<int32_t>(flatOffset), len,
                          toOuter(sub.sizes), toOuter(sub.strides));
      // A pinned id stays with the first slice, as in a chain.
      if (i > 0)
        sliceBd.removeBdIdAttr();
    });
    rewriter.modifyOpInPlace(task, [&]() {
      // One pass over the slice is one execution per index of its own
      // iteration dimension.
      task.setRepeatCount(static_cast<uint32_t>(sub.sizes[3] - 1));
      task.setIssueToken(token && i + 1 == slices.size());
    });
  }

  for (Operation *user : users) {
    if (auto await = dyn_cast<DMAAwaitTaskOp>(user)) {
      rewriter.modifyOpInPlace(await, [&]() {
        await.getTaskMutable().assign(tasks.back()->getResult(0));
      });
      continue;
    }
    if (auto free = dyn_cast<DMAFreeTaskOp>(user)) {
      rewriter.setInsertionPointAfter(free);
      for (DMAConfigureTaskLike task : llvm::drop_begin(tasks))
        DMAFreeTaskOp::create(rewriter, free.getLoc(), task->getResult(0));
      continue;
    }
    auto start = cast<DMAStartTaskOp>(user);
    std::optional<uint32_t> rc = start.getRepeatCount();
    int64_t runs = rc ? static_cast<int64_t>(*rc) + 1 : taskRuns;
    int64_t count =
        runs * execFactor / iterations * static_cast<int64_t>(slices.size());
    int64_t group = state.nextGroup++;
    // Only the last start of the last slice may issue the token: an earlier
    // pass's would complete an await before the transfer has.
    bool startToken = token && !start.getNoToken();
    auto mark = [&](DMAStartTaskOp s, int64_t index) {
      state.starts[s] = {group, index, count};
    };
    rewriter.modifyOpInPlace(start, [&]() { start.removeRepeatCountAttr(); });
    mark(start, 0);
    state.blocks.insert(start->getBlock());
    rewriter.setInsertionPointAfter(start);
    for (int64_t k = 1; k < count; ++k) {
      size_t i = static_cast<size_t>(k) % slices.size();
      bool withholds =
          token && i + 1 == slices.size() && (!startToken || k + 1 != count);
      auto s = DMAStartTaskOp::create(
          rewriter, start.getLoc(), tasks[i]->getResult(0),
          /*repeat_count=*/nullptr, /*repeat_count_val=*/nullptr,
          /*no_token=*/withholds ? rewriter.getUnitAttr() : nullptr,
          /*repeat_parameter=*/nullptr, /*repeat_state_table_idx=*/nullptr);
      mark(s, k);
    }
  }
}

using ChannelKey = DmaQueueModel::ChannelKey;

// The channel a start pushes onto, or nullopt when its task is not a configure
// on a placed tile this pass can read.
static std::optional<ChannelKey> channelOf(DMAStartTaskOp start) {
  Operation *def = start.getTask().getDefiningOp();
  if (auto cfg = dyn_cast_or_null<DMAConfigureTaskOp>(def)) {
    if (cfg.tryGetTileOp())
      return DmaQueueModel::keyOf(cfg);
    return std::nullopt;
  }
  auto cfgFor = dyn_cast_or_null<DMAConfigureTaskForOp>(def);
  if (!cfgFor)
    return std::nullopt;
  auto dev = cfgFor->getParentOfType<AIE::DeviceOp>();
  auto alloc = dev ? AIE::ShimDMAAllocationOp::getForSymbol(
                         dev, cfgFor.getAlloc().getRootReference())
                   : AIE::ShimDMAAllocationOp();
  if (!alloc || !alloc.getTileOp())
    return std::nullopt;
  return DmaQueueModel::keyOf(alloc);
}

// Interleave the slices splitIntoTasks emitted with the starts around them.
// Later slices wait for earlier ones to finish (see
// aie-assign-runtime-sequence-bd-ids), so a counterpart transfer left behind
// all of them (a core's input for an output, say) would deadlock.
//
// A round runs from one start up to the next start on a channel it already
// used. Each start's first slice keeps its place; later ones follow the
// round's last start, ordered by index / size, ties in program order. Slices
// move past configures, RTP writes and lock sets, which never wait. Any other
// effect ends a round: an await, sync, poll, untracked push, free of an
// unplaced slice, or a write32/blockwrite (either may be a push).
static void orderSlices(Block &block, Slices &state) {
  struct Pending {
    DMAStartTaskOp start;
    int64_t index, count, head;
  };
  SmallVector<Pending> pending;
  llvm::DenseSet<Value> pendingTasks;
  std::set<ChannelKey> round;
  llvm::DenseMap<int64_t, int64_t> headOfGroup;
  Operation *anchor = nullptr;
  int64_t heads = 0;

  auto flush = [&]() {
    llvm::stable_sort(pending, [](const Pending &a, const Pending &b) {
      int64_t lhs = a.index * b.count;
      int64_t rhs = b.index * a.count;
      return lhs != rhs ? lhs < rhs : a.head < b.head;
    });
    Operation *after = anchor;
    for (Pending &p : pending) {
      p.start->moveAfter(after);
      after = p.start;
      // Configure a slice only once it is due, so that the descriptors it
      // takes are not held while earlier slices wait: the BD-ID pass can take
      // descriptors back only from started tasks.
      Operation *task = p.start.getTask().getDefiningOp();
      if (task && state.lateTasks.erase(task))
        task->moveBefore(p.start);
    }
    pending.clear();
    pendingTasks.clear();
    round.clear();
    headOfGroup.clear();
    anchor = nullptr;
  };

  for (Operation &op : llvm::make_early_inc_range(block)) {
    if (auto start = dyn_cast<DMAStartTaskOp>(op)) {
      std::optional<ChannelKey> channel = channelOf(start);
      auto it = state.starts.find(start);
      std::optional<Slices::Start> slice;
      if (it != state.starts.end())
        slice = it->second;
      if (channel && slice && slice->index > 0) {
        auto head = headOfGroup.find(slice->group);
        if (head != headOfGroup.end()) {
          pending.push_back({start, slice->index, slice->count, head->second});
          pendingTasks.insert(start.getTask());
          continue;
        }
      }
      if (!channel || round.count(*channel))
        flush();
      if (!channel)
        continue;
      round.insert(*channel);
      if (slice)
        headOfGroup[slice->group] = heads;
      ++heads;
      anchor = &op;
      continue;
    }
    if (auto free = dyn_cast<DMAFreeTaskOp>(op)) {
      if (pendingTasks.contains(free.getTask()))
        flush();
      continue;
    }
    if (isa<DMAConfigureTaskOp, DMAConfigureTaskForOp, NpuWriteRTPOp,
            SetLockOp>(op) ||
        isMemoryEffectFree(&op))
      continue;
    flush();
  }
  flush();
}

static void decomposeMemcpy(RewriterBase &rewriter, NpuDmaMemcpyNdOp op) {
  std::optional<NdDmaPattern> constant = constantPattern(op);
  if (!constant)
    return;
  // A runtime length stays whole; see DMABDOp::verify.
  if (op.getLengthParameterAttr() || op.getLengthStateTableIdxAttr())
    return;

  // A five-entry pattern is lowered as written, NdDmaPattern having no d3
  // slot, unless its d3 has size one.
  NdDmaPattern &pattern = *constant;
  dropUnitD3(pattern.offsets, pattern.sizes, pattern.strides);
  if (pattern.sizes.size() != kNdDmaDims)
    return;
  if (isContiguousTransfer(pattern.sizes, pattern.strides))
    return;

  AIE::DeviceOp dev = op->getParentOfType<AIE::DeviceOp>();
  if (!dev)
    return;

  auto allocOp = AIE::ShimDMAAllocationOp::getForSymbol(
      dev, op.getMetadata().getRootReference());
  if (!allocOp)
    return;

  AIE::TileOp tile = allocOp.getTileOp();
  if (!tile)
    return;

  int col = tile.getCol();
  int row = tile.getRow();
  const AIE::AIETargetModel &targetModel = AIE::getTargetModel(op);
  auto bufferType = op.getMemref().getType();

  if (patternPassesVerification(op, bufferType, targetModel, col, row, pattern))
    return;

  auto decomposed =
      decomposeNdDmaPattern(op, bufferType, pattern, targetModel, col, row);
  // failed() already guards both dereferences below via short-circuit /
  // prior control flow; the checker just doesn't associate FailureOr's
  // failed()/succeeded() idiom with the std::optional base it derives from.
  if (failed(decomposed) ||
      decomposed->empty()) // NOLINT(bugprone-unchecked-optional-access)
    return;
  // Bind a plain reference now that decomposed is known non-failed and
  // non-empty, so nothing past this point looks like an optional access.
  SmallVector<NdDmaPattern> &bds =
      *decomposed; // NOLINT(bugprone-unchecked-optional-access)
  if (bds.size() > targetModel.getNumBDs(col, row))
    return;

  rewriter.setInsertionPoint(op);
  if (bds.size() == 1) {
    rewriter.replaceOpWithNewOp<NpuDmaMemcpyNdOp>(
        op, op, toOuter(bds.front().offsets), toOuter(bds.front().sizes),
        toOuter(bds.front().strides));
    return;
  }

  llvm::DenseSet<int64_t> usedIds;
  if (auto seq = op->getParentOfType<AIE::RuntimeSequenceOp>()) {
    seq.walk([&](NpuDmaMemcpyNdOp other) {
      if (other == op)
        return;
      if (other.getMetadata() == op.getMetadata())
        usedIds.insert(other.getId());
    });
  }

  int64_t nextId = op.getId();
  for (auto [idx, subPattern] : llvm::enumerate(bds)) {
    bool last = idx + 1 == bds.size();
    int64_t id = allocateNextId(op, nextId, usedIds);
    nextId = id + 1;
    createDecomposedOp(rewriter, op, subPattern, id,
                       last && op.getIssueToken());
  }
  rewriter.eraseOp(op);
}

// Rewrites a task's descriptor into legal ones. Fails only after reporting why
// it cannot.
static LogicalResult decomposeTaskBd(RewriterBase &rewriter, AIE::DMABDOp op,
                                     Slices &slices) {
  auto taskAndTile = resolveTaskAndTile(op);
  if (!taskAndTile)
    return success();

  AIE::TileOp tile = std::get<0>(*taskAndTile);
  DMAConfigureTaskLike taskOp = std::get<1>(*taskAndTile);
  int channel = std::get<2>(*taskAndTile);
  AIE::DMAChannelDir dir = std::get<3>(*taskAndTile);

  // A descriptor with more dimensions than a BD has cannot be lowered as it
  // is, so where this pass cannot reduce it, it says why.
  bool tooManyDims = op.getMixedSizes().size() > kNdDmaDims;
  auto cannotReduce = [&]() {
    return op.emitOpError()
           << "has " << op.getMixedSizes().size()
           << " dimensions, and a buffer descriptor holds " << kNdDmaDims
           << "; the extra ones can only be split off ";
  };
  int col = tile.getCol();
  int row = tile.getRow();
  const AIE::AIETargetModel &targetModel = AIE::getTargetModel(op);
  if (fitsWithD3(op, targetModel, col, row))
    return success();
  // A runtime-valued BD in the d3 form (see d3Pattern) fits one BD with a d3
  // as it is; its lowering checks the runtime values on the host, as for a
  // runtime four-entry BD.
  size_t numDims = op.getMixedSizes().size();
  bool d3Form = targetModel.hasBdD3AddressDim(col, row) &&
                (numDims == kNdDmaDims + 1 ||
                 (op.getIteration() && numDims == kNdDmaDims));
  bool runtimeValued = !getConstantIntValues(op.getMixedSizes()) ||
                       !getConstantIntValues(op.getMixedStrides()) ||
                       (op.getOffset() && !op.getConstantOffset()) ||
                       (op.getLen() && !op.getConstantLen());
  if (d3Form && runtimeValued)
    return success();
  FailureOr<TaskBdDecomposition> plan =
      decomposeTaskBdPattern(op, targetModel, col, row);
  if (failed(plan)) {
    if (tooManyDims)
      return cannotReduce()
             << "a descriptor whose offset, length, sizes and strides are "
                "all constant and that has no padding";
    return success();
  }
  if (countTaskBds(taskOp) != 1) {
    if (tooManyDims)
      return cannotReduce() << "a task's only descriptor";
    return success();
  }
  // A descriptor takes its locks once per execution, which decomposition
  // regroups, and a slice of its own would take none.
  bool takesLocks = false;
  taskOp->walk([&](AIE::UseLockOp) { takesLocks = true; });
  if (takesLocks) {
    if (tooManyDims)
      return cannotReduce() << "a descriptor that takes no locks";
    return success();
  }
  // A runtime length stays whole; see DMABDOp::verify.
  if (op.getLengthParameterAttr() || op.getLengthStateTableIdxAttr())
    return success();

  if (plan->legal) // NOLINT(bugprone-unchecked-optional-access)
    return success();

  // Iteration uses the outermost ND slot, so there is no free dimension to
  // factor into, and chain-slicing has no defined iteration semantics.
  if (op.getIteration())
    return op.emitOpError()
           << "buffer descriptor with the iteration attribute is too large "
              "to lower and cannot be decomposed";

  // One pass over the pattern, in executions of the descriptor.
  int64_t iterations =
      iterationCount(plan->pass); // NOLINT(bugprone-unchecked-optional-access)
  // A BD with a d3 runs d0..d3 in one execution, which the pieces take one
  // execution per index of d3 to run.
  std::optional<D3Pattern> d3 = d3Pattern(op, targetModel, col, row);
  int64_t execFactor = d3 ? d3->sizes[3] : 1;
  // Bind a plain reference now that plan is known non-failed, so nothing past
  // this point looks like an optional access.
  SmallVector<NdDmaPattern> &bds =
      plan->pieces; // NOLINT(bugprone-unchecked-optional-access)
  if (bds.empty()) {
    if (tooManyDims)
      return op.emitOpError()
             << "has " << op.getMixedSizes().size()
             << " dimensions, and no split into at most " << kMaxNdDmaPieces
             << " descriptors of " << kNdDmaDims << " fits this tile";
    return success();
  }

  int64_t baseFlatOffset = op.getConstantOffset().value_or(0);

  if (bds.size() == 1) {
    const NdDmaPattern &sub = bds.front();
    int64_t flatOffset = flatOffsetFromPattern(baseFlatOffset, sub);
    auto outerSizes = toOuter(sub.sizes);
    auto outerStrides = toOuter(sub.strides);
    // len covers one BD invocation, so it tracks the innermost three
    // dimensions only. Rewriting in place can move extent into the fourth
    // (repeat) dimension -- e.g. an innermost run too long for the wrap
    // field factors out an extra dimension and pushes the outermost one into
    // the repeat slot -- so len has to be recomputed alongside the shape.
    int32_t len = static_cast<int32_t>(lenFromInnermost3(sub.sizes));

    IterationScale scale = iterationScale(iterations, sub, execFactor);
    int64_t runs = 0;
    if (!scale.isOne()) {
      if (taskOp.getRepeatCountVal())
        return op.emitOpError()
               << "cannot decompose a buffer descriptor whose repeat count "
                  "is a runtime value: decomposition needs to scale it by "
               << scale.str();
      // A scaled count past what one queue push carries is fine: the BD-ID
      // pass issues it as several starts. Only the attribute width limits
      // it. Widen before multiplying: the accessor returns int32_t, so the
      // addition alone would overflow in int and wrap past this check.
      // Merged executions need every start to run whole ones.
      auto check = [&](Operation *at, int64_t repeat, StringRef runner,
                       StringRef count) -> LogicalResult {
        int64_t before = repeat + 1;
        if (!scale.divides(before))
          return at->emitOpError()
                 << "cannot decompose: it merges every " << scale.den
                 << " executions of the buffer descriptor into " << scale.num
                 << ", and " << runner << " runs it " << before << " times";
        int64_t after = scale.apply(before);
        if (after - 1 > std::numeric_limits<int32_t>::max())
          return at->emitOpError()
                 << "decomposition scales " << count << " by " << scale.str()
                 << " to " << (after - 1) << ", beyond a 32-bit repeat_count";
        return success();
      };
      runs = taskOp.getRepeatCount() + int64_t{1};
      if (failed(check(op, runs - 1, "the task", "the repeat count")))
        return failure();
      // A start that overrides the task's count repeats the same BD, so it
      // scales by the same factor.
      for (Operation *user : taskOp->getResult(0).getUsers()) {
        auto start = dyn_cast<DMAStartTaskOp>(user);
        if (!start)
          continue;
        if (start.getRepeatCountVal() || start.hasRepeatParameter())
          return start.emitOpError()
                 << "cannot decompose a buffer descriptor this start repeats "
                    "a runtime number of times: decomposition needs to scale "
                    "the count by "
                 << scale.str();
        if (IntegerAttr rc = start.getRepeatCountAttr())
          if (failed(check(start, rc.getInt(), "this start",
                           "this start's repeat count")))
            return failure();
      }
      runs = scale.apply(runs);
    }

    rewriter.modifyOpInPlace(op, [&]() {
      updateTaskBdInPlace(op, static_cast<int32_t>(flatOffset), len, outerSizes,
                          outerStrides);
    });
    if (!scale.isOne()) {
      rewriter.modifyOpInPlace(taskOp, [&]() {
        taskOp.setRepeatCount(static_cast<uint32_t>(runs - 1));
      });
      for (Operation *user : taskOp->getResult(0).getUsers())
        if (auto start = dyn_cast<DMAStartTaskOp>(user))
          if (IntegerAttr rc = start.getRepeatCountAttr())
            rewriter.modifyOpInPlace(start, [&]() {
              start.setRepeatCountAttr(
                  rewriter.getI32IntegerAttr(scale.apply(rc.getInt() + 1) - 1));
            });
    }
    return success();
  }

  // A split would make every slice reuse the one out_of_order_id slot.
  // TODO: BD iteration plus padding may enable this feature.
  if (op.getOutOfOrderId().has_value())
    return op.emitOpError() << "splitting an out-of-order buffer descriptor "
                               "into multiple descriptors is not implemented";

  // Every member of a chain runs once per task execution, so the one
  // queue-push repeat count is shared by all of them. A slice that also wants
  // its own iteration factor needs a private repeat, which only a task of
  // its own has. A chain also holds all of its descriptors until it
  // finishes, so past the queue depth the slices go out as separate tasks,
  // whose descriptors aie-assign-runtime-sequence-bd-ids can recycle one by
  // one.
  bool sharedRepeat = llvm::all_of(bds, [&](const NdDmaPattern &sub) {
    return iterationScale(iterations, sub, execFactor).isOne();
  });
  bool chainFits =
      sharedRepeat &&
      bds.size() <= targetModel.getNumBDsForChannel(col, row, channel, dir);
  uint32_t depth = targetModel.getDmaTaskQueueDepth(col, row, channel, dir);
  if (!chainFits || (depth > 0 && bds.size() > depth)) {
    // The dynamic BD pool allocates a chain under runtime control flow, but
    // separate tasks there are left whole.
    if (isUnderRuntimeControlFlow(op)) {
      if (tooManyDims)
        return cannotReduce()
               << "outside runtime control flow, since its " << bds.size()
               << " pieces have to be separate tasks";
      op.emitRemark() << "deferring decomposition into " << bds.size()
                      << " separate tasks under runtime control flow";
      return success();
    }
    std::optional<std::string> why =
        whyNotSeparateTasks(op, taskOp, iterations, execFactor);
    if (!why) {
      splitIntoTasks(rewriter, op, taskOp, bds, baseFlatOffset, iterations,
                     execFactor, slices);
      return success();
    }
    if (!sharedRepeat)
      return op.emitOpError()
             << "cannot split this buffer descriptor: its slices need "
                "per-descriptor repeat counts, which a chain shares, and "
                "they cannot be separate tasks because "
             << *why;
    if (!chainFits)
      return op.emitOpError()
             << "cannot split this buffer descriptor: its " << bds.size()
             << " slices outnumber the "
             << targetModel.getNumBDsForChannel(col, row, channel, dir)
             << " buffer descriptors its channel reaches, and they cannot be "
                "separate tasks "
                "because "
             << *why;
  }

  Region *body = &taskOp.getBody();
  if (body->empty())
    return success();

  SmallVector<Block *> blocks;
  blocks.push_back(op->getBlock());
  for (unsigned i = 1; i < bds.size(); ++i)
    blocks.push_back(rewriter.createBlock(body));

  for (auto [idx, subPattern] : llvm::enumerate(bds)) {
    Block *block = blocks[idx];
    int64_t flatOffset = flatOffsetFromPattern(baseFlatOffset, subPattern);
    auto outerSizes = toOuter(subPattern.sizes);
    auto outerStrides = toOuter(subPattern.strides);
    int32_t len = static_cast<int32_t>(lenFromInnermost3(subPattern.sizes));

    if (idx == 0) {
      rewriter.modifyOpInPlace(op, [&]() {
        updateTaskBdInPlace(op, static_cast<int32_t>(flatOffset), len,
                            outerSizes, outerStrides);
      });
      Operation *oldTerm = block->getTerminator();
      rewriter.setInsertionPoint(oldTerm);
      if (idx + 1 < bds.size())
        AIE::NextBDOp::create(rewriter, op.getLoc(), blocks[idx + 1]);
      else
        AIE::EndOp::create(rewriter, op.getLoc());
      rewriter.eraseOp(oldTerm);
    } else {
      rewriter.setInsertionPointToStart(block);
      createTaskBd(rewriter, op.getLoc(), op, static_cast<int32_t>(flatOffset),
                   len, outerSizes, outerStrides);
      rewriter.setInsertionPointToEnd(block);
      if (idx + 1 < bds.size())
        AIE::NextBDOp::create(rewriter, op.getLoc(), blocks[idx + 1]);
      else
        AIE::EndOp::create(rewriter, op.getLoc());
    }
  }

  return success();
}

struct AIEDecomposeLargeDmaBdPass
    : xilinx::AIEX::impl::AIEDecomposeLargeDmaBdBase<
          AIEDecomposeLargeDmaBdPass> {
  void runOnOperation() override {
    AIE::DeviceOp device = getOperation();
    IRRewriter rewriter(&getContext());
    SmallVector<NpuDmaMemcpyNdOp> memcpys;
    SmallVector<AIE::DMABDOp> bds;
    device.walk([&](Operation *op) {
      if (auto memcpy = dyn_cast<NpuDmaMemcpyNdOp>(op))
        memcpys.push_back(memcpy);
      else if (auto bd = dyn_cast<AIE::DMABDOp>(op))
        bds.push_back(bd);
    });
    for (NpuDmaMemcpyNdOp memcpy : memcpys)
      decomposeMemcpy(rewriter, memcpy);
    Slices slices;
    bool failed = false;
    for (AIE::DMABDOp bd : bds)
      failed |= mlir::failed(decomposeTaskBd(rewriter, bd, slices));
    if (failed)
      return signalPassFailure();
    for (Block *block : slices.blocks)
      orderSlices(*block, slices);
  }
};

} // namespace

std::unique_ptr<OperationPass<AIE::DeviceOp>>
AIEX::createAIEDecomposeLargeDmaBdPass() {
  return std::make_unique<AIEDecomposeLargeDmaBdPass>();
}
