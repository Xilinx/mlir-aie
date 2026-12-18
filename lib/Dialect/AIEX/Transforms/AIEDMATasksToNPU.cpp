//===- AIEDMATasksToNPU.cpp -------------------------------------*- C++ -*-===//
//
// Copyright (C) 2024 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <algorithm>
#include <iterator>
#include <limits>

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIEX/AIEUtils.h"
#include "aie/Dialect/AIEX/IR/AIEXDialect.h"
#include "aie/Dialect/AIEX/Transforms/AIEXPasses.h"
#include "aie/Dialect/AIEX/Utils/BdLowering.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"

namespace xilinx::AIEX {
#define GEN_PASS_DEF_AIEDMATASKSTONPU
#include "aie/Dialect/AIEX/Transforms/AIEXPasses.h.inc"
} // namespace xilinx::AIEX

using namespace mlir;
using namespace xilinx;
using namespace xilinx::AIEX;

// This pass emits absolute tile coordinates, so it cannot run before placement
// has substituted a concrete `aie.tile` for an `aie.logical_tile`.  Report that
// instead of calling getTileOp(), which fatally errors on an unplaced tile.
// The offset of a dma_bd. The offset is unsigned, like the runtime values
// buildArgPlusValue and guardWithinHostBuffer zero-extend, but a constant held
// in fewer than 64 bits reads back sign-extended: zero-extend it here, or an
// offset of 2^31 elements or more would point before the start of the buffer.
static OpFoldResult unsignedOffset(OpBuilder &builder, AIE::DMABDOp bd_op) {
  Value offset = bd_op.getOffset();
  if (!offset)
    return builder.getI64IntegerAttr(
        static_cast<uint32_t>(bd_op.getConstantOffset().value_or(0)));
  APInt c;
  if (matchPattern(offset, m_ConstantInt(&c)) && c.getBitWidth() < 64)
    return builder.getI64IntegerAttr(c.getZExtValue());
  return offset;
}

static LogicalResult emitUnplacedTileError(Operation *op,
                                           DMAConfigureTaskOp task_op) {
  auto err = op->emitOpError(
      "Cannot lower a DMA task whose tile is not placed; run placement first.");
  if (task_op.getOperation() != op)
    err.attachNote(task_op.getLoc()) << "Task configured here.";
  return err;
}

// A four-entry pattern is [iteration, d2, d1, d0], even on a tile with a d3.
// On an AIE4 tile with one, a constant four-entry pattern whose outermost entry
// strides may have been meant as [d3, d2, d1, d0]; its dims are returned.
static std::optional<SmallVector<AIE::BDDimLayoutAttr>>
fourEntryD3Candidate(const AIE::AIETargetModel &tm, AIE::TileOp tile,
                     AIE::DMABDOp bd) {
  if (tm.getTargetArch() != AIE::AIEArch::AIE4 || bd.getIteration() ||
      !tm.hasBdD3AddressDim(tile.getCol(), tile.getRow()))
    return std::nullopt;
  // Without diagnostics: a runtime-valued BD is no candidate.
  std::optional<SmallVector<int64_t>> sizes =
      getConstantIntValues(bd.getMixedSizes());
  std::optional<SmallVector<int64_t>> strides =
      getConstantIntValues(bd.getMixedStrides());
  if (!sizes || !strides || sizes->size() != 4 || strides->size() != 4 ||
      (*strides)[0] == 0)
    return std::nullopt;
  SmallVector<AIE::BDDimLayoutAttr> dims;
  for (auto [size, stride] : llvm::zip(*sizes, *strides))
    dims.push_back(AIE::BDDimLayoutAttr::get(bd.getContext(),
                                             static_cast<uint32_t>(size),
                                             static_cast<uint32_t>(stride)));
  return dims;
}

// Spells out the five-entry form of a fourEntryD3Candidate.
static void attachFiveEntryD3Note(InFlightDiagnostic &diag,
                                  ArrayRef<AIE::BDDimLayoutAttr> dims) {
  std::string sizes, strides;
  llvm::raw_string_ostream sizesOs(sizes), stridesOs(strides);
  for (AIE::BDDimLayoutAttr dim : dims) {
    sizesOs << ", " << dim.getSize();
    stridesOs << ", " << dim.getStride();
  }
  diag.attachNote() << "the outermost entry of a four-entry sizes/strides "
                       "list is the iteration dimension, not D3; to address "
                       "D3 on this tile, write five entries [iteration, d3, "
                       "d2, d1, d0] (here sizes = [1"
                    << sizes << "] strides = [0" << strides
                    << "]) or set the `iteration` attribute";
}

struct DMAStartTaskOpPattern : OpRewritePattern<DMAStartTaskOp> {
  DMAStartTaskOpPattern(MLIRContext *context,
                        llvm::DenseMap<Operation *, bool> &onlyPushedOnce)
      : OpRewritePattern(context), onlyPushedOnce(onlyPushedOnce) {}

  // Whether every start of a configure pushes a constant repeat count of 0.
  llvm::DenseMap<Operation *, bool> &onlyPushedOnce;

  LogicalResult matchAndRewrite(DMAStartTaskOp op,
                                PatternRewriter &rewriter) const override {
    DMAConfigureTaskOp task_op = op.getTaskOp();
    if (!task_op && !op.getTask().getDefiningOp<DMAConfigureTaskForOp>()) {
      // A task carried through runtime control flow. The push names one head
      // BD, so it lowers only if every value the task can carry comes from
      // the same configure.
      task_op = getUniqueReachableConfigure(op.getTask());
      if (!task_op)
        return op.emitOpError(
            "starts a task carried through control flow that does not come "
            "from exactly one aiex.dma_configure_task, so its queue push has "
            "no single buffer descriptor ID. Start the task where it is "
            "configured.");
    }
    if (!task_op) {
      // Cannot rewrite this; probably points to a DMAStartTaskForOp,
      // which we will lower once it has been rewritten into a DMAStartTaskOp.
      return failure();
    }
    AIE::TileOp tile = task_op.tryGetTileOp();
    if (!tile)
      return emitUnplacedTileError(op, task_op);
    Location loc = op.getLoc();

    // The bd_id for the queue push: the head BD's runtime pool value if it
    // carries one, else its static value.
    AIE::DMABDOp head = task_op.getFirstBd();
    OpFoldResult idOfr = head ? head.getBdIdValue() : OpFoldResult();
    if (!idOfr) {
      auto err = op.emitOpError(
          "First buffer descriptor in chain has not been assigned an ID");
      err.attachNote() << "Run the `aie-assign-runtime-buffer-descriptor-ids` "
                          "pass first or manually assign an ID.";
      return failure();
    }
    Value bdIdVal = getAsValue(rewriter, loc, idOfr, rewriter.getI32Type());
    if (op.getRepeatParameterAttr())
      return op.emitOpError("has a repeat_parameter; run "
                            "--aie-lower-scratchpad-parameters first");
    // A runtime repeat count keeps its width so the push lowering can
    // range-check it before narrowing. A scratchpad one is added to a push
    // of 0.
    IntegerAttr repeatIdx = op.getRepeatStateTableIdxAttr();
    OpFoldResult repeatOfr = repeatIdx ? rewriter.getI32IntegerAttr(0)
                                       : op.getPushRepeatCount(task_op);
    onlyPushedOnce.try_emplace(task_op, true).first->second &=
        !repeatIdx && isConstantIntValue(repeatOfr, 0);
    Value repeatCount = dyn_cast<Value>(repeatOfr);
    if (!repeatCount)
      repeatCount = getAsValue(rewriter, loc, repeatOfr, rewriter.getI32Type());
    rewriter.replaceOpWithNewOp<NpuPushQueueOp>(
        op, tile.getCol(), tile.getRow(), task_op.getDirection(),
        task_op.getChannel(), op.getPushIssueToken(task_op), repeatCount,
        bdIdVal, repeatIdx);
    return success();
  }
};

// Resolve a task value to a configure that gives the sync its physical channel.
// The value is usually a configure result, but under the dynamic BD pool path a
// task threaded through runtime control flow surfaces as a region-branch
// successor input instead: an scf.for/scf.if result (the task carried out of
// the construct), or a loop's own iter_arg block argument (when the task is
// awaited from inside the loop body rather than after it -- e.g. a
// software-pipelined sequence awaiting the previous iteration's task before
// reusing its BD). Every reachable configure targets the same physical channel
// -- the pool pass verified both branches of an scf.if agree, and a loop's
// init and per-iteration reconfiguration agree -- so the first one found
// gives the right channel.
//
// getReachableConfigures walks such a value back to its configures through
// RegionBranchOpInterface, at any nesting depth.
static DMAConfigureTaskOp resolveConfigureThroughCF(Value task) {
  SmallVector<DMAConfigureTaskOp> configures;
  (void)getReachableConfigures(task, configures);
  return configures.empty() ? nullptr : configures.front();
}

struct DMAAwaitTaskOpPattern : OpRewritePattern<DMAAwaitTaskOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(DMAAwaitTaskOp op,
                                PatternRewriter &rewriter) const override {
    DMAConfigureTaskOp task_op = op.getTaskOp();
    if (!task_op) {
      // The awaited task threads through runtime control flow (an scf result),
      // so it has no directly-defining configure; walk the SSA carry to one.
      task_op = resolveConfigureThroughCF(op.getTask());
    }
    if (!task_op) {
      return failure();
    }
    if (!task_op.getIssueToken()) {
      auto err = op.emitOpError(
          "Cannot wait on a BD that is not configured to issue a token.");
      err.attachNote(task_op.getLoc())
          << "Consider adding attribute `issue_token=true` here.";
      return err;
    }
    AIE::TileOp tile = task_op.tryGetTileOp();
    if (!tile)
      return emitUnplacedTileError(op, task_op);
    Location loc = op.getLoc();
    Value colVal = createConstantI32(rewriter, loc, tile.getCol());
    Value rowVal = createConstantI32(rewriter, loc, tile.getRow());
    Value dirVal =
        createConstantI32(rewriter, loc, (uint32_t)task_op.getDirection());
    Value chanVal = createConstantI32(rewriter, loc, task_op.getChannel());
    Value colNumVal = createConstantI32(rewriter, loc, 1);
    Value rowNumVal = createConstantI32(rewriter, loc, 1);
    rewriter.replaceOpWithNewOp<NpuSyncOp>(op, colVal, rowVal, dirVal, chanVal,
                                           colNumVal, rowNumVal);
    return success();
  }
};

struct AIEDMATasksToNPUPass
    : xilinx::AIEX::impl::AIEDMATasksToNPUBase<AIEDMATasksToNPUPass> {

  // A BD whose aie.next_bd successor draws its id from the dynamic pool, mapped
  // to that runtime id; hoistNextBdOpsIntoAttrs fills it in place of the
  // next_bd_id attribute.
  llvm::DenseMap<AIE::DMABDOp, Value> runtimeNextBdId;

  bool shouldSkipBlock(Block &block) {
    // Allow blocks in the input IR that contain nothing but a next_bd operation
    // as the entry block. We will skip these blocks and not lower them to
    // anything.
    auto it = block.without_terminator();
    return block.isEntryBlock() && it.begin() == it.end();
  }

  LogicalResult verifyBdInBlock(Block &block) {
    auto bd_ops = block.getOps<AIE::DMABDOp>();
    // Exactly one BD op per block
    int n_bd_ops = std::distance(bd_ops.begin(), bd_ops.end());
    if (n_bd_ops < 1) {
      auto error = block.getTerminator()->emitError(
          "Block ending in this terminator does not contain a required "
          "aie.dma_bd operation.");
      error.attachNote(block.getParentOp()->getLoc())
          << "Error encountered while lowering this BD configuration.";
      return failure();
    }
    if (n_bd_ops > 1) {
      auto error = block.getTerminator()->emitOpError(
          "This block contains multiple aie.dma_bd operations. Exactly one     "
          "    is "
          "required.");
      auto it = bd_ops.begin();
      ++it;
      for (; it != bd_ops.end(); ++it) {
        error.attachNote((*it)->getLoc()) << "Extra aie.dma_bd operation here.";
      }
      return failure();
    }
    AIE::DMABDOp bd_op = *bd_ops.begin();
    bool hasRuntimeBdId = bd_op.getBdIdVal() != nullptr;
    if (!hasRuntimeBdId && !bd_op.getBdId().has_value()) {
      auto error = bd_op.emitOpError(
          "Cannot lower buffer descriptor without assigned ID.");
      error.attachNote()
          << "Run the `--aie-assign-runtime-sequence-bd-ids` pass first or "
             "manually assign an ID to this buffer descriptor.";
      error.attachNote(block.getParentOp()->getLoc())
          << "Error encountered while lowering this BD configuration.";
      return failure();
    }
    return success();
  }

  // A builder that derives a BD operand from runtime scalars (a width cast, a
  // transfer-length product, a cf.assert guard) emits that arithmetic where it
  // is called, inside the BD block. None of it depends on the BD, so hoist it
  // ahead of the task. What stays (an op with other effects, or one reading a
  // value only the block defines) is left for verifyNoUnsupportedOpsInBlock to
  // reject.
  void hoistScalarOpsOutOfBdBlocks(DMAConfigureTaskOp op) {
    moveLoopInvariantCode(
        {&op.getBody()},
        [](Value v, Region *body) {
          return !body->isAncestor(v.getParentRegion());
        },
        [](Operation *inner, Region *) {
          return inner->getNumRegions() == 0 &&
                 (isPure(inner) || isa<cf::AssertOp>(inner));
        },
        [&](Operation *inner, Region *) { inner->moveBefore(op); });
  }

  LogicalResult verifyNoUnsupportedOpsInBlock(Block &block) {
    WalkResult unsupported_ops = block.walk([&](Operation *inner_op) {
      return llvm::TypeSwitch<Operation *, WalkResult>(inner_op)
          .Case([&](AIE::DMABDOp bd_op) { return WalkResult::advance(); })
          .Case([&](AIE::UseLockOp lock_op) { return WalkResult::advance(); })
          .Case(
              [&](arith::ConstantOp const_op) { return WalkResult::advance(); })
          .Case([&](AIE::NextBDOp lock_op) { return WalkResult::advance(); })
          .Case([&](AIE::EndOp lock_op) { return WalkResult::advance(); })
          .Default([&](Operation *inner_op) {
            auto error = block.getParentOp()->emitOpError(
                "Unsupported operation within BD block.");
            error.attachNote(inner_op->getLoc())
                << "No lowering to NPU instructions available for this "
                   "operation.";
            return WalkResult::interrupt();
          });
    });
    if (unsupported_ops.wasInterrupted()) {
      return failure();
    }
    return success();
  }

  AIE::DMABDOp getBdForBlock(Block &block) {
    auto bd_ops = block.getOps<AIE::DMABDOp>();
    AIE::DMABDOp bd_op = *bd_ops.begin(); // Dereference first (and only, after
                                          // previous checks) bd op iterator
    return bd_op;
  }

  /// `lengthField` is the value the BD write gave its length field.
  LogicalResult setAddressForSingleBD(OpBuilder &builder, AIE::DMABDOp &bd_op,
                                      AIE::TileOp &tile, int channel,
                                      AIE::DMAChannelDir channelDir,
                                      OpFoldResult bdId,
                                      OpFoldResult lengthField) {
    const AIE::AIETargetModel &target_model = AIE::getTargetModel(bd_op);
    auto buf = bd_op.getBuffer();
    auto col = tile.getCol();
    auto row = tile.getRow();
    const AIE::DmaBdLayout *layout =
        target_model.getDmaBdLayout(col, row, channelDir);
    if (!layout)
      return bd_op->emitOpError("has no buffer descriptor layout on this tile");
    bool channelLocalIds =
        target_model.usesChannelLocalBdIds(col, row, channelDir);
    // A foldable SSA bd_id must name the same register as the block write.
    // A runtime one is patched via runtimeRegisterAddr; its placeholder id
    // only has to name a register in the channel's pool.
    auto constBdId = bdId ? getConstantIntValue(bdId) : std::nullopt;
    uint32_t placeholderId =
        channelLocalIds
            ? target_model.getBdIdRangeForChannel(col, row, channel, channelDir)
                  .first
            : 0;
    uint32_t bd_id =
        constBdId ? *constBdId : bd_op.getBdId().value_or(placeholderId);
    uint64_t register_addr =
        (channelLocalIds ? target_model.getDmaBdAddress(col, row, bd_id,
                                                        channel, channelDir)
                         : target_model.getDmaBdAddress(col, row, bd_id)) +
        target_model.getDmaBdAddressOffset(col, row);
    std::optional<uint64_t> staticByteAddress;
    // On the runtime-bd_id path the patched register (BD buffer-address word)
    // is itself runtime: getBdRegisterBase(bd_id) + getDmaBdAddressOffset.
    // Emitted as an SSA operand on the address patch; null keeps the static
    // constant.
    Value runtimeRegisterAddr;
    if (bdId && !getConstantIntValue(bdId)) {
      Value base = getBdRegisterBase(builder, bd_op.getLoc(), target_model, col,
                                     row, bdId, channel, channelDir);
      runtimeRegisterAddr = arith::AddIOp::create(
          builder, bd_op.getLoc(), base,
          createConstantI32(builder, bd_op.getLoc(),
                            target_model.getDmaBdAddressOffset(col, row)));
    }

    // emitUpdateBdAddressFromOffsetParameter bakes a compile-time register
    // address into npu.update_from_scratchpad, so pairing it with a BD drawn
    // from the runtime pool would patch whichever BD that literal names rather
    // than the one just configured.
    if (bd_op.getOffsetStateTableIdxAttr() && runtimeRegisterAddr)
      return bd_op->emitOpError(
          "offset_state_table_idx is not supported with a runtime bd_id; the "
          "scratchpad update targets a compile-time BD register address.");

    // A buffer descriptor can refer to a statically allocated aie.buffer, or to
    // a DDR buffer which will be passed as a runtime argument (block
    // argument). Try to find the root block argument, either directly or
    // through supported subview/view/cast chains.
    mlir::BlockArgument buf_arg = nullptr;
    int64_t offset = 0;

    if (auto directArg = llvm::dyn_cast<mlir::BlockArgument>(buf)) {
      buf_arg = directArg;
      offset = 0;
    } else if (auto traceResult = traceSubviewToBlockArgument(buf)) {
      buf_arg = traceResult->rootArg;
      offset = traceResult->offsetInBytes;
    }

    if (buf_arg) {
      if (!target_model.isShimNOCTile(tile.getCol(), tile.getRow())) {
        return bd_op->emitOpError("DDR memory (runtime input arguments) can "
                                  "only be referred to on shim tiles.");
      }

      std::optional<unsigned> hostIdx = getHostBufferArgIndex(buf_arg);
      if (!hostIdx)
        return bd_op->emitOpError(
            "buffer must resolve to a memref argument of the runtime sequence");
      unsigned arg_idx = *hostIdx;
      // arg_plus = buffer byte offset. The dma_bd offset is a single element
      // offset (stride 1); a constant folds to a constant (byte-identical to
      // before), a runtime offset operand is built with arith. `offset` here is
      // the constant subview base in bytes.
      OpFoldResult offsetOfr = unsignedOffset(builder, bd_op);
      OpFoldResult oneStride = builder.getI32IntegerAttr(1);
      Value argPlus =
          buildArgPlusValue(builder, bd_op.getLoc(), {offsetOfr}, {oneStride},
                            bd_op.getBufferElementTypeWidthInBytes(), offset,
                            target_model.getAddressGenGranularity() / 8);
      if (!argPlus)
        return failure();
      NpuAddressPatchOp::create(builder, bd_op.getLoc(),
                                /*addr*/ register_addr,
                                /*addr_val*/ runtimeRegisterAddr,
                                /*arg_idx*/ arg_idx, argPlus);
    } else if (AIE::BufferOp buffer =
                   llvm::dyn_cast<AIE::BufferOp>(buf.getDefiningOp())) {
      std::optional<uint32_t> bufferAddr = buffer.getAddress();
      if (!bufferAddr.has_value()) {
        return bd_op->emitOpError(
            "Cannot lower buffer without associated address. Run pass "
            "--aie-assign-buffer-addresses first or manually assign an "
            "address.");
      }
      uint64_t buf_addr = *bufferAddr;
      // A memtile DMA sees neighbour memories via getMemLocalBaseAddress().
      if (target_model.isMemTile(col, row)) {
        int memCol = buffer.getTileOp().getCol();
        int memRow = buffer.getTileOp().getRow();
        std::optional<uint32_t> addrOffset =
            target_model.getMemLocalBaseAddress(col, row, memCol, memRow);
        if (!addrOffset)
          return bd_op->emitOpError("the memory of tile (")
                 << memCol << ", " << memRow
                 << ") is not reachable from the DMA of memtile (" << col
                 << ", " << row << ")";
        buf_addr += *addrOffset;
      }

      const AIE::DmaBdField &addrBits = layout->bufferOffset;
      uint64_t divisor = getBdAddressUnit(target_model, col, row);
      uint64_t maxByteAddr = (uint64_t(addrBits.mask()) + 1) * divisor - 1;
      if (buf_addr > maxByteAddr)
        return bd_op->emitOpError("buffer address exceeds the tile's DMA "
                                  "address field.");

      // getOffsetInBytes() folds a runtime offset to 0, so it may only be read
      // on the constant path; a runtime offset is added with arith instead.
      bool constOffset = !bd_op.getOffset() || bd_op.getConstantOffset();
      Location loc = bd_op.getLoc();
      Value addrField;
      if (constOffset) {
        buf_addr += bd_op.getOffsetInBytes();
        if (buf_addr > maxByteAddr)
          return bd_op->emitOpError("buffer address exceeds the tile's DMA "
                                    "address field.");
        staticByteAddress = buf_addr;
        addrField =
            createConstantI32(builder, loc, addrBits.place(buf_addr / divisor));
      } else {
        Value byteAddr =
            buildArgPlusValue(builder, loc, {OpFoldResult(bd_op.getOffset())},
                              {OpFoldResult(builder.getI32IntegerAttr(1))},
                              bd_op.getBufferElementTypeWidthInBytes(),
                              (int64_t)buf_addr, divisor);
        if (!byteAddr)
          return failure();
        Type i64 = builder.getI64Type();
        Value fits = builder.createOrFold<arith::CmpIOp>(
            loc, arith::CmpIPredicate::ule, byteAddr,
            arith::ConstantOp::create(builder, loc,
                                      IntegerAttr::get(i64, maxByteAddr)));
        if (failed(emitRuntimeCheck(builder, loc, fits,
                                    "a runtime DMA offset puts the buffer "
                                    "address past the tile's DMA address "
                                    "field")))
          return failure();
        if (divisor != 1)
          byteAddr = arith::DivUIOp::create(
              builder, loc, byteAddr,
              arith::ConstantOp::create(builder, loc,
                                        IntegerAttr::get(i64, divisor)));
        addrField = arith::TruncIOp::create(builder, loc, builder.getI32Type(),
                                            byteAddr);
        if (addrBits.shift != 0)
          addrField = arith::ShLIOp::create(
              builder, loc, addrField,
              createConstantI32(builder, loc, addrBits.shift));
      }
      // The register holding the address word. A runtime bd_id makes it
      // runtime too; a pinned one folds to the literal the static path uses.
      Value regAddrVal =
          runtimeRegisterAddr
              ? runtimeRegisterAddr
              : createConstantI32(builder, loc,
                                  static_cast<uint32_t>(register_addr));
      uint32_t addrMask = addrBits.place(0xFFFFFFFF);
      if (addrMask == 0xFFFFFFFF)
        NpuWrite32Op::create(builder, loc, regAddrVal, addrField, nullptr,
                             nullptr, nullptr);
      else
        NpuMaskWrite32Op::create(builder, loc, regAddrVal, addrField,
                                 createConstantI32(builder, loc, addrMask),
                                 nullptr, nullptr, nullptr);
    } else {
      return bd_op->emitOpError(
          "Buffer argument must be a constant aie.buffer, a runtime sequence "
          "input argument, or a supported chain of memref.subview, "
          "memref.view, memref.cast, or memref.reinterpret_cast operations "
          "rooted at a block argument. Subviews must be static and contiguous; "
          "views must have a constant byte shift and no dynamic result sizes.");
    }

    // If this BD has an offset_state_table_idx, emit update_from_scratchpad to
    // add the runtime offset to the BD address register. This is applied after
    // the base address is set (by either NpuAddressPatchOp for DDR buffers or
    // NpuMaskWrite32Op/NpuWrite32Op for on-chip buffers), since the hardware
    // update_from_scratchpad instruction is additive -- it reads the existing
    // register value and adds a computed delta to it.
    if (bd_op.getOffsetStateTableIdxAttr()) {
      auto bufType = bd_op.getBuffer().getType();
      if (failed(emitUpdateBdAddressFromOffsetParameter(
              builder, bd_op, bufType, register_addr, target_model, col, row,
              staticByteAddress, lengthField)))
        return failure();
    }

    return success();
  }

  // The lock / packet / next_bd fields for a BD block. A runtime lock value is
  // guarded and encoded with `builder`; only the dynamic path reaches that.
  FailureOr<BdTemplateFields> gatherBdTemplateFields(
      OpBuilder &builder, Block &block, AIE::DMABDOp bd_op, AIE::TileOp &tile,
      const AIE::AIETargetModel &target_model, AIE::DMAChannelDir channelDir,
      std::optional<xilinx::AIE::PacketInfoAttr> packet,
      bool outOfOrder = false) {
    BdTemplateFields f;
    // Out-of-order S2MM ignores Next_BD; the IR chain only lists the receive
    // BDs. Leave the BDs unchained, as the static AIE-RT lowering does.
    if (!outOfOrder) {
      if (std::optional<uint32_t> nextBdId = bd_op.getNextBdId()) {
        f.next_bd_id = *nextBdId;
        f.use_next_bd = 1;
      } else if (Value nextBdIdVal = runtimeNextBdId.lookup(bd_op)) {
        f.next_bd_id_val = nextBdIdVal;
        f.use_next_bd = 1;
      }
    }

    auto info = bd_op.getPacket().value_or(packet.value_or(nullptr));
    if (info) {
      if (!info.isAssigned()) {
        bd_op.emitOpError("packet has no pkt_id; allocation assigns one, so a "
                          "header at this level must carry it");
        return failure();
      }
      f.enable_packet = 1;
      // Where the packet type is a channel setting, it is written to the
      // channel before each start (placeChannelPacketTypeWrites).
      if (!hasChannelPacketType(target_model, tile.getCol(), tile.getRow()))
        f.packet_type = info.getPktType();
      f.packet_id = info.assignedId();
    }

    if (std::optional<int32_t> oooId = bd_op.getOutOfOrderId())
      f.out_of_order_id = *oooId;

    if (std::optional<AIE::BDIterationAttr> iter = bd_op.getIteration())
      f.iteration_current = iter->getCurrent();

    // AcquireGreaterEqual is encoded negated, so a runtime one must be >= 1:
    // a field of 0 would mean "acquire == 0".
    auto lockValue = [&](AIE::UseLockOp op, int32_t &constOut,
                         Value &valueOut) -> LogicalResult {
      if (std::optional<int64_t> c = getConstantIntValue(op.getValue())) {
        constOut = op.acquireGE() ? -static_cast<int32_t>(*c)
                                  : static_cast<int32_t>(*c);
        return success();
      }
      Location loc = op.getLoc();
      int32_t minValue = op.acquireGE() ? 1 : 0;
      int32_t maxValue = target_model.getMaxLockValue();
      Value fromMin = builder.createOrFold<arith::SubIOp>(
          loc, op.getValue(), createConstantI32(builder, loc, minValue));
      Value inRange = builder.createOrFold<arith::CmpIOp>(
          loc, arith::CmpIPredicate::ule, fromMin,
          createConstantI32(builder, loc, maxValue - minValue));
      if (failed(emitRuntimeCheck(builder, loc, inRange,
                                  "a runtime lock value must be in [" +
                                      Twine(minValue) + ":" + Twine(maxValue) +
                                      "]")))
        return failure();
      valueOut = op.getValue();
      if (op.acquireGE())
        valueOut = arith::SubIOp::create(
            builder, loc, createConstantI32(builder, loc, 0), valueOut);
      return success();
    };

    AIE::UseLockOp acquire_op, release_op;
    if (failed(
            AIE::verifyBdLockPair(block, outOfOrder, acquire_op, release_op)))
      return failure();
    // A ControlMM2S or TraceS2MM BD has no lock fields, so a lock it uses would
    // be dropped, whether or not the lock has an ID yet.
    if (const AIE::DmaBdLayout *layout = target_model.getDmaBdLayout(
            tile.getCol(), tile.getRow(), channelDir)) {
      StringRef missing;
      if (release_op && !layout->lockRelValue.exists())
        missing = "lock_rel_val";
      else if (acquire_op && !layout->lockAcqEnable.exists())
        missing = "lock_acq_enable";
      if (!missing.empty())
        return bd_op->emitOpError()
               << AIE::stringifyDMAChannelDir(channelDir)
               << " buffer descriptors have no " << missing << " field";
    }
    // A memtile BD may use locks of its neighbours, so each lock ID is offset
    // by the base index of the tile that owns that lock, as in AIERT.cpp.
    auto lockIdFor = [&](AIE::LockOp lock, int32_t id) -> FailureOr<int32_t> {
      if (!target_model.isMemTile(tile.getCol(), tile.getRow()))
        return id;
      std::optional<uint32_t> offset = target_model.getLockLocalBaseIndex(
          tile.getCol(), tile.getRow(), lock.colIndex(), lock.rowIndex());
      if (!offset) {
        bd_op.emitOpError("the locks of tile (")
            << lock.colIndex() << ", " << lock.rowIndex()
            << ") are not reachable from the DMA of memtile (" << tile.getCol()
            << ", " << tile.getRow() << ")";
        return failure();
      }
      return id + static_cast<int32_t>(*offset);
    };
    // verifyBdLockPair allows a BD to acquire alone or release alone where the
    // BD's fields allow it (an out-of-order BD, or SupportsOneSidedBdLocks).
    if (acquire_op) {
      AIE::LockOp acq_lock = acquire_op.getLockOp();
      if (std::optional<int32_t> acqLockId = acq_lock.getLockID()) {
        FailureOr<int32_t> id = lockIdFor(acq_lock, *acqLockId);
        if (failed(id))
          return failure();
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
        f.lock_acq_id = *id;
        if (failed(lockValue(acquire_op, f.lock_acq_val, f.lock_acq_val_val)))
          return failure();
        f.lock_acq_enable = 1;
      }
    }
    if (release_op) {
      AIE::LockOp rel_lock = release_op.getLockOp();
      if (std::optional<int32_t> relLockId = rel_lock.getLockID()) {
        FailureOr<int32_t> id = lockIdFor(rel_lock, *relLockId);
        if (failed(id))
          return failure();
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
        f.lock_rel_id = *id;
        if (failed(lockValue(release_op, f.lock_rel_val, f.lock_rel_val_val)))
          return failure();
      }
    }
    return f;
  }

  // Dynamic (runtime SSA size/stride/len/bd_id) BD lowering, the dma_task
  // sibling of DmaToNpuPattern::lowerDynamic. Reaching this function at all
  // means the design targets the EmitC (C++ TXN) builder, never the static
  // binary target: a design meant for the binary target is unrolled to
  // all-constant before this pass runs. Scope (a tile type with a BD register
  // layout, no padding, realizability) is enforced by the caller;
  // buildBdWords picks the layout from the tile.
  LogicalResult
  rewriteSingleBDDynamic(OpBuilder &builder, Block &block, AIE::DMABDOp bd_op,
                         AIE::TileOp &tile, int channel,
                         AIE::DMAChannelDir channelDir,
                         std::optional<xilinx::AIE::PacketInfoAttr> packet,
                         Value runtimeBdId = nullptr, bool outOfOrder = false) {
    const auto &target_model = AIE::getTargetModel(bd_op);
    Location loc = bd_op.getLoc();
    int col = tile.getCol();
    int row = tile.getRow();

    auto fieldsOr =
        gatherBdTemplateFields(builder, block, bd_op, tile, target_model,
                               channelDir, packet, outOfOrder);
    if (failed(fieldsOr))
      return failure();
    // failed() above guards the deref; FailureOr hides the std::optional base's
    // has_value(), so the checker cannot see the guard (suppressed below).
    BdTemplateFields f = *fieldsOr; // NOLINT

    // The bd_id as an OpFoldResult: the runtime pool value if present, else the
    // pinned constant attribute. On the non-runtime path verifyBdInBlock (run
    // for every block before any lowering, with hasRuntimeBdId == !runtimeBdId)
    // has already required the attribute, so the access is guaranteed set here.
    OpFoldResult bdIdOfr;
    if (runtimeBdId) {
      bdIdOfr = runtimeBdId;
    } else {
      std::optional<uint32_t> staticBdId = bd_op.getBdId();
      if (!staticBdId)
        llvm::reportFatalInternalError("static bd_id must be assigned (checked "
                                       "by verifyBdInBlock before lowering)");
      bdIdOfr = builder.getI32IntegerAttr(*staticBdId);
    }

    // Normalize sizes/strides to memcpy_nd's operand form (the shared
    // emitter's contract), with a d3 when the BD runs with one, as on the
    // static path. Absent leading dims are padded with size 1 / stride 0.
    // dma_bd's mixed lists are outermost-first and variable-length. A BD with
    // no dims is a contiguous scan, so its innermost stride is 1, which keeps
    // it linear like the static path.
    SmallVector<OpFoldResult> sizes(bd_op.getMixedSizes());
    SmallVector<OpFoldResult> strides(bd_op.getMixedStrides());
    std::optional<AIE::BDIterationAttr> iter = bd_op.getIteration();
    bool d3Form = target_model.hasBdD3AddressDim(col, row) &&
                  (sizes.size() == 5 || (iter && sizes.size() == 4));
    size_t rank = d3Form ? 5 : 4;
    if (sizes.size() > rank || strides.size() > rank ||
        (iter && sizes.size() == rank))
      return bd_op->emitOpError(
          "At most four data layout transformation dimensions may be "
          "provided; aie-decompose-large-dma-bd splits a longer one.");
    OpFoldResult one = builder.getI64IntegerAttr(1);
    OpFoldResult zeroOfr = builder.getI64IntegerAttr(0);
    SmallVector<OpFoldResult, 5> sizesN(rank, one), stridesN(rank, zeroOfr);
    if (strides.empty())
      stridesN.back() = one;
    for (size_t i = 0; i < sizes.size(); i++) {
      sizesN[rank - sizes.size() + i] = sizes[i];
      stridesN[rank - strides.size() + i] = strides[i];
    }
    // The iteration attribute takes the outermost (iteration) slot, which
    // verifyTaskBDDimensions has kept free of sizes/strides.
    if (iter) {
      sizesN.front() = builder.getI64IntegerAttr(iter->getSize());
      stridesN.front() = builder.getI64IntegerAttr(iter->getStride());
    }
    // len as OpFoldResult: the runtime operand if present, else the static_len
    // attr (a constant BD with runtime sizes/strides still reaches here). With
    // runtime dims and no len, the transfer is the extent of every dim but the
    // iteration (d0*d1*d2, and d3 where there is one); with
    // constant dims or none, it is the whole buffer, as on the static path.
    // That default needs a constant offset, or it could run past the buffer.
    OpFoldResult lenOfr;
    if (Value lenOperand = bd_op.getLen())
      lenOfr = lenOperand;
    else if (std::optional<int32_t> constLen = bd_op.getConstantLen())
      lenOfr = builder.getI32IntegerAttr(*constLen);
    else if (bd_op.getSizes().empty() && bd_op.getStrides().empty()) {
      auto bufTy = bd_op.getBuffer().getType();
      if (!bufTy.hasStaticShape() ||
          (bd_op.getOffset() && !bd_op.getConstantOffset()))
        return bd_op->emitOpError(
            "runtime-valued BD requires an explicit transfer length; provide a "
            "`len` for this buffer descriptor.");
      lenOfr = builder.getI64IntegerAttr(bufTy.getNumElements());
    }

    // As on the static path, every dim but the iteration must cover a
    // constant length exactly.
    std::optional<int64_t> constLen =
        lenOfr ? getConstantIntValue(lenOfr) : std::nullopt;
    std::optional<int64_t> dimsLen = 1;
    for (OpFoldResult s : llvm::drop_begin(sizesN)) {
      std::optional<int64_t> c = getConstantIntValue(s);
      if (!c) {
        dimsLen.reset();
        break;
      }
      *dimsLen *= *c;
    }
    uint64_t elemWidth =
        static_cast<uint64_t>(bd_op.getBufferElementTypeWidthInBytes()) * 8;
    if (!sizes.empty() && constLen && dimsLen && *dimsLen != *constLen) {
      StringRef addressDims = d3Form ? "four" : "three";
      auto err = bd_op->emitOpError(
                     "Buffer descriptor length does not match length of "
                     "transfer expressed by lowest ")
                 << addressDims
                 << " dimensions of data layout transformation strides/wraps. "
                 << "BD length is " << (*constLen * elemWidth / 8)
                 << " bytes. Lowest " << addressDims
                 << " dimensions of data layout transformation would result in "
                    "transfer of "
                 << (*dimsLen * elemWidth / 8) << " bytes. ";
      err.attachNote() << "Do not include the highest dimension size in "
                          "transfer length, as this is the BD repeat count.";
      return failure();
    }

    // A BD without addressing dims, or whose dims are a unit-stride d0 alone,
    // is a plain linear transfer of `len` elements (canonicalization strips a
    // contiguous [1, 1, 1, N] to this form, and the static path encodes it
    // linear from `len` alone), so give it exactly that shape. With any other
    // dims, `len` must agree with their extent.
    bool linear =
        sizes.empty() ||
        (lenOfr && isConstantIntValue(stridesN.back(), 1) &&
         llvm::all_of(ArrayRef(sizesN).drop_back(),
                      [](OpFoldResult v) { return isConstantIntValue(v, 1); }));
    if (linear) {
      // A runtime d0 the shape replaces must still equal `len`, as the static
      // path requires, so a mismatch is refused on the host. (A constant d0
      // beside a runtime `len` is taken as a placeholder and dropped.)
      if (!sizes.empty() && !getConstantIntValue(sizesN.back()) &&
          sizesN.back() != lenOfr) {
        Value d0V = getAsI64(builder, loc, sizesN.back());
        Value lenV = getAsI64(builder, loc, lenOfr);
        if (!d0V || !lenV)
          return failure();
        Value same = builder.createOrFold<arith::CmpIOp>(
            loc, arith::CmpIPredicate::eq, d0V, lenV);
        if (failed(emitRuntimeCheck(builder, loc, same,
                                    "a runtime DMA length must equal the "
                                    "d0*d1*d2 extent of its dimensions")))
          return failure();
      }
      sizesN.back() = lenOfr;
      stridesN.back() = one;
    }

    // The BD-level repeat_count (encoder output) is unused here: the dma_task
    // queue push is emitted separately by DMAStartTaskOpPattern from the task
    // op's repeat_count, not the BD's outer dim.
    SmallVector<Value> bdWords;
    Value bdRepeatCount;
    if (failed(buildBdWords(builder, loc, target_model, col, row, f, sizesN,
                            stridesN, elemWidth, bd_op.getBurstLength(),
                            bd_op.getAxcacheOrDefault(),
                            linear ? OpFoldResult() : lenOfr, bdRepeatCount,
                            bdWords, channelDir)))
      return failure();

    // The walk must stay inside the host buffer it reads or writes.
    if (auto trace = traceSubviewToBlockArgument(bd_op.getBuffer())) {
      OpFoldResult offsetOfr = unsignedOffset(builder, bd_op);
      if (failed(guardWithinHostBuffer(
              builder, loc, cast<BaseMemRefType>(trace->rootArg.getType()),
              trace->offsetInBytes, elemWidth / 8, {offsetOfr}, {one}, sizesN,
              stridesN)))
        return failure();
    }

    // A runtime bd_id addresses the BD as an offset into its pool. The private
    // pools of the ControlMM2S and TraceS2MM channels are small and sit next
    // to each other and to channel registers, so the id must be in the pool.
    if (runtimeBdId &&
        AIE::getDMAChannelBundle(channelDir) != AIE::WireBundle::DMA) {
      auto [first, last] =
          target_model.getBdIdRangeForChannel(col, row, channel, channelDir);
      Value id = getAsI64(builder, loc, runtimeBdId);
      Value fromFirst = builder.createOrFold<arith::SubIOp>(
          loc, id,
          arith::ConstantOp::create(builder, loc,
                                    builder.getI64IntegerAttr(first)));
      Value inPool = builder.createOrFold<arith::CmpIOp>(
          loc, arith::CmpIPredicate::ule, fromFirst,
          arith::ConstantOp::create(
              builder, loc, builder.getI64IntegerAttr(last - first - 1)));
      if (failed(emitRuntimeCheck(builder, loc, inPool,
                                  "a runtime BD id must be in [" +
                                      Twine(first) + ":" + Twine(last - 1) +
                                      "] for " +
                                      AIE::stringifyDMAChannelDir(channelDir) +
                                      " channel " + Twine(channel))))
        return failure();
    }

    // One blockwrite carries the whole register block for BD configuration.
    Value bdBase = getBdRegisterBase(builder, loc, target_model, col, row,
                                     bdIdOfr, channel, channelDir);
    NpuBlockWriteValuesOp::create(builder, loc, bdBase, bdWords);
    const AIE::DmaBdLayout *layout =
        target_model.getDmaBdLayout(col, row, channelDir);
    return setAddressForSingleBD(
        builder, bd_op, tile, channel, channelDir, bdIdOfr,
        layout ? OpFoldResult(bdWords[layout->bufferLength.word])
               : OpFoldResult());
  }

  LogicalResult
  rewriteSingleBD(OpBuilder &builder, Block &block, AIE::TileOp &tile,
                  int channel, AIE::DMAChannelDir channelDir,
                  std::optional<xilinx::AIE::PacketInfoAttr> packet,
                  bool outOfOrder = false) {
    AIE::DMABDOp bd_op = getBdForBlock(block);
    Value runtimeBdId = bd_op.getBdIdVal();
    const auto &target_model = AIE::getTargetModel(bd_op);
    if (failed(verifyRuntimeBdTarget(bd_op, target_model, tile.getCol(),
                                     tile.getRow(), channelDir)))
      return failure();
    // Only the channel's pool is checked, and only on AIE4: earlier targets
    // leave this to --aie-assign-runtime-sequence-bd-ids.
    if (std::optional<uint32_t> id = bd_op.getBdId();
        id && llvm::isa<AIE::AIE4TargetModel>(target_model) &&
        !target_model.isBdInChannelPool(tile.getCol(), tile.getRow(), *id,
                                        channel, channelDir))
      return bd_op->emitOpError("BD ID ")
             << *id << " is not in the BD pool of "
             << AIE::stringifyDMAChannelDir(channelDir) << " channel "
             << channel;
    auto buffer_type = bd_op.getBuffer().getType();
    uint32_t addr_granularity = target_model.getAddressGenGranularity();

    // Runtime (SSA) sizes/strides/len/offset take the dynamic BD-word encoder
    // path; a runtime bd_id (dynamic free-list pool) also forces it, since the
    // BD register addresses are then runtime and cannot fold into a blockwrite,
    // and so does a runtime next_bd, which is a runtime field in the words.
    // A fully-constant descriptor with a pinned bd_id takes the static path
    // below unchanged. The encoder covers every tile type that has a BD
    // register layout (see buildBdWords), so anything the dynamic path can't
    // represent stays a clean diagnostic.
    bool runtimeLen = bd_op.getLen() && !bd_op.getConstantLen();
    bool runtimeOffset = bd_op.getOffset() && !bd_op.getConstantOffset();
    bool runtimeDims =
        llvm::any_of(bd_op.getMixedSizes(),
                     [](OpFoldResult s) { return !getConstantIntValue(s); }) ||
        llvm::any_of(bd_op.getMixedStrides(),
                     [](OpFoldResult s) { return !getConstantIntValue(s); });
    bool runtimeNextBd = runtimeNextBdId.contains(bd_op);
    bool runtimeLock =
        llvm::any_of(block.getOps<AIE::UseLockOp>(), [](AIE::UseLockOp op) {
          return !getConstantIntValue(op.getValue());
        });
    if (runtimeLen || runtimeDims || runtimeOffset || runtimeBdId ||
        runtimeNextBd || runtimeLock) {
      // The verifier leaves a runtime offset, bd_id, next_bd or lock value as
      // the only ways here. An offset that depends on a runtime-sequence loop
      // is constant by now if the loop was unrolled.
      if (bd_op.getLengthStateTableIdxAttr())
        return bd_op->emitOpError("length_parameter requires a constant "
                                  "offset, bd_id, next_bd and lock value");
      int col = tile.getCol(), row = tile.getRow();
      if (!target_model.isShimNOCTile(col, row) &&
          !target_model.isMemTile(col, row) &&
          !target_model.isCoreTile(col, row))
        return bd_op->emitOpError(
            "runtime-valued BD size/stride/len/bd_id/next_bd/lock value is "
            "only supported on tiles with a DMA buffer descriptor layout (shim "
            "NOC, mem and "
            "core tiles); use compile-time constants here.");
      if (bd_op.getPadDimensions().has_value())
        return bd_op->emitOpError(
            "zero padding is not supported with runtime sizes/strides/len.");
      // Realizability of the constant size/stride operands (runtime ones are
      // guarded at lowering by the shared encoder). Mixed lists are
      // outermost-first; the helper wants innermost-first.
      uint64_t elemWidth =
          static_cast<uint64_t>(bd_op.getBufferElementTypeWidthInBytes()) * 8;
      SmallVector<OpFoldResult, 5> sizesRev(
          llvm::reverse(bd_op.getMixedSizes()));
      SmallVector<OpFoldResult, 5> stridesRev(
          llvm::reverse(bd_op.getMixedStrides()));
      // A d3 of size 1 is dropped, stride and all, as on the static path.
      bool d3Form = target_model.hasBdD3AddressDim(col, row) &&
                    (sizesRev.size() == 5 ||
                     (bd_op.getIteration() && sizesRev.size() == 4));
      if (d3Form && stridesRev.size() == sizesRev.size() &&
          isConstantIntValue(sizesRev[3], 1)) {
        sizesRev.erase(sizesRev.begin() + 3);
        stridesRev.erase(stridesRev.begin() + 3);
      }
      // The iteration is the fourth entry, or the fifth with a d3, unless the
      // iteration attribute holds it.
      std::optional<int> iterDim;
      if (!bd_op.getIteration())
        iterDim = sizesRev.size() == 5 ? 4 : 3;
      if (failed(verifyConstBdRealizability(
              bd_op, sizesRev, stridesRev, elemWidth,
              target_model.getAddressGenGranularity(), iterDim)))
        return failure();
      return rewriteSingleBDDynamic(builder, block, bd_op, tile, channel,
                                    channelDir, packet, runtimeBdId,
                                    outOfOrder);
    }

    // Static path: bd_id is a pinned attribute (the dynamic/runtime-bd_id path
    // returned above) and the offset is constant (runtime offset routed above).
    // verifyBdInBlock (run for every block before lowering, with the static
    // path implying hasRuntimeBdId == false) has already required the
    // attribute.
    std::optional<uint32_t> bdIdAttr = bd_op.getBdId();
    if (!bdIdAttr)
      llvm::reportFatalInternalError("static bd_id must be assigned (checked "
                                     "by verifyBdInBlock before lowering)");
    uint32_t bd_id = *bdIdAttr;
    int64_t offset = bd_op.getOffsetInBytes();
    uint64_t len = bd_op.getLenInBytes();
    uint64_t len_addr_granularity = len * 8 / addr_granularity;

    if (offset * 8 % addr_granularity != 0) {
      return bd_op->emitOpError("Offset must be aligned to ")
             << (addr_granularity / 8) << " byte boundary.";
    }

    // A runtime length may start from zero: the update below adds to it.
    if (len < addr_granularity / 8 && !bd_op.getLengthStateTableIdxAttr()) {
      return bd_op->emitOpError("Transfer size of ")
             << len << " bytes falls below minimum hardware transfer unit of "
             << (addr_granularity / 8) << " bytes.";
    }
    // The owning storage must outlive the ArrayRef view below.
    std::optional<llvm::SmallVector<AIE::BDDimLayoutAttr>> dimsStorage =
        bd_op.getConstantDimensions();
    if (!dimsStorage)
      return bd_op->emitOpError("internal error folding BD dimensions");
    // The iteration attribute rides in the outermost (iteration) slot of the
    // dimensioned form, so a BD without dims becomes one contiguous dimension.
    std::optional<AIE::BDIterationAttr> iter = bd_op.getIteration();
    if (iter && dimsStorage->empty())
      dimsStorage->push_back(AIE::BDDimLayoutAttr::get(
          builder.getContext(), len / bd_op.getBufferElementTypeWidthInBytes(),
          1));
    // Padding, innermost aligned with the dims.
    SmallVector<AIE::BDPadLayoutAttr> padStorage;
    if (std::optional<llvm::ArrayRef<AIE::BDPadLayoutAttr>> pads =
            bd_op.getPadDimensions())
      padStorage.assign(pads->begin(), pads->end());
    // With a fourth addressing dimension, five entries (or four alongside the
    // iteration attribute) are [iteration, d3, d2, d1, d0]; four without it
    // keep [iteration, d2, d1, d0]. A d3 of size 1 is dropped with its pad.
    bool useD3 = false;
    if (target_model.hasBdD3AddressDim(tile.getCol(), tile.getRow()) &&
        (dimsStorage->size() == 5 || (iter && dimsStorage->size() == 4))) {
      size_t d3Index = dimsStorage->size() == 5 ? 1 : 0;
      if ((*dimsStorage)[d3Index].getSize() == 1) {
        dimsStorage->erase(dimsStorage->begin() + d3Index);
        if (padStorage.size() >= 4) {
          auto *d3Pad = padStorage.begin() + (padStorage.size() - 4);
          if (d3Pad->getConstPadBefore() || d3Pad->getConstPadAfter())
            return bd_op->emitOpError()
                   << "D3 zero padding is not supported on this tile.";
          padStorage.erase(d3Pad);
        }
      } else {
        useD3 = true;
      }
    }
    if (useD3 && bd_op.getLengthStateTableIdxAttr())
      return bd_op->emitOpError(
          "a runtime length is not supported with a fourth addressing "
          "dimension (d3)");
    size_t numSlots = useD3 ? 5 : 4;
    size_t iterSlot = numSlots - 1;
    std::optional<llvm::ArrayRef<AIE::BDDimLayoutAttr>> dims;
    if (!dimsStorage->empty())
      dims = llvm::ArrayRef<AIE::BDDimLayoutAttr>(*dimsStorage);
    llvm::SmallVector<int64_t, 4> sizes =
        llvm::SmallVector<int64_t, 4>(numSlots, 0);
    llvm::SmallVector<int64_t, 4> strides =
        llvm::SmallVector<int64_t, 4>(numSlots, 0);

    std::optional<llvm::ArrayRef<AIE::BDPadLayoutAttr>> padDims;
    if (bd_op.getPadDimensions())
      padDims = llvm::ArrayRef<AIE::BDPadLayoutAttr>(padStorage);
    llvm::SmallVector<int64_t, 4> padBefore =
        llvm::SmallVector<int64_t, 4>(4, 0);
    llvm::SmallVector<int64_t, 4> padAfter =
        llvm::SmallVector<int64_t, 4>(4, 0);
    llvm::fill(padBefore, 0);
    llvm::fill(padAfter, 0);

    auto d0size = 0;
    auto d0stride = 0;
    auto d1size = 0;
    auto d1stride = 0;
    auto d2size = 0;
    auto d2stride = 0;
    auto d3size = 0;
    auto d3stride = 0;
    auto iteration_size = 0;
    auto iteration_stride = 0;

    if (dims && !dims->empty()) {
      llvm::SmallVector<int64_t, 4> input_sizes =
          llvm::SmallVector<int64_t, 4>(numSlots, 1);
      llvm::SmallVector<int64_t, 4> input_strides =
          llvm::SmallVector<int64_t, 4>(numSlots, 0);
      if (dims->size() > numSlots) {
        return bd_op->emitOpError(
            "At most four data layout transformation dimensions may be "
            "provided; aie-decompose-large-dma-bd splits a longer one.");
      }

      for (size_t i = 0; i < dims->size(); i++) {
        // Pass down dimensions in reverse order; in the MLIR, this allows
        // us to specify step sizes/wraps in the same order as we would
        // access a multi-dim C array, with the highest dimension first.
        int j = dims->size() - i - 1;
        input_sizes[i] = (*dims)[j].getSize();
        input_strides[i] = (*dims)[j].getStride();
      }
      if (iter) {
        input_sizes[iterSlot] = iter->getSize();
        input_strides[iterSlot] = iter->getStride();
      }

      // d3 (repeat) is excluded; a repeated linear transfer is still linear.
      // A contiguous row-major ND access on a shim NOC tile is also lowered
      // using the wide buffer_length register, exempt from the 10-bit ND
      // wrap-size limit.  Canonicalization zeroes size-1 strides before this
      // pass runs, so isContiguousTransfer is sufficient.
      // A linear transfer leaves the wraps unset, and the pads apply to them.
      bool treatAsLinear =
          !padDims.has_value() &&
          (useD3 ? isLinearModeD3Transfer(target_model, tile.getCol(),
                                          tile.getRow(), input_sizes,
                                          input_strides)
                 : isLinearModeTransfer(target_model, tile.getCol(),
                                        tile.getRow(), input_sizes,
                                        input_strides));
      if (!treatAsLinear && bd_op.getLengthStateTableIdxAttr())
        AIE::placeRuntimeLengthDimension(input_sizes, input_strides);

      if (padDims.has_value()) {
        const AIE::DmaBdLayout *layout =
            target_model.getDmaBdLayout(tile.getCol(), tile.getRow());
        size_t numPadFields = layout ? layout->padFields().size() : 0;
        if (numPadFields == 0)
          return bd_op->emitOpError()
                 << "Padding is only supported by memtile dma bds.";
        if (padDims->size() > dims->size())
          return bd_op->emitOpError()
                 << "Mismatch number of dimensions between padding(s)"
                 << " and wrap(s) and stride(s).";
        for (auto [d, pad] : llvm::enumerate(llvm::reverse(*padDims)))
          if (d >= numPadFields &&
              (pad.getConstPadBefore() || pad.getConstPadAfter()))
            return bd_op->emitOpError()
                   << "D" << d
                   << " zero padding is not supported on this tile.";
        if (channelDir == AIE::DMAChannelDir::MM2S) {
          for (size_t i = 0; i < padDims->size(); i++) {
            int j = padDims->size() - i - 1;
            // Only d0, d1 and d2 have pad fields; a d3 pad is refused above.
            if (useD3 && i >= 3)
              continue;
            padBefore[i] = (*padDims)[j].getConstPadBefore();
            padAfter[i] = (*padDims)[j].getConstPadAfter();
          }
          for (size_t i = padDims->size();
               i < std::min<size_t>(dims->size(), 4); i++) {
            padBefore[i] = 0;
            padAfter[i] = 0;
          }
          int64_t elementBytes = bd_op.getBufferElementTypeWidthInBytes();
          if ((padBefore[0] * elementBytes) % 4 ||
              (padAfter[0] * elementBytes) % 4)
            return bd_op->emitOpError()
                   << "Inner-most padding count must result in padding in "
                      "32-bit words.";
          padBefore[0] = padBefore[0] * elementBytes / 4;
          padAfter[0] = padAfter[0] * elementBytes / 4;
        } else
          return bd_op->emitOpError()
                 << "supports padding only for MM2S direction on MemTiles.";
      }
      getHardwareStridesWraps(target_model, bd_op, tile.getCol(), tile.getRow(),
                              buffer_type, input_sizes, input_strides, sizes,
                              strides);

      std::optional<SmallVector<AIE::BDDimLayoutAttr>> d3Candidate =
          fourEntryD3Candidate(target_model, tile, bd_op);
      auto emitStrideWrapError = [&] {
        InFlightDiagnostic err = bd_op->emitOpError();
        if (d3Candidate && (*d3Candidate)[0].getSize() > 1)
          attachFiveEntryD3Note(err, *d3Candidate);
        return err;
      };
      if (failed(verifyStridesWraps(bd_op, emitStrideWrapError, buffer_type,
                                    tile.getCol(), tile.getRow(), input_sizes,
                                    input_strides, sizes, strides,
                                    treatAsLinear))) {
        return failure();
      }

      iteration_size = sizes[iterSlot];
      iteration_stride = strides[iterSlot];

      if (!treatAsLinear) {
        // d0_size, d0_stride
        d0size = sizes[0];
        d0stride = strides[0];

        // d1_size, d1_stride
        d1size = sizes[1];
        d1stride = strides[1];

        // d2_stride
        d2stride = strides[2];

        // Without a d3 the BD lowering does not write d2_size: buffer_length
        // carries the d2 extent, as on shim tiles.
        d2size = (target_model.isMemTile(tile.getCol(), tile.getRow()))
                     ? sizes[2]
                     : 0;

        if (useD3) {
          d2size = sizes[2];
          d3size = sizes[3];
          d3stride = strides[3];
        }
      }
      if (input_sizes[iterSlot] > 1 && input_strides[iterSlot] == 0) {
        // We allow users to encode the repeat_count as a dimension 3 stride
        // of 0. This must lower to a iteration wrap of 0, so no stride is
        // ever added. We then repeat the BD using the repeat_count in
        // NpuPushQueueOp.
        iteration_size = 0;
        iteration_stride = 0;
      }

      // Ensure the total transfer length and the padded length expressed in the
      // lowest three dimensions of strides/wraps agree. (Fourth dimension is
      // iteration/repeat count and repeats the whole BD, so should not be
      // incorporated in length of a single BD invocation.)
      uint64_t len_dims_addr_granularity = 1;
      for (size_t i = 0; i < iterSlot; i++) {
        len_dims_addr_granularity *= sizes[i] + padBefore[i] + padAfter[i];
      }
      // A runtime length from zero keeps the pattern for the units it adds.
      bool runtimeLengthFromZero =
          len_addr_granularity == 0 && bd_op.getLengthStateTableIdxAttr();
      if (len_dims_addr_granularity != len_addr_granularity &&
          !runtimeLengthFromZero) {
        StringRef addressDims = useD3 ? "four" : "three";
        auto err =
            bd_op->emitOpError("Buffer descriptor length does not match length "
                               "of transfer expressed by lowest ")
            << addressDims
            << " dimensions of data layout transformation strides/wraps. "
            << "BD length is " << (len_addr_granularity * addr_granularity / 8)
            << " bytes. "
            << "Lowest " << addressDims
            << " dimensions of data layout transformation would result in "
               "transfer of "
            << (len_dims_addr_granularity * addr_granularity / 8) << " bytes. ";
        // A length covering all four entries means they were meant as d3..d0.
        uint64_t fourEntryLen = bd_op.getBufferElementTypeWidthInBytes();
        if (d3Candidate)
          for (AIE::BDDimLayoutAttr dim : *d3Candidate)
            fourEntryLen *= dim.getSize();
        if (d3Candidate && fourEntryLen == len)
          attachFiveEntryD3Note(err, *d3Candidate);
        else
          err.attachNote() << "Do not include the highest dimension size in "
                              "transfer length, as this is the BD repeat "
                              "count.";
        return failure();
      }
    } else {
      if (padDims && target_model.isMemTile(tile.getCol(), tile.getRow()) &&
          channelDir == AIE::DMAChannelDir::MM2S) {
        return bd_op->emitOpError()
               << "Padding requires n-d data layouts expressed as "
               << "wrap(s) and stride(s).";
      }
      if (padDims) {
        return bd_op->emitOpError()
               << "        Padding is supported only on MemTiles.";
      }
    }
    auto fieldsOr =
        gatherBdTemplateFields(builder, block, bd_op, tile, target_model,
                               channelDir, packet, outOfOrder);
    if (failed(fieldsOr))
      return failure();
    // A ControlMM2S or TraceS2MM BD has a narrower buffer_length than the
    // write_bd operand that carries it.
    if (AIE::getDMAChannelBundle(channelDir) != AIE::WireBundle::DMA) {
      const AIE::DmaBdLayout *layout =
          target_model.getDmaBdLayout(tile.getCol(), tile.getRow(), channelDir);
      if (layout && len_addr_granularity > layout->bufferLength.mask())
        return bd_op->emitOpError()
               << "buffer length " << len_addr_granularity
               << " exceeds the [0:" << layout->bufferLength.mask()
               << "] range of " << AIE::stringifyDMAChannelDir(channelDir)
               << " buffer descriptors";
    }
    bool channelLocalIds = target_model.usesChannelLocalBdIds(
        tile.getCol(), tile.getRow(), channelDir);
    // failed() above guards the deref; see note in rewriteSingleBDDynamic.
    BdTemplateFields f = *fieldsOr; // NOLINT

    NpuWriteBdOp::create(
        builder, bd_op.getLoc(), tile.getCol(), bd_id, len_addr_granularity,
        offset,
        /*enable_packet=*/f.enable_packet,
        /*out_of_order_id=*/f.out_of_order_id,
        /*packet_id=*/f.packet_id,
        /*packet_type=*/f.packet_type,
        /*d0_size=*/d0size, /*d0_stride=*/d0stride,
        /*d1_size=*/d1size, /*d1_stride=*/d1stride,
        /*d2_size=*/d2size, /*d2_stride=*/d2stride,
        /*iteration_current=*/f.iteration_current,
        /*iteration_size=*/iteration_size,
        /*iteration_stride=*/iteration_stride,
        /*next_bd=*/f.next_bd_id,
        /*row=*/tile.getRow(),
        /*use_next_bd=*/f.use_next_bd,
        /*valid_bd=*/1,
        /*lock_rel_val=*/f.lock_rel_val, /*lock_rel_id=*/f.lock_rel_id,
        /*lock_acq_enable=*/f.lock_acq_enable,
        /*lock_acq_val=*/f.lock_acq_val, /*lock_acq_id=*/f.lock_acq_id,
        /*d0_zero_before=*/padBefore[0],
        /*d1_zero_before=*/padBefore[1], /*d2_zero_before=*/padBefore[2],
        /*d0_zero_after=*/padAfter[0], /*d1_zero_after=*/padAfter[1],
        /*d2_zero_after=*/padAfter[2],
        /*burst_length=*/bd_op.getBurstLength(),
        /*axcache=*/
        target_model.isShimNOCTile(tile.getCol(), tile.getRow())
            ? builder.getI32IntegerAttr(bd_op.getAxcacheOrDefault())
            : IntegerAttr(),
        // A channel-local BD id needs its channel to name a register.
        channelLocalIds ? builder.getI32IntegerAttr(channel) : IntegerAttr(),
        channelLocalIds
            ? AIE::DMAChannelDirAttr::get(builder.getContext(), channelDir)
            : AIE::DMAChannelDirAttr(),
        d3size ? builder.getI32IntegerAttr(d3size) : IntegerAttr(),
        d3size ? builder.getI32IntegerAttr(d3stride) : IntegerAttr());
    if (failed(setAddressForSingleBD(
            builder, bd_op, tile, channel, channelDir, {},
            builder.getI64IntegerAttr(len_addr_granularity))))
      return failure();

    // A length_state_table_idx adds the runtime length to the BD's
    // Buffer_Length, which the BD write has already set to the static length.
    // The verifier requires a length_unit with it.
    auto lengthUnit = bd_op.getLengthUnit();
    if (bd_op.getLengthStateTableIdxAttr() && lengthUnit)
      return emitUpdateBdLengthFromParameter(
          builder, bd_op, buffer_type, *lengthUnit, target_model, tile.getCol(),
          tile.getRow(), bd_id);
    return success();
  }

  LogicalResult hoistNextBdOpsIntoAttrs(DMAConfigureTaskOp op) {
    Region &body = op.getBody();
    for (auto &block : body) {
      if (shouldSkipBlock(block)) {
        continue;
      }
      AIE::DMABDOp bd_op = getBdForBlock(block);
      if (AIE::NextBDOp next_bd_op =
              llvm::dyn_cast<AIE::NextBDOp>(block.getTerminator())) {
        if (bd_op.getNextBdId().has_value()) {
          auto error =
              bd_op.emitOpError("Cannot specify both next_bd_id attribute and "
                                "aie.next_bd operation.");
          error.attachNote(next_bd_op.getLoc())
              << "Potentially conflicting next buffer descriptor ID specified "
                 "here.";
          return failure();
        }
        Block &next_bd_block = *next_bd_op.getDest();
        AIE::DMABDOp next_dma_bd_op = getBdForBlock(next_bd_block);
        // verifyBdInBlock has required a pinned or a runtime id on every BD.
        if (Value nextBdIdVal = next_dma_bd_op.getBdIdVal())
          runtimeNextBdId[bd_op] = nextBdIdVal;
        else
          bd_op.setNextBdId(next_dma_bd_op.getBdId());
        OpBuilder builder(next_bd_op);
        AIE::EndOp::create(builder, next_bd_op.getLoc());
        next_bd_op.erase();
      }
    }
    return success();
  }

  LogicalResult emitOutOfOrderChannelEnable(OpBuilder &builder,
                                            DMAConfigureTaskOp op,
                                            AIE::TileOp tile) {
    const AIE::AIETargetModel &tm = AIE::getTargetModel(op);
    int col = tile.getCol();
    int row = tile.getRow();
    int channel = op.getChannel();

    uint32_t ctrlAddrLocal = tm.getLocalDmaControlAddress(
        col, row, channel, AIE::DMAChannelDir::S2MM);

    std::string ctrlRegName = "DMA_S2MM_" + std::to_string(channel) + "_Ctrl";
    // DMA control regs live in the memory module; memtile ignores isMem, shim
    // is rejected by the verifier.
    const AIE::RegisterInfo *ctrlReg =
        tm.lookupRegister(ctrlRegName, tile.getTileID(), /*isMem=*/true);
    if (!ctrlReg)
      return op.emitOpError("target has no ")
             << ctrlRegName << " register in its register database";
    const AIE::BitFieldInfo *oooField =
        ctrlReg->getField("Enable_Out_of_Order");
    if (!oooField)
      return op.emitOpError()
             << ctrlRegName
             << " has no Enable_Out_of_Order field in the register database";
    std::optional<uint32_t> oooMask = tm.getFieldMask(*oooField);
    if (!oooMask)
      return op.emitOpError()
             << ctrlRegName
             << " Enable_Out_of_Order field does not fit in a 32-bit register";
    std::optional<uint32_t> oooValue = tm.encodeFieldValue(*oooField, 1);
    if (!oooValue)
      return op.emitOpError()
             << ctrlRegName
             << " Enable_Out_of_Order field value does not fit in its bit "
                "width";

    Location loc = op.getLoc();
    IntegerAttr colAttr = builder.getI32IntegerAttr(col);
    IntegerAttr rowAttr = builder.getI32IntegerAttr(row);
    Value addr = createConstantI32(builder, loc, ctrlAddrLocal);
    Value val = createConstantI32(builder, loc, *oooValue);
    Value mask = createConstantI32(builder, loc, *oooMask);
    NpuMaskWrite32Op::create(builder, loc, addr, val, mask, nullptr, colAttr,
                             rowAttr);
    return success();
  }

  LogicalResult rewriteSingleDMAConfigureTaskOp(
      DMAConfigureTaskOp op,
      const llvm::DenseMap<Operation *, bool> &onlyPushedOnce) {
    OpBuilder builder(op);
    AIE::TileOp tile = op.tryGetTileOp();
    if (!tile)
      return emitUnplacedTileError(op, op);

    if (!op.use_empty()) {
      auto err = op.emitOpError("Cannot lower while op still has uses.");
      mlir::Operation::use_range uses = op.getOperation()->getUses();
      for (auto &use : uses) {
        err.attachNote(use.getOwner()->getLoc()) << "Used here.";
      }
      return failure();
    }

    Region &body = op.getBody();
    hoistScalarOpsOutOfBdBlocks(op);

    // Verify each BD block first; subsequent functions rely on them being
    // well-formed
    for (auto &it : body) {
      if (shouldSkipBlock(it)) {
        continue;
      }
      if (failed(verifyNoUnsupportedOpsInBlock(it))) {
        return failure();
      }
      if (failed(verifyBdInBlock(it))) {
        return failure();
      }
      AIE::UseLockOp acquire, release;
      if (failed(
              AIE::verifyBdLockPair(it, op.getOutOfOrder(), acquire, release)))
        return failure();
    }

    if (op.getOutOfOrder()) {
      if (failed(emitOutOfOrderChannelEnable(builder, op, tile)))
        return failure();
    }

    // Hoist next_bd operations into next_bd_id attribute of the dma_bd
    runtimeNextBdId.clear();
    if (failed(hoistNextBdOpsIntoAttrs(op))) {
      return failure();
    }

    auto channelDir = op.getDirection();
    auto packet = op.getPacket();

    // One push onto the task queue runs one iteration of a BD's iteration
    // dimension; only a push's repeat_count runs the rest. Warn once the
    // BDs are known to lower, so an invalid one gets only its error.
    // A fourEntryD3Candidate also gets the five-entry form.
    struct UnrepeatedIteration {
      Location loc;
      int64_t iterations;
      std::optional<SmallVector<AIE::BDDimLayoutAttr>> d3Candidate;
    };
    SmallVector<UnrepeatedIteration> unrepeatedIterations;
    if (onlyPushedOnce.lookup(op)) {
      const AIE::AIETargetModel &tm = AIE::getTargetModel(op);
      for (auto bd_op : body.getOps<AIE::DMABDOp>()) {
        SmallVector<OpFoldResult> sizes = bd_op.getMixedSizes();
        std::optional<int64_t> iterations;
        if (std::optional<AIE::BDIterationAttr> iter = bd_op.getIteration())
          iterations = iter->getSize();
        else if (sizes.size() == 4 || sizes.size() == 5)
          iterations = getConstantIntValue(sizes.front());
        if (iterations && *iterations > 1)
          unrepeatedIterations.push_back(
              {bd_op.getLoc(), *iterations,
               fourEntryD3Candidate(tm, tile, bd_op)});
      }
    }

    // Lower all BDs
    for (auto &block : body) {
      if (shouldSkipBlock(block)) {
        continue;
      }
      if (failed(rewriteSingleBD(builder, block, tile, op.getChannel(),
                                 channelDir, packet, op.getOutOfOrder()))) {
        return failure();
      }
    }

    for (const UnrepeatedIteration &u : unrepeatedIterations) {
      InFlightDiagnostic warning =
          mlir::emitWarning(u.loc)
          << "iteration dimension of size " << u.iterations
          << " is pushed with repeat_count 0, so only its first iteration "
             "runs; set repeat_count = "
          << u.iterations - 1;
      if (u.d3Candidate)
        attachFiveEntryD3Note(warning, *u.d3Candidate);
    }

    op.erase();

    return success();
  }

  LogicalResult rewriteDMAConfigureTaskOp(
      AIE::DeviceOp device,
      const llvm::DenseMap<Operation *, bool> &onlyPushedOnce) {
    WalkResult result = device.walk([&](DMAConfigureTaskOp op) {
      if (failed(rewriteSingleDMAConfigureTaskOp(op, onlyPushedOnce))) {
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (result.wasInterrupted()) {
      return failure();
    }
    return success();
  }

  // Drop the dead task-index carries left by the dynamic BD pool path once
  // awaits have lowered to npu.sync. scf.for/scf.if carry the task value as a
  // result purely to hold the await's data dependence on the configure; with
  // the await gone that carry is dead but still counts as a use of the
  // branch-local configure, blocking its use_empty lowering. scf's own
  // canonicalizations remove dead iter-args/results and prune the yields
  // feeding them. Run them device-wide but with folding and constant-CSE
  // DISABLED, so the static path's byte-golden constant emission is untouched
  // -- only the dead scf carries go.
  //
  // scf's canonicalizations only see one level at a time: a task carried
  // through NESTED loops (an outer iter_arg feeding an inner loop's init) is
  // never provably dead to either loop in isolation, since each still sees a
  // genuine SSA use feeding the other -- even once the whole chain is
  // unobserved end to end. RemoveDeadValues performs the cross-region
  // liveness analysis (via RegionBranchOpInterface, generic over nesting
  // depth) needed to prune that fully; run it as a nested pipeline afterward
  // to pick up what the local canonicalizations left behind.
  LogicalResult dropDeadTaskCarries(AIE::DeviceOp device) {
    // Only a region-carried value can be a dead carry, and a static sequence
    // has none; the analysis costs time proportional to the whole device.
    if (llvm::none_of(device.getOps<AIE::RuntimeSequenceOp>(), [](auto seq) {
          return seq
              .walk([](RegionBranchOpInterface) {
                return WalkResult::interrupt();
              })
              .wasInterrupted();
        }))
      return success();

    RewritePatternSet patterns(&getContext());
    scf::ForOp::getCanonicalizationPatterns(patterns, &getContext());
    scf::IfOp::getCanonicalizationPatterns(patterns, &getContext());
    GreedyRewriteConfig config;
    config.enableFolding(false).enableConstantCSE(false);
    if (failed(applyPatternsGreedily(device, std::move(patterns), config)))
      return failure();

    OpPassManager pm(AIE::DeviceOp::getOperationName());
    pm.addPass(createRemoveDeadValuesPass());
    return runPipeline(pm, device);
  }

  void runOnOperation() override {
    AIE::DeviceOp device = getOperation();

    // Where the packet type is a channel setting, it is written just before
    // each start's push.
    if (failed(placeChannelPacketTypeWrites(device,
                                            ChannelPacketTypeOwner::Tasks)))
      return signalPassFailure();

    // Lower the starts and awaits. Each rewrites one op into ops that need no
    // further lowering, so one walk does it.
    RewritePatternSet patterns(&getContext());
    llvm::DenseMap<Operation *, bool> onlyPushedOnce;
    patterns.insert<DMAStartTaskOpPattern>(&getContext(), onlyPushedOnce);
    patterns.insert<DMAAwaitTaskOpPattern>(&getContext());
    walkAndApplyPatterns(device, std::move(patterns));
    // A start or await left unlowered still uses its configure, so lowering
    // the configures would only add errors.
    bool unlowered = false;
    device.walk([&](Operation *op) {
      if (isa<DMAStartTaskOp, DMAAwaitTaskOp>(op)) {
        op->emitError() << "failed to legalize operation '" << op->getName()
                        << "'";
        unlowered = true;
      }
    });
    if (unlowered)
      return signalPassFailure();

    // Drop the now-dead task-index carries the awaits held, so the branch-local
    // configures they used can reach use_empty and lower below.
    if (failed(dropDeadTaskCarries(device)))
      signalPassFailure();

    // Lower the configuration for the BDs
    if (failed(rewriteDMAConfigureTaskOp(device, onlyPushedOnce))) {
      signalPassFailure();
    }

    eraseDeadArith(device);
  }
};

std::unique_ptr<OperationPass<AIE::DeviceOp>>
AIEX::createAIEDMATasksToNPUPass() {
  return std::make_unique<AIEDMATasksToNPUPass>();
}
