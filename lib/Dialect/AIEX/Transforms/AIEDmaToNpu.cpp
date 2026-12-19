//===- AIEDmaToNpu.cpp ------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2023 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIE/IR/AIETargetModel.h"
#include "aie/Dialect/AIEX/AIEUtils.h"
#include "aie/Dialect/AIEX/IR/AIEXDialect.h"
#include "aie/Dialect/AIEX/Transforms/AIEXPasses.h"
#include "aie/Dialect/AIEX/Utils/BdLowering.h"
#include "aie/Dialect/AIEX/Utils/DmaQueueModel.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <cstdint>

namespace xilinx::AIEX {
#define GEN_PASS_DEF_AIEDMATONPU
#include "aie/Dialect/AIEX/Transforms/AIEXPasses.h.inc"
} // namespace xilinx::AIEX

using namespace mlir;
using namespace xilinx;
using namespace xilinx::AIEX;

namespace {

struct Write32SymToAddr : OpConversionPattern<NpuWrite32Op> {
  using OpConversionPattern::OpConversionPattern;

  Write32SymToAddr(MLIRContext *context, const AIE::NamedOpTable &names)
      : OpConversionPattern(context), names(names) {}

  const AIE::NamedOpTable &names;

  LogicalResult
  matchAndRewrite(NpuWrite32Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    if (!op.getBuffer())
      return failure();

    std::optional<uint32_t> address = op.getAbsoluteAddress(&names);
    if (!address.has_value()) {
      return failure();
    }

    Value addressVal = createConstantI32(rewriter, op->getLoc(), *address);
    rewriter.replaceOpWithNewOp<NpuWrite32Op>(
        op, addressVal, adaptor.getValue(), nullptr, nullptr, nullptr);
    return success();
  }
};

struct BlockWriteSymToAddr : OpConversionPattern<NpuBlockWriteOp> {
  using OpConversionPattern::OpConversionPattern;

  BlockWriteSymToAddr(MLIRContext *context, const AIE::NamedOpTable &names)
      : OpConversionPattern(context), names(names) {}

  const AIE::NamedOpTable &names;

  LogicalResult
  matchAndRewrite(NpuBlockWriteOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    if (!op.getBuffer())
      return failure();

    std::optional<uint32_t> address = op.getAbsoluteAddress(&names);
    if (!address.has_value()) {
      return failure();
    }
    rewriter.replaceOpWithNewOp<NpuBlockWriteOp>(op, *address, op.getData(),
                                                 nullptr, nullptr, nullptr);
    return success();
  }
};

struct MaskWrite32SymToAddr : OpConversionPattern<NpuMaskWrite32Op> {
  using OpConversionPattern::OpConversionPattern;

  MaskWrite32SymToAddr(MLIRContext *context, const AIE::NamedOpTable &names)
      : OpConversionPattern(context), names(names) {}

  const AIE::NamedOpTable &names;

  LogicalResult
  matchAndRewrite(NpuMaskWrite32Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    if (!op.getBuffer())
      return failure();

    std::optional<uint32_t> absoluteAddress = op.getAbsoluteAddress(&names);
    if (!absoluteAddress.has_value()) {
      return failure();
    }

    Value addressVal =
        createConstantI32(rewriter, op->getLoc(), *absoluteAddress);
    rewriter.replaceOpWithNewOp<NpuMaskWrite32Op>(
        op, addressVal, adaptor.getValue(), adaptor.getMask(), nullptr, nullptr,
        nullptr);
    return success();
  }
};

struct MaskPollSymToAddr : OpConversionPattern<NpuMaskPollOp> {
  using OpConversionPattern::OpConversionPattern;

  MaskPollSymToAddr(MLIRContext *context, const AIE::NamedOpTable &names)
      : OpConversionPattern(context), names(names) {}

  const AIE::NamedOpTable &names;

  LogicalResult
  matchAndRewrite(NpuMaskPollOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op.getBuffer())
      return failure();

    std::optional<uint32_t> absoluteAddress = op.getAbsoluteAddress(&names);
    if (!absoluteAddress)
      return failure();

    Value addressVal =
        createConstantI32(rewriter, op->getLoc(), *absoluteAddress);
    rewriter.replaceOpWithNewOp<NpuMaskPollOp>(
        op, addressVal, adaptor.getValue(), adaptor.getMask(), nullptr, nullptr,
        nullptr);
    return success();
  }
};

struct RtpToWrite32Pattern : OpConversionPattern<NpuWriteRTPOp> {
  using OpConversionPattern::OpConversionPattern;

  RtpToWrite32Pattern(MLIRContext *context, const AIE::NamedOpTable &names)
      : OpConversionPattern(context), names(names) {}

  const AIE::NamedOpTable &names;

  LogicalResult
  matchAndRewrite(NpuWriteRTPOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    auto buffer = names.lookup<AIE::BufferOp>(op.getBufferAttr().getAttr());
    if (!buffer) {
      op->emitError("buffer '" + op.getBuffer() + "' not found in device");
      return failure();
    }

    auto bufferAddress = buffer.getAddress();
    if (!bufferAddress) {
      op->emitError("buffer must have address assigned");
      return failure();
    }
    AIE::TileOp tile = buffer.getTileOp();

    // On AIE4 a tile-relative offset reaches only the first 1 MiB of the
    // tile, below memtile data memory, so keep the buffer reference.
    if (isa<AIE::AIE4TargetModel>(AIE::getTargetModel(op))) {
      rewriter.replaceOpWithNewOp<NpuWrite32Op>(
          op, createConstantI32(rewriter, op->getLoc(), op.getIndex()),
          adaptor.getValue(), op.getBufferAttr(), nullptr, nullptr);
      return success();
    }

    uint32_t idx = op.getIndex() * sizeof(uint32_t);
    uint32_t address = *bufferAddress + idx;

    NpuWrite32Op::create(rewriter, op->getLoc(),
                         createConstantI32(rewriter, op->getLoc(), address),
                         adaptor.getValue(), nullptr,
                         rewriter.getI32IntegerAttr(tile.getCol()),
                         rewriter.getI32IntegerAttr(tile.getRow()));

    rewriter.eraseOp(op);
    return success();
  }
};

struct PushQueuetoWrite32Pattern : OpConversionPattern<NpuPushQueueOp> {

public:
  using OpConversionPattern::OpConversionPattern;

  explicit PushQueuetoWrite32Pattern(MLIRContext *context,
                                     PatternBenefit benefit = 1)
      : OpConversionPattern(context, benefit) {}

  LogicalResult
  matchAndRewrite(NpuPushQueueOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    const auto &tm = AIE::getTargetModel(op);
    uint32_t ctrl_offset = tm.getDmaControlAddress(
        op.getColumn(), op.getRow(), op.getChannel(), op.getDirection());

    // control packet for issuing token
    if (op.getIssueToken()) {
      // set the task-complete-token controller ID field in the dma control
      // register
      AIE::TileOp shimTile = AIE::TileOp::getOrCreate(
          rewriter, op->getParentOfType<AIE::DeviceOp>(), op.getColumn(),
          op.getRow());
      if (shimTile->hasAttr("controller_id")) {
        AIE::PacketInfoAttr controller_id_attr =
            shimTile->getAttrOfType<AIE::PacketInfoAttr>("controller_id");
        uint32_t data = controller_id_attr.assignedId() << 8;
        uint32_t mask = 0x00001F00;
        Value addrVal = createConstantI32(rewriter, op->getLoc(), ctrl_offset);
        Value dataVal = createConstantI32(rewriter, op->getLoc(), data);
        Value maskVal = createConstantI32(rewriter, op->getLoc(), mask);
        NpuMaskWrite32Op::create(rewriter, op->getLoc(), addrVal, dataVal,
                                 maskVal, nullptr, nullptr, nullptr);
      }
    }

    uint32_t queue_offset = tm.getDmaQueueAddress(
        op.getColumn(), op.getRow(), op.getChannel(), op.getDirection());

    // Command word: bd_id in the START_BD_ID field, repeat_count based at bit
    // 16, issue-token bit [31]. START_BD_ID is as wide as the tile's BD ids.
    // bd_id and repeat_count may be runtime SSA; all-constant folds to one
    // constant (byte-identical to the static path), else built with arith.
    Location loc = op->getLoc();
    auto i32ty = rewriter.getIntegerType(32);
    uint32_t bdIdMask =
        (1u << llvm::Log2_32_Ceil(tm.getNumBDs(op.getColumn(), op.getRow()))) -
        1;
    // AIE4 shim BD banks number from 0: bank-1 ids 16-31 are written as id-16.
    if (isa<AIE::AIE4TargetModel>(tm) &&
        tm.isShimNOCTile(op.getColumn(), op.getRow()))
      bdIdMask = 0xFu;
    // getMaxRepeatCount() is the repeat field's all-ones value.
    uint32_t repeatMask =
        tm.getMaxRepeatCount() ? tm.getMaxRepeatCount() : 0xFFu;
    std::optional<uint32_t> bd_id = getConstantIntOperand(op.getBdId());
    std::optional<uint64_t> repeat_cnt =
        getConstantInt64Operand(op.getRepeatCount());
    uint32_t issueBit = op.getIssueToken() ? 0x80000000 : 0;

    // A scratchpad repeat count: the host writes it already shifted into the
    // repeat field, and the update adds it to the rest of the command word.
    // The verifier holds bd_id to a constant multiple of 4, which the
    // update's clearing of bits [1:0] keeps.
    if (IntegerAttr idx = op.getRepeatStateTableIdxAttr()) {
      NpuUpdateFromScratchpadOp::create(
          rewriter, loc, static_cast<uint8_t>(idx.getUInt()),
          StateTableFunc::Incr,
          // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
          /*func_arg=*/(*bd_id & bdIdMask) | issueBit,
          /*address=*/queue_offset, /*buffer=*/nullptr, /*column=*/nullptr,
          /*row=*/nullptr);
      rewriter.eraseOp(op);
      return success();
    }

    Value cmdVal;
    if (bd_id && repeat_cnt) {
      cmdVal = createConstantI32(
          rewriter, loc,
          (*bd_id & bdIdMask) | ((*repeat_cnt & repeatMask) << 16) | issueBit);
    } else {
      // Built with arith (constant fields fold). A runtime repeat_count is
      // masked to its field below, so an out-of-range value would silently wrap
      // to a different number of
      // executions. Refuse the dispatch instead (host-side guard); the
      // unsigned compare also rejects a negative count (zero executions).
      Value repeat;
      if (repeat_cnt) {
        repeat = createConstantI32(rewriter, loc, *repeat_cnt);
      } else {
        Value repeat64 =
            getAsI64(rewriter, loc, OpFoldResult(op.getRepeatCount()));
        if (!repeat64)
          return failure();
        uint32_t maxRepeat = tm.getMaxRepeatCount();
        Value inRange = arith::CmpIOp::create(
            rewriter, loc, arith::CmpIPredicate::ule, repeat64,
            arith::ConstantOp::create(rewriter, loc,
                                      rewriter.getI64IntegerAttr(maxRepeat)));
        if (failed(emitRuntimeCheck(
                rewriter, loc, inRange,
                "a runtime DMA repeat count exceeds the task queue's [0:" +
                    Twine(maxRepeat) + "] range (at most " +
                    Twine(maxRepeat + 1) + " executions)")))
          return failure();
        repeat = rewriter.createOrFold<arith::TruncIOp>(loc, i32ty, repeat64);
      }
      Value cmd = createConstantI32(rewriter, loc, issueBit);
      Value bdField = rewriter.createOrFold<arith::AndIOp>(
          loc, getAsValue(rewriter, loc, op.getBdId(), i32ty),
          createConstantI32(rewriter, loc, bdIdMask));
      cmd = rewriter.createOrFold<arith::OrIOp>(loc, cmd, bdField);
      Value masked = rewriter.createOrFold<arith::AndIOp>(
          loc, repeat, createConstantI32(rewriter, loc, repeatMask));
      Value shifted = rewriter.createOrFold<arith::ShLIOp>(
          loc, masked, createConstantI32(rewriter, loc, 16));
      cmdVal = rewriter.createOrFold<arith::OrIOp>(loc, cmd, shifted);
    }

    NpuWrite32Op::create(
        rewriter, op->getLoc(),
        createConstantI32(rewriter, op->getLoc(), queue_offset), cmdVal,
        nullptr, nullptr, nullptr);
    rewriter.eraseOp(op);
    return success();
  }
};

struct WriteBdToBlockWritePattern : OpConversionPattern<NpuWriteBdOp> {
  using OpConversionPattern::OpConversionPattern;

public:
  WriteBdToBlockWritePattern(MLIRContext *context,
                             BlockwriteData &blockwriteData,
                             PatternBenefit benefit = 1)
      : OpConversionPattern(context, benefit), blockwriteData(blockwriteData) {}

  BlockwriteData &blockwriteData;

  LogicalResult
  matchAndRewrite(NpuWriteBdOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    AIE::DeviceOp dev = op->getParentOfType<AIE::DeviceOp>();
    const AIE::AIETargetModel &tm = dev.getTargetModel();
    int col = op.getColumn();
    int row = op.getRow();

    std::optional<AIE::DMAChannelDir> dir = op.getDirection();
    AIE::DMAChannelDir direction = dir.value_or(AIE::DMAChannelDir::MM2S);
    // A ControlMM2S/TraceS2MM BD is written whole in its own layout. Nothing
    // else verifies a given one, so do so here rather than drop missing fields.
    if (AIE::getDMAChannelBundle(direction) != AIE::WireBundle::DMA) {
      if (failed(op.verify()))
        return failure();
    } else if (failed(verifyRuntimeBdTarget(op, tm, col, row, direction))) {
      return failure();
    }
    const AIE::DmaBdLayout *layout = tm.getDmaBdLayout(col, row, direction);
    if (!layout)
      return op->emitOpError("has no buffer descriptor layout on this tile");
    if (op.getPacketType() && !layout->packetType.exists())
      return op->emitOpError("the buffer descriptors of this tile have no "
                             "packet type field: it is a DMA channel setting");
    if (!tm.isMemTile(col, row) &&
        (op.getD0ZeroBefore() || op.getD1ZeroBefore() || op.getD2ZeroBefore() ||
         op.getD0ZeroAfter() || op.getD1ZeroAfter() || op.getD2ZeroAfter()))
      return op->emitOpError("Zero padding is only available on MemTile");

    std::vector<uint32_t> words(layout->numWords, 0);
    auto set = [&](const AIE::DmaBdField &field, uint64_t value) {
      if (field.exists())
        words[field.word] |= field.place(value);
    };
    uint64_t bufferOffset = op.getBufferOffset();
    if (tm.isCoreTile(col, row))
      bufferOffset /= 4;
    set(layout->bufferLength, op.getBufferLength());
    set(layout->bufferOffset, bufferOffset);
    set(layout->enablePacket, op.getEnablePacket());
    set(layout->packetType, op.getPacketType());
    set(layout->packetId, op.getPacketId());
    set(layout->outOfOrderId, op.getOutOfOrderId());
    set(layout->d0Size, op.getD0Size());
    set(layout->d0Stride, op.getD0Stride());
    set(layout->d1Size, op.getD1Size());
    set(layout->d1Stride, op.getD1Stride());
    set(layout->d2Stride, op.getD2Stride());
    // With a fourth addressing dimension the BD wraps d2 and steps d3; without
    // one, buffer_length ends the transfer before d2 would wrap.
    if (op.getD3Size() || op.getD3Stride()) {
      set(layout->d2Size, op.getD2Size());
      set(layout->d3Stride, op.getD3Stride().value_or(0));
    }
    set(layout->iterationCurrent, op.getIterationCurrent());
    set(layout->iterationSize, op.getIterationSize());
    set(layout->iterationStride, op.getIterationStride());
    set(layout->d0ZeroBefore, op.getD0ZeroBefore());
    set(layout->d1ZeroBefore, op.getD1ZeroBefore());
    set(layout->d2ZeroBefore, op.getD2ZeroBefore());
    set(layout->d0ZeroAfter, op.getD0ZeroAfter());
    set(layout->d1ZeroAfter, op.getD1ZeroAfter());
    set(layout->d2ZeroAfter, op.getD2ZeroAfter());
    if (layout->burstLength.exists())
      set(layout->burstLength,
          getShimBurstLengthEncoding(tm, op.getBurstLength()));
    set(layout->axcache, op.getAxcacheOrDefault());
    set(layout->nextBd, op.getNextBd());
    set(layout->useNextBd, op.getUseNextBd());
    set(layout->validBd, op.getValidBd());
    set(layout->lockRelValue, op.getLockRelVal());
    set(layout->lockRelId, op.getLockRelId());
    set(layout->lockAcqEnable, op.getLockAcqEnable());
    set(layout->lockAcqValue, op.getLockAcqVal());
    set(layout->lockAcqId, op.getLockAcqId());

    // The verifier has required a channel where the BD id is channel-local.
    uint32_t bd_id = op.getBdId();
    std::optional<uint32_t> channel = op.getChannel();
    uint64_t bd_addr = channel && dir
                           ? tm.getDmaBdAddress(col, row, bd_id, *channel, *dir)
                           : tm.getDmaBdAddress(col, row, bd_id);

    memref::GlobalOp global = nullptr;
    {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(op->getParentOfType<AIE::RuntimeSequenceOp>());
      global = blockwriteData.getOrCreate(rewriter, op.getLoc(), words);
    }
    auto memref = memref::GetGlobalOp::create(
        rewriter, op.getLoc(), global.getType(), global.getName());

    (void)rewriter.replaceOpWithNewOp<NpuBlockWriteOp>(
        op, rewriter.getUI32IntegerAttr(bd_addr), memref.getResult(), nullptr,
        nullptr, nullptr);
    return success();
  }
};

// Count all task starts at their common representation, before pushes become
// register writes. This includes starts lowered by dma-tasks-to-npu and
// compiler-generated channel rearm pushes, and so every path's tokens: no
// sequence may leave one on a channel any of them awaits.
static LogicalResult checkQueueDepth(AIE::DeviceOp device,
                                     bool enforceQueueDepth) {
  const AIE::AIETargetModel &tm = device.getTargetModel();
  SymbolTable symbols(device);
  auto queueEffectOf = [&](Operation *op) {
    return rawQueueEffect(op, symbols);
  };
  std::set<DmaQueueModel::ChannelKey> awaited;
  SmallVector<SyncCover> mayAwait;
  device.walk([&](Operation *op) {
    QueueEffect e = queueEffectOf(op);
    if (e.kind == QueueEffect::Kind::Await)
      awaited.insert(e.key);
    else if (auto sync = dyn_cast<NpuSyncOp>(op))
      mayAwait.push_back(syncCover(sync));
  });
  bool consumed = true;
  device.walk([&](AIE::RuntimeSequenceOp seq) {
    DmaQueueModel queue;
    // No dma_free_task survives to this lowering stage; nothing to check here.
    guardSequenceQueueDepth(seq.getBody(), queue, tm, enforceQueueDepth,
                            /*warnUnsafeBdReuse=*/false, queueEffectOf);
    seq->removeAttr(queueDiagnosedAttr);
    consumed &=
        succeeded(checkTokensConsumed(seq, awaited, mayAwait, queueEffectOf));
  });
  return success(consumed);
}

struct AIEDmaToNpuPass : xilinx::AIEX::impl::AIEDmaToNpuBase<AIEDmaToNpuPass> {
  using Base = xilinx::AIEX::impl::AIEDmaToNpuBase<AIEDmaToNpuPass>;
  AIEDmaToNpuPass() = default;
  explicit AIEDmaToNpuPass(const AIEDmaToNpuOptions &options) : Base(options) {}

  void runOnOperation() override {

    AIE::DeviceOp device = getOperation();

    ConversionTarget target(getContext());
    target.addLegalDialect<AIEXDialect>();
    target.addLegalDialect<memref::MemRefDialect>();
    target.addLegalDialect<arith::ArithDialect>();
    target.addLegalOp<cf::AssertOp>();
    target.addLegalOp<AIE::BufferOp>();
    target.addLegalOp<AIE::ShimDMAAllocationOp>();
    target.addLegalOp<AIE::TileOp>();

    target.addIllegalOp<NpuWriteRTPOp>();
    target.addIllegalOp<NpuWriteBdOp>();
    target.addDynamicallyLegalOp<NpuWrite32Op>(
        [&](NpuWrite32Op op) { return !op.getBuffer(); });
    target.addDynamicallyLegalOp<NpuBlockWriteOp>(
        [&](NpuBlockWriteOp op) { return !op.getBuffer(); });
    target.addDynamicallyLegalOp<NpuMaskWrite32Op>(
        [&](NpuMaskWrite32Op op) { return !op.getBuffer(); });
    target.addDynamicallyLegalOp<NpuMaskPollOp>(
        [&](NpuMaskPollOp op) { return !op.getBuffer(); });

    BlockwriteData blockwriteData(device, "blockwrite_data_");
    AIE::NamedOpTable names(device);

    RewritePatternSet patterns(&getContext());
    patterns.insert<BlockWriteSymToAddr>(&getContext(), names);
    patterns.insert<MaskWrite32SymToAddr>(&getContext(), names);
    patterns.insert<MaskPollSymToAddr>(&getContext(), names);
    patterns.insert<RtpToWrite32Pattern>(&getContext(), names);
    patterns.insert<Write32SymToAddr>(&getContext(), names);
    patterns.insert<WriteBdToBlockWritePattern>(&getContext(), blockwriteData);

    // The driver converts the illegal ops alone; started from the device, it
    // would visit every op of the runtime sequences.
    SmallVector<Operation *> illegal;
    device.walk([&](Operation *op) {
      if (target.isIllegal(op))
        illegal.push_back(op);
    });
    ConversionConfig config;
    config.foldingMode = DialectConversionFoldingMode::Never;
    config.allowPatternRollback = false;
    if (failed(applyPartialConversion(illegal, target, std::move(patterns),
                                      config))) {
      signalPassFailure();
      return;
    }

    if (failed(checkQueueDepth(device, enforceQueueDepth))) {
      signalPassFailure();
      return;
    }

    target.addIllegalOp<NpuPushQueueOp>();
    RewritePatternSet pushPatterns(&getContext());
    pushPatterns.insert<PushQueuetoWrite32Pattern>(&getContext());
    SmallVector<Operation *> pushes;
    device.walk([&](NpuPushQueueOp op) { pushes.push_back(op); });
    if (failed(applyPartialConversion(pushes, target, std::move(pushPatterns),
                                      config)))
      signalPassFailure();

    eraseDeadArith(device);
  }
};

} // namespace

std::unique_ptr<OperationPass<AIE::DeviceOp>> AIEX::createAIEDmaToNpuPass() {
  return std::make_unique<AIEDmaToNpuPass>();
}

std::unique_ptr<OperationPass<AIE::DeviceOp>>
AIEX::createAIEDmaToNpuPass(const AIEDmaToNpuOptions &options) {
  return std::make_unique<AIEDmaToNpuPass>(options);
}
