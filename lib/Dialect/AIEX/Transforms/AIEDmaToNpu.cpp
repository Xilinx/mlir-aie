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
#include "llvm/Support/CheckedArithmetic.h"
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

struct DmaToNpuPattern : OpConversionPattern<NpuDmaMemcpyNdOp> {
  using OpConversionPattern::OpConversionPattern;

public:
  explicit DmaToNpuPattern(MLIRContext *context, PatternBenefit benefit = 1)
      : OpConversionPattern(context, benefit) {}

  LogicalResult
  matchAndRewrite(NpuDmaMemcpyNdOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Any runtime (SSA) offset/size/stride takes the dynamic path; a
    // fully-constant descriptor takes the static path below. The op verifier
    // has already enforced the supported scope for the dynamic case (shim NOC,
    // no padding, realizable/in-range constants).
    bool allOffsetsConstant =
        llvm::all_of(op.getMixedOffsets(),
                     [](OpFoldResult s) { return getConstantIntValue(s); });
    bool allSizesConstant =
        llvm::all_of(op.getMixedSizes(),
                     [](OpFoldResult s) { return getConstantIntValue(s); });
    bool allStridesConstant =
        llvm::all_of(op.getMixedStrides(),
                     [](OpFoldResult s) { return getConstantIntValue(s); });
    if (!allOffsetsConstant || !allSizesConstant || !allStridesConstant)
      return lowerDynamic(op, adaptor, rewriter);

    const auto &targetModel = AIE::getTargetModel(op);
    BaseMemRefType bufferType = op.getMemref().getType();
    auto *ctx = op->getContext();
    auto i32ty = IntegerType::get(ctx, 32);
    auto zero = IntegerAttr::get(i32ty, 0);

    auto dev = op->getParentOfType<AIE::DeviceOp>();
    if (!dev)
      return failure();

    auto infoOp = AIE::ShimDMAAllocationOp::getForSymbol(
        dev, op.getMetadata().getRootReference());
    if (!infoOp) {
      return op->emitOpError("couldn't find shim_dma_allocation op.");
    }

    AIE::TileOp shimTile = infoOp.getTileOp();
    if (!shimTile) {
      return op->emitOpError(
          "shim_dma_allocation op must reference a valid TileOp.");
    }

    auto channelDir = infoOp.getChannelDir();
    bool isMM2S = AIE::isMM2S(channelDir);
    int tileCol = shimTile.getCol();
    int tileRow = shimTile.getRow();
    if (failed(verifyRuntimeBdTarget(op, targetModel, tileCol, tileRow,
                                     channelDir)))
      return failure();

    // initialize fields to zero
    auto column = zero;
    auto bd_id = zero;
    auto buffer_length = zero;
    auto buffer_offset = zero;
    auto enable_packet = zero;
    auto out_of_order_id = zero;
    auto packet_id = zero;
    auto packet_type = zero;
    auto d0_size = zero;
    auto d0_stride = zero;
    auto d1_size = zero;
    auto d1_stride = zero;
    auto d2_size = zero;
    auto d2_stride = zero;
    auto iteration_current = zero;
    auto iteration_size = zero;
    auto iteration_stride = zero;
    auto next_bd = zero;
    auto row = zero;
    auto use_next_bd = zero;
    auto valid_bd = zero;
    auto lock_rel_val = zero;
    auto lock_rel_id = zero;
    auto lock_acq_enable = zero;
    auto lock_acq_val = zero;
    auto lock_acq_id = zero;
    auto d0_zero_before = zero;
    auto d1_zero_before = zero;
    auto d2_zero_before = zero;
    auto d0_zero_after = zero;
    auto d1_zero_after = zero;
    auto d2_zero_after = zero;
    auto burst_length = zero;
    auto axcache = zero;

    auto issue_token = BoolAttr::get(ctx, false);
    auto repeat_count = zero;
    // [d0, d1, d2, iteration], or [d0, d1, d2, d3, iteration] with a d3.
    llvm::SmallVector<int64_t, 4> inputSizes, inputStrides;
    op.getConstantPattern(inputSizes, inputStrides);
    bool useD3 = inputSizes.size() == 5;
    size_t iter = inputSizes.size() - 1;
    // A contiguous row-major ND access on a shim NOC tile is lowered to linear
    // mode (d0_size=d1_size=0) just like an already-canonical linear transfer.
    // This allows naturally-expressed multidimensional transfers (e.g., a 2D
    // image as [height, width]) without hitting the 10-bit ND wrap-size limit.
    bool isLinear = isLinearModeTransfer(targetModel, tileCol, tileRow,
                                         inputSizes, inputStrides);
    if (!isLinear && op.getLengthStateTableIdxAttr())
      AIE::placeRuntimeLengthDimension(inputSizes, inputStrides);
    llvm::SmallVector<int64_t, 4> sizes(inputSizes.size());
    llvm::SmallVector<int64_t, 4> strides(inputSizes.size());
    getHardwareStridesWraps(targetModel, op, tileCol, tileRow, bufferType,
                            inputSizes, inputStrides, sizes, strides);

    // column
    column = IntegerAttr::get(i32ty, tileCol);

    // row
    row = IntegerAttr::get(i32ty, tileRow);

    if (failed(verifyStridesWraps(
            op, [&] { return op->emitOpError(); }, bufferType, tileCol, tileRow,
            inputSizes, inputStrides, sizes, strides, isLinear))) {
      return failure();
    }

    // bd_id
    bd_id = IntegerAttr::get(i32ty, op.getId());

    // buffer_length covers every dimension but the iteration.
    std::optional<uint64_t> checkedLength = llvm::checkedMulUnsigned<uint64_t>(
        inputSizes[0], op.getElementTypeBitwidth());
    if (checkedLength)
      *checkedLength /= targetModel.getAddressGenGranularity();
    for (size_t i = 1; i < iter && checkedLength; i++)
      checkedLength =
          llvm::checkedMulUnsigned<uint64_t>(*checkedLength, inputSizes[i]);
    if (AIE::getDMAChannelBundle(channelDir) == AIE::WireBundle::DMA) {
      uint64_t maxLen = targetModel.getDmaBdMaxLen(tileCol, tileRow);
      if (!checkedLength || *checkedLength > maxLen) {
        InFlightDiagnostic err = op->emitOpError() << "buffer length ";
        if (checkedLength)
          err << *checkedLength << " ";
        return err << "exceeds the [0:" << maxLen
                   << "] range of buffer descriptors on tile (" << tileCol
                   << ", " << tileRow << ")";
      }
    }
    uint64_t buffer_length_val = checkedLength.value_or(UINT64_MAX);
    buffer_length = IntegerAttr::get(i32ty, buffer_length_val);

    // A ControlMM2S or TraceS2MM BD has a layout of its own: a linear transfer,
    // with a narrower buffer length on ControlMM2S.
    if (AIE::getDMAChannelBundle(channelDir) != AIE::WireBundle::DMA) {
      const AIE::DmaBdLayout *layout =
          targetModel.getDmaBdLayout(tileCol, tileRow, channelDir);
      if (!layout)
        return op->emitOpError("the tile has no buffer descriptor layout for ")
               << AIE::stringifyDMAChannelDir(channelDir) << " channels";
      if (!isLinear && !layout->d0Size.exists())
        return op->emitOpError()
               << AIE::stringifyDMAChannelDir(channelDir)
               << " buffer descriptors have no addressing dimensions: the "
                  "transfer must be contiguous";
      if (buffer_length_val > layout->bufferLength.mask())
        return op->emitOpError()
               << "buffer length " << buffer_length_val
               << " exceeds the [0:" << layout->bufferLength.mask()
               << "] range of " << AIE::stringifyDMAChannelDir(channelDir)
               << " buffer descriptors";
    }

    // buffer_offset - zero because the complete address is set by the patch op
    buffer_offset = IntegerAttr::get(i32ty, 0);

    // enable_packet
    if (auto packetInfo =
            op.getPacket() ? op.getPacket() : infoOp.getPacket()) {
      if (failed(AIE::verifyAssignedPacket(op, *packetInfo)))
        return failure();
      enable_packet = IntegerAttr::get(i32ty, 1);
      packet_id = IntegerAttr::get(i32ty, packetInfo->assignedId());
      // Where the packet type is a channel setting, it was written to the
      // channel before this op (placeChannelPacketTypeWrites).
      if (!hasChannelPacketType(targetModel, tileCol, tileRow))
        packet_type = IntegerAttr::get(i32ty, packetInfo->getPktType());
    }

    // out_of_order_id - stays 0; senders stamp it via aie.dma_bd,
    // dma_configure_task, or npu.writebd

    if (!isLinear) {
      // d0_size, d0_stride
      d0_size = IntegerAttr::get(i32ty, sizes[0]);
      d0_stride = IntegerAttr::get(i32ty, strides[0]);

      // d1_size, d1_stride
      d1_size = IntegerAttr::get(i32ty, sizes[1]);
      d1_stride = IntegerAttr::get(i32ty, strides[1]);

      // d2_stride
      d2_stride = IntegerAttr::get(i32ty, strides[2]);

      // d2_size
      if (useD3 || targetModel.isMemTile(tileCol, 0)) // Need to be any row
        d2_size = IntegerAttr::get(i32ty, sizes[2]);
      else
        d2_size = IntegerAttr::get(i32ty, 0);
    }
    // iteration_current, iteration_size, iteration_stride, repeat_count
    if (inputSizes[iter] > 1) {
      if (inputStrides[iter] > 0) {
        iteration_size = IntegerAttr::get(i32ty, sizes[iter]);
        iteration_stride = IntegerAttr::get(i32ty, strides[iter]);
      } else {
        // We allow users to encode the repeat_count as a dimension 3 stride
        // of 0. This must lower to a iteration wrap of 0, so no stride is
        // ever added. We then repeat the BD using the repeat_count in
        // NpuPushQueueOp.
        iteration_size = zero;
        iteration_stride = zero;
      }
    }
    repeat_count = IntegerAttr::get(i32ty, sizes[iter]);
    // d3 wraps d2 and steps; buffer_length ends it.
    IntegerAttr d3_size, d3_stride;
    if (useD3 && !isLinear) {
      d3_size = IntegerAttr::get(i32ty, sizes[3]);
      d3_stride = IntegerAttr::get(i32ty, strides[3]);
    }

    // next_bd

    // use_next_bd

    // valid_bd
    valid_bd = IntegerAttr::get(i32ty, 1);

    // lock_rel_val

    // lock_rel_id

    // lock_acq_enable

    // lock_acq_val

    // lock_acq_id

    // d0_zero_before
    d0_zero_before = IntegerAttr::get(i32ty, op.getD0ZeroBefore());

    // d1_zero_before
    d1_zero_before = IntegerAttr::get(i32ty, op.getD1ZeroBefore());

    // d2_zero_before
    d2_zero_before = IntegerAttr::get(i32ty, op.getD2ZeroBefore());

    // d0_zero_after
    d0_zero_after = IntegerAttr::get(i32ty, op.getD0ZeroAfter());

    // d1_zero_after
    d1_zero_after = IntegerAttr::get(i32ty, op.getD1ZeroAfter());

    // d2_zero_after
    d2_zero_after = IntegerAttr::get(i32ty, op.getD2ZeroAfter());

    // burst_size
    burst_length = IntegerAttr::get(i32ty, op.getBurstLength());

    // axcache; only meaningful on the AXI-MM side, so left unset elsewhere to
    // match the dma_task path (and NpuWriteBdOp's verifier).
    if (targetModel.isShimNOCTile(tileCol, tileRow))
      axcache = IntegerAttr::get(i32ty, op.getAxcacheOrDefault());
    else
      axcache = IntegerAttr();

    // Set the issue_token
    issue_token = BoolAttr::get(ctx, op.getIssueToken());
    // Earlier, all S2MM channels were implicitly assumed to issue a token.
    // This logic is kept for now for backward compatibility.
    if (!isMM2S)
      issue_token = BoolAttr::get(ctx, true);

    if (targetModel.isMemTile(tileCol, tileRow) && (!isMM2S) &&
        (op.getD0ZeroBefore() != 0 || op.getD0ZeroAfter() != 0 ||
         op.getD1ZeroBefore() != 0 || op.getD1ZeroAfter() != 0 ||
         op.getD2ZeroBefore() != 0 || op.getD2ZeroAfter() != 0)) {
      op->emitOpError("MemTile supports zero padding only on MM2S direction");
      return failure();
    }

    // write the buffer descriptor to the array
    bool channelLocalIds =
        targetModel.usesChannelLocalBdIds(tileCol, tileRow, channelDir);
    NpuWriteBdOp::create(
        rewriter, op->getLoc(), column, bd_id, buffer_length, buffer_offset,
        enable_packet, out_of_order_id, packet_id, packet_type, d0_size,
        d0_stride, d1_size, d1_stride, d2_size, d2_stride, iteration_current,
        iteration_size, iteration_stride, next_bd, row, use_next_bd, valid_bd,
        lock_rel_val, lock_rel_id, lock_acq_enable, lock_acq_val, lock_acq_id,
        d0_zero_before, d1_zero_before, d2_zero_before, d0_zero_after,
        d1_zero_after, d2_zero_after, burst_length, axcache,
        // Channel-local BD ids need the channel to name a register.
        channelLocalIds ? IntegerAttr::get(i32ty, infoOp.getChannelIndex())
                        : IntegerAttr(),
        channelLocalIds ? infoOp.getChannelDirAttr() : AIE::DMAChannelDirAttr(),
        d3_size, d3_stride);

    // Resolve the buffer's runtime-sequence arg and emit the address patch
    // (plus any offset-state update).
    int arg_idx = -1;
    if (failed(emitBufferAddressPatch(op, adaptor, rewriter, infoOp, tileCol,
                                      tileRow, arg_idx)))
      return failure();

    // A length_state_table_idx adds the runtime length to the BD's
    // Buffer_Length, after the BD write above has set the static length. The
    // verifier requires a length_unit with it.
    auto lengthUnit = op.getLengthUnit();
    if (op.getLengthStateTableIdxAttr() && lengthUnit) {
      if (failed(emitUpdateBdLengthFromParameter(rewriter, op, bufferType,
                                                 *lengthUnit, targetModel,
                                                 tileCol, tileRow, op.getId())))
        return failure();
    }

    // push the patched bd onto the dma task queue. bd_id and repeat_count are
    // SSA operands; materialize them as constants here (the static path).
    Value repeatVal = createConstantI32(
        rewriter, op->getLoc(), static_cast<uint32_t>(repeat_count.getInt()));
    Value bdIdOperand = createConstantI32(
        rewriter, op->getLoc(), static_cast<uint32_t>(bd_id.getInt()));
    NpuPushQueueOp::create(
        rewriter, op->getLoc(), column, row, infoOp.getChannelDirAttr(),
        infoOp.getChannelIndexAttr(), issue_token, repeatVal, bdIdOperand,
        /*repeat_state_table_idx=*/nullptr);

    rewriter.eraseOp(op);
    return success();
  }

  // Resolve the runtime-sequence argument index the descriptor's buffer traces
  // back to, and emit the address-patch (plus an offset-state update, if the op
  // carries one) that binds the runtime buffer pointer into the BD. Shared by
  // the static and dynamic lowering paths, which are otherwise identical here.
  // A walk with any runtime offset, size or stride also gets a host-side check
  // that it stays inside the host buffer. On success `argIdx` receives the
  // resolved index.
  LogicalResult emitBufferAddressPatch(NpuDmaMemcpyNdOp op, OpAdaptor adaptor,
                                       ConversionPatternRewriter &rewriter,
                                       AIE::ShimDMAAllocationOp infoOp,
                                       int tileCol, int tileRow,
                                       int &argIdx) const {
    AIE::RuntimeSequenceOp seqOp =
        op->getParentOfType<AIE::RuntimeSequenceOp>();
    if (!seqOp)
      return op->emitOpError("NpuDmaMemcpyNdOps must have RuntimeSequenceOp "
                             "parent at time of lowering.");
    auto traceResult = traceSubviewToBlockArgument(adaptor.getMemref());
    if (!traceResult)
      return op->emitOpError(
          "memref must be a block argument or subview/cast/reinterpret_cast of "
          "a block argument with static offsets, sizes, and strides");
    std::optional<unsigned> hostIdx =
        getHostBufferArgIndex(traceResult->rootArg);
    if (!hostIdx || traceResult->rootArg.getOwner() != &seqOp.getBody().front())
      return failure();
    argIdx = static_cast<int>(*hostIdx);

    const auto &targetModel = AIE::getTargetModel(op);
    int channel = infoOp.getChannelIndex();
    AIE::DMAChannelDir dir = infoOp.getChannelDir();
    // Only the pool is checked; the allocation verifies the channel exists.
    if (!targetModel.isBdInChannelPool(tileCol, tileRow, op.getId(), channel,
                                       dir))
      return op->emitOpError("BD ID ")
             << op.getId() << " is not in the BD pool of "
             << AIE::stringifyDMAChannelDir(dir) << " channel " << channel;
    uint64_t patchAddr = targetModel.getDmaBdAddress(tileCol, tileRow,
                                                     op.getId(), channel, dir) +
                         targetModel.getDmaBdAddressOffset(tileCol, tileRow);

    // arg_plus is the buffer byte offset. Constant offsets fold to a constant
    // (byte-identical to the static path); a runtime offset operand is built
    // with arith so it flows into the patch instead of being rejected. The
    // subview trace contributes a constant base byte offset.
    SmallVector<OpFoldResult> offsets = op.getMixedOffsets();
    SmallVector<OpFoldResult> strides = op.getMixedStrides();
    int64_t elemBytes = op.getElementTypeBitwidth() / 8;
    SmallVector<OpFoldResult> sizes = op.getMixedSizes();
    bool isRuntime =
        llvm::any_of(llvm::concat<OpFoldResult>(offsets, sizes, strides),
                     [](OpFoldResult v) { return !getConstantIntValue(v); });
    if (isRuntime && failed(guardWithinHostBuffer(
                         rewriter, op->getLoc(),
                         cast<BaseMemRefType>(traceResult->rootArg.getType()),
                         traceResult->offsetInBytes, elemBytes, offsets,
                         strides, sizes, strides)))
      return failure();
    Value argPlus = buildArgPlusValue(
        rewriter, op->getLoc(), offsets, strides, elemBytes,
        traceResult->offsetInBytes, targetModel.getAddressGenGranularity() / 8);
    if (!argPlus)
      return failure();
    NpuAddressPatchOp::create(rewriter, op->getLoc(), patchAddr,
                              /*addr_val=*/Value(), argIdx, argPlus);

    // If this DMA op has an offset_state_table_idx, emit an
    // update_from_scratchpad to add the runtime offset to the BD address
    // register (additive; applied after the base patch above).
    if (op.getOffsetStateTableIdxAttr()) {
      auto bufType = op.getMemref().getType();
      if (failed(emitUpdateBdAddressFromOffsetParameter(
              rewriter, op, bufType, patchAddr, targetModel, tileCol, tileRow)))
        return failure();
    }
    return success();
  }

  // Lower a shim-NOC dma_memcpy_nd carrying runtime (SSA) offsets/sizes/
  // strides. The encoder runs the same arithmetic as the static path, so a
  // runtime value equal to a constant yields the same word. aiebu requires the
  // block-write to precede the address patch and cover the patched word.
  LogicalResult lowerDynamic(NpuDmaMemcpyNdOp op, OpAdaptor adaptor,
                             ConversionPatternRewriter &rewriter) const {
    const auto &targetModel = AIE::getTargetModel(op);
    auto *ctx = op->getContext();
    auto i32ty = IntegerType::get(ctx, 32);
    Location loc = op->getLoc();

    auto dev = op->getParentOfType<AIE::DeviceOp>();
    if (!dev)
      return failure();
    auto infoOp = AIE::ShimDMAAllocationOp::getForSymbol(
        dev, op.getMetadata().getRootReference());
    if (!infoOp)
      return op->emitOpError("couldn't find shim_dma_allocation op.");
    AIE::TileOp shimTile = infoOp.getTileOp();
    if (!shimTile)
      return op->emitOpError(
          "shim_dma_allocation op must reference a valid TileOp.");
    auto channelDir = infoOp.getChannelDir();
    bool isMM2S = AIE::isMM2S(channelDir);
    int tileCol = shimTile.getCol();
    int tileRow = shimTile.getRow();
    if (failed(verifyRuntimeBdTarget(op, targetModel, tileCol, tileRow,
                                     channelDir)))
      return failure();

    // Packet / token setup (identical to the static path).
    auto column = IntegerAttr::get(i32ty, tileCol);
    auto row = IntegerAttr::get(i32ty, tileRow);
    BdTemplateFields fields;
    if (auto packetInfo =
            op.getPacket() ? op.getPacket() : infoOp.getPacket()) {
      if (failed(AIE::verifyAssignedPacket(op, *packetInfo)))
        return failure();
      fields.enable_packet = 1;
      fields.packet_id = packetInfo->assignedId();
      if (!hasChannelPacketType(targetModel, tileCol, tileRow))
        fields.packet_type = packetInfo->getPktType();
    }
    auto issue_token = BoolAttr::get(ctx, op.getIssueToken());
    if (!isMM2S)
      issue_token = BoolAttr::get(ctx, true);

    // buffer_length is the size-product here, hence no explicit length; the
    // encoder returns the hw repeat_count for the queue push. The channel's
    // direction selects the layout, and with it the BD pool.
    SmallVector<Value> words;
    Value repeatCount;
    if (failed(buildBdWords(rewriter, loc, targetModel, tileCol, tileRow,
                            fields, op.getMixedSizes(), op.getMixedStrides(),
                            op.getElementTypeBitwidth(), op.getBurstLength(),
                            op.getAxcacheOrDefault(),
                            /*lenElems=*/OpFoldResult(), repeatCount, words,
                            channelDir)))
      return failure();
    Value bdBase =
        getBdRegisterBase(rewriter, loc, targetModel, tileCol, tileRow,
                          rewriter.getI32IntegerAttr(op.getId()),
                          infoOp.getChannelIndex(), channelDir);
    NpuBlockWriteValuesOp::create(rewriter, loc, bdBase, words);

    // Address patch for the buffer pointer; emitBufferAddressPatch folds a
    // constant offset or builds a runtime arg_plus with arith as needed.
    int arg_idx = -1;
    if (failed(emitBufferAddressPatch(op, adaptor, rewriter, infoOp, tileCol,
                                      tileRow, arg_idx)))
      return failure();

    NpuPushQueueOp::create(
        rewriter, loc, column, row, infoOp.getChannelDirAttr(),
        infoOp.getChannelIndexAttr(), issue_token, repeatCount,
        createConstantI32(rewriter, loc, op.getId()),
        /*repeat_state_table_idx=*/nullptr);

    rewriter.eraseOp(op);
    return success();
  }
};

/// Convert NpuDmaWaitOp into NpuSyncOp by retrieving the necessary
/// information from the ShimDMAAllocationOp referenced through the
/// symbol argument of this op.
struct DmaWaitToSyncPattern : OpConversionPattern<NpuDmaWaitOp> {

public:
  using OpConversionPattern::OpConversionPattern;

  explicit DmaWaitToSyncPattern(MLIRContext *context,
                                PatternBenefit benefit = 1)
      : OpConversionPattern(context, benefit) {}

  LogicalResult
  matchAndRewrite(NpuDmaWaitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    AIE::DeviceOp dev = op->getParentOfType<AIE::DeviceOp>();
    if (!dev)
      return op->emitError("couldn't find parent of type DeviceOp");

    AIE::ShimDMAAllocationOp shimDmaAllocOp =
        AIE::ShimDMAAllocationOp::getForSymbol(dev, op.getSymbol());
    if (!shimDmaAllocOp) {
      return op->emitError("couldn't find shim_dma_allocation op");
    }

    AIE::TileOp shimTile = shimDmaAllocOp.getTileOp();
    if (!shimTile) {
      return op->emitError(
          "shim_dma_allocation op must reference a valid TileOp");
    }

    // Create with `column_num == 1` and `row_num == 1` to check for a single
    // column and row.
    Location loc = op->getLoc();
    Value colVal = createConstantI32(rewriter, loc, shimTile.getCol());
    Value rowVal = createConstantI32(rewriter, loc, shimTile.getRow());
    Value dirVal = createConstantI32(
        rewriter, loc, static_cast<uint32_t>(shimDmaAllocOp.getChannelDir()));
    Value chanVal =
        createConstantI32(rewriter, loc, shimDmaAllocOp.getChannelIndex());
    Value colNumVal = createConstantI32(rewriter, loc, 1);
    Value rowNumVal = createConstantI32(rewriter, loc, 1);
    (void)rewriter.replaceOpWithNewOp<NpuSyncOp>(op, colVal, rowVal, dirVal,
                                                 chanVal, colNumVal, rowNumVal);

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

// Count all task starts at their common representation, after memcpy lowering
// but before pushes become register writes. This includes starts lowered by
// dma-tasks-to-npu and compiler-generated channel rearm pushes, and so every
// path's tokens: no sequence may leave one on a channel any of them awaits.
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

    target.addIllegalOp<NpuDmaMemcpyNdOp>();
    target.addIllegalOp<NpuDmaWaitOp>();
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

    if (failed(placeChannelPacketTypeWrites(device,
                                            ChannelPacketTypeOwner::Memcpys))) {
      signalPassFailure();
      return;
    }

    BlockwriteData blockwriteData(device, "blockwrite_data_");
    AIE::NamedOpTable names(device);

    RewritePatternSet patterns(&getContext());
    patterns.insert<BlockWriteSymToAddr>(&getContext(), names);
    patterns.insert<DmaToNpuPattern>(&getContext());
    patterns.insert<DmaWaitToSyncPattern>(&getContext());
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
