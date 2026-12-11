//===- AIEVecToLLVMAIE4.cpp - AIEVec to LLVM conversion for AIE4 ----------===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// AIE4 AIEVec -> XLLVM conversion patterns.
//===----------------------------------------------------------------------===//

#include "aie/Conversion/AIEVecToLLVM/AIEVecToLLVM.h"
#include "aie/Dialect/AIEVec/IR/AIE4EntryModes.h"
#include "aie/Dialect/AIEVec/IR/AIEVecOps.h"
#include "aie/Dialect/XLLVM/XLLVMDialect.h"

#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"

using namespace mlir;

namespace xilinx::aievec {

namespace {

// The configuration words are typed attributes of the XLLVM ops. Peano emits
// them unchecked, so a wrong mode would silently change the result.

struct AIE4MulEwiseF32OpConversion
    : ConvertOpToLLVMPattern<aievec::AIE4MulEwiseF32Op> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(aievec::AIE4MulEwiseF32Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<xllvm::MulEwiseFpConfAIE4IntrOp>(
        op, op.getResult().getType(), adaptor.getLhs(), adaptor.getRhs(),
        /*zeroAcc=*/true,
        /*amode=*/xllvm::AIE4AMode::Float,
        /*bmode=*/xllvm::AIE4BMode::Mode32x32);
    return success();
  }
};

struct AIE4MacEwiseI16I32OpConversion
    : ConvertOpToLLVMPattern<aievec::AIE4MacEwiseI16I32Op> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(aievec::AIE4MacEwiseI16I32Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<xllvm::MacEwiseIntConfAIE4IntrOp>(
        op, op.getResult().getType(), adaptor.getLhs(), adaptor.getRhs(),
        adaptor.getAcc(),
        /*zeroAcc=*/false,
        /*amode=*/xllvm::AIE4AMode::Int,
        /*bmode=*/xllvm::AIE4BMode::Mode16x16,
        /*lhsSign=*/xllvm::AIE4OperandSign::Signed,
        /*rhsSign=*/xllvm::AIE4OperandSign::Signed);
    return success();
  }
};

struct AIE4MacEwiseF32OpConversion
    : ConvertOpToLLVMPattern<aievec::AIE4MacEwiseF32Op> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(aievec::AIE4MacEwiseF32Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<xllvm::MacEwiseFpConfAIE4IntrOp>(
        op, op.getResult().getType(), adaptor.getLhs(), adaptor.getRhs(),
        adaptor.getAcc(),
        /*zeroAcc=*/false,
        /*amode=*/xllvm::AIE4AMode::Float,
        /*bmode=*/xllvm::AIE4BMode::Mode32x32);
    return success();
  }
};

struct AIE4MscEwiseF32OpConversion
    : ConvertOpToLLVMPattern<aievec::AIE4MscEwiseF32Op> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(aievec::AIE4MscEwiseF32Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<xllvm::MscEwiseFpConfAIE4IntrOp>(
        op, op.getResult().getType(), adaptor.getLhs(), adaptor.getRhs(),
        adaptor.getAcc(),
        /*zeroAcc=*/false,
        /*amode=*/xllvm::AIE4AMode::Float,
        /*bmode=*/xllvm::AIE4BMode::Mode32x32);
    return success();
  }
};

struct AIE4MulEwiseBf16F32OpConversion
    : ConvertOpToLLVMPattern<aievec::AIE4MulEwiseBf16F32Op> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(aievec::AIE4MulEwiseBf16F32Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<xllvm::MulEwiseBf16ConfAIE4IntrOp>(
        op, op.getResult().getType(), adaptor.getLhs(), adaptor.getRhs(),
        /*zeroAcc=*/true,
        /*amode=*/xllvm::AIE4AMode::Float,
        /*bmode=*/xllvm::AIE4BMode::Mode16x16,
        /*xIsBf16=*/true,
        /*yIsBf16=*/true);
    return success();
  }
};

struct AIE4MacEwiseBf16F32OpConversion
    : ConvertOpToLLVMPattern<aievec::AIE4MacEwiseBf16F32Op> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(aievec::AIE4MacEwiseBf16F32Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<xllvm::MacEwiseBf16ConfAIE4IntrOp>(
        op, op.getResult().getType(), adaptor.getLhs(), adaptor.getRhs(),
        adaptor.getAcc(),
        /*zeroAcc=*/false,
        /*amode=*/xllvm::AIE4AMode::Float,
        /*bmode=*/xllvm::AIE4BMode::Mode16x16,
        /*xIsBf16=*/true,
        /*yIsBf16=*/true);
    return success();
  }
};

struct AIE4MscEwiseBf16F32OpConversion
    : ConvertOpToLLVMPattern<aievec::AIE4MscEwiseBf16F32Op> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(aievec::AIE4MscEwiseBf16F32Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<xllvm::MscEwiseBf16ConfAIE4IntrOp>(
        op, op.getResult().getType(), adaptor.getLhs(), adaptor.getRhs(),
        adaptor.getAcc(),
        /*zeroAcc=*/false,
        /*amode=*/xllvm::AIE4AMode::Float,
        /*bmode=*/xllvm::AIE4BMode::Mode16x16,
        /*xIsBf16=*/true,
        /*yIsBf16=*/true);
    return success();
  }
};

// The shift and sign become trailing i32 arguments.
struct AIE4SRSI32I16OpConversion
    : ConvertOpToLLVMPattern<aievec::AIE4SRSI32I16Op> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(aievec::AIE4SRSI32I16Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<xllvm::I512V32Acc32SrsAIE4IntrOp>(
        op, op.getResult().getType(), adaptor.getSource(), op.getShift(),
        op.getIsSigned() ? xllvm::AIE4SRSSign::Signed
                         : xllvm::AIE4SRSSign::Unsigned);
    return success();
  }
};

// The stated modes are not operands; core entry establishes them.
struct AIE4SRSOpConversion : ConvertOpToLLVMPattern<aievec::AIE4SRSOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(aievec::AIE4SRSOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto sign = op.getIsSigned() ? xllvm::AIE4SRSSign::Signed
                                 : xllvm::AIE4SRSSign::Unsigned;
    Type resTy = op.getResult().getType();
    if (cast<VectorType>(resTy).getNumElements() == 64)
      rewriter.replaceOpWithNewOp<xllvm::I512V64Acc32SrsAIE4IntrOp>(
          op, resTy, adaptor.getSource(), op.getShift(), sign);
    else
      rewriter.replaceOpWithNewOp<xllvm::I512V32Acc32SrsAIE4IntrOp>(
          op, resTy, adaptor.getSource(), op.getShift(), sign);
    return success();
  }
};

struct AIE4UPSI16I32OpConversion
    : ConvertOpToLLVMPattern<aievec::AIE4UPSI16I32Op> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(aievec::AIE4UPSI16I32Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<xllvm::Acc32V32I512UpsAIE4IntrOp>(
        op, op.getResult().getType(), adaptor.getSource(), op.getShift(),
        op.getIsSigned() ? xllvm::AIE4UPSSign::Signed
                         : xllvm::AIE4UPSSign::Unsigned);
    return success();
  }
};

struct AIE4UnpackI8I16OpConversion
    : ConvertOpToLLVMPattern<aievec::AIE4UnpackI8I16Op> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(aievec::AIE4UnpackI8I16Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<xllvm::UnpackI512I16I8AIE4IntrOp>(
        op, op.getResult().getType(), adaptor.getSource(),
        op.getIsSigned() ? xllvm::AIE4UPSSign::Signed
                         : xllvm::AIE4UPSSign::Unsigned);
    return success();
  }
};

struct AIE4ConvBF16F32OpConversion
    : ConvertOpToLLVMPattern<aievec::AIE4ConvBF16F32Op> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(aievec::AIE4ConvBF16F32Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<xllvm::V32Bf16ToV32AccFloatAIE4IntrOp>(
        op, op.getResult().getType(), adaptor.getSource());
    return success();
  }
};

struct AIE4ConvF32BF16OpConversion
    : ConvertOpToLLVMPattern<aievec::AIE4ConvF32BF16Op> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(aievec::AIE4ConvF32BF16Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<xllvm::V32AccFloatToV32Bfloat16AIE4IntrOp>(
        op, op.getResult().getType(), adaptor.getSource());
    return success();
  }
};

// The stated rounding mode is established at core entry, not here: Peano can
// fuse the conversion into a store past a nearby mode write (see
// AIECoreToStandard.cpp).
struct AIE4ConvF32I32OpConversion
    : ConvertOpToLLVMPattern<aievec::AIE4ConvF32I32Op> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(aievec::AIE4ConvF32I32Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<xllvm::V32FloatToV32Int32AIE4IntrOp>(
        op, op.getResult().getType(), adaptor.getSource(), /*scale=*/0,
        op.getIsSigned() ? xllvm::AIE4SRSSign::Signed
                         : xllvm::AIE4SRSSign::Unsigned);
    return success();
  }
};

// Peano cannot select the generic <32 x bfloat> fptrunc. The intrinsic rounds
// by crRnd, which core entry sets to nearest even. Unlike IEEE, subnormal
// inputs and results flush to signed zero and NaN payloads are
// implementation-defined. AIE4 has no f32 -> bf16 conversion that keeps
// subnormals, and Peano lowers a scalar fptrunc to this instruction too, so
// the lowering does not wait for aie4-flush-subnormals.
struct AIE4TruncFBF16Conversion : ConvertOpToLLVMPattern<arith::TruncFOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  static bool matches(arith::TruncFOp op) {
    auto srcTy = dyn_cast<VectorType>(op.getIn().getType());
    auto dstTy = dyn_cast<VectorType>(op.getType());
    if (!srcTy || !dstTy || srcTy.isScalable() || srcTy.getRank() != 1 ||
        srcTy.getShape()[0] != 32 || !srcTy.getElementType().isF32() ||
        !dstTy.getElementType().isBF16())
      return false;
    std::optional<arith::RoundingMode> mode = op.getRoundingmode();
    return !mode || *mode == arith::RoundingMode::to_nearest_even;
  }

  LogicalResult
  matchAndRewrite(arith::TruncFOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!matches(op))
      return failure();
    rewriter.replaceOpWithNewOp<xllvm::V32AccFloatToV32Bfloat16AIE4IntrOp>(
        op, op.getType(), adaptor.getIn());
    return success();
  }
};

// The vadd family computes min/max and compares in one instruction, returning
// a vector and a lane mask. min_ge/max_lt produce both; lt/ge produce only the
// mask, and their vector result is undefined. Masks of up to 32 lanes are an
// i32, 64-lane masks a vector<2xi32> register pair.

enum class AIE4VAddFamily { I8x64, I16x32, I16x64, I32x16, I32x32 };

std::optional<AIE4VAddFamily> classifyAIE4VAddShape(VectorType vecTy) {
  if (vecTy.getRank() != 1)
    return std::nullopt;
  unsigned elWidth = vecTy.getElementType().getIntOrFloatBitWidth();
  int64_t lanes = vecTy.getShape()[0];
  if (elWidth == 8 && lanes == 64)
    return AIE4VAddFamily::I8x64;
  if (elWidth == 16 && lanes == 32)
    return AIE4VAddFamily::I16x32;
  if (elWidth == 16 && lanes == 64)
    return AIE4VAddFamily::I16x64;
  if (elWidth == 32 && lanes == 16)
    return AIE4VAddFamily::I32x16;
  if (elWidth == 32 && lanes == 32)
    return AIE4VAddFamily::I32x32;
  return std::nullopt;
}

Type getAIE4IntrinsicMaskType(MLIRContext *ctx, int64_t lanes) {
  Type i32Ty = IntegerType::get(ctx, 32);
  return lanes == 64 ? Type(VectorType::get({2}, i32Ty)) : i32Ty;
}

// Bridges the scalar i32/i64 masks of the AIEVec ops (after type conversion)
// and the intrinsic mask types.
Value bitcastIfNeeded(ConversionPatternRewriter &rewriter, Location loc,
                      Value v, Type destTy) {
  if (v.getType() == destTy)
    return v;
  return LLVM::BitcastOp::create(rewriter, loc, destTy, v);
}

template <typename IntrOpTy, typename... Args>
std::pair<Value, Value> createAIE4VCmp(ConversionPatternRewriter &rewriter,
                                       Location loc, Value lhs, Value rhs,
                                       Args... selectors) {
  auto lanes = cast<VectorType>(lhs.getType()).getShape()[0];
  auto structTy = LLVM::LLVMStructType::getLiteral(
      rewriter.getContext(),
      {lhs.getType(), getAIE4IntrinsicMaskType(rewriter.getContext(), lanes)});
  Value res = IntrOpTy::create(rewriter, loc, structTy, lhs, rhs, selectors...);
  Value vec =
      LLVM::ExtractValueOp::create(rewriter, loc, res, ArrayRef<int64_t>{0});
  Value mask =
      LLVM::ExtractValueOp::create(rewriter, loc, res, ArrayRef<int64_t>{1});
  return {vec, mask};
}

std::pair<Value, Value> buildAIE4VCmp(ConversionPatternRewriter &rewriter,
                                      Location loc, AIE4VAddFamily family,
                                      Value lhs, Value rhs,
                                      xllvm::AIE4OperandSign sign,
                                      xllvm::AIE4VCmpOpSel opsel) {
  switch (family) {
  case AIE4VAddFamily::I8x64:
    return createAIE4VCmp<xllvm::VAdd8I512CmpAIE4IntrOp>(rewriter, loc, lhs,
                                                         rhs, sign, opsel);
  case AIE4VAddFamily::I16x32:
    return createAIE4VCmp<xllvm::VAdd16I512CmpAIE4IntrOp>(rewriter, loc, lhs,
                                                          rhs, sign, opsel);
  case AIE4VAddFamily::I16x64:
    return createAIE4VCmp<xllvm::VAdd16I1024CmpAIE4IntrOp>(rewriter, loc, lhs,
                                                           rhs, sign, opsel);
  case AIE4VAddFamily::I32x16:
    return createAIE4VCmp<xllvm::VAdd32I512CmpAIE4IntrOp>(rewriter, loc, lhs,
                                                          rhs, sign, opsel);
  case AIE4VAddFamily::I32x32:
    return createAIE4VCmp<xllvm::VAdd32I1024CmpAIE4IntrOp>(rewriter, loc, lhs,
                                                           rhs, sign, opsel);
  }
  llvm_unreachable("unhandled AIE4VAddFamily");
}

// `sel` must already have the intrinsic mask type.
Value buildAIE4VSel(ConversionPatternRewriter &rewriter, Location loc,
                    AIE4VAddFamily family, Value lhs, Value rhs, Value sel) {
  Type ty = lhs.getType();
  switch (family) {
  case AIE4VAddFamily::I8x64:
    return xllvm::VAdd8I512SelAIE4IntrOp::create(rewriter, loc, ty, lhs, rhs,
                                                 sel);
  case AIE4VAddFamily::I16x32:
    return xllvm::VAdd16I512SelAIE4IntrOp::create(rewriter, loc, ty, lhs, rhs,
                                                  sel);
  case AIE4VAddFamily::I16x64:
    return xllvm::VAdd16I1024SelAIE4IntrOp::create(rewriter, loc, ty, lhs, rhs,
                                                   sel);
  case AIE4VAddFamily::I32x16:
    return xllvm::VAdd32I512SelAIE4IntrOp::create(rewriter, loc, ty, lhs, rhs,
                                                  sel);
  case AIE4VAddFamily::I32x32:
    return xllvm::VAdd32I1024SelAIE4IntrOp::create(rewriter, loc, ty, lhs, rhs,
                                                   sel);
  }
  llvm_unreachable("unhandled AIE4VAddFamily");
}

xllvm::AIE4OperandSign getAIE4OperandSign(bool isSigned) {
  return isSigned ? xllvm::AIE4OperandSign::Signed
                  : xllvm::AIE4OperandSign::Unsigned;
}

struct AIE4MinMaxOpConversion : ConvertOpToLLVMPattern<aievec::AIE4MinMaxOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(aievec::AIE4MinMaxOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto family =
        classifyAIE4VAddShape(cast<VectorType>(op.getLhs().getType()));
    if (!family)
      return rewriter.notifyMatchFailure(op, "unsupported AIE4 vector shape");
    auto opsel = op.getKind() == aievec::AIE4MinMaxKind::Min
                     ? xllvm::AIE4VCmpOpSel::MinGe
                     : xllvm::AIE4VCmpOpSel::MaxLt;
    Value vec = buildAIE4VCmp(rewriter, op.getLoc(), *family, adaptor.getLhs(),
                              adaptor.getRhs(),
                              getAIE4OperandSign(op.getIsSigned()), opsel)
                    .first;
    rewriter.replaceOp(op, vec);
    return success();
  }
};

struct AIE4CmpOpConversion : ConvertOpToLLVMPattern<aievec::AIE4CmpOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(aievec::AIE4CmpOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto family =
        classifyAIE4VAddShape(cast<VectorType>(op.getLhs().getType()));
    if (!family)
      return rewriter.notifyMatchFailure(op, "unsupported AIE4 vector shape");
    auto opsel = op.getPredicate() == aievec::AIE4CmpPredicate::Lt
                     ? xllvm::AIE4VCmpOpSel::Lt
                     : xllvm::AIE4VCmpOpSel::Ge;
    Value mask = buildAIE4VCmp(rewriter, op.getLoc(), *family, adaptor.getLhs(),
                               adaptor.getRhs(),
                               getAIE4OperandSign(op.getIsSigned()), opsel)
                     .second;
    Type destTy = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOp(op,
                       bitcastIfNeeded(rewriter, op.getLoc(), mask, destTy));
    return success();
  }
};

struct AIE4SelOpConversion : ConvertOpToLLVMPattern<aievec::AIE4SelOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(aievec::AIE4SelOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto vecTy = cast<VectorType>(op.getLhs().getType());
    auto family = classifyAIE4VAddShape(vecTy);
    if (!family)
      return rewriter.notifyMatchFailure(op, "unsupported AIE4 vector shape");
    Type maskTy =
        getAIE4IntrinsicMaskType(rewriter.getContext(), vecTy.getShape()[0]);
    Value sel =
        bitcastIfNeeded(rewriter, op.getLoc(), adaptor.getSel(), maskTy);
    rewriter.replaceOp(op,
                       buildAIE4VSel(rewriter, op.getLoc(), *family,
                                     adaptor.getLhs(), adaptor.getRhs(), sel));
    return success();
  }
};

// The float vadd family dispatches by element type and lane count, and its
// selectors depend on the element type.
enum class AIE4VFCmpFamily {
  Bf16x32,
  Bf16x64,
  Fp16x32,
  Fp16x64,
  Fp32x16,
  Fp32x32
};

std::optional<AIE4VFCmpFamily> classifyAIE4VFCmpShape(VectorType vecTy) {
  if (vecTy.getRank() != 1)
    return std::nullopt;
  Type elTy = vecTy.getElementType();
  int64_t lanes = vecTy.getShape()[0];
  if (elTy.isBF16() && lanes == 32)
    return AIE4VFCmpFamily::Bf16x32;
  if (elTy.isBF16() && lanes == 64)
    return AIE4VFCmpFamily::Bf16x64;
  if (elTy.isF16() && lanes == 32)
    return AIE4VFCmpFamily::Fp16x32;
  if (elTy.isF16() && lanes == 64)
    return AIE4VFCmpFamily::Fp16x64;
  if (elTy.isF32() && lanes == 16)
    return AIE4VFCmpFamily::Fp32x16;
  if (elTy.isF32() && lanes == 32)
    return AIE4VFCmpFamily::Fp32x32;
  return std::nullopt;
}

enum class AIE4VFCmpOp { MinGe, MaxLt, Lt, Ge };

xllvm::AIE4VFCmpOpSel getAIE4VFCmpOpSel(AIE4VFCmpFamily family,
                                        AIE4VFCmpOp op) {
  using Sel = xllvm::AIE4VFCmpOpSel;
  switch (family) {
  case AIE4VFCmpFamily::Bf16x32:
  case AIE4VFCmpFamily::Bf16x64: {
    constexpr Sel sels[] = {Sel::Bf16MinGe, Sel::Bf16MaxLt, Sel::Bf16Lt,
                            Sel::Bf16Ge};
    return sels[static_cast<int>(op)];
  }
  case AIE4VFCmpFamily::Fp16x32:
  case AIE4VFCmpFamily::Fp16x64: {
    constexpr Sel sels[] = {Sel::Fp16MinGe, Sel::Fp16MaxLt, Sel::Fp16Lt,
                            Sel::Fp16Ge};
    return sels[static_cast<int>(op)];
  }
  case AIE4VFCmpFamily::Fp32x16:
  case AIE4VFCmpFamily::Fp32x32: {
    constexpr Sel sels[] = {Sel::Fp32MinGe, Sel::Fp32MaxLt, Sel::Fp32Lt,
                            Sel::Fp32Ge};
    return sels[static_cast<int>(op)];
  }
  }
  llvm_unreachable("unhandled AIE4VFCmpFamily");
}

std::pair<Value, Value> buildAIE4VFCmp(ConversionPatternRewriter &rewriter,
                                       Location loc, AIE4VFCmpFamily family,
                                       Value lhs, Value rhs, AIE4VFCmpOp op) {
  xllvm::AIE4VFCmpOpSel opsel = getAIE4VFCmpOpSel(family, op);
  switch (family) {
  case AIE4VFCmpFamily::Bf16x32:
    return createAIE4VCmp<xllvm::VAddBf16I512CmpAIE4IntrOp>(rewriter, loc, lhs,
                                                            rhs, opsel);
  case AIE4VFCmpFamily::Bf16x64:
    return createAIE4VCmp<xllvm::VAddBf16I1024CmpAIE4IntrOp>(rewriter, loc, lhs,
                                                             rhs, opsel);
  case AIE4VFCmpFamily::Fp16x32:
    return createAIE4VCmp<xllvm::VAddFp16I512CmpAIE4IntrOp>(rewriter, loc, lhs,
                                                            rhs, opsel);
  case AIE4VFCmpFamily::Fp16x64:
    return createAIE4VCmp<xllvm::VAddFp16I1024CmpAIE4IntrOp>(rewriter, loc, lhs,
                                                             rhs, opsel);
  case AIE4VFCmpFamily::Fp32x16:
    return createAIE4VCmp<xllvm::VAddFp32I512CmpAIE4IntrOp>(rewriter, loc, lhs,
                                                            rhs, opsel);
  case AIE4VFCmpFamily::Fp32x32:
    return createAIE4VCmp<xllvm::VAddFp32I1024CmpAIE4IntrOp>(rewriter, loc, lhs,
                                                             rhs, opsel);
  }
  llvm_unreachable("unhandled AIE4VFCmpFamily");
}

struct AIE4FMinMaxOpConversion : ConvertOpToLLVMPattern<aievec::AIE4FMinMaxOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(aievec::AIE4FMinMaxOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto family =
        classifyAIE4VFCmpShape(cast<VectorType>(op.getLhs().getType()));
    if (!family)
      return rewriter.notifyMatchFailure(op, "unsupported AIE4 vector shape");
    auto vfOp = op.getKind() == aievec::AIE4MinMaxKind::Min
                    ? AIE4VFCmpOp::MinGe
                    : AIE4VFCmpOp::MaxLt;
    Value vec = buildAIE4VFCmp(rewriter, op.getLoc(), *family, adaptor.getLhs(),
                               adaptor.getRhs(), vfOp)
                    .first;
    rewriter.replaceOp(op, vec);
    return success();
  }
};

struct AIE4FCmpOpConversion : ConvertOpToLLVMPattern<aievec::AIE4FCmpOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(aievec::AIE4FCmpOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto family =
        classifyAIE4VFCmpShape(cast<VectorType>(op.getLhs().getType()));
    if (!family)
      return rewriter.notifyMatchFailure(op, "unsupported AIE4 vector shape");
    auto vfOp = op.getPredicate() == aievec::AIE4CmpPredicate::Lt
                    ? AIE4VFCmpOp::Lt
                    : AIE4VFCmpOp::Ge;
    Value mask = buildAIE4VFCmp(rewriter, op.getLoc(), *family,
                                adaptor.getLhs(), adaptor.getRhs(), vfOp)
                     .second;
    Type destTy = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOp(op,
                       bitcastIfNeeded(rewriter, op.getLoc(), mask, destTy));
    return success();
  }
};

// Integer intrinsics always take a seed; zero selects the unseeded form.
// Peano also drops a seed that folds to zero from signed min/max, so integer
// min/max reduce unseeded and apply the seed with scalar smin/smax.
struct AIE4ReduceOpConversion : ConvertOpToLLVMPattern<aievec::AIE4ReduceOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  template <typename IntOpTy, typename FpOpTy, typename FpSclOpTy,
            typename SeedOpTy = void>
  static void replace(aievec::AIE4ReduceOp op, Value src, Value seed,
                      ConversionPatternRewriter &rewriter) {
    Location loc = op.getLoc();
    Type resTy = op.getResult().getType();
    if (!resTy.isInteger(32)) {
      if (seed)
        rewriter.replaceOpWithNewOp<FpSclOpTy>(op, resTy, src, seed);
      else
        rewriter.replaceOpWithNewOp<FpOpTy>(op, resTy, src);
      return;
    }
    auto zero = [&]() -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, resTy,
                                      rewriter.getI32IntegerAttr(0));
    };
    if constexpr (std::is_void_v<SeedOpTy>) {
      rewriter.replaceOpWithNewOp<IntOpTy>(op, resTy, src,
                                           seed ? seed : zero());
    } else {
      Value reduced = IntOpTy::create(rewriter, loc, resTy, src, zero());
      if (seed)
        reduced = SeedOpTy::create(rewriter, loc, reduced, seed);
      rewriter.replaceOp(op, reduced);
    }
  }

  LogicalResult
  matchAndRewrite(aievec::AIE4ReduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value src = adaptor.getSource();
    Value seed = adaptor.getSeed();
    switch (op.getKind()) {
    case aievec::AIE4ReduceKind::Add:
      replace<xllvm::AddReduceI1024AIE4IntrOp, xllvm::AddReduceFP1024AIE4IntrOp,
              xllvm::AddReduceFP1024SclAIE4IntrOp>(op, src, seed, rewriter);
      break;
    case aievec::AIE4ReduceKind::Min:
      replace<xllvm::MinReduceI1024AIE4IntrOp, xllvm::MinReduceFP1024AIE4IntrOp,
              xllvm::MinReduceFP1024SclAIE4IntrOp, LLVM::SMinOp>(op, src, seed,
                                                                 rewriter);
      break;
    case aievec::AIE4ReduceKind::Max:
      replace<xllvm::MaxReduceI1024AIE4IntrOp, xllvm::MaxReduceFP1024AIE4IntrOp,
              xllvm::MaxReduceFP1024SclAIE4IntrOp, LLVM::SMaxOp>(op, src, seed,
                                                                 rewriter);
      break;
    }
    return success();
  }
};

// The intrinsic takes and returns vector<16xi32> for every mode, so other
// element types are bitcast. Single-operand modes ignore the second source;
// it is passed `lhs`.
xllvm::AIE4ShuffleMode convertAIE4ShuffleMode(aievec::AIE4ShuffleMode mode) {
  switch (mode) {
  case aievec::AIE4ShuffleMode::T32_4X4:
    return xllvm::AIE4ShuffleMode::T32_4X4;
  case aievec::AIE4ShuffleMode::T8_8X8:
    return xllvm::AIE4ShuffleMode::T8_8X8;
  case aievec::AIE4ShuffleMode::T32_2X16_LO:
    return xllvm::AIE4ShuffleMode::T32_2X16_LO;
  case aievec::AIE4ShuffleMode::T32_2X16_HI:
    return xllvm::AIE4ShuffleMode::T32_2X16_HI;
  }
  llvm_unreachable("unhandled aievec::AIE4ShuffleMode");
}

struct AIE4ShuffleOpConversion : ConvertOpToLLVMPattern<aievec::AIE4ShuffleOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(aievec::AIE4ShuffleOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type i32x16Ty = VectorType::get({16}, rewriter.getI32Type());
    Value lhs = bitcastIfNeeded(rewriter, loc, adaptor.getLhs(), i32x16Ty);
    Value rhs = adaptor.getRhs()
                    ? bitcastIfNeeded(rewriter, loc, adaptor.getRhs(), i32x16Ty)
                    : lhs;
    Value shuffled =
        xllvm::ShuffleAIE4IntrOp::create(rewriter, loc, i32x16Ty, lhs, rhs,
                                         convertAIE4ShuffleMode(op.getMode()));
    rewriter.replaceOp(
        op, bitcastIfNeeded(rewriter, loc, shuffled, op.getResult().getType()));
    return success();
  }
};

// The result type selects the VEXP2 form: bf16 -> llvm.aie4.exp2,
// f32 -> llvm.aie4.exp2.bf20. The source already carries the input bias.
struct AIE4BiasedExp2OpConversion
    : ConvertOpToLLVMPattern<aievec::AIE4BiasedExp2Op> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(aievec::AIE4BiasedExp2Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resTy = cast<VectorType>(op.getResult().getType());
    if (resTy.getElementType().isF32())
      rewriter.replaceOpWithNewOp<xllvm::Exp2Bf20AIE4IntrOp>(
          op, resTy, adaptor.getSource());
    else
      rewriter.replaceOpWithNewOp<xllvm::Exp2AIE4IntrOp>(op, resTy,
                                                         adaptor.getSource());
    return success();
  }
};

struct AIE4TanhOpConversion : ConvertOpToLLVMPattern<aievec::AIE4TanhOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(aievec::AIE4TanhOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<xllvm::TanhAIE4IntrOp>(
        op, op.getResult().getType(), adaptor.getSource());
    return success();
  }
};

struct AIE4InvOpConversion : ConvertOpToLLVMPattern<aievec::AIE4InvOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(aievec::AIE4InvOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<xllvm::InvAIE4IntrOp>(
        op, op.getResult().getType(), adaptor.getSource());
    return success();
  }
};

// f32 math.rsqrt with fastmath<afn> and aie4-flush-subnormals: INVSQRT is
// approximate (1 ULP), which afn allows, and reads a subnormal input as
// zero, so rsqrt(2^-128) is +inf rather than 2^64. There is no vector
// INVSQRT, so vectors unroll.
struct AIE4RsqrtOpConversion : ConvertOpToLLVMPattern<math::RsqrtOp> {
  AIE4RsqrtOpConversion(const LLVMTypeConverter &converter,
                        bool flushSubnormals)
      : ConvertOpToLLVMPattern(converter), flushSubnormals(flushSubnormals) {}

  LogicalResult
  matchAndRewrite(math::RsqrtOp rsqrtOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!flushSubnormals ||
        !arith::bitEnumContainsAll(rsqrtOp.getFastmath(),
                                   arith::FastMathFlags::afn))
      return failure();
    Location loc = rsqrtOp.getLoc();
    Type f32Ty = rewriter.getF32Type();
    Type operandType = adaptor.getOperand().getType();

    if (operandType.isF32()) {
      rewriter.replaceOpWithNewOp<xllvm::InvsqrtAIE4IntrOp>(
          rsqrtOp, f32Ty, adaptor.getOperand());
      return success();
    }

    auto vecTy = dyn_cast<VectorType>(operandType);
    if (!vecTy || !vecTy.getElementType().isF32() || vecTy.isScalable())
      return failure();

    // The type converter keeps multidimensional vector types, but the LLVM
    // operations below take only flat ones, so reshape around the unrolling.
    VectorType flatTy =
        vecTy.getRank() == 1
            ? vecTy
            : VectorType::get({vecTy.getNumElements()}, vecTy.getElementType());
    Value source = adaptor.getOperand();
    if (flatTy != vecTy)
      source = vector::ShapeCastOp::create(rewriter, loc, flatTy, source);

    Value result = LLVM::PoisonOp::create(rewriter, loc, flatTy);
    for (int64_t i = 0, n = flatTy.getNumElements(); i < n; ++i) {
      Value index = LLVM::ConstantOp::create(
          rewriter, loc, rewriter.getI64Type(), rewriter.getI64IntegerAttr(i));
      Value elem = LLVM::ExtractElementOp::create(rewriter, loc, source, index);
      Value inv = xllvm::InvsqrtAIE4IntrOp::create(rewriter, loc, f32Ty, elem);
      result = LLVM::InsertElementOp::create(rewriter, loc, flatTy, result, inv,
                                             index);
    }

    if (flatTy != vecTy)
      result = vector::ShapeCastOp::create(rewriter, loc, vecTy, result);

    rewriter.replaceOp(rsqrtOp, result);
    return success();
  }

private:
  bool flushSubnormals;
};

} // namespace

void populateAIEVecToLLVMAIE4ConversionPatterns(LLVMTypeConverter &converter,
                                                RewritePatternSet &patterns,
                                                bool flushSubnormals) {
  patterns.add<AIE4MulEwiseF32OpConversion, AIE4MacEwiseI16I32OpConversion,
               AIE4MacEwiseF32OpConversion, AIE4MscEwiseF32OpConversion,
               AIE4MulEwiseBf16F32OpConversion, AIE4MacEwiseBf16F32OpConversion,
               AIE4MscEwiseBf16F32OpConversion, AIE4SRSI32I16OpConversion,
               AIE4UPSI16I32OpConversion, AIE4ConvBF16F32OpConversion,
               AIE4ConvF32BF16OpConversion, AIE4ConvF32I32OpConversion,
               AIE4MinMaxOpConversion, AIE4CmpOpConversion, AIE4SelOpConversion,
               AIE4FMinMaxOpConversion, AIE4FCmpOpConversion,
               AIE4ReduceOpConversion, AIE4ShuffleOpConversion,
               AIE4BiasedExp2OpConversion, AIE4TanhOpConversion,
               AIE4InvOpConversion>(converter);
  patterns.add<AIE4RsqrtOpConversion>(converter, flushSubnormals);
  patterns.add<AIE4UnpackI8I16OpConversion>(converter);
  patterns.add<AIE4SRSOpConversion, AIE4TruncFBF16Conversion>(converter);
}

void configureAIEVecToLLVMAIE4Legalizations(ConversionTarget &target) {
  target.addDynamicallyLegalOp<arith::TruncFOp>([](arith::TruncFOp op) {
    return !AIE4TruncFBF16Conversion::matches(op);
  });
}

FailureOr<AIE4AssumedModes> parseAIE4AssumeModes(StringRef spec,
                                                 ModuleOp module) {
  AIE4AssumedModes modes;
  if (spec.empty())
    return modes;
  SmallVector<StringRef> items;
  spec.split(items, ',');
  for (StringRef item : items) {
    auto [key, value] = item.trim().split(':');
    key = key.trim();
    value = value.trim();
    int32_t n;
    if ((key != "rnd" && key != "sat") || value.empty() ||
        value.getAsInteger(10, n)) {
      module.emitError() << "invalid aie4-assume-modes '" << spec
                         << "': expected rnd:<mode> and/or sat:<mode>, "
                            "comma-separated";
      return failure();
    }
    std::optional<int32_t> &slot = key == "rnd" ? modes.rnd : modes.sat;
    if (slot) {
      module.emitError() << "invalid aie4-assume-modes: '" << key
                         << "' given twice";
      return failure();
    }
    if (key == "rnd" && !symbolizeAIE4RoundingMode(n)) {
      module.emitError() << "invalid aie4-assume-modes: crRnd mode " << n
                         << " is not a valid encoding (0-3, 8-13)";
      return failure();
    }
    if (key == "sat" && !symbolizeAIE4SaturationMode(n)) {
      module.emitError() << "invalid aie4-assume-modes: crSat mode " << n
                         << " is not a valid encoding (0, 1, 3)";
      return failure();
    }
    slot = n;
  }
  return modes;
}

LogicalResult verifyAIE4StatedModes(ModuleOp module,
                                    const AIE4AssumedModes &assumed) {
  bool ok = true;
  bool haveAssumed = assumed.rnd || assumed.sat;

  // An assumption covers a function without aie4.entry_modes. Record the
  // first possible mode write (see mayWriteAIE4Modes; calls are not) in any
  // function that reaches each stated-mode op.
  llvm::DenseMap<Operation *, Operation *> assumedClobbers;
  if (haveAssumed) {
    module.walk([&](FunctionOpInterface root) {
      if (root->getAttrOfType<DictionaryAttr>(kAIE4EntryModesAttr) ||
          root.isExternal())
        return;
      SmallVector<Operation *> holders;
      Operation *clobber = nullptr;
      walkAIE4ModesAndCallees(root, [&](Operation *nested) {
        if (!clobber && mayWriteAIE4Modes(nested))
          clobber = nested;
        if (statesAIE4Modes(nested)) {
          auto holder = nested->getParentOfType<FunctionOpInterface>();
          if (holder &&
              !holder->getAttrOfType<DictionaryAttr>(kAIE4EntryModesAttr))
            holders.push_back(nested);
        }
        return WalkResult::advance();
      });
      if (clobber)
        for (Operation *holder : holders)
          assumedClobbers.try_emplace(holder, clobber);
    });
  }

  module.walk([&](Operation *op) {
    std::optional<int32_t> needRnd = getAIE4StatedRnd(op);
    std::optional<int32_t> needSat = getAIE4StatedSat(op);
    if (!needRnd && !needSat)
      return;

    auto func = op->getParentOfType<FunctionOpInterface>();
    DictionaryAttr entry =
        func ? func->getAttrOfType<DictionaryAttr>(kAIE4EntryModesAttr)
             : DictionaryAttr();
    if (!entry && !func) {
      op->emitOpError("states a mode, but is not in a function; lower AIE "
                      "cores with aie-standard-lowering first");
      ok = false;
      return;
    }
    if (!entry && !haveAssumed) {
      auto diag = op->emitOpError("needs ");
      if (needRnd)
        diag << describeAIE4Rnd(*needRnd);
      if (needRnd && needSat)
        diag << " and ";
      if (needSat)
        diag << describeAIE4Sat(*needSat);
      diag << " at entry to '@" << SymbolTable::getSymbolName(func).getValue()
           << "', which is not reached from an AIE4 core (no "
           << kAIE4EntryModesAttr << "); pass aie4-assume-modes=";
      if (needRnd)
        diag << "rnd:" << *needRnd;
      if (needRnd && needSat)
        diag << ",";
      if (needSat)
        diag << "sat:" << *needSat;
      diag << " to convert-aievec-to-llvm to state the caller's modes";
      ok = false;
      return;
    }

    // The attribute, where present, takes precedence over the option.
    auto check = [&](StringRef key, StringRef reg, int32_t need,
                     std::optional<int32_t> optionValue,
                     std::string (*describe)(int32_t)) {
      std::optional<int32_t> have;
      if (entry) {
        if (auto v = entry.getAs<IntegerAttr>(key))
          have = v.getInt();
      } else {
        have = optionValue;
      }
      if (have && *have == need)
        return;
      auto diag = op->emitOpError("needs ") << describe(need) << ", but ";
      if (entry) {
        diag << "the entry modes of '@"
             << SymbolTable::getSymbolName(func).getValue() << "' ";
        if (have)
          diag << "give " << describe(*have);
        else
          diag << "do not fix " << reg;
      } else {
        diag << "aie4-assume-modes ";
        if (have)
          diag << "gives " << describe(*have);
        else
          diag << "does not set " << reg;
      }
      ok = false;
    };
    if (needRnd)
      check("rnd", "crRnd", *needRnd, assumed.rnd, describeAIE4Rnd);
    if (needSat)
      check("sat", "crSat", *needSat, assumed.sat, describeAIE4Sat);

    if (Operation *clobber = assumedClobbers.lookup(op)) {
      auto diag = op->emitOpError(
          "relies on aie4-assume-modes at function entry, but a function "
          "that reaches it may change crRnd or crSat first");
      diag.attachNote(clobber->getLoc()) << "may write crRnd or crSat";
      ok = false;
    }
  });

  // A function entered with crRnd != 12 must not reach an op that needs
  // round to nearest even, nor one entered with crSat = 3 a signed float ->
  // int conversion.
  module.walk([&](FunctionOpInterface root) {
    if (root.isExternal())
      return;
    auto entry = root->getAttrOfType<DictionaryAttr>(kAIE4EntryModesAttr);
    std::optional<int32_t> rnd = assumed.rnd;
    std::optional<int32_t> sat = assumed.sat;
    if (entry) {
      rnd.reset();
      sat.reset();
      if (auto v = entry.getAs<IntegerAttr>("rnd"))
        rnd = v.getInt();
      if (auto v = entry.getAs<IntegerAttr>("sat"))
        sat = v.getInt();
    }
    // Unknown modes are the core-entry defaults, which need no check.
    int32_t haveRnd = rnd.value_or(kAIE4DefaultRnd);
    int32_t haveSat = sat.value_or(kAIE4DefaultSat);
    bool checkRnd = haveRnd != kAIE4DefaultRnd;
    bool checkSat =
        haveSat == static_cast<int32_t>(AIE4SaturationMode::Symmetric);
    if (!checkRnd && !checkSat)
      return;
    Operation *reader = nullptr;
    Operation *floatToInt = nullptr;
    walkAIE4ModesAndCallees(root, [&](Operation *op) {
      if (checkRnd && !reader && isGenericAIE4RndReader(op))
        reader = op;
      if (checkSat && !floatToInt && isSignedAIE4FloatToInt(op))
        floatToInt = op;
      return (checkRnd && !reader) || (checkSat && !floatToInt)
                 ? WalkResult::advance()
                 : WalkResult::interrupt();
    });
    StringRef source =
        entry ? " (its aie4.entry_modes)" : " (aie4-assume-modes)";
    if (reader) {
      auto diag =
          root->emitOpError("is entered with ")
          << describeAIE4Rnd(haveRnd) << source
          << ", but holds an op that rounds to nearest even (crRnd = 12)";
      diag.attachNote(reader->getLoc()) << "needs crRnd = 12";
      ok = false;
    }
    if (floatToInt) {
      auto diag = root->emitOpError("is entered with ")
                  << describeAIE4Sat(haveSat) << source
                  << ", but holds a signed float -> int conversion, which "
                     "would then clip -2^31";
      diag.attachNote(floatToInt->getLoc()) << "needs crSat bit 1 clear";
      ok = false;
    }
  });
  return success(ok);
}

} // namespace xilinx::aievec
