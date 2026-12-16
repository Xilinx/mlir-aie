//===- AIEVecToLLVMAIE4.cpp - AIEVec to LLVM conversion for AIE4 ----------===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// AIE4 AIEVec -> XLLVM conversion patterns.
//===----------------------------------------------------------------------===//

#include "aie/Conversion/AIEVecToLLVM/AIEVecToLLVM.h"
#include "aie/Dialect/AIEVec/IR/AIEVecOps.h"
#include "aie/Dialect/XLLVM/XLLVMDialect.h"

#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"

#include "llvm/ADT/Sequence.h"

#include <array>
#include <optional>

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

struct AIE4GetCtrlRegOpConversion
    : ConvertOpToLLVMPattern<aievec::AIE4GetCtrlRegOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(aievec::AIE4GetCtrlRegOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<xllvm::GetCtrlRegAIE4IntrOp>(
        op, rewriter.getI32Type(), static_cast<int32_t>(op.getReg()));
    return success();
  }
};

struct AIE4SetCtrlRegOpConversion
    : ConvertOpToLLVMPattern<aievec::AIE4SetCtrlRegOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(aievec::AIE4SetCtrlRegOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<xllvm::SetCtrlRegAIE4IntrOp>(
        op, adaptor.getValue(), static_cast<int32_t>(op.getReg()));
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
// by the current crRnd, also for a truncf that names a mode (see
// convert-aievec-to-llvm), and always flushes subnormals (see
// aie4-flush-subnormals); NaN payloads are implementation-defined.
struct AIE4TruncFBF16Conversion : ConvertOpToLLVMPattern<arith::TruncFOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  static bool matches(arith::TruncFOp op) {
    auto srcTy = dyn_cast<VectorType>(op.getIn().getType());
    auto dstTy = dyn_cast<VectorType>(op.getType());
    return srcTy && dstTy && !srcTy.isScalable() && srcTy.getRank() == 1 &&
           srcTy.getShape()[0] == 32 && srcTy.getElementType().isF32() &&
           dstTy.getElementType().isBF16();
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

// f32 and vector<32xf32>, the shapes of the f32 add and subtract intrinsics.
bool isAIE4AddSubFloatType(Type type) {
  if (type.isF32())
    return true;
  auto vecTy = dyn_cast<VectorType>(type);
  return vecTy && !vecTy.isScalable() && vecTy.getRank() == 1 &&
         vecTy.getNumElements() == 32 && vecTy.getElementType().isF32();
}

// An f32 addf or subf that names a rounding mode (see convert-aievec-to-llvm),
// and aievec.aie4.add_f32 and sub_f32, use the intrinsics, which round by the
// current crVecRnd (see aievec.aie4.set_ctrl_reg for why not a generic fadd).
template <typename OpTy, typename VectorIntrOpTy, typename ScalarIntrOpTy>
struct AIE4AddSubF32Conversion : ConvertOpToLLVMPattern<OpTy> {
  using ConvertOpToLLVMPattern<OpTy>::ConvertOpToLLVMPattern;
  using OpAdaptor = typename OpTy::Adaptor;

  static bool matches(OpTy op) {
    if constexpr (std::is_same_v<OpTy, arith::AddFOp> ||
                  std::is_same_v<OpTy, arith::SubFOp>)
      return op.getRoundingmodeAttr() && isAIE4AddSubFloatType(op.getType());
    return true;
  }

  LogicalResult
  matchAndRewrite(OpTy op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!matches(op))
      return failure();
    if (isa<VectorType>(op.getType()))
      rewriter.replaceOpWithNewOp<VectorIntrOpTy>(
          op, op.getType(), adaptor.getLhs(), adaptor.getRhs());
    else
      rewriter.replaceOpWithNewOp<ScalarIntrOpTy>(
          op, op.getType(), adaptor.getLhs(), adaptor.getRhs());
    return success();
  }
};

using AIE4NamedAddFConversion =
    AIE4AddSubF32Conversion<arith::AddFOp, xllvm::VAdd32fAIE4IntrOp,
                            xllvm::AddFp32AIE4IntrOp>;
using AIE4NamedSubFConversion =
    AIE4AddSubF32Conversion<arith::SubFOp, xllvm::VSub32fAIE4IntrOp,
                            xllvm::SubFp32AIE4IntrOp>;
using AIE4AddF32OpConversion =
    AIE4AddSubF32Conversion<aievec::AIE4AddF32Op, xllvm::VAdd32fAIE4IntrOp,
                            xllvm::AddFp32AIE4IntrOp>;
using AIE4SubF32OpConversion =
    AIE4AddSubF32Conversion<aievec::AIE4SubF32Op, xllvm::VSub32fAIE4IntrOp,
                            xllvm::SubFp32AIE4IntrOp>;

// A scalar f32 -> bf16/f16 truncf that names a rounding mode, whose
// constrained fptrunc Peano cannot select: lane 0 of the 64-lane narrowing,
// which rounds by the current crRnd. The pad is 1.0, which raises no flag,
// and grows 16 -> 32 -> 64 lanes: Peano moves a direct pad to 64 lane by
// lane, and llc crashes on the 16- and 32-lane narrowing of two results
// stored side by side.
struct AIE4NamedScalarTruncFConversion
    : ConvertOpToLLVMPattern<arith::TruncFOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  static bool matches(arith::TruncFOp op) {
    Type resultTy = op.getType();
    return op.getRoundingmodeAttr() && op.getIn().getType().isF32() &&
           (resultTy.isBF16() || resultTy.isF16());
  }

  LogicalResult
  matchAndRewrite(arith::TruncFOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!matches(op))
      return failure();
    Location loc = op.getLoc();
    Type f32Ty = rewriter.getF32Type();
    auto ones = [&](int64_t lanes) -> Value {
      return arith::ConstantOp::create(
          rewriter, loc,
          DenseElementsAttr::get(VectorType::get({lanes}, f32Ty),
                                 rewriter.getF32FloatAttr(1.0f)));
    };
    Value lanes = vector::InsertOp::create(rewriter, loc, adaptor.getIn(),
                                           ones(16), ArrayRef<int64_t>{0});
    for (int64_t n = 16; n < 64; n *= 2)
      lanes = vector::ShuffleOp::create(
          rewriter, loc, lanes, ones(n),
          llvm::to_vector(llvm::seq<int64_t>(0, 2 * n)));
    auto narrowTy = VectorType::get({64}, op.getType());
    Value narrowed;
    if (op.getType().isBF16())
      narrowed = xllvm::V64AccFloatToV64Bfloat16AIE4IntrOp::create(
          rewriter, loc, narrowTy, lanes);
    else
      narrowed = xllvm::V64AccFloatToV64Float16AIE4IntrOp::create(
          rewriter, loc, narrowTy, lanes);
    rewriter.replaceOpWithNewOp<vector::ExtractOp>(op, narrowed,
                                                   ArrayRef<int64_t>{0});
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
  patterns.add<AIE4SRSOpConversion, AIE4TruncFBF16Conversion,
               AIE4NamedScalarTruncFConversion, AIE4NamedAddFConversion,
               AIE4NamedSubFConversion, AIE4AddF32OpConversion,
               AIE4SubF32OpConversion, AIE4GetCtrlRegOpConversion,
               AIE4SetCtrlRegOpConversion>(converter);
}

void configureAIEVecToLLVMAIE4Legalizations(ConversionTarget &target) {
  target.addDynamicallyLegalOp<arith::TruncFOp>([](arith::TruncFOp op) {
    return !AIE4TruncFBF16Conversion::matches(op) &&
           !AIE4NamedScalarTruncFConversion::matches(op);
  });
  target.addDynamicallyLegalOp<arith::AddFOp>(
      [](arith::AddFOp op) { return !AIE4NamedAddFConversion::matches(op); });
  target.addDynamicallyLegalOp<arith::SubFOp>(
      [](arith::SubFOp op) { return !AIE4NamedSubFConversion::matches(op); });
}

namespace {

// Track mode values for diagnostics within a function. At entry all modes
// are unknown. A constant that fits the register establishes its value via
// AIEVec, XLLVM or llvm.aie4.set.ctrl.reg (including core-entry writes).
// A dynamic value invalidates that register. An unknown register, inline
// assembly or a non-intrinsic call invalidates all modes.
class AIE4KnownModes {
public:
  std::optional<int32_t> get(AIE4ModeRegister reg) const {
    return values[index(reg)];
  }
  void set(AIE4ModeRegister reg, std::optional<int32_t> value) {
    values[index(reg)] = value;
  }
  void forgetAll() { values.fill(std::nullopt); }

  // Keeps the values `other` agrees on; returns whether any was dropped.
  bool meet(const AIE4KnownModes &other) {
    bool changed = false;
    for (auto [mine, theirs] : llvm::zip_equal(values, other.values)) {
      if (mine && mine != theirs) {
        mine = std::nullopt;
        changed = true;
      }
    }
    return changed;
  }

private:
  static size_t index(AIE4ModeRegister reg) {
    switch (reg) {
    case AIE4ModeRegister::crVecSat:
      return 0;
    case AIE4ModeRegister::crVecRnd:
      return 1;
    case AIE4ModeRegister::crFPConvSat:
      return 2;
    case AIE4ModeRegister::crSat:
      return 3;
    case AIE4ModeRegister::crRnd:
      return 4;
    case AIE4ModeRegister::crFPOrder:
      return 5;
    }
    llvm_unreachable("unknown AIE4 mode register");
  }

  std::array<std::optional<int32_t>, 6> values;
};

// A write of `reg` (every mode register if none) with `value`, if known.
struct AIE4ModeWrite {
  std::optional<AIE4ModeRegister> reg;
  std::optional<int32_t> value;
};

// The value of a constant i32; another type cannot be decoded.
std::optional<int32_t> getConstantI32(Value v) {
  APInt value;
  if (!v.getType().isInteger(32) || !matchPattern(v, m_ConstantInt(&value)))
    return std::nullopt;
  return static_cast<int32_t>(value.getSExtValue());
}

unsigned getAIE4ModeRegisterWidth(AIE4ModeRegister reg) {
  switch (reg) {
  case AIE4ModeRegister::crVecSat:
  case AIE4ModeRegister::crFPConvSat:
  case AIE4ModeRegister::crSat:
    return 2;
  case AIE4ModeRegister::crVecRnd:
    return 4;
  case AIE4ModeRegister::crRnd:
    return 5;
  case AIE4ModeRegister::crFPOrder:
    return 1;
  }
  llvm_unreachable("unknown AIE4 mode register");
}

// A write of `value` to `reg`; a value that does not fit the register leaves
// it unknown.
AIE4ModeWrite makeAIE4ModeWrite(AIE4ModeRegister reg, Value value) {
  std::optional<int32_t> known = getConstantI32(value);
  if (known && (*known < 0 || *known >= (1 << getAIE4ModeRegisterWidth(reg))))
    known = std::nullopt;
  return AIE4ModeWrite{reg, known};
}

// A write by llvm.aie4.set.ctrl.reg(`args`), if it may write a mode register.
std::optional<AIE4ModeWrite> getAIE4CtrlRegWrite(ValueRange args) {
  std::optional<int32_t> regId;
  if (args.size() == 2)
    regId = getConstantI32(args[0]);
  if (!regId)
    return AIE4ModeWrite{};
  std::optional<AIE4ModeRegister> reg =
      symbolizeAIE4ModeRegister(static_cast<uint32_t>(*regId));
  if (!reg)
    return std::nullopt;
  return makeAIE4ModeWrite(*reg, args[1]);
}

// What `op` writes of the mode registers. A call writes all of them, but an
// LLVM intrinsic writes only what llvm.aie4.set.ctrl.reg names.
std::optional<AIE4ModeWrite> getAIE4ModeWrite(Operation *op) {
  if (auto set = dyn_cast<AIE4SetCtrlRegOp>(op))
    return makeAIE4ModeWrite(set.getReg(), set.getValue());
  if (auto set = dyn_cast<xllvm::SetCtrlRegAIE4IntrOp>(op)) {
    std::optional<AIE4ModeRegister> reg =
        symbolizeAIE4ModeRegister(set.getReg());
    if (!reg)
      return std::nullopt;
    return makeAIE4ModeWrite(*reg, set.getValue());
  }
  if (isa<LLVM::InlineAsmOp>(op))
    return AIE4ModeWrite{};
  StringRef callee;
  ValueRange args;
  if (auto call = dyn_cast<LLVM::CallIntrinsicOp>(op)) {
    callee = call.getIntrin();
    args = call.getArgs();
  } else if (auto call = dyn_cast<CallOpInterface>(op)) {
    auto symbol = dyn_cast<SymbolRefAttr>(call.getCallableForCallee());
    if (!symbol)
      return AIE4ModeWrite{};
    callee = symbol.getLeafReference().getValue();
    args = call.getArgOperands();
  } else {
    return std::nullopt;
  }
  if (callee == "llvm.aie4.set.ctrl.reg")
    return getAIE4CtrlRegWrite(args);
  if (callee.starts_with("llvm."))
    return std::nullopt;
  return AIE4ModeWrite{};
}

// The mode register an arith op that names a rounding mode reads instead,
// if it lowers to an intrinsic that rounds by one (see
// convert-aievec-to-llvm).
std::optional<AIE4ModeRegister> getAIE4NamedRoundingReader(Operation *op) {
  if (auto trunc = dyn_cast<arith::TruncFOp>(op))
    if ((trunc.getRoundingmodeAttr() &&
         AIE4TruncFBF16Conversion::matches(trunc)) ||
        AIE4NamedScalarTruncFConversion::matches(trunc))
      return AIE4ModeRegister::crRnd;
  if (auto add = dyn_cast<arith::AddFOp>(op))
    if (AIE4NamedAddFConversion::matches(add))
      return AIE4ModeRegister::crVecRnd;
  if (auto sub = dyn_cast<arith::SubFOp>(op))
    if (AIE4NamedSubFConversion::matches(sub))
      return AIE4ModeRegister::crVecRnd;
  return std::nullopt;
}

AIE4RoundingMode getAIE4Rounding(arith::RoundingMode mode) {
  switch (mode) {
  case arith::RoundingMode::downward:
    return AIE4RoundingMode::Floor;
  case arith::RoundingMode::upward:
    return AIE4RoundingMode::Ceil;
  case arith::RoundingMode::toward_zero:
    return AIE4RoundingMode::SymFloor;
  case arith::RoundingMode::to_nearest_away:
    return AIE4RoundingMode::SymInf;
  case arith::RoundingMode::to_nearest_even:
    return AIE4RoundingMode::ConvEven;
  }
  llvm_unreachable("unknown arith::RoundingMode");
}

std::string describeAIE4Rounding(int32_t value) {
  std::string text = std::to_string(value);
  if (std::optional<AIE4RoundingMode> mode =
          symbolizeAIE4RoundingMode(static_cast<uint32_t>(value)))
    text += (" (" + stringifyAIE4RoundingMode(*mode) + ")").str();
  return text;
}

void warnIfAIE4ModeDiffers(Operation *op, const AIE4KnownModes &modes) {
  std::optional<AIE4ModeRegister> reg = getAIE4NamedRoundingReader(op);
  if (!reg)
    return;
  std::optional<int32_t> current = modes.get(*reg);
  arith::RoundingMode named = cast<arith::ArithRoundingModeInterface>(op)
                                  .getRoundingModeAttr()
                                  .getValue();
  auto wanted = static_cast<int32_t>(getAIE4Rounding(named));
  if (!current || *current == wanted)
    return;
  StringRef regName = stringifyAIE4ModeRegister(*reg);
  op->emitWarning() << "names rounding mode "
                    << arith::stringifyRoundingMode(named) << ", but rounds by "
                    << regName << ", which is "
                    << describeAIE4Rounding(*current) << " here; to round "
                    << arith::stringifyRoundingMode(named) << ", set "
                    << regName << " to " << describeAIE4Rounding(wanted)
                    << " around it (see aievec.aie4.set_ctrl_reg)";
}

void applyAIE4ModeWrite(const AIE4ModeWrite &write, AIE4KnownModes &modes) {
  if (write.reg)
    modes.set(*write.reg, write.value);
  else
    modes.forgetAll();
}

// The modes after `op`. An op with regions loses the modes that anything in
// them may write.
void transferAIE4Modes(Operation &op, AIE4KnownModes &modes) {
  if (std::optional<AIE4ModeWrite> write = getAIE4ModeWrite(&op)) {
    applyAIE4ModeWrite(*write, modes);
    return;
  }
  if (op.getNumRegions() == 0 || op.hasTrait<OpTrait::IsIsolatedFromAbove>())
    return;
  op.walk([&](Operation *nested) {
    if (nested == &op)
      return;
    if (std::optional<AIE4ModeWrite> write = getAIE4ModeWrite(nested))
      applyAIE4ModeWrite(AIE4ModeWrite{write->reg, std::nullopt}, modes);
  });
}

// Warns about the ops in `region` whose known mode differs from the one they
// name, from the modes known on entry. Blocks merge the modes their
// predecessors agree on; a nested region starts with the modes nothing in
// its op writes.
void checkAIE4NamedModes(Region &region, const AIE4KnownModes &entry) {
  if (region.empty())
    return;
  DenseMap<Block *, AIE4KnownModes> blockEntry;
  blockEntry[&region.front()] = entry;
  SmallVector<Block *> worklist{&region.front()};
  while (!worklist.empty()) {
    Block *block = worklist.pop_back_val();
    AIE4KnownModes modes = blockEntry[block];
    for (Operation &op : *block)
      transferAIE4Modes(op, modes);
    for (Block *succ : block->getSuccessors()) {
      auto [it, inserted] = blockEntry.try_emplace(succ, modes);
      if (inserted || it->second.meet(modes))
        worklist.push_back(succ);
    }
  }
  for (Block &block : region) {
    AIE4KnownModes modes;
    if (auto it = blockEntry.find(&block); it != blockEntry.end())
      modes = it->second;
    for (Operation &op : block) {
      warnIfAIE4ModeDiffers(&op, modes);
      transferAIE4Modes(op, modes);
      if (!op.hasTrait<OpTrait::IsIsolatedFromAbove>())
        for (Region &nested : op.getRegions())
          checkAIE4NamedModes(nested, modes);
    }
  }
}

} // namespace

void warnAIE4NamedRoundingModes(ModuleOp module) {
  module.walk([](FunctionOpInterface fn) {
    if (!fn.isExternal())
      checkAIE4NamedModes(fn.getFunctionBody(), AIE4KnownModes());
  });
}

} // namespace xilinx::aievec
