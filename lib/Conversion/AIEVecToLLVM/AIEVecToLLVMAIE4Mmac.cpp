//===- AIEVecToLLVMAIE4Mmac.cpp - AIE4 MMAC lowering ------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Expand matmul and matrix regions into flat matrix-state ops, then lower to
// XLLVM.
//===----------------------------------------------------------------------===//

#include "../PassDetail.h"

#include "aie/Conversion/AIEVecToLLVM/AIEVecToLLVM.h"
#include "aie/Dialect/AIEVec/IR/AIEVecOps.h"
#include "aie/Dialect/XLLVM/XLLVMDialect.h"

#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/SmallPtrSet.h"

#include <numeric>

namespace xilinx {
using namespace mlir; // For dialect names in generated getDependentDialects
#define GEN_PASS_DEF_AIEVECAIE4EXPANDMATMUL
#define GEN_PASS_DEF_AIEVECAIE4EXPANDMATRIXREGION
#include "aie/Conversion/Passes.h.inc"
} // namespace xilinx

using namespace mlir;

namespace xilinx::aievec {

namespace {

struct MmacFormatInfo {
  Type elementType;
  int64_t k;
  unsigned elementBits;
};

MmacFormatInfo getInfo(MLIRContext *ctx, AIE4MatrixFormat format) {
  Builder b(ctx);
  switch (format) {
  case AIE4MatrixFormat::Bf16:
    return {b.getBF16Type(), 32, 16};
  case AIE4MatrixFormat::Int8:
    return {b.getIntegerType(8), 64, 8};
  case AIE4MatrixFormat::Int4:
    return {b.getIntegerType(4), 128, 4};
  case AIE4MatrixFormat::Fp8:
    return {Float8E4M3FNType::get(ctx), 64, 8};
  }
  llvm_unreachable("unknown AIE4 matrix format");
}

constexpr int64_t kColumns = 64;
constexpr int64_t kStagingChunkBits = 1024;
constexpr int64_t kColumnBits = 512;

/// Number of 1024-bit staging inserts that fill one dense B tile.
int64_t getStagingChunkCount(const MmacFormatInfo &info) {
  return kColumns * info.k * info.elementBits / kStagingChunkBits;
}

/// Pack an A row or B column for the intrinsic. On this little-endian
/// target, int4 element 2j occupies the low nibble of byte j; fp8 retains
/// its bit pattern. bf16 and i8 already have the required types.
Value toRegisterImage(OpBuilder &b, Location loc, Value v) {
  auto type = cast<VectorType>(v.getType());
  Type elementType = type.getElementType();
  if (elementType.isBF16() || elementType.isSignlessInteger(8))
    return v;
  auto i8Type = VectorType::get(
      {type.getNumElements() * elementType.getIntOrFloatBitWidth() / 8},
      b.getIntegerType(8));
  return vector::BitCastOp::create(b, loc, i8Type, v);
}

/// Write one 1024-bit staging chunk. `image` is vector<64xbf16> for bf16 and
/// vector<128xi8> otherwise; integer formats set crIntMMode from rhsSigned.
void emitInsertStaging(OpBuilder &b, Location loc, AIE4MatrixFormat format,
                       std::optional<bool> rhsSigned, Value image, Value slot) {
  switch (format) {
  case AIE4MatrixFormat::Bf16:
    xllvm::InsertStagingBf16I1024AIE4IntrOp::create(b, loc, image, slot);
    break;
  case AIE4MatrixFormat::Fp8:
    xllvm::InsertStagingFp8I1024AIE4IntrOp::create(b, loc, image, slot);
    break;
  case AIE4MatrixFormat::Int8:
    xllvm::InsertStagingIntI1024AIE4IntrOp::create(
        b, loc, image, slot,
        *rhsSigned ? xllvm::AIE4IntMMode::Int8 : xllvm::AIE4IntMMode::UInt8);
    break;
  case AIE4MatrixFormat::Int4:
    xllvm::InsertStagingIntI1024AIE4IntrOp::create(
        b, loc, image, slot,
        *rhsSigned ? xllvm::AIE4IntMMode::Int4 : xllvm::AIE4IntMMode::UInt4);
    break;
  }
}

void emitCommit(OpBuilder &b, Location loc, AIE4MatrixFormat format) {
  switch (format) {
  case AIE4MatrixFormat::Bf16:
  case AIE4MatrixFormat::Int8:
    xllvm::StagingToMatrixI32768AIE4IntrOp::create(b, loc);
    break;
  case AIE4MatrixFormat::Int4:
    xllvm::StagingToMatrixI4I32768AIE4IntrOp::create(b, loc);
    break;
  case AIE4MatrixFormat::Fp8:
    xllvm::StagingToMatrixFP32768AIE4IntrOp::create(b, loc);
    break;
  }
}

xllvm::AIE4OperandSign toSign(std::optional<bool> isSigned) {
  return isSigned.value_or(false) ? xllvm::AIE4OperandSign::Signed
                                  : xllvm::AIE4OperandSign::Unsigned;
}

xllvm::AIE4MmacIntPrecision getIntPrecision(AIE4MatrixFormat format) {
  return format == AIE4MatrixFormat::Int8 ? xllvm::AIE4MmacIntPrecision::Int8x8
                                          : xllvm::AIE4MmacIntPrecision::Int4x4;
}

/// The static-conf row MMAC. With zeroAcc the hardware ignores `acc`, which
/// may be null; the intrinsic still takes an accumulator, so pass poison.
Value emitStaticMmac(OpBuilder &b, Location loc, AIE4MatrixFormat format,
                     Type resultType, Value lhsImage, Value acc, bool zeroAcc,
                     std::optional<bool> lhsSigned,
                     std::optional<bool> rhsSigned) {
  if (zeroAcc)
    acc = LLVM::PoisonOp::create(b, loc, resultType).getResult();
  switch (format) {
  case AIE4MatrixFormat::Bf16:
    return xllvm::MmacBf16I512Acc2048AIE4IntrOp::create(b, loc, resultType, acc,
                                                        lhsImage, zeroAcc);
  case AIE4MatrixFormat::Fp8:
    return xllvm::MmacFp8I512Acc2048AIE4IntrOp::create(
        b, loc, resultType, acc, lhsImage, zeroAcc,
        xllvm::AIE4MmacFp8EMode::All);
  case AIE4MatrixFormat::Int8:
  case AIE4MatrixFormat::Int4:
    return xllvm::MmacI512Acc2048AIE4IntrOp::create(
        b, loc, resultType, acc, lhsImage, zeroAcc, getIntPrecision(format),
        toSign(lhsSigned), toSign(rhsSigned));
  }
  llvm_unreachable("unknown AIE4 matrix format");
}

std::optional<bool> getOptionalBool(BoolAttr attr) {
  if (attr)
    return attr.getValue();
  return std::nullopt;
}

} // namespace

static void expandMatMul(RewriterBase &rewriter, AIE4MatMulOp op) {
  rewriter.setInsertionPoint(op);
  AIE4MatrixRegionOp region = buildAIE4MatMulRegion(
      rewriter, op.getLoc(), op.getLhs(), op.getRhs(), op.getAcc(),
      op.getLhsSignedAttr(), op.getRhsSignedAttr());
  rewriter.replaceOp(op, region.getResults());
}

/// A pure matmul may have moved between flat staging and its MMACs, so it
/// must not share a scope with flat matrix-state code.
static LogicalResult checkNoFlatMatrixState(AIE4MatMulOp op) {
  if (!hasAIE4FlatMatrixState(op))
    return success();
  InFlightDiagnostic d = op->emitOpError(
      "stages and commits its own B tile, which would replace the active "
      "matrix used by flat staging, commit or mmac_active operations in the "
      "same scope; use aievec.aie4.matrix_region there");
  if (Operation *scope = getAIE4ExecutionScope(op))
    if (Operation *call = findAIE4FlatMatrixStateCall(scope))
      d.attachNote(call->getLoc())
          << "call to a function that uses flat matrix state";
  return d;
}

LogicalResult expandAIE4MatMulOps(Operation *root) {
  SmallVector<AIE4MatMulOp> ops;
  root->walk([&](AIE4MatMulOp op) { ops.push_back(op); });
  // Check every op before expanding any, so that the expansion's own staging
  // is not mistaken for flat code.
  for (AIE4MatMulOp op : ops)
    if (failed(checkNoFlatMatrixState(op)))
      return failure();
  IRRewriter rewriter(root->getContext());
  for (AIE4MatMulOp op : ops) {
    // The matrix_region verifier rejects a matmul in a region body.
    if (op->getParentOfType<AIE4MatrixRegionOp>())
      llvm::reportFatalInternalError(
          "aievec.aie4.matmul inside a matrix region");
    int64_t m = cast<VectorType>(op.getLhs().getType()).getDimSize(0);
    if (m > kAIE4MatMulMaxRows)
      return op.emitOpError("has ")
             << m << " rows; lowering supports at most " << kAIE4MatMulMaxRows
             << " (one live accumulator register per row); tile M";
    expandMatMul(rewriter, op);
  }
  return success();
}

/// True if `fromElements` builds B (K x N) from whole column vectors: B[k][n]
/// is element k of one vector.to_elements per column n. Canonicalization
/// produces this from per-column loads; the staging transpose then folds.
static bool isBuiltFromColumns(vector::FromElementsOp fromElements) {
  auto type = cast<VectorType>(fromElements.getType());
  if (type.getRank() != 2)
    return false;
  int64_t k = type.getDimSize(0), n = type.getDimSize(1);
  OperandRange elements = fromElements.getElements();
  for (int64_t col = 0; col < n; ++col) {
    auto column = elements[col].getDefiningOp<vector::ToElementsOp>();
    if (!column || column.getNumResults() != static_cast<unsigned>(k))
      return false;
    for (int64_t row = 0; row < k; ++row)
      if (elements[row * n + col] != column.getResult(row))
        return false;
  }
  return true;
}

/// True if the staging transpose of `rhs` will fold: B is column-major, built
/// from column vectors, or a splat.
static bool isCheapToStage(Value rhs) {
  Operation *def = rhs.getDefiningOp();
  if (auto transpose = dyn_cast_or_null<vector::TransposeOp>(def))
    return transpose.getPermutation() == ArrayRef<int64_t>{1, 0};
  if (auto fromElements = dyn_cast_or_null<vector::FromElementsOp>(def))
    return isBuiltFromColumns(fromElements);
  if (auto broadcast = dyn_cast_or_null<vector::BroadcastOp>(def))
    return !isa<VectorType>(broadcast.getSourceType());
  if (auto constant = dyn_cast_or_null<arith::ConstantOp>(def))
    if (auto dense = dyn_cast<DenseElementsAttr>(constant.getValue()))
      return dense.isSplat();
  return false;
}

/// The two-input zip shuffle modes for `elementBits`-bit lanes, if any.
static std::optional<std::pair<AIE4ShuffleMode, AIE4ShuffleMode>>
getZipModes(unsigned elementBits) {
  if (elementBits == 16)
    return std::make_pair(AIE4ShuffleMode::T16_2X32_LO,
                          AIE4ShuffleMode::T16_2X32_HI);
  if (elementBits == 8)
    return std::make_pair(AIE4ShuffleMode::T8_2X64_LO,
                          AIE4ShuffleMode::T8_2X64_HI);
  return std::nullopt;
}

/// The columns of a row-major B (K x 64), as register images, transposed in
/// registers. Each 512-bit block of the K rows is a K x K square: K a power
/// of two, log2(K) rounds of zips transpose it, each round pairing row i with
/// row i + K/2 and keeping the low half of the zip as row 2i and the high
/// half as row 2i + 1.
static SmallVector<Value> transposeByZips(OpBuilder &b, Location loc, Value rhs,
                                          const MmacFormatInfo &info,
                                          AIE4ShuffleMode zipLo,
                                          AIE4ShuffleMode zipHi) {
  int64_t k = info.k;
  int64_t blocks = kColumns / k;
  SmallVector<Value> rowImages;
  for (int64_t row = 0; row < k; ++row)
    rowImages.push_back(
        toRegisterImage(b, loc, vector::ExtractOp::create(b, loc, rhs, row)));

  SmallVector<Value> columns;
  for (int64_t block = 0; block < blocks; ++block) {
    SmallVector<Value> rows;
    for (Value image : rowImages)
      rows.push_back(blocks == 1 ? image
                                 : vector::ExtractStridedSliceOp::create(
                                       b, loc, image, block * k, k, 1));
    for (int64_t step = 1; step < k; step *= 2) {
      SmallVector<Value> next(k);
      for (int64_t i = 0; i < k / 2; ++i) {
        Type type = rows[i].getType();
        next[2 * i] = AIE4ShuffleOp::create(b, loc, type, rows[i],
                                            rows[i + k / 2], zipLo);
        next[2 * i + 1] = AIE4ShuffleOp::create(b, loc, type, rows[i],
                                                rows[i + k / 2], zipHi);
      }
      rows = std::move(next);
    }
    columns.append(rows.begin(), rows.end());
  }
  return columns;
}

/// Stage B (K x 64) two 512-bit columns per insert, then commit the tile.
/// A column-major B, given as the transpose of its columns, is read column by
/// column; a row-major one of 8- or 16-bit elements is transposed by zips.
static void emitRegionStaging(OpBuilder &b, Location loc,
                              AIE4MatrixFormat format, BoolAttr rhsSigned,
                              Value rhs) {
  MmacFormatInfo info = getInfo(b.getContext(), format);
  if (info.k * info.elementBits != kColumnBits)
    llvm::reportFatalInternalError(
        "a B column must be one 512-bit half of a staging chunk");

  SmallVector<Value> zipped;
  Value columns;
  auto zipModes = getZipModes(info.elementBits);
  if (!isCheapToStage(rhs) && zipModes)
    zipped =
        transposeByZips(b, loc, rhs, info, zipModes->first, zipModes->second);
  else
    columns = vector::TransposeOp::create(b, loc, rhs, {1, 0});
  auto column = [&](int64_t c) -> Value {
    if (!zipped.empty())
      return zipped[c];
    return toRegisterImage(b, loc,
                           vector::ExtractOp::create(b, loc, columns, c));
  };

  int64_t chunkCount = getStagingChunkCount(info);
  int64_t columnsPerChunk = kStagingChunkBits / kColumnBits;
  for (int64_t i = 0; i < chunkCount; ++i) {
    // Column 2i fills bits 511:0 and column 2i+1 bits 1023:512.
    Value lo = column(columnsPerChunk * i);
    Value hi = column(columnsPerChunk * i + 1);
    int64_t halfLanes = cast<VectorType>(lo.getType()).getNumElements();
    SmallVector<int64_t> concat(2 * halfLanes);
    std::iota(concat.begin(), concat.end(), 0);
    Value chunk = vector::ShuffleOp::create(b, loc, lo, hi, concat);
    Value slot = arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(i));
    AIE4StageOp::create(b, loc, chunk, slot, format, rhsSigned);
  }
  AIE4CommitOp::create(b, loc, format, rhsSigned);
}

static void expandMatrixRegion(RewriterBase &rewriter,
                               AIE4MatrixRegionOp region) {
  MmacFormatInfo info = getInfo(rewriter.getContext(), region.getFormat());
  if (!isCheapToStage(region.getRhs()) && !getZipModes(info.elementBits))
    region.emitWarning("B tile is not produced by a vector.transpose [1, 0] "
                       "of a column-major tile; staging transposes it element "
                       "by element. Supply B column-major so the transpose "
                       "cancels");
  rewriter.setInsertionPoint(region);
  emitRegionStaging(rewriter, region.getLoc(), region.getFormat(),
                    region.getRhsSignedAttr(), region.getRhs());

  // Row MMACs read the matrix just committed. The region verifier rejects
  // isolated ops, so every row MMAC in the body is in this region's scope.
  Block &body = region.getBody().front();
  SmallVector<AIE4MmacOp> mmacs;
  body.walk([&](AIE4MmacOp mmac) { mmacs.push_back(mmac); });
  for (AIE4MmacOp mmac : mmacs) {
    rewriter.setInsertionPoint(mmac);
    auto active = AIE4MmacActiveOp::create(
        rewriter, mmac.getLoc(), mmac.getResult().getType(), mmac.getLhs(),
        mmac.getAcc(), /*zero_if=*/Value(), mmac.getFormat(),
        mmac.getLhsSignedAttr(), mmac.getRhsSignedAttr());
    rewriter.replaceOp(mmac, active.getResult());
  }

  // Inlining maps the block arguments to the inits, so yielded block
  // arguments become the corresponding inits.
  auto yield = cast<AIE4MatrixYieldOp>(body.getTerminator());
  rewriter.inlineBlockBefore(&body, region, region.getInits());
  SmallVector<Value> results = llvm::to_vector(yield.getValues());
  rewriter.eraseOp(yield);
  rewriter.replaceOp(region, results);
}

/// Apply the aievec-aie4-check-staging rules to the scopes of `regions`.
static LogicalResult checkRegionScopes(ArrayRef<AIE4MatrixRegionOp> regions) {
  llvm::SmallPtrSet<Operation *, 4> checked;
  for (AIE4MatrixRegionOp region : regions) {
    if (!hasAIE4FlatMatrixState(region))
      continue;
    Operation *scope = getAIE4ExecutionScope(region);
    if (scope && !checked.insert(scope).second)
      continue;
    Operation *raw = nullptr;
    if (scope)
      scope->walk([&](Operation *op) {
        if (!isAIE4FlatMatrixStateOp(op) ||
            isa<AIEVecDialect>(op->getDialect()))
          return WalkResult::advance();
        raw = op;
        return WalkResult::interrupt();
      });
    if (!scope || raw) {
      InFlightDiagnostic d = region.emitOpError(
          "stages and commits its own B tile next to raw staging, commit or "
          "MMAC intrinsics, whose matrix state is not checked");
      if (raw)
        d.attachNote(raw->getLoc()) << "raw matrix-state intrinsic here";
      return failure();
    }
    if (Operation *call = findAIE4FlatMatrixStateCall(scope)) {
      InFlightDiagnostic d = region.emitOpError(
          "stages and commits its own B tile next to a call to a function "
          "that uses flat matrix state, which is not checked across calls");
      d.attachNote(call->getLoc()) << "call here";
      return failure();
    }
    if (failed(checkAIE4FlatStaging(scope)))
      return failure();
  }
  return success();
}

LogicalResult expandAIE4MatrixRegionOps(Operation *root) {
  SmallVector<AIE4MatrixRegionOp> regions;
  root->walk([&](AIE4MatrixRegionOp region) { regions.push_back(region); });
  if (failed(checkRegionScopes(regions)))
    return failure();
  IRRewriter rewriter(root->getContext());
  for (AIE4MatrixRegionOp region : regions)
    expandMatrixRegion(rewriter, region);
  return success();
}

struct AIE4StageOpConversion : ConvertOpToLLVMPattern<AIE4StageOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(AIE4StageOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // A byte-image chunk (vector<128xi8>) is already the register image.
    Value image = toRegisterImage(rewriter, op.getLoc(), adaptor.getChunk());
    emitInsertStaging(rewriter, op.getLoc(), op.getFormat(),
                      getOptionalBool(op.getRhsSignedAttr()), image,
                      adaptor.getSlot());
    rewriter.eraseOp(op);
    return success();
  }
};

// A 1024-bit stream read (get.ss), bitcast to the insert's operand type.
struct AIE4StageStreamOpConversion : ConvertOpToLLVMPattern<AIE4StageStreamOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(AIE4StageStreamOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto rawType = VectorType::get({32}, rewriter.getI32Type());
    Value raw = xllvm::GetSsAIE4IntrOp::create(rewriter, loc, rawType,
                                               adaptor.getPort());
    Type imageType = op.getFormat() == AIE4MatrixFormat::Bf16
                         ? VectorType::get({64}, rewriter.getBF16Type())
                         : VectorType::get({128}, rewriter.getI8Type());
    Value image = vector::BitCastOp::create(rewriter, loc, imageType, raw);
    emitInsertStaging(rewriter, loc, op.getFormat(),
                      getOptionalBool(op.getRhsSignedAttr()), image,
                      adaptor.getSlot());
    rewriter.eraseOp(op);
    return success();
  }
};

struct AIE4CommitOpConversion : ConvertOpToLLVMPattern<AIE4CommitOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(AIE4CommitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    emitCommit(rewriter, op.getLoc(), op.getFormat());
    rewriter.eraseOp(op);
    return success();
  }
};

struct AIE4MmacActiveOpConversion : ConvertOpToLLVMPattern<AIE4MmacActiveOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(AIE4MmacActiveOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    AIE4MatrixFormat format = op.getFormat();
    Type resultType = op.getResult().getType();
    std::optional<bool> lhsSigned = getOptionalBool(op.getLhsSignedAttr());
    std::optional<bool> rhsSigned = getOptionalBool(op.getRhsSignedAttr());
    Value lhs = toRegisterImage(rewriter, loc, adaptor.getLhs());
    Value acc = adaptor.getAcc();
    Value zeroIf = adaptor.getZeroIf();

    // Without zero_if, or with a constant one, the configuration is static:
    // zero_if true is the form without acc, false the form with it.
    if (!zeroIf || matchPattern(zeroIf, m_Zero()) ||
        matchPattern(zeroIf, m_One())) {
      bool zeroAcc = !acc || (zeroIf && matchPattern(zeroIf, m_One()));
      rewriter.replaceOp(op,
                         emitStaticMmac(rewriter, loc, format, resultType, lhs,
                                        acc, zeroAcc, lhsSigned, rhsSigned));
      return success();
    }

    // Run-time zero_acc (the verifier guarantees an integer format and an
    // accumulator): conf bit 0 is the predicate.
    uint32_t base = xllvm::encodeAIE4MmacIntConf(
        /*zeroAcc=*/false, getIntPrecision(format), toSign(lhsSigned),
        toSign(rhsSigned));
    Value baseConf = arith::ConstantOp::create(
        rewriter, loc, rewriter.getI32IntegerAttr(base));
    Value zeroBit =
        arith::ExtUIOp::create(rewriter, loc, rewriter.getI32Type(), zeroIf);
    Value conf = arith::OrIOp::create(rewriter, loc, baseConf, zeroBit);
    rewriter.replaceOpWithNewOp<xllvm::MmacI512Acc2048DynConfAIE4IntrOp>(
        op, resultType, acc, lhs, conf);
    return success();
  }
};

void populateAIEVecToLLVMAIE4MmacPatterns(mlir::LLVMTypeConverter &converter,
                                          mlir::RewritePatternSet &patterns) {
  patterns.add<AIE4StageOpConversion, AIE4StageStreamOpConversion,
               AIE4CommitOpConversion, AIE4MmacActiveOpConversion>(converter);
}

namespace {
struct AIEVecAIE4ExpandMatMulPass
    : xilinx::impl::AIEVecAIE4ExpandMatMulBase<AIEVecAIE4ExpandMatMulPass> {
  void runOnOperation() override {
    if (failed(expandAIE4MatMulOps(getOperation())))
      signalPassFailure();
  }
};
} // namespace

std::unique_ptr<mlir::OperationPass<mlir::ModuleOp>>
createAIEVecAIE4ExpandMatMulPass() {
  return std::make_unique<AIEVecAIE4ExpandMatMulPass>();
}

namespace {
struct AIEVecAIE4ExpandMatrixRegionPass
    : xilinx::impl::AIEVecAIE4ExpandMatrixRegionBase<
          AIEVecAIE4ExpandMatrixRegionPass> {
  void runOnOperation() override {
    if (failed(expandAIE4MatrixRegionOps(getOperation())))
      signalPassFailure();
  }
};
} // namespace

std::unique_ptr<mlir::OperationPass<mlir::ModuleOp>>
createAIEVecAIE4ExpandMatrixRegionPass() {
  return std::make_unique<AIEVecAIE4ExpandMatrixRegionPass>();
}

} // namespace xilinx::aievec
