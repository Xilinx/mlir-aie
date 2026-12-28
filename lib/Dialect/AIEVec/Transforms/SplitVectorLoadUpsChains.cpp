//===- SplitVectorLoadUpsChains.cpp - Split Load+UPS Chains ----*- C++ -*-===//
//
// Copyright (C) 2025 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Splits 1024-bit vector loads and stores into 512-bit halves where the
// value is widened or narrowed one half at a time on AIE2P: vector.load +
// aievec.ups, aievec.srs + vector.store, and bf16 tile loads that are the lhs
// of bfp16 matmuls. Each half then maps to its own memory access instead of
// a shuffle of the full-width value. Then, on request, any other 1024- or
// 2048-bit load or store into 512-bit ones.
//===----------------------------------------------------------------------===//

#include "aie/Dialect/AIEVec/IR/AIEVecMatMul.h"
#include "aie/Dialect/AIEVec/IR/AIEVecOps.h"
#include "aie/Dialect/AIEVec/Pipelines/Passes.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Utils/MemRefUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVectorExtras.h"

#define DEBUG_TYPE "aievec-split-load-ups-chains"

using namespace mlir;
using namespace xilinx::aievec;

// Give `part`, a piece of a split access aligned to `align`, the alignment
// that survives `offsets` (in elements, per dimension of `type` from `first`)
// from the access's start. Without static strides, or an alignment to keep,
// the part gets none, as before.
static void setPartAlignment(Operation *part, std::optional<uint64_t> align,
                             MemRefType type, int64_t first,
                             ArrayRef<int64_t> offsets) {
  if (!align)
    return;
  int64_t base;
  SmallVector<int64_t> strides;
  // A part of sub-byte elements can start inside a byte.
  if (failed(type.getStridesAndOffset(strides, base)) ||
      !type.getElementType().isIntOrFloat() ||
      type.getElementTypeBitWidth() % 8 != 0)
    return;
  int64_t elements = 0;
  for (auto [k, offset] : llvm::enumerate(offsets)) {
    if (offset == 0)
      continue;
    int64_t stride = strides[first + k];
    if (ShapedType::isDynamic(stride))
      return;
    elements += offset * stride;
  }
  uint64_t bytes =
      static_cast<uint64_t>(elements) * type.getElementTypeBitWidth() / 8;
  uint64_t kept =
      bytes == 0
          ? *align
          : std::min<uint64_t>(*align, uint64_t(1) << llvm::countr_zero(bytes));
  part->setAttr(
      "alignment",
      IntegerAttr::get(IntegerType::get(part->getContext(), 64), kept));
}

namespace {

/// Pattern to optimize vector.load + aievec.ups chains by splitting them.
///
/// This pattern detects cases where a 1024-bit vector is loaded and then
/// passed to an aievec.ups operation that produces a 2048-bit result.
/// Instead of the inefficient approach of:
///   1. Load 1024 bits
///   2. Shuffle to split into 2×512 bits
///   3. Apply 2× UPS operations
///   4. Shuffle to concatenate results
///
/// It transforms to:
///   1. Load 2×512 bits directly
///   2. Apply 2× UPS operations immediately
///   3. Shuffle once to concatenate results
///
/// This reduces shuffle operations from 3 to 1.
struct SplitVectorLoadUpsChainPattern : public OpRewritePattern<UPSOp> {
  using OpRewritePattern<UPSOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(UPSOp upsOp,
                                PatternRewriter &rewriter) const override {
    // Get source value and its type
    Value source = upsOp.getSource();
    auto srcVecTy = dyn_cast<VectorType>(source.getType());
    if (!srcVecTy)
      return failure();

    // Get result type
    auto resultVecTy = upsOp.getResult().getType();
    if (!resultVecTy)
      return failure();

    // Check if this is a 1024-bit -> 2048-bit integer UPS
    Type srcElemTy = srcVecTy.getElementType();
    Type resultElemTy = resultVecTy.getElementType();

    if (!srcElemTy.isInteger() || !resultElemTy.isInteger())
      return failure();

    unsigned srcBitWidth = srcElemTy.getIntOrFloatBitWidth();
    unsigned resultBitWidth = resultElemTy.getIntOrFloatBitWidth();
    int64_t srcLanes = srcVecTy.getNumElements();
    int64_t resultLanes = resultVecTy.getNumElements();

    int64_t srcVectorSize = srcBitWidth * srcLanes;
    int64_t resultVectorSize = resultBitWidth * resultLanes;

    // Only optimize the 1024-bit -> 2048-bit case
    // (e.g., v64int16 -> v64acc32)
    if (srcVectorSize != 1024 || resultVectorSize != 2048)
      return failure();

    // Check that the UPS result width is 32 and source width is 16
    if (resultBitWidth != 32 || srcBitWidth != 16)
      return failure();

    // Check if source is directly from a vector.load
    auto loadOp = source.getDefiningOp<vector::LoadOp>();
    if (!loadOp)
      return failure();

    // Ensure the load is only used by this UPS operation
    if (!loadOp.getResult().hasOneUse())
      return failure();

    Location loc = upsOp.getLoc();

    // Get load operation details
    Value memRef = loadOp.getBase();
    ValueRange indices = loadOp.getIndices();

    // Create element type for half-sized vector (v32int16)
    int64_t halfLanes = srcLanes / 2;
    auto halfSrcVecTy = VectorType::get({halfLanes}, srcElemTy);
    auto halfResultVecTy = VectorType::get({halfLanes}, resultElemTy);

    // Calculate offset for second half load
    // For v64int16, we need to offset by 32 elements (64 bytes for i16)
    int64_t elementOffset = halfLanes;

    // Create indices for first half load (same as original)
    SmallVector<Value> firstHalfIndices(indices.begin(), indices.end());

    // Create indices for second half load
    SmallVector<Value> secondHalfIndices(indices.begin(), indices.end());

    // Adjust the last index by the element offset
    if (!indices.empty()) {
      Value lastIdx = indices.back();
      Value offsetVal =
          arith::ConstantIndexOp::create(rewriter, loc, elementOffset);
      Value newLastIdx =
          arith::AddIOp::create(rewriter, loc, lastIdx, offsetVal);
      secondHalfIndices.back() = newLastIdx;
    }

    // Create first half load
    auto loadHalf0 = vector::LoadOp::create(rewriter, loc, halfSrcVecTy, memRef,
                                            firstHalfIndices);

    // Create second half load
    auto loadHalf1 = vector::LoadOp::create(rewriter, loc, halfSrcVecTy, memRef,
                                            secondHalfIndices);
    if (!indices.empty()) {
      MemRefType memRefType = loadOp.getMemRefType();
      int64_t last = memRefType.getRank() - 1;
      setPartAlignment(loadHalf0, loadOp.getAlignment(), memRefType, last, {0});
      setPartAlignment(loadHalf1, loadOp.getAlignment(), memRefType, last,
                       {elementOffset});
    }

    // Create UPS for first half
    auto upsHalf0 = UPSOp::create(rewriter, loc, halfResultVecTy,
                                  loadHalf0.getResult(), upsOp.getShift());

    // Create UPS for second half
    auto upsHalf1 = UPSOp::create(rewriter, loc, halfResultVecTy,
                                  loadHalf1.getResult(), upsOp.getShift());

    // Concatenate the two halves using vector.shuffle
    // The mask is sequential from 0 to 63 to concatenate [half0; half1]
    SmallVector<int64_t> concatMask;
    for (int64_t i = 0; i < resultLanes; ++i) {
      concatMask.push_back(i);
    }

    auto concatOp = vector::ShuffleOp::create(
        rewriter, loc, upsHalf0.getResult(), upsHalf1.getResult(), concatMask);

    // Replace the original UPS operation with the concatenated result
    rewriter.replaceOp(upsOp, concatOp.getResult());

    // The original load will be removed by dead code elimination
    // since it no longer has any uses

    return success();
  }
};

/// Pattern to optimize aievec.srs + vector.store chains by splitting them.
///
/// This pattern detects cases where a 2048-bit vector is passed to an
/// aievec.srs operation that produces a 1024-bit result, which is then stored.
/// Instead of the inefficient approach of:
///   1. Shuffle to split 2048-bit into 2×1024 bits
///   2. Apply 2× SRS operations
///   3. Shuffle to concatenate results
///   4. Store 1024 bits
///
/// It transforms to:
///   1. Split source via shuffle into 2×1024 bits (for SRS input)
///   2. Apply 2× SRS operations to get 2×512 bits
///   3. Store 2×512 bits directly
///
/// This reduces shuffle operations from 3 to 1.
struct SplitVectorSrsStoreChainPattern
    : public OpRewritePattern<vector::StoreOp> {
  using OpRewritePattern<vector::StoreOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::StoreOp storeOp,
                                PatternRewriter &rewriter) const override {
    // Get the value being stored and its type
    Value valueToStore = storeOp.getValueToStore();
    auto storeVecTy = dyn_cast<VectorType>(valueToStore.getType());
    if (!storeVecTy)
      return failure();

    // Check if the value comes from an aievec.srs operation
    auto srsOp = valueToStore.getDefiningOp<SRSOp>();
    if (!srsOp)
      return failure();

    // Ensure the SRS is only used by this store operation
    if (!srsOp.getResult().hasOneUse())
      return failure();

    // Get source and result types of SRS
    Value srsSource = srsOp.getSource();
    auto srcVecTy = dyn_cast<VectorType>(srsSource.getType());
    if (!srcVecTy)
      return failure();

    Type srcElemTy = srcVecTy.getElementType();
    Type resultElemTy = storeVecTy.getElementType();

    if (!srcElemTy.isInteger() || !resultElemTy.isInteger())
      return failure();

    unsigned srcBitWidth = srcElemTy.getIntOrFloatBitWidth();
    unsigned resultBitWidth = resultElemTy.getIntOrFloatBitWidth();
    int64_t srcLanes = srcVecTy.getNumElements();
    int64_t resultLanes = storeVecTy.getNumElements();

    int64_t srcVectorSize = srcBitWidth * srcLanes;
    int64_t resultVectorSize = resultBitWidth * resultLanes;

    // Only optimize the 2048-bit -> 1024-bit case
    // (e.g., v64acc32 -> v64int16)
    if (srcVectorSize != 2048 || resultVectorSize != 1024)
      return failure();

    // Check that the SRS source width is 32 and result width is 16
    if (srcBitWidth != 32 || resultBitWidth != 16)
      return failure();

    Location loc = storeOp.getLoc();

    // Get store operation details
    Value memRef = storeOp.getBase();
    ValueRange indices = storeOp.getIndices();

    // Create element types for half-sized vectors
    int64_t halfSrcLanes = srcLanes / 2;
    int64_t halfResultLanes = resultLanes / 2;
    auto halfResultVecTy = VectorType::get({halfResultLanes}, resultElemTy);

    // Split the SRS source into two halves using shuffle
    SmallVector<int64_t> firstHalfMask, secondHalfMask;
    for (int64_t i = 0; i < halfSrcLanes; ++i) {
      firstHalfMask.push_back(i);
      secondHalfMask.push_back(halfSrcLanes + i);
    }

    auto srcHalf0 = vector::ShuffleOp::create(rewriter, loc, srsSource,
                                              srsSource, firstHalfMask);
    auto srcHalf1 = vector::ShuffleOp::create(rewriter, loc, srsSource,
                                              srsSource, secondHalfMask);

    // Create SRS for first half
    auto srsHalf0 = SRSOp::create(rewriter, loc, halfResultVecTy,
                                  srcHalf0.getResult(), srsOp.getShift());

    // Create SRS for second half
    auto srsHalf1 = SRSOp::create(rewriter, loc, halfResultVecTy,
                                  srcHalf1.getResult(), srsOp.getShift());

    // The halves keep the sign, rounding and saturation of the original.
    srsHalf0->setAttrs(srsOp->getAttrDictionary());
    srsHalf1->setAttrs(srsOp->getAttrDictionary());

    // Calculate offset for second half store
    int64_t elementOffset = halfResultLanes;

    // Create indices for first half store (same as original)
    SmallVector<Value> firstHalfIndices(indices.begin(), indices.end());

    // Create indices for second half store
    SmallVector<Value> secondHalfIndices(indices.begin(), indices.end());

    // Adjust the last index by the element offset
    if (!indices.empty()) {
      Value lastIdx = indices.back();
      Value offsetVal =
          arith::ConstantIndexOp::create(rewriter, loc, elementOffset);
      Value newLastIdx =
          arith::AddIOp::create(rewriter, loc, lastIdx, offsetVal);
      secondHalfIndices.back() = newLastIdx;
    }

    // Create first half store
    auto storeHalf0 = vector::StoreOp::create(
        rewriter, loc, srsHalf0.getResult(), memRef, firstHalfIndices);

    // Create second half store
    auto storeHalf1 = vector::StoreOp::create(
        rewriter, loc, srsHalf1.getResult(), memRef, secondHalfIndices);
    if (!indices.empty()) {
      MemRefType memRefType = storeOp.getMemRefType();
      int64_t last = memRefType.getRank() - 1;
      setPartAlignment(storeHalf0, storeOp.getAlignment(), memRefType, last,
                       {0});
      setPartAlignment(storeHalf1, storeOp.getAlignment(), memRefType, last,
                       {elementOffset});
    }

    // Erase the original store operation
    rewriter.eraseOp(storeOp);

    // The original SRS will be removed by dead code elimination
    // since it no longer has any uses

    return success();
  }
};

/// Splits a 1024-bit bf16 vector.load of an 8x8 tile that is only the lhs of
/// bfp16 matmuls (converted for them by aievec.to_bfp16, or the lhs of a bf16
/// aievec.matmul_aie2p not yet expanded) into two 512-bit loads joined by a
/// vector.shuffle.
///
/// The conversion widens such a tile to fp32 one 32-lane half at a time.
/// With a single 64-lane load, each half is extracted by a shuffle before it is
/// widened. After this split, and once LLVM folds the halves of the joining
/// shuffle back to the two loads, each widening reads its own 512-bit load,
/// which the backend can fuse into a single load-and-convert.
struct SplitVectorLoadMatMulLhsPattern
    : public OpRewritePattern<vector::LoadOp> {
  using OpRewritePattern<vector::LoadOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::LoadOp loadOp,
                                PatternRewriter &rewriter) const override {
    VectorType loadTy = loadOp.getVectorType();
    if (loadTy.getRank() != 1 || loadTy.getNumElements() != 64 ||
        !loadTy.getElementType().isBF16())
      return failure();

    auto bf16Tile = VectorType::get({8, 8}, rewriter.getBF16Type());
    auto f32Tile = VectorType::get({8, 8}, rewriter.getF32Type());
    // The tile is the lhs of bfp16 matmuls: converted for them, or, before
    // the matmuls are expanded, their bf16 8x8x8 lhs.
    auto feedsOnlyMatMulLhs = [&](Operation *user) {
      auto cast = dyn_cast<vector::ShapeCastOp>(user);
      if (!cast || cast.getResultVectorType() != bf16Tile)
        return false;
      return llvm::all_of(cast->getUses(), [&](OpOperand &use) {
        if (auto conv = dyn_cast<ToBFP16Op>(use.getOwner()))
          return isBFP16MatMulLhsOnly(conv);
        auto matmul = dyn_cast<MatMulOp_AIE2P>(use.getOwner());
        return matmul && use.getOperandNumber() == 0 &&
               matmul.getRhs().getType() == bf16Tile &&
               matmul.getAcc().getType() == f32Tile;
      });
    };
    if (loadOp->use_empty() ||
        !llvm::all_of(loadOp->getUsers(), feedsOnlyMatMulLhs))
      return failure();

    Location loc = loadOp.getLoc();
    auto halfTy = VectorType::get({32}, rewriter.getBF16Type());
    SmallVector<Value> hiIndices(loadOp.getIndices());
    Value c32 = arith::ConstantIndexOp::create(rewriter, loc, 32);
    hiIndices.back() =
        arith::AddIOp::create(rewriter, loc, hiIndices.back(), c32);
    auto lo = vector::LoadOp::create(rewriter, loc, halfTy, loadOp.getBase(),
                                     loadOp.getIndices());
    auto hi = vector::LoadOp::create(rewriter, loc, halfTy, loadOp.getBase(),
                                     hiIndices);
    MemRefType memRefType = loadOp.getMemRefType();
    int64_t last = memRefType.getRank() - 1;
    setPartAlignment(lo, loadOp.getAlignment(), memRefType, last, {0});
    setPartAlignment(hi, loadOp.getAlignment(), memRefType, last, {32});
    SmallVector<int64_t> concatMask =
        llvm::to_vector(llvm::seq<int64_t>(0, 64));
    rewriter.replaceOpWithNewOp<vector::ShuffleOp>(loadOp, lo, hi, concatMask);
    return success();
  }
};

// An AIE2P load moves at most 512 bits. llc loads a 1024- or 2048-bit vector
// whole, so a 512-bit half that is then widened (bf16 to fp32) is converted
// on its own instead of by the load. Splitting the load here lets each half
// be loaded and converted at once. Stores are left whole: splitting them
// costs more than it saves, except for the stores splitRoundTripStores
// takes.
//
// The parts of a wide load of vector type `type`: consecutive 512-bit runs
// of its elements in row-major order, each a box of the vector (1 in the
// dimensions before `dim`, a slice of `dim`, whole after it). Empty if the
// load is not split.
struct WideAccessParts {
  VectorType partType;
  SmallVector<SmallVector<int64_t>> offsets;
};

static std::optional<WideAccessParts> wideAccessParts(VectorType type) {
  if (type.isScalable() || !type.getElementType().isIntOrFloat())
    return std::nullopt;
  int64_t bits = type.getNumElements() * type.getElementTypeBitWidth();
  if (bits != 1024 && bits != 2048)
    return std::nullopt;
  int64_t partLanes = type.getNumElements() / (bits / 512);
  ArrayRef<int64_t> shape = type.getShape();
  for (int64_t dim = 0; dim < type.getRank(); ++dim) {
    int64_t inner = 1;
    for (int64_t n : shape.drop_front(dim + 1))
      inner *= n;
    if (partLanes % inner || shape[dim] % (partLanes / inner))
      continue;
    int64_t slice = partLanes / inner;
    WideAccessParts parts;
    SmallVector<int64_t> partShape(shape);
    for (int64_t k = 0; k < dim; ++k)
      partShape[k] = 1;
    partShape[dim] = slice;
    parts.partType = VectorType::get(partShape, type.getElementType());
    for (int64_t i = 0; i < bits / 512; ++i) {
      // Part i: chunk i % (shape[dim] / slice) of `dim`, at the row-major
      // position i / (shape[dim] / slice) of the dimensions before it.
      SmallVector<int64_t> at(type.getRank(), 0);
      int64_t chunks = shape[dim] / slice;
      at[dim] = (i % chunks) * slice;
      for (int64_t k = dim - 1, outer = i / chunks; k >= 0; --k) {
        at[k] = outer % shape[k];
        outer /= shape[k];
      }
      parts.offsets.push_back(at);
    }
    return parts;
  }
  return std::nullopt;
}

// The indices of the part at `offsets` of the split access `op`.
template <typename OpTy>
static SmallVector<Value> partIndices(PatternRewriter &rewriter, OpTy op,
                                      ArrayRef<int64_t> offsets) {
  SmallVector<Value> indices(op.getIndices());
  int64_t first = op.getMemRefType().getRank() - op.getVectorType().getRank();
  for (auto [k, offset] : llvm::enumerate(offsets)) {
    if (offset == 0)
      continue;
    Value step = arith::ConstantIndexOp::create(rewriter, op.getLoc(), offset);
    indices[first + k] =
        arith::AddIOp::create(rewriter, op.getLoc(), indices[first + k], step);
  }
  return indices;
}

static SmallVector<int64_t> iota(int64_t from, int64_t count) {
  return llvm::to_vector(llvm::seq<int64_t>(from, from + count));
}

struct SplitWideLoadPattern : public OpRewritePattern<vector::LoadOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::LoadOp op,
                                PatternRewriter &rewriter) const override {
    VectorType type = op.getVectorType();
    auto split = wideAccessParts(type);
    if (!split)
      return failure();
    Location loc = op.getLoc();
    SmallVector<Value> parts;
    int64_t first = op.getMemRefType().getRank() - type.getRank();
    for (ArrayRef<int64_t> at : split->offsets) {
      auto part =
          vector::LoadOp::create(rewriter, loc, split->partType, op.getBase(),
                                 partIndices(rewriter, op, at));
      setPartAlignment(part, op.getAlignment(), op.getMemRefType(), first, at);
      parts.push_back(part);
    }
    if (type.getRank() == 1) {
      // Concatenate pairwise until one vector is left.
      while (parts.size() > 1) {
        SmallVector<Value> next;
        for (size_t i = 0; i < parts.size(); i += 2) {
          int64_t m = cast<VectorType>(parts[i].getType()).getNumElements();
          next.push_back(vector::ShuffleOp::create(
              rewriter, loc, parts[i], parts[i + 1], iota(0, 2 * m)));
        }
        parts = std::move(next);
      }
      rewriter.replaceOp(op, parts.front());
      return success();
    }
    Value whole = arith::ConstantOp::create(rewriter, loc, type,
                                            rewriter.getZeroAttr(type));
    SmallVector<int64_t> strides(type.getRank(), 1);
    for (auto [part, at] : llvm::zip(parts, split->offsets))
      whole = vector::InsertStridedSliceOp::create(rewriter, loc, part, whole,
                                                   at, strides);
    rewriter.replaceOp(op, whole);
    return success();
  }
};

// A value kept in memory across loop iterations (load, update, store back) is
// loaded part by part. If its store stays whole, the backend picks the order
// of the parts, and the next iteration's first load can read the part stored
// last, which costs cycles. Such a store is unrolled into the load's parts, in
// the same order. A wide store is taken as one when a wide load of its block
// reads the same memory.
static bool isRoundTripStore(Operation *op) {
  auto store = dyn_cast<vector::StoreOp>(op);
  if (!store || !wideAccessParts(store.getVectorType()))
    return false;
  // The load can go through a view of the memory the store writes, and two
  // memref.get_global of one global are different values.
  auto sameMemory = [](Value a, Value b) {
    a = memref::skipViewLikeOps(cast<MemrefValue>(a));
    b = memref::skipViewLikeOps(cast<MemrefValue>(b));
    auto ga = a.getDefiningOp<memref::GetGlobalOp>();
    auto gb = b.getDefiningOp<memref::GetGlobalOp>();
    return a == b || (ga && gb && ga.getName() == gb.getName());
  };
  return llvm::any_of(*store->getBlock(), [&](Operation &other) {
    auto load = dyn_cast<vector::LoadOp>(other);
    return load && wideAccessParts(load.getVectorType()) &&
           sameMemory(load.getBase(), store.getBase());
  });
}

static LogicalResult splitRoundTripStores(Operation *root) {
  // The unrolled parts do not keep the alignment of the store they come from.
  // Record it by the value stored and the memref, and give it back to each
  // part the unrolling creates, a store of a slice of that value. A store
  // without an alignment is recorded too (as 0), so that its parts get none.
  struct Whole {
    Value base;
    uint64_t align;
    MemRefType type;
    int64_t first;
  };
  DenseMap<Value, SmallVector<Whole>> wholes;
  root->walk([&](vector::StoreOp store) {
    if (isRoundTripStore(store))
      wholes[store.getValueToStore()].push_back(
          {store.getBase(), store.getAlignment().value_or(0),
           store.getMemRefType(),
           store.getMemRefType().getRank() - store.getVectorType().getRank()});
  });

  // The stores the unrolling creates, and no others; and no recorded value
  // that the rewrite erases.
  struct Tracker : RewriterBase::Listener {
    DenseMap<Value, SmallVector<Whole>> &wholes;
    SetVector<Operation *> created;
    explicit Tracker(DenseMap<Value, SmallVector<Whole>> &wholes)
        : wholes(wholes) {}
    void notifyOperationInserted(Operation *op,
                                 OpBuilder::InsertPoint) override {
      if (isa<vector::StoreOp>(op))
        created.insert(op);
    }
    void notifyOperationErased(Operation *op) override {
      created.remove(op);
      for (Value result : op->getResults())
        wholes.erase(result);
    }
  } tracker(wholes);

  auto options =
      vector::UnrollVectorOptions()
          .setFilterConstraint(
              [](Operation *op) { return success(isRoundTripStore(op)); })
          .setNativeShapeFn(
              [](Operation *op) -> std::optional<SmallVector<int64_t>> {
                VectorType type = cast<vector::StoreOp>(op).getVectorType();
                return llvm::to_vector(
                    wideAccessParts(type)->partType.getShape());
              });
  RewritePatternSet patterns(root->getContext());
  vector::populateVectorUnrollPatterns(patterns, options);
  GreedyRewriteConfig config;
  config.setListener(&tracker);
  if (failed(applyPatternsGreedily(root, std::move(patterns), config)))
    return failure();
  for (Operation *op : tracker.created) {
    auto store = cast<vector::StoreOp>(op);
    auto slice =
        store.getValueToStore().getDefiningOp<vector::ExtractStridedSliceOp>();
    if (!slice || store.getAlignment())
      continue;
    auto it = wholes.find(slice.getSource());
    if (it == wholes.end())
      continue;
    // The same value stored whole into the same memref more than once: keep
    // the smallest alignment.
    const Whole *whole = nullptr;
    for (const Whole &w : it->second)
      if (w.base == store.getBase() && (!whole || w.align < whole->align))
        whole = &w;
    if (!whole || whole->align == 0)
      continue;
    SmallVector<int64_t> offsets =
        llvm::map_to_vector(slice.getOffsets().getAsRange<IntegerAttr>(),
                            [](IntegerAttr a) { return a.getInt(); });
    setPartAlignment(store, whole->align, whole->type, whole->first, offsets);
  }
  return success();
}

/// Pass to split vector.load + aievec.ups chains for better performance
struct SplitVectorLoadUpsChainsPass
    : public PassWrapper<SplitVectorLoadUpsChainsPass, OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SplitVectorLoadUpsChainsPass)

  SplitVectorLoadUpsChainsPass() = default;
  SplitVectorLoadUpsChainsPass(const SplitVectorLoadUpsChainsPass &other)
      : PassWrapper(other) {}
  SplitVectorLoadUpsChainsPass(bool chains, bool wideLoads) {
    this->chains = chains;
    this->wideLoads = wideLoads;
  }

  StringRef getArgument() const final { return "aievec-split-load-ups-chains"; }

  StringRef getDescription() const final {
    return "Split 1024-bit vector loads and stores whose halves are widened "
           "or narrowed separately";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<vector::VectorDialect, arith::ArithDialect,
                    memref::MemRefDialect, affine::AffineDialect,
                    xilinx::aievec::AIEVecDialect>();
  }

  void runOnOperation() override {
    Operation *op = getOperation();
    MLIRContext *context = &getContext();

    if (chains) {
      RewritePatternSet patterns(context);
      patterns
          .add<SplitVectorLoadUpsChainPattern, SplitVectorSrsStoreChainPattern,
               SplitVectorLoadMatMulLhsPattern>(context);
      if (failed(applyPatternsGreedily(op, std::move(patterns))))
        return signalPassFailure();
    }

    if (wideLoads) {
      // Runs first: it looks for the wide loads the pattern below splits.
      if (failed(splitRoundTripStores(op)))
        return signalPassFailure();
      RewritePatternSet loads(context);
      loads.add<SplitWideLoadPattern>(context);
      if (failed(applyPatternsGreedily(op, std::move(loads))))
        signalPassFailure();
    }
  }

  Option<bool> chains{*this, "chains",
                      llvm::cl::desc("Split the loads and stores of ups, srs "
                                     "and bfp16 matmul lhs chains"),
                      llvm::cl::init(true)};
  Option<bool> wideLoads{
      *this, "wide-loads",
      llvm::cl::desc("Split every other 1024- and 2048-bit load, and a store "
                     "into memory such a load of its block reads, into "
                     "512-bit ones (AIE2P)"),
      llvm::cl::init(false)};
};

} // namespace

namespace xilinx {
namespace aievec {

std::unique_ptr<::mlir::Pass> createSplitVectorLoadUpsChainsPass() {
  return std::make_unique<SplitVectorLoadUpsChainsPass>();
}

std::unique_ptr<::mlir::Pass>
createSplitVectorLoadUpsChainsPass(bool chains, bool wideLoads) {
  return std::make_unique<SplitVectorLoadUpsChainsPass>(chains, wideLoads);
}

} // namespace aievec
} // namespace xilinx
