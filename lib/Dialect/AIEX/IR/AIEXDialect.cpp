//===- AIEXDialect.cpp ------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2019-2022 Xilinx, Inc.
// Copyright (C) 2022-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "aie/Dialect/AIEX/IR/AIEXDialect.h"
#include "aie/Dialect/AIEX/Utils/BdLowering.h"
#include "aie/Dialect/AIEX/Utils/DmaDecomposition.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/RegionGraphTraits.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Interfaces/FoldInterfaces.h"
#include "mlir/Transforms/InliningUtils.h"
#include "llvm/ADT/SCCIterator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/CheckedArithmetic.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/TypeSize.h"

#include <cstdint>
#include <limits>
#include <numeric>

using namespace mlir;
using namespace xilinx;

#include "aie/Dialect/AIEX/IR/AIEXDialect.cpp.inc"

#include "aie/Dialect/AIEX/IR/AIEXEnums.cpp.inc"

#include "aie/Dialect/AIEX/IR/AIEXInterfaces.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "aie/Dialect/AIEX/IR/AIEXTypes.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "aie/Dialect/AIEX/IR/AIEXAttrDefs.cpp.inc"

namespace xilinx::AIEX {

// FIXME: use Tablegen'd dialect class
void AIEXDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "aie/Dialect/AIEX/IR/AIEX.cpp.inc"
      >();
  addTypes<
#define GET_TYPEDEF_LIST
#include "aie/Dialect/AIEX/IR/AIEXTypes.cpp.inc"
      >();
  addAttributes<
#define GET_ATTRDEF_LIST
#include "aie/Dialect/AIEX/IR/AIEXAttrDefs.cpp.inc"
      >();
}

} // namespace xilinx::AIEX

using xilinx::AIE::parseTypedDynamicIndexList;
using xilinx::AIE::printTypedDynamicIndexList;

#define GET_OP_CLASSES
#include "aie/Dialect/AIEX/IR/AIEX.cpp.inc"

/* Return the correct values to write to the hardware registers to configure
  strides and wraps given the input user-facing strides and wraps.

  In the IR, we express strides in units of element data type, but the hardware
  requires it in units of address granularity. Address granularity currently is
  4 bytes for all hardware.


  User-facing strides/wraps relate to hardware as follows:

   - By default, stride 0 and size 1 is assumed if unspecified.
   - If only N strides/wraps are defined, those define the lowest N dimensions.

  inputStride[3]        == iteration_stride / elemSizeFac + 1
  inputWrap[3]          == iteration_size + 1
    Highest-dimension stride/wrap is iteration count / iteration stride.
  inputStride[2]        == d2_stride / elemSizeFac + 1
                           Note: d2_size is not specified in hardware as it is
                           implicit from the total buffer transfer length
  inputStride[1]        == d1_stride / elemSizeFac + 1
  inputSize[1]          == d1_size
  inputStride[0]        == d0_stride / elemSizeFac + 1
  inputSize[0]          == d0_size / elemSizeFac

  where elemSizeFac == bufferElementSize / addressGranularity
  where bufferElementSize == size in bytes of elements in buffer,
                             e.g. 4 for int32
  where addressGranularity == transfer granularity in hardware, which is
                              4 bytes for all current hardware

  Note: strides are expressed offset by one from user input strides, because the
  hardware does not support a 0 stride (repeat).

  On a tile whose BDs have a fourth addressing dimension, the lists may have
  five entries, [d0, d1, d2, d3, iteration]: d2 then has a wrap of its own and
  d3 is encoded like d1 and d2.
  */
void AIEX::getHardwareStridesWraps(const AIE::AIETargetModel &targetModel,
                                   mlir::Operation *op, int tileCol,
                                   int tileRow,
                                   mlir::BaseMemRefType referencedBufType,
                                   llvm::SmallVector<int64_t, 4> inputSizes,
                                   llvm::SmallVector<int64_t, 4> inputStrides,
                                   llvm::SmallVector<int64_t, 4> &sizes,
                                   llvm::SmallVector<int64_t, 4> &strides) {
  size_t n = inputSizes.size();
  assert((n == 4 || n == 5) && inputStrides.size() == n);
  assert(sizes.size() == n);
  assert(strides.size() == n);

  DataLayout dataLayout = DataLayout::closest(op);
  auto elemWidth =
      dataLayout.getTypeSizeInBits(referencedBufType.getElementType());
  auto addressGranularity = targetModel.getAddressGenGranularity();

  // Output strides and sizes are default-initialized to 0
  llvm::fill(sizes, 0);
  llvm::fill(strides, 0);

  if (inputSizes[0] == 0) {
    // Illegal input, this won't transfer anything at all.
    // Leave it to the verification functions to complain to the user.
    return;
  }

  ConstStridePolicy policy;
  int64_t stepBias = targetModel.getDmaBdStepBias(tileCol, tileRow);
  int64_t inS[4] = {inputSizes[0], inputSizes[1], inputSizes[2],
                    inputSizes[n - 1]};
  int64_t inT[4] = {inputStrides[0], inputStrides[1], inputStrides[2],
                    inputStrides[n - 1]};
  int64_t outS[4], outT[4];
  encodeHardwareStridesWraps(policy, elemWidth, addressGranularity, stepBias,
                             inS, inT, outS, outT);
  for (int i = 0; i < 3; i++) {
    sizes[i] = outS[i];
    strides[i] = outT[i];
  }
  sizes[n - 1] = outS[3];
  strides[n - 1] = outT[3];
  if (n == 5) {
    // d3 is encoded like d2: put it in d2's place.
    inS[2] = inputSizes[3];
    inT[2] = inputStrides[3];
    encodeHardwareStridesWraps(policy, elemWidth, addressGranularity, stepBias,
                               inS, inT, outS, outT);
    sizes[3] = outS[2];
    strides[3] = outT[2];
  }
}

mlir::LogicalResult AIEX::verifyStridesWraps(
    mlir::Operation *forOp,
    llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
    mlir::BaseMemRefType referencedBufType, int tileCol, int tileRow,
    llvm::SmallVector<int64_t, 4> inputSizes,
    llvm::SmallVector<int64_t, 4> inputStrides,
    llvm::SmallVector<int64_t, 4> hardwareSizes,
    llvm::SmallVector<int64_t, 4> hardwareStrides,
    bool skipTransformationChecks) {
  const auto &targetModel = AIE::getTargetModel(forOp);
  auto addressGranularity = targetModel.getAddressGenGranularity();
  DataLayout dataLayout = DataLayout::closest(forOp);
  auto elemWidth =
      dataLayout.getTypeSizeInBits(referencedBufType.getElementType());

  // ShimPLTiles have no ShimDMA, so BD field widths are meaningless here.
  if (!targetModel.isCoreTile(tileCol, tileRow) &&
      !targetModel.isMemTile(tileCol, tileRow) &&
      !targetModel.isShimNOCTile(tileCol, tileRow))
    return emitError() << "Unsupported tile type at (" << tileCol << ", "
                       << tileRow << ") Must be ShimNOC, Mem or Core.";

  uint32_t wrap_bits = targetModel.getDmaBdWrapBits(tileCol, tileRow);
  uint32_t step_bits = targetModel.getDmaBdStepBits(tileCol, tileRow);

  int n = inputSizes.size();
  assert((n == 4 || n == 5) && inputStrides.size() == (size_t)n &&
         hardwareSizes.size() == (size_t)n &&
         hardwareStrides.size() == (size_t)n);
  int iter = n - 1;

  for (int i = 0; i < n; i++) {
    if (inputSizes[i] <= 0) {
      return emitError() << "Size " << i << " must be a positive integer.";
    }
  }

  if (!isConstMultipleOfGranule(inputSizes[0], elemWidth, addressGranularity)) {
    std::stringstream msg;
    msg << "Transfer sizes must be multiples of " << (addressGranularity / 8)
        << " bytes. " << inputSizes[0] << " elements at " << (elemWidth / 8)
        << " bytes each equal " << (inputSizes[0] * elemWidth / 8)
        << " bytes, which is not divisible by " << (addressGranularity / 8)
        << ". ";
    return emitError() << msg.str();
  }

  for (int i = 0; i < iter; i++) {
    if (inputSizes[i] > 1 && inputStrides[i] < 1) {
      // If inputSize[i] == 1, anything is allowable in the stride, since that
      // stride will never be applied. For any larger size, we must verify that
      // the stride is positive.
      return emitError() << "Stride " << i << " must be a positive integer.";
    }
  }
  // A value of zero is allowable for the iteration stride
  // (this indicates an interation stride for the repeat of 0)
  if (inputSizes[iter] > 1 && inputStrides[iter] < 0) {
    return emitError() << "Stride " << iter
                       << " must be a non-negative integer.";
  }

  for (int i = 0; i < n; i++) {
    // strides[0] == 1 is ok iff the transfer size is a multiple of
    // addressGranularity, which is checked below
    if (i == 0 && inputStrides[i] == 1)
      continue;
    if (!isConstMultipleOfGranule(inputStrides[i], elemWidth,
                                  addressGranularity)) {
      std::stringstream msg;
      msg << "Stride " << i << " is " << inputStrides[i] << " elements * "
          << (elemWidth / 8) << " bytes = " << (inputStrides[i] * elemWidth / 8)
          << " bytes, which is not divisible by " << (addressGranularity / 8)
          << ". ";
      return emitError() << msg.str();
    }
  }
  // The innermost dimension steps whole granules, so for elements of another
  // width it can only be contiguous.
  if (elemWidth != addressGranularity && inputSizes[0] > 1 &&
      inputStrides[0] != 1)
    return emitError() << "Stride 0 is " << inputStrides[0]
                       << " elements, but must be 1 for " << (elemWidth / 8)
                       << "-byte elements: the DMA moves whole "
                       << (addressGranularity / 8) << "-byte words.";
  // BDs without a d0 step field always step d0 by one granule.
  const AIE::DmaBdLayout *layout = targetModel.getDmaBdLayout(tileCol, tileRow);
  if (layout && !layout->d0Stride.exists() && inputSizes[0] > 1 &&
      inputStrides[0] != 1)
    return emitError() << "Stride 0 is " << inputStrides[0]
                       << ", but must be 1: this tile's buffer descriptors "
                          "have no d0 stride, the innermost dimension is "
                          "always contiguous.";

  auto outOfRange = [&](const char *what, int dim, int64_t written,
                        int64_t encoded, int64_t lo, int64_t hi) {
    return emitError() << what << " " << dim << " is " << written
                       << " (encoded as " << encoded << "), which exceeds the ["
                       << lo << ":" << hi << "] range.";
  };

  int64_t maxWrap = (1 << wrap_bits) - 1;
  int64_t maxStep = 1 << step_bits;
  // The largest stride, in granules, a step field holds.
  int64_t maxStride =
      maxStep - 1 + targetModel.getDmaBdStepBias(tileCol, tileRow);

  for (int dim : {0, 1}) {
    if (!skipTransformationChecks && hardwareSizes[dim] > maxWrap)
      return outOfRange("Size", dim, inputSizes[dim], hardwareSizes[dim], 0,
                        maxWrap);
  }
  // With a fourth addressing dimension, d2 wraps too.
  if (n == 5 && !skipTransformationChecks) {
    int64_t maxD2Wrap =
        layout && layout->d2Size.exists() ? layout->d2Size.mask() : maxWrap;
    if (hardwareSizes[2] > maxD2Wrap)
      return outOfRange("Size", 2, inputSizes[2], hardwareSizes[2], 0,
                        maxD2Wrap);
  }
  // A zero iteration stride is a pure repeat: the lowerings leave the
  // iteration fields 0 and carry the count on the queue push, so the repeat
  // limit applies.
  bool pureRepeat = inputStrides[iter] == 0;
  int64_t maxCount =
      pureRepeat ? targetModel.getMaxRepeatCount() + 1
                 : 1LL << targetModel.getDmaBdIterBits(tileCol, tileRow);
  if (inputSizes[iter] > maxCount)
    return emitError() << (pureRepeat ? "repeat count " : "iteration count ")
                       << inputSizes[iter] << " exceeds the [1:" << maxCount
                       << "] range.";
  for (int dim = 0; dim < iter; dim++) {
    if (hardwareStrides[dim] > maxStep - 1)
      return outOfRange("Stride", dim, inputStrides[dim], hardwareStrides[dim],
                        1, maxStride);
  }
  // The iteration stride exceeding the range is ok iff the iteration size is
  // one, which is checked below
  if (hardwareStrides[iter] > maxStep - 1 && hardwareSizes[iter] > 0)
    return outOfRange("Stride", iter, inputStrides[iter], hardwareStrides[iter],
                      1, maxStride);

  return success();
}

//===----------------------------------------------------------------------===//
// UseTokenOp
//===----------------------------------------------------------------------===//

// A field flagged as a register must name one of r0..r23. The bound cannot be
// an attribute constraint, because the same field holds a full 32-bit
// immediate when unflagged.
LogicalResult AIEX::CertWrite32DOp::verify() {
  if (getAddressIsReg() && getAddress() > 23)
    return emitOpError("has address_is_reg, so address ")
           << getAddress() << " must be a register index in [0, 23]";
  if (getValueIsReg() && getValue() > 23)
    return emitOpError("has value_is_reg, so value ")
           << getValue() << " must be a register index in [0, 23]";
  return success();
}

LogicalResult AIEX::CertApplyOffset57Op::verify() {
  if (getNumEntries() == 0)
    return emitOpError("num_entries must be at least 1");
  return success();
}

LogicalResult AIEX::UseTokenOp::verify() {
  auto *parentOp = (*this)->getParentOp();
  if (isa<func::FuncOp>(parentOp) || isa<AIE::CoreOp>(parentOp) ||
      isa<AIE::MemOp>(parentOp) || isa<AIE::ShimDMAOp>(parentOp))
    return success();
  return failure();
}

//===----------------------------------------------------------------------===//
// MulticastOp
//===----------------------------------------------------------------------===//

LogicalResult AIEX::MulticastOp::verify() {
  Region &body = getPorts();
  assert(getOperation()->getNumRegions());
  assert(!body.empty());
  for (auto &ops : body.front())
    if (!isa<MultiDestOp, AIE::EndOp>(ops))
      return ops.emitOpError("cannot be contained in a Multicast op");

  return success();
}

//===----------------------------------------------------------------------===//
// BroadcastPacketOp
//===----------------------------------------------------------------------===//

LogicalResult AIEX::BroadcastPacketOp::verify() {
  Region &body = getPorts();
  assert(getOperation()->getNumRegions());
  assert(!body.empty());
  for (auto &ops : body.front())
    if (!isa<BPIDOp, AIE::EndOp>(ops))
      return ops.emitOpError("cannot be contained in a BroadcastPacket op");

  return success();
}

//===----------------------------------------------------------------------===//
// NpuDmaMemcpyNdOp
//===----------------------------------------------------------------------===//

/* Calculates the offset value to be written to the
 */
uint32_t AIEX::NpuDmaMemcpyNdOp::getAxcacheOrDefault() {
  return getAxcache().value_or(AIE::getTargetModel(*this).getDefaultAxCache());
}

int64_t AIEX::NpuDmaMemcpyNdOp::getOffsetInBytes() {
  llvm::SmallVector<int64_t, 4> offsets =
      llvm::map_to_vector(llvm::reverse(getMixedOffsets()), [](OpFoldResult s) {
        return getConstantIntValue(s).value();
      });
  auto strides = llvm::to_vector<4>(llvm::reverse(getMixedStrides()));
  size_t offset = 0;
  size_t R = offsets.size();
  size_t el_bit_width = getElementTypeBitwidth();
  assert(el_bit_width % 8 == 0 &&
         "Expected Memref element bitwidth to be multiple of 8.");
  size_t S = el_bit_width / 8;
  // A dimension only contributes to the byte offset when its (constant) offset
  // is non-zero; a runtime stride paired with a zero offset is fine and must
  // not be forced to a constant. The verifier requires any stride multiplied by
  // a non-zero offset to be constant.
  for (size_t i = 0; i < R; i++) {
    if (offsets[i] == 0)
      continue;
    auto strideConst = getConstantIntValue(strides[i]);
    assert(strideConst &&
           "verifier requires a stride paired with a non-zero offset to be "
           "constant");
    offset += offsets[i] * (*strideConst) * S;
  }
  return offset;
}

// Returns true when sizes/strides describe a plain contiguous transfer with
// no data layout transformation (d1/d2 sizes == 1, d0 stride == 1).
// d3 (repeat) is intentionally excluded.
bool AIEX::isLinearTransfer(llvm::ArrayRef<int64_t> sizes,
                            llvm::ArrayRef<int64_t> strides) {
  return sizes[1] == 1 && sizes[2] == 1 && strides[0] == 1 && strides[1] == 0 &&
         strides[2] == 0;
}

// Returns true when sizes/strides (innermost-first) describe a contiguous
// row-major scan: innermost stride == 1 and each outer stride equals the
// product of all inner sizes.  The repeat dimension (index 3) is excluded.
// Size-1 dimensions are allowed to carry any stride value because that stride
// is never applied during the transfer (the loop runs only once).
// This is the vector-form counterpart of AIE::isContiguousBDTransfer.
bool AIEX::isContiguousTransfer(llvm::ArrayRef<int64_t> sizes,
                                llvm::ArrayRef<int64_t> strides) {
  if (strides[0] != 1)
    return false;
  if (sizes[1] > 1 && strides[1] != sizes[0])
    return false;
  if (sizes[2] > 1 && strides[2] != sizes[0] * sizes[1])
    return false;
  return true;
}

bool AIEX::isLinearModeD3Transfer(const AIE::AIETargetModel &targetModel,
                                  int col, int row,
                                  llvm::ArrayRef<int64_t> sizes,
                                  llvm::ArrayRef<int64_t> strides) {
  assert(sizes.size() == 5 && strides.size() == 5);
  if (!targetModel.isShimNOCTile(col, row) || strides[0] != 1)
    return false;
  int64_t inner = sizes[0];
  for (int i = 1; i < 4; i++) {
    if (sizes[i] > 1 && strides[i] != inner)
      return false;
    inner *= sizes[i];
  }
  return true;
}

bool AIEX::isLinearModeTransfer(const AIE::AIETargetModel &targetModel, int col,
                                int row, llvm::ArrayRef<int64_t> sizes,
                                llvm::ArrayRef<int64_t> strides) {
  return isLinearTransfer(sizes, strides) ||
         (targetModel.isShimNOCTile(col, row) &&
          isContiguousTransfer(sizes, strides));
}

// dma_memcpy_nd transfers of the form [*, 1, 1, len][*, 0, 0, 1] do not
// specify any data layout transformation, but simply express a contiguous
// transfer of `len`. The 4th dimension is excluded because a repeat count
// is still compatible with a linear transfer.
bool AIEX::NpuDmaMemcpyNdOp::isLinearTransferWithoutTransformation() {
  llvm::SmallVector<int64_t, 4> inputSizes =
      llvm::map_to_vector(llvm::reverse(getMixedSizes()), [](OpFoldResult s) {
        return getConstantIntValue(s).value();
      });
  llvm::SmallVector<int64_t, 4> inputStrides =
      llvm::map_to_vector(llvm::reverse(getMixedStrides()), [](OpFoldResult s) {
        return getConstantIntValue(s).value();
      });
  return isLinearTransfer(inputSizes, inputStrides);
}

// Canonicalization pattern: rewrite a contiguous row-major access pattern to
// the canonical linear form [s3, 1, 1, N][st3, 0, 0, 1].
//
// Using outermost-first index notation (matching the IR syntax), a 4D access
// [s3, s2, s1, s0][st3, st2, st1, st0] is a contiguous linear scan when:
//   st0 == 1
//   s1 == 1  ||  st1 == s0          (stride irrelevant when size is 1)
//   s2 == 1  ||  st2 == s0 * s1
// yielding a total of N = s0 * s1 * s2 contiguous elements.  The repeat
// dimension s3 / stride st3 is unchanged by the fold.
//
// Note: this pattern applies only to NpuDmaMemcpyNdOp.  The analogous
// dimensionsToStream / dimensionsFromStreamPerConsumer attributes on
// ObjectFifoCreateOp are not canonicalized here; they are lowered separately
// by the ObjectFifo stateful transform pass.
//
// This fold is always semantically valid and never introduces new hardware
// limit violations: in the resulting linear form, isLinearTransferWithout-
// Transformation() returns true, so verifyStridesWraps() skips the 10-bit
// d0 wrap-size check.  The hardware uses a wider buffer_length register in
// linear mode (32-bit on shim tiles, 17-bit on mem tiles, 14-bit on core
// tiles), so N can be much larger than the 10-bit ND wrap limit.
namespace {
struct LinearizeContiguousTransfer
    : public mlir::OpRewritePattern<AIEX::NpuDmaMemcpyNdOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(AIEX::NpuDmaMemcpyNdOp op,
                  mlir::PatternRewriter &rewriter) const override {
    // Only constant sizes/strides/offsets can be analysed statically.
    if (!llvm::all_of(op.getMixedSizes(), [](mlir::OpFoldResult s) {
          return mlir::getConstantIntValue(s).has_value();
        }))
      return mlir::failure();
    if (!llvm::all_of(op.getMixedStrides(), [](mlir::OpFoldResult s) {
          return mlir::getConstantIntValue(s).has_value();
        }))
      return mlir::failure();
    if (!llvm::all_of(op.getMixedOffsets(), [](mlir::OpFoldResult s) {
          return mlir::getConstantIntValue(s).has_value();
        }))
      return mlir::failure();

    // Skip ops that are already in canonical linear form.
    if (op.isLinearTransferWithoutTransformation())
      return mlir::failure();

    // getMixedSizes/Strides/Offsets return outermost-first; reverse to
    // innermost-first so index 0 = d0 (innermost) and index 3 = repeat.
    llvm::SmallVector<int64_t, 4> sizes = llvm::map_to_vector(
        llvm::reverse(op.getMixedSizes()), [](mlir::OpFoldResult s) {
          return mlir::getConstantIntValue(s).value();
        });
    llvm::SmallVector<int64_t, 4> strides = llvm::map_to_vector(
        llvm::reverse(op.getMixedStrides()), [](mlir::OpFoldResult s) {
          return mlir::getConstantIntValue(s).value();
        });
    llvm::SmallVector<int64_t, 4> offsets = llvm::map_to_vector(
        llvm::reverse(op.getMixedOffsets()), [](mlir::OpFoldResult s) {
          return mlir::getConstantIntValue(s).value();
        });

    // Require a contiguous row-major scan.
    if (!AIEX::isContiguousTransfer(sizes, strides))
      return mlir::failure();

    // Fold d0/d1/d2 into one linear count; keep the repeat dimension intact.
    // Build directly in outermost-first order for the replacement op.
    int64_t N = sizes[0] * sizes[1] * sizes[2];
    llvm::SmallVector<int64_t, 4> newSizesOuter = {sizes[3], 1, 1, N};
    llvm::SmallVector<int64_t, 4> newStridesOuter = {strides[3], 0, 0, 1};

    // getOffsetInBytes() computes: sum(offsets[i] * strides[i] * elemSize).
    // After folding, the intermediate strides become 0, so any non-zero offset
    // in those dimensions would silently contribute 0 bytes.  Preserve the
    // correct start address by collapsing the innermost three offset/stride
    // pairs into a single linear element index at d0.
    int64_t linearOffset = offsets[0] * strides[0] + offsets[1] * strides[1] +
                           offsets[2] * strides[2];
    llvm::SmallVector<int64_t, 4> newOffsetsOuter = {offsets[3], 0, 0,
                                                     linearOffset};

    rewriter.replaceOpWithNewOp<AIEX::NpuDmaMemcpyNdOp>(
        op, op, newOffsetsOuter, newSizesOuter, newStridesOuter);
    return mlir::success();
  }
};
} // namespace

void AIEX::NpuDmaMemcpyNdOp::getCanonicalizationPatterns(
    mlir::RewritePatternSet &results, mlir::MLIRContext *context) {
  results.add<LinearizeContiguousTransfer>(context);
}

// Helper method to check if a requested burst length is supported by the target
// model. Returns an error message if the burst length is not supported or an
// empty option otherwise.
static std::optional<std::string>
checkBurstLength(const xilinx::AIE::AIETargetModel &targetModel,
                 uint32_t requestedBurstLength) {
  if (requestedBurstLength != 0) {
    auto bel = targetModel.getShimBurstEncodingsAndLengths();
    auto pair = llvm::find_if(bel, [=](const std::pair<uint32_t, uint32_t> &p) {
      return p.second == requestedBurstLength;
    });

    if (pair == bel.end()) {
      std::string errorMessage =
          "Requested burst length is not supported by the target. "
          "Supported burst lengths:";

      errorMessage =
          std::accumulate(bel.begin(), bel.end(), errorMessage,
                          [](const std::string &a, auto b) {
                            return a + " " + std::to_string(b.second);
                          });

      return errorMessage;
    }
  }

  return std::nullopt;
}

// Verify the supported scope for a dma_memcpy_nd carrying runtime (SSA)
// offsets/sizes/strides, hard-erroring on any statically-provable violation.
// The scope here is exactly what the dynamic BD encoder (AIEDmaToNpu.cpp
// lowerDynamic) can lower; runtime values are never silently masked.
LogicalResult AIEX::NpuDmaMemcpyNdOp::verifyDynamicSizesStrides(
    const AIE::AIETargetModel &targetModel, mlir::BaseMemRefType buffer,
    AIE::ShimDMAAllocationOp allocOp) {
  // Shim NOC only.
  if (!allocOp)
    return emitOpError(
        "runtime sizes/strides require a shim_dma_allocation to resolve the "
        "tile; none found.");
  AIE::TileOp tile = allocOp.getTileOp();
  // Coordinate-dependent checks must wait until logical tiles are placed.
  if (!tile)
    return success();
  if (!targetModel.isShimNOCTile(tile.getCol(), tile.getRow()))
    return emitOpError(
        "runtime sizes/strides are only supported for shim NOC tile DMAs.");

  // No zero-padding with runtime sizes/strides.
  if (getD0ZeroBefore() || getD1ZeroBefore() || getD2ZeroBefore() ||
      getD0ZeroAfter() || getD1ZeroAfter() || getD2ZeroAfter())
    return emitOpError(
        "zero padding is not supported with runtime sizes/strides.");

  // Per-field runtime values are allowed: any individual size/stride may be an
  // SSA value while others stay constant. Only the runtime-dependent fields
  // need runtime handling; the encoder produces the same word for a constant
  // operand either way, so the static ≡ dynamic byte-identity holds field by
  // field.
  auto sizes = getMixedSizes();
  auto strides = getMixedStrides();

  // The innermost stride may be runtime like any other dimension: the encoder
  // resolves its collapse-to-zero case with a select, and its realizability
  // (unit stride, or granule-aligned) is enforced below for constants and by a
  // host-side check (buildBdWords) for runtime values.

  // (The memref must also trace to a runtime-sequence block argument through
  // static subview/cast offsets; that structural check, with the same clean
  // diagnostic, is enforced by the lowering in AIEDmaToNpu.cpp, which already
  // owns the trace utility. It is not duplicated here to keep the dialect
  // verifier free of the analysis-layer dependency.)

  // A constant size must fit its hardware wrap field (an out-of-range constant
  // is a hard error, never a silent truncation); runtime sizes are guarded at
  // lowering. Bounds are checked on the ENCODED value, matching
  // verifyStridesWraps: d0 wrap scaled to granules (size * elemWidth / gran),
  // iteration wrap biased by -1, d1 a raw element count. Sizes outermost-first.
  DataLayout dataLayout = DataLayout::closest(getOperation());
  uint64_t elemWidth = dataLayout.getTypeSizeInBits(buffer.getElementType());
  uint32_t gran = targetModel.getAddressGenGranularity();
  llvm::SmallVector<mlir::OpFoldResult, 4> sizesRev(llvm::reverse(sizes));
  auto checkSize = [&](mlir::OpFoldResult ofr, int64_t hwVal, int64_t hi,
                       llvm::StringRef what) -> LogicalResult {
    if (!getConstantIntValue(ofr))
      return success();
    if (hwVal < 0 || hwVal > hi)
      return emitOpError(what) << " hardware value " << hwVal
                               << " exceeds hardware range [0:" << hi << "].";
    return success();
  };
  auto hwSize = [&](mlir::OpFoldResult ofr) {
    return getConstantIntValue(ofr).value_or(0);
  };
  int64_t d0Hw = (int64_t)(hwSize(sizesRev[0]) * elemWidth / gran);
  int64_t d1Hw = hwSize(sizesRev[1]);
  int64_t iterRaw = hwSize(sizesRev[3]);
  int64_t iterHw = iterRaw > 1 ? iterRaw - 1 : 0;
  std::optional<int64_t> outerStride = getConstantIntValue(strides.front());
  bool pureRepeat = outerStride && *outerStride == 0;
  AIE::AIETileType tileType =
      targetModel.getTileType(tile.getCol(), tile.getRow());
  int64_t wrapMax = (1LL << targetModel.getDmaBdWrapBits(tileType)) - 1;
  int64_t maxCount = pureRepeat ? targetModel.getMaxRepeatCount() + 1
                                : 1LL << targetModel.getDmaBdIterBits(tileType);
  if (failed(checkSize(sizesRev[0], d0Hw, wrapMax, "d0 size")) ||
      failed(checkSize(sizesRev[1], d1Hw, wrapMax, "d1 size")) ||
      failed(checkSize(sizesRev[3], iterHw, maxCount - 1,
                       pureRepeat ? "repeat count" : "iteration size")))
    return failure();

  // Realizability of the CONSTANT size/stride operands (divisibility +
  // positivity, innermost-first). Runtime operands get a host-side check at
  // lowering time. Shared with the dma_task path.
  llvm::SmallVector<mlir::OpFoldResult, 4> stridesRev(llvm::reverse(strides));
  if (failed(verifyConstBdRealizability(getOperation(), sizesRev, stridesRev,
                                        elemWidth, gran)))
    return failure();

  // Runtime fields are checked at dispatch instead; see buildBdWords.

  auto errorMessage = checkBurstLength(targetModel, getBurstLength());
  if (errorMessage.has_value())
    return emitOpError(errorMessage.value());

  return success();
}

LogicalResult AIEX::NpuDmaMemcpyNdOp::verify() {
  BaseMemRefType buffer = getMemref().getType();
  const auto &targetModel = AIE::getTargetModel(*this);
  auto addressGranularity = targetModel.getAddressGenGranularity();

  if (getOffsetParameterAttr() || getOffsetStateTableIdxAttr()) {
    uint64_t elemBitWidth = buffer.getElementTypeBitWidth();
    if (elemBitWidth == 0 || (elemBitWidth % 8) != 0)
      return emitOpError("offset_parameter requires a whole-byte element type");
  }

  if (getElementTypeBitwidth() > addressGranularity) {
    return emitOpError("Maximum element bit width allowed is ")
           << addressGranularity << "bits. ";
  }
  if (buffer.hasStaticShape() &&
      (buffer.getNumElements() * getElementTypeBitwidth()) <
          addressGranularity) {
    return emitOpError("Minimum data transfer size required is ")
           << addressGranularity << "bits. ";
  }
  bool allStridesConstant = llvm::all_of(getMixedStrides(), [](OpFoldResult s) {
    return getConstantIntValue(s).has_value();
  });
  bool allSizesConstant = llvm::all_of(getMixedSizes(), [](OpFoldResult s) {
    return getConstantIntValue(s).has_value();
  });
  bool allOffsetsConstant = llvm::all_of(getMixedOffsets(), [](OpFoldResult s) {
    return getConstantIntValue(s).has_value();
  });

  bool hasLengthParameter =
      getLengthParameterAttr() || getLengthStateTableIdxAttr();
  // Runtime offsets, sizes and strides lower only through EmitC, which has no
  // scratchpad.
  if (hasLengthParameter &&
      (!allStridesConstant || !allSizesConstant || !allOffsetsConstant))
    return emitOpError(
        "length_parameter requires constant offsets, sizes and strides");

  // The dynamic scope check needs the allocation resolved by verifySymbolUses.
  if (!allStridesConstant || !allSizesConstant || !allOffsetsConstant)
    return success();

  llvm::SmallVector<int64_t, 4> inputSizes =
      llvm::map_to_vector(llvm::reverse(getMixedSizes()), [](OpFoldResult s) {
        return getConstantIntValue(s).value();
      });
  llvm::SmallVector<int64_t, 4> inputStrides =
      llvm::map_to_vector(llvm::reverse(getMixedStrides()), [](OpFoldResult s) {
        return getConstantIntValue(s).value();
      });
  int64_t offset = getOffsetInBytes();

  auto errorMessage = checkBurstLength(targetModel, getBurstLength());
  if (errorMessage.has_value()) {
    return emitOpError(errorMessage.value());
  }

  if (hasLengthParameter) {
    if (failed(AIE::verifyLengthParameter(
            *this, getLengthUnit(), buffer,
            inputSizes[0] * inputSizes[1] * inputSizes[2],
            AIEX::isContiguousTransfer(inputSizes, inputStrides),
            llvm::ArrayRef<int64_t>(inputSizes).take_front(3))))
      return failure();
  }

  // AIE1 does not use the NPU alignment and packet-header checks.
  if (targetModel.getTargetArch() == AIE::AIEArch::AIE1)
    return success();

  if (offset % 4 != 0) {
    return emitOpError("Offset must be 4-byte-aligned.");
  }

  // packet header
  if (auto packetInfo = getPacket()) {
    if (failed(AIE::verifyAssignedPacket(*this, *packetInfo)))
      return failure();
    if (packetInfo->getPktType() > 7)
      return emitOpError("Packet type field can only hold 3 bits.");
    if (packetInfo->assignedId() > 31)
      return emitOpError("Packet ID field can only hold 5 bits.");
  }

  return success();
}

static LogicalResult verifyTransferCoversWholeObjects(
    Operation *transfer, SymbolRefAttr alloc, std::optional<int64_t> moved,
    AIE::ObjectFifoCreateOp fifo, SymbolTableCollection &symbols);

// The verifier-owned collection shares the device symbol table across memcpy
// checks without retaining allocation pointers between verification calls.
LogicalResult
AIEX::NpuDmaMemcpyNdOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  BaseMemRefType buffer = getMemref().getType();
  const auto &targetModel = AIE::getTargetModel(*this);
  bool allStridesConstant = llvm::all_of(getMixedStrides(), [](OpFoldResult s) {
    return getConstantIntValue(s).has_value();
  });
  bool allSizesConstant = llvm::all_of(getMixedSizes(), [](OpFoldResult s) {
    return getConstantIntValue(s).has_value();
  });
  bool allOffsetsConstant = llvm::all_of(getMixedOffsets(), [](OpFoldResult s) {
    return getConstantIntValue(s).has_value();
  });
  bool isDynamic =
      !allStridesConstant || !allSizesConstant || !allOffsetsConstant;

  bool hasLengthParameter =
      getLengthParameterAttr() || getLengthStateTableIdxAttr();
  bool isAIE1 = targetModel.getTargetArch() == AIE::AIEArch::AIE1;
  AIE::DeviceOp dev = getOperation()->getParentOfType<AIE::DeviceOp>();
  if (!dev && isAIE1 && !isDynamic && !hasLengthParameter)
    return success();
  if (dev)
    if (auto fifo = symbolTable.lookupSymbolIn<AIE::ObjectFifoCreateOp>(
            dev, getMetadata().getRootReference());
        fifo &&
        failed(verifyTransferCoversWholeObjects(
            *this, getMetadata(), getStaticBytesStreamed(), fifo, symbolTable)))
      return failure();
  auto allocOp = symbolTable.lookupSymbolIn<AIE::ShimDMAAllocationOp>(
      dev, getMetadata().getRootReference());
  if (AIE::TileOp tile = allocOp ? allocOp.getTileOp() : nullptr) {
    uint32_t numBds = targetModel.getNumBDs(tile.getCol(), tile.getRow());
    if (getId() >= numBds)
      return emitOpError("programs buffer descriptor ID ")
             << getId() << ", but tile (" << tile.getCol() << ", "
             << tile.getRow() << ") has " << numBds << " buffer descriptors";
    // The id must also be in the channel's BD pool (AIE4 shims have two).
    int channel = allocOp.getChannelIndex();
    AIE::DMAChannelDir dir = allocOp.getChannelDir();
    if (!targetModel.isBdInChannelPool(tile.getCol(), tile.getRow(), getId(),
                                       channel, dir)) {
      auto [first, last] = targetModel.getBdIdRangeForChannel(
          tile.getCol(), tile.getRow(), channel, dir);
      return emitOpError("programs buffer descriptor ID ")
             << getId() << ", which is not in the BD pool of "
             << AIE::stringifyDMAChannelDir(dir) << " channel " << channel
             << " of tile (" << tile.getCol() << ", " << tile.getRow()
             << "): ids " << first << " to " << last - 1;
    }
  }
  if (isDynamic)
    return verifyDynamicSizesStrides(targetModel, buffer, allocOp);

  // Static transfers can precede allocation lowering, so defer tile checks
  // until metadata names a shim DMA allocation.
  if (!allocOp)
    return success();
  auto tile = allocOp.getTileOp();
  // Defer coordinate-dependent checks until logical tiles are placed.
  if (!tile) {
    if (isAIE1 && hasLengthParameter)
      return emitOpError("length_parameter is only supported on AIE2 and "
                         "AIE2P devices");
    return success();
  }
  int col = tile.getCol();
  int row = tile.getRow();
  if (hasLengthParameter &&
      failed(AIE::verifyLengthParameterTile(*this, targetModel, col, row)))
    return failure();

  llvm::SmallVector<int64_t, 4> inputSizes =
      llvm::map_to_vector(llvm::reverse(getMixedSizes()), [](OpFoldResult s) {
        return getConstantIntValue(s).value();
      });
  llvm::SmallVector<int64_t, 4> inputStrides =
      llvm::map_to_vector(llvm::reverse(getMixedStrides()), [](OpFoldResult s) {
        return getConstantIntValue(s).value();
      });
  llvm::SmallVector<int64_t, 4> hardwareSizes(4);
  llvm::SmallVector<int64_t, 4> hardwareStrides(4);
  getHardwareStridesWraps(targetModel, getOperation(), col, row, buffer,
                          inputSizes, inputStrides, hardwareSizes,
                          hardwareStrides);

  // dma_memcpy_nd transfers of the form [1, 1, 1, len][0, 0, 0, 1] do not
  // specify any data layout transformation, but simply express a contiguous
  // transfer of `len`. For backwards compatibility, we allow this to proceed
  // even if it exceeds the maximum stride/wrap size of any one dimension,
  // and simply do not lower any data layout transformations, since there is
  // no other way to express this at the dma_memcpy_nd interface otherwise.
  // A contiguous row-major ND access is also exempt from the ND wrap-size
  // limit: aie-dma-to-npu lowers it to linear mode (d0_size=d1_size=0),
  // and LinearizeContiguousTransfer canonicalizes it to explicit linear form.
  bool skipTransformationChecks = AIEX::isLinearModeTransfer(
      targetModel, col, row, inputSizes, inputStrides);
  // An oversized non-contiguous pattern that aie-decompose-large-dma-bd can
  // split into hardware-legal sub-transfers is also allowed to verify: the
  // pass rewrites it before BD lowering. Truly undecomposable patterns (e.g.
  // oversized strides) still fail below. isDecomposableNdDmaPattern
  // suppresses its own diagnostics, so no stray error is emitted for the
  // accepted case.
  llvm::SmallVector<int64_t, 4> inputOffsets =
      llvm::map_to_vector(llvm::reverse(getMixedOffsets()), [](OpFoldResult s) {
        return getConstantIntValue(s).value();
      });
  // aie-decompose-large-dma-bd leaves a transfer with a runtime length
  // alone, so it must be legal as written.
  // AIE1 patterns must fit directly, even when the decomposition pass is
  // scheduled: verification must not rely on it to legalize AIE1 transfers.
  if (!isAIE1 && !hasLengthParameter &&
      AIEX::isDecomposableNdDmaPattern(getOperation(), buffer, targetModel, col,
                                       row, inputOffsets, inputSizes,
                                       inputStrides)) {
    // ok: will be decomposed before lowering
  } else if (failed(verifyStridesWraps(
                 *this, [&] { return emitOpError(); }, buffer, col, row,
                 inputSizes, inputStrides, hardwareSizes, hardwareStrides,
                 skipTransformationChecks))) {
    return failure();
  }

  return success();
}

//===----------------------------------------------------------------------===//
// NpuDmaWaitOp
//===----------------------------------------------------------------------===//

LogicalResult AIEX::NpuDmaWaitOp::verify() {
  AIE::DeviceOp dev = (*this)->getParentOfType<AIE::DeviceOp>();
  // Some passes (e.g. aie-standard-lowering) use aiex ops outside a DeviceOp,
  // so we can't expect the device to always exist.
  if (dev && !dev.lookupSymbol(getSymbol()))
    return emitOpError("couldn't find symbol in parent device");
  return success();
}

//===----------------------------------------------------------------------===//
// NpuPushQueueOp
//===----------------------------------------------------------------------===//

LogicalResult AIEX::NpuPushQueueOp::verify() {
  const auto &targetModel = AIE::getTargetModel(*this);
  if (failed(AIE::verifyDMAChannel(getOperation(), targetModel, getColumn(),
                                   getRow(), getDirection(), getChannel())))
    return failure();
  auto numBds = targetModel.getNumBDs(getColumn(), getRow());
  // bd_id and repeat_count are SSA operands; range-check them only when they
  // are compile-time constants. A runtime repeat_count is checked on the host
  // when lowered (AIEDmaToNpu); a runtime bd_id comes from the tile's BD pool.
  if (std::optional<uint32_t> bdId = getConstantIntOperand(getBdId());
      bdId && *bdId >= numBds)
    return emitOpError("BD ID exceeds the maximum ID.");
  // Stream DMA channels queue only BDs from their own (directed) pool.
  if (std::optional<uint32_t> bdId = getConstantIntOperand(getBdId());
      bdId &&
      AIE::getDMAChannelBundle(getDirection()) == AIE::WireBundle::DMA &&
      !targetModel.isBdInChannelPool(getColumn(), getRow(), *bdId, getChannel(),
                                     getDirection()))
    return emitOpError("BD ID ") << *bdId << " is not accessible from channel ("
                                 << AIE::stringifyDMAChannelDir(getDirection())
                                 << ", " << getChannel() << ")";
  // Control and trace DMA channels have a smaller private pool.
  if (std::optional<uint32_t> bdId = getConstantIntOperand(getBdId());
      bdId &&
      AIE::getDMAChannelBundle(getDirection()) != AIE::WireBundle::DMA &&
      !targetModel.isBdChannelAccessible(getColumn(), getRow(), *bdId,
                                         getChannel(), getDirection()))
    return emitOpError() << "bd_id " << *bdId << " is not in the BD pool of "
                         << AIE::stringifyDMAChannelDir(getDirection())
                         << " channel " << getChannel();
  uint32_t maxRepeat = targetModel.getMaxRepeatCount();
  if (std::optional<uint64_t> repeatCount =
          getConstantInt64Operand(getRepeatCount());
      repeatCount && *repeatCount > maxRepeat)
    return emitOpError("Repeat count exceeds the [0:")
           << maxRepeat << "] range.";
  if (getRepeatStateTableIdxAttr()) {
    AIE::AIEArch arch = targetModel.getTargetArch();
    if (arch != AIE::AIEArch::AIE2 && arch != AIE::AIEArch::AIE2p)
      return emitOpError("repeat_parameter is only supported on AIE2 and "
                         "AIE2P devices");
    if (!targetModel.isShimNOCTile(getColumn(), getRow()) &&
        !targetModel.isMemTile(getColumn(), getRow()))
      return emitOpError("repeat_parameter is only supported on shim NOC "
                         "and mem tiles, got tile (")
             << getColumn() << ", " << getRow() << ")";
    if (getConstantInt64Operand(getRepeatCount()) != uint64_t{0})
      return emitOpError("takes its repeat count from the scratchpad, so its "
                         "repeat_count operand must be 0");
    std::optional<uint32_t> bdId = getConstantIntOperand(getBdId());
    if (!bdId)
      return emitOpError("takes its repeat count from the scratchpad, so its "
                         "bd_id must be a constant");
    if (*bdId % 4 != 0)
      return emitOpError("takes its repeat count from the scratchpad, whose "
                         "update clears the low two bits of the queue word, "
                         "so its bd_id must be a multiple of 4, got ")
             << *bdId;
  }
  return success();
}

//===----------------------------------------------------------------------===//
// NpuWriteBdOp
//===----------------------------------------------------------------------===//

LogicalResult AIEX::NpuSyncOp::verify() {
  for (auto [name, count] : {std::pair{"column_num", getColumnNum()},
                             std::pair{"row_num", getRowNum()}})
    if (std::optional<int64_t> value = getConstantIntValue(count);
        value && *value < 1)
      return emitOpError() << name << " must cover at least one, got "
                           << *value;
  return success();
}

LogicalResult AIEX::NpuWriteBdOp::verify() {
  const auto &targetModel = AIE::getTargetModel(*this);
  auto numBds = targetModel.getNumBDs(getColumn(), getRow());
  bool isLinearTransfer =
      (getD0Size() >= 1) && (getD1Size() == 1) && (getIterationSize() == 0);
  if (getBdId() >= numBds)
    return emitOpError("BD ID exceeds the maximum ID.");
  std::optional<uint32_t> channel = getChannel();
  std::optional<AIE::DMAChannelDir> direction = getDirection();
  if (channel.has_value() != direction.has_value())
    return emitOpError("channel and direction must be given together");
  if (channel && direction) {
    if (*channel >=
        targetModel.getNumDMAChannels(getColumn(), getRow(), *direction))
      return emitOpError() << stringifyDMAChannelDir(*direction) << " channel "
                           << *channel << " does not exist on this tile";
    if (!targetModel.isBdChannelAccessible(getColumn(), getRow(), getBdId(),
                                           *channel, *direction))
      return emitOpError() << "BD ID " << getBdId()
                           << " is not in the BD pool of "
                           << stringifyDMAChannelDir(*direction) << " channel "
                           << *channel;
  } else if (targetModel.hasChannelLocalBdIds(getColumn(), getRow())) {
    return emitOpError("needs a channel and direction: a BD id on this tile "
                       "names a slot of its channel's BD pool");
  }
  // A ControlMM2S or TraceS2MM BD has a layout of its own, without the
  // fields of the tile's data BDs that it lacks: every field the op sets must
  // exist there and fit.
  if (direction &&
      AIE::getDMAChannelBundle(*direction) != AIE::WireBundle::DMA) {
    const AIE::DmaBdLayout *layout =
        targetModel.getDmaBdLayout(getColumn(), getRow(), *direction);
    if (!layout)
      return emitOpError() << "this tile has no buffer descriptor layout for "
                           << stringifyDMAChannelDir(*direction) << " channels";
    struct {
      StringRef name;
      const AIE::DmaBdField &field;
      int64_t value;
    } fields[] = {
        {"buffer_length", layout->bufferLength, getBufferLength()},
        {"enable_packet", layout->enablePacket, getEnablePacket()},
        {"packet_id", layout->packetId, getPacketId()},
        {"packet_type", layout->packetType, getPacketType()},
        {"out_of_order_id", layout->outOfOrderId, getOutOfOrderId()},
        {"d0_size", layout->d0Size, getD0Size()},
        {"d0_stride", layout->d0Stride, getD0Stride()},
        {"d1_size", layout->d1Size, getD1Size()},
        {"d1_stride", layout->d1Stride, getD1Stride()},
        {"d2_size", layout->d2Size, getD2Size()},
        {"d2_stride", layout->d2Stride, getD2Stride()},
        {"d3_stride", layout->d3Stride, getD3Stride().value_or(0)},
        {"iteration_current", layout->iterationCurrent, getIterationCurrent()},
        {"iteration_size", layout->iterationSize, getIterationSize()},
        {"iteration_stride", layout->iterationStride, getIterationStride()},
        {"next_bd", layout->nextBd, getNextBd()},
        {"use_next_bd", layout->useNextBd, getUseNextBd()},
        {"lock_rel_val", layout->lockRelValue, getLockRelVal()},
        {"lock_rel_id", layout->lockRelId, getLockRelId()},
        {"lock_acq_enable", layout->lockAcqEnable, getLockAcqEnable()},
        {"lock_acq_val", layout->lockAcqValue, getLockAcqVal()},
        {"lock_acq_id", layout->lockAcqId, getLockAcqId()},
        {"d0_zero_before", layout->d0ZeroBefore, getD0ZeroBefore()},
        {"d1_zero_before", layout->d1ZeroBefore, getD1ZeroBefore()},
        {"d2_zero_before", layout->d2ZeroBefore, getD2ZeroBefore()},
        {"d0_zero_after", layout->d0ZeroAfter, getD0ZeroAfter()},
        {"d1_zero_after", layout->d1ZeroAfter, getD1ZeroAfter()},
        {"d2_zero_after", layout->d2ZeroAfter, getD2ZeroAfter()},
    };
    for (const auto &f : fields) {
      if (f.value == 0)
        continue;
      if (!f.field.exists())
        return emitOpError()
               << stringifyDMAChannelDir(*direction)
               << " buffer descriptors have no " << f.name << " field";
      if (f.value < 0 || static_cast<uint64_t>(f.value) > f.field.mask())
        return emitOpError()
               << f.name << " exceeds the [0:" << f.field.mask()
               << "] range of " << stringifyDMAChannelDir(*direction)
               << " buffer descriptors";
    }
  }
  if (getPacketId() > 31)
    return emitOpError("Packet ID exceeds the maximum supported by 5 bits.");
  if (getPacketType() > 7)
    return emitOpError("Packet Type exceeds the maximum supported by 3 bits.");
  int64_t oooId = getOutOfOrderId();
  if (oooId < 0 ||
      static_cast<uint64_t>(oooId) > targetModel.getMaxOutOfOrderId())
    return emitOpError("out_of_order_id must be in [0, ")
           << targetModel.getMaxOutOfOrderId() << "].";
  if (oooId != 0 && getEnablePacket() == 0)
    return emitOpError("out_of_order_id requires a packet-enabled BD");

  // Every value on this op is already the hardware-encoded field value (wrap
  // fields unbiased, stepsize fields less the step bias, iteration fields
  // biased actual-1), so a B-bit field's legal range is [0, 2^B - 1].
  AIE::AIETileType tileType = targetModel.getTileType(getColumn(), getRow());
  uint32_t wrapBits = targetModel.getDmaBdWrapBits(tileType);
  uint32_t stepBits = targetModel.getDmaBdStepBits(tileType);
  uint32_t iterBits = targetModel.getDmaBdIterBits(tileType);
  uint32_t maxWrap = wrapBits > 0 ? (1u << wrapBits) - 1 : 0;
  uint32_t maxStep = stepBits > 0 ? (1u << stepBits) - 1 : 0;
  uint32_t maxIter = iterBits > 0 ? (1u << iterBits) - 1 : 0;

  if (!isLinearTransfer && getD0Size() > maxWrap)
    return emitOpError() << "D0 Size exceeds the [0:" << maxWrap << "] range.";
  if (getD0Stride() > maxStep)
    return emitOpError() << "D0 Stride exceeds the [0:" << maxStep
                         << "] range.";
  // BDs without a d0 step field (all AIE4 BDs) always step d0 by one
  // granule, encoded as 0 or as one granule less the bias.
  const AIE::DmaBdLayout *layout = targetModel.getDmaBdLayout(tileType);
  if (layout && !layout->d0Stride.exists() && getD0Size() > 1 &&
      getD0Stride() > 1u - layout->stepBias)
    return emitOpError("D0 Stride must encode a unit step: the BDs of this "
                       "tile have no d0 stride field.");
  if (getD1Size() > maxWrap)
    return emitOpError() << "D1 Size exceeds the [0:" << maxWrap << "] range.";
  if (getD1Stride() > maxStep)
    return emitOpError() << "D1 Stride exceeds the [0:" << maxStep
                         << "] range.";
  if (getD2Stride() > maxStep)
    return emitOpError() << "D2 Stride exceeds the [0:" << maxStep
                         << "] range.";
  if (getIterationSize() > maxIter)
    return emitOpError() << "Iteration Size exceeds the [0:" << maxIter
                         << "] range.";
  if (static_cast<uint32_t>(getIterationStride()) > maxStep)
    return emitOpError() << "Iteration Stride exceeds the [0:" << maxStep
                         << "] range.";
  // buffer_length is the full 32-bit word on a shim NOC tile but only 17 bits
  // on a mem tile and 14 on a core tile, where the packer masks it.
  uint64_t maxLen = targetModel.getDmaBdMaxLen(tileType);
  if (getBufferLength() > maxLen)
    return emitOpError() << "Buffer length exceeds the [0:" << maxLen
                         << "] range.";
  bool hasD3 = getD3Size() || getD3Stride();
  if (hasD3) {
    const AIE::DmaBdLayout *d3Layout =
        targetModel.getDmaBdLayout(getColumn(), getRow());
    if (!d3Layout || !d3Layout->d2Size.exists() || !d3Layout->d3Stride.exists())
      return emitOpError("d3_size/d3_stride need a fourth addressing "
                         "dimension, which this tile's buffer descriptors do "
                         "not have");
    if (getD2Size() > d3Layout->d2Size.mask())
      return emitOpError() << "D2 Size exceeds the [0:"
                           << d3Layout->d2Size.mask() << "] range.";
    if (getD3Stride().value_or(0) > d3Layout->d3Stride.mask())
      return emitOpError() << "D3 Stride exceeds the [0:"
                           << d3Layout->d3Stride.mask() << "] range.";
  }
  if (targetModel.isShimNOCTile(getColumn(), getRow()) && getD2Size() != 0 &&
      !hasD3)
    return emitOpError("ShimTile only supports 3 dimensions of sizes.");
  // DMABDOp::verify() skips BDs inside aiex.dma_configure_task, so their pads
  // are first checked here.
  llvm::SmallVector<std::pair<AIE::DmaBdField, AIE::DmaBdField>, 3> padFields;
  if (layout)
    padFields = layout->padFields();
  uint64_t pads[3][2] = {{getD0ZeroBefore(), getD0ZeroAfter()},
                         {getD1ZeroBefore(), getD1ZeroAfter()},
                         {getD2ZeroBefore(), getD2ZeroAfter()}};
  for (auto [d, pad] : llvm::enumerate(pads)) {
    if (d >= padFields.size()) {
      if (pad[0] || pad[1])
        return emitOpError()
               << "D" << d << " zero padding is not supported on this tile.";
      continue;
    }
    uint32_t maxBefore = padFields[d].first.mask();
    uint32_t maxAfter = padFields[d].second.mask();
    if (pad[0] > maxBefore || pad[1] > maxAfter)
      return emitOpError() << "D" << d
                           << " pad_before/pad_after exceeds the [0:"
                           << (pad[0] > maxBefore ? maxBefore : maxAfter)
                           << "] range.";
  }

  if (!targetModel.isShimNOCTile(getColumn(), getRow()) &&
      getBurstLength() != 0)
    return emitOpError("Only ShimTiles support burst length.");
  auto errorMessage = checkBurstLength(targetModel, getBurstLength());
  if (errorMessage.has_value()) {
    return emitOpError(errorMessage.value());
  }
  if (!targetModel.isShimNOCTile(getColumn(), getRow()) && getAxcache())
    return emitOpError("Only ShimTiles support AxCACHE configuration.");

  return success();
}

uint32_t AIEX::NpuWriteBdOp::getAxcacheOrDefault() {
  return getAxcache().value_or(AIE::getTargetModel(*this).getDefaultAxCache());
}

std::optional<uint32_t> AIEX::getConstantIntOperand(mlir::Value v) {
  if (std::optional<uint64_t> cst = getConstantInt64Operand(v))
    return static_cast<uint32_t>(*cst);
  return std::nullopt;
}

// Widthwise counterpart of getConstantIntOperand; see createConstantArgPlus.
std::optional<uint64_t> AIEX::getConstantInt64Operand(mlir::Value v) {
  // An arith.constant is read in place: the generic match folds the op, which
  // dominates translating a sequence of a million writes.
  if (auto constant = v.getDefiningOp<arith::ConstantOp>())
    if (auto attr = dyn_cast<IntegerAttr>(constant.getValue()))
      return attr.getValue().getZExtValue();
  mlir::APInt cst;
  if (!mlir::matchPattern(v, mlir::m_ConstantInt(&cst)))
    return std::nullopt;
  return cst.getZExtValue();
}

mlir::Value AIEX::createConstantI32(mlir::OpBuilder &builder,
                                    mlir::Location loc, uint32_t value) {
  return arith::ConstantOp::create(
      builder, loc, builder.getI32IntegerAttr(static_cast<int32_t>(value)));
}

mlir::Value AIEX::createConstantArgPlus(mlir::OpBuilder &builder,
                                        mlir::Location loc, uint64_t value) {
  if (value <= std::numeric_limits<uint32_t>::max())
    return createConstantI32(builder, loc, static_cast<uint32_t>(value));
  return arith::ConstantOp::create(
      builder, loc,
      IntegerAttr::get(builder.getIntegerType(64),
                       static_cast<int64_t>(value)));
}

//===----------------------------------------------------------------------===//
// Buffer-relative runtime writes
//===----------------------------------------------------------------------===//

// DataLayout's default queries abort for types without a builtin layout or a
// type interface; a legal memref element (such as another memref) need not have
// either. Check component types before querying composite builtin layouts too.
static bool hasQueryableStorageLayout(Type type) {
  if (type.isIntOrFloat() || isa<IndexType, DataLayoutTypeInterface>(type))
    return true;
  if (auto vector = dyn_cast<VectorType>(type))
    return hasQueryableStorageLayout(vector.getElementType());
  if (auto complex = dyn_cast<ComplexType>(type))
    return hasQueryableStorageLayout(complex.getElementType());
  return false;
}

// Match BufferOp's allocation convention without an unchecked shape product or
// a fixed-size conversion of scalable element storage.
static std::optional<uint64_t>
getStaticMemRefStorageBytes(MemRefType type, const DataLayout &layout) {
  if (!type || !type.hasStaticShape() ||
      !hasQueryableStorageLayout(type.getElementType()))
    return std::nullopt;
  if (auto vector = dyn_cast<VectorType>(type.getElementType())) {
    // The default vector layout uses a signed getNumElements(), then unsigned
    // innermost-dimension padding and bit products. Guard that query itself.
    if (vector.isScalable() || vector.getRank() == 0)
      return std::nullopt;
    int64_t elements = 1;
    for (int64_t dim : vector.getShape()) {
      auto product = llvm::checkedMul(elements, dim);
      if (!product)
        return std::nullopt;
      elements = *product;
    }
    uint64_t inner = vector.getShape().back();
    auto padded = llvm::checkedMulUnsigned(
        static_cast<uint64_t>(elements) / inner, llvm::PowerOf2Ceil(inner));
    llvm::TypeSize bits = layout.getTypeSizeInBits(vector.getElementType());
    if (!padded || bits.isScalable() ||
        !llvm::checkedMulUnsigned(*padded, bits.getFixedValue()))
      return std::nullopt;
  }
  llvm::TypeSize elementBytes = layout.getTypeSize(type.getElementType());
  if (elementBytes.isScalable())
    return std::nullopt;
  if (llvm::is_contained(type.getShape(), int64_t{0}))
    return 0;
  uint64_t bytes = elementBytes.getFixedValue();
  for (int64_t dim : type.getShape()) {
    auto product = llvm::checkedMulUnsigned(bytes, static_cast<uint64_t>(dim));
    if (!product)
      return std::nullopt;
    bytes = *product;
  }
  return bytes;
}

template <typename OpTy>
static LogicalResult verifyBufferWriteScope(OpTy op) {
  if (op.getBuffer() && !op->template getParentOfType<AIE::DeviceOp>())
    return op.emitOpError("must be inside a device when buffer is present");
  return success();
}

template <typename OpTy>
static LogicalResult
verifyBufferWrite(OpTy op, std::optional<uint32_t> wordOffset,
                  uint64_t writeBytes, AIE::NamedOpTableCollection &names) {
  auto bufferAttr = op.getBufferAttr();
  if (!bufferAttr)
    return success();
  if (!wordOffset)
    return op.emitOpError("address must be constant when buffer is present");
  auto device = op->template getParentOfType<AIE::DeviceOp>();
  if (!device)
    return op.emitOpError("must be inside a device when buffer is present");
  // The device's region verifier owns the index and has verified all child
  // invariants before dispatching these graph-dependent checks.
  auto buffer = names.lookupIn<AIE::BufferOp>(device, bufferAttr.getAttr());
  if (!buffer)
    return op.emitOpError()
           << "buffer '" << bufferAttr.getValue() << "' not found in device";
  auto bufferBytes = getStaticMemRefStorageBytes(buffer.getType(),
                                                 DataLayout::closest(buffer));
  if (!bufferBytes)
    return op.emitOpError(
        "referenced buffer must have a static, fixed-size storage extent "
        "representable in 64 bits");

  uint64_t offsetBytes = uint64_t{*wordOffset} * sizeof(uint32_t);
  auto end = llvm::checkedAddUnsigned(offsetBytes, writeBytes);
  if (!end)
    return op.emitOpError("buffer-relative write range overflows 64-bit bytes");
  if (*end > *bufferBytes)
    return op.emitOpError() << "write range [" << offsetBytes << ", " << *end
                            << ") exceeds buffer @" << bufferAttr.getValue()
                            << " size " << *bufferBytes << " bytes";

  auto tile = buffer.getTileLike();
  const auto &targetModel = device.getTargetModel();
  uint64_t memoryBytes = tile.isMemTile() ? targetModel.getMemTileSize()
                                          : targetModel.getLocalMemorySize();
  uint64_t start = offsetBytes;
  if (auto base = buffer.getAddress()) {
    if (*base < 0)
      return op.emitOpError("referenced buffer address must be nonnegative");
    start += static_cast<uint64_t>(*base);
    if (start % sizeof(uint32_t) != 0)
      return op.emitOpError() << "resolved buffer write address " << start
                              << " is not 4-byte aligned";
  }
  // An unassigned base can only move the interval upward. Check this necessary
  // bound now, and the resolved interval when address assignment runs.
  auto memoryEnd = llvm::checkedAddUnsigned(start, writeBytes);
  if (!memoryEnd)
    return op.emitOpError("resolved buffer write range overflows 64-bit bytes");
  if (*memoryEnd > memoryBytes)
    return op.emitOpError()
           << "write range [" << start << ", " << *memoryEnd
           << ") exceeds tile data memory size " << memoryBytes << " bytes";
  return success();
}

//===----------------------------------------------------------------------===//
// NpuWrite32Op
//===----------------------------------------------------------------------===//

LogicalResult AIEX::NpuWrite32Op::verify() {
  return verifyBufferWriteScope(*this);
}

LogicalResult
AIEX::NpuWrite32Op::verifyNamedOpUses(AIE::NamedOpTableCollection &names) {
  if (!getBuffer())
    return success();
  return verifyBufferWrite(*this, getConstantIntOperand(getAddress()),
                           sizeof(uint32_t), names);
}

template <typename T>
static std::optional<uint32_t>
getAbsoluteAddress(T *op, uint32_t addressOffset,
                   const AIE::NamedOpTable *names) {
  AIE::DeviceOp device =
      op->getOperation()->template getParentOfType<AIE::DeviceOp>();
  if (!device) {
    op->emitError("Must be inside a device.");
    return std::nullopt;
  }
  const AIE::AIETargetModel &tm = device.getTargetModel();

  uint32_t address = 0;

  // If blockwrite references a buffer, the given address is understood to be
  // relative to the buffer's start address.
  if (auto bufferSym = op->getBuffer()) {
    AIE::BufferOp buffer =
        names ? names->lookup<AIE::BufferOp>(op->getBufferAttr().getAttr())
              : AIE::lookupNamedOpIn<AIE::BufferOp>(device, *bufferSym);
    if (!buffer) {
      op->emitError() << "buffer '" << *bufferSym << "' not found in device";
      return std::nullopt;
    }

    auto bufferAddress = buffer.getAddress();
    if (!bufferAddress) {
      mlir::InFlightDiagnostic err =
          op->emitError("referenced buffer must have address assigned");
      err.attachNote(buffer.getLoc()) << "This buffer must have an address.";
      return std::nullopt;
    }

    int col = buffer.getTileOp().getCol();
    int row = buffer.getTileOp().getRow();
    address = tm.getTileAddress(col, row) + tm.getDataMemoryOffset(col, row) +
              static_cast<uint32_t>(*bufferAddress) +
              addressOffset * sizeof(uint32_t);
  } else { // otherwise, the given address is absolute
    address = addressOffset;
    std::optional<uint32_t> col = op->getColumn();
    std::optional<uint32_t> row = op->getRow();
    if (col && row) {
      // If col and row are set, only the lower 20 bits of the address are
      // used, and col and row dictate the upper bits (ignored). The offset thus
      // reaches only the first 1 MiB of the tile; AIE4 memtile data memory
      // (above 1 MiB of its 5 MiB window) needs a buffer or absolute address.
      address = tm.getTileAddress(*col, *row) | (address & 0xfffff);
    }
  }

  return address;
}

std::optional<uint32_t>
AIEX::NpuWrite32Op::getAbsoluteAddress(const AIE::NamedOpTable *names) {
  std::optional<uint32_t> addressOffset = getConstantIntOperand(getAddress());
  if (!addressOffset)
    return std::nullopt;
  return ::getAbsoluteAddress(this, *addressOffset, names);
}

//===----------------------------------------------------------------------===//
// NpuAddressPatchOp
//===----------------------------------------------------------------------===//

LogicalResult AIEX::NpuAddressPatchOp::verify() {
  // A runtime register address (addr_val) is meaningful only on the EmitC (C++
  // TXN) target; the constant `addr` still carries the fallback / static value.
  // The static binary target checks for the operand and diagnoses it there.
  if (getAddrVal() && !getAddrVal().getType().isInteger(32))
    return emitOpError("addr_val must be an i32 value");
  if (getArgIdx().has_value() == static_cast<bool>(getBuffer()))
    return emitOpError("must name the host buffer either by the 'arg_idx' "
                       "attribute or by the 'buffer' operand, not both and not "
                       "neither");
  return success();
}

//===----------------------------------------------------------------------===//
// NpuUpdateFromScratchpadOp
//===----------------------------------------------------------------------===//

std::optional<uint32_t> AIEX::NpuUpdateFromScratchpadOp::getAbsoluteAddress(
    const AIE::NamedOpTable *names) {
  return ::getAbsoluteAddress(this, getAddress(), names);
}

LogicalResult AIEX::NpuUpdateFromScratchpadOp::verify() {
  // StateTable has at most 32 entries (32-bit words).
  constexpr uint32_t kMaxStateTableEntries = 32;
  if (getStateTableIdx() >= kMaxStateTableEntries)
    return emitOpError("state_table_idx ")
           << static_cast<uint32_t>(getStateTableIdx())
           << " exceeds maximum StateTable index ("
           << (kMaxStateTableEntries - 1) << ").";

  // NpuCreateScratchpadOp::verify() bounds the state_table_idx.
  return success();
}

//===----------------------------------------------------------------------===//
// NpuCreateScratchpadOp
//===----------------------------------------------------------------------===//

LogicalResult AIEX::NpuCreateScratchpadOp::verify() {
  // Only usage_type == 0 is currently supported by firmware.
  if (getUsageType() != 0) {
    return emitOpError("usage_type must be 0 (got ")
           << static_cast<uint32_t>(getUsageType())
           << "); other layouts are not supported.";
  }

  // The StateTable layout (usage_type 0) has a max of 32 32-bit-word entries,
  // i.e. a maximum total scratchpad size of 128 bytes.
  constexpr uint32_t kMaxScratchpadSizeBytes = 128;
  if (getSize() == 0) {
    return emitOpError("size must be greater than 0.");
  }
  if (getSize() % 4 != 0) {
    return emitOpError("size (")
           << getSize() << ") must be a multiple of 4 bytes.";
  }
  if (getSize() > kMaxScratchpadSizeBytes) {
    return emitOpError("size (")
           << getSize() << " bytes) exceeds maximum scratchpad size of "
           << kMaxScratchpadSizeBytes << " bytes.";
  }

  // Scratchpads are far rarer than the updates they bound, and an op verifier
  // runs after every pass, so the block scan belongs on this side.
  uint32_t numEntries = getSize() / 4;
  if (Block *block = (*this)->getBlock()) {
    for (auto updateOp : block->getOps<AIEX::NpuUpdateFromScratchpadOp>()) {
      if (updateOp.getStateTableIdx() < numEntries)
        continue;
      return updateOp.emitOpError("state_table_idx ")
             << static_cast<uint32_t>(updateOp.getStateTableIdx())
             << " is out of bounds for scratchpad of size " << getSize()
             << " bytes (" << numEntries << " entries) created by "
             << (*this)->getName() << ".";
    }
  }

  // At most one create_scratchpad may appear per runtime sequence. Walk the
  // parent RuntimeSequenceOp to check; only report from the duplicate (i.e.
  // the op that is NOT the first occurrence) to avoid emitting the same error
  // twice.
  auto runtimeSeq = getOperation()->getParentOfType<AIE::RuntimeSequenceOp>();
  if (!runtimeSeq) {
    return success();
  }

  NpuCreateScratchpadOp firstSeen;
  runtimeSeq.walk([&](NpuCreateScratchpadOp op) {
    firstSeen = op;
    return WalkResult::interrupt();
  });
  if (firstSeen != *this) {
    InFlightDiagnostic diag =
        emitOpError("only one 'aiex.npu.create_scratchpad' is allowed per "
                    "runtime sequence");
    diag.attachNote(firstSeen.getLoc())
        << "previous 'aiex.npu.create_scratchpad' here";
    return diag;
  }

  return success();
}

//===----------------------------------------------------------------------===//
// NpuMaskWrite32Op
//===----------------------------------------------------------------------===//

LogicalResult AIEX::NpuMaskWrite32Op::verify() {
  return verifyBufferWriteScope(*this);
}

LogicalResult
AIEX::NpuMaskWrite32Op::verifyNamedOpUses(AIE::NamedOpTableCollection &names) {
  if (!getBuffer())
    return success();
  return verifyBufferWrite(*this, getConstantIntOperand(getAddress()),
                           sizeof(uint32_t), names);
}

std::optional<uint32_t>
AIEX::NpuMaskWrite32Op::getAbsoluteAddress(const AIE::NamedOpTable *names) {
  std::optional<uint32_t> addressOffset = getConstantIntOperand(getAddress());
  if (!addressOffset)
    return std::nullopt;
  return ::getAbsoluteAddress(this, *addressOffset, names);
}

//===----------------------------------------------------------------------===//
// NpuMaskPollOp
//===----------------------------------------------------------------------===//

LogicalResult AIEX::NpuMaskPollOp::verify() {
  return verifyBufferWriteScope(*this);
}

LogicalResult
AIEX::NpuMaskPollOp::verifyNamedOpUses(AIE::NamedOpTableCollection &names) {
  if (!getBuffer())
    return success();
  return verifyBufferWrite(*this, getConstantIntOperand(getAddress()),
                           sizeof(uint32_t), names);
}

std::optional<uint32_t>
AIEX::NpuMaskPollOp::getAbsoluteAddress(const AIE::NamedOpTable *names) {
  std::optional<uint32_t> addressOffset = getConstantIntOperand(getAddress());
  if (!addressOffset)
    return std::nullopt;
  return ::getAbsoluteAddress(this, *addressOffset, names);
}

//===----------------------------------------------------------------------===//
// NpuBlockWriteOp
//===----------------------------------------------------------------------===//

LogicalResult AIEX::NpuBlockWriteOp::verify() {
  return verifyBufferWriteScope(*this);
}

LogicalResult
AIEX::NpuBlockWriteOp::verifyNamedOpUses(AIE::NamedOpTableCollection &names) {
  if (!getBuffer())
    return success();
  auto type = dyn_cast<MemRefType>(getData().getType());
  DataLayout layout = DataLayout::closest(*this);
  auto bytes = getStaticMemRefStorageBytes(type, layout);
  if (!bytes)
    return emitOpError("payload must have a static, fixed-size storage extent "
                       "representable in 64 bits when buffer is present");
  llvm::TypeSize elementBits = layout.getTypeSizeInBits(type.getElementType());
  if (elementBits.isScalable() || elementBits.getFixedValue() != 32)
    return emitOpError(
        "payload must have 32-bit elements when buffer is present");
  return verifyBufferWrite(*this, getAddress(), *bytes, names);
}

std::optional<uint32_t>
AIEX::NpuBlockWriteOp::getAbsoluteAddress(const AIE::NamedOpTable *names) {
  return ::getAbsoluteAddress(this, getAddress(), names);
}

DenseIntElementsAttr AIEX::NpuBlockWriteOp::getDataWords() {
  Value memref = this->getData();
  DataLayout dataLayout = DataLayout::closest(*this);
  int64_t width = dataLayout.getTypeSizeInBits(
      cast<MemRefType>(memref.getType()).getElementType());
  if (width != 32) {
    emitWarning("Only 32-bit data type is supported for now");
    return nullptr;
  }

  memref::GetGlobalOp getGlobal = memref.getDefiningOp<memref::GetGlobalOp>();
  if (!getGlobal) {
    emitError("Only MemRefs from memref.get_global are supported");
    return nullptr;
  }

  auto global = dyn_cast_if_present<memref::GlobalOp>(
      (*this)->getParentOfType<AIE::DeviceOp>().lookupSymbol(
          getGlobal.getName()));
  if (!global) {
    emitError("Global symbol not found");
    return nullptr;
  }

  auto initVal = global.getInitialValue();
  if (!initVal) {
    emitError("Global symbol has no initial value");
    return nullptr;
  }

  auto data = dyn_cast<DenseIntElementsAttr>(*initVal);
  if (!data) {
    emitError("Global symbol initial value is not a dense int array");
    return nullptr;
  }

  return data;
}

//===----------------------------------------------------------------------===//
// DMAConfigureTaskOp
//===----------------------------------------------------------------------===//

AIE::DMABDOp AIEX::DMAConfigureTaskOp::getFirstBd() {
  Region &body = getBody();
  if (body.empty()) {
    return nullptr;
  }
  auto bd_ops = body.front().getOps<AIE::DMABDOp>();
  if (bd_ops.empty() && body.front().getNumSuccessors() == 1) {
    // Allow the first block to be empty and point to the entry point of the
    // chain. This allows for specifying cyclying BD chains (infinite loops)
    // within the constraints of MLIR syntax.
    Block &chain_entry = *body.front().getSuccessor(0);
    bd_ops = chain_entry.getOps<AIE::DMABDOp>();
  }
  if (bd_ops.empty()) {
    return nullptr;
  }
  return *bd_ops.begin();
}

LogicalResult
AIEX::DMAConfigureTaskOp::canonicalize(AIEX::DMAConfigureTaskOp op,
                                       PatternRewriter &rewriter) {
  // Remove blocks that contain nothing but a terminator
  Region &body = op.getBody();
  bool did_rewrite = false;
  for (auto &block : body) {
    if (block.empty()) {
      continue;
    }
    auto ops_it = block.without_terminator();
    if (std::distance(ops_it.begin(), ops_it.end()) == 0) {
      rewriter.eraseOp(block.getTerminator());
      did_rewrite = true;
    }
  }
  if (did_rewrite) {
    return success();
  }
  return failure();
}

// Enforce the per-BD ND access-pattern limit for BDs nested inside a
// runtime-sequence DMA task. The AIE::DMABDOp verifier skips these BDs (their
// parent is a DMA task op, not a *DMAOp), so this is the only check of the BD
// dimension count on the runtime-sequence path.
//
// Every AIE2/AIE2P DMA BD register file carries getBDMaxDims ND address
// dimensions (D0..) plus one separate iteration/repeat dimension: a core/shim
// BD has D0..D2 + iteration, a MemTile BD has D0..D3 + iteration. On this path
// aiex.shim_dma_single_bd_task hoists the leading tap dimension into that
// iteration register, so a shim/core BD may carry one dimension beyond its ND
// access limit (3 + 1). A MemTile is not given the +1: AIEDMATasksToNPU maps
// the 4th task dimension onto the iteration register for every tile type and
// caps the total at 4, which the MemTile's 4 ND dimensions already reach. Both
// branches therefore land on the same uniform 4-dimension cap enforced later by
// AIEDMATasksToNPU.
//
// A BD whose sizes and strides are all constant may give more: every dimension
// past the third is an iteration dimension, and aie-decompose-large-dma-bd
// splits them off into descriptors of 4. With a runtime value among them it
// cannot, so the cap applies here.
//
// A BD's `iteration` attribute claims that iteration register itself, so its
// sizes/strides must leave it free: one dimension fewer, with no splitting.
static LogicalResult
verifyTaskBDDimensions(const AIE::AIETargetModel &targetModel, int col, int row,
                       Region &body) {
  size_t maxNDims = targetModel.getBDMaxDims(col, row);
  // The leading dim is hoisted into the iteration/repeat register, on top of a
  // d3 where the BD has one.
  if (!targetModel.isMemTile(col, row) ||
      targetModel.hasBdD3AddressDim(col, row))
    ++maxNDims;
  LogicalResult result = success();
  body.walk([&](AIE::DMABDOp bd) {
    // The BD's own verifier skips it here, so nothing has yet established that
    // its mixed sizes/strides lists are safe to read.
    if (failed(bd.verifyMixedSizesAndStrides())) {
      result = failure();
      return;
    }
    if (failed(
            AIE::verifyDMABDIteration(bd, targetModel.getTileType(col, row)))) {
      result = failure();
      return;
    }
    size_t numDims = bd.getMixedSizes().size();
    if (bd.getIteration()) {
      if (numDims + 1 > maxNDims) {
        bd.emitOpError() << "Cannot give more than "
                         << std::to_string(maxNDims - 1)
                         << " dimensions for step sizes and wraps alongside "
                            "the iteration attribute on this tile (got "
                         << std::to_string(numDims) << " dimensions).";
        result = failure();
      }
      return;
    }
    auto isConstant = [](OpFoldResult v) {
      return getConstantIntValue(v).has_value();
    };
    if (numDims > maxNDims && llvm::all_of(bd.getMixedSizes(), isConstant) &&
        llvm::all_of(bd.getMixedStrides(), isConstant))
      return;
    if (numDims > maxNDims) {
      bd.emitOpError() << "Cannot give more than " << std::to_string(maxNDims)
                       << " dimensions for step sizes and wraps on this tile "
                          "(got "
                       << std::to_string(numDims) << " dimensions).";
      result = failure();
    }
  });
  return result;
}

LogicalResult AIEX::DMAConfigureTaskOp::verify() {
  if (failed(AIE::verifyDMAChannel(getOperation(), getTileLike(),
                                   getDirection(), getChannel())))
    return failure();
  const AIE::AIETargetModel &targetModel = AIE::getTargetModel(getOperation());
  // Skip the per-BD dimension check on an unplaced (logical) tile: the ND limit
  // is a function of the tile's placed coordinates, which are not yet known.
  // The verifier runs again on the concrete tile once placement resolves it.
  std::optional<int> col = getTileLike().tryGetCol();
  std::optional<int> row = getTileLike().tryGetRow();
  if (col && row &&
      failed(verifyTaskBDDimensions(targetModel, *col, *row, getBody())))
    return failure();
  Region &body = getBody();
  // This is a layering violation on the DMABDOps, but they are never verified
  // otherwise Because DMAConfigureTaskOps are not yet merged into the AIE
  // dialect. The normal DMABDOp verify operation will skip over any BD inside
  // a DMAConfigureTaskOp
  if (failed(AIE::verifyAssignedPacket(*this, getPacketAttr())))
    return failure();
  LogicalResult result = success();
  bool taskHasPacket = getPacket().has_value();
  llvm::SmallVector<AIE::DMABDOp> bds;
  for (auto &block : body) {
    if (block.empty()) {
      continue;
    }
    if (block.hasNoPredecessors() && !block.isEntryBlock()) {
      auto error = block.getTerminator()->emitError(
          "Block ending in this terminator does not form a chain with "
          "entry block.");
      return failure();
    }

    const AIE::AIETargetModel &targetModel =
        AIE::getTargetModel(getOperation());

    block.walk([&](AIE::DMABDOp bd) {
      if (bd.getBurstLength() != 0 &&
          !targetModel.isShimNOCTile(getTileID().col, getTileID().row)) {
        bd.emitOpError("Burst length is only supported in Shim NOC tiles that "
                       "are connected to the memory-mapped NOC.");
        result = failure();
      }
      // DMABDOp::verify skips task BDs, so validate their packet header and
      // out_of_order_id here too.
      if (failed(AIE::verifyAssignedPacket(
              bd, bd.getPacket().value_or(AIE::PacketInfoAttr()))) ||
          failed(AIE::verifyDMABDOutOfOrderId(bd, taskHasPacket)) ||
          failed(bd.verifyTransferInBounds()))
        result = failure();
      bds.push_back(bd);
    });
  }
  // Only a memtile's low-numbered channels reach its neighbors' buffers and
  // locks; the rest are local only, as in aie.memtile_dma.
  bool onMemTile = col && row && targetModel.isMemTile(*col, *row);
  uint32_t adjacentChannels =
      onMemTile ? targetModel.getMaxChannelNumForAdjacentMemTile(*col, *row)
                : 0;
  if (onMemTile && static_cast<uint32_t>(getChannel()) >= adjacentChannels) {
    auto isNonLocal = [&](AIE::TileLike tile) {
      // Pinned logical and physical tiles can denote the same location. Defer
      // the check until placement if the resource's coordinates are unknown.
      auto resourceCol = tile.tryGetCol();
      auto resourceRow = tile.tryGetRow();
      return resourceCol && resourceRow &&
             (*resourceCol != *col || *resourceRow != *row);
    };
    body.walk([&](Operation *op) {
      Operation *resource = nullptr;
      AIE::TileLike resourceTile;
      StringRef what;
      if (auto bd = dyn_cast<AIE::DMABDOp>(op)) {
        auto buffer = bd.getBuffer().getDefiningOp<AIE::BufferOp>();
        if (!buffer)
          return;
        resource = buffer;
        resourceTile = buffer.getTileLike();
        what = "buffer";
      } else if (auto useLock = dyn_cast<AIE::UseLockOp>(op)) {
        auto lock = useLock.getLock().getDefiningOp<AIE::LockOp>();
        if (!lock) {
          useLock.emitOpError()
              << "requires a lock defined by aie.lock in a task on memtile DMA "
                 "channel "
              << getChannel();
          result = failure();
          return;
        }
        resource = lock;
        resourceTile = lock.getTileLike();
        what = "lock";
      } else {
        return;
      }
      // aie.buffer and aie.lock reject a tile operand that is not a tile, but
      // they may be verified after this task: they can follow the runtime
      // sequence, and a buffer can sit inside the task body.
      if (!resourceTile) {
        op->emitOpError() << "uses a " << what
                          << " whose tile operand is not a tile";
        result = failure();
        return;
      }
      if (!isNonLocal(resourceTile))
        return;
      InFlightDiagnostic err = op->emitOpError()
                               << "is in a task on memtile DMA channel "
                               << getChannel()
                               << " and attempts to access a non-local " << what
                               << "; only channels below " << adjacentChannels
                               << " reach neighboring tiles";
      err.attachNote(resource->getLoc()) << what;
      result = failure();
    });
  }
  if (getOutOfOrder()) {
    // Out-of-order mode rejects task completion token (bits are aliased).
    if (getIssueToken()) {
      auto err =
          emitOpError("out_of_order channel cannot issue a completion token");
      err.attachNote() << "set issue_token = false on this out-of-order task";
      result = failure();
    }
    if (failed(AIE::verifyOutOfOrderChannel(
            getOperation(), getDirection(), getOutOfOrder(),
            llvm::ArrayRef<AIE::DMABDOp>(bds),
            /*packetEnabledByContext=*/taskHasPacket)))
      result = failure();
  }
  return result;
}

LogicalResult AIEX::ReserveBdIdsOp::verify() {
  if (!isa_and_nonnull<AIE::TileLike>(getTile().getDefiningOp()))
    return emitOpError("reserves buffer descriptor ids of a value that is no "
                       "tile");
  llvm::SmallDenseSet<int32_t> seen;
  for (int32_t id : getIds()) {
    if (id < 0)
      return emitOpError("reserves the negative buffer descriptor id ") << id;
    if (!seen.insert(id).second)
      return emitOpError("reserves buffer descriptor id ") << id << " twice";
  }
  // A placed tile's ids are checked against its table; a logical one's once
  // placed, by the placers' charge.
  if (auto tile = dyn_cast_or_null<AIE::TileOp>(getTile().getDefiningOp())) {
    int32_t bds =
        AIE::getTargetModel(*this).getNumBDs(tile.getCol(), tile.getRow());
    for (int32_t id : getIds())
      if (id >= bds)
        return emitOpError("reserves buffer descriptor id ")
               << id << ", past the " << bds << " of tile (" << tile.getCol()
               << ", " << tile.getRow() << ")";
  }
  return success();
}

// Reservations and releases of one tile and ids nest, as brackets do. A tile
// is its coordinates where it has them and its ids a set, as BD assignment
// holds them.
static int bracketOf(Operation *op, Value tile, ArrayRef<int32_t> ids) {
  auto same = [&](Value other, ArrayRef<int32_t> otherIds) {
    auto a = dyn_cast_or_null<AIE::TileLike>(tile.getDefiningOp());
    auto b = dyn_cast_or_null<AIE::TileLike>(other.getDefiningOp());
    bool sameTile = tile == other;
    if (a && b) {
      std::optional<int> ac = a.tryGetCol(), ar = a.tryGetRow();
      std::optional<int> bc = b.tryGetCol(), br = b.tryGetRow();
      sameTile |= ac && ar && ac == bc && ar == br;
    }
    SmallVector<int32_t> mine(ids), theirs(otherIds);
    llvm::sort(mine);
    llvm::sort(theirs);
    return sameTile && mine == theirs;
  };
  if (auto reserve = dyn_cast<AIEX::ReserveBdIdsOp>(op);
      reserve && same(reserve.getTile(), reserve.getIds()))
    return 1;
  if (auto release = dyn_cast<AIEX::ReleaseBdIdsOp>(op);
      release && same(release.getTile(), release.getIds()))
    return -1;
  return 0;
}

AIEX::ReleaseBdIdsOp AIEX::ReserveBdIdsOp::getRelease() {
  int open = 1;
  for (Operation *op = getOperation()->getNextNode(); op;
       op = op->getNextNode())
    if ((open += bracketOf(op, getTile(), getIds())) == 0)
      return cast<ReleaseBdIdsOp>(op);
  return {};
}

AIEX::ReserveBdIdsOp AIEX::ReleaseBdIdsOp::getReservation() {
  int closed = 1;
  for (Operation *op = getOperation()->getPrevNode(); op;
       op = op->getPrevNode())
    if ((closed -= bracketOf(op, getTile(), getIds())) == 0)
      return cast<ReserveBdIdsOp>(op);
  return {};
}

LogicalResult AIEX::ReleaseBdIdsOp::verify() {
  if (!isa_and_nonnull<AIE::TileLike>(getTile().getDefiningOp()))
    return emitOpError("releases buffer descriptor ids of a value that is no "
                       "tile");
  if (getReservation())
    return success();
  return emitOpError("releases buffer descriptor ids no open "
                     "aiex.reserve_bd_ids of this tile before it in its "
                     "block reserves");
}

LogicalResult AIEX::DMAStartTaskOp::verify() {
  if (getRepeatCountAttr() && getRepeatCountVal())
    return emitOpError(
        "takes repeat_count or a runtime repeat count, not both");
  if (IntegerAttr rc = getRepeatCountAttr(); rc && rc.getInt() < 0)
    return emitOpError("repeat_count must be non-negative, got ")
           << rc.getInt();
  if (hasRepeatParameter() && (getRepeatCountAttr() || getRepeatCountVal()))
    return emitOpError("takes a repeat_parameter or a repeat count, not both");
  if (getRepeatParameterAttr() && getRepeatStateTableIdxAttr())
    return emitOpError("takes repeat_parameter or repeat_state_table_idx, "
                       "not both");
  return success();
}

LogicalResult AIEX::DMAFreeTaskOp::verify() {
  auto sequence = (*this)->getParentOfType<AIE::RuntimeSequenceOp>();
  for (Value dependency : getDependencies()) {
    if (dependency == getTask())
      return emitOpError("lists its own task after `after`; an await of the "
                         "task itself releases its ids");
    Operation *owner = dependency.getParentRegion()->getParentOp();
    if (owner != sequence.getOperation() &&
        owner->getParentOfType<AIE::RuntimeSequenceOp>() != sequence)
      return emitOpError("lists after `after` a value from outside its "
                         "runtime sequence");
    // Awaited on every path: in this free's block or an enclosing one, before
    // the op holding the free there.
    if (llvm::none_of(dependency.getUsers(), [&](Operation *user) {
          auto await = dyn_cast<DMAAwaitTaskOp>(user);
          if (!await)
            return false;
          Operation *held = await->getBlock()->findAncestorOpInBlock(**this);
          return held && await->isBeforeInBlock(held);
        }))
      return emitOpError("lists a task after `after` that no "
                         "aiex.dma_await_task before it awaits on every path");
  }
  return success();
}

std::optional<int64_t> AIEX::DMAConfigureTaskForOp::getStaticBytesStreamed() {
  int64_t starts = 0;
  for (Operation *user : getResult().getUsers()) {
    auto start = dyn_cast<AIEX::DMAStartTaskOp>(user);
    if (!start) {
      if (isa<AIEX::DMAAwaitTaskOp, AIEX::DMAFreeTaskOp>(user))
        continue;
      // The task value is forwarded (a branch operand, a call, ...), so its
      // starts elsewhere can't be counted.
      return std::nullopt;
    }
    // A start outside the task's own block may run under a loop or a
    // mutually-exclusive branch, either of which this static count can't see.
    if (start->getBlock() != (*this)->getBlock() ||
        start.getRepeatCountAttr() || start.getRepeatCountVal() ||
        start.hasRepeatParameter())
      return std::nullopt;
    ++starts;
  }
  if (starts == 0)
    return 0;
  std::optional<int64_t> repeat = getConstantIntValue(getRepeatCountValue());
  if (!repeat || *repeat < 0)
    return std::nullopt;

  Region &body = getBody();
  if (body.empty())
    return std::nullopt;
  // The queue starts the chain at the entry block, so only blocks reachable
  // from it stream. A cycle runs indefinitely, and a next_bd_id continues the
  // chain outside the body.
  std::optional<int64_t> moved = 0;
  for (auto scc = llvm::scc_begin(&body.front()); !scc.isAtEnd(); ++scc) {
    if (scc.hasCycle())
      return std::nullopt;
    for (AIE::DMABDOp bd : scc->front()->getOps<AIE::DMABDOp>()) {
      // A scratchpad parameter lengthens the BD at run time (AIEOps.td's
      // "Runtime length").
      std::optional<int64_t> len =
          bd.getLengthParameterAttr() || bd.getLengthStateTableIdxAttr()
              ? std::nullopt
              : bd.getStaticLenInBytes();
      if (!len || bd.getIteration() || bd.getNextBdId())
        return std::nullopt;
      moved = llvm::checkedAdd(*moved, *len);
      if (!moved)
        return std::nullopt;
    }
  }
  std::optional<int64_t> runs = llvm::checkedAdd(*repeat, int64_t{1});
  if (runs)
    runs = llvm::checkedMul(*runs, starts);
  return runs ? llvm::checkedMul(*moved, *runs) : std::nullopt;
}

namespace {
// A far end's cyclic chain of BDs over one object: each segment's BD, in
// order, sent `copies` times in a row.
struct BdChain {
  SmallVector<int64_t> segmentBytes;
  int64_t copies;
  int64_t objectBytes;
  // A stream walk's drain: one BD per forwarded object, sized in the pool's
  // elements, not by the fifo's own object.
  bool walksStream = false;

  // Nullopt when the object's bytes overflow or a segment is empty.
  static std::optional<BdChain> get(ArrayRef<int64_t> segmentBytes,
                                    int64_t copies) {
    if (segmentBytes.size() == 1)
      copies = 1;
    std::optional<int64_t> objectBytes = 0;
    for (int64_t bytes : segmentBytes) {
      std::optional<int64_t> run = llvm::checkedMul(bytes, copies);
      if (bytes <= 0 || copies <= 0 || !run)
        return std::nullopt;
      objectBytes = llvm::checkedAdd(*objectBytes, *run);
      if (!objectBytes)
        return std::nullopt;
    }
    if (segmentBytes.empty())
      return std::nullopt;
    return BdChain{SmallVector<int64_t>(segmentBytes), copies, *objectBytes};
  }

  // True when `bytes` through the chain stop where one of its BDs ends.
  bool endsOnBd(int64_t bytes) const {
    int64_t rest = bytes % objectBytes;
    int64_t start = 0;
    for (int64_t segment : segmentBytes) {
      if (rest < start + segment * copies)
        return (rest - start) % segment == 0;
      start += segment * copies;
    }
    return true;
  }

  bool operator==(const BdChain &other) const {
    return segmentBytes == other.segmentBytes && copies == other.copies &&
           walksStream == other.walksStream;
  }
};
} // namespace

std::optional<int64_t> AIEX::NpuDmaMemcpyNdOp::getStaticBytesStreamed() {
  if (getLengthParameterAttr() || getLengthStateTableIdxAttr())
    return std::nullopt;
  uint64_t bits = getElementTypeBitwidth();
  if (bits % 8)
    return std::nullopt;
  std::optional<int64_t> bytes = static_cast<int64_t>(bits / 8);
  for (OpFoldResult size : getMixedSizes()) {
    std::optional<int64_t> extent = getConstantIntValue(size);
    bytes = bytes && extent ? llvm::checkedMul(*bytes, *extent) : std::nullopt;
  }
  return bytes;
}

// The far end of a shim transfer on an objectFIFO receives (or sends) whole
// objects through BDs sized by the object type, or by its link pool's
// segments, so transfers ending mid-BD never complete it and the fifo hangs.
// Several transfers may share an object (concatenating host buffers into it, or
// splitting it across them), so it is the runtime sequence's static total
// through the fifo that must stop at a BD boundary.
static LogicalResult verifyTransferCoversWholeObjects(
    Operation *transfer, SymbolRefAttr alloc, std::optional<int64_t> moved,
    AIE::ObjectFifoCreateOp fifo, SymbolTableCollection &symbols) {
  if (fifo.getPadDimensions() || fifo.usesStream())
    return success();
  if (!moved || *moved == 0)
    return success();
  DataLayout layout = DataLayout::closest(transfer);
  // Bytes an object holds, or nullopt when that overflows.
  auto objectBytesOf = [&](Type fifoType) -> std::optional<int64_t> {
    MemRefType elem = cast<AIE::AIEObjectFifoType>(fifoType).getElementType();
    return llvm::checkedMul(
        elem.getNumElements(),
        static_cast<int64_t>(layout.getTypeSize(elem.getElementType())));
  };
  // A linked fifo's far end on the link's shared tile is a chain of BDs over
  // the link's pool, one per pool segment, sized by the pool owner whatever
  // this fifo's own (or consumer) type. A join's or distribute's combined end
  // steps through every segment in order, each small end through its own, and
  // a plain link's single segment is the whole pool object. The link's
  // repeat_count sends each of its output's segment BDs that many times in a
  // row. Every link the fifo meets has an end the transfer must complete,
  // one per tile when links on several tiles read a broadcast.
  SmallVector<Value> linkTiles;
  SmallVector<BdChain> chains;
  auto device = fifo->getParentOfType<AIE::DeviceOp>();
  auto resolve = [&](ArrayAttr refs) {
    std::vector<AIE::ObjectFifoCreateOp> fifos;
    for (Attribute ref : refs)
      if (auto name = dyn_cast<FlatSymbolRefAttr>(ref))
        if (auto linked = symbols.lookupSymbolIn<AIE::ObjectFifoCreateOp>(
                device, name.getAttr()))
          fifos.push_back(linked);
    return fifos;
  };
  auto self = FlatSymbolRefAttr::get(fifo.getSymNameAttr());
  if (device)
    for (AIE::ObjectFifoLinkOp link : device.getOps<AIE::ObjectFifoLinkOp>()) {
      if (!llvm::is_contained(link.getFifoIns(), self) &&
          !llvm::is_contained(link.getFifoOuts(), self))
        continue;
      std::vector<AIE::ObjectFifoCreateOp> ins = resolve(link.getFifoIns());
      std::vector<AIE::ObjectFifoCreateOp> outs = resolve(link.getFifoOuts());
      std::optional<Value> sharedTile = link.getOptionalSharedTile();
      if (ins.empty() || outs.empty() || !sharedTile)
        return success();
      linkTiles.push_back(*sharedTile);
      AIE::ObjectFifoCreateOp owner = link.getPoolOwner();
      MemRefType pool =
          cast<AIE::AIEObjectFifoType>(owner.getElemType()).getElementType();
      auto width =
          static_cast<int64_t>(layout.getTypeSize(pool.getElementType()));
      SmallVector<std::pair<int64_t, int64_t>> segments =
          link.getPoolSegments();
      if (fifo != owner && (link.isJoin() || link.isDistribute())) {
        std::vector<AIE::ObjectFifoCreateOp> &many = link.isJoin() ? ins : outs;
        segments = {segments[llvm::find(many, fifo) - many.begin()]};
      }
      int64_t copies = llvm::is_contained(outs, fifo)
                           ? link.getRepeatCount().value_or(1)
                           : 1;
      std::optional<BdChain> chain;
      if (link.walksStream() && llvm::is_contained(outs, fifo)) {
        // A stream walk's draining BDs each move its inner volume, an output
        // object's element count, in elements of the pool's type.
        int64_t inner = cast<AIE::AIEObjectFifoType>(fifo.getElemType())
                            .getElementType()
                            .getNumElements();
        if (std::optional<int64_t> bytes = llvm::checkedMul(inner, width))
          chain = BdChain::get({*bytes}, copies);
        if (chain)
          chain->walksStream = true;
      } else {
        SmallVector<int64_t> segmentBytes;
        for (auto [offset, size] : segments) {
          std::optional<int64_t> bytes = llvm::checkedMul(size, width);
          if (!bytes)
            break;
          segmentBytes.push_back(*bytes);
        }
        if (segmentBytes.size() == segments.size())
          chain = BdChain::get(segmentBytes, copies);
      }
      if (chain && !llvm::is_contained(chains, *chain))
        chains.push_back(*chain);
    }
  // Every far-end BD chain this transfer must leave at a BD boundary: the
  // producer's, for a drain, and each consumer's other than the shim's own. A
  // broadcast stalls on its slowest consumer, so a drain bounds what the
  // others receive too. An end off every link tile is one BD over its own
  // object.
  auto addChain = [&](Value tile, Type fifoType) {
    if (llvm::is_contained(linkTiles, tile))
      return;
    std::optional<BdChain> chain;
    if (std::optional<int64_t> bytes = objectBytesOf(fifoType))
      chain = BdChain::get({*bytes}, 1);
    if (chain && !llvm::is_contained(chains, *chain))
      chains.push_back(*chain);
  };
  auto producer =
      dyn_cast_or_null<AIE::TileLike>(fifo.getProducerTile().getDefiningOp());
  if (!producer)
    return success();
  if (!producer.isShimTile())
    addChain(fifo.getProducerTile(), fifo.getElemType());
  for (Value consumer : fifo.getConsumerTiles()) {
    auto tile = dyn_cast_or_null<AIE::TileLike>(consumer.getDefiningOp());
    if (!tile || !tile.isShimTile())
      addChain(consumer, fifo.getConsumerElemTypeOrDefault());
  }
  if (chains.empty())
    return success();

  // Transfers in a loop or branch have no static count to sum.
  auto sequence = transfer->getParentOfType<AIE::RuntimeSequenceOp>();
  if (!sequence || transfer->getBlock() != &sequence.getBody().front())
    return success();
  // A dma_channel_reset_for re-arms the fifo's far ends and drops a partly
  // filled object. It doesn't block, so which bytes land before it isn't
  // static, and the transfers around it can't be summed.
  if (llvm::any_of(transfer->getBlock()->getOps<AIEX::DmaChannelResetForOp>(),
                   [&](AIEX::DmaChannelResetForOp reset) {
                     return reset.getObjfifoAttr() == alloc;
                   }))
    return success();
  // Bytes `op` moves through the fifo: zero when it moves none or names
  // another, nullopt when its count isn't static.
  auto through = [&](Operation *op) -> std::optional<int64_t> {
    if (auto memcpy = dyn_cast<AIEX::NpuDmaMemcpyNdOp>(op))
      return memcpy.getMetadata() == alloc ? memcpy.getStaticBytesStreamed()
                                           : 0;
    if (auto task = dyn_cast<AIEX::DMAConfigureTaskForOp>(op))
      return task.getAlloc() == alloc ? task.getStaticBytesStreamed() : 0;
    if (auto chain = dyn_cast<AIEX::DMAStartBdChainForOp>(op))
      return chain.getAllocAttr() == alloc ? std::nullopt
                                           : std::optional<int64_t>(0);
    return 0;
  };
  // Segment boundaries don't add up the way whole objects do, so the
  // sequence's total is checked whatever this transfer moves, once: by the
  // first transfer through the fifo.
  for (Operation *prev = transfer->getPrevNode(); prev;
       prev = prev->getPrevNode())
    if (through(prev) != 0)
      return success();
  std::optional<int64_t> total = 0;
  int64_t sharing = 0;
  WalkResult walk = sequence.walk([&](Operation *op) {
    std::optional<int64_t> bytes = through(op);
    // A transfer that moves nothing, or is never started, shares no object.
    if (bytes == 0)
      return WalkResult::advance();
    if (!bytes || op->getBlock() != transfer->getBlock())
      return WalkResult::interrupt();
    total = llvm::checkedAdd(*total, *bytes);
    if (!total)
      return WalkResult::interrupt();
    ++sharing;
    return WalkResult::advance();
  });
  if (walk.wasInterrupted())
    return success();
  const BdChain *partial = llvm::find_if(
      chains, [&](const BdChain &chain) { return !chain.endsOnBd(*total); });
  if (partial == chains.end())
    return success();

  InFlightDiagnostic error = transfer->emitOpError()
                             << "moves " << *moved
                             << " bytes through objectFIFO @"
                             << fifo.getSymName() << ", which";
  if (sharing > 1)
    error << ", with this runtime sequence's other transfers through it ("
          << *total << " bytes in all),";
  error << " is not a whole number of its " << partial->objectBytes
        << (partial->walksStream ? "-byte buffer descriptors"
                                 : "-byte objects");
  if (partial->walksStream)
    return error << "; the far end's walk over the stream moves each "
                    "forwarded object as one, so a partial one never completes";
  if (partial->segmentBytes.size() == 1)
    return error << "; the far end's buffer descriptor is sized by the "
                    "object, so a partial one never completes";
  std::string segments;
  llvm::raw_string_ostream os(segments);
  llvm::interleaveComma(partial->segmentBytes, os);
  error << " and doesn't end on a segment boundary (segments of " << segments
        << " bytes";
  if (partial->copies > 1)
    error << ", each sent " << partial->copies << " times in a row";
  return error << "); the far end's buffer descriptors are sized by the "
                  "segments, so a partial one never completes";
}

LogicalResult
AIEX::DMAConfigureTaskOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  FlatSymbolRefAttr alloc = getAllocAttr();
  AIE::DeviceOp dev = getOperation()->getParentOfType<AIE::DeviceOp>();
  if (!alloc || !dev)
    return success();
  auto allocation = dyn_cast_or_null<AIE::ShimDMAAllocationOp>(
      symbolTable.lookupSymbolIn(dev, alloc.getAttr()));
  if (!allocation)
    return emitOpError("alloc ")
           << alloc << " names no aie.shim_dma_allocation";
  if (allocation.getTile() != getTile() ||
      allocation.getChannelDir() != getDirection() ||
      allocation.getChannelIndex() != static_cast<int>(getChannel()))
    return emitOpError("runs on another channel than its alloc ") << alloc;
  return success();
}

// Resolving the allocation symbol through the collection keeps the lookup off
// the device's linear symbol scan, which a per-op verifier repeats after every
// pass.
LogicalResult AIEX::DMAConfigureTaskForOp::verifySymbolUses(
    SymbolTableCollection &symbolTable) {
  AIE::DeviceOp dev = getOperation()->getParentOfType<AIE::DeviceOp>();
  if (!dev)
    return success();
  Operation *target =
      symbolTable.lookupSymbolIn(dev, getAlloc().getRootReference());
  if (!target)
    return emitOpError() << getAlloc() << " does not name a symbol";
  // The tile is known once the name is a shim DMA allocation or a route
  // endpoint, so the per-BD dimension limit can be enforced before the task
  // becomes a concrete dma_configure_task. Before the objectFIFO lowering
  // the name is the fifo's own, and the check waits.
  Value tileValue;
  LogicalResult named =
      TypeSwitch<Operation *, LogicalResult>(target)
          .Case([&](AIE::ShimDMAAllocationOp alloc) {
            tileValue = alloc.getTile();
            return success();
          })
          .Case([&](AIE::RouteEndpointOp endpoint) -> LogicalResult {
            tileValue = endpoint.getTile();
            if (endpoint.getBundle() == AIE::WireBundle::DMA)
              return success();
            return emitOpError() << getAlloc() << " names a "
                                 << stringifyWireBundle(endpoint.getBundle())
                                 << " port, not a DMA channel";
          })
          .Case([&](AIE::ObjectFifoCreateOp fifo) {
            return verifyTransferCoversWholeObjects(
                *this, getAlloc(), getStaticBytesStreamed(), fifo, symbolTable);
          })
          .Default([&](Operation *) -> LogicalResult {
            return emitOpError() << getAlloc()
                                 << " must name an aie.shim_dma_allocation, an "
                                    "aie.route_endpoint or an aie.objectfifo";
          });
  if (failed(named))
    return failure();
  // An allocation or endpoint on an unplaced (logical) tile waits for
  // placement to substitute a real one.
  auto tile = tileValue ? tileValue.getDefiningOp<AIE::TileOp>() : nullptr;
  if (!tile)
    return success();
  const AIE::AIETargetModel &targetModel = AIE::getTargetModel(getOperation());
  return verifyTaskBDDimensions(targetModel, tile.getCol(), tile.getRow(),
                                getBody());
}

//===----------------------------------------------------------------------===//
// DMAStartBdChainOp
//===----------------------------------------------------------------------===//

AIE::BDChainOp AIEX::DMAStartBdChainOp::getBDChainOp() {
  AIE::DeviceOp device = (*this)->getParentOfType<AIE::DeviceOp>();
  AIE::BDChainOp chain = device.lookupSymbol<AIE::BDChainOp>(getSymbol());
  return chain;
}

LogicalResult AIEX::DMAStartBdChainOp::verify() {
  if (failed(AIE::verifyDMAChannel(getOperation(), getTileLike(),
                                   getDirection(), getChannel())))
    return failure();
  AIE::BDChainOp chain = getBDChainOp();
  if (!chain) {
    return emitOpError("symbol does not reference valid BD chain");
  }

  auto actualArgTypes = getArgs().getTypes();
  auto expectedArgTypes = chain.getRegion().getArgumentTypes();
  if (actualArgTypes.size() != expectedArgTypes.size()) {
    return emitOpError("Number of arguments mismatches.");
  }
  for (unsigned i = 0, n = expectedArgTypes.size(); i < n; i++) {
    if (actualArgTypes[i] != expectedArgTypes[i]) {
      return emitOpError("Argument ") << (i + 1) << " types mismatch: "
                                      << "expected " << expectedArgTypes[i]
                                      << " but got " << actualArgTypes[i];
    }
  }
  return success();
}

//===----------------------------------------------------------------------===//
// NpuControlPacketOp
//===----------------------------------------------------------------------===//

uint32_t AIEX::NpuControlPacketOp::getRowFromAddr() {
  const auto &targetModel = AIE::getTargetModel(*this);
  return targetModel.getRowFromAddress(getAddress());
}

uint32_t AIEX::NpuControlPacketOp::getColumnFromAddr() {
  const auto &targetModel = AIE::getTargetModel(*this);
  return targetModel.getColumnFromAddress(getAddress());
}

// The offset of `address` within its tile's window, which on AIE4 spans
// several address rows for a memtile. The column mask only drops address bits
// above the 8-bit column field, as the row-mask form always has.
static uint32_t localAddress(const AIE::AIETargetModel &target,
                             uint32_t address) {
  uint32_t tile = target.getTileAddress(target.getColumnFromAddress(address),
                                        target.getRowFromAddress(address));
  return (address - tile) & ((1u << target.getColumnShift()) - 1);
}

bool AIEX::NpuControlPacketOp::isOrdinaryWrite() {
  return isOrdinaryWrite(AIE::getTargetModel(*this));
}

bool AIEX::NpuControlPacketOp::isOrdinaryWrite(
    const AIE::AIETargetModel &target) {
  auto data = getData();
  if (getOpcode() != 0 || !data)
    return false;
  AIE::TileID tile{static_cast<int>(target.getColumnFromAddress(getAddress())),
                   static_cast<int>(target.getRowFromAddress(getAddress()))};
  uint32_t offset = localAddress(target, getAddress());
  for (size_t index = 0; index < data->size(); ++index)
    if (!target.isOrdinaryWriteAddress(tile, offset + 4 * index))
      return false;
  return true;
}

unsigned AIEX::NpuControlPacketOp::getMaxDataWords() {
  return AIE::getTargetModel(*this).getCtrlPktMaxPayloadWords();
}

LogicalResult AIEX::NpuControlPacketOp::verify() {
  // The 2-bit operation field: 0 write, 1 read, 2 write with response, 3
  // reserved. A wider value would also spill into the stream ID.
  uint32_t opcode = getOpcode();
  if (opcode > 2)
    return emitOpError("opcode ")
           << opcode
           << " is reserved; expected 0 (write), 1 (read), or 2 (write with "
              "response)";

  bool isRead = opcode == 1;
  if (isRead && getData())
    return emitOpError("read control packet must not carry a data payload; "
                       "the requested word count goes in the length attribute");
  if (!isRead && !getData())
    return emitOpError(
        "control packet with a write opcode requires a data payload");

  // The word count is encoded as (words - 1), so 0 cannot be represented.
  std::optional<uint32_t> words;
  if (auto data = getData())
    words = data->size();
  else
    words = getLength();
  if (!words)
    return emitOpError("read control packet requires a length attribute");
  if (*words < 1)
    return emitOpError("control packet payload must be at least 1 word");

  // Reads are never split, so their length must already fit one packet.
  if (isRead && *words > getMaxDataWords())
    return emitOpError("read control packet length ")
           << *words << " exceeds the maximum of " << getMaxDataWords()
           << " 32-bit words";

  AIE::ControlPacketLayout layout =
      AIE::getTargetModel(*this).getControlPacketLayout();
  uint32_t granule = layout.addressGranuleBytes;
  if (getAddress() % granule)
    return emitOpError("address 0x")
           << llvm::utohexstr(getAddress()) << " is not aligned to the "
           << granule << "-byte unit the target's control word addresses";

  // Where the stream ID is the top field of the control word (AIE4), a wider
  // value would be truncated and alias a smaller one.
  if (layout.streamId.shift + layout.streamId.width >= 32 &&
      getStreamId() > layout.streamId.mask())
    return emitOpError("stream_id ")
           << getStreamIdAttr().getInt() << " does not fit the "
           << layout.streamId.width << "-bit stream ID field; expected 0 to "
           << layout.streamId.mask();

  return success();
}

AIE::TileID AIEX::NpuControlPacketOp::getTileFromAddr() {
  return {static_cast<int>(getColumnFromAddr()),
          static_cast<int>(getRowFromAddr())};
}

uint32_t AIEX::NpuControlPacketOp::getLocalAddress() {
  return localAddress(AIE::getTargetModel(*this), getAddress());
}

//===----------------------------------------------------------------------===//
// SetLockOp
//===----------------------------------------------------------------------===//

LogicalResult AIEX::SetLockOp::verify() {
  const auto &targetModel = AIE::getTargetModel(*this);

  if (targetModel.getTargetArch() == AIE::AIEArch::AIE1)
    return emitOpError("SetLockOp is not supported on AIE1.");

  if (!getLock().getDefiningOp<AIE::LockOp>())
    return emitOpError("lock operand is not an aie.lock");

  if (std::optional<int64_t> value = getConstantIntValue(getValue())) {
    if (*value < 0)
      return emitOpError("Lock value must be non-negative");
    if (*value > targetModel.getMaxLockValue())
      return emitOpError("Lock value exceeds the maximum value of " +
                         std::to_string(targetModel.getMaxLockValue()));
  }

  auto lockOp = getLockOp();
  auto lockIDOpt = getLockOp().getLockID();
  // Note that the lockID may not be assigned initially, so lets wait until it
  // is to verify the lockID dependent conditions
  if (!lockIDOpt) {
    return success();
  }
  // A logical tile with a coordinate still unpinned waits for the
  // post-placement re-verify for its range and address checks, as
  // UsesAreAccessible's do.
  std::optional<int> col = lockOp.getTileLike().tryGetCol();
  std::optional<int> row = lockOp.getTileLike().tryGetRow();
  if (!col || !row)
    return success();

  uint32_t lockID = lockOp.getLockIDValue();

  if (lockID >= targetModel.getNumLocks(*col, *row)) {
    return emitOpError("Lock ID out of range for given tile. Max ID: " +
                       std::to_string(targetModel.getNumLocks(*col, *row) - 1));
  }

  if (!targetModel.getLocalLockAddress(lockID, AIE::TileID{*col, *row})) {
    return emitOpError("Invalid lock ID and tile combination when trying to "
                       "retrieve the local lock address.");
  }

  return success();
}

//===----------------------------------------------------------------------===//
// DMABdPoolPopOp / DMABdPoolPushOp
//===----------------------------------------------------------------------===//

static LogicalResult verifyBdPoolPartition(Operation *op, int col, int row,
                                           uint32_t begin, uint32_t end) {
  uint32_t numBds = AIE::getTargetModel(op).getNumBDs(col, row);
  if (begin >= end || end > numBds)
    return op->emitOpError()
           << "partition [" << begin << ", " << end
           << ") is not a nonempty range of the " << numBds
           << " buffer descriptors on tile (" << col << ", " << row << ")";
  return success();
}

LogicalResult AIEX::DMABdPoolPopOp::verify() {
  if (failed(verifyBdPoolPartition(*this, getColumn(), getRow(), getBdBegin(),
                                   getBdEnd())))
    return failure();
  std::optional<uint32_t> id = getId();
  if (id && (*id < getBdBegin() || *id >= getBdEnd()))
    return emitOpError() << "takes buffer descriptor ID " << *id
                         << ", which is outside its partition [" << getBdBegin()
                         << ", " << getBdEnd() << ")";
  return success();
}

LogicalResult AIEX::DMABdPoolPushOp::verify() {
  return verifyBdPoolPartition(*this, getColumn(), getRow(), getBdBegin(),
                               getBdEnd());
}

//===----------------------------------------------------------------------===//
// DmaChannelResetOp
//===----------------------------------------------------------------------===//

LogicalResult AIEX::DmaChannelResetOp::verify() {
  const auto &targetModel = AIE::getTargetModel(*this);

  auto tile = dyn_cast_or_null<AIE::TileOp>(getTile().getDefiningOp());
  if (!tile)
    return emitOpError() << "tile operand must be produced by an aie.tile op";
  int col = tile.getCol();
  int row = tile.getRow();
  // Only core and mem tiles have a per-channel DMA reset bit. The shim NOC DMA
  // control register has no reset field (aie-codegen's Aie2PShimDmaChProp sets
  // Reset.Mask = 0); bit 1 there is PAUSE_MEM, not RESET. Rejecting shim keeps
  // the op honest about what it can lower, matching aie-codegen's own
  // XAie_DmaChannelReset, which errors on SHIMNOC/SHIMPL tiles.
  if (!targetModel.isCoreTile(col, row) && !targetModel.isMemTile(col, row))
    return emitOpError() << "tile (" << col << ", " << row
                         << ") has no DMA channel reset (only core and mem "
                            "tiles do; shim NOC DMA has no reset bit)";

  uint32_t numChannels =
      targetModel.getNumDMAChannels(col, row, getDirection());
  if (getChannel() >= numChannels)
    return emitOpError() << "channel " << getChannel()
                         << " out of range for this tile and direction (tile "
                            "has "
                         << numChannels << " DMA channel(s) in this direction)";

  return success();
}

LogicalResult AIEX::DmaChannelResetForOp::verify() {
  // Deferring verifier, in the shape of DMAConfigureTaskForOp::verify: the
  // referenced symbol is only resolvable once the objectFIFO lowering has run.
  // It names an aie.objectfifo, then that fifo's shim endpoint while the
  // lowering is in flight, and finally its aie.objectfifo_rearm_binding. If
  // none is resolvable yet, defer -- a later pass will resolve it.
  AIE::DeviceOp dev = getOperation()->getParentOfType<AIE::DeviceOp>();
  if (!dev)
    return success();
  // The resident re-arm relies on the aie2p behavior that a DMA channel has no
  // enable bit, so the only way to restart it is a START_QUEUE push. AIE1 DMA
  // channels have an enable bit and are armed differently, so the trio this op
  // lowers to would not re-arm them correctly.
  if (AIE::getTargetModel(*this).getTargetArch() == AIE::AIEArch::AIE1)
    return emitOpError() << "is not supported on AIE1 devices (the resident "
                            "re-arm relies on the aie2p start-queue push)";
  Operation *target = dev.lookupSymbol(getObjfifo());
  if (!target)
    return success(); // symbol resolved during a later pass; defer the check
  if (!isa<AIE::ObjectFifoCreateOp, AIE::RouteEndpoint,
           AIE::ObjectFifoRearmBindingOp>(target))
    return emitOpError() << "'" << getObjfifo()
                         << "' must reference an aie.objectfifo (or its "
                            "aie.objectfifo_rearm_binding)";
  return success();
}

//===----------------------------------------------------------------------===//
// DmaChannelRearmForOp
//===----------------------------------------------------------------------===//

LogicalResult AIEX::DmaChannelRearmForOp::verify() {
  if (getObjfifos().empty())
    return emitOpError("names no objectFIFO to re-arm");
  // A start-queue push restarts an aie2p channel, which has no enable bit;
  // an AIE1 channel is armed differently.
  if (AIE::getTargetModel(*this).getTargetArch() == AIE::AIEArch::AIE1)
    return emitOpError("is not supported on AIE1 devices (the re-arm relies "
                       "on the aie2p start-queue push)");
  AIE::DeviceOp dev = getOperation()->getParentOfType<AIE::DeviceOp>();
  if (!dev)
    return success();
  // As for dma_channel_reset_for, each name resolves only once the
  // objectFIFO lowering has run: a fifo, then possibly its shim endpoint,
  // then its re-arm binding.
  for (auto name : getObjfifos().getAsRange<FlatSymbolRefAttr>()) {
    Operation *target = dev.lookupSymbol(name);
    if (target && !isa<AIE::ObjectFifoCreateOp, AIE::RouteEndpoint,
                       AIE::ObjectFifoRearmBindingOp>(target))
      return emitOpError() << name
                           << " must reference an aie.objectfifo (or its "
                              "aie.objectfifo_rearm_binding)";
  }
  return success();
}

//===----------------------------------------------------------------------===//
// CoreResetOp
//===----------------------------------------------------------------------===//

LogicalResult AIEX::CoreResetOp::verify() {
  const auto &targetModel = AIE::getTargetModel(*this);

  // The op lowers to an NPU control-packet write; the runtime sequence has no
  // meaning on AIE1. Reject it explicitly, as SetLockOp does.
  if (targetModel.getTargetArch() == AIE::AIEArch::AIE1)
    return emitOpError("aiex.core_reset is not supported on AIE1.");

  auto tile = dyn_cast_or_null<AIE::TileOp>(getTile().getDefiningOp());
  if (!tile)
    return emitOpError() << "tile operand must be produced by an aie.tile op";
  int col = tile.getCol();
  int row = tile.getRow();
  // The tile coordinates are bounded by aie.tile's own verifier, so this op
  // does not re-check them for range.

  // Only core tiles have a CORE_CONTROL register with a reset bit. Mem and shim
  // tiles have no compute core, so there is nothing valid to lower to. This
  // matches aie-codegen's XAie_CoreReset, which errors on any tile that is not
  // an AIE (core) tile.
  if (!targetModel.isCoreTile(col, row))
    return emitOpError() << "tile (" << col << ", " << row
                         << ") has no core to reset (only core tiles have a "
                            "CORE_CONTROL register)";

  return success();
}

//===----------------------------------------------------------------------===//
// BlockFloatingPointType
//===----------------------------------------------------------------------===//
uint64_t AIEX::BlockFloatType::getTotalSizeInBits() const {
  return getBlockSize() * getMantissaBits() + getExponentBits() +
         getSubtileShiftBits();
}

llvm::TypeSize AIEX::BlockFloatType::getTypeSizeInBits(
    const mlir::DataLayout &dataLayout,
    mlir::DataLayoutEntryListRef params) const {
  return llvm::TypeSize::getFixed(getTotalSizeInBits());
}

uint64_t AIEX::BlockFloatType::getABIAlignment(
    const mlir::DataLayout &dataLayout,
    mlir::DataLayoutEntryListRef params) const {
  // For the purposes of the data movement operations, we want all types to be
  // packed <=> ABI alignment is 1.
  return 1;
}

std::optional<AIEX::BlockFloatType::BlockFormat>
AIEX::BlockFloatType::getBlockFormat(StringRef blockType) {
  static const llvm::StringMap<AIEX::BlockFloatType::BlockFormat>
      blockFormatsMap = {
          {"v8bfp16ebs8", {8, 8, 8, 0}},
          {"v16bfp16ebs16", {16, 8, 8, 0}},
  };

  auto it = blockFormatsMap.find(blockType);
  if (it != blockFormatsMap.end()) {
    return it->second;
  }

  return std::nullopt;
}

LogicalResult
AIEX::BlockFloatType::verify(function_ref<InFlightDiagnostic()> emitError,
                             StringRef block_type) {
  if (!getBlockFormat(block_type))
    return emitError() << "Invalid block type: " << block_type
                       << ". Known types are: v8bfp16ebs8, v16bfp16ebs16.";

  return success();
}

//===----------------------------------------------------------------------===//
// ConfigureOp
//===----------------------------------------------------------------------===//

AIE::DeviceOp AIEX::ConfigureOp::getReferencedDeviceOp() {
  ModuleOp moduleOp = this->getOperation()->getParentOfType<ModuleOp>();
  if (!moduleOp) {
    emitError("aiex.configure must be inside of a module");
    return nullptr;
  }
  Operation *maybeReferencedDevice =
      SymbolTable::lookupSymbolIn(moduleOp.getOperation(), getSymbolAttr());
  if (!maybeReferencedDevice) {
    emitError("No such device: '") << getSymbolAttr() << "'";
    return nullptr;
  }
  AIE::DeviceOp referencedDevice =
      llvm::dyn_cast<AIE::DeviceOp>(maybeReferencedDevice);
  if (!referencedDevice) {
    emitError("Not a device: '") << getSymbolAttr() << "'";
    return nullptr;
  }
  return referencedDevice;
}

//===----------------------------------------------------------------------===//
// ReadScratchpadParameterOp
//===----------------------------------------------------------------------===//

LogicalResult AIEX::ReadScratchpadParameterOp::verify() {
  auto device = (*this)->getParentOfType<AIE::DeviceOp>();
  if (!device) {
    return emitOpError("must be inside an aie.device");
  }
  if (!(*this)->getParentOfType<AIE::CoreOp>()) {
    return emitOpError("must be inside an aie.core");
  }
  auto moduleOp = (*this)->getParentOfType<ModuleOp>();
  if (!moduleOp ||
      !moduleOp.lookupSymbol<AIEX::ScratchpadParameterOp>(getParameter())) {
    return emitOpError("references unknown parameter '")
           << getParameter()
           << "' (aiex.scratchpad_parameter ops are declared at module scope)";
  }
  if (getResult().getType().isF32()) {
    return emitOpError(
        "f32 parameters are not supported: the scratchpad encoding zeroes "
        "the top 2 bits, which clobbers the sign bit and top exponent bit "
        "of an f32. Use bf16 or an integer type up to i32 instead.");
  }
  return success();
}

LogicalResult AIEX::WaitScratchpadParametersOp::verify() {
  if (!(*this)->getParentOfType<AIE::CoreOp>()) {
    return emitOpError("must be inside an aie.core");
  }
  return success();
}

LogicalResult AIEX::ConfigureOp::verify() {
  AIE::DeviceOp parentDev = getOperation()->getParentOfType<AIE::DeviceOp>();
  AIE::DeviceOp referencedDev = getReferencedDeviceOp();
  if (!referencedDev) {
    return failure();
  }
  if (parentDev.getDevice() != referencedDev.getDevice()) {
    emitError("Device types do not match: '")
        << AIE::stringifyAIEDevice(parentDev.getDevice()) << "' vs. '"
        << AIE::stringifyAIEDevice(referencedDev.getDevice()) << "'";
    return failure();
  }
  return success();
}

//===----------------------------------------------------------------------===//
// RunOp
//===----------------------------------------------------------------------===//

AIE::DeviceOp AIEX::RunOp::getCalleeDeviceOp() {
  AIEX::ConfigureOp configureOp =
      getOperation()->getParentOfType<AIEX::ConfigureOp>();
  if (!configureOp) {
    return nullptr;
  }
  AIE::DeviceOp referencedDevice = configureOp.getReferencedDeviceOp();
  return referencedDevice;
}

AIE::RuntimeSequenceOp
AIEX::RunOp::getCalleeRuntimeSequenceOp(AIE::NamedOpTableCollection *tables) {
  AIEX::ConfigureOp configureOp =
      getOperation()->getParentOfType<AIEX::ConfigureOp>();
  if (!configureOp) {
    return nullptr;
  }
  AIE::DeviceOp referencedDevice = configureOp.getReferencedDeviceOp();
  if (!referencedDevice) {
    return nullptr;
  }

  StringAttr name = getRuntimeSequenceSymbolAttr().getAttr();
  if (!tables) {
    return AIE::lookupNamedOpIn<AIE::RuntimeSequenceOp>(referencedDevice, name);
  }
  return tables->lookupIn<AIE::RuntimeSequenceOp>(referencedDevice, name);
}

//===----------------------------------------------------------------------===//
// NpuLoadPdiOp
//===----------------------------------------------------------------------===//

LogicalResult AIEX::NpuLoadPdiOp::canonicalize(AIEX::NpuLoadPdiOp op,
                                               PatternRewriter &rewriter) {
  // Check for back-to-back identical load_pdi ops and remove duplicates
  Operation *nextOp = op->getNextNode();
  if (!nextOp)
    return failure();

  // Check if next op is also a NpuLoadPdiOp
  auto nextLoadPdi = dyn_cast<AIEX::NpuLoadPdiOp>(nextOp);
  if (!nextLoadPdi)
    return failure();

  // Check if they are identical (all attributes match)
  if (op.getDeviceRefAttr() == nextLoadPdi.getDeviceRefAttr() &&
      op.getId() == nextLoadPdi.getId() &&
      op.getSize() == nextLoadPdi.getSize() &&
      op.getAddress() == nextLoadPdi.getAddress()) {
    // Erase the first one, keeping the second
    rewriter.eraseOp(op);
    return success();
  }

  return failure();
}

//===----------------------------------------------------------------------===//
// NpuWriteConfigOp
//===----------------------------------------------------------------------===//

static bool writesConfig(Operation *op) {
  return isa<AIEX::NpuLoadPdiOp, AIEX::NpuWriteConfigOp,
             AIEX::NpuWriteTeardownOp, AIEX::NpuWriteResetOp>(op);
}

// Visits the load_pdi, write_config, write_teardown and write_reset ops before
// `op` in its block, nearest first, then those after it from the block's end,
// as the host runs the sequence again on each dispatch, then `op` itself.
// Returns the first for which `visit` returns true.
static Operation *findConfigOpBefore(Operation *op,
                                     function_ref<bool(Operation *)> visit) {
  for (Operation *prev = op->getPrevNode(); prev; prev = prev->getPrevNode())
    if (writesConfig(prev) && visit(prev))
      return prev;
  for (Operation &next : llvm::reverse(*op->getBlock())) {
    if (&next == op)
      break;
    if (writesConfig(&next) && visit(&next))
      return &next;
  }
  return visit(op) ? op : nullptr;
}

static bool inAie4Device(Operation *op) {
  auto device = op->getParentOfType<AIE::DeviceOp>();
  return device && isa<AIE::AIE4TargetModel>(device.getTargetModel());
}

// The write_reset or (except on AIE4) load_pdi that resets the array for `op`,
// or the write_teardown that leaves it so, or null.
static Operation *precedingReset(Operation *op) {
  bool aie4 = inAie4Device(op);
  return findConfigOpBefore(op, [&](Operation *prev) {
    if (prev == op)
      return false;
    if (isa<AIEX::NpuWriteTeardownOp, AIEX::NpuWriteResetOp>(prev))
      return true;
    return !aie4 && isa<AIEX::NpuLoadPdiOp>(prev);
  });
}

bool AIEX::NpuLoadPdiOp::loadsSamePdi(NpuLoadPdiOp other) {
  return getDeviceRefAttr() == other.getDeviceRefAttr() &&
         getId() == other.getId() && getSize() == other.getSize() &&
         getAddress() == other.getAddress();
}

LogicalResult AIEX::NpuWriteConfigOp::verify() {
  Operation *found = precedingReset(*this);
  if (!found)
    return emitOpError(inAie4Device(*this)
                           ? "must follow the write_reset that resets the array"
                           : "must follow the load_pdi that resets the array");
  if (FlatSymbolRefAttr after = getAfterAttr()) {
    // Any configuration write between them rewrites what @after left; the
    // teardown's own verifier finds its device.
    Operation *prev = getOperation()->getPrevNode();
    while (prev && !writesConfig(prev))
      prev = prev->getPrevNode();
    auto teardown = dyn_cast_or_null<AIEX::NpuWriteTeardownOp>(prev);
    if (!teardown || teardown.getDeviceRefAttr() != after)
      return emitOpError("follows ")
             << after << ", but the write_teardown of " << after
             << " does not come just before it";
  }
  auto reset = dyn_cast<AIEX::NpuLoadPdiOp>(found);
  if (!reset)
    return success();
  // The firmware skips the load if it loaded the same PDI last. That leaves
  // the array as a reset does only if every configuration since is torn down.
  bool tornDown = true;
  Operation *later = reset;
  auto before =
      cast<AIEX::NpuLoadPdiOp>(findConfigOpBefore(reset, [&](Operation *op) {
        if (isa<AIEX::NpuWriteConfigOp>(op) &&
            !isa<AIEX::NpuWriteTeardownOp>(later))
          tornDown = false;
        later = op;
        return isa<AIEX::NpuLoadPdiOp>(op);
      }));
  if (!before.loadsSamePdi(reset) || tornDown)
    return success();
  InFlightDiagnostic diag = emitOpError(
      "follows a load_pdi the firmware skips, as it loads the PDI loaded "
      "just before it, so the array is not reset");
  diag.attachNote(before.getLoc()) << "the PDI is loaded here";
  return diag;
}

LogicalResult
AIEX::NpuLoadPdiOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  FlatSymbolRefAttr ref = getDeviceRefAttr();
  if (!ref)
    return success();
  auto device = (*this)->getParentOfType<AIE::DeviceOp>();
  Operation *scope = device ? device->getParentOp()
                            : SymbolTable::getNearestSymbolTable(*this);
  if (!isa_and_present<AIE::DeviceOp>(symbolTable.lookupSymbolIn(scope, ref)))
    return emitOpError() << ref << " is not a device";
  return success();
}

LogicalResult
AIEX::NpuWriteConfigOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  Operation *scope = (*this)->getParentOfType<AIE::DeviceOp>()->getParentOp();
  if (!isa_and_present<AIE::DeviceOp>(
          symbolTable.lookupSymbolIn(scope, getDeviceRefAttr())))
    return emitOpError() << getDeviceRefAttr() << " is not a device";
  if (inAie4Device(*this))
    return success();
  auto reset = dyn_cast_or_null<AIEX::NpuLoadPdiOp>(precedingReset(*this));
  FlatSymbolRefAttr resetRef = reset ? reset.getDeviceRefAttr() : nullptr;
  auto empty = resetRef ? dyn_cast_or_null<AIE::DeviceOp>(
                              symbolTable.lookupSymbolIn(scope, resetRef))
                        : nullptr;
  // The transaction conversion gives every device a `@configure` sequence; an
  // empty one still configures nothing.
  if (reset &&
      (!empty ||
       !llvm::all_of(empty.getBody()->without_terminator(), [](Operation &op) {
         return isa<AIE::RuntimeSequenceOp>(op) &&
                llvm::all_of(op.getRegion(0),
                             [](Block &block) { return block.empty(); });
       })))
    return emitOpError("must follow a load_pdi of an empty device, which "
                       "resets the array");
  return success();
}

//===----------------------------------------------------------------------===//
// NpuWriteTeardownOp
//===----------------------------------------------------------------------===//

LogicalResult AIEX::NpuWriteTeardownOp::verify() {
  Operation *prev = (*this)->getPrevNode();
  while (prev && !writesConfig(prev))
    prev = prev->getPrevNode();
  auto config = dyn_cast_or_null<AIEX::NpuWriteConfigOp>(prev);
  if (!config || config.getDeviceRefAttr() != getDeviceRefAttr())
    return emitOpError("must follow the write_config of ")
           << getDeviceRefAttr() << ", with no load_pdi between";
  return success();
}

LogicalResult
AIEX::NpuWriteTeardownOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  Operation *scope = (*this)->getParentOfType<AIE::DeviceOp>()->getParentOp();
  auto device = dyn_cast_or_null<AIE::DeviceOp>(
      symbolTable.lookupSymbolIn(scope, getDeviceRefAttr()));
  if (!device)
    return emitOpError() << getDeviceRefAttr() << " is not a device";
  Operation *shimStart = AIEX::findShimDmaStart(device);
  if (!shimStart)
    return success();
  InFlightDiagnostic diag =
      emitOpError() << getDeviceRefAttr()
                    << " starts a shim DMA channel, which teardown cannot stop";
  diag.attachNote(shimStart->getLoc()) << "started here";
  return diag;
}

LogicalResult AIEX::SetDeviceOp::verify() {
  auto sequence = cast<AIE::RuntimeSequenceOp>((*this)->getParentOp());
  if (!llvm::hasSingleElement(sequence.getBody()))
    return emitOpError("requires a single-block runtime sequence");
  return success();
}

LogicalResult
AIEX::SetDeviceOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  Operation *scope = (*this)->getParentOfType<AIE::DeviceOp>()->getParentOp();
  if (!isa_and_present<AIE::DeviceOp>(
          symbolTable.lookupSymbolIn(scope, getDeviceRefAttr())))
    return emitOpError() << getDeviceRefAttr() << " is not a device";
  return success();
}

llvm::DenseMap<AIE::TileID, AIE::PacketInfoAttr>
AIEX::controllerIdsOf(AIE::DeviceOp device) {
  llvm::DenseMap<AIE::TileID, AIE::PacketInfoAttr> ids;
  for (auto tile : device.getOps<AIE::TileOp>())
    if (auto id = tile->getAttrOfType<AIE::PacketInfoAttr>("controller_id");
        id && id.isAssigned())
      ids[tile.getTileID()] = id;
  return ids;
}

// Append the BD ids `program` takes, each with the channel that submits it.
static void collectStaticBds(AIE::DmaBody program,
                             SmallVectorImpl<AIEX::StaticBd> &bds) {
  using Channel = std::optional<std::pair<int, AIE::DMAChannelDir>>;
  llvm::SmallPtrSet<Operation *, 16> reached;
  auto add = [&](AIE::DMABDOp bd, Channel channel) {
    reached.insert(bd);
    if (std::optional<uint32_t> id = bd.getBdId())
      bds.push_back({channel, *id});
  };
  Region &body = program.getDmaBody();
  // A block-form program's channel submits every BD its chain reaches.
  for (Block &block : body)
    for (AIE::DMAStartOp start : block.getOps<AIE::DMAStartOp>()) {
      Channel channel;
      if (!start.getEndpoint())
        channel = {start.getChannelIndex(), start.getChannelDir()};
      llvm::SmallPtrSet<Block *, 16> visited;
      SmallVector<Block *, 16> worklist;
      if (Block *dest = start.getDest(); dest && visited.insert(dest).second)
        worklist.push_back(dest);
      while (!worklist.empty()) {
        Block *bdBlock = worklist.pop_back_val();
        for (AIE::DMABDOp bd : bdBlock->getOps<AIE::DMABDOp>())
          add(bd, channel);
        for (Block *successor : bdBlock->getSuccessors())
          if (visited.insert(successor).second)
            worklist.push_back(successor);
      }
    }
  // A region-form program names its channel on the aie.dma.
  for (Block &block : body)
    for (AIE::DMAOp dma : block.getOps<AIE::DMAOp>())
      for (Region &bdRegion : dma.getBds())
        bdRegion.walk([&](AIE::DMABDOp bd) {
          add(bd, std::make_pair(dma.getChannelIndex(), dma.getChannelDir()));
        });
  body.walk([&](AIE::DMABDOp bd) {
    if (std::optional<uint32_t> id = bd.getBdId(); id && !reached.contains(bd))
      bds.push_back({std::nullopt, *id});
  });
}

SmallVector<AIEX::StaticBd> AIEX::staticBdIds(ArrayRef<AIE::DeviceOp> devices,
                                              AIE::TileID tile) {
  SmallVector<StaticBd> bds;
  for (AIE::DeviceOp device : devices)
    for (AIE::DmaBody program : device.getOps<AIE::DmaBody>())
      if (program.getTileID() == tile)
        collectStaticBds(program, bds);
  return bds;
}

FailureOr<SmallVector<AIEX::ControlPacketMulticast>>
AIEX::controlPacketMulticasts(ModuleOp module, FlatSymbolRefAttr reference) {
  SmallVector<ControlPacketMulticast> routes;
  auto device = reference ? module.lookupSymbol<AIE::DeviceOp>(reference)
                          : AIE::DeviceOp{};
  auto overlay =
      device && device.getOverlayAttr()
          ? module.lookupSymbol<AIE::DeviceOp>(device.getOverlayAttr())
          : AIE::DeviceOp{};
  auto groups =
      overlay ? AIE::AIEDialect::CtrlPktMulticastAttrHelper(module.getContext())
                    .getAttr(overlay)
              : ArrayAttr{};
  if (!groups)
    return routes;
  SymbolTable symbols(overlay);
  for (auto [index, attribute] : llvm::enumerate(groups)) {
    auto group = dyn_cast<DictionaryAttr>(attribute);
    auto allocation = group ? group.getAs<FlatSymbolRefAttr>("allocation")
                            : FlatSymbolRefAttr{};
    auto packetId =
        group ? group.getAs<IntegerAttr>("packet_id") : IntegerAttr{};
    auto tiles = group ? group.getAs<ArrayAttr>("tiles") : ArrayAttr{};
    if (!allocation || !packetId || !tiles || tiles.empty() ||
        packetId.getInt() < 0 ||
        packetId.getInt() > overlay.getTargetModel().getMaxPacketId() ||
        !llvm::all_of(
            tiles, [](Attribute tile) { return isa<AIE::TileAttr>(tile); })) {
      overlay.emitOpError("aie.ctrl_pkt_multicast entry ")
          << index << " requires allocation, a valid packet_id, and tiles";
      return failure();
    }
    llvm::SmallDenseSet<Attribute> destinations;
    for (Attribute tile : tiles)
      if (!destinations.insert(tile).second) {
        overlay.emitOpError("aie.ctrl_pkt_multicast entry ")
            << index << " repeats destination " << tile;
        return failure();
      }
    auto alloc =
        symbols.lookup<AIE::ShimDMAAllocationOp>(allocation.getValue());
    if (!alloc || !AIE::isMM2S(alloc.getChannelDir())) {
      overlay.emitOpError("aie.ctrl_pkt_multicast entry ")
          << index << " allocation " << allocation
          << " must reference an MM2S shim DMA allocation in this overlay";
      return failure();
    }
    routes.push_back({alloc, static_cast<uint32_t>(packetId.getInt()), tiles});
  }
  return routes;
}

Operation *AIEX::findShimDmaStart(AIE::DeviceOp device) {
  Operation *found = nullptr;
  device.walk([&](Operation *op) {
    if (!isa<AIE::DMAStartOp, AIE::DMAOp>(op) ||
        !isa<AIE::ShimDMAOp>(op->getParentOp()))
      return WalkResult::advance();
    found = op;
    return WalkResult::interrupt();
  });
  return found;
}
