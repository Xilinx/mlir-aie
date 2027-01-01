//===- AIEAlignVectorAccesses.cpp -------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// vector.load and vector.store are lowered with the element's alignment only.
// Peano's opt raises the alignment of an access it can prove aligned, but it
// cannot see through patterns that core code is full of: the object of an
// object FIFO, which the lowering keeps in a stack slot and rotates; memrefs
// swapped as loop-carried values; and offsets computed from an scf.for
// induction variable that does not start at 0, or carried by the loop.
// Unproven, a vector access is split into narrower ones. This pass states what
// the IR does prove on each access, while the loops are still scf.for.
//
//===----------------------------------------------------------------------===//

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIE/Transforms/AIEBufferAllocation.h"
#include "aie/Dialect/AIE/Transforms/AIEPasses.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"

#include <limits>

namespace xilinx::AIE {
#define GEN_PASS_DEF_AIEALIGNVECTORACCESSES
#include "aie/Dialect/AIE/Transforms/AIEPasses.h.inc"
} // namespace xilinx::AIE

using namespace mlir;
using namespace xilinx;
using namespace xilinx::AIE;

namespace {

// What is known of an integer modulo a power of two: it is `residue` modulo
// `modulus`. A modulus of 1 knows nothing; a constant has the largest one.
struct Congruence {
  static constexpr uint64_t maxModulus = uint64_t(1) << 32;
  uint64_t modulus = 1;
  uint64_t residue = 0;

  static Congruence of(uint64_t modulus, uint64_t residue) {
    modulus = std::min(modulus, maxModulus);
    return {modulus, residue & (modulus - 1)};
  }
  static Congruence constant(int64_t value) {
    return of(maxModulus, static_cast<uint64_t>(value));
  }
  /// The largest power of two that divides every value.
  uint64_t divisor() const {
    return residue == 0 ? modulus : uint64_t(1) << llvm::countr_zero(residue);
  }
  Congruence operator+(Congruence o) const {
    return of(std::min(modulus, o.modulus), residue + o.residue);
  }
  Congruence operator-(Congruence o) const {
    return of(std::min(modulus, o.modulus), residue - o.residue);
  }
  bool operator==(Congruence o) const {
    return modulus == o.modulus && residue == o.residue;
  }
  /// What is known of a value that is either of two.
  static Congruence meet(Congruence a, Congruence b) {
    uint64_t m = std::min(a.modulus, b.modulus);
    if (uint64_t diff = (a.residue - b.residue) & (m - 1))
      m = std::min(m, uint64_t(1) << llvm::countr_zero(diff));
    return of(m, a.residue);
  }
  // (r1 + m1 a)(r2 + m2 b) = r1 r2 + r1 m2 b + r2 m1 a + m1 m2 a b.
  Congruence operator*(Congruence o) const {
    auto times = [](uint64_t m, uint64_t d) {
      return d >= maxModulus || m >= maxModulus / d ? maxModulus : m * d;
    };
    uint64_t m =
        std::min({times(o.modulus, divisor()), times(modulus, o.divisor()),
                  times(modulus, o.modulus)});
    return of(m, residue * o.residue);
  }
};

// What is known of an index or integer value modulo a power of two, from the
// constants, additions, subtractions, multiplications, casts, scf.for
// induction variables and loop-carried values it is computed from. Anything
// else is unknown.
class CongruenceAnalysis {
public:
  Congruence of(Value value, unsigned depth = 0) {
    if (auto it = assumed.find(value); it != assumed.end())
      return it->second;
    if (auto it = memo.find(value); it != memo.end())
      return it->second;
    Congruence result;
    if (depth > 64)
      return result;
    auto operand = [&](Value v) { return of(v, depth + 1); };
    APInt constant;
    if (auto arg = dyn_cast<BlockArgument>(value)) {
      auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
      if (loop && arg == loop.getInductionVar()) {
        // lb + k * step for every k.
        Congruence lb = operand(loop.getLowerBound());
        uint64_t step = operand(loop.getStep()).divisor();
        result = Congruence::of(std::min(lb.modulus, step), lb.residue);
      } else if (loop && arg.getArgNumber() > 0 &&
                 arg.getType().isIntOrIndex()) {
        // A loop-carried value, such as an offset advanced by a constant
        // each iteration. The loop's carried integers are solved together:
        // start from what is known of the initial values and widen each by
        // what an iteration can yield, until nothing changes. Each round that
        // changes something lowers a modulus, so there are at most 33 per
        // carried value.
        SmallVector<BlockArgument> args;
        SmallVector<Congruence> carried;
        for (auto [i, carriedArg] : llvm::enumerate(loop.getRegionIterArgs()))
          if (carriedArg.getType().isIntOrIndex()) {
            args.push_back(carriedArg);
            carried.push_back(operand(loop.getInitArgs()[i]));
          }
        for (bool changed = true; changed;) {
          changed = false;
          CongruenceAnalysis iteration;
          iteration.assumed = assumed;
          for (auto [carriedArg, known] : llvm::zip_equal(args, carried))
            iteration.assumed[carriedArg] = known;
          for (auto [carriedArg, known] : llvm::zip_equal(args, carried)) {
            Value yielded =
                loop.getYieldedValues()[carriedArg.getArgNumber() - 1];
            Congruence next =
                Congruence::meet(known, iteration.of(yielded, depth + 1));
            if (!(next == known)) {
              known = next;
              changed = true;
            }
          }
        }
        for (auto [carriedArg, known] : llvm::zip_equal(args, carried)) {
          memo[carriedArg] = known;
          if (carriedArg == arg)
            result = known;
        }
      }
    } else if (matchPattern(value, m_ConstantInt(&constant))) {
      // The low bits are all that is kept of a constant wider than 64 bits.
      result = Congruence::constant(constant.sextOrTrunc(64).getSExtValue());
    } else if (auto add = value.getDefiningOp<arith::AddIOp>()) {
      result = operand(add.getLhs()) + operand(add.getRhs());
    } else if (auto sub = value.getDefiningOp<arith::SubIOp>()) {
      result = operand(sub.getLhs()) - operand(sub.getRhs());
    } else if (auto mul = value.getDefiningOp<arith::MulIOp>()) {
      result = operand(mul.getLhs()) * operand(mul.getRhs());
    } else if (Operation *op = value.getDefiningOp();
               op && isa<arith::IndexCastOp, arith::IndexCastUIOp,
                         arith::ExtSIOp, arith::ExtUIOp>(op)) {
      // Casts keep the low bits; a narrower result is clamped below.
      result = operand(op->getOperand(0));
    }
    // Arithmetic on an N-bit integer wraps modulo 2^N, which keeps what is
    // known modulo 2^N, and no more.
    if (auto type = dyn_cast<IntegerType>(value.getType());
        type && type.getWidth() < 32)
      result = Congruence::of(
          std::min(result.modulus, uint64_t(1) << type.getWidth()),
          result.residue);
    memo[value] = result;
    return result;
  }

private:
  // Loop-carried values, taken as known while their loop is solved.
  DenseMap<Value, Congruence> assumed;
  DenseMap<Value, Congruence> memo;
};

// What is known of the alignment of memrefs' aligned pointers, where a memref
// with offset 0 starts, in bytes: 0 if nothing.
class BaseAlignment {
public:
  // Larger than any alignment: what a value is known to be aligned to while
  // a cycle it is on (loop-carried values, the slots below) is still being
  // followed. The values entering the cycle decide.
  static constexpr uint64_t optimistic = std::numeric_limits<uint64_t>::max();

  // `slotAlign` is what the objects loaded from each stack slot are known to
  // be aligned to (see solveSlotAlignment).
  explicit BaseAlignment(const DenseMap<Value, uint64_t> &slotAlign)
      : slotAlign(slotAlign) {}

  // `optimistic` for a memref on a cycle that no other value enters, or while
  // the slots are being solved.
  uint64_t of(Value memref) { return get(memref, 0); }

private:
  uint64_t get(Value memref, unsigned depth) {
    if (depth > 64)
      return 0;
    if (!following.insert(memref).second)
      return optimistic;
    uint64_t align = compute(memref, depth + 1);
    following.erase(memref);
    return align;
  }

  uint64_t compute(Value memref, unsigned depth) {
    auto both = [&](Value a, Value b) {
      return std::min(get(a, depth), get(b, depth));
    };
    // Loop-carried memrefs: the initial one and each one yielded.
    if (auto arg = dyn_cast<BlockArgument>(memref)) {
      auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
      if (!loop || arg.getArgNumber() == 0)
        return 0;
      unsigned i = arg.getArgNumber() - 1;
      return both(loop.getInitArgs()[i], loop.getYieldedValues()[i]);
    }
    Operation *def = memref.getDefiningOp();
    unsigned result = cast<OpResult>(memref).getResultNumber();
    if (auto loop = dyn_cast<scf::ForOp>(def))
      return both(loop.getInitArgs()[result], loop.getYieldedValues()[result]);
    if (auto branch = dyn_cast<scf::IfOp>(def)) {
      if (branch.getElseRegion().empty())
        return 0;
      return both(branch.thenYield().getOperand(result),
                  branch.elseYield().getOperand(result));
    }
    if (auto select = dyn_cast<arith::SelectOp>(def))
      return both(select.getTrueValue(), select.getFalseValue());
    if (auto buffer = dyn_cast<BufferOp>(def))
      return bufferBaseAlignBytes(buffer);
    if (auto assumed = dyn_cast<memref::AssumeAlignmentOp>(def)) {
      // The assumption is about where the memref starts, which is its aligned
      // pointer only if its offset is 0.
      uint64_t source = get(assumed.getMemref(), depth);
      SmallVector<int64_t> strides;
      int64_t offset;
      if (failed(assumed.getMemref().getType().getStridesAndOffset(strides,
                                                                   offset)) ||
          offset != 0)
        return source;
      return std::max<uint64_t>(assumed.getAlignment(), source);
    }
    if (auto alloca = dyn_cast<memref::AllocaOp>(def))
      return alloca.getAlignment().value_or(0);
    if (auto load = dyn_cast<memref::LoadOp>(def))
      if (auto it = slotAlign.find(load.getMemRef()); it != slotAlign.end())
        return it->second;
    // These views keep the source's aligned pointer and say where they start
    // in their type's offset. (memref.view moves the pointer.)
    if (isa<memref::ReinterpretCastOp, memref::CastOp, memref::SubViewOp,
            memref::ExpandShapeOp, memref::CollapseShapeOp,
            memref::TransposeOp>(def))
      return get(def->getOperand(0), depth);
    return 0;
  }

  const DenseMap<Value, uint64_t> &slotAlign;
  DenseSet<Value> following;
};

// The object FIFO lowering keeps a pool's objects in stack slots, rank-0
// memref.allocas that hold a memref, and rotates them as objects are
// released. LLVM does not follow a buffer's alignment through the rotation:
// after SROA, the object a core accesses is a cycle of phis, whose alignment it
// does not infer. The alignment of what each slot can hold: the smallest of
// the objects stored in it (buffers, views of them, objects of other slots),
// or 1 if it escapes.
DenseMap<Value, uint64_t> solveSlotAlignment(DeviceOp device) {
  SmallVector<memref::AllocaOp> slots;
  device.walk([&](memref::AllocaOp alloca) {
    MemRefType type = alloca.getType();
    if (type.getRank() == 0 && isa<MemRefType>(type.getElementType()))
      slots.push_back(alloca);
  });

  // Optimistic: a slot may hold objects of any alignment until its stores say
  // otherwise. Each round only lowers the values, so this terminates.
  DenseMap<Value, uint64_t> slotAlign;
  for (memref::AllocaOp slot : slots)
    slotAlign[slot.getResult()] = BaseAlignment::optimistic;
  BaseAlignment bases(slotAlign);
  for (bool changed = true; changed;) {
    changed = false;
    for (memref::AllocaOp slot : slots) {
      uint64_t align = BaseAlignment::optimistic;
      for (Operation *user : slot.getResult().getUsers()) {
        if (isa<memref::LoadOp>(user))
          continue;
        auto store = dyn_cast<memref::StoreOp>(user);
        if (store && store.getMemRef() == slot.getResult())
          align = std::min(
              align, std::max<uint64_t>(bases.of(store.getValueToStore()), 1));
        else
          align = 1; // The slot escapes: anything may be stored in it.
      }
      uint64_t &known = slotAlign[slot.getResult()];
      if (align < known) {
        known = align;
        changed = true;
      }
    }
  }
  // A slot never stored to holds nothing known.
  for (auto &[slot, align] : slotAlign)
    if (align == BaseAlignment::optimistic)
      align = 0;
  return slotAlign;
}

// What is known of where `memref` starts, in elements from its aligned
// pointer: its type's offset, or for a view with a dynamic one, what the
// view's offset operands say.
std::optional<Congruence> elementOffset(CongruenceAnalysis &congruences,
                                        Value memref, unsigned depth = 0) {
  auto type = cast<MemRefType>(memref.getType());
  int64_t offset;
  SmallVector<int64_t> strides;
  if (failed(type.getStridesAndOffset(strides, offset)))
    return std::nullopt;
  if (!ShapedType::isDynamic(offset))
    return Congruence::constant(offset);
  auto of = [&](OpFoldResult value) {
    if (auto attr = dyn_cast<Attribute>(value))
      return Congruence::constant(cast<IntegerAttr>(attr).getInt());
    return congruences.of(cast<Value>(value));
  };
  if (auto cast = memref.getDefiningOp<memref::ReinterpretCastOp>())
    return of(cast.getMixedOffsets().front());
  if (auto view = memref.getDefiningOp<memref::SubViewOp>();
      view && depth < 8) {
    MemRefType sourceType = view.getSourceType();
    SmallVector<int64_t> sourceStrides;
    int64_t sourceOffset;
    std::optional<Congruence> start =
        elementOffset(congruences, view.getSource(), depth + 1);
    if (!start ||
        failed(sourceType.getStridesAndOffset(sourceStrides, sourceOffset)) ||
        llvm::any_of(sourceStrides, ShapedType::isDynamic))
      return std::nullopt;
    for (auto [at, stride] :
         llvm::zip_equal(view.getMixedOffsets(), sourceStrides))
      *start = *start + of(at) * Congruence::constant(stride);
    return start;
  }
  return std::nullopt;
}

// The alignment a vector.load or vector.store of `memref` at `indices` is
// known to have, from the base of the memref and the congruence of the
// offset, or 0.
uint64_t accessAlignment(CongruenceAnalysis &congruences, BaseAlignment &bases,
                         Value memref, ValueRange indices) {
  auto type = dyn_cast<MemRefType>(memref.getType());
  if (!type)
    return 0;
  uint64_t base = bases.of(memref);
  if (base == BaseAlignment::optimistic)
    base = 0;
  SmallVector<int64_t> strides;
  int64_t typeOffset;
  std::optional<Congruence> offset = elementOffset(congruences, memref);
  if (base == 0 || !offset ||
      failed(type.getStridesAndOffset(strides, typeOffset)) ||
      llvm::any_of(strides, ShapedType::isDynamic))
    return 0;
  Type elt = type.getElementType();
  uint64_t eltBits;
  if (auto vec = dyn_cast<VectorType>(elt);
      vec && vec.getElementType().isIntOrFloat())
    eltBits = vec.getNumElements() *
              static_cast<uint64_t>(vec.getElementTypeBitWidth());
  else if (elt.isIntOrFloat())
    eltBits = elt.getIntOrFloatBitWidth();
  else
    return 0;
  if (eltBits % 8 != 0)
    return 0;
  Congruence elements = *offset;
  for (auto [index, stride] : llvm::zip_equal(indices, strides))
    elements = elements + congruences.of(index) * Congruence::constant(stride);
  Congruence bytes = elements * Congruence::constant(eltBits / 8);
  return std::min(base, bytes.divisor());
}

struct AIEAlignVectorAccessesPass
    : xilinx::AIE::impl::AIEAlignVectorAccessesBase<
          AIEAlignVectorAccessesPass> {
  void runOnOperation() override {
    DeviceOp device = getOperation();
    DenseMap<Value, uint64_t> slotAlign = solveSlotAlignment(device);
    BaseAlignment bases(slotAlign);
    CongruenceAnalysis congruences;
    OpBuilder builder(device.getContext());
    auto align = [&](Operation *op, Value memref, ValueRange indices,
                     std::optional<uint64_t> current, Type vectorType) {
      // A vector of index has no width here.
      auto vec = cast<VectorType>(vectorType);
      if (!vec.getElementType().isIntOrFloat())
        return;
      uint64_t known = accessAlignment(congruences, bases, memref, indices);
      // Nothing above the access's own size is of use to it.
      uint64_t size = vec.getNumElements() *
                      static_cast<uint64_t>(vec.getElementTypeBitWidth()) / 8;
      known = std::min(known, std::max<uint64_t>(llvm::PowerOf2Ceil(size), 1));
      if (known > current.value_or(0) &&
          known * 8 > vec.getElementTypeBitWidth())
        op->setAttr("alignment", builder.getI64IntegerAttr(known));
    };
    device.walk([&](Operation *op) {
      if (auto load = dyn_cast<vector::LoadOp>(op))
        align(op, load.getBase(), load.getIndices(), load.getAlignment(),
              load.getVectorType());
      else if (auto store = dyn_cast<vector::StoreOp>(op))
        align(op, store.getBase(), store.getIndices(), store.getAlignment(),
              store.getVectorType());
    });
  }
};

} // namespace

std::unique_ptr<OperationPass<DeviceOp>>
xilinx::AIE::createAIEAlignVectorAccessesPass() {
  return std::make_unique<AIEAlignVectorAccessesPass>();
}
