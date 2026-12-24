//===- BFP16MatMulOperands.cpp - Operands of bfp16 matmuls --------------===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Patterns that let AIE2P bfp16 matmuls load their operands as bfp16ebs8
// blocks (72 bytes: per row, an exponent byte then 8 mantissa bytes) instead
// of converting bf16 tiles before every multiply.
//
//===----------------------------------------------------------------------===//

#include "BFP16MatMulOperands.h"

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIE/Transforms/AIEBufferAllocation.h"
#include "aie/Dialect/AIE/Transforms/AIECoreRounding.h"
#include "aie/Dialect/AIE/Transforms/AIEFoldEvaluate.h"
#include "aie/Dialect/AIEVec/IR/AIEVecOps.h"
#include "mlir/Analysis/AliasAnalysis/LocalAliasAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Utils/MemRefUtils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Utils/VectorUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/MathExtras.h"

#include <numeric>

using namespace mlir;
using namespace xilinx;
using namespace xilinx::aievec;

namespace {

/// The type of a FIFO stream's address. Loops carry it as a pointer, not as
/// an integer converted at every access.
Type fifoAddrType(MLIRContext *ctx) { return LLVM::LLVMPointerType::get(ctx); }

constexpr int64_t kTile = 64;    // Values in an 8x8 tile.
constexpr int64_t kExpBytes = 8; // Exponent bytes in a block.
constexpr int64_t kFill = 64;    // Bytes a load FIFO fill reads.
// Upper bound used for divisors, also standing for "divisible by anything".
constexpr int64_t kMaxDiv = 1 << 30;

/// Returns `v` with the views it is made of looked through.
static Value viewRoot(Value v) {
  if (auto m = dyn_cast<TypedValue<BaseMemRefType>>(v))
    return memref::skipViewLikeOps(m);
  return v;
}

/// Whether `op` is a view of its first operand that the patterns look
/// through: a reshape or cast of all of it, or (with `part`) a subview or a
/// reinterpret_cast of part of it.
static bool isViewOf(Operation *op, bool part = true) {
  return isa<memref::CollapseShapeOp, memref::ExpandShapeOp, memref::CastOp,
             memref::MemorySpaceCastOp>(op) ||
         (part && isa<memref::SubViewOp, memref::ReinterpretCastOp>(op));
}

/// Returns the memory `v` is, or that `v` reshapes or casts as a whole (or,
/// with `subviews`, takes part of): an aie.buffer, or a function's own
/// memref.alloca; null otherwise.
static Value rootMemory(Value v, bool subviews = true) {
  while (Operation *d = v.getDefiningOp()) {
    if (isa<AIE::BufferOp, memref::AllocaOp>(d))
      return d->getResult(0);
    if (!isViewOf(d, subviews))
      return {};
    v = d->getOperand(0);
  }
  return {};
}

static AIE::BufferOp rootBuffer(Value v, bool subviews = true) {
  Value m = rootMemory(v, subviews);
  return m ? m.getDefiningOp<AIE::BufferOp>() : nullptr;
}

static int64_t mulCapped(int64_t a, int64_t b) {
  return (a >= kMaxDiv / std::max<int64_t>(b, 1)) ? kMaxDiv : a * b;
}

/// Returns a divisor, at most kMaxDiv, of every product of a multiple of `a`
/// and a multiple of `b`: a * b, or only its power of two if that is larger.
static int64_t mulDivisors(int64_t a, int64_t b) {
  int64_t product;
  if (!llvm::MulOverflow(a, b, product) && product <= kMaxDiv)
    return product;
  int twos = llvm::countr_zero(static_cast<uint64_t>(a)) +
             llvm::countr_zero(static_cast<uint64_t>(b));
  return std::min(kMaxDiv, int64_t(1) << std::min(twos, 62));
}

/// Where the memref a transfer accesses puts its elements in its buffer: the
/// element offset of its start, static (`offset`) or the run-time offset of
/// the memref.reinterpret_cast that makes it (`dynOffset`), and its strides.
struct ViewLayout {
  int64_t offset = 0;
  Value dynOffset;
  SmallVector<int64_t> strides;
};

/// The layout of `v`'s memref when its shape and strides are static.
static std::optional<ViewLayout> viewLayout(Value v) {
  auto t = dyn_cast<MemRefType>(v.getType());
  if (!t || !t.hasStaticShape())
    return std::nullopt;
  ViewLayout l;
  if (failed(t.getStridesAndOffset(l.strides, l.offset)) ||
      llvm::any_of(l.strides, ShapedType::isDynamic))
    return std::nullopt;
  if (ShapedType::isDynamic(l.offset)) {
    auto rc = v.getDefiningOp<memref::ReinterpretCastOp>();
    if (!rc || rc.getOffsets().size() != 1)
      return std::nullopt;
    l.dynOffset = rc.getOffsets()[0];
  }
  return l;
}

static int64_t knownDivisor(Value v, int depth = 0);

/// Returns a known divisor of the affine expression `e`, whose dims and
/// symbols are `operands`.
static int64_t exprDivisor(AffineExpr e, ValueRange operands, unsigned nDims,
                           int depth) {
  if (auto c = dyn_cast<AffineConstantExpr>(e))
    return c.getValue() ? std::abs(c.getValue()) : kMaxDiv;
  if (auto d = dyn_cast<AffineDimExpr>(e))
    return knownDivisor(operands[d.getPosition()], depth + 1);
  if (auto s = dyn_cast<AffineSymbolExpr>(e))
    return knownDivisor(operands[nDims + s.getPosition()], depth + 1);
  auto bin = cast<AffineBinaryOpExpr>(e);
  int64_t l = exprDivisor(bin.getLHS(), operands, nDims, depth);
  int64_t r = exprDivisor(bin.getRHS(), operands, nDims, depth);
  switch (bin.getKind()) {
  case AffineExprKind::Add:
    return std::gcd(l, r);
  case AffineExprKind::Mul:
    return mulDivisors(l, r);
  case AffineExprKind::Mod:
    // x mod c = x - c * (x floordiv c)
    if (auto c = dyn_cast<AffineConstantExpr>(bin.getRHS()))
      return std::gcd(l, std::abs(c.getValue()));
    return 1;
  default:
    return 1;
  }
}

/// Returns a divisor of the index `v` that follows from how it is computed,
/// or 1.
static int64_t knownDivisor(Value v, int depth) {
  if (depth > 16)
    return 1;
  if (std::optional<int64_t> c = getConstantIntValue(v))
    return *c ? std::abs(*c) : kMaxDiv;
  if (auto arg = dyn_cast<BlockArgument>(v)) {
    auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
    if (!loop)
      return 1;
    if (arg == loop.getInductionVar())
      return std::gcd(knownDivisor(loop.getLowerBound(), depth + 1),
                      knownDivisor(loop.getStep(), depth + 1));
    // An iter_arg incremented by the same value every iteration, such as a
    // pointer the loop advances.
    OpOperand *init = loop.getTiedLoopInit(arg);
    Value next = loop.getTiedLoopYieldedValue(arg)->get();
    auto add = next.getDefiningOp<arith::AddIOp>();
    if (!init || !add || (add.getLhs() != arg && add.getRhs() != arg))
      return 1;
    Value step = add.getLhs() == arg ? add.getRhs() : add.getLhs();
    return std::gcd(knownDivisor(init->get(), depth + 1),
                    knownDivisor(step, depth + 1));
  }
  Operation *d = v.getDefiningOp();
  if (isa<arith::AddIOp, arith::SubIOp>(d))
    return std::gcd(knownDivisor(d->getOperand(0), depth + 1),
                    knownDivisor(d->getOperand(1), depth + 1));
  if (isa<arith::MulIOp>(d))
    return mulDivisors(knownDivisor(d->getOperand(0), depth + 1),
                       knownDivisor(d->getOperand(1), depth + 1));
  if (isa<arith::IndexCastOp, arith::IndexCastUIOp>(d))
    return knownDivisor(d->getOperand(0), depth + 1);
  if (auto ap = dyn_cast<affine::AffineApplyOp>(d))
    return exprDivisor(ap.getAffineMap().getResult(0), ap.getMapOperands(),
                       ap.getAffineMap().getNumDims(), depth);
  return 1;
}

/// Returns the trip count of `loop` if it is static.
static std::optional<int64_t> staticTrips(scf::ForOp loop) {
  std::optional<APInt> n = loop.getStaticTripCount();
  return n ? std::optional<int64_t>(n->getSExtValue()) : std::nullopt;
}

/// Returns the trip count of `loop` if it is static, otherwise 2: a loop
/// whose trip count is only known at run time is assumed to repeat.
static int64_t tripsOrTwo(scf::ForOp loop) {
  return staticTrips(loop).value_or(2);
}

/// A read of a whole tile from an aie.buffer.
struct TileRead {
  vector::TransferReadOp read;
  Value mem;
};

/// Returns true if `op` reads or writes one whole tile: 64 contiguous values
/// of its static contiguous memref, at a multiple of 64 values from the start
/// of the buffer.
static bool isTileTransfer(VectorTransferOpInterface op) {
  if (op.getMask() || !op.getPermutationMap().isMinorIdentity())
    return false;
  if (llvm::any_of(op.getInBoundsValues(), [](bool b) { return !b; }))
    return false;
  auto memTy = dyn_cast<MemRefType>(op.getBase().getType());
  VectorType vecTy = op.getVectorType();
  std::optional<ViewLayout> view = viewLayout(op.getBase());
  if (!view || vecTy.getNumElements() != kTile)
    return false;
  // Contiguous: one run of the memref's elements.
  int64_t mr = memTy.getRank();
  if (vecTy.getRank() > mr || !vector::isContiguousSlice(memTy, vecTy))
    return false;
  // Tile-aligned: the element offset is a multiple of the tile size.
  int64_t div = view->dynOffset ? knownDivisor(view->dynOffset)
                : view->offset  ? std::abs(view->offset)
                                : kMaxDiv;
  for (int64_t i = mr - 1; i >= 0; --i)
    div = std::gcd(
        div, mulDivisors(knownDivisor(op.getIndices()[i]), view->strides[i]));
  return div % kTile == 0;
}

/// Whether `t` holds whole bf16 or f32 tiles in an identity layout.
static bool isTileMemory(MemRefType t) {
  return t.hasStaticShape() && t.getLayout().isIdentity() &&
         isa<BFloat16Type, Float32Type>(t.getElementType()) &&
         t.getNumElements() % kTile == 0;
}

/// Returns the read that `conv` converts if it reads a whole tile of an
/// identity-layout bf16 or f32 aie.buffer.
static std::optional<TileRead> getTileRead(ToBFP16Op conv) {
  VectorType srcTy = conv.getSource().getType();
  if (srcTy.getNumElements() != kTile)
    return std::nullopt;
  Value src = conv.getSource();
  while (auto sc = src.getDefiningOp<vector::ShapeCastOp>())
    src = sc.getSource();
  auto read = src.getDefiningOp<vector::TransferReadOp>();
  if (!read || !isTileTransfer(read))
    return std::nullopt;
  Value mem = rootMemory(read.getBase());
  if (!mem)
    return std::nullopt;
  if (!isTileMemory(cast<MemRefType>(mem.getType())))
    return std::nullopt;
  return TileRead{read, mem};
}

/// Builds the element offset of `op` from the start of its buffer, through a
/// memref isTileTransfer accepts.
static AffineExpr flatOffsetExpr(Value base, ValueRange indices,
                                 SmallVectorImpl<Value> &syms);

static Value linearOffset(OpBuilder &b, Location loc,
                          VectorTransferOpInterface op) {
  SmallVector<Value> syms;
  AffineExpr e = flatOffsetExpr(op.getBase(), op.getIndices(), syms);
  return affine::expandAffineExpr(b, loc, e, /*dimValues=*/{}, syms);
}

/// Builds the index of the tile that `op` accesses in its buffer.
static Value tileIndex(OpBuilder &b, Location loc,
                       VectorTransferOpInterface op) {
  return arith::DivUIOp::create(b, loc, linearOffset(b, loc, op),
                                arith::ConstantIndexOp::create(b, loc, kTile));
}

/// The locks that guard a buffer: for each DMA buffer descriptor that moves
/// it, the lock acquired last before it and the lock released first after
/// it, along the descriptor chain (blocks joined by aie.next_bd). If another
/// core uses the buffer, any lock may guard it.
struct BufferLocks {
  DenseSet<Value> locks;
  bool any = false;

  bool contains(Value lock) const { return any || locks.contains(lock); }
};

/// Calls `fn` on each DMA buffer descriptor of `buf`'s device that moves
/// `buf` or part of it, until `fn` interrupts; returns whether it did.
static bool forEachDMABD(AIE::BufferOp buf,
                         function_ref<WalkResult(AIE::DMABDOp)> fn) {
  auto dev = buf->getParentOfType<AIE::DeviceOp>();
  return dev && dev.walk([&](AIE::DMABDOp bd) {
                     return rootBuffer(bd.getBuffer()) == buf
                                ? fn(bd)
                                : WalkResult::advance();
                   })
                    .wasInterrupted();
}

static BufferLocks bufferLocks(AIE::BufferOp buf, Operation *core) {
  BufferLocks bl;
  SmallVector<Value> work = {buf.getBuffer()};
  while (!work.empty()) {
    Value v = work.pop_back_val();
    for (Operation *user : v.getUsers()) {
      if (isa<ViewLikeOpInterface>(user))
        work.push_back(user->getResult(0));
      else if (auto c = user->getParentOfType<AIE::CoreOp>(); c && c != core)
        bl.any = true;
    }
  }
  auto dev = buf->getParentOfType<AIE::DeviceOp>();
  if (!dev)
    return bl;
  // The chain's next and previous descriptor blocks.
  auto next = [](Block *b) -> Block * {
    auto n = dyn_cast<AIE::NextBDOp>(b->getTerminator());
    return n ? n.getDest() : nullptr;
  };
  auto prev = [&](Block *b) -> Block * {
    for (Block *p : b->getPredecessors())
      if (next(p) == b)
        return p;
    return nullptr;
  };
  // The first lock op that `want` accepts from `bd` on, backward or forward
  // along the chain.
  auto scan = [&](AIE::DMABDOp bd, bool forward,
                  function_ref<bool(AIE::UseLockOp)> want) -> Value {
    Block *blk = bd->getBlock();
    Operation *op = forward ? bd->getNextNode() : bd->getPrevNode();
    for (unsigned n = 0; blk && n < 64; ++n) {
      for (; op; op = forward ? op->getNextNode() : op->getPrevNode())
        if (auto ul = dyn_cast<AIE::UseLockOp>(op); ul && want(ul))
          return ul.getLock();
      blk = forward ? next(blk) : prev(blk);
      if (blk)
        op = forward ? &blk->front() : &blk->back();
    }
    return Value();
  };
  forEachDMABD(buf, [&](AIE::DMABDOp bd) {
    for (Value lock : {scan(bd, /*forward=*/false,
                            [](AIE::UseLockOp ul) {
                              return ul.acquire() || ul.acquireGE();
                            }),
                       scan(bd, /*forward=*/true,
                            [](AIE::UseLockOp ul) { return ul.release(); })})
      if (lock)
        bl.locks.insert(lock);
    return WalkResult::advance();
  });
  return bl;
}

/// Whether a DMA moves `buf`, or part of it.
static bool usedByDMA(AIE::BufferOp buf) {
  return forEachDMABD(buf,
                      [](AIE::DMABDOp) { return WalkResult::interrupt(); });
}

/// The calls of the private function `fn`, if it has some and nothing else
/// uses it.
static std::optional<SmallVector<func::CallOp>> callsOf(func::FuncOp fn) {
  if (!fn.isPrivate())
    return std::nullopt;
  auto uses = SymbolTable::getSymbolUses(fn, fn->getParentOp());
  if (!uses || uses->empty())
    return std::nullopt;
  SmallVector<func::CallOp> calls;
  for (const SymbolTable::SymbolUse &u : *uses) {
    auto call = dyn_cast<func::CallOp>(u.getUser());
    if (!call)
      return std::nullopt;
    calls.push_back(call);
  }
  return calls;
}

/// The aie.buffer each call of the private function that `arg` is an
/// argument of passes for it (through a cast of its memory space), in call
/// order; empty if some call passes anything else.
static SmallVector<AIE::BufferOp> passedBuffers(BlockArgument arg) {
  auto fn = dyn_cast<func::FuncOp>(arg.getOwner()->getParentOp());
  std::optional<SmallVector<func::CallOp>> calls =
      fn && arg.getOwner() == &fn.front() ? callsOf(fn) : std::nullopt;
  if (!calls)
    return {};
  SmallVector<AIE::BufferOp> out;
  for (func::CallOp call : *calls) {
    Value passed = call.getOperand(arg.getArgNumber());
    if (auto cast = passed.getDefiningOp<memref::MemorySpaceCastOp>())
      passed = cast.getSource();
    auto buf = passed.getDefiningOp<AIE::BufferOp>();
    if (!buf)
      return {};
    out.push_back(buf);
  }
  return out;
}

/// Returns a divisor of what every call passes for `arg`, an index argument of
/// a function, or 1.
static int64_t knownArgDivisor(BlockArgument arg) {
  auto fn = dyn_cast<func::FuncOp>(arg.getOwner()->getParentOp());
  std::optional<SmallVector<func::CallOp>> calls =
      fn && arg.getOwner() == &fn.front() ? callsOf(fn) : std::nullopt;
  if (!calls)
    return 1;
  int64_t div = kMaxDiv;
  for (func::CallOp call : *calls)
    div = std::gcd(div, knownDivisor(call.getOperand(arg.getArgNumber())));
  return div;
}

/// Whether the i8 memref `mem` is known to start at a multiple of kFill
/// bytes: it does so in an aie.buffer that is at one, by its address or by
/// the alignment it will be placed with, or in an argument that every call
/// passes such a buffer for. A resident buffer without an address can still
/// be given that of its twin in another device, which need not be a multiple.
static bool isFillAligned(Value mem) {
  std::optional<ViewLayout> view = viewLayout(mem);
  if (!view)
    return false;
  int64_t offset =
      view->dynOffset ? knownDivisor(view->dynOffset) : view->offset;
  if (offset % kFill != 0)
    return false;
  while (Operation *d = mem.getDefiningOp()) {
    if (!isViewOf(d))
      break;
    mem = d->getOperand(0);
  }
  SmallVector<AIE::BufferOp> bufs;
  if (auto buf = mem.getDefiningOp<AIE::BufferOp>())
    bufs.push_back(buf);
  else if (auto arg = dyn_cast<BlockArgument>(mem))
    bufs = passedBuffers(arg);
  return !bufs.empty() && llvm::all_of(bufs, [](AIE::BufferOp buf) {
    if (std::optional<uint32_t> address = buf.getAddress())
      return *address % kFill == 0;
    if (buf.getResidentAttr())
      return false;
    const AIE::AIETargetModel &tm = AIE::getTargetModel(buf);
    int64_t align =
        AIE::bufferAlignBytes(buf, tm.getComputeTileLoadStoreBusWidth(),
                              tm.getComputeTileMaxVectorAlignBits());
    return align % kFill == 0;
  });
}

/// MLIR's local alias analysis, which also knows that aie.buffer ops (which
/// declare no allocation effect) are distinct memory, from each other and
/// from allocations; and that two arguments of a private function do not
/// alias when every call passes them different buffers.
class BufferAliasAnalysis : public LocalAliasAnalysis {
protected:
  AliasResult aliasImpl(Value lhs, Value rhs) override {
    AliasResult r = LocalAliasAnalysis::aliasImpl(lhs, rhs);
    if (!r.isMay())
      return r;
    auto root = viewRoot;
    // Arguments that get distinct buffers at every call (passedBuffers), or
    // one of them and the function's own memory.
    auto la = dyn_cast<BlockArgument>(root(lhs));
    auto ra = dyn_cast<BlockArgument>(root(rhs));
    if (la && ra && la != ra && la.getOwner() == ra.getOwner()) {
      SmallVector<AIE::BufferOp> lb = passedBuffers(la), rb = passedBuffers(ra);
      if (!lb.empty() && lb.size() == rb.size() &&
          llvm::all_of(llvm::zip(lb, rb),
                       [](auto p) { return std::get<0>(p) != std::get<1>(p); }))
        return AliasResult::NoAlias;
    }
    for (auto [arg, other] :
         {std::pair(la, root(rhs)), std::pair(ra, root(lhs))})
      if (arg && !passedBuffers(arg).empty() &&
          isa_and_nonnull<memref::AllocaOp>(other.getDefiningOp()))
        return AliasResult::NoAlias;
    Operation *a = root(lhs).getDefiningOp(), *b = root(rhs).getDefiningOp();
    auto isBuffer = [](Operation *op) {
      return isa_and_nonnull<AIE::BufferOp>(op);
    };
    auto isMemory = [](Operation *op) {
      return isa_and_nonnull<AIE::BufferOp, memref::AllocOp, memref::AllocaOp,
                             memref::GetGlobalOp>(op);
    };
    if (a != b && (isBuffer(a) || isBuffer(b)) && isMemory(a) && isMemory(b))
      return AliasResult::NoAlias;
    return r;
  }
};

/// Returns true if `op` itself may write or free memory that `mem` views
/// (the ops inside it are checked on their own).
static bool mayWrite(Operation *op, Value mem) {
  if (op->hasTrait<OpTrait::HasRecursiveMemoryEffects>())
    return false;
  return BufferAliasAnalysis().getModRef(op, mem).isMod();
}

/// Returns true if `op` may modify `buf`: it writes memory that may alias it,
/// has unknown effects, or acquires a lock of a DMA that fills `buf`.
static bool mayChange(Operation *op, Value mem, const BufferLocks &locks) {
  if (auto ul = dyn_cast<AIE::UseLockOp>(op))
    return (ul.acquire() || ul.acquireGE()) && locks.contains(ul.getLock());
  return mayWrite(op, mem);
}

static bool loopMayChange(scf::ForOp loop, Value mem,
                          const BufferLocks &locks) {
  return loop.getBody()
      ->walk([&](Operation *op) {
        return mayChange(op, mem, locks) ? WalkResult::interrupt()
                                         : WalkResult::advance();
      })
      .wasInterrupted();
}

/// Returns how often one execution of `loop` executes `op`.
static int64_t runsPerExecution(Operation *op, scf::ForOp loop) {
  int64_t n = 1;
  for (auto l = op->getParentOfType<scf::ForOp>(); l;
       l = l->getParentOfType<scf::ForOp>()) {
    n = mulCapped(n, tripsOrTwo(l));
    if (l == loop)
      break;
  }
  return n;
}

/// Returns true if the tile's buffers, its core's stack and `extra` more
/// bytes fit in the tile's local memory.
static bool fitsInCoreMemory(AIE::BufferOp buf, int64_t extra) {
  auto dev = buf->getParentOfType<AIE::DeviceOp>();
  auto tile = buf.getTile().getDefiningOp<AIE::TileOp>();
  if (!dev || !tile)
    return false;
  int64_t bytes = extra;
  dev.walk([&](AIE::BufferOp b) {
    if (b.getTile() == buf.getTile())
      bytes += b.getAllocationSize();
  });
  dev.walk([&](AIE::CoreOp core) {
    if (core.getTile() == buf.getTile())
      bytes += core.getEffectiveStackSize();
  });
  return bytes <= int64_t(dev.getTargetModel().getLocalMemorySize());
}

/// Returns the index `v` as an affine expression whose symbols are the values
/// in `syms`. Values that are not affine in others become new symbols.
static AffineExpr toExpr(Value v, SmallVectorImpl<Value> &syms, int depth = 0) {
  MLIRContext *ctx = v.getContext();
  if (std::optional<int64_t> c = getConstantIntValue(v))
    return getAffineConstantExpr(*c, ctx);
  if (depth < 12) {
    if (auto ap = v.getDefiningOp<affine::AffineApplyOp>()) {
      AffineMap m = ap.getAffineMap();
      ValueRange ops = ap.getMapOperands();
      SmallVector<AffineExpr> dims, symbols;
      for (unsigned i = 0; i < m.getNumDims(); ++i)
        dims.push_back(toExpr(ops[i], syms, depth + 1));
      for (unsigned i = 0; i < m.getNumSymbols(); ++i)
        symbols.push_back(toExpr(ops[m.getNumDims() + i], syms, depth + 1));
      return m.getResult(0).replaceDimsAndSymbols(dims, symbols);
    }
    if (auto add = v.getDefiningOp<arith::AddIOp>())
      return toExpr(add.getLhs(), syms, depth + 1) +
             toExpr(add.getRhs(), syms, depth + 1);
    if (auto mul = v.getDefiningOp<arith::MulIOp>()) {
      if (std::optional<int64_t> c = getConstantIntValue(mul.getRhs()))
        return toExpr(mul.getLhs(), syms, depth + 1) * *c;
      if (std::optional<int64_t> c = getConstantIntValue(mul.getLhs()))
        return toExpr(mul.getRhs(), syms, depth + 1) * *c;
    }
  }
  auto it = llvm::find(syms, v);
  if (it == syms.end()) {
    syms.push_back(v);
    it = std::prev(syms.end());
  }
  return getAffineSymbolExpr(it - syms.begin(), ctx);
}

/// The element offset of `indices` into `base` from its buffer's start, by
/// `base`'s view layout (viewLayout must accept it), the run-time values it
/// takes as symbols in `syms`.
static AffineExpr flatOffsetExpr(Value base, ValueRange indices,
                                 SmallVectorImpl<Value> &syms) {
  ViewLayout view = *viewLayout(base);
  AffineExpr e = view.dynOffset
                     ? toExpr(view.dynOffset, syms)
                     : getAffineConstantExpr(view.offset, base.getContext());
  for (int64_t i = indices.size() - 1; i >= 0; --i)
    e = e + toExpr(indices[i], syms) * view.strides[i];
  return e;
}

/// Splits `v` into a value plus a constant.
static std::pair<Value, int64_t> splitConstant(Value v) {
  int64_t c = 0;
  while (auto add = v.getDefiningOp<arith::AddIOp>()) {
    if (std::optional<int64_t> x = getConstantIntValue(add.getRhs())) {
      c += *x;
      v = add.getLhs();
    } else if (std::optional<int64_t> x = getConstantIntValue(add.getLhs())) {
      c += *x;
      v = add.getRhs();
    } else {
      break;
    }
  }
  return {v, c};
}

/// Evaluates `exprs` for every combination of values of `syms`, which must all
/// be induction variables of loops with static bounds. Returns nullopt if
/// that is not the case or if there are too many combinations.
static std::optional<SmallVector<SmallVector<int64_t>>>
valuesOver(ArrayRef<AffineExpr> exprs, ArrayRef<Value> syms) {
  SmallVector<SmallVector<int64_t>> ranges;
  int64_t total = 1;
  for (Value v : syms) {
    auto arg = dyn_cast<BlockArgument>(v);
    auto loop =
        arg ? dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp()) : nullptr;
    if (!loop || loop.getInductionVar() != arg)
      return std::nullopt;
    std::optional<int64_t> lb = getConstantIntValue(loop.getLowerBound());
    std::optional<int64_t> st = getConstantIntValue(loop.getStep());
    std::optional<int64_t> n = staticTrips(loop);
    if (!lb || !st || !n || *n <= 0 || *n > 4096 / total)
      return std::nullopt;
    total *= *n;
    SmallVector<int64_t> r;
    for (int64_t i = 0; i < *n; ++i)
      r.push_back(*lb + i * *st);
    ranges.push_back(std::move(r));
  }
  SmallVector<SmallVector<int64_t>> out;
  SmallVector<size_t> at(syms.size(), 0);
  for (int64_t n = 0; n < total; ++n) {
    SmallVector<AffineExpr> vals;
    for (size_t i = 0; i < syms.size(); ++i)
      vals.push_back(
          getAffineConstantExpr(ranges[i][at[i]], syms[i].getContext()));
    SmallVector<int64_t> row;
    for (AffineExpr e : exprs) {
      auto c = dyn_cast<AffineConstantExpr>(
          simplifyAffineExpr(e.replaceSymbols(vals), 0, 0));
      if (!c)
        return std::nullopt;
      row.push_back(c.getValue());
    }
    out.push_back(std::move(row));
    for (size_t i = 0; i < syms.size(); ++i) {
      if (++at[i] < ranges[i].size())
        break;
      at[i] = 0;
    }
  }
  return out;
}

/// The order of the T blocks in a bfp16 copy. A loop of K iterations that
/// reads r tiles per iteration, d tiles apart, and advances s tiles per
/// iteration, reads tile t = s*k + d*i + rest as block rest*r*K + r*k + i, so
/// it reads the blocks in order. With s = 0, tile t is block t.
struct Layout {
  int64_t s = 0, K = 1, d = 1, r = 1, T = 0;

  bool operator==(const Layout &o) const {
    return s == o.s && K == o.K && d == o.d && r == o.r && T == o.T;
  }
  bool identity() const { return s == 0; }

  /// Returns the (stride, extent) of the lower and the higher of the two
  /// digits of t that the loop walks.
  std::pair<std::pair<int64_t, int64_t>, std::pair<int64_t, int64_t>>
  digits() const {
    std::pair<int64_t, int64_t> k = {s, K}, i = {d, r};
    return s < d ? std::pair(k, i) : std::pair(i, k);
  }

  static std::optional<Layout> make(int64_t s, int64_t K, int64_t d, int64_t r,
                                    int64_t T) {
    Layout l{s, K, d, r, T};
    if (s <= 0 || K <= 0 || d <= 0 || r <= 0 || T <= 0)
      return std::nullopt;
    auto [lo, hi] = l.digits();
    if (hi.first % (lo.first * lo.second) || T % (hi.first * hi.second))
      return std::nullopt;
    return l;
  }

  /// Builds the block index of tile `t`.
  Value block(OpBuilder &b, Location loc, Value t) const {
    if (identity())
      return t;
    auto c = [&](int64_t v) -> Value {
      return arith::ConstantIndexOp::create(b, loc, v);
    };
    auto div = [&](Value x, int64_t v) -> Value {
      return v == 1 ? x : arith::DivUIOp::create(b, loc, x, c(v)).getResult();
    };
    auto rem = [&](Value x, int64_t v) -> Value {
      return arith::RemUIOp::create(b, loc, x, c(v));
    };
    auto mul = [&](Value x, int64_t v) -> Value {
      return v == 1 ? x : arith::MulIOp::create(b, loc, x, c(v)).getResult();
    };
    auto add = [&](Value x, Value y) -> Value {
      return arith::AddIOp::create(b, loc, x, y);
    };
    auto [lo, hi] = digits();
    int64_t m = hi.first / (lo.first * lo.second);
    Value k = rem(div(t, s), K), i = rem(div(t, d), r);
    Value rest =
        add(rem(t, lo.first), mul(add(rem(div(t, lo.first * lo.second), m),
                                      mul(div(t, hi.first * hi.second), m)),
                                  lo.first));
    return add(mul(rest, r * K), add(mul(k, r), i));
  }
};

/// A tile read at an iter_arg index that starts at `init` and advances by
/// `step` tiles every iteration of `loop`.
struct SteppedRead {
  scf::ForOp loop;
  Value init;
  int64_t step;
  int64_t trips;
};

static std::optional<SteppedRead> steppedRead(vector::TransferReadOp rd) {
  // The index is from the start of the read's memref, so the read must be
  // of the buffer itself or of a view at its start.
  auto loop = dyn_cast<scf::ForOp>(rd->getParentOp());
  std::optional<ViewLayout> view = viewLayout(rd.getBase());
  if (!loop || rd.getIndices().size() != 1 || !view || view->dynOffset ||
      view->offset != 0 ||
      !memref::isStaticShapeAndContiguousRowMajor(
          cast<MemRefType>(rd.getBase().getType())))
    return std::nullopt;
  auto arg = dyn_cast<BlockArgument>(rd.getIndices()[0]);
  if (!arg || arg.getOwner() != loop.getBody() || arg.getArgNumber() == 0)
    return std::nullopt;
  auto [base, c] = splitConstant(loop.getTiedLoopYieldedValue(arg)->get());
  std::optional<int64_t> trips = staticTrips(loop);
  if (base != arg || c <= 0 || c % kTile || !trips || *trips <= 0)
    return std::nullopt;
  return SteppedRead{loop, loop.getTiedLoopInit(arg)->get(), c / kTile, *trips};
}

/// Reads of one buffer in one loop that can share a load stream. Each read is
/// paired with its position among the r blocks of an iteration.
struct Stream {
  scf::ForOp loop;
  SmallVector<std::pair<vector::TransferReadOp, int64_t>> reads;
  Value init; // Element index of the first tile.
};

/// Picks the block order for a copy of T tiles so that a loop advancing
/// through `reads` reads consecutive blocks, and returns the streams this
/// enables.
static std::pair<Layout, SmallVector<Stream, 2>>
chooseLayout(ArrayRef<vector::TransferReadOp> reads, int64_t T) {
  llvm::MapVector<Operation *, SmallVector<vector::TransferReadOp>> byLoop;
  for (vector::TransferReadOp rd : reads)
    if (std::optional<SteppedRead> sr = steppedRead(rd))
      byLoop[sr->loop].push_back(rd);
  std::optional<Layout> chosen;
  SmallVector<Stream, 2> streams;
  for (auto &[loopOp, rds] : byLoop) {
    SteppedRead first = *steppedRead(rds.front());
    SmallVector<Value> syms;
    SmallVector<AffineExpr> exprs;
    bool ok = true;
    for (vector::TransferReadOp rd : rds) {
      SteppedRead sr = *steppedRead(rd);
      ok &= sr.step == first.step;
      exprs.push_back(toExpr(sr.init, syms));
    }
    if (!ok)
      continue;
    std::optional<SmallVector<SmallVector<int64_t>>> vals =
        valuesOver(exprs, syms);
    if (!vals)
      continue;
    // Each read must be at a fixed tile offset from the first one.
    SmallVector<int64_t> off;
    for (size_t j = 0; j < rds.size(); ++j) {
      int64_t o = (*vals)[0][j] - (*vals)[0][0];
      for (auto &row : *vals)
        ok &= row[j] - row[0] == o && row[j] % kTile == 0;
      off.push_back(o / kTile);
    }
    int64_t lo = *llvm::min_element(off);
    SmallVector<int64_t> distinct;
    for (int64_t &o : off) {
      o -= lo;
      if (!llvm::is_contained(distinct, o))
        distinct.push_back(o);
    }
    llvm::sort(distinct);
    int64_t r = distinct.size(), d = r > 1 ? distinct[1] : 1;
    for (int64_t j = 0; j < r; ++j)
      ok &= distinct[j] == j * d;
    if (!ok || r > 4)
      continue;
    std::optional<Layout> layout =
        Layout::make(first.step, first.trips, d, r, T);
    if (!layout || (chosen && !(*chosen == *layout)))
      continue;
    // Every entry into the loop must start at the first block of a group.
    int64_t lowest = 0;
    for (size_t j = 0; j < rds.size(); ++j)
      if (off[j] == 0)
        lowest = j;
    for (auto &row : *vals) {
      int64_t t = row[lowest] / kTile;
      ok &= t >= 0 && t < T && (t / layout->s) % layout->K == 0 &&
            (t / layout->d) % layout->r == 0;
    }
    if (!ok)
      continue;
    chosen = layout;
    Stream st{cast<scf::ForOp>(loopOp), {}, steppedRead(rds[lowest])->init};
    for (size_t j = 0; j < rds.size(); ++j)
      st.reads.push_back({rds[j], off[j] / d});
    streams.push_back(std::move(st));
  }
  if (!chosen)
    return {Layout{0, 1, 1, 1, T}, {}};
  return {*chosen, std::move(streams)};
}

/// Returns the number of load streams already carried by `loop`.
static int64_t loadStreams(scf::ForOp loop) {
  int64_t n = 0;
  for (Operation &op : *loop.getBody())
    if (auto pop = dyn_cast<FifoLdPopBFP16Op>(op))
      if (auto arg = dyn_cast<BlockArgument>(pop.getAddr()))
        n += arg.getOwner() == loop.getBody();
  return n;
}

/// The types of the FIFO stream ops' address, state and count, and of a
/// block's mantissas and exponents.
struct FifoTypes {
  Type addr, i32;
  VectorType state, mant, exp;

  explicit FifoTypes(Builder &b)
      : addr(fifoAddrType(b.getContext())), i32(b.getI32Type()),
        state(VectorType::get({32}, i32)),
        mant(VectorType::get({kTile}, b.getI8Type())),
        exp(VectorType::get({kExpBytes}, b.getI8Type())) {}
};

/// The type of a flat buffer of `blocks` bfp16 blocks in `space`.
static MemRefType blocksType(MLIRContext *ctx, int64_t blocks,
                             Attribute space) {
  return MemRefType::get({blocks * (kTile + kExpBytes)},
                         IntegerType::get(ctx, 8), nullptr, space);
}

/// Creates a buffer of `blocks` bfp16 blocks next to `buf`, on its tile and
/// in its memory space, named after it.
static AIE::BufferOp createBlockBuffer(RewriterBase &rewriter,
                                       AIE::BufferOp buf, int64_t blocks) {
  OpBuilder::InsertionGuard g(rewriter);
  rewriter.setInsertionPointAfter(buf);
  std::string base =
      (buf.getSymName() ? buf.getSymName()->str() : std::string("buf")) +
      "_bfp16";
  DenseSet<StringRef> taken;
  if (auto dev = buf->getParentOfType<AIE::DeviceOp>())
    dev.walk([&](Operation *op) {
      if (auto sym =
              op->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName()))
        taken.insert(sym.getValue());
    });
  std::string name = base;
  for (int i = 0; taken.contains(name); ++i)
    name = base + "_" + std::to_string(i);
  Attribute space = cast<MemRefType>(buf.getType()).getMemorySpace();
  return AIE::BufferOp::create(rewriter, buf.getLoc(),
                               blocksType(rewriter.getContext(), blocks, space),
                               buf.getTile(), rewriter.getStringAttr(name));
}

struct HoistBFP16ConversionPattern : public OpRewritePattern<ToBFP16Op> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ToBFP16Op conv,
                                PatternRewriter &rewriter) const override {
    std::optional<TileRead> tr = getTileRead(conv);
    if (!tr)
      return rewriter.notifyMatchFailure(conv, "not a tile read of a buffer");
    auto buf = tr->mem.getDefiningOp<AIE::BufferOp>();
    if (!buf)
      return rewriter.notifyMatchFailure(conv, "not a tile read of a buffer");
    auto core = conv->getParentOfType<AIE::CoreOp>();
    if (!core)
      return rewriter.notifyMatchFailure(conv, "not in a core");

    // Find the outermost loop around the conversion that does not modify
    // the buffer.
    BufferLocks locks = bufferLocks(buf, core);
    scf::ForOp loop;
    for (auto l = conv->getParentOfType<scf::ForOp>();
         l && core->isProperAncestor(l); l = l->getParentOfType<scf::ForOp>()) {
      if (loopMayChange(l, buf.getBuffer(), locks))
        break;
      loop = l;
    }
    if (!loop)
      return rewriter.notifyMatchFailure(conv, "no loop keeps the buffer");

    // Collect the conversions of the buffer's tiles in that loop. Only
    // operands of matmuls whose other operand is already loaded as bfp16
    // blocks are considered, so that the matmul needs no conversion at all.
    auto partnered = [](ToBFP16Op c) {
      return !c->use_empty() && llvm::all_of(c->getUses(), [&](OpOperand &u) {
        auto mm = dyn_cast<MatMulBFP16Op_AIE2P>(u.getOwner());
        if (!mm)
          return false;
        Value other = u.getOperandNumber() < 2 ? mm.getRhsMantissas()
                                               : mm.getLhsMantissas();
        return isa_and_nonnull<LoadBFP16Op, FifoLdPopBFP16Op>(
            other.getDefiningOp());
      });
    };
    if (!partnered(conv))
      return rewriter.notifyMatchFailure(conv, "the other operand converted");
    SmallVector<std::pair<ToBFP16Op, vector::TransferReadOp>> group;
    int64_t runs = 0;
    loop.getBody()->walk([&](ToBFP16Op c) {
      if (c.getTranspose() != conv.getTranspose() || !partnered(c))
        return;
      std::optional<TileRead> t = getTileRead(c);
      if (!t || t->mem != tr->mem || !loop->isAncestor(t->read))
        return;
      group.push_back({c, t->read});
      runs = std::min(kMaxDiv, runs + runsPerExecution(c, loop));
    });
    // The copy is built each time the loop starts, at about the cost of one
    // conversion per tile, so require at least two conversions per tile in
    // one execution of the loop.
    auto bufTy = cast<MemRefType>(buf.getType());
    int64_t tiles = bufTy.getNumElements() / kTile;
    if (runs < 2 * tiles)
      return rewriter.notifyMatchFailure(conv, "too few conversions per tile");
    if (!fitsInCoreMemory(buf, tiles * (kTile + kExpBytes)))
      return rewriter.notifyMatchFailure(conv, "no room for the bfp16 copy");

    // The copy holds one bfp16 block per tile, in the order the loops read
    // them.
    Location loc = conv.getLoc();
    FifoTypes ft(rewriter);
    Type addrTy = ft.addr, i32 = ft.i32;
    VectorType stateTy = ft.state, mantTy = ft.mant, expTy = ft.exp;
    AIE::BufferOp copy = createBlockBuffer(rewriter, buf, tiles);
    SmallVector<vector::TransferReadOp> reads;
    for (auto &[c, rd] : group)
      if (!llvm::is_contained(reads, rd))
        reads.push_back(rd);
    auto [layout, streams] = chooseLayout(reads, tiles);
    auto cIdx = [&](OpBuilder &b, Location l, int64_t v) -> Value {
      return arith::ConstantIndexOp::create(b, l, v);
    };
    auto blockOffset = [&](OpBuilder &b, Location l, Value t) -> Value {
      return arith::MulIOp::create(b, l, layout.block(b, l, t),
                                   cIdx(b, l, kTile + kExpBytes));
    };

    // Before the loop, convert every tile and write the blocks in order
    // through a store stream. The loop nest follows the layout's digits so
    // that tile indices are affine in the induction variables.
    rewriter.setInsertionPoint(loop);
    SmallVector<ReassociationIndices> all(1);
    for (int64_t i = 0; i < bufTy.getRank(); ++i)
      all[0].push_back(i);
    Value flat = bufTy.getRank() == 1 ? Value(buf.getBuffer())
                                      : memref::CollapseShapeOp::create(
                                            rewriter, loc, buf.getBuffer(), all)
                                            .getResult();
    SmallVector<std::pair<int64_t, int64_t>> nest; // (extent, tile stride)
    if (layout.identity()) {
      nest.push_back({tiles, 1});
    } else {
      auto [lo, hi] = layout.digits();
      int64_t m = hi.first / (lo.first * lo.second);
      nest.push_back({tiles / (hi.first * hi.second), hi.first * hi.second});
      nest.push_back({m, lo.first * lo.second});
      nest.push_back({lo.first, 1});
      nest.push_back({layout.K, layout.s});
      nest.push_back({layout.r, layout.d});
    }
    // Handle U tiles per innermost iteration and read them all before the
    // first store; later reads are not moved above the stores.
    while (nest.size() > 1 && nest.back().first == 1)
      nest.pop_back();
    int64_t inner = nest.back().first;
    int64_t U = inner % 4 == 0 ? 4 : inner % 2 == 0 ? 2 : 1;
    VectorType convTy = conv.getSource().getType();
    Type elemTy = convTy.getElementType();
    Value bfZero =
        arith::ConstantOp::create(rewriter, loc, rewriter.getZeroAttr(elemTy));
    auto tileTy = VectorType::get({kTile}, elemTy);
    UnitAttr transpose = conv.getTransposeAttr();
    std::function<SmallVector<Value>(OpBuilder &, Location, unsigned, Value,
                                     ValueRange)>
        build = [&](OpBuilder &b, Location l, unsigned level, Value t,
                    ValueRange st) -> SmallVector<Value> {
      if (level == nest.size()) {
        int64_t stride = nest.back().second;
        SmallVector<Value> tileVals;
        for (int64_t u = 0; u < U; ++u) {
          Value tu = arith::AddIOp::create(b, l, t, cIdx(b, l, u * stride));
          Value at = arith::MulIOp::create(b, l, tu, cIdx(b, l, kTile));
          tileVals.push_back(
              vector::TransferReadOp::create(b, l, tileTy, flat, ValueRange{at},
                                             bfZero, ArrayRef<bool>{true}));
        }
        SmallVector<Value> cur(st.begin(), st.end());
        for (Value v : tileVals) {
          auto c = ToBFP16Op::create(
              b, l, mantTy, expTy, vector::ShapeCastOp::create(b, l, convTy, v),
              transpose);
          auto push = FifoStPushBFP16Op::create(
              b, l, addrTy, stateTy, i32, cur[0], cur[1], cur[2],
              c.getMantissas(), c.getExponents());
          cur = SmallVector<Value>(push->getResults());
        }
        return cur;
      }
      auto [extent, stride] = nest[level];
      bool last = level + 1 == nest.size();
      int64_t trips = last ? extent / U : extent;
      int64_t step = last ? stride * U : stride;
      if (trips == 1)
        return build(b, l, level + 1, t, st);
      auto nloop = scf::ForOp::create(
          b, l, cIdx(b, l, 0), cIdx(b, l, trips), cIdx(b, l, 1), st,
          [&](OpBuilder &ib, Location il, Value iv, ValueRange ist) {
            Value ti = arith::AddIOp::create(
                ib, il, t,
                arith::MulIOp::create(ib, il, iv, cIdx(ib, il, step)));
            scf::YieldOp::create(ib, il, build(ib, il, level + 1, ti, ist));
          });
      return SmallVector<Value>(nloop.getResults());
    };
    auto start = FifoStartOp::create(rewriter, loc, addrTy, stateTy, i32,
                                     copy.getBuffer(), cIdx(rewriter, loc, 0));
    (void)build(rewriter, loc, 0, cIdx(rewriter, loc, 0),
                ValueRange(start->getResults()));

    // Replaces the conversions of `rd` with the block (m, e).
    auto setBFP16 = [&](vector::TransferReadOp rd, Value m, Value e) {
      for (auto &[c, r] : group)
        if (r == rd) {
          c.getMantissas().replaceAllUsesWith(m);
          c.getExponents().replaceAllUsesWith(e);
        }
    };
    // Read through load streams where possible, at most two per loop (one per
    // load FIFO). The pops of an iteration are emitted together, and
    // all of them fill, as there are at most 4 (chooseLayout).
    SmallPtrSet<Operation *, 16> streamed;
    for (Stream &st : streams) {
      if (loadStreams(st.loop) >= 2)
        continue;
      rewriter.setInsertionPoint(st.loop);
      Location l = st.loop.getLoc();
      Value t0 = arith::DivUIOp::create(rewriter, l, st.init,
                                        cIdx(rewriter, l, kTile));
      auto begin =
          FifoStartOp::create(rewriter, l, addrTy, stateTy, i32,
                              copy.getBuffer(), blockOffset(rewriter, l, t0));
      int64_t r = layout.r;
      (void)st.loop.replaceWithAdditionalYields(
          rewriter, begin->getResults(), /*replaceInitOperandUsesInLoop=*/false,
          [&](OpBuilder &b, Location, ArrayRef<BlockArgument> args) {
            Operation *first = st.reads.front().first;
            for (auto &[rd, _] : st.reads)
              if (rd->isBeforeInBlock(first))
                first = rd;
            OpBuilder::InsertionGuard g(b);
            b.setInsertionPoint(first);
            Value addr = args[0], state = args[1], count = args[2];
            for (int64_t i = 0; i < r; ++i) {
              auto pop = FifoLdPopBFP16Op::create(
                  b, first->getLoc(), addrTy, stateTy, i32, mantTy, expTy, addr,
                  state, count,
                  r % 8 == 0 && i % 8 ? b.getUnitAttr() : UnitAttr());
              for (auto &[rd, place] : st.reads)
                if (place == i)
                  setBFP16(rd, pop.getMantissas(), pop.getExponents());
              addr = pop.getNext();
              state = pop.getStateOut();
              count = pop.getCountOut();
            }
            return SmallVector<Value>{addr, state, count};
          });
      for (auto &[rd, _] : st.reads)
        streamed.insert(rd);
    }
    // Load the remaining blocks individually.
    for (vector::TransferReadOp rd : reads) {
      if (streamed.contains(rd))
        continue;
      rewriter.setInsertionPoint(rd);
      Location l = rd.getLoc();
      Value t = tileIndex(rewriter, l, rd);
      auto ld =
          LoadBFP16Op::create(rewriter, l, mantTy, expTy, copy.getBuffer(),
                              blockOffset(rewriter, l, t));
      setBFP16(rd, ld.getMantissas(), ld.getExponents());
    }
    for (auto &[c, rd] : group)
      rewriter.eraseOp(c);
    return success();
  }
};

/// Returns the loop whose induction variable is `v` if it runs from 0 to `n`
/// with step 1.
static scf::ForOp loopOver(Value v, int64_t n) {
  auto arg = dyn_cast<BlockArgument>(v);
  auto loop =
      arg ? dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp()) : nullptr;
  if (!loop || loop.getInductionVar() != arg ||
      getConstantIntValue(loop.getLowerBound()) != 0 ||
      getConstantIntValue(loop.getStep()) != 1 ||
      getConstantIntValue(loop.getUpperBound()) != n)
    return nullptr;
  return loop;
}

/// A loop nest that decodes bfp16ebs8 blocks in `bytes` into the bf16 or f32
/// tiles of `tiles` ([..., 8, 8]):
///   tiles[i..., r, c] = sitofp(bytes[b(i...) + 9 r + c + 1]) *
///                       bitcast<f32>((zext(bytes[b(i...) + 9 r]) - 6) << 23)
/// for all elements of `tiles`, with byte offsets into `bytes` flattened.
/// `block` is b, an affine function of the tile grid indices: symbol k is the
/// index of tile dim `dims[k]` (unit dims, indexed with 0, have none).
struct Decode {
  // null when the decode is in a called function; bytesMem and tilesMem
  // are always set
  AIE::BufferOp bytes, tiles;
  Value bytesMem, tilesMem;
  scf::ForOp nest;
  AffineExpr block;
  SmallVector<unsigned> dims;
  // values from before the nest the block's offset also depends on (a view's
  // run-time offset), its symbols after the dims'
  SmallVector<Value> extra;
};

/// Returns the flattened offset of `ld` into its buffer (matchDecode checks
/// the view's layout).
static AffineExpr flatIndex(memref::LoadOp ld, SmallVectorImpl<Value> &syms) {
  return flatOffsetExpr(ld.getMemref(), ld.getIndices(), syms);
}

/// The values `e` takes when each symbol i < `upper.size()` runs over
/// [0, upper[i]), or nullopt if it is not bounded so.
static std::optional<std::pair<int64_t, int64_t>>
rangeOf(AffineExpr e, ArrayRef<int64_t> upper) {
  if (auto c = dyn_cast<AffineConstantExpr>(e))
    return std::make_pair(c.getValue(), c.getValue());
  if (auto sym = dyn_cast<AffineSymbolExpr>(e)) {
    if (sym.getPosition() >= upper.size() || upper[sym.getPosition()] <= 0)
      return std::nullopt;
    return std::make_pair(int64_t(0), upper[sym.getPosition()] - 1);
  }
  auto bin = dyn_cast<AffineBinaryOpExpr>(e);
  if (!bin)
    return std::nullopt;
  auto l = rangeOf(bin.getLHS(), upper), r = rangeOf(bin.getRHS(), upper);
  if (!l || !r)
    return std::nullopt;
  switch (e.getKind()) {
  case AffineExprKind::Add:
    return std::make_pair(l->first + r->first, l->second + r->second);
  case AffineExprKind::Mul: {
    int64_t a = l->first * r->first, b = l->first * r->second,
            c = l->second * r->first, d = l->second * r->second;
    return std::make_pair(std::min({a, b, c, d}), std::max({a, b, c, d}));
  }
  case AffineExprKind::FloorDiv:
    if (r->first != r->second || r->first <= 0)
      return std::nullopt;
    return std::make_pair(llvm::divideFloorSigned(l->first, r->first),
                          llvm::divideFloorSigned(l->second, r->first));
  case AffineExprKind::Mod:
    if (r->first != r->second || r->first <= 0)
      return std::nullopt;
    if (l->first >= 0 && l->second < r->first)
      return l;
    return std::make_pair(int64_t(0), r->first - 1);
  default:
    return std::nullopt;
  }
}

/// `e` with each floordiv and mod by a constant whose dividend stays in
/// [0, divisor) over the symbols' ranges (see rangeOf) replaced by 0 and
/// the dividend: what a reshape folded into an index splits off is 0 there.
static AffineExpr simplifyInRange(AffineExpr e, ArrayRef<int64_t> upper) {
  auto bin = dyn_cast<AffineBinaryOpExpr>(e);
  if (!bin)
    return e;
  AffineExpr l = simplifyInRange(bin.getLHS(), upper);
  AffineExpr r = simplifyInRange(bin.getRHS(), upper);
  switch (e.getKind()) {
  case AffineExprKind::Add:
    return l + r;
  case AffineExprKind::Mul:
    return l * r;
  case AffineExprKind::FloorDiv:
  case AffineExprKind::Mod: {
    auto c = dyn_cast<AffineConstantExpr>(r);
    auto lr = rangeOf(l, upper);
    if (c && c.getValue() > 0 && lr && lr->first >= 0 &&
        lr->second < c.getValue())
      return e.getKind() == AffineExprKind::Mod
                 ? l
                 : getAffineConstantExpr(0, e.getContext());
    return e.getKind() == AffineExprKind::Mod ? l % r : l.floorDiv(r);
  }
  case AffineExprKind::CeilDiv:
    return l.ceilDiv(r);
  default:
    return e;
  }
}

static std::optional<Decode> matchDecode(memref::StoreOp st) {
  // Stored as f32, or rounded to bf16 (exact: a mantissa has 8 bits).
  Value stored = st.getValueToStore();
  auto trunc = stored.getDefiningOp<arith::TruncFOp>();
  if (trunc && trunc.getType().isBF16())
    stored = trunc.getIn();
  else if (!stored.getType().isF32())
    return std::nullopt;
  auto mul = stored.getDefiningOp<arith::MulFOp>();
  if (!mul)
    return std::nullopt;
  arith::SIToFPOp man;
  arith::BitcastOp scale;
  for (auto [x, y] : {std::pair(mul.getLhs(), mul.getRhs()),
                      std::pair(mul.getRhs(), mul.getLhs())})
    if (x.getDefiningOp<arith::SIToFPOp>() &&
        y.getDefiningOp<arith::BitcastOp>()) {
      man = x.getDefiningOp<arith::SIToFPOp>();
      scale = y.getDefiningOp<arith::BitcastOp>();
    }
  if (!man)
    return std::nullopt;
  auto shl = scale.getIn().getDefiningOp<arith::ShLIOp>();
  auto sub = shl ? shl.getLhs().getDefiningOp<arith::SubIOp>() : nullptr;
  auto ext = sub ? sub.getLhs().getDefiningOp<arith::ExtUIOp>() : nullptr;
  auto expLd = ext ? ext.getIn().getDefiningOp<memref::LoadOp>() : nullptr;
  auto manLd = man.getIn().getDefiningOp<memref::LoadOp>();
  if (!expLd || !manLd || getConstantIntValue(shl.getRhs()) != 23 ||
      getConstantIntValue(sub.getRhs()) != 6 || !scale.getType().isF32() ||
      !man.getType().isF32() || expLd.getMemref() != manLd.getMemref())
    return std::nullopt;
  // The blocks are read from the buffer, or from a view of it with static
  // strides, such as the blocks of a flat byte buffer or a K half of a
  // tile's, at a static offset or one computed before the decode.
  Value bytes = expLd.getMemref();
  AIE::BufferOp bBuf;
  if (auto rc = bytes.getDefiningOp<memref::ReinterpretCastOp>()) {
    if (!rc.getType().getElementType().isInteger(8) || !viewLayout(rc))
      return std::nullopt;
    bytes = rc.getSource();
  }
  bBuf = bytes.getDefiningOp<AIE::BufferOp>();
  Value tiles = st.getMemref();
  auto xBuf = tiles.getDefiningOp<AIE::BufferOp>();
  // (or a decode in a function, of an argument into its own alloca)
  auto bytesArg = dyn_cast<BlockArgument>(bytes);
  bool local = !bBuf && !xBuf && bytesArg && !passedBuffers(bytesArg).empty() &&
               tiles.getDefiningOp<memref::AllocaOp>();
  if ((!bBuf || !xBuf) && !local)
    return std::nullopt;
  auto bt = cast<MemRefType>(bytes.getType());
  auto xt = cast<MemRefType>(tiles.getType());
  int64_t n = xt.getRank();
  if (!bt.hasStaticShape() || !xt.hasStaticShape() ||
      !bt.getLayout().isIdentity() || !xt.getLayout().isIdentity() || n < 2 ||
      !bt.getElementType().isInteger(8) ||
      xt.getElementType() != st.getValueToStore().getType() ||
      xt.getDimSize(n - 2) != 8 || xt.getDimSize(n - 1) != 8)
    return std::nullopt;
  // Each store index must be the induction variable of a loop over the whole
  // corresponding dim, or 0 for a unit dim.
  Decode d{bBuf, xBuf, bytes, tiles, nullptr, {}, {}, {}};
  SmallVector<scf::ForOp> loops;
  SmallVector<Value> syms;
  for (int64_t i = 0; i < n; ++i) {
    Value v = st.getIndices()[i];
    if (i < n - 2 && xt.getDimSize(i) == 1 && getConstantIntValue(v) == 0)
      continue;
    scf::ForOp l = loopOver(v, xt.getDimSize(i));
    if (!l || llvm::is_contained(loops, l))
      return std::nullopt;
    loops.push_back(l);
    syms.push_back(v);
    d.dims.push_back(i);
  }
  scf::ForOp nest = loops.front();
  for (scf::ForOp l : loops)
    if (l->isProperAncestor(nest))
      nest = l;
  // The nest is removed, so nothing may use what it returns.
  if (!nest->use_empty())
    return std::nullopt;
  d.nest = nest;
  // The exponent of row r of the block is at its byte 9 r, the mantissa of
  // column c at 9 r + c + 1. The block's offset may depend on the tile grid
  // indices only, and is a multiple of the block size.
  size_t numSyms = syms.size();
  // (each symbol, a store index, runs over its dim)
  SmallVector<int64_t> upper;
  for (unsigned i : d.dims)
    upper.push_back(xt.getDimSize(i));
  AffineExpr expOff = simplifyInRange(flatIndex(expLd, syms), upper);
  AffineExpr manOff = simplifyInRange(flatIndex(manLd, syms), upper);
  // Any other value the offsets depend on must be there before the nest:
  // the reads that replace the decode use it.
  DominanceInfo dom(nest->getParentOp());
  for (Value v : llvm::drop_begin(syms, numSyms)) {
    if (!dom.properlyDominates(v, nest))
      return std::nullopt;
    d.extra.push_back(v);
  }
  MLIRContext *ctx = st.getContext();
  size_t allSyms = syms.size();
  AffineExpr r = getAffineSymbolExpr(numSyms - 2, ctx);
  AffineExpr c = getAffineSymbolExpr(numSyms - 1, ctx);
  AffineExpr block = simplifyAffineExpr(expOff - r * 9, 0, allSyms);
  auto rest = dyn_cast<AffineConstantExpr>(
      simplifyAffineExpr(manOff - expOff - c, 0, allSyms));
  auto rem = dyn_cast<AffineConstantExpr>(
      simplifyAffineExpr(block % (kTile + kExpBytes), 0, allSyms));
  if (!rest || rest.getValue() != 1 || !rem || rem.getValue() != 0 ||
      block.isFunctionOfSymbol(numSyms - 2) ||
      block.isFunctionOfSymbol(numSyms - 1))
    return std::nullopt;
  d.block = block;
  // Nothing else in the nest may access memory, and the only loops are the
  // ones over the tile dims, so the nest writes every element once.
  WalkResult clean = nest->walk([&](Operation *op) {
    auto loop = dyn_cast<scf::ForOp>(op);
    if (op == st || op == manLd || op == expLd ||
        (loop ? llvm::is_contained(loops, loop)
              : isPure(op) || isa<scf::YieldOp>(op)))
      return WalkResult::advance();
    return WalkResult::interrupt();
  });
  if (clean.wasInterrupted())
    return std::nullopt;
  return d;
}

/// Builds the byte offset in `d.bytes` of the block that holds tile `t`.
static Value blockOf(OpBuilder &b, Location loc, Decode &d, Value t) {
  auto xt = cast<MemRefType>(d.tilesMem.getType());
  auto c = [&](int64_t v) -> Value {
    return arith::ConstantIndexOp::create(b, loc, v);
  };
  int64_t n = xt.getRank() - 2;
  SmallVector<Value> dig(n);
  for (int64_t i = n - 1; i >= 0; --i) {
    dig[i] =
        i == 0 ? t : arith::RemUIOp::create(b, loc, t, c(xt.getDimSize(i)));
    if (i)
      t = arith::DivUIOp::create(b, loc, t, c(xt.getDimSize(i)));
  }
  // The block's offset is a function of the tile grid indices only, so the
  // row and column symbols are 0.
  SmallVector<Value> ops;
  for (unsigned i : d.dims)
    ops.push_back(i < n ? dig[i] : c(0));
  llvm::append_range(ops, d.extra);
  auto map = AffineMap::get(0, ops.size(), d.block);
  return affine::AffineApplyOp::create(b, loc, map, ops);
}

/// Whether `fn`, or a function it calls, may take or release a lock. A
/// function with no body may.
static bool mayUseLocks(func::FuncOp fn,
                        SmallPtrSetImpl<Operation *> &visited) {
  if (!visited.insert(fn).second)
    return false;
  if (fn.isExternal())
    return true;
  WalkResult r = fn.walk([&](Operation *op) {
    if (isa<AIE::UseLockOp>(op))
      return WalkResult::interrupt();
    if (auto call = dyn_cast<CallOpInterface>(op)) {
      auto callee = dyn_cast_or_null<func::FuncOp>(call.resolveCallable());
      if (!callee || mayUseLocks(callee, visited))
        return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return r.wasInterrupted();
}

/// The release of `d`'s block buffer that a read up to `last` has to follow:
/// the first release of its locks after the decode, which may come before
/// `last`, or null if none does. Fails if its locks are used otherwise, or
/// something may change its blocks, between the decode and `last` (or in
/// `last`, unless `lastMayWrite`).
static FailureOr<AIE::UseLockOp> releaseToMove(Decode &d, Operation *last,
                                               const BufferLocks &bytesLocks,
                                               bool lastMayWrite) {
  AIE::UseLockOp release;
  for (Operation *op = d.nest->getNextNode(); op; op = op->getNextNode()) {
    // (a call may take the lock through an argument)
    bool usesLock =
        op->walk([&](Operation *o) {
            auto ul = dyn_cast<AIE::UseLockOp>(o);
            auto c = dyn_cast<func::CallOp>(o);
            auto fn = c ? SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
                              c, c.getCalleeAttr())
                        : nullptr;
            SmallPtrSet<Operation *, 8> visited;
            bool uses =
                ul ? bytesLocks.contains(ul.getLock())
                   : c && o != last && (!fn || mayUseLocks(fn, visited));
            return uses ? WalkResult::interrupt() : WalkResult::advance();
          }).wasInterrupted();
    auto ul = dyn_cast<AIE::UseLockOp>(op);
    if (ul && ul.release() && bytesLocks.contains(ul.getLock()) && !release)
      release = ul;
    else if (usesLock)
      return failure();
    // (a function reaches no buffer but those it is passed: a call not
    // passed the blocks cannot change them)
    auto passesBlocks = [&](func::CallOp c) {
      return llvm::any_of(c.getOperands(), [&](Value v) {
        return isa<MemRefType>(v.getType()) &&
               !BufferAliasAnalysis().alias(v, d.bytesMem).isNo();
      });
    };
    bool writes = op->walk([&](Operation *o) {
                      auto c = dyn_cast<func::CallOp>(o);
                      if (c && !passesBlocks(c))
                        return WalkResult::advance();
                      return mayChange(o, d.bytesMem, {})
                                 ? WalkResult::interrupt()
                                 : WalkResult::advance();
                    }).wasInterrupted();
    if (writes && (op != last || !lastMayWrite))
      return failure();
    if (op == last)
      return release;
  }
  return failure();
}

/// Returns `mem` as a rank-1 memref.
static Value flatten(OpBuilder &b, Location loc, Value mem) {
  auto t = cast<MemRefType>(mem.getType());
  if (t.getRank() == 1)
    return mem;
  SmallVector<ReassociationIndices> all(1);
  for (int64_t i = 0; i < t.getRank(); ++i)
    all[0].push_back(i);
  return memref::CollapseShapeOp::create(b, loc, mem, all);
}

/// Gives argument `idx` of `fn` the type `ty`.
static void setArgType(RewriterBase &rewriter, func::FuncOp fn, unsigned idx,
                       Type ty) {
  rewriter.modifyOpInPlace(fn, [&]() {
    fn.getArgument(idx).setType(ty);
    fn.setFunctionType(rewriter.getFunctionType(
        fn.getBody().getArgumentTypes(), fn.getFunctionType().getResults()));
  });
}

/// Makes `call` pass `mem` as operand `idx`, cast to the memory space of
/// what the callee takes there.
static void passAt(RewriterBase &rewriter, func::CallOp call, unsigned idx,
                   Value mem, Type argTy) {
  if (mem.getType() != argTy) {
    rewriter.setInsertionPoint(call);
    mem =
        memref::MemorySpaceCastOp::create(rewriter, call.getLoc(), argTy, mem);
  }
  rewriter.modifyOpInPlace(call, [&]() { call->setOperand(idx, mem); });
}

using TileConversion = std::pair<ToBFP16Op, vector::TransferReadOp>;

/// Collects the uses of `mem`, looking through reshapes, casts and subviews
/// of it: the views, outermost first, and the other uses.
static void collectViewUses(Value mem, SmallVectorImpl<Operation *> &views,
                            SmallVectorImpl<OpOperand *> &uses) {
  for (OpOperand &use : mem.getUses()) {
    Operation *user = use.getOwner();
    if (isViewOf(user) && user->getOperand(0) == mem) {
      views.push_back(user);
      collectViewUses(user->getResult(0), views, uses);
      continue;
    }
    uses.push_back(&use);
  }
}

/// Adds the conversions to bfp16 that use the whole-tile read `rd`, each
/// through single-use shape casts, to `convs`. Fails if anything else uses
/// the read, or if a conversion's transposition is not `transpose` (which
/// the first one sets when unset).
static bool addTileConversions(vector::TransferReadOp rd,
                               SmallVectorImpl<TileConversion> &convs,
                               std::optional<bool> &transpose) {
  if (!isTileTransfer(rd))
    return false;
  for (Operation *u : rd->getUsers()) {
    Value v = rd.getResult();
    while (auto sc = dyn_cast<vector::ShapeCastOp>(u)) {
      if (!sc->hasOneUse())
        return false;
      v = sc.getResult();
      u = *sc->getUsers().begin();
    }
    auto conv = dyn_cast<ToBFP16Op>(u);
    if (!conv || conv.getSource() != v ||
        (transpose && *transpose != conv.getTranspose()))
      return false;
    transpose = conv.getTranspose();
    convs.push_back({conv, rd});
  }
  return true;
}

/// Replaces each conversion in `convs` by a load of its tile's block from
/// `blocks`, at the offset `offsets` has for its read, right after that
/// offset; one load per read. The reads and their shape casts go; an
/// `anchor` that is one of the reads becomes its load.
static void loadConvertedTiles(RewriterBase &rewriter,
                               ArrayRef<TileConversion> convs,
                               const DenseMap<Operation *, Value> &offsets,
                               Value blocks, Operation **anchor = nullptr) {
  DenseMap<Operation *, LoadBFP16Op> loads;
  for (auto [conv, rd] : convs) {
    LoadBFP16Op &ld = loads[rd];
    if (!ld) {
      Value off = offsets.lookup(rd);
      rewriter.setInsertionPointAfterValue(off);
      ld = LoadBFP16Op::create(rewriter, rd.getLoc(),
                               conv.getMantissas().getType(),
                               conv.getExponents().getType(), blocks, off);
    }
    rewriter.replaceOp(conv, ld.getResults());
  }
  if (anchor && loads.count(*anchor))
    *anchor = loads[*anchor];
  std::function<void(Operation *)> eraseDead = [&](Operation *op) {
    for (Operation *u : llvm::make_early_inc_range(op->getUsers()))
      if (isa<vector::ShapeCastOp>(u))
        eraseDead(u);
    if (op->use_empty())
      rewriter.eraseOp(op);
  };
  for (auto &[rd, ld] : loads)
    eraseDead(rd);
}

/// Whether `d` decodes blocks that a DMA brings into tiles only its core
/// uses; sets `bytesLocks` to the locks of the blocks.
static bool decodesDMABlocks(Decode &d, AIE::CoreOp core,
                             BufferLocks &bytesLocks) {
  bytesLocks = bufferLocks(d.bytes, core);
  BufferLocks tileLocks = bufferLocks(d.tiles, core);
  return !bytesLocks.any && !bytesLocks.locks.empty() && !tileLocks.any &&
         tileLocks.locks.empty() && !d.tiles.getInitialValue();
}

/// Makes matmuls load the bfp16 blocks that a core would otherwise decode into
/// bf16 tiles, when the reads that see the decode read whole tiles for
/// untransposed conversions. The tiles may be written several times, as when
/// a loop over ping-pong block buffers is unrolled; a decode serves the reads
/// for which it is the last write. The decode loop and, once unused, the tile
/// buffer are removed, and the release of the block buffer's lock moves after
/// the last read.
struct ReadDecodedBFP16Pattern : public OpRewritePattern<memref::StoreOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::StoreOp st,
                                PatternRewriter &rewriter) const override {
    std::optional<Decode> d = matchDecode(st);
    if (!d)
      return rewriter.notifyMatchFailure(st, "not a bfp16 decode");
    // In a core, DMA'd blocks and tiles of its own; in a function a core
    // calls (with the blocks' locks held), one that takes no locks.
    BufferLocks bytesLocks;
    SmallPtrSet<Operation *, 8> visited;
    if (d->bytes) {
      if (!decodesDMABlocks(*d, st->getParentOfType<AIE::CoreOp>(), bytesLocks))
        return rewriter.notifyMatchFailure(st, "not DMA bytes into core tiles");
    } else if (mayUseLocks(st->getParentOfType<func::FuncOp>(), visited)) {
      return rewriter.notifyMatchFailure(st, "a function that takes locks");
    }

    SmallVector<Operation *> views, uses;
    SmallVector<OpOperand *> viewUses;
    collectViewUses(d->tilesMem, views, viewUses);
    for (OpOperand *u : viewUses)
      if (u->getOwner() != st.getOperation())
        uses.push_back(u->getOwner());
    // The tiles may be written again, by other decodes (as when a loop over
    // ping-pong block buffers is unrolled, or code that decodes into the same
    // tiles is repeated) or by other code that uses the buffer too. A read
    // sees the last write before it in the innermost block, of those around
    // the read, that has one; the reads this decode serves are those it is
    // that write for.
    Block *blk = d->nest->getBlock();
    SmallVector<Operation *> writers = {d->nest};
    // (the writers that are decode nests: each writes every tile)
    SmallPtrSet<Operation *, 4> decodes = {d->nest};
    SmallVector<vector::TransferReadOp> reads;
    for (Operation *user : uses) {
      if (auto rd = dyn_cast<vector::TransferReadOp>(user)) {
        reads.push_back(rd);
        continue;
      }
      auto other = dyn_cast<memref::StoreOp>(user);
      std::optional<Decode> od = other ? matchDecode(other) : std::nullopt;
      if (od) {
        if (!llvm::is_contained(writers, od->nest))
          writers.push_back(od->nest);
        decodes.insert(od->nest);
        continue;
      }
      if (isa<vector::TransferWriteOp, memref::StoreOp>(user)) {
        writers.push_back(user);
        continue;
      }
      return rewriter.notifyMatchFailure(st, "another use of the tiles");
    }
    // The reads that see this decode must read whole tiles and be used only
    // by untransposed conversions.
    SmallVector<TileConversion> convs;
    Operation *last = d->nest;
    // Whether `w` runs whenever `wa`, an op around it, does: only loops that
    // run come between.
    auto runsWith = [](Operation *w, Operation *wa) {
      for (Operation *p = w; p != wa; p = p->getParentOp()) {
        auto loop = dyn_cast<scf::ForOp>(p->getParentOp());
        std::optional<int64_t> n = loop ? staticTrips(loop) : std::nullopt;
        if (!n || *n < 1)
          return false;
      }
      return true;
    };
    for (vector::TransferReadOp rd : reads) {
      // The op that holds the last write before the read: the last one with
      // a write in the innermost block around the read that has one.
      Operation *seen = nullptr, *at = rd;
      for (; at; at = at->getParentOp()) {
        for (Operation *w : writers) {
          Operation *wa = at->getBlock()->findAncestorOpInBlock(*w);
          if (wa && wa != at && wa->isBeforeInBlock(at) &&
              (!seen || seen->isBeforeInBlock(wa)))
            seen = wa;
        }
        if (seen || isa<AIE::CoreOp, FunctionOpInterface>(at))
          break;
      }
      if (!seen)
        return rewriter.notifyMatchFailure(st, "a read of what no write wrote");
      // A loop around the read, up to that block, that writes the tiles may
      // write them after the read and before its next iteration's.
      for (Operation *p = rd->getParentOp(); at->isAncestor(p);
           p = p->getParentOp())
        if (isa<LoopLikeOpInterface>(p) &&
            llvm::any_of(writers,
                         [&](Operation *w) { return p->isAncestor(w); }))
          return rewriter.notifyMatchFailure(st, "a loop writes around a read");
      // The read is this decode's when that op is the decode's nest. It is
      // not when the op holds another decode, which writes every tile, that
      // runs whenever the op does, and not this one. Otherwise it may see
      // this decode or another write.
      if (seen != d->nest) {
        bool covered = !seen->isAncestor(d->nest) &&
                       llvm::any_of(writers, [&](Operation *w) {
                         return decodes.contains(w) && seen->isAncestor(w) &&
                                runsWith(w, seen);
                       });
        if (!covered)
          return rewriter.notifyMatchFailure(
              st, "not known which write a read sees");
        continue;
      }
      Operation *anc = blk->findAncestorOpInBlock(*rd);
      std::optional<bool> untransposed = false;
      if (!addTileConversions(rd, convs, untransposed))
        return rewriter.notifyMatchFailure(st, "a tile read not converted");
      if (last->isBeforeInBlock(anc))
        last = anc;
    }
    if (convs.empty())
      return rewriter.notifyMatchFailure(st, "no conversions");

    // The release of the block buffer after the decode moves after the last
    // read.
    FailureOr<AIE::UseLockOp> release =
        releaseToMove(*d, last, bytesLocks, /*lastMayWrite=*/false);
    if (failed(release))
      return rewriter.notifyMatchFailure(st, "the bytes may change");

    // Load the blocks from a flat view of the block buffer: one load per
    // tile read, where the decode was, so that the blocks are read in the
    // order they were decoded (one stream, when that is the order they are
    // stored in), if what the read's offset is computed from is there
    // already and the read runs whenever the decode does; else where the read
    // is.
    rewriter.setInsertionPoint(d->nest);
    Value flat = flatten(rewriter, st.getLoc(), d->bytesMem);
    DominanceInfo dom(d->nest->getParentOp());
    DenseMap<Operation *, Value> offsets;
    for (auto [conv, rd] : convs) {
      if (offsets.count(rd))
        continue;
      Operation *ra = d->nest->getBlock()->findAncestorOpInBlock(*rd);
      bool early = ra && runsWith(rd, ra) &&
                   llvm::all_of(rd->getOperands(), [&](Value v) {
                     return dom.properlyDominates(v, d->nest);
                   });
      if (early)
        rewriter.setInsertionPoint(d->nest);
      else
        rewriter.setInsertionPointAfter(rd);
      Location l = rd.getLoc();
      Value t = tileIndex(rewriter, l, rd);
      offsets[rd] = blockOf(rewriter, l, *d, t);
    }
    loadConvertedTiles(rewriter, convs, offsets, flat, &last);
    if (*release && (*release)->isBeforeInBlock(last))
      rewriter.moveOpAfter(*release, last);
    rewriter.eraseOp(d->nest);
    for (Operation *v : llvm::reverse(views))
      if (v->use_empty())
        rewriter.eraseOp(v);
    if (d->tilesMem.use_empty())
      rewriter.eraseOp(d->tilesMem.getDefiningOp());
    return success();
  }
};

/// As ReadDecodedBFP16Pattern, for tiles a matmul kernel receives that each
/// call decodes just before it: the kernel takes the block buffer instead,
/// and each call's release of that buffer moves after the call.
struct ReadDecodedThroughCallPattern : public OpRewritePattern<func::FuncOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(func::FuncOp fn,
                                PatternRewriter &rewriter) const override {
    std::optional<SmallVector<func::CallOp>> calls =
        fn.isExternal() ? std::nullopt : callsOf(fn);
    if (!calls)
      return rewriter.notifyMatchFailure(fn, "not a function only called");
    // A release of the blocks moves after the call, so the function must not
    // wait on it.
    SmallPtrSet<Operation *, 8> visited;
    if (mayUseLocks(fn, visited))
      return rewriter.notifyMatchFailure(fn, "the function may use locks");
    for (unsigned idx = 0; idx < fn.getNumArguments(); ++idx)
      if (succeeded(rewriteArg(fn, idx, *calls, rewriter)))
        return success();
    return rewriter.notifyMatchFailure(fn, "no decoded tiles argument");
  }

  /// A call's decode of the tiles it passes, and the release to move.
  struct CallSite {
    func::CallOp call;
    Decode decode;
    AIE::UseLockOp release;
  };

  LogicalResult rewriteArg(func::FuncOp fn, unsigned idx,
                           ArrayRef<func::CallOp> calls,
                           PatternRewriter &rewriter) const {
    BlockArgument arg = fn.getArgument(idx);
    auto argTy = dyn_cast<MemRefType>(arg.getType());
    if (!argTy || !argTy.hasStaticShape() || !argTy.getLayout().isIdentity())
      return failure();
    // The function only reads the argument, as whole tiles that untransposed
    // conversions use.
    SmallVector<TileConversion> convs;
    SmallVector<Operation *> views;
    SmallVector<OpOperand *> uses;
    collectViewUses(arg, views, uses);
    std::optional<bool> untransposed = false;
    for (OpOperand *use : uses) {
      auto rd = dyn_cast<vector::TransferReadOp>(use->getOwner());
      if (!rd || !addTileConversions(rd, convs, untransposed))
        return failure();
    }
    if (convs.empty())
      return failure();
    // Each call passes tiles decoded before it in its block, which nothing
    // else uses, from blocks laid out as the others'.
    SmallVector<AIE::BufferOp> passed = passedBuffers(arg);
    if (passed.size() != calls.size())
      return failure();
    SmallVector<CallSite, 2> sites;
    for (auto [i, tiles] : llvm::enumerate(passed)) {
      func::CallOp call = calls[i];
      std::optional<Decode> last;
      SmallVector<Operation *> nests;
      // Every other use of the tiles passes them to the function.
      auto isPassed = [&](Operation *user, Value v) {
        auto c = dyn_cast<func::CallOp>(user);
        return c && c.getCallee() == fn.getSymName() &&
               llvm::count(c.getOperands(), v) == 1 && c.getOperand(idx) == v;
      };
      for (Operation *user : tiles->getUsers()) {
        if (isPassed(user, tiles.getBuffer()))
          continue;
        if (auto cast = dyn_cast<memref::MemorySpaceCastOp>(user)) {
          if (!llvm::all_of(cast->getUsers(), [&](Operation *u) {
                return isPassed(u, cast.getResult());
              }))
            return failure();
          continue;
        }
        auto st = dyn_cast<memref::StoreOp>(user);
        std::optional<Decode> d = st ? matchDecode(st) : std::nullopt;
        if (!d || !d->bytes)
          return failure();
        nests.push_back(d->nest);
        if (d->nest->getBlock() == call->getBlock() &&
            d->nest->isBeforeInBlock(call) &&
            (!last || last->nest->isBeforeInBlock(d->nest)))
          last = d;
      }
      // The last decode runs before the call whenever the call does; one in
      // an op between them (a loop or an if) may run after it.
      if (!last || llvm::any_of(nests, [&](Operation *n) {
            Operation *at = call->getBlock()->findAncestorOpInBlock(*n);
            return at && at != n && at->isBeforeInBlock(call) &&
                   last->nest->isBeforeInBlock(at);
          }))
        return failure();
      // (the function reaches no buffer but what it is passed: it gets the
      // blocks only as the tiles' place; and the blocks' offsets must not
      // depend on values of the core)
      auto tilesTy = cast<MemRefType>(last->tiles.getType());
      if (tilesTy.getShape() != argTy.getShape() ||
          tilesTy.getElementType() != argTy.getElementType() ||
          !last->extra.empty() ||
          llvm::any_of(call.getOperands(),
                       [&](Value v) { return viewRoot(v) == last->bytesMem; }))
        return failure();
      if (!sites.empty() && last->dims != sites.front().decode.dims)
        return failure();
      BufferLocks bytesLocks;
      if (!decodesDMABlocks(*last, call->getParentOfType<AIE::CoreOp>(),
                            bytesLocks))
        return failure();
      // The call reads the blocks: nothing changes them before it.
      FailureOr<AIE::UseLockOp> release =
          releaseToMove(*last, call, bytesLocks, /*lastMayWrite=*/true);
      if (failed(release))
        return failure();
      sites.push_back({call, *last, *release});
    }

    // The blocks' offsets: the same function of the tile at every call, up
    // to a constant (as a K half of a tile starts into the tile's blocks).
    // The function takes the buffer; with constants that differ, also where
    // its blocks start, as an index argument each call passes.
    auto split = [](AffineExpr e) -> std::pair<int64_t, AffineExpr> {
      unsigned n = 0;
      e.walk([&](AffineExpr x) {
        if (auto sym = dyn_cast<AffineSymbolExpr>(x))
          n = std::max(n, sym.getPosition() + 1);
      });
      SmallVector<AffineExpr> zeros(n,
                                    getAffineConstantExpr(0, e.getContext()));
      auto c = dyn_cast<AffineConstantExpr>(
          simplifyAffineExpr(e.replaceSymbols(zeros), 0, n));
      if (!c)
        return {0, e};
      return {c.getValue(), simplifyAffineExpr(e - c.getValue(), 0, n)};
    };
    Decode d0 = sites.front().decode;
    auto [c0, rest0] = split(d0.block);
    bool whole = true;
    SmallVector<int64_t> starts;
    for (CallSite &site : sites) {
      auto [c, rest] = split(site.decode.block);
      if (rest != rest0 || site.decode.bytes.getType() != d0.bytes.getType())
        return failure();
      whole &= c == c0;
      starts.push_back(c);
    }
    // (in the argument's memory space, as the tiles were passed)
    MemRefType bytesTy = MemRefType::get(
        cast<MemRefType>(d0.bytes.getType()).getShape(), rewriter.getI8Type(),
        MemRefLayoutAttrInterface(), argTy.getMemorySpace());
    BlockArgument start;
    if (!whole) {
      d0.block = rest0;
      // (insertArgument extends arg_attrs too, which the function may have)
      unsigned n = fn.getNumArguments();
      LogicalResult inserted = success();
      rewriter.modifyOpInPlace(fn, [&]() {
        inserted = fn.insertArgument(n, rewriter.getIndexType(),
                                     DictionaryAttr(), fn.getLoc());
      });
      if (failed(inserted))
        return failure();
      start = fn.getArgument(n);
    }
    DenseMap<Operation *, Value> offsets;
    for (auto [conv, rd] : convs) {
      if (offsets.count(rd))
        continue;
      rewriter.setInsertionPointAfter(rd);
      Location l = rd.getLoc();
      Value t = tileIndex(rewriter, l, rd);
      Value off = blockOf(rewriter, l, d0, t);
      if (start)
        off = arith::AddIOp::create(rewriter, l, off, start);
      offsets[rd] = off;
    }
    setArgType(rewriter, fn, idx, bytesTy);
    rewriter.setInsertionPointToStart(&fn.getBody().front());
    loadConvertedTiles(rewriter, convs, offsets,
                       flatten(rewriter, fn.getLoc(), arg));
    for (Operation *v : llvm::reverse(views))
      rewriter.eraseOp(v);
    // Each call passes its blocks; its decode goes, and the release of the
    // blocks follows the call.
    for (auto [site, c] : llvm::zip_equal(sites, starts)) {
      Value blocks = site.decode.bytes.getBuffer();
      if (!whole) {
        // where its blocks start
        rewriter.setInsertionPoint(site.call);
        Value cv =
            arith::ConstantIndexOp::create(rewriter, site.call.getLoc(), c);
        rewriter.modifyOpInPlace(site.call, [&]() {
          site.call->insertOperands(site.call->getNumOperands(), cv);
        });
      }
      Value old = site.call.getOperand(idx);
      passAt(rewriter, site.call, idx, blocks, bytesTy);
      if (auto c = old.getDefiningOp<memref::MemorySpaceCastOp>();
          c && c->use_empty())
        rewriter.eraseOp(c);
      if (site.release && site.release->isBeforeInBlock(site.call))
        rewriter.moveOpAfter(site.release, site.call);
    }
    SmallPtrSet<Operation *, 4> nests, tiles;
    for (CallSite &site : sites) {
      nests.insert(site.decode.nest);
      tiles.insert(site.decode.tiles);
    }
    for (Operation *n : nests)
      rewriter.eraseOp(n);
    for (Operation *t : tiles)
      if (t->use_empty())
        rewriter.eraseOp(t);
    return success();
  }
};

/// Whole-tile accesses of memory: reads that only conversions to bfp16 use,
/// and writes.
struct TileAccesses {
  SmallVector<vector::TransferReadOp> reads;
  SmallVector<TileConversion> convs;
  SmallVector<vector::TransferWriteOp> writes;
  std::optional<bool> transpose;
};

/// The uses of a core's buffer: tile accesses, its views, and calls that
/// pass it to a function.
struct BufferUses {
  TileAccesses acc;
  SmallVector<Operation *> views;
  SmallVector<std::pair<func::CallOp, unsigned>> calls;
};

/// Collects the uses of `mem` into `uses`; fails for a use that is none of
/// those.
static bool collectBufferUses(Value mem, BufferUses &uses) {
  SmallVector<OpOperand *> all;
  collectViewUses(mem, uses.views, all);
  for (OpOperand *use : all) {
    Operation *user = use->getOwner();
    if (auto call = dyn_cast<func::CallOp>(user)) {
      uses.calls.push_back({call, use->getOperandNumber()});
    } else if (auto rd = dyn_cast<vector::TransferReadOp>(user)) {
      if (!addTileConversions(rd, uses.acc.convs, uses.acc.transpose))
        return false;
      uses.acc.reads.push_back(rd);
    } else {
      auto wr = dyn_cast<vector::TransferWriteOp>(user);
      if (!wr || wr.getBase() != use->get() || !isTileTransfer(wr))
        return false;
      uses.acc.writes.push_back(wr);
    }
  }
  return true;
}

/// Stores the tiles of core buffers as bfp16 blocks when every read of a
/// tile is converted to bfp16 and every write stores a whole tile: each write
/// converts the tile and stores its block, and each conversion loads it
/// instead. A tile then holds what the conversions would make of it, so the
/// order of the accesses does not matter; an f32 tile is rounded to bfp16
/// once. Accesses in a called function count (passedBuffers); the
/// buffers its calls pass are stored as blocks together.
struct StoreBFP16BlocksPattern : public OpRewritePattern<AIE::BufferOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(AIE::BufferOp root,
                                PatternRewriter &rewriter) const override {
    auto bufTy = cast<MemRefType>(root.getType());
    Type elemTy = bufTy.getElementType();
    auto isTileBuffer = [&](AIE::BufferOp b) {
      return isTileMemory(cast<MemRefType>(b.getType())) &&
             !b.getInitialValue();
    };
    if (!isTileBuffer(root))
      return rewriter.notifyMatchFailure(root, "not a bf16 or f32 tile buffer");

    // The buffers and function arguments that store as blocks together.
    SmallVector<AIE::BufferOp> bufs = {root};
    DenseMap<Operation *, BufferUses> bufUses;
    SmallVector<std::pair<func::FuncOp, unsigned>> args;
    DenseMap<std::pair<Operation *, unsigned>, BufferUses> argAccesses;
    std::optional<bool> transpose;
    auto agree = [&](const TileAccesses &a) {
      if (!a.transpose)
        return true;
      if (transpose && *transpose != *a.transpose)
        return false;
      transpose = a.transpose;
      return true;
    };
    for (size_t i = 0; i < bufs.size(); ++i) {
      AIE::BufferOp buf = bufs[i];
      if (buf.getType() != bufTy || !isTileBuffer(buf))
        return rewriter.notifyMatchFailure(root, "buffers of other types");
      BufferUses &uses = bufUses[buf];
      if (!collectBufferUses(buf.getBuffer(), uses) || !agree(uses.acc))
        return rewriter.notifyMatchFailure(root,
                                           "an access not of whole tiles");
      // Cores, and no DMA, use the buffer: one core, or several sharing a
      // tile's memory. Each access is still of whole tiles, so the order of
      // the cores' accesses does not matter either.
      SmallVector<Operation *> coreOps;
      llvm::append_range(coreOps, uses.acc.reads);
      llvm::append_range(coreOps, uses.acc.writes);
      for (auto [call, idx] : uses.calls)
        coreOps.push_back(call);
      if (coreOps.empty())
        return rewriter.notifyMatchFailure(root, "an unused buffer");
      if (usedByDMA(buf) || llvm::any_of(coreOps, [](Operation *op) {
            return !op->getParentOfType<AIE::CoreOp>();
          }))
        return rewriter.notifyMatchFailure(root, "not a buffer of cores");
      // Uses by name, such as the runtime sequence's writes, are not seen
      // above. Checked last: it walks the whole device.
      if (StringAttr name = buf.getSymNameAttr())
        if (!SymbolTable::symbolKnownUseEmpty(
                name, buf->getParentOfType<AIE::DeviceOp>()))
          return rewriter.notifyMatchFailure(root, "the buffer is named");
      for (auto [call, idx] : uses.calls) {
        auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
            call, call.getCalleeAttr());
        if (!callee || !callee.isPrivate() || callee.isExternal())
          return rewriter.notifyMatchFailure(root, "a call of an unknown body");
        std::pair<Operation *, unsigned> key = {callee, idx};
        if (argAccesses.count(key))
          continue;
        BufferUses &argUses = argAccesses[key];
        args.push_back({callee, idx});
        if (!collectBufferUses(callee.getArgument(idx), argUses) ||
            !argUses.calls.empty())
          return rewriter.notifyMatchFailure(root,
                                             "an access not of whole tiles");
        if (!agree(argUses.acc))
          return rewriter.notifyMatchFailure(root, "transposed differently");
        // Every call passes a buffer there, which joins the group.
        std::optional<SmallVector<func::CallOp>> calls = callsOf(callee);
        if (!calls)
          return rewriter.notifyMatchFailure(root, "an unknown use");
        for (func::CallOp c : *calls) {
          AIE::BufferOp b = rootBuffer(c->getOperand(idx), /*subviews=*/false);
          if (!b)
            return rewriter.notifyMatchFailure(root, "a call without a buffer");
          if (!llvm::is_contained(bufs, b))
            bufs.push_back(b);
        }
      }
    }
    // The core makes the tiles: a buffer it never writes holds what something
    // else put there.
    bool anyRead = false, anyWrite = false;
    for (auto &[op, uses] : bufUses) {
      anyRead |= !uses.acc.reads.empty();
      anyWrite |= !uses.acc.writes.empty();
    }
    for (auto &[key, uses] : argAccesses) {
      anyRead |= !uses.acc.reads.empty();
      anyWrite |= !uses.acc.writes.empty();
    }
    if (!anyRead)
      return rewriter.notifyMatchFailure(root, "no tile is read");
    if (!anyWrite)
      return rewriter.notifyMatchFailure(root, "no tile is written");
    // A conversion at the write cannot transpose an f32 tile.
    bool transposed = transpose.value_or(false);
    if (transposed && elemTy.isF32())
      return rewriter.notifyMatchFailure(root, "f32 tiles read transposed");
    // A core rounds with one mode (aie-standard-lowering's, AIE::
    // scanCoreRounding), and the conversions move to the writes: every core
    // that uses the tiles must round as the others do, and a conversion
    // added to a core must not change the mode its own ops round with.
    {
      llvm::SetVector<AIE::CoreOp> cores;
      auto addCore = [&](Operation *op) {
        if (auto core = op->getParentOfType<AIE::CoreOp>())
          cores.insert(core);
      };
      for (auto &[op, uses] : bufUses) {
        for (auto read : uses.acc.reads)
          addCore(read);
        for (auto write : uses.acc.writes)
          addCore(write);
        for (auto [call, idx] : uses.calls)
          addCore(call);
      }
      auto device = root->getParentOfType<AIE::DeviceOp>();
      std::optional<int> mode;
      for (AIE::CoreOp core : cores) {
        AIE::CoreRounding before = AIE::scanCoreRounding(core, device);
        AIE::CoreRounding after = before;
        after.hasBF16Matmul = true;
        if (before.conflict ||
            (before.rounds() && before.mode() != after.mode()) ||
            (mode && *mode != after.mode()))
          return rewriter.notifyMatchFailure(root,
                                             "cores that round differently");
        mode = after.mode();
      }
    }

    int64_t tiles = bufTy.getNumElements() / kTile;
    // The blocks in the order the loops read them, in the core or in the
    // functions it passes the tiles to, as the hoisted conversions lay out
    // theirs, so that the reads can be streams.
    SmallVector<vector::TransferReadOp> argReads;
    for (auto &[key, uses] : argAccesses)
      llvm::append_range(argReads, uses.acc.reads);
    std::optional<Layout> layout;
    for (AIE::BufferOp buf : bufs) {
      SmallVector<vector::TransferReadOp> reads(bufUses[buf].acc.reads);
      llvm::append_range(reads, argReads);
      Layout l = chooseLayout(reads, tiles).first;
      if (layout && !(*layout == l))
        return rewriter.notifyMatchFailure(root, "read in different orders");
      layout = l;
    }
    FifoTypes ft(rewriter);
    Type addrTy = ft.addr, i32 = ft.i32;
    VectorType stateTy = ft.state, mantTy = ft.mant, expTy = ft.exp;
    auto convTy = VectorType::get({8, 8}, elemTy);
    auto rewriteAccesses = [&](TileAccesses &acc, Value blocks) {
      // Each access's block, from its offset in the tiles.
      auto offsetOf = [&](VectorTransferOpInterface op) -> Value {
        rewriter.setInsertionPoint(op);
        Location l = op.getLoc();
        Value t = tileIndex(rewriter, l, op);
        return arith::MulIOp::create(
            rewriter, l, layout->block(rewriter, l, t),
            arith::ConstantIndexOp::create(rewriter, l, kTile + kExpBytes));
      };
      // A write of the tile right after the previous write's, in the same
      // block, continues its store stream instead of starting one (when the
      // blocks are in the tiles' order).
      // The writes in program order, core by core (or function by
      // function).
      SmallVector<vector::TransferWriteOp> writes;
      llvm::SmallPtrSet<Operation *, 8> mine;
      llvm::SetVector<Operation *> tops;
      for (vector::TransferWriteOp wr : acc.writes) {
        mine.insert(wr);
        Operation *top = wr->getParentOfType<AIE::CoreOp>();
        tops.insert(top ? top : wr->getParentOfType<func::FuncOp>());
      }
      for (Operation *top : tops)
        top->walk([&](vector::TransferWriteOp wr) {
          if (mine.contains(wr))
            writes.push_back(wr);
        });
      SmallVector<Value> syms;
      auto tileExpr = [&](vector::TransferWriteOp wr) {
        return flatOffsetExpr(wr.getBase(), wr.getIndices(), syms);
      };
      Block *prevBlock = nullptr;
      AffineExpr prevExpr;
      FifoStPushBFP16Op prevPush;
      for (vector::TransferWriteOp wr : writes) {
        AffineExpr e = tileExpr(wr);
        bool next = false;
        if (prevBlock == wr->getBlock() && layout->identity()) {
          auto d = dyn_cast<AffineConstantExpr>(
              simplifyAffineExpr(e - prevExpr, 0, syms.size()));
          next = d && d.getValue() == kTile;
        }
        Value off = next ? Value() : offsetOf(wr);
        rewriter.setInsertionPoint(wr);
        Location l = wr.getLoc();
        Value tile =
            vector::ShapeCastOp::create(rewriter, l, convTy, wr.getVector());
        auto conv =
            ToBFP16Op::create(rewriter, l, mantTy, expTy, tile,
                              transposed ? rewriter.getUnitAttr() : UnitAttr());
        ValueRange state;
        if (next) {
          state = prevPush->getResults();
        } else {
          state = FifoStartOp::create(rewriter, l, addrTy, stateTy, i32, blocks,
                                      off)
                      ->getResults();
        }
        prevPush = FifoStPushBFP16Op::create(
            rewriter, l, addrTy, stateTy, i32, state[0], state[1], state[2],
            conv.getMantissas(), conv.getExponents());
        prevBlock = wr->getBlock();
        prevExpr = e;
        rewriter.eraseOp(wr);
      }
      DenseMap<Operation *, Value> offsets;
      for (vector::TransferReadOp rd : acc.reads)
        offsets[rd] = offsetOf(rd);
      loadConvertedTiles(rewriter, acc.convs, offsets, blocks);
    };
    // The functions take the blocks instead of the tiles. Their accesses are
    // rewritten before the argument changes type, which their offsets use.
    for (auto [callee, idx] : args) {
      BlockArgument arg = callee.getArgument(idx);
      auto newTy =
          blocksType(rewriter.getContext(), tiles,
                     cast<BaseMemRefType>(arg.getType()).getMemorySpace());
      BufferUses &argUses = argAccesses[{callee, idx}];
      rewriteAccesses(argUses.acc, arg);
      for (Operation *v : llvm::reverse(argUses.views))
        rewriter.eraseOp(v);
      setArgType(rewriter, callee, idx, newTy);
    }
    for (AIE::BufferOp buf : bufs) {
      BufferUses &uses = bufUses[buf];
      AIE::BufferOp blocks = createBlockBuffer(rewriter, buf, tiles);
      rewriteAccesses(uses.acc, blocks.getBuffer());
      for (auto [call, idx] : uses.calls) {
        auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
            call, call.getCalleeAttr());
        passAt(rewriter, call, idx, blocks.getBuffer(),
               callee.getArgument(idx).getType());
      }
      for (Operation *v : llvm::reverse(uses.views))
        if (v->use_empty())
          rewriter.eraseOp(v);
      if (buf->use_empty())
        rewriter.eraseOp(buf);
    }
    return success();
  }
};

/// Evaluates index computations given the values in `env` for induction
/// variables and iter_args: each pure op folded on its operands' values
/// (AIE::foldToConstant); unknown where some value is.
struct TripEvaluator {
  DenseMap<Value, int64_t> env;

  std::optional<int64_t> eval(Value v) {
    Attribute a = xilinx::AIE::foldToConstant(v, [&](Value x) -> Attribute {
      auto it = env.find(x);
      if (it == env.end())
        return {};
      return IntegerAttr::get(x.getType(), it->second);
    });
    if (auto i = dyn_cast_or_null<IntegerAttr>(a))
      return i.getValue().getSExtValue();
    return std::nullopt;
  }
};

/// Returns the values from outside `loop` that the loop body's `vals` depend
/// on, directly or through the values the loop carries.
static SmallVector<Value> valuesFromOutside(scf::ForOp loop, ValueRange vals) {
  auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
  SmallVector<Value> outside, work(vals.begin(), vals.end());
  DenseSet<Value> seen;
  while (!work.empty()) {
    Value v = work.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    auto arg = dyn_cast<BlockArgument>(v);
    if (arg && arg.getOwner() == loop.getBody()) {
      if (OpOperand *init = loop.getTiedLoopInit(arg)) {
        outside.push_back(init->get());
        work.push_back(
            yield.getOperand(arg.getArgNumber() - loop.getNumInductionVars()));
      }
    } else if (Operation *d = v.getDefiningOp(); d && loop->isAncestor(d)) {
      work.append(d->getOperands().begin(), d->getOperands().end());
    } else {
      outside.push_back(v);
    }
  }
  return outside;
}

/// An iter_arg of a loop around the stream's loop that starts at `init` and
/// advances by `step` every trip: init + step * (trip number), a function of
/// that loop's induction variable, as pointer hoisting carries an offset.
struct SteppedArg {
  BlockArgument arg;
  scf::ForOp loop;
  Value init;
  int64_t step;
};

/// Returns the induction variables of the loops around `loop` that `vals`
/// depend on, or nullopt if they depend on other block arguments. Values
/// those loops carry by a constant step each trip are added to `stepped`,
/// outermost loop first, and their loops' induction variables to the result.
static std::optional<SmallVector<Value>>
outerIVs(scf::ForOp loop, ArrayRef<Value> vals,
         SmallVectorImpl<SteppedArg> &stepped) {
  SmallVector<Value> ivs, work(vals.begin(), vals.end());
  DenseSet<Value> seen;
  while (!work.empty()) {
    Value v = work.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      auto l = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
      if (!l || !l->isProperAncestor(loop))
        return std::nullopt;
      if (l.getInductionVar() != arg) {
        OpOperand *init = l.getTiedLoopInit(arg);
        if (!init || !getConstantIntValue(l.getLowerBound()) ||
            !getConstantIntValue(l.getStep()))
          return std::nullopt;
        auto [base, c] = splitConstant(l.getTiedLoopYieldedValue(arg)->get());
        if (base != arg)
          return std::nullopt;
        stepped.push_back({arg, l, init->get(), c});
        work.push_back(init->get());
        work.push_back(l.getInductionVar());
        continue;
      }
      ivs.push_back(v);
    } else if (Operation *d = v.getDefiningOp()) {
      work.append(d->getOperands().begin(), d->getOperands().end());
    }
  }
  return ivs;
}

/// Whether iteration k of `loop` accesses blocks n + r*k ... n + r*k + r - 1
/// of a buffer at the r `offsets`, in order, for every value of the outer
/// induction variables the offsets depend on: 72-byte blocks that follow each
/// other from the first one's byte offset. Each offset is evaluated in every
/// iteration. With `perIteration`, n may differ from one iteration to the
/// next: only the r blocks of each iteration need be consecutive. Sets
/// `aligned`, if given, to whether every such n is known to be at a multiple
/// of kFill bytes.
static bool consecutiveBlocks(scf::ForOp loop, ArrayRef<Value> offsetsIn,
                              bool perIteration = false,
                              bool *aligned = nullptr) {
  // Offsets that all add the same argument of the function they are in (a
  // decode in a called function adds its view's offset) are consecutive
  // whatever its value: check them without it.
  SmallVector<Value> offsets(offsetsIn.begin(), offsetsIn.end());
  auto funcArgAddend = [](Value off) -> std::pair<Value, Value> {
    auto add = off.getDefiningOp<arith::AddIOp>();
    if (!add)
      return {};
    for (auto [a, rest] : {std::pair(add.getRhs(), add.getLhs()),
                           std::pair(add.getLhs(), add.getRhs())}) {
      auto arg = dyn_cast<BlockArgument>(a);
      if (arg && isa<FunctionOpInterface>(arg.getOwner()->getParentOp()))
        return {arg, rest};
    }
    return {};
  };
  bool atFill = true;
  if (auto [arg, rest] = funcArgAddend(offsets.front()); arg) {
    atFill = knownArgDivisor(cast<BlockArgument>(arg)) % kFill == 0;
    for (Value &off : offsets) {
      auto [a, r] = funcArgAddend(off);
      if (a != arg)
        return false;
      off = r;
    }
  }
  std::optional<int64_t> lb = getConstantIntValue(loop.getLowerBound());
  std::optional<int64_t> st = getConstantIntValue(loop.getStep());
  std::optional<int64_t> n = staticTrips(loop);
  if (!lb || !st || !n || *n <= 0 || offsets.empty())
    return false;
  int64_t trips = *n;
  SmallVector<SteppedArg, 2> stepped;
  std::optional<SmallVector<Value>> ivs =
      outerIVs(loop, valuesFromOutside(loop, offsets), stepped);
  if (!ivs)
    return false;
  // Outer loops first, so a stepped value's start may use an outer one.
  llvm::sort(stepped, [](const SteppedArg &a, const SteppedArg &b) {
    return a.loop->isProperAncestor(b.loop);
  });
  SmallVector<AffineExpr> syms;
  for (unsigned i = 0; i < ivs->size(); ++i)
    syms.push_back(getAffineSymbolExpr(i, loop.getContext()));
  std::optional<SmallVector<SmallVector<int64_t>>> combos =
      valuesOver(syms, *ivs);
  constexpr int64_t kMaxEvals = 1 << 16;
  int64_t r = offsets.size();
  if (!combos || r * trips > kMaxEvals ||
      int64_t(combos->size()) > kMaxEvals / (r * trips))
    return false;
  for (ArrayRef<int64_t> combo : *combos) {
    DenseMap<Value, int64_t> outer;
    for (auto [iv, x] : llvm::zip(*ivs, combo))
      outer[iv] = x;
    TripEvaluator ev{outer};
    bool known = true;
    for (SteppedArg &sa : stepped) {
      std::optional<int64_t> init = ev.eval(sa.init);
      int64_t lb = *getConstantIntValue(sa.loop.getLowerBound());
      int64_t st = *getConstantIntValue(sa.loop.getStep());
      auto iv = ev.env.find(sa.loop.getInductionVar());
      if (!init || iv == ev.env.end() || st <= 0) {
        known = false;
        break;
      }
      ev.env[sa.arg] = *init + sa.step * ((iv->second - lb) / st);
    }
    if (!known)
      return false;
    outer = ev.env;
    // Track the iter_arg values from one iteration to the next.
    SmallVector<std::optional<int64_t>> carried;
    for (Value init : loop.getInitArgs())
      carried.push_back(ev.eval(init));
    std::optional<int64_t> start;
    for (int64_t k = 0; k < trips; ++k) {
      ev.env = outer;
      ev.env[loop.getInductionVar()] = *lb + k * *st;
      for (auto [arg, val] : llvm::zip(loop.getRegionIterArgs(), carried))
        if (val)
          ev.env[arg] = *val;
      for (int64_t j = 0; j < r; ++j) {
        // (blocks follow each other from the first one, wherever that is)
        std::optional<int64_t> off = ev.eval(offsets[j]);
        if (!off)
          return false;
        if (!start || (perIteration && j == 0)) {
          start = *off;
          atFill &= *off % kFill == 0;
        }
        int64_t block = perIteration ? j : r * k + j;
        if (*off != *start + (kTile + kExpBytes) * block)
          return false;
      }
      auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
      for (auto [i, y] : llvm::enumerate(yield.getOperands()))
        carried[i] = ev.eval(y);
    }
  }
  if (aligned)
    *aligned = atFill;
  return true;
}

/// Computes `v`, a value in the body of `loop`, before the loop as in its
/// first iteration.
static Value firstOffset(RewriterBase &rewriter, scf::ForOp loop, Value v) {
  IRMapping first;
  first.map(loop.getInductionVar(), loop.getLowerBound());
  first.map(loop.getRegionIterArgs(), loop.getInitArgs());
  std::function<Value(Value)> before = [&](Value v) -> Value {
    if (Value m = first.lookupOrNull(v))
      return m;
    Operation *d = v.getDefiningOp();
    if (!d || !loop->isAncestor(d))
      return v;
    for (Value o : d->getOperands())
      before(o);
    return rewriter.clone(*d, first)->getResult(
        cast<OpResult>(v).getResultNumber());
  };
  return before(v);
}

/// Replaces the r loads of one iteration of a load stream (in program order)
/// with pops from the stream at (addr, state, count), and returns the stream
/// after them. The pops go in groups of 8, each group at the first of its
/// loads. A fill reads the aligned 64 bytes around the stream's address. If
/// the stream starts at a multiple of 64 bytes (`aligned`), one provides
/// enough data for 8 pops, so with a multiple of 8 blocks per iteration only
/// every eighth pop fills. Otherwise every pop fills: the first fill of a
/// stream that starts m bytes after such a multiple provides 64 - m bytes, and
/// each pop uses up 8 more than it loads. Grouping a fill's pops lets them
/// issue back to back; keeping a group to one fill's blocks bounds the blocks
/// held in registers (an iteration of 16 or more blocks does not hold them
/// all). The loads are left for the caller to erase.
static std::array<Value, 3> popBlocks(RewriterBase &rewriter,
                                      ArrayRef<LoadBFP16Op> loads, bool aligned,
                                      Value addr, Value state, Value count) {
  OpBuilder::InsertionGuard g(rewriter);
  int64_t r = loads.size();
  for (auto [j, load] : llvm::enumerate(loads)) {
    LoadBFP16Op ld = load;
    if (j % 8 == 0)
      rewriter.setInsertionPoint(ld);
    auto pop = FifoLdPopBFP16Op::create(
        rewriter, ld.getLoc(), fifoAddrType(rewriter.getContext()),
        state.getType(), rewriter.getI32Type(), ld.getMantissas().getType(),
        ld.getExponents().getType(), addr, state, count,
        aligned && r % 8 == 0 && j % 8 ? rewriter.getUnitAttr() : UnitAttr());
    addr = pop.getNext();
    state = pop.getStateOut();
    count = pop.getCountOut();
    rewriter.replaceAllUsesWith(ld.getMantissas(), pop.getMantissas());
    rewriter.replaceAllUsesWith(ld.getExponents(), pop.getExponents());
  }
  return {addr, state, count};
}

/// Turns the r loads of one buffer in a loop body into one load stream when
/// iteration k loads blocks n + r*k ... n + r*k + r - 1 in program order. n
/// may depend on the induction variables of loops with static bounds around
/// the loop; the order is checked for each of their values.
/// The stream starts empty before the loop; its first pop fills it.
/// Loads that are consecutive within each iteration only (a multiple of 8 of
/// them from a multiple of 64 bytes on, as a tile re-read for every output
/// block) get a stream started in the body instead, at the first of them.
struct BFP16LoadStreamPattern : public OpRewritePattern<scf::ForOp> {
  using OpRewritePattern::OpRewritePattern;

  /// The loads that become one stream, and whether it is known to start at a
  /// multiple of kFill bytes.
  struct LoadStream {
    Value base;
    SmallVector<LoadBFP16Op> loads;
    bool aligned;
  };

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rewriter) const override {
    // Group the loads in the body by buffer. Loads or streams in nested
    // regions are not handled.
    llvm::MapVector<Value, SmallVector<LoadBFP16Op>> byBase;
    for (Operation &op : *loop.getBody())
      if (auto ld = dyn_cast<LoadBFP16Op>(op))
        byBase[ld.getBase()].push_back(ld);
    bool nested = false;
    loop.getBody()->walk([&](Operation *op) {
      if (op->getParentOp() != loop &&
          isa<LoadBFP16Op, FifoStartOp, FifoLdPopBFP16Op>(op))
        nested = true;
    });
    if (byBase.empty() || nested)
      return rewriter.notifyMatchFailure(loop, "no loads to stream");

    SmallVector<LoadStream> streams;
    // Consecutive within each iteration only: a stream started in the body.
    SmallVector<LoadStream> local;
    for (auto &[base, loads] : byBase) {
      // The pops read ahead of the loads they replace, so the loop must not
      // change the buffer.
      AIE::BufferOp root = rootBuffer(base);
      BufferLocks locks;
      locks.any = true;
      if (root)
        locks = bufferLocks(root, loop->getParentOfType<AIE::CoreOp>());
      if (!loop.isDefinedOutsideOfLoop(base) ||
          loopMayChange(loop, base, locks))
        continue;
      SmallVector<Value> offsets;
      for (LoadBFP16Op ld : loads)
        offsets.push_back(ld.getOffset());
      bool aligned = false;
      if (consecutiveBlocks(loop, offsets, /*perIteration=*/false, &aligned))
        streams.push_back({base, loads, aligned && isFillAligned(base)});
      // (only where it saves fills: a fill serves 8 pops, if aligned)
      else if (loads.size() % 8 == 0 &&
               consecutiveBlocks(loop, offsets, /*perIteration=*/true,
                                 &aligned) &&
               aligned && isFillAligned(base))
        local.push_back({base, loads, aligned});
    }
    // A core has two load FIFOs.
    if ((streams.empty() && local.empty()) ||
        int64_t(streams.size() + local.size()) + loadStreams(loop) > 2)
      return rewriter.notifyMatchFailure(loop, "no streams, or too many");

    Location loc = loop.getLoc();
    for (auto &[base, loads, aligned] : local) {
      Operation *first = loads.front();
      for (LoadBFP16Op ld : loads)
        if (ld->isBeforeInBlock(first))
          first = ld;
      rewriter.setInsertionPoint(first);
      auto begin = FifoStartOp::create(
          rewriter, first->getLoc(), fifoAddrType(rewriter.getContext()),
          VectorType::get({32}, rewriter.getI32Type()), rewriter.getI32Type(),
          base, cast<LoadBFP16Op>(first).getOffset());
      popBlocks(rewriter, loads, aligned, begin->getResult(0),
                begin->getResult(1), begin->getResult(2));
      for (LoadBFP16Op ld : loads)
        rewriter.eraseOp(ld);
    }
    if (streams.empty())
      return success();
    rewriter.setInsertionPoint(loop);
    SmallVector<Value> inits;
    for (LoadStream &st : streams) {
      auto begin = FifoStartOp::create(
          rewriter, loc, fifoAddrType(rewriter.getContext()),
          VectorType::get({32}, rewriter.getI32Type()), rewriter.getI32Type(),
          st.base, firstOffset(rewriter, loop, st.loads.front().getOffset()));
      inits.append(begin->getResults().begin(), begin->getResults().end());
    }
    (void)loop.replaceWithAdditionalYields(
        rewriter, inits, /*replaceInitOperandUsesInLoop=*/false,
        [&](OpBuilder &, Location, ArrayRef<BlockArgument> args) {
          SmallVector<Value> yields;
          for (auto [s, entry] : llvm::enumerate(streams)) {
            std::array<Value, 3> next =
                popBlocks(rewriter, entry.loads, entry.aligned, args[3 * s],
                          args[3 * s + 1], args[3 * s + 2]);
            yields.append(next.begin(), next.end());
          }
          return yields;
        });
    for (LoadStream &st : streams)
      for (LoadBFP16Op ld : st.loads)
        rewriter.eraseOp(ld);
    return success();
  }
};

/// Turns the r single-block stores of one buffer in a loop body (each a
/// stream start followed by one push) into one store stream when iteration k
/// stores blocks n + r*k ... n + r*k + r - 1 in program order. A core has one
/// store FIFO, so nothing else in the loop may push.
struct BFP16StoreStreamPattern : public OpRewritePattern<scf::ForOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rewriter) const override {
    SmallVector<std::pair<FifoStartOp, FifoStPushBFP16Op>> stores;
    bool other = false;
    loop.getBody()->walk([&](FifoStPushBFP16Op push) {
      auto start = push.getAddr().getDefiningOp<FifoStartOp>();
      bool single = push->getParentOp() == loop && start &&
                    start->getParentOp() == loop &&
                    push.getState() == start.getState() &&
                    push.getCount() == start.getCount() &&
                    llvm::all_of(start->getResults(),
                                 [](Value v) { return v.hasOneUse(); }) &&
                    push->use_empty();
      if (single)
        stores.push_back({start, push});
      else
        other = true;
    });
    if (stores.empty() || other)
      return rewriter.notifyMatchFailure(loop, "no single-block stores");
    Value base = stores.front().first.getBase();
    if (!loop.isDefinedOutsideOfLoop(base) ||
        llvm::any_of(stores,
                     [&](auto &st) { return st.first.getBase() != base; }))
      return rewriter.notifyMatchFailure(loop, "stores to several buffers");
    llvm::sort(stores, [](auto &a, auto &b) {
      return a.second->isBeforeInBlock(b.second);
    });
    SmallVector<Value> offsets;
    for (auto &[start, push] : stores)
      offsets.push_back(start.getOffset());
    if (!consecutiveBlocks(loop, offsets))
      return rewriter.notifyMatchFailure(loop, "blocks not consecutive");

    rewriter.setInsertionPoint(loop);
    FifoStartOp front = stores.front().first;
    auto begin = FifoStartOp::create(
        rewriter, loop.getLoc(), front.getNext().getType(),
        front.getState().getType(), front.getCount().getType(), base,
        firstOffset(rewriter, loop, offsets.front()));
    (void)loop.replaceWithAdditionalYields(
        rewriter, begin->getResults(), /*replaceInitOperandUsesInLoop=*/false,
        [&](OpBuilder &, Location, ArrayRef<BlockArgument> args) {
          Value addr = args[0], state = args[1], count = args[2];
          for (auto &[start, push] : stores) {
            rewriter.modifyOpInPlace(push, [&] {
              push->setOperand(0, addr);
              push->setOperand(1, state);
              push->setOperand(2, count);
            });
            addr = push.getNext();
            state = push.getStateOut();
            count = push.getCountOut();
          }
          return SmallVector<Value>{addr, state, count};
        });
    for (auto &[start, push] : stores)
      rewriter.eraseOp(start);
    return success();
  }
};

/// Expands aievec.encode_bfp16_blocks into a loop over its tiles: each is
/// read (64 values), converted (aievec.to_bfp16) and stored as a single block
/// (a stream started at the block, one push), as StoreBFP16BlocksPattern
/// stores one. The blocks are consecutive in the destination, so
/// BFP16StoreStreamPattern makes the loop's stores one store stream.
struct EncodeBFP16BlocksPattern : public OpRewritePattern<EncodeBFP16BlocksOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(EncodeBFP16BlocksOp op,
                                PatternRewriter &rewriter) const override {
    Type et = op.getSource().getType().getElementType();
    Location loc = op.getLoc();
    FifoTypes ft(rewriter);
    Value src = flatten(rewriter, loc, op.getSource());
    Value dst = flatten(rewriter, loc, op.getDest());
    int64_t inner = op.getInner(), stride = op.getRunStride();
    Value zero =
        arith::ConstantOp::create(rewriter, loc, rewriter.getZeroAttr(et));
    auto flatTy = VectorType::get({kTile}, et);
    auto tileTy = VectorType::get({8, 8}, et);
    auto cIdx = [&](OpBuilder &b, Location l, int64_t v) -> Value {
      return arith::ConstantIndexOp::create(b, l, v);
    };
    scf::ForOp::create(
        rewriter, loc, cIdx(rewriter, loc, 0),
        cIdx(rewriter, loc, op.getNumTiles()), cIdx(rewriter, loc, 1),
        ValueRange{}, [&](OpBuilder &b, Location l, Value i, ValueRange) {
          // tile i: tile i % inner of run i / inner
          Value at;
          if (inner == 1) {
            at = arith::MulIOp::create(b, l, i, cIdx(b, l, stride));
          } else {
            Value run = arith::DivUIOp::create(b, l, i, cIdx(b, l, inner));
            Value in = arith::RemUIOp::create(b, l, i, cIdx(b, l, inner));
            at = arith::AddIOp::create(
                b, l, arith::MulIOp::create(b, l, run, cIdx(b, l, stride)),
                arith::MulIOp::create(b, l, in, cIdx(b, l, kTile)));
          }
          at = arith::AddIOp::create(b, l, at, op.getFrom());
          Value v = vector::TransferReadOp::create(
              b, l, flatTy, src, ValueRange{at}, zero, ArrayRef<bool>{true});
          auto c = ToBFP16Op::create(
              b, l, ft.mant, ft.exp,
              vector::ShapeCastOp::create(b, l, tileTy, v), UnitAttr());
          // block i, at offset + 72 i
          Value byte = arith::AddIOp::create(
              b, l, op.getOffset(),
              arith::MulIOp::create(b, l, i, cIdx(b, l, kTile + kExpBytes)));
          auto start =
              FifoStartOp::create(b, l, ft.addr, ft.state, ft.i32, dst, byte);
          FifoStPushBFP16Op::create(b, l, ft.addr, ft.state, ft.i32,
                                    start->getResult(0), start->getResult(1),
                                    start->getResult(2), c.getMantissas(),
                                    c.getExponents());
          scf::YieldOp::create(b, l);
        });
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void xilinx::aievec::populateReadDecodedBFP16Patterns(
    RewritePatternSet &patterns) {
  patterns.add<ReadDecodedBFP16Pattern, ReadDecodedThroughCallPattern>(
      patterns.getContext());
}

void xilinx::aievec::populateEncodeBFP16BlocksPatterns(
    RewritePatternSet &patterns) {
  patterns.add<EncodeBFP16BlocksPattern>(patterns.getContext());
}

void xilinx::aievec::populateStoreBFP16BlocksPatterns(
    RewritePatternSet &patterns) {
  patterns.add<StoreBFP16BlocksPattern>(patterns.getContext());
}

void xilinx::aievec::populateHoistBFP16ConversionPatterns(
    RewritePatternSet &patterns) {
  patterns.add<HoistBFP16ConversionPattern>(patterns.getContext());
}

void xilinx::aievec::populateBFP16LoadStreamPatterns(
    RewritePatternSet &patterns) {
  patterns.add<BFP16LoadStreamPattern, BFP16StoreStreamPattern>(
      patterns.getContext());
}
