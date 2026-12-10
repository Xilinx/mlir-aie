//===- AIEVecAIE4CheckStaging.cpp - AIE4 flat staging checks ----*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// aievec-aie4-check-staging; the rules are in its Passes.td description. Each
// slot and the active matrix take Defined(key) < Conflict < Undef; loops reach
// a fixed point before diagnostics are emitted.
//===----------------------------------------------------------------------===//

#include "../PassDetail.h"

#include "aie/Conversion/AIEVecToLLVM/AIEVecToLLVM.h"
#include "aie/Dialect/AIEVec/IR/AIEVecOps.h"
#include "aie/Dialect/XLLVM/AIE4MatrixState.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/CallInterfaces.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"

#include <array>

namespace xilinx {
using namespace mlir; // For dialect names in generated getDependentDialects
#define GEN_PASS_DEF_AIEVECAIE4CHECKSTAGING
#include "aie/Conversion/Passes.h.inc"
} // namespace xilinx

using namespace mlir;
using namespace xilinx;
using namespace xilinx::aievec;

namespace {

bool isCallLike(Operation *op) {
  return isa<CallOpInterface>(op) ||
         op->getName().getStringRef() == "llvm.call_intrinsic";
}

/// May replace staging or the matrix with unknown contents. Same tests as
/// the matrix_region body verifier.
bool isClobber(Operation *op) {
  return !op->isRegistered() || isCallLike(op) ||
         op->getName().getStringRef() == "llvm.inline_asm";
}

bool isAIEVecOp(Operation *op) {
  Dialect *dialect = op->getDialect();
  return dialect && isa<AIEVecDialect>(dialect);
}

bool isLocalMatrixStateOp(Operation *op) {
  return isAIE4FlatMatrixStateOp(op) ||
         isa<AIE4MatrixRegionOp, AIE4MatMulOp>(op) || isClobber(op);
}

/// An isolated-from-above op whose body uses or may clobber the matrix state.
/// That body may run at any point (e.g. a nested function), so it clobbers.
bool isIsolatedWithMatrixState(Operation *op) {
  if (!op->hasTrait<OpTrait::IsIsolatedFromAbove>())
    return false;
  return op
      ->walk([&](Operation *nested) {
        return nested != op && isLocalMatrixStateOp(nested)
                   ? WalkResult::interrupt()
                   : WalkResult::advance();
      })
      .wasInterrupted();
}

bool isMatrixStateOp(Operation *op) {
  return isLocalMatrixStateOp(op) || isIsolatedWithMatrixState(op);
}

constexpr unsigned kNumSlots = 32;

/// Staging/matrix contents identity. int8 is sign-agnostic; int4 staging
/// converts by signedness, so its key includes it.
struct Key {
  AIE4MatrixFormat fmt = AIE4MatrixFormat::Bf16;
  int8_t sign = -1;
  bool operator==(const Key &o) const { return fmt == o.fmt && sign == o.sign; }
  bool operator!=(const Key &o) const { return !(*this == o); }
};

Key makeKey(AIE4MatrixFormat fmt, BoolAttr rhsSigned) {
  Key k;
  k.fmt = fmt;
  if (fmt == AIE4MatrixFormat::Int4)
    k.sign = rhsSigned && rhsSigned.getValue() ? 1 : 0;
  return k;
}

std::string keyString(const Key &k) {
  std::string s = stringifyAIE4MatrixFormat(k.fmt).str();
  if (k.fmt == AIE4MatrixFormat::Int4)
    s += k.sign ? " (rhs_signed = true)" : " (rhs_signed = false)";
  return s;
}

enum class Kind : uint8_t { Defined, Conflict, Undef };

struct Cell {
  Kind kind = Kind::Undef;
  Key key;
  // Defined: last writer or commit. Undef: clobber, or nullptr if never
  // written. Conflict: a writer on one path.
  Operation *why = nullptr;
  // Conflict only: a writer on another path whose key differs from `key`.
  Operation *why2 = nullptr;
  Key key2;
  // Undef produced by an already-reported error: suppress cascades.
  bool diagnosed = false;

  static Cell defined(Key k, Operation *op) {
    Cell c;
    c.kind = Kind::Defined;
    c.key = k;
    c.why = op;
    return c;
  }
  static Cell undef(Operation *op, bool diagnosed = false) {
    Cell c;
    c.why = op;
    c.diagnosed = diagnosed;
    return c;
  }
  bool isDefinedAs(const Key &k) const {
    return kind == Kind::Defined && key == k;
  }
  bool sameAs(const Cell &o) const {
    return kind == o.kind && (kind != Kind::Defined || key == o.key);
  }
};

/// Least upper bound. An Undef result takes `why` and `diagnosed` only from
/// Undef operands: a Defined operand's `why` is a writer, not a clobber.
Cell join(const Cell &a, const Cell &b) {
  if (a.kind == Kind::Defined && b.kind == Kind::Defined && a.key == b.key)
    return a;
  if (a.kind == Kind::Undef || b.kind == Kind::Undef) {
    Cell c;
    for (const Cell *u : {&a, &b}) {
      if (u->kind != Kind::Undef)
        continue;
      if (!c.why)
        c.why = u->why;
      c.diagnosed |= u->diagnosed;
    }
    return c;
  }
  // Keep two distinct keys so diagnostics can name a wrong-format writer.
  SmallVector<std::pair<Operation *, Key>, 4> writers;
  for (const Cell *x : {&a, &b}) {
    writers.push_back({x->why, x->key});
    if (x->kind == Kind::Conflict)
      writers.push_back({x->why2, x->key2});
  }
  Cell c;
  c.kind = Kind::Conflict;
  c.why = writers.front().first;
  c.key = writers.front().second;
  for (auto &[why, key] : writers)
    if (key != c.key) {
      c.why2 = why;
      c.key2 = key;
      break;
    }
  return c;
}

struct State {
  std::array<Cell, kNumSlots> slot;
  Cell matrix;
  // A flat staging write to the slot that no commit has read yet, on some
  // path; nullptr if none.
  std::array<Operation *, kNumSlots> pending{};
  // Who committed the matrix: a flat commit, a matrix_region or matmul, or
  // different ones on different paths. Formats alone cannot tell them apart.
  enum class Source : uint8_t { None, Flat, Region, Mixed };
  Source matrixSource = Source::None;
  // A flat commit that no mmac_active has read yet, on every path.
  Operation *unreadCommit = nullptr;

  void setAll(const Cell &c) {
    slot.fill(c);
    matrix = c;
    pending.fill(nullptr);
    matrixSource = Source::None;
    unreadCommit = nullptr;
  }
  bool sameAs(const State &o) const {
    for (unsigned i = 0; i < kNumSlots; ++i)
      if (!slot[i].sameAs(o.slot[i]) || !pending[i] != !o.pending[i])
        return false;
    return matrix.sameAs(o.matrix) && matrixSource == o.matrixSource &&
           !unreadCommit == !o.unreadCommit;
  }
};

State::Source join(State::Source a, State::Source b) {
  if (a == b || b == State::Source::None)
    return a;
  if (a == State::Source::None)
    return b;
  return State::Source::Mixed;
}

State join(const State &a, const State &b) {
  State r;
  for (unsigned i = 0; i < kNumSlots; ++i) {
    r.slot[i] = join(a.slot[i], b.slot[i]);
    r.pending[i] = a.pending[i] ? a.pending[i] : b.pending[i];
  }
  r.matrix = join(a.matrix, b.matrix);
  r.matrixSource = join(a.matrixSource, b.matrixSource);
  r.unreadCommit = a.unreadCommit && b.unreadCommit ? a.unreadCommit : nullptr;
  return r;
}

class ProvenanceChecker {
public:
  explicit ProvenanceChecker(bool strict) : strict(strict) {}

  void checkScope(Operation *scope) {
    for (Region &region : scope->getRegions()) {
      if (region.empty())
        continue;
      if (!region.hasOneBlock()) {
        if (regionContainsMatrixState(region))
          reportMultiBlock(scope, /*report=*/true);
        continue;
      }
      State state;
      transfer(region.front(), state, /*report=*/true);
    }
  }

  bool hadError() const { return errors; }

private:
  bool strict;
  bool errors = false;
  // Report each wrong-format writer once, even if it reaches several commits.
  DenseSet<Operation *> reportedWriters;
  DenseMap<Operation *, bool> containsCache;

  InFlightDiagnostic diag(Operation *op, const Twine &msg) {
    if (strict) {
      errors = true;
      return op->emitError(msg);
    }
    return op->emitWarning(msg);
  }

  /// True if `op` is, or contains, a matrix-state op. Does not descend into
  /// matrix_region bodies (the region counts) or isolated-from-above ops.
  bool containsMatrixState(Operation *op) {
    auto it = containsCache.find(op);
    if (it != containsCache.end())
      return it->second;
    bool result = isMatrixStateOp(op);
    if (!result && !op->hasTrait<OpTrait::IsIsolatedFromAbove>())
      for (Region &region : op->getRegions())
        if (regionContainsMatrixState(region)) {
          result = true;
          break;
        }
    containsCache[op] = result;
    return result;
  }

  bool regionContainsMatrixState(Region &region) {
    for (Block &block : region)
      for (Operation &op : block)
        if (containsMatrixState(&op))
          return true;
    return false;
  }

  /// The first matrix-state op under `op`, descending as containsMatrixState.
  Operation *firstMatrixStateOp(Operation *op) {
    for (Region &region : op->getRegions())
      for (Block &block : region)
        for (Operation &child : block) {
          if (isMatrixStateOp(&child))
            return &child;
          if (child.hasTrait<OpTrait::IsIsolatedFromAbove>() ||
              !containsMatrixState(&child))
            continue;
          if (Operation *found = firstMatrixStateOp(&child))
            return found;
        }
    return nullptr;
  }

  void reportUnsupported(Operation *op, bool report) {
    if (!report)
      return;
    InFlightDiagnostic d =
        diag(op, "'" + op->getName().getStringRef() +
                     "' contains matrix-state operations; "
                     "aievec-aie4-check-staging supports only scf.for, scf.if "
                     "and aievec.aie4.matrix_region around them");
    if (Operation *first = firstMatrixStateOp(op))
      d.attachNote(first->getLoc()) << "matrix-state operation here";
  }

  void reportMultiBlock(Operation *parent, bool report) {
    if (!report)
      return;
    diag(parent, "region with multiple blocks contains matrix-state "
                 "operations; unstructured control flow is not supported "
                 "here");
  }

  void reportSlot(AIE4CommitOp commit, unsigned i, const Cell &cell,
                  const Key &key) {
    std::string prefix = "'aievec.aie4.commit' ";
    if (cell.kind == Kind::Defined) {
      InFlightDiagnostic d = diag(commit, prefix + "expects " + keyString(key) +
                                              " but staging slot " + Twine(i) +
                                              " holds " + keyString(cell.key));
      d.attachNote(cell.why->getLoc()) << "written here";
      return;
    }
    if (cell.kind == Kind::Conflict) {
      InFlightDiagnostic d = diag(
          commit, prefix + "expects " + keyString(key) + " but staging slot " +
                      Twine(i) + " holds different formats on different paths");
      if (cell.why)
        d.attachNote(cell.why->getLoc()) << "written here";
      if (cell.why2)
        d.attachNote(cell.why2->getLoc()) << "written here";
      return;
    }
    if (cell.why && isCallLike(cell.why)) {
      InFlightDiagnostic d =
          diag(commit, prefix + "reads staging slot " + Twine(i) +
                           " after a call that may "
                           "clobber it");
      d.attachNote(cell.why->getLoc()) << "call here";
      return;
    }
    InFlightDiagnostic d =
        diag(commit, prefix + "reads staging slot " + Twine(i) +
                         ", which may be unwritten or clobbered on some path");
    if (!cell.why)
      return;
    if (isa<AIE4StageOp, AIE4StageStreamOp>(cell.why))
      d.attachNote(cell.why->getLoc()) << "written with a dynamic index here";
    else
      d.attachNote(cell.why->getLoc()) << "clobbered here";
  }

  void reportMatrix(AIE4MmacActiveOp mmac, const Cell &cell, const Key &key) {
    if (cell.kind == Kind::Defined) {
      InFlightDiagnostic d = diag(
          mmac, "'aievec.aie4.mmac_active' expects a committed " +
                    keyString(key) + " matrix but the committed matrix holds " +
                    keyString(cell.key));
      d.attachNote(cell.why->getLoc()) << "committed here";
      return;
    }
    InFlightDiagnostic d =
        diag(mmac, "'aievec.aie4.mmac_active' may read an undefined matrix: "
                   "no commit of a fully staged " +
                       keyString(key) + " tile reaches it on every path");
    if (cell.kind == Kind::Conflict) {
      if (cell.why)
        d.attachNote(cell.why->getLoc()) << "committed here";
      if (cell.why2)
        d.attachNote(cell.why2->getLoc()) << "committed here";
    } else if (cell.why) {
      d.attachNote(cell.why->getLoc()) << "clobbered here";
    }
  }

  /// Report a flat staging write that a matrix_region would overwrite before
  /// any commit reads it.
  void checkPending(Operation *op, State &state, bool report) {
    if (!report)
      return;
    for (unsigned i = 0; i < kNumSlots; ++i) {
      Operation *writer = state.pending[i];
      if (!writer || reportedWriters.contains(writer))
        continue;
      reportedWriters.insert(writer);
      InFlightDiagnostic d =
          diag(op, "'" + op->getName().getStringRef() +
                       "' stages its own tile over staging slot " + Twine(i) +
                       ", which holds a flat staging write that no commit "
                       "has read");
      d.attachNote(writer->getLoc()) << "written here";
      return;
    }
  }

  void writeSlot(State &state, Value slot, const Key &key, Operation *op) {
    APInt c;
    if (matchPattern(slot, m_ConstantInt(&c))) {
      int64_t i = c.getSExtValue();
      if (i >= 0 && i < static_cast<int64_t>(kNumSlots)) {
        state.slot[i] = Cell::defined(key, op);
        state.pending[i] = op;
      }
      return;
    }
    state.pending.fill(op);
    // A dynamic index may write any slot. A slot that becomes Undef with no
    // clobber records the dynamic writer for the diagnostic note.
    for (Cell &cell : state.slot) {
      cell = join(cell, Cell::defined(key, op));
      if (cell.kind == Kind::Undef && !cell.why)
        cell.why = op;
    }
  }

  void transferCommit(AIE4CommitOp commit, State &state, bool report) {
    Key key = makeKey(commit.getFormat(), commit.getRhsSignedAttr());
    // Report the first failing slot that is not already diagnosed, so a
    // different bad write behind a silenced slot is still reported.
    bool failed = false;
    for (unsigned i = 0; i < kNumSlots; ++i) {
      const Cell &cell = state.slot[i];
      if (cell.isDefinedAs(key))
        continue;
      failed = true;
      if (!report)
        break;
      Operation *offender = nullptr;
      if (cell.kind == Kind::Defined)
        offender = cell.why;
      else if (cell.kind == Kind::Conflict)
        offender = cell.key != key ? cell.why : cell.why2;
      if ((cell.kind == Kind::Undef && cell.diagnosed) ||
          (offender && reportedWriters.contains(offender)))
        continue;
      reportSlot(commit, i, cell, key);
      if (offender)
        reportedWriters.insert(offender);
      // Later commits stay silent on the slots that failed here.
      for (Cell &bad : state.slot)
        if (!bad.isDefinedAs(key))
          bad = Cell::undef(bad.why, /*diagnosed=*/true);
      break;
    }
    state.pending.fill(nullptr);
    if (failed) {
      state.matrix = Cell::undef(commit, /*diagnosed=*/report);
      state.matrixSource = State::Source::None;
      state.unreadCommit = nullptr;
    } else {
      state.matrix = Cell::defined(key, commit);
      state.matrixSource = State::Source::Flat;
      state.unreadCommit = commit;
    }
  }

  void transferMmac(AIE4MmacActiveOp mmac, State &state, bool report) {
    Key key = makeKey(mmac.getFormat(), mmac.getRhsSignedAttr());
    state.unreadCommit = nullptr;
    if (state.matrix.isDefinedAs(key)) {
      if (state.matrixSource != State::Source::Mixed || !report ||
          state.matrix.diagnosed)
        return;
      diag(mmac, "'aievec.aie4.mmac_active' may read a flat commit's tile on "
                 "some paths and a matrix_region's tile on others");
      state.matrix.diagnosed = true;
      return;
    }
    if (!report)
      return;
    if (!state.matrix.diagnosed)
      reportMatrix(mmac, state.matrix, key);
    state.matrix.diagnosed = true;
  }

  /// A `scf.for` that writes slot i on iteration i, for i in [0, 32), and
  /// has no other matrix-state op. Returns its staging op.
  Operation *matchInductionLoop(scf::ForOp loop) {
    auto isConst = [](Value v, int64_t expected) {
      std::optional<int64_t> c = getConstantIntValue(v);
      return c && *c == expected;
    };
    if (!isConst(loop.getLowerBound(), 0) ||
        !isConst(loop.getUpperBound(), kNumSlots) ||
        !isConst(loop.getStep(), 1))
      return nullptr;
    Operation *stage = nullptr;
    for (Operation &op : *loop.getBody()) {
      if (isa<AIE4StageOp, AIE4StageStreamOp>(op)) {
        if (stage)
          return nullptr;
        stage = &op;
        continue;
      }
      if (containsMatrixState(&op))
        return nullptr;
    }
    if (!stage)
      return nullptr;
    Value slot = isa<AIE4StageOp>(stage)
                     ? cast<AIE4StageOp>(stage).getSlot()
                     : cast<AIE4StageStreamOp>(stage).getSlot();
    while (Operation *def = slot.getDefiningOp()) {
      if (!isa<arith::IndexCastOp, arith::IndexCastUIOp, arith::TruncIOp,
               arith::ExtSIOp, arith::ExtUIOp>(def))
        break;
      // Every cast in the chain must preserve [0, 32): 6 bits covers the
      // signed and unsigned readings.
      auto narrow = [](Type t) {
        return !t.isIndex() && t.getIntOrFloatBitWidth() < 6;
      };
      if (narrow(def->getOperand(0).getType()) ||
          narrow(def->getResult(0).getType()))
        return nullptr;
      slot = def->getOperand(0);
    }
    return slot == loop.getInductionVar() ? stage : nullptr;
  }

  /// Transfer through `region` (a loop body or branch). Returns false if the
  /// region is unsupported and the state was set to diagnosed Undef.
  bool transferRegion(Operation *parent, Region &region, State &state,
                      bool report) {
    if (region.empty())
      return true;
    if (!region.hasOneBlock()) {
      if (!regionContainsMatrixState(region))
        return true;
      reportMultiBlock(parent, report);
      state.setAll(Cell::undef(nullptr, /*diagnosed=*/report));
      return false;
    }
    transfer(region.front(), state, report);
    return true;
  }

  void transferFor(scf::ForOp loop, State &state, bool report) {
    if (!containsMatrixState(loop))
      return;
    if (Operation *stage = matchInductionLoop(loop)) {
      Key key =
          isa<AIE4StageOp>(stage)
              ? makeKey(cast<AIE4StageOp>(stage).getFormat(),
                        cast<AIE4StageOp>(stage).getRhsSignedAttr())
              : makeKey(cast<AIE4StageStreamOp>(stage).getFormat(),
                        cast<AIE4StageStreamOp>(stage).getRhsSignedAttr());
      state.slot.fill(Cell::defined(key, stage));
      state.pending.fill(stage);
      return;
    }
    Region &body = loop.getRegion();
    if (!body.hasOneBlock()) {
      transferRegion(loop, body, state, report);
      return;
    }
    // Fixed point at the loop entry over the first iteration and back edges.
    // Every component is monotone, so the cap covers the lattice height; if
    // it is reached anyway, nothing is known after the loop.
    constexpr unsigned kMaxIterations = 3 * kNumSlots + 8;
    State entry = state;
    State head = entry;
    bool converged = false;
    for (unsigned iter = 0; iter < kMaxIterations && !converged; ++iter) {
      State next = head;
      transfer(body.front(), next, /*report=*/false);
      next = join(entry, next);
      // Keep the latest notes (`why`) even when the kinds are stable.
      converged = next.sameAs(head);
      head = next;
    }
    if (!converged)
      head.setAll(Cell::undef(loop));
    // Diagnose once at the fixed point; nested fixed-point visits stay silent.
    if (report) {
      State checked = head;
      transfer(body.front(), checked, /*report=*/true);
    }
    // Zero trips or any back-edge exit: the fixed point.
    state = head;
  }

  void transferIf(scf::IfOp ifOp, State &state, bool report) {
    if (!containsMatrixState(ifOp))
      return;
    State thenState = state;
    transferRegion(ifOp, ifOp.getThenRegion(), thenState, report);
    State elseState = state;
    transferRegion(ifOp, ifOp.getElseRegion(), elseState, report);
    state = join(thenState, elseState);
  }

  void transferOp(Operation *op, State &state, bool report) {
    if (auto stage = dyn_cast<AIE4StageOp>(op)) {
      writeSlot(state, stage.getSlot(),
                makeKey(stage.getFormat(), stage.getRhsSignedAttr()), op);
      return;
    }
    if (auto stage = dyn_cast<AIE4StageStreamOp>(op)) {
      writeSlot(state, stage.getSlot(),
                makeKey(stage.getFormat(), stage.getRhsSignedAttr()), op);
      return;
    }
    if (auto commit = dyn_cast<AIE4CommitOp>(op))
      return transferCommit(commit, state, report);
    if (auto mmac = dyn_cast<AIE4MmacActiveOp>(op))
      return transferMmac(mmac, state, report);
    if (auto region = dyn_cast<AIE4MatrixRegionOp>(op)) {
      checkPending(op, state, report);
      if (report && state.unreadCommit) {
        InFlightDiagnostic d =
            diag(op, "'aievec.aie4.matrix_region' replaces a committed tile "
                     "that no mmac_active has read");
        d.attachNote(state.unreadCommit->getLoc()) << "committed here";
      }
      state.setAll(Cell::defined(
          makeKey(region.getFormat(), region.getRhsSignedAttr()), op));
      state.matrixSource = State::Source::Region;
      return;
    }
    if (auto matmul = dyn_cast<AIE4MatMulOp>(op)) {
      Type elementType =
          cast<VectorType>(matmul.getLhs().getType()).getElementType();
      AIE4MatrixFormat format =
          elementType.isBF16()               ? AIE4MatrixFormat::Bf16
          : elementType.isSignlessInteger(8) ? AIE4MatrixFormat::Int8
          : elementType.isSignlessInteger(4) ? AIE4MatrixFormat::Int4
                                             : AIE4MatrixFormat::Fp8;
      // A matmul next to flat ops is a co-existence error already.
      state.setAll(
          Cell::defined(makeKey(format, matmul.getRhsSignedAttr()), op));
      state.matrixSource = State::Source::Region;
      return;
    }
    if (!isAIEVecOp(op)) {
      // Raw inserts (XLLVM ops or intrinsic calls) write only staging; raw
      // commits only the matrix. Raw MMACs read without a check. Other
      // matrix intrinsic calls clobber like any call.
      switch (xllvm::getAIE4MatrixAccess(op)) {
      case xllvm::AIE4MatrixAccess::StagingWrite:
        state.slot.fill(Cell::undef(op));
        state.pending.fill(nullptr);
        return;
      case xllvm::AIE4MatrixAccess::Commit:
        state.matrix = Cell::undef(op);
        state.matrixSource = State::Source::None;
        state.unreadCommit = nullptr;
        return;
      case xllvm::AIE4MatrixAccess::Read:
        state.unreadCommit = nullptr;
        return;
      case xllvm::AIE4MatrixAccess::Other:
      case xllvm::AIE4MatrixAccess::None:
        break;
      }
    }
    if (isClobber(op)) {
      state.setAll(Cell::undef(op));
      return;
    }
    if (auto loop = dyn_cast<scf::ForOp>(op))
      return transferFor(loop, state, report);
    if (auto ifOp = dyn_cast<scf::IfOp>(op))
      return transferIf(ifOp, state, report);
    if (isIsolatedWithMatrixState(op)) {
      state.setAll(Cell::undef(op));
      return;
    }
    if (op->getNumRegions() == 0 ||
        op->hasTrait<OpTrait::IsIsolatedFromAbove>())
      return;
    if (!containsMatrixState(op))
      return;
    reportUnsupported(op, report);
    state.setAll(Cell::undef(nullptr, /*diagnosed=*/report));
  }

  void transfer(Block &block, State &state, bool report) {
    for (Operation &op : block)
      transferOp(&op, state, report);
  }
};

} // namespace

namespace xilinx::aievec {

static bool isAIEVecFlatOp(Operation *op) {
  return isa<AIE4StageOp, AIE4StageStreamOp, AIE4CommitOp, AIE4MmacActiveOp>(
      op);
}

LogicalResult checkAIE4FlatStaging(Operation *scope, bool strict) {
  ProvenanceChecker checker(strict);
  checker.checkScope(scope);
  return failure(checker.hadError());
}

namespace {
struct AIEVecAIE4CheckStagingPass
    : xilinx::impl::AIEVecAIE4CheckStagingBase<AIEVecAIE4CheckStagingPass> {
  using AIEVecAIE4CheckStagingBase::AIEVecAIE4CheckStagingBase;

  void runOnOperation() override {
    // Per execution scope, the first flat matrix-state op, AIEVec or raw
    // (XLLVM or an intrinsic call), and the first raw one, in walk order.
    llvm::MapVector<Operation *, Operation *> stateScopes, rawScopes;
    getOperation()->walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (!isAIE4FlatMatrixStateOp(op))
        return;
      Operation *scope = getAIE4ExecutionScope(op);
      stateScopes.insert({scope, op});
      if (!isAIEVecFlatOp(op))
        rawScopes.insert({scope, op});
    });
    bool failed = false;

    auto report = [&](Operation *op, Operation *flat, StringRef msg) {
      InFlightDiagnostic d = strict ? op->emitError() : op->emitWarning();
      d << msg;
      d.attachNote(flat->getLoc()) << "flat matrix-state operation here";
      failed |= strict;
    };
    // Per scope, a call to a function that holds flat matrix state.
    DenseMap<Operation *, Operation *> stateCalls;
    auto stateCall = [&](Operation *scope) -> Operation * {
      if (!scope)
        return nullptr;
      auto [it, inserted] = stateCalls.try_emplace(scope, nullptr);
      if (inserted)
        it->second = findAIE4FlatMatrixStateCall(scope);
      return it->second;
    };
    auto reportCall = [&](Operation *op, Operation *call) {
      InFlightDiagnostic d = strict ? op->emitError() : op->emitWarning();
      d << "'" << op->getName().getStringRef()
        << "' must not share an execution scope with a call to a function "
           "that uses flat matrix state; its tile could replace the one that "
           "function leaves committed";
      d.attachNote(call->getLoc()) << "call here";
      failed |= strict;
    };
    getOperation()->walk([&](Operation *op) {
      if (!isa<AIE4MatMulOp, AIE4MatrixRegionOp>(op))
        return;
      Operation *scope = getAIE4ExecutionScope(op);
      if (isa<AIE4MatMulOp>(op) ? !stateScopes.contains(scope)
                                : !rawScopes.contains(scope))
        if (Operation *call = stateCall(scope))
          return reportCall(op, call);
      if (isa<AIE4MatMulOp>(op)) {
        auto it = stateScopes.find(scope);
        if (it != stateScopes.end())
          report(op, it->second,
                 "'aievec.aie4.matmul' must not share an execution scope "
                 "with flat matrix-state operations; a moved matmul could "
                 "replace a primed or committed tile. Use "
                 "'aievec.aie4.matrix_region' here");
      } else if (isa<AIE4MatrixRegionOp>(op)) {
        auto it = rawScopes.find(scope);
        if (it != rawScopes.end())
          report(op, it->second,
                 "'aievec.aie4.matrix_region' must not share an execution "
                 "scope with raw staging, commit or MMAC intrinsics, whose "
                 "matrix state is not checked");
      }
    });

    ProvenanceChecker checker(strict);
    llvm::SetVector<Operation *> checked;
    getOperation()->walk([&](Operation *op) {
      if (isAIEVecFlatOp(op))
        if (Operation *scope = getAIE4ExecutionScope(op))
          if (checked.insert(scope))
            checker.checkScope(scope);
    });
    failed |= checker.hadError();

    if (failed)
      signalPassFailure();
  }
};
} // namespace

std::unique_ptr<mlir::Pass> createAIEVecAIE4CheckStagingPass() {
  return std::make_unique<AIEVecAIE4CheckStagingPass>();
}

} // namespace xilinx::aievec
