//===- TransferFlowOpt.cpp - Transfer flow across core locks ----*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// vector::transferOpflowOpt counts only ops that use a buffer as accessing it;
// a core's aie.use_lock uses none, yet a DMA reads or writes the buffers it
// guards there. Here such a lock use accesses them (a read for MM2S, a write
// for S2MM), and a lock used anywhere else accesses every buffer.
//
//===----------------------------------------------------------------------===//

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIEVec/Transforms/Passes.h"
#include "aie/Dialect/AIEX/IR/AIEXDialect.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Utils/MemRefUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Utils/VectorUtils.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

using namespace mlir;
using namespace xilinx;

namespace {

// Which buffers DMAs or other cores access at each of a core's lock ops.
class LockAccesses {
public:
  explicit LockAccesses(Operation *root) {
    // A DMA's descriptors are attributed to their locks only when each of
    // their blocks both acquires and releases one, so that the locks guard
    // that block's buffer alone. An AIE4 chain may acquire on its first
    // descriptor and release on its last; then its locks may guard any of the
    // chain's buffers, and they are left unresolved.
    llvm::SmallPtrSet<Operation *, 16> resolved;
    auto addDma = [&](ArrayRef<Block *> blocks, bool dmaWrites) {
      SmallVector<std::pair<AIE::UseLockOp, Value>> uses;
      bool paired = true;
      for (Block *blk : blocks) {
        Value buffer;
        bool acquires = false, releases = false;
        for (Operation &op : *blk) {
          if (auto bd = dyn_cast<AIE::DMABDOp>(op))
            buffer = bd.getBuffer();
          if (auto use = dyn_cast<AIE::UseLockOp>(op)) {
            (use.release() ? releases : acquires) = true;
            uses.push_back({use, Value()});
          }
        }
        if (!buffer)
          continue;
        paired &= acquires && releases;
        for (auto &[use, buf] : uses)
          if (!buf && use->getBlock() == blk)
            buf = buffer;
      }
      if (!paired)
        return;
      for (auto [use, buffer] : uses) {
        if (!buffer)
          continue;
        byLock[use.getLock()].push_back({buffer, dmaWrites});
        resolved.insert(use);
      }
    };
    root->walk([&](AIE::DMAStartOp start) {
      SmallVector<Block *> blocks;
      llvm::SmallPtrSet<Block *, 8> seen;
      for (Block *blk = start.getDest(); blk && seen.insert(blk).second;) {
        blocks.push_back(blk);
        Block *next = nullptr;
        for (Operation &op : *blk)
          if (auto nb = dyn_cast<AIE::NextBDOp>(op))
            next = nb.getDest();
        blk = next;
      }
      addDma(blocks, start.getChannelDir() == AIE::DMAChannelDir::S2MM);
    });
    root->walk([&](AIE::DMAOp dma) {
      SmallVector<Block *> blocks;
      for (Region &bd : dma.getBds())
        for (Block &blk : bd)
          blocks.push_back(&blk);
      addDma(blocks, dma.getChannelDir() == AIE::DMAChannelDir::S2MM);
    });
    root->walk([&](AIEX::DMAConfigureTaskOp task) {
      SmallVector<Block *> blocks;
      for (Block &blk : task.getBody())
        blocks.push_back(&blk);
      addDma(blocks, task.getDirection() == AIE::DMAChannelDir::S2MM);
    });
    // Any other use of a lock -- by another core, by an unresolved
    // descriptor, at run time, in a function a core calls -- may guard any
    // buffer, as may a lock that is not an aie.lock (a localized lock id).
    root->walk([&](AIE::LockOp lock) {
      llvm::SmallPtrSet<Operation *, 2> cores;
      for (Operation *user : lock->getUsers()) {
        auto use = dyn_cast<AIE::UseLockOp>(user);
        if (use && resolved.contains(use))
          continue;
        if (auto core = use ? use->getParentOfType<AIE::CoreOp>() : nullptr)
          cores.insert(core);
        else
          opaque.insert(lock.getResult());
      }
      if (cores.size() > 1)
        opaque.insert(lock.getResult());
    });
    // Map each lock op that is not a resolved descriptor's to the buffers
    // others access there.
    root->walk([&](AIE::UseLockOp use) {
      if (resolved.contains(use))
        return;
      Value lock = use.getLock();
      if (!use->getParentOfType<AIE::CoreOp>() ||
          !lock.getDefiningOp<AIE::LockOp>() || opaque.contains(lock)) {
        everyBuffer.push_back(use);
        return;
      }
      auto it = byLock.find(lock);
      if (it == byLock.end())
        return;
      for (auto [buffer, dmaWrites] : it->second)
        (dmaWrites ? writes : reads)[buffer].push_back(use);
    });
  }

  // Appends the lock ops at which others read `buffer` to `readers`, and those
  // at which they may write it to `writers`.
  void collect(Value buffer, SmallVectorImpl<Operation *> *readers,
               SmallVectorImpl<Operation *> *writers) const {
    if (readers)
      if (auto it = reads.find(buffer); it != reads.end())
        readers->append(it->second.begin(), it->second.end());
    if (writers) {
      if (auto it = writes.find(buffer); it != writes.end())
        writers->append(it->second.begin(), it->second.end());
      writers->append(everyBuffer.begin(), everyBuffer.end());
    }
  }

private:
  llvm::DenseMap<Value, SmallVector<std::pair<Value, bool>>> byLock;
  llvm::DenseSet<Value> opaque;
  llvm::DenseMap<Value, SmallVector<Operation *>> reads, writes;
  SmallVector<Operation *> everyBuffer;
};

Operation *findAncestorOpInRegion(Region *region, Operation *op) {
  for (; op != nullptr && op->getParentRegion() != region;
       op = op->getParentOp())
    ;
  return op;
}

class TransferOptimization {
public:
  TransferOptimization(RewriterBase &rewriter, Operation *op,
                       const LockAccesses &locks)
      : rewriter(rewriter), dominators(op), postDominators(op), locks(locks) {}
  void deadStoreOp(vector::TransferWriteOp);
  void storeToLoadForwarding(vector::TransferReadOp);
  void removeDeadOp() {
    for (Operation *op : opToErase)
      rewriter.eraseOp(op);
    opToErase.clear();
  }

private:
  RewriterBase &rewriter;
  bool isReachable(Operation *start, Operation *dest);
  DominanceInfo dominators;
  PostDominanceInfo postDominators;
  const LockAccesses &locks;
  std::vector<Operation *> opToErase;
};

} // namespace

bool TransferOptimization::isReachable(Operation *start, Operation *dest) {
  assert(start->getParentRegion() == dest->getParentRegion() &&
         "This function only works for ops i the same region");
  // Simple case where the start op dominate the destination.
  if (dominators.dominates(start, dest))
    return true;
  return start->getBlock()->isReachable(dest->getBlock());
}

void TransferOptimization::deadStoreOp(vector::TransferWriteOp write) {
  llvm::SmallVector<Operation *, 8> blockingAccesses;
  Operation *firstOverwriteCandidate = nullptr;
  Value source = memref::skipViewLikeOps(cast<MemrefValue>(write.getBase()));
  llvm::SmallVector<Operation *, 32> users(source.getUsers().begin(),
                                           source.getUsers().end());
  llvm::SmallDenseSet<Operation *, 32> processed;
  while (!users.empty()) {
    Operation *user = users.pop_back_val();
    // If the user has already been processed skip.
    if (!processed.insert(user).second)
      continue;
    if (auto viewLike = dyn_cast<ViewLikeOpInterface>(user)) {
      Value viewDest = viewLike.getViewDest();
      users.append(viewDest.getUsers().begin(), viewDest.getUsers().end());
      continue;
    }
    if (isMemoryEffectFree(user))
      continue;
    if (user == write.getOperation())
      continue;
    if (auto nextWrite = dyn_cast<vector::TransferWriteOp>(user)) {
      // Check candidate that can override the store.
      bool sameView = memref::isSameViewOrTrivialAlias(
          cast<MemrefValue>(nextWrite.getBase()),
          cast<MemrefValue>(write.getBase()));
      bool sameValue = checkSameValueWAW(nextWrite, write);
      bool postDominates = postDominators.postDominates(nextWrite, write);
      if (sameView && sameValue && postDominates) {
        if (firstOverwriteCandidate == nullptr ||
            postDominators.postDominates(firstOverwriteCandidate, nextWrite)) {
          firstOverwriteCandidate = nextWrite;
        } else {
          assert(
              postDominators.postDominates(nextWrite, firstOverwriteCandidate));
        }
        continue;
      }
    }
    if (auto transferOp = dyn_cast<VectorTransferOpInterface>(user)) {
      // Don't need to consider disjoint accesses.
      bool isDisjoint = vector::isDisjointTransferSet(
          cast<VectorTransferOpInterface>(write.getOperation()),
          cast<VectorTransferOpInterface>(transferOp.getOperation()),
          /*testDynamicValueUsingBounds=*/true);
      if (isDisjoint)
        continue;
    }
    blockingAccesses.push_back(user);
  }
  // A DMA reading or writing the buffer at a lock op keeps the store alive.
  locks.collect(source, &blockingAccesses, &blockingAccesses);

  if (firstOverwriteCandidate == nullptr)
    return;

  Region *topRegion = firstOverwriteCandidate->getParentRegion();
  Operation *writeAncestor = findAncestorOpInRegion(topRegion, write);
  assert(writeAncestor &&
         "write op should be recursively part of the top region");

  for (Operation *access : blockingAccesses) {
    Operation *accessAncestor = findAncestorOpInRegion(topRegion, access);
    // TODO: if the access and write have the same ancestor we could recurse in
    // the region to know if the access is reachable with more precision.
    if (accessAncestor == nullptr)
      continue;
    if (!isReachable(writeAncestor, accessAncestor))
      continue;
    if (!dominators.dominates(firstOverwriteCandidate, accessAncestor))
      return;
  }
  opToErase.push_back(write.getOperation());
}

/// A transfer_write candidate to storeToLoad forwarding must:
/// 1. Access the same memref with the same indices and vector type as the
/// transfer_read.
/// 2. Dominate the transfer_read operation.
/// If several candidates are available, one must be dominated by all the others
/// since they are all dominating the same transfer_read. We only consider the
/// transfer_write dominated by all the other candidates as this will be the
/// last transfer_write executed before the transfer_read.
/// If we found such a candidate we can do the forwarding if all the other
/// potentially aliasing ops that may reach the transfer_read are post-dominated
/// by the transfer_write.
void TransferOptimization::storeToLoadForwarding(vector::TransferReadOp read) {
  if (read.hasOutOfBoundsDim())
    return;
  SmallVector<Operation *, 8> blockingWrites;
  vector::TransferWriteOp lastwrite = nullptr;
  Value source = memref::skipViewLikeOps(cast<MemrefValue>(read.getBase()));
  llvm::SmallVector<Operation *, 32> users(source.getUsers().begin(),
                                           source.getUsers().end());
  llvm::SmallDenseSet<Operation *, 32> processed;
  while (!users.empty()) {
    Operation *user = users.pop_back_val();
    // If the user has already been processed skip.
    if (!processed.insert(user).second)
      continue;
    if (auto viewLike = dyn_cast<ViewLikeOpInterface>(user)) {
      Value viewDest = viewLike.getViewDest();
      users.append(viewDest.getUsers().begin(), viewDest.getUsers().end());
      continue;
    }
    if (isMemoryEffectFree(user) || isa<vector::TransferReadOp>(user))
      continue;
    if (auto write = dyn_cast<vector::TransferWriteOp>(user)) {
      // If there is a write, but we can prove that it is disjoint we can ignore
      // the write.
      bool isDisjoint = vector::isDisjointTransferSet(
          cast<VectorTransferOpInterface>(write.getOperation()),
          cast<VectorTransferOpInterface>(read.getOperation()),
          /*testDynamicValueUsingBounds=*/true);
      if (isDisjoint)
        continue;

      bool sameView =
          memref::isSameViewOrTrivialAlias(cast<MemrefValue>(read.getBase()),
                                           cast<MemrefValue>(write.getBase()));
      bool dominates = dominators.dominates(write, read);
      bool sameValue = checkSameValueRAW(write, read);
      if (sameView && dominates && sameValue) {
        if (lastwrite == nullptr || dominators.dominates(lastwrite, write)) {
          lastwrite = write;
        } else {
          assert(dominators.dominates(write, lastwrite));
        }
        continue;
      }
    }
    blockingWrites.push_back(user);
  }
  // A DMA writing the buffer at a lock op blocks forwarding; one that only
  // reads it does not.
  locks.collect(source, nullptr, &blockingWrites);

  if (lastwrite == nullptr)
    return;

  Region *topRegion = lastwrite->getParentRegion();
  Operation *readAncestor = findAncestorOpInRegion(topRegion, read);
  assert(readAncestor &&
         "read op should be recursively part of the top region");

  for (Operation *write : blockingWrites) {
    Operation *writeAncestor = findAncestorOpInRegion(topRegion, write);
    // TODO: if the store and read have the same ancestor we could recurse in
    // the region to know if the read is reachable with more precision.
    if (writeAncestor == nullptr)
      continue;
    if (!isReachable(writeAncestor, readAncestor))
      continue;
    if (!postDominators.postDominates(lastwrite, write))
      return;
  }

  read.replaceAllUsesWith(lastwrite.getVector());
  opToErase.push_back(read.getOperation());
}

void xilinx::aievec::transferFlowOptAcrossLocks(RewriterBase &rewriter,
                                                Operation *rootOp) {
  LockAccesses locks(rootOp);
  TransferOptimization opt(rewriter, rootOp, locks);
  // Run store to load forwarding first since it can expose more dead store
  // opportunity.
  rootOp->walk([&](vector::TransferReadOp read) {
    if (isa<MemRefType>(read.getShapedType()))
      opt.storeToLoadForwarding(read);
  });
  opt.removeDeadOp();
  rootOp->walk([&](vector::TransferWriteOp write) {
    if (isa<MemRefType>(write.getShapedType()))
      opt.deadStoreOp(write);
  });
  opt.removeDeadOp();
}
