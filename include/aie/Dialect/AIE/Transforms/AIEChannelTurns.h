//===- AIEChannelTurns.h ----------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef AIE_DIALECT_AIE_TRANSFORMS_AIECHANNELTURNS_H
#define AIE_DIALECT_AIE_TRANSFORMS_AIECHANNELTURNS_H

#include "aie/Dialect/AIE/IR/AIEDialect.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <string>

namespace xilinx::AIE {

/// The order one core moves objects through several pools, read off its
/// program, so that one DMA channel can serve those pools in turn. The core's
/// period is the innermost loop holding every acquire and release on the
/// pools, with the loops of static trip count inside it unrolled and the
/// branches on their counters folded; where a branch depends on that loop's
/// own counter, the next loop out. Its order through them must not depend on
/// data. A loop inside the period whose trip count does depend on data is
/// taken where each of its trips moves whole runs of the period's order, in
/// step with it, and leaves the core holding what it held before, so that
/// any count of trips keeps the order.
class CoreTurns {
public:
  /// Reads the order off the program of the core working through `ends`, all
  /// draining (the channel fills their pools) or all filling (the channel
  /// drains them). Fails, saying why in `reason`, when the order is not
  /// static.
  mlir::LogicalResult read(llvm::ArrayRef<ObjectFifoCoreEndpointOp> ends,
                           std::string &reason);
  /// The same, before split: `names` are objectFIFOs `core` acquires from
  /// (`coreDrains`) or into.
  mlir::LogicalResult read(CoreOp core, llvm::ArrayRef<mlir::StringAttr> names,
                           bool coreDrains, std::string &reason);

  /// Indices into `ends`, one per object the channel moves in a period of the
  /// core's steady state.
  llvm::ArrayRef<unsigned> turns() const { return order; }

  /// The loop `read` took as the core's period, once it found one.
  mlir::Operation *periodLoop() const { return loop; }

  /// Whether the period holds a loop whose trip count depends on data, so
  /// the objects a period moves are not a static count.
  bool tripsVary() const { return !variants.empty(); }

  /// Whether `read` found a steady state in which the period moves none of
  /// the objects: the core keeps what it holds and never takes or hands over
  /// another. `read` fails then, since there are no turns to take.
  bool movesNone() const { return idle; }

  /// The first acquire the period runs, with its branches folded; null when
  /// it runs none.
  mlir::Operation *periodAcquire() const;

  /// Whether a channel moving objects in `turns()` order forever, through
  /// pools of `depths`, never has itself and the core both waiting. Settles
  /// `turns()` on the shortest such order cut from the period's. A core that
  /// ends must move a whole number of that order over its run.
  bool keepsUp(llvm::ArrayRef<int64_t> depths);

  /// Whether a channel moving objects in `order` forever, through pools of
  /// `depths`, never has itself and the core both waiting.
  bool keepsUp(llvm::ArrayRef<unsigned> order,
               llvm::ArrayRef<int64_t> depths) const;

private:
  struct Event {
    unsigned end;
    int64_t count;
    bool acquire;
    mlir::Operation *op;
  };

  /// The objects a channel moves in a period of `events` once the core's
  /// holdings settle, and what the core holds as such a period starts.
  mlir::LogicalResult settle(llvm::ArrayRef<Event> events,
                             llvm::SmallVectorImpl<unsigned> &moved,
                             llvm::SmallVectorImpl<int64_t> &start,
                             std::string &reason) const;
  bool keepsUp(llvm::ArrayRef<unsigned> order, llvm::ArrayRef<int64_t> depths,
               llvm::ArrayRef<Event> events) const;
  mlir::LogicalResult readWholeRun(
      CoreOp core,
      llvm::ArrayRef<std::pair<ObjectFifoReleaseOp, unsigned>> releases,
      std::string &reason);
  bool wholeRunFits(llvm::ArrayRef<int64_t> counts) const;

  llvm::SmallVector<Event> period;
  /// The period with one of its loops whose trip count depends on data run
  /// no times, then twice, for each such loop; `period` runs each once.
  llvm::SmallVector<llvm::SmallVector<Event>> variants;
  llvm::SmallVector<unsigned> order;
  /// With `variants`, the shortest run whose repeats make up `order` and each
  /// variant's order alike.
  llvm::SmallVector<unsigned> unit;
  /// Objects of each end a finite core moves over its whole run; empty when
  /// the run never ends or has no release after its loops.
  llvm::SmallVector<int64_t> wholeRun;
  mlir::Operation *loop = nullptr;
  size_t ends = 0;
  bool coreDrains = true;
  bool idle = false;
};

/// Where one peer of a turn group, the end across the channel from the
/// core, leads: through its pool and the pools past it, one route each, to
/// the core at the far end, or to the shim, or nowhere a walk can follow.
struct TurnFeed {
  enum class Kind { Core, Shim, Lost };
  Kind kind = Kind::Lost;
  /// The peer's pool and its depth, and whether the peer is one of the
  /// segments that split that pool between them, all in the group: those
  /// count as one peer of the far core's.
  const void *pool = nullptr;
  int64_t poolDepth = 0;
  bool segment = false;
  /// Kind::Core: the far core's end, its tile, and the depth of every pool
  /// from the peer to it.
  mlir::Operation *farEnd = nullptr;
  mlir::Value farTile;
  int64_t depth = 0;
  /// Kind::Shim: whether the host moves the peer before it waits on
  /// anything.
  bool hostMovesFirst = true;
};

/// Why the peers `feeds` of a turn group cannot move their objects in
/// `turns`, the order of the core across from them (CoreTurns::turns,
/// indices into `feeds`), or an empty string. The core at the peers' far end
/// must keep up with that order through its pools; `readFarCore` reads its
/// order over the distinct far ends it is given. The allocator's turns and
/// the placer's count of them (planCoreTurns) both ask this.
std::string turnFeedRefusal(
    llvm::ArrayRef<TurnFeed> feeds, llvm::ArrayRef<unsigned> turns,
    llvm::function_ref<mlir::LogicalResult(llvm::ArrayRef<mlir::Operation *>,
                                           CoreTurns &, std::string &)>
        readFarCore);

/// Whether every runtime sequence of `device` moves `fifo` before it waits
/// on anything.
bool hostMovesFirst(DeviceOp device, mlir::StringAttr fifo);

/// A peer's pool, as a chain of turns over it walks it.
struct TurnPool {
  /// The descriptors one pass over the pool takes, walked object by object.
  int64_t descriptors = 0;
  int64_t depth = 0;
  /// Walked whole already: one descriptor a turn, each over its share of
  /// the objects.
  bool contiguous = false;
  /// Whether one descriptor a side may walk it whole
  /// (ObjectFifoPoolOp::canWalkWhole).
  bool walkable = false;
};

/// Why one channel cannot move `turns` (indices into `pools`) within its
/// `bdIds` buffer descriptors, or an empty string. The chain unrolls to
/// whole passes over every pool (turnPasses). Where that is past `bdIds`, or
/// a pool walked whole does not divide among its turns, every pool that may
/// be is walked whole (`walk`); then each pool walked whole must divide
/// among its turns, and the chain fit `bdIds`. Allocation's turns and the
/// placer's count of them both ask this.
std::string turnChainRefusal(llvm::ArrayRef<TurnPool> pools,
                             llvm::ArrayRef<unsigned> turns, int64_t bdIds,
                             llvm::SmallVectorImpl<bool> &walk);

/// Mem tiles with no position yet whose fifos take turns with one another,
/// so they have to be placed on one mem tile.
struct ColocatedPeers {
  llvm::SmallVector<mlir::Operation *> peers;
  /// The fifos taking turns, on one channel of the mem tile as of the core.
  int64_t turned = 0;
};

/// The DMA channels a core spares by moving several objectFIFOs to or from one
/// mem tile in turns on one channel (`planCoreTurns`).
struct CoreTurnPlan {
  int64_t spared = 0;
  llvm::SmallVector<ColocatedPeers> colocated;
  /// Why some of the core's candidates took no turns, if any did not.
  std::string reason;
};

/// How a core needing `need` DMA channels of one direction where its tile
/// has `budget` spares some, as the sequential placer counts them. As
/// allocation's turn sharing does, groups of the fifos that can take turns
/// (ObjectFifoCreateOp::canTakeTurns) join a pair at a time, the first pair
/// in order whose fifos the core's program reads in a static order, one
/// channel keeps up with through their pools (CoreTurns::read,
/// CoreTurns::keepsUp), and whose peers lead where allocation's turns let
/// them (turnFeedRefusal), until the core fits: first groups to one mem
/// tile, then, where `colocate` allows it, groups to mem tiles with no
/// position yet, those mem tiles placed as one.
CoreTurnPlan planCoreTurns(CoreOp core, bool coreDrains, int64_t need,
                           int64_t budget, bool colocate);

} // namespace xilinx::AIE

#endif // AIE_DIALECT_AIE_TRANSFORMS_AIECHANNELTURNS_H
