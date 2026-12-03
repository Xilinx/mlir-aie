//===- AIEChannelTurns.cpp --------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "aie/Dialect/AIE/Transforms/AIEChannelTurns.h"
#include "aie/Dialect/AIE/Transforms/AIEPasses.h"
#include "aie/Dialect/AIEX/AIEUtils.h"
#include "aie/Dialect/AIEX/IR/AIEXDialect.h"

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"

#include <map>
#include <set>

#define DEBUG_TYPE "aie-channel-turns"

using namespace mlir;
using namespace xilinx;
using namespace xilinx::AIE;

namespace {
/// Events past this many in a period are not worth one chain.
constexpr size_t maxPeriodEvents = 4096;
/// Periods simulated before giving up on a steady state.
constexpr int maxPeriods = 256;
} // namespace

LogicalResult CoreTurns::read(ArrayRef<ObjectFifoCoreEndpointOp> ends,
                              std::string &reason) {
  assert(!ends.empty() && "turns between no endpoints");
  ObjectFifoCoreEndpointOp first = ends.front();
  Value tile = first.getTile();
  if (llvm::any_of(ends, [&](ObjectFifoCoreEndpointOp end) {
        return end.drains() != first.drains() || end.getTile() != tile;
      })) {
    reason = "the endpoints are not all one core's, one way";
    return failure();
  }
  CoreOp core;
  for (Operation *user : tile.getUsers())
    if (auto candidate = dyn_cast<CoreOp>(user))
      core = candidate;
  if (!core) {
    reason = "no core works through them";
    return failure();
  }
  SmallVector<StringAttr> names;
  for (ObjectFifoCoreEndpointOp end : ends)
    names.push_back(end.getSymNameAttr());
  return read(core, names, first.drains(), reason);
}

LogicalResult CoreTurns::read(CoreOp core, ArrayRef<StringAttr> names,
                              bool coreDrains, std::string &reason) {
  this->coreDrains = coreDrains;
  ends = names.size();
  loop = nullptr;
  idle = false;
  wholeRun.clear();
  variants.clear();
  unit.clear();
  DenseMap<StringAttr, unsigned> index;
  for (auto [i, name] : llvm::enumerate(names))
    index[name] = i;
  // An objectFIFO's acquires name its port; an endpoint's are one way.
  ObjectFifoPort port =
      coreDrains ? ObjectFifoPort::Consume : ObjectFifoPort::Produce;
  auto endOf = [&](Operation *op) -> std::optional<unsigned> {
    FlatSymbolRefAttr name;
    std::optional<ObjectFifoPort> used;
    if (auto acquire = dyn_cast<ObjectFifoAcquireOp>(op)) {
      name = acquire.getObjFifoNameAttr();
      used = acquire.getPort();
    } else if (auto release = dyn_cast<ObjectFifoReleaseOp>(op)) {
      name = release.getObjFifoNameAttr();
      used = release.getPort();
    }
    if (!name || (used && *used != port))
      return std::nullopt;
    auto it = index.find(name.getAttr());
    if (it == index.end())
      return std::nullopt;
    return it->second;
  };

  // A draining core's release outside every loop, with no acquire after it,
  // only gives objects back; the channel's order counts acquires, so it does
  // not decide the period.
  auto onceAfterLoops = [&](Operation *op) {
    if (!coreDrains || !isa<ObjectFifoReleaseOp>(op) ||
        op->getParentOfType<LoopLikeOpInterface>())
      return false;
    return llvm::none_of(
        llvm::make_range(std::next(op->getIterator()), op->getBlock()->end()),
        [&](Operation &later) {
          return later
              .walk([&](ObjectFifoAcquireOp acquire) {
                return endOf(acquire) ? WalkResult::interrupt()
                                      : WalkResult::advance();
              })
              .wasInterrupted();
        });
  };
  SmallVector<Operation *> uses, tails;
  core.walk([&](Operation *op) {
    if (endOf(op))
      (onceAfterLoops(op) ? tails : uses).push_back(op);
  });
  if (uses.empty()) {
    reason = "the core never acquires them";
    return failure();
  }
  // The period: the innermost loop around every use.
  auto loopsAround = [&](Operation *op) {
    SmallVector<Operation *> loops;
    for (Operation *parent = op->getParentOp(); parent != core;
         parent = parent->getParentOp())
      if (isa<LoopLikeOpInterface>(parent))
        loops.push_back(parent);
    return loops;
  };
  SmallVector<Operation *> candidates;
  for (Operation *candidate : loopsAround(uses.front()))
    if (llvm::all_of(uses, [&](Operation *use) {
          return candidate->isProperAncestor(use);
        }))
      candidates.push_back(candidate);
  if (candidates.empty()) {
    reason = "no loop repeats the core's use of them";
    return failure();
  }

  // The counters of the unrolled loops, so that branches on them fold.
  DenseMap<Value, Attribute> counters;
  std::function<Attribute(Value)> evaluate = [&](Value value) -> Attribute {
    Attribute attr = counters.lookup(value);
    Operation *def = value.getDefiningOp();
    if (attr || !def || matchPattern(value, m_Constant(&attr)))
      return attr;
    if (!isPure(def) || def->getNumResults() != 1)
      return {};
    SmallVector<Attribute> operands;
    for (Value operand : def->getOperands())
      if (!operands.emplace_back(evaluate(operand)))
        return {};
    SmallVector<OpFoldResult> folded;
    if (failed(def->fold(operands, folded)) || folded.size() != 1)
      return {};
    if (auto result = dyn_cast<Attribute>(folded.front()))
      return result;
    return evaluate(cast<Value>(folded.front()));
  };

  // Loops whose trip count depends on data, in the order unroll meets them,
  // with the trips each is given (one where unset), and the events of the
  // first trip of each as unroll took them.
  llvm::SetVector<Operation *> variableLoops;
  DenseMap<Operation *, int64_t> variableTrips;
  SmallVector<std::pair<size_t, size_t>> variableSpans;
  std::function<LogicalResult(Block &)> unroll = [&](Block &block) {
    for (Operation &op : block) {
      if (std::optional<unsigned> end = endOf(&op)) {
        if (auto acquire = dyn_cast<ObjectFifoAcquireOp>(op))
          period.push_back({*end, acquire.acqNumber(), true, &op});
        else
          period.push_back(
              {*end, cast<ObjectFifoReleaseOp>(op).relNumber(), false, &op});
        if (period.size() > maxPeriodEvents) {
          reason = "the core's period uses them too many times";
          return failure();
        }
        continue;
      }
      if (!llvm::any_of(
              uses, [&](Operation *use) { return op.isProperAncestor(use); }))
        continue;
      if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
        if (auto taken =
                dyn_cast_or_null<BoolAttr>(evaluate(ifOp.getCondition()))) {
          for (Block &branch :
               taken.getValue() ? ifOp.getThenRegion() : ifOp.getElseRegion())
            if (failed(unroll(branch)))
              return failure();
          continue;
        }
      }
      auto forOp = dyn_cast<scf::ForOp>(op);
      if (!forOp) {
        reason = "the core uses them under control flow that depends on data";
        return failure();
      }
      std::optional<APInt> trips = forOp.getStaticTripCount();
      if (!trips) {
        variableLoops.insert(forOp);
        int64_t times = variableTrips.lookup_or(forOp, 1);
        for (int64_t trip = 0; trip < times; trip++) {
          size_t first = period.size();
          if (failed(unroll(*forOp.getBody())))
            return failure();
          if (!trip)
            variableSpans.push_back({first, period.size()});
        }
        continue;
      }
      if (trips->getSExtValue() > static_cast<int64_t>(maxPeriodEvents)) {
        reason = "the core's period uses them too many times";
        return failure();
      }
      std::optional<int64_t> lower = getConstantIntValue(forOp.getLowerBound());
      std::optional<int64_t> step = getConstantIntValue(forOp.getStep());
      for (int64_t trip = 0; trip < trips->getSExtValue(); trip++) {
        if (lower && step)
          counters[forOp.getInductionVar()] = IntegerAttr::get(
              forOp.getInductionVar().getType(), *lower + trip * *step);
        if (failed(unroll(*forOp.getBody())))
          return failure();
      }
    }
    return success();
  };
  // The innermost loop whose body unrolls, branches folded, is the period. An
  // scf.while's condition region holds no uses.
  auto unrollPeriod = [&](Operation *candidate) {
    period.clear();
    counters.clear();
    variableSpans.clear();
    return llvm::all_of(cast<LoopLikeOpInterface>(candidate).getLoopRegions(),
                        [&](Region *region) {
                          return llvm::all_of(*region, [&](Block &block) {
                            return succeeded(unroll(block));
                          });
                        });
  };
  for (Operation *candidate : candidates) {
    variableLoops.clear();
    if (unrollPeriod(candidate)) {
      loop = candidate;
      reason.clear();
      break;
    }
  }
  if (!loop)
    return failure();
  LLVM_DEBUG({
    llvm::dbgs() << "period of " << names.size() << " ends in "
                 << loop->getName() << " at " << loop->getLoc() << ": "
                 << period.size() << " events:";
    for (const Event &event : period)
      llvm::dbgs() << " " << (event.acquire ? "a" : "r") << event.end << "x"
                   << event.count;
    llvm::dbgs() << "\n";
  });

  SmallVector<int64_t> start;
  if (failed(settle(period, order, start, reason)))
    return failure();
  if (order.empty()) {
    idle = true;
    reason = "the core's period moves none of their objects";
    return failure();
  }

  if (!variableLoops.empty()) {
    // Each trip of a loop whose count depends on data must leave the core
    // holding what it held, and the order, with that loop run no times or
    // twice, must be whole repeats of the one run its order with one trip
    // repeats: then any count of trips, in any period, keeps the channel's
    // turns in step.
    SmallVector<int64_t> held(start);
    SmallVector<SmallVector<int64_t>> heldBefore;
    for (const Event &event : period) {
      heldBefore.push_back(held);
      int64_t &h = held[event.end];
      h = event.acquire ? std::max(h, event.count) : h - event.count;
    }
    heldBefore.push_back(held);
    if (llvm::any_of(variableSpans, [&](std::pair<size_t, size_t> span) {
          return heldBefore[span.first] != heldBefore[span.second];
        })) {
      reason = "the core holds more or fewer of them after a trip of a loop "
               "whose trip count depends on data";
      return failure();
    }
    auto repeats = [](ArrayRef<unsigned> moved, ArrayRef<unsigned> run) {
      if (moved.size() % run.size())
        return false;
      for (size_t at = 0; at < moved.size(); at += run.size())
        if (moved.slice(at, run.size()) != run)
          return false;
      return true;
    };
    for (size_t length = 1; unit.empty(); length++)
      if (repeats(order, ArrayRef(order).take_front(length)))
        unit.assign(order.begin(), order.begin() + length);
    SmallVector<Event> once = std::move(period);
    for (Operation *variable : variableLoops.takeVector()) {
      for (int64_t times : {0, 2}) {
        variableTrips[variable] = times;
        SmallVector<unsigned> moved;
        SmallVector<int64_t> settled;
        if (!unrollPeriod(loop) ||
            failed(settle(period, moved, settled, reason)))
          return failure();
        if (!repeats(moved, unit)) {
          reason = "the core's order through them changes with the trip count "
                   "of a loop that depends on data";
          return failure();
        }
        variants.push_back(std::move(period));
      }
      variableTrips[variable] = 1;
    }
    period = std::move(once);
  }

  if (tails.empty())
    return success();
  SmallVector<std::pair<ObjectFifoReleaseOp, unsigned>> releases;
  for (Operation *op : llvm::concat<Operation *const>(uses, tails))
    if (auto release = dyn_cast<ObjectFifoReleaseOp>(op))
      if (std::optional<unsigned> end = endOf(op))
        releases.push_back({release, *end});
  return readWholeRun(core, releases, reason);
}

LogicalResult CoreTurns::settle(ArrayRef<Event> events,
                                SmallVectorImpl<unsigned> &moved,
                                SmallVectorImpl<int64_t> &start,
                                std::string &reason) const {
  // Objects the channel moves in a period: those each acquire takes beyond the
  // ones held, where the channel fills; those released, where it drains. The
  // first periods may differ while the core builds up what it holds, so the
  // order is that of the first period starting from a state seen before.
  SmallVector<int64_t> held(ends, 0);
  std::map<SmallVector<int64_t>, int> seen;
  for (int round = 0; round < maxPeriods; round++) {
    moved.clear();
    start.assign(held.begin(), held.end());
    for (const Event &event : events) {
      int64_t &h = held[event.end];
      if (event.acquire) {
        if (coreDrains)
          moved.append(std::max<int64_t>(0, event.count - h), event.end);
        h = std::max(h, event.count);
      } else {
        if (event.count > h) {
          reason = "the core releases objects it does not hold";
          return failure();
        }
        h -= event.count;
        if (!coreDrains)
          moved.append(event.count, event.end);
      }
    }
    if (!seen.emplace(SmallVector<int64_t>(start.begin(), start.end()), round)
             .second)
      return success();
  }
  reason = "the core never settles into a steady order";
  return failure();
}

LogicalResult CoreTurns::readWholeRun(
    CoreOp core, ArrayRef<std::pair<ObjectFifoReleaseOp, unsigned>> releases,
    std::string &reason) {
  // A tail release behind a loop that runs forever is never reached.
  for (Operation *op = loop; op != core; op = op->getParentOp()) {
    auto whileOp = dyn_cast<scf::WhileOp>(op);
    if (whileOp && isForeverLoop(whileOp))
      return success();
  }

  SmallVector<int64_t> moved(ends, 0);
  for (auto [release, end] : releases) {
    int64_t runs = release.relNumber();
    for (Operation *parent = release->getParentOp(); parent != core;
         parent = parent->getParentOp()) {
      auto forOp = dyn_cast<scf::ForOp>(parent);
      std::optional<APInt> trips =
          forOp ? forOp.getStaticTripCount() : std::nullopt;
      if (!trips || llvm::MulOverflow(runs, trips->getSExtValue(), runs)) {
        reason = "the core's whole run does not move a static count of them";
        return failure();
      }
    }
    moved[end] += runs;
  }
  wholeRun = std::move(moved);
  return success();
}

bool CoreTurns::wholeRunFits(ArrayRef<int64_t> counts) const {
  // The channel keeps taking its turns from one run of the core to the next,
  // so a finite core must move each pool's objects a whole number of turns'
  // worth over its run; otherwise a later run starts out of step with the
  // turns, and the channel can wait on a full pool while the core waits on
  // another.
  if (wholeRun.empty())
    return true;
  std::optional<int64_t> whole;
  for (size_t i = 0; i < ends; i++) {
    if (!counts[i]) {
      if (wholeRun[i])
        return false;
      continue;
    }
    if (wholeRun[i] % counts[i] || (whole && *whole != wholeRun[i] / counts[i]))
      return false;
    whole = wholeRun[i] / counts[i];
  }
  return true;
}

bool CoreTurns::keepsUp(ArrayRef<int64_t> depths) {
  assert(depths.size() == ends && "one depth per endpoint");
  // A loop whose trip count depends on data moves whole runs of `unit` in
  // step with the period's start, so the channel repeats that run from there.
  if (!unit.empty()) {
    order = unit;
    SmallVector<int64_t> counts(ends, 0);
    for (unsigned end : order)
      counts[end]++;
    return wholeRunFits(counts) && keepsUp(order, depths);
  }
  // The shortest run of the period's order, in the same proportions, that the
  // channel can repeat, as a loop's steps do; the core's first and last steps
  // may move them in another order, which the pools' depths then absorb.
  SmallVector<int64_t> counts(ends, 0);
  for (unsigned end : order)
    counts[end]++;
  for (size_t length = 1; length < order.size(); length++) {
    if (order.size() % length)
      continue;
    size_t repeats = order.size() / length;
    if (llvm::any_of(counts, [&](int64_t c) { return c % repeats; }))
      continue;
    SmallVector<int64_t> perRun(counts);
    for (int64_t &count : perRun)
      count /= static_cast<int64_t>(repeats);
    if (!wholeRunFits(perRun))
      continue;
    std::set<SmallVector<unsigned>> tried;
    // Counts for the window order[start, start + length), maintained
    // incrementally across start (one element leaves, one enters per step)
    // instead of recomputed from scratch, so the cheap proportionality
    // filter below runs before a window is ever materialized, deduped or
    // simulated, not after.
    SmallVector<int64_t> runCounts(ends, 0);
    for (size_t i = 0; i < length; i++)
      runCounts[order[i]]++;
    for (size_t start = 0; start + length <= order.size(); start++) {
      if (start > 0) {
        runCounts[order[start - 1]]--;
        runCounts[order[start + length - 1]]++;
      }
      bool proportional = true;
      for (size_t i = 0; i < ends; i++)
        proportional &=
            runCounts[i] * static_cast<int64_t>(repeats) == counts[i];
      if (!proportional)
        continue;
      SmallVector<unsigned> run(order.begin() + start,
                                order.begin() + start + length);
      if (!tried.insert(run).second || !keepsUp(run, depths))
        continue;
      order = run;
      return true;
    }
  }
  return wholeRunFits(counts) && keepsUp(order, depths);
}

Operation *CoreTurns::periodAcquire() const {
  for (const Event &event : period)
    if (event.acquire)
      return event.op;
  return nullptr;
}

bool CoreTurns::keepsUp(ArrayRef<unsigned> order,
                        ArrayRef<int64_t> depths) const {
  return keepsUp(order, depths, period) &&
         llvm::all_of(variants, [&](ArrayRef<Event> events) {
           return keepsUp(order, depths, events);
         });
}

bool CoreTurns::keepsUp(ArrayRef<unsigned> order, ArrayRef<int64_t> depths,
                        ArrayRef<Event> events) const {
  // Objects ready for the core (full where it drains, free where it fills)
  // and for the channel (the other kind); the core holds what it acquired.
  SmallVector<int64_t> forCore(ends, 0), forChannel(ends, 0), held(ends, 0);
  for (size_t i = 0; i < ends; i++)
    (coreDrains ? forChannel : forCore)[i] = depths[i];
  size_t turn = 0, event = 0;
  std::map<SmallVector<int64_t>, int> seen;
  for (int round = 0; round < maxPeriods * 4;) {
    bool moved = false;
    while (forChannel[order[turn]] > 0) {
      forChannel[order[turn]]--;
      forCore[order[turn]]++;
      turn = (turn + 1) % order.size();
      moved = true;
    }
    while (true) {
      const Event &e = events[event];
      if (e.acquire) {
        int64_t take = std::max<int64_t>(0, e.count - held[e.end]);
        if (forCore[e.end] < take)
          break;
        forCore[e.end] -= take;
        held[e.end] = std::max(held[e.end], e.count);
      } else {
        held[e.end] -= e.count;
        forChannel[e.end] += e.count;
      }
      moved = true;
      if (++event == events.size()) {
        event = 0;
        round++;
        SmallVector<int64_t> state{static_cast<int64_t>(turn)};
        llvm::append_range(state, forCore);
        llvm::append_range(state, forChannel);
        llvm::append_range(state, held);
        if (!seen.emplace(state, round).second)
          return true;
      }
    }
    if (!moved)
      return false;
  }
  return false;
}

std::string xilinx::AIE::turnFeedRefusal(
    ArrayRef<TurnFeed> feeds, ArrayRef<unsigned> turns,
    function_ref<LogicalResult(ArrayRef<Operation *>, CoreTurns &,
                               std::string &)>
        readFarCore) {
  // A peer reached from the shim waits on the host, so the host must move it
  // before it waits on anything; one whose far core the walk cannot find, or
  // whose far core another peer reached first, refuses the turns. Peers that
  // split one pool between them count as one peer of their far core's.
  SmallVector<Operation *> farEnds;
  SmallVector<int64_t> farDepths;
  SmallVector<unsigned> fed(feeds.size(), ~0u);
  DenseMap<const void *, unsigned> fedByPool;
  bool lost = false, hostWaits = false;
  for (auto [i, feed] : llvm::enumerate(feeds)) {
    if (auto it = fedByPool.find(feed.pool);
        feed.segment && it != fedByPool.end()) {
      fed[i] = it->second;
      continue;
    }
    if (feed.kind == TurnFeed::Kind::Shim)
      hostWaits |= !feed.hostMovesFirst;
    if (feed.kind != TurnFeed::Kind::Core)
      lost |= feed.kind == TurnFeed::Kind::Lost;
    else if (llvm::is_contained(farEnds, feed.farEnd))
      lost = true;
    else {
      fed[i] = farEnds.size();
      if (feed.segment)
        fedByPool[feed.pool] = fed[i];
      farEnds.push_back(feed.farEnd);
      farDepths.push_back(feed.depth);
    }
  }
  if (lost)
    return "a peer's feeding core is not known, or feeds two peers";
  if (hostWaits)
    return "the host waits before it moves a peer fed by the shim";
  // A turn on a segment past every object its pool's segments have reached
  // asks the far core for the next one; the objects the segments hold open at
  // once must fit the pool, and every segment takes one part of each object.
  SmallVector<unsigned> farOrder;
  DenseMap<unsigned, int64_t> asked;
  SmallVector<int64_t> taken(feeds.size(), 0);
  for (unsigned turn : turns) {
    if (fed[turn] == ~0u)
      continue;
    int64_t part = ++taken[turn];
    if (part > asked[fed[turn]]) {
      asked[fed[turn]] = part;
      farOrder.push_back(fed[turn]);
    }
    int64_t fewest = part;
    for (auto [j, other] : llvm::enumerate(feeds))
      if (other.pool == feeds[turn].pool)
        fewest = std::min(fewest, taken[j]);
    if (asked[fed[turn]] - fewest > feeds[turn].poolDepth)
      return "a pool's segments hold more objects open than it has";
  }
  for (auto [i, feed] : llvm::enumerate(feeds))
    for (auto [j, other] : llvm::enumerate(feeds))
      if (other.pool == feed.pool && taken[i] != taken[j])
        return "a pool's segments take different counts of turns";
  if (farEnds.empty())
    return "";
  // One core works through every far end, a tile op or its coordinates.
  auto position = [](Value tile) {
    auto like = cast<TileLike>(tile.getDefiningOp());
    std::optional<int> col = like.tryGetCol(), row = like.tryGetRow();
    Operation *op = col && row ? nullptr : like.getOperation();
    return std::make_tuple(op, col.value_or(0), row.value_or(0));
  };
  std::optional<std::tuple<Operation *, int, int>> farCore;
  for (const TurnFeed &feed : feeds)
    if (feed.kind == TurnFeed::Kind::Core) {
      if (!farCore)
        farCore = position(feed.farTile);
      else if (*farCore != position(feed.farTile))
        return "several cores feed the peers";
    }
  CoreTurns farTurns;
  std::string reason;
  if (failed(readFarCore(farEnds, farTurns, reason)))
    return reason;
  if (!farTurns.keepsUp(farOrder, farDepths))
    return "the core at the peers' far end would stall";
  return "";
}

std::string xilinx::AIE::turnChainRefusal(ArrayRef<TurnPool> pools,
                                          ArrayRef<unsigned> turns,
                                          int64_t bdIds,
                                          SmallVectorImpl<bool> &walk) {
  walk.assign(pools.size(), false);
  auto whole = [&](size_t i) { return pools[i].contiguous || walk[i]; };
  auto passes = [&] {
    SmallVector<std::pair<int64_t, int64_t>> counts;
    for (auto [i, pool] : llvm::enumerate(pools))
      counts.push_back(
          {llvm::count(turns, i), whole(i) ? 0 : pool.descriptors});
    return turnPasses(counts);
  };
  // A pool walked whole takes a descriptor per turn of each unrolled pass,
  // each stepping over the others' objects, which must divide its objects.
  auto divides = [&] {
    int64_t unrolled = passes();
    for (auto [i, pool] : llvm::enumerate(pools))
      if (whole(i) && pool.depth % (llvm::count(turns, i) * unrolled))
        return false;
    return true;
  };
  auto overflows = [&] {
    return passes() * static_cast<int64_t>(turns.size()) > bdIds;
  };
  if (overflows() || !divides())
    for (auto [i, pool] : llvm::enumerate(pools))
      walk[i] = !pool.contiguous && pool.walkable;
  if (!divides())
    return "a contiguous pool's objects do not divide among its turns";
  if (overflows())
    return "unrolled to whole passes over their pools, the turns take more "
           "buffer descriptors than the channel has";
  return "";
}

bool xilinx::AIE::hostMovesFirst(DeviceOp device, StringAttr fifo) {
  SymbolTableCollection symbols;
  for (auto seq : device.getOps<RuntimeSequenceOp>()) {
    auto names = [&](Operation *op) {
      return fifo && AIEX::namesFifo(op, fifo.getValue(), symbols);
    };
    auto waits = [](Operation *op) {
      return isa<AIEX::NpuDmaWaitOp, AIEX::DMAAwaitTaskOp, AIEX::NpuSyncOp,
                 AIEX::NpuMaskPollOp>(op);
    };
    bool waited = false;
    WalkResult walk = seq.walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (waits(op)) {
        waited = true;
        return WalkResult::advance();
      }
      Operation *transfer = op;
      if (auto start = dyn_cast<AIEX::DMAStartTaskOp>(op))
        transfer = start.getTask().getDefiningOp();
      if (!transfer ||
          !isa<AIEX::NpuDmaMemcpyNdOp, AIEX::DMAConfigureTaskForOp,
               AIEX::DMAStartBdChainForOp>(transfer) ||
          isa<AIEX::DMAConfigureTaskForOp>(op) || !names(transfer))
        return WalkResult::advance();
      if (waited)
        return WalkResult::interrupt();
      for (Operation *parent = op->getParentOp(); parent != seq;
           parent = parent->getParentOp())
        if (parent
                ->walk([&](Operation *inner) {
                  return waits(inner) ? WalkResult::interrupt()
                                      : WalkResult::advance();
                })
                .wasInterrupted())
          return WalkResult::interrupt();
      return WalkResult::advance();
    });
    if (walk.wasInterrupted())
      return false;
  }
  return true;
}

CoreTurnPlan xilinx::AIE::planCoreTurns(CoreOp core, bool coreDrains,
                                        int64_t need, int64_t budget,
                                        bool colocate) {
  CoreTurnPlan plan;
  // Each candidate and its peer's mem tile: coordinates where it has them, so
  // that every op naming one mem tile is one peer, else the logical op.
  SmallVector<ObjectFifoCreateOp> candidates;
  DenseMap<Operation *, std::pair<Operation *, std::optional<TileID>>> peerOf;
  for (ObjectFifoCreateOp fifo :
       core->getParentOfType<DeviceOp>().getOps<ObjectFifoCreateOp>()) {
    if (!fifo.canTakeTurns())
      continue;
    Value mine =
        coreDrains ? fifo.getConsumerTiles()[0] : fifo.getProducerTile();
    Value other =
        coreDrains ? fifo.getProducerTile() : fifo.getConsumerTiles()[0];
    auto peer = dyn_cast_or_null<TileLike>(other.getDefiningOp());
    if (mine != core.getTile() || !peer || !peer.isMemTile())
      continue;
    std::optional<int> col = peer.tryGetCol(), row = peer.tryGetRow();
    candidates.push_back(fifo);
    peerOf[fifo] = col && row ? std::make_pair(nullptr, TileID{*col, *row})
                              : std::make_pair(peer.getOperation(),
                                               std::optional<TileID>());
  }
  // A peer, the fifo's end on the mem tile, leads through its link to the one
  // fifo across, and on through mem tiles' links to a core or the shim.
  DeviceOp device = core->getParentOfType<DeviceOp>();
  auto feedOf = [&](ObjectFifoCreateOp fifo,
                    ArrayRef<ObjectFifoCreateOp> group) {
    TurnFeed feed;
    ObjectFifoLinkOp link =
        coreDrains ? fifo.getProducerLink() : fifo.getConsumerLink(0);
    if (!link)
      return feed;
    std::vector<ObjectFifoCreateOp> side =
        coreDrains ? link.getOutputObjectFifos() : link.getInputObjectFifos();
    feed.pool = link.getOperation();
    feed.poolDepth = link.getPoolDepth();
    feed.segment = side.size() > 1 && llvm::all_of(side, [&](auto other) {
                     return llvm::is_contained(group, other);
                   });
    int64_t depth = feed.poolDepth;
    SmallPtrSet<Operation *, 8> seen;
    for (ObjectFifoLinkOp at = link; at && seen.insert(at).second;) {
      std::vector<ObjectFifoCreateOp> across =
          coreDrains ? at.getInputObjectFifos() : at.getOutputObjectFifos();
      if (across.size() != 1 || across.front().packetHeader())
        return feed;
      ObjectFifoCreateOp next = across.front();
      SmallVector<Value> far{next.getProducerTile()};
      if (!coreDrains)
        far.assign(next.getConsumerTiles().begin(),
                   next.getConsumerTiles().end());
      if (llvm::all_of(far, [](Value tile) {
            return cast<TileLike>(tile.getDefiningOp()).isShimTile();
          })) {
        feed.kind = TurnFeed::Kind::Shim;
        feed.hostMovesFirst = hostMovesFirst(device, next.getSymNameAttr());
        return feed;
      }
      if (far.size() != 1)
        return feed;
      if (cast<TileLike>(far.front().getDefiningOp()).isCoreTile()) {
        feed.kind = TurnFeed::Kind::Core;
        feed.farEnd = next;
        feed.farTile = far.front();
        feed.depth = depth + next.dmaDepth(coreDrains ? std::nullopt
                                                      : std::optional(0u));
        return feed;
      }
      at = coreDrains ? next.getProducerLink() : next.getConsumerLink(0);
      if (at)
        depth += at.getPoolDepth();
    }
    return feed;
  };
  // The groups so far, and the descriptors each one's chain takes on the
  // core, by its first fifo.
  SmallVector<SmallVector<ObjectFifoCreateOp>> groups;
  DenseMap<Operation *, int64_t> chainOf;
  int64_t joinedChain = 0;
  auto takeTurns = [&](ArrayRef<ObjectFifoCreateOp> fifos) {
    SmallVector<StringAttr> names;
    SmallVector<int64_t> depths;
    for (ObjectFifoCreateOp fifo : fifos) {
      names.push_back(fifo.getSymNameAttr());
      depths.push_back(fifo.dmaDepth(coreDrains ? std::optional<unsigned>(0)
                                                : std::nullopt));
    }
    CoreTurns turns;
    std::string why;
    if (failed(turns.read(core, names, coreDrains, why))) {
      plan.reason = why;
      return false;
    }
    if (!turns.keepsUp(depths)) {
      plan.reason = "a channel serving them in turns stalls the core at their "
                    "depths";
      return false;
    }
    SmallVector<TurnFeed> feeds;
    for (ObjectFifoCreateOp fifo : fifos)
      feeds.push_back(feedOf(fifo, fifos));
    plan.reason = turnFeedRefusal(
        feeds, turns.turns(),
        [&](ArrayRef<Operation *> farEnds, CoreTurns &farTurns,
            std::string &reason) {
          SmallVector<StringAttr> farNames;
          for (Operation *end : farEnds)
            farNames.push_back(cast<ObjectFifoCreateOp>(end).getSymNameAttr());
          Value tile = llvm::find_if(feeds, [](const TurnFeed &feed) {
                         return feed.kind == TurnFeed::Kind::Core;
                       })->farTile;
          for (CoreOp farCore : device.getOps<CoreOp>())
            if (farCore.getTile() == tile)
              return farTurns.read(farCore, farNames, !coreDrains, reason);
          reason = "the core at the peers' far end has no program";
          return failure();
        });
    if (!plan.reason.empty())
      return false;
    // The peers' pools as the split plans them (plannedDmaEnd), on a mem tile
    // channel's BD ids.
    SmallVector<TurnPool> pools;
    for (ObjectFifoCreateOp fifo : fifos) {
      std::optional<PlannedDmaEnd> end = fifo.plannedDmaEnd(
          coreDrains ? std::nullopt : std::optional<unsigned>(0));
      if (!end) {
        plan.reason = "a peer's pool is not one the split plans";
        return false;
      }
      pools.push_back(
          {end->bds, end->depth, end->contiguousObjects > 0, end->walkable});
    }
    const AIETargetModel &target = device.getTargetModel();
    int64_t bdIds = 0;
    for (int row = 0; row < target.rows() && !bdIds; ++row)
      if (target.isMemTile(0, row))
        bdIds = target.getNumBDsForChannel(0, row, 0);
    SmallVector<bool> walk;
    plan.reason = turnChainRefusal(pools, turns.turns(), bdIds, walk);
    if (!plan.reason.empty())
      return false;
    // The core's own ends chain the same turns over their pools, on the BD
    // ids its channels share less those its other DMA ends take.
    SmallVector<TurnPool> own;
    for (ObjectFifoCreateOp fifo : fifos) {
      std::optional<PlannedDmaEnd> end = fifo.plannedDmaEnd(
          coreDrains ? std::optional<unsigned>(0) : std::nullopt);
      if (!end) {
        plan.reason = "a core end's pool is not one the split plans";
        return false;
      }
      own.push_back({end->bds, end->depth, end->contiguousObjects > 0, false});
    }
    int64_t coreIds = target.getNumBDs(AIETileType::CoreTile);
    for (ArrayRef<ObjectFifoCreateOp> group : groups)
      if (group.size() > 1 && !llvm::is_contained(fifos, group.front()))
        coreIds -= chainOf.lookup(group.front());
    for (ObjectFifoCreateOp other : device.getOps<ObjectFifoCreateOp>()) {
      if (llvm::is_contained(fifos, other) ||
          llvm::any_of(groups, [&](ArrayRef<ObjectFifoCreateOp> group) {
            return group.size() > 1 && llvm::is_contained(group, other);
          }))
        continue;
      if (other.getProducerTile() == core.getTile())
        if (std::optional<PlannedDmaEnd> end =
                other.plannedDmaEnd(std::nullopt))
          coreIds -= end->bds;
      for (auto [i, consumer] : llvm::enumerate(other.getConsumerTiles()))
        if (consumer == core.getTile())
          if (std::optional<PlannedDmaEnd> end = other.plannedDmaEnd(i))
            coreIds -= end->bds;
    }
    plan.reason = turnChainRefusal(own, turns.turns(), coreIds, walk);
    if (!plan.reason.empty()) {
      plan.reason = "on the core: " + plan.reason;
      return false;
    }
    SmallVector<std::pair<int64_t, int64_t>> counts;
    for (auto [i, pool] : llvm::enumerate(own))
      counts.push_back({llvm::count(turns.turns(), i),
                        pool.contiguous ? 0 : pool.descriptors});
    joinedChain =
        turnPasses(counts) * static_cast<int64_t>(turns.turns().size());
    return true;
  };
  // As allocation's planTurnSharing does, the first pair of groups in order
  // that can take turns joins, one at a time, while the core still needs
  // channels: first groups to one mem tile, then, with `colocate`, groups to
  // mem tiles with no position yet, those mem tiles then placed as one.
  auto join =
      [&](function_ref<bool(ObjectFifoCreateOp, ObjectFifoCreateOp)> mayShare) {
        for (bool joined = true; joined && need - plan.spared > budget;) {
          joined = false;
          for (size_t i = 0; i < groups.size() && !joined; ++i)
            for (size_t j = i + 1; j < groups.size() && !joined; ++j) {
              if (!mayShare(groups[i].front(), groups[j].front()))
                continue;
              SmallVector<ObjectFifoCreateOp> both(groups[i]);
              llvm::append_range(both, groups[j]);
              if (!takeTurns(both))
                continue;
              chainOf[both.front()] = joinedChain;
              groups[i] = std::move(both);
              groups.erase(groups.begin() + j);
              ++plan.spared;
              joined = true;
            }
        }
      };
  auto samePeer = [&](ObjectFifoCreateOp a, ObjectFifoCreateOp b) {
    return peerOf[a] == peerOf[b];
  };
  auto unplaced = [&](ObjectFifoCreateOp a, ObjectFifoCreateOp b) {
    return colocate && !peerOf[a].second && !peerOf[b].second;
  };
  // Grows the groups with candidates `first` joined first, where they can be.
  auto grow = [&](std::optional<std::pair<size_t, size_t>> first) {
    groups.clear();
    chainOf.clear();
    for (ObjectFifoCreateOp fifo : candidates)
      groups.push_back({fifo});
    plan.spared = 0;
    plan.reason.clear();
    if (first) {
      auto [i, j] = *first;
      SmallVector<ObjectFifoCreateOp> both{candidates[i], candidates[j]};
      if (!(samePeer(both[0], both[1]) || unplaced(both[0], both[1])) ||
          !takeTurns(both))
        return;
      chainOf[both.front()] = joinedChain;
      groups[i] = std::move(both);
      groups.erase(groups.begin() + j);
      ++plan.spared;
    }
    join(samePeer);
    join(unplaced);
  };
  grow(std::nullopt);
  // A greedy first pair can leave the rest unable to pair (f with b first,
  // then a and e cannot, where b with a and f with e spare two), so where the
  // core is still short, each other first pair is tried, up to a bound,
  // keeping the groups that spare the most and why they stopped.
  constexpr size_t firstPairs = 32;
  std::string reason = plan.reason;
  SmallVector<SmallVector<ObjectFifoCreateOp>> best = groups;
  int64_t mostSpared = plan.spared;
  size_t tried = 0;
  for (size_t i = 0; i < candidates.size() && need - mostSpared > budget &&
                     tried < firstPairs;
       ++i)
    for (size_t j = i + 1; j < candidates.size() &&
                           need - mostSpared > budget && tried < firstPairs;
         ++j, ++tried) {
      grow(std::make_pair(i, j));
      if (plan.spared > mostSpared) {
        best = groups;
        mostSpared = plan.spared;
        reason = plan.reason;
      }
    }
  groups = std::move(best);
  plan.spared = mostSpared;
  plan.reason = reason;
  for (ArrayRef<ObjectFifoCreateOp> group : groups) {
    ColocatedPeers colocated;
    for (ObjectFifoCreateOp fifo : group)
      if (Operation *peer = peerOf[fifo].first;
          peer && !llvm::is_contained(colocated.peers, peer))
        colocated.peers.push_back(peer);
    if (colocated.peers.size() > 1) {
      colocated.turned = static_cast<int64_t>(group.size());
      plan.colocated.push_back(std::move(colocated));
    }
  }
  return plan;
}
