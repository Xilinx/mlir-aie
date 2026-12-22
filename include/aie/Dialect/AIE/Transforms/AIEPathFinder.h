//===- AIEPathFinder.h ------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2021-2022 Xilinx, Inc.
// Copyright (C) 2022-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef AIE_PATHFINDER_H
#define AIE_PATHFINDER_H

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIE/IR/AIETargetModel.h"
#include "aie/Dialect/AIE/Transforms/AIERoutingDiagnostics.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/BitmaskEnum.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/IntEqClasses.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"

#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace xilinx::AIE {

// A shim's DMA, NOC and PLIO ports reach its switchbox through the shim mux,
// on the South channel these return for a port that sends or receives.
int shimMuxChannelFrom(Port src);
int shimMuxChannelTo(Port dst);

// The connections from the source ports to the destination ports of a
// switchbox's crossbar, if `isCrossbar`, or of the wires from one switchbox to
// the one at `dstCoords`; on a tile with two stream switches, the width bridges
// between them are wires from the tile to itself.
struct SwitchboxConnect {
  // A connection from a source port to a destination port.
  struct Cell {
    bool available = false;
    // weight of Dijkstra's shortest path
    double demand = 0;
    // iterations the connection was over capacity
    int overCapacity = 0;
    // circuit streams using the connection
    int usedCapacity = 0;
    // packet streams using the connection
    int packetFlowCount = 0;
    // only packet streams of this group may share the connection
    int packetGroupId = -1;
    // packet ids routed through the connection (and its crossbar row and
    // column), by the flow routing each; it may be shared only among distinct
    // ids.
    llvm::SmallDenseMap<int, int, 2> packetIds;
    // whether a prioritized flow uses the connection
    bool isPriority = false;
    // added to the demand, so routes keep off the connection where they can
    double avoidance = 0;
  };

  SwitchboxConnect() = default;
  SwitchboxConnect(TileID coords) : srcCoords(coords), dstCoords(coords) {}
  SwitchboxConnect(TileID srcCoords, TileID dstCoords)
      : srcCoords(srcCoords), dstCoords(dstCoords) {}

  TileID srcCoords, dstCoords;
  bool isCrossbar = true;
  // Set on the width bridges described above.
  bool changesWidth = false;
  std::vector<Port> srcPorts;
  std::vector<Port> dstPorts;
  // The connection from srcPorts[i] to dstPorts[j] is cells[i * dstPorts.size()
  // + j].
  std::vector<Cell> cells;
  // Units of dst ports tied to one arbiter (see planArbiters in
  // AIECreatePathFindFlows.cpp); a unit's leader lists the packet flows
  // (indices into the router's flows) leaving by any of its ports
  llvm::IntEqClasses dstUnits;
  std::vector<llvm::SmallVector<int, 2>> unitPacketFlows;
  // source ports the design already gives packet rules, which circuit streams
  // cannot enter
  llvm::BitVector packetOnlySrc;
  // dst ports packet streams may no longer take
  llvm::BitVector circuitOnlyDst;
  // TileControl dst ports the control packet overlay drives, which packet
  // streams may join and circuit streams cannot take
  llvm::BitVector packetJoinDst;

  Cell &at(size_t i, size_t j) { return cells[i * dstPorts.size() + j]; }
  const Cell &at(size_t i, size_t j) const {
    return cells[i * dstPorts.size() + j];
  }

  // The index of `p` in srcPorts or dstPorts, or -1.
  int srcIndex(Port p) const { return indexIn(srcPorts, p); }
  int dstIndex(Port p) const { return indexIn(dstPorts, p); }

  // Size the cells and the per-port state to srcPorts and dstPorts.
  void resize() {
    cells.assign(srcPorts.size() * dstPorts.size(), Cell());
    packetOnlySrc = llvm::BitVector(srcPorts.size());
    circuitOnlyDst = llvm::BitVector(dstPorts.size());
    packetJoinDst = llvm::BitVector(dstPorts.size());
    unitPacketFlows.resize(dstPorts.size());
    resetUnits();
  }

  void resetUnits() {
    dstUnits.clear();
    dstUnits.grow(dstPorts.size());
    for (auto &flows : unitPacketFlows)
      flows.clear();
  }

  llvm::ArrayRef<int> unitFlows(int j) const {
    return unitPacketFlows[dstUnits.findLeader(j)];
  }

  void addToUnit(int j, int flow) {
    auto &flows = unitPacketFlows[dstUnits.findLeader(j)];
    if (!llvm::is_contained(flows, flow))
      flows.push_back(flow);
  }

  void joinUnits(int j, int k) {
    j = dstUnits.findLeader(j);
    k = dstUnits.findLeader(k);
    if (j == k)
      return;
    int leader = dstUnits.join(j, k);
    int other = leader == j ? k : j;
    for (int flow : unitPacketFlows[other])
      addToUnit(leader, flow);
    unitPacketFlows[other].clear();
  }

  // update demand at the beginning of each dijkstraShortestPaths iteration;
  // history (overCapacity) counts `historyScale` times.
  void updateDemand(double historyScale);

  // Bumps the demand of the connection from srcPorts[i] to dstPorts[j] if it
  // is at capacity, all but ruling it out if a prioritized flow uses it, to
  // keep prioritized flows' routes.
  void bumpDemand(size_t i, size_t j);

private:
  static int indexIn(llvm::ArrayRef<Port> ports, Port p) {
    const Port *it = llvm::find(ports, p);
    return it == ports.end() ? -1 : it - ports.begin();
  }
};

struct PathEndPoint {
  PathEndPoint() = default;
  PathEndPoint(TileID coords, Port port) : coords(coords), port(port) {}

  TileID coords;
  Port port;

  friend llvm::raw_ostream &operator<<(llvm::raw_ostream &os,
                                       const PathEndPoint &s) {
    return os << describeTilePort(s.coords, s.port);
  }

  bool operator<(const PathEndPoint &rhs) const {
    return std::tie(coords, port) < std::tie(rhs.coords, rhs.port);
  }

  bool operator==(const PathEndPoint &rhs) const {
    return std::tie(coords, port) == std::tie(rhs.coords, rhs.port);
  }
};

struct Flow {
  // -1 for a circuit flow.
  int packetGroupId = -1;
  bool isPriorityFlow = false;
  PathEndPoint src;
  std::vector<PathEndPoint> dsts;
  // packet id carried by this flow (nullopt for circuit flows); a channel may
  // be shared only among distinct ids so same-id flows never merge then fan
  // out.
  std::optional<int> packetId;
};

// A SwitchSetting defines the required settings for a Switchbox for a flow
// SwitchSetting.srcs is the fanin
// SwitchSetting.dsts is the fanout
struct SwitchSetting {
  SwitchSetting() = default;
  SwitchSetting(std::vector<Port> srcs) : srcs(std::move(srcs)) {}
  SwitchSetting(std::vector<Port> srcs, std::vector<Port> dsts)
      : srcs(std::move(srcs)), dsts(std::move(dsts)) {}

  std::vector<Port> srcs;
  std::vector<Port> dsts;

  friend llvm::raw_ostream &operator<<(llvm::raw_ostream &os,
                                       const SwitchSetting &s) {
    os << "{";
    llvm::interleaveComma(llvm::map_range(s.srcs, describePort), os);
    os << "} -> {";
    llvm::interleaveComma(llvm::map_range(s.dsts, describePort), os);
    return os << "}";
  }

  bool operator<(const SwitchSetting &rhs) const { return srcs < rhs.srcs; }
};

using SwitchSettings = std::map<TileID, SwitchSetting>;

inline llvm::raw_ostream &operator<<(llvm::raw_ostream &os,
                                     const SwitchSettings &ss) {
  os << "\tSwitchSettings: ";
  for (const auto &[coords, setting] : ss)
    os << coords << ": " << setting << " | ";
  return os << "\n";
}

// Whether the connection out of `out` at `tile` leads, through `settings`, to
// `finalPort` at `finalTile`.
bool findPathToDest(const SwitchSettings &settings, TileID tile, Port out,
                    TileID finalTile, Port finalPort);

// A hop of a packet flow's tree, from one port to the next; `joined` when the
// flow takes it by joining another flow's tree, `isCrossbar` when it crosses a
// switchbox rather than a wire.
struct TreeHop {
  PathEndPoint from, to;
  bool joined;
  bool isCrossbar;

  bool operator==(const TreeHop &rhs) const {
    return from == rhs.from && to == rhs.to && joined == rhs.joined &&
           isCrossbar == rhs.isCrossbar;
  }
};
using PacketTrees = std::map<PathEndPoint, std::vector<TreeHop>>;

// Whether packet flows from the two sources, with ids among the two sets, can
// deadlock if they share an arbiter; see StreamConflicts::conflict.
using PacketConflict =
    std::function<bool(const PathEndPoint &, const std::set<int> &,
                       const PathEndPoint &, const std::set<int> &)>;

// Described packet streams, and why the first two conflict.
struct PacketsApart {
  std::vector<std::string> flows;
  std::string why;
};
// The most pairwise-conflicting packet streams found crossing from the tiles
// `low` holds to the others if `up` (else back), searching no further than
// `limit` + 1; see Pathfinder::cutOverflow.
using PacketsApartAcross = std::function<PacketsApart(
    llvm::function_ref<bool(TileID)> low, bool up, size_t limit)>;

// Packets `src` sends with ids `a` and `b` share a master port they leave
// tile `at` by, which puts them on one arbiter. If `apart` is set, the
// packets with id `b` for that destination on the tile reach it by a slave
// port of their own instead.
struct TreeSplit {
  PathEndPoint src;
  TileID at;
  int a, b;
  std::optional<PathEndPoint> apart;

  bool operator<(const TreeSplit &rhs) const {
    return std::tie(src, at, a, b, apart) <
           std::tie(rhs.src, rhs.at, rhs.a, rhs.b, rhs.apart);
  }
};

// What makes a routing unusable: switchbox connections to move, and where a
// source's tree has to branch, and crowded tiles (see Pathfinder::relax).
struct RoutingFaults {
  std::vector<std::pair<TileID, Connect>> connections;
  std::vector<TreeSplit> splits;
  std::vector<TileID> crowded;
  // Sources whose packet flows the routing put on one arbiter or link in a
  // hold cycle, to keep apart like conflicting ones from then on.
  std::vector<std::pair<PathEndPoint, PathEndPoint>> apart;
  // Sources whose packet flows wait on each other at receivers they share
  // in a hold cycle, so their trees should meet: each routes the ids the
  // other does not send as a part of their own from then on.
  std::vector<std::pair<PathEndPoint, PathEndPoint>> together;
  // Sources whose tree waits on an arbiter it holds itself; they stop
  // trunking (see RouteState::trunked).
  std::vector<PathEndPoint> untrunk;
  // Whether every rejected connection would change a pinned master set.
  bool onlyPriorityMasters = false;
};

// A routing findPaths found.
struct Routing {
  // The switch settings of each source's flows.
  std::map<PathEndPoint, SwitchSettings> settings;
  // The packet flows' trees, by source.
  PacketTrees packetTrees;
  // The switch settings of the packets a source sends with an id, where they
  // are routed apart from the others the source sends.
  std::map<std::pair<PathEndPoint, int>, SwitchSettings> idSettings;

  // `id`'s own settings where the router routed it apart, else `src`'s.
  const SwitchSettings &settingsOf(const PathEndPoint &src,
                                   std::optional<int> id = std::nullopt) const;
};

// How the router's message starts when the flows do not fit the links.
inline constexpr llvm::StringLiteral kNoLegalRouting =
    "Unable to find a legal routing";

// Why no legal routing was found, reported at `loc`, or the device if unset,
// with `reason` if the router can say. A routing check's failure also names
// the faults the router has to move.
class RoutingFailure : public llvm::ErrorInfo<RoutingFailure> {
public:
  static char ID;

  explicit RoutingFailure(std::string reason, RoutingFaults faults = {},
                          std::optional<mlir::Location> loc = std::nullopt)
      : reason(std::move(reason)), faults(std::move(faults)), loc(loc) {}

  void log(llvm::raw_ostream &os) const override;
  std::error_code convertToErrorCode() const override {
    return llvm::inconvertibleErrorCode();
  }

  // Another failure of this error's own dynamic type, naming `reason`,
  // `faults` and `loc`: how the replay ladder reconstructs a kept attempt's
  // failure from its stored fields without a classID switch at each site
  // that needs one.
  virtual std::unique_ptr<RoutingFailure>
  clone(std::string reason, RoutingFaults faults,
        std::optional<mlir::Location> loc) const {
    return std::make_unique<RoutingFailure>(std::move(reason),
                                            std::move(faults), loc);
  }

  std::string reason;
  RoutingFaults faults;
  std::optional<mlir::Location> loc;
};

// A routing that can deadlock only where allow-deadlock-prone lets it: usable,
// though the router would rather move the faults it names.
class DeadlockProneRouting
    : public llvm::ErrorInfo<DeadlockProneRouting, RoutingFailure> {
public:
  static char ID;
  using ErrorInfo::ErrorInfo;
  std::unique_ptr<RoutingFailure>
  clone(std::string reason, RoutingFaults faults,
        std::optional<mlir::Location> loc) const override {
    return std::make_unique<DeadlockProneRouting>(std::move(reason),
                                                  std::move(faults), loc);
  }
};

// No legal routing around the routes prioritized flows keep, which the reason
// already blames.
class PinnedRoutingFailure
    : public llvm::ErrorInfo<PinnedRoutingFailure, RoutingFailure> {
public:
  static char ID;
  using ErrorInfo::ErrorInfo;
  std::unique_ptr<RoutingFailure>
  clone(std::string reason, RoutingFaults faults,
        std::optional<mlir::Location> loc) const override {
    return std::make_unique<PinnedRoutingFailure>(std::move(reason),
                                                  std::move(faults), loc);
  }
};

// Checks a routing that fits the fabric: a RoutingFailure if it is unusable,
// success if it is accepted.
using RoutingCheck = std::function<llvm::Error(const Routing &)>;

// What packet flows are routed under.
struct PacketConstraints {
  // Routings the check rejects count as illegal; the connections it names
  // are penalized like overused channels so later iterations avoid them, and
  // the trees it splits branch where it says from then on. A routing it
  // rejects as a DeadlockProneRouting is kept, and found if no better one is
  // soon.
  RoutingCheck check;
  // Packet flows that conflict are steered off each other's master ports; see
  // edgeWeight.
  PacketConflict conflict;
  PacketsApartAcross apartAcross;
  // The prioritized packet flows from these sources take these trees
  // instead of being routed.
  PacketTrees pinned;
  // The packet ids each pinned tree carries. A pinned source's other flows
  // route with the rest of the design, prioritized or not.
  std::map<PathEndPoint, std::set<int>> pinnedIds;
  // Whether prioritized packet flows not pinned route first, keeping
  // other flows off their channels; otherwise they route like the others.
  bool prioritize = true;
};

// The relax settings an attempt reads while it routes (see Pathfinder::relax).
enum class Relax : uint8_t {
  None = 0,
  IdsApart = 1 << 0,
  SplitShared = 1 << 1,
  // Trees that share destinations no longer meet (see TreeBuilder::meet), so
  // what is left of their hazard is a hold cycle through those receivers.
  MeetApart = 1 << 2,
  // A flow meets another id's tree ahead of a same-id partner that has not
  // routed yet (see Pathfinder::meetAhead).
  MeetAheadOfPartners = 1 << 3,
  LLVM_MARK_AS_BITMASK_ENUM(MeetAheadOfPartners)
};
LLVM_ENABLE_BITMASK_ENUMS_IN_NAMESPACE();

// What one attempt of a relax ladder read that a relax step changes, and what
// it found. A later attempt of the ladder that reads the same replays it
// exactly, as routing is deterministic and the ladder's constraints are fixed.
struct PathfinderAttempt {
  std::vector<Flow> flows;
  std::vector<llvm::BitVector> circuitOnly;
  // The settings' values, and which of them the attempt read.
  Relax values = Relax::None, consulted = Relax::None;
  // The routing found, else the failure: a clone of it (so reconstructing a
  // replay's failure needs no classID switch, just prototype->clone()) and
  // its contents.
  std::optional<Routing> routing;
  std::unique_ptr<RoutingFailure> prototype;
  std::string reason;
  RoutingFaults faults;
  std::optional<mlir::Location> loc;
  // What relax reads after the attempt.
  llvm::DenseSet<TileID> crowdedTiles;
  bool packetsFailed = false;
  std::string checkReason;
  // Each iteration's routing, kept under -aie-pathfinder-verify-replays.
  std::vector<llvm::hash_code> trajectory;
};

// The boundary the wires from tile `a` to its neighbour `b` cross: between
// rows (else columns) `below` and the next, upward (else back).
std::tuple<bool, int, bool> boundaryOf(TileID a, TileID b);

// Congestion-negotiated routing: each iteration routes every flow by
// Dijkstra, given each connection's demand, and raises the demand of the
// connections used over capacity, until no connection is.
class Pathfinder {
public:
  void initialize(int maxCol, int maxRow, const AIETargetModel &targetModel);
  // Adds a flow from `src` to `dst`; failures to route it are reported at
  // `loc` when given.
  void addFlow(TileID srcCoords, Port srcPort, TileID dstCoords, Port dstPort,
               std::optional<int> packetId, bool isPriorityFlow,
               std::optional<mlir::Location> loc = std::nullopt);
  void sortFlows();
  // Reserves the connections `switchboxOp` already makes, so routing avoids
  // them. Fails if it makes one the switchbox cannot.
  mlir::LogicalResult addFixedConnection(SwitchboxOp switchboxOp);
  // Keeps routes out of the switchbox at `coords`.
  void excludeTile(TileID coords);
  // Keeps routes off an output port of a switchbox where another is free.
  void avoidPort(TileID coords, Port port);
  // A RoutingFailure if no legal routing is found in `maxIterations`. An
  // attempt that replays one in `attempts` returns what that one found.
  llvm::Expected<Routing> findPaths(int maxIterations);
  // The attempts of the relax ladder being routed, if the caller keeps them;
  // it routes one design under one set of constraints meanwhile.
  std::vector<PathfinderAttempt> *attempts = nullptr;
  void setPacketConstraints(PacketConstraints c) { constraints = std::move(c); }
  // Loosens the packet constraints by one step after findPaths found no
  // routing; false once no step is left or no packet stream took part in the
  // failure. Packet flows start sharing channels only within their
  // destination group. The steps, each skipped if it changes nothing: share
  // channels with any packet flow; cap the fan-out of tiles the routing check
  // found out of packet rules or msels to packetFanoutCap channels per
  // direction; route the second id of an unbranchable split apart, which
  // restarts sharing and caps; then share and cap again; route the ids a
  // source sends that a source it must keep apart from does not as a part of
  // their own, which restarts sharing and caps; then share and cap again;
  // route each other source of a cluster that has to meet first, one per
  // attempt (see rotateLeads); meet ahead of same-id partners; then stop
  // meeting, which runs the steps before rotating again.
  bool relax();

private:
  // A directed edge in the dense routing graph: from some node to node `dst`,
  // realized by cell (i, j) of `sb`. `sb` points into `graph`, so demand reads
  // always see the current iteration's weights.
  struct Edge {
    int dst;
    SwitchboxConnect *sb;
    int i;
    int j;
  };

  // A `Port` is (bundle, channel) with no direction, so one dense node stands
  // for both a switchbox port's input side and its output side. Dijkstra
  // therefore searches over states, not nodes: a state is a node paired with
  // the side of that port the stream is currently on. A stream enters a
  // switchbox on an input port, crosses the crossbar once to an output port,
  // and then rides the wire to the neighbour's input port -- so In only ever
  // takes intra-switchbox edges and Out only ever takes inter-switchbox ones.
  // Without the split, Dijkstra can chain two crossbar hops through one port
  // and turn the stream around inside a switchbox; the settings it emits then
  // dead-end and AIECreatePathFindFlows reports the flow as unroutable.
  enum PortSide : int { In = 0, Out = 1 };
  static int stateId(int nodeId, PortSide side) { return 2 * nodeId + side; }
  static int stateNode(int state) { return state >> 1; }

  // Build the dense integer node numbering and per-node adjacency from `graph`
  // and `flows`. Topology is fixed across congestion iterations, so this runs
  // once. A node's crossbar edges come before its wire edges, each in the order
  // of the PathEndPoints they reach, so Dijkstra breaks ties the same way every
  // run.
  void buildRoutingGraph();

  // The cost of taking `e`, as dijkstraShortestPaths weighs it.
  double edgeWeight(const Edge &e, std::optional<int> packetId,
                    const llvm::BitVector *avoid,
                    const llvm::BitVector *avoidBranch) const;

  // Dijkstra over the dense graph from the states in `seeds`, each starting at
  // its cost in `seedCosts`. Fills `preds` (predecessor state id, or -1) and
  // `predEdge` (the edge taken to reach each state). Reuses the scratch buffers
  // below. Each edge costs its edgeWeight given `packetId`, `avoid` and, from a
  // state in `branchAvoid`, the flows it maps to. States in `stops` are reached
  // but not left, and a crossbar hop is taken only if `mayCross` allows it. The
  // search ends once every state in `targets` is settled; only their `distance`
  // and paths are final then.
  void dijkstraShortestPaths(
      llvm::ArrayRef<int> seeds, llvm::ArrayRef<double> seedCosts,
      std::optional<int> packetId, const llvm::BitVector *avoid = nullptr,
      const llvm::DenseMap<int, llvm::BitVector> *branchAvoid = nullptr,
      const llvm::DenseSet<int> *stops = nullptr,
      llvm::ArrayRef<int> targets = {},
      llvm::function_ref<bool(int, int)> mayCross = nullptr);

  struct RouteState;
  struct TreeBuilder;
  // Route `flow`'s tree around those routed before it this iteration. A
  // RoutingFailure if it reaches no path to a destination.
  llvm::Error routePart(RouteState &st, int flow);
  // findPaths' iterations, once it has set the graph up; each routing's hash
  // goes to `trajectory` if given.
  llvm::Expected<Routing> negotiate(int maxIterations,
                                    std::vector<llvm::hash_code> *trajectory);
  // Steer the next iteration away from what the routing check faulted.
  // Returns the illegal edges the faults count as; `pinnedOnly` counts those
  // of them that are connections only pinned trees take, which no penalty
  // moves.
  int applyRoutingFaults(RouteState &st, const RoutingFaults &faults,
                         int &pinnedOnly);
  // A RoutingFailure saying why the last iteration's routing does not fit.
  llvm::Error explainNoRouting(const RouteState &st) const;
  // A RoutingFailure if the flows crossing some row or column boundary need
  // more channels across it than it has, however they are routed.
  llvm::Error cutOverflow() const;
  bool hasRoom(const SwitchboxConnect &sb) const;
  // The steps of relax.
  bool shareAllChannels();
  bool capCrowdedFanOut();
  bool routeIdsApart();
  bool splitSharedIds();
  bool stopMeeting();
  bool rotateLeads();
  bool meetAhead();

  // Flows to be routed
  std::vector<Flow> flows;
  // The packet ids each source sends each destination.
  std::map<std::pair<PathEndPoint, PathEndPoint>, llvm::SmallVector<int, 2>>
      packetIdsTo;
  // The packet ids each source sends, to any destination.
  std::map<PathEndPoint, std::set<int>> idsBySource() const;
  // The packet ids each source sends in prioritized flows.
  std::map<PathEndPoint, std::set<int>> priorityIds;
  // Where each source's flow to each destination was declared.
  std::map<PathEndPoint, std::map<PathEndPoint, mlir::Location>> flowLocs;
  std::optional<mlir::Location> flowLoc(const PathEndPoint &src,
                                        const PathEndPoint *dst) const;
  // The routing graph, by the tiles a SwitchboxConnect connects and whether it
  // is a crossbar: a tile to itself for its switchbox, or to a neighbour for
  // the wires between them.
  using GraphKey = std::tuple<TileID, TileID, bool>;
  static GraphKey crossbarKey(TileID tile) { return {tile, tile, true}; }
  static GraphKey wireKey(TileID src, TileID dst) { return {src, dst, false}; }
  std::map<GraphKey, SwitchboxConnect> graph;

  // Dense routing graph (built once by buildRoutingGraph()).
  bool graphBuilt = false;
  std::map<PathEndPoint, int> nodeIds;      // PathEndPoint -> dense id
  std::vector<PathEndPoint> nodes;          // dense id -> PathEndPoint
  std::vector<std::vector<Edge>> adjacency; // dense id -> out-edges
  std::vector<size_t> wireEdgesBegin;       // dense id -> first wire edge

  // Dijkstra scratch, indexed by state id (2 * nodes.size()) and reused across
  // calls.
  std::vector<double> distance;
  std::vector<uint64_t> indexInHeap;
  std::vector<int8_t> colors;
  std::vector<int> preds;
  std::vector<Edge> predEdge;

  int getOrAddNodeId(const PathEndPoint &pep);

  PacketConstraints constraints;
  // Why the routing check rejected the last routing it rejected.
  std::string checkReason;
  // Whether packet streams took part in the last failure: the routing check
  // rejected a routing, or packet streams cross a link left overused, or the
  // boundary it crosses.
  bool packetsFailed = true;
  bool shareChannels = false;
  Relax settings = Relax::None;
  // Whether a tree met another in any attempt, so stopping meeting can change
  // anything.
  bool treesMet = false;
  // The device's columns and rows; the graph has tiles one past each.
  int columns = 0, rows = 0;
  size_t relaxStep = 0;
  // The sources that route first among those that have to meet, and how many
  // turns of rotateLeads they have taken.
  std::set<PathEndPoint> leads;
  size_t leadStep = 0;
  llvm::DenseSet<TileID> crowdedTiles, cappedTiles;
  // The relax settings this attempt read; sortFlows and findPaths fold in
  // the others (shareChannels, leads, cappedTiles) before it routes.
  Relax consulted = Relax::None;
  // Whether `setting` is on, noting that this attempt read it.
  bool consult(Relax setting) {
    consulted |= setting;
    return any(settings & setting);
  }
};

// A routing avoids these master ports and, on each slave port, these packet
// ids.
struct AvoidedRouting {
  std::vector<std::pair<TileID, Port>> ports;
  std::map<std::pair<TileID, Port>, std::vector<int>> ids;

  llvm::ArrayRef<int> idsAt(const std::pair<TileID, Port> &slave) const {
    auto it = ids.find(slave);
    return it == ids.end() ? llvm::ArrayRef<int>()
                           : llvm::ArrayRef<int>(it->second);
  }
};

// Routes the flows of a device with a Pathfinder, and finds or creates the
// tiles, switchboxes and shim muxes the routing is lowered onto.
class DynamicTileAnalysis {
public:
  // A RoutingFailure if the flows in `device` have no legal routing.
  // `device` must pass checkCoordinates.
  llvm::Error runAnalysis(DeviceOp &device);

  // Fails, with a diagnostic, if two tiles, switchboxes or shim muxes in
  // `device` sit at the same coordinates.
  static mlir::LogicalResult checkCoordinates(DeviceOp device);

  int getMaxCol() const { return maxCol; }
  int getMaxRow() const { return maxRow; }

  TileOp getTile(mlir::OpBuilder &builder, int col, int row);
  TileOp getTile(mlir::OpBuilder &builder, const TileID &tileId);
  SwitchboxOp getSwitchbox(mlir::OpBuilder &builder, int col, int row);
  ShimMuxOp getShimMux(mlir::OpBuilder &builder, int col);

  // The ops at `tile` the analysis has found or created, or null.
  TileOp lookupTile(TileID tile) const { return coordToTile.lookup(tile); }
  SwitchboxOp lookupSwitchbox(TileID tile) const {
    return coordToSwitchbox.lookup(tile);
  }
  ShimMuxOp lookupShimMux(int col) const {
    return coordToShimMux.lookup({col, 0});
  }

  Pathfinder pathfinder;
  // Ports go to Pathfinder::avoidPort, ids to the packet rule cover.
  AvoidedRouting avoided;
  // The routing runAnalysis found.
  Routing routing;
  // The sources of the circuit flows lowered so far.
  std::set<PathEndPoint> processedFlows;

private:
  // how long until declared unroutable
  static constexpr int maxIterations = 1000;

  int maxCol = 0, maxRow = 0;
  llvm::DenseMap<TileID, TileOp> coordToTile;
  llvm::DenseMap<TileID, SwitchboxOp> coordToSwitchbox;
  llvm::DenseMap<TileID, ShimMuxOp> coordToShimMux;
};

} // namespace xilinx::AIE

#endif
