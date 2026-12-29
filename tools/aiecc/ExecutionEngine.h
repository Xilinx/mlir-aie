//===- ExecutionEngine.h ---------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef AIECC_EXECUTIONENGINE_H
#define AIECC_EXECUTIONENGINE_H

#include "Graph.h"
#include "Utils.h"

#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace xilinx::aiecc {

// This process's resident size and the kernel's high-water mark for it, in
// bytes; 0 where unavailable, which --profile renders as "-".
inline uint64_t processRSSBytes() {
  uint64_t pages = 0, rss = 0;
  // A /proc file reports st_size 0, so it has to be read as a stream.
  if (auto buf = llvm::MemoryBuffer::getFileAsStream("/proc/self/statm")) {
    llvm::StringRef text = (*buf)->getBuffer();
    llvm::StringRef sizeField, rssField;
    std::tie(sizeField, text) = text.split(' ');
    std::tie(rssField, text) = text.split(' ');
    (void)sizeField;
    if (!rssField.getAsInteger(10, pages))
      rss = pages * (uint64_t)llvm::sys::Process::getPageSizeEstimate();
  }
  return rss;
}

inline uint64_t processPeakRSSBytes() {
  if (auto buf = llvm::MemoryBuffer::getFileAsStream("/proc/self/status")) {
    for (llvm::StringRef line : llvm::split((*buf)->getBuffer(), '\n')) {
      if (!line.consume_front("VmHWM:"))
        continue;
      uint64_t kb = 0;
      if (!line.trim().split(' ').first.getAsInteger(10, kb))
        return kb * 1024;
    }
  }
  return 0;
}

inline std::string formatMiB(uint64_t bytes) {
  if (bytes == 0)
    return "-";
  return llvm::formatv("{0:F1}", bytes / (1024.0 * 1024.0)).str();
}

// Backward-reachable set of edges from the requested `outputs`. A `leaves` edge
// is included when reached, but what it reads is not.
inline llvm::DenseSet<EdgeBase *>
reachableEdges(const std::vector<EdgeBase *> &outputs,
               llvm::ArrayRef<EdgeBase *> leaves = {}) {
  llvm::DenseSet<EdgeBase *> reachable;
  std::vector<EdgeBase *> stack(outputs.begin(), outputs.end());
  while (!stack.empty()) {
    EdgeBase *e = stack.back();
    stack.pop_back();
    if (!e || !reachable.insert(e).second)
      continue;
    if (llvm::is_contained(leaves, e))
      continue;
    for (NodeBase *n : e->inputNodes())
      if (n && n->producer)
        stack.push_back(n->producer);
  }
  return reachable;
}

// Resolve an output name to its unique live edge. A few names are shared by two
// edges by design (chess vs. peano "elfs_{0}.elf", per-core vs. unified
// "objects_{0}.o"); exactly one is live in a given build, so disambiguate by
// membership in `live`. Returns the edge, or an Error describing why the name
// is unknown or stays ambiguous.
inline llvm::Expected<EdgeBase *>
resolveLiveEdge(const Graph &g, llvm::StringRef name,
                const llvm::DenseSet<EdgeBase *> &live) {
  auto err = [](llvm::Twine msg) {
    return llvm::createStringError(llvm::inconvertibleErrorCode(), msg);
  };
  llvm::SmallVector<EdgeBase *, 2> matches = g.edgesByName(name);
  if (matches.empty())
    return err(llvm::Twine("unknown output '") + name + "'");
  if (matches.size() == 1)
    return matches.front();
  EdgeBase *chosen = nullptr;
  for (EdgeBase *e : matches) {
    if (!live.count(e))
      continue;
    if (chosen)
      return err(llvm::Twine("ambiguous output '") + name +
                 "' matches multiple live edges");
    chosen = e;
  }
  if (!chosen)
    return err(llvm::Twine("output '") + name + "' is not part of this build");
  return chosen;
}

// Resolve a list of output names (as accepted by --get / --cut) to their live
// edges via resolveLiveEdge. Returns the resolved edges in order, or the first
// name's Error; the caller owns how that error is reported (see aiecc.cpp).
inline llvm::Expected<std::vector<EdgeBase *>>
resolveLiveEdges(const Graph &g, llvm::ArrayRef<std::string> names,
                 const llvm::DenseSet<EdgeBase *> &live) {
  std::vector<EdgeBase *> resolved;
  resolved.reserve(names.size());
  for (llvm::StringRef name : names) {
    llvm::Expected<EdgeBase *> e = resolveLiveEdge(g, name, live);
    if (!e)
      return e.takeError();
    resolved.push_back(*e);
  }
  return resolved;
}

// Emit a GraphViz `dot` description of the sub-graph reachable from the
// requested `outputs` (pipe through `dot`). Each node is a compilation-graph
// edge labeled by its output-name template; an arrow runs from a producing
// edge to each edge that consumes its output. Requested outputs are
// highlighted.
//
// When `cutEdges` is non-empty (the --checkpoint/--get frontier), the graph
// also shows where a checkpoint would cut it.
// `checkEdges` are reachable roots that run without producing user outputs.
inline void writeDotGraph(const Graph &g,
                          const std::vector<EdgeBase *> &outputs,
                          llvm::raw_ostream &os,
                          llvm::ArrayRef<EdgeBase *> cutEdges = {},
                          llvm::ArrayRef<EdgeBase *> checkEdges = {}) {
  std::vector<EdgeBase *> roots = outputs;
  roots.insert(roots.end(), checkEdges.begin(), checkEdges.end());
  llvm::DenseSet<EdgeBase *> reachable = reachableEdges(roots);
  llvm::DenseSet<EdgeBase *> outputSet(outputs.begin(), outputs.end());

  // The checkpoint cut: the frontier edges plus the prefix (everything needed
  // to produce them). An arrow from a prefix edge to a non-prefix consumer
  // crosses the cut.
  llvm::DenseSet<EdgeBase *> cutSet(cutEdges.begin(), cutEdges.end());
  llvm::DenseSet<EdgeBase *> prefix;
  if (!cutEdges.empty())
    prefix = reachableEdges(
        std::vector<EdgeBase *>(cutEdges.begin(), cutEdges.end()));

  // Stable integer ids for the reachable edges (in declaration order).
  llvm::DenseMap<EdgeBase *, unsigned> id;
  unsigned next = 0;
  for (auto &e : g.edges)
    if (reachable.count(e.get()))
      id[e.get()] = next++;

  auto escape = [](llvm::StringRef s) {
    std::string out;
    for (char c : s) {
      if (c == '"' || c == '\\')
        out.push_back('\\');
      out.push_back(c);
    }
    return out;
  };

  os << "digraph aiecc {\n";
  os << "  rankdir=LR;\n";
  os << "  node [shape=box, fontname=\"monospace\"];\n";
  for (auto &e : g.edges) {
    if (!reachable.count(e.get()))
      continue;
    os << "  n" << id[e.get()] << " [label=\"" << escape(e->name) << "\"";
    if (cutSet.count(e.get()))
      os << ", style=filled, fillcolor=\"#8fd694\"";
    else if (prefix.count(e.get()))
      os << ", style=filled, fillcolor=\"#cdeccd\"";
    else if (outputSet.count(e.get()))
      os << ", style=filled, fillcolor=lightblue";
    os << "];\n";
  }
  for (auto &e : g.edges) {
    if (!reachable.count(e.get()))
      continue;
    for (NodeBase *n : e->inputNodes()) {
      if (!n || !n->producer || !reachable.count(n->producer))
        continue;
      os << "  n" << id[n->producer] << " -> n" << id[e.get()];
      // The dependency crosses the checkpoint cut when its producer is in the
      // saved prefix but its consumer is not
      if (!cutEdges.empty() && prefix.count(n->producer) &&
          !prefix.count(e.get()))
        os << " [color=red, style=dashed, penwidth=2, "
              "label=\"cut\", fontcolor=red]";
      os << ";\n";
    }
  }
  os << "}\n";
}

// A checkpoint node to restore in place of executing an edge: the JSON
// descriptor captureNode produced plus the directory its artifacts live in.
struct RestoredNode {
  llvm::json::Value descriptor = nullptr;
  std::string dir;
};

struct Engine {
  struct Options {
    std::string outputDir; // where persisted outputs go
    std::string workDir;   // where intermediates go
    bool verbose = false;
    bool progress = false;
    bool keepIntermediates = false;
    unsigned numThreads = 1; // 0 = auto-detect; 1 = sequential
    bool profile = false; // print a per-edge execution-time summary at the end
    // No edge owns its input: the on-failure reproducer reads intermediates.
    bool keepInputs = false;
    std::string profileJson; // also write the summary here, as JSON
    // aiecc's main() entry; the JSON summary's process_ms counts from it.
    std::chrono::steady_clock::time_point processStart;
    // Leave reporting the failed edge to the caller (reportFailedEdge).
    bool deferFailedEdge = false;
    bool timesEdges() const { return profile || !profileJson.empty(); }
  };

  Options opts;

  // Set to the edge whose execution failed (first failure wins under
  // parallelism); consulted by the caller to dump an on-failure reproducer.
  EdgeBase *failedEdge = nullptr;

  explicit Engine(Options o) : opts(std::move(o)) {}

  static void reportFailedEdge(EdgeBase *edge) {
    llvm::errs() << "aiecc: edge '" << llvm::sys::path::filename(edge->name)
                 << "'";
    if (!edge->failedKey.empty())
      llvm::errs() << " (key '" << edge->failedKey << "')";
    llvm::errs() << " failed\n";
  }

  // Fine-grained (edge, key) task scheduler for the reachable sub-graph.
  //
  // A fan-out edge (Map/BundleForEach) is `prepare()`d to create its per-key
  // output slots and then runs one task per key ("item"); a structural edge
  // (split / join / filter / rekey / ...) runs as a single whole-edge
  // `execute()`. A task becomes runnable as soon as the specific inputs it
  // consumes are ready -- per key for fan-out edges -- so an item's downstream
  // work (e.g. a later stage of that item's pipeline) can begin while other
  // items are still being produced, rather than waiting on a whole-edge
  // barrier.
  //
  // A task is "exclusive" when its edge is not marked threadSafe: such edges
  // may touch shared, non-thread-safe state (today, the shared MLIRContext), so
  // at most one exclusive task runs at a time -- `exclusiveBusy` is that
  // mutual-exclusion slot. threadSafe tasks (context-free external-tool
  // invocations) run in parallel across the whole pool and alongside the one
  // in-flight exclusive task.
  struct Scheduler {
    // Per-edge scheduling state.
    struct EdgeState {
      EdgeBase *edge = nullptr;
      bool fan = false;         // fan-out (Map/BundleForEach) vs structural
      bool threadSafe = false;  // may run concurrently with any other task
      bool opened = false;      // fan: slots created (keys final); else ==done
      bool finished = false;    // all of this edge's work is done
      bool wholeQueued = false; // whole-edge task already enqueued
      unsigned running = 0;     // in-flight tasks of this edge
      bool started = false;
      std::chrono::steady_clock::time_point startTime;
      size_t itemsTotal = 0;
      size_t itemsDone = 0;
      std::vector<uint8_t> itemState; // 0 pending, 1 queued/running, 2 done
      llvm::StringMap<size_t> keyIndex;
      std::vector<NodeBase *> inputs; // edge->inputNodes(), fixed
    };

    // A unit of work: `item < 0` is a whole-edge task, `item >= 0` a per-key
    // item task.
    struct Task {
      unsigned edge;
      int item;
    };

    const Options &opts;
    std::vector<EdgeBase *> edges; // reachable edges, in topological order
    llvm::DenseMap<EdgeBase *, unsigned> edgeIndex;
    const llvm::DenseMap<EdgeBase *, RestoredNode> &satisfied;
    const DeserializeContext &deserCtx; // forwarded to restoreNode on --resume
    std::vector<EdgeState> st;
    // Per-edge cost in finish order. The dRSS column only attributes a memory
    // step to its edge when edges do not overlap (-j1); under -j>1 read the
    // peak column.
    struct EdgeCost {
      std::string name;
      int64_t ms = 0;
      int64_t endMs = 0; // since the scheduler started
      uint64_t rssAfter = 0;
      uint64_t peakAfter = 0;
    };
    std::vector<EdgeCost> edgeTimings;
    std::chrono::steady_clock::time_point schedulerStart =
        std::chrono::steady_clock::now();

    // The edges that read each node.
    llvm::DenseMap<NodeBase *, llvm::SmallVector<unsigned, 2>> consumers;

    std::mutex mtx;
    std::condition_variable cv;
    // Runnable tasks in the order they became runnable, threadSafe and
    // exclusive ones apart so that pickTask takes either kind in O(1).
    struct Queued {
      uint64_t seq;
      Task task;
    };
    std::deque<Queued> readySafe, readyExclusive;
    uint64_t readySeq = 0;
    // Duplicate-output-path guard: each written path and the item key it holds.
    llvm::StringMap<std::string> seenPaths;
    unsigned numEdges = 0;
    unsigned finishedEdges = 0;
    unsigned inFlight = 0;
    bool exclusiveBusy = false; // an exclusive (non-threadSafe) task is running
    bool failed = false;
    bool stalled = false;
    size_t progressPrevLen = 0;
    EdgeBase *failedEdge = nullptr;

    Scheduler(const Options &o, std::vector<EdgeBase *> reachableEdges,
              const llvm::DenseMap<EdgeBase *, RestoredNode> &sat,
              const DeserializeContext &dc)
        : opts(o), edges(std::move(reachableEdges)), satisfied(sat),
          deserCtx(dc) {
      numEdges = edges.size();
      st.resize(numEdges);
      for (unsigned u = 0; u < numEdges; ++u) {
        edgeIndex[edges[u]] = u;
        st[u].edge = edges[u];
        st[u].fan = edges[u]->isFanOut();
        st[u].threadSafe = edges[u]->isThreadSafe;
        st[u].inputs = edges[u]->inputNodes();
        for (NodeBase *n : st[u].inputs)
          if (n)
            consumers[n].push_back(u);
      }
    }

    void enqueue(Task t) {
      (st[t.edge].threadSafe ? readySafe : readyExclusive)
          .push_back({readySeq++, t});
    }
    bool readyEmpty() const {
      return readySafe.empty() && readyExclusive.empty();
    }

    // An edge's `name` doubles as its output-path template and may embed
    // directories; show just the file name for progress/logging.
    static llvm::StringRef displayName(EdgeBase *e) {
      return llvm::sys::path::filename(e->name);
    }

    // Scheduling state of the edge that produced node `n` (null if `n` has no
    // producer in the reachable set).
    EdgeState *stateOf(NodeBase *n) {
      if (!n || !n->producer)
        return nullptr;
      auto it = edgeIndex.find(n->producer);
      return it == edgeIndex.end() ? nullptr : &st[it->second];
    }
    // A node's key set is final once its producer is opened (fan-out) or
    // finished (structural edges open and finish together).
    bool nodeFinalKeys(NodeBase *n) {
      EdgeState *s = stateOf(n);
      return !s || s->opened;
    }
    // A node is complete once every one of its items has been produced.
    bool nodeComplete(NodeBase *n) {
      EdgeState *s = stateOf(n);
      return !s || s->finished;
    }
    // Has the item keyed `key` in node `n` been produced yet? A key absent from
    // an opened producer is treated as "done" so the consuming action can
    // surface the incompatible-keys error itself.
    bool nodeItemDone(NodeBase *n, llvm::StringRef key) {
      EdgeState *s = stateOf(n);
      if (!s || s->finished)
        return true;
      if (s->fan && s->opened) {
        auto it = s->keyIndex.find(key);
        if (it == s->keyIndex.end())
          return true;
        return s->itemState[it->second] == 2;
      }
      return false;
    }

    // Record an edge's output paths in the duplicate-path guard; returns false
    // (after a diagnostic) on a collision. Called under `mtx`.
    bool recordPaths(unsigned u) {
      EdgeBase *e = st[u].edge;
      if (!e->producesFiles || !e->outputNode())
        return true;
      for (const ItemBase *item : e->outputNode()->itemRefs()) {
        if (item->filePath.empty())
          continue;
        auto [seen, fresh] = seenPaths.try_emplace(item->filePath, item->key);
        if (!fresh) {
          auto log = endProgressLine();
          llvm::errs() << "aiecc: edge '" << displayName(e)
                       << "' produced duplicate output path '" << item->filePath
                       << "'";
          if (!item->key.empty() && item->key != seen->second)
            llvm::errs() << " for items '" << seen->second << "' and '"
                         << item->key
                         << "'; its output name needs '{0}' to tell them apart";
          llvm::errs() << "\n";
          return false;
        }
      }
      return true;
    }

    // Create a fan-out edge's output slots (its key set becomes final). Empty
    // fan-outs finalize immediately. Called under `mtx`.
    void openEdge(unsigned u) {
      EdgeState &s = st[u];
      if (mlir::failed(s.edge->prepare())) {
        failed = true;
        failedEdge = s.edge;
        return;
      }
      s.opened = true;
      s.itemsTotal = s.edge->numItems();
      s.itemState.assign(s.itemsTotal, 0);
      s.keyIndex.clear();
      for (size_t i = 0; i < s.itemsTotal; ++i)
        s.keyIndex[s.edge->itemKey(i)] = i;
      if (s.itemsTotal == 0) {
        s.finished = true;
        ++finishedEdges;
        if (!recordPaths(u))
          failed = true;
      }
    }

    // Single-line progress: "(done/total) [i/n] edge_1, edge_2, ...". The list
    // is the edges with an in-flight task; fan-out edges carry an [i/n]
    // per-item progress prefix, whole-edge edges just their name. Called under
    // `mtx`.
    void renderProgress() {
      if (!opts.progress)
        return;
      std::string line = "(" + std::to_string(finishedEdges) + "/" +
                         std::to_string(numEdges) + ")";
      bool first = true;
      for (unsigned u = 0; u < numEdges; ++u) {
        if (st[u].running == 0)
          continue;
        line += (first ? " " : ", ");
        first = false;
        if (st[u].fan)
          line += "[" + std::to_string(st[u].itemsDone) + "/" +
                  std::to_string(st[u].itemsTotal) + "] ";
        line += displayName(st[u].edge).str();
      }
      size_t pad =
          progressPrevLen > line.size() ? progressPrevLen - line.size() : 0;
      std::lock_guard<std::mutex> log(logMutex());
      llvm::errs() << '\r' << line << std::string(pad, ' ');
      llvm::errs().flush();
      progressPrevLen = line.size();
      progressLineOpen() = true;
    }

    // Re-scan the reachable edges and enqueue every task that is now runnable.
    // Opening a fan-out edge can unblock its downstream edges, so iterate to a
    // fixpoint. Called under `mtx`.
    void rescan() {
      bool changed = true;
      while (changed && !failed) {
        changed = false;
        for (unsigned u = 0; u < numEdges && !failed; ++u) {
          EdgeState &s = st[u];
          if (s.finished)
            continue;
          const std::vector<NodeBase *> &ins = s.inputs;
          if (!s.fan) {
            if (s.wholeQueued || s.running)
              continue;
            bool depsMet = true;
            for (NodeBase *n : ins)
              if (!nodeComplete(n)) {
                depsMet = false;
                break;
              }
            if (depsMet) {
              enqueue({u, -1});
              s.wholeQueued = true;
              changed = true;
            }
            continue;
          }
          if (!s.opened) {
            bool keysReady = true;
            for (NodeBase *n : ins)
              if (!nodeFinalKeys(n)) {
                keysReady = false;
                break;
              }
            if (keysReady) {
              openEdge(u);
              changed = true;
              continue;
            }
          }
          if (s.opened) {
            for (size_t i = 0; i < s.itemsTotal; ++i) {
              if (s.itemState[i] != 0)
                continue;
              llvm::StringRef key = s.edge->itemKey(i);
              bool depsMet = true;
              for (NodeBase *n : ins)
                if (!nodeItemDone(n, key)) {
                  depsMet = false;
                  break;
                }
              if (depsMet) {
                enqueue({u, static_cast<int>(i)});
                s.itemState[i] = 1;
                changed = true;
              }
            }
          }
        }
      }
    }

    // Enqueue what item `i` of the fan-out edge `u` unblocked. A fan-out item
    // waits on the item of its own key in each input (nodeItemDone), so only
    // the consumers' items of that key can have become runnable; key sets,
    // openings and whole edges change only when an edge finishes, which
    // rescans. Called under `mtx`.
    void itemDone(unsigned u, size_t i) {
      NodeBase *out = st[u].edge->outputNode();
      auto it = consumers.find(out);
      if (!out || it == consumers.end())
        return;
      llvm::StringRef key = st[u].edge->itemKey(i);
      for (unsigned c : it->second) {
        EdgeState &cs = st[c];
        if (!cs.fan || !cs.opened || cs.finished)
          continue;
        auto k = cs.keyIndex.find(key);
        if (k == cs.keyIndex.end() || cs.itemState[k->second] != 0)
          continue;
        if (llvm::all_of(cs.inputs,
                         [&](NodeBase *n) { return nodeItemDone(n, key); })) {
          enqueue({c, static_cast<int>(k->second)});
          cs.itemState[k->second] = 1;
        }
      }
    }

    // Pick the first dispatchable ready task: threadSafe tasks always qualify;
    // an exclusive (non-threadSafe) task only when the exclusive slot is free.
    // Removes and returns it, claiming the slot if needed. Called under `mtx`.
    bool pickTask(Task &out) {
      std::deque<Queued> *q = readySafe.empty() ? nullptr : &readySafe;
      if (!exclusiveBusy && !readyExclusive.empty() &&
          (!q || readyExclusive.front().seq < q->front().seq))
        q = &readyExclusive;
      if (!q)
        return false;
      out = q->front().task;
      q->pop_front();
      if (q == &readyExclusive)
        exclusiveBusy = true;
      return true;
    }

    // Verbose "(x/y) name (a inputs) took N ms" line for a just-finished edge.
    // Called under `mtx`.
    void logEdgeFinished(const EdgeState &s) {
      auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - s.startTime)
                    .count();
      size_t inItems = 0;
      for (NodeBase *n : s.edge->inputNodes())
        if (n)
          inItems += n->itemRefs().size();
      std::string msg = "aiecc: (" + std::to_string(finishedEdges) + "/" +
                        std::to_string(numEdges) + ") " +
                        displayName(s.edge).str() + " (" +
                        std::to_string(inItems) + " inputs) took " +
                        std::to_string(ms) + " ms\n";
      std::lock_guard<std::mutex> log(logMutex());
      llvm::errs() << msg;
      llvm::errs().flush();
    }

    // Worker loop: pull a dispatchable task, run it without the lock, then fold
    // its completion back into the schedule and wake peers.
    void worker() {
      std::unique_lock<std::mutex> lock(mtx);
      for (;;) {
        Task task{0, -1};
        while (!failed && finishedEdges < numEdges && !pickTask(task)) {
          if (readyEmpty() && inFlight == 0) {
            // Nothing runnable and nothing in flight, yet work remains: a
            // dependency stall (a scheduler bug). Fail rather than hang.
            stalled = true;
            failed = true;
            cv.notify_all();
            break;
          }
          cv.wait(lock);
        }
        if (failed || finishedEdges >= numEdges)
          break;

        EdgeState &s = st[task.edge];
        if (!s.started) {
          s.started = true;
          s.startTime = std::chrono::steady_clock::now();
        }
        ++s.running;
        ++inFlight;
        renderProgress();
        lock.unlock();

        // Run the task without the scheduler lock.
        mlir::LogicalResult r = task.item < 0
                                    ? s.edge->execute()
                                    : s.edge->executeForItem((size_t)task.item);

        lock.lock();
        --s.running;
        --inFlight;
        if (!s.threadSafe)
          exclusiveBusy = false;

        if (mlir::failed(r)) {
          if (!failed) {
            failed = true;
            failedEdge = s.edge;
          }
          cv.notify_all();
          continue;
        }

        bool edgeJustFinished = false;
        if (task.item < 0) {
          s.opened = true;
          s.finished = true;
          edgeJustFinished = true;
        } else {
          s.itemState[task.item] = 2;
          ++s.itemsDone;
          if (s.itemsDone == s.itemsTotal) {
            s.finished = true;
            edgeJustFinished = true;
          }
        }
        if (edgeJustFinished) {
          ++finishedEdges;
          if (opts.verbose)
            logEdgeFinished(s);
          if (opts.timesEdges()) {
            auto now = std::chrono::steady_clock::now();
            auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                          now - s.startTime)
                          .count();
            auto endMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                             now - schedulerStart)
                             .count();
            edgeTimings.push_back({displayName(s.edge).str(), ms, endMs,
                                   processRSSBytes(), processPeakRSSBytes()});
          }
          if (!recordPaths(task.edge))
            failed = true;
        }
        if (!failed) {
          if (edgeJustFinished)
            rescan();
          else
            itemDone(task.edge, task.item);
        }
        renderProgress();
        cv.notify_all();
        if (finishedEdges >= numEdges)
          break;
      }
      cv.notify_all();
    }

    // Preload resumed leaves, run the pool to completion, and emit the final
    // failure diagnostic. Returns failure if any task failed.
    mlir::LogicalResult run() {
      // Pre-load resumed (--resume) edges as already-finished leaves so their
      // downstream dependencies resolve without re-executing them.
      for (unsigned u = 0; u < numEdges; ++u) {
        auto sat = satisfied.find(st[u].edge);
        if (sat == satisfied.end())
          continue;
        if (mlir::failed(st[u].edge->restoreNode(sat->second.descriptor,
                                                 sat->second.dir, deserCtx))) {
          failedEdge = st[u].edge;
          failed = true;
          llvm::errs() << "aiecc: edge '" << displayName(st[u].edge)
                       << "' failed to load from checkpoint\n";
          return mlir::failure();
        }
        st[u].opened = true;
        st[u].finished = true;
        ++finishedEdges;
        if (!recordPaths(u)) {
          failed = true;
          return mlir::failure();
        }
      }

      unsigned effThreads = opts.numThreads;
      if (effThreads == 0) {
        effThreads = std::thread::hardware_concurrency();
        if (effThreads == 0)
          effThreads = 1;
      }

      // Seed the ready queue, then run the pool to completion.
      {
        std::lock_guard<std::mutex> lock(mtx);
        rescan();
      }
      if (!failed) {
        std::vector<std::thread> pool;
        pool.reserve(effThreads);
        for (unsigned w = 0; w < effThreads; ++w)
          pool.emplace_back([this] { worker(); });
        for (std::thread &t : pool)
          t.join();
      }

      // Terminate the single progress line before any further output.
      endProgressLine();

      if (failed) {
        if (stalled)
          llvm::errs() << "aiecc: scheduler stalled with unsatisfied "
                          "dependencies\n";
        else if (failedEdge && !opts.deferFailedEdge)
          reportFailedEdge(failedEdge);
        return mlir::failure();
      }
      return mlir::success();
    }
  };

  // Run the graph. The full graph is declared up front; only the edges
  // backward-reachable from the requested `outputs` are executed (in
  // insertion order, a valid topo order by construction). Materialization is
  // lazy: intermediates only hit disk when a downstream action calls
  // asFile(); declared outputs (and all reachable edges under
  // --dump-intermediates) are force-written at the end.
  //
  // `deserCtx` is forwarded verbatim to any resumed edge's restoreNode (see
  // --resume / `satisfied`); the engine never inspects it -- it is an opaque
  // capability bag owned by the caller (see Items.h DeserializeContext).
  //
  // `buildAlso` edges are built too (added as reachability roots) but are NOT
  // treated as outputs: they stay in the work dir as intermediates rather than
  // being relocated to the output dir. Used for `--cut` checkpoint frontiers,
  // which must be produced (and captured) without moving them out from under
  // the downstream consumers that reference them by path (e.g. core ELFs the
  // CDO step loads).
  mlir::LogicalResult
  run(Graph &g, const std::vector<EdgeBase *> &outputs,
      const llvm::DenseMap<EdgeBase *, RestoredNode> &satisfied =
          llvm::DenseMap<EdgeBase *, RestoredNode>{},
      const DeserializeContext &deserCtx = {},
      const std::vector<EdgeBase *> &buildAlso = {}) {
    llvm::sys::fs::create_directories(opts.workDir);
    if (!opts.outputDir.empty())
      llvm::sys::fs::create_directories(opts.outputDir);

    // Walk dependencies backwards from the requested outputs (and any extra
    // `buildAlso` roots) to find the set of edges that actually need to run.
    // Anything not reached is pruned.
    llvm::DenseSet<EdgeBase *> reachable;
    {
      std::vector<EdgeBase *> stack(outputs.begin(), outputs.end());
      stack.insert(stack.end(), buildAlso.begin(), buildAlso.end());
      while (!stack.empty()) {
        EdgeBase *e = stack.back();
        stack.pop_back();
        if (!e || !reachable.insert(e).second)
          continue;
        if (satisfied.count(e))
          continue; // resumed from disk: treat as a leaf, prune its inputs
        for (NodeBase *n : e->inputNodes())
          if (n && n->producer)
            stack.push_back(n->producer);
      }
    }

    auto isOutput = [&](EdgeBase *e) {
      return std::find(outputs.begin(), outputs.end(), e) != outputs.end();
    };

    // An edge may take its input only as that node's one reader, and only if
    // nothing writes the node out after the run: not an output, a `buildAlso`
    // root (a --cut frontier is captured afterwards) or a kept intermediate.
    llvm::DenseMap<NodeBase *, unsigned> readers;
    for (EdgeBase *e : reachable)
      if (!satisfied.count(e))
        for (NodeBase *n : e->inputNodes())
          ++readers[n];
    for (auto &e : g.edges) {
      std::vector<NodeBase *> ins = e->inputNodes();
      NodeBase *src = ins.size() == 1 ? ins.front() : nullptr;
      e->ownsInput = e->mayTakeInput && reachable.count(e.get()) &&
                     !opts.keepIntermediates && !opts.keepInputs && src &&
                     src->producer && readers.lookup(src) == 1 &&
                     !isOutput(src->producer) &&
                     !llvm::is_contained(buildAlso, src->producer);
      if (opts.verbose && e->ownsInput)
        llvm::errs() << "aiecc: edge '" << llvm::sys::path::filename(e->name)
                     << "' takes its input\n";
    }

    for (auto &e : g.edges) {
      bool out = isOutput(e.get());
      e->outputDir = out ? opts.outputDir : opts.workDir;
    }
    llvm::scope_exit clearWiring([&]() {
      for (auto &e : g.edges)
        e->outputDir.clear();
    });

    // An edge's `name` doubles as its output-path template and may embed
    // directories; show just the file name for progress/logging.
    auto displayName = [](EdgeBase *e) {
      return llvm::sys::path::filename(e->name);
    };

    // Execute the reachable sub-graph as a pool of fine-grained (edge, key)
    // tasks; see Scheduler.
    std::vector<EdgeBase *> reachableEdges;
    for (auto &e : g.edges)
      if (reachable.count(e.get()))
        reachableEdges.push_back(e.get());

    // Baseline for the per-edge dRSS column: everything resident before any
    // edge ran (startup, input parsing, graph construction) belongs to no edge.
    uint64_t baselineRSS = processRSSBytes();

    Scheduler scheduler(opts, std::move(reachableEdges), satisfied, deserCtx);
    mlir::LogicalResult r = scheduler.run();
    failedEdge = scheduler.failedEdge;
    if (mlir::failed(r))
      return mlir::failure();
    auto &edgeTimings = scheduler.edgeTimings;

    // Force declared outputs (and, under --dump-intermediates, every reachable
    // edge) to disk.
    for (auto &e : g.edges) {
      if (!reachable.count(e.get()) || !e->producesFiles || !e->outputNode() ||
          (!isOutput(e.get()) && !opts.keepIntermediates))
        continue;
      e->writeOutput();
      if (opts.verbose)
        llvm::errs() << "aiecc: wrote edge '" << displayName(e.get()) << "'\n";
    }

    if (opts.profile && !edgeTimings.empty()) {
      int64_t total = 0;
      uint64_t peak = 0, prevRSS = baselineRSS;
      llvm::errs() << "aiecc: profile (per-edge time and resident memory):\n";
      llvm::errs() << llvm::formatv("  {0,8}  {1,8}  {2,10}  {3,10}  {4}\n",
                                    "ms", "end ms", "dRSS MiB", "peak MiB",
                                    "edge");
      for (const Scheduler::EdgeCost &e : edgeTimings) {
        total += e.ms;
        peak = std::max(peak, e.peakAfter);
        std::string delta =
            e.rssAfter == 0
                ? std::string("-")
                : llvm::formatv("{0:F1}", (int64_t)(e.rssAfter - prevRSS) /
                                              (1024.0 * 1024.0))
                      .str();
        llvm::errs() << llvm::formatv("  {0,8}  {1,8}  {2,10}  {3,10}  {4}\n",
                                      e.ms, e.endMs, delta,
                                      formatMiB(e.peakAfter), e.name);
        prevRSS = e.rssAfter;
      }
      llvm::errs() << llvm::formatv("  {0,8}  {1,8}  {2,10}  {3,10}  total\n",
                                    total, "", "", formatMiB(peak));
    }
    if (!opts.profileJson.empty())
      return writeProfileJson(edgeTimings);
    return mlir::success();
  }

  mlir::LogicalResult
  writeProfileJson(llvm::ArrayRef<Scheduler::EdgeCost> edgeTimings) const {
    auto mib = [](uint64_t bytes) -> llvm::json::Value {
      if (bytes == 0)
        return nullptr;
      return bytes / (1024.0 * 1024.0);
    };
    int64_t wallMs = 0;
    llvm::json::Array edges;
    for (const Scheduler::EdgeCost &e : edgeTimings) {
      wallMs = std::max(wallMs, e.endMs);
      edges.push_back(llvm::json::Object{{"name", e.name},
                                         {"ms", e.ms},
                                         {"start_ms", e.endMs - e.ms},
                                         {"end_ms", e.endMs},
                                         {"rss_after_mib", mib(e.rssAfter)},
                                         {"peak_mib", mib(e.peakAfter)}});
    }
    std::error_code ec;
    llvm::raw_fd_ostream os(opts.profileJson, ec, llvm::sys::fs::OF_Text);
    if (ec) {
      llvm::errs() << "aiecc: --profile-json: cannot write '"
                   << opts.profileJson << "': " << ec.message() << "\n";
      return mlir::failure();
    }
    int64_t processMs =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - opts.processStart)
            .count();
    os << llvm::formatv("{0:2}", llvm::json::Value(llvm::json::Object{
                                     {"version", 1},
                                     {"wall_ms", wallMs},
                                     {"process_ms", processMs},
                                     {"edges", std::move(edges)}}))
       << "\n";
    return mlir::success();
  }
};

// Write a checkpoint of a graph cut: each cut edge captures its whole output
// node (via captureNode) into its own subdir of `dir`, and a `manifest.json`
// records {argv, frontier} where each frontier entry is {name, dir, descriptor}
// -- the per-node restore descriptor that captureNode returned. A later
// `aiecc --resume=<dir>/manifest.json` rebuilds each node via restoreNode and
// continues.
inline void writeCheckpoint(llvm::ArrayRef<EdgeBase *> cutEdges,
                            llvm::StringRef dir,
                            llvm::ArrayRef<std::string> argv) {
  if (llvm::sys::fs::create_directories(dir)) {
    llvm::errs() << "aiecc: could not create checkpoint dir '" << dir << "'\n";
    return;
  }
  llvm::json::Array frontier;
  llvm::StringSet<> usedDirs;
  for (EdgeBase *e : cutEdges) {
    if (!e || !e->outputNode())
      continue;
    // Each node captures its own group of artifacts into a subdir so shared
    // names (e.g. OpInModule's module.mlir) can't collide across cut edges.
    std::string base = llvm::sys::path::filename(e->name).str();
    std::string sub;
    for (char c : base) {
      bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                (c >= '0' && c <= '9') || c == '.' || c == '-' || c == '_';
      sub += ok ? c : '_';
    }
    if (sub.empty())
      sub = "node";
    std::string uniq = sub;
    for (unsigned i = 1; !usedDirs.insert(uniq).second; ++i)
      uniq = sub + "_" + std::to_string(i);
    llvm::SmallString<256> subAbs(dir);
    llvm::sys::path::append(subAbs, uniq);
    if (llvm::sys::fs::create_directories(subAbs))
      continue;
    llvm::json::Value descriptor = e->captureNode(subAbs);
    frontier.push_back(
        llvm::json::Object{{"name", e->name},
                           {"dir", uniq},
                           {"descriptor", std::move(descriptor)}});
  }
  llvm::json::Array argvArr;
  for (const std::string &a : argv)
    argvArr.push_back(a);
  llvm::json::Object manifest{{"argv", std::move(argvArr)},
                              {"frontier", std::move(frontier)}};
  llvm::SmallString<256> manifestPath(dir);
  llvm::sys::path::append(manifestPath, "manifest.json");
  std::error_code ec;
  llvm::raw_fd_ostream os(manifestPath, ec);
  if (ec)
    return;
  os << llvm::formatv("{0:2}", llvm::json::Value(std::move(manifest)));
  llvm::errs() << "aiecc: wrote checkpoint to " << manifestPath << "\n";
}

} // namespace xilinx::aiecc

#endif // AIECC_EXECUTIONENGINE_H
