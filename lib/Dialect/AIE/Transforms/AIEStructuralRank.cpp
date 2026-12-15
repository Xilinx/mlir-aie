//===- AIEStructuralRank.cpp ------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "aie/Dialect/AIE/Transforms/AIEStructuralRank.h"

#include "mlir/IR/AsmState.h"
#include "mlir/IR/SymbolTable.h"

#include "llvm/ADT/StringMap.h"

#include <numeric>

using namespace mlir;
using namespace xilinx;
using namespace xilinx::AIE;

static bool isSymbolReference(Attribute value) {
  auto array = dyn_cast<ArrayAttr>(value);
  return isa<SymbolRefAttr>(value) ||
         (array && llvm::all_of(array, llvm::IsaPred<SymbolRefAttr>));
}

/// An op's name and attributes. Symbol names and references are left out:
/// what a reference names enters through a link instead, and a fifo name
/// only says whether there is one. A consumed_by proof is left out too, so
/// whether verification ran never moves a channel. `state` prints the
/// attributes, as `Attribute::print` would with a state of its own each time.
static void describe(Operation *op, llvm::raw_ostream &os, AsmState &state) {
  os << op->getName();
  for (NamedAttribute attr : op->getAttrs()) {
    if (isSymbolReference(attr.getValue()) ||
        attr.getName() == SymbolTable::getSymbolAttrName() ||
        attr.getName() == "consumed_by")
      continue;
    os << ' ';
    attr.getName().print(os, state);
    if (attr.getName() != "fifoName") {
      os << '=';
      attr.getValue().print(os, state);
    }
  }
}

std::string &StructuralGraph::add(Operation *op) {
  AsmState state(op->getContext());
  return add(op, state);
}

std::string &StructuralGraph::add(Operation *op, AsmState &state) {
  nodes.push_back(op);
  llvm::raw_string_ostream os(features[op]);
  describe(op, os, state);
  return features[op];
}

void StructuralGraph::link(Operation *from, Operation *to, StringRef label) {
  links[from].push_back({label.str(), to});
  links[to].push_back({(label + "~").str(), from});
}

// The nodes are ranked by index: features and labels become integers in the
// order of their strings, so comparing them compares the strings, and each
// round sorts signatures held in flat arrays rather than looked up and copied
// per comparison.
DenseMap<Operation *, unsigned> StructuralGraph::rank() const {
  size_t n = nodes.size();
  DenseMap<Operation *, unsigned> index;
  for (auto [i, op] : llvm::enumerate(nodes))
    index[op] = i;
  // The rank of each node, and the classes the last sort found.
  SmallVector<unsigned> ranks(n);
  unsigned classes = 0;
  // Sorts the nodes stably by `less` and gives each its class in that order.
  auto rerank = [&](auto less) {
    SmallVector<unsigned> order(n);
    std::iota(order.begin(), order.end(), 0u);
    llvm::stable_sort(order, less);
    SmallVector<unsigned> next(n);
    classes = 0;
    for (auto [i, node] : llvm::enumerate(order)) {
      if (i && less(order[i - 1], node))
        ++classes;
      next[node] = classes;
    }
    ++classes;
    ranks = std::move(next);
  };

  // Each distinct feature string once, in string order.
  SmallVector<StringRef> text(n);
  for (auto [i, op] : llvm::enumerate(nodes))
    if (auto it = features.find(op); it != features.end())
      text[i] = it->second;
  llvm::StringMap<unsigned> distinct;
  for (StringRef t : text)
    distinct.try_emplace(t, 0);
  SmallVector<StringRef> sorted;
  for (auto &entry : distinct)
    sorted.push_back(entry.getKey());
  llvm::sort(sorted);
  for (auto [i, t] : llvm::enumerate(sorted))
    distinct[t] = i;
  SmallVector<unsigned> feature(n);
  for (auto [i, t] : llvm::enumerate(text))
    feature[i] = distinct.lookup(t);
  rerank([&](unsigned a, unsigned b) { return feature[a] < feature[b]; });

  // Each node's links as (label, node), the labels numbered in string order.
  // A link to an op that is not a node ranks 0.
  constexpr unsigned none = ~0u;
  llvm::StringMap<unsigned> labelIds;
  SmallVector<unsigned> start(n + 1, 0);
  SmallVector<std::pair<StringRef, unsigned>> linked;
  SmallVector<Operation *> outside;
  for (auto [i, op] : llvm::enumerate(nodes)) {
    if (auto it = links.find(op); it != links.end())
      for (const auto &[label, other] : it->second) {
        auto at = index.find(other);
        if (at == index.end())
          outside.push_back(other);
        linked.push_back({label, at == index.end()
                                     ? none
                                     : static_cast<unsigned>(at->second)});
        labelIds.try_emplace(label, 0);
      }
    start[i + 1] = linked.size();
  }
  SmallVector<StringRef> labels;
  for (auto &entry : labelIds)
    labels.push_back(entry.getKey());
  llvm::sort(labels);
  for (auto [i, label] : llvm::enumerate(labels))
    labelIds[label] = i;
  SmallVector<unsigned> labelOf(linked.size());
  for (auto [i, link] : llvm::enumerate(linked))
    labelOf[i] = labelIds.lookup(link.first);

  // A round: a node's signature is its rank and its links' (label, rank),
  // sorted, compared in that order.
  SmallVector<std::pair<unsigned, unsigned>> around(linked.size());
  for (unsigned previous = 0; classes != previous;) {
    previous = classes;
    SmallVector<unsigned> own = ranks;
    for (size_t i = 0; i < n; ++i) {
      for (unsigned k = start[i]; k < start[i + 1]; ++k) {
        unsigned other = linked[k].second;
        around[k] = {labelOf[k], other == none ? 0 : own[other]};
      }
      std::sort(around.begin() + start[i], around.begin() + start[i + 1]);
    }
    rerank([&](unsigned a, unsigned b) {
      if (own[a] != own[b])
        return own[a] < own[b];
      return std::lexicographical_compare(
          around.begin() + start[a], around.begin() + start[a + 1],
          around.begin() + start[b], around.begin() + start[b + 1]);
    });
  }

  DenseMap<Operation *, unsigned> rank;
  for (auto [i, op] : llvm::enumerate(nodes))
    rank[op] = ranks[i];
  for (Operation *op : outside)
    rank.try_emplace(op, 0);
  return rank;
}

StructuralGraph StructuralGraph::of(DeviceOp device) {
  StructuralGraph graph;
  AsmState state(device.getContext());
  // Where each nested op sits in its top-level op, for links into it.
  DenseMap<Operation *, std::pair<Operation *, unsigned>> position;
  for (Operation &op : device.getBody()->without_terminator()) {
    if (isa<RuntimeSequenceOp>(op))
      continue;
    llvm::raw_string_ostream os(graph.add(&op, state));
    unsigned index = 0;
    op.walk<WalkOrder::PreOrder>([&](Operation *nested) {
      position[nested] = {&op, index++};
      if (nested != &op) {
        os << " {";
        describe(nested, os, state);
        os << '}';
      }
    });
  }
  // One index of each symbol table: every reference of every nested op is
  // resolved, and an unindexed lookup scans the whole device.
  SymbolTableCollection symbolTables;
  for (Operation *node : SmallVector<Operation *>(graph.nodes)) {
    node->walk<WalkOrder::PreOrder>([&](Operation *nested) {
      std::string at = std::to_string(position.lookup(nested).second);
      for (auto [index, operand] : llvm::enumerate(nested->getOperands())) {
        Operation *def = operand.getDefiningOp();
        if (def && def->getParentOp() == device && graph.features.count(def))
          graph.link(node, def, at + ":" + std::to_string(index));
      }
      for (NamedAttribute attr : nested->getAttrs()) {
        if (!isSymbolReference(attr.getValue()))
          continue;
        SmallVector<SymbolRefAttr> refs;
        if (auto ref = dyn_cast<SymbolRefAttr>(attr.getValue()))
          refs.push_back(ref);
        else
          llvm::append_range(
              refs,
              cast<ArrayAttr>(attr.getValue()).getAsRange<SymbolRefAttr>());
        for (auto [index, ref] : llvm::enumerate(refs)) {
          auto it =
              position.find(symbolTables.lookupNearestSymbolFrom(nested, ref));
          if (it == position.end())
            continue;
          auto [target, within] = it->second;
          graph.link(node, target,
                     at + ":" + attr.getName().str() + ":" +
                         std::to_string(index) + "@" + std::to_string(within));
        }
      }
    });
  }
  return graph;
}

StructuralGraph StructuralGraph::of(ModuleOp module) {
  StructuralGraph graph;
  for (DeviceOp device : module.getOps<DeviceOp>()) {
    StructuralGraph own = of(device);
    graph.add(device);
    for (Operation *node : own.nodes) {
      graph.nodes.push_back(node);
      graph.features[node] = std::move(own.features[node]);
      graph.link(device, node, "holds");
    }
    for (auto &[op, links] : own.links)
      llvm::append_range(graph.links[op], links);
  }
  return graph;
}
