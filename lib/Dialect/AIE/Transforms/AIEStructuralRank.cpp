//===- AIEStructuralRank.cpp ------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "aie/Dialect/AIE/Transforms/AIEStructuralRank.h"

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
/// whether verification ran never moves a channel.
static void describe(Operation *op, llvm::raw_ostream &os,
                     DenseMap<Attribute, std::string> &printed) {
  os << op->getName();
  for (NamedAttribute attr : op->getAttrs()) {
    if (isSymbolReference(attr.getValue()) ||
        attr.getName() == SymbolTable::getSymbolAttrName() ||
        attr.getName() == "consumed_by")
      continue;
    os << ' ' << attr.getName();
    if (attr.getName() == "fifoName")
      continue;
    // Attributes are uniqued, so each prints once.
    auto [it, fresh] = printed.try_emplace(attr.getValue());
    if (fresh)
      llvm::raw_string_ostream(it->second) << attr.getValue();
    os << '=' << it->second;
  }
}

std::string &StructuralGraph::add(Operation *op) {
  nodes.push_back(op);
  llvm::raw_string_ostream os(features[op]);
  describe(op, os, printed);
  return features[op];
}

void StructuralGraph::link(Operation *from, Operation *to, StringRef label) {
  links[from].push_back({label.str(), to});
  links[to].push_back({(label + "~").str(), from});
}

DenseMap<Operation *, unsigned> StructuralGraph::rank() const {
  // Nodes by index; strings by their rank among the distinct ones, so that
  // comparing two numbers compares the strings.
  SmallVector<Operation *> ops;
  DenseMap<Operation *, unsigned> index;
  for (Operation *op : nodes)
    if (index.try_emplace(op, ops.size()).second)
      ops.push_back(op);
  unsigned n = ops.size();
  auto rankStrings = [](llvm::StringMap<unsigned> &ids) {
    SmallVector<StringRef> sorted;
    for (auto &entry : ids)
      sorted.push_back(entry.getKey());
    llvm::sort(sorted);
    for (auto [i, key] : llvm::enumerate(sorted))
      ids[key] = i;
  };
  llvm::StringMap<unsigned> featureIds, labelIds;
  for (Operation *op : ops)
    featureIds.try_emplace(features.lookup(op), 0);
  for (const auto &entry : links)
    for (const auto &[label, other] : entry.second)
      labelIds.try_emplace(label, 0);
  rankStrings(featureIds);
  rankStrings(labelIds);
  // A link to an op that is not a node sees rank 0, and the op is given it.
  constexpr unsigned notANode = ~0u;
  SmallVector<Operation *> others;
  SmallVector<SmallVector<std::pair<unsigned, unsigned>>> around(n);
  for (unsigned i = 0; i < n; ++i) {
    auto linked = links.find(ops[i]);
    if (linked == links.end())
      continue;
    for (const auto &[label, other] : linked->second) {
      auto it = index.find(other);
      if (it == index.end())
        others.push_back(other);
      around[i].push_back(
          {labelIds[label], it == index.end() ? notANode : it->second});
    }
  }

  // Each node's class: how many distinct keys sort before its own.
  SmallVector<unsigned> rank(n);
  unsigned classes = 0;
  auto rerank = [&](auto less) {
    SmallVector<unsigned> order(n);
    std::iota(order.begin(), order.end(), 0);
    llvm::stable_sort(order, less);
    classes = 0;
    for (unsigned k = 0; k < n; ++k) {
      if (k && less(order[k - 1], order[k]))
        ++classes;
      rank[order[k]] = classes;
    }
    ++classes;
  };
  SmallVector<unsigned> initial(n);
  for (unsigned i = 0; i < n; ++i)
    initial[i] = featureIds[features.lookup(ops[i])];
  rerank([&](unsigned a, unsigned b) { return initial[a] < initial[b]; });
  for (unsigned previous = 0; classes != previous;) {
    previous = classes;
    SmallVector<std::pair<unsigned, SmallVector<std::pair<unsigned, unsigned>>>>
        signature(n);
    for (unsigned i = 0; i < n; ++i) {
      auto &[own, linked] = signature[i];
      own = rank[i];
      for (auto [label, other] : around[i])
        linked.push_back({label, other == notANode ? 0 : rank[other]});
      llvm::sort(linked);
    }
    rerank([&](unsigned a, unsigned b) { return signature[a] < signature[b]; });
  }
  DenseMap<Operation *, unsigned> result;
  for (Operation *other : others)
    result[other] = 0;
  for (unsigned i = 0; i < n; ++i)
    result[ops[i]] = rank[i];
  return result;
}

StructuralGraph StructuralGraph::of(DeviceOp device) {
  StructuralGraph graph;
  // Where each nested op sits in its top-level op, for links into it.
  DenseMap<Operation *, std::pair<Operation *, unsigned>> position;
  for (Operation &op : device.getBody()->without_terminator()) {
    if (isa<RuntimeSequenceOp>(op))
      continue;
    llvm::raw_string_ostream os(graph.add(&op));
    unsigned index = 0;
    op.walk<WalkOrder::PreOrder>([&](Operation *nested) {
      position[nested] = {&op, index++};
      if (nested != &op) {
        os << " {";
        describe(nested, os, graph.printed);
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
