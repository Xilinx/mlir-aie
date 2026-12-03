//===- AIEDialect.h ---------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2019-2022 Xilinx, Inc.
// Copyright (C) 2022-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_AIE_DIALECT_H
#define MLIR_AIE_DIALECT_H

#include "AIEEnums.h"
#include "aie/Dialect/AIE/IR/AIECoreMemory.h"

#include "aie/Dialect/AIE/IR/AIETargetModel.h"

#include "mlir/Dialect/DLTI/Traits.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSwitch.h"

namespace xilinx::AIE {

// Check that the given DMA-like op (e.g. MemOp, ShimDMAOp)
// has valid BDs.
template <typename ConcreteType>
struct HasValidBDs : mlir::OpTrait::TraitBase<ConcreteType, HasValidBDs> {
  static mlir::LogicalResult verifyTrait(mlir::Operation *op);
};

// Check that the given DMA-like op (e.g. MemOp, ShimDMAOp)
// has valid channels.
template <typename ConcreteType>
struct HasValidDMAChannels
    : mlir::OpTrait::TraitBase<ConcreteType, HasValidBDs> {
  static mlir::LogicalResult verifyTrait(mlir::Operation *op);
};

template <typename ConcreteType>
struct SkipAccessibilityCheckTrait
    : mlir::OpTrait::TraitBase<ConcreteType, SkipAccessibilityCheckTrait> {};

// Supplies `Symbol`'s visibility accessors for ops that keep visibility in a
// plain `sym_visibility` attribute rather than in a tablegen-declared argument
// (which is what upstream's `SymbolVisibility` trait requires).
template <typename ConcreteType>
struct AttrBasedSymbolVisibility
    : mlir::OpTrait::TraitBase<ConcreteType, AttrBasedSymbolVisibility> {
  static constexpr llvm::StringRef getVisibilityAttrName() {
    return "sym_visibility";
  }

  // `mlir::detail::verifySymbol` only checks the inherent attribute, so it
  // never sees ours.
  static mlir::LogicalResult verifyTrait(mlir::Operation *op) {
    mlir::Attribute vis = op->getAttr(getVisibilityAttrName());
    if (!vis)
      return mlir::success();
    auto visStrAttr = llvm::dyn_cast<mlir::StringAttr>(vis);
    if (!visStrAttr)
      return op->emitOpError()
             << "requires visibility attribute '" << getVisibilityAttrName()
             << "' to be a string attribute, but got " << vis;
    if (!llvm::is_contained(
            llvm::ArrayRef<llvm::StringRef>{"public", "private", "nested"},
            visStrAttr.getValue()))
      return op->emitOpError()
             << "visibility expected to be one of [\"public\", \"private\", "
                "\"nested\"], but got "
             << visStrAttr;
    return mlir::success();
  }

  mlir::SymbolTable::Visibility getVisibility() {
    mlir::StringAttr vis =
        this->getOperation()->template getAttrOfType<mlir::StringAttr>(
            getVisibilityAttrName());
    if (!vis)
      return mlir::SymbolTable::Visibility::Public;
    return llvm::StringSwitch<mlir::SymbolTable::Visibility>(vis.getValue())
        .Case("private", mlir::SymbolTable::Visibility::Private)
        .Case("nested", mlir::SymbolTable::Visibility::Nested)
        .Default(mlir::SymbolTable::Visibility::Public);
  }

  void setVisibility(mlir::SymbolTable::Visibility vis) {
    mlir::Operation *op = this->getOperation();
    if (vis == mlir::SymbolTable::Visibility::Public) {
      op->removeAttr(getVisibilityAttrName());
      return;
    }
    assert((vis == mlir::SymbolTable::Visibility::Private ||
            vis == mlir::SymbolTable::Visibility::Nested) &&
           "unknown symbol visibility kind");
    llvm::StringRef visName =
        vis == mlir::SymbolTable::Visibility::Private ? "private" : "nested";
    op->setAttr(getVisibilityAttrName(),
                mlir::StringAttr::get(op->getContext(), visName));
  }
};

// Marker trait for operations that can be flow endpoints (e.g., TileOp, CoreOp,
// MemOp)
template <typename ConcreteType>
struct IsFlowEndPoint : mlir::OpTrait::TraitBase<ConcreteType, IsFlowEndPoint> {
};

class TileOp;
class RouteEndpointOp;

uint32_t getShimBurstLengthBytes(const AIE::AIETargetModel &tm,
                                 uint32_t burstLength);
uint32_t getShimBurstLengthEncoding(const AIE::AIETargetModel &tm,
                                    uint32_t burstLength);

// Looks up a name, falling back to a scan for the `sym_name` attribute.
// `aie.buffer`, `aie.external_buffer`, `aie.lock` and `aie.dma` are referred to
// by name but define an SSA value, so they cannot be `Symbol` ops and
// `mlir::SymbolTable` does not find them.
mlir::Operation *lookupNamedOpIn(mlir::Operation *symbolTableOp,
                                 mlir::StringAttr name);
mlir::Operation *lookupNamedOpIn(mlir::Operation *symbolTableOp,
                                 llvm::StringRef name);
// Looks in the symbol table nearest to (or at) `from`.
mlir::Operation *lookupNamedOp(mlir::Operation *from, mlir::StringAttr name);
mlir::Operation *lookupNamedOp(mlir::Operation *from, llvm::StringRef name);

template <typename OpTy, typename NameT>
OpTy lookupNamedOpIn(mlir::Operation *symbolTableOp, NameT name) {
  return llvm::dyn_cast_if_present<OpTy>(lookupNamedOpIn(symbolTableOp, name));
}

template <typename OpTy, typename NameT>
OpTy lookupNamedOp(mlir::Operation *from, NameT name) {
  return llvm::dyn_cast_if_present<OpTy>(lookupNamedOp(from, name));
}

// `lookupNamedOpIn` indexed once, for resolving many names in a symbol table
// whose named ops do not change meanwhile.
class NamedOpTable {
public:
  explicit NamedOpTable(mlir::Operation *symbolTableOp);

  mlir::Operation *lookup(mlir::StringAttr name) const {
    return ops.lookup(name);
  }
  template <typename OpTy>
  OpTy lookup(mlir::StringAttr name) const {
    return llvm::dyn_cast_if_present<OpTy>(lookup(name));
  }

  // "<prefix><n>" for the first n from `counter` up that no op in the table
  // has. `counter` moves past n, so names drawn from one counter differ
  // although the table does not record them.
  std::string uniqueName(llvm::StringRef prefix, unsigned &counter) const;

private:
  mlir::MLIRContext *context;
  llvm::DenseMap<mlir::StringAttr, mlir::Operation *> ops;
};

// The NamedOpTables of several symbol tables, each indexed on first use, as
// mlir::SymbolTableCollection is for symbols.
class NamedOpTableCollection {
public:
  NamedOpTable &getTable(mlir::Operation *symbolTableOp) {
    return tables.try_emplace(symbolTableOp, symbolTableOp).first->second;
  }
  template <typename OpTy>
  OpTy lookupIn(mlir::Operation *symbolTableOp, mlir::StringAttr name) {
    return getTable(symbolTableOp).lookup<OpTy>(name);
  }

private:
  llvm::DenseMap<mlir::Operation *, NamedOpTable> tables;
};

mlir::LogicalResult
verifyOffsetSizeAndStrideOp(mlir::OffsetSizeAndStrideOpInterface op);

// custom<TypedDynamicIndexList>($values, $integers, type($values)): the
// upstream custom<DynamicIndexList> with an optional type on each SSA entry,
// `%v` for i64 and `%v : type` otherwise.
mlir::ParseResult parseTypedDynamicIndexList(
    mlir::OpAsmParser &parser,
    llvm::SmallVectorImpl<mlir::OpAsmParser::UnresolvedOperand> &values,
    mlir::DenseI64ArrayAttr &integers,
    llvm::SmallVectorImpl<mlir::Type> &types);
void printTypedDynamicIndexList(mlir::OpAsmPrinter &printer,
                                mlir::Operation *op, mlir::OperandRange values,
                                llvm::ArrayRef<int64_t> integers,
                                mlir::TypeRange types);

} // namespace xilinx::AIE

namespace xilinx::AIE {
mlir::LogicalResult
myVerifyOffsetSizeAndStrideOp(mlir::OffsetSizeAndStrideOpInterface op);
template <typename ConcreteOp>
struct MyOffsetSizeAndStrideOpInterfaceTrait
    : public ::mlir::detail::OffsetSizeAndStrideOpInterfaceTrait<ConcreteOp> {
  static ::mlir::LogicalResult verifyTrait(::mlir::Operation *op) {
    return myVerifyOffsetSizeAndStrideOp(
        ::mlir::cast<::mlir::OffsetSizeAndStrideOpInterface>(op));
  }
};

struct MyOffsetSizeAndStrideOpInterface
    : ::mlir::OffsetSizeAndStrideOpInterface {
  template <typename ConcreteOp>
  struct Trait : public MyOffsetSizeAndStrideOpInterfaceTrait<ConcreteOp> {};
};
} // namespace xilinx::AIE

// Include dialect declarations such as parseAttributes, parseType
#include "aie/Dialect/AIE/IR/AIEDialect.h.inc"

namespace xilinx::AIE {

void registerAIETranslations();

} // namespace xilinx::AIE

////////////////////////////////////////////////////////////////////////////////
/////////////////////// Custom Types for the Dialect ///////////////////////////
////////////////////////////////////////////////////////////////////////////////

#define GET_TYPEDEF_CLASSES
#include "aie/Dialect/AIE/IR/AIETypes.h.inc"

////////////////////////////////////////////////////////////////////////////////
// Custom Attributes ///////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////

#define GET_ATTRDEF_CLASSES
#include "aie/Dialect/AIE/IR/AIEAttrs.h.inc"

// Interfaces come after the attributes and types their methods traffic in.
#include "aie/Dialect/AIE/IR/AIEInterfaces.h.inc"

////////////////////////////////////////////////////////////////////////////////
//////////////////// Custom Operations for the Dialect /////////////////////////
////////////////////////////////////////////////////////////////////////////////

namespace xilinx::AIE {

WireBundle getConnectingBundle(WireBundle dir);

#define GENERATE_TO_STRING(TYPE_WITH_INSERTION_OP)                             \
  friend std::string to_string(const TYPE_WITH_INSERTION_OP &s) {              \
    std::ostringstream ss;                                                     \
    ss << s;                                                                   \
    return ss.str();                                                           \
  }

using Port = struct Port {
  WireBundle bundle;
  int channel;

  bool operator==(const Port &rhs) const {
    return std::tie(bundle, channel) == std::tie(rhs.bundle, rhs.channel);
  }

  bool operator!=(const Port &rhs) const { return !(*this == rhs); }

  bool operator<(const Port &rhs) const {
    return std::tie(bundle, channel) < std::tie(rhs.bundle, rhs.channel);
  }

  friend std::ostream &operator<<(std::ostream &os, const Port &port) {
    os << "(";
    os << stringifyWireBundle(port.bundle).str();
    os << ": " << std::to_string(port.channel) << ")";
    return os;
  }

  GENERATE_TO_STRING(Port)

  friend llvm::raw_ostream &operator<<(llvm::raw_ostream &os,
                                       const Port &port) {
    os << to_string(port);
    return os;
  }
};

/// The switchbox input driven by an output's physical wire, with the channel
/// preserved. Switch512/Switch32 bridge a tile's two switches, so they link to
/// the same tile. Endpoint bundles have no wire and return nullopt. This
/// describes geometry, not device bounds or port availability, which callers
/// validate.
std::optional<std::pair<TileID, Port>> getLinkedInput(TileID tile, Port output);

/// getLinkedInput, restricted to tiles on the device.
std::optional<std::pair<TileID, Port>>
getConnectingWireEndpoint(const AIETargetModel &targetModel, TileID tile,
                          Port port);

using Connect = struct Connect {
  Port src;
  Port dst;

  bool operator==(const Connect &rhs) const {
    return std::tie(src, dst) == std::tie(rhs.src, rhs.dst);
  }

  bool operator!=(const Connect &rhs) const { return !(*this == rhs); }

  bool operator<(const Connect &rhs) const {
    return std::tie(src, dst) < std::tie(rhs.src, rhs.dst);
  }
};

using DMAChannel = struct DMAChannel {
  DMAChannelDir direction;
  int channel;

  bool operator==(const DMAChannel &rhs) const {
    return std::tie(direction, channel) == std::tie(rhs.direction, rhs.channel);
  }
};

const AIETargetModel &getTargetModel(mlir::Operation *op);
const AIETargetModel &getTargetModel(AIEDevice device);

/// Which of `a`'s and `b`'s memory modules both tiles can address.
AIETargetModel::SharedMemory sharedMemory(TileOp a, TileOp b);

mlir::ParseResult
parseObjectFifoProducerTile(mlir::OpAsmParser &parser,
                            mlir::OpAsmParser::UnresolvedOperand &operand,
                            BDDimLayoutArrayAttr &dimensions);

void printObjectFifoProducerTile(mlir::OpAsmPrinter &printer,
                                 mlir::Operation *op, mlir::Value operand,
                                 BDDimLayoutArrayAttr dimensions);

mlir::ParseResult parseDMAStartChannel(mlir::OpAsmParser &parser,
                                       mlir::Attribute &channel);

void printDMAStartChannel(mlir::OpAsmPrinter &printer, mlir::Operation *op,
                          mlir::Attribute channel);

mlir::ParseResult
parseObjectFifoAcquireObjects(mlir::OpAsmParser &parser,
                              ObjectFifoPortAttr &port,
                              llvm::SmallVectorImpl<mlir::Type> &objects);

void printObjectFifoAcquireObjects(mlir::OpAsmPrinter &printer,
                                   mlir::Operation *op, ObjectFifoPortAttr port,
                                   mlir::TypeRange objects);

mlir::ParseResult parseObjectFifoReleaseCount(mlir::OpAsmParser &parser,
                                              ObjectFifoPortAttr &port,
                                              mlir::IntegerAttr &size);

void printObjectFifoReleaseCount(mlir::OpAsmPrinter &printer,
                                 mlir::Operation *op, ObjectFifoPortAttr port,
                                 mlir::IntegerAttr size);

mlir::ParseResult parseObjectFifoConsumerTiles(
    mlir::OpAsmParser &parser,
    llvm::SmallVectorImpl<mlir::OpAsmParser::UnresolvedOperand> &tiles,
    BDDimLayoutArrayArrayAttr &dimensions);

void printObjectFifoConsumerTiles(mlir::OpAsmPrinter &printer,
                                  mlir::Operation *op, mlir::OperandRange tiles,
                                  BDDimLayoutArrayArrayAttr dimsPerTileAttr);

mlir::ParseResult
parseFlowVias(mlir::OpAsmParser &parser,
              llvm::SmallVectorImpl<mlir::OpAsmParser::UnresolvedOperand> &vias,
              mlir::DenseI32ArrayAttr &ingressBundles,
              mlir::DenseI32ArrayAttr &ingressChannels,
              mlir::DenseI32ArrayAttr &egressBundles,
              mlir::DenseI32ArrayAttr &egressChannels);

void printFlowVias(mlir::OpAsmPrinter &printer, mlir::Operation *op,
                   mlir::OperandRange vias,
                   mlir::DenseI32ArrayAttr ingressBundles,
                   mlir::DenseI32ArrayAttr ingressChannels,
                   mlir::DenseI32ArrayAttr egressBundles,
                   mlir::DenseI32ArrayAttr egressChannels);

int32_t getBufferBaseAddress(mlir::Operation *bufOp);

// The banks a memref's address space names (5-8 one bank each, 9-14 a pair),
// or none.
llvm::SmallVector<int, 2> banksFromMemorySpace(mlir::Type type);

// Trace Event Value Parsing/Printing (handles both string and typed enums)
mlir::ParseResult parseTraceEvent(mlir::AsmParser &parser,
                                  mlir::Attribute &result);
void printTraceEventEnum(mlir::AsmPrinter &printer, mlir::Attribute attr);

} // namespace xilinx::AIE

namespace xilinx::AIE {

// A draining walk over a whole stream of objects rather than one of them:
// output `j` walks `inner` from object `advance * j - top` on, reading `span`
// consecutive objects through the inner dimension `rowDim` steps by one
// object (none when `span` is 1); the `top` objects before the first and
// `bottom` past the last of `objects` read as zeros.
struct StreamWindow {
  int64_t objectSize;
  int64_t outputs;
  int64_t advance;
  int64_t span;
  int64_t top;
  int64_t bottom;
  int64_t objects;
  int64_t rowDim;
  llvm::SmallVector<BDDimLayoutAttr> inner;

  // Elements each output moves.
  int64_t transfer() const;
};

// Where a tile sits, if known: a placed tile's coordinates, or a placer's
// current position for a logical one.
using TilePositions = llvm::function_ref<std::optional<TileID>(mlir::Value)>;

// A link participant other than the pool's owner whose aie.objectfifo.allocate
// may share the link's pool: its tiles, and the objects of its end off the
// link's tile.
struct LinkPoolSharer {
  mlir::Value producer;
  mlir::Value consumer;
  mlir::Value delegate;
  int64_t depth;
};

// What sizes a link's pool wherever tiles sit (ObjectFifoLinkOp::getPoolPlan):
// the depth without sharers, and each participant that may share it.
struct LinkPoolPlan {
  mlir::Value linkTile;
  int64_t depth;
  llvm::SmallVector<LinkPoolSharer> sharers;
  // The pool's depth where `positions` puts the tiles: a sharer counts where
  // ObjectFifoCreateOp::allocatedHome finds it a home on the link's tile.
  int64_t depthAt(const AIETargetModel &target, TilePositions positions) const;
};

// One descriptor of the chain a DMA end moves a selected segment by
// (ObjectFifoDmaEndpointOp::getSegmentChain): where in the segment it starts,
// the elements it moves, and the dimensions it walks them by, if any.
struct SegmentPiece {
  int64_t offset;
  int64_t size;
  BDDimLayoutArrayAttr dimensions;
};

// The DMA end aie-objectfifo-split gives a fifo on one tile, known before
// placement.
struct PlannedDmaEnd {
  // BD ids the end takes, as ObjectFifoDmaEndpointOp::getNumBDs counts them.
  int64_t bds;
  // The pool this end walks.
  mlir::Operation *pool;
  // Tells a fifo's own consumer pools on the same tile apart.
  int id;
  // The pool's depth. Walked whole, a pool's ends take one BD id each.
  int64_t depth;
  // Whether one BD per side can walk the pool whole.
  bool walkable;
  // Bytes in each of the pool's objects.
  int64_t objectBytes;
  // Objects the split lays contiguously in one buffer; zero if none do.
  int64_t contiguousObjects;
  // The DMA channel the end pins, if any.
  std::optional<int> channel;
};

// Why a fifo's objects cannot be its link's pool's objects
// (ObjectFifoCreateOp::linkPoolMisfit).
enum class LinkPoolMisfit {
  None,
  // The pool's owner has another object type, and the fifo's objects are not
  // its segment of the pool's (a join's input, a distribute's output).
  ObjectType,
  // The fifo has initial objects, but the pool starts with its owner's.
  InitialValues,
  // A merge's inputs take turns filling the pool through one DMA end.
  MergeInput,
  // A dispatch's outputs take turns draining the pool through one DMA end.
  DispatchOutput,
  // The fifo is one link's output and another's input.
  BetweenLinks,
};

// One output of a StreamWindow: the first object it reads, counting the `top`
// zero objects, and the lock units it takes before and gives back after.
struct StreamWindowStep {
  int64_t first;
  int64_t acquire;
  int64_t release;
};

} // namespace xilinx::AIE

// include TableGen generated Op definitions
#define GET_OP_CLASSES
#include "aie/Dialect/AIE/IR/AIEOps.h.inc"

namespace xilinx::AIE {

// Whether a core on `tile` acquires or releases `fifo` through `port`, so
// the split gives that end a core endpoint.
bool hasCoreAccess(DeviceOp device, mlir::Value tile, ObjectFifoCreateOp fifo,
                   ObjectFifoPort port);

// The endpoints `end`'s `turns` names, each once, in order of first turn;
// none when it takes no turns.
llvm::SmallVector<ObjectFifoDmaEndpointOp>
turnEndpoints(ObjectFifoDmaEndpointOp end);

// Passes a chain of turns is unrolled for, given each end's turns a pass and
// descriptors: until every end is back at its first descriptor. An end on a
// contiguous pool, given 0 descriptors, takes as many as its turns need.
int64_t turnPasses(llvm::ArrayRef<std::pair<int64_t, int64_t>> ends);

// Whether packets leave `master` of `tile` with their header: not into a DMA,
// nor down the shim's South to one, unless `keep` says.
bool keepsPktHeader(TileID tile, Port master, std::optional<bool> keep);

// Whether a route asking for `header`, null for no preference, carries
// packet headers: aie-assign-packet-ids gives one to every route asking for
// none when `packetSwDefault` (its packet-sw-objFifos) is set.
inline bool isPacketSwitched(PacketInfoAttr header, bool packetSwDefault) {
  return header || packetSwDefault;
}

// Whether `bundle` links a switchbox to a neighbouring one.
inline bool isDirectional(WireBundle bundle) {
  return bundle == WireBundle::North || bundle == WireBundle::South ||
         bundle == WireBundle::East || bundle == WireBundle::West;
}

void collectTiles(DeviceOp &device,
                  llvm::DenseMap<TileID, mlir::Operation *> &tiles);

void collectBuffers(
    DeviceOp &device,
    llvm::DenseMap<mlir::Operation *, llvm::SmallVector<BufferOp, 4>> &buffers);

// Returns true when a BDDimLayoutAttr array (outermost-first) describes a
// contiguous row-major scan: innermost stride == 1 and each outer stride
// equals the product of all inner sizes.  Used by DMABDOp verification and
// canonicalization to allow natural ND forms on shim tiles that will be
// linearized by the compiler.
bool isContiguousBDTransfer(llvm::ArrayRef<BDDimLayoutAttr> dims);

// The elements a BD streaming `dims` with `pads` sends, each dimension widened
// by its padding; `fallback` unless it has both.
int64_t paddedSize(llvm::ArrayRef<BDDimLayoutAttr> dims,
                   llvm::ArrayRef<BDPadLayoutAttr> pads, int64_t fallback);

// Bytes one value of `type` takes under `layout`.
int64_t getMemRefSizeInBytes(mlir::MemRefType type,
                             const mlir::DataLayout &layout);

// The dimensions aie-normalize-dma-bd-dims leaves a constant BD with, given its
// dimensions (outermost first) and its length in elements: none when it
// becomes one linear transfer, else its size-1 dimensions dropped. nullopt
// when it stays as written: no size-1 dimension, or a length that is not the
// dimensions' product (a leading repeat outside the length).
std::optional<llvm::SmallVector<BDDimLayoutAttr>>
normalizedBDDims(llvm::ArrayRef<BDDimLayoutAttr> dims, int64_t len);

// The elements each descriptor of a chain moving `elements` of `element` on a
// tile of `type` takes, and how many: equal pieces of whole address granules,
// none past one descriptor's length. One, for an element with no bit width.
std::pair<int64_t, int64_t> descriptorChain(const AIETargetModel &target,
                                            AIETileType type, int64_t elements,
                                            mlir::Type element);

// A walk split into a chain of descriptors (walkChain): where each starts,
// and the dimensions each walks; with no offsets, why none walks it.
struct WalkChain {
  llvm::SmallVector<int64_t> offsets;
  llvm::SmallVector<BDDimLayoutAttr> inner;
  std::string why;
};

// The descriptors a walk by `dims` (outermost first) moving `length`
// `element`s takes on a tile of `type` where one descriptor cannot, the walk
// too deep or too long: one per index of the fewest outer dimensions that
// leave the rest one descriptor's, each starting at that index's offset and
// walking the rest. Dimensions of one size go first. None when one descriptor
// walks it as written; no offsets when none can. A walk of only dimensions of
// one size moves its `length` elements along its outermost's stride at any
// depth: in order at a stride of 0 or 1 (the lowerings step a stride of 0 as
// 1), else in one dimension of `length` steps, for 32-bit elements only.
std::optional<WalkChain> walkChain(const AIETargetModel &target,
                                   AIETileType type,
                                   llvm::ArrayRef<BDDimLayoutAttr> dims,
                                   mlir::Type element, int64_t length);

// The byte size of `lengthUnit` elements of `buffer`, checked to be a multiple
// of 16 bytes whose word count fits a 32-bit BD length.
mlir::FailureOr<int64_t> getLengthUnitBytes(mlir::Operation *op,
                                            int64_t lengthUnit,
                                            mlir::BaseMemRefType buffer);

// Validate a BD's runtime length (`length_parameter`, see aie.dma_bd) against
// its static pattern, shared by aie.dma_bd and aiex.npu.dma_memcpy_nd.
// `lenElems` is the static length of one iteration, in elements. `contiguous`
// says the BD is lowered in linear mode; otherwise the added length continues
// the third dimension as placed by placeRuntimeLengthDimension, so
// `innerSizes` (the three innermost sizes, innermost-first) must give it a
// size above one and a row that divides the length unit.
mlir::LogicalResult verifyLengthParameter(mlir::Operation *op,
                                          std::optional<int64_t> lengthUnit,
                                          mlir::BaseMemRefType buffer,
                                          std::optional<int64_t> lenElems,
                                          bool contiguous,
                                          llvm::ArrayRef<int64_t> innerSizes);

// The added length of a runtime-length BD steps the third dimension. When that
// dimension has size one, its stride is not encoded, so a pattern stepping
// rows in its second dimension is lowered with them in the third instead and
// the second left at size one. `sizes` and `strides` are innermost-first and
// hold at least three dimensions.
void placeRuntimeLengthDimension(llvm::MutableArrayRef<int64_t> sizes,
                                 llvm::MutableArrayRef<int64_t> strides);

// Validate the tile a runtime-length BD is lowered on: an AIE2/AIE2P shim NOC
// tile whose BD buffer length is a whole 32-bit register, which the firmware
// update adds to.
mlir::LogicalResult verifyLengthParameterTile(mlir::Operation *op,
                                              const AIETargetModel &targetModel,
                                              int col, int row);

// Validate the sender-side out_of_order_id field on a single BD. Callable from
// the AIEX dialect, whose runtime-sequence task BDs skip DMABDOp::verify.
mlir::LogicalResult
verifyDMABDOutOfOrderId(DMABDOp bd, bool packetEnabledByContext = false);

// Validate a BD's iteration attribute against its tile type's iteration and
// step fields. Callable from the AIEX dialect, like verifyDMABDOutOfOrderId.
mlir::LogicalResult verifyDMABDIteration(DMABDOp bd, AIETileType tileType);

// Below allocation a packet header is only useful once its id is assigned.
// `what` names the attribute in the diagnostic. Callable from the AIEX
// dialect, whose runtime ops carry the same header.
mlir::LogicalResult verifyAssignedPacket(mlir::Operation *op,
                                         PacketInfoAttr packet,
                                         llvm::StringRef what = "packet");

// `channel` names one of `tile`'s DMA channels in `dir`. Callable from the
// AIEX dialect.
mlir::LogicalResult verifyDMAChannelIndex(mlir::Operation *op, TileLike tile,
                                          DMAChannelDir dir, int64_t channel);

// As verifyDMAChannelIndex, and the tile has a DMA: a shim PL tile has none.
mlir::LogicalResult verifyDMAChannel(mlir::Operation *op, TileLike tile,
                                     DMAChannelDir dir, int64_t channel);
// As above, for the tile at (`col`, `row`).
mlir::LogicalResult verifyDMAChannel(mlir::Operation *op,
                                     const AIETargetModel &targetModel, int col,
                                     int row, DMAChannelDir dir,
                                     int64_t channel);
// Check the tile has the ControlMM2S/TraceS2MM channel; data directions pass.
mlir::LogicalResult
verifyControlOrTraceDMAChannel(mlir::Operation *op,
                               const AIETargetModel &targetModel, int col,
                               int row, DMAChannelDir dir, int64_t channel);
// As above; an unplaced tile passes.
mlir::LogicalResult verifyControlOrTraceDMAChannel(mlir::Operation *op,
                                                   TileLike tile,
                                                   DMAChannelDir dir,
                                                   int64_t channel);

// Validate an out-of-order S2MM channel and its receive BDs.
mlir::LogicalResult
verifyOutOfOrderChannel(mlir::Operation *op, DMAChannelDir dir, bool outOfOrder,
                        llvm::ArrayRef<DMABDOp> bds,
                        bool packetEnabledByContext = false);

// Validate the use_locks of one BD block and return them. A BD has one acquire
// field and one release field; by convention the block uses either no lock or
// both, except that an out-of-order BD may release alone, and any BD may use
// one alone with SupportsOneSidedBdLocks. Either result is null when the block
// has no such lock.
mlir::LogicalResult verifyBdLockPair(mlir::Block &block, bool outOfOrder,
                                     UseLockOp &acquire, UseLockOp &release);

// The stream window `dims` (outermost first) and `pads` (`(top, bottom)` on
// the outermost dimension only) describe over objects of `objectSize`
// elements. The outermost dimension steps whole objects between outputs; at
// most one inner dimension steps whole objects, by one; the others stay
// within an object. Fills `window` on success.
mlir::LogicalResult
inferStreamWindow(llvm::ArrayRef<BDDimLayoutAttr> dims,
                  llvm::ArrayRef<BDPadLayoutAttr> pads, int64_t objectSize,
                  llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
                  StreamWindow &window);

// Each output's step: it takes the objects up to the newest it reads and gives
// back those no later output reads, the last one all that are left.
llvm::SmallVector<StreamWindowStep> streamWindowSteps(const StreamWindow &w);

// BD ids already assigned within a tile's static DMA program (the
// aie.dma_bd chain(s) inside one DmaBody-implementing op: aie.mem,
// aie.memtile_dma, aie.shim_dma).
llvm::SmallVector<uint32_t> getAssignedBdIds(DmaBody program);

// Fails, with an error on each, if a dma_start in `device` still names a route
// endpoint in place of a channel index. For passes and translations that need
// the index, which aie-objectfifo-allocate assigns.
mlir::LogicalResult verifyDMAChannelsResolved(DeviceOp device);

} // namespace xilinx::AIE

namespace llvm {
// Functions hash just like pointers.
template <>
struct DenseMapInfo<xilinx::AIE::ObjectFifoAcquireOp> {
  static unsigned getHashValue(xilinx::AIE::ObjectFifoAcquireOp val) {
    return hash_value(val.getAsOpaquePointer());
  }

  static bool isEqual(xilinx::AIE::ObjectFifoAcquireOp lhs,
                      xilinx::AIE::ObjectFifoAcquireOp rhs) {
    return lhs == rhs;
  }
};
} // namespace llvm

namespace llvm {
// Functions hash just like pointers.
template <>
struct DenseMapInfo<xilinx::AIE::ObjectFifoCreateOp> {
  static unsigned getHashValue(xilinx::AIE::ObjectFifoCreateOp val) {
    return hash_value(val.getAsOpaquePointer());
  }

  static bool isEqual(xilinx::AIE::ObjectFifoCreateOp lhs,
                      xilinx::AIE::ObjectFifoCreateOp rhs) {
    return lhs == rhs;
  }
};

template <>
struct DenseMapInfo<xilinx::AIE::DMAChannel> {
  using FirstInfo = DenseMapInfo<xilinx::AIE::DMAChannelDir>;
  using SecondInfo = DenseMapInfo<int>;

  static unsigned getHashValue(const xilinx::AIE::DMAChannel &d) {
    return detail::combineHashValue(FirstInfo::getHashValue(d.direction),
                                    SecondInfo::getHashValue(d.channel));
  }

  static bool isEqual(const xilinx::AIE::DMAChannel &lhs,
                      const xilinx::AIE::DMAChannel &rhs) {
    return lhs == rhs;
  }
};

template <>
struct DenseMapInfo<xilinx::AIE::Port> {
  using FirstInfo = DenseMapInfo<xilinx::AIE::WireBundle>;
  using SecondInfo = DenseMapInfo<int>;

  static unsigned getHashValue(const xilinx::AIE::Port &d) {
    return detail::combineHashValue(FirstInfo::getHashValue(d.bundle),
                                    SecondInfo::getHashValue(d.channel));
  }

  static bool isEqual(const xilinx::AIE::Port &lhs,
                      const xilinx::AIE::Port &rhs) {
    return lhs == rhs;
  }
};

} // namespace llvm

template <>
struct std::less<xilinx::AIE::Port> {
  bool operator()(const xilinx::AIE::Port &a,
                  const xilinx::AIE::Port &b) const {
    return a.bundle == b.bundle ? a.channel < b.channel : a.bundle < b.bundle;
  }
};

template <>
struct std::hash<xilinx::AIE::Port> {
  std::size_t operator()(const xilinx::AIE::Port &p) const noexcept {
    std::size_t h1 = std::hash<xilinx::AIE::WireBundle>{}(p.bundle);
    std::size_t h2 = std::hash<int>{}(p.channel);
    return h1 ^ h2 << 1;
  }
};

#endif
