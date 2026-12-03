//===- AIEUtils.h -----------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2025 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef AIEX_UTILS_H
#define AIEX_UTILS_H

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIEX/IR/AIEXDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/DenseMap.h"

#include "llvm/Support/raw_ostream.h"

#include <map>

using namespace mlir;

namespace xilinx {
namespace AIEX {

// The private constant `memref.global`s holding a device's blockwrite payloads:
// one per distinct payload, each new one named `<prefix><n>` past every symbol
// of that form the device held when the table was made. It holds op handles,
// so it lives no longer than one rewrite of the device.
class BlockwriteData {
public:
  BlockwriteData(AIE::DeviceOp dev, llvm::StringRef prefix);

  // The global holding `words`, created at `builder`'s insertion point if the
  // device has none.
  memref::GlobalOp getOrCreate(OpBuilder &builder, mlir::Location loc,
                               ArrayRef<uint32_t> words);

  AIE::DeviceOp getDevice() const { return dev; }

private:
  AIE::DeviceOp dev;
  std::string prefix;
  llvm::DenseMap<mlir::Attribute, memref::GlobalOp> byValue;
  unsigned nextId = 0;
};

// Result of tracing through supported view/cast operations to a block argument
// for traceSubviewToBlockArgument function.
struct SubviewTraceResult {
  BlockArgument rootArg;
  int64_t offsetInBytes;
};

// Trace through memref.subview, memref.view, memref.cast, and
// memref.reinterpret_cast operations until the referenced SSA value is a block
// argument.
//
// Returns the root block argument and cumulative byte offset, or std::nullopt
// if the chain doesn't lead to a block argument or contains unsupported ops.
//
// This function checks that all subviews remain static and contiguous. A
// memref.view must have a constant byte shift and no dynamic result sizes.
std::optional<SubviewTraceResult> traceSubviewToBlockArgument(Value value);

// Index of `arg` among the host buffers of its runtime sequence.
//
// The host passes one buffer per memref argument. Scalar arguments travel in
// the instruction stream and occupy no buffer slot. The block-argument number
// therefore over-counts them. Returns nullopt when `arg` is not a memref.
std::optional<unsigned> getHostBufferArgIndex(BlockArgument arg);

// The number of host buffers `block`'s arguments take: its memref arguments.
unsigned getHostBufferCount(Block &block);

// The bytes one step of a BD address field covers on tile (`col`, `row`):
// a shim NOC BD addresses bytes, others the address-generation granule.
uint64_t getBdAddressUnit(const AIE::AIETargetModel &targetModel, int col,
                          int row);

// Emit an `aiex.npu.update_from_scratchpad` op that adds the runtime offset
// (held in the scratchpad slot referenced by `bdOp`'s
// `offset_state_table_idx` attribute, in elements of `bufType`) into the
// address field of the BD at `registerAddr` on tile (`col`, `row`).
// `staticByteAddress` is the buffer's address the BD was written with, where
// known, and `lengthField` the value of its length field, an i32 where it is
// known only at run time.
LogicalResult emitUpdateBdAddressFromOffsetParameter(
    OpBuilder &builder, Operation *bdOp, BaseMemRefType bufType,
    uint64_t registerAddr, const AIE::AIETargetModel &targetModel, int col,
    int row, std::optional<uint64_t> staticByteAddress = std::nullopt,
    OpFoldResult lengthField = {});

// Emit an `aiex.npu.update_from_scratchpad` op that adds the runtime length
// (held in the scratchpad slot referenced by `bdOp`'s
// `length_state_table_idx` attribute, times `lengthUnit` elements of
// `bufType`) into the buffer length register of BD `bdId` on tile
// (`col`, `row`), which the firmware counts in 32-bit words. Fails if the tile
// does not support a runtime length.
LogicalResult
emitUpdateBdLengthFromParameter(OpBuilder &builder, Operation *bdOp,
                                BaseMemRefType bufType, int64_t lengthUnit,
                                const AIE::AIETargetModel &targetModel, int col,
                                int row, int bdId);

// The configures a DMA task value can come from. A task carried through
// runtime control flow is an scf.for iter_arg or an scf.for/scf.if result
// rather than a configure result; this walks such a value back through every
// region-branch operand that can feed it (a loop's init and back-edge, each
// branch's yield), at any nesting depth. Each configure is listed once.
// Returns false if some path ends at a value that is not a configure result.
bool getReachableConfigures(Value task,
                            SmallVectorImpl<DMAConfigureTaskOp> &configures);

// The one configure a task value can come from, through runtime control flow
// as above, or null if there is none or more than one.
DMAConfigureTaskOp getUniqueReachableConfigure(Value task);

// The tile a runtime-sequence DMA op programs: an aiex.dma_configure_task's
// own, or for an aiex.dma_configure_task_for or aiex.npu.dma_memcpy_nd, the
// tile of the shim DMA allocation or route endpoint its symbol names, or the
// shim end of the objectFIFO it names before allocation. Logical before
// placement; null for any other op or symbol.
Operation *getRuntimeDmaTile(Operation *op, SymbolTable &symbols);

// Calls `fn` with each tile of `device` whose DMA channels may send
// task-complete tokens to a controller: every shim tile, and the tile of each
// runtime task or queue push that asks for a token. A tile may come more than
// once.
void forEachTokenIssuingTile(AIE::DeviceOp device,
                             llvm::function_ref<void(AIE::TileID)> fn);

// Calls `pinned` for each BD id the runtime sequences of `device` fix at
// compile time, in IR order, with the tile getRuntimeDmaTile gives; a static BD
// on that tile must not take one. `channel` and its direction `dir` are unset
// until allocation.
void forEachRuntimePinnedBdId(
    AIE::DeviceOp device,
    llvm::function_ref<void(Operation *op, Operation *tile,
                            std::optional<int> channel,
                            std::optional<AIE::DMAChannelDir> dir, int32_t id)>
        pinned);

// How many times `op` runs when its core, or runtime sequence, runs to
// completion: the product of the static trip counts of the `scf.for` loops
// around it, whatever their size. Anything else between the op and the core,
// an `scf.if`, an `scf.while` (forever included), a loop with dynamic bounds,
// a block reached by branching or a product that overflows, makes it unknown.
std::optional<int64_t> staticExecutions(Operation *op);

// Bytes as a linear form in a sequence's scratchpad parameters, each at least
// 0: the constant at key -1, each parameter's coefficient at its state-table
// index.
using Volume = std::map<int64_t, int64_t>;

// Whether a * scaleA <= b * scaleB whatever values the parameters take.
bool atMost(const Volume &a, int64_t scaleA, const Volume &b, int64_t scaleB);

// Whether `bytes` is a multiple of `granule` (when nonzero) whatever values the
// parameters take.
bool wholeGranules(const Volume &bytes, int64_t granule);

// Why the bytes a shim input sent may not all be proven taken by the bytes its
// consumed_by output received.
enum class Unbalanced {
  No,
  // A push of either moves bytes no count follows: a parameter not held
  // non-negative, a chain, or a loop of a dynamic-pool sequence.
  Unsized,
  // Other traffic shares their channels.
  Traffic,
  // The input moves more than the output proves taken.
  Excess,
  // The output may end partway through an object of the join its proof
  // passes, whose later segments it has then taken less of.
  PartGranule,
};

// Whether `in` bytes sent through a shim input are all taken once `out` bytes
// came through `proof`'s output: No, PartGranule or Excess.
Unbalanced balanceUnder(AIE::ConsumedByAttr proof, const Volume &in,
                        const Volume &out);

// Whether `op`, or an op nested in it, names the objectFIFO `fifo` by symbol,
// or a route end of it once it is split.
bool namesFifo(Operation *op, StringRef fifo, SymbolTableCollection &symbols);

// Whether a runtime sequence of a device that configures or loads `device`
// in any of its sequences, while the array may hold it, does more than run
// `device`'s own sequences and compute pure values. The array may hold it in
// a configure region for it, after that region until the next configure or
// load, and before a sequence's first configure or load (or throughout a
// sequence with none), where an earlier dispatch may have left it. An
// rtp_write, a write32, maskwrite32 or blockwrite, a control packet, a pushed
// task or a transfer there reaches the device's memory where none of its own
// sequences shows it, so nothing proven from them holds. Reads the whole
// module: call it from a module pass, never from a pass nested on a device,
// which aie-opt runs beside passes rewriting the other devices.
bool configuredFromOutside(AIE::DeviceOp device);

// One step of a runtime sequence that changes the array's configuration.
struct ConfigStep {
  Operation *op;
  // A PDI load, which resets the array unless the firmware skips it as the
  // PDI it loaded last.
  NpuLoadPdiOp load;
  // A reset the firmware never skips.
  bool resets = false;
  AIE::DeviceOp configures;
  // The DMA sending without end that keeps this reset under teardown, which
  // cannot drain it.
  Operation *undrained = nullptr;
};

// Verifies that a buffer resident on a global finds the data the last
// configuration holding that global left: no reset between them, unless the
// device's reset keeps data memory (ResetKeepsDataMemory). `steps` are
// `seq`'s, in program order; the array starts configured as `seq`'s own device,
// and the host runs `seq` again from its first step on each dispatch.
LogicalResult checkResidentsSurvive(AIE::RuntimeSequenceOp seq,
                                    ArrayRef<ConfigStep> steps);

// `device:sequence`, the name a host runs `seq` by.
std::string scratchpadCommandName(AIE::RuntimeSequenceOp seq);

// Whether `core` waits on a lock of its own for the host's scratchpad
// parameters (aiex-lower-scratchpad-parameters): as its
// `emit_parameter_sync_preamble` says, else where it reads or waits for them.
bool emitsParameterSyncPreamble(AIE::CoreOp core);

// Write params.txt for every `aiex.scratchpad_parameter` in `moduleOp`, one
// entry per line: `<num_parameters> <num_slots>`, then per parameter `<name>
// <state_table_idx> <type> <kind> <min> <max>`; `<num_joint_bounds>`, then per
// bound `<length> <offset> <length_step> <max>`; `<num_commands>`, then per
// command `<device>:<sequence> <num_read> <name>...`. A slot of "-" means no
// command reads the parameter. kind is core (shift-2 encoded), addr (raw) or
// repeat; "- -" bounds mean unbounded. A joint bound requires offset +
// length_step * length <= max. A command's slots are distinct; commands may
// share slots. See runtime_lib/test_lib/parameter_scratchpad.h for the parser.
void emitScratchpadParamsFile(mlir::ModuleOp moduleOp, llvm::raw_ostream &os);
} // namespace AIEX
} // namespace xilinx

#endif // AIEX_UTILS_H
