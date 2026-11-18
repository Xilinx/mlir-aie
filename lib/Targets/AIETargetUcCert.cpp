//===- AIETargetUcCert.cpp --------------------------------------*- C++ -*-===//
//
// Copyright (C) 2025 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "aie/Targets/AIETargets.h"

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIEX/IR/AIEXDialect.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Tools/mlir-translate/MlirTranslateMain.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/Path.h"

#include <map>
#include <set>
#include <vector>

using namespace mlir;
using namespace xilinx;
using namespace xilinx::AIE;
using namespace xilinx::AIEX;

// Emission ordering invariant: CERT jobs, pages, and the ops within a job are
// emitted in IR/textual order. `job_id` is a per-page-unique label and a
// firmware job-table key, NOT an execution/emission order (see CertJobOp docs).
// Within a page the firmware starts jobs in textual order; between pages on a
// uC execution is strictly sequential. Do not sort jobs/pages by job_id here.
// (attach_to_group groups are sorted by group_id, which is the uC index.)

namespace {

// The architecture named by the assembler's `.target` directive, or an empty
// string to emit none. The assembler checks the directive against its -t
// target. For AIE4 it also selects the control-code ELF layout, so the
// directive is required there. Architectures that assemble correctly without
// it emit none, which keeps their output unchanged.
StringRef certTargetName(const AIETargetModel &tm) {
  switch (tm.getTargetArch()) {
  case AIEArch::AIE4:
    return "aie4";
  case AIEArch::AIE1:
  case AIEArch::AIE2:
  case AIEArch::AIE2p:
  case AIEArch::AIE2ps:
    return "";
  }
  return "";
}

// NOP
void emitNop(CertNopOp op, std::string &text) { text += "  NOP\n"; }

// MASK_WRITE_32    0x6838000, 0x2, 0x2
void emitMaskWrite32(CertMaskWrite32Op op, std::string &text) {
  std::string s;
  llvm::raw_string_ostream ss(s);
  ss << "  MASK_WRITE_32          ";
  ss << llvm::format("0x%08x, ", op.getAddress());
  ss << llvm::format("0x%08x, ", op.getMask());
  ss << llvm::format("0x%08x\n", op.getValue());
  text += ss.str();
}

void emitMaskPoll32(CertMaskPoll32Op op, std::string &text) {
  std::string s;
  llvm::raw_string_ostream ss(s);
  ss << "  MASK_POLL_32           ";
  ss << llvm::format("0x%08x, ", op.getAddress());
  ss << llvm::format("0x%08x, ", op.getMask());
  ss << llvm::format("0x%08x\n", op.getValue());
  text += ss.str();
}

// WRITE_32               0x01A0634, 0x80000004
void emitWrite32(CertWrite32Op op, std::string &text) {
  std::string s;
  llvm::raw_string_ostream ss(s);
  ss << "  WRITE_32               ";
  ss << llvm::format("0x%08x, ", op.getAddress());
  ss << llvm::format("0x%08x\n", op.getValue());
  text += ss.str();
}

// uC_DMA_WRITE_DES_SYNC  @INPUT_row1_actor6_task6_ucbds
void emitUcDmaWriteDesSync(CertUcDmaWriteDesSyncOp op, std::string &text) {
  text += "  uC_DMA_WRITE_DES_SYNC  ";
  text += "@" + op.getSymbol().str() + "\n";
}

// READ_32                $r1, 0x00001000
void emitRead32(CertRead32Op op, std::string &text) {
  std::string s;
  llvm::raw_string_ostream ss(s);
  ss << "  READ_32                $r" << op.getValue() << ", ";
  ss << llvm::format("0x%08x\n", op.getAddress());
  text += ss.str();
}

// READ_32_D              $r0, $r1
void emitRead32D(CertRead32DOp op, std::string &text) {
  text += "  READ_32_D              $r" + std::to_string(op.getAddress()) +
          ", $r" + std::to_string(op.getValue()) + "\n";
}

// WRITE_32_D             1, 0x00000003, 0x00000005
// The flags byte has bit 0 set when the address is a register index and bit 1
// when the value is.
void emitWrite32D(CertWrite32DOp op, std::string &text) {
  unsigned flags =
      (op.getAddressIsReg() ? 1 : 0) | (op.getValueIsReg() ? 2 : 0);
  std::string s;
  llvm::raw_string_ostream ss(s);
  ss << "  WRITE_32_D             " << flags << ", ";
  ss << llvm::format("0x%08x, ", op.getAddress());
  ss << llvm::format("0x%08x\n", op.getValue());
  text += ss.str();
}

// SAVE_TIMESTAMPS        7
void emitSaveTimestamps(CertSaveTimestampsOp op, std::string &text) {
  text += "  SAVE_TIMESTAMPS        " + std::to_string(op.getUnqId()) + "\n";
}

// SAVE_REGISTER          0x00001000, 9
void emitSaveRegister(CertSaveRegisterOp op, std::string &text) {
  std::string s;
  llvm::raw_string_ostream ss(s);
  ss << "  SAVE_REGISTER          ";
  ss << llvm::format("0x%08x, ", op.getAddress());
  ss << op.getUnqId() << "\n";
  text += ss.str();
}

// UC_DMA_WRITE_DES       $r2, @chain0
void emitUcDmaWriteDes(CertUcDmaWriteDesOp op, std::string &text) {
  text += "  UC_DMA_WRITE_DES       $r" + std::to_string(op.getWaitHandle()) +
          ", @" + op.getSymbol().str() + "\n";
}

// WAIT_UC_DMA            $r2
void emitWaitUcDma(CertWaitUcDmaOp op, std::string &text) {
  text +=
      "  WAIT_UC_DMA            $r" + std::to_string(op.getWaitHandle()) + "\n";
}

// WAIT_TCTS              TILE_0_1, MEM_MM2S_0, 1
void emitWaitTCTS(CertWaitTCTSOp op, std::string &text) {
  uint32_t tileId = op.getTileId();
  uint32_t channelId = op.getChannelId();
  text += "  WAIT_TCTS              ";
  text += std::to_string(tileId) + ", ";
  text += std::to_string(channelId) + ", ";
  text += std::to_string(op.getTargetTcts()) + "\n";
}

// APPLY_OFFSET_57     @mem21_bd0, 1, 65535
void emitApplyOffset57(CertApplyOffset57Op op, std::string &text) {
  uint16_t num_entries = op.getNumEntries();
  uint16_t offset = op.getOffset();
  std::string s;
  llvm::raw_string_ostream ss(s);
  ss << "  APPLY_OFFSET_57        ";
  ss << "@" << op.getSymbol().str() << ", ";
  ss << num_entries << ", ";
  ss << offset << "\n";
  text += ss.str();
}

// LOCAL_BARRIER       $lb0, 2
void emitLocalBarrier(CertLocalBarrierOp op, std::string &text) {
  text += "  LOCAL_BARRIER          ";
  text +=
      "$" + stringifyCertLocalBarrierId(op.getLocalBarrierId()).str() + ", ";
  text += std::to_string(op.getNumParticipants()) + "\n";
}

// REMOTE_BARRIER      $rb3, 3
void emitRemoteBarrier(CertRemoteBarrierOp op, std::string &text) {
  text += "  REMOTE_BARRIER         ";
  text +=
      "$" + stringifyCertRemoteBarrierId(op.getRemoteBarrierId()).str() + ", ";
  text += std::to_string(op.getPartyMask()) + "\n";
}

// REL_ACQ_SYNC        0x0205720c, 0x02057004
void emitRelAcqSync(CertRelAcqSyncOp op, std::string &text) {
  std::string s;
  llvm::raw_string_ostream ss(s);
  ss << "  REL_ACQ_SYNC           ";
  ss << llvm::format("0x%08x, ", op.getRelAddress());
  ss << llvm::format("0x%08x\n", op.getAcqAddress());
  text += ss.str();
}

// LOAD_PDI            1, @device_config
void emitLoadPdi(CertLoadPdiOp op, std::string &text) {
  text += "  LOAD_PDI               ";
  text += std::to_string(op.getPdiId()) + ", ";
  text += "@" + op.getSymbol().str() + "\n";
}

// PREEMPT             0x0001, @save, @restore
void emitPreempt(CertPreemptOp op, std::string &text) {
  std::string s;
  llvm::raw_string_ostream ss(s);
  ss << "  PREEMPT                ";
  ss << llvm::format("0x%04x, ", op.getId());
  ss << "@" << op.getSaveSection().str() << ", ";
  ss << "@" << op.getRestoreSection().str() << "\n";
  text += ss.str();
}

// START_JOB 0
//   <body>
// END_JOB
LogicalResult emitJob(CertJobOp jobOp, std::string &text, std::string &data) {
  LogicalResult result = success();

  text += "START_JOB ";
  text += std::to_string(jobOp.getJobId()) + "\n";

  for (auto &o : jobOp.getBody().front()) {
    llvm::TypeSwitch<Operation *>(&o)
        .Case<CertApplyOffset57Op>(
            [&](auto op) { emitApplyOffset57(op, text); })
        .Case<CertLocalBarrierOp>([&](auto op) { emitLocalBarrier(op, text); })
        .Case<CertLoadPdiOp>([&](auto op) { emitLoadPdi(op, text); })
        .Case<CertPreemptOp>([&](auto op) { emitPreempt(op, text); })
        .Case<CertRemoteBarrierOp>(
            [&](auto op) { emitRemoteBarrier(op, text); })
        .Case<CertRelAcqSyncOp>([&](auto op) { emitRelAcqSync(op, text); })
        .Case<CertMaskWrite32Op>([&](auto op) { emitMaskWrite32(op, text); })
        .Case<CertMaskPoll32Op>([&](auto op) { emitMaskPoll32(op, text); })
        .Case<CertNopOp>([&](auto op) { emitNop(op, text); })
        .Case<CertUcDmaWriteDesSyncOp>(
            [&](auto op) { emitUcDmaWriteDesSync(op, text); })
        .Case<CertUcDmaWriteDesOp>(
            [&](auto op) { emitUcDmaWriteDes(op, text); })
        .Case<CertWaitUcDmaOp>([&](auto op) { emitWaitUcDma(op, text); })
        .Case<CertRead32Op>([&](auto op) { emitRead32(op, text); })
        .Case<CertRead32DOp>([&](auto op) { emitRead32D(op, text); })
        .Case<CertWrite32DOp>([&](auto op) { emitWrite32D(op, text); })
        .Case<CertSaveTimestampsOp>(
            [&](auto op) { emitSaveTimestamps(op, text); })
        .Case<CertSaveRegisterOp>([&](auto op) { emitSaveRegister(op, text); })
        .Case<CertWaitTCTSOp>([&](auto op) { emitWaitTCTS(op, text); })
        .Case<CertWrite32Op>([&](auto op) { emitWrite32(op, text); })
        .Case<AIE::EndOp>([](auto) { /* implicit region terminator, skip */ })
        .Default([&](Operation *op) {
          op->emitError("Unsupported operation in CertJobOp");
          result = failure();
        });
  }

  text += "END_JOB\n\n";
  return result;
}

LogicalResult emitJobs(llvm::SmallVector<CertJobOp> &jobs, std::string &text,
                       std::string &data) {
  LogicalResult result = success();

  // Emit jobs in IR/textual order. job_id is a per-page-unique label, not an
  // execution/emission order (the firmware treats it as a job-table key and
  // schedules jobs on a page cooperatively, starting them in textual order).
  for (auto job : jobs) {
    if (failed(emitJob(job, text, data)))
      result = failure();
    text += ".eop\n\n";
  }
  return result;
}

// .align 16
// <page contents>
// .eop
LogicalResult emitPage(CertPageOp pageOp, std::string &text,
                       std::string &data) {
  LogicalResult result = success();
  text += ".align 16\n";

  // Process jobs within the page in IR/textual order. Textual order is the
  // execution order the firmware relies on within a page (jobs are started in
  // textual order); do not reorder by job_id.
  for (auto job : pageOp.getBody().getOps<CertJobOp>()) {
    if (failed(emitJob(job, text, data)))
      result = failure();
  }

  text += ".eop\n\n";
  return result;
}

// label:
// .include section_file.asm
// .endl label
//
// The section content is emitted to a separate file
LogicalResult emitUcDmaChain(CertUcDmaChainOp op, std::string &chains,
                             std::string &data,
                             llvm::StringSet<> &emittedGlobals,
                             const SymbolTable &symbolTable);
LogicalResult emitGlobalData(Operation *op, StringRef dataSymbol,
                             std::string &data,
                             llvm::StringSet<> &emittedGlobals,
                             const SymbolTable &symbolTable);

StringRef referencedChain(Operation *op) {
  if (auto write = dyn_cast<CertUcDmaWriteDesSyncOp>(op))
    return write.getSymbol();
  if (auto write = dyn_cast<CertUcDmaWriteDesOp>(op))
    return write.getSymbol();
  return {};
}

LogicalResult emitSection(CertSectionOp sectionOp, llvm::StringRef outputPath,
                          const SymbolTable &symbolTable) {
  LogicalResult result = success();
  std::string sectionName = sectionOp.getSymName().str();
  std::string sectionFileName = sectionName + ".asm";

  // Build the section content in separate strings
  std::string sectionText;
  std::string sectionData;
  std::string sectionChains;
  llvm::StringSet<> emittedChains;
  llvm::StringSet<> emittedGlobals;
  // AIEBU resolves labels within the including file's scope. Each section
  // needs its own chain and payload copies, even when another section shares
  // them.
  sectionOp.walk([&](Operation *op) {
    if (auto patch = dyn_cast<CertApplyOffset57Op>(op)) {
      if (failed(emitGlobalData(op, patch.getSymbol(), sectionData,
                                emittedGlobals, symbolTable)))
        result = failure();
      return;
    }
    StringRef name = referencedChain(op);
    if (name.empty() || !emittedChains.insert(name).second)
      return;
    auto chain = symbolTable.lookup<CertUcDmaChainOp>(name);
    if (!chain) {
      op->emitError("uC DMA chain symbol not found: ") << name;
      result = failure();
    } else if (failed(emitUcDmaChain(chain, sectionChains, sectionData,
                                     emittedGlobals, symbolTable))) {
      result = failure();
    }
  });
  if (failed(result))
    return result;

  // Process pages within the section
  for (auto page : sectionOp.getBody().getOps<CertPageOp>()) {
    if (failed(emitPage(page, sectionText, sectionData)))
      result = failure();
  }

  // Process standalone jobs (not inside pages) for backwards compatibility
  auto jobs =
      llvm::to_vector_of<CertJobOp>(sectionOp.getBody().getOps<CertJobOp>());
  for (auto job : jobs) {
    if (failed(emitJob(job, sectionText, sectionData)))
      result = failure();
    sectionText += ".eop\n\n";
  }

  // Write section content to separate file
  std::string sectionFilePath;
  if (!outputPath.empty()) {
    llvm::SmallString<128> path(outputPath);
    llvm::sys::path::remove_filename(path);
    llvm::sys::path::append(path, sectionFileName);
    sectionFilePath = path.str().str();
  } else {
    sectionFilePath = sectionFileName;
  }

  std::error_code EC;
  llvm::raw_fd_ostream sectionFile(sectionFilePath, EC);
  if (EC) {
    // Don't emit a .include directive pointing at a file we failed to write.
    return sectionOp.emitError("failed to open section file '")
           << sectionFilePath << "': " << EC.message();
  }

  // Emit text section
  if (!sectionText.empty()) {
    sectionFile << ";\n;text\n;\n";
    sectionFile << sectionText;
  }

  // Emit EOF before data section
  sectionFile << "EOF\n\n";
  sectionFile << sectionChains;

  // Emit data section
  if (!sectionData.empty()) {
    sectionFile << ";\n;data\n;\n";
    sectionFile << sectionData;
  }

  sectionFile.close();
  if (sectionFile.has_error()) {
    std::error_code writeEC = sectionFile.error();
    // Clear the error so the raw_fd_ostream destructor doesn't report_fatal.
    sectionFile.clear_error();
    return sectionOp.emitError("failed to write section file '")
           << sectionFilePath << "': " << writeEC.message();
  }
  return result;
}

// The label that a LOAD_PDI names, defined by including the section's file.
void emitSectionStub(CertSectionOp sectionOp, std::string &text) {
  std::string sectionName = sectionOp.getSymName().str();
  text += sectionName + ":\n";
  text += ".include " + sectionName + ".asm\n";
  text += ".endl " + sectionName + "\n\n";
}

LogicalResult emitAttachToGroupOp(CertAttachToGroupOp groupOp,
                                  std::string &text, std::string &data,
                                  StringRef sectionStubs) {
  LogicalResult result = success();

  if (groupOp.getGroupId())
    text += ".attach_to_group " + std::to_string(groupOp.getGroupId()) + "\n\n";
  text += sectionStubs;

  // Process pages (if any)
  for (auto page : groupOp.getBody().getOps<CertPageOp>()) {
    if (failed(emitPage(page, text, data)))
      result = failure();
  }

  // Process standalone jobs (not inside pages) for backwards compatibility
  auto jobs =
      llvm::to_vector_of<CertJobOp>(groupOp.getBody().getOps<CertJobOp>());
  if (failed(emitJobs(jobs, text, data)))
    result = failure();
  return result;
}

LogicalResult emitGlobalData(Operation *op, StringRef dataSymbol,
                             std::string &data,
                             llvm::StringSet<> &emittedGlobals,
                             const SymbolTable &symbolTable) {
  if (emittedGlobals.contains(dataSymbol))
    return success();

  auto global = symbolTable.lookup<memref::GlobalOp>(dataSymbol);
  if (!global) {
    return op->emitError("Global symbol not found");
  }

  auto initVal = global.getInitialValue();
  if (!initVal) {
    return op->emitError("Global symbol has no initial value");
  }

  auto initData = dyn_cast<DenseIntElementsAttr>(*initVal);
  if (!initData) {
    return op->emitError(
        "Global symbol initial value is not a dense int array");
  }

  // data0:
  //   .long           0x00005A00
  std::string s;
  llvm::raw_string_ostream ss(s);
  ss << "  .align 16\n";
  ss << dataSymbol.str() << ":\n";
  for (auto d : initData)
    ss << llvm::format("  .long           0x%08x\n", d.getZExtValue());
  data += ss.str();
  emittedGlobals.insert(dataSymbol);
  return success();
}

// UC_DMA_BD       0, 0x001A05C0, @data, 8, 0, 1
LogicalResult emitUcDmaBd(CertUcDmaBdOp op, std::string &chains,
                          std::string &data, llvm::StringSet<> &emittedGlobals,
                          const SymbolTable &symbolTable) {
  std::string s;
  llvm::raw_string_ostream ss(s);
  ss << "  UC_DMA_BD       0, ";
  ss << llvm::format("0x%08x, ", op.getLocalAddress());
  ss << "@" + op.getRemoteAddress().str() + ", ";
  ss << op.getLength() << ", ";
  ss << "0, ";
  ss << (op.getNextBd() ? "1\n" : "0\n");
  chains += ss.str();
  return emitGlobalData(op, op.getRemoteAddress(), data, emittedGlobals,
                        symbolTable);
}

// .align           16
// name_of_chain:
//   UC_DMA_BD       0, 0x001A05C0, @data0, 8, 0, 1
LogicalResult emitUcDmaChain(CertUcDmaChainOp op, std::string &chains,
                             std::string &data,
                             llvm::StringSet<> &emittedGlobals,
                             const SymbolTable &symbolTable) {
  chains += "  .align 16\n";
  chains += op.getName().str() + ":\n";
  for (auto &o : op.getBody().front()) {
    if (auto bd = dyn_cast<CertUcDmaBdOp>(&o))
      if (failed(emitUcDmaBd(bd, chains, data, emittedGlobals, symbolTable)))
        return failure();
  }
  return success();
}

} // namespace

LogicalResult xilinx::AIE::AIETranslateToUcDma(ModuleOp module,
                                               std::string &assembly,
                                               llvm::StringRef outputPath) {

  DeviceOp deviceOp = *module.getOps<DeviceOp>().begin();
  // Every chain and payload resolves against this device; a cached table
  // avoids a linear scan of its symbols per BD.
  SymbolTable symbolTable(deviceOp);

  std::vector<std::string> text;
  std::vector<std::string> data;
  std::vector<std::string> chains;
  std::map<uint32_t, llvm::StringSet<>> emittedGlobals;

  text.emplace_back("\n;\n; Code\n;\n\n");
  data.emplace_back("\n;\n; Data\n;\n\n");
  chains.emplace_back("\n;\n; Data (chains)\n;\n\n");

  auto &tm = deviceOp.getTargetModel();
  StringRef target = certTargetName(tm);
  if (!target.empty())
    text[0] += ".target " + target.str() + "\n";
  text[0] += ".partition " + std::to_string(tm.columns()) + "column\n";

  // Process sections first
  text[0] += ".attach_to_group 0\n\n";

  LogicalResult result = success();

  // Emit each microcontroller's (uC / group) content as its own ordered stream,
  // keyed by the *actual* group id. Group 0 (device-level content plus any
  // attach_to_group(0)) shares block 0; every other uC id gets its own
  // code/data/EOF block (ops sharing a non-zero id share a block).
  std::map<uint32_t, size_t> groupIdToBlock;
  groupIdToBlock[0] = 0; // device-level content lives in block 0
  auto blockFor = [&](uint32_t gid) -> size_t {
    auto it = groupIdToBlock.find(gid);
    if (it != groupIdToBlock.end())
      return it->second;
    text.emplace_back("\n;\n; Code\n;\n\n");
    data.emplace_back("\n;\n; Data\n;\n\n");
    chains.emplace_back("\n;\n; Data (chains)\n;\n\n");
    size_t block = text.size() - 1;
    groupIdToBlock[gid] = block;
    return block;
  };

  // AIEBU resolves labels within each controller's block. Record every group
  // that needs a device-level chain; sections emit their own copies.
  llvm::StringSet<> sectionReferences;
  std::map<std::string, std::set<uint32_t>> chainUsers;
  deviceOp.walk([&](Operation *op) {
    StringRef name = referencedChain(op);
    auto patch = dyn_cast<CertApplyOffset57Op>(op);
    if (name.empty() && !patch)
      return;
    if (op->getParentOfType<CertSectionOp>()) {
      if (!name.empty())
        sectionReferences.insert(name);
      return;
    }
    auto group = op->getParentOfType<CertAttachToGroupOp>();
    uint32_t groupId = group ? group.getGroupId() : 0;
    if (patch) {
      size_t block = blockFor(groupId);
      if (failed(emitGlobalData(op, patch.getSymbol(), data[block],
                                emittedGlobals[groupId], symbolTable)))
        result = failure();
      return;
    }
    if (!symbolTable.lookup<CertUcDmaChainOp>(name)) {
      op->emitError("uC DMA chain symbol not found: ") << name;
      result = failure();
      return;
    }
    chainUsers[name.str()].insert(groupId);
  });

  // AIEBU resolves labels within each controller's block, so every group that
  // references a section (LOAD_PDI, or PREEMPT's save/restore) needs the
  // section's stub too. A reference inside a section runs in every group that
  // includes that section.
  llvm::StringMap<std::set<uint32_t>> sectionUsers;
  llvm::StringMap<llvm::SmallVector<StringRef>> nestedLoads;
  auto addSectionReference = [&](Operation *op, StringRef symbol) {
    if (auto outer = op->getParentOfType<CertSectionOp>()) {
      nestedLoads[outer.getSymName()].push_back(symbol);
      return;
    }
    auto group = op->getParentOfType<CertAttachToGroupOp>();
    sectionUsers[symbol].insert(group ? group.getGroupId() : 0);
  };
  deviceOp.walk([&](Operation *op) {
    if (auto load = dyn_cast<CertLoadPdiOp>(op)) {
      addSectionReference(op, load.getSymbol());
    } else if (auto preempt = dyn_cast<CertPreemptOp>(op)) {
      addSectionReference(op, preempt.getSaveSection());
      addSectionReference(op, preempt.getRestoreSection());
    }
  });
  llvm::SmallVector<StringRef> worklist;
  for (auto &entry : sectionUsers)
    worklist.push_back(entry.getKey());
  while (!worklist.empty()) {
    StringRef outer = worklist.pop_back_val();
    std::set<uint32_t> groups = sectionUsers.lookup(outer);
    for (StringRef inner : nestedLoads.lookup(outer)) {
      std::set<uint32_t> &innerGroups = sectionUsers[inner];
      size_t before = innerGroups.size();
      innerGroups.insert(groups.begin(), groups.end());
      if (innerGroups.size() != before)
        worklist.push_back(inner);
    }
  }

  // Sections are hoisted ahead of the executable stream: they are labeled
  // `.include` blocks, not pages, and the code below them may reference them
  // (e.g. `LOAD_PDI 1, @config_device`), so their labels must already be
  // defined. Sections only appear at device level. Block 0 has every stub;
  // another group's stubs follow its `.attach_to_group` header.
  std::map<uint32_t, std::string> groupSectionStubs;
  for (auto section : deviceOp.getBody()->getOps<CertSectionOp>()) {
    if (failed(emitSection(section, outputPath, symbolTable))) {
      result = failure();
      continue;
    }
    emitSectionStub(section, text[0]);
    for (uint32_t groupId : sectionUsers.lookup(section.getSymName()))
      if (groupId != 0)
        emitSectionStub(section, groupSectionStubs[groupId]);
  }

  // Preserve encounter order: emitting all bare pages first could put a release
  // after its WAIT_TCTS consumer on controller 0.
  for (Operation &op : *deviceOp.getBody()) {
    if (auto page = dyn_cast<CertPageOp>(&op)) {
      if (failed(emitPage(page, text[0], data[0])))
        result = failure();
    } else if (auto job = dyn_cast<CertJobOp>(&op)) {
      if (failed(emitJob(job, text[0], data[0])))
        result = failure();
    } else if (auto grp = dyn_cast<CertAttachToGroupOp>(&op)) {
      size_t block = blockFor(grp.getGroupId());
      // A group's stubs go in its first attach_to_group only.
      std::string stubs;
      auto it = groupSectionStubs.find(grp.getGroupId());
      if (it != groupSectionStubs.end()) {
        stubs = std::move(it->second);
        groupSectionStubs.erase(it);
      }
      if (failed(emitAttachToGroupOp(grp, text[block], data[block], stubs)))
        result = failure();
    } else if (auto chain = dyn_cast<CertUcDmaChainOp>(&op)) {
      std::set<uint32_t> users = {0};
      auto it = chainUsers.find(chain.getName().str());
      if (it != chainUsers.end())
        users = it->second;
      else if (sectionReferences.contains(chain.getName()))
        continue;
      for (uint32_t groupId : users) {
        size_t block = blockFor(groupId);
        if (failed(emitUcDmaChain(chain, chains[block], data[block],
                                  emittedGlobals[groupId], symbolTable)))
          result = failure();
      }
    }
  }

  if (failed(result))
    return result;

  // Emit blocks in group-id order (block 0 = uC 0 first). Each block is a
  // self-contained stream: code + EOF, then its chains and data.
  for (auto const &entry : groupIdToBlock) {
    size_t block = entry.second;
    if (!text[block].empty()) {
      assembly += text[block];
      // Add final EOF after all code (sections emit their own EOF before .endl)
      assembly += "EOF\n";
    }
    if (!chains[block].empty())
      assembly += chains[block];
    if (!data[block].empty())
      assembly += "\n" + data[block];
  }
  return success();
}

// The registered translation receives a stream, so its output filename is
// unavailable. An explicit directory lets callers keep section files beside it.
static llvm::cl::opt<std::string>
    certSectionDir("cert-section-dir",
                   llvm::cl::desc("Directory for aiex.cert.section .asm files "
                                  "(default: current directory)"),
                   llvm::cl::init(""));

LogicalResult xilinx::AIE::AIETranslateToUcDma(ModuleOp module,
                                               raw_ostream &output) {
  std::string assembly;

  llvm::SmallString<128> outputPath;
  if (!certSectionDir.empty()) {
    outputPath = StringRef(certSectionDir);
    llvm::sys::path::append(outputPath, "main.asm");
  }

  auto r = AIETranslateToUcDma(module, assembly, outputPath);
  if (failed(r))
    return r;
  output << assembly;
  return success();
}
