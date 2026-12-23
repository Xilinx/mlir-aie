//===- aiecc.cpp -----------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Declarative AIE compiler driver
//
// This is the main entry point to the MLIR-AIE toolchain; the compiler
// driver invokes all other parts of the toolchain as required to assemble
// the the requested compilation artifacts (binaries, sidecar files, etc.).
//
// This driver is an orchestrator of many tools. To keep its code maintainable,
// we express this orchestration in a declarative manner: A static graph encodes
// which inputs the generatable outputs depend on and what tool calls transform
// inputs to outputs.
//
// When adding code here, please...
// 1. ...express all dependencies, however small, EXPLICITLY as nodes/edges in
//       the graph. Bundles are useful for grouping multiple inputs.
// 2. ...use the `Item` abstraction for inputs and outputs. DO NOT WRITE CODE
//       THAT MANUALLY WRITES TO DISK. Create an `Item` and let the consumer
//       of your outputs decide if they need them in-memory or on disk!
// 3. ...keep the graph STATICALLY DECLARED. Building the graph should have no
//       side effects. We want to be able to visualize the graph.
// 4. ...do as LITTLE WORK as possible in the compiler driver. If what you're
//       doing is an involved transformation, it does not belong in this
//       orchestrator -- create an MLIR pass or a new tool instead.
//
//===----------------------------------------------------------------------===//

#include "AIECCVersion.h"
#include "Actions.h"
#include "CommandLineOptions.h"
#include "DeviceCache.h"
#include "ExecutionEngine.h"
#include "Graph.h"
#include "IRTransforms.h"
#include "Items.h"
#include "OverlayCoverage.h"
#include "Provenance.h"
#include "SidecarFiles.h"
#include "TileLink.h"
#include "Tools.h"
#include "Utils.h"

#include "aie/Conversion/Passes.h"
#include "aie/Dialect/AIE/Transforms/AIEPasses.h"
#include "aie/Dialect/AIE/Transforms/AIEPathFinder.h"
#include "aie/Dialect/AIEVec/Pipelines/Passes.h"
#include "aie/Dialect/AIEVec/TransformOps/DialectExtension.h"
#include "aie/InitialAllDialect.h"
#include "aie/Target/LLVMIR/Dialect/XLLVM/XLLVMToLLVMIRTranslation.h"
#include "aie/Targets/AIETargetShared.h"

#include "mlir/IR/AsmState.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllExtensions.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/FileUtilities.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ObjCopy/ConfigManager.h"
#include "llvm/ObjCopy/ObjCopy.h"
#include "llvm/Object/Binary.h"
#include "llvm/Object/ELFObjectFile.h"
#include "llvm/Support/BuryPointer.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/ThreadPool.h"
#include "llvm/Support/xxhash.h"

#include <chrono>
#include <cstdlib>
#include <future>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <set>

using namespace xilinx::aiecc;
using namespace xilinx::aiecc::cli;

namespace {

// Matches IRON_PREFIX in python/helpers/sourceloc.py. The op dump is dropped
// because the location already names the declaring statement; --verbose keeps
// it, since a pass-generated op shares its object's location.
constexpr llvm::StringLiteral ironPrefix = "iron:";

mlir::Diagnostic nameAfterDesign(mlir::Diagnostic &diag, bool keepOpDump) {
  llvm::SmallVector<llvm::StringRef> names;
  diag.getLocation()->walk([&](mlir::Location loc) {
    if (auto named = llvm::dyn_cast<mlir::NameLoc>(loc)) {
      llvm::StringRef name = named.getName().getValue();
      if (name.consume_front(ironPrefix) && !llvm::is_contained(names, name))
        names.push_back(name);
    }
    return mlir::WalkResult::advance();
  });
  mlir::Diagnostic renamed(diag.getLocation(), diag.getSeverity());
  if (!names.empty())
    renamed << llvm::join(names, ", ") << ": ";
  renamed << diag.str();
  for (mlir::Diagnostic &note : diag.getNotes()) {
    if (!names.empty() && !keepOpDump &&
        llvm::StringRef(note.str()).starts_with("see current operation"))
      continue;
    renamed.attachNote(note.getLocation()) << note.str();
  }
  return renamed;
}

// What the retry decisions read of an error: its message and its notes, each
// with the attributes it carries.
struct RecordedError {
  std::string message;
  std::vector<std::pair<std::string, std::vector<mlir::Attribute>>> notes;
};

// A remark says what the compiler chose (a poll it inserted, an allocation
// order it fell back to): worth reading when tuning or when a compile fails,
// noise otherwise. So remarks print with --verbose, or once a compile fails.
class SynchronizedSourceMgrDiagnosticHandler
    : public mlir::SourceMgrDiagnosticHandler {
public:
  SynchronizedSourceMgrDiagnosticHandler(llvm::SourceMgr &mgr,
                                         mlir::MLIRContext *ctx, bool verbose)
      : mlir::SourceMgrDiagnosticHandler(mgr, ctx), isVerbose(verbose) {
    setHandler([this](mlir::Diagnostic &diag) {
      if (diag.getSeverity() == mlir::DiagnosticSeverity::Remark &&
          !isVerbose) {
        std::lock_guard<std::mutex> lock(heldMutex);
        held.push_back(std::move(diag));
        return;
      }
      if (diag.getSeverity() == mlir::DiagnosticSeverity::Error) {
        std::lock_guard<std::mutex> lock(heldMutex);
        if (recording)
          recorded.push_back(record(diag));
      }
      auto log = endProgressLine();
      mlir::Diagnostic named = nameAfterDesign(diag, isVerbose);
      emitDiagnostic(named);
    });
  }

  /// Print the remarks held back so far.
  void releaseRemarks() {
    std::lock_guard<std::mutex> lock(heldMutex);
    auto log = endProgressLine();
    for (mlir::Diagnostic &diag : held) {
      mlir::Diagnostic named = nameAfterDesign(diag, isVerbose);
      emitDiagnostic(named);
    }
    held.clear();
  }

  /// Record the errors reported from now on, for deciding whether to place
  /// again; they print as they come all the same.
  void recordErrors() {
    std::lock_guard<std::mutex> lock(heldMutex);
    recording = true;
  }

  /// Stop recording and hand back the errors recorded.
  std::vector<RecordedError> takeRecordedErrors() {
    std::lock_guard<std::mutex> lock(heldMutex);
    recording = false;
    return std::exchange(recorded, {});
  }

private:
  static RecordedError record(mlir::Diagnostic &diag) {
    RecordedError error{diag.str(), {}};
    for (mlir::Diagnostic &note : diag.getNotes()) {
      std::vector<mlir::Attribute> attrs;
      for (mlir::DiagnosticArgument &arg : note.getArguments())
        if (arg.getKind() ==
            mlir::DiagnosticArgument::DiagnosticArgumentKind::Attribute)
          attrs.push_back(arg.getAsAttribute());
      error.notes.emplace_back(note.str(), std::move(attrs));
    }
    return error;
  }

  bool isVerbose;
  std::mutex heldMutex;
  std::vector<mlir::Diagnostic> held;
  bool recording = false;
  std::vector<RecordedError> recorded;
};

// Defined here rather than in CommandLineOptions.h: __DATE__/__TIME__ need
// -Wno-date-time, which CMakeLists.txt sets for this file only.
void printVersion(llvm::raw_ostream &os) {
  os << "aiecc (mlir-aie declarative driver)\n";
  os << "  git SHA:  " << AIECC_GIT_SHA << "\n";
  os << "  compiled: " << __DATE__ << " " << __TIME__ << "\n";
}

// Apply the process-wide parallelism cap only when the command line did not
// select one explicitly. Keep the accepted syntax identical to -j: an
// unsigned decimal value, including 0 for hardware auto-detection.
bool applyJobsEnvironment() {
  if (numThreads.getNumOccurrences() != 0)
    return true;

  const char *env = std::getenv("AIECC_JOBS");
  if (!env)
    return true;

  llvm::StringRef value(env);
  bool decimal = !value.empty();
  for (char c : value)
    decimal &= c >= '0' && c <= '9';

  unsigned jobs = 0;
  if (!decimal || value.getAsInteger(10, jobs)) {
    llvm::errs() << "aiecc: invalid AIECC_JOBS value '" << value
                 << "': expected a non-negative integer that fits in an "
                    "unsigned value\n";
    return false;
  }

  numThreads = jobs;
  return true;
}

//===----------------------------------------------------------------------===//
// Shared subgraphs
//===----------------------------------------------------------------------===//

using ModRef = mlir::OwningOpRef<mlir::ModuleOp>;
using xilinx::AIE::DeviceOp;

struct CoreCompilation {
  EdgeWithTypedOutput<Directory> &object;
  EdgeWithTypedOutput<File> &optimizedIR;
};

// Cores that run one program over different buffers compile it once: the
// first core of each canonical module (canonicalizeCoreIR), arch and stack
// space runs opt and llc on it, and every core with that same key takes the
// resulting object, renamed back to its own symbols and sections. The memo
// key is content-addressed, so one instance owned across every placement
// attempt lets a later attempt skip recompiling a core whose canonical IR,
// arch and stack space did not change; main() owns it alongside
// MeasuredCoreData and passes it to every buildMainGraph call.
struct SharedCoreObjects {
  std::mutex mutex;
  // Canonical module, arch and stack space -> the object; empty on failure.
  std::map<std::string, std::shared_future<std::string>> objects;
  std::set<std::string> stems;
  // A core's object made from a canonical one: that object's path and the
  // names the core has for its canonical symbols, by the core object's path.
  struct Origin {
    std::string canonical;
    std::vector<std::string> names;
  };
  std::map<std::string, Origin> origins;
  // The layout the script generator gave each linker script, by its text.
  std::map<std::string, xilinx::AIE::LdScriptLayout> scriptLayouts;
  // The link files the objects read arrive once on stdin, for every attempt.
  bool linkFilesReady = false;
};

static void recordScriptLayout(SharedCoreObjects &objects,
                               const std::string &script,
                               xilinx::AIE::LdScriptLayout &&layout) {
  std::lock_guard<std::mutex> lock(objects.mutex);
  objects.scriptLayouts.try_emplace(script, std::move(layout));
}

// Links a core with lld unless another core already linked the same canonical
// object with a script of the same shape (LdScriptLayout); that core's ELF is
// then reworked into this one's (relinkCoreElf), or, if it cannot be, the core
// is linked after all.
struct SharedLink {
  ExpandedLink link;
  std::shared_ptr<SharedCoreObjects> objects;
  struct Linked {
    std::string elf;
    std::string key;
    xilinx::AIE::LdScriptLayout script;
    std::vector<std::string> names;
  };
  struct Groups {
    std::mutex mutex;
    std::map<std::string, std::shared_future<std::optional<Linked>>> byKey;
  };
  std::shared_ptr<Groups> groups = std::make_shared<Groups>();

  template <typename Arch, typename Object, typename Script>
  mlir::LogicalResult operator()(const Arch &arch, const Object &object,
                                 const Script &script,
                                 Item<Directory> &out) const {
    std::optional<SharedCoreObjects::Origin> origin;
    std::optional<xilinx::AIE::LdScriptLayout> layout;
    if (!ShellCommand::dryRun && objects) {
      std::lock_guard<std::mutex> lock(objects->mutex);
      auto it = objects->origins.find(object.filePath);
      if (it != objects->origins.end())
        origin = it->second;
      auto layoutIt = objects->scriptLayouts.find(script.asString());
      if (layoutIt != objects->scriptLayouts.end())
        layout = layoutIt->second;
    }
    // A script read back from an earlier run's files has no layout.
    if (!origin || !layout)
      return link(arch, object, script, out);
    const xilinx::AIE::LdScriptLayout &shape = *layout;
    std::string key =
        origin->canonical + '\0' + arch.asString() + '\0' + shape.shape;
    std::promise<std::optional<Linked>> promise;
    std::shared_future<std::optional<Linked>> linked;
    bool first;
    {
      std::lock_guard<std::mutex> lock(groups->mutex);
      auto [it, inserted] = groups->byKey.try_emplace(key);
      if (inserted)
        it->second = promise.get_future().share();
      linked = it->second;
      first = inserted;
    }
    if (first) {
      mlir::LogicalResult result = link(arch, object, script, out);
      // An optional link that failed leaves no file.
      bool ok = mlir::succeeded(result) && llvm::sys::fs::exists(out.filePath);
      promise.set_value(ok ? std::optional<Linked>(Linked{
                                 out.filePath, out.key, std::move(*layout),
                                 std::move(origin->names)})
                           : std::nullopt);
      return result;
    }
    // The script stays on disk to inspect, as for a core linked itself.
    script.asFile();
    if (std::optional<Linked> from = linked.get();
        from && mlir::succeeded(relink(*from, script.asString(), shape,
                                       origin->names, out)))
      return mlir::success();
    return link(arch, object, script, out);
  }

private:
  mlir::LogicalResult relink(const Linked &from, llvm::StringRef script,
                             const xilinx::AIE::LdScriptLayout &shape,
                             const std::vector<std::string> &names,
                             Item<Directory> &out) const {
    std::optional<xilinx::aiecc::ScriptMatch> match =
        xilinx::aiecc::matchLdScripts(from.script, from.names, shape, names);
    if (!match)
      return mlir::failure();
    // Where ShellCommand would have run the link.
    llvm::SmallString<256> dir(llvm::sys::path::parent_path(out.filePath));
    llvm::sys::path::append(
        dir, llvm::sys::path::stem(llvm::sys::path::filename(out.filePath)));
    if (llvm::sys::fs::create_directories(dir))
      return mlir::failure();
    std::string file =
        (dir + "/" + llvm::sys::path::filename(out.filePath)).str();
    llvm::Error err = xilinx::aiecc::checkScriptInputs(script, match->renames);
    if (!err)
      err = xilinx::aiecc::relinkCoreElf(from.elf, match->addresses,
                                         match->renames, file);
    if (err) {
      if (ShellCommand::verbose) {
        std::lock_guard<std::mutex> lock(logMutex());
        llvm::outs() << "aiecc: " << out.key << ": linking, as " << from.key
                     << "'s ELF cannot be reworked: "
                     << llvm::toString(std::move(err)) << "\n";
      } else {
        llvm::consumeError(std::move(err));
      }
      return mlir::failure();
    }
    if (ShellCommand::verbose) {
      std::lock_guard<std::mutex> lock(logMutex());
      llvm::outs() << "aiecc: " << out.key << ": " << file << " reworked from "
                   << from.elf << "\n";
    }
    out.filePath = file;
    out.value = Directory{std::string(dir)};
    return mlir::success();
  }
};

// Produce a per-key object (.o) -- these are the core program memories. Both
// lowering strategies feed this per core; they differ only in how the modules
// arriving here were produced. We define a chess path and a peano path; the
// `xchesscc` command-line flag selects which output edge is returned.
//
// `irLinkFiles` carries, per key, the merge-mode kernel artifacts (the core's
// `link_merge_files`, i.e. `link_with_mode = "merge"`) to llvm-link into that
// key's module before codegen. Keys with an empty list get the plain compile
// flow. Only the peano path can merge them; the chess path consumes the same
// edge solely to reject a non-empty list with a diagnostic.
CoreCompilation
buildObjectSubgraph(EdgeWithTypedOutput<ModRef> &lowered,
                    EdgeWithTypedOutput<std::string> &arches,
                    EdgeWithTypedOutput<std::vector<std::string>> &irLinkFiles,
                    EdgeWithTypedOutput<std::string> &stackSpaces,
                    const std::string &objName,
                    const std::shared_ptr<SharedCoreObjects> &shared) {
  std::string installDir = getInstallDir();
  std::string aietoolsRoot = discoverAietoolsDir(aietoolsDir.getValue());

  // Shared between chess and peano: LLLVMIR lowering
  auto &llvmIR = lowered.map<std::string>("llvmIR_{0}.ll", translateToLLVMIR);

  // Chess path: downgrade -> chess-llvm-link (intrinsic wrapper) ->
  // `xchesscc_wrapper -c`.
  auto &chessCompat =
      llvmIR.map<std::string>("chess-compat_{0}.ll", downgradeIRForChess)
          .threadSafe();
  auto &chessLinked =
      bundle(chessCompat.out, arches.out, irLinkFiles.out, stackSpaces.out)
          .map<File>("chesslinked_{0}.ll",
                     [aietoolsRoot,
                      installDir](const Item<std::string> &ir,
                                  const Item<std::string> &archItem,
                                  const Item<std::vector<std::string>> &irLinks,
                                  const Item<std::string> &,
                                  Item<File> &out) -> mlir::LogicalResult {
                       // The chess front-end cannot llvm-link, so merge-mode
                       // kernel artifacts have no route into the core on this
                       // path -- and the BCF emitter deliberately leaves
                       // `link_merge_files` out of `_include _file`. Reject
                       // them here, where the cause is still known, rather
                       // than let it surface as an undefined symbol from the
                       // chess linker.
                       if (!irLinks.get().empty()) {
                         llvm::errs()
                             << "aiecc: --xchesscc cannot consume merge-mode "
                                "link artifacts (link_with_mode = \"merge\"): "
                                "the Chess front-end cannot llvm-link them "
                                "into the core. Offending link_with entries:\n";
                         for (const auto &f : irLinks.get()) {
                           llvm::errs() << "  " << f << "\n";
                         }
                         llvm::errs()
                             << "Drop link_with_mode = \"merge\" and compile "
                                "these kernels to objects (.o) instead, or "
                                "build with the Peano front-end (drop "
                                "--xchesscc).\n";
                         return mlir::failure();
                       }
                       llvm::StringRef arch = archItem.get();
                       std::string linkTool =
                           getChessLLVMLinkPath(arch, aietoolsRoot);
                       if (linkTool.empty()) {
                         llvm::errs()
                             << "aiecc: --xchesscc/--xbridge require aietools; "
                                "set --aietools or put xchesscc on PATH\n";
                         return mlir::failure();
                       }
                       std::string wrapper =
                           getChessIntrinsicWrapperPath(arch, installDir);
                       if (!dryRun && reportMissingChessWrapper(wrapper, arch))
                         return mlir::failure();
                       auto cmd = ShellCommand{linkTool}
                                      .input()
                                      .arg(wrapper)
                                      .arg("-S")
                                      .output("-o");
                       return cmd(ir, out);
                     })
          .threadSafe();
  // Chess object: the `.o` and chess's sidecars (`<obj>.o.lst`, ...) land in
  // the output `Directory`; `+w` scratch shares it too.
  EdgeWithTypedOutput<Directory> &chessObject =
      bundle(arches.out, chessLinked.out)
          .map<Directory>(objName, ShellCommand{"xchesscc_wrapper"}
                                       .value()
                                       .arg("+w")
                                       .outputDir()
                                       .arg("-c")
                                       .arg("-d")
                                       .arg("+Wclang,-xir")
                                       .arg("-f")
                                       .input()
                                       .output("-o"))
          .threadSafe();

  // Peano path: downgrade -> (llvm-link merge-mode kernels) -> opt -> llc.
  unsigned optPassLevel = std::min<unsigned>(optLevel, 1u);
  ShellCommand optCmd{"opt"};
  if (optLevel >= 3) {
    optCmd.arg("-disable-loop-idiom-memset");
  }
  // Adjacent stores of zero would otherwise become a memset, which llc can
  // lower to a call to the library's, far slower than the stores.
  optCmd.arg("-disable-builtin=memset");
  optCmd.arg("--passes=default<O" + std::to_string(optPassLevel) + ">")
      .arg("-inline-threshold=10")
      .arg("-S")
      .input()
      .output("-o");
  for (const std::string &a : xoptArgs) {
    optCmd.arg(a);
  }
  auto &peanoCompat =
      llvmIR.map<std::string>("peano-compat_{0}.ll", [](llvm::StringRef ir) {
        return downgradeIRForPeano(ir);
      });
  // Merge the core's merge-mode link artifacts (`link_merge_files`) into the
  // downgraded core IR before opt; with the kernel marked alwaysinline that
  // inlines its body into the core, leaving no func.call and no separate kernel
  // object. The ld-script/BCF emitters emit `link_files` only, so each symbol
  // is merged exactly once. Keys with no merge-mode files pass straight
  // through. Peano only: the chess front-end cannot llvm-link.
  //
  // Merged in-process (AIELLVMLink) rather than via `llvm-link`, which the
  // Peano wheel does not ship -- a bare-name lookup silently lands on whatever
  // other LLVM is on PATH. A linker reprints the merged module in its own IR
  // dialect, so downgradeIRForPeano runs again on the result: the pre-link pass
  // above cannot see the newer spellings the reprint introduces, and the
  // reprint also restores the `align` attributes it had stripped.
  //
  // The result stays in memory until `opt` materializes it as its input, so
  // the core IR is written to disk once per core (peano-compat's file when
  // nothing is merged, this edge's otherwise) instead of written and copied.
  auto &peanoLinked =
      bundle(peanoCompat.out, irLinkFiles.out)
          .map<std::string>(
              "peano-linked_{0}.ll",
              [](const Item<std::string> &ir,
                 const Item<std::vector<std::string>> &links,
                 Item<std::string> &out) -> mlir::LogicalResult {
                if (links.get().empty()) {
                  // Nothing to merge: the downgraded core IR is the object
                  // input as is. Alias it, so `opt` reads peano-compat's file
                  // and the IR is neither copied nor written twice.
                  out.aliasSource = &ir;
                  return mlir::success();
                }
                if (dryRun) {
                  // Empty placeholder, so the dry run does not require the
                  // merge artifacts to exist, as the ShellCommand edges do.
                  out.value.emplace();
                  return mlir::success();
                }
                // AIELLVMLink takes module *contents*, not paths (its `Files`
                // parameter is a misnomer). parseIR sniffs each buffer, so a
                // `.bc` artifact works the same as a `.ll`. Both the downgraded
                // core IR and a Peano `.ll` are Peano's text.
                std::vector<std::string> modules{
                    upgradeIRFromPeano(ir.asString())};
                for (const std::string &link : links.get()) {
                  auto buf = llvm::MemoryBuffer::getFile(link);
                  if (!buf) {
                    llvm::errs()
                        << "aiecc: peano-linked: cannot read merge-mode link "
                           "artifact '"
                        << link << "': " << buf.getError().message() << "\n";
                    return mlir::failure();
                  }
                  modules.push_back(upgradeIRFromPeano((*buf)->getBuffer()));
                }
                std::string merged;
                llvm::raw_string_ostream mergedOs(merged);
                if (mlir::failed(xilinx::AIE::AIELLVMLink(mergedOs, modules))) {
                  llvm::errs() << "aiecc: peano-linked: cannot merge "
                                  "link_with_mode = \"merge\" artifacts into "
                                  "the core module\n";
                  return mlir::failure();
                }
                out.value = downgradeIRForPeano(merged, /*stripAlign=*/false);
                return mlir::success();
              })
          .threadSafe();
  // Per core only for --check-lut-banks, which reads each core's own names.
  auto &opted = peanoLinked.map<File>("opted_{0}.ll", optCmd).threadSafe();
  ShellCommand llcCmd{"llc"};
  llcCmd.input()
      .arg("-O" + std::to_string(optLevel.getValue()))
      .value("--march=")
      .arg("--function-sections")
      .arg("-stack-size-section")
      .value("-aie-stack-addrspace=", "", /*omitIfEmpty=*/true)
      .arg("--filetype=obj")
      // AIE2P only. Not reliable on a loop-carried value kept as two halves.
      .arg("--aie2pprelegalizercombiner-disable-rule="
           "combine_concat_unmerge_phis")
      .output("-o");
  for (const std::string &a : xllcArgs) {
    llcCmd.arg(a);
  }
  // Cores that run one program over different buffers compile it once. The
  // first core of each canonical module (canonicalizeCoreIR) runs opt and llc
  // on it; every core then takes that object with the canonical symbols, and
  // the sections named after them, renamed back to its own.
  bool share = !noShareCoreObjects;
  EdgeWithTypedOutput<Directory> &peanoObject =
      bundle(peanoLinked.out, arches.out, stackSpaces.out)
          .map<Directory>(
              objName,
              [optCmd, llcCmd, shared, share](
                  const Item<std::string> &ir, const Item<std::string> &arch,
                  const Item<std::string> &stack,
                  Item<Directory> &out) -> mlir::LogicalResult {
                std::string workDir =
                    llvm::sys::path::parent_path(out.filePath).str();
                auto compile = [&](const Item<std::string> &input,
                                   llvm::StringRef stem,
                                   Item<Directory> &object) {
                  Item<File> optimized;
                  optimized.key = object.key;
                  optimized.filePath =
                      (workDir + "/peano-opted_" + stem + ".ll").str();
                  if (mlir::failed(optCmd(input, optimized))) {
                    return mlir::failure();
                  }
                  return llcCmd(optimized, arch, stack, object);
                };
                if (ShellCommand::dryRun || !share) {
                  return compile(ir, out.key, out);
                }
                // The core's own module stays on disk to inspect.
                ir.asFile();
                std::optional<CanonicalCoreIR> canonical =
                    canonicalizeCoreIR(ir.asString());
                if (!canonical) {
                  return compile(ir, out.key, out);
                }
                std::string key = canonical->text + '\0' + arch.asString() +
                                  '\0' + stack.asString();
                std::promise<std::string> promise;
                std::shared_future<std::string> object;
                std::string stem;
                {
                  std::lock_guard<std::mutex> lock(shared->mutex);
                  auto [it, inserted] = shared->objects.try_emplace(key);
                  if (inserted) {
                    it->second = promise.get_future().share();
                    stem =
                        "canonical_" + llvm::utohexstr(llvm::xxh3_64bits(key));
                    while (!shared->stems.insert(stem).second) {
                      stem += "_";
                    }
                  }
                  object = it->second;
                }
                if (!stem.empty()) {
                  Item<std::string> input;
                  input.key = out.key;
                  input.filePath = workDir + "/" + stem + ".ll";
                  input.value = std::move(canonical->text);
                  Item<Directory> compiled;
                  compiled.key = out.key;
                  compiled.filePath = workDir + "/" + stem + ".o";
                  promise.set_value(
                      mlir::succeeded(compile(input, stem, compiled))
                          ? compiled.filePath
                          : std::string());
                }
                const std::string &path = object.get();
                if (path.empty()) {
                  return mlir::failure();
                }

                auto binary = llvm::object::createBinary(path);
                if (!binary) {
                  llvm::errs()
                      << "aiecc: cannot read '" << path
                      << "': " << llvm::toString(binary.takeError()) << "\n";
                  return mlir::failure();
                }
                auto *elf = llvm::dyn_cast<llvm::object::ELFObjectFileBase>(
                    binary->getBinary());
                if (!elf) {
                  llvm::errs() << "aiecc: '" << path << "' is not ELF\n";
                  return mlir::failure();
                }
                llvm::objcopy::ConfigManager config;
                config.Common.InputFilename = path;
                for (size_t i = 0; i < canonical->names.size(); ++i) {
                  config.Common
                      .SymbolsToRename[(canonicalGlobalPrefix + llvm::Twine(i))
                                           .str()] = canonical->names[i];
                }
                // A relocation section follows the section it relocates.
                std::vector<std::pair<llvm::StringRef, std::string>> sections;
                for (llvm::object::ELFSectionRef section : elf->sections()) {
                  llvm::Expected<llvm::StringRef> name = section.getName();
                  if (!name) {
                    llvm::consumeError(name.takeError());
                    continue;
                  }
                  unsigned type = section.getType();
                  size_t at = name->rfind(("." + canonicalGlobalPrefix).str());
                  size_t index;
                  if (type == llvm::ELF::SHT_REL ||
                      type == llvm::ELF::SHT_RELA ||
                      at == llvm::StringRef::npos ||
                      name->substr(at + 1 + canonicalGlobalPrefix.size())
                          .getAsInteger(10, index) ||
                      index >= canonical->names.size()) {
                    continue;
                  }
                  sections.emplace_back(*name,
                                        (llvm::Twine(name->take_front(at + 1)) +
                                         canonical->names[index])
                                            .str());
                }
                for (const auto &[from, to] : sections) {
                  config.Common.SectionsToRename.try_emplace(
                      from,
                      llvm::objcopy::SectionRename{from, to, std::nullopt});
                }

                llvm::SmallString<256> dir(workDir);
                llvm::sys::path::append(dir,
                                        llvm::sys::path::stem(out.filePath));
                if (std::error_code ec =
                        llvm::sys::fs::create_directories(dir)) {
                  llvm::errs() << "aiecc: cannot create '" << dir
                               << "': " << ec.message() << "\n";
                  return mlir::failure();
                }
                std::string file =
                    (dir + "/" + llvm::sys::path::filename(out.filePath)).str();
                std::error_code ec;
                llvm::raw_fd_ostream os(file, ec);
                if (ec) {
                  llvm::errs() << "aiecc: cannot write '" << file
                               << "': " << ec.message() << "\n";
                  return mlir::failure();
                }
                if (llvm::Error err = llvm::objcopy::executeObjcopyOnBinary(
                        config, *binary->getBinary(), os)) {
                  llvm::errs()
                      << "aiecc: cannot rename '" << path << "' to '" << file
                      << "': " << llvm::toString(std::move(err)) << "\n";
                  return mlir::failure();
                }
                if (ShellCommand::verbose) {
                  std::lock_guard<std::mutex> lock(logMutex());
                  llvm::outs() << "aiecc: " << out.key << ": " << path
                               << " renamed to " << file << "\n";
                }
                {
                  std::lock_guard<std::mutex> lock(shared->mutex);
                  shared->origins[file] = {path, canonical->names};
                }
                out.filePath = file;
                out.value = Directory{std::string(dir)};
                return mlir::success();
              })
          .threadSafe();

  return {xchesscc ? chessObject : peanoObject, opted};
}

// Host-compilation subgraph. Compiles the user's host sources against the
// per-device `aie_inc.cpp` array configuration source (shared with aiesim).
EdgeWithTypedOutput<File> &
buildHostExeSubgraph(EdgeWithTypedOutput<std::string> &aieInc,
                     EdgeWithTypedOutput<std::string> &arches) {
  // clang++ edge: produce a single host executable.
  // We bundle aie_inc.cpp to capture it as a dependency (included as `-I`).
  // perDevice feeds the device symbol name for diagnostics; arches feeds the
  // architecture information in the `__AIEARCH__` define.
  HostRuntimeLibs rt = getHostRuntimeLibs(getInstallDir(), hostTarget);
  std::string outputName = hostOutputName;
  return bundle(aieInc.out, arches.out)
      .join<File>(
          std::move(outputName),
          [rt](const Node<std::string> &incs, const Node<std::string> &arches,
               Item<File> &out) -> mlir::LogicalResult {
            // Host compilation supports a single device only.
            if (incs.items.size() != 1) {
              llvm::errs()
                  << "aiecc: host compilation requires exactly one device, "
                  << "but " << incs.items.size()
                  << " were found; select one with --device-name\n";
              return mlir::failure();
            }
            if (arches.items.size() != 1 || incs.items.size() != 1)
              llvm::reportFatalInternalError(
                  "host exe expects one device's arch and include dir");
            // Materialize aie_inc.cpp; its directory goes on the include path.
            std::string incDir = std::string(
                llvm::sys::path::parent_path(incs.items.front().asFile()));
            const std::string &arch = arches.items.front().get();

            if (!dryRun && reportMissingHostRuntimeLibs(rt, /*aiesim=*/false))
              return mlir::failure();

            // Compilation command
            ShellCommand cmd{"clang++"};
            cmd.arg("-std=c++17");
            if (!hostTarget.empty()) {
              cmd.arg("--target=" + hostTarget);
            }
            if (!sysroot.empty()) {
              cmd.arg("--sysroot=" + sysroot);
              if (hostTarget == "aarch64-linux-gnu") {
                cmd.arg("--gcc-toolchain=" + sysroot + "/usr");
              }
            }
            cmd.arg(rt.memoryAllocator)
                .arg("-I" + rt.xaiengineInclude)
                .arg("-L" + rt.xaiengineLib)
                .arg("-Wl,-R" + rt.xaiengineLib)
                .arg("-I" + incDir)
                .arg("-fuse-ld=lld")
                .arg("-lm")
                .arg("-lxaienginecdo");
            cmd.arg(aieArchDefine(arch));
            for (const auto &d : hostIncludeDirs) {
              cmd.arg("-I" + d);
            }
            for (const auto &d : hostLibDirs) {
              cmd.arg("-L" + d);
            }
            for (const auto &l : hostLibs) {
              cmd.arg("-l" + l);
            }
            // Host sources and host-compiler flags arrive after the `--`
            // separator and are forwarded verbatim.
            for (const auto &a : hostPassthroughArgs) {
              cmd.arg(a);
            }
            cmd.output("-o");
            return cmd(out);
          });
}

// AIE-simulator work-folder subgraph. Emits the `sim/` folder the aiesimulator
// consumes: the graph/shim/scsim descriptors, the ps.so co-simulation model,
// the `.target` marker, and the `aiesim.sh` launcher.
//
// Each artifact is its own edge/Item. They are declared with work-dir-relative
// names, so as intermediates they land in the `.prj` (aiesim.sh derives
// `--pkg-dir` from its own location) rather than under `--output-dir`. A single
// aggregator edge depends on them all and forces each onto disk via asFile();
// the caller requests that aggregator as an output when `--aiesim` is set.
//
// Multiple devices would collide on the fixed `sim/` layout; the engine's
// duplicate-path guard surfaces that (aiesim targets a single device).
EdgeWithTypedOutput<File> &
buildAiesimSubgraph(mlir::MLIRContext &context,
                    EdgeWithTypedOutput<OpInModule<DeviceOp>> &staticPerDevice,
                    EdgeWithTypedOutput<std::string> &aieInc) {
  std::string installDir = getInstallDir();
  std::string aietoolsRoot = discoverAietoolsDir(aietoolsDir.getValue());

  // graph.xpe / aieshim_solution.aiesol / scsim_config.json: in-process
  // translations of the per-device module.
  auto &xpe = staticPerDevice.map<std::string>(
      "sim/reports/graph.xpe",
      [](const Item<OpInModule<DeviceOp>> &item,
         Item<std::string> &out) -> mlir::LogicalResult {
        DeviceOp d = item.get().op;
        llvm::raw_string_ostream os(out.value.emplace());
        return xilinx::AIE::AIETranslateGraphXPE(item.get().module.get(), os,
                                                 d.getSymName());
      });
  auto &shim = staticPerDevice.map<std::string>(
      "sim/arch/aieshim_solution.aiesol",
      [](const Item<OpInModule<DeviceOp>> &item,
         Item<std::string> &out) -> mlir::LogicalResult {
        DeviceOp d = item.get().op;
        llvm::raw_string_ostream os(out.value.emplace());
        return xilinx::AIE::AIETranslateShimSolution(item.get().module.get(),
                                                     os, d.getSymName());
      });
  auto &scsim = staticPerDevice.map<std::string>(
      "sim/config/scsim_config.json",
      [](const Item<OpInModule<DeviceOp>> &item,
         Item<std::string> &out) -> mlir::LogicalResult {
        DeviceOp d = item.get().op;
        llvm::raw_string_ostream os(out.value.emplace());
        return xilinx::AIE::AIETranslateSCSimConfig(item.get().module.get(), os,
                                                    d.getSymName());
      });

  // The routing description `aie-translate --aie-flows-to-json` produces
  // belongs to the route visualizer, not to aiesimulator, which reads only the
  // graph/shim/scsim descriptors and ps.so. Run
  // tools/aie-routing-command-line/mlir2json.sh to obtain it.

  // ps.so: the SystemC co-simulation model. clang++ links the toolchain's
  // `genwrapper_for_ps.cpp` (which #includes aie_inc.cpp from the work dir)
  // together with the user's host sources against the aiesim runtime.
  auto &ps =
      bundle(staticPerDevice.out, aieInc.out)
          .join<File>(
              "sim/ps/ps.so",
              [installDir,
               aietoolsRoot](const Node<OpInModule<DeviceOp>> &devs,
                             const Node<std::string> &incs,
                             Item<File> &out) -> mlir::LogicalResult {
                if (devs.items.empty() || incs.items.empty())
                  llvm::reportFatalInternalError(
                      "ps.so needs a device and its include directory");
                mlir::ModuleOp mod = devs.items.front().get().module.get();
                DeviceOp d = devs.items.front().get().op;
                std::string aieTarget = detectAIETarget(mod, d.getSymName());
                std::string archUpper = llvm::StringRef(aieTarget).upper();

                std::string genwrapper = installDir + "/aie_runtime_lib/" +
                                         archUpper +
                                         "/aiesim/genwrapper_for_ps.cpp";
                if (!dryRun && !llvm::sys::fs::exists(genwrapper)) {
                  llvm::errs() << "aiecc: aiesim requires " << genwrapper
                               << " (aietools/runtime lib for " << archUpper
                               << " not installed)\n";
                  return mlir::failure();
                }
                // Materialize aie_inc.cpp; genwrapper's `#include
                // "aie_inc.cpp"` resolves against its directory on the include
                // path.
                std::string incDir = std::string(
                    llvm::sys::path::parent_path(incs.items.front().asFile()));

                HostRuntimeLibs rt = getHostRuntimeLibs(installDir, hostTarget);
                if (!dryRun &&
                    reportMissingHostRuntimeLibs(rt, /*aiesim=*/true))
                  return mlir::failure();

                ShellCommand cmd{"clang++"};
                cmd.arg("-O2")
                    .arg("-fuse-ld=lld")
                    .arg("-shared")
                    .arg("-fPIC")
                    .arg("-flto")
                    .arg("-fpermissive")
                    .arg("-DAIE_OPTION_SCALAR_FLOAT_ON_VECTOR")
                    .arg("-Wno-deprecated-declarations")
                    .arg("-Wno-enum-constexpr-conversion")
                    .arg("-Wno-format-security")
                    .arg("-DSC_INCLUDE_DYNAMIC_PROCESSES")
                    .arg("-D__AIESIM__")
                    .arg("-D__PS_INIT_AIE__")
                    .arg("-Og")
                    .arg("-Dmain(...)=ps_main(...)")
                    .arg(aieArchDefine(aieTarget))
                    .arg("-I" + incDir)
                    .arg("-I" + aietoolsRoot + "/include")
                    .arg("-I" + rt.xaiengineInclude)
                    .arg("-I" + aietoolsRoot + "/data/osci_systemc/include")
                    .arg("-I" + aietoolsRoot + "/include/xtlm/include")
                    .arg("-I" + aietoolsRoot +
                         "/include/common_cpp/common_cpp_v1_0/include")
                    .arg("-I" + rt.testLibInclude);
                if (llvm::sys::fs::exists(rt.simMemoryAllocator)) {
                  cmd.arg(rt.simMemoryAllocator);
                }
                cmd.arg("-L" + rt.xaiengineLib)
                    .arg("-lxaienginecdo")
                    .arg("-L" + aietoolsRoot + "/lib/lnx64.o")
                    .arg("-L" + aietoolsRoot + "/lib/lnx64.o/Ubuntu")
                    .arg("-L" + aietoolsRoot + "/data/osci_systemc/lib/lnx64")
                    .arg("-Wl,--as-needed")
                    .arg("-lsystemc")
                    .arg("-lxtlm");
                for (const auto &dir : hostIncludeDirs) {
                  cmd.arg("-I" + dir);
                }
                for (const auto &dir : hostLibDirs) {
                  cmd.arg("-L" + dir);
                }
                for (const auto &lib : hostLibs) {
                  cmd.arg("-l" + lib);
                }
                for (const auto &a : hostPassthroughArgs) {
                  cmd.arg(a);
                }
                cmd.arg(genwrapper).output("-o");
                return cmd(out);
              });

  // Literal sidecars: the simulator target marker and the launcher script.
  auto &target = staticPerDevice.map<std::string>(
      "sim/.target",
      [](const Item<OpInModule<DeviceOp>> &,
         Item<std::string> &out) -> mlir::LogicalResult {
        out.value = "hw\n";
        return mlir::success();
      });
  auto &script = staticPerDevice.map<std::string>(
      "aiesim.sh",
      [](const Item<OpInModule<DeviceOp>> &,
         Item<std::string> &out) -> mlir::LogicalResult {
        out.value = R"(#!/bin/sh
prj_name=$(basename $(dirname $(realpath $0)))
root=$(dirname $(dirname $(realpath $0)))
vcd_filename=foo
if [ -n "$1" ]; then
  vcd_filename=$1
fi
cd $root
aiesimulator --pkg-dir=${prj_name}/sim --dump-vcd ${vcd_filename}
)";
        return mlir::success();
      });

  // Aggregator: depend on every sim artifact and force each onto disk. The
  // sim edges are work-dir intermediates, so their consumer (this edge) is what
  // materializes them -- via asFile(), the Item abstraction's "I need this on
  // disk" request -- into the `.prj`. Produces no file of its own.
  auto &aiesim =
      bundle(xpe.out, shim.out, scsim.out, ps.out, target.out, script.out)
          .join<File>("aiesim.stamp",
                      [](const Node<std::string> &xpe,
                         const Node<std::string> &shim,
                         const Node<std::string> &scsim, const Node<File> &ps,
                         const Node<std::string> &target,
                         const Node<std::string> &script,
                         Item<File> &out) -> mlir::LogicalResult {
                        const NodeBase *nodes[] = {&xpe, &shim,   &scsim,
                                                   &ps,  &target, &script};
                        for (const NodeBase *n : nodes) {
                          for (const ItemBase *it : n->itemRefs()) {
                            (void)it->asFile();
                          }
                        }
                        out.value = File{};
                        return mlir::success();
                      });
  aiesim.producesFiles = false;
  return aiesim;
}

// Translate each runtime sequence into its NPU program: one NpuProgram item
// (the transaction instruction binary + its source-location map, if
// `withLocmap`) per sequence, keyed "<device>_<sequence>".
//
// DDR-patch ABI: XRT (and CPU) consume the folded firmware ABI; HRX consumes
// the producer-independent (unfolded) insts.bin and adds the AIE DDR aperture
// offset for every arg itself. cl::opt defaults to true, so only pass the
// flag when unfolding is requested.
EdgeWithTypedOutput<NpuProgram> &buildNpuProgramSubgraph(
    EdgeWithTypedOutput<OpInModule<xilinx::AIE::RuntimeSequenceOp>> &perSeq,
    std::string programName, bool foldDDRAddrOffset, bool withLocmap,
    const std::shared_ptr<xilinx::AIE::NpuConfigCache> &configs) {
  auto &npuProgram = perSeq.map<NpuProgram>(
      std::move(programName),
      [foldDDRAddrOffset, withLocmap,
       configs](const Item<OpInModule<xilinx::AIE::RuntimeSequenceOp>> &item,
                Item<NpuProgram> &out) -> mlir::LogicalResult {
        xilinx::AIE::RuntimeSequenceOp seq = item.get().op;
        DeviceOp devOp = seq->getParentOfType<DeviceOp>();
        NpuProgram prog;
        prog.deviceName = devOp.getSymName().str();
        std::vector<uint32_t> insts;
        if (mlir::failed(xilinx::AIE::AIETranslateNpuToBinary(
                item.get().module.get(), insts, devOp.getSymName(),
                seq.getSymName(), withLocmap ? &prog.locmap : nullptr,
                foldDDRAddrOffset, configs.get()))) {
          return mlir::failure();
        }
        prog.insts = wordsToBytes(insts);
        out.value = std::move(prog);
        return mlir::success();
      });
  npuProgram.producesFiles = false;
  return npuProgram;
}

} // namespace

//===----------------------------------------------------------------------===//
// Main compilation graph
//===----------------------------------------------------------------------===//

// The device named `root` and every device its sequences load or configure,
// transitively: a full ELF for `root` has to carry their PDIs too.
static llvm::StringSet<> devicesReachedFrom(mlir::ModuleOp module,
                                            llvm::StringRef root) {
  llvm::StringSet<> reached;
  llvm::SmallVector<llvm::StringRef> work{root};
  while (!work.empty()) {
    llvm::StringRef name = work.pop_back_val();
    if (!reached.insert(name).second)
      continue;
    auto device = module.lookupSymbol<xilinx::AIE::DeviceOp>(name);
    if (!device)
      continue;
    device.walk([&](mlir::Operation *op) {
      if (auto load = llvm::dyn_cast<xilinx::AIEX::NpuLoadPdiOp>(op)) {
        if (std::optional<llvm::StringRef> ref = load.getDeviceRef())
          work.push_back(*ref);
      } else if (auto configure =
                     llvm::dyn_cast<xilinx::AIEX::ConfigureOp>(op)) {
        work.push_back(configure.getSymbol());
      }
    });
  }
  return reached;
}

// A core's data region as the probe link measured it: its bytes and the
// alignment its sections start at.
struct MeasuredRegion {
  int64_t bytes = 0;
  int64_t align = 1;
};
// What the probe link measured of each core's own sections, as
// `<device>:<core>` (the device's aie.core ops counted in order) to its
// region; the probe's consumers fill it in from their worker threads.
struct MeasuredCoreData {
  std::mutex mutex;
  llvm::StringMap<MeasuredRegion> regions;
};

// Records the measured data region of each of `mod`'s cores that declares no
// data_size; recordBankDemand set the measurements on the cores.
static void recordMeasuredCores(mlir::ModuleOp mod,
                                MeasuredCoreData &measuredCores) {
  std::lock_guard<std::mutex> lock(measuredCores.mutex);
  for (auto device : mod.getOps<xilinx::AIE::DeviceOp>())
    for (auto [ordinal, core] :
         llvm::enumerate(device.getOps<xilinx::AIE::CoreOp>()))
      if (auto bytes = core.getMeasuredDataSize(); bytes && !core.getDataSize())
        measuredCores.regions[llvm::formatv("{0}:{1}",
                                            mlir::FlatSymbolRefAttr::get(
                                                device.getSymNameAttr()),
                                            ordinal)
                                  .str()] = {
            *bytes, core.getMeasuredDataAlignment().value_or(1)};
}

// What a graph is built for: the build itself, or measuring the cores' own
// sections on a provisional placement before the build places them.
enum class GraphPurpose { Build, MeasureCoreSections };

// The edge that places the design's logical tiles.
static constexpr llvm::StringLiteral kPlacedEdge = "placed.mlir";
// The edge that routes the placed design's flows.
static constexpr llvm::StringLiteral kRoutedEdge = "input_physical.mlir";
// The edge that places the compiled design's buffers.
static constexpr llvm::StringLiteral kAddressesEdge =
    "input_with_addresses.mlir";
// The edge that allocates the placed design's objectFIFOs.
static constexpr llvm::StringLiteral kWithSymbolsEdge =
    "input_with_symbols.mlir";

// Refuse what aiecc does not compile for AIE4 devices. `aie4Graph` is whether
// main() built the AIE4 full-ELF graph.
static mlir::LogicalResult verifyAie4Module(mlir::ModuleOp module,
                                            bool aie4Graph) {
  using xilinx::AIE::DeviceOp;
  auto isAie4 = [](DeviceOp d) {
    return llvm::isa<xilinx::AIE::AIE4TargetModel>(d.getTargetModel());
  };
  auto devices = module.getOps<DeviceOp>();
  auto aie4 = llvm::find_if(devices, isAie4);
  if (aie4 == devices.end()) {
    if (enableAIE4Vectorization)
      return module.emitError(
          "--enable-aie4-vectorization applies to AIE4 devices only");
    return mlir::success();
  }
  if (auto other = llvm::find_if_not(devices, isAie4); other != devices.end())
    return (*other).emitOpError("cannot be compiled with the AIE4 device '")
           << (*aie4).getSymName() << "'";
  // The AIE4 partition may be reset whenever the context is idle, so every
  // sequence must keep its own reset.
  if (reconfigInitEntry)
    return (*aie4).emitOpError(
        "cannot take --reconfig-init-entry: the AIE4 array does not keep its "
        "state for a hardware context");
  if (generateCtrlpkt)
    return (*aie4).emitOpError(
        "has no standalone control packets on AIE4 (--get-ctrlpkt); with "
        "--load-pdi-to-ctrl-pkt the full ELF carries them");
  if (generateXclbin || generatePdi || generateCdo || generateNpuInsts ||
      generateElf)
    return (*aie4).emitOpError(
        "has no xclbin, PDI, CDO or instruction stream on AIE4 (--get-xclbin, "
        "--get-pdi, --get-cdo, --get-npu-insts, --get-elf); compile it to a "
        "full ELF with --get-full-elf");
  if (wantFullElf && !aie4Graph)
    return (*aie4).emitOpError(
        "needs its input as a file to compile to an AIE4 full ELF");
  return mlir::success();
}

// Assemble the full compilation artifact graph into `g` and return the list of
// requested output edges. Edges named via `--cut` are appended to `cutEdges`
// (and built) so a `--checkpoint` can capture them as its cut points. Edges
// that must run but write nothing are appended to `checkEdges`. A non-null
// `cache` is --device-cache, which the graph uses only when this build's
// outputs allow it. `keptDevices` are the devices --device-name keeps, or
// empty to keep all. `measuredCores` receives the probe link's measurements,
// which placing again charges. `sharedObjects` is main()'s one instance, so a
// later placement attempt's core objects reuse an earlier attempt's where the
// canonical IR, arch and stack space did not change. `aie4` builds the AIE4
// full ELF instead of the PDI one.
static std::vector<EdgeBase *>
buildMainGraph(mlir::MLIRContext &context, Graph &g,
               std::vector<EdgeBase *> &cutEdges,
               std::vector<EdgeBase *> &checkEdges, DeviceCache *cache,
               llvm::StringSet<> keptDevices, MeasuredCoreData &measuredCores,
               const std::shared_ptr<SharedCoreObjects> &sharedObjects,
               const std::shared_ptr<ExpandedLink::Expansions> &linkExpansions,
               GraphPurpose purpose, bool aie4) {
  bool measuring = purpose == GraphPurpose::MeasureCoreSections;

  //--------------------------------------------------------------------------//
  // Helpers
  //--------------------------------------------------------------------------//

  using xilinx::AIE::CoreOp;
  using xilinx::AIE::DeviceOp;
  using xilinx::AIE::RuntimeSequenceOp;
  using xilinx::AIE::TileOp;
  using ModRef = mlir::OwningOpRef<mlir::ModuleOp>;

  std::string inputFile = getInputFilename();

  std::string workDirStr = getWorkDir();
  std::string lldPath = ShellCommand::resolveTool("ld.lld");

  // Bytes the linker script grants each core for its own sections. The script
  // edge fills this in and the link's failure hint reads it, and both run on
  // the graph's worker threads.
  struct DataRegionSizes {
    std::mutex mutex;
    llvm::StringMap<int64_t> size;
  };
  auto dataRegionBytes = std::make_shared<DataRegionSizes>();

  // What each core's own sections want from each bank, measured from a probe
  // link before placement runs. The placement edge fills this in; the ld script
  // and the failure hint read it.
  struct BankDemand {
    std::mutex mutex;
    llvm::StringMap<llvm::SmallVector<xilinx::aiecc::BankSectionSize>> byCore;
  };
  auto bankDemand = std::make_shared<BankDemand>();

  auto elfLookup = [](const Node<Directory> &elfs) {
    auto byKey = std::make_shared<llvm::StringMap<std::string>>();
    for (const auto &item : elfs.items) {
      (*byKey)[item.key] = item.filePath;
    }
    return [byKey](CoreOp coreOp) -> std::string {
      return byKey->lookup(coreKey(coreOp));
    };
  };

  auto matchesDeviceFilter = [keptDevices =
                                  std::move(keptDevices)](DeviceOp d) {
    if (xilinx::AIE::AIEDialect::IsCtrlPktOverlayAttrHelper(d.getContext())
            .isAttrPresent(d))
      return d.getSymName() == deviceName.getValue() ||
             (loadPdiToCtrlPkt && wantFullElf);
    // Empty reset devices synthesized by --expand-load-pdis must always be
    // included, regardless of --device-name.
    return keptDevices.empty() || d.getSymName().starts_with("empty_") ||
           keptDevices.contains(d.getSymName());
  };

  auto matchesSequenceFilter =
      [seqFilter = sequenceName.getValue()](RuntimeSequenceOp s) {
        // The init entry is kept whatever --sequence-name says, since the other
        // entries rely on it.
        return seqFilter.empty() || s.getSymName() == seqFilter ||
               (reconfigInitEntry &&
                s.getSymName() == xilinx::AIEX::initEntrySequenceName);
      };

  // Split a whole-module edge into one item per DeviceOp (keyed by bare device
  // name), then drop devices that don't match --device-name.
  auto splitPerDevice = [&matchesDeviceFilter](EdgeWithTypedOutput<ModRef> &src,
                                               std::string nameFmt,
                                               std::string filterName)
      -> EdgeWithTypedOutput<OpInModule<DeviceOp>> & {
    return src
        .split<OpInModule<DeviceOp>>(std::move(nameFmt),
                                     SplitIRAction<DeviceOp>([](DeviceOp d) {
                                       return d.getSymName().str();
                                     }))
        .filter(std::move(filterName),
                [matchesDeviceFilter](const OpInModule<DeviceOp> &x) {
                  return matchesDeviceFilter(DeviceOp(x.op));
                });
  };

  //--------------------------------------------------------------------------//
  // Graph
  //--------------------------------------------------------------------------//

  std::vector<EdgeBase *> outputs;
  auto &input = g.fileInput(inputFile, "input.mlir");

  // --default-stack-size stands in for the target's built-in default on any
  // core that leaves stack_size absent. It runs ahead of every reader of
  // CoreOp::getEffectiveStackSize(): tile placement, buffer placement, the
  // stack-size check, and the core, BCF and ldscript emitters.
  auto &withDefaultStackSize = input.map<ModRef>(
      "default_stack_size.mlir",
      [stackSize = defaultStackSize.getValue(), ctx = &context,
       aie4](const Item<File> &in, Item<ModRef> &out) -> mlir::LogicalResult {
        out.value = asModule(in, ctx);
        if (!out.value->get()) {
          return mlir::failure();
        }
        if (mlir::failed(verifyAie4Module(out.value->get(), aie4)))
          return mlir::failure();
        if (stackSize > 0) {
          populateDefaultStackSize(out.value->get(), stackSize);
        }
        // Measurements carried in the input are an earlier build's; this one
        // takes its own or goes without.
        out.value->get().walk([](CoreOp core) {
          core.removeMeasuredStackSizeAttr();
          core.removeMeasuredDataSizeAttr();
          core.removeMeasuredDataAlignmentAttr();
          core.removeMeasuredBankSizesAttr();
          core.removeMeasuredBankAlignmentsAttr();
          core.removeMeasuredDataRangesAttr();
        });
        return verifyStackSizeOverrides(out.value->get());
      });

  const bool ctrlOverlay =
      ctrlPktOverlay.getValue() || loadPdiToCtrlPkt.getValue();
  auto &traced =
      withDefaultStackSize
          .map<ModRef>(
              kPlacedEdge.str(),
              PassPipeline{getPlacementPipeline(
                  &context, coresPerCol.getValue(), placerType.getValue(),
                  saSeed.getValue(),
                  measuring ? saEffort.getValue() / 16 : saEffort.getValue(),
                  placementBudget.getValue(), llvm::to_vector(saWalkedFifos),
                  measuring ? llvm::SmallVector<std::string>()
                            : llvm::to_vector(saCoreDataSizes),
                  ctrlOverlay, ctrlpktAdaptiveOverlay.getValue(),
                  packetSwObjFifos.getValue())})
          .map<ModRef>("traced.mlir", PassPipeline{getTracePipeline(&context)});

  // Everything a core needs before it can be compiled: objectFifo lowering
  // (which creates buffers), lock and BD ids, and the core-body lowerings.
  // Buffer addresses are not among them; see the placement edge below.
  auto withSymbolsPipeline =
      [dyn = dynamicObjFifos.getValue(), pkt = packetSwObjFifos.getValue(),
       ctrl = ctrlOverlay, ldpdi = loadPdiToCtrlPkt.getValue(),
       bf16 = bf16Emulation.getValue(),
       skipVerify = skipObjectFifoVerify.getValue(), opt = optLevel.getValue(),
       queueSpace = checkQueueSpace.getValue(),
       adaptiveOverlay = ctrlpktAdaptiveOverlay.getValue(),
       span = ctrlpktMulticastSpan.getValue(),
       aie4 = enableAIE4Vectorization.getValue()](
          mlir::MLIRContext *ctx, mlir::ModuleOp mod,
          llvm::ArrayRef<int> coverColumns) {
        return getInputWithAddressesPipeline(
            ctx, mod, dyn, pkt, ctrl, bf16, opt, ldpdi, skipVerify,
            /*assignAddresses=*/false, coverColumns, adaptiveOverlay,
            queueSpace, span, aie4);
      };
  auto routedCache = std::make_shared<RoutedCache>();
  using ModEdge = EdgeWithTypedOutput<ModRef>;
  auto &withSymbols =
      ctrlOverlay
          ? static_cast<ModEdge &>(traced.map<ModRef>(
                kWithSymbolsEdge.str(),
                OverlayCoverage{&context, withSymbolsPipeline, routedCache}))
          : static_cast<ModEdge &>(traced.map<ModRef>(
                kWithSymbolsEdge.str(),
                PassPipeline{&context,
                             [withSymbolsPipeline](mlir::MLIRContext *ctx,
                                                   mlir::ModuleOp mod) {
                               return withSymbolsPipeline(ctx, mod, {});
                             }}));

  // Scratchpad run-time parameters sidecar file
  auto &paramsFile = withSymbols.map<std::string>(
      "params.txt", [](const ModRef &mod) -> std::string {
        std::string txt;
        llvm::raw_string_ostream os(txt);
        xilinx::AIEX::emitScratchpadParamsFile(mod.get(), os);
        return txt;
      });

  auto &routed =
      ctrlOverlay
          ? static_cast<ModEdge &>(withSymbols.map<ModRef>(
                kRoutedEdge.str(), CachedRouting{&context, routedCache}))
          : static_cast<ModEdge &>(withSymbols.map<ModRef>(
                kRoutedEdge.str(), PassPipeline{getRoutingPipeline(&context)}));

  // A provisional placement only needs its cores compiled, which routing does
  // not change and may not even manage.
  ModEdge &cores = measuring ? withSymbols : routed;
  // The device cache's key and every compile or link of a core read the files
  // the cores link; all of them are downstream of this view.
  auto &unplaced =
      awaitLinkFiles
          ? static_cast<EdgeWithTypedOutput<ModRef> &>(cores.filter(
                "awaitLinkFiles",
                [sharedObjects](const ModRef &) -> mlir::FailureOr<bool> {
                  if (sharedObjects->linkFilesReady)
                    return true;
                  if (verbose)
                    llvm::errs() << "aiecc: awaiting the link files\n";
                  std::string line;
                  if (!std::getline(std::cin, line)) {
                    llvm::errs() << "aiecc: stdin closed before the link "
                                    "files were ready\n";
                    return mlir::failure();
                  }
                  sharedObjects->linkFilesReady = true;
                  return true;
                }))
          : cores;

  // Everything that compiles or places a core reads the routed module through
  // this view, so the device cache's lookup runs before any of it.
  auto &compileInput =
      cache ? static_cast<EdgeWithTypedOutput<ModRef> &>(unplaced.filter(
                  "deviceCacheLookup",
                  [cache, matchesDeviceFilter, inputFile,
                   workDirStr](const ModRef &mod) {
                    cache->lookup(
                        mod.get(), matchesDeviceFilter, [&](llvm::StringRef f) {
                          return resolveExternalPath(f, inputFile, workDirStr);
                        });
                    return true;
                  }))
            : static_cast<EdgeWithTypedOutput<ModRef> &>(unplaced);

  // Split every core once, then filter into compile / pre-baked subviews.
  auto &allCores =
      compileInput
          .split<OpInModule<CoreOp>>(
              "perCore_{0}.mlir",
              SplitIRAction<CoreOp>([](CoreOp c) { return coreKey(c); }))
          .filter("perCoreInDevice",
                  [matchesDeviceFilter](const OpInModule<CoreOp> &x) {
                    return matchesDeviceFilter(
                        CoreOp(x.op)->getParentOfType<DeviceOp>());
                  });

  // Cores whose MLIR we must compile. A core without an `elf_file` attribute is
  // always compiled. A core that already carries an `elf_file` normally needs
  // no compilation -- its ELF is used verbatim (see `preBakedElfs`).
  // However, some external tests that manually link pre-baked cores rely on a
  // per-core BCF being emitted for every core, so if chess is enabled we
  // compile all cores regardless.
  //
  // A build whose only use of the cores is placing the buffers its runtime
  // sequences name compiles just the cores on those tiles; see
  // `sequenceCoresOnly` at the end of this function, which decides it once the
  // outputs are known.
  //
  // A device the cache holds compiles none of its cores.
  auto sequenceCoresOnly = std::make_shared<bool>(false);
  auto cachedDevice = [cache](CoreOp c) {
    return cache && cache->isHit(c->getParentOfType<DeviceOp>());
  };
  auto compilesCore = [sequenceCoresOnly, cachedDevice](CoreOp c) {
    return (!c.getElfFileAttr() || xbridge) && !cachedDevice(c) &&
           (!*sequenceCoresOnly || runtimeCodeReferencesCoreTile(c));
  };
  auto &perCore = allCores.filter("perCoreCompile",
                                  [compilesCore](const OpInModule<CoreOp> &x) {
                                    return compilesCore(CoreOp(x.op));
                                  });

  // Cores whose `elf_file` attribute already points to a built object.
  auto &preBakedElfs =
      allCores
          .filter("preBakedCores",
                  [](const OpInModule<CoreOp> &x) {
                    return (bool)CoreOp(x.op).getElfFileAttr();
                  })
          .map<File>("preBakedElfs_{0}.elf",
                     [](const Item<OpInModule<CoreOp>> &item,
                        Item<File> &out) -> mlir::LogicalResult {
                       CoreOp core = item.get().op;
                       out.filePath =
                           absolutePath(core.getElfFileAttr().getValue());
                       out.value = File{};
                       return mlir::success();
                     });
  preBakedElfs.producesFiles = false;

  // Peano models a bank as an address space and schedules around conflicts
  // between them, so a moved stack has to be declared or the backend reasons
  // about stack accesses in the wrong bank. 5..8 are banks A..D; a core that
  // leaves the stack where it has always been reports bank A, which is also
  // llc's default.
  auto &perCoreStackSpace = perCore.map<std::string>(
      "perCoreStackSpace_{0}.txt",
      [](const Item<OpInModule<CoreOp>> &core,
         Item<std::string> &out) -> mlir::LogicalResult {
        CoreOp op(core.get().op);
        std::optional<int> bank = stackAddressSpaceBank(op);
        if (!bank) {
          out.value = "";
          return mlir::success();
        }
        if (*bank != 0) {
          bool hasObjects = false;
          if (auto files = op.getLinkFiles())
            hasObjects = !files->empty();
          else
            hasObjects = op.getLinkWith().has_value();
          if (xchesscc || xbridge || hasObjects) {
            op.emitError()
                << "a stack outside memory bank A requires Peano compilation "
                   "with no separately compiled link_files: their stack bank "
                   "assumptions cannot be verified. Use stack bank A, or "
                   "compile kernels as LLVM IR with link_with_mode = \"merge\" "
                   "and without --xchesscc/--xbridge";
            return mlir::failure();
          }
        }
        out.value = std::to_string(5 + *bank);
        return mlir::success();
      });

  // Per-core arch string (feeds link --target= and llc --march=).
  auto &perCoreArches = perCore.map<std::string>(
      "perCoreArches_{0}.txt", [](const OpInModule<CoreOp> &core) {
        return detectAIETarget(
            core.module.get(),
            core.op->getParentOfType<DeviceOp>().getSymName());
      });

  // Per-core .o node. Two strategies selectable, differing only in how many
  // times the lowering pipeline runs:
  //   * unified: lower once per device, then carve that module into one module
  //     per core;
  //   * per-core: lower once per core, each run on a clone of its device.
  // Either way every core compiles its own object, so the object stage keeps
  // its per-core parallelism.

  auto &physicalPerDevice = splitPerDevice(
      unplaced, "perDeviceCompile_{0}.mlir", "perDeviceCompileMatching");
  auto &perDeviceArches = physicalPerDevice.map<std::string>(
      "perDeviceArches_{0}.txt", [](const OpInModule<DeviceOp> &dev) {
        return detectAIETarget(dev.module.get(), DeviceOp(dev.op).getSymName());
      });

  // Unified strategy
  // Lower once per device, then carve out one module per core. Keyed like
  // `perCore`, so the per-core arches and link files below apply unchanged --
  // except that `perCore` drops the cores `compilesCore` rejects, so filter the
  // carved set to match or the object subgraph joins on a key its other inputs
  // do not have.
  auto &unifiedPerCoreLowered = compileInput.split<ModRef>(
      "lowered_{0}.mlir",
      [matchesDeviceFilter, compilesCore, opt = optLevel.getValue(),
       flush = enableAIE4Vectorization.getValue()](const Item<ModRef> &mod) {
        return splitLoweredCores(mod.get().get(), matchesDeviceFilter,
                                 compilesCore, opt, flush);
      });

  // Per-core strategy
  auto &perCoreLowered = perCore.map<ModRef>(
      "lowered_{0}.mlir",
      [opt = optLevel.getValue(), flush = enableAIE4Vectorization.getValue()](
          const Item<OpInModule<CoreOp>> &item, Item<ModRef> &out) {
        CoreOp core = item.get().op;
        auto tile = mlir::cast<TileOp>(core.getTile().getDefiningOp());
        return loweringPipeline(item.get().module.get(),
                                core->getParentOfType<DeviceOp>().getSymName(),
                                tile.getCol(), tile.getRow(), opt, flush, out);
      });
  // Merge-mode link artifacts for this core, llvm-linked into its own module.
  auto &perCoreIRLinkFiles = perCore.map<std::vector<std::string>>(
      "perCoreIRLinkFiles_{0}.txt",
      [inputFile, workDirStr](const OpInModule<CoreOp> &core) {
        return collectCoreIRLinkFiles(CoreOp(core.op), inputFile, workDirStr);
      });
  auto perCoreCompilation =
      buildObjectSubgraph(perCoreLowered, perCoreArches, perCoreIRLinkFiles,
                          perCoreStackSpace, "objects_{0}.o", sharedObjects);

  auto unifiedCompilation = buildObjectSubgraph(
      unifiedPerCoreLowered, perCoreArches, perCoreIRLinkFiles,
      perCoreStackSpace, "objects_{0}.o", sharedObjects);

  auto compilation = doUnified ? unifiedCompilation : perCoreCompilation;
  auto &objects = compilation.object;
  auto &optimizedIR = compilation.optimizedIR;

  // Probe scripts, from the unplaced module. Emitted by the same function as
  // the real ones so ENTRY, KEEP and the discarded sections cannot drift: a
  // probe whose garbage collection differs from the real link would measure
  // the wrong sections.
  auto &probeScripts = perCore.map<std::string>(
      "probeScripts_{0}.ld.script",
      [inputFile, workDirStr,
       sharedObjects](const Item<OpInModule<CoreOp>> &item,
                      Item<std::string> &out) -> mlir::LogicalResult {
        CoreOp op = item.get().op;
        auto tile = mlir::cast<TileOp>(op.getTile().getDefiningOp());
        llvm::raw_string_ostream os(out.value.emplace());
        xilinx::AIE::LdScriptLayout layout;
        if (mlir::failed(xilinx::AIE::AIETranslateToLdScript(
                item.get().module.get(), os, tile.getCol(), tile.getRow(),
                op->getParentOfType<DeviceOp>().getSymName(), /*probe=*/true,
                [&](llvm::StringRef f) {
                  return resolveExternalPath(f, inputFile, workDirStr);
                },
                &layout)))
          return mlir::failure();
        recordScriptLayout(*sharedObjects, *out.value, std::move(layout));
        return mlir::success();
      });

  // Whether the real link runs; see the end of this function, which decides it
  // once the outputs are known.
  auto realLinkFollows = std::make_shared<bool>(true);

  // The peano link driver the probe and the real link share. They differ only
  // in linker flags, so with `linkExpansions` shared by every graph aiecc
  // builds, one `clang -###` per target expands them all.
  auto peanoLinkDriver = [&]() {
    return ShellCommand{"clang"}
        .arg("-O" + std::to_string(optLevel))
        .value("--target=", "-none-unknown-elf")
        .arg(lldPath.empty() ? "-fuse-ld=lld" : "-fuse-ld=" + lldPath)
        .input()
        // aiecc runs the links in parallel; lld would also start a thread per
        // CPU for each.
        .arg("-Wl,--threads=1")
        .arg("-Wl,--gc-sections")
        // The relocations carry the call graph that the stack-size check
        // walks. They are non-alloc, so they use no tile memory.
        .arg("-Wl,--emit-relocs")
        .arg("-Wl,--orphan-handling=error")
        .input("-Wl,-T,")
        .output("-o");
  };

  // The probe link. Same objects, same garbage collection and the same script
  // generator as the real link, but with every region offered whole, so the
  // sections that land in each bank are sized only by what the objects hold.
  // Buffer symbols stand at their memory's base rather than placed: their
  // addresses are not known yet, and reachability -- which is all garbage
  // collection depends on -- does not care where they live. Every other symbol
  // must resolve, as in the real link: a call to a missing function would
  // leave a frame out of the measured stack.
  EdgeWithTypedOutput<Directory> &probeElfs =
      bundle(perCoreArches.out, objects.out, probeScripts.out)
          .map<Directory>(
              "probeElfs_{0}.elf",
              SharedLink{
                  ExpandedLink{
                      peanoLinkDriver()
                          // A probe that cannot run costs placement quality,
                          // never correctness, when the real link runs: the
                          // core is placed as it was before any of this, and
                          // whatever stopped the probe stops the real link too,
                          // where it is reported properly. Without one (an
                          // instruction stream alone), nothing would, and the
                          // stream would address buffers placed apart from the
                          // image's, so the probe must run.
                          .optional(realLinkFollows),
                      {"--no-check-sections"},
                      linkExpansions},
                  sharedObjects})
          .threadSafe();

  if (measuring)
    return {
        &bundle(probeElfs.out, compileInput.out)
             .join<ModRef>(
                 "core_measurements.mlir",
                 [elfLookup, bankDemand, &measuredCores](
                     const Node<Directory> &probes, const Node<ModRef> &modN,
                     Item<ModRef> &out) -> mlir::LogicalResult {
                   out.value = ModRef(modN.get().get().clone());
                   recordBankDemand(out.value->get(), elfLookup(probes),
                                    *bankDemand, !noMeasureDataSize.getValue());
                   recordMeasuredCores(out.value->get(), measuredCores);
                   return mlir::success();
                 })};

  // Compile before placement so the probe can reserve each bank's static data.
  // Buffer references lower to declarations; the final linker script supplies
  // their addresses. Address-dependent consumers read this placement edge.
  // Chess uses native storage constraints and cannot use the LLD probe, so its
  // placement depends on the compiled objects without recording bank demand.
  bool useProbe = !xchesscc && !xbridge;
  auto &placementInput = useProbe ? probeElfs : objects;
  auto &physical =
      bundle(placementInput.out, objects.out, compileInput.out)
          .join<ModRef>(
              kAddressesEdge.str(),
              [&context, elfLookup, bankDemand, useProbe, cache,
               &measuredCores](const Node<Directory> &probes,
                               const Node<Directory> &coreObjects,
                               const Node<ModRef> &modN,
                               Item<ModRef> &out) -> mlir::LogicalResult {
                out.value = ModRef(modN.get().get().clone());
                mlir::ModuleOp mod = out.value->get();
                auto placeCompiled = [&]() -> mlir::LogicalResult {
                  if (useProbe) {
                    recordBankDemand(mod, elfLookup(probes), *bankDemand,
                                     !noMeasureDataSize.getValue());
                    recordMeasuredCores(mod, measuredCores);
                    if (!noMeasureStackSize.getValue() &&
                        mlir::failed(recordStackDemand(
                            mod, elfLookup(probes), elfLookup(coreObjects)))) {
                      return mlir::failure();
                    }
                  }
                  // A prebaked core is never probed -- its ELF is used
                  // verbatim -- so read the extents it already holds straight
                  // from it.
                  recordPrebakedRanges(mod, [](xilinx::AIE::CoreOp core) {
                    return absolutePath(core.getElfFileAttr().getValue());
                  });
                  auto pm = getAssignBufferAddressesPipeline(
                      &context, placementBudget.getValue());
                  for (auto device : mod.getOps<DeviceOp>()) {
                    if ((!cache || !cache->isHit(device)) &&
                        mlir::failed(runPasses(*pm, device))) {
                      return mlir::failure();
                    }
                  }
                  return mlir::success();
                };
                return cache ? cache->place(mod, placeCompiled)
                             : placeCompiled();
              });

  // An instruction stream runs on an image compiled elsewhere, so its static
  // design must be that image's; say what differs, and what to pin, instead
  // of emitting a stream that hangs.
  auto &imageCheck = physical.map<std::string>(
      "image_check.txt",
      [&context](const Item<ModRef> &in,
                 Item<std::string> &out) -> mlir::LogicalResult {
        ModRef copy(in.get().get().clone());
        mlir::PassManager pm(&context);
        xilinx::AIE::AIECheckAgainstImageOptions options;
        options.clImage = checkAgainstImage.getValue();
        pm.addPass(xilinx::AIE::createAIECheckAgainstImagePass(options));
        if (mlir::failed(pm.run(copy.get())))
          return mlir::failure();
        out.value = "matches " + checkAgainstImage.getValue() + "\n";
        return mlir::success();
      });

  // Per-core view of the placed module, for anything that needs addresses.
  auto &placedCores =
      physical
          .split<OpInModule<CoreOp>>(
              "placedCore_{0}.mlir",
              SplitIRAction<CoreOp>([](CoreOp c) { return coreKey(c); }))
          .filter("placedCoreCompile", [cachedDevice](
                                           const OpInModule<CoreOp> &x) {
            CoreOp core(x.op);
            return (!core.getElfFileAttr() || xbridge) && !cachedDevice(core);
          });

  // ld scripts (with link_files absolutized so INPUT() is cwd-invariant).
  auto &ldScripts =
      placedCores.map<std::string>(
          "ldScripts_{0}.ld.script",
          [inputFile, workDirStr, dataRegionBytes,
           sharedObjects](const Item<OpInModule<CoreOp>> &item,
                          Item<std::string> &out) -> mlir::LogicalResult {
            CoreOp op = item.get().op;
            auto tile = mlir::cast<TileOp>(op.getTile().getDefiningOp());
            {
              llvm::SmallVector<xilinx::AIE::BufferOp> tileBuffers;
              if (auto device = tile->getParentOfType<DeviceOp>()) {
                for (auto buffer : device.getOps<xilinx::AIE::BufferOp>()) {
                  if (buffer.getTileOp() == tile) {
                    tileBuffers.push_back(buffer);
                  }
                }
              }
              std::lock_guard<std::mutex> guard(dataRegionBytes->mutex);
              dataRegionBytes->size[item.key] =
                  xilinx::AIE::coreDataRegion(tile, tileBuffers).size;
            }
            // Peano-only guard. `link_files` entries become INPUT() directives,
            // and lld falls back to parsing a non-object INPUT() as a linker
            // script: a textual .ll dies with the useless `ld.lld: error:
            // <file>:1: malformed number`. Bitcode is fine -- lld accepts a .bc
            // as an LTO input -- so only .ll is rejected, and only here: the
            // chess linker consumes the BCF emitter's output instead and has
            // its own rules.
            if (!xbridge) {
              auto isTextualIR = [&](llvm::StringRef f) {
                if (!f.ends_with(".ll")) {
                  return false;
                }
                llvm::errs()
                    << "aiecc: link file '" << f << "' on core ("
                    << tile.getCol() << ", " << tile.getRow()
                    << ") is textual LLVM IR, which ld.lld cannot link (it "
                       "reads unrecognized inputs as linker scripts and fails "
                       "with \"malformed number\"). Add link_with_mode = "
                       "\"merge\" to the kernel declaration so aiecc "
                       "llvm-links it into the core, or assemble it to "
                       "bitcode (.bc) or an object (.o).\n";
                return true;
              };
              // Mirror the emitter's precedence exactly (see
              // AIETranslateToLdScript): when link_files is present the
              // deprecated core-level link_with is not emitted, so it must not
              // be diagnosed either.
              if (auto filesAttr = op.getLinkFiles()) {
                for (auto f : filesAttr->getAsRange<mlir::StringAttr>()) {
                  if (isTextualIR(f.getValue())) {
                    return mlir::failure();
                  }
                }
              } else if (auto fileAttr = op.getLinkWith()) {
                if (isTextualIR(fileAttr.value())) {
                  return mlir::failure();
                }
              }
            }
            llvm::raw_string_ostream os(out.value.emplace());
            xilinx::AIE::LdScriptLayout layout;
            if (mlir::failed(xilinx::AIE::AIETranslateToLdScript(
                    item.get().module.get(), os, tile.getCol(), tile.getRow(),
                    op->getParentOfType<DeviceOp>().getSymName(),
                    /*probe=*/false,
                    [&](llvm::StringRef f) {
                      return resolveExternalPath(f, inputFile, workDirStr);
                    },
                    &layout)))
              return mlir::failure();
            recordScriptLayout(*sharedObjects, *out.value, std::move(layout));
            return mlir::success();
          });

  // Link each core's object into its .elf; user can chose between
  // chess/xbridge or peano

  // chess linking
  // The BCF names each buffer's address, so it reads the placed module.
  auto &bcfScripts = placedCores.map<std::string>(
      "{0}.bcf",
      [](const Item<OpInModule<CoreOp>> &item,
         Item<std::string> &out) -> mlir::LogicalResult {
        CoreOp op = item.get().op;
        auto tile = mlir::cast<TileOp>(op.getTile().getDefiningOp());
        llvm::raw_string_ostream os(out.value.emplace());
        return xilinx::AIE::AIETranslateToBCF(
            item.get().module.get(), os, tile.getCol(), tile.getRow(),
            op->getParentOfType<DeviceOp>().getSymName());
      });
  auto &linkWithObjs = bcfScripts.map<std::vector<std::string>>(
      "linkwith_{0}.txt",
      [inputFile,
       workDirStr](const Item<std::string> &bcf,
                   Item<std::vector<std::string>> &out) -> mlir::LogicalResult {
        std::vector<std::string> resolved;
        for (const auto &f : parseBcfIncludeFiles(bcf.get())) {
          resolved.push_back(resolveExternalPath(f, inputFile, workDirStr));
        }
        out.value = std::move(resolved);
        return mlir::success();
      });
  // Chess link: the ELF and the sidecar files chess writes beside it (`.map`,
  // `.lst`, ...) land in the output `Directory`; `+w` scratch shares it too.
  EdgeWithTypedOutput<Directory> &chessElfs =
      bundle(perCoreArches.out, objects.out, linkWithObjs.out, bcfScripts.out)
          .map<Directory>("elfs_{0}.elf", ShellCommand{"xchesscc_wrapper"}
                                              .value()
                                              .arg("+w")
                                              .outputDir()
                                              .arg("-d")
                                              .arg("-f")
                                              .input()
                                              .inputs()
                                              .arg("+l")
                                              .input()
                                              .output("-o"))
          .threadSafe();

  // peano linking
  EdgeWithTypedOutput<Directory> &peanoElfs =
      bundle(perCoreArches.out, objects.out, ldScripts.out)
          .map<Directory>(
              "elfs_{0}.elf",
              SharedLink{
                  ExpandedLink{
                      peanoLinkDriver().explainFailure([dataRegionBytes](
                                                           llvm::StringRef log,
                                                           llvm::StringRef
                                                               key) {
                        // Bank sections can shrink the default data region at
                        // link time, so the original region plus overflow is an
                        // upper bound on the reservation needed, not an exact
                        // measure.
                        std::optional<int64_t> over =
                            parseLinkOverflowBytes(log, "data");
                        if (over) {
                          int64_t granted = 0;
                          {
                            std::lock_guard<std::mutex> guard(
                                dataRegionBytes->mutex);
                            auto it = dataRegionBytes->size.find(key);
                            if (it != dataRegionBytes->size.end()) {
                              granted = it->second;
                            }
                          }
                          int64_t need = granted + *over;
                          llvm::errs()
                              << "aiecc: core " << key
                              << " needs space for up to " << need
                              << " bytes of static data (constant arrays such "
                                 "as lookup tables and strings). That does not "
                                 "fit in the space left after buffer "
                                 "allocation, but it may fit if you reserve it "
                                 "explicitly. Set data_size on the core: "
                                 "aie.core(%tile) { ... } { data_size = "
                              << need
                              << " : i32 }, or Worker(..., data_size=" << need
                              << ") in IRON.\n";
                        }
                        if (size_t at =
                                log.find("will not fit in region 'bank");
                            at != llvm::StringRef::npos) {
                          llvm::StringRef bank =
                              log.substr(at +
                                         strlen("will not fit in region '"))
                                  .take_while([](char c) { return c != '\''; });
                          std::optional<int64_t> bankOver =
                              parseLinkOverflowBytes(log, bank);
                          llvm::errs() << "aiecc: core " << key
                                       << ": a static pinned to " << bank
                                       << " does not fit there";
                          if (bankOver) {
                            llvm::errs() << ", by " << *bankOver << " bytes";
                          }
                          // Reaching here means the reservation was wrong
                          // rather than absent: placement measures each core's
                          // objects and holds room for them, so the usual
                          // causes are a probe that could not run and a Chess
                          // build, which has no reservations to make.
                          llvm::errs()
                              << ". Placement reserves what a core's objects "
                                 "measure, so either that measurement was "
                                 "unavailable for this core, or something "
                                 "outside it grew afterwards.\n";
                        }
                        if (log.contains("will not fit in region 'program'")) {
                          llvm::errs()
                              << "aiecc: core " << key
                              << ": its code exceeds the program memory "
                                 "available to code on this tile, so only "
                                 "the code itself can shrink. Split the work "
                                 "across more cores, remove unused kernels "
                                 "from link_files, or build the core at a "
                                 "lower optimization level.\n";
                        }
                      }),
                      {},
                      linkExpansions},
                  sharedObjects})
          .threadSafe();

  // Fresh per-core ELFs (Chess/xbridge or Peano). Cores that already carry an
  // `elf_file` attribute are handled separately by `preBakedElfs` and merged
  // into `physicalWithElfs`.
  EdgeWithTypedOutput<Directory> &compiledElfs =
      xbridge ? chessElfs : peanoElfs;

  // Each measurement reads the linked ELFs and writes its result into a clone
  // of the physical IR. Both run before `physicalWithElfs`, so a failure ends
  // the run before any artifact that depends on a core is written.
  EdgeWithTypedOutput<ModRef> *measured = &physical;
  if (!noMeasureStackSize.getValue()) {
    measured = &bundle(compiledElfs.out, measured->out)
                    .join<ModRef>(
                        "measured_stack_sizes.mlir",
                        [elfLookup](const Node<Directory> &elfs,
                                    const Node<ModRef> &physicalN,
                                    Item<ModRef> &out) -> mlir::LogicalResult {
                          out.value = ModRef(physicalN.get().get().clone());
                          return checkStackSizeRequirements(out.value->get(),
                                                            elfLookup(elfs));
                        });
  }
  if (!noMeasureDataSize.getValue()) {
    measured = &bundle(compiledElfs.out, measured->out)
                    .join<ModRef>(
                        "measured_data_sizes.mlir",
                        [elfLookup](const Node<Directory> &elfs,
                                    const Node<ModRef> &physicalN,
                                    Item<ModRef> &out) -> mlir::LogicalResult {
                          out.value = ModRef(physicalN.get().get().clone());
                          return checkDataSizeRequirements(out.value->get(),
                                                           elfLookup(elfs));
                        });
  }
  if (!noCheckBankPlacement.getValue()) {
    measured =
        &bundle(compiledElfs.out, objects.out, measured->out)
             .join<ModRef>(
                 "checked_bank_placement.mlir",
                 [elfLookup, inputFile,
                  workDirStr](const Node<Directory> &elfs,
                              const Node<Directory> &coreObjects,
                              const Node<ModRef> &physicalN,
                              Item<ModRef> &out) -> mlir::LogicalResult {
                   out.value = ModRef(physicalN.get().get().clone());
                   return checkBankPlacement(
                       out.value->get(), elfLookup(elfs),
                       elfLookup(coreObjects), [&](llvm::StringRef p) {
                         return resolveExternalPath(p, inputFile, workDirStr);
                       });
                 });
  }
  if (checkLutBanks.getValue()) {
    measured =
        &bundle(compiledElfs.out, optimizedIR.out, preBakedElfs.out,
                measured->out)
             .join<ModRef>(
                 "checked_lut_banks.mlir",
                 [elfLookup, inputFile, workDirStr](
                     const Node<Directory> &elfs, const Node<File> &coreIR,
                     const Node<File> &preBaked, const Node<ModRef> &physicalN,
                     Item<ModRef> &out) -> mlir::LogicalResult {
                   out.value = ModRef(physicalN.get().get().clone());
                   if (dryRun)
                     return mlir::success();
                   if (!preBaked.items.empty()) {
                     llvm::errs()
                         << "aiecc: --check-lut-banks cannot verify a prebuilt "
                            "core elf_file without its compiler IR: "
                         << preBaked.items.front().filePath << "\n";
                     return mlir::failure();
                   }
                   llvm::StringMap<std::string> irByKey;
                   for (const auto &item : coreIR.items)
                     irByKey[item.key] = item.asFile();
                   return checkLutBankSeparation(
                       out.value->get(), elfLookup(elfs),
                       [&](CoreOp core) {
                         return irByKey.lookup(coreKey(core));
                       },
                       [&](llvm::StringRef p) {
                         return resolveExternalPath(p, inputFile, workDirStr);
                       });
                 });
  }
  EdgeWithTypedOutput<ModRef> &physicalForElfs = *measured;

  // --- Per-device configuration artifacts ---------------------------------

  // Patch ELF paths back into the physical IR
  auto &physicalWithElfs =
      bundle(compiledElfs.out, preBakedElfs.out, physicalForElfs.out)
          .join<ModRef>(
              "physical_with_elfs.mlir",
              [cache, &context](const Node<Directory> &compiled,
                                const Node<File> &preBaked,
                                const Node<ModRef> &physicalN,
                                Item<ModRef> &out) -> mlir::LogicalResult {
                // ELF paths must be absolute for the aie-codegen loader.
                llvm::StringMap<std::string> byKey;
                for (const auto &item : compiled.items) {
                  byKey[item.key] = absolutePath(item.filePath);
                }
                for (const auto &item : preBaked.items) {
                  byKey[item.key] = absolutePath(item.filePath);
                }
                mlir::OwningOpRef<mlir::ModuleOp> annotated =
                    physicalN.get().get().clone();
                mlir::PassManager pm(&context);
                pm.addPass(
                    xilinx::AIE::createAIEAnnotateCoreLockAcquiresPass());
                if (mlir::failed(pm.run(*annotated)))
                  return mlir::failure();
                out.value = patchCoreElfFiles(*annotated, byKey);
                if (cache) {
                  cache->link(out.value->get(), byKey);
                }
                return mlir::success();
              });

  // NPU runtime-sequence lowering needs only the placed+routed `physical`
  // module, and from it only the addresses of the buffers the sequences name,
  // which is what lets `sequenceCoresOnly` skip the other cores. It reads
  // `physical` through its own view so that decision can tell this use apart
  // from every other. Three cases reference the compiled cores and so run on
  // the ELF-patched `physicalWithElfs` module instead:
  //   * --expand-load-pdis references the compiled cores directly.
  //   * the transaction output embeds each core's compiled program:
  //     `convert-aie-to-transaction` reads each core's `elf_file` to emit a
  //     `@configure` sequence that reprograms the cores, so the cores must be
  //     lowered (a core without an `elf_file` is skipped from the transaction).
  //   * --load-pdi-to-ctrl-pkt expands the configuration into control packets
  //     (via the same expand-load-pdi machinery), which likewise needs the
  //     compiled cores.
  //   * the AIE4 full ELF embeds the cores' programs in its control code.
  bool npuTransactionsNeedCoresLowered =
      expandLoadPdis.getValue() || generateTxn || loadPdiToCtrlPkt.getValue() ||
      (aie4 && wantFullElf);
  auto &sequencePlacement =
      physical.filter("sequencePlacement", [](const ModRef &) { return true; });
  EdgeWithTypedOutput<ModRef> &npuLoweringInput =
      npuTransactionsNeedCoresLowered
          ? static_cast<EdgeWithTypedOutput<ModRef> &>(physicalWithElfs)
          : static_cast<EdgeWithTypedOutput<ModRef> &>(sequencePlacement);
  // NPU instruction sequence lowering. The default and --load-pdi-to-ctrl-pkt
  // flows share the materialize + expand prefix and diverge at DMA lowering.
  EdgeWithTypedOutput<ModRef> &npuMaterialized =
      noMaterialize.getValue()
          ? npuLoweringInput
          : static_cast<EdgeWithTypedOutput<ModRef> &>(
                npuLoweringInput
                    .map<ModRef>("npu_materialized.mlir",
                                 PassPipeline{getMaterializeRuntimeSeqPipeline(
                                     &context)})
                    .takesInput());

  // For --load-pdi-to-ctrl-pkt this edge holds the control-packet ops before
  // DMA lowering: the extraction point for the control-packet binary.
  bool ctrlPkt = loadPdiToCtrlPkt.getValue();
  auto expandPipeline =
      [&context, ctrlPkt](
          EdgeWithTypedOutput<ModRef> &src) -> EdgeWithTypedOutput<ModRef> & {
    return src
        .map<ModRef>(
            "npu_expanded.mlir",
            PassPipeline{&context,
                         [ctrlPkt](mlir::MLIRContext *ctx, mlir::ModuleOp) {
                           return getExpandLoadPdiPipeline(ctx, ctrlPkt);
                         }})
        .takesInput();
  };

  // --load-pdi-to-ctrl-pkt expands first: its tail consumes the control-packet
  // ops the expansion emits. Built only there, so "npu_expanded.mlir" names at
  // most one edge.
  EdgeWithTypedOutput<ModRef> *ctrlPktExpanded =
      ctrlPkt ? &expandPipeline(npuMaterialized) : nullptr;

  // The default tail unrolls runtime-sequence loops and pools dynamic BDs; the
  // ctrl-packet sequence is straight-line and only needs the per-device tail,
  // after its control packets are lowered to DMA.
  //
  // Elsewhere the DMA lowering runs first: aie-dma-to-npu's write32 patterns
  // only match writes carrying a buffer symbol, and npu_materialized already
  // carries those, so the expansion's writes need nothing from it.
  EdgeWithTypedOutput<ModRef> &npuDmaLowered =
      ctrlPktExpanded
          ? ctrlPktExpanded
                ->map<ModRef>("ctrlpkt_to_dma.mlir",
                              PassPipeline{getCtrlPktToDmaPipeline(&context)})
                .map<ModRef>(
                    "ctrlpkt_npu_lowered.mlir",
                    PassPipeline{getPerDeviceDmaLoweringPipeline(&context)})
          : npuMaterialized
                .map<ModRef>("npu_dma_lowered.mlir",
                             PassPipeline{getNpuDmaLoweringPipeline(&context)})
                .takesInput();

  // The control-packet extraction point: the ctrl-pkt flow reads its data off
  // the expanded module before the DMA lowering rewrites it (see
  // `ctrlPktExpandedPerSeq`), so this edge is deliberately the pre-DMA one
  // there.
  EdgeWithTypedOutput<ModRef> &npuExpanded = ctrlPktExpanded ? *ctrlPktExpanded
                                             : expandLoadPdis.getValue()
                                                 ? expandPipeline(npuDmaLowered)
                                                 : npuDmaLowered;

  // What the runtime sequence is actually built from, which must be past the
  // DMA lowering in every configuration.
  EdgeWithTypedOutput<ModRef> &npuSequence =
      ctrlPkt ? npuDmaLowered : npuExpanded;

  auto &npuLowered =
      npuSequence
          .map<ModRef>("npu_lowered.mlir",
                       [&context](auto &&item,
                                  Item<ModRef> &out) -> mlir::LogicalResult {
                         ModRef mod = asModule(
                             std::forward<decltype(item)>(item), &context);
                         assignDevicePdiIds(*mod);
                         assignLoadPdiIds(*mod);
                         out.value = std::move(mod);
                         return mlir::success();
                       })
          .takesInput();

  // Root of the static configuration branch; contains compiled cores, etc., to
  // produce xclbins, or feed into the full ELF. Usually, this is completely
  // independent from the NPU runtime sequence compilation; however, two passes
  // synthesize new empty_0/1 reset devices (via the shared expand-load-pdi
  // machinery), for which we must also generate PDIs / control packets, so the
  // static branch must observe those devices by rooting on `npuLowered`:
  //   * --expand-load-pdis generates the empty_0/1 devices directly.
  //   * --load-pdi-to-ctrl-pkt runs the same expansion (with ctrl-pkt=true) and
  //     additionally materializes the reconfigure runtime sequence, so the
  //     control-packet flow (getControlPacketPipeline) sees a lowered module
  //     rather than un-materialized `aiex.configure`/`aiex.run` ops.
  EdgeWithTypedOutput<ModRef> &staticInput =
      (expandLoadPdis.getValue() || loadPdiToCtrlPkt.getValue())
          ? static_cast<EdgeWithTypedOutput<ModRef> &>(npuLowered)
          : static_cast<EdgeWithTypedOutput<ModRef> &>(physicalWithElfs);
  auto &staticPerDevice =
      splitPerDevice(staticInput, "perDevice_{0}.mlir", "perDeviceMatching");

  // Per-device CDO binaries. The CDO is a *directory* of `.bin` files (the
  // libxaie v2 configuration), so it is a `Directory` bundle: filePath is the
  // directory itself and its whole contents travel together.
  auto &cdo = staticPerDevice.map<Directory>(
      "cdo_{0}",
      [](const Item<OpInModule<DeviceOp>> &item,
         Item<Directory> &out) -> mlir::LogicalResult {
        DeviceOp d = item.get().op;
        // CDO: NPU and AIE-ML (AIE2) devices. The PDI/xclbin built from it
        // are NPU-only (checked in the BIF step).
        if (!d.getTargetModel().hasProperty(
                xilinx::AIE::AIETargetModel::IsNPU) &&
            d.getTargetModel().getTargetArch() != xilinx::AIE::AIEArch::AIE2) {
          llvm::errs() << "aiecc: --get-cdo requires an NPU or AIE-ML (AIE2) "
                          "device, but '"
                       << d.getSymName() << "' is neither\n";
          return mlir::failure();
        }
        const std::string &cdoDir = out.filePath;
        out.value = Directory{cdoDir};
        if (dryRun) {
          return mlir::success();
        }
        // The CDO output path is itself a directory that the translation
        // writes its `.bin` files into, so create it here (prepareItem only
        // makes the parent)
        if (llvm::sys::fs::create_directories(cdoDir)) {
          return mlir::failure();
        }
        if (mlir::failed(xilinx::AIE::AIETranslateToCDODirect(
                item.get().module.get(), cdoDir, d.getSymName(), false, false,
                false, false, false, /*enableCores=*/true))) {
          return mlir::failure();
        }
        return mlir::success();
      });

  // CDO + BIF → PDI via bootgen
  auto &bif =
      bundle(staticPerDevice.out, cdo.out)
          .map<std::string>(
              "bif_{0}.bif",
              [](const Item<OpInModule<DeviceOp>> &devItem,
                 const Item<Directory> &cdoItem,
                 Item<std::string> &out) -> mlir::LogicalResult {
                DeviceOp d = devItem.get().op;
                // The BIF (id_code, image id) and the xclbin built from the
                // PDI are NPU-specific.
                if (!d.getTargetModel().hasProperty(
                        xilinx::AIE::AIETargetModel::IsNPU)) {
                  llvm::errs() << "aiecc: --get-pdi/-xclbin are NPU-only, "
                                  "but '"
                               << d.getSymName() << "' is not an NPU device\n";
                  return mlir::failure();
                }
                // The real path drops Windows 8.3 short names
                // (ADMINI~1), which bootgen cannot read.
                llvm::SmallString<256> dir;
                if (llvm::sys::fs::real_path(cdoItem.asFile(), dir))
                  dir = absolutePath(cdoItem.asFile());
                llvm::StringRef path = dir;
                if (path.size() > 1 && path[1] == ':' && llvm::isAlpha(path[0]))
                  path = path.drop_front(2);
                // bootgen's BIF lexer reads a file name from
                // these characters alone.
                size_t bad = path.find_first_not_of(
                    "abcdefghijklmnopqrstuvwxyz"
                    "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
                    "/\\()@!#$%^&+._ -");
                if (bad != llvm::StringRef::npos) {
                  llvm::errs() << "aiecc: bootgen cannot read a path "
                                  "holding '"
                               << path[bad] << "': " << dir
                               << "; build in a directory whose path "
                                  "has none\n";
                  return mlir::failure();
                }
                out.value = makeBifText(dir, d.getSymName());
                return mlir::success();
              });

  // BIF → PDI
#ifdef AIECC_HAS_BOOTGEN_LIBRARY
  auto &pdi = bif.map<File>(pdiName.getValue(),
                            [](const Item<std::string> &bifItem,
                               Item<File> &out) -> mlir::LogicalResult {
                              if (dryRun) {
                                std::error_code ec;
                                llvm::raw_fd_ostream f(out.filePath, ec);
                                out.value = File{};
                                return mlir::success();
                              }
                              return assemblePdi(bifItem, out, verbose);
                            });
#else
  auto &pdi = bif.map<File>(pdiName.getValue(), ShellCommand{"bootgen"}
                                                    .arg("-arch")
                                                    .arg("versal")
                                                    .arg("-image")
                                                    .input()
                                                    .arg("-o")
                                                    .output()
                                                    .arg("-w"));
#endif // AIECC_HAS_BOOTGEN_LIBRARY

  // Per-device control-packet artifacts: the control-packet binary and the
  // DMA sequence that streams it in.
  auto &ctrlpktLowered = staticPerDevice.map<ModRef>(
      "ctrlpkt_lowered_{0}.mlir",
      [&context](const Item<OpInModule<DeviceOp>> &item,
                 Item<ModRef> &out) -> mlir::LogicalResult {
        DeviceOp d = item.get().op;
        ModRef clone = item.get().module.get().clone();
        auto pm =
            getControlPacketPipeline(&context, /*elfDir=*/"", d.getSymName());
        if (!pm || mlir::failed(runPasses(*pm, *clone))) {
          return mlir::failure();
        }
        out.value = std::move(clone);
        return mlir::success();
      });

  auto &ctrlpkt = ctrlpktLowered.map<std::vector<char>>(
      ctrlpktName.getValue(),
      emitBinary<ModRef>(
          [](const Item<ModRef> &item, std::vector<uint32_t> &words) {
            return xilinx::AIE::AIETranslateControlPacketsToUI32Vec(
                item.get().get(), words, item.key, "");
          }));

  auto &ctrlpktDmaSeq = ctrlpktLowered.map<std::vector<char>>(
      ctrlpktDmaSeqName.getValue(),
      emitBinary<ModRef>(
          [&context](const Item<ModRef> &item,
                     std::vector<uint32_t> &words) -> mlir::LogicalResult {
            ModRef clone = item.get().get().clone();
            auto pm = getControlPacketDmaPipeline(&context);
            if (mlir::failed(runPasses(*pm, *clone))) {
              return mlir::failure();
            }
            // DDR-patch ABI: XRT (and CPU) consume the folded firmware ABI; HRX
            // consumes the producer-independent (unfolded) insts.bin and adds
            // the AIE DDR aperture offset for every arg itself. cl::opt
            // defaults to true, so only pass the flag when unfolding is
            // requested.
            return xilinx::AIE::AIETranslateNpuToBinary(
                clone.get(), words, item.key, "",
                /*locmap=*/nullptr,
                /*foldDDRAddrOffset=*/foldDDRAddrOffsetOpt.getValue());
          }));

  // Partial ELF containing the DMA sequence and the control packet data;
  // this is still used in combination with an xclbin. The
  // ctrlpkt_extbuf_{0}.json patch tells the assembler which runtime argument
  // slot carries the control-packet buffer and how large it is.
  auto &ctrlpktExtBuf =
      bundle(staticPerDevice.out, ctrlpkt.out)
          .map<llvm::json::Value>(
              "ctrlpkt_extbuf_{0}.json",
              [seqFilter = sequenceName.getValue()](
                  const Item<OpInModule<DeviceOp>> &devItem,
                  const Item<std::vector<char>> &ctrlItem,
                  Item<llvm::json::Value> &out) -> mlir::LogicalResult {
                out.value = makeCtrlpktExtBufJson(
                    devItem.get().op, ctrlItem.get().size(), seqFilter);
                return mlir::success();
              });

  // When --get-elf is also set, the combined control-packet ELF is the
  // artifact the user asked for at --elf-name (the plain instruction ELF is
  // skipped whenever control packets are generated). Otherwise it goes to
  // --ctrlpkt-elf-name.
  std::string ctrlpktElfOutName = (generateElf && generateCtrlpkt)
                                      ? elfName.getValue()
                                      : ctrlpktElfName.getValue();

#ifdef AIECC_HAS_AIEBU_LIBRARY
  auto &ctrlpktElf =
      bundle(ctrlpktDmaSeq.out, ctrlpkt.out, ctrlpktExtBuf.out)
          .map<File>(llvm::sys::path::filename(ctrlpktElfOutName).str() +
                         ".unstamped",
                     [](const Item<std::vector<char>> &dmaSeqItem,
                        const Item<std::vector<char>> &ctrlItem,
                        const Item<llvm::json::Value> &patchItem,
                        Item<File> &out) -> mlir::LogicalResult {
                       std::string patch =
                           llvm::formatv("{0:2}", patchItem.get()).str();
                       return assembleElf(dmaSeqItem.get(), ctrlItem.get(),
                                          llvm::StringRef(patch), out, verbose);
                     });
#else
  auto &ctrlpktElf =
      bundle(ctrlpktDmaSeq.out, ctrlpkt.out, ctrlpktExtBuf.out)
          .map<File>(llvm::sys::path::filename(ctrlpktElfOutName).str() +
                         ".unstamped",
                     ShellCommand{"aiebu-asm"}
                         .arg("-t")
                         .arg("aie2txn")
                         .arg("-c")
                         .input()
                         .arg("-p")
                         .input()
                         .arg("-j")
                         .input()
                         .arg("-o")
                         .output());
#endif // AIECC_HAS_AIEBU_LIBRARY

  // Per-device xclbin (memory topology + kernel metadata + PDI partition).
  auto &memTopo = staticPerDevice.map<llvm::json::Value>(
      "memTopology_{0}.json",
      [](const OpInModule<DeviceOp> &) { return makeMemTopologyJson(); });

  std::string kName = xclbinKernelName, iName = xclbinInstanceName,
              kId = xclbinKernelId;
  auto &kernels = staticPerDevice.map<llvm::json::Value>(
      "kernels_{0}.json",
      [kName, iName, kId, seqFilter = sequenceName.getValue()](
          const Item<OpInModule<DeviceOp>> &devItem,
          Item<llvm::json::Value> &out) -> mlir::LogicalResult {
        int numHostBOs = computeNumHostBOs(devItem.get().op, seqFilter);
        if (numHostBOs > kMaxHostBOs) {
          llvm::errs() << "error: device '" << devItem.key << "' has "
                       << numHostBOs
                       << " host buffer arguments, which exceeds the maximum "
                          "supported and verified count of "
                       << kMaxHostBOs
                       << ". Reduce the number of host buffer arguments.\n";
          return mlir::failure();
        }
        out.value = makeKernelsJson(kName, iName, kId, numHostBOs);
        return mlir::success();
      });

  // Partition JSON: bundle staticPerDevice with pdi to declare the dep.
  auto &partition =
      bundle(staticPerDevice.out, pdi.out)
          .map<llvm::json::Value>(
              "partition_{0}.json",
              [kId](const Item<OpInModule<DeviceOp>> &devItem,
                    const Item<File> &pdiItem, Item<llvm::json::Value> &out) {
                out.value = makePartitionJson(
                    devItem.get().op, absolutePath(pdiItem.asFile()), kId);
                return mlir::success();
              });

  // xclbin assembly. Two selectable options:
  //  * from scratch: memory topology + kernel metadata + PDI partition;
  //  * --xclbin-input: extend an existing xclbin by merging this design's PDI
  //    into its AIE_PARTITION and adding the kernel.

  // From-scratch flow
  EdgeWithTypedOutput<File> &xclbinFromScratch =
      bundle(memTopo.out, kernels.out, partition.out)
          .map<File>(xclbinName.getValue(), ShellCommand{"xclbinutil"}
                                                .arg("--add-replace-section")
                                                .input("MEM_TOPOLOGY:JSON:")
                                                .arg("--add-kernel")
                                                .input()
                                                .arg("--add-replace-section")
                                                .input("AIE_PARTITION:JSON:")
                                                .arg("--force")
                                                .arg("--output")
                                                .output());

  // --xclbin-input flow: dump the existing xclbin's AIE_PARTITION, append this
  // design's first PDI to it, then re-emit with the merged partition and our
  // kernel
  const std::string &inXclbin = xclbinInput.getValue();
  // xclbinutil can only emit the section to a file; lift it into a parsed JSON
  // payload (via the json Deserializer) so the merge below works on the
  // in-memory object.
  // TODO: Feels like the Item deserializer abstraction should handle this
  // deserialization step from a shell command, but it does not yet.
  auto &inputPartitionFile = staticPerDevice.map<File>(
      "input_aie_partition_{0}.json", ShellCommand{"xclbinutil"}
                                          .arg("--dump-section")
                                          .outputConcat("AIE_PARTITION:JSON:")
                                          .arg("--force")
                                          .arg("--quiet")
                                          .arg("--input")
                                          .arg(inXclbin));
  auto &inputPartition = inputPartitionFile.map<llvm::json::Value>(
      "input_aie_partition_parsed_{0}.json",
      deserializeFile<llvm::json::Value>());

  auto &mergedPartition =
      bundle(inputPartition.out, partition.out)
          .map<llvm::json::Value>(
              "merged_partition_{0}.json",
              [](const Item<llvm::json::Value> &inPart,
                 const Item<llvm::json::Value> &newPart,
                 Item<llvm::json::Value> &out) -> mlir::LogicalResult {
                llvm::json::Value merged = inPart.get();
                auto *inObj = merged.getAsObject();
                const auto *newObj = newPart.get().getAsObject();
                auto *inPartObj =
                    inObj ? inObj->getObject("aie_partition") : nullptr;
                const auto *newPartObj =
                    newObj ? newObj->getObject("aie_partition") : nullptr;
                auto *inPDIs =
                    inPartObj ? inPartObj->getArray("PDIs") : nullptr;
                const auto *newPDIs =
                    newPartObj ? newPartObj->getArray("PDIs") : nullptr;
                if (!inPDIs || !newPDIs || newPDIs->empty()) {
                  llvm::errs() << "aiecc: malformed AIE_PARTITION when "
                                  "merging --xclbin-input\n";
                  return mlir::failure();
                }
                // Append only this design's first PDI.
                inPDIs->push_back((*newPDIs)[0]);
                out.value = std::move(merged);
                return mlir::success();
              });

  EdgeWithTypedOutput<File> &xclbinExtended =
      bundle(kernels.out, mergedPartition.out)
          .map<File>(xclbinName.getValue(), ShellCommand{"xclbinutil"}
                                                .arg("--input")
                                                .arg(inXclbin)
                                                .arg("--add-kernel")
                                                .input()
                                                .arg("--add-replace-section")
                                                .input("AIE_PARTITION:JSON:")
                                                .arg("--force")
                                                .arg("--output")
                                                .output());

  EdgeWithTypedOutput<File> &xclbin =
      xclbinInput.empty() ? xclbinFromScratch : xclbinExtended;

  //--------------------------------------------------------------------------//
  // NPU instruction-sequence branch
  //--------------------------------------------------------------------------//
  auto &npuLoweredPerDevice =
      splitPerDevice(npuLowered, "perDeviceNPULowered_{0}.mlir",
                     "perDeviceNPULoweredMatching");

  // Per-device transaction configuration MLIR. `convert-aie-to-transaction`
  // reads each core's ELF (the patched IR carries absolute `elf_file` paths,
  // so the empty elf-dir is only a fallback) and emits a `@configure` runtime
  // sequence of write/blockwrite ops. The cores are lowered because
  // `npuLoweringInput` selects the ELF-patched module whenever the transaction
  // output is requested (see `npuTransactionsNeedCoresLowered`).
  auto &txn = npuLoweredPerDevice.map<ModRef>(
      txnName.getValue(),
      [&context](const Item<OpInModule<DeviceOp>> &item,
                 Item<ModRef> &out) -> mlir::LogicalResult {
        DeviceOp d = item.get().op;
        ModRef clone = item.get().module.get().clone();
        auto pm =
            getTransactionPipeline(&context, /*elfDir=*/"", d.getSymName());
        if (!pm || mlir::failed(runPasses(*pm, *clone))) {
          return mlir::failure();
        }
        out.value = std::move(clone);
        return mlir::success();
      });

  // One item per runtime sequence, keyed "<device>_<sequence>"
  auto &perSeq =
      npuLowered
          .split<OpInModule<RuntimeSequenceOp>>(
              "npu_seq_{0}.mlir",
              SplitIRAction<RuntimeSequenceOp>([](RuntimeSequenceOp s) {
                return npuSeqKey(s->getParentOfType<DeviceOp>().getSymName(),
                                 s.getSymName());
              }))
          .filter(
              "perSeqMatching", [matchesDeviceFilter, matchesSequenceFilter](
                                    const OpInModule<RuntimeSequenceOp> &x) {
                RuntimeSequenceOp seq = x.op;
                if (!matchesDeviceFilter(seq->getParentOfType<DeviceOp>())) {
                  return false;
                }
                // --sequence-name: keep only the named runtime sequence.
                return matchesSequenceFilter(seq);
              });

  // The C++ target consumes (and replaces) its module. Keep the shared lowered
  // IR intact, and retain only the selected sequence in the private clone:
  // SplitIRAction preserves the complete module for symbol resolution.
  bool cppFoldDDRAddrOffset =
      foldDDRAddrOffsetOpt.getNumOccurrences() || !generateFullElf
          ? foldDDRAddrOffsetOpt.getValue()
          : false;
  auto &npuCpp = perSeq.map<std::string>(
      npuCppName.getValue(),
      [cppFoldDDRAddrOffset, emitShim = npuCppEmitDispatchShim.getValue()](
          const Item<OpInModule<RuntimeSequenceOp>> &item,
          Item<std::string> &out) -> mlir::LogicalResult {
        RuntimeSequenceOp selected = item.get().op;
        auto deviceName = selected->getParentOfType<DeviceOp>().getSymName();
        ModRef clone = item.get().module.get().clone();
        llvm::SmallVector<RuntimeSequenceOp> toErase;
        clone->walk([&](RuntimeSequenceOp seq) {
          if (seq.getSymName() != selected.getSymName() ||
              seq->getParentOfType<DeviceOp>().getSymName() != deviceName)
            toErase.push_back(seq);
        });
        for (RuntimeSequenceOp seq : toErase)
          seq.erase();
        llvm::raw_string_ostream os(out.value.emplace());
        return xilinx::AIE::AIETranslateNpuToCpp(
            *clone, os, cppFoldDDRAddrOffset, emitShim);
      });

  // Translate each sequence exactly once into its NPU program (the .bin bytes,
  // and with --get-locmap the locmap). Two variants are built from the same
  // per-sequence input.
  // DDR-patch ABI: XRT (and CPU) consume the folded firmware ABI; HRX consumes
  // the producer-independent (unfolded) insts.bin and adds the AIE DDR aperture
  // offset for every arg itself. cl::opt defaults to true, so only pass the
  // flag when unfolding is requested.
  // Both variants and every sequence encode a written device's configuration
  // once between them.
  auto npuConfigs = std::make_shared<xilinx::AIE::NpuConfigCache>();
  auto &npuProgram = buildNpuProgramSubgraph(
      perSeq, "npu_program_{0}.bin",
      /*foldDDRAddrOffset=*/foldDDRAddrOffsetOpt.getValue(),
      /*withLocmap=*/keepLoc, npuConfigs);

  auto &npuInsts = npuProgram.map<std::vector<char>>(
      npuInstsName.getValue(), [](const NpuProgram &p) { return p.insts; });

  auto &npuLocmap =
      bundle(npuInsts.out, npuProgram.out)
          .map<std::string>(
              npuInstsName.getValue() + ".locmap.json",
              [](const Item<std::vector<char>> &binItem,
                 const Item<NpuProgram> &progItem,
                 Item<std::string> &out) -> mlir::LogicalResult {
                const NpuProgram &prog = progItem.get();
                std::string binName =
                    llvm::sys::path::filename(binItem.filePath).str();
                llvm::raw_string_ostream os(out.value.emplace());
                xilinx::AIE::emitNpuLocmapJSON(os, prog.deviceName, binName,
                                               prog.locmap);
                return mlir::success();
              });

  // Partial ELF; This embeds the instruction sequence in an ELF format that is
  // loaded alongside an xclbin. It reuses the per-sequence instruction binary
  // already produced by `npuInsts` rather than re-translating the module.
#ifdef AIECC_HAS_AIEBU_LIBRARY
  auto &instElf = npuInsts.map<File>(
      llvm::sys::path::filename(elfName.getValue()).str() + ".unstamped",
      [](const Item<std::vector<char>> &item,
         Item<File> &out) -> mlir::LogicalResult {
        return assembleElf(item.get(), /*buffer2=*/{},
                           /*patchJson=*/{}, out, verbose);
      });
#else
  auto &instElf = npuInsts.map<File>(
      llvm::sys::path::filename(elfName.getValue()).str() + ".unstamped",
      ShellCommand{"aiebu-asm"}
          .arg("-t")
          .arg("aie2txn")
          .arg("-c")
          .input()
          .arg("-o")
          .output());
#endif // AIECC_HAS_AIEBU_LIBRARY

  //--------------------------------------------------------------------------//
  // Combined full ELF (joins the static configuration + NPU branches)
  //--------------------------------------------------------------------------//
  // The full ELF's runtime sequences are `npuLowered`'s plus an empty one per
  // device (`addEmptySequences`), split as `perSeq` and `npuLoweredPerDevice`
  // are; a device's empty sequence is kept with the sequence --sequence-name
  // keeps on it.
  auto &npuLoweredFullElf =
      npuLowered
          .map<ModRef>("npu_lowered_full_elf.mlir",
                       [&context](auto &&item,
                                  Item<ModRef> &out) -> mlir::LogicalResult {
                         ModRef mod = asModule(
                             std::forward<decltype(item)>(item), &context);
                         if (mlir::failed(addEmptySequences(*mod))) {
                           return mlir::failure();
                         }
                         out.value = std::move(mod);
                         return mlir::success();
                       })
          .takesInput();
  auto &perSeqFullElf =
      npuLoweredFullElf
          .split<OpInModule<RuntimeSequenceOp>>(
              "npu_seq_full_elf_{0}.mlir",
              SplitIRAction<RuntimeSequenceOp>([](RuntimeSequenceOp s) {
                return npuSeqKey(s->getParentOfType<DeviceOp>().getSymName(),
                                 s.getSymName());
              }))
          .filter("perSeqFullElfMatching",
                  [matchesDeviceFilter, matchesSequenceFilter,
                   seqFilter = sequenceName.getValue()](
                      const OpInModule<RuntimeSequenceOp> &x) {
                    RuntimeSequenceOp seq = x.op;
                    DeviceOp device = seq->getParentOfType<DeviceOp>();
                    if (!matchesDeviceFilter(device)) {
                      return false;
                    }
                    if (matchesSequenceFilter(seq)) {
                      return true;
                    }
                    return seq.getSymName() == kEmptySequenceName &&
                           RuntimeSequenceOp::getForSymbolInDevice(device,
                                                                   seqFilter);
                  });
  auto &npuLoweredPerDeviceFullElf =
      splitPerDevice(npuLoweredFullElf, "perDeviceNPULoweredFullElf_{0}.mlir",
                     "perDeviceNPULoweredFullElfMatching");

  // DDR-patch ABI: XRT (and CPU) consume the folded firmware ABI; HRX consumes
  // the producer-independent (unfolded) insts.bin and adds the AIE DDR aperture
  // offset for every arg itself. cl::opt defaults to true, so only pass the
  // flag when unfolding is requested.
  auto &npuProgramFullElf =
      buildNpuProgramSubgraph(perSeqFullElf, "npu_program_full_elf_{0}.bin",
                              /*foldDDRAddrOffset=*/false,
                              /*withLocmap=*/false, npuConfigs);
  auto &npuInstsFullElf =
      npuProgramFullElf
          .map<std::vector<char>>(
              "npu_insts_full_elf_{0}.bin",
              [](auto &&item,
                 Item<std::vector<char>> &out) -> mlir::LogicalResult {
                if constexpr (std::is_rvalue_reference_v<decltype(item)>)
                  out.value = std::move(item.value->insts);
                else
                  out.value = item.get().insts;
                return mlir::success();
              })
          .takesInput();

  // Full ELF: all PDIs + NPU insts + control packet data if applicable.
  //
  // Control-packet data and its buffer relocation (patch info) are computed
  // PER RUNTIME SEQUENCE, not per device: a device may hold several runtime
  // sequences, each with a different argument count and its own control-packet
  // data, and each must be streamed into the argument slot of the sequence it
  // belongs to. We therefore split `npuExpanded` into one item per runtime
  // sequence (keyed "<device>_<sequence>", matching `npuInstsFullElf`) so the
  // per-sequence artifacts line up with the per-sequence instruction binaries
  // in the full-ELF config.
  //
  // If the control packet lowering is not enabled, the empty `noCtrlPktSeqs`
  // edge is fed into the full ELF assembly bundle.
  auto &ctrlPktExpandedPerSeq =
      npuExpanded.split<OpInModule<RuntimeSequenceOp>>(
          "ctrlpkt_expanded_seq_{0}.mlir",
          SplitIRAction<RuntimeSequenceOp>([](RuntimeSequenceOp s) {
            return npuSeqKey(s->getParentOfType<DeviceOp>().getSymName(),
                             s.getSymName());
          }));
  auto &noCtrlPktSeqs = g.empty<OpInModule<RuntimeSequenceOp>>("noCtrlPktSeqs");

  // `ctrlPktSeqs` contains every runtime sequence that may carry control-packet
  // data, honoring --device-name / --sequence-name (as `perSeq` does).
  auto &ctrlPktSeqs =
      (loadPdiToCtrlPkt.getValue()
           ? static_cast<EdgeWithTypedOutput<OpInModule<RuntimeSequenceOp>> &>(
                 ctrlPktExpandedPerSeq)
           : static_cast<EdgeWithTypedOutput<OpInModule<RuntimeSequenceOp>> &>(
                 noCtrlPktSeqs))
          .filter("ctrlPktSeqs", [matchesDeviceFilter, matchesSequenceFilter](
                                     const OpInModule<RuntimeSequenceOp> &x) {
            RuntimeSequenceOp seq = x.op;
            if (!matchesDeviceFilter(seq->getParentOfType<DeviceOp>())) {
              return false;
            }
            return matchesSequenceFilter(seq);
          });

  // Per-sequence control-packet binary, dropping empties so the config only
  // references sequences that actually carry a control packet.
  auto &fullElfCtrlpkt =
      ctrlPktSeqs
          .map<std::vector<char>>(
              "full_elf_{0}.ctrlpkt.bin",
              emitBinary<OpInModule<RuntimeSequenceOp>>(
                  [](const Item<OpInModule<RuntimeSequenceOp>> &item,
                     std::vector<uint32_t> &words) -> mlir::LogicalResult {
                    RuntimeSequenceOp seq = item.get().op;
                    DeviceOp d = seq->getParentOfType<DeviceOp>();
                    return xilinx::AIE::AIETranslateControlPacketsToUI32Vec(
                        item.get().module.get(), words, d.getSymName(),
                        seq.getSymName());
                  }))
          .filter("fullElfCtrlpktNonEmpty",
                  [](const std::vector<char> &bin) { return !bin.empty(); });

  // The argument slot of a sequence's control-packet buffer (see
  // makePatchInfoJson).
  auto ctrlPktArgIdx = [](RuntimeSequenceOp seq) -> int {
    return seq.getBody().empty()
               ? 0
               : xilinx::AIEX::getHostBufferCount(seq.getBody().front());
  };
  // When control packets are enabled, the control data is passed into the
  // runtime sequence as an argument; `fullElfPatchInfo` records its slot (see
  // makePatchInfoJson) and size.
  auto &fullElfPatchInfo =
      bundle(fullElfCtrlpkt.out, ctrlPktSeqs.out)
          .map<llvm::json::Value>(
              "full_elf_{0}.patch_info.json",
              [ctrlPktArgIdx](
                  const Item<std::vector<char>> &binItem,
                  const Item<OpInModule<RuntimeSequenceOp>> &seqItem,
                  Item<llvm::json::Value> &out) -> mlir::LogicalResult {
                out.value = makePatchInfoJson(ctrlPktArgIdx(seqItem.get().op),
                                              (int64_t)binItem.get().size());
                return mlir::success();
              });

  // Every input is named in the full-ELF config by its absolute path.
  // `aiebu-asm` reads each from there, so the inputs are materialized. The
  // in-process assembler reads the PDIs (which bootgen writes) from there too,
  // but is handed the in-memory inputs under their would-be paths, so those
  // are never written. Either way the config matches what `aiebu-asm` needs.
#ifdef AIECC_HAS_AIEBU_CONFIG_ELF
  auto fullElfInputPath = [](const auto &item) {
    return absolutePath(item.path());
  };
#else
  auto fullElfInputPath = [](const auto &item) {
    return absolutePath(item.asFile());
  };
#endif // AIECC_HAS_AIEBU_CONFIG_ELF

  // Combined ELF: all PDIs + NPU insts bundled
  // + control packet data, if any.
  auto &fullElfConfig =
      bundle(npuLoweredPerDeviceFullElf.out, pdi.out, npuInstsFullElf.out,
             fullElfCtrlpkt.out, fullElfPatchInfo.out)
          .join<llvm::json::Value>(
              "full_elf_config.json",
              [fullElfInputPath](
                  const Node<OpInModule<DeviceOp>> &devices,
                  const Node<File> &pdis,
                  const Node<std::vector<char>> &instsBins,
                  const Node<std::vector<char>> &ctrlPkts,
                  const Node<llvm::json::Value> &patchInfos,
                  Item<llvm::json::Value> &out) -> mlir::LogicalResult {
                llvm::StringMap<std::string> pdiPaths, instsPaths;
                llvm::StringMap<std::string> ctrlPktPaths, patchInfoPaths;
                for (const auto &item : pdis.items) {
                  pdiPaths[item.key] = fullElfInputPath(item);
                }
                for (const auto &item : instsBins.items) {
                  instsPaths[item.key] = fullElfInputPath(item);
                }
                for (const auto &item : ctrlPkts.items) {
                  ctrlPktPaths[item.key] = fullElfInputPath(item);
                }
                for (const auto &item : patchInfos.items) {
                  patchInfoPaths[item.key] = fullElfInputPath(item);
                }
                out.value = makeFullElfConfigJson(devices, pdiPaths, instsPaths,
                                                  ctrlPktPaths, patchInfoPaths);
                return mlir::success();
              });

#ifdef AIECC_HAS_AIEBU_CONFIG_ELF
  auto &fullElf =
      bundle(fullElfConfig.out, npuInstsFullElf.out, fullElfCtrlpkt.out,
             fullElfPatchInfo.out)
          .join<File>(
              llvm::sys::path::filename(fullElfName.getValue()).str() +
                  ".unstamped",
              [fullElfInputPath](const Node<llvm::json::Value> &config,
                                 const Node<std::vector<char>> &instsBins,
                                 const Node<std::vector<char>> &ctrlPkts,
                                 const Node<llvm::json::Value> &patchInfos,
                                 Item<File> &out) -> mlir::LogicalResult {
                // The config is still written: the Python JIT reads the
                // kernel name from it.
                const auto &configItem = config.items.front();
                (void)configItem.asFile();
                if (dryRun) {
                  std::error_code ec;
                  llvm::raw_fd_ostream f(out.filePath, ec);
                  out.value = File{};
                  return mlir::success();
                }
                std::vector<std::pair<std::string, std::vector<char>>> files;
                files.reserve(instsBins.items.size() + ctrlPkts.items.size() +
                              patchInfos.items.size());
                for (const auto &item : instsBins.items) {
                  files.emplace_back(fullElfInputPath(item), item.get());
                }
                for (const auto &item : ctrlPkts.items) {
                  files.emplace_back(fullElfInputPath(item), item.get());
                }
                for (const auto &item : patchInfos.items) {
                  std::string json = item.asString();
                  files.emplace_back(
                      fullElfInputPath(item),
                      std::vector<char>(json.begin(), json.end()));
                }
                return assembleFullElf(configItem.asString(), std::move(files),
                                       out, verbose);
              });
#else
  auto &fullElf = fullElfConfig.map<File>(
      llvm::sys::path::filename(fullElfName.getValue()).str() + ".unstamped",
      ShellCommand{"aiebu-asm"}
          .arg("-t")
          .arg("aie2_config")
          .arg("-j")
          .input()
          .arg("-o")
          .output());
#endif // AIECC_HAS_AIEBU_CONFIG_ELF

  // The AIE4 full ELF holds one CERT program for the entry device, with the
  // devices it loads as sections; aiebu reads them from the work directory.
  EdgeWithTypedOutput<File> *aie4FullElf = nullptr;
  if (aie4) {
    std::string entry = deviceName.empty() ? "main" : deviceName.getValue();
    // The entry device, if it keeps exactly one runtime sequence: the program
    // runs every sequence it holds, so a second would run in each instance.
    auto findEntry =
        [entry, matchesSequenceFilter,
         seqFilter = sequenceName.getValue()](mlir::ModuleOp mod) -> DeviceOp {
      DeviceOp device = mod.lookupSymbol<DeviceOp>(entry);
      if (!device) {
        llvm::errs() << "aiecc: no device '" << entry
                     << "' to be the AIE4 full ELF's program; name it with "
                        "--device-name\n";
        return {};
      }
      auto kept = llvm::count_if(device.getOps<RuntimeSequenceOp>(),
                                 matchesSequenceFilter);
      if (kept == 1)
        return device;
      if (!seqFilter.empty())
        llvm::errs() << "aiecc: no runtime sequence '" << seqFilter
                     << "' in device '" << entry << "'\n";
      else if (kept == 0)
        llvm::errs() << "aiecc: device '" << entry
                     << "' has no runtime sequence to be the AIE4 full ELF's "
                        "program\n";
      else
        llvm::errs() << "aiecc: device '" << entry << "' has " << kept
                     << " runtime sequences, but an AIE4 full ELF holds one; "
                        "select it with --sequence-name\n";
      return {};
    };
    auto &certAsm = npuLowered.map<std::string>(
        "full_elf_cert.asm",
        [findEntry,
         matchesSequenceFilter](const Item<ModRef> &item,
                                Item<std::string> &out) -> mlir::LogicalResult {
          out.value.emplace();
          // A dry run has not built the cores the program embeds.
          if (dryRun)
            return mlir::success();
          ModRef clone = item.get().get().clone();
          DeviceOp device = findEntry(*clone);
          if (!device)
            return mlir::failure();
          for (RuntimeSequenceOp seq :
               llvm::make_early_inc_range(device.getOps<RuntimeSequenceOp>()))
            if (!matchesSequenceFilter(seq))
              seq.erase();
          auto pm =
              getAie4CertPipeline(clone->getContext(), device.getSymName());
          if (!pm || mlir::failed(runPasses(*pm, *clone)))
            return mlir::failure();
          return xilinx::AIE::AIETranslateToUcDma(*clone, *out.value,
                                                  out.filePath);
        });
    // A sequence's control packets reach it in an argument, as on other
    // targets, but the AIE4 patch info also names their payload, which aiebu
    // carries in the ELF for XRT to copy into that argument. Only the entry's
    // kept sequence is the program's, so the config names only its patch info.
    auto &aie4PatchInfo =
        bundle(fullElfCtrlpkt.out, ctrlPktSeqs.out)
            .map<llvm::json::Value>(
                "full_elf_{0}.aie4_patch_info.json",
                [ctrlPktArgIdx, fullElfInputPath](
                    const Item<std::vector<char>> &binItem,
                    const Item<OpInModule<RuntimeSequenceOp>> &seqItem,
                    Item<llvm::json::Value> &out) -> mlir::LogicalResult {
                  out.value = makeAie4PatchInfoJson(
                      ctrlPktArgIdx(seqItem.get().op),
                      (int64_t)binItem.get().size(), fullElfInputPath(binItem));
                  return mlir::success();
                });
    auto &aie4Config =
        bundle(npuLowered.out, certAsm.out, aie4PatchInfo.out)
            .join<llvm::json::Value>(
                "full_elf_config.json",
                [findEntry, matchesSequenceFilter, fullElfInputPath](
                    const Node<ModRef> &mod, const Node<std::string> &asmItem,
                    const Node<llvm::json::Value> &patchInfos,
                    Item<llvm::json::Value> &out) -> mlir::LogicalResult {
                  DeviceOp device = findEntry(mod.items.front().get().get());
                  if (!device)
                    return mlir::failure();
                  llvm::StringMap<std::string> patchInfoPaths;
                  for (const auto &item : patchInfos.items)
                    patchInfoPaths[item.key] = fullElfInputPath(item);
                  out.value = makeAie4ConfigJson(
                      device, matchesSequenceFilter,
                      absolutePath(asmItem.items.front().asFile()),
                      patchInfoPaths);
                  return mlir::success();
                });
    std::string elfName =
        llvm::sys::path::filename(fullElfName.getValue()).str() + ".unstamped";
#ifdef AIECC_HAS_AIEBU_CONFIG_ELF
    aie4FullElf =
        &bundle(aie4Config.out, certAsm.out, aie4PatchInfo.out,
                fullElfCtrlpkt.out)
             .join<File>(
                 elfName,
                 [fullElfInputPath](const Node<llvm::json::Value> &configs,
                                    const Node<std::string> &programs,
                                    const Node<llvm::json::Value> &patchInfos,
                                    const Node<std::vector<char>> &ctrlPkts,
                                    Item<File> &out) -> mlir::LogicalResult {
                   const auto &config = configs.items.front();
                   const auto &program = programs.items.front();
                   // Written for the Python JIT, which reads the kernel name
                   // from it.
                   (void)config.asFile();
                   if (dryRun) {
                     std::error_code ec;
                     llvm::raw_fd_ostream f(out.filePath, ec);
                     out.value = File{};
                     return mlir::success();
                   }
                   // The in-process assembler looks up included files by
                   // name, not beside the program, so pass each section.
                   std::vector<std::pair<std::string, std::vector<char>>> files;
                   llvm::StringRef dir =
                       llvm::sys::path::parent_path(program.filePath);
                   llvm::SmallVector<llvm::StringRef> lines;
                   llvm::StringRef(program.get()).split(lines, '\n');
                   for (llvm::StringRef line : lines) {
                     line = line.trim();
                     if (!line.consume_front(".include"))
                       continue;
                     std::string name = line.trim().str();
                     if (llvm::any_of(files, [&](const auto &file) {
                           return file.first == name;
                         }))
                       continue;
                     llvm::SmallString<256> path(dir);
                     llvm::sys::path::append(path, name);
                     auto buf = llvm::MemoryBuffer::getFile(path);
                     if (!buf) {
                       llvm::errs()
                           << "aiecc: cannot read '" << path
                           << "': " << buf.getError().message() << "\n";
                       return mlir::failure();
                     }
                     files.emplace_back(
                         name, std::vector<char>((*buf)->getBufferStart(),
                                                 (*buf)->getBufferEnd()));
                   }
                   // The config and patch infos name these by path.
                   for (const auto &item : patchInfos.items) {
                     std::string json = item.asString();
                     files.emplace_back(
                         fullElfInputPath(item),
                         std::vector<char>(json.begin(), json.end()));
                   }
                   for (const auto &item : ctrlPkts.items)
                     files.emplace_back(fullElfInputPath(item), item.get());
                   return assembleFullElf(config.asString(), std::move(files),
                                          out, verbose, /*aie4=*/true);
                 });
#else
    aie4FullElf = &aie4Config.map<File>(elfName, ShellCommand{"aiebu-asm"}
                                                     .arg("-t")
                                                     .arg("aie4_config")
                                                     .arg("-j")
                                                     .input()
                                                     .arg("-o")
                                                     .output());
#endif // AIECC_HAS_AIEBU_CONFIG_ELF
  }

  //--------------------------------------------------------------------------//
  // Host program
  //--------------------------------------------------------------------------//
  // Per-device libxaie array-configuration source (`aie_inc.cpp`). Shared by
  // host compilation (as an `-I` include) and the aiesim `ps.so` build below.
  auto &aieInc = staticPerDevice.map<std::string>(
      "aie_inc.cpp",
      [](const Item<OpInModule<DeviceOp>> &item,
         Item<std::string> &out) -> mlir::LogicalResult {
        DeviceOp d = item.get().op;
        llvm::raw_string_ostream os(out.value.emplace());
        return xilinx::AIE::AIETranslateToXAIEV2(item.get().module.get(), os,
                                                 d.getSymName());
      });

  auto &hostExe = buildHostExeSubgraph(aieInc, perDeviceArches);

  //--------------------------------------------------------------------------//
  // AIE simulator Work folder
  //--------------------------------------------------------------------------//
  auto &aiesim = buildAiesimSubgraph(context, staticPerDevice, aieInc);

  auto &provenance = withDefaultStackSize.map<std::string>(
      "provenance.json", [](const ModRef &mod) {
        llvm::json::Object info{{"revision", AIECC_GIT_SHA}};
        if (auto iron = mod.get()->getAttrOfType<mlir::DictionaryAttr>(
                "iron.provenance")) {
          llvm::json::Object fields;
          for (auto field : iron)
            if (auto value = llvm::dyn_cast<mlir::StringAttr>(field.getValue()))
              fields[field.getName().getValue()] = value.getValue();
          info["iron"] = std::move(fields);
        }
        return llvm::formatv("{0}", llvm::json::Value(std::move(info))).str();
      });
  auto stampElf =
      [&](EdgeWithTypedOutput<File> &elf,
          const std::string &name) -> EdgeWithTypedOutput<std::vector<char>> & {
    auto &metadata = elf.rekeyFrom(
        llvm::sys::path::filename(name).str() + ".provenance.json",
        provenance.out, [](const File &) { return "input.mlir"; });
    return bundle(elf.out, metadata.out)
        .map<std::vector<char>>(name, [](const Item<File> &in,
                                         const Item<std::string> &info,
                                         Item<std::vector<char>> &out) {
          if (dryRun) {
            out.value.emplace();
            return mlir::success();
          }
          auto stamped = stampElfProvenance(in.asFile(), info.get());
          if (!stamped) {
            llvm::errs() << "aiecc: " << llvm::toString(stamped.takeError())
                         << "\n";
            return mlir::failure();
          }
          out.value = std::move(*stamped);
          return mlir::success();
        });
  };
  auto &stampedInstElf = stampElf(instElf, elfName.getValue());
  auto &stampedCtrlpktElf = stampElf(ctrlpktElf, ctrlpktElfOutName);
  auto &stampedFullElf =
      stampElf(aie4FullElf ? *aie4FullElf : fullElf, fullElfName.getValue());

  //--------------------------------------------------------------------------//
  // Output selection
  //--------------------------------------------------------------------------//
  if (generateScratchpadParams) {
    outputs.push_back(&paramsFile);
  }

  // Core-ELF output: emit the per-core ELFs when --get-core-elfs is
  // passed, or as the default when no other artifact was requested (so a bare
  // `aiecc design.mlir` builds every device's cores up front).
  bool anySpecificOutput =
      generateInputWithAddresses || generateInputWithSymbols ||
      generateScratchpadParams || generateNpuInsts || generateNpuCpp ||
      keepLoc || generateElf || generateCdo || generatePdi || generateTxn ||
      generateCtrlpkt || generateXclbin || generateFullElf || wantAiesim ||
      doCompileHost || !getOutputs.empty() || !cutOutputs.empty();
  // Every other artifact depends on the post-link checks through
  // physicalWithElfs. A core-ELF build ends before that edge, so run the
  // checks too, without writing the module they check.
  if (generateCoreElfs || !anySpecificOutput) {
    outputs.push_back(&compiledElfs);
    if (&physicalForElfs != &physical) {
      checkEdges.push_back(&physicalForElfs);
    }
  }

  if (generateInputWithAddresses) {
    outputs.push_back(&physical);
  }
  if (!checkAgainstImage.empty()) {
    checkEdges.push_back(&imageCheck);
  }
  if (generateInputWithSymbols) {
    outputs.push_back(&withSymbols);
  }
  if (generateNpuInsts) {
    outputs.push_back(&npuInsts);
  }
  if (generateNpuCpp) {
    outputs.push_back(&npuCpp);
  }
  if (keepLoc) {
    outputs.push_back(&npuLocmap);
  }
  // The plain instruction ELF is skipped when control packets are also being
  // generated: in that case the combined control-packet ELF (produced below)
  // is the artifact written to --elf-name.
  if (generateElf && !generateCtrlpkt) {
    outputs.push_back(&stampedInstElf);
  }
  if (generateCdo) {
    outputs.push_back(&cdo);
  }
  if (generatePdi) {
    outputs.push_back(&pdi);
  }
  if (generateTxn) {
    outputs.push_back(&txn);
  }
  // Only emit standalone control-packet artifacts (partial ELF + DMA sequence)
  // in the non-full-ELF flow. In the full-ELF-flow, the control packet data is
  // contained in the ELF and patched into a runtime sequence argument.
  if (generateCtrlpkt && !(loadPdiToCtrlPkt && generateFullElf)) {
    outputs.push_back(&ctrlpkt);
    outputs.push_back(&ctrlpktDmaSeq);
    outputs.push_back(&stampedCtrlpktElf);
  }
  if (generateXclbin) {
    outputs.push_back(&xclbin);
  }
  if (generateFullElf) {
    outputs.push_back(&stampedFullElf);
  }
  // AIE simulator Work folder: only when explicitly requested. The aggregator
  // edge pulls in and materializes every sim/ artifact.
  if (wantAiesim) {
    outputs.push_back(&aiesim);
  }
  // Host executable: only when explicitly requested and host sources exist.
  if (doCompileHost) {
    if (!hasHostSourceFiles()) {
      llvm::errs() << "aiecc: --get-host given but no host source files "
                      "were provided; skipping host compilation\n";
    } else {
      outputs.push_back(&hostExe);
    }
  }

  // --get=<name> / --cut=<name>: request outputs (and cut points) by the exact
  // name their edge is registered with. A few names are registered on two edges
  // by design: the toolchain / strategy variants that emit the same artifact
  // (chess vs peano "elfs_{0}.elf", per-core vs unified "objects_{0}.o").
  // Exactly one of each pair is live in any given build, so disambiguate by
  // keeping only edges reachable from the selected terminals (`compiledElfs` /
  // `objects` / `optimizedIR`) plus whatever this run already produces.
  if (!getOutputs.empty() || !cutOutputs.empty()) {
    std::vector<EdgeBase *> liveRoots = outputs;
    liveRoots.push_back(&compiledElfs);
    liveRoots.push_back(&objects);
    liveRoots.push_back(&optimizedIR);
    llvm::DenseSet<EdgeBase *> live = reachableEdges(liveRoots);

    // resolveLiveEdges does the name->edge resolution (with chess/peano
    // disambiguation); the driver owns only the error-reporting policy.
    auto select = [&](llvm::ArrayRef<std::string> names,
                      llvm::StringRef flag) -> std::vector<EdgeBase *> {
      llvm::Expected<std::vector<EdgeBase *>> resolved =
          resolveLiveEdges(g, names, live);
      if (resolved) {
        return std::move(*resolved);
      }
      llvm::errs() << "aiecc: " << flag << ": "
                   << llvm::toString(resolved.takeError())
                   << "; known outputs are:\n";
      std::set<llvm::StringRef> known;
      for (const auto &e : g.edges) {
        known.insert(e->name);
      }
      for (llvm::StringRef n : known) {
        llvm::errs() << "  " << n << '\n';
      }
      std::exit(1);
    };

    // --get selects outputs (relocated to the output dir). --cut only marks a
    // checkpoint cut point: the edge is built (see Engine::run `buildAlso`) but
    // stays in the work dir as an intermediate, so downstream consumers that
    // reference it by path (e.g. the CDO step loading core ELFs) still find it.
    for (EdgeBase *e : select(getOutputs, "--get")) {
      outputs.push_back(e);
    }
    for (EdgeBase *e : select(cutOutputs, "--cut")) {
      cutEdges.push_back(e);
    }
  }

  // Placement is per tile, so the addresses the runtime sequences read come out
  // the same whether or not the other cores were measured. When nothing else
  // wants a core or the placement, compile only the cores the sequences need.
  // Kept off under --dump-intermediates, whose placement should be the one a
  // full build makes.
  if (!keepIntermediates.getValue()) {
    std::vector<EdgeBase *> roots = outputs;
    roots.insert(roots.end(), cutEdges.begin(), cutEdges.end());
    roots.insert(roots.end(), checkEdges.begin(), checkEdges.end());
    llvm::DenseSet<EdgeBase *> needed =
        reachableEdges(roots, {&sequencePlacement});
    *sequenceCoresOnly = !needed.count(&perCore) && !needed.count(&physical);
  }

  {
    std::vector<EdgeBase *> roots = outputs;
    roots.insert(roots.end(), cutEdges.begin(), cutEdges.end());
    roots.insert(roots.end(), checkEdges.begin(), checkEdges.end());
    *realLinkFollows = reachableEdges(roots).count(&peanoElfs);
  }

  // A cached device reaches the build only through the placed and the
  // ELF-patched modules, so the cache serves exactly the builds whose outputs
  // read the cores through those two alone. A locmap would name the storing
  // build's locations, and --dump-intermediates would miss the compile steps
  // the cache skipped.
  if (cache) {
    std::vector<EdgeBase *> roots = outputs;
    roots.insert(roots.end(), cutEdges.begin(), cutEdges.end());
    roots.insert(roots.end(), checkEdges.begin(), checkEdges.end());
    llvm::DenseSet<EdgeBase *> needed =
        reachableEdges(roots, {&physical, &physicalWithElfs});
    cache->active = !keepIntermediates.getValue() && !keepLoc &&
                    !needed.count(&allCores) && !needed.count(&placedCores) &&
                    !needed.count(&unifiedPerCoreLowered);
    if (verbose && !cache->active) {
      llvm::errs() << "aiecc: device cache: not used by this build\n";
    }
  }

  return outputs;
}

//===----------------------------------------------------------------------===//
// Main
//===----------------------------------------------------------------------===//

int main(int argc, char **argv) {
  std::chrono::steady_clock::time_point processStart =
      std::chrono::steady_clock::now();

  //--------------------------------------------------------------------------//
  // Context setup
  //--------------------------------------------------------------------------//

  llvm::InitLLVM y(argc, argv);
  mlir::registerAsmPrinterCLOptions();
  mlir::registerAllPasses();
  xilinx::registerConversionPasses();
  xilinx::AIE::registerAIEPasses();
  xilinx::AIE::registerAIEObjectFifoPipeline();
  xilinx::AIEX::registerAIEXPasses();
  xilinx::AIEX::registerAIEResourceStagesPipeline();
  xilinx::aievec::registerAIEVecPasses();
  xilinx::aievec::registerAIEVecPipelines();

  llvm::cl::SetVersionPrinter(printVersion);

  // If --resume=<manifest> is given, rebuild the effective command line from
  // the checkpoint manifest (parsing lives in CommandLineOptions.h); otherwise
  // use argv as-is. `graphArgv` is what a checkpoint written by this run
  // records so a later resume rebuilds an identical graph.
  cli::ResumeState resume;
  std::vector<std::string> graphArgv;
  std::optional<std::vector<std::string>> effArgvStore =
      cli::resolveCommandLine(argc, argv, resume, graphArgv);
  if (!effArgvStore) {
    return 1;
  }
  // Resolve the `--get-<name>` artifact shorthands (setting the
  // output-selection bools) before cl parsing sees them.
  if (!cli::applyOutputSelectorFlags(*effArgvStore)) {
    return 1;
  }
  std::vector<char *> effArgvPtrs;
  effArgvPtrs.reserve(effArgvStore->size());
  for (std::string &s : *effArgvStore) {
    effArgvPtrs.push_back(s.data());
  }
  int effArgc = static_cast<int>(effArgvPtrs.size());
  char **effArgv = effArgvPtrs.data();

  // Split host-compiler passthrough args (after a `--` separator) off before cl
  // parsing: everything before `--` is parsed strictly, everything after is
  // forwarded verbatim to the host compiler (AIE1 host-compilation flow only).
  // Truncating parseArgc keeps cl from treating the tail as positionals.
  int parseArgc = effArgc;
  for (int i = 1; i < effArgc; ++i) {
    if (llvm::StringRef(effArgv[i]) == "--") {
      parseArgc = i;
      hostPassthroughArgs.assign(effArgv + i + 1, effArgv + effArgc);
      break;
    }
  }
  llvm::cl::ParseCommandLineOptions(parseArgc, effArgv,
                                    "aiecc declarative driver\n");

  // Exactly one input MLIR file may appear before the `--` separator; host
  // source files and host-compiler flags belong after it.
  if (positionalArgs.size() > 1) {
    llvm::errs() << "aiecc: only one input MLIR file is allowed before '--'; "
                    "pass host source files and host-compiler flags after "
                    "'--'\n";
    return 1;
  }

  if (showVersion) {
    printVersion(llvm::outs());
    return 0;
  }

  if (!applyJobsEnvironment())
    return 1;

  // Resolve inter-option coupling once, up front: the Chess/Peano toolchain
  // selection (xchesscc/xbridge), the --get-aiesim implication, and the
  // resolved-option globals (wantAiesim, doUnified, doCompileHost). See
  // CommandLineOptions.h.
  if (!cli::resolveOptions(resume.active)) {
    return 1;
  }
  verifyEachPass = verifyEach;

  if (checkLutBanks && (xchesscc || xbridge)) {
    llvm::errs() << "aiecc: --check-lut-banks requires Peano compilation and "
                    "linking; it cannot verify Chess LLVM IR\n";
    return 1;
  }

  if (xchesscc && (!xoptArgs.empty() || !xllcArgs.empty())) {
    llvm::errs() << "aiecc: -Xopt and -Xllc require Peano compilation; Chess "
                    "compiles the cores with --xchesscc\n";
    return 1;
  }

  // Exact edge selectors also request C++ output, including a checkpoint cut.
  // On resume these selectors may change while the recorded C++ options remain.
  bool wantNpuCpp = generateNpuCpp ||
                    llvm::is_contained(getOutputs, npuCppName.getValue()) ||
                    llvm::is_contained(cutOutputs, npuCppName.getValue());
  if (!resume.active && !wantNpuCpp) {
    if (npuCppEmitDispatchShim) {
      llvm::errs() << "aiecc: --npu-cpp-emit-dispatch-shim requires NPU C++ "
                      "output; use --get-npu-cpp\n";
      return 1;
    }
    if (npuCppName.getNumOccurrences()) {
      llvm::errs() << "aiecc: --npu-cpp-name requires NPU C++ output; "
                      "use --get-npu-cpp\n";
      return 1;
    }
  }

  // --cut only makes sense as a checkpoint frontier: it stops the build at the
  // named edge(s) and snapshots them, so it requires --checkpoint to say where.
  if (!cutOutputs.empty() && checkpointDir.empty()) {
    llvm::errs()
        << "aiecc: --cut requires --checkpoint (it marks where to stop "
           "the build and snapshot it for a later --resume)\n";
    return 1;
  }

  // MLIR Context
  mlir::DialectRegistry registry;
  mlir::registerAllDialects(registry);
  xilinx::registerAllDialects(registry);
  mlir::registerAllExtensions(registry);
  xilinx::aievec::registerTransformDialectExtension(registry);
  registerLLVMIRTranslations(registry);
  // -j bounds the threads that run the per-device pass pipelines as well, on an
  // MLIR built with MLIR_ENABLE_THREADS (utils/mlir_wheels/setup.py); without
  // it they run on one.
  llvm::DefaultThreadPool mlirThreads(llvm::hardware_concurrency(numThreads));
  mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);
  if (numThreads != 1)
    context.setThreadPool(mlirThreads);
  context.loadAllAvailableDialects();

  // Every stage reopens the input by name, and stdin reads only once.
  if (getInputFilename() == "-") {
    llvm::errs() << "aiecc: reads its input from a file; '-' (stdin) is not "
                    "supported\n";
    return 1;
  }

  llvm::SourceMgr sourceMgr;
  unsigned inputBufferId = 0;
  if (auto inputBuf = mlir::openInputFile(getInputFilename())) {
    inputBufferId =
        sourceMgr.AddNewSourceBuffer(std::move(inputBuf), llvm::SMLoc());
  }
  SynchronizedSourceMgrDiagnosticHandler diagHandler(sourceMgr, &context,
                                                     verbose);
  if (!ShellCommand::addInstallPrefix("peano", peanoInstallDir)) {
    return 1;
  }
  // A crash stack trace is only symbolized when llvm-symbolizer is found, and
  // aiecc is PIE, so raw addresses cannot be symbolized after the fact.
#ifndef _WIN32
  if (!peanoInstallDir.empty() && !std::getenv("LLVM_SYMBOLIZER_PATH")) {
    llvm::SmallString<256> symbolizer(peanoInstallDir);
    llvm::sys::path::append(symbolizer, "bin", "llvm-symbolizer");
    if (llvm::sys::fs::can_execute(symbolizer))
      ::setenv("LLVM_SYMBOLIZER_PATH", symbolizer.c_str(), 1);
  }
#endif
  // discoverAietoolsDir has the same shape: it falls through to $AIETOOLS_ROOT
  // and then to xchesscc on PATH.
  if (!aietoolsDir.empty() && !llvm::sys::fs::is_directory(aietoolsDir)) {
    llvm::errs() << "aiecc: --aietools directory does not exist: "
                 << aietoolsDir << "\n";
    return 1;
  }
  ShellCommand::verbose = verbose;
  ShellCommand::dryRun = dryRun;

  // Honor an explicit xclbinutil override (--xclbinutil-path, else
  // AIE_XCLBINUTIL) when packaging an xclbin. A value with a path separator
  // must resolve to an executable file; a bare name is looked up on PATH. When
  // set but unusable we fail loudly instead of silently falling back to a PATH
  // lookup, so a pure-HRX / pure-XRT flow can guarantee which xclbinutil is
  // used.
  if (generateXclbin) {
    std::string ovr = xclbinutilPath;
    if (ovr.empty()) {
      if (const char *env = std::getenv("AIE_XCLBINUTIL")) {
        ovr = env;
      }
    }
    if (!ovr.empty()) {
      std::string resolved;
      if (ovr.find('/') != std::string::npos ||
          ovr.find('\\') != std::string::npos) {
        if (llvm::sys::fs::can_execute(ovr)) {
          resolved = ovr;
        }
      } else if (auto r = llvm::sys::findProgramByName(ovr)) {
        resolved = *r;
      }
      if (resolved.empty()) {
        llvm::errs() << "Error: requested xclbinutil '" << ovr
                     << "' not found or not executable\n";
        return 1;
      }
      ShellCommand::setToolOverride("xclbinutil", resolved);
    } else if (std::string wrapper = ShellCommand::resolveTool("xclbinutil");
               !wrapper.empty()) {
      // XRT's xclbinutil is a shell wrapper: it sources XRT's setup script
      // through bin/unwrapped/loader, then runs bin/unwrapped/xclbinutil.
      // Run that binary directly, as the wrapper itself does on /usr installs.
      llvm::SmallString<256> unwrapped(llvm::sys::path::parent_path(wrapper));
      llvm::sys::path::append(unwrapped, "unwrapped", "xclbinutil");
      if (llvm::sys::fs::can_execute(unwrapped)) {
        ShellCommand::setToolOverride("xclbinutil", std::string(unwrapped));
      }
    }
  }

  //--------------------------------------------------------------------------//
  // Compilation artifact graph
  //--------------------------------------------------------------------------//
  // All edge declarations live in buildMainGraph; main just builds the graph
  // and then either visualizes it (--emit-dot) or runs it through the engine.
  auto graph = std::make_unique<Graph>();
  Graph &g = *graph;
  std::vector<EdgeBase *>
      cutEdges; // the --cut points, captured by --checkpoint
  std::vector<EdgeBase *> checkEdges;
  // Chess objects and a dry run's placeholders are nothing to reuse, and a
  // resume restores its own frontier.
  std::optional<DeviceCache> deviceCache;
  if (!deviceCacheDir.empty() && !xchesscc && !xbridge && !dryRun &&
      !resume.active) {
    std::vector<std::string> tools = {
        ShellCommand::resolveTool("clang"), ShellCommand::resolveTool("opt"),
        ShellCommand::resolveTool("llc"), ShellCommand::resolveTool("ld.lld")};
    deviceCache.emplace(deviceCacheDir.getValue(),
                        DeviceCache::configurationKey(*effArgvStore, tools),
                        verbose);
  }
  // --device-name keeps the named device, and a full ELF also the devices
  // whose PDIs it carries. Later stages lower away the sequences' load_pdi and
  // configure references, so those come from the input.
  // Whether the input targets AIE4 is also read here, since the AIE4 full ELF
  // has its own static graph. Without an input (--emit-dot, or --resume with
  // the input gone) the non-AIE4 graph is built.
  llvm::StringSet<> keptDevices;
  if (!deviceName.empty())
    keptDevices.insert(deviceName);
  bool keepsLoadedDevices = !deviceName.empty() && generateFullElf;
  bool inputReadable =
      getInputFilename() != "-" && llvm::sys::fs::exists(getInputFilename());
  bool aie4 = false;
  if (!emitDot && !getInputFilename().empty() &&
      (keepsLoadedDevices || (wantFullElf && inputReadable))) {
    mlir::OwningOpRef<mlir::ModuleOp> input =
        parseModuleFromFile(getInputFilename(), &context);
    if (!input)
      return 1;
    aie4 = wantFullElf && moduleHasAie4Device(*input);
    if (keepsLoadedDevices)
      keptDevices = devicesReachedFrom(*input, deviceName);
  }
  // An AIE4 configuration starts with a partition reset, which leaves a
  // teardown nothing to undo, so AIE4 takes one only when asked.
  if (aie4 && !reconfigTeardown.getNumOccurrences())
    reconfigTeardown = false;
  // --reconfig-teardown's default under --load-pdi-to-ctrl-pkt depends on the
  // outputs and the target, which a resume may not see the same way, so a
  // checkpoint records the resolved value.
  if (!resume.active && loadPdiToCtrlPkt &&
      !reconfigTeardown.getNumOccurrences())
    graphArgv.insert(llvm::find(graphArgv, "--"),
                     reconfigTeardown ? "--reconfig-teardown=true"
                                      : "--reconfig-teardown=false");
  MeasuredCoreData measuredCores;
  auto sharedObjects = std::make_shared<SharedCoreObjects>();
  auto linkExpansions = std::make_shared<ExpandedLink::Expansions>();
  if (deviceCache)
    linkExpansions->cacheDir = absolutePath(deviceCacheDir.getValue());
  std::vector<EdgeBase *> outputs = buildMainGraph(
      context, g, cutEdges, checkEdges, deviceCache ? &*deviceCache : nullptr,
      keptDevices, measuredCores, sharedObjects, linkExpansions,
      GraphPurpose::Build, aie4);

  // --emit-dot: visualize the (pruned) static graph and exit without running.
  // Needs no input file (the graph is static), so it runs before the input-file
  // check below. A --cut/--checkpoint cut is marked in the output.
  if (emitDot) {
    writeDotGraph(g, outputs, llvm::outs(), cutEdges, checkEdges);
    return 0;
  }

  // Every other mode actually runs the graph, which requires an input .mlir.
  if (getInputFilename().empty()) {
    llvm::errs() << "aiecc: no input file specified; expected an input .mlir\n";
    return 1;
  }

  // Reject an empty (or whitespace-only) input up front. A --resume is exempt:
  // the restored frontier feeds the downstream edges, so the original input
  // .mlir is usually pruned (and may be gone, e.g. wiped by a caller's failed-
  // compile cleanup). If it turns out to be needed, its fileInput edge errors
  // when executed.
  if (!resume.active) {
    if (sourceMgr.getNumBuffers() == 0) {
      llvm::errs() << "aiecc: could not open input file '" << getInputFilename()
                   << "'\n";
      return 1;
    }
    if (sourceMgr.getMemoryBuffer(inputBufferId)->getBuffer().trim().empty()) {
      llvm::errs() << "aiecc: input file '" << getInputFilename()
                   << "' is empty; expected MLIR containing an aie.device\n";
      return 1;
    }
  }

  // Resume: map each checkpoint frontier entry to its producing edge and
  // satisfy it from the saved artifacts instead of recomputing. Edge lookup and
  // its chess/peano disambiguation are shared with --get via resolveLiveEdge.
  llvm::DenseMap<EdgeBase *, RestoredNode> satisfied;
  if (resume.active) {
    // With --get, a resume targets exactly the requested edge(s) (a surgical
    // suffix) rather than adding to the manifest's full build, so it skips the
    // post-link checks, whose inputs the checkpoint may not hold.
    if (!getOutputs.empty()) {
      checkEdges.clear();
      llvm::DenseSet<llvm::StringRef> want(getOutputs.begin(),
                                           getOutputs.end());
      std::vector<EdgeBase *> filtered;
      for (EdgeBase *e : outputs) {
        if (want.count(e->name)) {
          filtered.push_back(e);
        }
      }
      outputs = std::move(filtered);
    }
    llvm::DenseSet<EdgeBase *> reach = reachableEdges(outputs);
    for (const cli::CheckpointEntry &fe : resume.frontier) {
      llvm::Expected<EdgeBase *> e = resolveLiveEdge(g, fe.name, reach);
      if (!e) {
        llvm::errs() << "aiecc: --resume: " << llvm::toString(e.takeError())
                     << "\n";
        return 1;
      }
      llvm::SmallString<256> p(resume.manifestDir);
      llvm::sys::path::append(p, fe.dir);
      satisfied[*e] = RestoredNode{fe.descriptor, std::string(p.str())};
    }
  }

  // Progress is on by default; --no-progress turns it off, and --verbose
  // (line-per-edge logging) takes precedence over the single-line display.
  bool showProgress = !noProgress && !verbose;
  Engine::Options engineOptions{
      outputDir,         getWorkDir(),
      verbose,           showProgress,
      keepIntermediates, numThreads,
      profile,           enableRepeaterScripts && !disableRepeaterScripts,
      profileJson,       processStart};
  auto engine = std::make_unique<Engine>(engineOptions);
  // --cut stops the build at the cut point: only the prefix up to the cut
  // edges is produced (as work-dir intermediates) and snapshotted by
  // --checkpoint; the requested final artifacts are NOT built here (the
  // recorded manifest argv lets a later --resume build them). Without --cut,
  // build the requested outputs normally. `cutEdges` is empty on a --resume.
  const std::vector<EdgeBase *> noOutputs;
  const std::vector<EdgeBase *> &runOutputs =
      cutEdges.empty() ? outputs : noOutputs;
  const std::vector<EdgeBase *> &buildAlso =
      cutEdges.empty() ? checkEdges : cutEdges;
  bool mayPlaceAgain = placerType.getNumOccurrences() == 0 &&
                       coresPerCol.getNumOccurrences() == 0 &&
                       cutEdges.empty() && !resume.active;
  // The SA placer's two charges place again independently; each is off
  // when the command line chose it.
  bool maySAAgain = placerType == xilinx::AIE::PlacerType::SAPlacer &&
                    cutEdges.empty() && !resume.active;
  bool mayWalkAgain = maySAAgain && saWalkedFifos.getNumOccurrences() == 0;
  bool mayCoreAgain = maySAAgain && saCoreDataSizes.getNumOccurrences() == 0;
  // Every attempt prints as it runs. When aiecc places again, a line says why
  // and that the messages above it are the earlier placement's; at the end, a
  // line says which placement stands.
  bool mayAgain = mayPlaceAgain || mayWalkAgain || mayCoreAgain;
  // What one attempt of the placement graph found: the compiled outputs or
  // why it failed, and how it was placed past the command line's own.
  struct Attempt {
    // Null once freed early: kept only while this attempt is the latest, or
    // the best placement-budget reached so far.
    std::unique_ptr<Graph> graph;
    std::unique_ptr<Engine> engine;
    mlir::LogicalResult ran = mlir::failure();
    std::vector<RecordedError> errors;
    // The flags that place it, past the command line's.
    std::vector<std::string> placedWith;
    // Index of the attempt's failed edge in its own graph's edges, or -1 for
    // none; cached at the attempt's end, while its graph is still around, so
    // later attempts' freed graphs never need revisiting.
    std::ptrdiff_t reached = -1;
  };
  // What a kNoBufferRoom/kNoTileRoom error's notes ask placing again to
  // charge: pools the SA counts walked whole, and devices whose core
  // sections the probe link measured larger than the SA guessed.
  struct Charges {
    // The pools a kNoBufferRoom error's note names, not yet in saWalkedFifos
    // (what the next retry's command line would add). Each charge names its
    // device, and only the devices that failed are charged, so the others
    // place as they did. Names are written as symbol references, which quote
    // any name the list's separators would break.
    std::vector<std::string> fifos;
    // Whether a kNoBufferRoom error named a walked pool at all, charged or
    // not: unlike `fifos`, this does not go empty once every pool it names is
    // already charged, so the loop still sees the attempt as worth a look
    // instead of appearing to have found nothing to charge.
    bool anyWalked = false;
    llvm::StringSet<> fullDevices;
  };
  // Runs the placement graph, placing again as the command line allows, and
  // keeps each attempt alive only as long as it might still stand.
  class PlacementAttempts {
  public:
    PlacementAttempts(mlir::MLIRContext &context,
                      SynchronizedSourceMgrDiagnosticHandler &diagHandler,
                      const std::vector<EdgeBase *> &runOutputs,
                      const llvm::DenseMap<EdgeBase *, RestoredNode> &satisfied,
                      const std::vector<EdgeBase *> &buildAlso,
                      std::vector<EdgeBase *> &outputs, bool mayAgain)
        : context(context), diagHandler(diagHandler), runOutputs(runOutputs),
          satisfied(satisfied), buildAlso(buildAlso), outputs(outputs),
          mayAgain(mayAgain) {}

    // Runs `graph` with `engine` as a new attempt. Frees every earlier
    // attempt's graph except the best reached so far and this one, since
    // only those two can ever stand (see reachedEdge).
    mlir::LogicalResult run(std::unique_ptr<Graph> graph,
                            std::unique_ptr<Engine> engine) {
      Attempt &a = attempts.emplace_back();
      a.graph = std::move(graph);
      a.engine = std::move(engine);
      a.engine->opts.deferFailedEdge = mayAgain;
      diagHandler.recordErrors();
      a.ran = a.engine->run(*a.graph, runOutputs, satisfied,
                            DeserializeContext{&context}, buildAlso);
      a.errors = diagHandler.takeRecordedErrors();
      a.reached = reachedEdge(a);
      size_t now = attempts.size() - 1;
      if (a.reached >= attempts[bestReached].reached)
        bestReached = now;
      for (size_t i = 0; i < now; ++i)
        if (i != bestReached)
          attempts[i].graph.reset();
      return a.ran;
    }

    // Builds a fresh graph with `buildGraph` (storing its outputs, as the
    // caller's own buildMainGraph call does) and runs it, logging `why` and
    // recording `placedWith` as what placed this attempt past the command
    // line's own.
    mlir::LogicalResult placeAgain(
        std::vector<std::string> placedWith, llvm::StringRef why,
        const Engine::Options &engineOptions,
        llvm::function_ref<std::vector<EdgeBase *>(Graph &)> buildGraph) {
      {
        auto log = endProgressLine();
        llvm::errs() << "aiecc: placing again with "
                     << llvm::join(placedWith, " ") << " (" << why
                     << "); the messages above are from placement "
                     << attempts.size() << "\n";
      }
      auto next = std::make_unique<Graph>();
      outputs = buildGraph(*next);
      mlir::LogicalResult ran =
          run(std::move(next), std::make_unique<Engine>(engineOptions));
      attempts.back().placedWith = std::move(placedWith);
      return ran;
    }

    // Whether the last attempt failed at `edge`.
    bool failedAt(llvm::StringRef edge) const {
      EdgeBase *failed = attempts.back().engine->failedEdge;
      return mlir::failed(attempts.back().ran) && failed &&
             failed->name == edge;
    }

    // Whether the last attempt failed to route what it placed: the
    // sequential placer fills each column with cores and has no model of
    // the links between columns, so its placement can leave flows the
    // router cannot fit where one with fewer cores a column routes.
    bool unroutable() const {
      return failedAt(kRoutedEdge) &&
             llvm::any_of(attempts.back().errors,
                          [](const RecordedError &error) {
                            return llvm::StringRef(error.message)
                                .starts_with(xilinx::AIE::kNoLegalRouting);
                          });
    }

    // What the last attempt's errors ask placing again to charge, walking
    // its recorded errors once for both the SA's walked-whole pools and the
    // probe link's core measurements.
    Charges collectCharges(bool mayWalkAgain, bool mayCoreAgain,
                           llvm::ArrayRef<std::string> saWalkedFifos) const {
      Charges charges;
      for (const RecordedError &error : attempts.back().errors) {
        llvm::StringRef message = error.message;
        if (mayCoreAgain && message.contains(xilinx::AIE::kNoTileRoom))
          for (const auto &[note, attrs] : error.notes)
            if (llvm::StringRef(note).starts_with(
                    xilinx::AIE::kCoreSectionsNote))
              for (mlir::Attribute attr : attrs)
                if (llvm::isa<mlir::FlatSymbolRefAttr>(attr))
                  charges.fullDevices.insert(llvm::formatv("{0}", attr).str());
        if (!mayWalkAgain || !message.contains(xilinx::AIE::kNoBufferRoom))
          continue;
        // Only the pools the SA counts otherwise than allocation lays them
        // out.
        for (const auto &[note, attrs] : error.notes)
          if (llvm::StringRef(note).starts_with(xilinx::AIE::kTurnWalkedNote))
            for (mlir::Attribute attr : attrs)
              if (llvm::isa<mlir::SymbolRefAttr>(attr)) {
                charges.anyWalked = true;
                std::string entry = llvm::formatv("{0}", attr).str();
                if (!llvm::is_contained(saWalkedFifos, entry) &&
                    !llvm::is_contained(charges.fifos, entry))
                  charges.fifos.push_back(entry);
              }
      }
      return charges;
    }

    size_t size() const { return attempts.size(); }
    Attempt &back() { return attempts.back(); }
    Attempt &at(size_t i) { return attempts[i]; }

  private:
    // How far an attempt got: its failed edge's index in its own graph,
    // which is built in pipeline order, so a later index means it got
    // further. An attempt with no failed edge (never reached one deferred,
    // or succeeded) ranks lowest.
    static std::ptrdiff_t reachedEdge(const Attempt &a) {
      if (!a.engine->failedEdge)
        return -1;
      return llvm::find_if(a.graph->edges,
                           [&](const std::unique_ptr<EdgeBase> &edge) {
                             return edge.get() == a.engine->failedEdge;
                           }) -
             a.graph->edges.begin();
    }

    mlir::MLIRContext &context;
    SynchronizedSourceMgrDiagnosticHandler &diagHandler;
    const std::vector<EdgeBase *> &runOutputs;
    const llvm::DenseMap<EdgeBase *, RestoredNode> &satisfied;
    const std::vector<EdgeBase *> &buildAlso;
    std::vector<EdgeBase *> &outputs;
    bool mayAgain;
    std::vector<Attempt> attempts;
    // The earlier attempt most likely to stand if none left routes or
    // allocates: the one so far whose failed edge comes latest, the later
    // attempt on a tie (run()'s `>=` keeps the later one). Every other
    // earlier attempt's graph is freed once a new one completes, since only
    // this one and the latest can still stand.
    size_t bestReached = 0;
  };
  // Each core's largest measured data region so far, which the SA charges.
  llvm::StringMap<MeasuredRegion> coreData;
  auto chargeCoreData = [&]() {
    saCoreDataSizes.clear();
    for (auto &[core, region] : coreData)
      saCoreDataSizes.push_back(
          (core + "=" + llvm::Twine(region.bytes) +
           (region.align > 1 ? "@" + llvm::Twine(region.align) : ""))
              .str());
    llvm::sort(saCoreDataSizes);
    return "--sa-core-data-sizes=" + llvm::join(saCoreDataSizes, ",");
  };
  // The SA cannot know the cores' own sections before they are compiled, so
  // a quick provisional placement compiles and measures them first, and the
  // first real placement charges what it found instead of placing again.
  std::optional<std::string> measuredFirst;
  if (mayCoreAgain && !xchesscc && !xbridge && !dryRun && !noMeasureDataSize) {
    {
      Graph measure;
      std::vector<EdgeBase *> noCuts, noChecks;
      std::vector<EdgeBase *> measurements = buildMainGraph(
          context, measure, noCuts, noChecks, /*cache=*/nullptr, keptDevices,
          measuredCores, sharedObjects, linkExpansions,
          GraphPurpose::MeasureCoreSections, aie4);
      Engine::Options measureOptions = engineOptions;
      measureOptions.outputDir = getWorkDir() + "/measure";
      measureOptions.verbose = false;
      measureOptions.progress = false;
      measureOptions.keepIntermediates = false;
      measureOptions.profile = false;
      measureOptions.keepInputs = false;
      measureOptions.profileJson.clear();
      measureOptions.deferFailedEdge = true;
      Engine measureEngine(measureOptions);
      // What fails here fails again, and is reported, in the real placement.
      mlir::ScopedDiagnosticHandler quiet(
          &context, [](mlir::Diagnostic &) { return mlir::success(); });
      (void)measureEngine.run(measure, measurements, {},
                              DeserializeContext{&context}, {});
    }
    {
      std::lock_guard<std::mutex> lock(sharedObjects->mutex);
      for (auto it = sharedObjects->objects.begin();
           it != sharedObjects->objects.end();)
        it = it->second.get().empty() ? sharedObjects->objects.erase(it)
                                      : std::next(it);
    }
    {
      std::lock_guard<std::mutex> lock(measuredCores.mutex);
      for (auto &[core, region] : measuredCores.regions)
        coreData[core] = region;
    }
    if (!coreData.empty()) {
      measuredFirst = chargeCoreData();
      if (verbose)
        llvm::errs() << "aiecc: placing with the cores' measured sections: "
                     << *measuredFirst << "\n";
      graph = std::make_unique<Graph>();
      checkEdges.clear();
      outputs = buildMainGraph(context, *graph, cutEdges, checkEdges,
                               deviceCache ? &*deviceCache : nullptr,
                               keptDevices, measuredCores, sharedObjects,
                               linkExpansions, GraphPurpose::Build, aie4);
    }
  }
  PlacementAttempts attempts(context, diagHandler, runOutputs, satisfied,
                             buildAlso, outputs, mayAgain);
  // Set when attempts ran out on a failure only another placement could fix.
  std::optional<std::string> noPlacement;
  mlir::LogicalResult ran = attempts.run(std::move(graph), std::move(engine));
  if (measuredFirst)
    attempts.back().placedWith.push_back(*measuredFirst);
  // Unless the command line chose the placement, a design with cores to
  // place is placed again with fewer cores a column until the router fits
  // the flows.
  auto placeAgainWith = [&](std::vector<std::string> placedWith,
                            llvm::StringRef why) {
    return attempts.placeAgain(
        std::move(placedWith), why, engineOptions, [&](Graph &next) {
          checkEdges.clear();
          return buildMainGraph(context, next, cutEdges, checkEdges,
                                deviceCache ? &*deviceCache : nullptr,
                                keptDevices, measuredCores, sharedObjects,
                                linkExpansions, GraphPurpose::Build, aie4);
        });
  };
  if (mayPlaceAgain && attempts.unroutable()) {
    // The sequential placer takes milliseconds, so each cap is first tried on
    // the module the first placement read: a cap placing exactly as the last
    // attempt did would route no better, and costs no attempt.
    EdgeBase *placeEdge = nullptr;
    for (const std::unique_ptr<EdgeBase> &edge : attempts.back().graph->edges)
      if (edge->name == kPlacedEdge)
        placeEdge = edge.get();
    mlir::ModuleOp unplaced =
        static_cast<Node<ModRef> *>(placeEdge->inputNodes()[0])
            ->items.front()
            .get()
            .get();
    auto print = [](mlir::ModuleOp module) {
      std::string text;
      llvm::raw_string_ostream os(text);
      module.print(os);
      return text;
    };
    std::string last =
        print(static_cast<Node<ModRef> *>(placeEdge->outputNode())
                  ->items.front()
                  .get()
                  .get());
    int coreRows = 0;
    unplaced.walk([&](DeviceOp device) {
      bool placesCores = llvm::any_of(
          device.getOps<xilinx::AIE::LogicalTileOp>(),
          [](xilinx::AIE::LogicalTileOp tile) {
            return tile.getTileType() == xilinx::AIE::AIETileType::CoreTile;
          });
      if (!placesCores)
        return;
      const xilinx::AIE::AIETargetModel &target = device.getTargetModel();
      for (int col = 0; col < target.columns(); ++col) {
        int rows = 0;
        for (int row = 0; row < target.rows(); ++row)
          rows += target.getTileType(col, row) ==
                  xilinx::AIE::AIETileType::CoreTile;
        coreRows = std::max(coreRows, rows);
      }
    });
    bool capped = false;
    for (int cores = coreRows - 1; cores > 0 && attempts.unroutable();
         --cores) {
      capped = true;
      ModRef trial(unplaced.clone());
      std::unique_ptr<mlir::PassManager> pm = getPlacementPipeline(
          &context, cores, placerType.getValue(), saSeed.getValue(),
          saEffort.getValue(), placementBudget.getValue(),
          llvm::to_vector(saWalkedFifos), llvm::to_vector(saCoreDataSizes),
          ctrlPktOverlay.getValue() || loadPdiToCtrlPkt.getValue(),
          ctrlpktAdaptiveOverlay.getValue(), packetSwObjFifos.getValue());
      bool same = false;
      {
        // A failed trial is placed for real, where it is reported.
        mlir::ScopedDiagnosticHandler quiet(
            &context, [](mlir::Diagnostic &) { return mlir::success(); });
        if (mlir::succeeded(pm->run(*trial))) {
          std::string text = print(*trial);
          same = text == last;
          last = std::move(text);
        }
      }
      if (same)
        continue;
      coresPerCol = cores;
      ran = placeAgainWith({"--cores-per-col=" + std::to_string(cores)},
                           "the placement does not route");
    }
    if (capped && attempts.unroutable())
      noPlacement = "aiecc: no placement with fewer cores a column routes "
                    "either";
  }
  // The SA placer estimates two things later passes measure: allocation walks
  // some mem tile pools whole, one buffer each, where the SA counts their
  // objects apart, and the probe link measures each core's own sections, which
  // the SA guesses. When a pool or a core's buffers find no room, the SA places
  // again with what was found, until everything fits or nothing new is.
  // Only the failure placing again addresses (no room, with the note naming
  // what to charge) counts; anything else the attempt reports stands as
  // itself.
  for (Charges charges =
           attempts.collectCharges(mayWalkAgain, mayCoreAgain, saWalkedFifos);
       (mayWalkAgain && attempts.failedAt(kWithSymbolsEdge) &&
        charges.anyWalked) ||
       (mayCoreAgain && attempts.failedAt(kAddressesEdge) &&
        !charges.fullDevices.empty());
       charges =
           attempts.collectCharges(mayWalkAgain, mayCoreAgain, saWalkedFifos)) {
    // A core's measurement keeps its largest value, so the charges only grow
    // and the attempts end.
    bool grew = false;
    {
      std::lock_guard<std::mutex> lock(measuredCores.mutex);
      for (auto &[core, region] : measuredCores.regions)
        if (charges.fullDevices.contains(
                llvm::StringRef(core).rsplit(':').first))
          if (MeasuredRegion &charged = coreData[core];
              region.bytes > charged.bytes || region.align > charged.align) {
            charged = {std::max(charged.bytes, region.bytes),
                       std::max(charged.align, region.align)};
            grew = true;
          }
    }
    if (charges.fifos.empty() && !grew) {
      if (attempts.size() > 1)
        noPlacement = "aiecc: no placement with what allocation found counted "
                      "fits either";
      break;
    }
    std::vector<std::string> why;
    if (!charges.fifos.empty()) {
      for (std::string &entry : charges.fifos)
        saWalkedFifos.push_back(entry);
      llvm::sort(saWalkedFifos);
      why.emplace_back("buffers channel turns walked whole found no room");
    }
    if (grew) {
      chargeCoreData();
      why.emplace_back(
          "a core's buffers found no room beside its own sections");
    }
    std::vector<std::string> placedWith;
    if (mayWalkAgain && !saWalkedFifos.empty())
      placedWith.push_back("--sa-walked-fifos=" +
                           llvm::join(saWalkedFifos, ","));
    if (mayCoreAgain && !saCoreDataSizes.empty())
      placedWith.push_back(chargeCoreData());
    ran = placeAgainWith(std::move(placedWith), llvm::join(why, "; "));
  }
  // When attempts ran out, the placement that got furthest stands: the one
  // whose failed edge comes latest in the graph, which is built in pipeline
  // order, the later placement on a tie. Otherwise the last stands, which
  // succeeded or failed past what placing again fixes.
  // Every attempt here failed at an edge: each was placed again, or ran out,
  // only on failedAt() one. An attempt with none would rank lowest.
  size_t stands = attempts.size() - 1;
  if (noPlacement)
    for (size_t i = attempts.size() - 1; i-- > 0;)
      if (attempts.at(i).reached > attempts.at(stands).reached)
        stands = i;
  Attempt &standing = attempts.at(stands);
  EdgeBase *standingFailed = standing.engine->failedEdge;
  if (attempts.size() > 1 || noPlacement) {
    auto log = endProgressLine();
    if (noPlacement)
      llvm::errs() << *noPlacement << "; placement " << stands + 1
                   << "'s failure stands\n";
    else
      llvm::errs() << "aiecc: placement " << attempts.size() << " ("
                   << llvm::join(standing.placedWith, " ") << ") stands\n";
  }
  if (mlir::failed(ran) && mayAgain && standingFailed)
    Engine::reportFailedEdge(standingFailed);
  if (mlir::failed(ran)) {
    // On-failure reproducer ("repeater"): dump a checkpoint of the failed
    // edge's already-computed inputs and print a command that reloads them and
    // re-runs just the failed edge. Opt-in via --enable-repeater-scripts.
    if (enableRepeaterScripts && !disableRepeaterScripts && standingFailed) {
      std::string dir = repeaterOutputDir.empty()
                            ? getWorkDir() + "/repeater"
                            : repeaterOutputDir.getValue();
      std::vector<EdgeBase *> frontierEdges;
      for (NodeBase *n : standingFailed->inputNodes()) {
        if (n && n->producer) {
          frontierEdges.push_back(n->producer);
        }
      }
      // Record argv that rebuilds this graph, narrowed to the failed edge so a
      // resume reloads its inputs and re-runs only it.
      std::vector<std::string> reproArgv = graphArgv;
      llvm::append_range(reproArgv, standing.placedWith);
      reproArgv.push_back("--get=" + standingFailed->name);
      writeCheckpoint(frontierEdges, dir, reproArgv);
      llvm::errs() << "aiecc: To reproduce, run: aiecc --resume=" << dir
                   << "/manifest.json\n";
    }
    diagHandler.releaseRemarks();
    llvm::errs() << "aiecc: pipeline failed\n";
    return 1;
  }

  // --checkpoint: dump the --cut cut (artifacts + manifest.json) so a later
  // --resume can reload it and continue.
  if (!checkpointDir.empty()) {
    writeCheckpoint(cutEdges, checkpointDir, graphArgv);
  }

  // aiesim.sh is produced as a plain-text Item; make it launchable. (The Item
  // abstraction has no notion of an executable bit, so set it here on the
  // materialized artifact.)
  if (wantAiesim && !dryRun) {
    std::string script = getWorkDir() + "/aiesim.sh";
    if (llvm::sys::fs::exists(script)) {
      if (std::error_code ec = llvm::sys::fs::setPermissions(
              script, llvm::sys::fs::perms::owner_all |
                          llvm::sys::fs::perms::group_exe |
                          llvm::sys::fs::perms::others_exe)) {
        llvm::errs() << "aiecc: cannot make '" << script
                     << "' executable: " << ec.message() << "\n";
      }
    }
  }

  // The graph still holds every module it built; freeing them op by op takes
  // over a second on a large design, and the process is about to exit.
  for (size_t i = 0; i < attempts.size(); ++i)
    llvm::BuryPointer(std::move(attempts.at(i).graph));
  return 0;
}
