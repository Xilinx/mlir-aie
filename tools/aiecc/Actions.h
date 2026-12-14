//===- Actions.h -----------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Reusable action classes: an "action" is the transformation callable an edge
// invokes to turn its input Item(s) into an output Item -- i.e. what you pass
// as the `fn` argument to `.map()` / `.join()` when building the graph (a
// MapEdge applies it per input item, a BundleForEachEdge applies it per zipped
// bundle). Plain lambdas are also valid actions and live at their use sites;
// the named classes here (ShellCommand, PassPipeline, ...) are the ones reused
// across many edges.
//
//===----------------------------------------------------------------------===//

#ifndef AIECC_ACTIONS_H
#define AIECC_ACTIONS_H

#include "Graph.h"
#include "Utils.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Allocator.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/StringSaver.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace xilinx::aiecc {

// Lift an IR-to-instruction-stream translator into a graph map action emitting
// raw bytes. `fill` populates a `std::vector<uint32_t>` from the input item;
// this wrapper handles failure propagation and the word->byte conversion.
template <typename In, typename Fill>
auto emitBinary(Fill fill) {
  return [fill = std::move(fill)](
             const Item<In> &item,
             Item<std::vector<char>> &out) -> mlir::LogicalResult {
    std::vector<uint32_t> words;
    if (mlir::failed(fill(item, words))) {
      return mlir::failure();
    }
    out.value = wordsToBytes(words);
    return mlir::success();
  };
}

// Materialize an MLIR module from an item whose payload carries IR. Overloaded
// per module-bearing payload type: ModRef and OpInModule clone their in-memory
// module; File re-parses its .mlir text into `ctx`. A ModRef item handed over
// as an rvalue (by an edge that owns its input) gives up its module instead.
inline mlir::OwningOpRef<mlir::ModuleOp>
asModule(const Item<mlir::OwningOpRef<mlir::ModuleOp>> &in,
         mlir::MLIRContext * /*ctx*/) {
  return mlir::OwningOpRef<mlir::ModuleOp>(in.get().get().clone());
}

inline mlir::OwningOpRef<mlir::ModuleOp>
asModule(Item<mlir::OwningOpRef<mlir::ModuleOp>> &&in,
         mlir::MLIRContext * /*ctx*/) {
  if (in.aliasSource || !in.value)
    llvm::reportFatalInternalError("only an owned payload can be taken");
  mlir::OwningOpRef<mlir::ModuleOp> mod = std::move(*in.value);
  in.value.reset();
  return mod;
}

template <typename KeyOp>
inline mlir::OwningOpRef<mlir::ModuleOp>
asModule(const Item<OpInModule<KeyOp>> &in, mlir::MLIRContext * /*ctx*/) {
  return mlir::OwningOpRef<mlir::ModuleOp>(in.get().module.get().clone());
}

inline mlir::OwningOpRef<mlir::ModuleOp> asModule(const Item<File> &in,
                                                  mlir::MLIRContext *ctx) {
  return parseModuleFromFile(in.asFile(), ctx);
}

// Run `pm` on `op` and verify what it produced. MLIR verifies the whole op
// after every pass by default, which on a large design costs more than the
// passes themselves; verifying the result once still keeps invalid IR from
// reaching a later step, a translation, the device cache or a `--get` dump.
// `verifyEachPass` (--verify-each) restores the per-pass verification, which
// names the pass that broke the IR.
inline bool verifyEachPass = false;

inline mlir::LogicalResult runPasses(mlir::PassManager &pm,
                                     mlir::Operation *op) {
  pm.enableVerifier(verifyEachPass);
  if (mlir::failed(pm.run(op))) {
    return mlir::failure();
  }
  if (!verifyEachPass && mlir::failed(mlir::verify(op))) {
    llvm::errs() << "aiecc: a pass produced invalid IR; rerun with "
                    "--verify-each to find which\n";
    return mlir::failure();
  }
  return mlir::success();
}

// PassPipeline — execute an MLIR pass-pipeline on a clone of the input.
// Accepts any payload the asModule overloads accept (ModRef / OpInModule /
// File); any other payload type fails to compile.
//
// Two construction modes:
//  - Pre-built form: pass an already-configured PassManager. Use when the
//    pipeline is fixed and independent of the input IR.
//  - Builder form: pass a callback `(MLIRContext*, ModuleOp) -> unique_ptr<PM>`
//    invoked per input. Use when pipeline configuration depends on inspecting
//    the input module (e.g. target-arch detection). Return nullptr to fail.
struct PassPipeline {
  using Builder = std::function<std::unique_ptr<mlir::PassManager>(
      mlir::MLIRContext *, mlir::ModuleOp)>;
  mlir::MLIRContext *ctx;
  Builder build;
  std::unique_ptr<mlir::PassManager> prebuilt;

  PassPipeline(mlir::MLIRContext *ctx, Builder b)
      : ctx(ctx), build(std::move(b)) {}

  explicit PassPipeline(std::unique_ptr<mlir::PassManager> pm)
      : ctx(pm->getContext()), prebuilt(std::move(pm)) {}

  template <typename InItem>
  mlir::LogicalResult
  operator()(InItem &&in, Item<mlir::OwningOpRef<mlir::ModuleOp>> &out) const {
    auto mod = asModule(std::forward<InItem>(in), ctx);
    if (!mod) {
      llvm::errs() << "aiecc: PassPipeline could not obtain input module\n";
      return mlir::failure();
    }
    mlir::PassManager *pm = prebuilt.get();
    std::unique_ptr<mlir::PassManager> built;
    if (!pm) {
      built = build(ctx, *mod);
      if (!built) {
        llvm::errs() << "aiecc: PassPipeline builder returned null\n";
        return mlir::failure();
      }
      pm = built.get();
    }
    if (mlir::failed(runPasses(*pm, *mod))) {
      return mlir::failure();
    }
    out.value = std::move(mod);
    return mlir::success();
  }
};

// SplitIRAction — walks a ModuleOp for KeyOp instances and produces one item
// per match, each focused on its own op. Use `.filter` downstream to skip
// matches. The items view the source item's module rather than a copy of it
// (see SharedModule): items live as long as the graph.
template <typename KeyOp>
struct SplitIRAction {
  using KeyFn = std::function<std::string(KeyOp)>;
  KeyFn keyFn;

  SplitIRAction(KeyFn fn) : keyFn(std::move(fn)) {}

  mlir::FailureOr<std::vector<std::pair<std::string, OpInModule<KeyOp>>>>
  operator()(const Item<mlir::OwningOpRef<mlir::ModuleOp>> &item) const {
    SharedModule shared{item.get().get()};
    std::vector<std::pair<std::string, OpInModule<KeyOp>>> out;
    // A key op never nests another, so the walk does not enter one.
    shared.get()->walk<mlir::WalkOrder::PreOrder>([&](KeyOp op) {
      out.emplace_back(keyFn(op), OpInModule<KeyOp>{shared, op});
      return mlir::WalkResult::skip();
    });
    return out;
  }
};

// ShellCommand — declarative external-tool invocation, built fluently:
//   ShellCommand{"llc"}.flag("--march", arch).arg("--filetype=obj")
//                      .input().output("-o")
struct ShellCommand {
  struct Part {
    enum Kind { Literal, Slot, SlotList, Output, OutputDir } kind;
    enum Mode { Path, Value } mode = Path;
    std::string text;
    std::string suffix;
    // Drop the whole argv entry when the source's value is empty, rather than
    // passing a bare `--flag=`. For an option whose absence is meaningful.
    bool omitIfEmpty = false;

    static Part literal(std::string s) {
      return {Literal, Path, std::move(s), {}};
    }
    static Part mkSlot(Mode m, std::string prefix, std::string suffix,
                       bool omitIfEmpty = false) {
      return {Slot, m, std::move(prefix), std::move(suffix), omitIfEmpty};
    }
    static Part mkSlotList(std::string prefix, std::string suffix) {
      return {SlotList, Value, std::move(prefix), std::move(suffix)};
    }
    static Part mkOutput(std::string prefix, bool concat = false) {
      return {Output, concat ? Value : Path, std::move(prefix), {}};
    }
    static Part mkOutputDir(std::string prefix) {
      return {OutputDir, Path, std::move(prefix), {}};
    }
  };

  std::string tool;
  std::vector<Part> parts;
  std::function<void(llvm::StringRef, llvm::StringRef)> failureHint;
  std::shared_ptr<const bool> failureIsEmpty;

  inline static std::vector<std::string> searchPaths;
  inline static std::map<std::string, std::string> toolPathCache;

  // Forced tool resolutions (name -> executable path). Highest priority, ahead
  // of search paths and PATH. Populated from --xclbinutil-path / AIE_XCLBINUTIL
  // so a pure-HRX / pure-XRT flow can guarantee which tool is used.
  inline static std::map<std::string, std::string> toolOverrides;

  // Guards toolPathCache against concurrent resolveTool() calls
  inline static std::mutex toolCacheMutex;

  inline static bool verbose = false;

  // When true, an empty placeholder output is created so the engine's path
  // bookkeeping resolves; downstream edges that parse a tool's output won't
  // have real data.
  inline static bool dryRun = false;

  // Prepend a directory to the search list; most-recently-added wins.
  static void addSearchPath(std::string prefix) {
    searchPaths.push_back(std::move(prefix));
    toolPathCache.clear();
  }

  // Register `<dir>/bin` as a search path. Tries (in order): overrideDir,
  // $<NAME>_INSTALL_DIR, <exe-prefix>/<name>, <exe-grandparent>/<name>.
  // Returns false only when overrideDir was given and is not a directory; the
  // discovered candidates are guesses, so their absence is not an error.
  [[nodiscard]] static bool addInstallPrefix(llvm::StringRef name,
                                             llvm::StringRef overrideDir = "") {
    auto tryAdd = [](llvm::StringRef dir) -> bool {
      if (dir.empty() || !llvm::sys::fs::is_directory(dir)) {
        return false;
      }
      llvm::SmallString<256> binDir(dir);
      llvm::sys::path::append(binDir, "bin");
      addSearchPath(std::string(binDir));
      return true;
    };
    if (!overrideDir.empty()) {
      // Not falling through to discovery: the last candidate is PATH, which
      // answers `opt` and `llc` with the host LLVM.
      if (!tryAdd(overrideDir)) {
        llvm::errs() << "aiecc: --" << name
                     << " directory does not exist: " << overrideDir << "\n";
        return false;
      }
      return true;
    }
    std::string envName = name.upper() + "_INSTALL_DIR";
    if (const char *env = std::getenv(envName.c_str())) {
      if (tryAdd(env)) {
        return true;
      }
    }
    std::string mainExe = llvm::sys::fs::getMainExecutable(
        nullptr, reinterpret_cast<void *>(&addInstallPrefix));
    llvm::StringRef prefix =
        llvm::sys::path::parent_path(llvm::sys::path::parent_path(mainExe));
    for (auto base : {prefix, llvm::sys::path::parent_path(prefix)}) {
      llvm::SmallString<256> p(base);
      llvm::sys::path::append(p, name);
      if (tryAdd(p)) {
        return true;
      }
    }
    return true;
  }

  // Force `name` to resolve to `path` (caller must pass an executable path),
  // taking precedence over search paths / PATH. Clears the resolve cache.
  static void setToolOverride(std::string name, std::string path) {
    std::lock_guard<std::mutex> lock(toolCacheMutex);
    toolOverrides[std::move(name)] = std::move(path);
    toolPathCache.clear();
  }

  // Registered overrides win first; then absolute paths pass through; basenames
  // look up most-recent prefix first, then PATH. Results cached for process
  // lifetime.
  static std::string resolveTool(llvm::StringRef name) {
    {
      std::lock_guard<std::mutex> lock(toolCacheMutex);
      auto ov = toolOverrides.find(name.str());
      if (ov != toolOverrides.end()) {
        return ov->second;
      }
    }
    if (llvm::sys::path::is_absolute(name)) {
      return name.str();
    }
    std::lock_guard<std::mutex> lock(toolCacheMutex);
    auto it = toolPathCache.find(name.str());
    if (it != toolPathCache.end()) {
      return it->second;
    }
    std::string result;
    for (auto p = searchPaths.rbegin(); p != searchPaths.rend(); ++p) {
      llvm::SmallString<256> candidate(*p);
      llvm::sys::path::append(candidate, name);
      if (llvm::sys::fs::can_execute(candidate)) {
        result = std::string(candidate);
        break;
      }
    }
    if (result.empty()) {
      if (auto r = llvm::sys::findProgramByName(name)) {
        result = *r;
      }
    }
    return toolPathCache.emplace(name.str(), std::move(result)).first->second;
  }

  explicit ShellCommand(std::string t) : tool(std::move(t)) {}

  ShellCommand &arg(std::string a) {
    parts.push_back(Part::literal(std::move(a)));
    return *this;
  }

  // Insert next source's on-disk path; `prefix`/`suffix` bracket into one argv.
  ShellCommand &input(std::string prefix = "", std::string suffix = "") {
    parts.push_back(
        Part::mkSlot(Part::Path, std::move(prefix), std::move(suffix)));
    return *this;
  }

  // Insert next source's string value (std::string-payload sources only).
  ShellCommand &value(std::string prefix = "", std::string suffix = "",
                      bool omitIfEmpty = false) {
    parts.push_back(Part::mkSlot(Part::Value, std::move(prefix),
                                 std::move(suffix), omitIfEmpty));
    return *this;
  }

  // Expand next source into zero or more argv entries (one per list element,
  // each bracketed by prefix/suffix). The source must carry a list payload;
  // entries are used verbatim and never materialized to disk.
  ShellCommand &inputs(std::string prefix = "", std::string suffix = "") {
    parts.push_back(Part::mkSlotList(std::move(prefix), std::move(suffix)));
    return *this;
  }

  ShellCommand &output(std::string flagPrefix = "") {
    parts.push_back(Part::mkOutput(std::move(flagPrefix)));
    return *this;
  }

  // Like output(), but concatenates `prefix` and the output path into a single
  // argv entry (e.g. xclbinutil's `--dump-section SECTION:JSON:<path>`).
  ShellCommand &outputConcat(std::string prefix) {
    parts.push_back(Part::mkOutput(std::move(prefix), /*concat=*/true));
    return *this;
  }

  // Insert the output *directory* path. Only meaningful when the edge's output
  // is an Item<Directory>: that is the folder ShellCommand creates and runs the
  // tool inside, so a tool that takes its own scratch/work dir (e.g. chess's
  // `+w <dir>`) can point at it.
  ShellCommand &outputDir(std::string prefix = "") {
    parts.push_back(Part::mkOutputDir(std::move(prefix)));
    return *this;
  }

  // Called with the tool's captured output and the item's key when the tool
  // fails, before that output is replayed. Use it for a condition the driver
  // can explain better than the user can read out of the tool's own message,
  // such as a linker that runs out of room in a region the driver chose.
  ShellCommand &
  explainFailure(std::function<void(llvm::StringRef, llvm::StringRef)> fn) {
    failureHint = std::move(fn);
    return *this;
  }

  // Treat a nonzero exit as "no result" rather than as a build failure, and say
  // nothing about it, while `*when` holds when the tool runs. For a tool run to
  // learn something optional, where not learning it costs quality rather than
  // correctness: the caller is expected to cope with the missing output, and
  // whatever went wrong will be reported by the step that genuinely needs the
  // tool to work. `when` is read at run time, so a driver can decide it once
  // it knows whether such a step runs at all.
  ShellCommand &optional(std::shared_ptr<const bool> when) {
    failureIsEmpty = std::move(when);
    return *this;
  }

  // Uniform entry: takes any number of input Items (in bundle declaration
  // order) followed by the Item<File> output. Each input/value part consumes
  // the next source in order.
  template <typename... Args>
  mlir::LogicalResult operator()(Args &&...args) const {
    static_assert(sizeof...(Args) >= 1,
                  "ShellCommand requires at least the output Item (File or "
                  "Directory) as its last argument");
    return invokeImpl(std::forward_as_tuple(std::forward<Args>(args)...),
                      std::make_index_sequence<sizeof...(Args) - 1>{});
  }

private:
  template <typename Tup, std::size_t... I>
  mlir::LogicalResult invokeImpl(Tup &&tup, std::index_sequence<I...>) const {
    std::array<const ItemBase *, sizeof...(I)> items = {&std::get<I>(tup)...};
    auto &out = std::get<sizeof...(I)>(tup);
    return run(items, out);
  }

  mlir::LogicalResult run(llvm::ArrayRef<const ItemBase *> sources,
                          Item<Directory> &out) const {
    std::string resolved = resolveTool(tool);
    if (resolved.empty()) {
      if (!dryRun) {
        llvm::errs() << "aiecc: ShellCommand: tool '" << tool
                     << "' not found in search paths or PATH\n";
        return mlir::failure();
      }
      resolved = tool;
    }
    // The output is a directory holding the `-o` file and the sidecar files the
    // tool writes beside it (e.g. chess's `<elf>.map`). Run the tool in place
    // there -- nothing is copied or moved. Each item's key gives it its own
    // directory (named after the requested output's stem), so parallel per-core
    // invocations never share one. A tool scratch dir (`+w`) can point at it
    // via .outputDir().
    llvm::SmallString<256> dir(llvm::sys::path::parent_path(out.filePath));
    llvm::sys::path::append(
        dir, llvm::sys::path::stem(llvm::sys::path::filename(out.filePath)));
    if (llvm::sys::fs::create_directories(dir)) {
      llvm::errs() << "aiecc: ShellCommand '" << tool
                   << "': cannot create output dir '" << dir << "'\n";
      return mlir::failure();
    }
    std::string outputFile =
        (llvm::Twine(dir) + "/" + llvm::sys::path::filename(out.filePath))
            .str();
    if (mlir::failed(runResolved(std::move(resolved), sources, outputFile, dir,
                                 out.key))) {
      return mlir::failure();
    }
    out.filePath = outputFile;
    out.value = Directory{std::string(dir)};
    return mlir::success();
  }

  mlir::LogicalResult run(llvm::ArrayRef<const ItemBase *> sources,
                          Item<File> &out) const {
    std::string resolved = resolveTool(tool);
    if (resolved.empty()) {
      // A dry run never executes the tool, so a missing tool must not fail the
      // pipeline: fall back to the bare tool name for the echoed command line.
      // This keeps metadata-only dry-run flows (e.g. inspecting the generated
      // kernels JSON) working on machines without XRT/aietools on PATH.
      if (!dryRun) {
        llvm::errs() << "aiecc: ShellCommand: tool '" << tool
                     << "' not found in search paths or PATH\n";
        return mlir::failure();
      }
      resolved = tool;
    }
    if (mlir::failed(runResolved(std::move(resolved), sources, out.filePath,
                                 /*outputDirPath=*/"", out.key))) {
      return mlir::failure();
    }
    out.value = File{};
    return mlir::success();
  }

public:
  // Append the arguments this command passes for `sources` and `outputFile`
  // to `cmd`, materializing the sources it names by path.
  mlir::LogicalResult appendArgs(std::vector<std::string> &cmd,
                                 llvm::ArrayRef<const ItemBase *> sources,
                                 llvm::StringRef outputFile,
                                 llvm::StringRef outputDirPath) const {
    size_t cursor = 0;
    for (const auto &p : parts) {
      switch (p.kind) {
      case Part::Literal:
        cmd.push_back(p.text);
        break;
      case Part::Slot:
        if (cursor >= sources.size()) {
          llvm::errs() << "aiecc: ShellCommand '" << tool
                       << "': not enough sources for input/value parts\n";
          return mlir::failure();
        }
        {
          std::string slot = p.mode == Part::Path ? sources[cursor]->asFile()
                                                  : sources[cursor]->asString();
          ++cursor;
          if (p.omitIfEmpty && slot.empty()) {
            break;
          }
          cmd.push_back(p.text + slot + p.suffix);
        }
        break;
      case Part::SlotList:
        if (cursor >= sources.size()) {
          llvm::errs() << "aiecc: ShellCommand '" << tool
                       << "': not enough sources for inputs parts\n";
          return mlir::failure();
        }
        for (const auto &entry : sources[cursor]->asArgList()) {
          cmd.push_back(p.text + entry + p.suffix);
        }
        ++cursor;
        break;
      case Part::Output:
        if (p.mode == Part::Value) {
          cmd.push_back(p.text + outputFile.str());
        } else {
          if (!p.text.empty()) {
            cmd.push_back(p.text);
          }
          cmd.push_back(outputFile.str());
        }
        break;
      case Part::OutputDir:
        cmd.push_back(p.text + outputDirPath.str());
        break;
      }
    }
    return mlir::success();
  }

private:
  mlir::LogicalResult runResolved(std::string resolved,
                                  llvm::ArrayRef<const ItemBase *> sources,
                                  llvm::StringRef outputFile,
                                  llvm::StringRef outputDirPath,
                                  llvm::StringRef key) const {
    std::vector<std::string> cmd{std::move(resolved)};
    cmd.reserve(parts.size() + 2);
    if (mlir::failed(appendArgs(cmd, sources, outputFile, outputDirPath))) {
      return mlir::failure();
    }
    if (verbose) {
      // Echo the command on stdout so callers that capture stdout can see it.
      std::lock_guard<std::mutex> lock(logMutex());
      llvm::outs() << "aiecc: exec:";
      for (const auto &a : cmd) {
        llvm::outs() << ' ' << a;
      }
      llvm::outs() << '\n';
      llvm::outs().flush();
    }
    if (dryRun) {
      return mlir::success();
    }
    llvm::SmallVector<llvm::StringRef> argv(cmd.begin(), cmd.end());
    std::string errMsg;
    // Capture the tool's stdout+stderr into a temp file so routine chatter
    // stays hidden; replayed to stderr only on failure. Under --verbose the
    // tool inherits stdout/stderr and prints live, except when a failure hint
    // has to read that output. Such a command is captured either way and
    // replayed in full under --verbose, which costs only the streaming.
    // Redirects are [stdin, stdout, stderr]; std::nullopt inherits, and
    // pointing stdout and stderr at the same path merges them.
    llvm::SmallString<128> logPath;
    int logFd = -1;
    std::optional<llvm::StringRef> capture;
    if ((!verbose || failureHint) && !llvm::sys::fs::createTemporaryFile(
                                         "aiecc-tool", "log", logFd, logPath)) {
      // ExecuteAndWait opens the path itself, so close our handle.
      llvm::sys::Process::SafelyCloseFileDescriptor(logFd);
      capture = llvm::StringRef(logPath);
    }
    std::array<std::optional<llvm::StringRef>, 3> redirects = {
        std::nullopt, capture, capture};
    llvm::ArrayRef<std::optional<llvm::StringRef>> redirectRef;
    if (capture) {
      redirectRef = redirects;
    }
    int rc = llvm::sys::ExecuteAndWait(cmd[0], argv, std::nullopt, redirectRef,
                                       0, 0, &errMsg);
    bool quiet = failureIsEmpty && *failureIsEmpty;
    std::unique_lock<std::mutex> log;
    if (capture) {
      // Verbose replays a successful run too, in place of the live output the
      // capture suppressed.
      if ((rc != 0 && !quiet) || verbose) {
        // Move off the live --progress status line before the tool's output.
        log = endProgressLine();
        if (auto buf = llvm::MemoryBuffer::getFile(logPath)) {
          llvm::errs() << (*buf)->getBuffer();
          if (rc != 0 && failureHint) {
            failureHint((*buf)->getBuffer(), key);
          }
        }
      }
      llvm::sys::fs::remove(logPath);
    }
    if (rc != 0) {
      if (quiet) {
        return mlir::success();
      }
      if (!log.owns_lock())
        log = endProgressLine();
      llvm::errs() << "aiecc: '" << cmd[0] << "' failed: " << errMsg << "\n";
      return mlir::failure();
    }
    return mlir::success();
  }
};

// A clang link, `driver`, taking the arch, the object and the linker script,
// run as the linker command the driver expands it to. The driver costs as much
// as the link and its expansion depends on the target alone, so `clang -###`
// runs once per target and each link runs the linker itself, its own object,
// script and output in the expansion's places. A target whose expansion cannot
// be read links through the driver. Links that share `expansions` and differ
// only in `linkerFlags` share the expansion too. Given a cache directory (under
// --device-cache), the expansion is kept there, keyed by the driver's identity
// and arguments, so later runs skip the driver.
struct ExpandedLink {
  ShellCommand driver;
  // Flags the driver would hand to the linker unchanged (as `-Wl,<flag>`). They
  // are left out of the expansion and added to its linker command.
  std::vector<std::string> linkerFlags;
  struct Expansions {
    std::mutex mutex;
    std::map<std::string, std::shared_future<std::optional<ShellCommand>>>
        byArch;
    // Where expansions are kept across runs; none if empty.
    std::string cacheDir;
  };
  std::shared_ptr<Expansions> expansions;

  explicit ExpandedLink(
      ShellCommand driver, std::vector<std::string> linkerFlags = {},
      std::shared_ptr<Expansions> expansions = std::make_shared<Expansions>())
      : driver(std::move(driver)), linkerFlags(std::move(linkerFlags)),
        expansions(std::move(expansions)) {}

  template <typename Arch, typename Object, typename Script>
  mlir::LogicalResult operator()(const Arch &arch, const Object &object,
                                 const Script &script,
                                 Item<Directory> &out) const {
    if (ShellCommand::dryRun) {
      return withLinkerFlags(driver)(arch, object, script, out);
    }
    std::promise<std::optional<ShellCommand>> promise;
    std::shared_future<std::optional<ShellCommand>> expansion;
    bool first;
    {
      std::lock_guard<std::mutex> lock(expansions->mutex);
      auto [it, inserted] = expansions->byArch.try_emplace(arch.asString());
      if (inserted) {
        it->second = promise.get_future().share();
      }
      expansion = it->second;
      first = inserted;
    }
    if (first) {
      promise.set_value(expand({&arch, &object, &script}));
    }
    if (!expansion.get()) {
      return withLinkerFlags(driver)(arch, object, script, out);
    }
    ShellCommand link = *expansion.get();
    link.failureHint = driver.failureHint;
    link.failureIsEmpty = driver.failureIsEmpty;
    for (const std::string &flag : llvm::reverse(linkerFlags)) {
      link.parts.insert(link.parts.begin(), ShellCommand::Part::literal(flag));
    }
    return link(object, script, out);
  }

private:
  ShellCommand withLinkerFlags(ShellCommand command) const {
    for (const std::string &flag : linkerFlags) {
      command.arg("-Wl," + flag);
    }
    return command;
  }

  std::optional<ShellCommand>
  expand(std::array<const ItemBase *, 3> sources) const {
    std::string clang = ShellCommand::resolveTool(driver.tool);
    if (clang.empty()) {
      return std::nullopt;
    }
    std::string objectPath = sources[1]->asFile();
    std::string scriptPath = sources[2]->asFile();
    // The driver checks that inputs exist, not outputs.
    llvm::StringLiteral outputPath = "aiecc-expanded-link-output";
    std::vector<std::string> cmd{clang, "-###"};
    if (mlir::failed(driver.appendArgs(cmd, sources, outputPath, ""))) {
      return std::nullopt;
    }
    // This link's own paths stand as placeholders in the cache, in the key's
    // arguments and in the stored command.
    auto generic = [&](llvm::StringRef token) -> llvm::StringRef {
      if (token == objectPath)
        return objectPlaceholder;
      if (token == scriptPath)
        return scriptPlaceholder;
      return token;
    };
    std::vector<std::string> genericCmd;
    for (std::string arg : cmd) {
      for (const auto &[path, placeholder] :
           {std::pair{objectPath, objectPlaceholder},
            std::pair{scriptPath, scriptPlaceholder}}) {
        for (size_t at = arg.find(path); at != std::string::npos;
             at = arg.find(path, at + placeholder.size()))
          arg.replace(at, path.size(), placeholder.str());
      }
      genericCmd.push_back(std::move(arg));
    }
    std::string cacheFile = cachePath(expansions->cacheDir, clang, genericCmd);
    if (std::optional<ShellCommand> link =
            cachedExpansion(cacheFile, objectPath, scriptPath, outputPath))
      return link;
    if (ShellCommand::verbose) {
      std::lock_guard<std::mutex> lock(logMutex());
      llvm::outs() << "aiecc: exec:";
      for (const auto &a : cmd) {
        llvm::outs() << ' ' << a;
      }
      llvm::outs() << '\n';
    }
    llvm::SmallString<128> logPath;
    int logFd;
    if (llvm::sys::fs::createTemporaryFile("aiecc-link", "log", logFd,
                                           logPath)) {
      return std::nullopt;
    }
    llvm::sys::Process::SafelyCloseFileDescriptor(logFd);
    llvm::SmallVector<llvm::StringRef> argv(cmd.begin(), cmd.end());
    std::array<std::optional<llvm::StringRef>, 3> redirects = {
        std::nullopt, llvm::StringRef(logPath), llvm::StringRef(logPath)};
    int rc = llvm::sys::ExecuteAndWait(clang, argv, std::nullopt, redirects);
    auto log = llvm::MemoryBuffer::getFile(logPath);
    llvm::sys::fs::remove(logPath);
    if (rc != 0 || !log) {
      return std::nullopt;
    }
    // The last job line is the linker's, each argument quoted and escaped.
    llvm::StringRef job;
    for (llvm::StringRef line : llvm::split((*log)->getBuffer(), '\n')) {
      if (line.starts_with(" \"")) {
        job = line;
      }
    }
    llvm::BumpPtrAllocator alloc;
    llvm::StringSaver saver(alloc);
    llvm::SmallVector<const char *> tokens;
    llvm::cl::TokenizeGNUCommandLine(job, saver, tokens);
    std::optional<ShellCommand> link =
        fromTokens(llvm::to_vector_of<llvm::StringRef>(tokens), objectPath,
                   scriptPath, outputPath);
    // The driver names each config file it loaded; one from outside its own
    // directory is not in the key.
    bool configsKeyed = true;
    for (llvm::StringRef line : llvm::split((*log)->getBuffer(), '\n')) {
      if (line.consume_front("Configuration file: ") &&
          llvm::sys::path::parent_path(line.trim()) != realDirectory(clang))
        configsKeyed = false;
    }
    if (link && configsKeyed && !cacheFile.empty()) {
      std::string text;
      for (llvm::StringRef token : tokens)
        text += (generic(token) + "\n").str();
      storeExpansion(cacheFile, text);
    }
    return link;
  }

  static constexpr llvm::StringLiteral objectPlaceholder = "<aiecc-object>";
  static constexpr llvm::StringLiteral scriptPlaceholder = "<aiecc-script>";

  // The linker command in `tokens`, the driver's last job, with the object,
  // the script and the output in their places.
  static std::optional<ShellCommand>
  fromTokens(llvm::ArrayRef<llvm::StringRef> tokens, llvm::StringRef objectPath,
             llvm::StringRef scriptPath, llvm::StringRef outputPath) {
    if (tokens.empty()) {
      return std::nullopt;
    }
    ShellCommand link{tokens.front().str()};
    unsigned inputs = 0, outputs = 0;
    for (llvm::StringRef token : tokens.drop_front()) {
      if (inputs == 0 && token == objectPath) {
        link.input();
        ++inputs;
      } else if (inputs == 1 && token == scriptPath) {
        link.input();
        ++inputs;
      } else if (token == outputPath) {
        link.output();
        ++outputs;
      } else {
        link.arg(token.str());
      }
    }
    if (inputs != 2 || outputs != 1) {
      return std::nullopt;
    }
    return link;
  }

  // The directory of `path` with symlinks resolved: the driver looks for its
  // config files beside its real executable.
  static std::string realDirectory(llvm::StringRef path) {
    llvm::SmallString<256> real;
    if (llvm::sys::fs::real_path(path, real))
      real = path;
    return llvm::sys::path::parent_path(real).str();
  }

  // Where the expansion of `cmd` is kept, or nothing without a cache
  // directory.
  static std::string cachePath(llvm::StringRef cacheDir, llvm::StringRef clang,
                               llvm::ArrayRef<std::string> cmd) {
    if (cacheDir.empty()) {
      return "";
    }
    llvm::SmallString<256> dir(cacheDir);
    llvm::SHA256 hash;
    addHashField(hash, "aiecc-link-expansion-v1");
    addToolIdentity(hash, clang);
    for (const std::string &arg : cmd) {
      addHashField(hash, arg);
    }
    // What else the driver reads: the environment it consults for a link, and
    // the config files it looks for beside itself (Driver.cpp's
    // loadDefaultConfigFiles). A config file found elsewhere is not cached.
    for (const char *var :
         {"CLANG_NO_DEFAULT_CONFIG", "LIBRARY_PATH", "COMPILER_PATH"}) {
      std::optional<std::string> value = llvm::sys::Process::GetEnv(var);
      addHashField(hash, value ? "=" + *value : "unset");
    }
    llvm::StringRef triple;
    for (llvm::StringRef arg : cmd) {
      if (arg.starts_with("--target="))
        triple = arg.drop_front(strlen("--target="));
    }
    std::string driverDir = realDirectory(clang);
    for (const std::string &name :
         {std::string("clang.cfg"), (triple + ".cfg").str(),
          (triple + "-clang.cfg").str()}) {
      llvm::SmallString<256> config(driverDir);
      llvm::sys::path::append(config, name);
      addToolIdentity(hash, config);
    }
    llvm::sys::path::append(dir, "link-expansion-" +
                                     llvm::toHex(hash.final(),
                                                 /*LowerCase=*/true));
    return std::string(dir);
  }

  std::optional<ShellCommand>
  cachedExpansion(llvm::StringRef cacheFile, llvm::StringRef objectPath,
                  llvm::StringRef scriptPath,
                  llvm::StringRef outputPath) const {
    if (cacheFile.empty()) {
      return std::nullopt;
    }
    auto text = llvm::MemoryBuffer::getFile(cacheFile);
    if (!text) {
      return std::nullopt;
    }
    llvm::SmallVector<llvm::StringRef> tokens;
    (*text)->getBuffer().split(tokens, '\n', -1, /*KeepEmpty=*/false);
    for (llvm::StringRef &token : tokens) {
      if (token == objectPlaceholder)
        token = objectPath;
      else if (token == scriptPlaceholder)
        token = scriptPath;
    }
    // Skip an entry whose linker has since gone.
    if (tokens.empty() || !llvm::sys::fs::can_execute(tokens.front())) {
      return std::nullopt;
    }
    std::optional<ShellCommand> link =
        fromTokens(tokens, objectPath, scriptPath, outputPath);
    if (link && ShellCommand::verbose) {
      std::lock_guard<std::mutex> lock(logMutex());
      llvm::outs() << "aiecc: linker command from " << cacheFile << "\n";
    }
    return link;
  }

  // Written beside its place and renamed there, so a reader never sees part
  // of it. A cache that cannot be written is only slower.
  static void storeExpansion(llvm::StringRef cacheFile, llvm::StringRef text) {
    if (llvm::sys::fs::create_directories(
            llvm::sys::path::parent_path(cacheFile))) {
      return;
    }
    llvm::SmallString<256> tmp;
    int fd;
    if (llvm::sys::fs::createUniqueFile(cacheFile + ".%%%%%%.tmp", fd, tmp)) {
      return;
    }
    {
      llvm::raw_fd_ostream os(fd, /*shouldClose=*/true);
      os << text;
      // Close first: the buffered write may only fail here.
      os.close();
      if (os.has_error()) {
        os.clear_error();
        llvm::sys::fs::remove(tmp);
        return;
      }
    }
    if (llvm::sys::fs::rename(tmp, cacheFile)) {
      llvm::sys::fs::remove(tmp);
    }
  }
};

} // namespace xilinx::aiecc

#endif // AIECC_ACTIONS_H
