//===- Utils.h -------------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Domain-agnostic helpers used across aiecc — currently filesystem-path
// mangling. Nothing in here should know about MLIR/AIE types.
//
//===----------------------------------------------------------------------===//

#ifndef AIECC_UTILS_H
#define AIECC_UTILS_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/SHA256.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <system_error>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

namespace xilinx::aiecc {

// Serializes diagnostic/progress writes to the shared stdout/stderr so that
// concurrent worker threads (and the tool-invocation echo) don't interleave
// their lines. Any code that prints a full log line from a worker thread should
// hold this across the write (and flush before releasing).
inline std::mutex &logMutex() {
  static std::mutex m;
  return m;
}

// RAII: while alive (when `enable`), redirect the process's stdout+stderr
// (fd 1 & 2) into a temp file, capturing an in-process tool library's chatter
// instead of letting it leak (and corrupt the single-line --progress display).
// On destruction it restores the fds and loads the captured text into `out`, so
// the caller can choose to replay it -- e.g. only when the library call failed.
// A disabled instance (verbose runs) is a no-op and leaves `out` empty, letting
// the library write straight to the terminal.
//
// It redirects *process-global* fds, so it holds `logMutex()` while they are
// redirected: worker threads running alongside it write their progress and
// failure output under that lock, and would otherwise write into the capture.
class CaptureStdio {
public:
  CaptureStdio(bool enable, std::string &out) : out(out) {
#ifndef _WIN32
    if (!enable)
      return;
    llvm::SmallString<128> path;
    int fd = -1;
    if (llvm::sys::fs::createTemporaryFile("aiecc-lib", "log", fd, path))
      return;
    tmpPath = std::string(path.str());
    log = std::unique_lock<std::mutex>(logMutex());
    std::fflush(stdout);
    std::fflush(stderr);
    savedOut = ::dup(STDOUT_FILENO);
    savedErr = ::dup(STDERR_FILENO);
    ::dup2(fd, STDOUT_FILENO);
    ::dup2(fd, STDERR_FILENO);
    ::close(fd);
#else
    (void)enable;
#endif
  }
  ~CaptureStdio() {
#ifndef _WIN32
    if (savedOut < 0)
      return;
    std::fflush(stdout);
    std::fflush(stderr);
    ::dup2(savedOut, STDOUT_FILENO);
    ::close(savedOut);
    if (savedErr >= 0) {
      ::dup2(savedErr, STDERR_FILENO);
      ::close(savedErr);
    }
    if (auto buf = llvm::MemoryBuffer::getFile(tmpPath))
      out = (*buf)->getBuffer().str();
    llvm::sys::fs::remove(tmpPath);
#endif
  }
  CaptureStdio(const CaptureStdio &) = delete;
  CaptureStdio &operator=(const CaptureStdio &) = delete;

private:
  std::string &out;
  int savedOut = -1, savedErr = -1;
  std::string tmpPath;
  // Released after the destructor body has restored the fds.
  std::unique_lock<std::mutex> log;
};

// Reinterpret a u32 instruction stream as its raw little-endian bytes. Every
// AIE binary translator emits `std::vector<uint32_t>`, but artifacts are
// materialized as bytes, so this conversion is shared by all of them.
inline std::vector<char> wordsToBytes(llvm::ArrayRef<uint32_t> words) {
  const auto *p = reinterpret_cast<const char *>(words.data());
  return std::vector<char>(p, p + words.size() * sizeof(uint32_t));
}

// Absolutize a path against the current working directory.
// Cache keys: a field hashed so that adjacent fields cannot run together, and
// a tool by its path, modification time and size.
inline void addHashField(llvm::SHA256 &hash, llvm::StringRef field) {
  hash.update(std::to_string(field.size()));
  hash.update(":");
  hash.update(field);
}

inline void addToolIdentity(llvm::SHA256 &hash, llvm::StringRef path) {
  addHashField(hash, path);
  llvm::sys::fs::file_status status;
  if (path.empty() || llvm::sys::fs::status(path, status)) {
    addHashField(hash, "missing");
    return;
  }
  addHashField(
      hash, std::to_string(
                status.getLastModificationTime().time_since_epoch().count()));
  addHashField(hash, std::to_string(status.getSize()));
}

inline std::string absolutePath(llvm::StringRef p) {
  llvm::SmallString<256> abs(p);
  llvm::sys::fs::make_absolute(abs);
  return std::string(abs);
}

// Recursively copy the contents of directory `src` into `dst` (creating `dst`).
// Used as the cross-device fallback for publishDirectory and to snapshot a
// directory artifact into a checkpoint.
inline std::error_code copyDirectoryRecursively(llvm::StringRef src,
                                                llvm::StringRef dst) {
  if (std::error_code ec = llvm::sys::fs::create_directories(dst))
    return ec;
  std::error_code ec;
  for (llvm::sys::fs::recursive_directory_iterator it(src, ec), end;
       it != end && !ec; it.increment(ec)) {
    llvm::StringRef rel = llvm::StringRef(it->path()).substr(src.size());
    while (rel.starts_with("/"))
      rel = rel.drop_front();
    llvm::SmallString<256> target(dst);
    llvm::sys::path::append(target, rel);
    if (llvm::sys::fs::is_directory(it->path())) {
      if ((ec = llvm::sys::fs::create_directories(target)))
        break;
    } else if ((ec = llvm::sys::fs::copy_file(it->path(), target))) {
      break;
    }
  }
  return ec;
}

// Resolve a (possibly relative) path against, in order: cwd, workDir, and the
// directory containing inputFile. The first candidate that exists wins; if
// none exist, the inputFile-relative path is returned as a best-effort guess.
// Absolute inputs pass through unchanged.
inline std::string resolveExternalPath(llvm::StringRef rel,
                                       llvm::StringRef inputFile,
                                       llvm::StringRef workDir) {
  if (llvm::sys::path::is_absolute(rel))
    return rel.str();

  llvm::SmallString<256> cwd;
  llvm::sys::fs::current_path(cwd);
  llvm::sys::path::append(cwd, rel);
  if (llvm::sys::fs::exists(cwd))
    return std::string(cwd);

  if (!workDir.empty()) {
    llvm::SmallString<256> w(workDir);
    llvm::sys::path::append(w, rel);
    if (llvm::sys::fs::exists(w))
      return std::string(w);
  }

  if (!inputFile.empty()) {
    llvm::SmallString<256> inDir = llvm::sys::path::parent_path(inputFile);
    if (inDir.empty())
      llvm::sys::fs::current_path(inDir);
    llvm::sys::path::append(inDir, rel);
    llvm::sys::path::remove_dots(inDir, /*remove_dot_dot=*/true);
    return std::string(inDir);
  }
  return rel.str();
}

// Extract the object-file paths referenced by a BCF's `_include _file <path>`
// directives. The chess linker needs these objects passed on its command line
// (the BCF directive alone does not pull them into the link), so the xbridge
// link step resolves and forwards each one.
inline std::vector<std::string> parseBcfIncludeFiles(llvm::StringRef bcf) {
  std::vector<std::string> files;
  llvm::SmallVector<llvm::StringRef> lines;
  bcf.split(lines, '\n');
  for (llvm::StringRef line : lines) {
    line = line.trim();
    if (line.consume_front("_include _file ")) {
      llvm::StringRef path = line.trim();
      if (!path.empty())
        files.push_back(path.str());
    }
  }
  return files;
}

// Discover the aietools (Vitis AIE / Chess) install directory. Search order:
//   1. an explicit override (e.g. the --aietools flag),
//   2. the $AIETOOLS_ROOT environment variable,
//   3. derive it from `xchesscc` on PATH — it lives at <aietools>/bin/xchesscc
//      or <aietools>/bin/unwrapped/lnx64.o/xchesscc.
// Returns "" if none of these resolve to a directory.
inline std::string discoverAietoolsDir(llvm::StringRef overrideDir = "") {
  if (!overrideDir.empty() && llvm::sys::fs::is_directory(overrideDir))
    return overrideDir.str();
  if (const char *env = std::getenv("AIETOOLS_ROOT"))
    if (llvm::sys::fs::is_directory(env))
      return std::string(env);
  auto xchesscc = llvm::sys::findProgramByName("xchesscc");
  if (xchesscc) {
    llvm::StringRef binDir = llvm::sys::path::parent_path(*xchesscc);
    // Unwrap <aietools>/bin/unwrapped/lnx64.o/xchesscc back to <aietools>/bin.
    if (llvm::sys::path::filename(binDir) == "lnx64.o")
      binDir = llvm::sys::path::parent_path(
          llvm::sys::path::parent_path(binDir)); // up from lnx64.o/unwrapped
    return std::string(llvm::sys::path::parent_path(binDir)); // up from bin
  }
  return "";
}

// Install prefix of the running executable (parent of bin/), used to locate
// aie_runtime_lib. Falls back to a sibling install/ dir, then
// $MLIR_AIE_INSTALL_DIR, then the computed prefix.
inline std::string getInstallDir() {
  std::string mainExe = llvm::sys::fs::getMainExecutable(
      nullptr, reinterpret_cast<void *>(&getInstallDir));
  llvm::SmallString<256> prefix(
      llvm::sys::path::parent_path(llvm::sys::path::parent_path(mainExe)));
  auto hasRuntimeLib = [](llvm::StringRef dir) {
    llvm::SmallString<256> p(dir);
    llvm::sys::path::append(p, "aie_runtime_lib");
    return llvm::sys::fs::is_directory(p);
  };
  if (hasRuntimeLib(prefix))
    return std::string(prefix);
  llvm::SmallString<256> sibling(llvm::sys::path::parent_path(prefix));
  llvm::sys::path::append(sibling, "install");
  if (hasRuntimeLib(sibling))
    return std::string(sibling);
  if (const char *env = std::getenv("MLIR_AIE_INSTALL_DIR"))
    if (llvm::sys::fs::is_directory(env))
      return std::string(env);
  return std::string(prefix);
}

} // namespace xilinx::aiecc

#endif // AIECC_UTILS_H
