//===- TileLink.cpp ---------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "TileLink.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Object/ELF.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

#include <cstring>
#include <iterator>

using namespace xilinx::aiecc;
using namespace llvm::object;

namespace {

struct FieldPatch {
  uint8_t bytes, hi, lo, pos;
};

struct RelocEncoding {
  uint8_t arch; // e_flags & 7
  uint16_t type;
  bool isSigned;
  uint8_t bits;
  FieldPatch patches[2];
};

const RelocEncoding encodings[] = {
#include "AIERelocations.inc"
};

const RelocEncoding *findEncoding(unsigned arch, unsigned type) {
  for (const RelocEncoding &e : encodings)
    if (e.arch == arch && e.type == type)
      return &e;
  return nullptr;
}

// lld's checkUInt/checkInt on the 64-bit value it relocates with.
bool fits(const RelocEncoding &e, uint64_t value) {
  if (e.bits >= 64)
    return true;
  if (!e.isSigned)
    return (value >> e.bits) == 0;
  int64_t v = static_cast<int64_t>(value);
  int64_t bound = int64_t(1) << (e.bits - 1);
  return v >= -bound && v < bound;
}

// lld's patchNBytes: the field `value[hi..lo]` replaces the bits of the
// little-endian `bytes`-byte word at `loc` whose most significant bit is
// `pos` bits from the word's top.
void patchField(uint8_t *loc, const FieldPatch &p, uint64_t value) {
  unsigned bitSize = p.bytes * 8;
  unsigned width = p.hi - p.lo + 1;
  unsigned shift = bitSize - p.pos - width;
  llvm::APInt image(bitSize, 0);
  for (unsigned i = 0; i < p.bytes; ++i)
    image.insertBits(loc[i], i * 8, 8);
  llvm::APInt field = llvm::APInt(64, value >> p.lo).zextOrTrunc(width);
  image.insertBits(field, shift);
  for (unsigned i = 0; i < p.bytes; ++i)
    loc[i] = image.extractBitsAsZExtValue(8, i * 8);
}

llvm::Error fail(const llvm::Twine &message) {
  return llvm::createStringError(llvm::inconvertibleErrorCode(), message);
}

} // namespace

LdScriptShape xilinx::aiecc::shapeLdScript(llvm::StringRef script) {
  LdScriptShape result;
  llvm::SmallVector<llvm::StringRef> lines;
  script.split(lines, '\n');
  // The script's lines, with the address of a `. = 0x...;` that only places
  // the symbol on the next line left out.
  std::vector<std::string> out;
  auto hexAddress = [](llvm::StringRef text, uint64_t &value) {
    return text.consume_front("0x") && !text.getAsInteger(16, value);
  };
  for (size_t i = 0; i < lines.size(); ++i) {
    llvm::StringRef line = lines[i];
    llvm::StringRef trimmed = line.trim();
    // `name = .;` after `. = 0x...;`: a buffer or the stack, placed.
    if (trimmed.consume_back(" = .;") && !trimmed.contains(' ') &&
        !out.empty()) {
      llvm::StringRef prev = llvm::StringRef(out.back()).trim();
      uint64_t address;
      if (prev.consume_front(". = ") && prev.consume_back(";") &&
          hexAddress(prev, address)) {
        result.symbols.push_back({trimmed.str(), address});
        out.back() = ". = @A;";
        out.push_back("@S = .;");
        continue;
      }
    }
    trimmed = line.trim();
    // `name = 0x...;`: a buffer at its memory's base in a probe.
    if (auto [name, rest] = trimmed.split(" = 0x");
        !rest.empty() && name != "." && !name.contains(' ') &&
        rest.consume_back(";")) {
      uint64_t address;
      if (!rest.getAsInteger(16, address)) {
        result.symbols.push_back({name.str(), address});
        out.push_back("@S = @A;");
        continue;
      }
    }
    // `PROVIDE(main = name);`: the core's own function.
    if (trimmed.consume_front("PROVIDE(main = ") &&
        trimmed.consume_back(");")) {
      result.symbols.push_back({trimmed.str(), std::nullopt});
      out.push_back("PROVIDE(main = @S);");
      continue;
    }
    out.push_back(line.str());
  }
  result.shape = llvm::join(out, "\n");
  return result;
}

std::optional<ScriptMatch> xilinx::aiecc::matchLdScripts(
    const LdScriptShape &from, llvm::ArrayRef<std::string> fromNames,
    const LdScriptShape &to, llvm::ArrayRef<std::string> toNames) {
  if (from.shape != to.shape || from.symbols.size() != to.symbols.size() ||
      fromNames.size() != toNames.size())
    return std::nullopt;
  ScriptMatch match;
  // Every name pairs with one name, itself included.
  llvm::StringMap<std::string> pairs;
  auto rename = [&](const std::string &a, const std::string &b) {
    auto [it, inserted] = pairs.try_emplace(a, b);
    return inserted || it->second == b;
  };
  for (auto [a, b] : llvm::zip(from.symbols, to.symbols)) {
    if (!rename(a.name, b.name))
      return std::nullopt;
    if (a.address != b.address) {
      if (!b.address)
        return std::nullopt;
      auto [it, inserted] = match.addresses.try_emplace(a.name, *b.address);
      if (!inserted && it->second != *b.address)
        return std::nullopt;
    }
  }
  for (auto [a, b] : llvm::zip(fromNames, toNames))
    if (!rename(a, b))
      return std::nullopt;
  for (const auto &pair : pairs)
    if (pair.getKey() != pair.getValue())
      match.renames[pair.getKey()] = pair.getValue();
  return match;
}

namespace {

// An Elf32_Sym: st_name at 0, st_value at 4, 16 bytes in all.
constexpr unsigned symSize = 16, symName = 0, symValue = 4;

struct SectionHeader {
  uint32_t name, type, flags, addr, offset, size, link, info, addralign,
      entsize;
};

// `bytes` with the symbol names in `names` (index -> name) written to a new
// string table, laid out the way lld lays out the sections that follow it.
std::optional<std::vector<uint8_t>>
withStringTable(const std::vector<uint8_t> &bytes,
                std::vector<SectionHeader> sections, unsigned symtab,
                const std::vector<std::string> &names) {
  using namespace llvm::support::endian;
  SectionHeader &strtab = sections[sections[symtab].link];
  // lld adds every name in symbol order, without merging equal ones, and
  // gives an empty name the table's leading empty string.
  std::vector<uint8_t> table{0};
  std::vector<uint32_t> nameOffsets;
  for (const std::string &name : names) {
    if (name.empty()) {
      nameOffsets.push_back(0);
      continue;
    }
    nameOffsets.push_back(table.size());
    table.insert(table.end(), name.begin(), name.end());
    table.push_back(0);
  }
  // Every section after the string table must be one this can move: not
  // loaded, and not below the string table in any segment.
  uint32_t start = strtab.offset;
  std::vector<unsigned> after;
  for (unsigned i = 0; i < sections.size(); ++i)
    if (&sections[i] != &strtab && sections[i].offset >= start &&
        sections[i].type != llvm::ELF::SHT_NULL) {
      if (sections[i].flags & llvm::ELF::SHF_ALLOC)
        return std::nullopt;
      after.push_back(i);
    }
  llvm::stable_sort(after, [&](unsigned a, unsigned b) {
    return sections[a].offset < sections[b].offset;
  });
  std::vector<uint8_t> out(bytes.begin(), bytes.begin() + start);
  const SectionHeader &syms = sections[symtab];
  for (size_t i = 0; i < nameOffsets.size(); ++i)
    write32le(out.data() + syms.offset + i * symSize + symName, nameOffsets[i]);
  out.insert(out.end(), table.begin(), table.end());
  strtab.size = table.size();
  for (unsigned i : after) {
    SectionHeader &section = sections[i];
    size_t at = llvm::alignTo(out.size(), std::max(1u, section.addralign));
    out.resize(at, 0);
    if (section.type != llvm::ELF::SHT_NOBITS) {
      if (section.offset + section.size > bytes.size())
        return std::nullopt;
      out.insert(out.end(), bytes.begin() + section.offset,
                 bytes.begin() + section.offset + section.size);
    }
    section.offset = at;
  }
  out.resize(llvm::alignTo(out.size(), 4), 0);
  write32le(out.data() + 0x20, out.size());
  for (const SectionHeader &section : sections)
    for (uint32_t field :
         {section.name, section.type, section.flags, section.addr,
          section.offset, section.size, section.link, section.info,
          section.addralign, section.entsize}) {
      out.resize(out.size() + 4);
      write32le(out.data() + out.size() - 4, field);
    }
  return out;
}

// `bytes`, an ELF lld linked, with the symbols in `renames` renamed.
llvm::Expected<std::vector<uint8_t>>
renameSymbols(const std::vector<uint8_t> &bytes,
              const llvm::StringMap<std::string> &renames) {
  using namespace llvm::support::endian;
  if (bytes.size() < 0x34)
    return fail("not an ELF");
  uint32_t shoff = read32le(bytes.data() + 0x20);
  uint16_t shentsize = read16le(bytes.data() + 0x2E);
  uint16_t shnum = read16le(bytes.data() + 0x30);
  if (shentsize != sizeof(SectionHeader) ||
      shoff + uint64_t(shnum) * shentsize != bytes.size())
    return fail("section headers are not where lld puts them");
  std::vector<SectionHeader> sections(shnum);
  std::memcpy(sections.data(), bytes.data() + shoff, shnum * shentsize);
  std::optional<unsigned> symtab;
  for (unsigned i = 0; i < shnum; ++i)
    if (sections[i].type == llvm::ELF::SHT_SYMTAB) {
      if (symtab)
        return fail("more than one symbol table");
      symtab = i;
    }
  if (!symtab || sections[*symtab].link >= shnum)
    return fail("no symbol table");
  const SectionHeader &syms = sections[*symtab];
  const SectionHeader &strtab = sections[syms.link];
  if (strtab.offset + uint64_t(strtab.size) > bytes.size() ||
      syms.offset + uint64_t(syms.size) > strtab.offset)
    return fail("the symbol table does not precede its names");
  llvm::StringRef table(reinterpret_cast<const char *>(bytes.data()) +
                            strtab.offset,
                        strtab.size);
  std::vector<std::string> names, renamed;
  for (uint32_t i = 0; i < syms.size / symSize; ++i) {
    uint32_t at = read32le(bytes.data() + syms.offset + i * symSize + symName);
    if (at >= table.size())
      return fail("symbol name out of the string table");
    std::string name = table.drop_front(at).data();
    auto it = renames.find(name);
    renamed.push_back(it == renames.end() ? name : it->second);
    names.push_back(std::move(name));
  }
  // Writing the names back as they are must give the file lld wrote, or this
  // does not lay the file out as lld does.
  if (withStringTable(bytes, sections, *symtab, names) !=
      std::optional<std::vector<uint8_t>>(bytes))
    return fail("the string table is not laid out as expected");
  auto result = withStringTable(bytes, sections, *symtab, renamed);
  if (!result)
    return fail("the sections after the string table cannot move");
  return std::move(*result);
}

} // namespace

llvm::Error
xilinx::aiecc::checkScriptInputs(llvm::StringRef script,
                                 const llvm::StringMap<std::string> &renames) {
  llvm::StringSet<> names;
  for (const auto &rename : renames) {
    names.insert(rename.getKey());
    names.insert(rename.getValue());
  }
  llvm::SmallVector<llvm::StringRef> lines;
  script.split(lines, '\n');
  for (llvm::StringRef line : lines) {
    llvm::StringRef path = line.trim();
    if (!path.consume_front("INPUT(") || !path.consume_back(")"))
      continue;
    auto buffer = llvm::MemoryBuffer::getFile(path);
    if (!buffer)
      return fail("cannot read '" + path + "'");
    auto file = ELF32LEFile::create((*buffer)->getBuffer());
    if (!file)
      return file.takeError();
    auto sections = file->sections();
    if (!sections)
      return sections.takeError();
    for (const auto &section : *sections) {
      if (section.sh_type != llvm::ELF::SHT_SYMTAB)
        continue;
      auto symbols = file->symbols(&section);
      auto strings = file->getStringTableForSymtab(section);
      if (!symbols || !strings)
        return fail("cannot read the symbol table of '" + path + "'");
      for (const auto &symbol : *symbols) {
        if (symbol.getBinding() == llvm::ELF::STB_LOCAL)
          continue;
        auto name = symbol.getName(*strings);
        if (!name)
          return name.takeError();
        if (names.contains(*name))
          return fail("'" + path + "' refers to '" + *name +
                      "', which the scripts name differently");
      }
    }
  }
  return llvm::Error::success();
}

llvm::Error xilinx::aiecc::relinkCoreElf(
    llvm::StringRef linkedElf, const llvm::StringMap<uint64_t> &addresses,
    const llvm::StringMap<std::string> &renames, llvm::StringRef outPath) {
  auto buffer = llvm::MemoryBuffer::getFile(linkedElf);
  if (!buffer)
    return fail("cannot read '" + linkedElf + "'");
  std::vector<uint8_t> bytes((*buffer)->getBufferStart(),
                             (*buffer)->getBufferEnd());
  auto file = ELF32LEFile::create(llvm::StringRef(
      reinterpret_cast<const char *>(bytes.data()), bytes.size()));
  if (!file)
    return file.takeError();
  auto sections = file->sections();
  if (!sections)
    return sections.takeError();
  unsigned arch = file->getHeader().e_flags & 7;

  // The new address of each moved symbol, by symbol table index.
  llvm::DenseMap<uint32_t, uint64_t> moved;
  for (const auto &section : *sections) {
    if (section.sh_type != llvm::ELF::SHT_SYMTAB)
      continue;
    auto symbols = file->symbols(&section);
    auto names = file->getStringTableForSymtab(section);
    if (!symbols || !names)
      return fail("cannot read the symbol table of '" + linkedElf + "'");
    for (auto [index, symbol] : llvm::enumerate(*symbols)) {
      auto name = symbol.getName(*names);
      if (!name)
        return name.takeError();
      // A local of that name is another symbol, which lld leaves alone.
      if (symbol.getBinding() == llvm::ELF::STB_LOCAL && !name->empty() &&
          (addresses.count(*name) || renames.count(*name)))
        return fail("local symbol '" + *name +
                    "' has the name of a symbol the script places");
      auto it = addresses.find(*name);
      if (it == addresses.end() || it->second == symbol.st_value)
        continue;
      moved[index] = it->second;
      // The symbol's own value, in the table.
      uint64_t at = section.sh_offset + index * symSize + symValue;
      llvm::support::endian::write32le(bytes.data() + at, it->second);
    }
  }

  if (!moved.empty()) {
    if (llvm::none_of(*sections, [](const auto &section) {
          return section.sh_type == llvm::ELF::SHT_RELA;
        }))
      return fail("the ELF keeps no relocations to reapply");
    for (const auto &section : *sections) {
      if (section.sh_type == llvm::ELF::SHT_REL)
        return fail("REL relocations are not reapplied");
      if (section.sh_type != llvm::ELF::SHT_RELA)
        continue;
      auto target = file->getSection(section.sh_info);
      if (!target)
        return target.takeError();
      auto relas = file->relas(section);
      if (!relas)
        return relas.takeError();
      for (const auto &rela : *relas) {
        auto it = moved.find(rela.getSymbol(/*isMips64EL=*/false));
        if (it == moved.end())
          continue;
        unsigned type = rela.getType(/*isMips64EL=*/false);
        const RelocEncoding *encoding = findEncoding(arch, type);
        if (!encoding)
          return fail("relocation type " + llvm::Twine(type) + " for arch " +
                      llvm::Twine(arch) + " is not reapplied");
        uint64_t value = it->second + static_cast<int64_t>(rela.r_addend);
        if (!fits(*encoding, value))
          return fail("relocated value out of range");
        if ((*target)->sh_type == llvm::ELF::SHT_NOBITS)
          return fail("relocation in a section with no contents");
        uint64_t offset = rela.r_offset - (*target)->sh_addr;
        unsigned width = 0;
        for (const FieldPatch &p : encoding->patches)
          width = std::max<unsigned>(width, p.bytes);
        if (offset + width > (*target)->sh_size ||
            (*target)->sh_offset + offset + width > bytes.size())
          return fail("relocation outside its section");
        uint8_t *loc = bytes.data() + (*target)->sh_offset + offset;
        for (const FieldPatch &p : encoding->patches)
          if (p.bytes)
            patchField(loc, p, value);
      }
    }
  }

  std::vector<uint8_t> result;
  if (renames.empty()) {
    result = std::move(bytes);
  } else {
    auto renamed = renameSymbols(bytes, renames);
    if (!renamed)
      return renamed.takeError();
    result = std::move(*renamed);
  }
  std::error_code ec;
  llvm::raw_fd_ostream os(outPath, ec);
  if (ec)
    return fail("cannot write '" + outPath + "': " + ec.message());
  os.write(reinterpret_cast<const char *>(result.data()), result.size());
  return llvm::Error::success();
}
