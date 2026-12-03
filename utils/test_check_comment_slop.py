#!/usr/bin/env python3

# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Tests for utils/check_comment_slop.py."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import check_comment_slop as slop  # noqa: E402


def diff(*hunks):
    """Build a unified diff (-U0) from (path, start_line, lines) triples."""
    out = []
    for path, start, lines in hunks:
        out.append(f"--- a/{path}")
        out.append(f"+++ b/{path}")
        out.append(f"@@ -{start},0 +{start},{len(lines)} @@")
        out += [f"+{line}" for line in lines]
    return "\n".join(out)


class CollectTests(unittest.TestCase):
    def test_contiguous_comment_lines_form_one_block(self):
        blocks, code = slop.collect(
            diff(("a.cpp", 10, ["// one", "// two", "int x = 1;"]))
        )
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].lines, ["one", "two"])
        self.assertEqual(code, 1)

    def test_tool_directives_are_not_blocks(self):
        directive = "// NOLINTNEXTLINE(bugprone-unchecked-optional-access)"
        blocks, code = slop.collect(
            diff(*[(f"{n}.cpp", 1, [directive, "use(*x);"]) for n in "abcde"])
        )
        self.assertEqual(blocks, [])
        self.assertEqual(code, 5)

    def test_lit_and_filecheck_lines_are_not_blocks(self):
        checks = [f"# CHECK-NEXT: line {i}" for i in range(20)]
        checks += ["# RUN: %python %s | FileCheck %s", "# WIDE-DAG: aie.tile(7, 0)"]
        blocks, _ = slop.collect(diff(("test/python/t.py", 1, checks)))
        self.assertEqual(blocks, [])
        # Prose between check lines is still a comment, and still counted.
        blocks, _ = slop.collect(
            diff(("t.py", 1, ["# CHECK: a", "# The filler takes both.", "# CHECK: b"]))
        )
        self.assertEqual([b.lines for b in blocks], [["The filler takes both."]])

    def test_code_between_comments_splits_the_block(self):
        blocks, _ = slop.collect(diff(("a.cpp", 1, ["// one", "int x = 1;", "// two"])))
        self.assertEqual(len(blocks), 2)

    def test_comments_moved_from_another_file_are_not_blocks(self):
        moved = [f"// line {i}" for i in range(20)]
        d = "\n".join(
            [
                "--- a/old/k.cc",
                "+++ /dev/null",
                f"@@ -1,{len(moved)} +0,0 @@",
                *[f"-{line}" for line in moved],
                diff(("new/k.cc", 1, moved + ["// written here", "int x = 1;"])),
            ]
        )
        blocks, code = slop.collect(d)
        self.assertEqual([b.lines for b in blocks], [["written here"]])
        self.assertEqual(code, 1)

    def test_a_moved_comment_excuses_one_copy_only(self):
        d = "\n".join(
            [
                "--- a/old/k.cc",
                "+++ /dev/null",
                "@@ -1,1 +0,0 @@",
                "-// explanation",
                diff(("new/k.cc", 1, ["// explanation", "int x = 1;"])),
                diff(("new/j.cc", 1, ["// explanation", "int y = 1;"])),
            ]
        )
        blocks, _ = slop.collect(d)
        self.assertEqual(
            [(b.path, b.lines) for b in blocks], [("new/j.cc", ["explanation"])]
        )

    def test_a_moved_block_comment_body_is_not_a_block(self):
        moved = ["/*", "moved prose", "*/"]
        d = "\n".join(
            [
                "--- a/old/k.cc",
                "+++ /dev/null",
                f"@@ -1,{len(moved)} +0,0 @@",
                *[f"-{line}" for line in moved],
                diff(("new/k.cc", 1, moved + ["int x = 1;"])),
            ]
        )
        blocks, _ = slop.collect(d)
        self.assertEqual(blocks, [])

    def test_a_removed_code_line_does_not_excuse_a_comment(self):
        d = "\n".join(
            [
                "--- a/k.py",
                "+++ b/k.py",
                "@@ -1,1 +1,1 @@",
                "-x = 1",
                "+# x = 1",
            ]
        )
        blocks, _ = slop.collect(d)
        self.assertEqual([b.lines for b in blocks], [["x = 1"]])

    def test_non_source_files_are_ignored(self):
        blocks, code = slop.collect(diff(("README.md", 1, ["# heading", "text"])))
        self.assertEqual(blocks, [])
        self.assertEqual(code, 0)

    def test_license_headers_are_not_blocks(self):
        # The first line names its own file, so the three headers differ there
        # and still have to be recognized by what follows.
        def header(name):
            return [
                f"# {name}.py -*- Python -*-",
                "#",
                "# Copyright (C) 2026 Advanced Micro Devices, Inc.",
                # REUSE-IgnoreStart
                "# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception",
                # REUSE-IgnoreEnd
            ]

        blocks, code = slop.collect(
            diff(*[(f"{n}.py", 1, header(n) + ["x = 1"]) for n in "abc"])
        )
        self.assertEqual(blocks, [])
        self.assertEqual(code, 3)

    def test_llvm_style_cpp_headers_are_not_blocks(self):
        # The banner's opening line names its own file, so the three headers
        # differ there and still have to be recognized by what follows.
        def header(name):
            return [
                f"//===- {name}.cc ------------------------------*- C++ -*-===//",
                "//",
                "// Copyright (C) 2026 Advanced Micro Devices, Inc.",
                # REUSE-IgnoreStart
                "// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception",
                # REUSE-IgnoreEnd
                "//",
                "//===----------------------------------------------------------------------===//",
            ]

        blocks, code = slop.collect(
            diff(*[(f"{n}.cc", 1, header(n) + ["int x = 1;"]) for n in "abc"])
        )
        self.assertEqual(blocks, [])
        self.assertEqual(code, 3)

    def test_explanation_adjacent_to_header_is_still_a_block(self):
        # No blank line between the SPDX line and the explanation that
        # follows it, so both are one contiguous comment run; only the
        # header lines should be exempt, not the explanation riding along.
        blocks, _ = slop.collect(
            diff(
                (
                    "a.py",
                    1,
                    [
                        "# Copyright (C) 2026 Advanced Micro Devices, Inc.",
                        # REUSE-IgnoreStart
                        "# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception",
                        # REUSE-IgnoreEnd
                        "# This kernel assumes the caller already validated shapes.",
                        "x = 1",
                    ],
                )
            )
        )
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].line, 3)
        self.assertEqual(
            blocks[0].lines,
            ["This kernel assumes the caller already validated shapes."],
        )

    def test_unrelated_mention_of_copyright_is_not_a_header(self):
        for suffix, marker in (("py", "#"), ("cc", "//")):
            for text in (
                "See the copyright notice in LICENSE.txt for the full text.",
                "The Copyright holder is recorded in the generated metadata.",
                "Preserve the SPDX-License-"
                + "Identifier: field when copying headers.",
            ):
                with self.subTest(suffix=suffix, text=text):
                    blocks, code = slop.collect(
                        diff((f"a.{suffix}", 1, [f"{marker} {text}", "x = 1"]))
                    )
                    self.assertEqual(len(blocks), 1)
                    self.assertEqual(blocks[0].lines, [text])
                    self.assertEqual(code, 1)


class TermTests(unittest.TestCase):
    def test_identifiers_are_split_into_words(self):
        block = slop.Block("a.cpp", 1, ["has_enforce_eager and VLLMServer::load"])
        self.assertIn("enforce", block.terms)
        self.assertIn("server", block.terms)

    def test_short_words_and_stopwords_are_dropped(self):
        block = slop.Block("a.cpp", 1, ["the cat sat on that mat"])
        self.assertEqual(block.terms, set())


class DuplicateTests(unittest.TestCase):
    def _blocks(self, *texts, path="a.cpp"):
        return [slop.Block(path, i * 10, [t]) for i, t in enumerate(texts)]

    def test_reworded_explanations_at_three_sites_are_flagged(self):
        # The real failure: the same concept, differently worded at each site.
        blocks = self._blocks(
            "enforce eager is stripped from args because load re-emits it from policy",
            "enforce eager is a managed intent, not passthrough: load re-emits policy",
            "policy re-emits enforce eager, so args must strip the managed intent",
        )
        found = slop.find_duplicates(blocks)
        self.assertEqual(len(found), 1)
        self.assertEqual(len(found[0][0]), 3)

    def test_two_sites_are_not_flagged(self):
        # Contract at the declaration + reason at the implementation is idiomatic.
        blocks = self._blocks(
            "enforce eager is stripped from args because load re-emits from policy",
            "enforce eager stripped here since load re-emits it from the policy",
        )
        self.assertEqual(slop.find_duplicates(blocks), [])

    def test_unrelated_blocks_are_not_grouped(self):
        blocks = self._blocks(
            "enforce eager stripped because load re-emits from launch policy",
            "speculative config is structured json that cannot ride the args string",
            "gfx covers every cdna generation plus vega, all discrete hbm parts",
        )
        self.assertEqual(slop.find_duplicates(blocks), [])

    def test_a_pointer_comment_is_not_a_duplicate(self):
        # "see X" is a cross-reference, which is what a cut should leave behind.
        blocks = self._blocks(
            "enforce eager is stripped from args because load re-emits from policy",
            "enforce eager is a managed intent, not passthrough: load re-emits policy",
            "enforce eager is absent here; see resolve_vllm_args, which manages policy",
        )
        self.assertEqual(slop.find_duplicates(blocks), [])

    def test_license_banners_are_not_duplicates(self):
        # Every new file repeats the mandatory SPDX/copyright header verbatim.
        # The SPDX token is assembled from fragments so reuse-lint does not read
        # this test's own string as a (malformed) license identifier.
        banner = (
            "Copyright (C) 2026 Advanced Micro Devices, Inc. "
            + "SPDX-License-"
            + "Identifier: Apache-2.0 WITH LLVM-exception"
        )
        blocks = self._blocks(banner, banner, banner)
        self.assertEqual(slop.find_duplicates(blocks), [])

    def test_license_adjacent_explanations_are_checked_without_boilerplate(self):
        for suffix, marker in (("py", "#"), ("cc", "//")):
            for explanations, expected_groups in (
                (["Kernel buffers require aligned contiguous storage."] * 3, 1),
                (["Apples ripen.", "Bananas soften.", "Cherries darken."], 0),
            ):
                with self.subTest(suffix=suffix, explanations=explanations):
                    blocks, _ = slop.collect(
                        diff(
                            *[
                                (
                                    f"{i}.{suffix}",
                                    1,
                                    [
                                        f"{marker} Copyright (C) 2026 Advanced Micro Devices, Inc.",
                                        # REUSE-IgnoreStart
                                        f"{marker} SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception",
                                        # REUSE-IgnoreEnd
                                        f"{marker} {text}",
                                    ],
                                )
                                for i, text in enumerate(explanations)
                            ]
                        )
                    )
                    self.assertEqual([b.line for b in blocks], [3, 3, 3])
                    self.assertEqual(len(slop.find_duplicates(blocks)), expected_groups)

    def test_test_files_may_restate_the_invariant(self):
        blocks = self._blocks(
            "enforce eager is stripped from args because load re-emits from policy",
            "enforce eager is a managed intent, not passthrough: load re-emits policy",
        ) + self._blocks(
            "enforce eager must survive the resolver: load re-emits it from policy",
            path="test/cpp/test_thing.cpp",
        )
        self.assertEqual(slop.find_duplicates(blocks), [])

    def test_unrelated_blocks_never_chain_together(self):
        # A joins B and B joins C must not put A and C in one group when A and C
        # share nothing; that reports a "duplicate" with no common terms at all.
        # The bridge has to clear the threshold against B (4 terms) while sharing
        # nothing with A, or the chain never forms and the test proves nothing.
        blocks = self._blocks(
            "apple banana cherry delta eagle",
            "apple banana cherry delta flamingo gorilla hyena iguana",
            "flamingo gorilla hyena iguana jackfruit kangaroo leopard mongoose",
        )
        self.assertEqual(
            blocks[0].terms & blocks[1].terms, {"apple", "banana", "cherry", "delta"}
        )
        self.assertEqual(
            blocks[1].terms & blocks[2].terms,
            {"flamingo", "gorilla", "hyena", "iguana"},
        )
        self.assertEqual(blocks[0].terms & blocks[2].terms, set())
        self.assertEqual(slop.find_duplicates(blocks), [])


class CommentClassificationTests(unittest.TestCase):
    def test_preprocessor_directives_are_code_not_comments(self):
        # An alphabetised #include block is the most routine C++ diff there is. Read
        # as prose it becomes a "repeated explanation" the moment three files add one.
        self.assertFalse(slop.is_comment_line("a.cpp", "#include <lemon/router.h>"))
        self.assertFalse(slop.is_comment_line("a.cpp", "#define LEMON_MAX 4"))

    def test_hash_is_still_a_comment_in_python(self):
        self.assertTrue(slop.is_comment_line("a.py", "# why this is not obvious"))

    def test_block_comment_delimiters_are_comments(self):
        self.assertTrue(slop.is_comment_line("a.cpp", " */"))
        self.assertTrue(slop.is_comment_line("a.cpp", " * continued"))

    def test_leading_star_dereference_is_code(self):
        self.assertFalse(slop.is_comment_line("a.cpp", "    *result = compute();"))

    def test_a_block_comment_body_need_not_start_its_lines_with_a_star(self):
        blocks, code = slop.collect(
            diff(
                (
                    "a.cpp",
                    1,
                    [
                        "/* This is a long comment",
                        "   that continues without stars",
                        "   on each line",
                        "*/",
                    ],
                )
            )
        )
        self.assertEqual(len(blocks), 1)
        self.assertEqual(len(blocks[0].lines), 4)
        self.assertEqual(code, 0)

    def test_a_block_comment_closing_hands_the_next_line_back_to_code(self):
        blocks, code = slop.collect(
            diff(("a.cpp", 1, ["/* why", "   because", "*/", "int x = 1;"]))
        )
        self.assertEqual(len(blocks), 1)
        self.assertEqual(code, 1)

    def test_a_slashslash_comment_mentioning_a_block_opener_does_not_open_one(self):
        blocks, code = slop.collect(
            diff(("a.cpp", 1, ["// beware of /* in here", "int x = 1;"]))
        )
        self.assertEqual(len(blocks), 1)
        self.assertEqual(code, 1)

    def test_an_inline_block_comment_before_code_is_a_code_line(self):
        # `/* note */ x = 1;` starts with `/*` but the code after the close is not prose.
        for line in ("/* note */ int evil = 1;", "*/ int x = 1;"):
            blocks, code = slop.collect(diff(("a.cpp", 1, [line])))
            self.assertEqual(blocks, [], line)
            self.assertEqual(code, 1, line)

    def test_a_string_containing_a_block_opener_does_not_open_one(self):
        # Reading `"/*"` as an open comment hands the NEXT line of ordinary code to the
        # slop detector as prose.
        blocks, code = slop.collect(
            diff(("a.cpp", 1, ['char s[] = "/*";', "int x = 1;"]))
        )
        self.assertEqual(blocks, [])
        self.assertEqual(code, 2)

    def test_a_raw_string_containing_a_block_opener_does_not_open_one(self):
        # A raw string holds `"` and `/*` as content; the quote tracker would leave it
        # early at the inner `"` and read the `/*` as a comment opener.
        blocks, code = slop.collect(
            diff(("a.cpp", 1, ['R"({"/*":"b"})"', "int evil();"]))
        )
        self.assertEqual(blocks, [])
        self.assertEqual(code, 2)

    def test_routine_include_block_is_not_slop(self):
        includes = [
            "#include <lemon/backends/wrapped_server.h>",
            "#include <lemon/server/model_manager.h>",
            "#include <lemon/server/router_capabilities.h>",
            "#include <lemon/server/wrapped_registry.h>",
        ]
        blocks, code = slop.collect(
            diff(
                ("alpha.cpp", 1, includes),
                ("bravo.cpp", 1, includes),
                ("charlie.cpp", 1, includes),
            )
        )
        self.assertEqual(blocks, [])
        self.assertEqual(code, 12)
        self.assertEqual(slop.find_duplicates(blocks), [])


class AddedLinesTests(unittest.TestCase):
    def _added(self, body):
        head = "diff --git a/x.cpp b/x.cpp\n--- a/x.cpp\n+++ b/x.cpp\n"
        return [t for _, _, t, _ in slop.added_lines(head + body)]

    def test_added_line_starting_with_plus_plus_survives(self):
        # "++iter;" reaches the parser as "+++iter;" -- a "+++" prefix test drops it.
        self.assertEqual(
            self._added("@@ -1,0 +1,2 @@\n+++iter;\n+int y = 1;\n"),
            ["++iter;", "int y = 1;"],
        )

    def test_removed_line_starting_with_dashes_does_not_derail(self):
        self.assertEqual(
            self._added("@@ -1,1 +1,1 @@\n--- x;\n+int y = 1;\n"), ["int y = 1;"]
        )

    def test_no_newline_marker_is_skipped(self):
        self.assertEqual(
            self._added("@@ -1,0 +1,1 @@\n+int y = 1;\n\\ No newline at end of file\n"),
            ["int y = 1;"],
        )

    def test_a_hunk_whose_counts_undershoot_cannot_swallow_the_next(self):
        # A hunk declaring more lines than it holds leaves the counter positive, and the
        # following @@ would be eaten as a body line -- taking the hunk after it with it.
        self.assertEqual(
            self._added("@@ -1 +1 @@\n+foo\n@@ -3 +3 @@\n+bar\n@@ -5 +5 @@\n+baz\n"),
            ["foo", "bar", "baz"],
        )

    def test_multi_file_diff_attributes_lines_to_each_file(self):
        d = (
            "diff --git a/a.cpp b/a.cpp\n--- a/a.cpp\n+++ b/a.cpp\n"
            "@@ -1,0 +1,1 @@\n+int a = 1;\n"
            "diff --git a/b.cpp b/b.cpp\n--- a/b.cpp\n+++ b/b.cpp\n"
            "@@ -1,0 +1,1 @@\n+int b = 2;\n"
        )
        self.assertEqual(
            [(p, t) for p, _, t, _ in slop.added_lines(d)],
            [("a.cpp", "int a = 1;"), ("b.cpp", "int b = 2;")],
        )

    def test_an_empty_diff_yields_nothing(self):
        self.assertEqual(list(slop.added_lines("")), [])


class TestPathTests(unittest.TestCase):
    def test_test_files_are_recognised(self):
        for path in ("test/a.py", "tests/a.py", "src/unit_tests.py", "testing/a.py"):
            self.assertTrue(slop.TEST_PATH_RE.search(path), path)

    def test_a_word_merely_containing_test_is_not_a_test_file(self):
        self.assertFalse(slop.TEST_PATH_RE.search("src/latest_version.py"))
        self.assertFalse(slop.TEST_PATH_RE.search("contest.py"))

    def test_a_root_level_test_file_is_recognised(self):
        for path in ("test.cpp", "tests.py", "test.py"):
            self.assertTrue(slop.TEST_PATH_RE.search(path), path)


if __name__ == "__main__":
    unittest.main()
