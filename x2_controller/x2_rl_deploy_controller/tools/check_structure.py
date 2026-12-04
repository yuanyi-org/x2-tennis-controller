#!/usr/bin/env python3
"""
Source-size gate for x2_rl_deploy_controller: large files and large functions.

The gate stops the tree from growing back into a few large files.  It measures two sizes
under `src/` and `include/` only, and compares each size with a fixed limit:

* file size: the line count of one `.cc`/`.cpp`/`.cxx`/`.h`/`.hh`/`.hpp` file; limit 1200;
* function size: the line span of one function or method definition, from the line that
  holds the first token of its declaration through the line that holds its closing brace
  (both inclusive); limit 150.

A measured size over its limit is a violation.  Every violation must be named in the
allowlist, and the allowlist may only shrink: an entry must name a current violation, and
the size it records may not be smaller than the measured size.  A stale entry fails the
check, so entries are removed as the refactor shrinks the tree, and no entry can absorb
new growth.

Function definitions are found by brace matching, not by a C++ parser.  A `{` opens a
definition body only when four conditions hold:

1. it is outside every parenthesis group, so a brace-initialised default argument
   (`= {}`) or a brace-initialised expression does not open a scope;
2. the header since the previous `;`, `{` or `}` opens one parenthesis group at bracket
   depth zero and closes it before the brace, with no `=` and no unbalanced parenthesis at
   depth zero;
3. the tokens after that parenthesis group are only the qualifiers `const volatile mutable
   constexpr noexcept override final & &&`, an optional trailing return type introduced by
   `->`, or a constructor initialiser list introduced by `:`;
4. the enclosing scope is a namespace, a class, a struct, a union or an enum body.

Preprocessor directives, comments, string literals and character literals are masked
before the scan, so braces inside them do not count and a `#if`/`#else` pair does not
need to balance across its branches.  The scan fails closed: an unmatched brace or an
unclosed scope at end of file is a FAIL, never a guess.

Usage:
  python3 tools/check_structure.py --root <package dir> [--allowlist <file>]

`--root` is the package directory that holds `src/` and `include/`.  `--allowlist`
defaults to `structure_allowlist.json` in the directory that holds this script.

Exit code 0 means every violation is allowlisted and no allowlist entry is stale.  Exit
code 1 means at least one violation is not allowlisted, or the allowlist has an entry that
is stale, ambiguous or smaller than the measured size, or the scan could not complete.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, NamedTuple, Optional, Tuple

FILE_LINE_LIMIT = 1200
FUNCTION_LINE_LIMIT = 120

SOURCE_DIRS = ("src", "include")
SOURCE_SUFFIXES = frozenset({".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp"})

DEFAULT_ALLOWLIST_NAME = "structure_allowlist.json"

# Tokens that may follow the parameter list of a definition.
DEFINITION_QUALIFIERS = frozenset(
    {"const", "volatile", "mutable", "constexpr", "noexcept", "override", "final", "&", "&&"}
)

# Keywords whose `{` opens a type body, where member definitions may appear.
TYPE_KEYWORDS = frozenset({"class", "struct", "union", "enum"})

# Scope kinds on the brace stack.  Only "namespace" and "class" hold definitions.
NAMESPACE_SCOPE = "namespace"
CLASS_SCOPE = "class"
OTHER_SCOPE = "other"


class Token(NamedTuple):
    text: str
    line: int


class Definition(NamedTuple):
    path: str
    line: int
    name: str
    length: int


class FileSize(NamedTuple):
    path: str
    lines: int


class ScanError(NamedTuple):
    path: str
    detail: str


def mask_preprocessor(text: str) -> str:
    """Blank every preprocessor directive, including its continuation lines."""
    lines = text.split("\n")
    masked: List[str] = []
    continuing = False
    for line in lines:
        directive = continuing or line.lstrip().startswith("#")
        continuing = directive and line.rstrip().endswith("\\")
        masked.append(" " * len(line) if directive else line)
    return "\n".join(masked)


def mask_comments_and_literals(text: str) -> str:
    """Blank comments, string literals and character literals, keeping line structure."""
    out = list(text)
    size = len(text)
    index = 0
    while index < size:
        char = text[index]
        if char == "/" and index + 1 < size and text[index + 1] == "/":
            while index < size and text[index] != "\n":
                out[index] = " "
                index += 1
            continue
        if char == "/" and index + 1 < size and text[index + 1] == "*":
            while index < size:
                if text[index] == "*" and index + 1 < size and text[index + 1] == "/":
                    out[index] = " "
                    out[index + 1] = " "
                    index += 2
                    break
                if text[index] != "\n":
                    out[index] = " "
                index += 1
            continue
        if char == '"' or char == "'":
            # A digit separator (`1'000`) is not a literal.  It follows a digit.
            previous = text[index - 1] if index > 0 else " "
            if char == "'" and previous.isdigit():
                index += 1
                continue
            # A raw string literal is `[prefix]R"delim( ... )delim"` and it MAY span lines.
            # Detect the prefix so `R"(`, `u8R"tag(` and friends are masked to the terminator
            # instead of stopping at the first newline.
            prefix_start = index - 1
            while prefix_start >= 0 and (text[prefix_start].isalnum() or text[prefix_start] == "_"):
                prefix_start -= 1
            prefix = text[prefix_start + 1:index]
            if char == '"' and prefix.endswith("R"):
                open_paren = text.find("(", index + 1)
                delimiter_ok = (
                    open_paren > 0
                    and open_paren - (index + 1) <= 16
                    and "\n" not in text[index + 1:open_paren]
                )
                if delimiter_ok:
                    delimiter = text[index + 1:open_paren]
                    terminator = ")" + delimiter + '"'
                    close = text.find(terminator, open_paren + 1)
                    end = (close + len(terminator)) if close >= 0 else size
                    for position in range(prefix_start + 1, end):
                        if text[position] != "\n":
                            out[position] = " "
                    index = end
                    continue
            quote = char
            out[index] = " "
            index += 1
            while index < size:
                if text[index] == "\\" and index + 1 < size:
                    if text[index] != "\n":
                        out[index] = " "
                    if text[index + 1] != "\n":
                        out[index + 1] = " "
                    index += 2
                    continue
                if text[index] == quote:
                    out[index] = " "
                    index += 1
                    break
                if text[index] == "\n":
                    # A literal never spans lines; stop so a stray quote cannot eat code.
                    break
                out[index] = " "
                index += 1
            continue
        index += 1
    return "".join(out)


def tokenize(masked: str) -> List[Token]:
    """Split masked source into identifiers, numbers, `::` and single punctuation tokens."""
    tokens: List[Token] = []
    line = 1
    index = 0
    size = len(masked)
    while index < size:
        char = masked[index]
        if char == "\n":
            line += 1
            index += 1
            continue
        if char.isspace():
            index += 1
            continue
        if char.isalpha() or char == "_":
            start = index
            while index < size and (masked[index].isalnum() or masked[index] == "_"):
                index += 1
            tokens.append(Token(masked[start:index], line))
            continue
        if char.isdigit():
            start = index
            while index < size and (masked[index].isalnum() or masked[index] in "._"):
                index += 1
            tokens.append(Token(masked[start:index], line))
            continue
        if char == ":" and index + 1 < size and masked[index + 1] == ":":
            tokens.append(Token("::", line))
            index += 2
            continue
        tokens.append(Token(char, line))
        index += 1
    return tokens


def matching_brace(tokens: List[Token], open_index: int) -> Optional[int]:
    """Return the index of the `}` that closes the `{` at `open_index`."""
    depth = 0
    for index in range(open_index, len(tokens)):
        text = tokens[index].text
        if text == "{":
            depth += 1
        elif text == "}":
            depth -= 1
            if depth == 0:
                return index
    return None


def depths_before(tokens: List[Token]) -> List[int]:
    """Return the parenthesis depth in front of every token of a header."""
    depths: List[int] = []
    depth = 0
    for token in tokens:
        depths.append(depth)
        if token.text == "(":
            depth += 1
        elif token.text == ")":
            depth -= 1
    return depths


def parameter_list(header: List[Token]) -> Optional[Tuple[int, int]]:
    """Return the `(`/`)` indices of the first top-level parenthesis group."""
    depths = depths_before(header)
    open_index = None
    for index, token in enumerate(header):
        if token.text == "(" and depths[index] == 0:
            open_index = index
            break
    if open_index is None:
        return None
    depth = 0
    for index in range(open_index, len(header)):
        text = header[index].text
        if text == "(":
            depth += 1
        elif text == ")":
            depth -= 1
            if depth == 0:
                return open_index, index
    return None


def qualified_name(header: List[Token], open_paren: int) -> str:
    """Return the name written in front of the parameter list, as written."""
    for index in range(open_paren - 1, -1, -1):
        if header[index].text == "operator":
            symbols = "".join(token.text for token in header[index + 1:open_paren])
            return "::".join(qualifier_parts(header, index - 1) + ["operator" + symbols])
    parts = qualifier_parts(header, open_paren - 1)
    return "::".join(parts) if parts else "<unnamed>"


def qualifier_parts(header: List[Token], index: int) -> List[str]:
    """Collect the `A::B::C` name that ends at `index`, newest part last."""
    parts: List[str] = []
    while index >= 0:
        text = header[index].text
        if text == ">":
            index = skip_template_arguments(header, index) - 1
            if index >= 0 and header[index].text == "::":
                index -= 1
            continue
        if text == "~":
            parts.insert(0, "~")
            index -= 1
            if index >= 0 and header[index].text == "::":
                index -= 1
            continue
        if text.isidentifier():
            parts.insert(0, text)
            index -= 1
            if index >= 0 and header[index].text == "::":
                index -= 1
                continue
            break
        break
    return parts


def skip_template_arguments(header: List[Token], close_index: int) -> int:
    """Return the index of the `<` that opens the template argument list at `close_index`."""
    depth = 0
    index = close_index
    while index >= 0:
        text = header[index].text
        if text == ">":
            depth += 1
        elif text == "<":
            depth -= 1
            if depth == 0:
                return index
        index -= 1
    return 0


def is_definition_header(header: List[Token]) -> bool:
    """Return True when `header` is the declaration part of a function definition."""
    if not header:
        return False
    depths = depths_before(header)
    for index, token in enumerate(header):
        # A top-level `=` is a variable initialiser (`auto f = [](int) {`).  Default
        # arguments sit inside the parameter list, so their `=` has depth above zero.
        if token.text == "=" and depths[index] == 0:
            return False
    group = parameter_list(header)
    if group is None:
        return False
    close_paren = group[1]
    suffix = [token.text for token in header[close_paren + 1:]]
    index = 0
    while index < len(suffix):
        text = suffix[index]
        if text in DEFINITION_QUALIFIERS:
            index += 1
            continue
        break
    if index == len(suffix):
        return True
    # A trailing return type or a constructor initialiser list runs to the opening brace.
    if suffix[index] in ("->", ":"):
        return True
    return False


def classify_header(header: List[Token]) -> str:
    """Return the scope kind that the `{` in front of `header` opens."""
    if is_definition_header(header):
        return "function"
    texts = {token.text for token in header}
    if "namespace" in texts:
        return NAMESPACE_SCOPE
    # `extern "C" {` groups declarations at file scope, so a definition inside it is a real
    # definition.  The literal is masked to spaces before this point, leaving `extern {`.
    if "extern" in texts:
        return NAMESPACE_SCOPE
    if texts & TYPE_KEYWORDS:
        return CLASS_SCOPE
    return OTHER_SCOPE


def scan_definitions(path: str, tokens: List[Token]) -> Tuple[List[Definition], Optional[str]]:
    """Return every function or method definition in `tokens`, or the reason it stopped."""
    definitions: List[Definition] = []
    scopes: List[str] = []
    statement_start = 0
    paren_depth = 0
    index = 0
    while index < len(tokens):
        text = tokens[index].text
        if text == "(":
            paren_depth += 1
        elif text == ")":
            paren_depth = max(0, paren_depth - 1)
        elif text == ";":
            statement_start = index + 1
        elif text == "{" and paren_depth == 0:
            header = tokens[statement_start:index]
            kind = classify_header(header)
            if kind == "function":
                close = matching_brace(tokens, index)
                if close is None:
                    return definitions, "unmatched '{' at line %d" % tokens[index].line
                following = tokens[close + 1].text if close + 1 < len(tokens) else ""
                enclosing = scopes[-1] if scopes else NAMESPACE_SCOPE
                if enclosing in (NAMESPACE_SCOPE, CLASS_SCOPE) and following != ",":
                    group = parameter_list(header)
                    assert group is not None
                    definitions.append(
                        Definition(
                            path=path,
                            line=header[0].line,
                            name=qualified_name(header, group[0]),
                            length=tokens[close].line - header[0].line + 1,
                        )
                    )
                    index = close + 1
                    statement_start = index
                    continue
                scopes.append(OTHER_SCOPE)
            else:
                scopes.append(kind)
            statement_start = index + 1
        elif text == "}" and paren_depth == 0:
            if not scopes:
                return definitions, "unmatched '}' at line %d" % tokens[index].line
            scopes.pop()
            statement_start = index + 1
        index += 1
    if scopes:
        return definitions, "%d scope(s) still open at end of file" % len(scopes)
    return definitions, None


def source_files(root: Path) -> List[Path]:
    """Return every source file under the package `src/` and `include/` directories."""
    files: List[Path] = []
    for name in SOURCE_DIRS:
        directory = root / name
        if not directory.is_dir():
            continue
        for path in sorted(directory.rglob("*")):
            if path.is_file() and path.suffix in SOURCE_SUFFIXES:
                files.append(path)
    return files


def file_lines(path: Path) -> int:
    """Count lines the way `wc -l` does: complete lines, plus a final line without newline."""
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text:
        return 0
    count = text.count("\n")
    if not text.endswith("\n"):
        count += 1
    return count


def measure(root: Path) -> Tuple[List[FileSize], List[Definition], List[ScanError]]:
    """Measure every file and every definition under `root`."""
    sizes: List[FileSize] = []
    definitions: List[Definition] = []
    errors: List[ScanError] = []
    for path in source_files(root):
        relative = path.relative_to(root).as_posix()
        sizes.append(FileSize(relative, file_lines(path)))
        text = path.read_text(encoding="utf-8", errors="replace")
        # Literals are masked first: a `#` at the start of a line inside a multi-line raw string
        # is part of the literal, not a directive.
        masked = mask_preprocessor(mask_comments_and_literals(text))
        found, detail = scan_definitions(relative, tokenize(masked))
        definitions.extend(found)
        if detail is not None:
            errors.append(ScanError(relative, detail))
    return sizes, definitions, errors


def load_allowlist(path: Path) -> Tuple[Dict[str, int], Dict[Tuple[str, str], int], List[str]]:
    """Read the allowlist; return file entries, function entries and any problem found."""
    problems: List[str] = []
    if not path.is_file():
        return {}, {}, ["allowlist %s does not exist" % path]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return {}, {}, ["allowlist %s cannot be read: %s" % (path, error)]
    if not isinstance(data, dict):
        return {}, {}, ["allowlist %s must hold a JSON object" % path]

    files: Dict[str, int] = {}
    functions: Dict[Tuple[str, str], int] = {}
    for entry in data.get("files", []):
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str) or not isinstance(
            entry.get("lines"), int
        ):
            problems.append("allowlist file entry is not {path, lines}: %r" % (entry,))
            continue
        if entry["path"] in files:
            problems.append("allowlist names %s twice" % entry["path"])
            continue
        files[entry["path"]] = entry["lines"]
    for entry in data.get("functions", []):
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("path"), str)
            or not isinstance(entry.get("name"), str)
            or not isinstance(entry.get("length"), int)
        ):
            problems.append("allowlist function entry is not {path, name, length}: %r" % (entry,))
            continue
        key = (entry["path"], entry["name"])
        if key in functions:
            problems.append("allowlist names %s %s twice" % key)
            continue
        functions[key] = entry["length"]
    return files, functions, problems


def report(root: Path, allowlist_path: Path) -> int:
    """Run the check, print one line per finding and print the summary line."""
    print("structure check: root=%s" % root)
    print(
        "structure check: limits file=%d function=%d, scope src/ include/"
        % (FILE_LINE_LIMIT, FUNCTION_LINE_LIMIT)
    )
    print(
        "structure check: allowlist rule: every entry must name a current violation, "
        "and a recorded size may not be smaller than the measured size"
    )

    sizes, definitions, scan_errors = measure(root)
    file_entries, function_entries, allowlist_problems = load_allowlist(allowlist_path)
    print(
        "structure check: allowlist %s (%d file entries, %d function entries)"
        % (allowlist_path, len(file_entries), len(function_entries))
    )

    failures, allowlisted = 0, 0
    file_violations = 0
    function_violations = 0

    for error in scan_errors:
        print("FAIL %s %s" % (error.path, error.detail))
        failures += 1
    if not sizes:
        print("FAIL no source files found under %s" % root)
        failures += 1

    named_files: set = set()
    for size in sizes:
        if size.lines <= FILE_LINE_LIMIT:
            continue
        file_violations += 1
        recorded = file_entries.get(size.path)
        if recorded is None:
            print(
                "FAIL file %s %d > %d (not allowlisted)"
                % (size.path, size.lines, FILE_LINE_LIMIT)
            )
            failures += 1
            continue
        named_files.add(size.path)
        if recorded != size.lines:
            print(
                "FAIL file %s %d > %d (recorded %d, which is not the measured size: update the "
                "entry downward and never upward)"
                % (size.path, size.lines, FILE_LINE_LIMIT, recorded)
            )
            failures += 1
            continue
        allowlisted += 1
        print(
            "ALLOW file %s %d > %d (allowlisted %d)"
            % (size.path, size.lines, FILE_LINE_LIMIT, recorded)
        )

    named_functions: set = set()
    for definition in definitions:
        if definition.length <= FUNCTION_LINE_LIMIT:
            continue
        function_violations += 1
        key = (definition.path, definition.name)
        recorded = function_entries.get(key)
        label = "%s:%d %s" % (definition.path, definition.line, definition.name)
        if recorded is None:
            print(
                "FAIL function %s %d > %d (not allowlisted)"
                % (label, definition.length, FUNCTION_LINE_LIMIT)
            )
            failures += 1
            continue
        named_functions.add(key)
        if recorded != definition.length:
            print(
                "FAIL function %s %d > %d (recorded %d, which is not the measured size: update "
                "the entry downward and never upward)"
                % (label, definition.length, FUNCTION_LINE_LIMIT, recorded)
            )
            failures += 1
            continue
        allowlisted += 1
        print(
            "ALLOW function %s %d > %d (allowlisted %d)"
            % (label, definition.length, FUNCTION_LINE_LIMIT, recorded)
        )

    for path in sorted(set(file_entries) - named_files):
        print(
            "FAIL allowlist file %s (recorded %d, no current violation)"
            % (path, file_entries[path])
        )
        failures += 1
    for key in sorted(set(function_entries) - named_functions):
        print(
            "FAIL allowlist function %s %s (recorded %d, no current violation)"
            % (key[0], key[1], function_entries[key])
        )
        failures += 1
    for problem in allowlist_problems:
        print("FAIL %s" % problem)
        failures += 1

    status = "PASS" if failures == 0 else "FAIL"
    print(
        "structure check: %s (files=%d functions=%d allowlisted=%d)"
        % (status, file_violations, function_violations, allowlisted)
    )
    return 0 if failures == 0 else 1


def main(argv: Iterable[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Fail when a source file or a function definition grows past its limit."
    )
    parser.add_argument(
        "--root",
        required=True,
        type=Path,
        help="package directory holding src/ and include/",
    )
    parser.add_argument(
        "--allowlist",
        type=Path,
        default=Path(__file__).resolve().parent / DEFAULT_ALLOWLIST_NAME,
        help="JSON allowlist (%(default)s)",
    )
    arguments = parser.parse_args(list(argv))
    return report(arguments.root.resolve(), arguments.allowlist.resolve())


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
