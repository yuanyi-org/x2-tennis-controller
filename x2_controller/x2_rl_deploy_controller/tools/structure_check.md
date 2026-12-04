# Structure check (`check_structure.py`)

`tools/check_structure.py` is the source-size gate for this package.  It stops the tree
from growing back into a few large files.  CTest runs it as `structure_check`.

## Use

```sh
python3 tools/check_structure.py --root <package dir> [--allowlist <file>]
```

`--root` is the package directory that holds `src/` and `include/`.  `--allowlist`
defaults to `structure_allowlist.json` in the directory that holds the script.  The tool
uses the Python 3 standard library only.  It reads the tree and writes nothing.

Exit code 0 means PASS.  Exit code 1 means FAIL.  The last line always has this form:

```
structure check: PASS|FAIL (files=X functions=Y allowlisted=Z)
```

`X` is the number of files over the limit.  `Y` is the number of function definitions
over the limit.  `Z` is the number of those measurements that the allowlist covers.  Each
finding gets one line.  A `FAIL` line is fatal.  An `ALLOW` line is a known, listed
violation.

## Rules

| Rule | Limit | Finding line |
| --- | --- | --- |
| File length: one `.cc`, `.cpp`, `.cxx`, `.h`, `.hh` or `.hpp` file under `src/` or `include/` | 1200 lines | `file <path> <lines> > 1200` |
| Function length: one function or method definition, from its signature line to its closing brace line | 120 lines | `function <path>:<line> <name> <length> > 120` |
| Allowlist: every entry names a current violation, and a recorded size equals the measured size | — | `FAIL allowlist ...` |

Two rules make the allowlist safe.  First, an entry is stale as soon as its file or
function is no longer over the limit, so the entry must be deleted.  Second, a recorded
size must EQUAL the measured size, so any growth inside an allowlisted file or function
fails the check, and any shrink requires the entry to be lowered.  The allowlist can only
shrink.  A recorded value larger than the measurement is a failure, not a ceiling.

The function scan uses brace matching, not a C++ parser.  It finds a definition only at
namespace scope or at class, struct, union or enum scope.  An `extern "C" { ... }` block
counts as namespace scope, so definitions inside it are measured.  It masks comments,
string literals, character literals and preprocessor directives before scanning, and it
masks raw string literals (`R"delim( ... )delim"`) across line breaks.  Strings are masked
before directives, so a `#` inside a raw string is not read as a directive.  It fails
closed: an unmatched brace, an unclosed scope or a missing allowlist is a FAIL, not a guess.

`tools/tests/test_check_structure.py` holds the self-test for these rules and runs as the
`structure_check_selftest` ctest.  Do not change the scanner without running it.

## Allowlist entries

`structure_allowlist.json` holds two arrays:

```json
{
  "files": [{"path": "src/example.cc", "lines": 1300}],
  "functions": [{"path": "src/example.cc", "name": "Example::Run", "length": 200}]
}
```

A function entry is identified by `path` and `name`.  The measured `line` is reported but
not stored, so an entry survives edits that move the definition.  Two over-sized
definitions with the same name in one file cannot both be listed.  Split one of them.

To accept a new violation, add its entry with the measured size.  To retire an entry,
shrink or split the code until the check reports the entry as stale, then delete it.
