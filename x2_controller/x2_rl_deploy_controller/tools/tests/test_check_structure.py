#!/usr/bin/env python3
"""Self-test for tools/check_structure.py.

The gate protects the tree, so a quiet regression inside the gate is the worst failure mode:
it still prints PASS while measuring nothing.  Each case below builds a throwaway tree, runs
the checker, and asserts the exact outcome.  Cases that a hand-trace once got wrong stay here
so the question stays settled.

    python3 tools/tests/test_check_structure.py

Exit code 0 when every case passes.  Standard library only; nothing is written outside a
temporary directory.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

TOOL = Path(__file__).resolve().parent.parent / "check_structure.py"
PASSED = []
FAILED = []


def body(lines, name="Big"):
    payload = "".join("  int v%d = %d;\n" % (i, i) for i in range(lines))
    return "void %s()\n{\n%s}\n" % (name, payload)


def run(files, allow=None):
    """Run the checker on a temporary tree.  Returns (exit code, stdout+stderr)."""
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        (root / "src").mkdir()
        (root / "include").mkdir()
        for name, text in files.items():
            target = root / "src" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        allow_path = root / "allow.json"
        allow_path.write_text(json.dumps(allow or {"files": [], "functions": []}), encoding="utf-8")
        completed = subprocess.run(
            [sys.executable, str(TOOL), "--root", str(root), "--allowlist", str(allow_path)],
            capture_output=True, text=True)
        return completed.returncode, completed.stdout + completed.stderr


def case(name, condition, detail=""):
    if condition:
        PASSED.append(name)
        print("PASS %s" % name)
    else:
        FAILED.append(name)
        print("FAIL %s %s" % (name, detail))


def main():
    # 1. A small, clean tree passes.
    code, output = run({"small.cc": body(10)})
    case("clean tree passes", code == 0 and "structure check: PASS" in output, output)

    # 2. A function over the limit is reported, with its measured length.
    code, output = run({"wide.cc": body(200)})
    case("over-long function fails", code == 1 and "FAIL function" in output, output)

    # 3. A multi-line raw string must not be tokenised as code, and must not hide the body.
    raw = 'void Big()\n{\n  const char *t = R"x(\n}\n)x";\n' + "".join(
        "  int q%d = %d;\n" % (i, i) for i in range(200)) + "}\n"
    code, output = run({"raw.cc": raw})
    case("raw string does not break the scan and does not hide a body",
         code == 1 and "unmatched" not in output and "raw.cc" in output, output)

    # 4. A closing brace alone inside a short raw string is not "unmatched".
    short_raw = 'void F()\n{\n  const char *s = R"(\n}\n)";\n  int a = 1;\n}\n'
    code, output = run({"shortraw.cc": short_raw})
    case("raw string with a lone brace stays clean", code == 0 and "unmatched" not in output, output)

    # 5. A digit separator is not a string literal.
    digits = "void K()\n{\n  int big = 1'000;\n  int x = 2;\n}\n"
    code, output = run({"digits.cc": digits})
    case("digit separator is not a literal", code == 0, output)

    # 6. extern "C" { ... } is a scope, so a definition inside it is measured.
    extern_c = 'extern "C" {\n' + body(200, "H") + "}\n"
    code, output = run({"extc.cc": extern_c})
    case('extern "C" block is measured', code == 1 and "extc.cc" in output, output)

    # 7. A default argument does not hide the definition.
    defaulted = "void G(int a = 0)\n{\n" + "".join(
        "  int y%d = %d;\n" % (i, i) for i in range(200)) + "}\n"
    code, output = run({"default.cc": defaulted})
    case("default argument is measured", code == 1 and "default.cc" in output, output)

    # 8. The allowlist records an exact size: a larger recorded value fails.
    text = body(10) + "".join("int pad%d = %d;\n" % (i, i) for i in range(1300))
    allow = {"files": [{"path": "src/big.cc", "lines": 1400}], "functions": []}
    code, output = run({"big.cc": text}, allow)
    case("recorded size larger than measured fails", code == 1 and "recorded 1400" in output, output)

    # 9. The exact measured size is accepted.
    measured = text.count("\n")
    allow = {"files": [{"path": "src/big.cc", "lines": measured}], "functions": []}
    code, output = run({"big.cc": text}, allow)
    case("recorded size equal to measured passes", code == 0, output)

    # 10. A stale entry fails, so the allowlist can only shrink.
    allow = {"files": [{"path": "src/small.cc", "lines": 1300}], "functions": []}
    code, output = run({"small.cc": body(10)}, allow)
    case("stale allowlist entry fails", code == 1 and "no current violation" in output, output)

    print("structure self-test: %d passed, %d failed" % (len(PASSED), len(FAILED)))
    return 0 if not FAILED else 1


if __name__ == "__main__":
    sys.exit(main())
