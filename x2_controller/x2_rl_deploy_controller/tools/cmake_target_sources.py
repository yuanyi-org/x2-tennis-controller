#!/usr/bin/env python3
"""Print one CMake target's source list, with the shared groups expanded.

Several host-side tools compile a target themselves and therefore need its exact source
list: `build_controller.sh --test` and the two VAE gate scripts.  They used to scrape
`CMakeLists.txt` for the text `add_executable(<target>`, which broke when the package
started declaring test targets through the `x2_add_test()` helper and when the source
lists became named groups.  This tool is the single parser for all of them.

    python3 tools/cmake_target_sources.py --cmake <CMakeLists.txt> --target <name>
    python3 tools/cmake_target_sources.py --cmake <CMakeLists.txt> --self-check

The first form prints one source path per line and exits 0.  It exits 1 with a message
when the target is absent, when a group is unknown or recursive, when a source expression
is not a literal path, or when the resolved list is empty.  The second form checks every
target that a consumer needs, so a build-system refactor cannot silently break them.

Only `set(<NAME> ...)` bodies that consist of source paths and `${NAME}` references are
treated as groups.  Any other `set()` (a cache entry, a path, a number) is ignored, so the
tool cannot expand something that is not a source list.
"""

import argparse
import re
import sys

# x2_add_test() keywords that may follow SOURCES.  The source list ends at the first one.
TEST_KEYWORDS = ("SOURCES", "LIBS", "ROS_DEPS", "ARGS", "INCLUDES")

# A resolved source must be a literal path the callers can compile directly.
SOURCE_RE = re.compile(r"(?:src|tests)/[A-Za-z0-9_./-]+\.(?:cc|cpp|cxx|c)\Z")

# Targets a host-side tool reads.  Keep this list in step with the consumers:
#   build_controller.sh                              -> x2_hardware_logic_tests,
#                                                      x2_policy_family_host_tests,
#                                                      x2_joint_history_tests,
#                                                      x2_ball_sample_store_tests,
#                                                      x2_mocap_ball_adapter_tests,
#                                                      x2_tennis_frame_tests,
#                                                      x2_twist_command_source_tests,
#                                                      x2_command_path_tests
CONSUMED_TARGETS = (
    "x2_hardware_logic_tests",
    "x2_policy_family_host_tests",
    "x2_joint_history_tests",
    "x2_ball_sample_store_tests",
    "x2_mocap_ball_adapter_tests",
    "x2_tennis_frame_tests",
    "x2_twist_command_source_tests",
    "x2_command_path_tests",
)


class ParseError(Exception):
    pass


def call_block(text, function_name, target):
    """Return the text inside the parentheses of the first `function_name(target ...)` call."""
    head = re.search(re.escape(function_name) + r"\(\s*" + re.escape(target) + r"\b", text)
    if head is None:
        return None
    open_index = text.find("(", head.start())
    if open_index < 0:
        return None
    depth = 0
    for index in range(open_index, len(text)):
        char = text[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return text[open_index + 1:index]
    raise ParseError("unbalanced parentheses after " + function_name + "(" + target + ")")


def group_definitions(text):
    """Collect `set(<NAME> ...)` bodies that look like source lists, and nothing else."""
    groups = {}
    for match in re.finditer(r"set\(\s*([A-Za-z0-9_]+)\s+([^()]*?)\)", text, re.S):
        name = match.group(1)
        tokens = match.group(2).split()
        if not tokens:
            continue
        if not all(token.startswith("${") or SOURCE_RE.match(token) for token in tokens):
            continue
        if name in groups:
            continue
        groups[name] = tokens
    return groups


def expand(tokens, groups, stack=()):
    resolved = []
    for token in tokens:
        reference = re.fullmatch(r"\$\{([A-Za-z0-9_]+)\}", token)
        if reference is None:
            if token.startswith("$"):
                raise ParseError("unsupported source expression: " + token)
            resolved.append(token)
            continue
        name = reference.group(1)
        if name in stack:
            raise ParseError("recursive group: " + " -> ".join(stack + (name,)))
        if name not in groups:
            raise ParseError("unknown or non-source group: " + name)
        resolved.extend(expand(groups[name], groups, stack + (name,)))
    return resolved


def target_tokens(text, target):
    """The declared source tokens of one target, still containing group references."""
    block = call_block(text, "add_executable", target)
    if block is not None:
        tokens = block.split()
        return tokens[1:] if tokens and tokens[0] == target else tokens
    block = call_block(text, "x2_add_test", target)
    if block is None:
        raise ParseError("missing CMake target: " + target)
    tokens = block.split()
    if not tokens or tokens[0] != target:
        raise ParseError("unexpected call body for " + target)
    tokens = tokens[1:]
    if not tokens or tokens[0] != "SOURCES":
        raise ParseError("target does not start with SOURCES: " + target)
    sources = []
    for token in tokens[1:]:
        if token in TEST_KEYWORDS:
            break
        sources.append(token)
    return sources


def target_sources(text, target):
    resolved = expand(target_tokens(text, target), group_definitions(text))
    if not resolved:
        raise ParseError("empty source list: " + target)
    for name in resolved:
        if not SOURCE_RE.match(name):
            raise ParseError("unsupported source expression in " + target + ": " + name)
    return resolved


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cmake", required=True, help="path to the package CMakeLists.txt")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--target", help="target whose resolved source list to print")
    which.add_argument("--self-check", action="store_true",
                       help="check every target a host-side tool reads")
    arguments = parser.parse_args(argv)

    try:
        with open(arguments.cmake, "r", encoding="utf-8") as handle:
            text = handle.read()
    except OSError as error:
        print("cannot read %s: %s" % (arguments.cmake, error), file=sys.stderr)
        return 1

    if arguments.self_check:
        failures = 0
        for target in CONSUMED_TARGETS:
            try:
                sources = target_sources(text, target)
                print("OK %s (%d sources)" % (target, len(sources)))
            except ParseError as error:
                print("FAIL %s: %s" % (target, error))
                failures += 1
        print("cmake target parse: %s (%d targets)"
              % ("PASS" if failures == 0 else "FAIL", len(CONSUMED_TARGETS)))
        return 0 if failures == 0 else 1

    try:
        for name in target_sources(text, arguments.target):
            print(name)
    except ParseError as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
