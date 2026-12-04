#!/usr/bin/env python3
"""Emit the named selections in a hardware bundle manifest for verify.sh.

New manifests require an explicit role. Old role-less manifests are supported deliberately:
only their historical pseudo slots `standing` and `legacy-tracking` are skipped; every other
name is treated as a named selection. New manifests never reserve a legal model stem.
"""
import json
from pathlib import Path
import re
import sys

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
ROLES = {"named", "legacy-standing", "legacy-tracking"}


def bad(message):
    print("verify-manifest-policies: " + message, file=sys.stderr)
    return 1


def main(argv):
    if len(argv) != 2:
        return bad("usage: verify_manifest_policies.py manifest.json")
    try:
        data = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return bad("cannot read manifest: %s" % exc)
    entries = data.get("included_policies")
    if not isinstance(entries, list):
        return bad("included_policies must be an array for a hardware bundle")
    seen = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            return bad("included_policies[%d] must be an object" % index)
        name = entry.get("name")
        path = entry.get("path")
        if not isinstance(name, str) or not NAME.fullmatch(name) or not isinstance(path, str) or not path:
            return bad("included_policies[%d] has invalid name/path" % index)
        role = entry.get("role")
        if role is None:
            # Intentional compatibility for the old manifest generator only. It had two
            # pseudo slot names; any other legacy entry is a selected policy.
            role = "legacy-slot" if name in ("standing", "legacy-tracking") else "named"
        elif role not in ROLES:
            return bad("included_policies[%d] has unknown role %r" % (index, role))
        if role == "named":
            if name in seen:
                return bad("duplicate named selection %s" % name)
            seen.add(name)
            print(name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
