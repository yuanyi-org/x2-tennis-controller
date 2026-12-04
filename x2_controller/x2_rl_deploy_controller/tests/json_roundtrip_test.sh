#!/usr/bin/env bash
# Behavioral JSON round-trip regression for the shared CLI/evidence escaping utility.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d /tmp/x2-json-roundtrip.XXXXXX)
trap 'rm -rf "$work"' EXIT
cat >"$work/emit.cc" <<'CPP'
#include <iostream>
#include <string>
#include "x2_rl_deploy_controller/json_util.h"
int main() {
  std::string value = std::string("q\" slash\\ control") + char(1) + "\n";
  std::cout << "{\"value\":" << JsonQuote(value) << ",\"error\":" << JsonQuote(value) << "}\n";
}
CPP
g++ -std=c++17 -I"$root/include" "$work/emit.cc" "$root/src/json_util.cc" -o "$work/emit"
"$work/emit" | python3 -c 'import json, sys; data=json.load(sys.stdin); expected="q\" slash\\ control"+chr(1)+"\n"; assert data["value"] == expected and data["error"] == expected'
printf 'json round-trip: all passed\n'
