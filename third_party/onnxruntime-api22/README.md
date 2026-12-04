# ONNX Runtime 1.23.0 headers (ORT API version 22)

Vendored **headers only**, for the aarch64 cross build. No libraries are stored here.

## Why these headers are pinned

The robot's GPU ONNX Runtime is **1.23.0**, which implements **ORT API version 22**
(`libonnxruntime.so.1.23.0` in
`~/xyfff/x2_policy_deploy/releases/<release>/third_party/onnxruntime/lib/`).
The cross build otherwise compiles against the 1.23.2 archive's headers, which declare
`ORT_API_VERSION 23`.

`OrtGetApiBase()->GetApi(ORT_API_VERSION)` returns `nullptr` when the header API is newer
than the runtime. The result is a binary that passes every symbol check and then
**segfaults at the first ONNX Runtime call**. Measured on 2026-10-13: a relink was not
enough, a full rebuild against API-22 headers was required.

The reverse direction is safe: an API-22 compile runs against the 1.23.2 CPU library too,
because ONNX Runtime keeps older API versions in newer libraries.

## The link library must be 1.23.0 too

Measured on 2026-10-20 (+08): compiling against API-22 headers but linking the 1.23.2 archive is
**not** sufficient. ONNX Runtime exports **versioned symbols**, so the link records a requirement
for `VERS_1.23.2`, and the robot's 1.23.0 library refuses the binary:

```
libonnxruntime.so.1: version `VERS_1.23.2' not found (required by x2_rl_deploy_controller)
```

Both libraries carry `SONAME libonnxruntime.so.1`, so the soname is not the discriminator — the
symbol versions are. The link library must therefore be `libonnxruntime.so.1.23.0`, the same
library the robot loads.

It is **not** stored in git. `cross-aarch64/build.sh` and `cross-aarch64/package.sh` read it from
the ignored cache `cross-aarch64/.cache/ort-1.23.0-aarch64/`, which is fetched once from a robot:

```bash
R=agi@172.21.204.234:~/xyfff/x2_policy_deploy/releases/<release>/third_party/onnxruntime/lib
for f in libonnxruntime.so.1.23.0 libonnxruntime_providers_cuda.so \
         libonnxruntime_providers_tensorrt.so libonnxruntime_providers_shared.so; do
  sshpass -p <pw> scp "$R/$f" cross-aarch64/.cache/ort-1.23.0-aarch64/
done
```

`libonnxruntime.so.1.23.0` is used for linking. The three provider libraries are copied into a
hardware release so the bundled runtime matches the robot. `X2_ORT_RUNTIME_DIR` overrides the
cache location. Without the cache, the build still succeeds but warns, and the resulting binary
will not load on a robot running 1.23.0.

Verified sha256 of `libonnxruntime.so.1.23.0`: `63e3dbc807b49935...` (2026-10-20).

## Provenance

Copied on 2026-10-20 (+08) from the robot `agi@172.21.204.234`:

```
~/xyfff/x2_policy_deploy/diagnostics/cost-probe-20261012/headers/
```

Those headers were unpacked there during the 2026-10-12 GPU cost probe. The 1.23.0
aarch64 Python wheel on the workstation contains **no** headers, so the robot was the only
local source.

| header | bytes | sha256 |
|---|---|---|
| `onnxruntime_c_api.h` | 275,409 | `d683537d0fdc29e977b5520f7f15d87a0ac212ae6d94fa9be8893a52655621ae` |
| `onnxruntime_cxx_api.h` | 128,360 | `28b21dfc371fb53d1ba67356adeb124f36643ee5ab6f1ad2e9afbf09eb4bf305` |
| `onnxruntime_cxx_inline.h` | 104,233 | `c41b9a11aac46851f68f4bd888bb2444a0e1eb6b37eadb41bf15f5154b48ea31` |
| `onnxruntime_float16.h` | 17,860 | `6c4db3d1954b266c4febe413351af86cac922e3448538e7e452e51d646e56a4a` |

`LICENSE` is the MIT text from the same ONNX Runtime release.

## Refresh procedure

Do not fetch these from the network. To update them, copy the header directory from a
robot that runs the target runtime, then record the new hashes above and re-run
`cross-aarch64/build.sh`. Verify the API version before committing:

```bash
grep -m1 'define ORT_API_VERSION' third_party/onnxruntime-api22/include/onnxruntime_c_api.h
```

## Consumer

`cross-aarch64/container/build-workspace.sh` assembles a package prefix from
`/sources/ort-api22/include` plus the image's 1.23.2 library, and points
`CMAKE_PREFIX_PATH` at it, unless `X2_ORT_API22=0` is set.
