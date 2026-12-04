# Vendored aimdk_msgs subset

This package is a byte-identical subset of the vendor `aimdk_msgs` interface
package. It exists so this repository builds from a clean checkout without the
vendor SDK tree on the host.

## Provenance

| Field | Value |
|---|---|
| Vendor artifact | `~/projects/x2_references/aimdk-aarch64-artifacts/src/aimdk_msgs` |
| Vendor AIMDK version | `aimdk v0.0.0-g5806a6c` (see `cross-aarch64/versions.env`) |
| Copy date | 2026-12-04 (+08) |
| Copy method | `cp -a` of the 13 files below; verified byte-identical with `cmp` |

## Why a subset is safe

ROS 2 DDS type matching uses the generated type hash, which depends only on the
definition of the type and the types it contains. Every definition below is an
exact copy of the vendor file. The generated type hashes therefore match, and
the controller communicates with the robot's own `aimdk_msgs` endpoints.

The vendor package holds 84 message/service files (37 MB with prebuilt trees).
The controller uses four types. Their transitive closure is 13 files.

## Files

| Namespace | Files |
|---|---|
| `hal/msg` | `JointCommand`, `JointCommandArray`, `JointState`, `JointStateArray`, `DomainErrorState` |
| `common/msg` | `MessageHeader`, `RequestHeader`, `ResponseHeader`, `CommonRequest`, `CommonResponse`, `CommonState` |
| `sm/msg` | `SystemStatus` |
| `sm/srv` | `GetSystemState` |

Included because they are referenced by the types above:

- `JointCommandArray` → `MessageHeader`, `JointCommand`
- `JointStateArray` → `MessageHeader`, `DomainErrorState`, `JointState`
- `GetSystemState` → `CommonRequest`, `CommonResponse`, `SystemStatus`
- `MessageHeader` → `builtin_interfaces/Time` (ROS package, not vendored)
- `CommonRequest` / `CommonResponse` → `RequestHeader` / `ResponseHeader` → `MessageHeader`, `CommonState`

## Adding a type

Copy the vendor file with the same relative path under `interface/robot/`, then
add its own transitive dependencies. Do not edit a definition to make it compile.
A changed definition changes the type hash and breaks DDS matching with the robot.

## What is not here

- `hds`, `mc`, `mm`, `interaction`, `face_ui`, `app_proxy` and the remaining
  `hal` interfaces. The controller does not use them. The simulator does; it
  lives in `x2_docker`.
- `prebuilt_aarch64` / `prebuilt_x86_64`. The vendor copies are vendor-generated
  binaries. This package always builds from source.
