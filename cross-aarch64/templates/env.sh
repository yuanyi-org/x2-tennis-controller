#!/usr/bin/env bash
# env.sh — set up the runtime environment for a bundled aarch64 controller release.
# Source this from the release's bin/ directory on PC2:
#   source bin/env.sh
#
# Makes the bundled ONNX Runtime visible and sources the ROS install prefix shipped
# in this bundle. Nothing is started; this only sets environment variables.
#
# Note on RMW: this script deliberately does NOT set RMW_IMPLEMENTATION. PC2 has only
# Fast DDS installed and the native HAL topics are Fast DDS, so the default is what you
# want; `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp` belongs to the simulator lane.

BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export LD_LIBRARY_PATH="${BUNDLE_DIR}/third_party/onnxruntime/lib:${LD_LIBRARY_PATH:-}"
export CMAKE_PREFIX_PATH="${BUNDLE_DIR}/install:${CMAKE_PREFIX_PATH:-}"

# ament's generated setup scripts read variables that may be unset (COLCON_TRACE and
# friends) and return non-zero when an underlay is missing. Neither is a reason to abort
# an operator's shell, so source them with nounset/errexit off and report instead.
set +u
if [ -f "${BUNDLE_DIR}/install/setup.bash" ]; then
  # shellcheck disable=SC1091
  source "${BUNDLE_DIR}/install/setup.bash" || echo "env.sh: warning: sourcing ${BUNDLE_DIR}/install/setup.bash failed" >&2
elif [ -f /opt/ros/humble/setup.bash ]; then
  echo "env.sh: warning: bundled install/setup.bash not found; falling back to /opt/ros/humble" >&2
  # shellcheck disable=SC1091
  source /opt/ros/humble/setup.bash || echo "env.sh: warning: sourcing /opt/ros/humble/setup.bash failed" >&2
else
  echo "env.sh: warning: no ROS prefix found (neither the bundle's install/ nor /opt/ros/humble)" >&2
fi
set -u

# aimdk_msgs typesupport: the aimdk_msgs libraries compiled into this bundle were built against
# the build host's ROS Humble, which links libfastcdr.so.1, while PC2's ROS Humble links
# libfastcdr.so.2 (Fast DDS 2.14). Both use the same sonames for aimdk_msgs itself, so the
# bundle's copies would be chosen and then fail to load with "Could not load library
# libaimdk_msgs__rosidl_typesupport_fastrtps_cpp.so: libfastcdr.so.1: cannot open shared object
# file". The robot ships its own vendor-built prebuilt for exactly this ROS, so it is put ahead
# of the bundle's copies. Override with X2_VENDOR_AIMDK_PREBUILT if it lives elsewhere.
VENDOR_AIMDK_PREBUILT="${X2_VENDOR_AIMDK_PREBUILT:-/home/agi/aimdk/src/aimdk_msgs/prebuilt_aarch64}"
if [ -d "${VENDOR_AIMDK_PREBUILT}/lib" ]; then
  export LD_LIBRARY_PATH="${VENDOR_AIMDK_PREBUILT}/lib:${LD_LIBRARY_PATH:-}"
  export AMENT_PREFIX_PATH="${VENDOR_AIMDK_PREBUILT}:${AMENT_PREFIX_PATH:-}"
  echo "env.sh: aimdk_msgs typesupport from ${VENDOR_AIMDK_PREBUILT}/lib (vendor build for this robot's ROS)"
else
  echo "env.sh: warning: no vendor aimdk_msgs prebuilt at ${VENDOR_AIMDK_PREBUILT}; using the bundle's" >&2
  echo "env.sh: warning: copies, which need libfastcdr.so.1 and will fail on a robot with Fast DDS 2.x" >&2
fi

echo "env.sh: bundle dir ${BUNDLE_DIR}"
echo "env.sh: ROS_DISTRO=${ROS_DISTRO:-unset} RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION:-unset}"
