# x2-cross-aarch64 — arm64 target-build image for the X2 policy controller.
#
# Runs an Ubuntu 22.04 arm64 userspace under QEMU on the x86-64 workstation, so the
# controller builds with the native aarch64 compiler against the same Ubuntu 22.04 /
# ROS 2 Humble ABI as PC2. This is a *build* image: it contains toolchain + runtime
# libraries, but never the simulator, MuJoCo, X11/GL, CUDA/TensorRT, or the policy ONNX.
#
# Build via ../cross-aarch64/build-image.sh (passes proxy + UID/GID build args).

# Base is pinned to the arm64 variant digest so the legacy builder pulls exactly the
# arm64 image (verified: `RUN uname -m` executes under QEMU and prints aarch64).
FROM --platform=linux/arm64 ubuntu:22.04@sha256:1cc7bb38a74c0e126716646e47c0b3c5c139547d386d5ff7a64cf3ea316ca523

ARG DEBIAN_FRONTEND=noninteractive
ARG USERNAME=crossdev
ARG USER_UID=1001
ARG USER_GID=1001

# Package mirrors. The TUNA mirrors measured fast from this host for the x86 image;
# they carry arm64 too. NOTE: the arm64 base image's apt sources point at
# ports.ubuntu.com (ubuntu-ports), not archive.ubuntu.com — both are rewritten to
# TUNA. The Ubuntu mirror must be plain *http* (no CA bundle in the base image);
# the ROS mirror is https once ca-certificates exists.
ARG UBUNTU_MIRROR=http://mirrors.tuna.tsinghua.edu.cn/ubuntu
ARG UBUNTU_PORTS_MIRROR=http://mirrors.tuna.tsinghua.edu.cn/ubuntu-ports
ARG ROS_APT_MIRROR=https://mirrors.tuna.tsinghua.edu.cn/ros2/ubuntu

ENV LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    TZ=Asia/Shanghai \
    ROS_DISTRO=humble

# --- apt base + toolchain + runtime libs needed to *link* the controller ---------
# The controller links yaml-cpp, Eigen3 and onnxruntime at build time; the target
# binary needs the same .so present at run time on PC2 (Ubuntu 22.04 ships them).
# gflags is a documented AimDK dependency; it is not linked by the controller but is
# harmless to include and matches the SDK's documented requirements.
RUN set -eux; \
    sed -i -e "s|http://archive.ubuntu.com/ubuntu|${UBUNTU_MIRROR}|g" \
           -e "s|http://security.ubuntu.com/ubuntu|${UBUNTU_MIRROR}|g" \
           -e "s|http://ports.ubuntu.com/ubuntu-ports|${UBUNTU_PORTS_MIRROR}|g" \
           /etc/apt/sources.list; \
    apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl gnupg lsb-release sudo git vim less \
      build-essential cmake ninja-build pkg-config file binutils rsync tar \
      python3 python3-pip python3-venv python3-dev python3-yaml \
      libyaml-cpp-dev libeigen3-dev libgflags-dev \
      locales tzdata \
    && rm -rf /var/lib/apt/lists/*

# --- python tooling for offline verification/manifest (not a runtime dep) ---------
RUN python3 -m pip install --no-cache-dir 'onnx==1.17.0' && python3 -c 'import onnx; print("onnx", onnx.__version__)'

# --- ROS 2 apt source -------------------------------------------------------------
RUN set -eux; \
    ver="$(curl -fsSL https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest \
            | grep -F '"tag_name"' | head -1 | cut -d'"' -f4 || true)"; \
    if [ -n "${ver:-}" ]; then \
      curl -fsSL -o /tmp/ros2-apt-source.deb \
        "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ver}/ros2-apt-source_${ver}.jammy_all.deb" \
        && dpkg -i /tmp/ros2-apt-source.deb || true; \
    fi; \
    if [ ! -s /usr/share/keyrings/ros-archive-keyring.gpg ]; then \
      curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
        -o /usr/share/keyrings/ros-archive-keyring.gpg; \
    fi; \
    rm -f /etc/apt/sources.list.d/ros2.list /etc/apt/sources.list.d/ros2.sources; \
    printf 'deb [arch=%s signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] %s jammy main\n' \
      "$(dpkg --print-architecture)" "${ROS_APT_MIRROR}" > /etc/apt/sources.list.d/ros2.list; \
    cat /etc/apt/sources.list.d/ros2.list

# --- ROS 2 Humble build/runtime subset --------------------------------------------
# Fast DDS is Humble's default RMW and matches the real robot's observed default.
# Cyclone DDS, joy, grid-map and the simulator packages are deliberately NOT installed.
RUN apt-get update && apt-get install -y \
      ros-humble-ros-base \
      ros-dev-tools \
      ros-humble-ros2cli \
      ros-humble-rclpy \
      ros-humble-rclcpp \
      ros-humble-sensor-msgs \
      ros-humble-nav-msgs \
      ros-humble-rmw-fastrtps-cpp \
      ros-humble-rosidl-default-generators \
    && rm -rf /var/lib/apt/lists/*

# --- ONNX Runtime 1.23.2 (aarch64) ------------------------------------------------
# Downloaded on the host into cross-aarch64/.cache/ and verified by checksums.txt,
# then copied into the image. The upstream aarch64 tarball ships its own CMake config
# (unlike the x86 tarball referenced by the SDK README), so find_package(onnxruntime)
# works with CMAKE_PREFIX_PATH=/opt/onnxruntime-1.23.2.
ARG ONNXRUNTIME_SHA256=7c63c73560ed76b1fac6cff8204ffe34fe180e70d6582b5332ec094810241e5c
COPY .cache/onnxruntime-linux-aarch64-1.23.2.tgz /tmp/onnxruntime.tgz
RUN set -eux; \
    echo "${ONNXRUNTIME_SHA256}  /tmp/onnxruntime.tgz" | sha256sum -c -; \
    tar -xzf /tmp/onnxruntime.tgz -C /opt; \
    mv /opt/onnxruntime-linux-aarch64-1.23.2 /opt/onnxruntime-1.23.2; \
    rm -f /tmp/onnxruntime.tgz; \
    # The upstream aarch64 CMake targets reference "${prefix}/lib64/libonnxruntime.so"
    # and "${prefix}/include/onnxruntime", but the archive ships libs under lib/ and
    # headers directly under include/. Provide both links so find_package(onnxruntime)
    # resolves.
    ln -sfn lib /opt/onnxruntime-1.23.2/lib64; \
    ln -sfn . /opt/onnxruntime-1.23.2/include/onnxruntime; \
    ldconfig; \
    ls -la /opt/onnxruntime-1.23.2/lib/libonnxruntime.so* /opt/onnxruntime-1.23.2/lib/cmake/onnxruntime/

# --- build/verify tooling inside the image ----------------------------------------
COPY container/ /opt/cross/container/
RUN chmod +x /opt/cross/container/*.sh

# --- ROS environment for every login shell -----------------------------------------
# Written as root (before the USER switch): under QEMU user-mode emulation the
# setuid bit on sudo does not take effect, so the previous ordering (sudo as the
# non-root user) failed with 'effective uid is not 0'. Direct file writes as root
# avoid sudo entirely. The container scripts also source setup.bash explicitly.
RUN printf '%s\n' 'source /opt/ros/humble/setup.bash' > /etc/profile.d/ros2-humble.sh; \
    chmod 0644 /etc/profile.d/ros2-humble.sh

# --- non-root user matching the host UID/GID (so /work files stay yours) ----------
RUN set -eux; \
    if getent group "${USER_GID}" >/dev/null; then \
      gname="$(getent group "${USER_GID}" | cut -d: -f1)"; \
    else \
      groupadd --gid "${USER_GID}" "${USERNAME}"; gname="${USERNAME}"; \
    fi; \
    if getent passwd "${USER_UID}" >/dev/null; then \
      uname_existing="$(getent passwd "${USER_UID}" | cut -d: -f1)"; \
      usermod -l "${USERNAME}" -d "/home/${USERNAME}" -m "${uname_existing}" || true; \
      usermod -g "${USER_GID}" "${USERNAME}"; \
    else \
      useradd --uid "${USER_UID}" --gid "${gname}" -m -s /bin/bash "${USERNAME}"; \
    fi; \
    mkdir -p /work && chown "${USERNAME}:${gname}" /work

USER ${USERNAME}
WORKDIR /work
RUN printf '%s\n' 'source /opt/ros/humble/setup.bash' >> "/home/${USERNAME}/.bashrc"

CMD ["sleep", "infinity"]
