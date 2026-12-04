// Simulation-only measured-state provider.
//
// This reader consumes the read-only coherent snapshot that shim/bandhook.c publishes for the
// vendor simulator (see shim/include/x2_diffusion_snapshot.h).  It owns no physics, no
// estimator and no hardware path: hardware selection belongs to the integration layer, and
// this class does not read the ~20 Hz harness state file.
//
// The build must place the frozen packet header on the include path (for example the shim
// include directory that also holds the committed MuJoCo headers).

#include "x2_rl_deploy_controller/diffusion_sim_provider.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cmath>
#include <cstring>

#include "x2_diffusion_snapshot.h"
#include "x2_rl_deploy_controller/detail/numeric_checks.h"

namespace x2::d5 {
namespace {

using x2::detail::AllFinite;
using x2::detail::MonotonicNowUs;

constexpr int kMaxReadAttempts = 8;

bool Fail(std::string* error, const std::string& message) {
  if (error != nullptr) { *error = message; }
  return false;
}

// A bounded, NUL-terminated view of a fixed-capacity character array.
std::string BoundedName(const char* field, std::size_t cap) {
  std::size_t length = 0;
  while (length < cap && field[length] != '\0') { ++length; }
  return std::string(field, length);
}

bool BodyNamesNullTerminated(const X2D5SnapshotPacket& packet) {
  for (std::uint32_t i = 0; i < X2_D5_SNAPSHOT_BODY_COUNT; ++i) {
    bool terminated = false;
    for (std::size_t k = 0; k < X2_D5_SNAPSHOT_BODY_NAME_CAP; ++k) {
      if (packet.bodies[i].name[k] == '\0') {
        terminated = true;
        break;
      }
    }
    if (!terminated) { return false; }
  }
  return true;
}

}  // namespace

struct DiffusionSimSnapshotReader::Impl
{
  SimSnapshotReadConfig config;
  int fd{-1};
  void* mapping{nullptr};
  std::size_t mapping_bytes{0};
  bool open{false};
  std::uint64_t last_sample_id{0};

  void Unmap() {
    if (mapping != nullptr) {
      ::munmap(mapping, mapping_bytes);
      mapping = nullptr;
    }
    mapping_bytes = 0;
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
    open = false;
  }
};

DiffusionSimSnapshotReader::DiffusionSimSnapshotReader() : impl_(std::make_unique<Impl>()) {}
DiffusionSimSnapshotReader::~DiffusionSimSnapshotReader() {
  if (impl_ != nullptr) { impl_->Unmap(); }
}
DiffusionSimSnapshotReader::DiffusionSimSnapshotReader(DiffusionSimSnapshotReader&&) noexcept =
    default;
DiffusionSimSnapshotReader& DiffusionSimSnapshotReader::operator=(
    DiffusionSimSnapshotReader&&) noexcept = default;

void DiffusionSimSnapshotReader::Close() {
  if (impl_ != nullptr) { impl_->Unmap(); }
}

bool DiffusionSimSnapshotReader::Open(const SimSnapshotReadConfig& config, std::string* error) {
  if (impl_ == nullptr) { return Fail(error, "snapshot reader is not constructed"); }
  impl_->Unmap();

  if (config.snapshot_path.empty()) {
    return Fail(error, "snapshot path is empty");
  }
  if (config.require_expected_body_names) {
    for (int i = 0; i < kBodyCount; ++i) {
      if (config.expected_body_names[static_cast<std::size_t>(i)].empty()) {
        return Fail(error, "expected body name is empty at index " + std::to_string(i));
      }
    }
  }
  if (config.max_age_us < 0) { return Fail(error, "max_age_us must not be negative"); }
  if (config.max_future_skew_us < 0) { return Fail(error, "max_future_skew_us must not be negative"); }

  const int fd = ::open(config.snapshot_path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return Fail(error, "cannot open snapshot channel: " + std::string(std::strerror(errno)));
  }
  struct stat info {};
  if (::fstat(fd, &info) != 0) {
    const std::string detail = std::strerror(errno);
    ::close(fd);
    return Fail(error, "cannot stat snapshot channel: " + detail);
  }
  const std::size_t expected = sizeof(X2D5SnapshotPacket);
  if (static_cast<std::size_t>(info.st_size) != expected) {
    ::close(fd);
    return Fail(error, "snapshot size mismatch: file is " + std::to_string(info.st_size) +
                           " bytes, expected " + std::to_string(expected));
  }
  void* mapping = ::mmap(nullptr, expected, PROT_READ, MAP_SHARED, fd, 0);
  if (mapping == MAP_FAILED) {
    const std::string detail = std::strerror(errno);
    ::close(fd);
    return Fail(error, "cannot map snapshot channel: " + detail);
  }

  impl_->config = config;
  impl_->fd = fd;
  impl_->mapping = mapping;
  impl_->mapping_bytes = expected;
  impl_->last_sample_id = config.last_sample_id;
  impl_->open = true;
  if (error != nullptr) { error->clear(); }
  return true;
}

bool DiffusionSimSnapshotReader::ReadLatest(SimWorldSnapshot* snapshot, std::string* error) {
  return ReadInternal(snapshot, error, /*consume=*/true);
}

bool DiffusionSimSnapshotReader::ReadLiveness(SimWorldSnapshot* snapshot, std::string* error) {
  return ReadInternal(snapshot, error, /*consume=*/false);
}

bool DiffusionSimSnapshotReader::ReadInternal(SimWorldSnapshot* snapshot, std::string* error,
                                              bool consume) {
  if (impl_ == nullptr || !impl_->open) {
    return Fail(error, "snapshot reader is not open");
  }
  if (snapshot == nullptr) { return Fail(error, "snapshot output is null"); }

  const auto* shared = static_cast<const X2D5SnapshotPacket*>(impl_->mapping);
  X2D5SnapshotPacket packet {};
  bool coherent = false;
  for (int attempt = 0; attempt < kMaxReadAttempts; ++attempt) {
    const std::uint64_t before =
        __atomic_load_n(reinterpret_cast<const std::uint64_t*>(&shared->sequence), __ATOMIC_ACQUIRE);
    if ((before & 1u) != 0u) { continue; }  // writer is mid-publish
    std::memcpy(&packet, shared, sizeof(packet));
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    const std::uint64_t after =
        __atomic_load_n(reinterpret_cast<const std::uint64_t*>(&shared->sequence), __ATOMIC_ACQUIRE);
    if (before == after && (after & 1u) == 0u) {
      coherent = true;
      break;
    }
  }
  if (!coherent) { return Fail(error, "torn snapshot read"); }

  if (packet.magic != X2_D5_SNAPSHOT_MAGIC) {
    return Fail(error, "snapshot magic mismatch");
  }
  if (packet.version != X2_D5_SNAPSHOT_VERSION) {
    return Fail(error, "snapshot version mismatch: got " + std::to_string(packet.version));
  }
  if (packet.size != sizeof(X2D5SnapshotPacket)) {
    return Fail(error, "snapshot layout mismatch: got size " + std::to_string(packet.size));
  }
  if ((packet.flags & X2_D5_SNAPSHOT_FLAG_INVALIDATED) != 0u) {
    return Fail(error, "snapshot is invalidated");
  }
  if (packet.model_identity_valid == 0) {
    return Fail(error, "snapshot model identity is unresolved");
  }
  if (packet.body_count != X2_D5_SNAPSHOT_BODY_COUNT) {
    return Fail(error, "snapshot body count mismatch: got " + std::to_string(packet.body_count));
  }
  if (!BodyNamesNullTerminated(packet)) {
    return Fail(error, "snapshot body name is not terminated");
  }
  if (impl_->config.require_expected_model_identity &&
      packet.model_identity != impl_->config.expected_model_identity) {
    return Fail(error, "snapshot model identity mismatch");
  }
  if (impl_->config.require_expected_trial_generation &&
      packet.trial_generation != impl_->config.expected_trial_generation) {
    return Fail(error, "snapshot trial generation mismatch");
  }
  if (!AllFinite(packet.root_position, 3) ||
      !AllFinite(packet.root_quaternion_wxyz, 4) ||
      !AllFinite(packet.root_linear_velocity_world, 3) ||
      !AllFinite(packet.root_angular_velocity_world, 3)) {
    return Fail(error, "snapshot root contains non-finite values");
  }
  const float quaternion_norm = std::sqrt(
      packet.root_quaternion_wxyz[0] * packet.root_quaternion_wxyz[0] +
      packet.root_quaternion_wxyz[1] * packet.root_quaternion_wxyz[1] +
      packet.root_quaternion_wxyz[2] * packet.root_quaternion_wxyz[2] +
      packet.root_quaternion_wxyz[3] * packet.root_quaternion_wxyz[3]);
  if (!std::isfinite(quaternion_norm) || quaternion_norm < 0.5f || quaternion_norm > 1.5f) {
    return Fail(error, "snapshot root quaternion is not normalized");
  }
  for (std::uint32_t i = 0; i < X2_D5_SNAPSHOT_BODY_COUNT; ++i) {
    if (!AllFinite(packet.bodies[i].position_world, 3) ||
        !AllFinite(packet.bodies[i].linear_velocity_world, 3)) {
      return Fail(error, "snapshot body contains non-finite values");
    }
  }
  if (impl_->config.require_expected_body_names) {
    for (std::uint32_t i = 0; i < X2_D5_SNAPSHOT_BODY_COUNT; ++i) {
      const std::string actual = BoundedName(packet.bodies[i].name, X2_D5_SNAPSHOT_BODY_NAME_CAP);
      const std::string& expected = impl_->config.expected_body_names[i];
      if (actual != expected) {
        return Fail(error, "snapshot body name mismatch at index " + std::to_string(i) + ": got '" +
                               actual + "', expected '" + expected + "'");
      }
    }
  }

  const MonotonicTimeUs now = MonotonicNowUs();
  const MonotonicTimeUs age = now - packet.capture_time_us;
  if (age > impl_->config.max_age_us) {
    return Fail(error, "stale snapshot: age " + std::to_string(age) + " us exceeds " +
                           std::to_string(impl_->config.max_age_us) + " us");
  }
  if (age < -impl_->config.max_future_skew_us) {
    return Fail(error, "future-skewed snapshot: capture time is " + std::to_string(-age) +
                           " us ahead of the reader clock");
  }
  if (consume && packet.sample_id <= impl_->last_sample_id) {
    return Fail(error, "duplicate snapshot: sample id " + std::to_string(packet.sample_id) +
                           " is not newer than " + std::to_string(impl_->last_sample_id));
  }

  SimWorldSnapshot result;
  for (int i = 0; i < 3; ++i) {
    result.state.root_position[static_cast<std::size_t>(i)] = packet.root_position[i];
    result.state.root_linear_velocity[static_cast<std::size_t>(i)] =
        packet.root_linear_velocity_world[i];
    result.state.root_angular_velocity[static_cast<std::size_t>(i)] =
        packet.root_angular_velocity_world[i];
  }
  for (int i = 0; i < 4; ++i) {
    result.state.root_quaternion_wxyz[static_cast<std::size_t>(i)] =
        packet.root_quaternion_wxyz[i];
  }
  for (int i = 0; i < kBodyCount; ++i) {
    for (int k = 0; k < 3; ++k) {
      result.state.body_positions[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] =
          packet.bodies[i].position_world[k];
      result.state.body_linear_velocities[static_cast<std::size_t>(i)]
                                         [static_cast<std::size_t>(k)] =
          packet.bodies[i].linear_velocity_world[k];
    }
    result.body_names[static_cast<std::size_t>(i)] =
        BoundedName(packet.bodies[i].name, X2_D5_SNAPSHOT_BODY_NAME_CAP);
  }
  result.sim_time_seconds = packet.sim_time_seconds;
  result.sim_step = packet.sim_step;
  result.capture_time_us = packet.capture_time_us;
  result.sample_id = packet.sample_id;
  result.trial_generation = packet.trial_generation;
  result.model_identity = packet.model_identity;
  // Stable simulator-world coordinate-frame tag. Sample/tick/trial IDs remain separate.
  result.source_frame = 0;

  *snapshot = result;
  // Only a consuming read moves the identity: a liveness read must not make the next consuming
  // read reject the sample it has just observed.
  if (consume) impl_->last_sample_id = packet.sample_id;
  if (error != nullptr) { error->clear(); }
  return true;
}

}  // namespace x2::d5
