// Synthetic snapshot-reader tests for the simulation-only D5 state provider.
//
// These tests exercise DiffusionSimSnapshotReader without a simulator: they write raw
// fixed-layout packets into a private temporary file and assert every rejection the reader
// claims (torn, malformed, stale, future, duplicate, identity, trial, body-name and
// non-finite cases) plus one accepted coherent snapshot.
//
// Fixtures live under X2_D5_TEST_TMPDIR when set, otherwise under the system temporary
// directory.  The fixture directory is removed when the test finishes.

#include "x2_rl_deploy_controller/diffusion_sim_provider.h"

#include <fcntl.h>
#include <time.h>
#include <unistd.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "x2_diffusion_snapshot.h"

namespace {

int g_checks = 0;
int g_failures = 0;

void Check(bool condition, const std::string& what) {
  ++g_checks;
  std::cout << "  [" << (condition ? "PASS" : "FAIL") << "] " << what << '\n';
  if (!condition) { ++g_failures; }
}

x2::d5::MonotonicTimeUs NowUs() {
  struct timespec ts {};
  ::clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<x2::d5::MonotonicTimeUs>(ts.tv_sec) * 1000000 +
         static_cast<x2::d5::MonotonicTimeUs>(ts.tv_nsec) / 1000;
}

const std::array<std::string, x2::d5::kBodyCount>& ContractBodyNames() {
  static const std::array<std::string, x2::d5::kBodyCount> names = {
      "pelvis",
      "left_hip_roll_link",
      "left_knee_link",
      "left_ankle_roll_link",
      "right_hip_roll_link",
      "right_knee_link",
      "right_ankle_roll_link",
      "torso_link",
      "left_shoulder_roll_link",
      "left_elbow_link",
      "left_wrist_yaw_link",
      "left_wrist_pitch_link",
      "left_wrist_roll_link",
      "right_shoulder_roll_link",
      "right_elbow_link",
      "right_wrist_yaw_link",
      "right_wrist_pitch_link",
      "right_wrist_roll_link",
      "head_yaw_link",
      "head_pitch_link",
  };
  return names;
}

std::string MakeTempDir() {
  const char* base = std::getenv("X2_D5_TEST_TMPDIR");
  std::string root = (base != nullptr && *base != '\0')
                         ? std::string(base)
                         : std::filesystem::temp_directory_path().string();
  std::string pattern = root + "/x2-d5-sim-test-XXXXXX";
  std::vector<char> buffer(pattern.begin(), pattern.end());
  buffer.push_back('\0');
  if (::mkdtemp(buffer.data()) == nullptr) {
    throw std::runtime_error("mkdtemp failed under " + root);
  }
  return std::string(buffer.data());
}

// Removes the fixture tree when the test scope ends, including on early return and throw.
class ScopedFixtureDir {
 public:
  explicit ScopedFixtureDir(const std::string& path) : path_(path) {}
  ~ScopedFixtureDir() {
    std::error_code ignored;
    std::filesystem::remove_all(path_, ignored);
  }
  ScopedFixtureDir(const ScopedFixtureDir&) = delete;
  ScopedFixtureDir& operator=(const ScopedFixtureDir&) = delete;

  const std::string& path() const { return path_; }

 private:
  std::string path_;
};

// Writes the whole fixed-layout packet to the file, truncating it to exactly one packet.
void WritePacket(const std::string& path, const X2D5SnapshotPacket& packet) {
  const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) { throw std::runtime_error("open fixture failed"); }
  if (::ftruncate(fd, static_cast<off_t>(sizeof(X2D5SnapshotPacket))) != 0) {
    ::close(fd);
    throw std::runtime_error("ftruncate fixture failed");
  }
  const ssize_t written = ::pwrite(fd, &packet, sizeof(packet), 0);
  ::close(fd);
  if (written != static_cast<ssize_t>(sizeof(packet))) {
    throw std::runtime_error("pwrite fixture failed");
  }
}

X2D5SnapshotPacket MakeValidPacket(std::uint64_t sample_id) {
  X2D5SnapshotPacket packet {};
  packet.magic = X2_D5_SNAPSHOT_MAGIC;
  packet.version = X2_D5_SNAPSHOT_VERSION;
  packet.size = static_cast<std::uint32_t>(sizeof(X2D5SnapshotPacket));
  packet.flags = 0;
  packet.sequence = 2;
  packet.capture_time_us = NowUs();
  packet.trial_generation = 3;
  packet.model_identity = 0x1122334455667788ull;
  std::strncpy(packet.model_name, "x2_suspended", X2_D5_SNAPSHOT_MODEL_NAME_CAP - 1);
  packet.model_identity_valid = 1;
  packet.sim_time_seconds = 1.25;
  packet.sim_step = 250;
  packet.sample_id = sample_id;
  packet.body_count = X2_D5_SNAPSHOT_BODY_COUNT;
  packet.root_position[0] = 0.1f;
  packet.root_position[1] = -0.2f;
  packet.root_position[2] = 0.9f;
  packet.root_quaternion_wxyz[0] = 1.0f;
  packet.root_linear_velocity_world[0] = 0.3f;
  packet.root_angular_velocity_world[2] = 0.5f;
  for (int i = 0; i < x2::d5::kBodyCount; ++i) {
    const std::string& name = ContractBodyNames()[static_cast<std::size_t>(i)];
    std::strncpy(packet.bodies[i].name, name.c_str(), X2_D5_SNAPSHOT_BODY_NAME_CAP - 1);
    packet.bodies[i].position_world[0] = static_cast<float>(i) + 0.5f;
    packet.bodies[i].position_world[1] = static_cast<float>(i) - 0.25f;
    packet.bodies[i].position_world[2] = 1.0f - static_cast<float>(i) * 0.01f;
    packet.bodies[i].linear_velocity_world[0] = static_cast<float>(i) * 0.1f;
    packet.bodies[i].linear_velocity_world[1] = -0.75f;
    packet.bodies[i].linear_velocity_world[2] = 0.125f;
  }
  return packet;
}

x2::d5::SimSnapshotReadConfig BaseConfig(const std::string& path) {
  x2::d5::SimSnapshotReadConfig config;
  config.snapshot_path = path;
  config.expected_body_names = ContractBodyNames();
  config.require_expected_body_names = true;
  config.max_age_us = 500000;
  config.max_future_skew_us = 0;
  return config;
}

// One Open/ReadLatest cycle that expects a specific failure.
void ExpectReject(const X2D5SnapshotPacket& packet, const std::string& path,
                  const x2::d5::SimSnapshotReadConfig& config, const std::string& what) {
  WritePacket(path, packet);
  x2::d5::DiffusionSimSnapshotReader reader;
  std::string error;
  if (!reader.Open(config, &error)) {
    Check(false, what + " (open failed: " + error + ")");
    return;
  }
  x2::d5::SimWorldSnapshot snapshot;
  error.clear();
  const bool ok = reader.ReadLatest(&snapshot, &error);
  Check(!ok && !error.empty(), what + " (error='" + error + "')");
}

}  // namespace

int main() {
  try {
    const ScopedFixtureDir fixture_dir(MakeTempDir());
    const std::string dir = fixture_dir.path();
    const std::string path = dir + "/snapshot.bin";
    std::cout << "fixture dir: " << dir << '\n';

    {  // Accepted coherent snapshot and body-order mapping.
      std::cout << "1) accepted snapshot\n";
      WritePacket(path, MakeValidPacket(10));
      x2::d5::DiffusionSimSnapshotReader reader;
      std::string error;
      const bool opened = reader.Open(BaseConfig(path), &error);
      Check(opened, "Open valid channel (" + error + ")");
      x2::d5::SimWorldSnapshot snapshot;
      const bool read_ok = reader.ReadLatest(&snapshot, &error);
      Check(read_ok, "ReadLatest valid packet (" + error + ")");
      Check(snapshot.sample_id == 10, "sample id copied");
      Check(snapshot.trial_generation == 3, "trial generation copied");
      Check(snapshot.model_identity == 0x1122334455667788ull, "model identity copied");
      Check(std::abs(snapshot.sim_time_seconds - 1.25) < 1e-12, "sim time copied");
      Check(snapshot.sim_step == 250, "sim step copied");
      Check(snapshot.source_frame == 0, "stable simulator-world frame tag, not sim step");
      Check(std::abs(snapshot.state.root_position[0] - 0.1f) < 1e-7f &&
                std::abs(snapshot.state.root_position[2] - 0.9f) < 1e-7f,
            "root position copied");
      Check(snapshot.state.root_quaternion_wxyz[0] == 1.0f, "root quaternion wxyz copied");
      Check(std::abs(snapshot.state.root_linear_velocity[0] - 0.3f) < 1e-7f,
            "root linear velocity copied");
      Check(std::abs(snapshot.state.root_angular_velocity[2] - 0.5f) < 1e-7f,
            "root angular velocity copied");
      bool bodies_ok = true;
      for (int i = 0; i < x2::d5::kBodyCount; ++i) {
        if (snapshot.body_names[static_cast<std::size_t>(i)] !=
            ContractBodyNames()[static_cast<std::size_t>(i)]) {
          bodies_ok = false;
        }
        if (std::abs(snapshot.state.body_positions[static_cast<std::size_t>(i)][0] -
                     (static_cast<float>(i) + 0.5f)) > 1e-7f) {
          bodies_ok = false;
        }
        if (std::abs(snapshot.state.body_linear_velocities[static_cast<std::size_t>(i)][1] +
                     0.75f) > 1e-7f) {
          bodies_ok = false;
        }
      }
      Check(bodies_ok, "all 20 body names, positions and link-origin velocities in order");

      // Duplicate: the same sample id must not be accepted twice.
      x2::d5::SimWorldSnapshot second;
      std::string duplicate_error;
      const bool duplicate_ok = reader.ReadLatest(&second, &duplicate_error);
      Check(!duplicate_ok, "duplicate sample rejected (" + duplicate_error + ")");

      // A newer sample on the same channel is accepted again.
      WritePacket(path, MakeValidPacket(11));
      x2::d5::SimWorldSnapshot third;
      const bool newer_ok = reader.ReadLatest(&third, &error);
      Check(newer_ok, "newer sample accepted (" + error + ")");
      reader.Close();
    }

    {  // Lane start reads the channel for liveness, then warmup reads it again immediately.  When
       // the simulator did not step between the two reads, the second read sees the same sample
       // id.  That must not be a lane failure: a liveness read consumes nothing, so it must leave
       // the sample identity for the consuming read that follows.
      std::cout << "1b) liveness read then consuming read of the same sample\n";
      const std::string path = dir + "/liveness_packet.bin";
      WritePacket(path, MakeValidPacket(40));
      x2::d5::DiffusionSimSnapshotReader reader;
      std::string error;
      Check(reader.Open(BaseConfig(path), &error), "liveness reader opens (" + error + ")");
      x2::d5::SimWorldSnapshot live;
      const bool liveness_ok = reader.ReadLiveness(&live, &error);
      Check(liveness_ok, "liveness read accepts the current sample (" + error + ")");
      Check(live.sample_id == 40, "liveness read returns the sample it read");
      x2::d5::SimWorldSnapshot consumed;
      const bool consume_ok = reader.ReadLatest(&consumed, &error);
      Check(consume_ok, "the consuming read after a liveness read accepts the same sample (" + error + ")");
      x2::d5::SimWorldSnapshot again;
      const bool second_consume = reader.ReadLatest(&again, &error);
      Check(!second_consume, "a consuming read still rejects a reused sample (" + error + ")");
      WritePacket(path, MakeValidPacket(41));
      const bool next_ok = reader.ReadLatest(&again, &error);
      Check(next_ok, "the next sample is accepted (" + error + ")");
      reader.Close();
    }

    {  // Open-time configuration failures.
      std::cout << "2) open failures\n";
      x2::d5::DiffusionSimSnapshotReader reader;
      std::string error;
      x2::d5::SimSnapshotReadConfig empty = BaseConfig(path);
      empty.snapshot_path.clear();
      Check(!reader.Open(empty, &error), "empty path rejected");

      x2::d5::SimSnapshotReadConfig missing = BaseConfig(dir + "/absent.bin");
      Check(!reader.Open(missing, &error), "missing channel rejected");

      x2::d5::SimSnapshotReadConfig blank = BaseConfig(path);
      blank.expected_body_names[4].clear();
      Check(!reader.Open(blank, &error), "empty expected body name rejected");

      WritePacket(path, MakeValidPacket(20));
      const int fd = ::open(path.c_str(), O_RDWR);
      if (fd < 0 || ::ftruncate(fd, 16) != 0) {
        ::close(fd);
        Check(false, "could not shorten fixture file");
      } else {
        ::close(fd);
        Check(!reader.Open(BaseConfig(path), &error), "short channel rejected");
      }
      WritePacket(path, MakeValidPacket(21));
    }

    {  // Malformed packet fields.
      std::cout << "3) malformed packet checks\n";
      X2D5SnapshotPacket packet = MakeValidPacket(30);
      packet.magic = 0;
      ExpectReject(packet, path, BaseConfig(path), "bad magic rejected");

      packet = MakeValidPacket(31);
      packet.version = 99;
      ExpectReject(packet, path, BaseConfig(path), "bad version rejected");

      packet = MakeValidPacket(32);
      packet.size = 12;
      ExpectReject(packet, path, BaseConfig(path), "bad size field rejected");

      packet = MakeValidPacket(33);
      packet.flags = X2_D5_SNAPSHOT_FLAG_INVALIDATED;
      ExpectReject(packet, path, BaseConfig(path), "invalidated packet rejected");

      packet = MakeValidPacket(34);
      packet.model_identity_valid = 0;
      ExpectReject(packet, path, BaseConfig(path), "unresolved model identity rejected");

      packet = MakeValidPacket(35);
      packet.body_count = 19;
      ExpectReject(packet, path, BaseConfig(path), "short body count rejected");

      packet = MakeValidPacket(36);
      std::memset(packet.bodies[7].name, 'x', X2_D5_SNAPSHOT_BODY_NAME_CAP);
      ExpectReject(packet, path, BaseConfig(path), "unterminated body name rejected");

      packet = MakeValidPacket(37);
      std::strncpy(packet.bodies[7].name, "wrong_link", X2_D5_SNAPSHOT_BODY_NAME_CAP - 1);
      ExpectReject(packet, path, BaseConfig(path), "mismatched body name rejected");

      packet = MakeValidPacket(38);
      packet.root_quaternion_wxyz[0] = 0.0f;
      packet.root_quaternion_wxyz[1] = 0.0f;
      packet.root_quaternion_wxyz[2] = 0.0f;
      packet.root_quaternion_wxyz[3] = 0.0f;
      ExpectReject(packet, path, BaseConfig(path), "non-normalized root quaternion rejected");

      packet = MakeValidPacket(39);
      packet.root_linear_velocity_world[1] = std::numeric_limits<float>::quiet_NaN();
      ExpectReject(packet, path, BaseConfig(path), "non-finite root value rejected");

      packet = MakeValidPacket(40);
      packet.bodies[12].linear_velocity_world[2] = std::numeric_limits<float>::infinity();
      ExpectReject(packet, path, BaseConfig(path), "non-finite body value rejected");
    }

    {  // Identity, trial and time validation.
      std::cout << "4) identity, trial and time checks\n";
      X2D5SnapshotPacket packet = MakeValidPacket(50);
      x2::d5::SimSnapshotReadConfig identity = BaseConfig(path);
      identity.require_expected_model_identity = true;
      identity.expected_model_identity = 7;
      ExpectReject(packet, path, identity, "model identity mismatch rejected");

      packet = MakeValidPacket(51);
      x2::d5::SimSnapshotReadConfig trial = BaseConfig(path);
      trial.require_expected_trial_generation = true;
      trial.expected_trial_generation = 8;
      ExpectReject(packet, path, trial, "trial generation mismatch rejected");

      packet = MakeValidPacket(52);
      packet.capture_time_us = NowUs() - 2000000;
      ExpectReject(packet, path, BaseConfig(path), "stale snapshot rejected");

      packet = MakeValidPacket(53);
      packet.capture_time_us = NowUs() + 1000000;
      ExpectReject(packet, path, BaseConfig(path), "future-skewed snapshot rejected");
    }

    {  // Torn read: an odd sequence means a publish is in progress.
      std::cout << "5) torn read checks\n";
      X2D5SnapshotPacket packet = MakeValidPacket(60);
      packet.sequence = 3;  // odd
      WritePacket(path, packet);
      x2::d5::DiffusionSimSnapshotReader reader;
      std::string error;
      const bool opened = reader.Open(BaseConfig(path), &error);
      Check(opened, "Open for torn test (" + error + ")");
      x2::d5::SimWorldSnapshot snapshot;
      const bool torn_ok = reader.ReadLatest(&snapshot, &error);
      Check(!torn_ok, "odd sequence rejected as torn (" + error + ")");
      // A complete publish recovers.
      WritePacket(path, MakeValidPacket(61));
      const bool recovered = reader.ReadLatest(&snapshot, &error);
      Check(recovered, "coherent publish accepted after torn (" + error + ")");
      reader.Close();
    }

    std::cout << (g_failures == 0 ? "SIM PROVIDER TESTS PASSED" : "SIM PROVIDER TESTS FAILED")
              << " (" << g_checks << " checks, " << g_failures << " failures)\n";
    return g_failures == 0 ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "fatal: " << error.what() << '\n';
    return 2;
  }
}
