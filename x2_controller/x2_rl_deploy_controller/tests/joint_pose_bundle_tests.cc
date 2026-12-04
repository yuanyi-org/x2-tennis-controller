// Joint-pose bundle closure proof: one descriptor, its declared bytes and every refusal the
// closure documents.  The fixture is written by this file into a process-private scratch
// directory, so the suite needs no prepared asset store.  The tracker graph is a minimal
// protobuf-encoded ONNX model that carries the one metadata value the closure reads
// (`motion_lookahead_steps`); no node executes and no provider is created beyond the default CPU
// session the closure itself opens.
//
// All failures are explicit: the process returns non-zero when any check failed.

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include <unistd.h>
#include <yaml-cpp/yaml.h>

#include "x2_rl_deploy_controller/diffusion_flow_grid.h"
#include "x2_rl_deploy_controller/joint_pose_bundle.h"
#include "test_support.h"

using x2_test::failures;
using namespace x2::joint_pose;

namespace fs = std::filesystem;

namespace
{

bool Contains(const std::string &haystack, const std::string &needle)
{
  return haystack.find(needle) != std::string::npos;
}

bool IsHex64(const std::string &value)
{
  if (value.size() != 64) return false;
  return std::all_of(value.begin(), value.end(), [](unsigned char c) { return std::isxdigit(c) != 0; });
}

// ---------------------------------------------------------------------------
// A self-contained SHA-256, because the descriptor must declare the real digest of each asset.
// The closure verifies exactly this digest, so the fixture cannot use a placeholder.
// ---------------------------------------------------------------------------

class Sha256
{
 public:
  void Update(const std::uint8_t *data, std::size_t length)
  {
    bits_ += static_cast<std::uint64_t>(length) * 8U;
    while (length != 0) {
      const std::size_t take = std::min(length, block_.size() - used_);
      std::copy(data, data + take, block_.begin() + static_cast<std::ptrdiff_t>(used_));
      used_ += take;
      data += take;
      length -= take;
      if (used_ == block_.size()) {
        Transform(block_.data());
        used_ = 0;
      }
    }
  }

  std::string Hex()
  {
    const std::uint64_t bits = bits_;
    const std::uint8_t one = 0x80;
    const std::uint8_t zero = 0;
    Update(&one, 1);
    while (used_ != 56) Update(&zero, 1);
    std::uint8_t length[8];
    for (int i = 0; i < 8; ++i) length[i] = static_cast<std::uint8_t>(bits >> (56 - 8 * i));
    Update(length, sizeof(length));
    static const char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (const std::uint32_t word : state_) {
      for (int shift = 28; shift >= 0; shift -= 4) out.push_back(kHex[(word >> shift) & 0x0FU]);
    }
    return out;
  }

 private:
  static std::uint32_t Rotr(std::uint32_t value, int count)
  {
    return (value >> count) | (value << (32 - count));
  }

  void Transform(const std::uint8_t *data)
  {
    static constexpr std::uint32_t k[64] = {
      0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
      0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
      0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
      0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
      0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
      0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
      0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
      0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U};
    std::uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<std::uint32_t>(data[4 * i]) << 24) |
             (static_cast<std::uint32_t>(data[4 * i + 1]) << 16) |
             (static_cast<std::uint32_t>(data[4 * i + 2]) << 8) |
             static_cast<std::uint32_t>(data[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      w[i] = w[i - 16] + (Rotr(w[i - 15], 7) ^ Rotr(w[i - 15], 18) ^ (w[i - 15] >> 3)) + w[i - 7] +
             (Rotr(w[i - 2], 17) ^ Rotr(w[i - 2], 19) ^ (w[i - 2] >> 10));
    }
    std::uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
    std::uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
    for (int i = 0; i < 64; ++i) {
      const std::uint32_t t1 = h + (Rotr(e, 6) ^ Rotr(e, 11) ^ Rotr(e, 25)) + ((e & f) ^ ((~e) & g)) +
                               k[i] + w[i];
      const std::uint32_t t2 = (Rotr(a, 2) ^ Rotr(a, 13) ^ Rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
      h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
    state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
  }

  std::array<std::uint32_t, 8> state_{{0x6a09e667U,0xbb67ae85U,0x3c6ef372U,0xa54ff53aU,
                                        0x510e527fU,0x9b05688cU,0x1f83d9abU,0x5be0cd19U}};
  std::array<std::uint8_t, 64> block_{};
  std::size_t used_{0};
  std::uint64_t bits_{0};
};

std::string Sha256Hex(const std::string &bytes)
{
  Sha256 sha;
  if (!bytes.empty()) sha.Update(reinterpret_cast<const std::uint8_t *>(bytes.data()), bytes.size());
  return sha.Hex();
}

// ---------------------------------------------------------------------------
// A minimal ONNX model with one metadata entry.  The closure opens the tracker graph only to
// read `motion_lookahead_steps`, so the graph is one Identity node with one float input/output.
// ---------------------------------------------------------------------------

std::string Varint(std::uint64_t value)
{
  std::string out;
  while (value >= 0x80U) {
    out.push_back(static_cast<char>((value & 0x7FU) | 0x80U));
    value >>= 7;
  }
  out.push_back(static_cast<char>(value));
  return out;
}

void AppendLengthDelimited(std::string *out, int field, const std::string &payload)
{
  *out += Varint((static_cast<std::uint64_t>(field) << 3) | 2U);
  *out += Varint(payload.size());
  *out += payload;
}

void AppendVarintField(std::string *out, int field, std::uint64_t value)
{
  *out += Varint(static_cast<std::uint64_t>(field) << 3);
  *out += Varint(value);
}

std::string FloatTensorType()
{
  std::string tensor;
  AppendVarintField(&tensor, 1, 1);  // elem_type = FLOAT
  std::string shape;
  std::string dimension;
  AppendVarintField(&dimension, 1, 1);  // dim_value = 1
  AppendLengthDelimited(&shape, 1, dimension);
  AppendLengthDelimited(&tensor, 2, shape);
  std::string type;
  AppendLengthDelimited(&type, 1, tensor);
  return type;
}

std::string ValueInfo(const std::string &name)
{
  std::string value_info;
  AppendLengthDelimited(&value_info, 1, name);
  AppendLengthDelimited(&value_info, 2, FloatTensorType());
  return value_info;
}

std::string MinimalTrackerOnnx(int lookahead_steps)
{
  std::string node;
  AppendLengthDelimited(&node, 1, "x");
  AppendLengthDelimited(&node, 2, "y");
  AppendLengthDelimited(&node, 3, "identity");
  AppendLengthDelimited(&node, 4, "Identity");
  std::string graph;
  AppendLengthDelimited(&graph, 1, node);
  AppendLengthDelimited(&graph, 2, "joint_pose_tracker_fixture");
  AppendLengthDelimited(&graph, 11, ValueInfo("x"));
  AppendLengthDelimited(&graph, 12, ValueInfo("y"));
  std::string model;
  AppendVarintField(&model, 1, 8);  // ir_version
  std::string opset;
  AppendVarintField(&opset, 2, 13);  // version
  AppendLengthDelimited(&model, 8, opset);
  AppendLengthDelimited(&model, 7, graph);
  std::string metadata;
  AppendLengthDelimited(&metadata, 1, "motion_lookahead_steps");
  AppendLengthDelimited(&metadata, 2, std::to_string(lookahead_steps));
  AppendLengthDelimited(&model, 14, metadata);
  return model;
}

// ---------------------------------------------------------------------------
// Fixture
// ---------------------------------------------------------------------------

std::string ReadFile(const fs::path &path)
{
  std::ifstream input(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
}

void WriteFile(const fs::path &path, const std::string &bytes)
{
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

std::string StatsText()
{
  std::string text = "mean: [";
  for (int channel = 0; channel < kChannels; ++channel) {
    if (channel != 0) text += ", ";
    text += std::to_string(0.01 * channel);
  }
  text += "]\nstd: [";
  for (int channel = 0; channel < kChannels; ++channel) {
    if (channel != 0) text += ", ";
    text += std::to_string(0.5 + 0.01 * channel);
  }
  text += "]\n";
  return text;
}

std::string DescriptorText(const std::string &denoiser_sha, const std::string &stats_sha,
                           const std::string &tracker_sha, const std::string &recorded_sha)
{
  std::string text;
  text += "family: joint_pose_tracking\n";
  text += "schema_version: 1\n";
  text += "task:\n";
  text += "  denoiser_identity: denoiser_fixture\n";
  text += "  tracker_identity: tracker_fixture\n";
  text += "  dataset_identity: dataset_fixture\n";
  text += "  source_revision_x2: 0123456789abcdef\n";
  text += "  source_revision_mjlab: fedcba9876543210\n";
  text += "  mode: generated_reference\n";
  text += "dimensions:\n";
  text += "  channels: 68\n  window: 41\n  past: 8\n  lookahead_steps: 10\n";
  text += "  joint: 31\n  action: 31\n  observation: 226\n  control_period_seconds: 0.02\n";
  text += "channel_layout:\n";
  text += "  root_rot6d: [0, 6]\n  joint_positions: [6, 37]\n  joint_velocities: [37, 68]\n";
  text += "sampler:\n";
  text += "  method: euler_x0\n  max_level: 1000\n  steps: 6\n";
  text += "  levels: [1000, 833, 667, 500, 333, 167, 0]\n";
  text += "regeneration:\n  period_ticks: 16\n";
  text += "assets:\n";
  text += "  denoiser_onnx:\n    path: denoiser.onnx\n    sha256: " + denoiser_sha + "\n";
  text += "  reference_stats_json:\n    path: stats.yaml\n    sha256: " + stats_sha + "\n";
  text += "  tracker_onnx:\n    path: tracker.onnx\n    sha256: " + tracker_sha + "\n";
  text += "  recorded_reference_json:\n    path: recorded.yaml\n    sha256: " + recorded_sha + "\n";
  text += "defaults:\n";
  text += "  max_source_age_seconds: 0.5\n  history_gap_ticks: 2\n";
  text += "  exhaustion_fallback_ticks: 20\n  yaw_jump_warn_deg: 15.0\n";
  return text;
}

fs::path MakeFixture()
{
  const fs::path dir =
      fs::temp_directory_path() / ("x2_joint_pose_bundle_" + std::to_string(static_cast<long long>(::getpid())));
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir, ec);
  WriteFile(dir / "denoiser.onnx", "JOINT-POSE-DENOISER-FIXTURE-BYTES");
  WriteFile(dir / "stats.yaml", StatsText());
  WriteFile(dir / "tracker.onnx", MinimalTrackerOnnx(kLookaheadSteps));
  WriteFile(dir / "recorded.yaml", "recorded reference fixture bytes\n");
  const std::string descriptor =
      DescriptorText(Sha256Hex(ReadFile(dir / "denoiser.onnx")), Sha256Hex(ReadFile(dir / "stats.yaml")),
                     Sha256Hex(ReadFile(dir / "tracker.onnx")), Sha256Hex(ReadFile(dir / "recorded.yaml")));
  WriteFile(dir / "descriptor.json", descriptor);
  return dir;
}

void AcceptValidClosure(const fs::path &dir)
{
  ++x2_test::checks;
  const std::string descriptor_text = ReadFile(dir / "descriptor.json");
  JointPoseBundleContract parsed;
  std::string error;
  if (!ParseJointPoseBundleContract(descriptor_text, &parsed, &error)) {
    std::fprintf(stderr, "FAIL valid descriptor was rejected: %s\n", error.c_str());
    ++x2_test::failures;
    return;
  }
  CHECK(parsed.valid);
  CHECK(parsed.family == kJointPoseBundleFamily);
  CHECK(parsed.schema_version == kJointPoseBundleSchemaVersion);
  CHECK(parsed.task.mode == kJointPoseGeneratedMode);
  CHECK(parsed.channels == kChannels && parsed.window_rows == kWindowRows && parsed.past_steps == kPastSteps);
  CHECK(parsed.lookahead_steps == kLookaheadSteps && parsed.joint_count == kJointCount);
  CHECK(parsed.action_dim == kActionDim && parsed.observation_dim == kObservationDim);
  CHECK(parsed.control_period_seconds == kControlPeriodSeconds);
  CHECK(parsed.channel_layout[0][0] == 0 && parsed.channel_layout[0][1] == 6);
  CHECK(parsed.channel_layout[1][0] == 6 && parsed.channel_layout[1][1] == 37);
  CHECK(parsed.channel_layout[2][0] == 37 && parsed.channel_layout[2][1] == 68);
  CHECK(parsed.sampler_method == x2::d5::SamplerMethod::EULER_X0);
  CHECK(parsed.period_ticks == 16);
  CHECK(parsed.has_recorded_reference);

  JointPoseBundlePayload payload;
  CHECK(LoadJointPoseBundleClosure((dir / "descriptor.json").string(), dir.string(), &payload, &error));
  CHECK(payload.closure_verified);
  CHECK(payload.contract.valid);
  CHECK(IsHex64(payload.descriptor_sha256));
  CHECK(IsHex64(payload.denoiser_sha256) && IsHex64(payload.stats_sha256) && IsHex64(payload.tracker_sha256));
  CHECK(payload.denoiser_sha256 == payload.contract.denoiser_onnx.sha256);
  CHECK(payload.stats_sha256 == payload.contract.reference_stats_json.sha256);
  CHECK(payload.tracker_sha256 == payload.contract.tracker_onnx.sha256);
  CHECK(!payload.descriptor_bytes.empty() && !payload.denoiser_bytes.empty() && !payload.stats_bytes.empty());
  CHECK(!payload.tracker_bytes.empty());

  // The declared ladder must be the grid rebuilt from (max_level, steps).
  x2::d5::FlowGrid derived;
  CHECK(x2::d5::BuildFlowGrid(1000, kEulerSteps, &derived, &error));
  CHECK(payload.contract.flow_grid.valid);
  CHECK(payload.contract.flow_grid.max_level == derived.max_level);
  CHECK(payload.contract.flow_grid.steps == derived.steps);
  for (int index = 0; index <= derived.steps; ++index) {
    CHECK(payload.contract.flow_grid.levels[static_cast<std::size_t>(index)] ==
          derived.levels[static_cast<std::size_t>(index)]);
  }

  CHECK(payload.stats.valid);
  CHECK(payload.stats.mean[1] == 0.01F);
  CHECK(payload.stats.std[1] == 0.51F);
  CHECK(payload.has_recorded_reference);
  CHECK(!payload.recorded_reference_bytes.empty());
  CHECK(payload.recorded_reference_sha256 == payload.contract.recorded_reference_json.sha256);
}

/// Parse the valid descriptor, apply one mutation, and expect the descriptor parser to refuse it.
void ExpectContractReject(const fs::path &dir, const std::string &name,
                          const std::function<void(YAML::Node &)> &mutate, const std::string &field)
{
  ++x2_test::checks;
  YAML::Node root = YAML::Load(ReadFile(dir / "descriptor.json"));
  mutate(root);
  JointPoseBundleContract contract;
  std::string error;
  const bool accepted = ParseJointPoseBundleContract(YAML::Dump(root), &contract, &error);
  if (accepted) {
    std::fprintf(stderr, "FAIL %s: descriptor was accepted but must be refused\n", name.c_str());
    ++x2_test::failures;
    return;
  }
  if (error.empty()) {
    std::fprintf(stderr, "FAIL %s: refusal carries no message\n", name.c_str());
    ++x2_test::failures;
    return;
  }
  if (!Contains(error, field)) {
    std::fprintf(stderr, "FAIL %s: message '%s' does not name '%s'\n", name.c_str(), error.c_str(),
                 field.c_str());
    ++x2_test::failures;
    return;
  }
  CHECK(!contract.valid);
}

/// Parse the valid descriptor, apply one mutation, write it back and expect the closure to refuse.
void ExpectClosureReject(const fs::path &dir, const std::string &name,
                         const std::function<void(YAML::Node &)> &mutate, const std::string &field)
{
  ++x2_test::checks;
  YAML::Node root = YAML::Load(ReadFile(dir / "descriptor.json"));
  mutate(root);
  WriteFile(dir / "descriptor.json", YAML::Dump(root));
  JointPoseBundlePayload payload;
  std::string error;
  const bool accepted =
      LoadJointPoseBundleClosure((dir / "descriptor.json").string(), dir.string(), &payload, &error);
  if (accepted) {
    std::fprintf(stderr, "FAIL %s: closure was accepted but must be refused\n", name.c_str());
    ++x2_test::failures;
    return;
  }
  if (error.empty()) {
    std::fprintf(stderr, "FAIL %s: refusal carries no message\n", name.c_str());
    ++x2_test::failures;
    return;
  }
  if (!Contains(error, field)) {
    std::fprintf(stderr, "FAIL %s: message '%s' does not name '%s'\n", name.c_str(), error.c_str(),
                 field.c_str());
    ++x2_test::failures;
    return;
  }
  CHECK(!payload.closure_verified);
}

void RestoreFixture(const fs::path &dir)
{
  WriteFile(dir / "descriptor.json",
            DescriptorText(Sha256Hex(ReadFile(dir / "denoiser.onnx")), Sha256Hex(ReadFile(dir / "stats.yaml")),
                           Sha256Hex(ReadFile(dir / "tracker.onnx")), Sha256Hex(ReadFile(dir / "recorded.yaml"))));
}

void BundleRefusals(const fs::path &dir)
{
  // A declared hash that does not match the bytes.
  ExpectClosureReject(dir, "hash mismatch",
                      [](YAML::Node &root) {
                        root["assets"]["denoiser_onnx"]["sha256"] =
                            "0000000000000000000000000000000000000000000000000000000000000000";
                      },
                      "assets.denoiser_onnx");
  RestoreFixture(dir);

  // A missing asset.  The closure names the file it could not read; it does not repeat the
  // descriptor field (reported as a plan-versus-code mismatch).
  ExpectClosureReject(dir, "missing asset",
                      [](YAML::Node &root) {
                        root["assets"]["denoiser_onnx"]["path"] = "missing_denoiser.onnx";
                      },
                      "missing_denoiser.onnx");
  RestoreFixture(dir);

  // A path that escapes the bundle directory.
  ExpectContractReject(dir, "escaping path",
                       [](YAML::Node &root) {
                         root["assets"]["denoiser_onnx"]["path"] = "../escaped.onnx";
                       },
                       "assets.denoiser_onnx.path");

  // A levels array that is not the grid derived from (max_level, steps).
  ExpectContractReject(dir, "levels not derived",
                       [](YAML::Node &root) { root["sampler"]["levels"][3] = 501; }, "sampler.levels");
  RestoreFixture(dir);

  // A step count that is not the frozen six.
  ExpectContractReject(dir, "step count",
                       [](YAML::Node &root) { root["sampler"]["steps"] = 5; }, "sampler.steps");
  RestoreFixture(dir);

  // A regeneration period above the generated span minus the lookahead.
  ExpectContractReject(dir, "period 23",
                       [](YAML::Node &root) { root["regeneration"]["period_ticks"] = 23; },
                       "regeneration.period_ticks");
  RestoreFixture(dir);

  // A tracker graph that declares a different lookahead than the descriptor.
  WriteFile(dir / "tracker_eleven.onnx", MinimalTrackerOnnx(kLookaheadSteps + 1));
  ExpectClosureReject(
      dir, "tracker lookahead",
      [&dir](YAML::Node &root) {
        root["assets"]["tracker_onnx"]["path"] = "tracker_eleven.onnx";
        root["assets"]["tracker_onnx"]["sha256"] = Sha256Hex(ReadFile(dir / "tracker_eleven.onnx"));
      },
      "motion_lookahead_steps");
  RestoreFixture(dir);

  // Two declarations that resolve to one file.  The paths differ in the descriptor and alias
  // after canonicalisation, which is the duplicate the closure must catch.
  ExpectClosureReject(dir, "duplicate asset",
                      [](YAML::Node &root) {
                        root["assets"]["reference_stats_json"]["path"] = "./denoiser.onnx";
                      },
                      "assets.reference_stats_json");
  RestoreFixture(dir);
}

}  // namespace

int main()
{
  const fs::path dir = MakeFixture();
  AcceptValidClosure(dir);
  BundleRefusals(dir);
  std::error_code ec;
  fs::remove_all(dir, ec);
  if (failures != 0) {
    std::fprintf(stderr, "joint pose bundle tests: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("joint pose bundle tests: PASS\n");
  return 0;
}
