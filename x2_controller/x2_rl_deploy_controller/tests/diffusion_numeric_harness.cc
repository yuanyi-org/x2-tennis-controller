// Offline JSON harness for the D5 numerical seam.
//
// The bundle lane emits one source-bound Python-oracle fixture.  This harness consumes that
// fixture, recomputes the hybrid packing, the frozen clean mask and the sampler trajectory with
// the real CPU ONNX Runtime denoiser, and diffs the result against the declared expected values.
// It never mutates the fixture and it is not part of production.
//
// Two fixture schemas are accepted, and the sampler is chosen to match:
//   `x2-d5-numeric-fixture-v1` is the frozen 20-jump DDIM fixture (`--sampler ddim`, the default);
//   `x2-d5-numeric-fixture-v2` is the flow fixture (`--sampler euler_x0`).  The flow fixture drops
//   `input.alpha_bar` (the Euler loop needs no diffusion schedule), declares `input.sampler`, and
//   carries `steps`-sized `step_ids`/`samples`/`x0_hat` plus `final_tokens`.  A sampler flag that
//   contradicts the fixture schema is refused rather than reinterpreted.
//
// Fixture schema `x2-d5-numeric-fixture-v1`:
//   {
//     "schema_version": "x2-d5-numeric-fixture-v1",
//     "input": {
//       "state_mean"[135], "state_std"[135], "latent_mean"[32], "latent_std"[32],
//       "alpha_bar"[1001], "action_scale"[31], "action_offset"[31], "selected_plan_row": int,
//       "world_states": [9 x {"root_position"[3], "root_quaternion_wxyz"[4],
//                             "root_linear_velocity"[3], "root_angular_velocity"[3],
//                             "body_positions"[20][3], "body_linear_velocities"[20][3]}],
//       "raw_latents": [8][32], "conditioning"[99], "initial_noise": [41][167]
//     },
//     "expected": {
//       "hybrid_states": [9][135], "normalized_tokens": [41][167],
//       "clean_mask": {"state_clean"[41],"latent_clean"[41]},
//       "step_ids": [20][41][2], "samples": [20][41][167], "x0_hat": [20][41][167],
//       "raw_latent_plan": [33][32], "selected_action"[31], "physical_target"[31]
//     }
//   }
//
// `samples[j]` is the denoiser input for jump j (the evolving sample before the jump).
// `step_ids[j]` and `x0_hat[j]` are that jump's denoiser inputs and prediction.
// `raw_latent_plan[i]` is the denormalized latent of window row (8 + i): the source row plus
// the 32 generated future rows.  `selected_action` decodes `raw_latent_plan[selected_plan_row]`
// with `conditioning`; `physical_target = action_offset + action_scale * selected_action`.
//
// Fixture schema `x2-d5-numeric-fixture-v2` (flow) shares `hybrid_states`, `normalized_tokens`,
// `clean_mask`, `raw_latent_plan`, `selected_action` and `physical_target`.  Its `input.sampler`
// is `{method, max_level, steps, levels}` and its expected block carries `step_ids[steps][41][2]`,
// `samples[steps][41][167]`, `x0_hat[steps][41][167]` and `final_tokens[41][167]`.  The declared
// `levels` must equal the grid `BuildFlowGrid(max_level, steps)` derives.

#include <onnxruntime_cxx_api.h>
#include <yaml-cpp/yaml.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/diffusion_numerics.h"

namespace {

using x2::d5::Action;
using x2::d5::CleanMask;
using x2::d5::Conditioning;
using x2::d5::DenoiserCall;
using x2::d5::DiffusionSchedule;
using x2::d5::FlowDiagnostics;
using x2::d5::FlowGrid;
using x2::d5::FrozenCleanMask;
using x2::d5::HybridStatePacker;
using x2::d5::HybridWindow;
using x2::d5::LatentPlan;
using x2::d5::RawLatent;
using x2::d5::RawLatentHistory;
using x2::d5::SamplerConditions;
using x2::d5::StateLatentStats;
using x2::d5::StepIds;
using x2::d5::TokenWindow;
using x2::d5::WorldState;
using x2::d5::WorldStateHistory;

constexpr double kAtol = 1.0e-5;
constexpr double kRtol = 1.0e-5;

int failures = 0;

void RecordFailure(const std::string& message)
{
  std::cerr << "FAIL: " << message << "\n";
  ++failures;
}

bool WithinTolerance(double actual, double expected)
{
  return std::abs(actual - expected) <= kAtol + kRtol * std::abs(expected);
}

// Flatten any nested numeric sequence into a flat vector, preserving row-major order.
bool Flatten(const YAML::Node& node, std::vector<double>* out, std::string* error)
{
  if (!node) {
    *error = "missing numeric node";
    return false;
  }
  if (node.IsSequence()) {
    for (const YAML::Node& item : node)
      if (!Flatten(item, out, error)) return false;
    return true;
  }
  if (!node.IsScalar()) {
    *error = "numeric node is neither a number nor a sequence";
    return false;
  }
  double value = 0.0;
  try {
    value = node.as<double>();
  } catch (const YAML::Exception&) {
    *error = "numeric node is not a number";
    return false;
  }
  if (!std::isfinite(value)) {
    *error = "numeric node is not finite";
    return false;
  }
  out->push_back(value);
  return true;
}

bool ReadBlock(const YAML::Node& node, std::size_t expected, const std::string& where,
               std::vector<double>* out, std::string* error)
{
  if (!node) {
    *error = where + " is missing";
    return false;
  }
  out->clear();
  if (!Flatten(node, out, error)) {
    *error = where + ": " + *error;
    return false;
  }
  if (out->size() != expected) {
    std::ostringstream text;
    text << where << " must have " << expected << " values, got " << out->size();
    *error = text.str();
    return false;
  }
  return true;
}

bool CompareBlock(const std::string& name, const std::vector<double>& actual,
                  const std::vector<double>& expected, std::size_t row_width)
{
  if (actual.size() != expected.size()) {
    RecordFailure(name + " size mismatch");
    return false;
  }
  double max_abs = 0.0;
  double max_rel = 0.0;
  std::size_t first = actual.size();
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const double difference = std::abs(actual[i] - expected[i]);
    const double relative = difference / std::max(std::abs(expected[i]), 1e-12);
    if (!WithinTolerance(actual[i], expected[i]) && first == actual.size()) first = i;
    max_abs = std::max(max_abs, difference);
    max_rel = std::max(max_rel, relative);
  }
  if (first != actual.size()) {
    std::ostringstream text;
    text << name << " exceeds atol=rtol=1e-5: first index " << first << " (row "
         << (row_width ? first / row_width : 0) << "), actual=" << actual[first]
         << " expected=" << expected[first] << " max_abs=" << max_abs << " max_rel=" << max_rel;
    RecordFailure(text.str());
    return false;
  }
  std::cout << "OK " << name << " max_abs=" << max_abs << " max_rel=" << max_rel << "\n";
  return true;
}

std::string Format(double value)
{
  // 17 significant digits preserve a float64 source value exactly through a JSON round trip.
  std::ostringstream text;
  text << std::setprecision(17) << value;
  return text.str();
}

void WriteFlat(std::ostream& out, const std::vector<double>& values)
{
  out << "[";
  for (std::size_t i = 0; i < values.size(); ++i) out << (i ? "," : "") << Format(values[i]);
  out << "]";
}

void WriteShape(std::ostream& out, const std::vector<double>& values, const std::vector<int>& shape,
                std::size_t depth, std::size_t* index)
{
  if (depth + 1 == shape.size()) {
    out << "[";
    for (int i = 0; i < shape[depth]; ++i) out << (i ? "," : "") << Format(values[(*index)++]);
    out << "]";
    return;
  }
  out << "[";
  for (int i = 0; i < shape[depth]; ++i) {
    if (i) out << ",";
    WriteShape(out, values, shape, depth + 1, index);
  }
  out << "]";
}

struct Options
{
  std::string fixture;
  std::string denoiser;
  std::string decoder;
  std::string result;
  std::string emit;
  std::string sampler;
};

bool ParseOptions(int argc, char** argv, Options* options, std::string* error)
{
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    const auto value = [&](std::string* destination) {
      if (i + 1 >= argc) return false;
      *destination = argv[++i];
      return true;
    };
    if (flag == "--fixture") {
      if (!value(&options->fixture)) { *error = "--fixture needs a path"; return false; }
    } else if (flag == "--denoiser") {
      if (!value(&options->denoiser)) { *error = "--denoiser needs a path"; return false; }
    } else if (flag == "--decoder") {
      if (!value(&options->decoder)) { *error = "--decoder needs a path"; return false; }
    } else if (flag == "--out") {
      if (!value(&options->result)) { *error = "--out needs a path"; return false; }
    } else if (flag == "--emit") {
      if (!value(&options->emit)) { *error = "--emit needs a path"; return false; }
    } else if (flag == "--sampler") {
      if (!value(&options->sampler)) { *error = "--sampler needs a value"; return false; }
    } else {
      *error = "unknown option " + flag;
      return false;
    }
  }
  if (options->fixture.empty()) {
    *error = "--fixture is required";
    return false;
  }
  return true;
}

std::vector<unsigned char> ReadBytes(const std::string& path, std::string* error)
{
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    *error = "cannot read " + path;
    return {};
  }
  stream.seekg(0, std::ios::end);
  const std::streamoff size = stream.tellg();
  stream.seekg(0);
  if (size <= 0) {
    *error = "file is empty: " + path;
    return {};
  }
  std::vector<unsigned char> bytes(static_cast<std::size_t>(size));
  stream.read(reinterpret_cast<char*>(bytes.data()), size);
  if (!stream) {
    *error = "cannot read " + path;
    return {};
  }
  return bytes;
}

}  // namespace

int main(int argc, char** argv)
{
  Options options;
  std::string error;
  if (!ParseOptions(argc, argv, &options, &error)) {
    std::cerr << "usage error: " << error << "\n";
    return 2;
  }

  YAML::Node fixture;
  try {
    fixture = YAML::LoadFile(options.fixture);
  } catch (const YAML::Exception& exception) {
    std::cerr << "cannot parse fixture " << options.fixture << ": " << exception.what() << "\n";
    return 2;
  }
  if (!fixture.IsMap()) {
    std::cerr << "fixture must be a map\n";
    return 2;
  }
  const std::string schema_version = fixture["schema_version"].as<std::string>("");
  const bool flow_fixture = schema_version == "x2-d5-numeric-fixture-v2";
  if (schema_version != "x2-d5-numeric-fixture-v1" && !flow_fixture) {
    std::cerr << "fixture schema_version must be x2-d5-numeric-fixture-v1 or "
                 "x2-d5-numeric-fixture-v2\n";
    return 2;
  }
  std::string sampler = options.sampler;
  if (sampler.empty()) sampler = flow_fixture ? "euler_x0" : "ddim";
  if (sampler != "ddim" && sampler != "euler_x0") {
    std::cerr << "--sampler must be 'ddim' or 'euler_x0'\n";
    return 2;
  }
  // The sampler rule and the fixture schema are one choice: a v1 fixture carries the 20-jump
  // arrays, a v2 fixture the flow arrays.  A mismatch is refused, never reinterpreted.
  if (flow_fixture != (sampler == "euler_x0")) {
    std::cerr << "the --sampler rule contradicts the fixture schema " << schema_version << "\n";
    return 2;
  }
  const YAML::Node input = fixture["input"];
  const YAML::Node expected = fixture["expected"];
  if (!input || !input.IsMap()) {
    std::cerr << "fixture input object is missing\n";
    return 2;
  }

  // ---- input ----
  std::vector<double> state_mean, state_std, latent_mean, latent_std, alpha_bar, action_scale, action_offset;
  if (!ReadBlock(input["state_mean"], 135, "state_mean", &state_mean, &error) ||
      !ReadBlock(input["state_std"], 135, "state_std", &state_std, &error) ||
      !ReadBlock(input["latent_mean"], 32, "latent_mean", &latent_mean, &error) ||
      !ReadBlock(input["latent_std"], 32, "latent_std", &latent_std, &error) ||
      // The flow fixture carries no diffusion schedule, so alpha_bar is DDIM-only.
      (!flow_fixture && !ReadBlock(input["alpha_bar"], 1001, "alpha_bar", &alpha_bar, &error)) ||
      !ReadBlock(input["action_scale"], 31, "action_scale", &action_scale, &error) ||
      !ReadBlock(input["action_offset"], 31, "action_offset", &action_offset, &error)) {
    std::cerr << "input error: " << error << "\n";
    return 2;
  }
  int selected_plan_row = 0;
  if (input["selected_plan_row"]) {
    try {
      selected_plan_row = input["selected_plan_row"].as<int>();
    } catch (const YAML::Exception&) {
      std::cerr << "selected_plan_row must be an integer\n";
      return 2;
    }
  }
  if (selected_plan_row < 0 || selected_plan_row > 32) {
    std::cerr << "selected_plan_row must be in [0, 32]\n";
    return 2;
  }

  WorldStateHistory world_history{};
  const YAML::Node world_states = input["world_states"];
  if (!world_states || !world_states.IsSequence() || world_states.size() != 9) {
    std::cerr << "world_states must contain 9 measured rows\n";
    return 2;
  }
  for (int row = 0; row < 9; ++row) {
    const YAML::Node entry = world_states[row];
    const std::string where = "world_states[" + std::to_string(row) + "].";
    std::vector<double> position, quaternion, velocity, angular;
    if (!ReadBlock(entry["root_position"], 3, where + "root_position", &position, &error) ||
        !ReadBlock(entry["root_quaternion_wxyz"], 4, where + "root_quaternion_wxyz", &quaternion, &error) ||
        !ReadBlock(entry["root_linear_velocity"], 3, where + "root_linear_velocity", &velocity, &error) ||
        !ReadBlock(entry["root_angular_velocity"], 3, where + "root_angular_velocity", &angular, &error)) {
      std::cerr << "input error: " << error << "\n";
      return 2;
    }
    for (int i = 0; i < 4; ++i) world_history[row].root_quaternion_wxyz[i] = static_cast<float>(quaternion[i]);
    for (int i = 0; i < 3; ++i) {
      world_history[row].root_position[i] = static_cast<float>(position[i]);
      world_history[row].root_linear_velocity[i] = static_cast<float>(velocity[i]);
      world_history[row].root_angular_velocity[i] = static_cast<float>(angular[i]);
    }
    std::vector<double> positions, velocities;
    if (!ReadBlock(entry["body_positions"], 60, "body_positions", &positions, &error) ||
        !ReadBlock(entry["body_linear_velocities"], 60, "body_linear_velocities", &velocities, &error)) {
      std::cerr << "input error: " << error << "\n";
      return 2;
    }
    for (int body = 0; body < 20; ++body)
      for (int i = 0; i < 3; ++i) {
        world_history[row].body_positions[body][i] = static_cast<float>(positions[3 * body + i]);
        world_history[row].body_linear_velocities[body][i] = static_cast<float>(velocities[3 * body + i]);
      }
  }

  RawLatentHistory latent_history{};
  std::vector<double> raw_latents;
  if (!ReadBlock(input["raw_latents"], 8 * 32, "raw_latents", &raw_latents, &error)) {
    std::cerr << "input error: " << error << "\n";
    return 2;
  }
  for (int row = 0; row < 8; ++row)
    for (int i = 0; i < 32; ++i) latent_history[row][i] = static_cast<float>(raw_latents[32 * row + i]);

  Conditioning conditioning{};
  std::vector<double> conditioning_values;
  if (!ReadBlock(input["conditioning"], 99, "conditioning", &conditioning_values, &error)) {
    std::cerr << "input error: " << error << "\n";
    return 2;
  }
  for (int i = 0; i < 99; ++i) conditioning[i] = static_cast<float>(conditioning_values[i]);

  TokenWindow initial_noise{};
  std::vector<double> noise_values;
  if (!ReadBlock(input["initial_noise"], 41 * 167, "initial_noise", &noise_values, &error)) {
    std::cerr << "input error: " << error << "\n";
    return 2;
  }
  for (int row = 0; row < 41; ++row)
    for (int col = 0; col < 167; ++col) initial_noise[row][col] = static_cast<float>(noise_values[167 * row + col]);

  // ---- the flow grid, when the fixture is a flow fixture ----
  FlowGrid flow_grid{};
  if (flow_fixture) {
    const YAML::Node sampler_node = input["sampler"];
    if (!sampler_node || !sampler_node.IsMap() || sampler_node.size() != 4) {
      std::cerr << "input.sampler must have exactly method, max_level, steps and levels\n";
      return 2;
    }
    std::string method;
    int max_level = 0;
    int steps = 0;
    try {
      method = sampler_node["method"].as<std::string>();
      max_level = sampler_node["max_level"].as<int>();
      steps = sampler_node["steps"].as<int>();
    } catch (const YAML::Exception&) {
      std::cerr << "input.sampler method/max_level/steps are malformed\n";
      return 2;
    }
    if (method != "euler_x0") {
      std::cerr << "input.sampler.method must be euler_x0\n";
      return 2;
    }
    if (!x2::d5::BuildFlowGrid(max_level, steps, &flow_grid, &error)) {
      std::cerr << "flow grid error: " << error << "\n";
      return 2;
    }
    std::vector<double> declared_levels;
    if (!ReadBlock(sampler_node["levels"], static_cast<std::size_t>(steps) + 1, "levels",
                   &declared_levels, &error)) {
      std::cerr << "input error: " << error << "\n";
      return 2;
    }
    for (int i = 0; i <= steps; ++i) {
      if (declared_levels[i] != static_cast<double>(flow_grid.levels[i])) {
        std::cerr << "input.sampler.levels do not equal the derived grid at index " << i << "\n";
        return 2;
      }
    }
  }

  // Parse the statistics through the production parser so the same validation path runs.
  {
    std::ostringstream json;
    json << "{\"state_mean\":"; WriteFlat(json, state_mean);
    json << ",\"state_std\":"; WriteFlat(json, state_std);
    json << ",\"latent_mean\":"; WriteFlat(json, latent_mean);
    json << ",\"latent_std\":"; WriteFlat(json, latent_std);
    json << "}";
    StateLatentStats stats;
    if (!x2::d5::ParseStateLatentStats(json.str(), &stats, &error)) {
      std::cerr << "statistics error: " << error << "\n";
      return 2;
    }
    HybridStatePacker packer;
    if (!packer.Init(stats, &error)) {
      std::cerr << "packer init error: " << error << "\n";
      return 2;
    }
    HybridWindow window;
    if (!packer.Pack(world_history, latent_history, conditioning, &window, &error)) {
      std::cerr << "pack error: " << error << "\n";
      return 2;
    }

    // ---- computed: hybrid states / normalized tokens / clean mask ----
    std::vector<double> hybrid_states(9 * 135, 0.0);
    for (int row = 0; row < 9; ++row)
      for (int i = 0; i < 135; ++i) {
        const double raw = static_cast<double>(window.tokens[row][i]);
        hybrid_states[135 * row + i] = raw * state_std[i] + state_mean[i];
      }
    std::vector<double> normalized_tokens(41 * 167, 0.0);
    for (int row = 0; row < 41; ++row)
      for (int col = 0; col < 167; ++col) normalized_tokens[167 * row + col] = window.tokens[row][col];
    std::vector<double> state_clean(41), latent_clean(41);
    for (int row = 0; row < 41; ++row) {
      state_clean[row] = window.mask.state_clean[row];
      latent_clean[row] = window.mask.latent_clean[row];
    }
    const CleanMask frozen = FrozenCleanMask();
    for (int row = 0; row < 41; ++row)
      if (window.mask.state_clean[row] != frozen.state_clean[row] ||
          window.mask.latent_clean[row] != frozen.latent_clean[row])
        RecordFailure("packed clean mask differs from the frozen mask");

    // ---- the declared sampler, run with the real exported denoiser ----
    x2::d5::LatentPlan plan{};
    const int updates = flow_fixture ? flow_grid.steps : 20;
    std::vector<double> step_ids(static_cast<std::size_t>(updates) * 41 * 2, 0.0);
    std::vector<double> samples(static_cast<std::size_t>(updates) * 41 * 167, 0.0);
    std::vector<double> x0_hats(static_cast<std::size_t>(updates) * 41 * 167, 0.0);
    std::vector<double> final_tokens(41 * 167, 0.0);
    std::vector<double> latent_plan(33 * 32, 0.0);
    bool ran_sampler = false;
    std::unique_ptr<x2::d5::DenoiserModel> denoiser;
    if (!options.denoiser.empty()) {
      const std::vector<unsigned char> bytes = ReadBytes(options.denoiser, &error);
      if (bytes.empty()) {
        std::cerr << "denoiser error: " << error << "\n";
        return 2;
      }
      denoiser = x2::d5::DenoiserModel::CreateFromBytes(bytes, &error);
      if (!denoiser) {
        std::cerr << "denoiser error: " << error << "\n";
        return 2;
      }
      SamplerConditions conditions;
      conditions.clean_tokens = window.tokens;
      conditions.clean_mask = frozen;
      int call = 0;
      DenoiserCall tracing = [&](const TokenWindow& tokens, const StepIds& ids, TokenWindow* out, std::string* call_error) {
        for (int row = 0; row < 41; ++row) {
          step_ids[static_cast<std::size_t>(call) * 41 * 2 + row * 2 + 0] = static_cast<double>(ids[row][0]);
          step_ids[static_cast<std::size_t>(call) * 41 * 2 + row * 2 + 1] = static_cast<double>(ids[row][1]);
          for (int col = 0; col < 167; ++col)
            samples[static_cast<std::size_t>(call) * 41 * 167 + row * 167 + col] = tokens[row][col];
        }
        if (!denoiser->Run(tokens, ids, out, call_error)) return false;
        for (int row = 0; row < 41; ++row)
          for (int col = 0; col < 167; ++col)
            x0_hats[static_cast<std::size_t>(call) * 41 * 167 + row * 167 + col] = (*out)[row][col];
        ++call;
        return true;
      };
      TokenWindow tokens_out{};
      if (flow_fixture) {
        FlowDiagnostics diagnostics;
        if (!x2::d5::RunEulerFlowSampler(tracing, flow_grid, conditions, initial_noise, &tokens_out,
                                         &diagnostics, &error)) {
          std::cerr << "flow error: " << error << "\n";
          return 2;
        }
        if (diagnostics.denoiser_calls != updates || diagnostics.updates != updates ||
            diagnostics.final_level != 0)
          RecordFailure("flow diagnostics are not the declared steps ending at level zero");
        for (int i = 0; i < updates; ++i)
          if (diagnostics.source_ids_seen[i] != flow_grid.levels[i])
            RecordFailure("flow source level " + std::to_string(i) + " is not the declared grid level");
      } else {
        std::array<float, x2::d5::kScheduleLevels> alpha{};
        for (int i = 0; i < x2::d5::kScheduleLevels; ++i) alpha[i] = static_cast<float>(alpha_bar[i]);
        DiffusionSchedule schedule;
        if (!x2::d5::BuildFrozenSchedule(alpha, &schedule, &error)) {
          std::cerr << "schedule error: " << error << "\n";
          return 2;
        }
        x2::d5::DdimDiagnostics diagnostics;
        if (!x2::d5::RunDdimSampler(tracing, schedule, conditions, initial_noise, &tokens_out, &diagnostics, &error)) {
          std::cerr << "ddim error: " << error << "\n";
          return 2;
        }
        if (diagnostics.denoiser_calls != 20 || diagnostics.jumps != 20 || diagnostics.final_index != 0)
          RecordFailure("DDIM diagnostics are not the frozen 20 jumps ending at index zero");
        for (int i = 0; i < 20; ++i)
          if (diagnostics.source_ids_seen[i] != 1000 - 50 * i)
            RecordFailure("DDIM source level " + std::to_string(i) + " is not " + std::to_string(1000 - 50 * i));
      }
      ran_sampler = true;
      for (int row = 0; row < 41; ++row)
        for (int col = 0; col < 167; ++col) final_tokens[167 * row + col] = tokens_out[row][col];

      // Plan rows 8..40: source row plus the 32 generated future rows, denormalized once.
      for (int i = 0; i < 33; ++i) {
        const int row = x2::d5::kCurrentRow + i;
        RawLatent normalized{};
        for (int j = 0; j < 32; ++j) normalized[j] = tokens_out[row][135 + j];
        RawLatent raw{};
        if (!packer.DenormalizeLatent(normalized, &raw, &error)) {
          std::cerr << "denormalize error: " << error << "\n";
          return 2;
        }
        plan[i] = raw;
        for (int j = 0; j < 32; ++j) latent_plan[32 * i + j] = raw[j];
      }
    } else {
      std::cout << "SKIP " << (flow_fixture ? "flow" : "DDIM") << ": no --denoiser path supplied\n";
    }

    // ---- decoder and physical target ----
    std::vector<double> selected_action, physical_target;
    if (!options.decoder.empty()) {
      if (!ran_sampler) {
        std::cout << "SKIP decoder: the sampler did not run\n";
      } else {
        const std::vector<unsigned char> bytes = ReadBytes(options.decoder, &error);
        if (bytes.empty()) {
          std::cerr << "decoder error: " << error << "\n";
          return 2;
        }
        std::unique_ptr<x2::d5::DecoderModel> decoder = x2::d5::DecoderModel::CreateFromBytes(bytes, &error);
        if (!decoder) {
          std::cerr << "decoder error: " << error << "\n";
          return 2;
        }
        Action action{};
        if (!decoder->Run(plan[selected_plan_row], conditioning, &action, &error)) {
          std::cerr << "decoder error: " << error << "\n";
          return 2;
        }
        selected_action.resize(31);
        physical_target.resize(31);
        for (int i = 0; i < 31; ++i) {
          selected_action[i] = action[i];
          physical_target[i] = action_offset[i] + action_scale[i] * action[i];
        }
      }
    }

    // ---- compare against expected when the fixture declares it ----
    if (!expected || !expected.IsMap()) {
      std::cout << "note: fixture has no expected block; computed values only\n";
    } else {
      std::vector<double> want;
      if (expected["hybrid_states"] && ReadBlock(expected["hybrid_states"], 9 * 135, "expected.hybrid_states", &want, &error))
        CompareBlock("hybrid_states", hybrid_states, want, 135);
      else if (expected["hybrid_states"])
        RecordFailure(error);
      if (expected["normalized_tokens"] && ReadBlock(expected["normalized_tokens"], 41 * 167, "expected.normalized_tokens", &want, &error))
        CompareBlock("normalized_tokens", normalized_tokens, want, 167);
      else if (expected["normalized_tokens"])
        RecordFailure(error);
      if (expected["clean_mask"]) {
        std::vector<double> want_state, want_latent;
        if (ReadBlock(expected["clean_mask"]["state_clean"], 41, "expected.clean_mask.state_clean", &want_state, &error) &&
            ReadBlock(expected["clean_mask"]["latent_clean"], 41, "expected.clean_mask.latent_clean", &want_latent, &error)) {
          CompareBlock("clean_mask.state_clean", state_clean, want_state, 1);
          CompareBlock("clean_mask.latent_clean", latent_clean, want_latent, 1);
        } else {
          RecordFailure(error);
        }
      }
      if (ran_sampler) {
        if (flow_fixture) {
          if (expected["step_ids"] && ReadBlock(expected["step_ids"], static_cast<std::size_t>(updates) * 41 * 2, "expected.step_ids", &want, &error))
            CompareBlock("step_ids", step_ids, want, 82);
          if (expected["samples"] && ReadBlock(expected["samples"], static_cast<std::size_t>(updates) * 41 * 167, "expected.samples", &want, &error))
            CompareBlock("samples", samples, want, 167);
          if (expected["x0_hat"] && ReadBlock(expected["x0_hat"], static_cast<std::size_t>(updates) * 41 * 167, "expected.x0_hat", &want, &error))
            CompareBlock("x0_hat", x0_hats, want, 167);
          if (expected["final_tokens"] && ReadBlock(expected["final_tokens"], 41 * 167, "expected.final_tokens", &want, &error))
            CompareBlock("final_tokens", final_tokens, want, 167);
        } else {
          if (expected["step_ids"] && ReadBlock(expected["step_ids"], 20 * 41 * 2, "expected.step_ids", &want, &error))
            CompareBlock("step_ids", step_ids, want, 82);
          if (expected["samples"] && ReadBlock(expected["samples"], 20 * 41 * 167, "expected.samples", &want, &error))
            CompareBlock("samples", samples, want, 167);
          if (expected["x0_hat"] && ReadBlock(expected["x0_hat"], 20 * 41 * 167, "expected.x0_hat", &want, &error))
            CompareBlock("x0_hat", x0_hats, want, 167);
        }
        if (expected["raw_latent_plan"] && ReadBlock(expected["raw_latent_plan"], 33 * 32, "expected.raw_latent_plan", &want, &error))
          CompareBlock("raw_latent_plan", latent_plan, want, 32);
        if (!selected_action.empty() && expected["selected_action"] &&
            ReadBlock(expected["selected_action"], 31, "expected.selected_action", &want, &error))
          CompareBlock("selected_action", selected_action, want, 31);
        if (!physical_target.empty() && expected["physical_target"] &&
            ReadBlock(expected["physical_target"], 31, "expected.physical_target", &want, &error))
          CompareBlock("physical_target", physical_target, want, 31);
      }
    }

    // ---- optional emit of the computed values in the expected schema ----
    if (!options.emit.empty()) {
      std::ofstream out(options.emit);
      if (!out) {
        std::cerr << "cannot write emit file " << options.emit << "\n";
        return 2;
      }
      std::size_t index = 0;
      out << "{\"hybrid_states\":";
      WriteShape(out, hybrid_states, {9, 135}, 0, &index);
      index = 0;
      out << ",\"normalized_tokens\":";
      WriteShape(out, normalized_tokens, {41, 167}, 0, &index);
      out << ",\"clean_mask\":{\"state_clean\":"; WriteFlat(out, state_clean);
      out << ",\"latent_clean\":"; WriteFlat(out, latent_clean); out << "}";
      if (ran_sampler) {
        index = 0;
        out << ",\"step_ids\":";
        WriteShape(out, step_ids, {updates, 41, 2}, 0, &index);
        index = 0;
        out << ",\"samples\":";
        WriteShape(out, samples, {updates, 41, 167}, 0, &index);
        index = 0;
        out << ",\"x0_hat\":";
        WriteShape(out, x0_hats, {updates, 41, 167}, 0, &index);
        if (flow_fixture) {
          out << ",\"final_tokens\":"; WriteFlat(out, final_tokens);
        }
        index = 0;
        out << ",\"raw_latent_plan\":";
        WriteShape(out, latent_plan, {33, 32}, 0, &index);
        if (!selected_action.empty()) {
          out << ",\"selected_action\":"; WriteFlat(out, selected_action);
          out << ",\"physical_target\":"; WriteFlat(out, physical_target);
        }
      }
      out << "}\n";
    }

    // ---- result summary ----
    if (!options.result.empty()) {
      std::ofstream out(options.result);
      out << "{\n  \"status\": \"" << (failures == 0 ? "pass" : "fail") << "\",\n"
          << "  \"schema_version\": \"" << schema_version << "\",\n"
          << "  \"sampler\": \"" << sampler << "\",\n"
          << "  \"sampler_ran\": " << (ran_sampler ? "true" : "false") << ",\n";
      // The DDIM path also keeps the original `ddim_ran` key, so an acceptance record written
      // before the flow lane still reads this result.  The flow path does not emit it.
      if (!flow_fixture)
        out << "  \"ddim_ran\": " << (ran_sampler ? "true" : "false") << ",\n";
      out << "  \"failures\": " << failures << "\n}\n";
    }
  }

  std::cout << (failures == 0 ? "PASS" : "FAIL") << " diffusion_numeric_harness failures=" << failures << "\n";
  return failures == 0 ? 0 : 1;
}
