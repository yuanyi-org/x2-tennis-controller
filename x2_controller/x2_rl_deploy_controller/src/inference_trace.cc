#include "x2_rl_deploy_controller/inference_trace.h"
#include "x2_rl_deploy_controller/json_util.h"

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <unistd.h>

namespace
{
class JsonRecord
{
 public:
  explicit JsonRecord(std::ostream &out) : out_(out) { out_ << '{'; }
  ~JsonRecord() = default;

  template <typename T> void Add(const char *name, T value)
  {
    Prefix(name);
    Number(value);
  }
  void Add(const char *name, const std::string &value)
  {
    Prefix(name);
    out_ << JsonQuote(value);
  }
  template <typename T> void Array(const char *name, const std::vector<T> &values)
  {
    Prefix(name);
    out_ << '[';
    for (size_t i = 0; i < values.size(); ++i) {
      if (i) out_ << ',';
      Number(values[i]);
    }
    out_ << ']';
  }
  void Strings(const char *name, const std::vector<std::string> &values)
  {
    Prefix(name);
    out_ << '[';
    for (size_t i = 0; i < values.size(); ++i) {
      if (i) out_ << ',';
      out_ << JsonQuote(values[i]);
    }
    out_ << ']';
  }
  void Flags(const char *name, const std::vector<uint8_t> &values)
  {
    Prefix(name);
    out_ << '[';
    for (size_t i = 0; i < values.size(); ++i) {
      if (i) out_ << ',';
      Number(values[i] != 0);
    }
    out_ << ']';
  }
  void Contract(const std::string &value)
  {
    Prefix("policy_contract");
    out_ << (value.empty() ? "null" : value);  // checked LoadedPolicyJson, not user text
  }
  void End()
  {
    Add("nonfinite_diagnostics", nonfinite_);
    out_ << "}\n";
  }

 private:
  void Prefix(const char *name)
  {
    if (!first_) out_ << ',';
    first_ = false;
    out_ << JsonQuote(name) << ':';
  }
  template <typename T> void Number(T value)
  {
    if constexpr (std::is_same_v<T, bool>) {
      out_ << (value ? "true" : "false");
    } else if constexpr (std::is_floating_point_v<T>) {
      if (std::isfinite(value)) {
        if (value == 0 && std::signbit(value)) out_ << "-0.0";
        else out_ << std::setprecision(std::numeric_limits<T>::max_digits10) << value;
      } else {
        nonfinite_ = true;
        out_ << "null";
      }
    } else {
      out_ << value;
    }
  }
  std::ostream &out_;
  bool first_{true};
  bool nonfinite_{false};
};

void Serialize(std::ostream &out, const InferenceTraceRecord &r)
{
  JsonRecord json(out);
  json.Add("snapshot_id", r.snapshot_id);
  json.Add("assembly_mono_us", r.assembly_mono_us);
  json.Add("assembly_wall_ns", r.assembly_wall_ns);
  json.Add("consumed_mono_us", r.consumed_mono_us);
  json.Add("inference_mono_us", r.inference_mono_us);
  json.Add("inference_seq", r.inference_seq);
  json.Add("engagement_generation", r.engagement_generation);
  json.Add("source_generation", r.source_generation);
  json.Add("source_provenance_valid", r.source_provenance_valid);
  json.Add("policy", r.policy);
  json.Add("policy_family", r.policy_family);
  json.Add("policy_model_sha256", r.policy_model_sha256);
  json.Contract(r.policy_contract_json);
  json.Add("outcome", r.outcome);
  json.Add("outcome_detail", r.outcome_detail);
  json.Array("observation", r.observation);
  json.Add("has_time_step", r.has_time_step);
  json.Add("time_step", r.time_step);
  json.Array("raw_action", r.raw_action);
  json.Add("has_vae_request", r.has_vae_request);
  json.Add("policy_step_token", r.policy_step_token);
  json.Add("reference_frame", r.reference_frame);
  json.Add("source_time_us", r.source_time_us);
  json.Add("encoder_duration_us", r.encoder_duration_us);
  json.Add("decoder_duration_us", r.decoder_duration_us);
  json.Array("vae_reference", r.vae_reference);
  json.Array("vae_conditioning", r.vae_conditioning);
  json.Array("vae_previous_action", r.vae_previous_action);
  json.Array("vae_latent", r.vae_latent);
  json.Add("acceptance", r.acceptance);
  json.Add("accepted_clock_before", r.accepted_clock_before);
  json.Add("accepted_clock_after", r.accepted_clock_after);
  json.Array("previous_raw_action", r.previous_raw_action);
  json.Add("previous_action_seq", r.previous_action_seq);
  json.Strings("joint_names", r.joint_names);
  json.Array("joint_pos", r.joint_pos);
  json.Array("joint_vel", r.joint_vel);
  json.Array("joint_source_stamp_us", r.joint_source_stamp_us);
  json.Flags("joint_source_stamp_valid", r.joint_source_stamp_valid);
  json.Add("imu_source_stamp_us", r.imu_source_stamp_us);
  json.Add("imu_source_stamp_valid", r.imu_source_stamp_valid);
  json.Add("imu_receive_mono_us", r.imu_receive_mono_us);
  json.Array("joint_receive_mono_us", r.joint_receive_mono_us);
  json.Add("pelvis_quat_w", r.pelvis_quat_w);
  json.Add("pelvis_quat_x", r.pelvis_quat_x);
  json.Add("pelvis_quat_y", r.pelvis_quat_y);
  json.Add("pelvis_quat_z", r.pelvis_quat_z);
  json.Add("gyro_x", r.gyro_x);
  json.Add("gyro_y", r.gyro_y);
  json.Add("gyro_z", r.gyro_z);
  json.Add("selected_imu_source", r.selected_imu_source);
  json.Add("has_measured_pelvis_imu", r.has_measured_pelvis_imu);
  json.Add("has_measured_torso_imu", r.has_measured_torso_imu);
  if (r.has_measured_torso_imu) {
    json.Add("measured_torso_quat_w", r.measured_torso_quat_w);
    json.Add("measured_torso_quat_x", r.measured_torso_quat_x);
    json.Add("measured_torso_quat_y", r.measured_torso_quat_y);
    json.Add("measured_torso_quat_z", r.measured_torso_quat_z);
  }
  json.Add("has_measured_anchor", r.has_measured_anchor);
  json.Add("selected_anchor_name", r.selected_anchor_name);
  json.Add("selected_anchor_source", r.selected_anchor_source);
  if (r.has_measured_anchor) {
    json.Add("measured_anchor_quat_w", r.measured_anchor_quat_w);
    json.Add("measured_anchor_quat_x", r.measured_anchor_quat_x);
    json.Add("measured_anchor_quat_y", r.measured_anchor_quat_y);
    json.Add("measured_anchor_quat_z", r.measured_anchor_quat_z);
  }
  json.Add("has_reference_anchor", r.has_reference_anchor);
  if (r.has_reference_anchor) {
    json.Add("reference_anchor_name", r.reference_anchor_name);
    json.Add("reference_anchor_index", r.reference_anchor_index);
    json.Add("reference_anchor_quat_w", r.reference_anchor_quat_w);
    json.Add("reference_anchor_quat_x", r.reference_anchor_quat_x);
    json.Add("reference_anchor_quat_y", r.reference_anchor_quat_y);
    json.Add("reference_anchor_quat_z", r.reference_anchor_quat_z);
  }
  json.Add("has_robot_torso_quat", r.has_robot_torso_quat);
  json.Add("robot_torso_quat_w", r.robot_torso_quat_w);
  json.Add("robot_torso_quat_x", r.robot_torso_quat_x);
  json.Add("robot_torso_quat_y", r.robot_torso_quat_y);
  json.Add("robot_torso_quat_z", r.robot_torso_quat_z);
  json.Add("has_cached_reference", r.has_cached_reference);
  json.Add("cached_lookup_time_step", r.cached_lookup_time_step);
  json.Add("effective_table_frame_known", r.effective_table_frame_known);
  json.Add("effective_table_frame", r.effective_table_frame);
  json.Array("cached_reference_pos", r.cached_reference_pos);
  json.Array("cached_reference_vel", r.cached_reference_vel);
  json.Add("has_reference_torso_quat", r.has_reference_torso_quat);
  json.Add("reference_torso_quat_w", r.reference_torso_quat_w);
  json.Add("reference_torso_quat_x", r.reference_torso_quat_x);
  json.Add("reference_torso_quat_y", r.reference_torso_quat_y);
  json.Add("reference_torso_quat_z", r.reference_torso_quat_z);
  json.Add("has_yaw_alignment", r.has_yaw_alignment);
  json.Add("yaw_alignment_quat_w", r.yaw_alignment_quat_w);
  json.Add("yaw_alignment_quat_x", r.yaw_alignment_quat_x);
  json.Add("yaw_alignment_quat_y", r.yaw_alignment_quat_y);
  json.Add("yaw_alignment_quat_z", r.yaw_alignment_quat_z);
  json.End();
}
}  // namespace

struct InferenceTrace::State
{
  std::string path;
  StreamFactory stream_factory;
  size_t capacity{256};
  std::mutex mutex;
  std::condition_variable ready;
  std::condition_variable finished;
  std::deque<InferenceTraceRecord> queue;
  bool stopping{false};
  bool abandon{false};
  bool done{false};
  std::atomic<bool> enabled{false};
  std::atomic<uint64_t> dropped{0}, written{0}, io_errors{0}, capture_errors{0}, shutdown_timeouts{0};
  std::atomic<int> status{1};  // 1 enabled, 2 finalized, 3 failed
};

InferenceTrace::~InferenceTrace() { Finalize(); }

bool InferenceTrace::Configure(const std::string &directory, size_t capacity,
                               const std::map<std::string, std::string> &metadata,
                               std::string *error)
{
  Finalize();
  setup_failed_ = false;
  try {
    if (directory.empty() || capacity == 0 || capacity > 4096) {
      throw std::runtime_error("trace requires a directory and queue_capacity in [1,4096]");
    }
    std::filesystem::create_directories(directory);
    static std::atomic<uint64_t> serial{0};
    const auto stamp = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    const std::string base = directory + "/inference_trace_" + std::to_string(stamp) +
                             "_" + std::to_string(::getpid()) + "_" + std::to_string(++serial);
    std::ofstream meta(base + ".metadata.json");
    if (!meta) throw std::runtime_error("cannot open trace metadata");
    meta << "{\"schema\":\"x2_inference_trace_v1\","
            "\"precision\":\"float32 9 digits, double 17 digits; integer timestamps\","
            "\"timestamp_units\":\"source headers: us in publisher clock; receive/assembly/"
            "inference mono: steady us; assembly_wall_ns: ROS clock ns\",\"metadata\":{";
    bool first = true;
    for (const auto &[key, value] : metadata) {
      if (!first) meta << ',';
      first = false;
      meta << JsonQuote(key) << ':' << JsonQuote(value);
    }
    meta << "}}\n";
    meta.close();
    if (!meta) throw std::runtime_error("trace metadata write/close failed");
    auto state = std::make_shared<State>();
    state->path = base + ".jsonl";
    state->capacity = capacity;
    state->stream_factory = stream_factory_;
    state->enabled = true;
    std::atomic_store(&state_, state);
    writer_ = std::thread(&InferenceTrace::WriterLoop, state);
    return true;
  } catch (const std::exception &e) {
    setup_failed_ = true;
    if (auto state = std::atomic_load(&state_)) state->enabled = false;
    if (error) *error = e.what();
    return false;
  } catch (...) {
    setup_failed_ = true;
    if (auto state = std::atomic_load(&state_)) state->enabled = false;
    if (error) *error = "trace setup failed";
    return false;
  }
}

void InferenceTrace::Enqueue(const InferenceTraceRecord &record) noexcept
{
  auto state = std::atomic_load(&state_);
  if (!state || !state->enabled) return;
  try {
    std::lock_guard<std::mutex> lock(state->mutex);  // never held during filesystem IO
    if (!state->enabled || state->stopping) { ++state->dropped; return; }
    if (state->queue.size() >= state->capacity) { ++state->dropped; return; }
    state->queue.push_back(record);  // copy inside the exception boundary
    state->ready.notify_one();
  } catch (...) {
    ++state->capture_errors;
    ++state->dropped;
  }
}

void InferenceTrace::CaptureError() noexcept
{
  if (auto state = std::atomic_load(&state_)) {
    ++state->capture_errors;
    ++state->dropped;
  }
}

void InferenceTrace::Finalize() noexcept
{
  auto state = std::atomic_load(&state_);
  if (!state) return;
  if (!writer_.joinable()) {
    // Already finalized (or never started). Preserve any real terminal status; do not
    // downgrade a successful run to failed just because Finalize was called twice.
    std::lock_guard<std::mutex> lock(state->mutex);
    state->enabled = false;
    state->stopping = true;
    if (state->status.load() == 1) state->status = 2;
    return;
  }
  try {
    std::unique_lock<std::mutex> lock(state->mutex);
    state->enabled = false;
    state->stopping = true;
    state->ready.notify_one();
    if (!state->finished.wait_for(lock, std::chrono::milliseconds(500), [&] { return state->done; })) {
      ++state->shutdown_timeouts;
      state->status = 3;
      state->abandon = true;
      state->dropped += state->queue.size();
      state->queue.clear();
      lock.unlock();
      writer_.detach();  // owns shared State only; never accesses this or controller memory
      return;
    }
    lock.unlock();
    writer_.join();
  } catch (...) {
    ++state->io_errors;
    state->status = 3;
    if (writer_.joinable()) writer_.detach();
  }
}

void InferenceTrace::WriterLoop(std::shared_ptr<State> state) noexcept
{
  try {
    auto stream = state->stream_factory ? state->stream_factory(state->path)
                                        : std::make_unique<std::ofstream>(state->path);
    if (!stream || !*stream) throw std::runtime_error("trace open failed");
    std::ostream &out = *stream;
    for (;;) {
      InferenceTraceRecord record;
      {
        std::unique_lock<std::mutex> lock(state->mutex);
        state->ready.wait(lock, [&] { return state->stopping || !state->queue.empty(); });
        if (state->abandon || (state->queue.empty() && state->stopping)) break;
        record = std::move(state->queue.front());
        state->queue.pop_front();
      }
      Serialize(out, record);
      out.flush();
      if (!out) { ++state->dropped; throw std::runtime_error("trace write failed"); }
      ++state->written;
    }
    if (auto file = dynamic_cast<std::ofstream *>(stream.get())) {
      file->close();
      if (!*file) throw std::runtime_error("trace close failed");
    }
  } catch (...) {
    ++state->io_errors;
    state->status = 3;
    std::lock_guard<std::mutex> lock(state->mutex);
    state->dropped += state->queue.size();
    state->queue.clear();
  }
  {
    std::lock_guard<std::mutex> lock(state->mutex);
    state->enabled = false;
    if (state->status == 1) state->status = 2;
    state->done = true;
  }
  state->finished.notify_all();
}

bool InferenceTrace::enabled() const
{
  auto state = std::atomic_load(&state_);
  return state && state->enabled;
}
uint64_t InferenceTrace::dropped_records() const
{
  auto state = std::atomic_load(&state_); return state ? state->dropped.load() : 0;
}
uint64_t InferenceTrace::written_records() const
{
  auto state = std::atomic_load(&state_); return state ? state->written.load() : 0;
}
uint64_t InferenceTrace::io_errors() const
{
  auto state = std::atomic_load(&state_); return state ? state->io_errors.load() : 0;
}
uint64_t InferenceTrace::capture_errors() const
{
  auto state = std::atomic_load(&state_); return state ? state->capture_errors.load() : 0;
}
uint64_t InferenceTrace::shutdown_timeouts() const
{
  auto state = std::atomic_load(&state_); return state ? state->shutdown_timeouts.load() : 0;
}
const char *InferenceTrace::status() const
{
  if (setup_failed_) return "failed";
  auto state = std::atomic_load(&state_);
  if (!state) return "disabled";
  switch (state->status.load()) {
    case 1: return "enabled";
    case 2: return "finalized";
    default: return "failed";
  }
}
