#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <ostream>
#include <string>
#include <thread>
#include <vector>

/// Immutable input provenance and output from one inference attempt. Success means ORT
/// returned a valid action, not that the control loop subsequently accepted that action.
struct InferenceTraceRecord
{
  uint64_t snapshot_id{0};
  int64_t assembly_mono_us{0};
  int64_t assembly_wall_ns{0};
  int64_t consumed_mono_us{0};
  int64_t inference_mono_us{0};
  long long inference_seq{-1};
  unsigned long long engagement_generation{0};
  unsigned long long source_generation{0};
  bool source_provenance_valid{true};  // false if engagement changed during assembly
  std::string policy;
  std::string policy_family;
  std::string policy_model_sha256;
  std::string policy_contract_json;  // raw JSON from the checked LoadedPolicy contract
  std::string outcome{"not_run"};
  std::string outcome_detail;
  std::vector<float> observation;  // actual float32 ONNX input, before graph normalization
  float time_step{0.0F};
  bool has_time_step{false};
  std::vector<float> raw_action;
  // VAE v2 fields; absent on legacy records, preserving old readers' fields.
  bool has_vae_request{false};
  uint64_t policy_step_token{0};
  int reference_frame{-1};
  int64_t source_time_us{0};
  int64_t encoder_duration_us{0};
  int64_t decoder_duration_us{0};
  std::vector<float> vae_reference;
  std::vector<float> vae_conditioning;
  std::vector<float> vae_previous_action;
  std::vector<float> vae_latent;
  std::string acceptance;
  uint64_t accepted_clock_before{0};
  uint64_t accepted_clock_after{0};
  std::vector<float> previous_raw_action;
  long long previous_action_seq{-1};
  std::vector<std::string> joint_names;
  std::vector<float> joint_pos;
  std::vector<float> joint_vel;
  std::vector<int64_t> joint_source_stamp_us;
  std::vector<uint8_t> joint_source_stamp_valid;
  int64_t imu_source_stamp_us{0};
  bool imu_source_stamp_valid{false};
  int64_t imu_receive_mono_us{0};
  std::vector<int64_t> joint_receive_mono_us;
  float pelvis_quat_w{1.0F}, pelvis_quat_x{0.0F}, pelvis_quat_y{0.0F}, pelvis_quat_z{0.0F};
  // gyro_x/y/z hold the RESOLVED IMU source's body-frame angular velocity: the pelvis gyro
  // unless the policy's metadata declared the torso IMU (see selected_imu_source).
  float gyro_x{0.0F}, gyro_y{0.0F}, gyro_z{0.0F};
  // Physical IMU the IMU-derived terms were read from: "pelvis_imu" or "torso_imu".
  // Empty when no IMU-backed term was traced. Never inferred from a topic name.
  std::string selected_imu_source;
  // Raw IMU measurements the runtime actually held for this tick, independent of which one
  // the contract selected, so a wrong/silent source is visible in the record.
  bool has_measured_pelvis_imu{false};
  bool has_measured_torso_imu{false};
  float measured_torso_quat_w{1.0F}, measured_torso_quat_x{0.0F}, measured_torso_quat_y{0.0F}, measured_torso_quat_z{0.0F};
  // Frame-neutral measured anchor (populated for both PELVIS and TORSO; absent for NONE).
  bool has_measured_anchor{false};
  std::string selected_anchor_name;
  std::string selected_anchor_source;
  float measured_anchor_quat_w{1.0F}, measured_anchor_quat_x{0.0F}, measured_anchor_quat_y{0.0F}, measured_anchor_quat_z{0.0F};
  // Frame-neutral reference anchor (populated for both PELVIS and TORSO; absent for NONE).
  bool has_reference_anchor{false};
  std::string reference_anchor_name;
  int reference_anchor_index{-1};
  float reference_anchor_quat_w{1.0F}, reference_anchor_quat_x{0.0F}, reference_anchor_quat_y{0.0F}, reference_anchor_quat_z{0.0F};
  // Torso-only aliases (backward compat): populated only when selected_anchor == TORSO.
  bool has_robot_torso_quat{false};
  float robot_torso_quat_w{1.0F}, robot_torso_quat_x{0.0F}, robot_torso_quat_y{0.0F}, robot_torso_quat_z{0.0F};
  bool has_cached_reference{false};
  double cached_lookup_time_step{0.0};  // exact float32 input that produced cached arrays
  bool effective_table_frame_known{false};
  double effective_table_frame{0.0};
  std::vector<float> cached_reference_pos;
  std::vector<float> cached_reference_vel;
  // Torso-only aliases (backward compat): populated only when selected_anchor == TORSO.
  bool has_reference_torso_quat{false};
  float reference_torso_quat_w{1.0F}, reference_torso_quat_x{0.0F}, reference_torso_quat_y{0.0F}, reference_torso_quat_z{0.0F};
  bool has_yaw_alignment{false};
  float yaw_alignment_quat_w{1.0F}, yaw_alignment_quat_x{0.0F}, yaw_alignment_quat_y{0.0F}, yaw_alignment_quat_z{0.0F};
};

/// Opt-in bounded queue. Only the background writer serializes/writes records.
/// Configure/Finalize are owner-thread lifecycle operations; Enqueue may run concurrently.
/// Finalize waits at most 500ms for draining. A stalled writer retains only shared state,
/// never this/controller memory, and finishes or abandons its tail when filesystem IO returns.
class InferenceTrace
{
 public:
  // Optional sink factory for isolated tests; production uses checked regular-file IO.
  using StreamFactory = std::function<std::unique_ptr<std::ostream>(const std::string &)>;
  ~InferenceTrace();
  InferenceTrace() = default;
  explicit InferenceTrace(StreamFactory factory) : stream_factory_(std::move(factory)) {}
  InferenceTrace(const InferenceTrace &) = delete;
  InferenceTrace &operator=(const InferenceTrace &) = delete;

  bool Configure(const std::string &directory, size_t queue_capacity,
                 const std::map<std::string, std::string> &metadata, std::string *error);
  void Enqueue(const InferenceTraceRecord &record) noexcept;
  void Finalize() noexcept;
  void CaptureError() noexcept;
  bool enabled() const;
  uint64_t dropped_records() const;
  uint64_t written_records() const;
  uint64_t io_errors() const;
  uint64_t capture_errors() const;
  uint64_t shutdown_timeouts() const;
  const char *status() const;

 private:
  struct State;
  static void WriterLoop(std::shared_ptr<State> state) noexcept;
  std::shared_ptr<State> state_;
  StreamFactory stream_factory_;
  std::thread writer_;
  std::atomic<bool> setup_failed_{false};
};
