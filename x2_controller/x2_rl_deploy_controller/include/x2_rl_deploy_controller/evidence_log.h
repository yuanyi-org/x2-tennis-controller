#pragma once

#include <atomic>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/policy_family_owner.h"

/**
 * @brief Run evidence: an in-memory ring buffer flushed on fault/end, an append-only
 * events file, and a per-run manifest (design section 11).
 *
 * The ring buffer holds one entry per control cycle (about 5 s at 500 Hz) and is flushed
 * to CSV when the run latches or ends. Logging failure is an evidence problem, never a
 * reason to stop motion.
 */
struct EvidenceSample
{
  double          t_wall{0.0};         // unix seconds
  double          t_mono{0.0};         // monotonic seconds since controller start
  int             state{0};            // runtime mode (see hardware_runtime.h)
  long long       sensor_age_us{0};    // worst armed-sensor age, microseconds
  long long       action_age_us{0};    // last accepted action age, microseconds (-1 = none)
  // Wall time of one synchronous PolicyManager::Tick, the owner-budget cost that contains the
  // runner inference. Not the ONNX call alone; a handover tick can contain two inferences.
  // The run manifest labels this scope with kEvidenceInferenceMsScope.
  double          inference_ms{0.0};
  long long       inference_seq{-1};
  // Control tick of the cycle that produced this sample: the policy manager tick, which is the
  // same counter the D5 lanes stamp into their trace's `control_tick`.  It exists so an offline
  // reader can join a sample row to a trace record exactly -- the CSV is a ring that drops the
  // oldest rows, so a row index is not a tick, and the trace records no clock.
  long long       control_tick{-1};
  std::string     active_policy_identity{PolicyFamilyLabel(PolicyFamilyId::STANDING)};
  long long       engagement_generation{0};
  long long       true_observation_width{0};
  // Joint values in metadata joint order (31 for the standing release).
  std::vector<double> joint_pos;
  std::vector<double> joint_vel;
  std::vector<double> joint_effort;
  // Commanded torque of this cycle: kp*(target - q) + kd*(0 - dq) with the published gains and the
  // pipeline target.  It is the DEMAND, before the joint lock and the torque ceiling rewrite the
  // target; `published_position` is what the actuator is actually sent, so at a clamped joint this
  // column still reports the over-limit request and `pub*` reports the ceiling.  It is a command,
  // not a measurement: the simulator publishes a zero joint effort, so `joint_effort` alone leaves
  // the sim side with no torque to read.
  std::vector<double> commanded_effort;
  std::vector<double> target_position;
  std::vector<double> published_position;
  std::vector<double> published_stiffness;
  std::vector<double> published_damping;
  // Vector supplied by the manager before any handover entry refresh. It can differ from the
  // final seeded input or a prepared first-action input. CSV rows zero-pad it to a fixed width.
  // This is runner_input, not the VAE/D5 decoder's 99-value conditioning.
  std::vector<float>  observation;
  std::vector<float>  raw_action;
  double          quat_w{1.0}, quat_x{0.0}, quat_y{0.0}, quat_z{0.0};
  double          ang_vel_x{0.0}, ang_vel_y{0.0}, ang_vel_z{0.0};
  // Raw motion-capture measurement from the frame the control tick used, in the CAPTURE WORLD
  // frame, before the conversion into the pelvis frame.  With the robot body pose from the same
  // frame this gives the ball's world position and velocity without inverting a transform.
  int             mocap_valid{0};
  long long       mocap_frame_id{-1};
  long long       mocap_capture_stamp_us{0};   // receipt minus the configured capture offset
  long long       mocap_receipt_us{0};         // monotonic receipt instant of that frame
  double          ball_wx{0.0}, ball_wy{0.0}, ball_wz{0.0};
  double          robot_wx{0.0}, robot_wy{0.0}, robot_wz{0.0};
  double          robot_qw{1.0}, robot_qx{0.0}, robot_qy{0.0}, robot_qz{0.0};
  // Legacy motion-clock column. The synchronous manager path does not populate it.
  double          time_step{0.0};
};

/// CSV `active_policy_identity` for one manager owner. The synchronous policy manager is the
/// single ownership authority; the retired control-loop snapshot used to name the policy here,
/// so after that snapshot stopped updating every record read "standing" even while a VAE or D5
/// bundle owned the command. A named bundle reports its own contract identity (the analyzer maps
/// the observation layout by that identity); the single-model lanes report their family label; the
/// JOINT_DEFAULT hold runs no inference and reports its own owner name, so its records are never
/// mistaken for standing-policy inference. An empty owner means no publishable command and returns
/// an empty identity, never a fabricated lane.
std::string ManagerEvidenceIdentity(const std::string &owner, bool named_policy_mode,
                                    const std::string &named_bundle_name);

/// Evidence semantics written into every run manifest alongside the samples. The recorded
/// observation is the manager-supplied runner input, and `inference_ms` is the synchronous
/// manager-tick wall time; a reader that assumes policy conditioning or ONNX-only timing would
/// misread the CSV.
inline constexpr const char *kEvidenceObservationRepresentation = "runner_input";
inline constexpr const char *kEvidenceInferenceMsScope = "policy_manager_tick_wall_time";
/// `tgt*` and `cmd_eff*` carry the pipeline demand; the joint lock and the torque ceiling rewrite
/// the target afterwards, and `pub*` records what was published.  A reader who takes `cmd_eff` for
/// the command reads a clamped joint as a ceiling that did not act.
inline constexpr const char *kEvidenceTargetScope =
    "tgt=demand_before_lock_and_ceiling; pub=published";

/// One coherent manager-tick evidence record. Every field is taken from ONE manager tick, after
/// PolicyManager::Tick returned and ownership was committed, so a handover can never pair one
/// lane's observation with another lane's identity, generation or action.
struct ManagerEvidenceBundle
{
  std::string        owner;                  // manager owner selected POST-tick; empty = none
  std::string        identity;               // CSV active_policy_identity for that owner
  long long          engagement_generation{0};
  std::vector<float> observation;            // manager-supplied input before handover entry refresh
  bool               has_observation{false}; // false: no this-tick input, never a prior tick's
  std::vector<float> raw_action;             // accepted raw action of that owner
  long long          sequence{-1};           // accepted inference sequence
  double             inference_ms{0.0};      // measured manager-tick wall time
};

/// Bounded per-tick cache of the runner input the manager supplied to each lane. The runtime
/// clears it at the start of every manager inference tick, writes one entry per lane in
/// BuildManagerObservation, and reads it after the tick, so an entry is valid only for the tick
/// that wrote it.
class ManagerEvidenceCache
{
 public:
  /// Drop every entry. Called once per manager inference tick so a stale entry can never be
  /// relabelled with the current owner or generation.
  void Clear() { entries_.clear(); }

  /// Record this tick's runner input for one lane.
  void Set(const std::string &runner_id, const std::vector<double> &observation)
  {
    entries_[runner_id].assign(observation.begin(), observation.end());
  }

  /// True and copies the entry only when THIS tick wrote that exact lane's input.
  bool Take(const std::string &runner_id, std::vector<float> *observation) const
  {
    const auto it = entries_.find(runner_id);
    if (it == entries_.end()) return false;
    if (observation != nullptr) *observation = it->second;
    return true;
  }

 private:
  std::map<std::string, std::vector<float>> entries_;  // at most one entry per registered lane
};

/// Assemble one coherent evidence bundle. `owner` is the manager owner selected AFTER the tick.
/// The observation comes only from this tick's cache entry for that owner and stays absent when
/// the cache has no entry for it, so a previous episode's or another lane's vector is never
/// relabelled with the current identity or generation. The JOINT_DEFAULT hold performs no
/// inference, so it has no observation to report: its record carries no observation rather than
/// borrowing the standing lane's input.
ManagerEvidenceBundle ResolveManagerEvidenceBundle(const ManagerEvidenceCache &cache,
                                                   const std::string &owner, bool named_policy_mode,
                                                   const std::string &named_bundle_name,
                                                   long long engagement_generation,
                                                   const std::vector<double> &raw_action,
                                                   long long sequence, double inference_ms);

class EvidenceLog
{
 public:
  /// Prepare the evidence directory (created recursively, best effort) and report whether
  /// logging can work. Returns false, with `error` filled in, when the directory cannot be
  /// used; logging is then disabled so the operator is told instead of silently getting no
  /// files. Logging failure is an evidence problem, never a reason to stop motion.
  bool Configure(const std::string &directory, double ring_buffer_s, double control_period_s,
                 std::string *error = nullptr);

  /// One control-cycle sample. Cheap: copies into the ring under a mutex.
  void PushSample(const EvidenceSample &sample);

  /// Structured event (mode transition, latch, clamp threshold, startup facts...).
  void Event(const std::string &kind, const std::string &detail);

  /// Write a scalar string run header fact into the manifest (called once at startup).
  void SetManifestField(const std::string &key, const std::string &value);

  /// Store a structured manifest value (for stable schema/layout arrays).  The caller must
  /// supply one complete JSON value; scalar metadata continues to use SetManifestField.
  void SetManifestJsonField(const std::string &key, const std::string &json_value);

  /// Flush ring buffer to samples_<run>.csv, finish events_<run>.jsonl, write manifest_<run>.json.
  /// Safe to call more than once.
  void Finalize(const std::string &stop_reason);

  bool enabled() const { return enabled_; }

  /// Empty when every expected file was written; otherwise why evidence is incomplete. Read
  /// after Finalize so a failed write becomes a log line instead of a silent empty directory.
  std::string WriteError() const;

  /// Number of samples still held in the ring (0 after a successful Finalize).
  size_t buffered_samples() const;

 private:

  // mutable: the const accessors below (WriteError, buffered_samples) report under the lock.
  mutable std::mutex   mutex_;
  std::string          directory_;
  std::string          run_id_;
  double               control_period_s_{0.002};
  size_t               capacity_{2500};
  std::deque<EvidenceSample> ring_;
  bool                 enabled_{false};
  bool                 finalized_{false};
  std::string          write_error_;
  std::map<std::string, std::string> manifest_;
  std::map<std::string, std::string> manifest_json_;
  std::vector<std::string>           events_;
};
