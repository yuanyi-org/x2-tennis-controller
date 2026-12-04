#include "x2_rl_deploy_controller/evidence_log.h"
#include "x2_rl_deploy_controller/json_util.h"
#include "x2_rl_deploy_controller/policy_family_owner.h"

#include <sys/stat.h>
#include <sys/time.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <optional>

namespace
{
std::string NowStamp()
{
  struct timeval tv;
  gettimeofday(&tv, nullptr);
  struct tm tm_utc{};
  gmtime_r(&tv.tv_sec, &tm_utc);
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%04d%02d%02dT%02d%02d%02dZ", tm_utc.tm_year + 1900, tm_utc.tm_mon + 1, tm_utc.tm_mday,
                tm_utc.tm_hour, tm_utc.tm_min, tm_utc.tm_sec);
  return buf;
}

/// create -p: "logs/hardware_runs" needs its parents, and a single mkdir would fail silently
/// on a fresh working directory, leaving a run with no evidence and no error.
bool MakeDirectories(const std::string &path, std::string *error)
{
  if (path.empty()) return true;
  std::string built;
  size_t      pos = 0;
  while (pos <= path.size()) {
    const size_t slash = path.find('/', pos);
    built += path.substr(pos, slash == std::string::npos ? std::string::npos : slash - pos);
    if (!built.empty() && built != ".") {
      if (::mkdir(built.c_str(), 0755) != 0 && errno != EEXIST) {
        if (error) *error = "cannot create evidence directory " + built + ": " + std::strerror(errno);
        return false;
      }
    }
    if (slash == std::string::npos) break;
    built += '/';
    pos = slash + 1;
  }
  struct stat st{};
  if (::stat(path.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) {
    if (error) *error = "evidence path is not a directory: " + path;
    return false;
  }
  return true;
}

/// Column widths for samples_<run>.csv. The header, the rows and the zero padding must all
/// come from one place: the header used to be taken from whichever sample sat first in the
/// ring, so a command run whose first cycle predated the first inference lost the whole
/// act block for the file -- rows then carried unnamed trailing fields and any consumer
/// read the actions under the wrong names. Measure the widest sample in the ring instead.
struct BlockWidths
{
  size_t joint_pos{0}, joint_vel{0}, joint_effort{0}, commanded_effort{0}, target_position{0}, published_position{0},
      published_stiffness{0}, published_damping{0}, observation{0}, raw_action{0};

  void Cover(const EvidenceSample &s)
  {
    joint_pos           = std::max(joint_pos, s.joint_pos.size());
    joint_vel           = std::max(joint_vel, s.joint_vel.size());
    joint_effort        = std::max(joint_effort, s.joint_effort.size());
    commanded_effort    = std::max(commanded_effort, s.commanded_effort.size());
    target_position     = std::max(target_position, s.target_position.size());
    published_position  = std::max(published_position, s.published_position.size());
    published_stiffness = std::max(published_stiffness, s.published_stiffness.size());
    published_damping   = std::max(published_damping, s.published_damping.size());
    observation         = std::max(observation, s.observation.size());
    raw_action          = std::max(raw_action, s.raw_action.size());
  }

  /// Write one row's blocks, zero padding a sample that is narrower than the run's schema.
  void Write(std::ostream &f, const EvidenceSample &s) const
  {
    WriteBlock(f, s.joint_pos, joint_pos);
    WriteBlock(f, s.joint_vel, joint_vel);
    WriteBlock(f, s.joint_effort, joint_effort);
    WriteBlock(f, s.commanded_effort, commanded_effort);
    WriteBlock(f, s.target_position, target_position);
    WriteBlock(f, s.published_position, published_position);
    WriteBlock(f, s.published_stiffness, published_stiffness);
    WriteBlock(f, s.published_damping, published_damping);
    WriteBlock(f, s.observation, observation);
    WriteBlock(f, s.raw_action, raw_action);
  }

 private:
  template <typename T>
  static void WriteBlock(std::ostream &f, const std::vector<T> &values, size_t width)
  {
    for (size_t i = 0; i < width; ++i) f << "," << (i < values.size() ? values[i] : static_cast<T>(0));
  }
};
}  // namespace

std::string ManagerEvidenceIdentity(const std::string &owner, bool named_policy_mode,
                                    const std::string &named_bundle_name)
{
  if (owner.empty()) return std::string();
  // The STANDING family's two manager owners report different identities. The JOINT_DEFAULT hold
  // runs no inference, so its record keeps the hold's own name; the velocity hold reports the
  // standing label. Both still convert to PolicyFamilyId::STANDING for family-level logic.
  if (owner == policy_family_owner::kJointDefault) return policy_family_owner::kJointDefault;
  const std::optional<PolicyFamilyId> family = PolicyFamilyIdFromOwner(owner);
  if (family == PolicyFamilyId::STANDING) return PolicyFamilyLabel(PolicyFamilyId::STANDING);
  if (named_policy_mode) return named_bundle_name;
  if (family) return PolicyFamilyLabel(*family);
  return owner;
}

ManagerEvidenceBundle ResolveManagerEvidenceBundle(const ManagerEvidenceCache &cache,
                                                   const std::string &owner, bool named_policy_mode,
                                                   const std::string &named_bundle_name,
                                                   long long engagement_generation,
                                                   const std::vector<double> &raw_action,
                                                   long long sequence, double inference_ms)
{
  ManagerEvidenceBundle bundle;
  bundle.owner = owner;
  bundle.engagement_generation = engagement_generation;
  bundle.raw_action.reserve(raw_action.size());
  for (double value : raw_action) bundle.raw_action.push_back(static_cast<float>(value));
  bundle.sequence = sequence;
  bundle.inference_ms = inference_ms;
  if (owner.empty()) return bundle;  // no publishable command: no identity, no observation
  bundle.identity = ManagerEvidenceIdentity(owner, named_policy_mode, named_bundle_name);
  // The JOINT_DEFAULT hold performs no inference, so it has no observation to report: the sensor
  // snapshot the observation feed caches for it is the hold's own input, never a standing-lane
  // inference input. Its record reports none instead of borrowing the standing lane's vector.
  if (owner != policy_family_owner::kJointDefault) {
    bundle.has_observation = cache.Take(owner, &bundle.observation);
  }
  if (!bundle.has_observation) bundle.observation.clear();
  return bundle;
}

bool EvidenceLog::Configure(const std::string &directory, double ring_buffer_s, double control_period_s, std::string *error)
{
  std::lock_guard<std::mutex> lock(mutex_);
  directory_         = directory;
  control_period_s_  = control_period_s > 0.0 ? control_period_s : 0.002;
  capacity_          = static_cast<size_t>(std::max(1.0, ring_buffer_s / control_period_s_));
  run_id_            = NowStamp();
  enabled_           = !directory_.empty();
  write_error_.clear();
  if (!enabled_) {
    if (error) *error = "evidence.dir is empty";
    return false;
  }

  // Best effort: a missing directory degrades logging; it never stops motion. But an
  // unusable directory must be reported, otherwise the run ends with nothing to analyze.
  std::string dir_error;
  if (!MakeDirectories(directory_, &dir_error)) {
    enabled_ = false;
    if (error) *error = dir_error;
    return false;
  }
  const std::string probe = directory_ + "/.write_probe";
  std::ofstream     f(probe, std::ios::trunc);
  if (!f) {
    enabled_ = false;
    if (error) *error = "evidence directory is not writable: " + directory_;
    return false;
  }
  f << "probe";
  f.close();
  ::remove(probe.c_str());

  manifest_["run_id"]      = run_id_;
  manifest_["evidence_dir"] = directory_;
  manifest_["ring_buffer_s"] = std::to_string(ring_buffer_s);
  return true;
}

std::string EvidenceLog::WriteError() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return write_error_;
}

size_t EvidenceLog::buffered_samples() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return ring_.size();
}

void EvidenceLog::SetManifestField(const std::string &key, const std::string &value)
{
  std::lock_guard<std::mutex> lock(mutex_);
  manifest_[key] = value;
}

void EvidenceLog::SetManifestJsonField(const std::string &key, const std::string &json_value)
{
  std::lock_guard<std::mutex> lock(mutex_);
  manifest_json_[key] = json_value;
}

void EvidenceLog::PushSample(const EvidenceSample &sample)
{
  if (!enabled_) return;
  std::lock_guard<std::mutex> lock(mutex_);
  if (ring_.size() >= capacity_) ring_.pop_front();
  ring_.push_back(sample);
}

void EvidenceLog::Event(const std::string &kind, const std::string &detail)
{
  if (!enabled_) return;
  std::lock_guard<std::mutex> lock(mutex_);
  struct timeval tv;
  gettimeofday(&tv, nullptr);
  char stamp[32];
  std::snprintf(stamp, sizeof(stamp), "%.3f", tv.tv_sec + tv.tv_usec * 1e-6);
  // Build the record as a string, with the same field order, the same timestamp precision and
  // the same JsonQuote escaping as before.  A fixed-size buffer used to cap this at 511
  // characters, which silently truncated a seven-topic receive-diagnostics detail (~1 kB) into
  // invalid JSON.  The detail has no length limit; Finalize writes each record as one line.
  std::string line;
  line += "{\"t\": ";
  line += stamp;
  line += ", \"event\": ";
  line += JsonQuote(kind);
  line += ", \"detail\": ";
  line += JsonQuote(detail);
  line += "}";
  events_.emplace_back(std::move(line));
}

void EvidenceLog::Finalize(const std::string &stop_reason)
{
  if (!enabled_) return;
  std::lock_guard<std::mutex> lock(mutex_);
  // Idempotent: Shutdown can run from both the signal handler and main's return path. A second
  // pass would truncate the files the first one wrote and, since the ring is drained by then,
  // replace real evidence with an empty file.
  if (finalized_) return;
  finalized_ = true;
  manifest_["stop_reason"] = stop_reason;
  write_error_.clear();
  const size_t samples_at_finalize = ring_.size();

  // samples.csv: one row per ring entry, joint columns flattened in metadata order.
  const std::string samples_path = directory_ + "/samples_" + run_id_ + ".csv";
  if (samples_at_finalize == 0) {
    // Nothing was recorded (for example observe-only before any observation was ready). Do not
    // create an empty samples file: a 0-byte CSV looks like evidence and is not.
    manifest_["samples"] = "none recorded (no cycle produced a sample)";
  } else {
    std::ofstream f(samples_path, std::ios::trunc);
    if (!f) {
      write_error_ += "cannot write " + samples_path + "; ";
    } else {
      // One schema for the whole file, measured over every sample in the ring.
      f << std::setprecision(std::numeric_limits<double>::max_digits10);
      BlockWidths widths;
      for (const auto &s : ring_) widths.Cover(s);
      f << "t_wall,t_mono,state,sensor_age_us,action_age_us,inference_ms,inference_seq,active_policy_identity,engagement_generation,true_observation_width"
        << ",quat_w,quat_x,quat_y,quat_z,ang_vel_x,ang_vel_y,ang_vel_z,time_step,control_tick";
      for (size_t i = 0; i < widths.joint_pos; ++i) f << ",pos" << i;
      for (size_t i = 0; i < widths.joint_vel; ++i) f << ",vel" << i;
      for (size_t i = 0; i < widths.joint_effort; ++i) f << ",eff" << i;
      for (size_t i = 0; i < widths.commanded_effort; ++i) f << ",cmd_eff" << i;
      for (size_t i = 0; i < widths.target_position; ++i) f << ",tgt" << i;
      for (size_t i = 0; i < widths.published_position; ++i) f << ",pub" << i;
      for (size_t i = 0; i < widths.published_stiffness; ++i) f << ",kp" << i;
      for (size_t i = 0; i < widths.published_damping; ++i) f << ",kd" << i;
      for (size_t i = 0; i < widths.observation; ++i) f << ",obs" << i;
      for (size_t i = 0; i < widths.raw_action; ++i) f << ",act" << i;
      f << ",mocap_valid,mocap_frame_id,mocap_capture_stamp_us,mocap_receipt_us"
        << ",ball_wx,ball_wy,ball_wz,robot_wx,robot_wy,robot_wz"
        << ",robot_qw,robot_qx,robot_qy,robot_qz";
      f << "\n";
      while (!ring_.empty()) {
        const EvidenceSample &s = ring_.front();
        f << s.t_wall << "," << s.t_mono << "," << s.state << "," << s.sensor_age_us << "," << s.action_age_us << ","
          << s.inference_ms << "," << s.inference_seq << "," << s.active_policy_identity << ","
          << s.engagement_generation << "," << s.true_observation_width << "," << s.quat_w << "," << s.quat_x << "," << s.quat_y << ","
          << s.quat_z << "," << s.ang_vel_x << "," << s.ang_vel_y << "," << s.ang_vel_z << "," << s.time_step
          << "," << s.control_tick;
        widths.Write(f, s);
        f << "," << s.mocap_valid << "," << s.mocap_frame_id << "," << s.mocap_capture_stamp_us
          << "," << s.mocap_receipt_us << "," << s.ball_wx << "," << s.ball_wy << "," << s.ball_wz
          << "," << s.robot_wx << "," << s.robot_wy << "," << s.robot_wz
          << "," << s.robot_qw << "," << s.robot_qx << "," << s.robot_qy << "," << s.robot_qz;
        f << "\n";
        ring_.pop_front();
      }
    }
  }

  const std::string events_path = directory_ + "/events_" + run_id_ + ".jsonl";
  {
    std::ofstream f(events_path, std::ios::trunc);
    if (!f) {
      write_error_ += "cannot write " + events_path + "; ";
    } else {
      for (const auto &line : events_) f << line << "\n";
    }
  }

  const std::string manifest_path = directory_ + "/manifest_" + run_id_ + ".json";
  {
    std::ofstream f(manifest_path, std::ios::trunc);
    if (!f) {
      write_error_ += "cannot write " + manifest_path + "; ";
    } else {
      manifest_["buffered_samples"] = std::to_string(samples_at_finalize);
      manifest_["capacity_samples"] = std::to_string(capacity_);
      manifest_["control_period_s"] = std::to_string(control_period_s_);
      f << "{\n";
      bool first = true;
      for (const auto &[key, value] : manifest_) {
        if (!first) f << ",\n";
        first = false;
        f << "  " << JsonQuote(key) << ": " << JsonQuote(value);
      }
      for (const auto &[key, value] : manifest_json_) {
        if (!first) f << ",\n";
        first = false;
        f << "  " << JsonQuote(key) << ": " << value;
      }
      f << "\n}\n";
    }
  }
}
