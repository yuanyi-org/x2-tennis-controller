#include "x2_rl_deploy_controller/vendor_tracking_adapter.h"

#include <yaml-cpp/yaml.h>

#include <cmath>
#include <sstream>

namespace
{
template <typename T>
bool ReadVector(const YAML::Node &node, std::vector<T> *out, const char *name, std::string *error)
{
  if (!node || !node.IsSequence()) {
    if (error) *error = std::string("vendor rl_config.") + name + " must be a sequence";
    return false;
  }
  out->clear();
  try {
    for (const auto &item : node) out->push_back(item.as<T>());
  } catch (const YAML::Exception &e) {
    if (error) *error = std::string("vendor rl_config.") + name + ": " + e.what();
    return false;
  }
  return true;
}

template <typename T>
bool ReadScalar(const YAML::Node &node, T *out, const char *name, std::string *error)
{
  const std::string field = std::string("vendor rl_config.") + name;
  if (!node || !node.IsScalar()) {
    if (error) *error = field + " must be a scalar";
    return false;
  }
  try {
    *out = node.as<T>();
  } catch (const YAML::Exception &e) {
    if (error) *error = field + ": " + e.what();
    return false;
  }
  return true;
}

bool IsFinite(const std::vector<double> &values)
{
  for (double v : values) {
    if (!std::isfinite(v)) return false;
  }
  return true;
}
}  // namespace

bool LoadVendorTrackingMetadata(const std::string &vendor_config_path, PolicyMetadata *metadata,
                                int *start_frame, int *end_frame, int *warmup_frames,
                                std::string *error)
{
  auto fail = [error](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  YAML::Node root;
  try {
    root = YAML::LoadFile(vendor_config_path);
  } catch (const YAML::Exception &e) {
    return fail(std::string("cannot parse vendor config: ") + e.what());
  }
  if (!root || !root.IsMap()) return fail("vendor config root must be a map");
  const YAML::Node rl = root["rl_config"];
  if (!rl || !rl.IsMap()) return fail("vendor config has no rl_config map");

  PolicyMetadata result;
  if (!ReadVector<std::string>(rl["seq"], &result.joint_names, "seq", error)) return false;
  std::vector<std::string> action_names;
  if (!ReadVector<std::string>(rl["action_seq"], &action_names, "action_seq", error)) return false;
  if (action_names != result.joint_names) return fail("vendor action_seq differs from seq; this adapter requires identical ordering");
  if (!ReadVector<double>(rl["default_dof_pos"], &result.default_joint_pos, "default_dof_pos", error)) return false;
  if (!ReadVector<double>(rl["kps"], &result.joint_stiffness, "kps", error)) return false;
  if (!ReadVector<double>(rl["kds"], &result.joint_damping, "kds", error)) return false;
  if (result.joint_names.size() != 29 || result.default_joint_pos.size() != 29 ||
      result.joint_stiffness.size() != 29 || result.joint_damping.size() != 29) {
    return fail("vendor config must define exactly 29 seq/default_dof_pos/kps/kds values");
  }
  if (!IsFinite(result.default_joint_pos) || !IsFinite(result.joint_stiffness) || !IsFinite(result.joint_damping)) {
    return fail("vendor config contains a non-finite position or gain");
  }
  for (double v : result.joint_stiffness) if (v < 0.0) return fail("vendor config has a negative kp");
  for (double v : result.joint_damping) if (v < 0.0) return fail("vendor config has a negative kd");

  if (!rl["action_scale"] || !rl["action_scale"].IsScalar()) return fail("vendor rl_config.action_scale must be a scalar");
  double action_scale = 0.0;
  int num_q = 0, num_actions = 0, num_obs = 0;
  try {
    action_scale = rl["action_scale"].as<double>();
    num_q = rl["num_q"].as<int>();
    num_actions = rl["num_actions"].as<int>();
    num_obs = rl["num_obs"].as<int>();
  } catch (const YAML::Exception &e) {
    return fail(std::string("vendor scalar contract: ") + e.what());
  }
  if (action_scale != 0.25 || num_q != 29 || num_actions != 29 || num_obs != VendorTrackingAdapter::ObsSize(29)) {
    return fail("vendor config contract changed (need q/actions=29, obs=151, action_scale=0.25)");
  }
  result.action_scale.assign(29, action_scale);
  result.observation_names = {"reference_joint_pos", "reference_joint_vel", "projected_gravity", "base_ang_vel",
                              "joint_pos", "joint_vel", "actions"};
  result.observation_terms_scale = {1.0, 1.0, 1.0, 0.25, 1.0, 0.05, 1.0};
  result.command_names = {"motion"};

  const YAML::Node scales = rl["obs_scales"];
  if (!scales || !scales.IsMap()) return fail("vendor rl_config.obs_scales must be a map");
  double ang_vel_scale = 0.0;
  double dof_pos_scale = 0.0;
  double dof_vel_scale = 0.0;
  double actions_scale = 0.0;
  if (!ReadScalar(scales["ang_vel"], &ang_vel_scale, "obs_scales.ang_vel", error) ||
      !ReadScalar(scales["dof_pos"], &dof_pos_scale, "obs_scales.dof_pos", error) ||
      !ReadScalar(scales["dof_vel"], &dof_vel_scale, "obs_scales.dof_vel", error) ||
      !ReadScalar(scales["actions"], &actions_scale, "obs_scales.actions", error)) {
    return false;
  }
  if (ang_vel_scale != 0.25 || dof_pos_scale != 1.0 || dof_vel_scale != 0.05 || actions_scale != 1.0) {
    return fail("vendor config observation scales changed");
  }
  const YAML::Node phase = rl["phase"];
  const YAML::Node infer = rl["infer"];
  if (!phase || !infer) return fail("vendor config lacks rl_config.phase or rl_config.infer");
  try {
    *start_frame = phase["start_count"].as<int>();
    *end_frame = phase["end_count"].as<int>();
    *warmup_frames = infer["frame_stack"].as<int>();
  } catch (const YAML::Exception &e) {
    return fail(std::string("vendor phase/infer contract: ") + e.what());
  }
  if (*start_frame != 1 || *end_frame != 2820 || *warmup_frames != 5) {
    return fail("vendor phase contract changed (need start=1, end=2820, frame_stack=5)");
  }
  *metadata = std::move(result);
  if (error) error->clear();
  return true;
}

void VendorTrackingAdapter::Init(const PolicyMetadata &metadata)
{
  metadata_ = metadata;
  reference_valid_ = false;
  hold_reference_ = false;
}

bool VendorTrackingAdapter::Validate(std::string *error)
{
  auto fail = [error](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  const int n = static_cast<int>(metadata_.joint_names.size());
  if (n != 29) return fail("vendor adapter requires 29 joints");
  if (metadata_.default_joint_pos.size() != 29 || metadata_.joint_stiffness.size() != 29 ||
      metadata_.joint_damping.size() != 29 || metadata_.action_scale.size() != 29) {
    return fail("vendor adapter metadata vector length is not 29");
  }
  if (metadata_.observation_names != std::vector<std::string>{"reference_joint_pos", "reference_joint_vel",
                                                               "projected_gravity", "base_ang_vel", "joint_pos",
                                                               "joint_vel", "actions"}) {
    return fail("vendor adapter observation layout does not match the SDK contract");
  }
  if (metadata_.observation_terms_scale != std::vector<double>{1.0, 1.0, 1.0, 0.25, 1.0, 0.05, 1.0}) {
    return fail("vendor adapter observation scales do not match the SDK contract");
  }
  if (error) error->clear();
  return true;
}

bool VendorTrackingAdapter::BuildObservation(const AdapterObsContext &ctx, Eigen::VectorXf *obs, std::string *error)
{
  auto fail = [error](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  const int n = static_cast<int>(metadata_.joint_names.size());
  if (!reference_valid_) return fail("vendor reference has not been seeded");
  if (ctx.joint_pos.size() != n || ctx.joint_vel.size() != n || ctx.prev_action.size() != n ||
      ref_pos_.size() != n || ref_vel_.size() != n) return fail("vendor observation vector size mismatch");
  if (!ctx.projected_gravity.allFinite() || !ctx.ang_vel.allFinite() || !ctx.joint_pos.allFinite() ||
      !ctx.joint_vel.allFinite() || !ctx.prev_action.allFinite() || !ref_pos_.allFinite() || !ref_vel_.allFinite()) {
    return fail("vendor observation contains a non-finite value");
  }
  obs->resize(ObsSize(n));
  int offset = 0;
  obs->segment(offset, n) = ref_pos_; offset += n;
  obs->segment(offset, n) = ref_vel_; offset += n;
  obs->segment(offset, 3) = ctx.projected_gravity; offset += 3;
  obs->segment(offset, 3) = ctx.ang_vel * 0.25F; offset += 3;
  for (int i = 0; i < n; ++i) (*obs)(offset + i) = ctx.joint_pos(i) - static_cast<float>(metadata_.default_joint_pos[i]);
  offset += n;
  obs->segment(offset, n) = ctx.joint_vel * 0.05F; offset += n;
  obs->segment(offset, n) = ctx.prev_action; offset += n;
  if (offset != ObsSize(n)) return fail("vendor observation assembly length mismatch");
  if (error) error->clear();
  return true;
}

bool VendorTrackingAdapter::BuildTarget(const Eigen::VectorXf &raw_action, double gain_multiplier,
                                        AdapterTarget *target, std::string *error)
{
  return BuildAdapterTarget(metadata_, raw_action, gain_multiplier, target, error);
}

void VendorTrackingAdapter::BeginTracking(const Eigen::VectorXf &probe_ref_pos, const Eigen::VectorXf &probe_ref_vel,
                                          double start_frame, double frames_per_tick)
{
  const int n = static_cast<int>(metadata_.joint_names.size());
  ref_pos_ = probe_ref_pos.size() == n ? probe_ref_pos : Eigen::VectorXf::Zero(n);
  ref_vel_ = probe_ref_vel.size() == n ? probe_ref_vel : Eigen::VectorXf::Zero(n);
  time_step_ = start_frame;
  reference_frame_ = start_frame;
  frames_per_tick_ = frames_per_tick;
  hold_reference_ = false;
  reference_valid_ = ref_pos_.allFinite() && ref_vel_.allFinite();
}

void VendorTrackingAdapter::UpdateReference(const Eigen::VectorXf &joint_pos_out, const Eigen::VectorXf &joint_vel_out,
                                            double lookup_time_step)
{
  const int n = static_cast<int>(metadata_.joint_names.size());
  if (joint_pos_out.size() != n || joint_vel_out.size() != n || !joint_pos_out.allFinite() || !joint_vel_out.allFinite()) return;
  ref_pos_ = joint_pos_out;
  ref_vel_ = joint_vel_out;
  reference_valid_ = true;
  reference_frame_ = static_cast<double>(static_cast<float>(lookup_time_step));
  if (!hold_reference_) time_step_ += frames_per_tick_;
}
