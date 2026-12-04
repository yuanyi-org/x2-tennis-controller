#pragma once

#include <string>

#include "x2_rl_deploy_controller/policy_adapter.h"

/// Exact adapter for the SDK's kuailechongbai motion policy.
///
/// Unlike mjlab tracking exports, this ONNX has no custom metadata.  Its companion
/// motion_control.yaml is the parameter authority.  The actor observation is:
///   ref_q(n), ref_qd(n), projected_gravity(3), base_ang_vel(3),
///   q-default(n), qd(n), previous_action(n), i.e. 5*n+6 (151 for n=29).
class VendorTrackingAdapter : public PolicyAdapter
{
 public:
  void Init(const PolicyMetadata &metadata);
  bool Validate(std::string *error) override;
  bool BuildObservation(const AdapterObsContext &ctx, Eigen::VectorXf *obs, std::string *error) override;
  bool BuildTarget(const Eigen::VectorXf &raw_action, double gain_multiplier, AdapterTarget *target,
                   std::string *error) override;

  void BeginTracking(const Eigen::VectorXf &probe_ref_pos, const Eigen::VectorXf &probe_ref_vel,
                     double start_frame, double frames_per_tick);
  void UpdateReference(const Eigen::VectorXf &joint_pos_out, const Eigen::VectorXf &joint_vel_out,
                       double lookup_time_step);
  void UpdateReference(const Eigen::VectorXf &joint_pos_out, const Eigen::VectorXf &joint_vel_out)
  {
    UpdateReference(joint_pos_out, joint_vel_out, time_step_);
  }


  void HoldReference(bool hold) { hold_reference_ = hold; }
  bool reference_held() const { return hold_reference_; }
  struct DiagnosticReference
  {
    bool valid{false};
    double cached_lookup_time_step{0.0};
    bool effective_table_frame_known{false};
    double effective_table_frame{0.0};
    Eigen::VectorXf pos{0, 1}; Eigen::VectorXf vel{0, 1};

  };
  DiagnosticReference diagnostic_reference() const {
    return {reference_valid_, reference_frame_, false, 0.0, ref_pos_, ref_vel_};
  }
  double time_step() const { return time_step_; }

  static int ObsSize(int joint_count) { return 5 * joint_count + 6; }

 private:
  double          reference_frame_{1.0};
  double          time_step_{1.0};
  double          frames_per_tick_{1.0};
  bool            hold_reference_{false};
  bool            reference_valid_{false};
  Eigen::VectorXf ref_pos_{0, 1};
  Eigen::VectorXf ref_vel_{0, 1};
};

/// Read the vendor SDK's motion_control.yaml and make the policy parameters explicit.
/// This is intentionally strict: accepting a changed SDK config without checking it
/// would invalidate a simulator-fidelity comparison.
bool LoadVendorTrackingMetadata(const std::string &vendor_config_path, PolicyMetadata *metadata,
                                int *start_frame, int *end_frame, int *warmup_frames,
                                std::string *error);
