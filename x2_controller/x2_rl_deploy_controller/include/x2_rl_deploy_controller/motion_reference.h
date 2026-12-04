#pragma once

#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include <Eigen/Geometry>
#include <yaml-cpp/yaml.h>

#include "x2_rl_deploy_controller/detail/yaml_fields.h"

/// Field parsers local to the reference-motion reader. One copy per translation unit is
/// acceptable: they are small, and keeping the reader header-only avoids a source file that
/// every host-logic target would otherwise have to list separately.
namespace x2_motion_detail {

inline bool Fail(std::string *error, const std::string &text) { return x2::detail::Fail(error, text); }

inline bool Scalar(const YAML::Node &node, const std::string &where, double *value, std::string *error) {
  if (!node || !node.IsScalar()) return Fail(error, where + " must be numeric");
  try { *value = node.as<double>(); } catch (const YAML::Exception &) { return Fail(error, where + " must be numeric"); }
  return std::isfinite(*value) ? true : Fail(error, where + " must be finite");
}

inline bool String(const YAML::Node &node, const std::string &where, std::string *value, std::string *error) {
  if (!node || !node.IsScalar()) return Fail(error, where + " must be a string");
  try { *value = node.as<std::string>(); } catch (const YAML::Exception &) { return Fail(error, where + " must be a string"); }
  return value->empty() ? Fail(error, where + " must not be empty") : true;
}

inline bool Integer(const YAML::Node &node, const std::string &where, int *value, std::string *error) {
  double number = 0.0;
  if (!Scalar(node, where, &number, error) || number != std::floor(number) ||
      number < std::numeric_limits<int>::min() || number > std::numeric_limits<int>::max()) {
    return Fail(error, where + " must be an integer");
  }
  *value = static_cast<int>(number);
  return true;
}

inline bool FloatArray(const YAML::Node &node, const std::string &where, std::size_t count,
                       std::vector<float> *out, std::string *error) {
  if (!node || !node.IsSequence() || node.size() != count)
    return Fail(error, where + " must have exactly " + std::to_string(count) + " entries");
  out->clear(); out->reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    double value = 0.0;
    if (!Scalar(node[i], where + "[" + std::to_string(i) + "]", &value, error)) return false;
    const float converted = static_cast<float>(value);
    if (!std::isfinite(converted))
      return Fail(error, where + "[" + std::to_string(i) + "] overflows float32");
    out->push_back(converted);
  }
  return true;
}

inline bool StringArray(const YAML::Node &node, const std::string &where, std::size_t count,
                        std::vector<std::string> *out, std::string *error) {
  if (!node || !node.IsSequence() || node.size() != count)
    return Fail(error, where + " must have exactly " + std::to_string(count) + " entries");
  out->clear(); out->reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    std::string value;
    if (!String(node[i], where + "[" + std::to_string(i) + "]", &value, error)) return false;
    out->push_back(value);
  }
  return true;
}

inline bool Quaternion(const YAML::Node &node, const std::string &where, Eigen::Quaternionf *out,
                       std::string *error) {
  std::vector<float> values;
  if (!FloatArray(node, where, 4, &values, error)) return false;
  Eigen::Quaternionf quaternion(values[0], values[1], values[2], values[3]);
  const float norm = quaternion.norm();
  if (!std::isfinite(norm) || norm < 1e-6F || std::abs(norm - 1.0F) > 0.05F)
    return Fail(error, where + " is nonfinite or non-unit");
  *out = quaternion.normalized();
  return true;
}

inline Eigen::Quaternionf YawOnly(const Eigen::Quaternionf &quaternion) {
  const double yaw = std::atan2(2.0 * (quaternion.w() * quaternion.z() + quaternion.x() * quaternion.y()),
                                1.0 - 2.0 * (quaternion.y() * quaternion.y() + quaternion.z() * quaternion.z()));
  return Eigen::Quaternionf(static_cast<float>(std::cos(yaw / 2.0)), 0.0F, 0.0F,
                            static_cast<float>(std::sin(yaw / 2.0)));
}

}  // namespace x2_motion_detail

/// Immutable motion samples loaded from a reference bundle (YAML `mjlab-vae-motion`,
/// version 2, 50 fps). Lookup is deliberately pure: it never advances a clock; the runtime
/// advances the accepted-step token separately.
///
/// This type is shared by the tracking, joint-pose and tennis reference paths. It used to live
/// in the VAE adapter header; it is not VAE-specific.
class MotionReference
{
 public:
  struct Frame {
    Eigen::VectorXf q;
    Eigen::VectorXf dq;
    Eigen::Quaternionf anchor{Eigen::Quaternionf::Identity()};
  };

  bool Load(const std::string &bytes, const std::vector<std::string> &expected_joint_order,
            std::string *error) {
    using namespace x2_motion_detail;
    YAML::Node root;
    try { root = YAML::Load(bytes); } catch (const YAML::Exception &exception) { return Fail(error, "cannot parse motion: " + std::string(exception.what())); }
    if (!x2::detail::StrictMap(root, {"anchor_quat_wxyz", "dq", "format", "fps", "frames", "joint_order", "q", "version"}, "motion", error)) return false;
    int version = 0, frame_count = 0; double fps = 0.0; std::string format;
    if (!Integer(root["version"], "motion.version", &version, error) || version != 2 || !Integer(root["frames"], "motion.frames", &frame_count, error) || frame_count <= 0 || !Scalar(root["fps"], "motion.fps", &fps, error) || fps != 50.0 || !String(root["format"], "motion.format", &format, error) || format != "mjlab-vae-motion") return Fail(error, "motion version/FPS/format is unsupported");
    if (!StringArray(root["joint_order"], "motion.joint_order", expected_joint_order.size(), &joint_order_, error) || !(joint_order_ == expected_joint_order ? true : Fail(error, "motion.joint_order order does not match the deployment contract"))) return false;
    if (!root["q"].IsSequence() || root["q"].size() != static_cast<std::size_t>(frame_count) || !root["dq"].IsSequence() || root["dq"].size() != static_cast<std::size_t>(frame_count) || !root["anchor_quat_wxyz"].IsSequence() || root["anchor_quat_wxyz"].size() != static_cast<std::size_t>(frame_count)) return Fail(error, "motion arrays do not match frames");
    frames_.clear(); frames_.reserve(static_cast<std::size_t>(frame_count));
    for (int i = 0; i < frame_count; ++i) {
      std::vector<float> q, dq; Frame frame;
      if (!FloatArray(root["q"][i], "motion.q[" + std::to_string(i) + "]", expected_joint_order.size(), &q, error) || !FloatArray(root["dq"][i], "motion.dq[" + std::to_string(i) + "]", expected_joint_order.size(), &dq, error) || !Quaternion(root["anchor_quat_wxyz"][i], "motion.anchor_quat_wxyz[" + std::to_string(i) + "]", &frame.anchor, error)) return false;
      frame.q = Eigen::Map<const Eigen::VectorXf>(q.data(), static_cast<Eigen::Index>(q.size())); frame.dq = Eigen::Map<const Eigen::VectorXf>(dq.data(), static_cast<Eigen::Index>(dq.size())); frames_.push_back(std::move(frame));
    }
    frame_count_ = frame_count; fps_ = fps; Reset(); if (error) error->clear(); return true;
  }

  /// `entry_frame` selects which reference frame supplies the yaw the alignment targets.
  bool SetEntryAlignment(const Eigen::Quaternionf &robot_anchor, std::string *error,
                         int entry_frame = 0) {
    using namespace x2_motion_detail;
    if (frames_.empty()) return Fail(error, "motion has no frames");
    if (entry_frame < 0 || entry_frame >= frame_count_) return Fail(error, "motion entry frame index out of bounds");
    if (!robot_anchor.coeffs().allFinite() || robot_anchor.norm() < 1e-6F) return Fail(error, "robot anchor quaternion is invalid");
    alignment_ = YawOnly(robot_anchor.normalized()) * YawOnly(frames_[static_cast<std::size_t>(entry_frame)].anchor).conjugate(); aligned_ = true; return true;
  }

  bool FrameAt(int index, Frame *frame, std::string *error) const {
    using namespace x2_motion_detail;
    if (!frame) return Fail(error, "motion frame output is null");
    if (index < 0 || index >= frame_count_) return Fail(error, "motion frame index out of bounds");
    *frame = frames_[static_cast<std::size_t>(index)]; if (aligned_) frame->anchor = (alignment_ * frame->anchor).normalized(); return true;
  }

  bool Current(Frame *frame, std::string *error) const { return FrameAt(current_frame_, frame, error); }
  void Reset() { current_frame_ = 0; endpoint_emitted_ = false; }
  void AcceptStep() { if (current_frame_ + 1 < frame_count_) ++current_frame_; else endpoint_emitted_ = true; }
  int frame_count() const { return frame_count_; }
  int current_frame() const { return current_frame_; }
  double fps() const { return fps_; }
  bool at_endpoint() const { return frame_count_ > 0 && current_frame_ == frame_count_ - 1; }
  bool endpoint_emitted() const { return endpoint_emitted_; }
  const Eigen::Quaternionf &yaw_alignment() const { return alignment_; }
  const std::string &teacher_id() const { return teacher_id_; }
  void set_teacher_id(const std::string &id) { teacher_id_ = id; }

 private:
  std::vector<Frame> frames_;
  std::vector<std::string> joint_order_;
  std::string teacher_id_;
  int frame_count_{0};
  int current_frame_{0};
  double fps_{0.0};
  Eigen::Quaternionf alignment_{Eigen::Quaternionf::Identity()};
  bool aligned_{false};
  bool endpoint_emitted_{false};
};
