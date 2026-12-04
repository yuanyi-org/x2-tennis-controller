#pragma once

#include <map>
#include <string>
#include <vector>

#include <Eigen/Geometry>

/// Supported tracking anchor frames.  NONE means the observation plan does not
/// consume a motion anchor (gravity-only or velocity contract).
enum class TrackingAnchor { NONE, PELVIS, TORSO };

inline const char *TrackingAnchorName(TrackingAnchor a) {
  switch (a) {
    case TrackingAnchor::PELVIS: return "pelvis";
    case TrackingAnchor::TORSO:  return "torso_link";
    default:                     return "none";
  }
}

/// Which physical IMU the controller reads for the IMU-backed observation terms and,
/// for a torso anchor, for the measured anchor orientation.
///
///   PELVIS — `/aima/hal/imu/torso/state` (the pelvis/hip mount; the topic name is
///            historical and does NOT mean the torso).
///   TORSO  — `/aima/hal/imu/chest/state` (the chest mount, rigidly attached to
///            `torso_link`; the topic name is `chest` and does NOT mean the pelvis).
///
/// Never infer this from a topic name or from a message `frame_id`: both HAL topics
/// report `frame_id: base_link`.  It is resolved from the export's declared sensor
/// provenance, or it stays PELVIS for a legacy export that declares none.
enum class ImuSource { PELVIS, TORSO };

inline const char *ImuSourceName(ImuSource s) {
  return s == ImuSource::TORSO ? "torso_imu" : "pelvis_imu";
}

/// Resolved contract from ONNX metadata: which anchor, its body-name in the reference
/// table and its resolved row index.  Orientation source describes how the measured
/// anchor quaternion is derived from sensor data.
struct AnchorContract {
  TrackingAnchor anchor{TrackingAnchor::NONE};
  std::string body_name;           ///< empty when anchor is NONE
  int body_index{-1};              ///< row index in body_quat_w, -1 when NONE
  std::string orientation_source;  ///< "pelvis_imu", "pelvis_imu_plus_waist_fk", "torso_imu", or ""
  ImuSource imu_source{ImuSource::PELVIS};  ///< physical IMU behind the IMU-derived terms
};

/// Resolve a supported anchor contract from ONNX metadata key-value pairs (the custom
/// metadata map on a tracking ONNX model).  When `needs_anchor` is true:
///   - Require metadata key "anchor_body_name" set to "pelvis" or "torso_link".
///   - Require metadata key "body_names" whose comma-separated entries contain the
///     anchor body name exactly once (no duplicates, no absence).
///   - Resolve body_index by name from the ordered body_names list.
///   - Reject unknown/unsupported anchor names, missing/empty/dubious metadata.
/// When `needs_anchor` is false, the returned contract is NONE with no validation
/// of anchor/body metadata.  Either way the resolved `imu_source` is reported, so an
/// anchor-free export still states which IMU backs its `base_ang_vel` term.
bool ResolveAnchorContract(const std::map<std::string, std::string> &metadata,
                           bool needs_anchor,
                           AnchorContract *contract,
                           std::string *error);

/// Typed overload that validates anchor_body_name and body_names directly (no metadata map).
/// Same validation rules as the metadata-map overload: requires needs_anchor for validation,
/// rejects empty/unsupported anchor names, duplicate/missing body entries.
bool ResolveAnchorContract(const std::string &anchor_body_name,
                           const std::vector<std::string> &body_names,
                           bool needs_anchor,
                           AnchorContract *contract,
                           std::string *error);

/// Resolve which physical IMU backs the export's `base_ang_vel` term, from the per-term
/// sensor provenance the exporter records alongside `observation_names`:
/// `observation_terms_sensor_name` / `_site` / `_body` (comma-separated, one entry per
/// observation term, empty for terms without a sensor).
///
/// Rules (fail closed, never guess):
///   - All three arrays absent  -> legacy export -> PELVIS.
///   - Any array present        -> every array must hold exactly one entry per
///     observation term, `base_ang_vel` must be one of those terms, and its site/body
///     must resolve to a supported mount:
///         site `imu_0` + body `pelvis`     -> PELVIS
///         site `imu_1` + body `torso_link` -> TORSO
///     Anything else (unknown site/body, mismatched pair, missing frame metadata,
///     truncated array, `base_ang_vel` absent) is an actionable error.  An optional
///     `robot/` entity prefix on either name is accepted.
bool ResolveImuSource(const std::vector<std::string> &observation_names,
                      const std::vector<std::string> &sensor_names,
                      const std::vector<std::string> &sensor_sites,
                      const std::vector<std::string> &sensor_bodies,
                      ImuSource *source,
                      std::string *error);

/// Raw-metadata overload of ResolveImuSource (parses the three CSV keys itself).
bool ResolveImuSource(const std::map<std::string, std::string> &metadata,
                      ImuSource *source,
                      std::string *error);

/// Fold a resolved IMU source into the anchor contract, enforcing the supported
/// (anchor, IMU) combinations and setting `orientation_source`:
///   pelvis anchor                     -> requires PELVIS; "pelvis_imu"
///   torso anchor + PELVIS IMU         -> "pelvis_imu_plus_waist_fk" (unchanged behavior)
///   torso anchor + TORSO IMU          -> "torso_imu" (measured torso, no waist FK)
/// A torso IMU with a pelvis anchor is rejected: the pelvis anchor reads the pelvis IMU
/// directly, so that combination is never trained and must not be silently accepted.
bool ApplyImuSource(ImuSource source, AnchorContract *contract, std::string *error);

/// Reject a contract that this controller cannot serve faithfully: a torso-IMU policy that
/// also consumes `projected_gravity`.  The trained gravity observation is the root (pelvis)
/// measurement in every export, and there is no torso-frame gravity source here, so the
/// alternative would be silently feeding the wrong frame.  Called by both the loader (so
/// `--check-config` reports it) and the adapter (so a direct caller cannot bypass it).
bool RejectTorsoImuGravity(const AnchorContract &contract,
                           bool plan_has_projected_gravity,
                           std::string *error);

/// Safe extraction of a reference quaternion from the body_quat_w table (rows = bodies,
/// cols = 4).  Returns false and leaves *quat unchanged when:
///   - body_index is out of bounds
///   - body_quat_w.cols() != 4
///   - the extracted quaternion contains non-finite values or is degenerate (norm < 1e-6)
bool ExtractReferenceQuaternion(const Eigen::MatrixXf &body_quat_w,
                                int body_index,
                                Eigen::Quaternionf *quat,
                                std::string *error);

/// Compute the measured tracking anchor body-to-world orientation from available
/// sensor data.
///   - PELVIS: returns a validated/normalized copy of pelvis_quat_w (waist_ypr
///     is not read; only used to check finiteness).
///   - TORSO: calls ComputeX2TorsoOrientation(pelvis_quat_w, waist_ypr, ...),
///     using the MJCF waist chain.
///   - NONE: returns false with a clear error message.
/// Returns false on any invalid input; *orientation is left unchanged on failure.
bool ComputeMeasuredAnchorOrientation(TrackingAnchor anchor,
                                      const Eigen::Quaternionf &pelvis_quat_w,
                                      const Eigen::Vector3f &waist_ypr,
                                      Eigen::Quaternionf *orientation,
                                      std::string *error);

/// Contract-driven overload.  The measured anchor source is taken from the resolved
/// contract, so the caller cannot disagree with the validated plan:
///   - PELVIS anchor: validated/normalized `pelvis_quat_w`; `torso_quat_w` and
///     `waist_ypr` are not read.
///   - TORSO anchor + PELVIS IMU (`pelvis_imu_plus_waist_fk`): the MJCF waist chain
///     composed with the pelvis IMU; `torso_quat_w` is not read.
///   - TORSO anchor + TORSO IMU (`torso_imu`): validated/normalized `torso_quat_w`
///     directly; the waist joints are never read.
///   - NONE: failure.
/// Returns false on any invalid input; *orientation is left unchanged on failure.  A
/// torso-IMU contract never falls back to the FK path, so a missing or bad torso IMU
/// fails closed instead of silently substituting a different frame.
bool ComputeMeasuredAnchorOrientation(const AnchorContract &contract,
                                      const Eigen::Quaternionf &pelvis_quat_w,
                                      const Eigen::Quaternionf &torso_quat_w,
                                      const Eigen::Vector3f &waist_ypr,
                                      Eigen::Quaternionf *orientation,
                                      std::string *error);