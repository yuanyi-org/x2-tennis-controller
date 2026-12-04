#include "x2_rl_deploy_controller/anchor_contract.h"
#include "x2_rl_deploy_controller/x2_kinematics.h"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <sstream>
#include <set>

namespace
{

bool ParseBodyNames(const std::string &value, std::vector<std::string> *out)
{
  out->clear();
  std::istringstream stream(value);
  std::string item;
  while (std::getline(stream, item, ',')) {
    while (!item.empty() && std::isspace(static_cast<unsigned char>(item.front()))) item.erase(item.begin());
    while (!item.empty() && std::isspace(static_cast<unsigned char>(item.back()))) item.pop_back();
    if (item.empty()) return false;
    out->push_back(item);
  }
  return !value.empty() && value.back() != ',';
}

bool Fail(std::string *error, const std::string &text)
{
  if (error) { *error = text; }
  return false;
}

std::string Trim(const std::string &value)
{
  size_t begin = 0;
  size_t end = value.size();
  while (begin < end && std::isspace(static_cast<unsigned char>(value[begin]))) ++begin;
  while (end > begin && std::isspace(static_cast<unsigned char>(value[end - 1]))) --end;
  return value.substr(begin, end - begin);
}

/// Split a comma-separated metadata list while PRESERVING empty entries: the exporter
/// writes one entry per observation term and leaves the entry empty for terms that are
/// not backed by a sensor, so dropping empties would silently shift every later term.
/// A trailing delimiter is a real (empty) final entry, which getline would lose.
std::vector<std::string> SplitCsvPreservingEmpty(const std::string &value)
{
  std::vector<std::string> out;
  if (value.empty()) return out;  // callers report "present but empty"
  size_t start = 0;
  while (true) {
    const size_t comma = value.find(',', start);
    if (comma == std::string::npos) {
      out.push_back(Trim(value.substr(start)));
      return out;
    }
    out.push_back(Trim(value.substr(start, comma - start)));
    start = comma + 1;
  }
}

/// Compiled model names carry an entity prefix (``robot/imu_1``); the metadata
/// vocabulary (anchor_body_name, body_names) uses bare names.  Accept either by keeping
/// only the part after the last separator.
std::string StripEntityPrefix(const std::string &name)
{
  const size_t slash = name.find_last_of('/');
  return slash == std::string::npos ? name : name.substr(slash + 1);
}

const char *const kImuSensorNameKey = "observation_terms_sensor_name";
const char *const kImuSensorSiteKey = "observation_terms_sensor_site";
const char *const kImuSensorBodyKey = "observation_terms_sensor_body";

/// Validate one sensor-provenance list parsed from metadata.  Returns false with a
/// message that names the key, so a malformed export is actionable.
bool ParseSensorList(const std::map<std::string, std::string> &metadata, const char *key,
                     std::vector<std::string> *out, bool *present, std::string *error)
{
  const auto it = metadata.find(key);
  *present = it != metadata.end();
  if (!*present) {
    out->clear();
    return true;
  }
  *out = SplitCsvPreservingEmpty(it->second);
  if (out->empty()) {
    return Fail(error, std::string("policy metadata ") + key + " is present but empty");
  }
  return true;
}

bool ValidateAnchorBodyNames(const std::vector<std::string> &body_names,
                             const std::string &anchor_body_name,
                             int *anchor_index,
                             std::string *error)
{
  *anchor_index = -1;
  std::set<std::string> seen;
  for (size_t i = 0; i < body_names.size(); ++i) {
    if (body_names[i].empty() ||
        body_names[i].find_first_not_of(" \t\r\n") == std::string::npos) {
      return Fail(error, "body_names contains an empty entry");
    }
    if (!seen.insert(body_names[i]).second) {
      return Fail(error, "body '" + body_names[i] + "' appears more than once in body_names");
    }
    if (body_names[i] == anchor_body_name) {
      *anchor_index = static_cast<int>(i);
    }
  }
  if (*anchor_index < 0) {
    return Fail(error, "anchor_body_name '" + anchor_body_name + "' is absent from body_names");
  }
  return true;
}

bool SetContract(TrackingAnchor anchor, const std::string &anchor_body_name,
                 int anchor_index, AnchorContract *contract)
{
  contract->anchor = anchor;
  contract->body_name = anchor_body_name;
  contract->body_index = anchor_index;
  // Anchor-only defaults.  ApplyImuSource() may upgrade the torso row to the measured
  // torso IMU ("torso_imu") once the export's sensor provenance is known; the pelvis
  // rows are final here.
  switch (anchor) {
    case TrackingAnchor::PELVIS:
      contract->orientation_source = "pelvis_imu";
      break;
    case TrackingAnchor::TORSO:
      contract->orientation_source = "pelvis_imu_plus_waist_fk";
      break;
    default:
      contract->orientation_source.clear();
      break;
  }
  return true;
}

TrackingAnchor ParseAnchorName(const std::string &name, std::string *error)
{
  if (name == "pelvis") return TrackingAnchor::PELVIS;
  if (name == "torso_link") return TrackingAnchor::TORSO;
  Fail(error, "unsupported anchor_body_name '" + name + "'; expected 'pelvis' or 'torso_link'");
  return TrackingAnchor::NONE;
}

}  // namespace

bool ResolveAnchorContract(const std::map<std::string, std::string> &metadata,
                           bool needs_anchor,
                           AnchorContract *contract,
                           std::string *error)
{
  if (contract == nullptr) return Fail(error, "anchor contract output is null");
  *contract = AnchorContract{};

  // Resolve the physical IMU first, and report it even for an anchor-free contract, so the
  // runtime never has to guess which topic backs base_ang_vel.
  ImuSource imu_source = ImuSource::PELVIS;
  if (!ResolveImuSource(metadata, &imu_source, error)) return false;

  if (!needs_anchor) {
    contract->imu_source = imu_source;
    if (error) error->clear();
    return true;
  }

  const auto anchor_it = metadata.find("anchor_body_name");
  if (anchor_it == metadata.end()) {
    return Fail(error, "tracking policy requires anchor_body_name metadata, but it is missing");
  }
  const std::string &anchor_name = anchor_it->second;
  if (anchor_name.empty()) {
    return Fail(error, "anchor_body_name is empty");
  }

  const TrackingAnchor anchor = ParseAnchorName(anchor_name, error);
  if (anchor == TrackingAnchor::NONE) return false;

  const auto bodies_it = metadata.find("body_names");
  if (bodies_it == metadata.end()) {
    return Fail(error, "tracking policy requires body_names metadata, but it is missing");
  }
  const std::string &bodies_value = bodies_it->second;
  if (bodies_value.empty()) {
    return Fail(error, "body_names is empty");
  }

  std::vector<std::string> body_names;
  if (!ParseBodyNames(bodies_value, &body_names)) {
    return Fail(error, "body_names contains an empty entry");
  }
  if (body_names.empty()) {
    return Fail(error, "body_names contains no valid names");
  }

  int anchor_index = -1;
  if (!ValidateAnchorBodyNames(body_names, anchor_name, &anchor_index, error)) return false;

  SetContract(anchor, anchor_name, anchor_index, contract);
  if (!ApplyImuSource(imu_source, contract, error)) return false;
  if (error) error->clear();
  return true;
}

bool ResolveImuSource(const std::map<std::string, std::string> &metadata,
                      ImuSource *source,
                      std::string *error)
{
  std::vector<std::string> sensor_names;
  std::vector<std::string> sensor_sites;
  std::vector<std::string> sensor_bodies;
  bool name_present = false;
  bool site_present = false;
  bool body_present = false;
  if (!ParseSensorList(metadata, kImuSensorNameKey, &sensor_names, &name_present, error)) return false;
  if (!ParseSensorList(metadata, kImuSensorSiteKey, &sensor_sites, &site_present, error)) return false;
  if (!ParseSensorList(metadata, kImuSensorBodyKey, &sensor_bodies, &body_present, error)) return false;

  // A legacy export declares no sensor provenance at all: the pelvis IMU is the only IMU
  // it can mean, and every currently shipped policy relies on that behavior.
  if (!name_present && !site_present && !body_present) {
    if (source) *source = ImuSource::PELVIS;
    if (error) error->clear();
    return true;
  }
  if (!name_present || !site_present || !body_present) {
    return Fail(error, "policy metadata declares partial IMU sensor provenance: observation_terms_sensor_name, "
                       "_site and _body must be present together");
  }

  const auto observation_it = metadata.find("observation_names");
  if (observation_it == metadata.end()) {
    return Fail(error, "policy metadata declares IMU sensor provenance but has no observation_names to align it with");
  }
  const std::vector<std::string> observation_names = SplitCsvPreservingEmpty(observation_it->second);
  if (observation_names.empty()) {
    return Fail(error, "policy metadata observation_names is empty");
  }
  return ResolveImuSource(observation_names, sensor_names, sensor_sites, sensor_bodies, source, error);
}

bool ResolveImuSource(const std::vector<std::string> &observation_names,
                      const std::vector<std::string> &sensor_names,
                      const std::vector<std::string> &sensor_sites,
                      const std::vector<std::string> &sensor_bodies,
                      ImuSource *source,
                      std::string *error)
{
  if (source == nullptr) return Fail(error, "IMU source output is null");
  *source = ImuSource::PELVIS;

  if (sensor_names.empty() && sensor_sites.empty() && sensor_bodies.empty()) {
    return true;  // legacy export: no provenance declared
  }
  if (sensor_names.size() != observation_names.size() || sensor_sites.size() != observation_names.size() ||
      sensor_bodies.size() != observation_names.size()) {
    return Fail(error, "IMU sensor provenance must hold exactly one entry per observation term (got " +
                       std::to_string(sensor_names.size()) + "/" + std::to_string(sensor_sites.size()) + "/" +
                       std::to_string(sensor_bodies.size()) + " for " + std::to_string(observation_names.size()) +
                       " terms)");
  }

  size_t index = observation_names.size();
  for (size_t i = 0; i < observation_names.size(); ++i) {
    if (observation_names[i] == "base_ang_vel") { index = i; break; }
  }
  if (index == observation_names.size()) {
    return Fail(error, "policy metadata declares IMU sensor provenance but the export has no 'base_ang_vel' term "
                       "to attach it to, so the IMU source cannot be derived");
  }

  const std::string site = StripEntityPrefix(sensor_sites[index]);
  const std::string body = StripEntityPrefix(sensor_bodies[index]);
  if (site.empty() || body.empty()) {
    return Fail(error, "the base_ang_vel term declares no sensor frame (site='" + site + "', body='" + body +
                       "'); the IMU source cannot be derived");
  }
  if (site == "imu_0" && body == "pelvis") {
    *source = ImuSource::PELVIS;
  } else if (site == "imu_1" && body == "torso_link") {
    *source = ImuSource::TORSO;
  } else {
    return Fail(error, "the base_ang_vel term reads sensor site '" + site + "' on body '" + body +
                       "', which is not a supported IMU (expected site 'imu_0' on 'pelvis', or site 'imu_1' on "
                       "'torso_link')");
  }
  if (error) error->clear();
  return true;
}

bool ApplyImuSource(ImuSource source, AnchorContract *contract, std::string *error)
{
  if (contract == nullptr) return Fail(error, "anchor contract output is null");
  contract->imu_source = source;
  switch (contract->anchor) {
    case TrackingAnchor::NONE:
      contract->orientation_source.clear();
      break;
    case TrackingAnchor::PELVIS:
      // The pelvis anchor IS the pelvis IMU quaternion, so a torso IMU cannot feed it.
      if (source != ImuSource::PELVIS) {
        return Fail(error, "a pelvis anchor requires the pelvis IMU; the torso IMU with a pelvis anchor is "
                           "unsupported and was never trained");
      }
      contract->orientation_source = "pelvis_imu";
      break;
    case TrackingAnchor::TORSO:
      contract->orientation_source = source == ImuSource::TORSO ? "torso_imu" : "pelvis_imu_plus_waist_fk";
      break;
  }
  if (error) error->clear();
  return true;
}

bool ResolveAnchorContract(const std::string &anchor_body_name,
                           const std::vector<std::string> &body_names,
                           bool needs_anchor,
                           AnchorContract *contract,
                           std::string *error)
{
  if (contract == nullptr) return Fail(error, "anchor contract output is null");
  *contract = AnchorContract{};

  if (!needs_anchor) {
    if (error) error->clear();
    return true;
  }

  if (anchor_body_name.empty()) {
    return Fail(error, "anchor_body_name is empty");
  }

  const TrackingAnchor anchor = ParseAnchorName(anchor_body_name, error);
  if (anchor == TrackingAnchor::NONE) return false;

  if (body_names.empty()) {
    return Fail(error, "body_names is empty");
  }

  int anchor_index = -1;
  if (!ValidateAnchorBodyNames(body_names, anchor_body_name, &anchor_index, error)) return false;

  SetContract(anchor, anchor_body_name, anchor_index, contract);
  if (error) error->clear();
  return true;
}

bool RejectTorsoImuGravity(const AnchorContract &contract,
                           bool plan_has_projected_gravity,
                           std::string *error)
{
  if (contract.imu_source != ImuSource::TORSO || !plan_has_projected_gravity) {
    if (error) error->clear();
    return true;
  }
  return Fail(error, "torso-IMU policy also declares a projected_gravity term; the trained gravity observation "
                     "is the pelvis-frame root measurement and this controller has no torso-frame gravity source");
}

bool ExtractReferenceQuaternion(const Eigen::MatrixXf &body_quat_w,
                                int body_index,
                                Eigen::Quaternionf *quat,
                                std::string *error)
{
  if (quat == nullptr) return Fail(error, "reference quaternion output is null");
  if (body_index < 0 || body_index >= body_quat_w.rows()) {
    return Fail(error, "body index " + std::to_string(body_index) + " is out of bounds (rows=" +
                       std::to_string(body_quat_w.rows()) + ")");
  }
  if (body_quat_w.cols() != 4) {
    return Fail(error, "body_quat_w must have exactly 4 columns (got " +
                       std::to_string(body_quat_w.cols()) + ")");
  }
  const Eigen::Quaternionf q(body_quat_w(body_index, 0),
                             body_quat_w(body_index, 1),
                             body_quat_w(body_index, 2),
                             body_quat_w(body_index, 3));
  if (!q.coeffs().allFinite()) {
    return Fail(error, "reference quaternion at body index " + std::to_string(body_index) +
                       " contains non-finite values");
  }
  const float norm = q.norm();
  if (!std::isfinite(norm) || norm < 1e-6F) {
    return Fail(error, "reference quaternion at body index " + std::to_string(body_index) +
                       " is degenerate (norm=" + std::to_string(norm) + ")");
  }
  *quat = q;
  if (error) error->clear();
  return true;
}

bool ComputeMeasuredAnchorOrientation(TrackingAnchor anchor,
                                      const Eigen::Quaternionf &pelvis_quat_w,
                                      const Eigen::Vector3f &waist_ypr,
                                      Eigen::Quaternionf *orientation,
                                      std::string *error)
{
  AnchorContract contract;
  contract.anchor = anchor;
  contract.imu_source = ImuSource::PELVIS;
  return ComputeMeasuredAnchorOrientation(contract, pelvis_quat_w, Eigen::Quaternionf::Identity(), waist_ypr,
                                          orientation, error);
}

bool ComputeMeasuredAnchorOrientation(const AnchorContract &contract,
                                      const Eigen::Quaternionf &pelvis_quat_w,
                                      const Eigen::Quaternionf &torso_quat_w,
                                      const Eigen::Vector3f &waist_ypr,
                                      Eigen::Quaternionf *orientation,
                                      std::string *error)
{
  if (orientation == nullptr) return Fail(error, "measured anchor orientation output is null");

  auto take_normalized = [](const Eigen::Quaternionf &q, const char *message,
                            float max_norm_deviation, Eigen::Quaternionf *out,
                            std::string *err) -> bool {
    const float norm = q.norm();
    if (!q.coeffs().allFinite() || !std::isfinite(norm) || norm < 1e-6F) return Fail(err, message);
    // A quaternion whose norm is far from one is not a rotation even after
    // normalization; the same tolerance guards projected gravity in the runtime.
    if (max_norm_deviation > 0.0F && std::abs(norm - 1.0F) > max_norm_deviation) return Fail(err, message);
    *out = q.normalized();
    return true;
  };

  switch (contract.anchor) {
    case TrackingAnchor::NONE:
      return Fail(error, "cannot compute measured anchor orientation: anchor is NONE");

    case TrackingAnchor::PELVIS:
      // The pelvis anchor is the pelvis IMU quaternion directly.  torso_quat_w and
      // waist_ypr are deliberately NOT inspected here; the runtime's own joint-state
      // safety requirements are independent.  Tolerance unchanged from the original
      // pelvis-anchor behavior.
      return take_normalized(pelvis_quat_w, "pelvis IMU quaternion is non-finite or degenerate", 0.0F,
                             orientation, error);

    case TrackingAnchor::TORSO:
      if (contract.imu_source == ImuSource::TORSO) {
        // Measured torso orientation straight from the torso IMU: the waist joints are
        // never read, and this branch never falls back to the FK path.
        return take_normalized(torso_quat_w, "torso IMU quaternion is non-finite or degenerate", 5e-2F,
                               orientation, error);
      }
      return ComputeX2TorsoOrientation(pelvis_quat_w, waist_ypr, orientation, error);
  }
  return Fail(error, "unknown anchor type");
}