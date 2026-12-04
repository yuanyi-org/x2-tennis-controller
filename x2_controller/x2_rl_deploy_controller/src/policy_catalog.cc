#include "x2_rl_deploy_controller/policy_catalog.h"

#include "x2_rl_deploy_controller/joint_pose_bundle.h"
#include "x2_rl_deploy_controller/runtime_policy_logic.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;
namespace
{
bool IsFiniteGain(double value) { return std::isfinite(value) && value > 0.0 && value <= 1.0; }

bool IsShortName(const std::string &name)
{
  if (name.empty() || name.size() > 128 || name.find(".onnx") != std::string::npos) return false;
  const auto first = static_cast<unsigned char>(name.front());
  if (!std::isalnum(first)) return false;
  for (const unsigned char c : name) {
    if (!(std::isalnum(c) || c == '.' || c == '_' || c == '-')) return false;
  }
  return true;
}

bool CanonicalDirectory(const fs::path &path, fs::path *out, std::string *error)
{
  std::error_code ec;
  const fs::path canonical = fs::canonical(path, ec);
  if (ec || !fs::is_directory(canonical, ec)) {
    *error = "policy store is not a readable directory: " + path.string();
    return false;
  }
  *out = canonical;
  return true;
}

bool IsWithin(const fs::path &root, const fs::path &candidate)
{
  auto ri = root.begin();
  auto ci = candidate.begin();
  for (; ri != root.end(); ++ri, ++ci) {
    if (ci == candidate.end() || *ri != *ci) return false;
  }
  return true;
}

bool CanonicalContainedRegular(const fs::path &root, const fs::path &candidate, const std::string &field,
                               fs::path *out, std::string *error)
{
  std::error_code ec;
  const fs::path canonical = fs::canonical(candidate, ec);
  if (ec) {
    *error = field + " does not exist or cannot be resolved: " + candidate.string();
    return false;
  }
  if (!IsWithin(root, canonical)) {
    *error = field + " escapes policy store through a path or symlink: " + candidate.string();
    return false;
  }
  if (!fs::is_regular_file(canonical, ec)) {
    *error = field + " must be a regular file: " + candidate.string();
    return false;
  }
  *out = canonical;
  return true;
}

// Small self-contained SHA-256 implementation. Keeping this in the pure catalog avoids a
// new cryptographic library/link dependency in source and cross builds.
class Sha256
{
 public:
  void Update(const uint8_t *data, size_t length)
  {
    bits_ += static_cast<uint64_t>(length) * 8U;
    while (length > 0) {
      const size_t take = std::min(length, block_.size() - used_);
      std::copy(data, data + take, block_.begin() + static_cast<std::ptrdiff_t>(used_));
      used_ += take; data += take; length -= take;
      if (used_ == block_.size()) { Transform(block_.data()); used_ = 0; }
    }
  }
  std::array<uint8_t, 32> Final()
  {
    const uint64_t total_bits = bits_;
    const uint8_t one = 0x80; Update(&one, 1);
    const uint8_t zero = 0;
    while (used_ != 56) Update(&zero, 1);
    uint8_t length[8];
    for (int i = 0; i < 8; ++i) length[i] = static_cast<uint8_t>(total_bits >> (56 - 8 * i));
    Update(length, sizeof(length));
    std::array<uint8_t, 32> result{};
    for (size_t i = 0; i < state_.size(); ++i) {
      result[4 * i] = static_cast<uint8_t>(state_[i] >> 24);
      result[4 * i + 1] = static_cast<uint8_t>(state_[i] >> 16);
      result[4 * i + 2] = static_cast<uint8_t>(state_[i] >> 8);
      result[4 * i + 3] = static_cast<uint8_t>(state_[i]);
    }
    return result;
  }
 private:
  static uint32_t Rotate(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
  void Transform(const uint8_t *p)
  {
    static constexpr uint32_t k[64] = {
      0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
      0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
      0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
      0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
      0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
      0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
      0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
      0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) w[i] = (uint32_t(p[4*i]) << 24) | (uint32_t(p[4*i+1]) << 16) | (uint32_t(p[4*i+2]) << 8) | p[4*i+3];
    for (int i = 16; i < 64; ++i) { const uint32_t s0 = Rotate(w[i-15],7)^Rotate(w[i-15],18)^(w[i-15]>>3); const uint32_t s1 = Rotate(w[i-2],17)^Rotate(w[i-2],19)^(w[i-2]>>10); w[i] = w[i-16]+s0+w[i-7]+s1; }
    uint32_t a=state_[0],b=state_[1],c=state_[2],d=state_[3],e=state_[4],f=state_[5],g=state_[6],h=state_[7];
    for (int i=0;i<64;++i) { const uint32_t s1=Rotate(e,6)^Rotate(e,11)^Rotate(e,25), ch=(e&f)^((~e)&g), t1=h+s1+ch+k[i]+w[i], s0=Rotate(a,2)^Rotate(a,13)^Rotate(a,22), maj=(a&b)^(a&c)^(b&c), t2=s0+maj; h=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2; }
    state_[0]+=a;state_[1]+=b;state_[2]+=c;state_[3]+=d;state_[4]+=e;state_[5]+=f;state_[6]+=g;state_[7]+=h;
  }
  std::array<uint32_t, 8> state_{{0x6a09e667U,0xbb67ae85U,0x3c6ef372U,0xa54ff53aU,0x510e527fU,0x9b05688cU,0x1f83d9abU,0x5be0cd19U}};
  std::array<uint8_t, 64> block_{}; size_t used_{0}; uint64_t bits_{0};
};

bool HashFile(const fs::path &path, std::string *hash, std::string *error)
{
  std::ifstream input(path, std::ios::binary);
  if (!input) { *error = "cannot read " + path.string(); return false; }
  Sha256 sha; std::array<char, 4096> buffer{};
  while (input.read(buffer.data(), buffer.size()) || input.gcount() != 0) sha.Update(reinterpret_cast<const uint8_t *>(buffer.data()), static_cast<size_t>(input.gcount()));
  if (!input.eof()) { *error = "cannot read " + path.string(); return false; }
  std::ostringstream output;
  for (const uint8_t b : sha.Final()) output << std::hex << std::setw(2) << std::setfill('0') << static_cast<unsigned>(b);
  *hash = output.str(); return true;
}

// The directory-bundle family the resolver can select: the joint-pose family has its own
// descriptor and closure.  Only the family is read here; the full structural, schema and hash
// validation belongs to LoadJointPoseBundleClosure.
const std::string kJointPoseFamily = x2::joint_pose::kJointPoseBundleFamily;

/// The family `directory` declares when it holds a joint-pose descriptor, or an empty string
/// when it is not a directory bundle at all.
std::string BundleDirectoryFamily(const fs::path &directory)
{
  std::error_code ec;
  if (!fs::is_directory(directory, ec) || ec) return std::string();
  const fs::path descriptor = directory / "descriptor.json";
  if (!fs::is_regular_file(descriptor, ec) || ec) return std::string();
  try {
    const YAML::Node root = YAML::LoadFile(descriptor.string());
    if (!root.IsMap()) return std::string();
    const std::string family = root["family"].as<std::string>("");
    if (family == kJointPoseFamily) return family;
  } catch (const YAML::Exception &) {
  }
  return std::string();
}

bool ParseMap(const YAML::Node &node, const std::set<std::string> &allowed, const std::string &where, std::string *error)
{

  std::set<std::string> seen;
  for (const auto &item : node) {
    if (!item.first.IsScalar()) { *error = where + " has a non-string field"; return false; }
    const std::string key = item.first.as<std::string>();
    if (!seen.insert(key).second) { *error = where + " has duplicate field '" + key + "'"; return false; }
    if (allowed.count(key) == 0) { *error = where + " has unknown field '" + key + "'"; return false; }
  }
  return true;
}

bool ScalarString(const YAML::Node &node, const std::string &field, std::string *out, std::string *error)
{
  if (!node || !node.IsScalar()) { *error = field + " must be a string"; return false; }
  try { *out = node.as<std::string>(); } catch (const YAML::Exception &) { *error = field + " must be a string"; return false; }
  if (out->empty()) { *error = field + " must not be empty"; return false; }
  return true;
}

bool ScalarDouble(const YAML::Node &node, const std::string &field, double *out, std::string *error)
{
  if (!node || !node.IsScalar()) { *error = field + " must be a finite number"; return false; }
  try { *out = node.as<double>(); } catch (const YAML::Exception &) { *error = field + " must be a finite number"; return false; }
  if (!std::isfinite(*out)) { *error = field + " must be a finite number"; return false; }
  return true;
}

bool ScalarBool(const YAML::Node &node, const std::string &field, bool *out, std::string *error)
{
  if (!node || !node.IsScalar()) { *error = field + " must be a boolean"; return false; }
  try { *out = node.as<bool>(); } catch (const YAML::Exception &) { *error = field + " must be a boolean"; return false; }
  return true;
}

bool ValidHash(const std::string &value)
{
  return value.size() == 64 && std::all_of(value.begin(), value.end(), [](unsigned char c) { return std::isxdigit(c); });
}

bool ParseSidecar(const fs::path &store, const fs::path &sidecar, ResolvedPolicySpec *spec, std::string *error)
{
  YAML::Node root;
  try { root = YAML::LoadFile(sidecar.string()); }
  catch (const YAML::Exception &e) { *error = "cannot parse sidecar " + sidecar.string() + ": " + e.what(); return false; }
  if (!ParseMap(root, {"schema_version", "adapter", "simulation_only", "vendor_config", "gain_multiplier", "motion", "model_sha256"}, "sidecar", error)) return false;
  int version = 0;
  try { version = root["schema_version"].as<int>(); } catch (const YAML::Exception &) { *error = "sidecar.schema_version must be integer 1"; return false; }
  if (version != 1) { *error = "sidecar.schema_version must be 1"; return false; }
  std::string adapter;
  if (!ScalarString(root["adapter"], "sidecar.adapter", &adapter, error)) return false;
  if (adapter == "tracking") spec->family = PolicyFamily::TRACKING;
  else if (adapter == "vendor_tracking") spec->family = PolicyFamily::VENDOR_TRACKING;
  else { *error = "sidecar.adapter must be 'tracking' or 'vendor_tracking'"; return false; }
  if (root["model_sha256"]) {
    std::string pin;
    if (!ScalarString(root["model_sha256"], "sidecar.model_sha256", &pin, error) || !ValidHash(pin)) { if (error->empty()) *error = "sidecar.model_sha256 must be 64 hexadecimal characters"; return false; }
    std::transform(pin.begin(), pin.end(), pin.begin(), [](unsigned char c) { return std::tolower(c); });
    if (pin != spec->model_sha256) { *error = "sidecar.model_sha256 does not match selected model"; return false; }
  }
  if (root["gain_multiplier"]) {
    if (!ScalarDouble(root["gain_multiplier"], "sidecar.gain_multiplier", &spec->effective_gain_multiplier, error) || !IsFiniteGain(spec->effective_gain_multiplier)) { if (error->empty()) *error = "sidecar.gain_multiplier must be in (0, 1]"; return false; }
    spec->gain_source = "sidecar";
  }
  if (spec->family == PolicyFamily::TRACKING) {
    if (root["simulation_only"] || root["vendor_config"]) { *error = "tracking sidecar cannot declare simulation_only or vendor_config"; return false; }
    if (root["motion"]) {
      const YAML::Node motion = root["motion"];
      if (!ParseMap(motion, {"start_frame", "frames_per_tick"}, "sidecar.motion", error)) return false;
      if (motion["start_frame"] && (!ScalarDouble(motion["start_frame"], "sidecar.motion.start_frame", &spec->start_frame, error) || spec->start_frame < 0.0)) { if (error->empty()) *error = "sidecar.motion.start_frame must be >= 0"; return false; }
      if (motion["frames_per_tick"] && (!ScalarDouble(motion["frames_per_tick"], "sidecar.motion.frames_per_tick", &spec->frames_per_tick, error) || spec->frames_per_tick <= 0.0)) { if (error->empty()) *error = "sidecar.motion.frames_per_tick must be > 0"; return false; }
    }
  } else {
    if (root["motion"]) { *error = "vendor sidecar.motion conflicts with SDK-authoritative timing"; return false; }
    bool requested_sim_only = true;
    if (root["simulation_only"] && !ScalarBool(root["simulation_only"], "sidecar.simulation_only", &requested_sim_only, error)) return false;
    if (!requested_sim_only) { *error = "vendor sidecar.simulation_only cannot be false"; return false; }
    if (!root["vendor_config"]) { *error = "vendor sidecar.vendor_config is required"; return false; }
    std::string relative;
    if (!ScalarString(root["vendor_config"], "sidecar.vendor_config", &relative, error)) return false;
    if (fs::path(relative).is_absolute()) { *error = "sidecar.vendor_config must be relative to the policy store"; return false; }
    fs::path canonical;
    if (!CanonicalContainedRegular(store, store / relative, "sidecar.vendor_config", &canonical, error)) return false;
    spec->vendor_config_path = canonical.string(); spec->simulation_only = true;
    if (!HashFile(canonical, &spec->vendor_config_sha256, error)) return false;
  }
  return true;
}
}  // namespace

const char *PolicyFamilyName(PolicyFamily family)
{
  if (family == PolicyFamily::VELOCITY) return "velocity";
  if (family == PolicyFamily::TRACKING) return "tracking";
  if (family == PolicyFamily::JOINT_POSE_TRACKING) return "joint_pose_tracking";
  return "vendor_tracking";
}

PolicyFamilyId PolicyFamilyIdFromCatalog(PolicyFamily family)
{
  switch (family) {
    case PolicyFamily::VELOCITY: return PolicyFamilyId::STANDING;
    case PolicyFamily::TRACKING: return PolicyFamilyId::TRACKING;
    case PolicyFamily::VENDOR_TRACKING: return PolicyFamilyId::VENDOR_TRACKING;
    case PolicyFamily::JOINT_POSE_TRACKING: return PolicyFamilyId::JOINT_POSE_TRACKING;
  }
  throw std::runtime_error("no policy-family host id for this catalog family");
}

const char *ResolvedPolicyModeName(ResolvedPolicyMode mode) { return mode == ResolvedPolicyMode::NAMED ? "named" : "legacy"; }

bool ResolvePolicyStoreDirectory(const HardwareConfig &config, const std::string &policy_dir_override,
                                 std::string *store_directory, std::string *error)
{
  if (store_directory == nullptr || error == nullptr) return false;
  const fs::path config_dir(config.config_dir);
  fs::path candidate;
  if (!policy_dir_override.empty()) {
    const fs::path override_path(policy_dir_override);
    candidate = override_path.is_absolute() ? override_path : config_dir / override_path;
  } else if (!config.policy_store.directory.empty()) {
    const fs::path configured(config.policy_store.directory);
    candidate = configured.is_absolute() ? configured : config_dir / configured;
  } else {
    candidate = config_dir / "../rl_model";
  }
  fs::path canonical;
  if (!CanonicalDirectory(candidate, &canonical, error)) return false;
  *store_directory = canonical.string(); return true;
}

bool ListPolicyCatalog(const std::string &store_directory, std::vector<PolicyCatalogEntry> *entries, std::string *error)
{
  if (entries == nullptr || error == nullptr) return false;
  entries->clear(); fs::path store;
  if (!CanonicalDirectory(store_directory, &store, error)) return false;
  std::error_code ec;
  fs::directory_iterator iterator(store, ec);
  if (ec) { *error = "cannot list policy store: " + store.string(); return false; }
  for (const fs::directory_entry &entry : iterator) {
    if (ec) { *error = "cannot list policy store: " + store.string(); return false; }
    if (entry.path().extension() != ".onnx") continue;
    PolicyCatalogEntry item; item.name = entry.path().stem().string(); item.model_path = entry.path().string();
    fs::path canonical;
    item.valid = IsShortName(item.name) && CanonicalContainedRegular(store, entry.path(), "policy candidate", &canonical, &item.diagnostic);
    if (item.valid) { std::ifstream file(canonical, std::ios::binary); if (!file.good()) { item.valid = false; item.diagnostic = "policy candidate is unreadable"; } else item.model_path = canonical.string(); }
    entries->push_back(item);
  }
  // Joint-pose bundles: one directory per policy that holds descriptor.json and the exact asset
  // closure it declares.  A directory that also claims the same name as a PPO .onnx candidate is
  // reported invalid (duplicate identity), never silently preferred.
  std::error_code dir_ec;
  fs::directory_iterator dir_iterator(store, dir_ec);
  if (!dir_ec) {
    for (const fs::directory_entry &entry : dir_iterator) {
      std::error_code type_ec;
      if (!entry.is_directory(type_ec) || type_ec) continue;
      const std::string family = BundleDirectoryFamily(entry.path());
      if (family.empty()) continue;
      PolicyCatalogEntry item;
      item.name = entry.path().filename().string();
      item.family = PolicyFamily::JOINT_POSE_TRACKING;
      item.descriptor_path = item.model_path = (entry.path() / "descriptor.json").string();
      std::error_code probe_ec;
      const bool collides = fs::exists(store / (item.name + ".onnx"), probe_ec) ||
                            fs::exists(store / (item.name + ".yaml"), probe_ec);
      fs::path canonical;
      item.valid = !collides && IsShortName(item.name) &&
                   CanonicalContainedRegular(store, entry.path() / "descriptor.json",
                                             "bundle descriptor", &canonical, &item.diagnostic);
      if (collides) item.diagnostic = "duplicate policy identity: a .onnx or .yaml candidate claims the same name";
      if (item.valid) item.descriptor_path = item.model_path = canonical.string();
      entries->push_back(item);
    }
  }
  std::sort(entries->begin(), entries->end(), [](const PolicyCatalogEntry &a, const PolicyCatalogEntry &b) { return a.name < b.name; });
  return true;
}

bool ResolveNamedPolicy(const HardwareConfig &config, const std::string &name, const std::string &policy_dir_override,
                        ResolvedPolicySpec *spec, std::string *error)
{
  if (spec == nullptr || error == nullptr) return false;
  *spec = ResolvedPolicySpec{};
  if (!IsShortName(name)) { *error = "tracking policy name must match [A-Za-z0-9][A-Za-z0-9._-]* and omit .onnx"; return false; }
  std::string store_string;
  if (!ResolvePolicyStoreDirectory(config, policy_dir_override, &store_string, error)) return false;
  const fs::path store(store_string);
  // A joint-pose bundle is selected as a directory: <store>/<name>/descriptor.json plus the
  // asset closure it declares.  It declares nothing about a measured-state source by decision of
  // record, so there is no state-source or launch-mode gate here.
  const std::string bundle_family = BundleDirectoryFamily(store / name);
  if (!bundle_family.empty()) {
    std::error_code collide_ec;
    if (fs::exists(store / (name + ".onnx"), collide_ec) || fs::exists(store / (name + ".yaml"), collide_ec)) {
      *error = "duplicate policy identity: a .onnx or .yaml candidate claims the same name as "
               "joint-pose bundle '" + name + "'";
      return false;
    }
    fs::path descriptor;
    if (!CanonicalContainedRegular(store, store / name / "descriptor.json",
                                   "selected joint-pose descriptor", &descriptor, error)) return false;
    spec->name = name;
    spec->model_path = descriptor.string();
    spec->store_directory = store_string;
    spec->bundle_directory = (store / name).string();
    spec->descriptor_path = descriptor.string();
    spec->mode = ResolvedPolicyMode::NAMED;
    spec->family = PolicyFamily::JOINT_POSE_TRACKING;
    spec->effective_gain_multiplier = 1.0;
    spec->gain_source = "joint pose bundle contract";
    return true;
  }
  fs::path model;
  if (!CanonicalContainedRegular(store, store / (name + ".onnx"), "selected policy", &model, error)) {
    std::vector<PolicyCatalogEntry> entries; std::string list_error; ListPolicyCatalog(store_string, &entries, &list_error);
    std::string available; for (const auto &entry : entries) if (entry.valid) available += (available.empty() ? "" : ", ") + entry.name;
    *error += " (store " + store_string + "; available: " + (available.empty() ? "none" : available) + ")"; return false;
  }
  const fs::path model_identity = model;
  (void)model_identity;
  spec->name = name; spec->model_path = model.string(); spec->store_directory = store_string; spec->mode = ResolvedPolicyMode::NAMED;
  spec->effective_gain_multiplier = 1.0; spec->gain_source = "named-policy default";
  if (!HashFile(model, &spec->model_sha256, error)) return false;
  std::error_code ec;
  const fs::path sidecar_candidate = store / (name + ".yaml");
  const fs::file_status sidecar_status = fs::symlink_status(sidecar_candidate, ec);
  if (ec && ec != std::errc::no_such_file_or_directory) {
    *error = "cannot inspect selected policy sidecar: " + sidecar_candidate.string(); return false;
  }
  if (!ec && fs::exists(sidecar_status)) {
    fs::path sidecar;
    if (!CanonicalContainedRegular(store, sidecar_candidate, "selected policy sidecar", &sidecar, error)) return false;
    spec->sidecar_path = sidecar.string();
    if (!HashFile(sidecar, &spec->sidecar_sha256, error) || !ParseSidecar(store, sidecar, spec, error)) return false;
  }
  if (spec->family == PolicyFamily::VENDOR_TRACKING) {
    if (spec->sidecar_path.empty()) { *error = "vendor policy requires an exact matching .yaml sidecar"; return false; }
    if (!config.sim.configured) { *error = "vendor policy is simulation-only and cannot be selected without sim configuration"; return false; }
  }
  return true;
}

bool ResolveLegacyPolicySpecs(const HardwareConfig &config, std::vector<ResolvedPolicySpec> *specs,
                              std::vector<std::string> *warnings, std::string *error)
{
  if (specs == nullptr || error == nullptr) return false;
  specs->clear(); if (warnings) warnings->clear();
  if (!IsFiniteGain(config.policy.gain_multiplier)) { *error = "policy.gain_multiplier must be finite and in (0, 1]"; return false; }
  ResolvedPolicySpec standing; standing.name = "standing"; standing.model_path = config.policy.path; standing.family = PolicyFamily::VELOCITY;
  standing.effective_gain_multiplier = config.policy.gain_multiplier; standing.gain_source = "standing configuration"; specs->push_back(standing);
  if (!config.tracking.path.empty()) {
    ResolvedPolicySpec tracking; tracking.name = "legacy-local-tracking"; tracking.model_path = config.tracking.path; tracking.family = PolicyFamily::TRACKING;
    tracking.start_frame = config.tracking.motion.start_frame; tracking.frames_per_tick = config.tracking.motion.frames_per_tick;
    tracking.effective_gain_multiplier = config.policy.gain_multiplier; tracking.gain_source = "standing configuration (legacy local tracking)";
    if (!IsFiniteGain(config.tracking.gain_multiplier)) { *error = "tracking_policy.gain_multiplier must be finite and in (0, 1]"; return false; }
    if (warnings && config.tracking.gain_multiplier != tracking.effective_gain_multiplier) warnings->push_back("tracking_policy.gain_multiplier=" + std::to_string(config.tracking.gain_multiplier) + " is informational; effective legacy local tracking gain is " + std::to_string(tracking.effective_gain_multiplier) + " from standing configuration");
    specs->push_back(tracking);
  }
  if (!config.vendor_tracking.path.empty()) {
    if (!IsFiniteGain(config.vendor_tracking.gain_multiplier)) { *error = "vendor_tracking_policy.gain_multiplier must be finite and in (0, 1]"; return false; }
    ResolvedPolicySpec vendor; vendor.name = "legacy-vendor-tracking"; vendor.model_path = config.vendor_tracking.path; vendor.vendor_config_path = config.vendor_tracking.vendor_config;
    vendor.family = PolicyFamily::VENDOR_TRACKING; vendor.simulation_only = true; vendor.start_frame = config.vendor_tracking.motion.start_frame; vendor.frames_per_tick = config.vendor_tracking.motion.frames_per_tick;
    vendor.effective_gain_multiplier = config.vendor_tracking.gain_multiplier; vendor.gain_source = "vendor tracking configuration"; specs->push_back(vendor);
  }
  return true;
}
