#pragma once

#include <string>
#include <vector>

#include "x2_rl_deploy_controller/hardware_config.h"
#include "x2_rl_deploy_controller/policy_family_host.h"

/// The adapter contract selected for an experimental motion slot.  This is deliberately
/// separate from ONNX metadata: vendor policies have no mjlab metadata and are never
/// inferred from an observation width.
enum class PolicyFamily
{
  VELOCITY,
  TRACKING,
  VAE_TRACKING,
  VENDOR_TRACKING,
  DIFFUSION_TRACKING,
  /// The D5 flow family: the same bundle closure and the same lane as DIFFUSION_TRACKING, with
  /// the bounded Euler x0 update rule instead of the frozen 20-jump DDIM loop.  Each family owns
  /// its own payload member in LoadedPolicy; only the family label and the runner identity differ.
  FLOW_TRACKING,
  /// The joint-pose family: one reference-free tracker graph plus a recorded or generated
  /// reference.  It is not a D5 bundle and owns its own payload member in LoadedPolicy.
  JOINT_POSE_TRACKING,
};

/// The policy-family host id of one catalog family, and the only conversion between these two
/// enumerations.  It is defined in `src/policy_catalog.cc`.
///
/// The two orders differ and must not be bridged by a cast: the catalog calls the host's STANDING
/// family `VELOCITY`, and it lists `VAE_TRACKING` before `VENDOR_TRACKING` where `PolicyFamilyId`
/// lists the vendor family first.  A `static_cast` between the enumerations therefore maps the
/// VAE family onto the vendor family and the vendor family onto the VAE family.  This switch keys
/// on the enumerator names, so reordering an enumerator cannot move a family to another id, and
/// it has no `default:` label, so a family added without a case is a `-Wswitch` warning and cannot
/// silently become a wrong id.  `FLOW_TRACKING` and `JOINT_POSE_TRACKING` map to their own host
/// ids.
PolicyFamilyId PolicyFamilyIdFromCatalog(PolicyFamily family);

enum class ResolvedPolicyMode
{
  LEGACY,
  NAMED,
};

/// A complete, filesystem-validated policy selection.  The loader owns ONNX parsing and
/// session construction; this pure-logic seam owns only configuration, sidecar authority,
/// canonical paths, hashes, timing defaults, and effective RL gain selection.
struct ResolvedPolicySpec
{
  std::string name;
  std::string model_path;
  std::string store_directory;
  std::string sidecar_path;
  std::string vendor_config_path;
  std::string model_sha256;
  std::string sidecar_sha256;
  std::string vendor_config_sha256;
  std::string descriptor_path;
  std::string descriptor_sha256;
  /// D5 diffusion bundle: the directory that holds the descriptor and its assets. The
  /// descriptor must live inside it (``<store>/<name>/descriptor.json``); the closure loader
  /// enforces both the containment and the declared asset hashes.
  std::string bundle_directory;
  std::string contract_path;
  std::string motion_path;
  std::string parity_path;
  std::string encoder_path;
  std::string decoder_path;
  std::string contract_sha256;
  std::string motion_sha256;
  std::string parity_sha256;
  std::string encoder_sha256;
  std::string decoder_sha256;
  /// Multi-teacher VAE bundles (descriptor version 3): one entry per member, in the
  /// descriptor's member order (the rotation order). Empty for version-2 bundles.
  struct VaeMember
  {
    std::string teacher_id;
    std::string contract_path;
    std::string motion_path;
    std::string parity_path;
    std::string contract_sha256;
    std::string motion_sha256;
    std::string parity_sha256;
  };
  std::vector<VaeMember> vae_members;
  PolicyFamily family{PolicyFamily::TRACKING};
  ResolvedPolicyMode mode{ResolvedPolicyMode::LEGACY};
  bool simulation_only{false};
  double effective_gain_multiplier{1.0};
  std::string gain_source;
  double start_frame{0.0};
  double frames_per_tick{1.0};
};

struct PolicyCatalogEntry
{
  std::string name;
  std::string model_path;
  PolicyFamily family{PolicyFamily::TRACKING};
  std::string descriptor_path;
  int vae_members{0};      ///< VAE bundles: member count (1 for v2, N for v3); 0 otherwise
  bool valid{false};
  std::string diagnostic;
};

/// Return a canonical policy-store directory rooted at config sibling ../rl_model, the
/// optional config policy_store.directory, or an explicit administrative override.  A
/// relative override is interpreted relative to the hardware config, never cwd.
bool ResolvePolicyStoreDirectory(const HardwareConfig &config, const std::string &policy_dir_override,
                                 std::string *store_directory, std::string *error);

/// List only regular top-level .onnx files. Invalid/unreadable candidates are retained in
/// the returned list with a diagnostic so one bad experiment never hides good candidates.
bool ListPolicyCatalog(const std::string &store_directory, std::vector<PolicyCatalogEntry> *entries,
                       std::string *error);

/// Resolve a name-selected policy and its exact optional sidecar. Named mode never consults
/// legacy tracking/vendor blocks, so obsolete absent assets cannot block a selected policy.
bool ResolveNamedPolicy(const HardwareConfig &config, const std::string &name, const std::string &policy_dir_override,
                        ResolvedPolicySpec *spec, std::string *error);

/// Produce the existing path-configured policy slots and their effective gains. This does
/// not alter legacy loading: callers continue to validate all configured legacy assets.
bool ResolveLegacyPolicySpecs(const HardwareConfig &config, std::vector<ResolvedPolicySpec> *specs,
                              std::vector<std::string> *warnings, std::string *error);

/// The sampler-independent engagement options that place reference-clip content in a window.
///
/// A flow-sampler (Euler x0) bundle serves a guided reference: the engagement overlays future
/// state rows on the request, and both samplers restore them.  Three reference-driven HISTORY
/// options stay refused for it, and they are read from the engagement declaration the launch uses:
/// a simulation launch declares them under `sim.diffusion`, a hardware launch under
/// `hardware.diffusion`.
struct FlowEngagementOptions
{
  /// A guided reference is installed for the next engagement.  Allowed for both samplers; kept in
  /// the struct so a caller states the whole declaration, not only the refused parts.
  bool guidance_selected{false};
  /// `history_init: reference_pairs`: neither the zero-fill nor the injected start would fill the
  /// absent rows, so the frozen reference roll-out would have to command the robot before warmup.
  bool reference_pairs_start{false};
  /// `history_init: encode_reference`: the eight past rows come from the reference clip.
  bool history_injection{false};
  /// `current_state_source: reference`: the current row carries the reference clip's own state.
  bool current_state_from_reference{false};
};

/// Refusal text for a flow-sampler bundle combined with a reference-driven HISTORY option, or an
/// empty string when the combination is allowed.  `history_init: zero_fill`,
/// `init_noise_k1000` and `plan_chain` pack absent or measured rows and stay available.
///
/// `flow_sampler` is the bundle's declared `sampler_method == SamplerMethod::EULER_X0`.
std::string FlowEngagementRefusal(bool flow_sampler, const FlowEngagementOptions &options);

const char *PolicyFamilyName(PolicyFamily family);
const char *ResolvedPolicyModeName(ResolvedPolicyMode mode);
