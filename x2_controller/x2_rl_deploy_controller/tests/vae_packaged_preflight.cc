// Integration preflight for one packaged version-2 VAE bundle.
//
// This program uses only production boundaries: ListPolicyCatalog, PrepareControllerLaunch (the
// exact path --check-config runs) and LoadedPolicyJson. It proves that the bytes package.sh
// ships resolve to the same validated bundle as the source fixture, that a component graph is
// never advertised as a runnable policy, that the loaded sessions keep the validated bytes when
// the packaged file changes underneath them, and that an altered or ambiguous store is refused.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/hardware_config.h"
#include "x2_rl_deploy_controller/policy_catalog.h"
#include "x2_rl_deploy_controller/policy_loader.h"

namespace
{
int failures = 0;
const char *kPolicyName = "vae-tennis_000";

void Check(bool condition, const std::string &what)
{
  if (!condition) { std::fprintf(stderr, "FAIL: %s\n", what.c_str()); ++failures; }
}

struct BundleFacts
{
  std::string descriptor_path;
  std::string descriptor_sha256;
  std::string contract_sha256;
  std::string motion_sha256;
  std::string parity_sha256;
  std::string encoder_sha256;
  std::string decoder_sha256;
  int reference_dim{0};
  int conditioning_dim{0};
  int latent_dim{0};
  int action_dim{0};
  size_t frames{0};
  double fps{0.0};
  std::vector<std::string> joints;
  bool command_ready{false};
  std::vector<std::string> command_reasons;
  bool has_tracking{false};
  bool has_vendor{false};
};

/// Resolve and validate the named bundle from one store through the production launch path.
bool Prepare(const std::string &config, const std::string &store, const char *label,
             PreparedLaunch *prepared, BundleFacts *facts, std::string *error)
{
  if (!PrepareControllerLaunch(config, kPolicyName, store, prepared, error)) {
    std::fprintf(stderr, "FAIL: %s preflight refused: %s\n", label, error->c_str());
    ++failures;
    return false;
  }
  Check(prepared->vae != nullptr, std::string(label) + " selects the VAE bundle");
  if (prepared->vae == nullptr) return false;
  Check(prepared->tracking == nullptr, std::string(label) + " does not load a PPO tracking policy");
  Check(prepared->vendor == nullptr, std::string(label) + " does not load a vendor policy");
  Check(prepared->vae->vae.contract.valid, std::string(label) + " contract is valid");
  const LoadedPolicy &loaded = *prepared->vae;
  facts->descriptor_path = loaded.spec.descriptor_path;
  facts->descriptor_sha256 = loaded.vae.descriptor_sha256;
  facts->contract_sha256 = loaded.vae.contract_sha256;
  facts->motion_sha256 = loaded.vae.motion_sha256;
  facts->parity_sha256 = loaded.vae.parity_sha256;
  facts->encoder_sha256 = loaded.vae.encoder_sha256;
  facts->decoder_sha256 = loaded.vae.decoder_sha256;
  facts->reference_dim = loaded.vae.contract.reference_dim;
  facts->conditioning_dim = loaded.vae.contract.conditioning_dim;
  facts->latent_dim = loaded.vae.contract.latent_dim;
  facts->action_dim = loaded.vae.contract.action_dim;
  facts->frames = loaded.vae.motion.frame_count();
  facts->fps = loaded.vae.motion.fps();
  facts->joints = loaded.vae.contract.joint_names;
  facts->command_ready = prepared->command_ready;
  facts->command_reasons = prepared->command_reasons;
  facts->has_tracking = prepared->tracking != nullptr;
  facts->has_vendor = prepared->vendor != nullptr;
  return true;
}

/// Run the accepted encoder then the decoder with bounded fixed inputs, one batch, no sampling.
bool RunVaePair(LoadedPolicy &policy, std::vector<float> *latent, std::vector<float> *action, std::string *error)
{
  if (!policy.vae_encoder_session || !policy.vae_decoder_session) { *error = "graph session is missing"; return false; }
  auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::vector<float> reference(68, 0.0F), conditioning(99, 0.0F);
  int64_t reference_shape[] = {1, 68}, conditioning_shape[] = {1, 99}, latent_shape[] = {1, 32};
  auto reference_value = Ort::Value::CreateTensor<float>(memory, reference.data(), reference.size(), reference_shape, 2);
  const char *encoder_inputs[] = {"reference"};
  const char *encoder_outputs[] = {"latent"};
  try {
    auto result = policy.vae_encoder_session->Run(Ort::RunOptions{nullptr}, encoder_inputs, &reference_value, 1, encoder_outputs, 1);
    if (result.size() != 1 || result[0].GetTensorTypeAndShapeInfo().GetElementCount() != 32) { *error = "encoder output is not [1,32]"; return false; }
    const float *data = result[0].GetTensorData<float>();
    latent->assign(data, data + 32);
  } catch (const Ort::Exception &exception) { *error = std::string("encoder run failed: ") + exception.what(); return false; }
  auto latent_value = Ort::Value::CreateTensor<float>(memory, latent->data(), latent->size(), latent_shape, 2);
  auto conditioning_value = Ort::Value::CreateTensor<float>(memory, conditioning.data(), conditioning.size(), conditioning_shape, 2);
  const char *decoder_inputs[] = {"conditioning", "latent"};
  Ort::Value decoder_values[2] = {std::move(conditioning_value), std::move(latent_value)};
  const char *decoder_outputs[] = {"actions"};
  try {
    auto result = policy.vae_decoder_session->Run(Ort::RunOptions{nullptr}, decoder_inputs, decoder_values, 2, decoder_outputs, 1);
    if (result.size() != 1 || result[0].GetTensorTypeAndShapeInfo().GetElementCount() != 31) { *error = "decoder output is not [1,31]"; return false; }
    const float *data = result[0].GetTensorData<float>();
    action->assign(data, data + 31);
  } catch (const Ort::Exception &exception) { *error = std::string("decoder run failed: ") + exception.what(); return false; }
  for (const float value : *latent) if (!std::isfinite(value)) { *error = "non-finite latent"; return false; }
  for (const float value : *action) if (!std::isfinite(value)) { *error = "non-finite action"; return false; }
  return true;
}
}  // namespace

int main(int argc, char **argv)
{
  if (argc != 6) {
    std::fprintf(stderr, "usage: vae_packaged_preflight <hardware-config> <fixture-store> <packaged-store> <mutated-store> <duplicate-store>\n");
    return 2;
  }
  const std::string config = argv[1], fixture = argv[2], packaged = argv[3], mutated = argv[4], duplicate = argv[5];
  const char *ort_version = OrtGetApiBase()->GetVersionString();
  std::printf("actual ONNX Runtime version: %s\n", ort_version);
  Check(std::strcmp(ort_version, "1.23.2") == 0, "ONNX Runtime is the version the release ships");

  // Discovery: the packaged descriptor is a named policy, and no component graph is advertised.
  std::vector<PolicyCatalogEntry> entries;
  std::string error;
  Check(ListPolicyCatalog(packaged, &entries, &error), "packaged store lists: " + error);
  int matches = 0;
  bool component_listed = false;
  for (const PolicyCatalogEntry &entry : entries) {
    if (entry.name == kPolicyName) {
      ++matches;
      Check(entry.family == PolicyFamily::VAE_TRACKING, "packaged descriptor is discovered as vae_tracking");
      Check(entry.valid, "packaged descriptor resolves: " + entry.diagnostic);
      Check(!entry.descriptor_path.empty(), "packaged descriptor path is reported");
    }
    if (entry.name == "encoder" || entry.name == "decoder") component_listed = true;
  }
  Check(matches == 1, "exactly one catalog entry is named " + std::string(kPolicyName));
  Check(!component_listed, "component graphs are not listed as runnable policies");

  // The fixture store bytes and the packaged bytes must validate to the identical bundle.
  PreparedLaunch fixture_launch, packaged_launch;
  BundleFacts fixture_facts, packaged_facts;
  if (!Prepare(config, fixture, "fixture store", &fixture_launch, &fixture_facts, &error)) return 1;
  if (!Prepare(config, packaged, "packaged store", &packaged_launch, &packaged_facts, &error)) return 1;
  Check(fixture_facts.descriptor_sha256 == packaged_facts.descriptor_sha256, "descriptor bytes are identical");
  Check(fixture_facts.contract_sha256 == packaged_facts.contract_sha256, "contract bytes are identical");
  Check(fixture_facts.motion_sha256 == packaged_facts.motion_sha256, "motion bytes are identical");
  Check(fixture_facts.parity_sha256 == packaged_facts.parity_sha256, "parity bytes are identical");
  Check(fixture_facts.encoder_sha256 == packaged_facts.encoder_sha256, "encoder bytes are identical");
  Check(fixture_facts.decoder_sha256 == packaged_facts.decoder_sha256, "decoder bytes are identical");
  Check(packaged_facts.reference_dim == 68 && packaged_facts.conditioning_dim == 99 && packaged_facts.latent_dim == 32
        && packaged_facts.action_dim == 31, "packaged bundle keeps the accepted 68/99/32/31 contract");
  Check(packaged_facts.frames == fixture_facts.frames && packaged_facts.fps == fixture_facts.fps,
        "packaged bundle keeps the accepted motion length and rate");
  Check(packaged_facts.joints == fixture_facts.joints, "packaged bundle keeps the accepted joint order");
  std::printf("packaged bundle: frames=%zu fps=%g reference=%d conditioning=%d latent=%d action=%d joints=%zu\n",
              packaged_facts.frames, packaged_facts.fps, packaged_facts.reference_dim, packaged_facts.conditioning_dim,
              packaged_facts.latent_dim, packaged_facts.action_dim, packaged_facts.joints.size());
  std::printf("packaged descriptor sha256=%s\n", packaged_facts.descriptor_sha256.c_str());
  std::printf("packaged encoder sha256=%s decoder sha256=%s\n", packaged_facts.encoder_sha256.c_str(),
              packaged_facts.decoder_sha256.c_str());
  Check(packaged_facts.command_ready == fixture_facts.command_ready, "packaging does not change command readiness");
  Check(packaged_facts.command_reasons == fixture_facts.command_reasons, "packaging does not change command reasons");
  // The packaged selection must stay inside the store it was packaged into.
  const std::string prefix = std::filesystem::canonical(packaged).string() + "/";
  Check(packaged_facts.descriptor_path.rfind(prefix, 0) == 0, "packaged descriptor resolves inside the packaged store");
  for (const std::string *path : {&packaged_launch.vae->spec.contract_path, &packaged_launch.vae->spec.motion_path,
                                  &packaged_launch.vae->spec.parity_path, &packaged_launch.vae->spec.encoder_path,
                                  &packaged_launch.vae->spec.decoder_path}) {
    Check(path->rfind(prefix, 0) == 0, "packaged closure file resolves inside the packaged store: " + *path);
  }

  // The release check output must carry the bundle facts the operator reads.
  const std::string json = LoadedPolicyJson(*packaged_launch.vae);
  Check(json.find("\"family\":\"vae_tracking\"") != std::string::npos, "check JSON reports the vae_tracking family");
  Check(json.find("\"graphs\":{\"encoder\"") != std::string::npos, "check JSON reports both graph contracts");
  Check(json.find("\"frames\":{\"anchor\":\"torso_link\"") != std::string::npos, "check JSON reports the resolved frames");
  Check(json.find("\"endpoint\":\"hold_final_reference_continue_inference\"") != std::string::npos,
        "check JSON reports the final-reference hold");
  Check(json.find(packaged_facts.encoder_sha256) != std::string::npos, "check JSON carries the encoder hash");
  Check(json.find(packaged_facts.motion_sha256) != std::string::npos, "check JSON carries the motion hash");

  // No reopen: after the packaged bytes change on disk, the already validated sessions must
  // still run the original bytes, while a fresh preflight of the changed store must refuse.
  PreparedLaunch mutated_launch;
  BundleFacts mutated_facts;
  if (!Prepare(config, mutated, "mutated store", &mutated_launch, &mutated_facts, &error)) return 1;
  Check(mutated_facts.encoder_sha256 == packaged_facts.encoder_sha256, "mutated store still holds the accepted encoder bytes");
  std::vector<float> latent_before, action_before, latent_after, action_after;
  Check(RunVaePair(*mutated_launch.vae, &latent_before, &action_before, &error),
        "accepted sessions run the encoder and decoder: " + error);
  const std::string encoder_path = mutated + "/" + kPolicyName + "/encoder.onnx";
  {
    std::ofstream appended(encoder_path, std::ios::binary | std::ios::app);
    appended.put('\0');
  }
  Check(RunVaePair(*mutated_launch.vae, &latent_after, &action_after, &error),
        "accepted sessions still run after the packaged file changed underneath them: " + error);
  Check(latent_before == latent_after && action_before == action_after,
        "the validated session does not reopen the changed file (identical latent and action)");
  PreparedLaunch changed_launch;
  BundleFacts changed_facts;
  std::string changed_error;
  Check(!PrepareControllerLaunch(config, kPolicyName, mutated, &changed_launch, &changed_error)
        && changed_error.find("hash does not match") != std::string::npos,
        "a changed packaged graph is refused by hash, not silently loaded: " + changed_error);

  // Duplicate identity: a v2 descriptor beside a same-name ONNX is ambiguous and must fail.
  PreparedLaunch duplicate_launch;
  std::string duplicate_error;
  Check(!PrepareControllerLaunch(config, kPolicyName, duplicate, &duplicate_launch, &duplicate_error)
        && duplicate_error.find("duplicate policy identity") != std::string::npos,
        "a duplicate descriptor/ONNX identity is refused: " + duplicate_error);

  if (failures) { std::fprintf(stderr, "vae packaged preflight: %d failure(s)\n", failures); return 1; }
  std::printf("vae packaged preflight: all passed\n");
  return 0;
}
