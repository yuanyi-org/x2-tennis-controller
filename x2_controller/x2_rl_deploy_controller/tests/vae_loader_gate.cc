#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include "x2_rl_deploy_controller/hardware_config.h"
#include "x2_rl_deploy_controller/policy_catalog.h"
#include "x2_rl_deploy_controller/policy_loader.h"
#include "test_support.h"

using x2_test::failures;

int main(int argc, char **argv) {
  if (argc != 3) { std::fprintf(stderr, "usage: vae_loader_gate <hardware-config> <bundle-store>\n"); return 2; }
  const char *ort_version = OrtGetApiBase()->GetVersionString();
  std::printf("actual ONNX Runtime version: %s\n", ort_version);
  CHECK(std::strcmp(ort_version, "1.23.2") == 0);
  if (failures) return 1;
  HardwareConfigLoad loaded_config; CHECK(LoadHardwareConfigBase(argv[1], &loaded_config)); if (failures) return 1;
  std::string error; ResolvedPolicySpec spec;
  // The single-teacher v2 bundle must keep loading unchanged (regression guard for the v3 work).
  CHECK(ResolveNamedPolicy(loaded_config.config, "vae-tennis_000", argv[2], &spec, &error));
  CHECK(spec.family == PolicyFamily::VAE_TRACKING);
  if (failures) { std::fprintf(stderr, "%s\n", error.c_str()); return 1; }
  auto environment = std::make_shared<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "vae_loader_gate"); LoadedPolicy policy;
  CHECK(LoadResolvedPolicy(spec, loaded_config.config, environment, &policy, &error));
  CHECK(policy.vae_encoder_session != nullptr); CHECK(policy.vae_decoder_session != nullptr); CHECK(policy.vae.contract.valid); CHECK(policy.vae.contract.reference_dim == 68); CHECK(policy.vae.contract.conditioning_dim == 99); CHECK(policy.vae.contract.latent_dim == 32); CHECK(policy.vae.contract.action_dim == 31); CHECK(policy.vae.motion.frame_count() == 453); CHECK(policy.vae.motion.fps() == 50.0); CHECK(!policy.vae.encoder_bytes.empty() && !policy.vae.decoder_bytes.empty());
  CHECK(policy.vae.descriptor_version == 2);
  CHECK(policy.vae.member_count() == 1);
  CHECK(policy.vae.members.front().teacher_id.empty());  // v2 synthesizes member 0 with no teacher id
  CHECK(policy.vae.SelectedMember(0) == &policy.vae.members.front());
  if (failures) { std::fprintf(stderr, "loader error: %s\n", error.c_str()); return 1; }
  // The multi-teacher v3 bundle: same shared graphs, two members with distinct motions.
  error.clear(); spec = ResolvedPolicySpec{};
  CHECK(ResolveNamedPolicy(loaded_config.config, "vae-mixed", argv[2], &spec, &error));
  CHECK(spec.family == PolicyFamily::VAE_TRACKING);
  CHECK(spec.vae_members.size() == 2);
  if (spec.vae_members.size() == 2) {
    CHECK(spec.vae_members[0].teacher_id == "tennis_000");
    CHECK(spec.vae_members[1].teacher_id == "tennis_001");
  }
  if (failures) { std::fprintf(stderr, "%s\n", error.c_str()); return 1; }
  LoadedPolicy mixed; CHECK(LoadResolvedPolicy(spec, loaded_config.config, environment, &mixed, &error));
  CHECK(mixed.vae_encoder_session != nullptr); CHECK(mixed.vae_decoder_session != nullptr);
  CHECK(mixed.vae.contract.valid);
  CHECK(mixed.vae.descriptor_version == 3);
  CHECK(mixed.vae.member_count() == 2);
  if (mixed.vae.member_count() == 2) {
    CHECK(mixed.vae.SelectedMember(0) != nullptr && mixed.vae.SelectedMember(0)->teacher_id == "tennis_000");
    CHECK(mixed.vae.SelectedMember(1) != nullptr && mixed.vae.SelectedMember(1)->teacher_id == "tennis_001");
    CHECK(mixed.vae.SelectedMember(2) != nullptr && mixed.vae.SelectedMember(2)->teacher_id == "tennis_000");  // wrap
    CHECK(mixed.vae.SelectedMember(0)->motion_frames == 453);
    CHECK(mixed.vae.SelectedMember(1)->motion_frames == 340);
  }
  CHECK(mixed.vae.motion.frame_count() == 453);  // member 0 alias
  CHECK(mixed.vae.SelectedMember(0) != nullptr && mixed.vae.SelectedMember(0)->motion.frame_count() == mixed.vae.motion.frame_count());
  // The two members must be genuinely different tables, not the same file twice.
  CHECK(mixed.vae.SelectedMember(1) == nullptr || mixed.vae.SelectedMember(1)->motion_sha256 != mixed.vae.SelectedMember(0)->motion_sha256);
  if (failures) { std::fprintf(stderr, "mixed loader error: %s\n", error.c_str()); return 1; }
  // JSON emissions: the gate script parses these with a real JSON parser, so a malformed
  // LoadedPolicyJson (e.g. a members block outside the top-level object) fails the gate.
  std::printf("JSON_BEGIN_V2\n%s\nJSON_END_V2\n", LoadedPolicyJson(policy).c_str());
  std::printf("JSON_BEGIN_V3\n%s\nJSON_END_V3\n", LoadedPolicyJson(mixed).c_str());
  std::printf("vae loader gate: all passed (v2 single-teacher + v3 two-teacher cohort)\n"); return 0;
}
