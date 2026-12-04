#include "x2_rl_deploy_controller/inference_trace.h"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <vector>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace {
void Require(bool value, const std::string &message) { if (!value) throw std::runtime_error(message); }
std::string TempDir() {
  std::string path = "/tmp/x2-inference-trace-test-XXXXXX";
  std::vector<char> chars(path.begin(), path.end()); chars.push_back('\0');
  Require(::mkdtemp(chars.data()) != nullptr, "mkdtemp failed");
  return chars.data();
}
std::string Jsonl(const std::string &dir) {
  for (const auto &entry : std::filesystem::directory_iterator(dir))
    if (entry.path().extension() == ".jsonl") return entry.path().string();
  return {};
}
}

int main() {
  try {
    const std::string dir = TempDir();
    const std::string escaped = "quote\" slash\\ tab\t cr\r control\x01";
    InferenceTrace trace;
    std::string error;
    Require(trace.Configure(dir, 128, {{"schema", "x2_inference_trace_v1"}, {"escaped", escaped}}, &error), error);

    InferenceTraceRecord record;
    record.snapshot_id = 7;
    record.assembly_mono_us = 1234567890123LL;
    record.assembly_wall_ns = 1790160000123456789LL;
    record.observation = {std::nextafter(1.0F, 2.0F), -0.0F, std::numeric_limits<float>::quiet_NaN()};
    record.outcome = "inference_succeeded";
    record.policy_contract_json = "{\"name\":\"tracking\",\"obs_width\":164}";
    record.imu_source_stamp_valid = false;
    record.cached_lookup_time_step = 3.25;
    record.effective_table_frame_known = false;
    trace.Enqueue(record);
    record.observation[0] = 99.0F;  // Enqueue owns a copy.

    // This exercises normal draining/retention without assuming the writer's scheduling.
    for (uint64_t i = 8; i < 72; ++i) { InferenceTraceRecord item; item.snapshot_id = i; item.observation = {static_cast<float>(i)}; trace.Enqueue(std::move(item)); }
    trace.Finalize();
    trace.Finalize();
    Require(std::string(trace.status()) == "finalized", "idempotent finalize status");
    Require(trace.io_errors() == 0, "unexpected trace IO error");

    const std::string path = Jsonl(dir);
    Require(!path.empty(), "trace JSONL was not created");
    std::ifstream input(path);
    std::stringstream text; text << input.rdbuf();
    const std::string content = text.str();
    Require(content.find("1234567890123") != std::string::npos, "integer timestamp precision lost");
    Require(content.find("1.00000012") != std::string::npos, "float32 precision lost");
    Require(content.find("1790160000123456789") != std::string::npos, "wall timestamp precision lost");
    Require(content.find("\"nonfinite_diagnostics\":true") != std::string::npos, "nonfinite diagnostic missing");

    std::string metadata_text;
    for (const auto &entry : std::filesystem::directory_iterator(dir)) {
      if (entry.path().extension() == ".json" && entry.path().string().find(".metadata.json") != std::string::npos) {
        std::ifstream metadata(entry.path()); std::stringstream metadata_stream; metadata_stream << metadata.rdbuf(); metadata_text = metadata_stream.str();
      }
    }
    Require(metadata_text.find("\\t") != std::string::npos && metadata_text.find("\\r") != std::string::npos && metadata_text.find("\\u0001") != std::string::npos, "JSON control escaping missing");

    Require(content.find("\"effective_table_frame_known\":false") != std::string::npos, "unknown table frame contract missing");
    Require(content.find("\"policy_contract\":{\"name\":\"tracking\"") != std::string::npos, "policy contract association missing");

    const std::string overflow_dir = TempDir();
    InferenceTrace overflow;
    Require(overflow.Configure(overflow_dir, 1, {}, &error), error);
    for (int i = 0; i < 100; ++i) { InferenceTraceRecord item; item.snapshot_id = static_cast<uint64_t>(i); overflow.Enqueue(std::move(item)); }
    overflow.Finalize();
    std::ifstream overflow_input(Jsonl(overflow_dir));
    size_t written = 0; std::string line;
    while (std::getline(overflow_input, line)) if (!line.empty()) ++written;
    Require(written + overflow.dropped_records() == 100, "bounded queue accounting is inconsistent");
    std::filesystem::remove_all(overflow_dir);

    InferenceTrace invalid;
    Require(!invalid.Configure("", 1, {}, &error), "empty trace directory accepted");
    Require(std::string(invalid.status()) == "failed", "failed configure status missing");

    // Destructor cleanup and safe re-entry are executable, not merely API claims.
    { InferenceTrace scoped; Require(scoped.Configure(dir, 4, {}, &error), error); scoped.Enqueue(InferenceTraceRecord{}); }
    InferenceTrace reentry;
    Require(reentry.Configure(dir, 4, {}, &error), error);
    Require(reentry.Configure(dir, 4, {}, &error), error);
    reentry.Finalize();
    // ---- anchor serialization tests ----
    {
      const std::string anchor_dir = TempDir();
      InferenceTrace anchor_trace;
      Require(anchor_trace.Configure(anchor_dir, 16, {}, &error), error);

      // Pelvis anchor: has_measured_anchor=true, has_robot_torso_quat=false.
      InferenceTraceRecord pelvis_rec;
      pelvis_rec.snapshot_id = 101;
      pelvis_rec.has_measured_anchor = true;
      pelvis_rec.selected_anchor_name = "pelvis";
      pelvis_rec.selected_anchor_source = "pelvis_imu";
      pelvis_rec.measured_anchor_quat_w = 0.707F; pelvis_rec.measured_anchor_quat_x = 0.707F;
      pelvis_rec.measured_anchor_quat_y = 0.0F;   pelvis_rec.measured_anchor_quat_z = 0.0F;
      pelvis_rec.has_reference_anchor = true;
      pelvis_rec.reference_anchor_name = "pelvis";
      pelvis_rec.reference_anchor_quat_w = 1.0F;  pelvis_rec.reference_anchor_quat_x = 0.0F;
      pelvis_rec.reference_anchor_quat_y = 0.0F;  pelvis_rec.reference_anchor_quat_z = 0.0F;
      anchor_trace.Enqueue(pelvis_rec);

      // Torso anchor: both frame-neutral AND backward compat fields are true.
      InferenceTraceRecord torso_rec;
      torso_rec.snapshot_id = 102;
      torso_rec.has_measured_anchor = true;
      torso_rec.selected_anchor_name = "torso_link";
      torso_rec.selected_anchor_source = "pelvis_imu_plus_waist_fk";
      torso_rec.measured_anchor_quat_w = 1.0F;
      torso_rec.has_reference_anchor = true;
      torso_rec.reference_anchor_name = "torso_link";
      torso_rec.reference_anchor_quat_w = 1.0F;
      torso_rec.has_robot_torso_quat = true;
      torso_rec.robot_torso_quat_w = 1.0F;
      torso_rec.has_reference_torso_quat = true;
      torso_rec.reference_torso_quat_w = 1.0F;
      torso_rec.has_yaw_alignment = true;
      torso_rec.yaw_alignment_quat_w = 1.0F;
      anchor_trace.Enqueue(torso_rec);

      // Anchor-free path: no anchor fields, no torso fallback.
      InferenceTraceRecord none_rec;
      none_rec.snapshot_id = 103;
      none_rec.has_measured_anchor = false;
      none_rec.has_reference_anchor = false;
      none_rec.has_robot_torso_quat = false;
      none_rec.has_reference_torso_quat = false;
      anchor_trace.Enqueue(none_rec);

      // Torso anchor measured from the torso IMU: the anchor source, the gyro source and the
      // raw measurements must all say "torso", and the pelvis aliases must stay false so a
      // torso IMU reading is never recorded as pelvis data (or vice versa).
      InferenceTraceRecord torso_imu_rec;
      torso_imu_rec.snapshot_id = 104;
      torso_imu_rec.selected_imu_source = "torso_imu";
      torso_imu_rec.has_measured_pelvis_imu = true;
      torso_imu_rec.has_measured_torso_imu = true;
      torso_imu_rec.measured_torso_quat_w = 0.9F; torso_imu_rec.measured_torso_quat_x = 0.1F;
      torso_imu_rec.pelvis_quat_w = 1.0F;
      torso_imu_rec.gyro_x = 0.01F; torso_imu_rec.gyro_y = 0.02F; torso_imu_rec.gyro_z = 0.03F;
      torso_imu_rec.has_measured_anchor = true;
      torso_imu_rec.selected_anchor_name = "torso_link";
      torso_imu_rec.selected_anchor_source = "torso_imu";
      torso_imu_rec.measured_anchor_quat_w = 0.9F; torso_imu_rec.measured_anchor_quat_x = 0.1F;
      anchor_trace.Enqueue(torso_imu_rec);

      // Same contract but the torso IMU has not arrived yet: the source is still reported and
      // the presence flag is the only thing that is false, so an absent sensor is visible and
      // is never confused with an identity reading.
      InferenceTraceRecord torso_imu_missing;
      torso_imu_missing.snapshot_id = 105;
      torso_imu_missing.selected_imu_source = "torso_imu";
      torso_imu_missing.has_measured_pelvis_imu = true;
      torso_imu_missing.has_measured_torso_imu = false;
      anchor_trace.Enqueue(torso_imu_missing);

      anchor_trace.Finalize();
      const std::string anchor_path = Jsonl(anchor_dir);
      Require(!anchor_path.empty(), "anchor trace JSONL not created");
      std::ifstream anchor_input(anchor_path);
      std::string anchor_text; std::stringstream anchor_ss; anchor_ss << anchor_input.rdbuf(); anchor_text = anchor_ss.str();
      Require(anchor_text.find("\"has_measured_anchor\":true") != std::string::npos, "pelvis has_measured_anchor missing");
      Require(anchor_text.find("\"selected_anchor_name\":\"pelvis\"") != std::string::npos, "pelvis anchor_name missing");
      Require(anchor_text.find("\"selected_anchor_source\":\"pelvis_imu\"") != std::string::npos, "pelvis source missing");
      Require(anchor_text.find("\"has_robot_torso_quat\":false") != std::string::npos, "pelvis torso compat false");
      Require(anchor_text.find("\"has_reference_anchor\":true") != std::string::npos, "pelvis has_ref_anchor missing");
      Require(anchor_text.find("\"reference_anchor_name\":\"pelvis\"") != std::string::npos, "pelvis ref anchor_name");
      Require(anchor_text.find("\"has_robot_torso_quat\":true") != std::string::npos, "torso has_robot_torso_quat true");
      Require(anchor_text.find("\"has_measured_anchor\":false") != std::string::npos, "anchor-free false marker");
      Require(anchor_text.find("\"selected_imu_source\":\"torso_imu\"") != std::string::npos,
              "torso-IMU gyro source missing");
      Require(anchor_text.find("\"has_measured_pelvis_imu\":true") != std::string::npos,
              "pelvis-IMU presence flag missing");
      {
        // Per-record checks: the record whose torso IMU had arrived carries the measured
        // torso quaternion and the torso anchor source, and the record whose torso IMU had
        // NOT arrived reports the source but must not invent a quaternion.
        std::ifstream in(anchor_path);
        std::string line;
        bool saw_present = false;
        bool saw_absent = false;
        while (std::getline(in, line)) {
          if (line.find("\"snapshot_id\":104") != std::string::npos) {
            saw_present = true;
            Require(line.find("\"has_measured_torso_imu\":true") != std::string::npos,
                    "torso-IMU present flag missing");
            Require(line.find("\"measured_torso_quat_w\"") != std::string::npos,
                    "torso-IMU quaternion missing when present");
            Require(line.find("\"selected_anchor_source\":\"torso_imu\"") != std::string::npos,
                    "torso-IMU anchor source missing");
            Require(line.find("\"selected_imu_source\":\"torso_imu\"") != std::string::npos,
                    "torso-IMU gyro source missing on the record");
          }
          if (line.find("\"snapshot_id\":105") != std::string::npos) {
            saw_absent = true;
            Require(line.find("\"has_measured_torso_imu\":false") != std::string::npos,
                    "absent torso IMU not recorded as absent");
            Require(line.find("measured_torso_quat_w") == std::string::npos,
                    "absent torso IMU record must not carry a torso quaternion");
          }
        }
        Require(saw_present && saw_absent, "torso-IMU trace records missing");
      }
      std::filesystem::remove_all(anchor_dir);
    }

    // ---- VAE lane serialization (schema v2 fields; legacy records stay readable) ----
    {
      const std::string vae_dir = TempDir();
      InferenceTrace vae_trace;
      Require(vae_trace.Configure(vae_dir, 16, {{"schema", "x2_inference_trace_v2"}}, &error), error);

      InferenceTraceRecord vae_rec;
      vae_rec.snapshot_id = 201;
      vae_rec.policy = "vae-tennis_000";
      vae_rec.policy_family = "vae_tracking";
      vae_rec.outcome = "vae_accepted_unique_step";
      vae_rec.has_vae_request = true;
      vae_rec.policy_step_token = 4;
      vae_rec.reference_frame = 3;
      vae_rec.source_time_us = 1234;
      vae_rec.encoder_duration_us = 900;
      vae_rec.decoder_duration_us = 1100;
      vae_rec.acceptance = "accepted_unique_step";
      vae_rec.accepted_clock_before = 3;
      vae_rec.accepted_clock_after = 4;
      vae_rec.vae_reference = {0.25F, 0.5F};
      vae_rec.vae_conditioning = {0.125F};
      vae_rec.vae_previous_action = {0.75F};
      vae_rec.vae_latent = {0.125F, 0.25F};
      vae_rec.raw_action = {0.5F};
      vae_trace.Enqueue(vae_rec);

      // A legacy-shaped record: the v2 keys are present with neutral values, so an old reader
      // keeps its fields and a new reader never has to guess whether a key is missing.
      InferenceTraceRecord legacy_rec;
      legacy_rec.snapshot_id = 202;
      legacy_rec.outcome = "inference_succeeded";
      vae_trace.Enqueue(legacy_rec);
      vae_trace.Finalize();

      const std::string vae_path = Jsonl(vae_dir);
      Require(!vae_path.empty(), "VAE trace JSONL not created");
      std::ifstream vae_input(vae_path);
      std::string vae_text; std::stringstream vae_ss; vae_ss << vae_input.rdbuf(); vae_text = vae_ss.str();
      Require(vae_text.find("\"has_vae_request\":true") != std::string::npos, "VAE request flag missing");
      Require(vae_text.find("\"policy_step_token\":4") != std::string::npos, "VAE step token missing");
      Require(vae_text.find("\"reference_frame\":3") != std::string::npos, "VAE reference frame missing");
      Require(vae_text.find("\"source_time_us\":1234") != std::string::npos, "VAE source timestamp missing");
      Require(vae_text.find("\"encoder_duration_us\":900") != std::string::npos, "VAE encoder duration missing");
      Require(vae_text.find("\"decoder_duration_us\":1100") != std::string::npos, "VAE decoder duration missing");
      Require(vae_text.find("\"acceptance\":\"accepted_unique_step\"") != std::string::npos, "VAE acceptance missing");
      Require(vae_text.find("\"accepted_clock_before\":3") != std::string::npos, "VAE clock before missing");
      Require(vae_text.find("\"accepted_clock_after\":4") != std::string::npos, "VAE clock after missing");
      Require(vae_text.find("\"vae_reference\":[0.25,0.5]") != std::string::npos, "VAE encoder input missing");
      Require(vae_text.find("\"vae_conditioning\":[0.125]") != std::string::npos, "VAE conditioning missing");
      Require(vae_text.find("\"vae_previous_action\":[0.75]") != std::string::npos, "VAE previous action missing");
      Require(vae_text.find("\"vae_latent\":[0.125,0.25]") != std::string::npos, "VAE mean latent missing");
      Require(vae_text.find("\"raw_action\":[0.5]") != std::string::npos, "VAE raw action missing");
      Require(vae_text.find("\"has_vae_request\":false") != std::string::npos, "legacy record VAE flag missing");
      Require(vae_text.find("\"vae_conditioning\":[]") != std::string::npos, "legacy record VAE arrays not neutral");
      // The legacy fields must still be present in the same records.
      Require(vae_text.find("\"observation\":[]") != std::string::npos, "legacy observation key lost");
      Require(vae_text.find("\"joint_names\":[]") != std::string::npos, "legacy joint_names key lost");
      std::filesystem::remove_all(vae_dir);
    }

    std::filesystem::remove_all(dir);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "inference_trace_tests: " << e.what() << '\n';
    return 1;
  }
}
