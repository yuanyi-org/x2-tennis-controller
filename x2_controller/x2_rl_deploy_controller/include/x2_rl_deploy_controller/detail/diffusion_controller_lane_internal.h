#pragma once

// Package-private layout of DiffusionControllerLane.  This header exists only so that the
// members of the class can be defined by two translation units: src/diffusion_controller_lane.cc
// owns the lifecycle and the control path, and src/diffusion_controller_lane_reference.cc owns
// the two bootstrap entries, the injected reference history and the receipt drain.  The class
// declaration stays in diffusion_controller_lane.h and no public surface is declared here.
//
// The struct below is the one src/diffusion_controller_lane.cc had; this header only moved it.

#include "x2_rl_deploy_controller/diffusion_controller_lane.h"

#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <Eigen/Geometry>

#include "x2_rl_deploy_controller/diffusion_numerics.h"

struct DiffusionControllerLane::Impl
{
  const x2::d5::DiffusionBundlePayload* payload{nullptr};
  x2::d5::HybridStatePacker packer;
  x2::d5::DiffusionOwnerRuntime owner;
  std::unique_ptr<x2::d5::SpawnedPlannerExecutor> executor;
  x2::d5::DiffusionSimSnapshotReader reader;
  std::unique_ptr<x2::d5::BootstrapEncoderModel> encoder;
  std::unique_ptr<x2::d5::DecoderModel> decoder;

  // Frozen reference-motion bootstrap source: one motion copy plus the single measured-vector
  // builder the VAE lane uses, so the 68-dim reference and the 99-dim conditioning have
  // exactly one implementation in this controller.
  MotionReference motion;
  VaeTrackingAdapter adapter;

  // The owner decode and the reference bootstrap decode share one ONNX session; ORT sessions
  // are reentrant but the wrappers are value-factories, so serialize them explicitly.
  mutable std::mutex decode_mutex;

  x2::d5::ObservationIdentity last_observation{};
  bool have_last_observation{false};

  // Hardware measured-state source.  The runtime reader returns the complete measured world
  // state; the lane enforces the same strictly-newer sample rule the simulator reader applies, so
  // a repeated measurement is a hold (no dispatch) and never a second plan on stale data.
  bool have_hardware_sample{false};
  std::uint64_t last_hardware_sample_id{0};

  // Simulator identity pinning and reset detection.  The FIRST observed model identity and
  // trial generation are pinned at Start, regardless of the optional provider guards, so a
  // changed identity is a reset even when the configuration declared no expected value.
  bool identity_pinned{false};
  std::uint64_t pinned_model_identity{0};
  x2::d5::TrialGeneration pinned_trial_generation{0};
  bool reset_detected{false};
  std::string reset_reason;
  x2::d5::CommandReceipt active_receipt{};
  x2::d5::Action active_action{};  ///< action of the dispatched execution awaiting its receipt
  bool has_active_receipt{false};
  x2::d5::TrialGeneration trial_generation{0};
  x2::d5::PolicyGeneration policy_generation{1};
  std::uint64_t step_token{0};
  std::mutex config_mutex;

  // --- command-path receipt mailbox -------------------------------------------------
  // The 500 Hz loop's only D5 duty is to post one receipt per committed command here.  The
  // 50 Hz owner thread drains the mailbox, applies the receipt to the owner runtime and only
  // then mutates history, the reference clock and the previous action.
  struct ProducedBootstrapCommand
  {
    std::uint64_t token{0};
    x2::d5::Action action{};
    x2::d5::CommandReceipt receipt{};
  };
  struct MailItem
  {
    std::uint64_t token{0};
    bool accepted{false};
    std::string detail;
  };
  std::mutex mail_mutex;                  ///< guards `mail` (500 Hz posts, 50 Hz drains)
  std::deque<MailItem> mail;
  std::deque<ProducedBootstrapCommand> produced;  ///< owner-thread only
  std::uint64_t next_token{1};
  x2::d5::Action last_committed_action{};
  bool have_last_committed_action{false};
  bool warmup_done{false};
  /// True once this episode's injected history has been installed, so a second Warmup cannot
  /// re-seed.  Cleared with the rest of the episode state whenever an episode begins or ends.
  bool history_seeded{false};
  /// The member VAE motion table the injected history is encoded from, supplied at reference
  /// selection.  Empty means the mode must refuse rather than invent a reference.
  std::vector<unsigned char> member_motion_bytes;
  /// The anchor the episode was entered with, needed to bind the member motion on the same yaw.
  Eigen::Quaternionf entry_anchor{Eigen::Quaternionf::Identity()};
  std::uint64_t applied_receipts{0};
  std::uint64_t refused_receipts{0};
  std::uint64_t unmatched_receipts{0};
  std::uint64_t dropped_commands{0};
  std::uint64_t mailbox_overflows{0};
  std::mutex counters_mutex;
  int preloaded_session_count{0};

  // --- selected keyframe guidance ---------------------------------------------------
  // The lane owns the selected copy; the owner borrows it for the engagement.  Nothing here
  // advances the reference clock or tracks the endpoint: both live in the owner runtime, so the
  // lane only forwards them.
  bool guidance_selected{false};
  x2::d5::GuidanceReference selected_reference;
  x2::d5::GuidanceAlignment selected_alignment;

  // --- selected root-velocity guidance (a+9) -----------------------------------------
  // The lane owns the direction the next preparation installs.  `BeginVelocityBootstrap` hands it
  // to the owner before the episode starts, and a later direction change is forwarded to the
  // installed engagement by the host's own control path, so the console never writes owner state.
  bool velocity_guidance_selected{false};
  x2::d5::VelocityGuidanceDirection velocity_direction{x2::d5::VelocityGuidanceDirection::FORWARD};

  void Count(std::uint64_t *counter) { std::lock_guard<std::mutex> lock(counters_mutex); ++(*counter); }
};
