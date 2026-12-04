// Reference-driven episode machinery of DiffusionControllerLane.  The class is defined by two
// translation units: src/diffusion_controller_lane.cc owns configuration, preload, start, the
// measured-state reads, the warmup and the whole active control path, and this file owns the two
// bootstrap entries, the injected reference history (bind, encode, seed) and the receipt drain
// that turns a committed reference command into a history row.
//
// The bodies below are the ones src/diffusion_controller_lane.cc had; this file only moved them.
#include "x2_rl_deploy_controller/detail/diffusion_controller_lane_internal.h"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

bool DiffusionControllerLane::BeginBootstrap(const Eigen::Quaternionf& robot_anchor, std::string* error)
{
  Impl& impl = *impl_;
  if (impl.guidance_selected) {
    if (error != nullptr) {
      *error = "a guided reference is selected: use BeginGuidedBootstrap or ClearGuidance first";
    }
    return false;
  }
  // The root-velocity selection is the other engagement mode, so an unguided episode must not
  // inherit it either: the entry refuses it and clears any engagement already installed.
  if (impl.velocity_guidance_selected) {
    if (error != nullptr) {
      *error = "a root-velocity engagement is selected: use BeginVelocityBootstrap or "
                "ClearVelocityGuidance first";
    }
    return false;
  }
  // Belt and braces: an unguided episode carries no guidance session on the owner either.
  impl.owner.EndGuidance(nullptr);
  impl.owner.EndVelocityGuidance(nullptr);
  return BeginBootstrapEpisode(robot_anchor, error);
}

bool DiffusionControllerLane::BeginVelocityBootstrap(const Eigen::Quaternionf& robot_anchor,
                                                     std::string* error)
{
  const auto fail = [error](const std::string& text) {
    if (error != nullptr) *error = text;
    return false;
  };
  if (!started_) return fail("the D5 lane is not started");
  Impl& impl = *impl_;
  if (!impl.velocity_guidance_selected) {
    return fail("no root-velocity engagement is selected for this preparation");
  }
  if (impl.reset_detected) return fail(impl.reset_reason);
  // Installed BEFORE the episode starts, exactly as the keyframe entry installs its reference: the
  // whole preparation, including the discarded warmup, already carries the cost section, so the
  // first planner request of the engagement is a velocity request.  The mode needs no measured
  // snapshot for an alignment, so nothing else precedes the installation.
  if (!impl.owner.BeginVelocityGuidance(impl.velocity_direction, error)) return false;
  return BeginBootstrapEpisode(robot_anchor, error);
}

bool DiffusionControllerLane::BeginGuidedBootstrap(const Eigen::Quaternionf& robot_anchor,
                                                   std::string* error)
{
  const auto fail = [error](const std::string& text) {
    if (error != nullptr) *error = text;
    return false;
  };
  if (!started_) return fail("the D5 lane is not started");
  Impl& impl = *impl_;
  if (!impl.guidance_selected) return fail("no guided reference is selected for this preparation");
  if (impl.reset_detected) return fail(impl.reset_reason);
  // One coherent measured snapshot fixes the engagement alignment.  It is a liveness read: the
  // sample identity the warmup read needs a moment later stays unconsumed.
  x2::d5::SimWorldSnapshot snapshot;
  std::string snapshot_error;
  if (!ReadSnapshotForLiveness(&snapshot, &snapshot_error)) {
    return fail("D5 engagement measured state rejected: " + snapshot_error);
  }
  std::string alignment_error;
  // The vertical convention follows the measured-state source: a hardware state carries a RELATIVE
  // height, so the reference clip's frame-zero height is mapped onto it (a coordinate-origin
  // alignment); a simulator state carries an absolute world z and keeps the reference-absolute
  // convention.  The measured state itself is never modified.
  const x2::d5::GuidanceHeightFrame height_frame =
      x2::d5::GuidanceHeightFrameForSource(config_.hardware_state_source);
  if (!x2::d5::ComputeEngagementAlignment(
          impl.selected_reference, snapshot.state.root_position,
          x2::d5::YawFromQuaternionWxyz(snapshot.state.root_quaternion_wxyz), height_frame,
          &impl.selected_alignment, &alignment_error)) {
    return fail("D5 engagement alignment rejected: " + alignment_error);
  }
  // Installed BEFORE any request: the whole preparation, including the discarded warmup,
  // already carries the reference frame-zero keyframes.
  if (!impl.owner.BeginGuidance(&impl.selected_reference, &impl.selected_alignment, error)) {
    impl.selected_alignment = x2::d5::GuidanceAlignment{};
    return false;
  }
  const bool began = BeginBootstrapEpisode(robot_anchor, error);
  if (!began) impl.selected_alignment = x2::d5::GuidanceAlignment{};
  return began;
}

bool DiffusionControllerLane::EncodeReferenceHistory(const VaeSensorSnapshot& sensor, int start_frame,
                                                    x2::d5::RawLatentHistory* latents,
                                                    std::int64_t source_time_us, std::string* error)
{
  const auto fail = [error](const std::string& text) {
    if (error != nullptr) *error = text;
    return false;
  };
  if (!started_) return fail("the D5 lane is not started");
  if (!config_.history_injection) {
    return fail("encoding a reference history needs the history-injection mode");
  }
  if (latents == nullptr) return fail("the injected history output is null");
  Impl& impl = *impl_;
  if (impl.owner.lifecycle() != x2::d5::DiffusionLifecycle::BOOTSTRAPPING) {
    return fail("encoding a reference history needs the bootstrapping state");
  }
  // The history precedes the plan, so the reference steps from the requested frame and the eight
  // rows are the training window's past rows.  The previous action of a prepared prefix is zero: no
  // action of this engagement precedes it, and the encoder input carries only q, dq and the anchor.
  const std::vector<float> previous_action(impl.adapter.contract().joint_names.size(), 0.0F);
  impl.motion.Reset();
  for (int i = 0; i < x2::d5::kBootstrapPairs; ++i) {
    const int frame = start_frame + i;
    if (frame >= impl.motion.frame_count()) {
      return fail("the injected history runs past the end of the reference motion");
    }
    VaeInferenceRequest request;
    std::string request_error;
    if (!impl.adapter.BuildRequest(sensor, previous_action, impl.policy_generation, ++impl.step_token,
                                   source_time_us, &request, &request_error)) {
      return fail("the injected history frame " + std::to_string(frame) + " was refused: " +
                  request_error);
    }
    if (request.reference.size() != static_cast<std::size_t>(impl.adapter.contract().reference_dim) ||
        request.reference.size() > x2::d5::kBootstrapEncoderInputCapacity) {
      return fail("the injected history frame " + std::to_string(frame) +
                  " did not produce the contract's reference width");
    }
    x2::d5::BootstrapEncoderInput input{};  // staging capacity, not the width
    std::copy(request.reference.begin(), request.reference.end(), input.begin());
    x2::d5::RawLatent latent{};
    {
      std::lock_guard<std::mutex> lock(impl.decode_mutex);
      if (!impl.encoder->Encode(input, request.reference.size(), &latent, &request_error)) {
        return fail("D5 bootstrap encoder failed on the injected history: " + request_error);
      }
    }
    (*latents)[static_cast<std::size_t>(i)] = latent;
    impl.motion.AcceptStep();
  }
  if (error != nullptr) error->clear();
  return true;
}

bool DiffusionControllerLane::SeedReferenceHistory(const Eigen::Quaternionf& robot_anchor,
                                                  const VaeSensorSnapshot& sensor,
                                                  const x2::d5::SimWorldSnapshot& snapshot,
                                                  std::int64_t source_time_us, std::string* error)
{
  const auto fail = [error](const std::string& text) {
    if (error != nullptr) *error = text;
    return false;
  };
  if (!started_) return fail("the D5 lane is not started");
  if (!config_.history_injection) {
    return fail("seeding a reference history needs the history-injection mode");
  }
  // The three `history_init` modes are exchangeable, never combined: an absent-row start and an
  // injected prefix would both own rows 0..7 of the same window.
  if (config_.zero_fill_history || config_.noise_fill_history) {
    return fail("history injection is exclusive with the zero-fill and training-fill starts");
  }
  Impl& impl = *impl_;
  if (impl.owner.lifecycle() != x2::d5::DiffusionLifecycle::BOOTSTRAPPING) {
    return fail("seeding a reference history needs the bootstrapping state");
  }
  if (impl.member_motion_bytes.empty()) {
    return fail("no member motion table is selected for the injected history");
  }
  // The state block follows `injection_state_from_reference`; both variants are checked once the
  // reference and its alignment are known, below.
  const std::string motion_json(impl.member_motion_bytes.begin(), impl.member_motion_bytes.end());
  if (!BindReferenceMotion(motion_json, config_.history_start_frame, robot_anchor, error)) {
    return false;
  }
  x2::d5::RawLatentHistory latents;
  if (!EncodeReferenceHistory(sensor, config_.history_start_frame, &latents, source_time_us, error)) {
    return false;
  }
  x2::d5::WorldStatePrefix states;
  if (config_.injection_state_from_reference) {
    // Trial B: every row carries the reference clip's own frame, so one row's state and one row's
    // latent come from the same reference frame, exactly as in training.  Trial A repeats the
    // measured engagement state and lets the latent channels carry the motion alone.
    const x2::d5::GuidanceReference& reference = impl.selected_reference;
    if (!reference.valid) {
      return fail("the reference-state variant of the injected history needs a bound reference clip");
    }
    const int frame_count = static_cast<int>(reference.frames.size());
    if (config_.history_start_frame < 0 ||
        config_.history_start_frame + x2::d5::kBootstrapPairs >= frame_count) {
      return fail("the reference-state variant needs reference frames F..F+8 of the clip: the "
                  "injected history would run past its end");
    }
    for (int row = 0; row < x2::d5::kBootstrapPairs; ++row) {
      const std::size_t frame_index =
          static_cast<std::size_t>(config_.history_start_frame + row);
      states[static_cast<std::size_t>(row)] =
          x2::d5::AlignReferenceFrame(reference.frames[frame_index], impl.selected_alignment);
    }
  } else {
    // One measured state at the seed, repeated eight times.  Only within-window differences reach
    // the model, so this state block carries no motion and inherits no estimator bias; the latent
    // block is what reports that the motion is already under way.
    for (int row = 0; row < x2::d5::kBootstrapPairs; ++row) {
      states[static_cast<std::size_t>(row)] = snapshot.state;
    }
  }
  return impl.owner.SeedHistory(states, latents, error);
}

bool DiffusionControllerLane::DrainCommandReceipts(std::string* error)
{
  if (!started_) {
    if (error != nullptr) *error = "the D5 lane is not started";
    return false;
  }
  Impl& impl = *impl_;
  std::deque<Impl::MailItem> drained;
  {
    std::lock_guard<std::mutex> lock(impl.mail_mutex);
    drained.swap(impl.mail);
  }
  bool applied = false;
  std::string last_error;
  for (const Impl::MailItem& item : drained) {
    // ACTIVE: the token is the dispatched execution id and the lane already holds the receipt.
    if (impl.has_active_receipt && item.token == impl.active_receipt.execution_id) {
      impl.active_receipt.accepted = item.accepted;
      impl.active_receipt.detail = item.detail;
      std::string ack_error;
      const bool acked = impl.owner.Acknowledge(impl.active_receipt, &ack_error);
      impl.has_active_receipt = false;
      if (acked) {
        // The committed owner action becomes the previous action of the next conditioning.
        impl.last_committed_action = impl.active_action;
        impl.have_last_committed_action = true;
        impl.Count(&impl.applied_receipts);
        applied = true;
      } else {
        impl.Count(&impl.refused_receipts);
        last_error = ack_error;
      }
      continue;
    }
    // BOOTSTRAP: the token selects the produced command the receipt belongs to.
    auto match = impl.produced.end();
    for (auto it = impl.produced.begin(); it != impl.produced.end(); ++it) {
      if (it->token == item.token) {
        match = it;
        break;
      }
    }
    if (match == impl.produced.end()) {
      impl.Count(&impl.unmatched_receipts);
      last_error = "receipt does not match any produced command";
      continue;
    }
    Impl::ProducedBootstrapCommand produced = *match;
    impl.produced.erase(match);
    produced.receipt.accepted = item.accepted;
    produced.receipt.detail = item.detail;
    if (!item.accepted) {
      // A rejected reference command records nothing and leaves the reference where it is.
      impl.Count(&impl.refused_receipts);
      last_error = item.detail;
      continue;
    }
    std::string pair_error;
    if (!impl.owner.AcceptBootstrapPair(produced.receipt, &pair_error)) {
      impl.Count(&impl.refused_receipts);
      last_error = pair_error;
      continue;
    }
    // The matching command commit is what advances the reference clock and the previous action.
    impl.motion.AcceptStep();
    impl.last_committed_action = produced.action;
    impl.have_last_committed_action = true;
    impl.Count(&impl.applied_receipts);
    applied = true;
  }
  if (!applied && !last_error.empty()) {
    if (error != nullptr) *error = last_error;
    return false;
  }
  if (error != nullptr) error->clear();
  return applied;
}
