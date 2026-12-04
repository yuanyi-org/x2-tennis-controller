// ROS-free bounded receive-path diagnostics for the hardware HAL sensor callbacks.
//
// Every method takes the single non-recursive mutex and touches only the fixed topic array:
// no allocation, no file I/O and no interaction with the safety watchdog.  See the header for
// the callback ordering and clock-domain contract.

#include "x2_rl_deploy_controller/receive_diagnostics.h"

namespace x2_rl_deploy_controller
{
namespace
{

// Derived monotonic age for one event.  -1 is reserved for "not available": no snapshot clock
// was supplied, or the event never happened.  Otherwise the age saturates at 0, because the
// event can land after the caller sampled the snapshot clock but before the helper lock; a
// negative value would collide with the -1 sentinel and read as "no sample".  The real event
// time is preserved in the snapshot, so a saturated 0 stays distinguishable from unavailable.
long long DerivedAgeUs(bool clock_available, bool have_event, long long now_mono_us, long long event_mono_us)
{
  if (!clock_available || !have_event) return -1;
  return now_mono_us > event_mono_us ? now_mono_us - event_mono_us : 0;
}

}  // namespace

const char *ReceiveTopicName(ReceiveTopic topic)
{
  switch (topic) {
    case ReceiveTopic::kJointArm:   return "arm";
    case ReceiveTopic::kJointHead:  return "head";
    case ReceiveTopic::kJointLeg:   return "leg";
    case ReceiveTopic::kJointWaist: return "waist";
    case ReceiveTopic::kTorsoImu:   return "torso_imu";
    case ReceiveTopic::kChestImu:   return "chest_imu";
    case ReceiveTopic::kJoy:        return "joy";
    case ReceiveTopic::kCount:      break;
  }
  return "invalid";
}

CallbackTicket ReceiveDiagnostics::OnCallbackEntry(ReceiveTopic topic, long long entry_mono_us)
{
  CallbackTicket ticket{topic, entry_mono_us};
  if (ReceiveTopicIndex(topic) >= kReceiveTopicCount) return ticket;

  TopicState &state = topics_[ReceiveTopicIndex(topic)];
  std::lock_guard<std::mutex> lock(mutex_);
  if (state.last_entry_mono_us >= 0 && entry_mono_us >= state.last_entry_mono_us) {
    state.last_gap_us = entry_mono_us - state.last_entry_mono_us;
    if (state.last_gap_us > state.max_gap_us) state.max_gap_us = state.last_gap_us;
  }
  state.last_entry_mono_us = entry_mono_us;
  state.callback_count += 1;
  return ticket;
}

void ReceiveDiagnostics::OnLockAcquired(const CallbackTicket &ticket, long long lock_mono_us)
{
  if (ReceiveTopicIndex(ticket.topic) >= kReceiveTopicCount) return;

  TopicState &state = topics_[ReceiveTopicIndex(ticket.topic)];
  std::lock_guard<std::mutex> lock(mutex_);
  state.last_lock_wait_us = lock_mono_us - ticket.entry_mono_us;
  if (state.last_lock_wait_us > state.max_lock_wait_us) state.max_lock_wait_us = state.last_lock_wait_us;
}

void ReceiveDiagnostics::OnUpdateCommitted(const CallbackTicket &ticket, bool source_stamp_valid,
                                           long long source_stamp_us, long long commit_mono_us)
{
  if (ReceiveTopicIndex(ticket.topic) >= kReceiveTopicCount) return;

  TopicState &state = topics_[ReceiveTopicIndex(ticket.topic)];
  std::lock_guard<std::mutex> lock(mutex_);

  state.completion_count += 1;
  state.have_sample = true;
  state.last_completion_mono_us = commit_mono_us;

  state.last_duration_us = commit_mono_us - ticket.entry_mono_us;
  if (state.last_duration_us > state.max_duration_us) state.max_duration_us = state.last_duration_us;

  state.last_stamp_valid = source_stamp_valid;
  if (source_stamp_valid) {
    // Both stamps are in the source domain, so their difference is a real source-domain delta.
    if (state.have_valid_stamp) state.source_stamp_delta_us = source_stamp_us - state.prev_source_stamp_us;
    state.prev_source_stamp_us = source_stamp_us;
    state.have_valid_stamp = true;
    state.last_source_stamp_us = source_stamp_us;
  } else {
    state.last_source_stamp_us = -1;
  }
}

ReceiveSnapshot ReceiveDiagnostics::Capture(long long now_mono_us, long long source_now_us) const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return CaptureLocked(now_mono_us, source_now_us);
}

bool ReceiveDiagnostics::TryCapture(long long now_mono_us, long long source_now_us,
                                    ReceiveSnapshot *snapshot) const
{
  std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
  if (!lock.owns_lock() || !snapshot) return false;
  *snapshot = CaptureLocked(now_mono_us, source_now_us);
  return true;
}

ReceiveSnapshot ReceiveDiagnostics::CaptureLocked(long long now_mono_us, long long source_now_us) const
{
  ReceiveSnapshot snapshot;
  snapshot.now_mono_us = now_mono_us;
  snapshot.source_now_us = source_now_us;

  const bool clock_available = now_mono_us >= 0;
  for (std::size_t i = 0; i < kReceiveTopicCount; ++i) {
    const TopicState &state = topics_[i];
    TopicDiagnostics &diag = snapshot.topics[i];

    diag.callback_count = state.callback_count;
    diag.completion_count = state.completion_count;
    diag.in_flight = state.callback_count - state.completion_count;
    diag.last_entry_mono_us = state.last_entry_mono_us;
    diag.last_completion_mono_us = state.last_completion_mono_us;
    diag.entry_age_us = DerivedAgeUs(clock_available, state.callback_count > 0, now_mono_us, state.last_entry_mono_us);
    diag.receipt_age_us =
        DerivedAgeUs(clock_available, state.completion_count > 0, now_mono_us, state.last_completion_mono_us);

    diag.last_callback_gap_us = state.last_gap_us;
    diag.max_callback_gap_us = state.max_gap_us;
    diag.last_lock_wait_us = state.last_lock_wait_us;
    diag.max_lock_wait_us = state.max_lock_wait_us;
    diag.last_callback_duration_us = state.last_duration_us;
    diag.max_callback_duration_us = state.max_duration_us;

    diag.last_source_stamp_us = state.last_source_stamp_us;
    diag.source_stamp_delta_us = state.source_stamp_delta_us;

    if (!state.have_sample) {
      diag.stamp_state = SourceStampState::kNoSample;
    } else if (!state.last_stamp_valid) {
      diag.stamp_state = SourceStampState::kMissing;
    } else if (source_now_us < 0) {
      diag.stamp_state = SourceStampState::kUnknown;
    } else if (state.last_source_stamp_us > source_now_us) {
      diag.stamp_state = SourceStampState::kFuture;
    } else {
      diag.stamp_state = SourceStampState::kOk;
      diag.source_stamp_age_us = source_now_us - state.last_source_stamp_us;
    }
  }
  return snapshot;
}

}  // namespace x2_rl_deploy_controller
