#pragma once

// Ball estimate provider: the controller side of the tennis perception seam.
//
// The external estimator publishes ONE ball position on a geometry_msgs/msg/PointStamped topic:
//
//   header.stamp    sensor CAPTURE time, not the publisher's send time
//   header.frame_id the camera optical frame the point is expressed in
//                   (`ken_stereo_left_rectified_optical`: +x right, +y down, +z forward)
//   point           the ball CENTRE in metres, in that frame
//
// The publisher emits NOTHING when the estimate is invalid: no invalid marker, no NaN, no zero.
// An absent message is therefore the only "no estimate" signal there is, and it is never turned
// into a value here.  Before the first usable message `HasValue()` is false and `Latest()` refuses,
// so a consumer (the tennis policy family) can refuse to engage instead of holding a fabricated
// zero.  After the first usable message the stored estimate is kept and reused until a newer one
// arrives, and a read NEVER clears it.
//
// THIS PROVIDER HAS NO AGE LIMIT, DELIBERATELY.  The root-state provider (`HardwareStateProvider`)
// refuses a sample past `max_age_us` on two clocks.  That gate is NOT copied here, and it must not
// be "fixed" back in:
//
//   * The ball estimate is not safety critical.  A stale ball position can cost a missed bounce;
//     a stale root state can put the robot in the wrong place, which is why the root state is
//     gated and this is not.
//   * Perception runs at about 19 Hz against a 50 Hz policy, so most ticks NECESSARILY reuse the
//     previous sample.  An age limit shorter than a perception period would refuse the normal
//     case, and one long enough to accept it would only add a slow failure mode.
//   * Training already models this behaviour: mjlab's `ball_position_hold` term serves the last
//     accepted position to the policy on rejected frames, and the delay/rejection constants
//     (BALL_OBS_DELAY_MIN_STEPS .. BALL_DROPOUT_HOLD_STEPS in tennis_constants.py) are what the
//     actor was fitted against.
//
// What IS checked, and all that is checked: the three point values are finite, and the capture
// stamp is strictly newer than the last accepted one -- OR it jumped backwards by more than one
// second, which is a publisher restart and starts a new epoch (see below).  The stamp rule exists
// only to reject out-of-order replay of an older sample over a newer one; it is not an age test,
// and it is measured against the previous sample, never against a clock.
//
// THE HISTORY AND ITS AGES.  The provider keeps the last `kBallHistoryDepth` accepted estimates,
// newest first, because the 112-wide tennis export reads three samples each with its own age.  An
// age is the sample's capture-to-read latency: `node ROS clock now - capture_stamp`, in seconds,
// measured at the READ, so a sample no newer message has replaced reports a growing, LARGE age and
// never 0 -- 0 means "measured on this tick".  Two consequences, both intentional:
//
//   * a stamp AHEAD of the read clock has no latency yet.  A skew of at most
//     `kFutureSkewAllowanceNs` (1 s) is treated as clock skew and reports 0; a larger lead cannot
//     be aged against this clock at all, and reports `kUnageableSampleAgeS` -- a large finite
//     stale age, never 0 and never an infinity the policy would consume as a number.
//   * a later slot's age is never smaller than an earlier one's: the history is newest first, so
//     the reported ages are non-decreasing with the slot index even where one slot's own latency is
//     not measurable and reports 0.
//
// Ages are not a gate either; a stale sample is reported, not refused.  The node's ROS clock is
// the domain the publisher stamps `this->now()` in, so the two values are comparable; the local
// steady clock has a different epoch and is used only for `arrival_us`, which identifies a receipt
// and is never an age.
//
// PUBLISHER RESTART.  The publisher's clock is its own; a restarted estimator can begin again
// below the last accepted stamp.  A strict "newer than the last accepted" rule would then refuse
// every later sample and hold one position forever -- a silent permanent freeze, the opposite of
// the "keep the last value and take the next one when it comes" contract above.  So a stamp that
// jumps BACKWARDS by more than `kEpochRestartBackwardJumpNs` (1 s) is treated as a new epoch and
// accepted; a small backwards step is still an ordinary out-of-order message and is refused.  1 s
// is far longer than any reorder window at 19 Hz and far shorter than any realistic restart offset.
// THE RESTART ALSO DROPS THE RETAINED HISTORY.  A new epoch's stamps are unrelated to the old
// epoch's, so an old sample kept in a history slot would be aged against a clock domain it was
// never stamped in.  The history therefore restarts with the epoch: after a restart the provider
// retains the new epoch's samples only, and the slots before them are empty (the term repeats the
// oldest available sample).
//
// Rejection and read reasons are stable identifiers (`ball_observation.<name>`), not prose, so a
// caller and the evidence log can match on them.  This provider publishes nothing and owns no
// estimator.
//
// WHERE THESE RULES LIVE.  The ordering, epoch, retention and aging rules described above are not
// implemented in this class: they live in `ball_sample_store.h`, which every ball source shares,
// so a second source cannot grow a second copy of them.  This provider converts one PointStamped
// into a sample, declares the frame that sample is expressed in, and owns the subscription, the
// ROS clock and the one console line the store has no logger for.

#include <array>
#include <cstdint>
#include <memory>
#include <string>

#include "x2_rl_deploy_controller/ball_history.h"
#include "x2_rl_deploy_controller/ball_source.h"
#include "x2_rl_deploy_controller/diffusion_types.h"  // MonotonicTimeUs

namespace rclcpp
{
class Node;
}

namespace x2::d5 {

struct BallObservationConfig
{
  std::string topic{"/x2/tennis/ball_camera"};
  /// False: the provider creates no subscription and every read refuses.  A hardware config that
  /// does not declare the `hardware.ball_observation` block leaves the launch exactly as it was.
  bool configured{false};
  /// The history the store serves.  Shared with every other ball source: the selector belongs to
  /// the `hardware.ball_observation` block, so a stereo run and a mocap run can be compared only
  /// when the manifest says which history each used.
  x2::d5::BallHistoryMode history{x2::d5::BallHistoryMode::kLatestThree};
  // Deliberately no age field here.  See the header comment: the reuse of the last estimate is the
  // contract, not a tolerance to be tuned.
};

/// Stable reason identifiers.  A caller compares against these, and the evidence log records them
/// verbatim, so the text of one identifier must not change once it is released.
namespace ball_observation_reason {
inline constexpr const char* kNotConfigured = "ball_observation.not_configured";
inline constexpr const char* kNoEstimate = "ball_observation.no_estimate_yet";
inline constexpr const char* kNonFinitePoint = "ball_observation.nonfinite_point";
inline constexpr const char* kStampNotNewer = "ball_observation.stamp_not_newer";
}  // namespace ball_observation_reason

/// A capture stamp that jumps BACKWARDS by more than this is a publisher restart (a new epoch),
/// not an out-of-order message.  Nanoseconds, to match the comparison `BallSampleStore` makes.
inline constexpr std::int64_t kEpochRestartBackwardJumpNs = 1000000000LL;

/// A capture stamp this far AHEAD of the read clock is clock skew, not a future measurement: its
/// age reports as 0 ("measured on this tick").  A longer lead cannot be aged on the read clock at
/// all; see `kUnageableSampleAgeS`.  Nanoseconds.
///
/// Only a LEAD is clamped.  A stamp behind the read clock always reports its true latency, however
/// large: the whole point of the age field is that the policy can trust it for the 0-0.75 s band
/// the tennis tasks train on, so clamping positive ages here would erase the operator's evidence.
///
/// The actor is a different consumer with a different rule: `policy_adapter.cc` clips the age at
/// the 1.0 s training used (`BALL_HISTORY_AGE_CLIP_S`), because an age the export never saw is
/// out-of-distribution input rather than a large number.  So the provider reports how stale a
/// sample really is, and the adapter reports what the policy may read.
///
/// 100 ms is deliberately small.  The node and the estimator share a clock domain, so jitter is
/// milliseconds; a lead of 100 ms is already a fault, and reporting a fresh age for it would hide
/// exactly the defect this field exists to expose.  It costs nothing in the normal case because a
/// sample from the past never enters this branch.
inline constexpr std::int64_t kFutureSkewAllowanceNs = 100000000LL;

/// The age reported for a sample whose stamp leads the read clock by more than
/// `kFutureSkewAllowanceNs`.  It is LARGE and FINITE on purpose: 0 would claim the sample was
/// measured on this tick, and an infinity is not a number a policy may read.
inline constexpr double kUnageableSampleAgeS = 3600.0;

/// Which frame a ball sample's point is expressed in.  A stereo estimate arrives in the camera
/// optical frame and must pass the camera mount and the head/waist kinematics to reach the pelvis;
/// a motion-capture estimate is already in the pelvis BODY frame, because the markers are bolted to
/// the pelvis, and converting it again would apply the mount twice.  The sample therefore carries
/// its own frame, and no consumer may assume one.
enum class BallFrame { kCameraOptical = 0, kPelvisBody = 1 };

/// One accepted ball estimate.  Every field is what the publisher sent; nothing is defaulted in and
/// nothing is interpolated.
struct BallObservation
{
  /// Ball centre, metres, in the frame `frame` names: `kCameraOptical` is +x right, +y down,
  /// +z forward (the published camera convention), `kPelvisBody` is the pelvis body axes.  Double,
  /// because the message carries float64 and this value is a measurement, not a policy input.
  std::array<double, 3> point_m{0.0, 0.0, 0.0};
  /// Which frame `point_m` is expressed in.  SET BY THE SOURCE AND NEVER BY A CONSUMER: the source
  /// is the only place that knows how its estimate was produced, and a consumer that guessed would
  /// apply the camera mount to a motion-capture point that is already past it.  A consumer
  /// dispatches on this value and refuses a frame it cannot honour; it never rewrites it.
  BallFrame frame{BallFrame::kCameraOptical};
  /// The message header stamp in microseconds: the sensor CAPTURE instant, in the publisher's
  /// clock domain.  It orders samples, and `History()` ages it against the node's ROS clock, which
  /// is the same domain.  It never gates a read: there is no age limit.
  std::int64_t capture_stamp_us{0};
  /// `header.frame_id` exactly as published.  It is stored, not validated against a hardcoded
  /// name: a wrong frame is a publisher fault, and a consumer that needs the camera frame can see
  /// which frame it actually got.
  std::string frame_id;
  /// Monotonic, assigned on accept only, so a consumer can tell two reads of one estimate from
  /// two estimates that happen to carry the same value.
  std::uint64_t sample_seq{0};
  /// Local monotonic receipt instant of this message, microseconds.  The identity of the arrival,
  /// not an age: nothing expires, and it is on a different clock than `capture_stamp_us`.
  MonotonicTimeUs arrival_us{0};
};

/// How many accepted estimates the provider retains, which is how many the `ball_hist_pelvis` term
/// carries.  The term's width belongs to the adapter; this is the retention depth alone.
inline constexpr int kBallHistoryDepth = 3;

/// One retained estimate with its age at the read that produced it.
struct AgedBallObservation
{
  /// The accepted sample unchanged: same point, capture stamp, frame, arrival and sequence number.
  BallObservation estimate;
  /// Seconds from this sample's own capture stamp to the read.  A sample that no newer message has
  /// replaced keeps a LARGE age here, because a stale measurement is stale; a stamp ahead of the
  /// read clock by more than `kFutureSkewAllowanceNs` reports `kUnageableSampleAgeS`.
  double age_s{0.0};
};

/// The retained history, NEWEST FIRST: entry 0 is the freshest accepted sample, and ages increase
/// with the entry index.  `count` is how many slots this read selected (1..kBallHistoryDepth); the
/// entries at and after `count` are untouched defaults, not copies.  The default selector returns
/// distinct samples and leaves the fixed-width term to pad the oldest one; the opt-in spaced
/// selector fills all three slots once a value exists and may repeat the oldest sample when a gap
/// has no sample at a target.  Repeating the oldest sample to pad a fixed-width term is still the
/// term's rule, not this provider's.  Only one epoch is ever retained: an epoch restart starts the
/// history again.
struct BallObservationHistory
{
  std::array<AgedBallObservation, kBallHistoryDepth> entries{};
  int count{0};
};

/// Bounded counters for evidence logging, owned by the store every ball source shares so the field
/// names are one spelling whichever source produced the sample.  `accepted + rejected_*` accounts
/// for every candidate the store ran on.  These field names are load-bearing:
/// `src/hardware_evidence.cc` reads `received`, `rejected_nonfinite`, `rejected_stamp_not_newer` and
/// `accepted_epoch_restart` verbatim, so a rename is an evidence-format change, not a tidy-up.
struct BallStoreStats
{
  /// Candidates that reached `Accept`, i.e. samples the source could produce - NOT payloads.  A
  /// stereo estimate reaches `Accept` as soon as it arrives, so for stereo it is the message count;
  /// a motion-capture payload refused by the decoder never gets here, and that source reports its
  /// own `MocapStats::frames_received` beside this number in the same evidence line.
  std::uint64_t received{0};
  std::uint64_t accepted{0};                  ///< samples stored as the newest estimate
  std::uint64_t accepted_epoch_restart{0};    ///< subset of `accepted`: accepted as a new publisher epoch
  std::uint64_t rejected_nonfinite{0};        ///< refused: a point value was not finite
  std::uint64_t rejected_stamp_not_newer{0};  ///< refused: stamp not strictly newer (replay)
  std::uint64_t reads_without_value{0};       ///< Latest() or History() refused: no estimate existed
  std::int64_t  last_capture_stamp_us{0};     ///< capture stamp of the newest accepted estimate
  std::int64_t  last_accept_arrival_us{0};    ///< arrival instant of that same message
};

/// The stereo source: this provider is the seam's `stereo` implementation.  Everything a consumer
/// reads is unchanged; what it adds is that it declares the frame its samples are in.
class BallObservationProvider final : public BallSource
{
 public:
  /// The store's counter block under this class's historical name, so `provider->stats()` keeps
  /// the same field names and no caller or evidence line needs to change.
  using Stats = BallStoreStats;

  /// Creates the subscription when `config.configured` is true, and nothing when it is false.
  /// `node` must outlive the provider.
  BallObservationProvider(rclcpp::Node* node, const BallObservationConfig& config);
  ~BallObservationProvider();
  BallObservationProvider(const BallObservationProvider&) = delete;
  BallObservationProvider& operator=(const BallObservationProvider&) = delete;

  /// True once one estimate has been accepted and forever after: the stored estimate is never
  /// discarded, so this is the readiness signal a consumer gates engagement on.
  bool HasValue() const override;

  /// The newest valid estimate, or false with a stable reason identifier.  On false the caller has
  /// no ball position; on true the stored estimate is returned unchanged, however old it is.
  ///
  /// While no estimate has ever been accepted the reason identifies the last refused message
  /// (`ball_observation.nonfinite_point`, ...), or `ball_observation.no_estimate_yet` when none was
  /// received at all.  Once one has been accepted the stored estimate is returned and a later
  /// refusal can never make the read fail, so the reason of that refusal is only visible in Stats.
  bool Latest(BallObservation* out, std::string* reason) const override;

  /// The retained history, newest first, each entry aged against the node's ROS clock at THIS read.
  /// Refuses with the same reason identifiers as `Latest()` (and counts the refusing read the same
  /// way) while no estimate has been accepted.  A read never clears, reorders or re-ages the stored
  /// history: the ages belong to the read, the samples belong to the provider.
  bool History(BallObservationHistory* out, std::string* reason) const override;

  /// Forget every retained sample and go back to "no estimate", keeping the publisher's ordering
  /// state.  The next accepted sample must be NEWER than the newest stamp ever accepted, so an
  /// in-flight message from before the reset is refused and the episode's first estimate is the
  /// first message in order, not the first one to arrive.
  ///
  /// Called when a policy episode starts.  Training clears its history at every reset, so a sample
  /// captured before this engagement cannot be read as this episode's measurement: an episode that
  /// begins after a publisher stall must not open with a position the operator could see seconds
  /// ago.  `HasValue()` returns false until a message is accepted again, so the next engagement also
  /// needs a fresh estimate rather than this episode's leftovers.  The refusal of one in-flight
  /// message cannot block the engagement: the readiness fact is sampled before this call, and the
  /// next message is 5-50 ms away.
  void ResetHistory() override;

  Stats stats() const override;

  /// "stereo": these samples come from the head stereo estimator on the ball topic.
  const char* source_name() const override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace x2::d5
