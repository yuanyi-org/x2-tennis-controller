#pragma once

// One seam for every ball estimate, whichever process produced it.  Stereo and motion capture
// differ in how a sample is produced and in which frame it arrives; they agree on everything a
// consumer sees, so a consumer takes this interface and never a concrete provider.
//
// The point of the seam is that the consumer needs no change of its own when a second source is
// added: `FillBallObservationTerm`, the engagement gate and the evidence line already work on the
// four methods below, and the seam keeps that call's arity unchanged (the host runtime's
// observation builder is at its allowlisted size and must not grow a line).
//
// WHY THE SAMPLE TYPES ARE DECLARED HERE AND NOT INCLUDED.  The value types a source hands out
// (`BallObservation`, `BallObservationHistory`, `BallStoreStats`) belong to the ball contract
// header, and that header cannot be included here: `BallObservationProvider` implements this
// interface, so the contract header includes this one, and including it back is a cycle.  A
// pointer, a reference and a by-value return that is only declared all need no complete type, so
// the seam header stays free of the contract.  A caller must include the contract header
// (`ball_observation_provider.h`) to read a sample's fields; a caller that only holds a
// `BallSource*` and forwards it does not.

#include <cstdint>
#include <string>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace x2::d5 {

struct BallObservation;
struct BallObservationHistory;
struct BallStoreStats;

/// The measured pose of the rigid body the motion-capture source tracks on the pelvis, in the
/// capture world frame.  It is the input of the warning-only frame self-check
/// (`mocap_frame_check.h`); the stereo source has no such measurement and never produces one.
///
/// The type lives on the seam, beside the method that returns it, so a source's header does not
/// have to include the stereo provider's contract header to name it.  `stamp_ns` is the source's
/// monotonic RECEIPT instant of the frame, not the payload's capture time: the runtime ages it
/// against its own `CLOCK_MONOTONIC` tick stamp, and the payload's clocks are in foreign epochs.
/// `orientation_wxyz` is normalized by the decoder.
struct RobotBodyPose
{
  bool valid{false};
  std::int64_t stamp_ns{0};
  Eigen::Vector3f position{Eigen::Vector3f::Zero()};              ///< metres, capture world
  Eigen::Quaternionf orientation_wxyz{Eigen::Quaternionf::Identity()};
};

/// The ball as the measuring device reported it, in the capture world frame, before the
/// conversion into the pelvis frame.  Logged so an offline reader does not have to invert a
/// transform it cannot see: with the robot body pose from the same frame, this gives the ball's
/// world position and velocity directly.
struct BallWorldPose
{
  bool           valid{false};
  std::int64_t   capture_stamp_ns{0};
  std::int64_t   receipt_us{0};
  long long      frame_id{-1};
  Eigen::Vector3f position{Eigen::Vector3f::Zero()};
};

class BallSource
{
 public:
  virtual ~BallSource() = default;

  /// True once one estimate has been accepted and forever after: the stored estimate is never
  /// discarded, so this is the readiness signal a consumer gates engagement on.
  virtual bool HasValue() const = 0;

  /// The newest valid estimate, or false with a stable reason identifier.  On false the caller has
  /// no ball position; on true the stored estimate is returned unchanged, however old it is.
  virtual bool Latest(BallObservation* out, std::string* reason) const = 0;

  /// The retained history, newest first, each entry aged at THIS read.  Refuses with the same
  /// reason identifiers as `Latest()` while no estimate has been accepted.
  virtual bool History(BallObservationHistory* out, std::string* reason) const = 0;

  /// Forget every retained sample and go back to "no estimate", keeping the ordering state so a
  /// later message is still judged against the newest stamp ever accepted.
  virtual void ResetHistory() = 0;

  /// Bounded counters for evidence logging, shared by every source so the evidence field names are
  /// one spelling whichever source produced the sample.
  virtual BallStoreStats stats() const = 0;

  /// The source's own counters, as one line of `name=value` fields, for the 1 Hz ball evidence
  /// events.  Empty by default, and a caller appends it only when it is not empty: a source with no
  /// extra counters of its own leaves the event exactly as it was.  This exists because a source can
  /// lose samples BEFORE the shared store sees them (a motion-capture payload that never decodes is
  /// not in `BallStoreStats` at all), and a silent loss must be visible rather than inferred.
  virtual std::string stats_detail() const { return {}; }

  /// Stable identifier for evidence and console lines: "stereo" or "mocap".
  virtual const char* source_name() const = 0;

  /// The newest measured pose of the rigid body the motion-capture source tracks on the pelvis,
  /// or false when this source has none.  The stereo source inherits the false default: it has no
  /// such measurement, and a consumer must not invent one.  A mocap source returns the pose from
  /// the last decoded frame with the same monotonic receipt stamp it already assigns, so the
  /// caller can age it against its own tick clock.  This is a WARNING-only input: no caller may
  /// change a mode, a latch or a command because of it.
  virtual bool LatestRobotBodyPose(RobotBodyPose* /*out*/) const { return false; }

  /// The newest accepted ball in the capture world frame, or false when the source has none.
  /// Default false: the stereo source reports in the camera frame and has no world measurement.
  virtual bool LatestBallWorld(BallWorldPose* /*out*/) const { return false; }
};

}  // namespace x2::d5
