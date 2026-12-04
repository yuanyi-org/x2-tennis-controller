#pragma once

// P0 frozen declarations for the simulation-only measured-state provider.
//
// This provider reads ONLY the read-only, coherent ground-truth snapshot published by the
// vendor-simulator shim (see shim/include/x2_diffusion_snapshot.h).  It is not a hardware
// provider: hardware selection is rejected by the integration layer, and no estimator is
// part of this seam.  The legacy ~20 Hz harness state file is NOT a D5 state source.
//
// The reader returns an owned, complete world snapshot.  It rejects stale, future, torn,
// duplicate, reset-crossing or model-mismatched packets and never substitutes zeros or a
// reference pose for missing values.

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "x2_rl_deploy_controller/diffusion_types.h"

namespace x2::d5 {

struct SimSnapshotReadConfig
{
  std::string snapshot_path;  ///< private bounded snapshot channel
  std::array<std::string, kBodyCount> expected_body_names{};  ///< frozen contract order
  bool require_expected_body_names{true};

  MonotonicTimeUs max_age_us{500000};       ///< 0.5 s source/observation age limit
  MonotonicTimeUs max_future_skew_us{0};    ///< 0 s future skew limit

  bool require_expected_model_identity{false};
  std::uint64_t expected_model_identity{0};

  bool require_expected_trial_generation{false};
  TrialGeneration expected_trial_generation{0};

  std::uint64_t last_sample_id{0};  ///< duplicate/sample check against the previous read
};

/// One coherent, owned world snapshot aligned with the frozen 20-body contract order.
struct SimWorldSnapshot
{
  WorldState state{};
  std::array<std::string, kBodyCount> body_names{};
  double sim_time_seconds{0.0};
  std::uint64_t sim_step{0};
  MonotonicTimeUs capture_time_us{0};
  SampleId sample_id{0};
  TrialGeneration trial_generation{0};
  std::uint64_t model_identity{0};
  SourceFrame source_frame{0};  ///< stable simulator-world coordinate-frame tag, not sim_step/sample_id
};

/// Reader for the coherent simulator snapshot.  `ReadLatest` performs a bounded seqlock read
/// and returns the newest complete snapshot, or a specific error string that names the
/// rejection (torn read, staleness, future skew, duplicate sample, trial/model mismatch,
/// missing/mismatched body names, non-finite values).
class DiffusionSimSnapshotReader
{
 public:
  DiffusionSimSnapshotReader();
  ~DiffusionSimSnapshotReader();
  DiffusionSimSnapshotReader(DiffusionSimSnapshotReader&&) noexcept;
  DiffusionSimSnapshotReader& operator=(DiffusionSimSnapshotReader&&) noexcept;
  DiffusionSimSnapshotReader(const DiffusionSimSnapshotReader&) = delete;
  DiffusionSimSnapshotReader& operator=(const DiffusionSimSnapshotReader&) = delete;

  bool Open(const SimSnapshotReadConfig& config, std::string* error);
  /// Consuming read: returns the newest coherent snapshot and records its sample id, so a later
  /// consuming read must see a strictly newer one.
  bool ReadLatest(SimWorldSnapshot* snapshot, std::string* error);
  /// Non-consuming read for liveness and identity checks (lane start).  Every validation still
  /// runs, but a sample equal to the last consumed one is accepted and the consumed identity does
  /// not move.  A snapshot source publishes new samples at its own step rate, so demanding a new
  /// sample for a check that consumes nothing made lane start and warmup collide whenever the
  /// simulator did not step between the two reads.
  bool ReadLiveness(SimWorldSnapshot* snapshot, std::string* error);
  void Close();

 private:
  bool ReadInternal(SimWorldSnapshot* snapshot, std::string* error, bool consume);

 public:

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace x2::d5
