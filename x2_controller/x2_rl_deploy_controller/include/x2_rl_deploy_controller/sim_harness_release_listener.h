#pragma once

// ROS-free simulation-harness release listener.  PolicyManager decides when an owner commits;
// this component applies the existing release predicate to that ownership event and invokes the
// injected one-shot writer.  It does not know how the control file is written.

#include <atomic>
#include <functional>

#include "x2_rl_deploy_controller/policy_manager.h"

struct SimHarnessReleaseListenerOptions
{
  bool sim_configured{false};
  bool observe_only{false};
  std::function<bool()> release;
};

class SimHarnessReleaseListener final
{
 public:
  explicit SimHarnessReleaseListener(SimHarnessReleaseListenerOptions options = {});

  /// Apply the live SimHarnessReleaseDue predicate to one manager ownership event.  Returns true
  /// when the one-shot release attempt was due.  A failed writer remains attempted, matching the
  /// existing SimReleaseHarness one-shot exchange semantics.
  bool OnOwnershipChange(const OwnershipChangeEvent& event);

  bool release_attempted() const { return release_attempted_.load(std::memory_order_acquire); }
  bool release_succeeded() const { return release_succeeded_.load(std::memory_order_acquire); }

 private:
  SimHarnessReleaseListenerOptions options_;
  std::atomic<bool> release_attempted_{false};
  std::atomic<bool> release_succeeded_{false};
};
