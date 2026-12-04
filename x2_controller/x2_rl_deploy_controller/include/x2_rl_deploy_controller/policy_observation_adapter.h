#pragma once

// Small, ROS-free observation-adapter boundary.  An adapter turns an owned sensor input into a
// tagged Observation.  It does not own a runner and does not choose command ownership.

#include <string>
#include <vector>

#include "x2_rl_deploy_controller/policy_runner.h"

struct ObservationAdapterInput
{
  std::vector<JointObservation> joints;
  std::vector<ImuObservation> imus;
  std::vector<double> values;
};

class PolicyObservationAdapter
{
 public:
  virtual ~PolicyObservationAdapter() = default;

  virtual const std::string& name() const = 0;

  /// Build one immutable tagged observation.  Implementations must preserve the supplied
  /// monotonic capture time and generation.  The manager refuses an output whose tag does not
  /// name this adapter or the requested generation.
  virtual bool BuildObservation(const ObservationAdapterInput& input, MonotonicTimeUs captured_us,
                                Generation generation, Observation* observation,
                                std::string* error) const = 0;
};
