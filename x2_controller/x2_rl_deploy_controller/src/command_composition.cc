#include "x2_rl_deploy_controller/command_composition.h"

#include <algorithm>
#include <cmath>
#include <utility>

const std::vector<std::string> kCommandDispatchGroupOrder = {"arm", "head", "leg", "waist"};

void ApplyJointLock(const std::map<std::string, double> &lock_angle,
                    std::map<std::string, double> *position,
                    std::map<std::string, double> *stiffness,
                    std::map<std::string, double> *damping)
{
  if (lock_angle.empty() || position == nullptr || stiffness == nullptr || damping == nullptr) return;
  for (const auto &[name, angle] : lock_angle) {
    // The position is written so the joint is owned by this composition and so the canonical
    // trace records the angle the operator locked; with zero stiffness the actuator ignores it.
    (*position)[name] = angle;
    (*stiffness)[name] = 0.0;
    if (damping->find(name) == damping->end()) (*damping)[name] = 0.0;
  }
}

void ApplyTorqueLimit(const std::map<std::string, double> &limit_nm,
                      const std::map<std::string, x2::JointSample> &measured,
                      std::map<std::string, double> *position,
                      const std::map<std::string, double> &stiffness,
                      const std::map<std::string, double> &damping)
{
  if (position == nullptr || limit_nm.empty()) return;
  for (auto &[name, target] : *position) {
    const auto limit_it = limit_nm.find(name);
    if (limit_it == limit_nm.end()) continue;
    const auto sample_it = measured.find(name);
    if (sample_it == measured.end()) continue;
    const auto stiffness_it = stiffness.find(name);
    if (stiffness_it == stiffness.end()) continue;
    // No position loop, so there is no torque to project.  The comparison also rejects NaN, so
    // `kp` is finite and positive below.
    const double kp = stiffness_it->second;
    if (!(kp > 0.0)) continue;
    const auto damping_it = damping.find(name);
    const double kd    = damping_it == damping.end() ? 0.0 : damping_it->second;
    const double limit = limit_it->second;
    const double q     = sample_it->second.position;
    const double qd    = sample_it->second.velocity;
    if (!std::isfinite(kd) || !std::isfinite(target) || !std::isfinite(q) || !std::isfinite(qd)) {
      continue;
    }
    // A ceiling is a magnitude: a negative or non-finite one is a broken table entry, and skipping
    // it keeps std::clamp's low <= high precondition satisfied inside this function.
    if (!(std::isfinite(limit) && limit >= 0.0)) continue;
    const double tau = kp * (target - q) - kd * qd;
    if (std::abs(tau) <= limit) continue;
    target = q + (std::clamp(tau, -limit, limit) + kd * qd) / kp;
  }
}

CommandComposition ComposeCommandGroups(
    const std::map<std::string, std::vector<std::string>> &group_names,
    const std::map<std::string, double> &position,
    const std::map<std::string, double> &stiffness,
    const std::map<std::string, double> &damping,
    const std::map<std::string, double> &last_published_position,
    const std::map<std::string, double> &last_published_stiffness,
    const std::map<std::string, double> &last_published_damping)
{
  CommandComposition composition;
  composition.groups.reserve(kCommandDispatchGroupOrder.size());

  // This loop is intentionally over the fixed dispatch table.  The source maps are only
  // lookups; neither their key order nor the map insertion order can change the stream.
  for (const std::string &group_name : kCommandDispatchGroupOrder) {
    ComposedGroupCommand group;
    group.name = group_name;

    const auto names_it = group_names.find(group_name);
    if (names_it == group_names.end()) {
      composition.groups.push_back(std::move(group));
      continue;
    }
    group.joints.reserve(names_it->second.size());
    for (const std::string &name : names_it->second) {
      const bool owned = position.count(name) != 0;
      if (!owned && last_published_position.count(name) == 0) continue;  // never commanded yet

      ComposedJointCommand command;
      command.name = name;
      command.position = owned ? position.at(name) : last_published_position.at(name);
      command.velocity = 0.0;
      command.effort = 0.0;
      command.stiffness = owned ? (stiffness.count(name) ? stiffness.at(name) : 0.0)
                                : (last_published_stiffness.count(name) ? last_published_stiffness.at(name) : 0.0);
      command.damping = owned ? (damping.count(name) ? damping.at(name) : 0.0)
                              : (last_published_damping.count(name) ? last_published_damping.at(name) : 0.0);
      group.joints.push_back(std::move(command));
    }
    composition.groups.push_back(std::move(group));
  }

  return composition;
}
