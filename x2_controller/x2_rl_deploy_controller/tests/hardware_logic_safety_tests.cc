// Hardware standing-release logic tests: the safety supervisor, the latch, the tilt and action
// watchdogs, the sensor groups and the hand-over gate.  No ROS, no robot.
//
// tests/hardware_logic_fixtures.h owns the fixtures, the helpers and the section declarations.

#include "hardware_logic_fixtures.h"

void TestSafetyLatch()
{
  // ---------------------------------------------------------------- safety / latch ------
  {
    SafetySupervisor safety;
    SafetySupervisor::Thresholds t;
    t.sensor_timeout_ms = 200;
    t.action_timeout_ms = 100;
    t.loop_gap_latch_ms = 100;
    t.joy_timeout_ms    = 1000;
    safety.SetThresholds(t);

    safety.MarkSensor("leg", 1000);
    CHECK(safety.CheckSensors(1100, true));   // 100 ms: fine
    CHECK(!safety.CheckSensors(1201, true));  // 201 ms: latched, returns false
    CHECK(safety.latched());
    CHECK(safety.reason() == "sensor_stale");
    // Idempotent: the first reason is preserved.
    safety.Latch("other", "detail");
    CHECK(safety.reason() == "sensor_stale");
    // No input clears it.
    safety.MarkSensor("leg", 5000);
    CHECK(safety.latched());
  }
  {
    // An unarmed sensor never times out (startup before first data).
    SafetySupervisor safety;
    SafetySupervisor::Thresholds t;
    safety.SetThresholds(t);
    CHECK(safety.CheckSensors(999999, true));
    safety.MarkSensor("arm", 1000);
    CHECK(safety.CheckSensors(1005, true));
  }
  {
    // Non-critical (upper-body) groups are report-only: staleness never latches.
    SafetySupervisor safety;
    SafetySupervisor::Thresholds t;
    t.sensor_timeout_ms = 500;
    t.non_critical_groups = {"arm"};
    safety.SetThresholds(t);
    safety.MarkSensor("arm", 1000);
    safety.MarkSensor("leg", 1400);
    CHECK(safety.CheckSensors(1500, true));  // both <= 500 ms: fine
    CHECK(safety.CheckSensors(1501, true));  // arm 501 ms: report-only, no latch
    CHECK(!safety.latched());
    // The stale non-critical group is reported with its age.
    const auto stale = safety.StaleNonCriticalGroups(1501);
    CHECK(stale.size() == 1);
    CHECK(stale[0].first == "arm" && stale[0].second == 501);
    // Worst critical age ignores the excluded arm group.
    CHECK(safety.WorstCriticalSensorAgeUs(1501) == 101000);
    // The supervisor still prints a throttled warning, and a CRITICAL timeout latches.
    CHECK(safety.CheckSensors(1902, true) == false);  // leg 502 ms: critical latch
    CHECK(safety.latched() && safety.reason() == "sensor_stale");
  }
  {
    // A critical group cannot be downgraded via thresholds: absence from the list
    // means balance-critical.
    SafetySupervisor safety;
    SafetySupervisor::Thresholds t;
    t.sensor_timeout_ms = 100;
    t.non_critical_sensor_timeout_ms = 500;
    t.non_critical_groups = {"arm"};  // only the arm is exempt
    safety.SetThresholds(t);
    safety.MarkSensor("arm", 1000);
    safety.MarkSensor("waist", 1000);
    // Arm stale (1001 ms) + waist refreshed: no latch (only non-critical stale).
    safety.MarkSensor("waist", 2000);  // refresh waist
    CHECK(safety.CheckSensors(2001, true));   // arm 1001 ms stale: non-critical, not latched
    CHECK(!safety.latched());
    CHECK(safety.WorstCriticalSensorAgeUs(2001) == 1000);  // waist age 1 ms
    // Waist staleness still latches even when the arm is also stale.
    CHECK(safety.CheckSensors(2101, true) == false);  // waist 101 ms stale: critical latch
    CHECK(safety.latched() && safety.reason() == "sensor_stale");
  }
  {
    // Per-class timeouts: 100 ms stops the robot for a balance-critical group, 500 ms only
    // reports for an upper-body group, and an unmonitored group does neither.
    SafetySupervisor safety;
    SafetySupervisor::Thresholds t;
    t.sensor_timeout_ms = 100;
    t.non_critical_sensor_timeout_ms = 500;
    t.non_critical_groups = {"arm", "chest_imu"};
    t.unmonitored_groups = {"head"};
    safety.SetThresholds(t);
    safety.MarkSensor("leg", 1000);
    safety.MarkSensor("waist", 1000);
    safety.MarkSensor("torso_imu", 1000);
    safety.MarkSensor("arm", 1000);
    safety.MarkSensor("chest_imu", 1000);
    safety.MarkSensor("head", 1000);

    // 99 ms: nothing is stale yet, including the checked critical groups.
    CHECK(safety.CheckSensors(1099, true));
    CHECK(!safety.latched());
    // A critical group latches at 101 ms with the 100 ms limit in the reason.
    CHECK(!safety.CheckSensors(1101, true));
    CHECK(safety.latched() && safety.reason() == "sensor_stale");
    CHECK(safety.detail().find("limit 100 ms") != std::string::npos);
  }
  {
    // A silent upper-body group never latches, and a silent head is not watched at all.
    SafetySupervisor safety;
    SafetySupervisor::Thresholds t;
    t.sensor_timeout_ms = 100;
    t.non_critical_sensor_timeout_ms = 500;
    t.non_critical_groups = {"arm", "chest_imu"};
    t.unmonitored_groups = {"head"};
    safety.SetThresholds(t);
    safety.MarkSensor("arm", 1000);
    safety.MarkSensor("chest_imu", 1000);
    safety.MarkSensor("head", 1000);

    // 499 ms of silence: not reported yet.  The checked critical group stays fresh.
    safety.MarkSensor("leg", 1000);
    CHECK(safety.StaleNonCriticalGroups(1499).empty());
    // 501 ms: arm and chest_imu are reported and nothing latches.  The checked critical group is
    // refreshed first, because a 101 ms leg silence now latches at the 100 ms limit.
    safety.MarkSensor("leg", 1501);
    const auto stale = safety.StaleNonCriticalGroups(1501);
    CHECK(stale.size() == 2);
    CHECK(safety.CheckSensors(1501, true));
    CHECK(!safety.latched());
    // Even 30 s of head silence is invisible: no latch, no report, and it is not a critical age.
    // Only the leg group is refreshed; the upper body and the head stay silent.
    safety.MarkSensor("leg", 30900);
    CHECK(safety.CheckSensors(31000, true));
    CHECK(!safety.latched());
    CHECK(safety.StaleNonCriticalGroups(31000).size() == 2);
    // The head age is still measurable for evidence, but excluded from the critical value.
    CHECK(safety.WorstSensorAgeUs(31000) == 30000000);
    CHECK(safety.WorstCriticalSensorAgeUs(31000) == 100000);
  }
  {
    // Group classification is set by thresholds only: absence from both lists means checked.
    SafetySupervisor safety;
    SafetySupervisor::Thresholds t;
    t.sensor_timeout_ms = 100;
    t.non_critical_sensor_timeout_ms = 500;
    t.non_critical_groups = {"arm"};
    safety.SetThresholds(t);
    safety.MarkSensor("chest_imu", 1000);
    safety.MarkSensor("leg", 1000);
    // chest_imu is not listed here, so it is critical and latches at the 100 ms limit.
    CHECK(!safety.CheckSensors(1101, true));
    CHECK(safety.latched());
  }
  {
    // Pelvis tilt (fall) watchdog: latches only in RL modes, only when sustained.
    SafetySupervisor safety;
    SafetySupervisor::Thresholds t;
    t.sensor_timeout_ms = 500;
    t.tilt_limit_deg    = 60.0;
    t.tilt_sustain_ms   = 500;
    safety.SetThresholds(t);

    // 1) Tilt inside the limit never latches (mark every cycle, like the 500 Hz loop).
    for (int i = 1; i <= 20; ++i) {
      safety.MarkTilt(30.0, 1000 + i * 100);
      CHECK(safety.CheckTilt(1000 + i * 100, true));
    }
    CHECK(!safety.latched());

    // 2) 499 ms above the limit: no latch; at 500 ms: latch with reason tilt_exceeded.
    safety.MarkTilt(75.0, 2000);
    CHECK(safety.CheckTilt(2000, true));   // first sight above: fall timer starts
    for (long long t = 2100; t < 2500; t += 100) {
      safety.MarkTilt(75.0, t);
      CHECK(safety.CheckTilt(t, true));
    }
    CHECK(!safety.latched());
    safety.MarkTilt(75.0, 2500);
    CHECK(safety.CheckTilt(2500, true) == false);  // 500 ms sustained -> latch
    CHECK(safety.latched() && safety.reason() == "tilt_exceeded");
  }
  {
    // Tilt back inside the limit resets the fall timer.
    SafetySupervisor safety;
    SafetySupervisor::Thresholds t;
    t.sensor_timeout_ms = 500;
    t.tilt_limit_deg    = 60.0;
    t.tilt_sustain_ms   = 500;
    safety.SetThresholds(t);
    safety.MarkTilt(80.0, 1000);
    CHECK(safety.CheckTilt(1000, true));   // timer starts
    for (long long t = 1100; t < 1500; t += 100) {
      safety.MarkTilt(80.0, t);
      CHECK(safety.CheckTilt(t, true));
    }
    safety.MarkTilt(10.0, 1500);           // back upright: timer resets
    CHECK(safety.CheckTilt(1500, true));
    safety.MarkTilt(80.0, 1600);           // above again: timer restarts
    CHECK(safety.CheckTilt(1600, true));
    for (long long t = 1700; t < 2100; t += 100) {
      safety.MarkTilt(80.0, t);
      CHECK(safety.CheckTilt(t, true));
    }
    CHECK(!safety.latched());
    safety.MarkTilt(80.0, 2100);
    CHECK(safety.CheckTilt(2100, true) == false);  // 500 ms since restart: latch
    CHECK(safety.latched() && safety.reason() == "tilt_exceeded");
  }
  {
    // Stale tilt samples reset the timer (fail-open: dead IMU is the sensor
    // watchdog's job, not the tilt watchdog's).
    SafetySupervisor safety;
    SafetySupervisor::Thresholds t;
    t.sensor_timeout_ms = 500;
    t.tilt_limit_deg    = 60.0;
    t.tilt_sustain_ms   = 500;
    safety.SetThresholds(t);
    safety.MarkTilt(80.0, 1000);
    CHECK(safety.CheckTilt(1300, true));   // 300 ms above
    // No MarkTilt for 600 ms (> sensor_timeout_ms 500): timer resets even though
    // the last marked tilt is still 80 deg.
    CHECK(safety.CheckTilt(1900, true));
    CHECK(!safety.latched());
    CHECK(safety.CheckTilt(2500, true));   // still stale, still no latch
    CHECK(!safety.latched());
  }
  {
    // JD/OBSERVE modes never latch, and entering RL with the pelvis already
    // tilted starts the timer from RL entry.
    SafetySupervisor safety;
    SafetySupervisor::Thresholds t;
    t.sensor_timeout_ms = 500;
    t.tilt_limit_deg    = 60.0;
    t.tilt_sustain_ms   = 500;
    safety.SetThresholds(t);
    safety.MarkTilt(85.0, 1000);
    for (int i = 1; i <= 10; ++i) {
      safety.MarkTilt(85.0, 1000 + i * 500);
      CHECK(safety.CheckTilt(1000 + i * 500, false));  // JD/OBSERVE: never latches
    }
    CHECK(!safety.latched());
    // Switch to RL: the pelvis is already tilted, timer starts at RL entry.
    safety.MarkTilt(85.0, 6000);
    CHECK(safety.CheckTilt(6000, true));   // RL entry: fall timer starts
    for (long long t = 6100; t < 6500; t += 100) {
      safety.MarkTilt(85.0, t);
      CHECK(safety.CheckTilt(t, true));
    }
    CHECK(!safety.latched());
    safety.MarkTilt(85.0, 6500);
    CHECK(safety.CheckTilt(6500, true) == false);
    CHECK(safety.latched() && safety.reason() == "tilt_exceeded");
  }
  {
    // Default thresholds are 60 deg / 500 ms (sensor_timeout_ms default 200).
    SafetySupervisor safety;
    SafetySupervisor::Thresholds t;
    safety.SetThresholds(t);
    safety.MarkTilt(60.0, 1000);           // exactly at the limit: not above
    CHECK(safety.CheckTilt(1000, true));
    safety.MarkTilt(60.5, 1100);           // above by a hair: timer starts
    CHECK(safety.CheckTilt(1100, true));
    for (long long t = 1200; t < 1600; t += 100) {
      safety.MarkTilt(60.5, t);
      CHECK(safety.CheckTilt(t, true));
    }
    CHECK(!safety.latched());
    safety.MarkTilt(60.5, 1600);
    CHECK(safety.CheckTilt(1600, true) == false);  // 500 ms sustained: latch
    CHECK(safety.latched() && safety.reason() == "tilt_exceeded");
  }
  {
    // tilt() reports the last marked value; non-finite input is ignored.
    SafetySupervisor safety;
    CHECK(safety.tilt() < 0.0);            // -1 when never marked
    safety.MarkTilt(42.5, 1000);
    CHECK(std::abs(safety.tilt() - 42.5) < 1e-9);
    safety.MarkTilt(std::nan(""), 2000);   // non-finite: skipped
    CHECK(std::abs(safety.tilt() - 42.5) < 1e-9);
  }
  {
    // Action watchdog only bites in RL.
    SafetySupervisor safety;
    SafetySupervisor::Thresholds t;
    t.action_timeout_ms = 100;
    safety.SetThresholds(t);
    safety.MarkAction(1000);
    CHECK(safety.CheckAction(1500, false));
    CHECK(!safety.latched());
    CHECK(safety.CheckAction(1101, true) == false);
    CHECK(safety.latched() && safety.reason() == "action_stale");
  }
  {
    // RL active with no action ever accepted latches immediately.
    SafetySupervisor safety;
    SafetySupervisor::Thresholds t;
    safety.SetThresholds(t);
    CHECK(!safety.CheckAction(1000, true));
    CHECK(safety.reason() == "action_stale");
  }
  {
    // Loop gap: a single >100 ms gap latches.
    SafetySupervisor safety;
    SafetySupervisor::Thresholds t;
    t.loop_gap_latch_ms = 100;
    safety.SetThresholds(t);
    CHECK(safety.CheckLoopGap(0, true));
    CHECK(safety.CheckLoopGap(2, true));
    CHECK(safety.CheckLoopGap(4, true));
    CHECK(!safety.CheckLoopGap(105, true));  // 101 ms gap
    CHECK(safety.reason() == "loop_gap");
  }
  {
    // Disabled watchdogs: DAMPING, LATCHED_DAMPING and OBSERVE_ONLY command nothing, so the
    // sensor, loop-gap and joy watchdogs neither latch nor keep a debt for later.  The first
    // enabled check decides on the ages as they are then.
    SafetySupervisor safety;
    SafetySupervisor::Thresholds t;
    t.sensor_timeout_ms  = 100;
    t.loop_gap_latch_ms  = 100;
    t.joy_timeout_ms     = 1000;
    safety.SetThresholds(t);
    safety.MarkSensor("leg", 1000);
    safety.MarkJoy(100);
    CHECK(safety.CheckSensors(1201, false));   // 201 ms stale while nothing is commanded
    CHECK(safety.CheckLoopGap(500, false));    // 298 ms scheduling gap while limp
    CHECK(safety.CheckJoy(5000, false));
    CHECK(!safety.latched());
    // Enabled: the same stale sample latches at once, so the gate loses no protection.
    CHECK(!safety.CheckSensors(1202, true));
    CHECK(safety.reason() == "sensor_stale");
  }
  {
    // A gap measured while disabled is discarded, not carried into the first enabled call.
    SafetySupervisor safety;
    SafetySupervisor::Thresholds t;
    t.loop_gap_latch_ms = 100;
    safety.SetThresholds(t);
    CHECK(safety.CheckLoopGap(0, false));
    CHECK(safety.CheckLoopGap(400, false));    // a 400 ms freeze in the start state
    CHECK(safety.CheckLoopGap(402, true));     // first enabled iteration: its own gap is 2 ms
    CHECK(!safety.latched());
    CHECK(!safety.CheckLoopGap(505, true));    // a real gap in a command mode still latches
    CHECK(safety.reason() == "loop_gap");
  }
  {
    // Joy timeout only in PS5 mode.
    SafetySupervisor safety;
    SafetySupervisor::Thresholds t;
    t.joy_timeout_ms = 1000;
    safety.SetThresholds(t);
    safety.MarkJoy(100);
    CHECK(safety.CheckJoy(2000, false));
    CHECK(!safety.latched());
    CHECK(safety.CheckJoy(1200, true) == false);
    CHECK(safety.reason() == "joy_timeout");
  }
}

void TestHardwareStateHandoverGate()
{
  {
    // The generated r<id> token uses the same byte rules as the VAE member picker.
    // Display names are not keyboard input, so names containing 0/1 remain selectable.
    std::string buffer;
    const std::string typed = VaeMemberRid(0);
    for (char key : typed) {
      if (ClassifyGuidanceReferenceMenuByte(buffer, key) == VaeMenuAction::APPEND) buffer.push_back(key);
    }
    CHECK(buffer == typed);
    CHECK(ClassifyGuidanceReferenceMenuByte(buffer, '\n') == VaeMenuAction::COMMIT);
    CHECK(ClassifyGuidanceReferenceMenuByte(std::string(), '\r') == VaeMenuAction::CANCEL);
    CHECK(ClassifyGuidanceReferenceMenuByte(buffer, '0') == VaeMenuAction::STOP);
    CHECK(ClassifyGuidanceReferenceMenuByte(buffer, '1') == VaeMenuAction::STOP);
    CHECK(ClassifyGuidanceReferenceMenuByte(buffer, '?') == VaeMenuAction::REPRINT);
    CHECK(ClassifyGuidanceReferenceMenuByte(buffer, static_cast<char>(0x7f)) == VaeMenuAction::BACKSPACE);
    CHECK(ClassifyGuidanceReferenceMenuByte(buffer, static_cast<char>(0x1b)) == VaeMenuAction::IGNORE);
    CHECK(ClassifyGuidanceReferenceMenuByte(buffer, '3') == VaeMenuAction::APPEND);
  }
  {
    // Commit resolves generated picker tokens, not display names containing reserved stop keys.
    const std::vector<std::string> ids{"vgk000", "vgk001"};
    int index = -1;
    std::string error;
    CHECK(ParseVaeMemberRid(VaeMemberRid(0), static_cast<int>(ids.size()), &index, &error) && index == 0);
    CHECK(ParseVaeMemberRid(VaeMemberRid(1), static_cast<int>(ids.size()), &index, &error) && index == 1);
    CHECK(!ParseVaeMemberRid(VaeMemberRid(2), static_cast<int>(ids.size()), &index, &error));
    CHECK(!ParseVaeMemberRid("vgk001", static_cast<int>(ids.size()), &index, &error));
    CHECK(!ParseVaeMemberRid("", static_cast<int>(ids.size()), &index, &error));
    CHECK(!ParseVaeMemberRid(VaeMemberRid(0), 0, &index, &error));
  }
  {
    // Guided handover: the standing policy takes the command path once, from a guided plan-family
    // owner (diffusion or flow), without a velocity gate and never from a latched stop.  Both D5
    // families share the guided reference timeline, so both run out of clip; a gate that named only
    // the diffusion owner left a flow engagement serving its last plan and then latching
    // `action_stale`.
    const int diffusion = 4, flow = 5, standing = 0, tracking = 1, vendor = 2, vae = 3;
    CHECK(GuidanceHandoverDue(false, true, diffusion, true, false));
    CHECK(GuidanceHandoverDue(false, true, flow, true, false));
    CHECK(!GuidanceHandoverDue(false, true, diffusion, false, false));
    CHECK(!GuidanceHandoverDue(false, true, flow, false, false));
    CHECK(!GuidanceHandoverDue(false, true, diffusion, true, true));
    CHECK(!GuidanceHandoverDue(false, true, flow, true, true));
    CHECK(!GuidanceHandoverDue(true, true, diffusion, true, false));
    CHECK(!GuidanceHandoverDue(true, true, flow, true, false));
    CHECK(!GuidanceHandoverDue(false, false, diffusion, true, false));
    CHECK(!GuidanceHandoverDue(false, false, flow, true, false));
    // The trigger is either the clip endpoint or the posture rescue, and the rescue is what makes
    // the handover happen EARLY.  A robot past the limit is switched at once, because holding the
    // final reference row cannot reduce the tilt.  180 is the code default and disables the
    // rescue, so a configuration that never set the key keeps the endpoint-only handover; an
    // unmeasured tilt (-1) never rescues, and it cannot block the endpoint either.
    CHECK(!PostureRescueDue(10.0, 180.0));
    CHECK(!PostureRescueDue(89.0, 180.0));
    CHECK(!PostureRescueDue(179.0, 180.0));
    CHECK(!PostureRescueDue(44.9, 45.0));
    CHECK(!PostureRescueDue(45.0, 45.0));          // exactly at the limit is still allowed
    CHECK(PostureRescueDue(45.1, 45.0));
    CHECK(PostureRescueDue(65.0, 45.0));
    CHECK(PostureRescueDue(90.0, 45.0));           // MEASURED 2026-10-22 endpoint tilt
    CHECK(PostureRescueDue(117.2, 45.0));
    CHECK(!PostureRescueDue(-1.0, 45.0));          // no sample yet: never rescue blind
    CHECK(PostureRescueDue(90.0, 0.0));            // 0 is a real, very tight limit
    CHECK(!PostureRescueDue(0.0, 0.0));
    CHECK(!GuidanceHandoverDue(false, true, standing, true, false));
    CHECK(!GuidanceHandoverDue(false, true, tracking, true, false));
    CHECK(!GuidanceHandoverDue(false, true, vendor, true, false));
    CHECK(!GuidanceHandoverDue(false, true, vae, true, false));
    // A rescue trigger alone reaches the handover only through a plan-family owner: the flow and
    // diffusion owners are the only policies that hold the guided command path.
    CHECK(GuidanceHandoverDue(false, true, diffusion, PostureRescueDue(90.0, 45.0), false));
    CHECK(GuidanceHandoverDue(false, true, flow, PostureRescueDue(90.0, 45.0), false));
    CHECK(!GuidanceHandoverDue(true, true, diffusion, PostureRescueDue(90.0, 45.0), false));
  }

  {
    // D5 measured-state declaration and launch-mode agreement.  These rules are shared by the
    // policy resolver, the loader gate, the runtime adoption and the launch-mode preflight, so a
    // simulation snapshot can never authorise a hardware launch and a hardware declaration can
    // never run as a simulation launch.
    CHECK(ClassifyDiffusionStateSource(true, false) == DiffusionStateSource::SIMULATION);
    CHECK(ClassifyDiffusionStateSource(false, true) == DiffusionStateSource::HARDWARE);
    CHECK(ClassifyDiffusionStateSource(true, true) == DiffusionStateSource::CONFLICT);
    CHECK(ClassifyDiffusionStateSource(false, false) == DiffusionStateSource::NONE);

    CHECK(DiffusionStateDeclarationRefusal(DiffusionStateSource::SIMULATION, false).empty());
    CHECK(DiffusionStateDeclarationRefusal(DiffusionStateSource::HARDWARE, true).empty());
    CHECK(!DiffusionStateDeclarationRefusal(DiffusionStateSource::HARDWARE, false).empty());
    CHECK(!DiffusionStateDeclarationRefusal(DiffusionStateSource::NONE, false).empty());
    CHECK(!DiffusionStateDeclarationRefusal(DiffusionStateSource::CONFLICT, true).empty());

    // Launch mode 0 is --hardware, mode 1 is --simulation.
    CHECK(DiffusionLaunchModeRefusal(0, DiffusionStateSource::HARDWARE).empty());
    CHECK(DiffusionLaunchModeRefusal(1, DiffusionStateSource::SIMULATION).empty());
    // The simulated-plant + measured-state rehearsal needs an explicit opt-in, and the opt-in
    // never lets a simulation snapshot authorise a hardware launch.
    CHECK(!DiffusionLaunchModeRefusal(1, DiffusionStateSource::HARDWARE, false).empty());
    CHECK(DiffusionLaunchModeRefusal(1, DiffusionStateSource::HARDWARE, true).empty());
    CHECK(DiffusionLaunchModeRefusal(0, DiffusionStateSource::HARDWARE, true).empty());
    CHECK(!DiffusionLaunchModeRefusal(0, DiffusionStateSource::SIMULATION, true).empty());
    CHECK(!DiffusionLaunchModeRefusal(0, DiffusionStateSource::SIMULATION).empty());
    CHECK(!DiffusionLaunchModeRefusal(1, DiffusionStateSource::HARDWARE).empty());
    CHECK(DiffusionLaunchModeRefusal(0, DiffusionStateSource::NONE).empty());

    // The refusals name the requirement, so an operator can act on the message.
    CHECK(DiffusionLaunchModeRefusal(0, DiffusionStateSource::SIMULATION).find("hardware.root_state") !=
          std::string::npos);
    CHECK(DiffusionStateDeclarationRefusal(DiffusionStateSource::NONE, false).find("hardware.root_state") !=
          std::string::npos);
  }

  {
    // D5 flow family: the sampler-independent engagement options that place reference-clip content
    // in the window are refused for a flow (Euler x0) bundle, and the three absent-row starts that
    // pack measured rows stay available.  This one rule serves the selection resolver and the
    // lane's guidance selection; each refusal names its reason, so an operator can act on it.
    const FlowEngagementOptions allowed;
    CHECK(FlowEngagementRefusal(/*flow_sampler=*/false, FlowEngagementOptions{true, true, true, true}).empty());
    CHECK(FlowEngagementRefusal(/*flow_sampler=*/true, allowed).empty());

    // (1) a selected guided reference is NOT refused.  The guided engagement is a request overlay:
    // it fixes complete future state rows and both samplers restore them after every update, so it
    // is not a sampler variant and the one flow grid serves it.  Commit c8d2976 removed this
    // refusal; the three reference-driven HISTORY options below stay refused.
    FlowEngagementOptions guided;
    guided.guidance_selected = true;
    CHECK(FlowEngagementRefusal(/*flow_sampler=*/true, guided).empty());

    // (2) history_init: reference_pairs.
    FlowEngagementOptions reference_pairs;
    reference_pairs.reference_pairs_start = true;
    const std::string pairs_refusal = FlowEngagementRefusal(/*flow_sampler=*/true, reference_pairs);
    CHECK(!pairs_refusal.empty());
    CHECK(pairs_refusal.find("reference_pairs") != std::string::npos);

    // (3) history_init: encode_reference (the injected reference history).
    FlowEngagementOptions injected;
    injected.history_injection = true;
    const std::string injection_refusal = FlowEngagementRefusal(/*flow_sampler=*/true, injected);
    CHECK(!injection_refusal.empty());
    CHECK(injection_refusal.find("encode_reference") != std::string::npos);

    // (4) current_state_source: reference.
    FlowEngagementOptions reference_current_row;
    reference_current_row.current_state_from_reference = true;
    const std::string current_refusal =
        FlowEngagementRefusal(/*flow_sampler=*/true, reference_current_row);
    CHECK(!current_refusal.empty());
    CHECK(current_refusal.find("current_state_source") != std::string::npos);

    // Each option is refused on its own: one option removed from the rule cannot be hidden by
    // another option that happens to be set as well.
    CHECK(!FlowEngagementRefusal(/*flow_sampler=*/true,
                                 FlowEngagementOptions{false, false, true, false}).empty());
    CHECK(!FlowEngagementRefusal(/*flow_sampler=*/true,
                                 FlowEngagementOptions{false, false, false, true}).empty());
    // A DDIM bundle keeps every one of the four options: the refusal is flow-only.
    CHECK(FlowEngagementRefusal(/*flow_sampler=*/false, guided).empty());
    CHECK(FlowEngagementRefusal(/*flow_sampler=*/false, reference_pairs).empty());
    CHECK(FlowEngagementRefusal(/*flow_sampler=*/false, injected).empty());
    CHECK(FlowEngagementRefusal(/*flow_sampler=*/false, reference_current_row).empty());
  }

  {
    // hardware.diffusion lane settings: parsing, defaults, and the fail-closed rules.  The
    // declaration is what allows a hardware D5 launch; the block carries the lane and worker
    // settings, and it is inert unless the selected policy is a diffusion_tracking bundle.
    const std::string cfg_dir = "/tmp/x2_hw_diffusion_cfg";
    ::mkdir(cfg_dir.c_str(), 0755);
    { std::ofstream f(cfg_dir + "/model.onnx", std::ios::trunc); f << "x"; }
    const std::string path = cfg_dir + "/cfg.yaml";
    {
      std::ofstream f(path, std::ios::trunc);
      f << "robot: {firmware: f}\n"
           "policy: {adapter: velocity, path: model.onnx}\n"
           "debug: true\n"
           "hardware:\n"
           "  root_state: {topic: /x2_root_state/odometry, require_ready: true}\n"
           "  diffusion:\n"
           "    history_init: zero_fill\n"
           "    segment_id: d5_hardware\n"
           "    execution_provider: cpu\n"
           "    planner_ready_timeout_ms: 60000\n"
           "    denoise_delay_ms: 60\n";
    }
    HardwareConfigLoad load;
    CHECK(LoadHardwareConfig(path, &load));
    CHECK(load.errors.empty());
    CHECK(load.config.root_state.configured);
    CHECK(load.config.diffusion.configured);
    CHECK(load.config.diffusion.zero_fill_history);
    CHECK(load.config.diffusion.history_init == "zero_fill");
    CHECK(load.config.diffusion.segment_id == "d5_hardware");
    CHECK(load.config.diffusion.execution_provider.name == "cpu");
    CHECK(load.config.diffusion.planner_ready_timeout_ms == 60000);
    // The debug switch and the emulated denoiser latency are run parameters of this file: the file
    // declares both, so the controller sets the switch itself and passes the latency to the worker.
    CHECK(load.config.debug_declared);
    CHECK(load.config.debug);
    CHECK(load.config.diffusion.denoise_delay_ms == 60);

    // The declaration of this config is the hardware one, and the launch-mode rules accept the
    // hardware mode and refuse the simulation mode.
    const DiffusionStateSource source = ClassifyDiffusionStateSource(false, load.config.root_state.configured);
    CHECK(source == DiffusionStateSource::HARDWARE);
    CHECK(DiffusionLaunchModeRefusal(0, source).empty());
    CHECK(!DiffusionLaunchModeRefusal(1, source).empty());
    CHECK(DiffusionStateDeclarationRefusal(source, load.config.diffusion.configured).empty());

    // A hardware D5 lane that would drive the robot from the reference VAE before its first
    // planned action is refused: the standing policy must keep command ownership.
    const std::string reference_pairs = cfg_dir + "/reference_pairs.yaml";
    {
      std::ofstream f(reference_pairs, std::ios::trunc);
      f << "robot: {firmware: f}\n"
           "policy: {adapter: velocity, path: model.onnx}\n"
           "hardware:\n"
           "  root_state: {topic: /x2_root_state/odometry}\n"
           "  diffusion: {history_init: reference_pairs}\n";
    }
    HardwareConfigLoad rload;
    CHECK(!LoadHardwareConfig(reference_pairs, &rload));
    bool history_error = false;
    for (const auto &e : rload.errors) history_error |= (e.find("history_init") != std::string::npos);
    CHECK(history_error);
    // A file that names neither `debug` nor `denoise_delay_ms` keeps the environment in charge.
    CHECK(!rload.config.debug_declared);
    CHECK(rload.config.diffusion.denoise_delay_ms == -1);

    // An unknown key is refused instead of silently ignored: a misspelt worker setting would
    // otherwise leave the lane on a default path while the operator believes it is configured.
    const std::string unknown = cfg_dir + "/unknown.yaml";
    {
      std::ofstream f(unknown, std::ios::trunc);
      f << "robot: {firmware: f}\n"
           "policy: {adapter: velocity, path: model.onnx}\n"
           "hardware: {diffusion: {worker: worker.bin}}\n";
    }
    HardwareConfigLoad uload;
    CHECK(!LoadHardwareConfig(unknown, &uload));
    bool unknown_error = false;
    for (const auto &e : uload.errors) unknown_error |= (e.find("unknown field") != std::string::npos);
    CHECK(unknown_error);

    // A default robot configuration (no hardware block, no sim.diffusion) declares no
    // measured-state source at all: nothing is configured, and the family is refused.
    const std::string defaults_path = cfg_dir + "/defaults.yaml";
    {
      std::ofstream f(defaults_path, std::ios::trunc);
      f << "robot: {firmware: f}\n"
           "policy: {adapter: velocity, path: model.onnx}\n";
    }
    HardwareConfigLoad defaults;
    CHECK(LoadHardwareConfig(defaults_path, &defaults));
    CHECK(defaults.errors.empty());
    CHECK(!defaults.config.root_state.configured);
    CHECK(!defaults.config.diffusion.configured);
    CHECK(defaults.config.diffusion.zero_fill_history);  // documented default of the hardware lane
    CHECK(defaults.config.root_state.require_ready);
    CHECK(ClassifyDiffusionStateSource(false, defaults.config.root_state.configured) ==
          DiffusionStateSource::NONE);
    CHECK(!DiffusionStateDeclarationRefusal(DiffusionStateSource::NONE,
                                            defaults.config.diffusion.configured).empty());
    // The launch-mode rule answers a different question: it only reconciles a usable declaration
    // with the requested mode, so it has nothing to refuse for an undeclared source.
    CHECK(DiffusionLaunchModeRefusal(0, DiffusionStateSource::NONE).empty());

    // Plan chaining (`history_init: plan_chain`) and the three new D5 keys.  `plan_chain` is a
    // start mode of its own: it sets `zero_fill_history` and `plan_chaining` and leaves
    // `noise_fill_history`, `noise_fill_absent` and `history_injection` clear.  Each new key parses
    // in both the simulation block and the hardware block; the refusals use the hardware block,
    // whose config is the shorter one.
    const std::string sim_body_names =
        "    expected_bodies: [pelvis, left_hip_roll_link, left_knee_link, left_ankle_roll_link, "
        "right_hip_roll_link, right_knee_link, right_ankle_roll_link, torso_link, "
        "left_shoulder_roll_link, left_elbow_link, left_wrist_yaw_link, left_wrist_pitch_link, "
        "left_wrist_roll_link, right_shoulder_roll_link, right_elbow_link, right_wrist_yaw_link, "
        "right_wrist_pitch_link, right_wrist_roll_link, head_yaw_link, head_pitch_link]\n";
    const std::string sim_chain = cfg_dir + "/sim_plan_chain.yaml";
    {
      std::ofstream f(sim_chain, std::ios::trunc);
      f << "robot: {firmware: f}\n"
           "policy: {adapter: velocity, path: model.onnx}\n"
           "sim:\n"
           "  diffusion:\n"
           "    snapshot: snap.bin\n"
           "    history_init: plan_chain\n"
           "    clamp_ratio: 0.75\n"
           "    plan_frame_origin: per_plan\n"
           "    cycle_trace_records: 25\n"
        << sim_body_names;
    }
    HardwareConfigLoad sim_chain_load;
    CHECK(LoadHardwareConfig(sim_chain, &sim_chain_load));
    CHECK(sim_chain_load.errors.empty());
    CHECK(sim_chain_load.config.sim.diffusion.history_init == "plan_chain");
    CHECK(sim_chain_load.config.sim.diffusion.plan_chaining);
    CHECK(sim_chain_load.config.sim.diffusion.zero_fill_history);
    CHECK(!sim_chain_load.config.sim.diffusion.noise_fill_history);
    CHECK(!sim_chain_load.config.sim.diffusion.noise_fill_absent);
    CHECK(!sim_chain_load.config.sim.diffusion.history_injection);
    CHECK_NEAR(sim_chain_load.config.sim.diffusion.clamp_ratio, 0.75, 1e-12);
    CHECK(!sim_chain_load.config.sim.diffusion.plan_frame_frozen);  // per_plan
    CHECK(sim_chain_load.config.sim.diffusion.plan_frame_origin_specified);
    CHECK(sim_chain_load.config.sim.diffusion.cycle_trace_records == 25);

    // The three new keys default when a file omits them.
    const std::string sim_chain_defaults = cfg_dir + "/sim_plan_chain_defaults.yaml";
    {
      std::ofstream f(sim_chain_defaults, std::ios::trunc);
      f << "robot: {firmware: f}\n"
           "policy: {adapter: velocity, path: model.onnx}\n"
           "sim:\n"
           "  diffusion:\n"
           "    snapshot: snap.bin\n"
           "    history_init: plan_chain\n"
        << sim_body_names;
    }
    HardwareConfigLoad sim_defaults_load;
    CHECK(LoadHardwareConfig(sim_chain_defaults, &sim_defaults_load));
    CHECK(sim_defaults_load.errors.empty());
    CHECK(sim_defaults_load.config.sim.diffusion.plan_chaining);
    CHECK(sim_defaults_load.config.sim.diffusion.zero_fill_history);
    CHECK_NEAR(sim_defaults_load.config.sim.diffusion.clamp_ratio, 0.9, 1e-12);
    CHECK(sim_defaults_load.config.sim.diffusion.plan_frame_frozen);  // frozen is the default
    CHECK(!sim_defaults_load.config.sim.diffusion.plan_frame_origin_specified);
    CHECK(sim_defaults_load.config.sim.diffusion.cycle_trace_records == 512);

    // The hardware block accepts the same value and keys and uses the same defaults.
    auto write_hw_diffusion = [&](const std::string &name, const std::string &extra) {
      const std::string path = cfg_dir + "/" + name;
      std::ofstream f(path, std::ios::trunc);
      f << "robot: {firmware: f}\n"
           "policy: {adapter: velocity, path: model.onnx}\n"
           "hardware:\n"
           "  root_state: {topic: /x2_root_state/odometry}\n"
           "  diffusion:\n"
           "    history_init: plan_chain\n"
        << extra;
      return path;
    };
    const std::string hw_chain = write_hw_diffusion(
        "hw_plan_chain.yaml",
        "    clamp_ratio: 0.5\n    plan_frame_origin: per_plan\n    cycle_trace_records: 20\n");
    HardwareConfigLoad hw_chain_load;
    CHECK(LoadHardwareConfig(hw_chain, &hw_chain_load));
    CHECK(hw_chain_load.errors.empty());
    CHECK(hw_chain_load.config.diffusion.history_init == "plan_chain");
    CHECK(hw_chain_load.config.diffusion.plan_chaining);
    CHECK(hw_chain_load.config.diffusion.zero_fill_history);
    CHECK(!hw_chain_load.config.diffusion.noise_fill_history);
    CHECK(!hw_chain_load.config.diffusion.noise_fill_absent);
    CHECK(!hw_chain_load.config.diffusion.history_injection);
    CHECK_NEAR(hw_chain_load.config.diffusion.clamp_ratio, 0.5, 1e-12);
    CHECK(!hw_chain_load.config.diffusion.plan_frame_frozen);
    CHECK(hw_chain_load.config.diffusion.plan_frame_origin_specified);
    CHECK(hw_chain_load.config.diffusion.cycle_trace_records == 20);

    // The three forms of the key: absent, an explicit `frozen`, and `per_plan`.  The flag records
    // whether the file named the key, so an explicit `frozen` freezes the frame without plan
    // chaining while an absent key keeps the pre-key behaviour.
    HardwareConfigLoad hw_origin_absent_load;
    CHECK(LoadHardwareConfig(write_hw_diffusion("hw_origin_absent.yaml", ""),
                             &hw_origin_absent_load));
    CHECK(hw_origin_absent_load.errors.empty());
    CHECK(hw_origin_absent_load.config.diffusion.plan_frame_frozen);  // frozen is the default
    CHECK(!hw_origin_absent_load.config.diffusion.plan_frame_origin_specified);
    HardwareConfigLoad hw_origin_frozen_load;
    CHECK(LoadHardwareConfig(
        write_hw_diffusion("hw_origin_frozen.yaml", "    plan_frame_origin: frozen\n"),
        &hw_origin_frozen_load));
    CHECK(hw_origin_frozen_load.errors.empty());
    CHECK(hw_origin_frozen_load.config.diffusion.plan_frame_frozen);
    CHECK(hw_origin_frozen_load.config.diffusion.plan_frame_origin_specified);

    // A bad value is refused with a message that names the key and the range.
    auto refusal_message_has = [](const HardwareConfigLoad &load, const std::string &key,
                                  const std::string &detail) {
      for (const auto &e : load.errors) {
        if (e.find(key) != std::string::npos && e.find(detail) != std::string::npos) return true;
      }
      return false;
    };
    HardwareConfigLoad clamp_low_load;
    CHECK(!LoadHardwareConfig(write_hw_diffusion("hw_clamp_low.yaml", "    clamp_ratio: -0.1\n"),
                              &clamp_low_load));
    CHECK(refusal_message_has(clamp_low_load, "clamp_ratio", "[0, 1)"));
    HardwareConfigLoad clamp_one_load;
    CHECK(!LoadHardwareConfig(write_hw_diffusion("hw_clamp_one.yaml", "    clamp_ratio: 1.0\n"),
                              &clamp_one_load));
    CHECK(refusal_message_has(clamp_one_load, "clamp_ratio", "[0, 1)"));
    HardwareConfigLoad origin_load;
    CHECK(!LoadHardwareConfig(
        write_hw_diffusion("hw_origin.yaml", "    plan_frame_origin: sideways\n"), &origin_load));
    CHECK(refusal_message_has(origin_load, "plan_frame_origin", "per_plan"));
    HardwareConfigLoad records_load;
    CHECK(!LoadHardwareConfig(
        write_hw_diffusion("hw_records.yaml", "    cycle_trace_records: 0\n"), &records_load));
    CHECK(refusal_message_has(records_load, "cycle_trace_records", ">= 1"));
  }

  {
    // Hardware measured-state loss: the standing fallback is one-shot per engagement, never fires
    // from a latched stop, and distinguishes an engagement (D5 owns commands, so the standing
    // policy must take over) from a preparation (the standing policy already owns commands, so
    // only the queued preparation is cancelled).
    const HardwareStateLossAction handover =
        ClassifyHardwareStateLoss(false, true, false, true, false);
    CHECK(handover == HardwareStateLossAction::HANDOVER_STANDING);
    CHECK(ClassifyHardwareStateLoss(false, false, true, true, false) ==
          HardwareStateLossAction::CANCEL_PREPARATION);
    CHECK(ClassifyHardwareStateLoss(false, true, false, true, true) == HardwareStateLossAction::NONE);
    CHECK(ClassifyHardwareStateLoss(true, true, false, true, false) == HardwareStateLossAction::NONE);
    CHECK(ClassifyHardwareStateLoss(false, true, false, false, false) == HardwareStateLossAction::NONE);
    CHECK(ClassifyHardwareStateLoss(false, false, false, true, false) == HardwareStateLossAction::NONE);

    // The standing one-shot is consumed ONLY by an accepted request.  A refused request leaves the
    // gate open, so a later tick retries at the bounded rate instead of silently disabling every
    // later attempt; the counters make a stuck retry visible.
    HardwareStateHandoverGate gate;
    CHECK(HardwareStateRetryDue(gate, 1000000, 20000));
    CHECK(!RecordHardwareStateAttempt(&gate, 1000000, false));
    CHECK(!gate.accepted);
    CHECK(gate.attempts == 1 && gate.refusals == 1);
    CHECK(!HardwareStateRetryDue(gate, 1010000, 20000));
    CHECK(HardwareStateRetryDue(gate, 1020000, 20000));
    CHECK(RecordHardwareStateAttempt(&gate, 1020000, true));
    CHECK(gate.accepted && gate.attempts == 2 && gate.refusals == 1);
    CHECK(!HardwareStateRetryDue(gate, 9000000, 20000));

    // A cancel is not a one-shot: an accepted cancel must not block the cancel of a later
    // preparation, and only its retry rate is bounded.
    HardwareStateHandoverGate cancel_gate;
    CHECK(HardwareStateCancelRetryDue(cancel_gate, 500000, 20000));
    (void)RecordHardwareStateAttempt(&cancel_gate, 500000, true);
    CHECK(!HardwareStateCancelRetryDue(cancel_gate, 510000, 20000));
    CHECK(HardwareStateCancelRetryDue(cancel_gate, 520000, 20000));
    CHECK(cancel_gate.attempts == 1);
  }
}
