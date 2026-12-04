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
