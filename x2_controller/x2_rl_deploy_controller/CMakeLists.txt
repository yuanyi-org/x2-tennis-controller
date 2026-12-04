cmake_minimum_required(VERSION 3.8)
project(x2_rl_deploy_controller)

# AimDK requires C++17; be explicit so the aarch64 cross build and the simulator
# build use the same standard.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
# The vendored module locates ONNX Runtime from onnxruntime_DIR,
# ONNXRUNTIME_ROOT, or a known install prefix. It provides
# onnxruntime::onnxruntime, so the release archive does not need a hand-written
# CMake package config in the environment.
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(aimdk_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(ONNXRUNTIME REQUIRED)
# uncomment the following section in order to fill in
# further dependencies manually.
# find_package(<dependency> REQUIRED)

# Source groups.  Each group is defined once and every target takes the group, so a
# new source file is added in one place.  Some groups share files; never list two
# groups that share a file in one target, that would link the object twice.

# Policy loader, adapter and kinematics stack.  ROS-free, shared by the controller
# and the loader tools.
#
# `mocap_ball_adapter` and `tennis_frame` are here because the `hardware.ball_observation` block
# validates its motion-capture rotation at load: the config parser needs the adapter, and the adapter
# composes that rotation with the one rpy convention in this package, which is `tennis_frame`'s.
# Both are ROS-free, so every target that takes this group stays ROS-free.  (The group body is parsed
# by tools/cmake_target_sources.py, which accepts only source paths and `${...}` references in it, so
# keep the justification up here and not between the entries.)
set(X2_POLICY_STACK_SOURCES
  src/hardware_config.cc
  # The config parser validates `command.twist` through the source's own table, so the seam is
  # part of this group rather than a separate add: a target that compiles the parser must link
  # the validator, and a miss here is a link error (as it was).
  src/twist_command_source.cc
  src/hardware_config_ball.cc
  src/hardware_config_safety.cc
  src/policy_catalog.cc
  src/policy_loader.cc
  src/ort_value_guard.cc
  src/json_util.cc
  src/runtime_policy_logic.cc
  src/policy_adapter.cc
  src/observation_plan.cc
  src/velocity_adapter.cc
  src/tracking_adapter.cc
  src/vendor_tracking_adapter.cc
  src/vae_tracking_adapter.cc
  src/native_profile.cc
  src/anchor_contract.cc
  src/x2_kinematics.cc
  src/diffusion_bundle.cc
  src/joint_pose_bundle.cc
  src/joint_pose_observation.cc
  src/mocap_ball_adapter.cc
  src/tennis_frame.cc)

# ONNX Runtime session options, shared by every ONNX Runtime target.
set(X2_ORT_SOURCES
  src/ort_session_options.cc)

# VAE tracking adapter and the logic it needs.  Subset of X2_POLICY_STACK_SOURCES.
set(X2_VAE_SOURCES
  src/anchor_contract.cc
  src/policy_adapter.cc
  src/runtime_policy_logic.cc
  src/vae_tracking_adapter.cc
  src/x2_kinematics.cc)

# ROS-free command path shared by the command-path and runner suites.
set(X2_HOST_LOGIC_SOURCES
  src/command_composition.cc
  src/canonical_command_trace.cc
  src/joint_command_pipeline.cc
  src/policy_adapter.cc
  src/velocity_adapter.cc
  src/tracking_adapter.cc
  src/vendor_tracking_adapter.cc
  src/observation_plan.cc
  src/vae_tracking_adapter.cc
  src/anchor_contract.cc
  src/x2_kinematics.cc
  src/source_runners.cc
  src/twist_command_source.cc
  src/vae_runner.cc
  src/policy_manager.cc
  src/policy_manager_handover.cc)

# D5 planner core.  Add further diffusion_runtime modules to
# X2_D5_RUNTIME_SOURCES: every target that runs the planner takes that group, and
# the planner fixture substitutes the sampler at link time and takes it alone.
set(X2_D5_RUNTIME_SOURCES
  src/diffusion_runtime.cc
  src/diffusion_plan_window.cc
  src/diffusion_protocol.cc
  src/diffusion_noise.cc
  src/diffusion_window_trace.cc
  src/diffusion_planner_executor.cc
  src/diffusion_guidance.cc)
set(X2_D5_NUMERICS_SOURCES
  src/diffusion_numerics.cc
  src/diffusion_velocity_guidance.cc)
set(X2_D5_SOURCES
  ${X2_D5_RUNTIME_SOURCES}
  ${X2_D5_NUMERICS_SOURCES})
set(X2_D5_WORKER_SOURCES
  src/diffusion_planner_worker.cc)

# Controller-only sources: no ROS-free test target can carry them.  They need rclcpp or
# aimdk_msgs (main, receive_debug) or ONNX Runtime (ort_policy_engine) at link time.
set(X2_CONTROLLER_ONLY_SOURCES
  src/main.cc
  src/receive_debug.cc
  src/ort_policy_engine.cc)

# The host runtime: one class defined across one file per concern.  Every file here defines
# members of HardwareRuntime, so the group is one unit and belongs to the controller target
# only.  Add a concern file here, never to another group.
set(X2_HOST_RUNTIME_SOURCES
  src/hardware_runtime.cc
  src/hardware_io.cc
  src/hardware_observation.cc
  src/hardware_adoption.cc
  src/hardware_state.cc
  src/hardware_requests.cc
  src/hardware_diffusion_host.cc
  src/hardware_vae_host.cc
  src/hardware_console.cc
  src/hardware_evidence.cc)

# Policy-family host seam (plan R7): one implementation file per policy family plus the one
# registration table.  ROS-free and ONNX Runtime free on purpose - R7's precondition is that a
# family's host rules are testable without a node, so this group must never include a header
# that needs rclcpp, and no target that takes it may need a session.  A family's host may apply the
# metadata contract of a ROS-free adapter class (vendor tracking, and the velocity adapter for the
# tennis family); every target that takes this group must then also list that adapter's ROS-free
# sources.  A new family adds its own file here and one entry in
# src/policy_family_registry.cc.
set(X2_POLICY_FAMILY_SOURCES
  src/policy_family_registry.cc
  src/policy_family_vendor_tracking.cc
  src/policy_family_tracking.cc
  src/policy_family_standing.cc
  src/policy_family_flow_tracking.cc
  src/policy_family_joint_pose.cc
  src/policy_family_tennis.cc)

# Test helper: one call creates the executable, sets the package include dir, links
# the given libraries, and registers the ctest name (the target name without the
# "x2_" prefix).  ROS_DEPS adds ament_target_dependencies for node-backed tests;
# ARGS are the ctest command-line arguments; INCLUDES adds further include dirs.
function(x2_add_test name)
  cmake_parse_arguments(X2_TEST "" "" "SOURCES;LIBS;ROS_DEPS;ARGS;INCLUDES" ${ARGN})
  add_executable(${name} ${X2_TEST_SOURCES})
  target_include_directories(${name} PRIVATE include ${X2_TEST_INCLUDES})
  if(X2_TEST_LIBS)
    target_link_libraries(${name} ${X2_TEST_LIBS})
  endif()
  if(X2_TEST_ROS_DEPS)
    ament_target_dependencies(${name} ${X2_TEST_ROS_DEPS})
  endif()
  string(REGEX REPLACE "^x2_" "" test_name "${name}")
  add_test(NAME ${test_name} COMMAND ${name} ${X2_TEST_ARGS})
endfunction()

add_executable(${PROJECT_NAME}
  ${X2_POLICY_STACK_SOURCES}
  ${X2_ORT_SOURCES}
  ${X2_D5_SOURCES}
  ${X2_CONTROLLER_ONLY_SOURCES}
  ${X2_HOST_RUNTIME_SOURCES}
  ${X2_POLICY_FAMILY_SOURCES}
  src/controller_cli.cc
  src/inference_trace.cc
  src/safety_supervisor.cc src/receive_diagnostics.cc
  src/joint_command_pipeline.cc src/evidence_log.cc
  src/hardware_state_provider.cc src/hardware_world_state.cc src/x2_body_kinematics.cc
  src/ball_observation_provider.cc src/ball_sample_store.cc src/joint_history.cc
  src/mocap_ball_provider.cc src/mocap_frame_check.cc src/ball_source_factory.cc
  src/diffusion_sim_provider.cc src/diffusion_controller_lane.cc
  src/diffusion_controller_lane_reference.cc
  src/command_composition.cc src/canonical_command_trace.cc
  src/source_runners.cc src/twist_command_source.cc src/vae_runner.cc src/diffusion_runner.cc src/plan_runner.cc
  src/diffusion_lane_backend.cc
  src/flow_runner.cc src/flow_lane_backend.cc
  src/joint_pose_window.cc src/joint_pose_sampler.cc src/joint_pose_reference.cc
  src/joint_pose_adapter.cc src/joint_pose_runner.cc
  src/sim_harness_release_listener.cc src/policy_manager.cc src/policy_manager_handover.cc)

# The D5 shim snapshot header is shared with the simulator-side writer; the reader includes it
# by name, so the package target needs the checkout's shim/include on its include path.
target_include_directories(${PROJECT_NAME} PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../shim/include>)

target_link_libraries(${PROJECT_NAME} onnxruntime::onnxruntime yaml-cpp Eigen3::Eigen)

target_include_directories(
  ${PROJECT_NAME}
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
         $<INSTALL_INTERFACE:include>
         ${EIGEN3_INCLUDE_DIR})

ament_target_dependencies(${PROJECT_NAME} rclcpp aimdk_msgs sensor_msgs nav_msgs geometry_msgs std_msgs yaml-cpp)

install(TARGETS ${PROJECT_NAME} DESTINATION lib/${PROJECT_NAME})

# D5 planner worker: the persistent child process the controller spawns (argv[1] = private
# channel, `--denoiser <asset>`). It is installed beside the controller binary, which is where
# the runtime resolves its default executable path.
add_executable(x2_diffusion_planner_worker
  src/diffusion_planner_main.cc ${X2_D5_WORKER_SOURCES} ${X2_D5_SOURCES} ${X2_ORT_SOURCES})
target_link_libraries(x2_diffusion_planner_worker onnxruntime::onnxruntime yaml-cpp Eigen3::Eigen pthread)
target_include_directories(x2_diffusion_planner_worker PRIVATE include)
install(TARGETS x2_diffusion_planner_worker DESTINATION lib/${PROJECT_NAME})

# Standalone topic recorder: subscribes to the joint command/state HAL topics (plus the
# torso IMU) and writes CSV at topic rate. Ships with the release so it can be run
# alongside launch.sh --hardware on the robot without any Python message bindings.
add_executable(x2_record_run src/record_controller_run.cc)
ament_target_dependencies(x2_record_run rclcpp aimdk_msgs sensor_msgs)
install(TARGETS x2_record_run DESTINATION lib/${PROJECT_NAME})

# Ship the controller YAML configs with the package. The bundled ONNX models stay
# out of the install tree (they are packaged per release by cross-aarch64/package.sh).
# config/hardware/ holds the released configs: x2_standing.yaml for the robot,
# x2_sim_harness.yaml for the simulator rehearsal (the same binary either way), and
# x2_tennis.yaml for the tennis family, whose 105-wide export is not in the tree yet.
install(DIRECTORY config/
        DESTINATION share/${PROJECT_NAME}/config
        PATTERN "rl_model" EXCLUDE)

if(BUILD_TESTING)
  x2_add_test(x2_policy_manager_tests
    SOURCES tests/policy_manager_tests.cc src/policy_manager.cc src/policy_manager_handover.cc
            src/sim_harness_release_listener.cc src/runtime_policy_logic.cc
    LIBS yaml-cpp Eigen3::Eigen pthread)

  # Pure-logic tests for the hardware standing release: no ROS, no robot. They link the
  # same sources as the controller minus hardware_runtime (which needs rclcpp at link
  # time). Building them is part of the local verification gate (plan section 11); the
  # cross build sets BUILD_TESTING=OFF and skips them.
  # The source list below is a hand-maintained SUBSET of X2_POLICY_STACK_SOURCES: this target
  # must stay ONNX-free, so it cannot take the group.  A source added to that group does not
  # reach this target automatically; add it here too when this target needs it.  A miss is a
  # link error, not a silent pass.  `tools/cmake_target_sources.py --self-check` reads this
  # target, and build_controller.sh --test compiles exactly this list.
  x2_add_test(x2_hardware_logic_tests
    SOURCES tests/hardware_logic_core_tests.cc
            tests/hardware_logic_safety_tests.cc
            tests/hardware_logic_config_tests.cc
            src/controller_cli.cc src/json_util.cc src/runtime_policy_logic.cc
            src/hardware_config.cc src/hardware_config_safety.cc src/hardware_config_ball.cc
            src/twist_command_source.cc
            src/mocap_ball_adapter.cc src/tennis_frame.cc src/mocap_frame_check.cc
            src/policy_catalog.cc src/policy_adapter.cc
            src/observation_plan.cc src/velocity_adapter.cc src/tracking_adapter.cc
            src/vendor_tracking_adapter.cc src/safety_supervisor.cc
            src/joint_command_pipeline.cc src/native_profile.cc src/evidence_log.cc
            src/x2_kinematics.cc src/anchor_contract.cc src/vae_tracking_adapter.cc
            src/hardware_world_state.cc src/x2_body_kinematics.cc
            src/command_composition.cc
    LIBS yaml-cpp Eigen3::Eigen)

  # The policy-family host seam (plan R7).  This is the automated gate R7 requires: one family's
  # adoption contract, engagement refusal order, operator key and evidence identity are driven
  # directly, with no node and no ROS library.  The target links the interface, the migrated
  # families' own files, the registration table and the adapters whose metadata contracts the
  # families apply - never rclcpp, never ONNX Runtime.  A family added later is covered by naming
  # its file in ${X2_POLICY_FAMILY_SOURCES} and its adapter's ROS-free sources here.
  # src/policy_catalog.cc supplies the catalog-family to host-id conversion this test pins;
  # src/runtime_policy_logic.cc supplies the resolver symbols that file carries.
  x2_add_test(x2_policy_family_host_tests
    SOURCES tests/policy_family_host_tests.cc
            ${X2_POLICY_FAMILY_SOURCES}
            src/policy_catalog.cc src/runtime_policy_logic.cc
            src/vendor_tracking_adapter.cc src/policy_adapter.cc src/velocity_adapter.cc
            src/tracking_adapter.cc src/observation_plan.cc
            src/anchor_contract.cc src/x2_kinematics.cc
    LIBS yaml-cpp Eigen3::Eigen)

  # Hardware root-state provider (Stage A): the estimator subscription and its validation
  # rules.  This one needs rclcpp because the provider subscribes through a node; the test
  # runs a single in-process node that publishes its own odometry and diagnostics, so no
  # external graph, robot or HAL is involved.  ONNX-free and YAML-free on purpose.
  x2_add_test(x2_hardware_state_provider_tests
    SOURCES tests/hardware_state_provider_tests.cc src/hardware_state_provider.cc
    LIBS yaml-cpp Eigen3::Eigen pthread
    ROS_DEPS rclcpp nav_msgs std_msgs)

  # Ball-estimate provider (Stage 2a): the tennis ball subscription, its validation rules and the
  # publisher-restart epoch rule.  Like the root-state provider above this one needs rclcpp because
  # the provider subscribes through a node; the test runs one in-process publisher node and one
  # consumer node, so no external graph, camera, robot or HAL is involved.  ONNX-free and YAML-free
  # on purpose.  Eigen is header-only and comes from the ball contract's `RobotBodyPose`.
  x2_add_test(x2_ball_observation_provider_tests
    SOURCES tests/ball_observation_provider_tests.cc src/ball_observation_provider.cc
            src/ball_sample_store.cc
    LIBS pthread Eigen3::Eigen
    ROS_DEPS rclcpp geometry_msgs)

  # The accepted-sample store both ball sources share: ordering, the publisher-restart epoch, the
  # three-sample retention and the per-read ages.  ROS-free on purpose - the store has no node, no
  # clock and no logger - so this target links the store alone and runs without ROS, without a
  # publisher and without timing.  The provider suite above is the other half of the same gate: the
  # extraction must not change what the stereo path does.  Eigen is header-only and comes from the
  # ball contract's `RobotBodyPose`.
  x2_add_test(x2_ball_sample_store_tests
    SOURCES tests/ball_sample_store_tests.cc src/ball_sample_store.cc
    LIBS pthread Eigen3::Eigen)

  # The motion-capture adapter both the config parser and the provider use: payload decode, the
  # body-to-pelvis transform and the config invariant.  ROS-free and node-free on purpose - the
  # fixture is a captured `/optitrack/frames` payload kept in the tree - so this suite runs with no
  # publisher, no relay and no timing.  It takes `tennis_frame` because the rotation must compose
  # with the ONE rpy convention in this package, which is that module's.
  x2_add_test(x2_mocap_ball_adapter_tests
    SOURCES tests/mocap_ball_adapter_tests.cc src/mocap_ball_adapter.cc src/tennis_frame.cc
    LIBS yaml-cpp Eigen3::Eigen
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/mocap_frame_one.json)

  # The motion-capture source on the ball seam: the `/optitrack/frames` subscription, the frame-id
  # ordering rule, the restamped capture time and the counters.  In-process ROS like the stereo
  # provider suite: one publisher node and one consumer node on a single-threaded executor, so no
  # relay, camera or robot is involved.
  x2_add_test(x2_mocap_ball_provider_tests
    SOURCES tests/mocap_ball_provider_tests.cc src/mocap_ball_provider.cc
            src/mocap_ball_adapter.cc src/tennis_frame.cc src/ball_sample_store.cc
    LIBS yaml-cpp Eigen3::Eigen pthread
    ROS_DEPS rclcpp std_msgs)

  # C++ forward kinematics for the 20 tracked D5 bodies.  ROS-free, ORT-free and
  # MuJoCo-free: the generated table (include/.../x2_body_table_generated.h) is compiled in,
  # and the comparison target is a recorded MuJoCo fixture, so the model itself is not needed
  # to run the test.  The fixture is regenerated by
  # tools/x2_kinematics/generate_cpp_kinematics_fixtures.py.
  x2_add_test(x2_body_kinematics_tests
    SOURCES tests/x2_body_kinematics_tests.cc src/x2_body_kinematics.cc
    LIBS yaml-cpp Eigen3::Eigen
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/x2_body_kinematics_fixtures.json)

  x2_add_test(x2_hardware_world_state_tests
    SOURCES tests/hardware_world_state_tests.cc src/hardware_world_state.cc src/x2_body_kinematics.cc
    LIBS yaml-cpp Eigen3::Eigen)

  # Camera optical frame -> pelvis -> plate frame, the transform the tennis policy's ball
  # observation needs.  ROS-free and ORT-free: the model data is the compiled-in generated table,
  # and the expected values are MuJoCo fixtures recorded from the exported training scene, so no
  # simulator, node or robot is involved.
  x2_add_test(x2_tennis_frame_tests
    SOURCES tests/tennis_frame_test.cc src/tennis_frame.cc
    LIBS Eigen3::Eigen)

  # The measured-joint ring buffer that lets the ball terms convert at the camera capture time.
  # Pure logic plus one end-to-end camera -> pelvis case, so the target needs the ring and the
  # ROS-free tennis transform, nothing else.
  x2_add_test(x2_joint_history_tests
    SOURCES tests/joint_history_tests.cc src/joint_history.cc src/tennis_frame.cc
    LIBS Eigen3::Eigen)

  # Strong monotonic time values and the typed action-watchdog overload.  This target is
  # deliberately ROS-free and ORT-free so the unit conversion can be checked directly.
  x2_add_test(x2_safety_time_tests
    SOURCES tests/safety_time_tests.cc src/safety_supervisor.cc)

  # The operator velocity-intent seam: the zero source, the keyboard adapter's ANSI arrow byte
  # protocol and its hold deadlines, and the config validation.  ROS-free and clock-free on
  # purpose - both entry points take a monotonic timestamp, so this suite drives the whole protocol
  # with a fake clock and no console, thread or sleep.  The file is also a member of
  # ${X2_HOST_LOGIC_SOURCES}, so every runner and command-path target compiles it too.
  x2_add_test(x2_twist_command_source_tests
    SOURCES tests/twist_command_source_tests.cc src/twist_command_source.cc
    LIBS Eigen3::Eigen)

  # Bounded receive-path diagnostics for the HAL sensor callbacks: entry/commit counts, the
  # in-flight callback, the monotonic/source clock-domain boundary and concurrent snapshots.
  # ROS-free; the helper and its tests use one mutex and threads, so the target links pthread.
  x2_add_test(x2_receive_diagnostics_tests
    SOURCES tests/receive_diagnostics_tests.cc src/receive_diagnostics.cc
    LIBS pthread)

  # Runtime wiring checks for the receive-diagnostics integration.  The real runtime needs
  # rclcpp, aimdk_msgs and onnxruntime, so it cannot be built in this ROS-free lane; this
  # target reads src/hardware_runtime.{h,cc} and CMakeLists.txt and asserts the wiring
  # contract instead: pre-thread sensor registration, the callback call order, the safety mark
  # after the committed update, the cheap latch capture immediately after the sensor check, the
  # latch record after the damping dispatch, the name-only non-critical stale guard, and the
  # build wiring.  It is a wiring check, not a runtime test.
  x2_add_test(x2_runtime_wiring_tests
    SOURCES tests/runtime_wiring_tests.cc src/receive_diagnostics.cc
    ARGS ${CMAKE_CURRENT_SOURCE_DIR})

  # Evidence Event -> Finalize regression: the event formatter used a fixed 512-byte buffer and
  # truncated the seven-topic receive-diagnostics detail into invalid JSON.  This target pushes
  # long escaped details through the production path, parses the written JSONL back, and pins
  # the bounded non-critical stale-set event contract.  ROS-free; it links the evidence log, the
  # JSON escaping helper and the receive-diagnostics topic names.
  x2_add_test(x2_evidence_event_tests
    SOURCES tests/evidence_event_tests.cc
            src/evidence_log.cc src/json_util.cc src/safety_supervisor.cc src/receive_diagnostics.cc)

  # ROS-free, ORT-free command-path composition tests and scripted trace harness.  The target
  # drives the four pre-wrap sources with fixed metadata/actions and accepts --trace <path> for
  # a canonical CSV stream.
  x2_add_test(x2_command_path_tests
    SOURCES tests/command_path_tests.cc ${X2_HOST_LOGIC_SOURCES}
    LIBS yaml-cpp Eigen3::Eigen pthread)

  # G1b runner proof: four concrete runners, injected scripted engines, full-model composition,
  # asynchronous preparation and the 500 Hz JOINT_DEFAULT hold participant.
  # The canonical stream is a repository fixture; it was a git-ignored worklog file
  # before this repository was split out.
  x2_add_test(x2_runner_tests
    SOURCES tests/runner_tests.cc ${X2_HOST_LOGIC_SOURCES}
    LIBS yaml-cpp Eigen3::Eigen pthread
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/canonical-command-stream.csv)

  # G3b D5 runner proof.  The backend is deterministic and ROS-free; the existing D5 integration
  # suite covers the real closure, worker and numerics separately.  This target proves the runner
  # lifecycle, admission horizon, receipt-only history and exact cleanup without live engagement.
  x2_add_test(x2_diffusion_runner_tests
    SOURCES tests/diffusion_runner_tests.cc
            src/diffusion_runner.cc src/plan_runner.cc
            src/joint_command_pipeline.cc src/policy_adapter.cc
            src/anchor_contract.cc src/x2_kinematics.cc src/policy_manager.cc
            src/policy_manager_handover.cc
    LIBS Eigen3::Eigen pthread)

  # F3 flow-runner proof: the same PlanRunner lifecycle under the flow family identity and the
  # flow family host's key rules.  A deterministic fake backend drives warm, produce, receipt,
  # standby and retire; no lane, model or worker is built here.  The family host sources and the
  # adapters the other registered hosts apply supply the registration lookup this suite drives.
  x2_add_test(x2_flow_runner_tests
    SOURCES tests/flow_runner_tests.cc
            src/flow_runner.cc src/plan_runner.cc
            src/joint_command_pipeline.cc src/policy_adapter.cc
            src/anchor_contract.cc src/x2_kinematics.cc
            ${X2_POLICY_FAMILY_SOURCES}
            src/vendor_tracking_adapter.cc src/tracking_adapter.cc src/observation_plan.cc
            src/velocity_adapter.cc
    LIBS yaml-cpp Eigen3::Eigen pthread)

  # Joint-pose lane proof: measured-window encoding, the bounded Euler sampler and the generated
  # reference table.  The sampler binds its denoiser through the `JointPoseDenoiserCall` seam, so
  # no graph runs; the ORT sources are linked only because the sampler unit also owns the
  # production `JointPoseDenoiserModel` wrapper in the same translation unit.
  x2_add_test(x2_joint_pose_lane_tests
    SOURCES tests/joint_pose_lane_tests.cc
            src/joint_pose_window.cc src/joint_pose_sampler.cc src/joint_pose_reference.cc
            src/vae_tracking_adapter.cc src/policy_adapter.cc
            src/anchor_contract.cc src/x2_kinematics.cc ${X2_ORT_SOURCES}
    LIBS onnxruntime::onnxruntime yaml-cpp Eigen3::Eigen pthread)

  # Joint-pose bundle closure: accept the self-written fixture, then every documented refusal.
  # The fixture's tracker graph is a minimal ONNX model that carries the metadata value the
  # closure reads, so no prepared asset store and no provider beyond the default CPU is needed.
  x2_add_test(x2_joint_pose_bundle_tests
    SOURCES tests/joint_pose_bundle_tests.cc src/joint_pose_bundle.cc ${X2_ORT_SOURCES}
    LIBS onnxruntime::onnxruntime yaml-cpp Eigen3::Eigen)

  # Joint-pose observation: the 226-wide reference-free layout, the legacy 164-wide layout and
  # the exact per-term contents.  ROS-free and ORT-free: the plan compiler is the production unit.
  x2_add_test(x2_joint_pose_observation_tests
    SOURCES tests/joint_pose_observation_tests.cc src/joint_pose_observation.cc
            src/observation_plan.cc
    LIBS Eigen3::Eigen)

  # Joint-pose runner lifecycle with a fake PolicyEngine and the recorded reference arm.  The
  # generator is absent exactly as it is for the control arm; the sampler unit is linked because
  # the runner translation unit names the production denoiser wrapper.
  x2_add_test(x2_joint_pose_runner_tests
    SOURCES tests/joint_pose_runner_tests.cc
            src/joint_pose_runner.cc src/joint_pose_adapter.cc src/joint_pose_observation.cc
            src/joint_pose_reference.cc src/joint_pose_window.cc src/joint_pose_sampler.cc
            src/source_runners.cc src/joint_command_pipeline.cc src/policy_adapter.cc
            src/observation_plan.cc src/tracking_adapter.cc src/vendor_tracking_adapter.cc
            src/velocity_adapter.cc src/vae_tracking_adapter.cc src/anchor_contract.cc
            src/x2_kinematics.cc ${X2_ORT_SOURCES}
    LIBS onnxruntime::onnxruntime yaml-cpp Eigen3::Eigen pthread)

  x2_add_test(x2_inference_trace_tests
    SOURCES tests/inference_trace_tests.cc src/inference_trace.cc src/json_util.cc
    LIBS pthread)

  # ORT-backed loader checks are still ROS-free: they exercise exact byte-backed sessions,
  # metadata/signature probing and command-readiness prerequisites without a node.
  x2_add_test(x2_loader_contract_tests
    SOURCES tests/loader_contract_tests.cc ${X2_POLICY_STACK_SOURCES} ${X2_ORT_SOURCES}
    LIBS onnxruntime::onnxruntime yaml-cpp Eigen3::Eigen
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/config/hardware/x2_sim_harness.yaml)

  # Observation/action numerical parity harness (plan section 12, finding D). ROS-free, ORT
  # CPU only. It builds observations with the production TrackingAdapter and runs the
  # observation-sensitive synthetic actors; check_tracking_numeric_parity.py compares them
  # against an independent mjlab-based oracle. Not registered as a ctest because it consumes
  # disposable /tmp fixtures generated by tests/generate_parity_actor_fixtures.py.
  add_executable(x2_parity_harness
    tests/parity_harness.cc ${X2_POLICY_STACK_SOURCES} ${X2_ORT_SOURCES})
  target_link_libraries(x2_parity_harness onnxruntime::onnxruntime yaml-cpp Eigen3::Eigen)
  target_include_directories(x2_parity_harness PRIVATE include)

  x2_add_test(x2_vae_core_tests
    SOURCES tests/vae_core_tests.cc ${X2_VAE_SOURCES} src/policy_catalog.cc
    LIBS yaml-cpp Eigen3::Eigen)

  # vae_tracking runtime boundary: request immutability, one accepted step per request, the
  # reference-clock advancement order, entry/switch reset, the endpoint hold, the engagement
  # refusals and the simulation harness-release gate. ROS-free on purpose: it links the same
  # runtime_policy_logic.cc the controller uses, so the 500 Hz rules are testable without a node.
  x2_add_test(x2_vae_runtime_tests
    SOURCES tests/vae_runtime_tests.cc ${X2_VAE_SOURCES}
    LIBS yaml-cpp Eigen3::Eigen)

  add_executable(x2_vae_loader_gate
    tests/vae_loader_gate.cc ${X2_POLICY_STACK_SOURCES} ${X2_ORT_SOURCES})
  target_link_libraries(x2_vae_loader_gate onnxruntime::onnxruntime yaml-cpp Eigen3::Eigen)
  target_include_directories(x2_vae_loader_gate PRIVATE include)

  # Packaged-bundle integration preflight: the exact production launch path --check-config uses,
  # run against a policy store produced by cross-aarch64/container/package_policy_assets.py from
  # the export fixture bundle. Not a ctest because it needs that externally prepared store;
  # tests/run_vae_packaged_preflight.sh owns the store and the comparison.
  add_executable(x2_vae_packaged_preflight
    tests/vae_packaged_preflight.cc ${X2_POLICY_STACK_SOURCES} ${X2_ORT_SOURCES})
  target_link_libraries(x2_vae_packaged_preflight onnxruntime::onnxruntime yaml-cpp Eigen3::Eigen)
  target_include_directories(x2_vae_packaged_preflight PRIVATE include)

  x2_add_test(x2_ort_provider_config_tests
    SOURCES tests/ort_provider_config_tests.cc src/hardware_config.cc src/hardware_config_safety.cc
            src/hardware_config_ball.cc src/twist_command_source.cc
            src/mocap_ball_adapter.cc src/tennis_frame.cc
    LIBS yaml-cpp Eigen3::Eigen)

  x2_add_test(x2_ort_session_options_tests
    SOURCES tests/ort_session_options_tests.cc src/ort_session_options.cc
    LIBS onnxruntime::onnxruntime
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/config/rl_model/x2_velocity_standing.onnx)

  # The D5 sources are plain C++17 with ONNX Runtime and yaml-cpp, exactly like the other
  # ROS-free test targets here: the whole lane is testable without a node.
  x2_add_test(x2_diffusion_numerics_tests
    SOURCES tests/diffusion_numerics_tests.cc ${X2_D5_NUMERICS_SOURCES} ${X2_ORT_SOURCES}
    LIBS onnxruntime::onnxruntime yaml-cpp Eigen3::Eigen)

  # Lane A pure guidance suite: reference/table validation, one-time alignment and the frozen
  # 16/30 target selection.  ROS-free and ORT-free: it links only the new guidance module and
  # yaml-cpp (the bundle descriptor it consumes is plain data, no closure loader is needed).
  # It names src/diffusion_guidance.cc directly instead of taking X2_D5_RUNTIME_SOURCES, which
  # would also pull src/diffusion_runtime.cc into a suite that tests neither.  The file is also a
  # member of that group, so the two places must agree.
  x2_add_test(x2_diffusion_guidance_tests
    SOURCES tests/diffusion_guidance_tests.cc src/diffusion_guidance.cc
    LIBS yaml-cpp Eigen3::Eigen)

  # Numeric harness: consumes the frozen x2-d5-numeric-fixture-v1 JSON plus command-line ONNX
  # paths. Not a ctest: the fixture and the real graphs live outside the package (see the
  # bundle lane's tooling and ../evidence/real-assets).
  add_executable(x2_diffusion_numeric_harness
    tests/diffusion_numeric_harness.cc ${X2_D5_NUMERICS_SOURCES} ${X2_ORT_SOURCES})
  target_link_libraries(x2_diffusion_numeric_harness onnxruntime::onnxruntime yaml-cpp Eigen3::Eigen)
  target_include_directories(x2_diffusion_numeric_harness PRIVATE include)

  # The planner-worker fixture substitutes a deterministic sampler at link time; the runtime
  # suite drives the REAL spawned child process through it.
  # The substituted sampler keeps the pure velocity-guidance unit linked: the worker and the owner
  # runtime both need it, and it carries no ORT session.
  add_executable(x2_diffusion_planner_fixture
    tests/diffusion_planner_fixture.cc ${X2_D5_RUNTIME_SOURCES}
    src/diffusion_velocity_guidance.cc ${X2_D5_WORKER_SOURCES})
  target_link_libraries(x2_diffusion_planner_fixture yaml-cpp Eigen3::Eigen pthread)
  target_include_directories(x2_diffusion_planner_fixture PRIVATE include)

  # The spawned-worker case needs a unix-socket path under the 108-byte sun_path limit.  The
  # suite derives one from its fixture path when no channel argument is given, which a deep
  # build/install directory would push over the limit, so CTest passes an explicit SHORT private
  # path.  Override the cache variable when several instances of this target run at the same
  # time on one host.
  set(X2_D5_TEST_SOCKET "/tmp/x2d5_runtime.s" CACHE STRING
      "Short private unix-socket path for the diffusion runtime tests (< 108 bytes)")
  # src/diffusion_velocity_guidance.cc is named here because the owner runtime measures an accepted
  # plan with it; the sampler that also uses it (src/diffusion_numerics.cc) is not linked, exactly as
  # before.
  x2_add_test(x2_diffusion_runtime_tests
    SOURCES tests/diffusion_runtime_codec_tests.cc
            tests/diffusion_runtime_scheduler_tests.cc
            tests/diffusion_runtime_guidance_tests.cc
            tests/diffusion_runtime_history_tests.cc
            tests/diffusion_runtime_trace_tests.cc
            tests/diffusion_runtime_tests_main.cc
            ${X2_D5_RUNTIME_SOURCES}
            src/diffusion_velocity_guidance.cc
    LIBS yaml-cpp Eigen3::Eigen pthread
    ARGS $<TARGET_FILE:x2_diffusion_planner_fixture> "${X2_D5_TEST_SOCKET}")

  x2_add_test(x2_diffusion_sim_provider_tests
    SOURCES tests/diffusion_sim_provider_tests.cc src/diffusion_sim_provider.cc
    LIBS pthread
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/../../shim/include)

  # The bundle suite loads a structural fixture tree (fixture_root) and mutates copies of it in
  # a scratch directory.  Both are build outputs: the fixture comes from the package's own
  # generator, so a fresh checkout runs the suite with no externally prepared asset and no
  # fixture path baked into the package.
  set(X2_D5_BUNDLE_FIXTURE_DIR "${CMAKE_CURRENT_BINARY_DIR}/diffusion_bundle_fixture")
  set(X2_D5_BUNDLE_SCRATCH_DIR "${CMAKE_CURRENT_BINARY_DIR}/diffusion_bundle_scratch")
  # The generator writes manifest.json last, so that file is the fixture's up-to-date stamp.
  add_custom_command(
    OUTPUT "${X2_D5_BUNDLE_FIXTURE_DIR}/manifest.json"
    COMMAND ${CMAKE_COMMAND} -E rm -rf "${X2_D5_BUNDLE_FIXTURE_DIR}"
    COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/tools/diffusion_d5/make_bundle_fixture.py"
            "${X2_D5_BUNDLE_FIXTURE_DIR}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tools/diffusion_d5/make_bundle_fixture.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/diffusion_d5/guidance_reference.py"
    COMMENT "Generating the D5 diffusion-bundle fixture")
  add_custom_target(x2_diffusion_bundle_fixture
    DEPENDS "${X2_D5_BUNDLE_FIXTURE_DIR}/manifest.json")

  # The optional third argument is a real-source closure that only the private bundle lane can
  # build, so CTest passes the two arguments the generated fixture satisfies.
  x2_add_test(x2_diffusion_bundle_tests
    SOURCES tests/diffusion_bundle_tests.cc ${X2_VAE_SOURCES}
            src/diffusion_bundle.cc src/hardware_config.cc src/hardware_config_safety.cc
            src/hardware_config_ball.cc src/twist_command_source.cc
            src/mocap_ball_adapter.cc src/tennis_frame.cc
            src/policy_catalog.cc
    LIBS yaml-cpp Eigen3::Eigen
    ARGS "${X2_D5_BUNDLE_FIXTURE_DIR}" "${X2_D5_BUNDLE_SCRATCH_DIR}")
  add_dependencies(x2_diffusion_bundle_tests x2_diffusion_bundle_fixture)

  # Encoder-reference-width fixture: synthetic zero-weight graphs that declare reference[1,68] and
  # reference[1,130].  They are stand-ins for a trained encoder, so the loader's width binding can
  # be driven at both widths without the exporter or a model store.
  set(X2_D5_ENCODER_FIXTURE_DIR "${CMAKE_CURRENT_BINARY_DIR}/diffusion_encoder_fixture")
  add_custom_command(
    OUTPUT "${X2_D5_ENCODER_FIXTURE_DIR}/synthetic_encoder_130.onnx"
    COMMAND ${CMAKE_COMMAND} -E rm -rf "${X2_D5_ENCODER_FIXTURE_DIR}"
    COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/tools/diffusion_d5/make_encoder_fixture.py"
            "${X2_D5_ENCODER_FIXTURE_DIR}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tools/diffusion_d5/make_encoder_fixture.py"
    COMMENT "Generating the encoder-reference-width fixture graphs")
  add_custom_target(x2_diffusion_encoder_fixture
    DEPENDS "${X2_D5_ENCODER_FIXTURE_DIR}/synthetic_encoder_130.onnx")

  # The loaded VAE contract declares the reference width and the encoder graph must match it.  The
  # contracts come from the bundle fixture's valid case, the graphs from the fixture above.
  x2_add_test(x2_diffusion_encoder_width_tests
    SOURCES tests/diffusion_encoder_width_tests.cc ${X2_D5_NUMERICS_SOURCES} ${X2_ORT_SOURCES}
            src/vae_tracking_adapter.cc src/policy_adapter.cc src/anchor_contract.cc
            src/x2_kinematics.cc
    LIBS onnxruntime::onnxruntime yaml-cpp Eigen3::Eigen
    ARGS "${X2_D5_ENCODER_FIXTURE_DIR}" "${X2_D5_BUNDLE_FIXTURE_DIR}/valid")
  add_dependencies(x2_diffusion_encoder_width_tests x2_diffusion_encoder_fixture
                   x2_diffusion_bundle_fixture)

  # The installed bundle is intentionally external to this source worktree.  Override this
  # cache path when the measurement runs from a different checkout or install.
  # The D5 preload measurement was removed with its only bundle (tennis-d5-cpu).  It
  # measured planner preload latency against that bundle; without a bundle it cannot run.

  # Integration lane: catalog/loader/config refusal, the real-model offline path and the
  # production DiffusionRunner backend (bootstrap -> warmup -> activate -> Produce) against
  # the REAL closure and the deterministic sibling worker. Not a ctest: it needs the externally
  # prepared closure and worker binary, which are passed as command-line arguments; a missing
  # asset is a hard failure, never a synthetic substitute.
  add_executable(x2_diffusion_integration_tests
    tests/diffusion_integration_tests.cc
    ${X2_POLICY_STACK_SOURCES} ${X2_ORT_SOURCES} ${X2_D5_SOURCES}
    src/diffusion_controller_lane.cc src/diffusion_controller_lane_reference.cc
    src/diffusion_lane_backend.cc
    src/diffusion_runner.cc src/plan_runner.cc src/diffusion_sim_provider.cc
    src/joint_command_pipeline.cc src/safety_supervisor.cc)
  target_link_libraries(x2_diffusion_integration_tests onnxruntime::onnxruntime yaml-cpp Eigen3::Eigen pthread)
  target_include_directories(x2_diffusion_integration_tests PRIVATE include ${CMAKE_CURRENT_SOURCE_DIR}/../../shim/include)

  # Source-size gate: fails when a file under src/ or include/ passes its line limit, or a
  # function definition passes its own limit, and no entry in tools/structure_allowlist.json
  # covers it.  It is a check, not a program the suite drives, so it is registered directly
  # instead of through x2_add_test(), which builds an executable.
  add_test(NAME structure_check
    COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_structure.py
            --root ${CMAKE_CURRENT_SOURCE_DIR})

  # Build-system contract: every target that a host-side tool compiles itself must still have a
  # source list the parser can read.  The consumers are build_controller.sh --test
  # (x2_hardware_logic_tests) and the two VAE gate scripts.  A refactor that changes how a target
  # is declared, or that hides its sources behind a group the parser cannot expand, fails here
  # instead of breaking a script that no ctest runs.
  add_test(NAME cmake_targets_parse
    COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/tools/cmake_target_sources.py
            --cmake ${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt --self-check)

  # The size gate is now the thing that protects the tree, so its own behaviour is tested.  A
  # quiet regression inside the checker would still print PASS while measuring nothing.
  add_test(NAME structure_check_selftest
    COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/tools/tests/test_check_structure.py)

  # Pure root-velocity guidance: the closed-form cost gradient against central differences,
  # the sparsity and clean-mask boundary, the L2 clip and the two families' sigma^2 selectors.
  # ROS-free, ORT-free and packer-free: the unit takes only a token window, the clean mask and
  # the spec, so this target links exactly one source file.
  x2_add_test(x2_diffusion_velocity_guidance_tests
    SOURCES tests/diffusion_velocity_guidance_tests.cc src/diffusion_velocity_guidance.cc)

  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
