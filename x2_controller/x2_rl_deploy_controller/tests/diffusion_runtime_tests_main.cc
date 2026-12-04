// The one main() of the D5 runtime suite: it parses the planner-fixture and channel arguments, runs
// every case in the order the suite always ran them, and prints the suite result line.
//
// The cases live in five translation units by subject (codec, scheduler, guidance, history,
// trace).  tests/diffusion_runtime_harness.h owns the scaffolding they share.

// The stub packer's member definitions are not `inline` (their only caller is the production
// translation unit), so exactly one test translation unit compiles them.  This is that unit.
#define X2_DIFFUSION_RUNTIME_TEST_STUB_PACKER

#include "diffusion_runtime_harness.h"

int main(int argc, char** argv)
{
  std::string fixture_path = argc > 1 ? argv[1] : std::string();
  std::string channel_path;
  std::string stuck_channel_path;
  if (argc > 2) {
    channel_path = argv[2];
    stuck_channel_path = argv[2] + std::string(".k");
  } else if (!fixture_path.empty()) {
    // The private channels live next to the fixture with short per-run names: the unix socket
    // path limit is 108 bytes, so the fixture basename cannot simply be extended.
    const std::size_t slash = fixture_path.find_last_of('/');
    const std::string directory =
        slash == std::string::npos ? std::string() : fixture_path.substr(0, slash + 1);
    const std::string base = directory + "s" + std::to_string(static_cast<long long>(::getpid()));
    channel_path = base + "a.s";
    stuck_channel_path = base + "b.s";
  }

  FramingAndPayloadCodecs();
  SamplerRequestPayloadRoundTrip();
  VelocityGuidanceRequestCodec();
  VelocityGuidanceSpecRefusals();
  SamplerConfigRefusals();
  FlowRequestCarriesTheSamplerConfig();
  RequestNoiseGeneratorDeterminism();
  BootstrapReceiptRules();
  ZeroFillHistoryStart();
  GuidedRequestProtocol();
  GuidedEngagementConditionsClockAndEndpoint();
  PhaseSelectionLeadsTheMatchedFrameByOne();
  PhaseSelectionHonoursTheConfiguredLeadAndSearchBack();
  PhaseLockBreakForcesOneFrameAfterTheConfiguredTicks();
  DecodeExtraLeadRowsMovesOnlyTheDecodedLatent();
  ReferenceCurrentRowReplacesTheMeasuredPose();
  AbsentRowNoiseFillSparesFilledRows();
  PhaseSelectionSearchesTheWholeWindow();
  GuidedEngagementRejectsAStaleCompletion();
  VelocityGuidanceEngagement();
  VelocityGuidanceDirectionChangeKeepsTheLatchedFrame();
  VelocityGuidanceTuningReachesTheFirstRequest();
  VelocityGuidanceAdmissionRefusals();
  GuidanceModeTransitions();
  VelocityGuidanceRejectsAPlanFromThePreviousEngagement();
  PreparePreviewKeepsActivationExplicitAndStandbyResetsHistory();
  PlanChainingFrozenFrameIsCapturedOnce();
  PlanChainingPerPlanFrameFollowsTheCurrentRow();
  PlanChainingFrozenFrameIsClearedByANewEpisode();
  FrozenFrameStaysUnusedWithoutTheKey();
  FrozenFrameAppliesWithoutChainingWhenTheKeyNamesFrozen();
  FrozenFrameIsNeverUsedWhenTheKeyNamesPerPlan();
  PlanChainingCopiesTheEightPrecedingRowsExactly();
  PlanChainingClampRatioZeroKeepsTheMeasuredCurrentRow();
  PlanChainingClampRatioBlendsAtEveryDim();
  PlanChainingFirstRequestCarriesTheZeroFillHistory();
  PlanChainingResetDropsTheChainSource();
  PlanChainingBelowEightCopiesThePreviousWindowRows();
  PlanChainingSecondReplanCopiesTheChainedRows();
  PlanChainingPerPlanRetargetsTheRootBlockOnly();
  WindowTraceRoundTrip();
  WindowTraceRecordsACycleWithNoAcceptedPlan();
  WindowTraceRespectsCycleTraceRecords();
  RetainedWindowIsLoggedWithoutPlanChaining();
  WarmupActivateAndCurrentTickDecode();
  ReceiptMatchAndRejectionRules();
  LatestPendingSupersessionFallbackAndExhaustion();
  ResetAndSwitchCloseTheWorkerAndDrainOldWork();
  SourceAndIdentityGuards();
  WarmupFailuresFaultAndPreventRestart();
  WarmupIgnoresSourceAgeWhileTheCommandPathEnforcesIt();
  ExecutorFailuresAndCleanupReporting();
  RealSpawnedWorkerRoundTripAndExactCleanup(fixture_path, channel_path);
  FlowSamplerThroughSpawnedWorker(fixture_path, channel_path);
  FlowRequestGridIsRederivedByTheWorker(fixture_path, channel_path);
  GuidedRequestThroughSpawnedWorker(fixture_path, channel_path);
  VelocityCleanMaskParityThroughSpawnedWorker(fixture_path, channel_path);
  SpawnedWorkerSealedAssetTransport(fixture_path, channel_path);
  SpawnedWorkerNonblockingPartialSubmit(fixture_path, channel_path);
  RealStuckWorkerCleanupEscalates(fixture_path, stuck_channel_path);

  if (failures == 0) {
    std::cout << "diffusion runtime tests: all passed\n";
    return 0;
  }
  std::cerr << "diffusion runtime tests: " << failures << " failure(s)\n";
  return 1;
}
