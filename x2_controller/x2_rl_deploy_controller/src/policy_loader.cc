#include "x2_rl_deploy_controller/policy_loader.h"

#include "x2_rl_deploy_controller/runtime_policy_logic.h"

#include "x2_rl_deploy_controller/anchor_contract.h"
#include "x2_rl_deploy_controller/json_util.h"
#include "x2_rl_deploy_controller/native_profile.h"
#include "x2_rl_deploy_controller/joint_pose_bundle.h"
#include "x2_rl_deploy_controller/joint_pose_observation.h"
#include "x2_rl_deploy_controller/robot_model.h"
#include "x2_rl_deploy_controller/ort_value_guard.h"
#include "x2_rl_deploy_controller/ort_session_options.h"
#include "x2_rl_deploy_controller/tracking_adapter.h"
#include "x2_rl_deploy_controller/vendor_tracking_adapter.h"
#include "x2_rl_deploy_controller/velocity_adapter.h"

#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <set>

namespace
{
class Sha256
{
 public:
  void Update(const uint8_t *data, size_t length)
  {
    bits_ += static_cast<uint64_t>(length) * 8U;
    while (length) { const size_t n = std::min(length, block_.size() - used_); std::copy(data, data + n, block_.begin() + static_cast<std::ptrdiff_t>(used_)); used_ += n; data += n; length -= n; if (used_ == block_.size()) { Transform(block_.data()); used_ = 0; } }
  }
  std::string FinalHex()
  {
    const uint64_t bits = bits_; const uint8_t one = 0x80, zero = 0; Update(&one, 1); while (used_ != 56) Update(&zero, 1);
    uint8_t len[8]; for (int i = 0; i < 8; ++i) len[i] = static_cast<uint8_t>(bits >> (56 - 8 * i)); Update(len, sizeof(len));
    std::ostringstream out; for (uint32_t word : state_) for (int shift = 24; shift >= 0; shift -= 8) out << std::hex << std::setw(2) << std::setfill('0') << ((word >> shift) & 0xffU); return out.str();
  }
 private:
  static uint32_t R(uint32_t v, int n) { return (v >> n) | (v << (32 - n)); }
  void Transform(const uint8_t *p)
  {
    static constexpr uint32_t k[64] = {
      0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
      0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
      0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
      0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
      0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
      0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
      0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
      0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U};
    uint32_t w[64]; for (int i=0;i<16;++i) w[i]=(uint32_t(p[4*i])<<24)|(uint32_t(p[4*i+1])<<16)|(uint32_t(p[4*i+2])<<8)|p[4*i+3];
    for (int i=16;i<64;++i) { const uint32_t s0=R(w[i-15],7)^R(w[i-15],18)^(w[i-15]>>3),s1=R(w[i-2],17)^R(w[i-2],19)^(w[i-2]>>10); w[i]=w[i-16]+s0+w[i-7]+s1; }
    uint32_t a=state_[0],b=state_[1],c=state_[2],d=state_[3],e=state_[4],f=state_[5],g=state_[6],h=state_[7];
    for(int i=0;i<64;++i){const uint32_t s1=R(e,6)^R(e,11)^R(e,25),ch=(e&f)^((~e)&g),t1=h+s1+ch+k[i]+w[i],s0=R(a,2)^R(a,13)^R(a,22),maj=(a&b)^(a&c)^(b&c),t2=s0+maj;h=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2;}
    state_[0]+=a;state_[1]+=b;state_[2]+=c;state_[3]+=d;state_[4]+=e;state_[5]+=f;state_[6]+=g;state_[7]+=h;
  }
  std::array<uint32_t,8> state_{{0x6a09e667U,0xbb67ae85U,0x3c6ef372U,0xa54ff53aU,0x510e527fU,0x9b05688cU,0x1f83d9abU,0x5be0cd19U}};
  std::array<uint8_t,64> block_{}; size_t used_{0}; uint64_t bits_{0};
};

bool Fail(std::string *error, const std::string &text) { if (error) *error = text; return false; }

bool CpuSessionOptions(bool set_inter_op, Ort::SessionOptions *options, std::string *error)
{
  OrtSessionOptionsConfig config;
  config.intra_op_threads = 1;
  if (set_inter_op) config.inter_op_threads = 1;
  config.graph_optimization_level = GraphOptimizationLevel::ORT_ENABLE_EXTENDED;
  config.execution_provider = OrtExecutionProviderConfig{};
  return CreateOrtSessionOptions(config, options, error);
}
bool ReadModel(const std::string &path, std::vector<unsigned char> *bytes, std::string *hash, std::string *error)
{
  std::ifstream f(path, std::ios::binary); if (!f) return Fail(error, "cannot read ONNX model: " + path);
  f.seekg(0, std::ios::end); const std::streamoff size = f.tellg(); f.seekg(0);
  if (size <= 0) return Fail(error, "ONNX model is empty: " + path);
  if (static_cast<uint64_t>(size) > 1024ULL * 1024ULL * 1024ULL) return Fail(error, "ONNX model exceeds the 1 GiB loader bound: " + path);
  bytes->resize(static_cast<size_t>(size)); f.read(reinterpret_cast<char *>(bytes->data()), size);
  if (!f) return Fail(error, "cannot read ONNX model: " + path);
  Sha256 sha; sha.Update(bytes->data(), bytes->size()); *hash = sha.FinalHex(); return true;
}
bool FloatTensor(const Ort::Session &session, size_t index, bool input, const std::vector<int64_t> &shape, std::string *error)
{
  const Ort::TypeInfo type_info = input ? session.GetInputTypeInfo(index) : session.GetOutputTypeInfo(index);
  const auto info = type_info.GetTensorTypeAndShapeInfo();
  if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) return Fail(error, std::string(input ? "input" : "output") + " " + std::to_string(index) + " must be float32");
  if (info.GetShape() != shape) return Fail(error, std::string(input ? "input" : "output") + " " + std::to_string(index) + " shape is unsupported");
  return true;
}
std::map<std::string,std::string> Metadata(const Ort::Session &session)
{
  Ort::AllocatorWithDefaultOptions a; std::map<std::string,std::string> m;
  for (const auto &key : session.GetModelMetadata().GetCustomMetadataMapKeysAllocated(a)) { auto value=session.GetModelMetadata().LookupCustomMetadataMapAllocated(key.get(),a); if(value) m[key.get()]=value.get(); }
  return m;
}
std::vector<std::string> Names(const Ort::Session &session, bool input)
{
  Ort::AllocatorWithDefaultOptions allocator;
  std::vector<std::string> result;
  const size_t n = input ? session.GetInputCount() : session.GetOutputCount();
  result.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    result.emplace_back(input ? session.GetInputNameAllocated(i, allocator).get()
                              : session.GetOutputNameAllocated(i, allocator).get());
  }
  return result;
}
bool AllFinite(const Ort::Value &value)
{
  if (!value.IsTensor()) return false;
  const auto info = value.GetTensorTypeAndShapeInfo();
  if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) return false;
  const float *data = value.GetTensorData<float>();
  for (size_t i = 0; i < info.GetElementCount(); ++i) if (!std::isfinite(data[i])) return false;
  return true;
}
std::vector<std::string> Split(const std::string &s)
{
  std::vector<std::string> out; std::istringstream stream(s); std::string item; while(std::getline(stream,item,',')){ while(!item.empty() && std::isspace(static_cast<unsigned char>(item.front()))) item.erase(item.begin()); while(!item.empty() && std::isspace(static_cast<unsigned char>(item.back()))) item.pop_back(); if(!item.empty()) out.push_back(item); } return out;
}
bool ValidateTracking(LoadedPolicy *loaded, std::string *error)
{ const auto &in=loaded->input_names; const auto &out=loaded->output_names;
  static const std::vector<std::string> expected_in{"obs","time_step"}; static const std::vector<std::string> expected_out{"actions","joint_pos","joint_vel","body_pos_w","body_quat_w","body_lin_vel_w","body_ang_vel_w"};
  if(in!=expected_in || out!=expected_out) return Fail(error,"tracking ONNX names must be [obs,time_step] and the supported embedded-reference outputs");
  const auto meta=Metadata(*loaded->session);
  const MetadataCompatibilityProfile profile = loaded->spec.mode == ResolvedPolicyMode::NAMED
      ? MetadataCompatibilityProfile::REQUIRE_EXPORTED_OBSERVATION_CONTRACT
      : MetadataCompatibilityProfile::LEGACY_X2_OBSERVATION_V1;
  if(!ParsePolicyMetadata(meta,&loaded->metadata,error,profile)) return false;
  if(!ObservationPlan::CompileTracking(loaded->metadata,&loaded->observation_plan,error)) return false;
  const int n=static_cast<int>(loaded->metadata.joint_names.size());
  {
    AnchorContract contract;
    if(!ResolveAnchorContract(meta, loaded->observation_plan.requirements().reference_anchor_orientation, &contract, error)) return false;
    // The anchor frame and the physical IMU behind base_ang_vel both come from the same
    // resolved contract; the loader reports them so --check-config cannot disagree with the
    // adapter (which re-resolves the identical inputs in TrackingAdapter::Validate).
    if(!RejectTorsoImuGravity(contract, loaded->observation_plan.requirements().projected_gravity, error)) return false;
    loaded->anchor_body_name = contract.body_name;
    loaded->anchor_body_index = contract.body_index;
    loaded->anchor_orientation_source = contract.orientation_source;
    loaded->base_ang_vel_source = ImuSourceName(contract.imu_source);
    loaded->body_names = meta.find("body_names") != meta.end() ? Split(meta.at("body_names")) : std::vector<std::string>{};
  }
  if(!FloatTensor(*loaded->session,0,true,{1,loaded->observation_plan.total_width()},error)||!FloatTensor(*loaded->session,1,true,{1,1},error)||!FloatTensor(*loaded->session,0,false,{1,n},error)||!FloatTensor(*loaded->session,1,false,{1,n},error)||!FloatTensor(*loaded->session,2,false,{1,n},error)) return false;
  const int b=static_cast<int>(loaded->body_names.size());
  if(b<=0) return Fail(error,"tracking body_names must be present for embedded reference output validation");
  for(size_t i=3;i<7;++i) if(!FloatTensor(*loaded->session,i,false,{1,b,i==4?4:3},error)) return false;
  std::vector<float> zero(static_cast<size_t>(loaded->observation_plan.total_width()),0.0F); float ts=static_cast<float>(loaded->spec.start_frame); int64_t os[]={1,loaded->observation_plan.total_width()}, ts_shape[]={1,1}; auto mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
  std::array<Ort::Value,2> values{Ort::Value::CreateTensor<float>(mem,zero.data(),zero.size(),os,2),Ort::Value::CreateTensor<float>(mem,&ts,1,ts_shape,2)}; std::vector<const char*> ins{"obs","time_step"}; std::vector<const char*> outs; for(const auto &s:out) outs.push_back(s.c_str());
  try { auto results=loaded->session->Run(Ort::RunOptions{nullptr},ins.data(),values.data(),2,outs.data(),outs.size());
    if (results.size() != 7) return Fail(error, "tracking CPU probe returned wrong output count");
    const std::vector<std::vector<int64_t>> shapes{{1,n},{1,n},{1,n},{1,b,3},{1,b,4},{1,b,3},{1,b,3}};
    for (size_t i = 0; i < results.size(); ++i) if (!ValidateActualFloatTensor(results[i], shapes[i], "tracking probe output " + std::to_string(i), error) || !AllFinite(results[i])) return Fail(error,"tracking CPU probe produced an invalid or non-finite output");
    // Post-probe validation: the reference anchor quaternion at the resolved body index
    // must be valid (ExtractReferenceQuaternion rejects zero/degenerate/non-finite).
    // AllFinite above passes for a zero-filled quaternion table, so the additional
    // check catches degenerate reference anchors that would silently produce NaN
    // yaw alignment or degenerate anchor observations at runtime.
    if (loaded->anchor_body_index >= 0) {
      Eigen::Map<const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
          body_quat_map(results[4].GetTensorData<float>(), b, 4);
      Eigen::Quaternionf ref_q;
      std::string ref_q_error;
      // The probe body rows match the metadata body_names order; the anchor_body_index
      // was resolved from that same ordering above.
      if (!ExtractReferenceQuaternion(body_quat_map, loaded->anchor_body_index, &ref_q, &ref_q_error)) {
        return Fail(error, "tracking CPU probe reference quaternion is invalid (body index " +
                           std::to_string(loaded->anchor_body_index) + "): " + ref_q_error);
      }
    }
  } catch(const Ort::Exception &e) { return Fail(error,"tracking CPU probe failed: "+std::string(e.what())); }
  loaded->input_name="obs"; loaded->time_step_name="time_step"; loaded->output_name="actions"; return true;
}
bool ValidateVendor(LoadedPolicy *loaded, std::string *error)
{
  int start=0; if(!LoadVendorTrackingMetadata(loaded->spec.vendor_config_path,&loaded->metadata,&start,&loaded->vendor_end_frame,&loaded->vendor_warmup_frames,error)) return false;
  if(loaded->spec.start_frame!=start || loaded->spec.frames_per_tick!=1.0) return Fail(error,"vendor sidecar timing conflicts with SDK-authoritative motion config");
  const std::vector<std::string> ins{"obs","time_step"}, outs{"actions","joint_pos","joint_vel","body_pos_w","body_quat_w","body_lin_vel_w","body_ang_vel_w"}; if(loaded->input_names!=ins||loaded->output_names!=outs) return Fail(error,"vendor ONNX names do not match the SDK contract");
  const int n=29; if(!FloatTensor(*loaded->session,0,true,{1,151},error)||!FloatTensor(*loaded->session,1,true,{1,1},error)) return false; for(size_t i=0;i<3;++i) if(!FloatTensor(*loaded->session,i,false,{1,n},error)) return false;
  std::vector<float> zero(151,0.0F); float ts=static_cast<float>(start); int64_t os[]={1,151},tss[]={1,1}; auto mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault); std::array<Ort::Value,2> values{Ort::Value::CreateTensor<float>(mem,zero.data(),zero.size(),os,2),Ort::Value::CreateTensor<float>(mem,&ts,1,tss,2)}; const char *in[]={"obs","time_step"}; const char *out[]={"actions","joint_pos","joint_vel"};
  try { auto results=loaded->session->Run(Ort::RunOptions{nullptr},in,values.data(),2,out,3);
    if (results.size() != 3) return Fail(error, "vendor CPU probe returned wrong output count");
    for (size_t i = 0; i < results.size(); ++i) if (!ValidateActualFloatTensor(results[i], {1, n}, "vendor probe output " + std::to_string(i), error) || !AllFinite(results[i])) return Fail(error,"vendor CPU probe produced an invalid or non-finite output");
  } catch(const Ort::Exception &e) { return Fail(error,"vendor CPU probe failed: "+std::string(e.what())); }
  loaded->input_name="obs"; loaded->time_step_name="time_step"; loaded->output_name="actions"; return true;
}

/// The reference-free joint-pose tracker: one `[obs] -> [actions]` graph, a 226-wide actor
/// observation, and no embedded reference.  The closure already opened the graph to check its own
/// `motion_lookahead_steps` declaration and returned those exact bytes, so the session below is
/// created from the checked payload and the same declaration is never re-derived from a second
/// file.  The metadata stays the authority for joints, gains, scales and the anchor contract.
bool ValidateJointPoseTracking(LoadedPolicy *loaded, std::string *error)
{
  const std::vector<std::string> expected_in{"obs"};
  const std::vector<std::string> expected_out{"actions"};
  if (loaded->input_names != expected_in || loaded->output_names != expected_out) {
    return Fail(error, "joint-pose tracker ONNX names must be [obs] and [actions]");
  }
  const auto meta = Metadata(*loaded->session);
  if (!ParsePolicyMetadata(meta, &loaded->metadata, error,
                           MetadataCompatibilityProfile::REQUIRE_EXPORTED_OBSERVATION_CONTRACT)) {
    return false;
  }
  if (loaded->metadata.joint_names.size() != static_cast<std::size_t>(x2::joint_pose::kJointCount)) {
    return Fail(error, "joint-pose tracker declares " +
                           std::to_string(loaded->metadata.joint_names.size()) +
                           " joints, expected " + std::to_string(x2::joint_pose::kJointCount));
  }
  if (!x2::joint_pose::CompileReferenceFreeTracking(loaded->metadata,
                                                    loaded->joint_pose.contract.lookahead_steps,
                                                    &loaded->observation_plan, error)) {
    return false;
  }
  {
    AnchorContract contract;
    if (!ResolveAnchorContract(meta, loaded->observation_plan.requirements().reference_anchor_orientation,
                               &contract, error)) {
      return false;
    }
    if (!RejectTorsoImuGravity(contract, loaded->observation_plan.requirements().projected_gravity, error)) {
      return false;
    }
    loaded->anchor_body_name = contract.body_name;
    loaded->anchor_body_index = contract.body_index;
    loaded->anchor_orientation_source = contract.orientation_source;
    loaded->base_ang_vel_source = ImuSourceName(contract.imu_source);
    loaded->body_names = meta.find("body_names") != meta.end() ? Split(meta.at("body_names"))
                                                               : std::vector<std::string>{};
  }
  const int n = static_cast<int>(loaded->metadata.joint_names.size());
  if (!FloatTensor(*loaded->session, 0, true, {1, x2::joint_pose::kObservationDim}, error) ||
      !FloatTensor(*loaded->session, 0, false, {1, n}, error)) {
    return false;
  }
  std::vector<float> zero(static_cast<std::size_t>(x2::joint_pose::kObservationDim), 0.0F);
  int64_t shape[] = {1, x2::joint_pose::kObservationDim};
  auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  auto input = Ort::Value::CreateTensor<float>(memory, zero.data(), zero.size(), shape, 2);
  const char *input_name = "obs";
  const char *output_name = "actions";
  try {
    auto results = loaded->session->Run(Ort::RunOptions{nullptr}, &input_name, &input, 1, &output_name, 1);
    if (results.size() != 1 ||
        !ValidateActualFloatTensor(results[0], {1, n}, "joint-pose tracker probe output", error) ||
        !AllFinite(results[0])) {
      return Fail(error, "joint-pose tracker CPU probe produced an invalid or non-finite output");
    }
  } catch (const Ort::Exception &e) {
    return Fail(error, "joint-pose tracker CPU probe failed: " + std::string(e.what()));
  }
  loaded->input_name = "obs";
  loaded->output_name = "actions";
  return true;
}
}  // namespace

bool LoadStandingPolicy(const HardwareConfig &config, const std::shared_ptr<Ort::Env> &environment, LoadedPolicy *loaded, std::string *error)
{
  ResolvedPolicySpec spec; spec.name="standing"; spec.model_path=config.policy.path; spec.family=PolicyFamily::VELOCITY; spec.mode=ResolvedPolicyMode::LEGACY; spec.effective_gain_multiplier=config.policy.gain_multiplier; spec.gain_source="standing configuration";
  // Standing is the distinct one-input velocity family, not embedded tracking.
  if (!loaded || !environment) return Fail(error, "loader requires output and ORT environment");
  *loaded = LoadedPolicy{};
  loaded->spec = spec;
  std::string hash; if(!ReadModel(spec.model_path,&loaded->model_bytes,&hash,error)) return false; loaded->spec.model_sha256=hash;
  try {
    Ort::SessionOptions options;
    std::string options_error;
    if (!CpuSessionOptions(false, &options, &options_error)) {
      return Fail(error, "standing ONNX options failed: " + options_error);
    }
    loaded->session = std::make_unique<Ort::Session>(*environment, loaded->model_bytes.data(), loaded->model_bytes.size(), options);
  } catch(const Ort::Exception &e) { return Fail(error,"standing ONNX load failed (external-data, recurrent, or custom contracts are unsupported): "+std::string(e.what())); }
  loaded->input_names=Names(*loaded->session,true); loaded->output_names=Names(*loaded->session,false); if(loaded->input_names.size()!=1||loaded->output_names.size()!=1||loaded->input_names[0]!=config.policy.expect_input||loaded->output_names[0]!=config.policy.expect_output) return Fail(error,"standing ONNX input/output names do not match config");
  if (!ParsePolicyMetadata(Metadata(*loaded->session), &loaded->metadata, error)) return false;
  VelocityAdapter adapter;
  adapter.Init(loaded->metadata, config.policy.expect_input, config.policy.expect_output);
  if (!adapter.Validate(error)) return false;
  // The actor input width and the action width are the export's own layout, both derived from its
  // metadata: 102 for the six standing terms, 105 when the export appends the tennis `ball_pos`
  // term, 112 for the tennis history layout whose `ball_hist_pelvis` term and 29-name action order
  // make the action vector 29 wide instead of the 31 joints.  Validate() above refused every other
  // layout, so `obs_width` is the one the adapter assembles and `action_width` is the one the
  // adapter's `actions` term carries.  The tensor shapes are checked against those two values; they
  // are never read back to define them.
  const int obs_width = VelocityObservationWidth(loaded->metadata);
  const int action_width = PolicyActionWidth(loaded->metadata);
  if (!FloatTensor(*loaded->session, 0, true, {1, obs_width}, error) ||
      !FloatTensor(*loaded->session, 0, false, {1, action_width}, error)) return false;
  std::vector<float> zero(static_cast<size_t>(obs_width),0.0F); int64_t shape[]={1,obs_width}; auto mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault); auto input=Ort::Value::CreateTensor<float>(mem,zero.data(),zero.size(),shape,2); const char *name=loaded->input_names[0].c_str();
  const char *out=loaded->output_names[0].c_str(); try { auto result=loaded->session->Run(Ort::RunOptions{nullptr},&name,&input,1,&out,1); if(result.size()!=1 || !ValidateActualFloatTensor(result[0], {1, action_width}, "standing probe output", error) || !AllFinite(result[0])) return Fail(error,"standing CPU probe produced an invalid or non-finite output"); } catch(const Ort::Exception &e) { return Fail(error,"standing CPU probe failed: "+std::string(e.what())); }
  loaded->input_name=loaded->input_names[0]; loaded->output_name=loaded->output_names[0]; return true;
}

bool LoadStandingOverridePolicy(const HardwareConfig &config,
                               const std::shared_ptr<Ort::Env> &environment,
                               LoadedPolicy *loaded, std::string *error)
{
  if (config.standing_policy.path.empty()) {
    return Fail(error, "standing_policy is not configured");
  }
  ResolvedPolicySpec spec;
  spec.name = "standing_carry";
  spec.model_path = config.standing_policy.path;
  spec.family = PolicyFamily::VELOCITY;
  spec.mode = ResolvedPolicyMode::LEGACY;
  spec.effective_gain_multiplier = config.standing_policy.gain_multiplier;
  spec.gain_source = "standing_policy configuration";
  if (!loaded || !environment) return Fail(error, "loader requires output and ORT environment");
  *loaded = LoadedPolicy{};
  loaded->spec = spec;
  std::string hash;
  if (!ReadModel(spec.model_path, &loaded->model_bytes, &hash, error)) return false;
  loaded->spec.model_sha256 = hash;
  // Same construction and probe as the standing load: the lane the operator engages is the same
  // lane, only the weights differ.  The differences live in the two checks below.
  try {
    Ort::SessionOptions options;
    std::string options_error;
    if (!CpuSessionOptions(false, &options, &options_error)) {
      return Fail(error, "standing_policy ONNX options failed: " + options_error);
    }
    loaded->session = std::make_unique<Ort::Session>(*environment, loaded->model_bytes.data(),
                                                     loaded->model_bytes.size(), options);
  } catch (const Ort::Exception &e) {
    return Fail(error, "standing_policy ONNX load failed: " + std::string(e.what()));
  }
  loaded->input_names = Names(*loaded->session, true);
  loaded->output_names = Names(*loaded->session, false);
  if (loaded->input_names.size() != 1 || loaded->output_names.size() != 1 ||
      loaded->input_names[0] != config.standing_policy.expect_input ||
      loaded->output_names[0] != config.standing_policy.expect_output) {
    return Fail(error, "standing_policy ONNX input/output names do not match config");
  }
  if (!ParsePolicyMetadata(Metadata(*loaded->session), &loaded->metadata, error)) return false;
  VelocityAdapter adapter;
  adapter.Init(loaded->metadata, config.standing_policy.expect_input,
               config.standing_policy.expect_output);
  if (!adapter.Validate(error)) return false;
  // This lane is the plain standing contract.  A ball term would make it a tennis export, whose
  // observation the standing lane does not build, and a named action subset would leave joints to
  // the operator hold that `a`+3 is supposed to command: both are refused here, by name, rather
  // than surfacing as a width mismatch on the first engage.
  if (VelocityObservationDeclaresBallTerm(loaded->metadata)) {
    return Fail(error, "standing_policy export declares a ball term: that is a tennis export, "
                       "which the 'a' then 't' lane already loads");
  }
  if (PolicyActionWidth(loaded->metadata) !=
      static_cast<int>(loaded->metadata.joint_names.size())) {
    return Fail(error, "standing_policy export must command every joint ('actions' width equals "
                       "the joint count); a named action subset is a tennis layout");
  }
  const int obs_width = VelocityObservationWidth(loaded->metadata);
  const int action_width = PolicyActionWidth(loaded->metadata);
  if (!FloatTensor(*loaded->session, 0, true, {1, obs_width}, error) ||
      !FloatTensor(*loaded->session, 0, false, {1, action_width}, error)) {
    return false;
  }
  std::vector<float> zero(static_cast<size_t>(obs_width), 0.0F);
  int64_t shape[] = {1, obs_width};
  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  auto input = Ort::Value::CreateTensor<float>(mem, zero.data(), zero.size(), shape, 2);
  const char *name = loaded->input_names[0].c_str();
  const char *out = loaded->output_names[0].c_str();
  try {
    auto result = loaded->session->Run(Ort::RunOptions{nullptr}, &name, &input, 1, &out, 1);
    if (result.size() != 1 ||
        !ValidateActualFloatTensor(result[0], {1, action_width}, "standing_policy probe output", error) ||
        !AllFinite(result[0])) {
      return Fail(error, "standing_policy CPU probe produced an invalid or non-finite output");
    }
  } catch (const Ort::Exception &e) {
    return Fail(error, "standing_policy CPU probe failed: " + std::string(e.what()));
  }
  loaded->input_name = loaded->input_names[0];
  loaded->output_name = loaded->output_names[0];
  return true;
}

bool LoadResolvedPolicy(const ResolvedPolicySpec &spec, const HardwareConfig &config, const std::shared_ptr<Ort::Env> &environment, LoadedPolicy *loaded, std::string *error)
{
  if (spec.family == PolicyFamily::JOINT_POSE_TRACKING) {
    if (!loaded || !environment) return Fail(error, "loader requires output and ORT environment");
    *loaded = LoadedPolicy{};
    loaded->spec = spec;
    if (spec.bundle_directory.empty() || spec.descriptor_path.empty()) {
      return Fail(error, "joint-pose bundle resolution did not name a descriptor inside its directory");
    }
    // No measured-state, launch-mode or admission gate: the family's descriptor states nothing
    // about the state source by decision of record.  Only the bundle's own closure is checked.
    try {
      if (!x2::joint_pose::LoadJointPoseBundleClosure(spec.descriptor_path, spec.bundle_directory,
                                                      &loaded->joint_pose, error)) {
        *loaded = LoadedPolicy{};
        return false;
      }
      loaded->spec.model_sha256 = loaded->joint_pose.descriptor_sha256;
      // The session is created from the exact tracker bytes the closure verified and hashed; the
      // lookahead declaration was already checked there and is not re-read from a second file.
      Ort::SessionOptions options;
      std::string options_error;
      if (!CpuSessionOptions(false, &options, &options_error)) {
        return Fail(error, "joint-pose ONNX options failed: " + options_error);
      }
      loaded->session = std::make_unique<Ort::Session>(
          *environment, loaded->joint_pose.tracker_bytes.data(), loaded->joint_pose.tracker_bytes.size(),
          options);
      loaded->input_names = Names(*loaded->session, true);
      loaded->output_names = Names(*loaded->session, false);
      return ValidateJointPoseTracking(loaded, error);
    } catch (const std::exception &exception) {
      *loaded = LoadedPolicy{};
      return Fail(error, "malformed joint-pose bundle: " + std::string(exception.what()));
    }
  }
  (void)config; if(!loaded || !environment) return Fail(error,"loader requires output and ORT environment"); *loaded=LoadedPolicy{}; loaded->spec=spec; std::string actual_hash; if(!ReadModel(spec.model_path,&loaded->model_bytes,&actual_hash,error)) return false; if(!spec.model_sha256.empty()&&spec.model_sha256!=actual_hash) return Fail(error,"model bytes changed after policy resolution"); loaded->spec.model_sha256=actual_hash;
  try {
    Ort::SessionOptions options;
    std::string options_error;
    if (!CpuSessionOptions(false, &options, &options_error)) {
      return Fail(error, "ONNX options failed: " + options_error);
    }
    loaded->session = std::make_unique<Ort::Session>(*environment, loaded->model_bytes.data(), loaded->model_bytes.size(), options);
  } catch(const Ort::Exception &e) { return Fail(error,"ONNX load failed (external-data, recurrent, or custom contracts are unsupported): "+std::string(e.what())); }
  loaded->input_names=Names(*loaded->session,true); loaded->output_names=Names(*loaded->session,false);
  if (spec.family == PolicyFamily::VELOCITY) return Fail(error, "LoadResolvedPolicy does not accept velocity policies; use LoadStandingPolicy");
  if (spec.family == PolicyFamily::TRACKING) return ValidateTracking(loaded, error);
  return ValidateVendor(loaded, error);
}

bool PrepareControllerLaunch(const std::string &config_path, const std::string &tracking_policy,
                             const std::string &policy_dir, PreparedLaunch *prepared,
                             std::string *error)
{
  if (prepared == nullptr || error == nullptr) return false;
  *prepared = PreparedLaunch{};
  prepared->named_policy_mode = !tracking_policy.empty();
  if (prepared->named_policy_mode) {
    if (!LoadHardwareConfigBase(config_path, &prepared->config_load)) {
      *error = prepared->config_load.errors.empty() ? "config parse failed" : prepared->config_load.errors.front();
      return false;
    }
    if (!ResolveNamedPolicy(prepared->config_load.config, tracking_policy, policy_dir,
                            &prepared->selected_policy_spec, error)) return false;
  } else {
    if (!LoadHardwareConfig(config_path, &prepared->config_load)) {
      *error = prepared->config_load.errors.empty() ? "config parse failed" : prepared->config_load.errors.front();
      return false;
    }
  }
  prepared->environment = std::make_shared<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "prepared_policy_launch");
  prepared->standing = std::make_unique<LoadedPolicy>();
  if (!LoadStandingPolicy(prepared->config_load.config, prepared->environment, prepared->standing.get(), error)) return false;
  // The optional 'a'+3 override.  Loaded here, beside the standing policy, so --check-config, the
  // release gates and the runtime all validate the same bytes under the same loader.
  if (!prepared->config_load.config.standing_policy.path.empty()) {
    prepared->standing_override = std::make_unique<LoadedPolicy>();
    if (!LoadStandingOverridePolicy(prepared->config_load.config, prepared->environment,
                                    prepared->standing_override.get(), error)) {
      return false;
    }
  }
  if (prepared->named_policy_mode) {
    auto selected = std::make_unique<LoadedPolicy>();
    if (!LoadResolvedPolicy(prepared->selected_policy_spec, prepared->config_load.config, prepared->environment, selected.get(), error)) return false;
    if (prepared->selected_policy_spec.family == PolicyFamily::TRACKING) prepared->tracking = std::move(selected);
    else if (prepared->selected_policy_spec.family == PolicyFamily::JOINT_POSE_TRACKING) prepared->joint_pose = std::move(selected);
    else prepared->vendor = std::move(selected);
  } else {
    std::vector<ResolvedPolicySpec> specs;
    std::vector<std::string> warnings;
    if (!ResolveLegacyPolicySpecs(prepared->config_load.config, &specs, &warnings, error)) return false;
    prepared->config_load.warnings.insert(prepared->config_load.warnings.end(), warnings.begin(), warnings.end());
    for (const auto &spec : specs) {
      if (spec.family == PolicyFamily::VELOCITY) continue;
      auto loaded = std::make_unique<LoadedPolicy>();
      if (!LoadResolvedPolicy(spec, prepared->config_load.config, prepared->environment, loaded.get(), error)) return false;
      if (spec.family == PolicyFamily::TRACKING) prepared->tracking = std::move(loaded);
      else prepared->vendor = std::move(loaded);
    }
  }
  std::vector<const LoadedPolicy *> views;
  views.push_back(prepared->standing.get());
  if (prepared->tracking) views.push_back(prepared->tracking.get());
  if (prepared->vendor) views.push_back(prepared->vendor.get());
  if (prepared->joint_pose) views.push_back(prepared->joint_pose.get());
  prepared->command_ready = ValidateLoadedPoliciesCommandReady(prepared->config_load.config, views,
                                                                 &prepared->command_reasons);
  return true;
}

int LoadedPolicyObservationWidth(const LoadedPolicy &loaded)
{
  if (loaded.spec.family == PolicyFamily::VELOCITY) return VelocityObservationWidth(loaded.metadata);
  if (loaded.spec.family == PolicyFamily::JOINT_POSE_TRACKING) return loaded.observation_plan.total_width();
  if (loaded.spec.family == PolicyFamily::TRACKING) return loaded.observation_plan.total_width();
  return VendorTrackingAdapter::ObsSize(static_cast<int>(loaded.metadata.joint_names.size()));
}

bool ValidateLoadedPoliciesCommandReady(const HardwareConfig &config,
                                       const std::vector<const LoadedPolicy *> &loaded,
                                       std::vector<std::string> *reasons)
{
  if (reasons == nullptr) return false;
  reasons->clear();
  HardwareConfigAllowsCommand(config, reasons);
  std::map<std::string, bool> robot_joints;
  for (const auto &[area, infos] : robot_model) {
    (void)area;
    for (const auto &info : infos) robot_joints[info.name] = true;
  }
  for (const auto *policy : loaded) {
    if (policy == nullptr) continue;
    for (const auto &name : policy->metadata.joint_names) {
      if (!robot_joints.count(name)) reasons->push_back("policy '" + policy->spec.name + "' joint '" + name + "' is not in robot_model.h");
    }
  }
  for (const auto *policy : loaded) {
    if (policy == nullptr) continue;
    // A policy that drives fewer actions than it has joints leaves the rest to the hold pose, and
    // only two settings fill one: `config` (the operator's own entries, checked below) and
    // `native_joint_default` (the vendor's measured pose, whose load and per-joint coverage the
    // native-profile branch below already refuses when missing).  In any other setting the first
    // inference tick faults in BuildAdapterTarget with "no hold target is configured", after
    // engagement -- 0.5 s into a live engagement is too late to learn that the 29-action export
    // cannot be held, so the load refuses it.
    const int action_width = PolicyActionWidth(policy->metadata);
    const int joint_count = static_cast<int>(policy->metadata.joint_names.size());
    if (action_width == joint_count) continue;
    const std::string &pose_source = config.joint_default.pose_source;
    if (pose_source == "config" || pose_source == "native_joint_default") continue;
    reasons->push_back("policy '" + policy->spec.name + "' drives " + std::to_string(action_width) +
                       " of " + std::to_string(joint_count) +
                       " joints, so the other joints are held at the hold pose, and "
                       "joint_default.pose_source '" + pose_source +
                       "' fills none (set it to 'config' with a pose entry per joint, or to "
                       "'native_joint_default')");
  }
  if (!config.joint_lock.angle.empty()) {
    // A locked joint is read from the config, not from the sensor, so a name the export does not
    // carry would silently do nothing - the joint would keep its measurement and its position
    // loop.  Refuse instead: an operator who wrote the key wants it applied.
    for (const auto *policy : loaded) {
      if (policy == nullptr) continue;
      const auto &names = policy->metadata.joint_names;
      for (const auto &[name, angle] : config.joint_lock.angle) {
        (void)angle;
        if (std::find(names.begin(), names.end(), name) == names.end()) {
          reasons->push_back("joint_lock names '" + name + "', which is not a joint of policy '" +
                             policy->spec.name + "'");
        }
      }
    }
  }
  if (!HardwareConfigNeedsNativeProfile(config)) {
    if (config.joint_default.pose_source == "config") {
      // Fail closed here, not at the first JOINT_DEFAULT tick: a partially specified hold pose must
      // never reach a running robot.
      for (const auto *policy : loaded) {
        if (policy == nullptr) continue;
        for (const auto &name : policy->metadata.joint_names) {
          if (!config.joint_default.pose.count(name)) {
            reasons->push_back("joint_default.pose misses policy '" + policy->spec.name +
                               "' joint '" + name + "'");
          }
        }
      }
    }
    return reasons->empty();
  }
  NativeProfileLoad native;
  if (!LoadNativeProfile(config.profile.path, &native)) {
    for (const auto &error : native.errors) reasons->push_back("native profile: " + error);
    return false;
  }
  for (const auto *policy : loaded) {
    if (policy == nullptr) continue;
    const std::vector<std::string> &policy_joints = policy->metadata.joint_names;
    if (config.damping.source == "native_profile") {
      for (const auto &name : NativeProfileMissingJoints(native.profile.damping, policy_joints))
        reasons->push_back("native damping profile misses policy '" + policy->spec.name + "' joint '" + name + "'");
    }
    if (config.joint_default.gain_source == "native_profile" || config.joint_default.pose_source == "native_joint_default") {
      for (const auto &name : NativeProfileMissingJoints(native.profile.joint_default, policy_joints))
        reasons->push_back("native joint_default profile misses policy '" + policy->spec.name + "' joint '" + name + "'");
    }
  }
  return reasons->empty();
}

bool ValidateLoadedPoliciesCommandReady(const HardwareConfig &config,
                                       const std::vector<LoadedPolicy> &loaded,
                                       std::vector<std::string> *reasons)
{
  // Delegate to the pointer overload so check-config, the runtime launch, and the tests all
  // execute exactly one command-readiness implementation.
  std::vector<const LoadedPolicy *> views;
  views.reserve(loaded.size());
  for (const auto &policy : loaded) views.push_back(&policy);
  return ValidateLoadedPoliciesCommandReady(config, views, reasons);
}

std::string LoadedPolicyJson(const LoadedPolicy &loaded)
{
  if (loaded.spec.family == PolicyFamily::JOINT_POSE_TRACKING) {
    const x2::joint_pose::JointPoseBundlePayload &bundle = loaded.joint_pose;
    const x2::joint_pose::JointPoseBundleContract &contract = bundle.contract;
    // The family's descriptor has no state-source field, so this record states none either.
    std::ostringstream out;
    out << "{\"name\":" << JsonQuote(loaded.spec.name)
        << ",\"family\":" << JsonQuote(PolicyFamilyName(loaded.spec.family))
        << ",\"mode\":" << JsonQuote(ResolvedPolicyModeName(loaded.spec.mode))
        << ",\"model\":" << JsonQuote(loaded.spec.model_path)
        << ",\"sha256\":" << JsonQuote(bundle.descriptor_sha256)
        << ",\"obs_width\":" << contract.observation_dim
        << ",\"action_width\":" << contract.action_dim
        << ",\"bundle\":{\"descriptor_sha256\":" << JsonQuote(bundle.descriptor_sha256)
        << ",\"denoiser_sha256\":" << JsonQuote(bundle.denoiser_sha256)
        << ",\"stats_sha256\":" << JsonQuote(bundle.stats_sha256)
        << ",\"tracker_sha256\":" << JsonQuote(bundle.tracker_sha256)
        << ",\"recorded_reference_sha256\":" << JsonQuote(bundle.recorded_reference_sha256)
        << ",\"has_recorded_reference\":" << (bundle.has_recorded_reference ? "true" : "false")
        << ",\"closure_verified\":" << (bundle.closure_verified ? "true" : "false") << "}"
        << ",\"task\":{\"denoiser_identity\":" << JsonQuote(contract.task.denoiser_identity)
        << ",\"tracker_identity\":" << JsonQuote(contract.task.tracker_identity)
        << ",\"dataset_identity\":" << JsonQuote(contract.task.dataset_identity)
        << ",\"source_revision_x2\":" << JsonQuote(contract.task.source_revision_x2)
        << ",\"source_revision_mjlab\":" << JsonQuote(contract.task.source_revision_mjlab)
        << ",\"mode\":" << JsonQuote(contract.task.mode) << "}"
        << ",\"dimensions\":{\"channels\":" << contract.channels
        << ",\"window\":" << contract.window_rows << ",\"past\":" << contract.past_steps
        << ",\"lookahead_steps\":" << contract.lookahead_steps
        << ",\"joint\":" << contract.joint_count << ",\"action\":" << contract.action_dim
        << ",\"observation\":" << contract.observation_dim
        << ",\"control_period_seconds\":" << contract.control_period_seconds << "}"
        << ",\"sampler\":{\"method\":" << JsonQuote(x2::d5::SamplerMethodName(contract.sampler_method))
        << ",\"max_level\":" << contract.flow_grid.max_level
        << ",\"steps\":" << contract.flow_grid.steps << ",\"levels\":[";
    for (int index = 0; index <= contract.flow_grid.steps; ++index) {
      if (index) out << ',';
      out << contract.flow_grid.levels[static_cast<std::size_t>(index)];
    }
    out << "]}"
        << ",\"regeneration\":{\"period_ticks\":" << contract.period_ticks << "}"
        << ",\"defaults\":{\"max_source_age_seconds\":" << contract.max_source_age_seconds
        << ",\"history_gap_ticks\":" << contract.history_gap_ticks
        << ",\"exhaustion_fallback_ticks\":" << contract.exhaustion_fallback_ticks
        << ",\"yaw_jump_warn_deg\":" << contract.yaw_jump_warn_deg << "}"
        << ",\"joint_order\":[";
    for (std::size_t i = 0; i < loaded.metadata.joint_names.size(); ++i) {
      if (i) out << ',';
      out << JsonQuote(loaded.metadata.joint_names[i]);
    }
    out << "]}";
    return out.str();
  }
  std::ostringstream out; out << "{\"name\":" << JsonQuote(loaded.spec.name) << ",\"family\":" << JsonQuote(PolicyFamilyName(loaded.spec.family)) << ",\"mode\":" << JsonQuote(ResolvedPolicyModeName(loaded.spec.mode)) << ",\"model\":" << JsonQuote(loaded.spec.model_path) << ",\"sha256\":" << JsonQuote(loaded.spec.model_sha256) << ",\"obs_width\":";
  if (loaded.spec.family == PolicyFamily::VELOCITY) {
    out << VelocityObservationWidth(loaded.metadata);
  } else if (loaded.spec.family == PolicyFamily::TRACKING) {
    out << loaded.observation_plan.total_width();
  } else {
    out << 151;
  }
  out << ",\"action_width\":" << PolicyActionWidth(loaded.metadata)
      << ",\"gain_multiplier\":" << loaded.spec.effective_gain_multiplier
      << ",\"gain_source\":" << JsonQuote(loaded.spec.gain_source) << ",\"terms\":[";
  bool first = true;
  if (loaded.spec.family == PolicyFamily::VELOCITY) {
    int offset = 0;
    for (size_t i = 0; i < loaded.metadata.observation_names.size(); ++i) {
      const std::string &name = loaded.metadata.observation_names[i];
      const int width = loaded.metadata.term_sizes.at(name);
      if (!first) out << ',';
      first = false;
      out << "{\"name\":" << JsonQuote(name) << ",\"offset\":" << offset
          << ",\"width\":" << width << ",\"scale\":" << loaded.metadata.observation_terms_scale[i] << "}";
      offset += width;
    }
  } else for(const auto &term:loaded.observation_plan.terms()){if(!first)out<<',';first=false;out<<"{\"name\":"<<JsonQuote(term.exported_name)<<",\"offset\":"<<term.offset<<",\"width\":"<<term.width<<",\"scale\":"<<term.scale<<"}";}
  out << "]";

  // Truthful per-family diagnostics: ordered joint/default/action/gain vectors, exported and
  // effective KP/KD, preprocessing declarations, available hashes, motion parameters, and the
  // frame conventions. Unknown motion length/FPS is reported explicitly rather than invented.
  auto double_array = [&out](const std::vector<double> &values) {
    out << '[';
    for (size_t i = 0; i < values.size(); ++i) { if (i) out << ','; out << values[i]; }
    out << ']';
  };
  const PolicyMetadata &md = loaded.metadata;
  const double gain = loaded.spec.effective_gain_multiplier;
  out << ",\"joint_order\":[";
  for (size_t i = 0; i < md.joint_names.size(); ++i) { if (i) out << ','; out << JsonQuote(md.joint_names[i]); }
  out << "],\"default_joint_pos\":"; double_array(md.default_joint_pos);
  out << ",\"action_scale\":"; double_array(md.action_scale);
  out << ",\"exported_kp\":"; double_array(md.joint_stiffness);
  out << ",\"exported_kd\":"; double_array(md.joint_damping);
  {
    // Effective KP/KD are the exported gains scaled once by the resolved effective gain
    // multiplier, exactly as JointCommandPipeline applies them (BuildAdapterTarget).
    std::vector<double> effective_kp(md.joint_stiffness.size());
    std::vector<double> effective_kd(md.joint_damping.size());
    for (size_t i = 0; i < effective_kp.size(); ++i) effective_kp[i] = md.joint_stiffness[i] * gain;
    for (size_t i = 0; i < effective_kd.size(); ++i) effective_kd[i] = md.joint_damping[i] * gain;
    out << ",\"effective_kp\":"; double_array(effective_kp);
    out << ",\"effective_kd\":"; double_array(effective_kd);
  }
  // Preprocessing: the only supported profile is zero history, flattened current frame,
  // unbounded clip, and normalization baked inside the ONNX graph (no deploy-side noise/DR).
  out << ",\"preprocessing\":{\"history_length\":0,\"flatten_history\":true,\"clip\":\"[-inf,inf]\","
      << "\"embedded_normalization\":true,\"deploy_side_noise_or_dr\":false,"
      << "\"supported_observation_contract\":" << (md.has_supported_observation_contract ? "true" : "false") << "}";
  // Available hashes. The main hardware config is identified by path; a content hash for it
  // is not computed by the loader, so it is reported as unknown rather than fabricated.
  out << ",\"hashes\":{\"model_sha256\":" << JsonQuote(loaded.spec.model_sha256)
      << ",\"sidecar_sha256\":" << JsonQuote(loaded.spec.sidecar_sha256)
      << ",\"vendor_config_sha256\":" << JsonQuote(loaded.spec.vendor_config_sha256)
      << ",\"main_config_sha256\":\"unknown\"}";
  // Motion parameters. Frame count and FPS are not present in the inspected exports, so they
  // are explicitly unknown; start frame / frames-per-tick come from the resolved spec.
  out << ",\"motion\":{\"start_frame\":" << loaded.spec.start_frame
      << ",\"frames_per_tick\":" << loaded.spec.frames_per_tick
      << ",\"length_frames\":\"unknown\",\"fps\":\"unknown\"}";
  // Frame conventions per family.
  out << ",\"frame_conventions\":{";
  if (loaded.spec.family == PolicyFamily::TRACKING) {
    const bool has_anchor = loaded.observation_plan.WidthOf(ObservationTermKind::MOTION_ANCHOR_ORI_B) > 0;
    const bool has_gravity = loaded.observation_plan.WidthOf(ObservationTermKind::PROJECTED_GRAVITY) > 0;
    if (has_anchor) {
      // Resolved metadata contract, never a torso fallback. The orientation source tells
      // the runtime how the measured anchor is derived (pelvis IMU, pelvis IMU + waist FK,
      // or the measured torso IMU), and base_ang_vel.source names the physical IMU the
      // gyro term must come from.
      out << "\"projected_gravity_frame\":" << (has_gravity ? "\"pelvis\"" : "\"absent\"")
          << ",\"base_ang_vel\":{\"source\":"
          << JsonQuote(loaded.base_ang_vel_source.empty() ? std::string("unknown") : loaded.base_ang_vel_source)
          << "},\"base_ang_vel_frame\":\"pelvis\""
          << ",\"anchor_orientation\":{\"name\":" << JsonQuote(loaded.anchor_body_name)
          << ",\"source\":" << JsonQuote(loaded.anchor_orientation_source.empty() ? std::string("unknown") : loaded.anchor_orientation_source)
          << ",\"reference_index\":" << loaded.anchor_body_index << "}"
          << ",\"anchor_ori_b_order\":\"[m00,m01,m10,m11,m20,m21]\""
          << ",\"simulation_only\":" << (loaded.spec.simulation_only ? "true" : "false") << "}";
    } else {
      out << "\"projected_gravity_frame\":" << (has_gravity ? "\"pelvis\"" : "\"absent\"")
          << ",\"base_ang_vel\":{\"source\":"
          << JsonQuote(loaded.base_ang_vel_source.empty() ? std::string("unknown") : loaded.base_ang_vel_source)
          << "},\"base_ang_vel_frame\":\"pelvis\""
          << ",\"anchor_orientation\":\"absent\""
          << ",\"anchor_ori_b_order\":\"[m00,m01,m10,m11,m20,m21]\""
          << ",\"simulation_only\":" << (loaded.spec.simulation_only ? "true" : "false") << "}";
    }
  } else if (loaded.spec.family == PolicyFamily::VENDOR_TRACKING) {
    out << "\"authority\":\"sdk\",\"joint_count\":29,\"simulation_only\":true,"
        << "\"holds_unowned_head_joints\":true,\"mid_rl_switch\":\"forbidden\"}";
  } else {
    out << "\"family\":\"velocity_standing\",\"anchor_orientation\":\"absent\"}";
  }
  out << "}";
  return out.str();
}
