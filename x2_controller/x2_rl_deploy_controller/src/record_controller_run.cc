// record_controller_run.cc — record the joint commands this controller sends and the
// robot's joint response, as CSV, at the HAL topic rate (commands 500 Hz, states up to
// 1000 Hz), for offline comparison with the controller's own evidence log.
//
// Why a C++ node instead of a python/rosbag recorder: the robot's login environment
// (PC2) has no Python bindings for aimdk_msgs, and rosbag2 readback is heavier than
// CSV for row-by-row command-vs-response comparison. This node only subscribes (never
// publishes) and uses the same SensorDataQoS the controller uses, so it can run
// alongside launch.sh --hardware without disturbing the control path.
//
// Usage:
//   x2_record_run [--out-dir DIR] [--duration S] [--no-imu] [--label NAME]
//
// Output layout (one CSV per stream in <out-dir>):
//   <group>_command.csv   /aima/hal/joint/<group>/command  (JointCommandArray)
//   <group>_state.csv     /aima/hal/joint/<group>/state    (JointStateArray)
//   torso_imu.csv         /aima/hal/imu/torso/state        (Imu)
//   manifest.json         start/end stamps, per-stream counts + rates
//
// Column schema: t_wall, t_mono, t_stamp, meas_stamp, then per-joint fields in the
// order the joints appear in the first message of that stream (the vendor publishes a
// fixed order). Command fields: <name>.position/velocity/effort/stiffness/damping.
// State fields:     <name>.position/velocity/effort/error.
//   t_wall  = wall clock (system_clock) seconds; t_mono = steady_clock seconds;
//   t_stamp / meas_stamp = the message header stamps, in seconds.
//
// SIGINT/SIGTERM (Ctrl+C) finalizes the files and writes the manifest.
#include <sys/time.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <aimdk_msgs/msg/joint_command_array.hpp>
#include <aimdk_msgs/msg/joint_state_array.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>

namespace {
std::atomic<bool> g_running{true};

void OnSignal(int)
{
  g_running.store(false);
}

double Sec(const builtin_interfaces::msg::Time &t)
{
  return static_cast<double>(t.sec) + static_cast<double>(t.nanosec) * 1e-9;
}

double WallNow()
{
  return static_cast<double>(std::chrono::duration_cast<std::chrono::microseconds>(
                                 std::chrono::system_clock::now().time_since_epoch())
                                 .count()) /
         1e6;
}

double MonoNow()
{
  return static_cast<double>(std::chrono::duration_cast<std::chrono::microseconds>(
                                 std::chrono::steady_clock::now().time_since_epoch())
                                 .count()) /
         1e6;
}

// One output CSV. Row schema is fixed by the FIRST message of the stream; later
// messages are assumed to carry the same joints in the same order (the vendor does).
class CsvStream
{
 public:
  void Open(const std::string &path, const std::vector<std::string> &joints,
            const std::vector<std::string> &joint_fields)
  {
    path_ = path;
    ofs_.open(path, std::ios::trunc);
    if (!ofs_) {
      RCLCPP_WARN(rclcpp::get_logger("x2_record_run"), "cannot open %s", path.c_str());
      return;
    }
    // Header.
    ofs_ << "t_wall,t_mono,t_stamp,meas_stamp";
    for (const auto &j : joints) {
      for (const auto &f : joint_fields) ofs_ << "," << j << "." << f;
    }
    ofs_ << "\n";
    joints_  = joints;
    fields_  = joint_fields;
    open_    = true;
  }

  void Row(double t_wall, double t_mono, double t_stamp, double meas_stamp,
           const std::vector<double> &values)
  {
    if (!open_) return;
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6f,%.6f,%.6f,%.6f", t_wall, t_mono, t_stamp, meas_stamp);
    ofs_ << buf;
    for (const double v : values) {
      // %.9g keeps full precision without trailing zeros.
      std::snprintf(buf, sizeof(buf), ",%.9g", v);
      ofs_ << buf;
    }
    ofs_ << "\n";
    ++rows_;
  }

  void Flush() { if (open_) ofs_.flush(); }
  bool Ok() const { return open_; }
  size_t Rows() const { return rows_; }
  const std::string &Path() const { return path_; }

 private:
  bool open_ = false;
  std::string path_;
  std::ofstream ofs_;
  std::vector<std::string> joints_, fields_;
  size_t rows_ = 0;
};

class Recorder : public rclcpp::Node
{
 public:
  Recorder(const std::string &out_dir, bool record_imu)
      : Node("x2_record_run"), out_dir_(out_dir), record_imu_(record_imu), start_mono_(MonoNow())
  {
    const auto qos = rclcpp::SensorDataQoS();
    const char *groups[] = {"arm", "head", "leg", "waist"};

    command_streams_.resize(4);
    state_streams_.resize(4);
    for (size_t i = 0; i < 4; ++i) {
      const std::string group = groups[i];
      command_streams_[i] = std::make_unique<CsvStream>();
      state_streams_[i]   = std::make_unique<CsvStream>();

      // The subscription shared_ptr must be retained or it is destroyed immediately
      // (Humble NodeTopics does not store it) and no message ever arrives.
      subs_.push_back(create_subscription<aimdk_msgs::msg::JointCommandArray>(
          "/aima/hal/joint/" + group + "/command", qos,
          [this, i, group](const aimdk_msgs::msg::JointCommandArray::SharedPtr msg) {
            OnCommand(i, group, msg);
          }));
      subs_.push_back(create_subscription<aimdk_msgs::msg::JointStateArray>(
          "/aima/hal/joint/" + group + "/state", qos,
          [this, i, group](const aimdk_msgs::msg::JointStateArray::SharedPtr msg) {
            OnState(i, group, msg);
          }));
    }
    if (record_imu_) {
      imu_stream_ = std::make_unique<CsvStream>();
      subs_.push_back(create_subscription<sensor_msgs::msg::Imu>(
          "/aima/hal/imu/torso/state", qos,
          [this](const sensor_msgs::msg::Imu::SharedPtr msg) { OnImu(msg); }));
    }
    RCLCPP_INFO(get_logger(), "recording to %s (command+state; imu %s); Ctrl+C to finalize",
                out_dir_.c_str(), record_imu_ ? "on" : "off");
  }

  // Lazy per-stream open in the callbacks (first message sets the schema).

  size_t TotalRows() const
  {
    size_t n = 0;
    for (const auto &s : command_streams_) n += s->Rows();
    for (const auto &s : state_streams_) n += s->Rows();
    if (imu_stream_) n += imu_stream_->Rows();
    return n;
  }

  void FlushAll()
  {
    for (auto &s : command_streams_) s->Flush();
    for (auto &s : state_streams_) s->Flush();
    if (imu_stream_) imu_stream_->Flush();
  }

  void PrintProgress()
  {
    size_t cmd = 0, st = 0;
    for (const auto &s : command_streams_) cmd += s->Rows();
    for (const auto &s : state_streams_) st += s->Rows();
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "[record] %6.1f s  commands %6zu rows  states %6zu rows  imu %6zu",
                  MonoNow() - start_mono_, cmd, st, imu_stream_ ? imu_stream_->Rows() : 0u);
    RCLCPP_INFO(get_logger(), "%s", buf);
  }

  // Write manifest.json with per-stream counts + first/last stamps.
  void Finalize()
  {
    const double end_wall = WallNow(), end_mono = MonoNow();
    std::ofstream m(out_dir_ + "/manifest.json", std::ios::trunc);
    if (!m) {
      RCLCPP_WARN(get_logger(), "cannot write manifest in %s", out_dir_.c_str());
      return;
    }
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "{\n  \"start_wall\": %.3f,\n  \"start_mono\": %.3f,\n  \"end_wall\": %.3f,\n"
                  "  \"end_mono\": %.3f,\n  \"duration_s\": %.3f,\n  \"streams\": {",
                  start_wall_, start_mono_, end_wall, end_mono, end_mono - start_mono_);
    m << buf;
    const char *groups[] = {"arm", "head", "leg", "waist"};
    bool first = true;
    for (size_t i = 0; i < 4; ++i) {
      EmitStreamManifest(m, groups[i] + std::string("_command"), command_streams_[i].get(), first);
      EmitStreamManifest(m, groups[i] + std::string("_state"), state_streams_[i].get(), first);
    }
    if (imu_stream_) EmitStreamManifest(m, "torso_imu", imu_stream_.get(), first);
    m << "\n  }\n}\n";
  }

 private:
  static void EmitStreamManifest(std::ofstream &m, const std::string &name, const CsvStream *s, bool &first)
  {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s\"%s\": {\"file\": \"%s\", \"rows\": %zu, \"ok\": %s}",
                  first ? "\n    " : ",\n    ", name.c_str(), s->Path().c_str(), s->Rows(),
                  s->Ok() ? "true" : "false");
    m << buf;
    first = false;
  }

  void OnCommand(size_t idx, const std::string &group,
                 const aimdk_msgs::msg::JointCommandArray::SharedPtr msg)
  {
    auto &s = command_streams_[idx];
    if (!s->Ok()) {
      std::vector<std::string> joints, fields = {"position", "velocity", "effort", "stiffness", "damping"};
      for (const auto &j : msg->joints) joints.push_back(j.name);
      s->Open(out_dir_ + "/" + group + "_command.csv", joints, fields);
    }
    std::vector<double> v;
    v.reserve(msg->joints.size() * 5);
    for (const auto &j : msg->joints) {
      v.push_back(j.position);
      v.push_back(j.velocity);
      v.push_back(j.effort);
      v.push_back(j.stiffness);
      v.push_back(j.damping);
    }
    s->Row(WallNow(), MonoNow(), Sec(msg->header.stamp), Sec(msg->header.meas_stamp), v);
  }

  void OnState(size_t idx, const std::string &group,
               const aimdk_msgs::msg::JointStateArray::SharedPtr msg)
  {
    auto &s = state_streams_[idx];
    if (!s->Ok()) {
      std::vector<std::string> joints, fields = {"position", "velocity", "effort", "error"};
      for (const auto &j : msg->joints) joints.push_back(j.name);
      s->Open(out_dir_ + "/" + group + "_state.csv", joints, fields);
    }
    std::vector<double> v;
    v.reserve(msg->joints.size() * 4);
    for (const auto &j : msg->joints) {
      v.push_back(j.position);
      v.push_back(j.velocity);
      v.push_back(j.effort);
      v.push_back(static_cast<double>(j.error_code));
    }
    s->Row(WallNow(), MonoNow(), Sec(msg->header.stamp), Sec(msg->header.meas_stamp), v);
  }

  void OnImu(const sensor_msgs::msg::Imu::SharedPtr msg)
  {
    if (!imu_stream_->Ok()) {
      imu_stream_->Open(out_dir_ + "/torso_imu.csv", {"orientation.w", "orientation.x", "orientation.y",
                                                      "orientation.z", "ang_vel.x", "ang_vel.y",
                                                      "ang_vel.z", "lin_acc.x", "lin_acc.y", "lin_acc.z"},
                        {"value"});
    }
    std::vector<double> v = {msg->orientation.w, msg->orientation.x, msg->orientation.y,
                             msg->orientation.z, msg->angular_velocity.x, msg->angular_velocity.y,
                             msg->angular_velocity.z, msg->linear_acceleration.x,
                             msg->linear_acceleration.y, msg->linear_acceleration.z};
    imu_stream_->Row(WallNow(), MonoNow(), Sec(msg->header.stamp), 0.0, v);
  }

  std::string out_dir_;
  bool record_imu_;
  std::vector<std::shared_ptr<rclcpp::SubscriptionBase>> subs_;
  double start_wall_ = WallNow();
  double start_mono_;
  std::vector<std::unique_ptr<CsvStream>> command_streams_, state_streams_;
  std::unique_ptr<CsvStream> imu_stream_;
};
}  // namespace

int main(int argc, char **argv)
{
  std::string out_dir = "./x2_records";
  double duration_s = 0.0;
  bool record_imu = true;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) {
      out_dir = argv[++i];
    } else if (std::strcmp(argv[i], "--duration") == 0 && i + 1 < argc) {
      duration_s = std::atof(argv[++i]);
    } else if (std::strcmp(argv[i], "--no-imu") == 0) {
      record_imu = false;
    } else if (std::strcmp(argv[i], "--help") == 0) {
      std::printf(
          "x2_record_run [--out-dir DIR] [--duration S] [--no-imu]\n"
          "  records /aima/hal/joint/*/{command,state} (+ torso IMU) as CSV at topic rate.\n"
          "  Ctrl+C finalizes and writes manifest.json.\n");
      return 0;
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", argv[i]);
      return 2;
    }
  }

  rclcpp::init(argc, argv);
  std::error_code ec;
  std::filesystem::create_directories(out_dir, ec);
  if (ec) {
    std::fprintf(stderr, "cannot create out dir %s: %s\n", out_dir.c_str(), ec.message().c_str());
    return 1;
  }
  std::signal(SIGINT, OnSignal);
  std::signal(SIGTERM, OnSignal);

  auto node = std::make_shared<Recorder>(out_dir, record_imu);

  // Flush + progress thread: 1 Hz flushes keep the CSV on disk even on Ctrl+C -9.
  std::thread housekeeping([&node]() {
    auto last = std::chrono::steady_clock::now();
    while (g_running.load() && rclcpp::ok()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(250));
      const auto now = std::chrono::steady_clock::now();
      if (now - last >= std::chrono::seconds(1)) {
        node->FlushAll();
        if (std::chrono::steady_clock::now() - last >= std::chrono::seconds(5)) {
          node->PrintProgress();
          last = std::chrono::steady_clock::now();
        }
      }
    }
    node->FlushAll();
  });

  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node);

  const auto t0 = std::chrono::steady_clock::now();
  while (g_running.load() && rclcpp::ok()) {
    if (duration_s > 0.0 &&
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >= duration_s) {
      break;
    }
    exec.spin_some(std::chrono::milliseconds(2));
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }

  node->FlushAll();
  node->Finalize();
  housekeeping.join();
  rclcpp::shutdown();
  std::printf("[record] done; files in %s\n", out_dir.c_str());
  return 0;
}
