// Evidence Event -> Finalize regression for the receive-diagnostics latch record.
//
// Defect being pinned: EvidenceLog::Event formatted its record into a fixed 512-byte buffer.
// The receive-diagnostics latch detail is one record per topic with ten fields per topic, well
// above 512 characters, so the line written to events_<run>.jsonl was silently truncated and
// stopped being valid JSON.  The cut fell exactly on the tail topics (torso_imu, chest_imu,
// joy).
//
// This test pushes real long, escaped details through the production Event path and Finalize,
// reads the JSONL back, and requires an exact parsed round-trip of every field with a strict
// JSON string decoder.  It then pins the sensor_stale_report event contract: rising stale ages
// must not produce repeated events, and the recovery to an empty stale set is reported once.
//
// Each JSONL record is printed with an `evidence_json: ` prefix for an independent parser.
// The exact private evidence directory is removed at every return path.
//
// Build: x2_evidence_event_tests (see CMakeLists.txt).  Optional argv[1]: the base directory
// for the evidence files (default /tmp).  Each run uses its own subdirectory.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include <dirent.h>
#include <unistd.h>

#include "x2_rl_deploy_controller/evidence_log.h"
#include "x2_rl_deploy_controller/receive_diagnostics.h"
#include "x2_rl_deploy_controller/safety_supervisor.h"
#include "test_support.h"

using x2_test::g_failures;

namespace
{

constexpr size_t kNpos = std::string::npos;

struct OwnedEvidenceDirectory
{
  std::string path;
  ~OwnedEvidenceDirectory()
  {
    std::error_code error;
    std::filesystem::remove_all(path, error);
    if (error) std::fprintf(stderr, "FAIL: cannot remove owned directory %s: %s\n",
                            path.c_str(), error.message().c_str());
  }
};

int HexDigit(char c)
{
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

/// Decode one JSON string token at *pos (which must hold the opening quote).  Rejects a raw
/// control byte, an unknown escape, an unterminated string and a surrogate code point.  This is
/// a strict decoder on purpose: it must fail if the encoder produced anything but valid JSON,
/// which is what the truncation defect did.
bool ParseJsonStringAt(const std::string &text, size_t *pos, std::string *out)
{
  if (*pos >= text.size() || text[*pos] != '"') return false;
  ++*pos;
  out->clear();
  while (*pos < text.size()) {
    const char c = text[*pos];
    if (c == '"') {
      ++*pos;
      return true;
    }
    if (static_cast<unsigned char>(c) < 0x20) return false;  // raw control byte: invalid JSON
    if (c != '\\') {
      out->push_back(c);
      ++*pos;
      continue;
    }
    if (*pos + 1 >= text.size()) return false;
    const char escape = text[++*pos];
    switch (escape) {
      case '"':  out->push_back('"');  ++*pos; break;
      case '\\': out->push_back('\\'); ++*pos; break;
      case '/':  out->push_back('/');  ++*pos; break;
      case 'b':  out->push_back('\b'); ++*pos; break;
      case 'f':  out->push_back('\f'); ++*pos; break;
      case 'n':  out->push_back('\n'); ++*pos; break;
      case 'r':  out->push_back('\r'); ++*pos; break;
      case 't':  out->push_back('\t'); ++*pos; break;
      case 'u': {
        if (*pos + 4 >= text.size()) return false;
        unsigned code = 0;
        for (size_t i = 1; i <= 4; ++i) {
          const int digit = HexDigit(text[*pos + i]);
          if (digit < 0) return false;
          code = code * 16U + static_cast<unsigned>(digit);
        }
        *pos += 5;
        if (code >= 0xD800U && code <= 0xDFFFU) return false;  // surrogate: not a code point
        if (code < 0x80U) {
          out->push_back(static_cast<char>(code));
        } else if (code < 0x800U) {
          out->push_back(static_cast<char>(0xC0U | (code >> 6)));
          out->push_back(static_cast<char>(0x80U | (code & 0x3FU)));
        } else {
          out->push_back(static_cast<char>(0xE0U | (code >> 12)));
          out->push_back(static_cast<char>(0x80U | ((code >> 6) & 0x3FU)));
          out->push_back(static_cast<char>(0x80U | (code & 0x3FU)));
        }
        break;
      }
      default:
        return false;
    }
  }
  return false;  // unterminated
}

/// Parse one JSONL record written by EvidenceLog::Finalize:
/// `{"t": <seconds.milliseconds>, "event": "<quoted>", "detail": "<quoted>"}`.
bool ParseEventLine(const std::string &line, std::string *stamp_text, std::string *event,
                    std::string *detail)
{
  const std::string kPrefix = "{\"t\": ";
  const std::string kEventKey = ", \"event\": ";
  const std::string kDetailKey = ", \"detail\": ";
  if (line.compare(0, kPrefix.size(), kPrefix) != 0) return false;
  const size_t event_at = line.find(kEventKey);
  if (event_at == kNpos) return false;
  *stamp_text = line.substr(kPrefix.size(), event_at - kPrefix.size());
  size_t pos = event_at + kEventKey.size();
  if (!ParseJsonStringAt(line, &pos, event)) return false;
  if (line.compare(pos, kDetailKey.size(), kDetailKey) != 0) return false;
  pos += kDetailKey.size();
  if (!ParseJsonStringAt(line, &pos, detail)) return false;
  return pos == line.size() - 1 && line[pos] == '}';
}

/// True when the timestamp text is `<digits>.<exactly three digits>`, the production format.
bool TimestampHasMillisecondPrecision(const std::string &text)
{
  const size_t dot = text.find('.');
  if (dot == kNpos || dot == 0 || text.size() - dot != 4) return false;
  for (size_t i = 0; i < dot; ++i) {
    if (text[i] < '0' || text[i] > '9') return false;
  }
  return text[dot + 1] >= '0' && text[dot + 1] <= '9' && text[dot + 2] >= '0' && text[dot + 2] <= '9' &&
         text[dot + 3] >= '0' && text[dot + 3] <= '9';
}

std::string ReadFile(const std::string &path)
{
  std::ifstream input(path, std::ios::in | std::ios::binary);
  if (!input.good()) {
    std::fprintf(stderr, "FAIL: cannot read %s\n", path.c_str());
    ++g_failures;
    return std::string();
  }
  return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
}

/// The one events_*.jsonl file in `dir`.
std::string FindEventsFile(const std::string &dir)
{
  DIR *handle = ::opendir(dir.c_str());
  if (handle == nullptr) return std::string();
  std::string found;
  while (const struct dirent *entry = ::readdir(handle)) {
    const std::string name = entry->d_name;
    if (name.rfind("events_", 0) == 0 && name.size() > 6 &&
        name.compare(name.size() - 6, 6, ".jsonl") == 0) {
      found = dir + "/" + name;
      break;
    }
  }
  ::closedir(handle);
  return found;
}

/// Split a JSONL file body into records.  A trailing newline is not an empty record.
std::vector<std::string> SplitLines(const std::string &text)
{
  std::vector<std::string> lines;
  size_t pos = 0;
  while (pos < text.size()) {
    const size_t end = text.find('\n', pos);
    lines.push_back(text.substr(pos, end == kNpos ? kNpos : end - pos));
    if (end == kNpos) break;
    pos = end + 1;
  }
  return lines;
}

/// One receive-diagnostics record shape, as the runtime serializes it.
std::string TopicRecord(const char *name)
{
  return std::string(name) +
         "[cb=123456789012345 done=123456789012345 in_flight=0 entry_us=1500"
         " entry_at=1699999998999 done_at=1700000000000 recv_us=1500 gap_us=2000/4300"
         " lock_us=0/180 dur_us=2/210 sdelta_us=20000 stamp=ok age_us=1400]";
}

}  // namespace

int main(int argc, char **argv)
{
  const std::string base = argc > 1 ? argv[1] : "/tmp";
  std::string pattern = base + "/x2_evidence_event_tests_XXXXXX";
  if (::mkdtemp(pattern.data()) == nullptr) {
    std::perror("mkdtemp evidence directory");
    return 1;
  }
  const OwnedEvidenceDirectory owned{pattern};
  const std::string &dir = owned.path;

  // ---------------------------------------------------- Event -> Finalize -------------------
  EvidenceLog log;
  std::string configure_error;
  if (!log.Configure(dir, 1.0, 0.002, &configure_error)) {
    std::fprintf(stderr, "FAIL: evidence configure failed: %s\n", configure_error.c_str());
    return 1;
  }
  CHECK(log.enabled());

  // The real latch-detail shape: seven topics, ten fields each, plus escaped bytes the
  // formatter must preserve exactly (quote, backslash, newline, tab, control byte).
  std::string detail = "now_us=1700000000000 src_us=1699999999000 emit_lag_us=7";
  for (size_t i = 0; i < x2_rl_deploy_controller::kReceiveTopicCount; ++i) {
    detail += " | ";
    detail += TopicRecord(
        x2_rl_deploy_controller::ReceiveTopicName(static_cast<x2_rl_deploy_controller::ReceiveTopic>(i)));
  }
  const std::string escaped_tail = " escaped=\"quote\" back\\slash newline\n tab\t control\x01";
  detail += escaped_tail;
  CHECK(detail.size() > 512);   // the old fixed buffer would have truncated this
  CHECK(detail.size() > 715);   // the reviewer's minimum for the same shape

  log.Event("receive_diagnostics", detail);
  log.Event("short", "plain");

  // ------------------------------------------- non-critical stale-set event contract --------
  // The runtime compares stale group NAMES only, because StaleNonCriticalGroups returns a
  // growing age for an unchanged stale set (the source contract is pinned in
  // runtime_wiring_tests.cc).  Drive the real supervisor and count the events a names-only
  // guard writes while the ages rise.
  {
    SafetySupervisor safety;
    SafetySupervisor::Thresholds thresholds;
    thresholds.non_critical_groups = {"arm", "chest_imu"};
    thresholds.non_critical_sensor_timeout_ms = 500;
    safety.SetThresholds(thresholds);
    safety.RegisterSensors({"arm", "head", "leg", "waist", "torso_imu", "chest_imu"});
    safety.MarkSensor("arm", 0);
    safety.MarkSensor("leg", 0);  // a stale CRITICAL group must not appear in this report

    std::vector<std::string> last_names;
    std::vector<std::pair<std::string, long long>> previous_pairs;
    int reports = 0;
    int clears = 0;
    for (int cycle = 0; cycle < 5; ++cycle) {
      const long long now_ms = 600 + cycle * 2;  // one 500 Hz control period per cycle
      const auto stale = safety.StaleNonCriticalGroups(now_ms);
      CHECK(stale.size() == 1);
      CHECK(stale[0].first == "arm");
      CHECK(stale[0].second == now_ms);  // the measured age rises every cycle
      // The retired guard compared the whole vector, so it differed every cycle.
      CHECK(stale != previous_pairs);
      previous_pairs = stale;

      std::vector<std::string> names;
      std::string stale_detail;
      for (const auto &[group, age_ms] : stale) {
        names.push_back(group);
        if (!stale_detail.empty()) stale_detail += ", ";
        stale_detail += group + " silent for " + std::to_string(age_ms) + " ms";
      }
      if (names != last_names) {
        last_names = names;
        if (names.empty()) {
          ++clears;
          log.Event("sensor_stale_clear", "no non-critical group is stale");
        } else {
          ++reports;
          log.Event("sensor_stale_report", stale_detail + " (non-critical: no latch)");
        }
      }
    }
    CHECK(reports == 1);  // one event for the whole steady window, not one per control cycle
    CHECK(clears == 0);

    // The arm comes back: the empty set is a transition and is reported once.
    safety.MarkSensor("arm", 2000);
    const auto recovered = safety.StaleNonCriticalGroups(2000);
    CHECK(recovered.empty());
    std::vector<std::string> names;
    for (const auto &[group, age_ms] : recovered) {
      (void)age_ms;
      names.push_back(group);
    }
    if (names != last_names) {
      last_names = names;
      ++clears;
      log.Event("sensor_stale_clear", "no non-critical group is stale");
    }
    CHECK(clears == 1);
  }

  log.Finalize("evidence_event_tests");
  CHECK(log.WriteError().empty());

  const std::string events_path = FindEventsFile(dir);
  CHECK(!events_path.empty());
  std::printf("events file: %s\n", events_path.c_str());
  const std::string body = ReadFile(events_path);
  const std::vector<std::string> lines = SplitLines(body);
  CHECK(lines.size() == 4);
  if (lines.size() != 4) {
    std::fprintf(stderr, "FAIL: expected 4 JSONL records, found %zu\n", lines.size());
    return 1;
  }

  // The truncated record is the defect: it must be longer than the old 511-character cap and
  // must still end in a closing brace.
  CHECK(lines[0].size() > 512);
  CHECK(!lines[0].empty() && lines[0].back() == '}');

  std::string stamp_text;
  std::string event;
  std::string parsed;
  CHECK(ParseEventLine(lines[0], &stamp_text, &event, &parsed));
  CHECK(TimestampHasMillisecondPrecision(stamp_text));
  CHECK(event == "receive_diagnostics");
  CHECK(parsed == detail);  // exact parsed round-trip, escapes included
  CHECK(parsed.size() > 512);
  if (parsed.size() >= escaped_tail.size()) {
    CHECK(parsed.compare(parsed.size() - escaped_tail.size(), escaped_tail.size(), escaped_tail) == 0);
  }
  CHECK(lines[0].find("\\u0001") != kNpos);  // the control byte is escaped, not raw
  CHECK(lines[0].find('\x01') == kNpos);

  // Every topic survives, in order, including the three the truncation used to cut.
  {
    size_t at = 0;
    for (size_t i = 0; i < x2_rl_deploy_controller::kReceiveTopicCount; ++i) {
      const std::string name =
          x2_rl_deploy_controller::ReceiveTopicName(static_cast<x2_rl_deploy_controller::ReceiveTopic>(i));
      const size_t pos = parsed.find(name, at);
      CHECK(pos != kNpos);
      if (pos == kNpos) break;
      at = pos + name.size();
    }
    CHECK(parsed.find("torso_imu") != kNpos);
    CHECK(parsed.find("chest_imu") != kNpos);
    CHECK(parsed.find("joy") != kNpos);
  }

  CHECK(ParseEventLine(lines[1], &stamp_text, &event, &parsed));
  CHECK(event == "short");
  CHECK(parsed == "plain");

  // One report with the measured ages, then one recovery event.
  CHECK(ParseEventLine(lines[2], &stamp_text, &event, &parsed));
  CHECK(event == "sensor_stale_report");
  CHECK(parsed.find("arm silent for 600 ms") != kNpos);
  CHECK(parsed.find("(non-critical: no latch)") != kNpos);
  CHECK(ParseEventLine(lines[3], &stamp_text, &event, &parsed));
  CHECK(event == "sensor_stale_clear");
  CHECK(parsed == "no non-critical group is stale");
  CHECK(TimestampHasMillisecondPrecision(stamp_text));

  for (const std::string &line : lines) {
    CHECK(!line.empty() && line.back() == '}');
    CHECK(line.find('\n') == kNpos);
    std::printf("evidence_json: %s\n", line.c_str());
  }

  if (g_failures == 0) {
    std::printf("evidence_event_tests: all checks passed\n");
    return 0;
  }
  std::fprintf(stderr, "evidence_event_tests: %d failure(s)\n", g_failures);
  return 1;
}
