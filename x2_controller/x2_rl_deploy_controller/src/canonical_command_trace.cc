#include "x2_rl_deploy_controller/canonical_command_trace.h"

#include <array>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>

namespace
{
void SetError(std::string *error, const std::string &message)
{
  if (error != nullptr) *error = message;
}
}  // namespace

CanonicalCommandTraceSink::~CanonicalCommandTraceSink()
{
  Close();
}

bool CanonicalCommandTraceSink::Configure(const std::string &path, std::string *error)
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (configured_) {
    SetError(error, "canonical command trace is already configured");
    return false;
  }
  if (path.empty()) {
    SetError(error, "canonical command trace path is empty");
    return false;
  }

  output_.imbue(std::locale::classic());
  output_.open(path, std::ios::out | std::ios::trunc);
  if (!output_.is_open()) {
    SetError(error, "cannot open canonical command trace: " + path);
    return false;
  }
  output_ << "group,joint,position,velocity,effort,stiffness,damping\n";
  output_.flush();
  if (!output_) {
    output_.close();
    SetError(error, "cannot write canonical command trace header: " + path);
    return false;
  }

  configured_ = true;
  if (error != nullptr) error->clear();
  return true;
}

bool CanonicalCommandTraceSink::ConfigureFromEnvironment(std::string *error)
{
  const char *const path = std::getenv(kCanonicalCommandTracePathEnv);
  if (path == nullptr || *path == '\0') {
    if (error != nullptr) error->clear();
    return true;
  }
  return Configure(path, error);
}

bool CanonicalCommandTraceSink::enabled() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return configured_ && output_.is_open();
}

bool CanonicalCommandTraceSink::FormatDouble(double value, std::string *formatted, std::string *error)
{
  if (formatted == nullptr) {
    SetError(error, "canonical command trace numeric output is null");
    return false;
  }
  if (!std::isfinite(value)) {
    SetError(error, "canonical command trace refuses a non-finite command value");
    return false;
  }

  // max_digits10 is the shortest standard precision that round-trips every double.  The
  // classic locale prevents a process locale from changing the decimal separator.
  std::ostringstream stream;
  stream.imbue(std::locale::classic());
  stream << std::setprecision(std::numeric_limits<double>::max_digits10) << std::defaultfloat << value;
  if (!stream) {
    SetError(error, "canonical command trace numeric formatting failed");
    return false;
  }
  *formatted = stream.str();
  return true;
}

void CanonicalCommandTraceSink::WriteCsvField(std::ostream &stream, const std::string &value)
{
  const bool quote = value.find_first_of(",\"\r\n") != std::string::npos;
  if (!quote) {
    stream << value;
    return;
  }
  stream.put('"');
  for (const char c : value) {
    if (c == '"') stream.put('"');
    stream.put(c);
  }
  stream.put('"');
}

bool CanonicalCommandTraceSink::Record(const CommandComposition &composition, std::string *error)
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (!configured_) {
    if (error != nullptr) error->clear();
    return true;
  }
  if (!output_.is_open()) {
    SetError(error, "canonical command trace is not open");
    return false;
  }

  for (const ComposedGroupCommand &group : composition.groups) {
    for (const ComposedJointCommand &command : group.joints) {
      std::array<std::string, 5> values;
      if (!FormatDouble(command.position, &values[0], error) ||
          !FormatDouble(command.velocity, &values[1], error) ||
          !FormatDouble(command.effort, &values[2], error) ||
          !FormatDouble(command.stiffness, &values[3], error) ||
          !FormatDouble(command.damping, &values[4], error)) {
        return false;
      }

      WriteCsvField(output_, group.name);
      output_.put(',');
      WriteCsvField(output_, command.name);
      for (const std::string &value : values) {
        output_.put(',');
        output_ << value;
      }
      output_.put('\n');
    }
  }
  output_.flush();
  if (!output_) {
    SetError(error, "cannot write canonical command trace record");
    return false;
  }
  if (error != nullptr) error->clear();
  return true;
}

void CanonicalCommandTraceSink::Close()
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (output_.is_open()) {
    output_.flush();
    output_.close();
  }
}
