#pragma once

#include <fstream>
#include <mutex>
#include <string>

#include "x2_rl_deploy_controller/command_composition.h"

/// Runtime opt-in for the canonical command stream.  An unset or empty variable leaves the
/// sink disabled and creates no file.
inline constexpr char kCanonicalCommandTracePathEnv[] = "X2_CANONICAL_COMMAND_TRACE_PATH";

/// ROS-free, clock-free sink for composed commands.
///
/// The file starts with one fixed CSV header.  Each subsequent line is one composed joint in
/// composition order.  `Record` never writes a timestamp, a pointer, a source address, or a
/// map-derived field.  The mutex only protects the file handle; it does not add a field to the
/// format.
class CanonicalCommandTraceSink
{
 public:
  CanonicalCommandTraceSink() = default;
  ~CanonicalCommandTraceSink();

  CanonicalCommandTraceSink(const CanonicalCommandTraceSink &) = delete;
  CanonicalCommandTraceSink &operator=(const CanonicalCommandTraceSink &) = delete;

  /// Open `path` with truncation and write the fixed header.  The sink is disabled until this
  /// succeeds.  Calling Configure twice is an error.
  bool Configure(const std::string &path, std::string *error);

  /// Configure from kCanonicalCommandTracePathEnv.  Missing and empty values mean disabled.
  bool ConfigureFromEnvironment(std::string *error);

  bool enabled() const;

  /// Append all records from one composition.  A disabled sink is a successful no-op.
  bool Record(const CommandComposition &composition, std::string *error);

  /// Flush and close the file.  It is safe to call more than once.
  void Close();

 private:
  static bool FormatDouble(double value, std::string *formatted, std::string *error);
  static void WriteCsvField(std::ostream &stream, const std::string &value);

  mutable std::mutex mutex_;
  std::ofstream output_;
  bool configured_{false};
};
