#pragma once

// Single owner for the strict YAML/JSON field readers that the diffusion bundle, the diffusion
// guidance table and the VAE tracking contract share.
//
// The bodies and the emitted messages are the ones the callers used before this header existed:
// a caller that switches to these functions keeps its exact error text.  Every reader fails
// closed: it returns false and writes one named reason into `error`.

#include <yaml-cpp/yaml.h>

#include <cmath>
#include <cctype>
#include <cstddef>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace x2::detail {

inline bool Fail(std::string *error, const std::string &text)
{
  if (error) *error = text;
  return false;
}

inline bool IsSha256Hex(const std::string &value)
{
  if (value.size() != 64) return false;
  for (const char c : value) {
    if (!std::isxdigit(static_cast<unsigned char>(c))) return false;
  }
  return true;
}

inline bool StrictMap(const YAML::Node &node, const std::set<std::string> &allowed, const std::string &where,
                      std::string *error)
{
  if (!node || !node.IsMap()) return Fail(error, where + " must be an object");
  std::set<std::string> seen;
  for (const auto &item : node) {
    if (!item.first.IsScalar()) return Fail(error, where + " has a non-string key");
    const std::string key = item.first.as<std::string>();
    if (!seen.insert(key).second) return Fail(error, where + " has duplicate field '" + key + "'");
    if (!allowed.count(key)) return Fail(error, where + " has unknown field '" + key + "'");
  }
  return true;
}

inline bool StringField(const YAML::Node &node, const std::string &where, std::string *value, std::string *error)
{
  if (!node || !node.IsScalar()) return Fail(error, where + " must be a string");
  std::string text;
  try {
    text = node.as<std::string>();
  } catch (const YAML::Exception &) {
    return Fail(error, where + " must be a string");
  }
  if (text.empty()) return Fail(error, where + " must not be empty");
  *value = std::move(text);
  return true;
}

/// One finite float32 sequence element: the scalar is read at source precision, then checked
/// again after the float32 cast so a finite double that overflows float32 is rejected.
inline bool FloatSequence(const YAML::Node &node, const std::string &where, std::size_t count,
                          std::vector<float> *out, std::string *error)
{
  if (!node || !node.IsSequence() || node.size() != count) {
    return Fail(error, where + " must have exactly " + std::to_string(count) + " entries");
  }
  out->clear();
  out->reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    const std::string item_where = where + "[" + std::to_string(i) + "]";
    const YAML::Node element = node[i];
    if (!element || !element.IsScalar()) return Fail(error, item_where + " must be numeric");
    double number = 0.0;
    try {
      number = element.as<double>();
    } catch (const YAML::Exception &) {
      return Fail(error, item_where + " must be numeric");
    }
    if (!std::isfinite(number)) return Fail(error, item_where + " must be finite");
    const float converted = static_cast<float>(number);
    if (!std::isfinite(converted)) return Fail(error, item_where + " overflows float32");
    out->push_back(converted);
  }
  return true;
}

inline bool StringSequence(const YAML::Node &node, const std::string &where, std::size_t count,
                           std::vector<std::string> *out, std::string *error)
{
  if (!node || !node.IsSequence() || node.size() != count) {
    return Fail(error, where + " must have exactly " + std::to_string(count) + " entries");
  }
  out->clear();
  out->reserve(count);
  std::set<std::string> seen;
  for (std::size_t i = 0; i < count; ++i) {
    std::string value;
    if (!StringField(node[i], where + "[" + std::to_string(i) + "]", &value, error)) return false;
    if (!seen.insert(value).second) return Fail(error, where + " has duplicate entry '" + value + "'");
    out->push_back(std::move(value));
  }
  return true;
}

}  // namespace x2::detail
