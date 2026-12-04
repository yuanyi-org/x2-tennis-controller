#pragma once

#include <string>

/// Escape arbitrary byte strings as a JSON string body. Quotes, backslashes and every
/// ASCII control byte are encoded; callers add surrounding quotes where appropriate.
std::string JsonEscape(const std::string &value);
std::string JsonQuote(const std::string &value);
