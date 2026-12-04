#include "x2_rl_deploy_controller/json_util.h"

#include <iomanip>
#include <sstream>

std::string JsonEscape(const std::string &value)
{
  std::ostringstream out;
  for (unsigned char c : value) {
    switch (c) {
      case '"': out << "\\\""; break;
      case '\\': out << "\\\\"; break;
      case '\b': out << "\\b"; break;
      case '\f': out << "\\f"; break;
      case '\n': out << "\\n"; break;
      case '\r': out << "\\r"; break;
      case '\t': out << "\\t"; break;
      default:
        if (c < 0x20) out << "\\u00" << std::hex << std::setw(2) << std::setfill('0')
                            << static_cast<unsigned>(c) << std::dec << std::setfill(' ');
        else out << static_cast<char>(c);
    }
  }
  return out.str();
}

std::string JsonQuote(const std::string &value) { return "\"" + JsonEscape(value) + "\""; }
