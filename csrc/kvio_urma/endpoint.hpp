// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <istream>
#include <map>
#include <stdexcept>
#include <string>

namespace native_urma {
// ABI4's queue and wire implementation supports CTP only. No RTP fallback.
constexpr uint32_t kCtpTransportType = 1;
using EndpointValues = std::map<std::string, std::string>;

inline std::string endpoint_scalar(std::string value) {
  const auto first = value.find_first_not_of(" \t\r");
  if (first == std::string::npos) return {};
  value = value.substr(first, value.find_last_not_of(" \t\r") - first + 1);
  if (value.size() >= 2 &&
      ((value.front() == '\'' && value.back() == '\'') || (value.front() == '"' && value.back() == '"')))
    value = value.substr(1, value.size() - 2);
  return value;
}

inline bool ctp_name(const std::string& value) { return value == "CTP" || value == "UB_CTP" || value == "URMA_CTP"; }

// Returns whether the endpoint explicitly declares CTP. Legacy UB_PROTO-only
// files retain ABI4's CTP default; their opaque keys do not prove peer protocol.
inline bool validate_ctp_endpoint(const EndpointValues& values) {
  bool declared = false;
  for (const char* key : {"protocol", "transport", "tp_type"}) {
    const auto it = values.find(key);
    if (it == values.end()) continue;
    const auto& value = it->second;
    if (std::string(key) == "protocol" && value == "UB_PROTO") continue;
    if (!ctp_name(value) && !(std::string(key) == "tp_type" && value == "1"))
      throw std::runtime_error(std::string("native URMA supports CTP only: unsupported endpoint ") + key + "=" + value);
    declared = true;
  }
  return declared;
}

// Deliberately limited to the existing single-peer exporter format, not YAML.
inline EndpointValues read_ctp_endpoint(std::istream& file) {
  EndpointValues values;
  std::string line, section;
  while (std::getline(file, line)) {
    const auto begin = line.find_first_not_of(" -\t");
    if (begin == std::string::npos || line[begin] == '#') continue;
    const auto colon = line.find(':', begin);
    if (colon == std::string::npos) continue;
    auto key = endpoint_scalar(line.substr(begin, colon - begin));
    auto value = endpoint_scalar(line.substr(colon + 1));
    if (key == "qp_key" || key == "mem_key") section = key;
    if (key == "size" || key == "value") key = section + "." + key;
    if (!values.emplace(key, value).second) throw std::runtime_error("duplicate native endpoint field: " + key);
  }
  validate_ctp_endpoint(values);
  return values;
}

template <class IsCtp>
inline unsigned select_ctp_priority(unsigned count, IsCtp is_ctp) {
  for (unsigned i = 0; i < count; ++i)
    if (is_ctp(i)) return i;
  throw std::runtime_error("native URMA supports CTP only: local CTP priority unavailable (no RTP fallback)");
}
}  // namespace native_urma
