// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <cstdlib>
#include <istream>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>

namespace native_urma {
// The queue and WQE wire layout is transport-type agnostic: RTP reliability
// lives in the transport-point layer below the SQE encoding. urma_tp_type_t
// numbering: URMA_RTP == 0, URMA_CTP == 1.
constexpr uint32_t kCtpTransportType = 1;
constexpr uint32_t kRtpTransportType = 0;

enum class TransportKind { kCtp, kRtp };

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
inline bool rtp_name(const std::string& value) { return value == "RTP" || value == "UB_RTP" || value == "URMA_RTP"; }

// tp_type uses urma_tp_type_t numbering: URMA_RTP = 0, URMA_CTP = 1.
inline bool tp_type_number(const std::string& value, TransportKind& kind) {
  if (value == "1") { kind = TransportKind::kCtp; return true; }
  if (value == "0") { kind = TransportKind::kRtp; return true; }
  return false;
}

inline std::optional<TransportKind> parse_transport_value(const std::string& key, const std::string& value) {
  if (ctp_name(value)) return TransportKind::kCtp;
  if (rtp_name(value)) return TransportKind::kRtp;
  if (key == "tp_type") {
    TransportKind kind{};
    if (tp_type_number(value, kind)) return kind;
  }
  return std::nullopt;
}

// Returns the transport declared by protocol/transport/tp_type keys. A value
// must be present only when explicitly declared: all present declarations must
// agree. Legacy UB_PROTO-only files keep ABI4's CTP default (nullopt); their
// opaque keys do not prove the peer protocol.
inline std::optional<TransportKind> validate_endpoint(const EndpointValues& values) {
  std::optional<TransportKind> declared;
  for (const char* key : {"protocol", "transport", "tp_type"}) {
    const auto it = values.find(key);
    if (it == values.end()) continue;
    const auto& value = it->second;
    if (std::string(key) == "protocol" && value == "UB_PROTO") continue;  // legacy default
    const auto parsed = parse_transport_value(key, value);
    if (!parsed)
      throw std::runtime_error(std::string("native URMA endpoint rejects ") + key + "=" + value);
    if (declared && *declared != *parsed)
      throw std::runtime_error(std::string("native URMA endpoint transport declarations disagree at ") +
                               key + "=" + value);
    declared = parsed;
  }
  return declared;
}

// Deliberately limited to the existing single-peer exporter format, not YAML.
inline EndpointValues read_endpoint(std::istream& file) {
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
  return values;
}

// Parse the smoke server's DESC answer line into the same endpoint map the
// file path produces, so the wire bootstrap and the file bootstrap feed the
// identical import path. Format (host_server.c serve_line):
//   DESC <eid_hex32> <jetty_id> <qp_hex128> <key_hex256> <addr> <size> <tp>
// The hex widths are fixed by the exporter; the trailing peer_tp_handle is
// present for RTP answers (CTP answers close with 0).
inline EndpointValues parse_desc_line(const std::string& line) {
  const std::string prefix = "DESC ";
  if (line.compare(0, prefix.size(), prefix) != 0)
    throw std::runtime_error("native URMA DESC answer does not start with DESC");
  std::istringstream fields(line.substr(prefix.size()));
  std::string eid, jetty, qp_hex, key_hex, addr, size, tp;
  if (!(fields >> eid >> jetty >> qp_hex >> key_hex >> addr >> size >> tp))
    throw std::runtime_error("native URMA DESC answer is missing fields");
  EndpointValues values;
  /* The trailing peer_tp_handle is the live transport answer: RTP answers
   * carry the server's non-zero TP handle, CTP answers close with 0. The
   * parsed map stays a normal endpoint: transport is derived from the same
   * fact the file path would read, never hardcoded per caller. */
  values.emplace("transport", tp == "0" ? "UB_CTP" : "UB_RTP");
  values.emplace("eid", eid);
  values.emplace("jetty_id", jetty);
  values.emplace("qp_key.size", "32");
  values.emplace("qp_key.value", qp_hex);
  values.emplace("mem_key.size", std::to_string(key_hex.size() / 2));
  values.emplace("mem_key.value", key_hex);
  values.emplace("remote_addr", addr);
  values.emplace("remote_size", size);
  values.emplace("peer_tp_handle", tp);
  return values;
}


// UB-G is not a separate profile: it keeps the Ubc profile and flips only the
// transport-point type to RTP. Nothing normalizes CTP into RTP implicitly, so
// a cross-switch deployment must request RTP explicitly, either by declaring
// it in the endpoint file or through UMC_JETTY_TP=rtp (the same switch the
// NIDS UMC runtime uses, keeping deployments symmetric). UMC_JETTY_TP accepts
// only "ctp" or "rtp" (case-insensitive) and must not contradict an explicit
// endpoint declaration.
inline TransportKind resolve_transport(const EndpointValues& values, bool& declared) {
  const auto endpoint_kind = validate_endpoint(values);
  declared = endpoint_kind.has_value();
  TransportKind kind = endpoint_kind.value_or(TransportKind::kCtp);
  const char* override_env = std::getenv("UMC_JETTY_TP");
  if (override_env && *override_env) {
    std::string lower = endpoint_scalar(override_env);
    for (char& c : lower) c = c >= 'A' && c <= 'Z' ? char(c - 'A' + 'a') : c;
    if (lower == "ctp") kind = TransportKind::kCtp;
    else if (lower == "rtp") kind = TransportKind::kRtp;
    else throw std::runtime_error(std::string("UMC_JETTY_TP must be ctp or rtp, got ") + override_env);
    if (endpoint_kind && *endpoint_kind != kind)
      throw std::runtime_error("UMC_JETTY_TP contradicts the endpoint transport declaration");
  }
  return kind;
}

// JFS priority slots are bound to one transport type. The slot must be chosen
// with the same transport kind later used at import time; a mismatched slot
// leaves WQEs unconsumed with permanently empty CQs.
template <class SlotIs>
inline unsigned select_priority(unsigned count, TransportKind kind, SlotIs slot_is) {
  for (unsigned i = 0; i < count; ++i)
    if (slot_is(i)) return i;
  throw std::runtime_error(kind == TransportKind::kRtp
                               ? "native URMA local RTP priority unavailable"
                               : "native URMA local CTP priority unavailable");
}

// RTP duplex imports require the peer TP handle published out of band; CTP
// imports never read it. Hex or decimal forms are both accepted. Signed
// strings are rejected explicitly: stoull would silently wrap them.
inline uint64_t peer_tp_handle(const EndpointValues& values) {
  const auto it = values.find("peer_tp_handle");
  if (it == values.end() || it->second.empty()) return 0;
  const std::string& text = it->second;
  if (text.find_first_of("+-") != std::string::npos)
    throw std::runtime_error("native URMA endpoint rejects peer_tp_handle=" + text);
  size_t used = 0;
  const uint64_t handle = std::stoull(text, &used, 0);
  if (used != text.size())
    throw std::runtime_error("native URMA endpoint rejects peer_tp_handle=" + text);
  return handle;
}
}  // namespace native_urma
