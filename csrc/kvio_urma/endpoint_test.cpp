// SPDX-License-Identifier: Apache-2.0
#include "endpoint.hpp"
#include <array>
#include <cassert>
#include <cstdlib>
#include <iostream>
#include <sstream>
using namespace native_urma;

static EndpointValues parse(const std::string& text) {
  std::istringstream file(text);
  return read_endpoint(file);
}
static void reject(const std::string& text, const std::string& message) {
  try {
    // Mirror the production path: open() parses and then resolves, and the
    // transport validation lives in resolve_transport, not in the parser.
    // Clearing the env keeps rejections attributable to the file itself.
    unsetenv("UMC_JETTY_TP");
    bool declared = false;
    resolve_transport(parse(text), declared);
    assert(false);
  } catch (const std::runtime_error& error) {
    assert(std::string(error.what()).find(message) != std::string::npos);
  }
}
// Transport resolution with a controlled UMC_JETTY_TP environment.
static TransportKind resolve(const EndpointValues& values, bool& declared, const char* env) {
  if (env) setenv("UMC_JETTY_TP", env, 1);
  else unsetenv("UMC_JETTY_TP");
  return resolve_transport(values, declared);
}
static TransportKind resolve(const std::string& text, bool& declared, const char* env) {
  return resolve(parse(text), declared, env);
}

int main() {
  const std::string legacy =
      "version: 1\ncluster:\n  protocol: UB_PROTO\n  token_policy: NONE\npeers:\n"
      "  - name: host-memory\n    eid: 001122\n    qp_key:\n      size: 32\n      value: abcd\n"
      "    mem_key:\n      size: 48\n      value: ef01\n    remote_addr: 4096\n    remote_size: 8192\n";
  auto values = parse(legacy);
  assert(values.at("qp_key.size") == "32" && values.at("mem_key.value") == "ef01");
  assert(!validate_endpoint(values));  // ABI4-compatible default, not peer attestation.
  assert(!validate_endpoint({}));

  // CTP declarations (existing exporter contract).
  for (const std::string declaration :
       {"transport: UB_CTP\n", "tp_type: 1\n", "transport: 'CTP' \r\n", "transport: UB_CTP\ntp_type: URMA_CTP\n"})
    assert(validate_endpoint(parse(legacy + declaration)) == TransportKind::kCtp);
  assert(validate_endpoint(parse("protocol: UB_CTP\n")) == TransportKind::kCtp);

  // RTP declarations: names, numeric tp_type, and agreeing combinations.
  // protocol cannot be appended to the legacy text (it already declares
  // protocol: UB_PROTO); test it as a standalone file.
  for (const std::string declaration :
       {"transport: UB_RTP\n", "transport: RTP\n", "tp_type: 0\n", "transport: URMA_RTP\ntp_type: RTP\n",
        "transport: UB_RTP\ntp_type: 0\n"})
    assert(validate_endpoint(parse(legacy + declaration)) == TransportKind::kRtp);
  assert(validate_endpoint(parse("protocol: UB_RTP\n")) == TransportKind::kRtp);

  // Disagreeing or unsupported declarations are rejected before any RA work.
  reject(legacy + "transport: UB_CTP\ntp_type: RTP\n", "disagree");
  reject(legacy + "transport: UB_RTP\ntp_type: 1\n", "disagree");
  reject(legacy + "tp_type: 2\n", "rejects");
  reject(legacy + "transport:\n", "rejects");
  reject(legacy + "tp_type: 1junk\n", "rejects");
  reject(legacy + "transport: UB_CTP\ntransport: RTP\n", "duplicate");
  reject(legacy + "transport: RTP\ntransport: UB_CTP\n", "duplicate");
  reject(legacy + "transport: UB_RTP\ntransport: UB_CTP\n", "duplicate");
  reject(legacy + "qp_key:\n size: 32\n value: 0000\n", "duplicate");

  // Resolution: legacy default CTP; explicit declarations honored; UMC_JETTY_TP
  // overrides and must not contradict an explicit endpoint declaration.
  bool declared = true;
  assert(resolve(legacy, declared, nullptr) == TransportKind::kCtp && !declared);
  assert(resolve(legacy + "transport: UB_RTP\n", declared, nullptr) == TransportKind::kRtp && declared);
  assert(resolve(legacy, declared, "rtp") == TransportKind::kRtp && !declared);
  assert(resolve(legacy, declared, "RTP") == TransportKind::kRtp && !declared);
  assert(resolve(legacy, declared, "ctp") == TransportKind::kCtp && !declared);
  assert(resolve(legacy + "transport: UB_RTP\n", declared, "rtp") == TransportKind::kRtp && declared);
  assert(resolve(legacy + "transport: UB_CTP\n", declared, "ctp") == TransportKind::kCtp && declared);
  for (const std::string bad : {"junk", "0", "1", "URMA_RTP"}) {
    try {
      resolve(legacy, declared, bad.c_str());
      assert(false);
    } catch (const std::runtime_error& error) {
      assert(std::string(error.what()).find("UMC_JETTY_TP") != std::string::npos);
    }
  }
  try {  // Environment contradicting an explicit declaration.
    resolve(legacy + "transport: UB_RTP\n", declared, "ctp");
    assert(false);
  } catch (const std::runtime_error& error) {
    assert(std::string(error.what()).find("contradicts") != std::string::npos);
  }
  try {
    resolve(legacy + "transport: UB_CTP\n", declared, "rtp");
    assert(false);
  } catch (const std::runtime_error& error) {
    assert(std::string(error.what()).find("contradicts") != std::string::npos);
  }
  unsetenv("UMC_JETTY_TP");

  // JFS priority slots are selected per transport kind.
  const std::array<bool, 4> ctp = {false, false, true, true};
  const std::array<bool, 4> rtp = {true, false, false, false};
  assert(select_priority(ctp.size(), TransportKind::kCtp, [&](unsigned i) { return ctp[i]; }) == 2);
  assert(select_priority(rtp.size(), TransportKind::kRtp, [&](unsigned i) { return rtp[i]; }) == 0);
  for (TransportKind kind : {TransportKind::kCtp, TransportKind::kRtp}) {
    const char* expected = kind == TransportKind::kRtp ? "RTP" : "CTP";
    for (unsigned count : {0u, 4u}) {
      try {
        select_priority(count, kind, [](unsigned) { return false; });
        assert(false);
      } catch (const std::runtime_error& error) {
        assert(std::string(error.what()).find(expected) != std::string::npos);
      }
    }
  }

  // Peer TP handle: absent/empty means zero (CTP), hex and decimal parse, junk
  // rejects, and UTP-style out-of-range values are still bounded by stoull.
  assert(peer_tp_handle(values) == 0);
  assert(peer_tp_handle(parse(legacy + "peer_tp_handle: \n")) == 0);
  assert(peer_tp_handle(parse(legacy + "peer_tp_handle: 0x1234567890abcdef\n")) == 0x1234567890abcdefULL);
  assert(peer_tp_handle(parse(legacy + "peer_tp_handle: 42\n")) == 42);
  try {
    peer_tp_handle(parse(legacy + "peer_tp_handle: 12x\n"));
    assert(false);
  } catch (const std::runtime_error& error) {
    assert(std::string(error.what()).find("peer_tp_handle") != std::string::npos);
  }
  try {
    peer_tp_handle(parse(legacy + "peer_tp_handle: -1\n"));
    assert(false);
  } catch (const std::exception&) {
  }

  // Wire bootstrap (DESC answer) parsing: the same map shape the file path
  // produces, so import_peer consumes either source identically.
  {
    const std::string qp(128, '0'), key(256, '0');
    const std::string full = "DESC " + std::string(32, '1') + " 3 " + qp + " " + key +
                             " 140000000000 1073741824 4711";
    const EndpointValues wire = parse_desc_line(full);
    assert(wire.at("transport") == "UB_RTP");
    assert(wire.at("peer_tp_handle") == "4711");
    assert(wire.at("qp_key.size") == "32");
    assert(wire.at("qp_key.value").size() == 128);
    assert(wire.at("mem_key.value").size() == 256);
    assert(wire.at("mem_key.size") == "128");
    assert(wire.at("remote_addr") == "140000000000");
    assert(wire.at("remote_size") == "1073741824");
    bool declared = false;
    assert(resolve_transport(wire, declared) == TransportKind::kRtp && declared);
    assert(peer_tp_handle(wire) == 4711);
  }
  {  // CTP answer: trailing zero handle, transport derives to CTP.
    const std::string qp(128, '0'), key(256, '0');
    const std::string full = "DESC " + std::string(32, '1') + " 3 " + qp + " " + key +
                             " 140000000000 1073741824 0";
    const auto wire = parse_desc_line(full);
    assert(wire.at("transport") == "UB_CTP");
    bool declared = false;
    assert(resolve_transport(wire, declared) == TransportKind::kCtp && declared);
    assert(peer_tp_handle(wire) == 0);
  }
  for (const std::string& bad : {
           std::string("DESC only-one-field"),
           std::string("TP_OK 4711"),
           std::string("DESC ") + std::string(32, '1'),
       }) {
    try {
      parse_desc_line(bad);
      assert(false);
    } catch (const std::runtime_error&) {
    }
  }

  std::cout << "ENDPOINT_CPU_CONTRACT_PASS\n";
}
