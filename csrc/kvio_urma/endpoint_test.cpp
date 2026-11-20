// SPDX-License-Identifier: Apache-2.0
#include "endpoint.hpp"
#include <array>
#include <cassert>
#include <iostream>
#include <sstream>
using namespace native_urma;

static EndpointValues parse(const std::string& text) {
  std::istringstream file(text);
  return read_ctp_endpoint(file);
}
static void reject(const std::string& text, const std::string& message) {
  try {
    parse(text);
    assert(false);
  } catch (const std::runtime_error& error) {
    assert(std::string(error.what()).find(message) != std::string::npos);
  }
}
int main() {
  const std::string legacy =
      "version: 1\ncluster:\n  protocol: UB_PROTO\n  token_policy: NONE\npeers:\n"
      "  - name: host-memory\n    eid: 001122\n    qp_key:\n      size: 32\n      value: abcd\n"
      "    mem_key:\n      size: 48\n      value: ef01\n    remote_addr: 4096\n    remote_size: 8192\n";
  auto values = parse(legacy);
  assert(values.at("qp_key.size") == "32" && values.at("mem_key.value") == "ef01");
  assert(!validate_ctp_endpoint(values));  // ABI4-compatible default, not peer attestation.
  assert(!validate_ctp_endpoint({}));
  for (const std::string declaration :
       {"transport: UB_CTP\n", "tp_type: 1\n", "transport: 'CTP' \r\n", "transport: UB_CTP\ntp_type: URMA_CTP\n"})
    assert(validate_ctp_endpoint(parse(legacy + declaration)));
  assert(validate_ctp_endpoint(parse("protocol: UB_CTP\n")));
  reject(legacy + "transport: RTP\n", "CTP only");
  reject(legacy + "tp_type: 0\n", "CTP only");
  reject(legacy + "tp_type: 2\n", "CTP only");
  reject(legacy + "transport: UB_CTP\ntp_type: RTP\n", "CTP only");
  reject("protocol: UB_RTP\n", "CTP only");
  reject(legacy + "transport:\n", "CTP only");
  reject(legacy + "tp_type: 1junk\n", "CTP only");
  reject(legacy + "transport: UB_CTP\ntransport: RTP\n", "duplicate");
  reject(legacy + "transport: RTP\ntransport: UB_CTP\n", "duplicate");
  reject(legacy + "qp_key:\n size: 32\n value: 0000\n", "duplicate");
  const std::array<bool, 4> ctp = {false, false, true, true};
  assert(select_ctp_priority(ctp.size(), [&](unsigned i) { return ctp[i]; }) == 2);
  for (unsigned count : {0u, 4u}) {
    try {
      select_ctp_priority(count, [](unsigned) { return false; });
      assert(false);
    } catch (const std::runtime_error& error) {
      assert(std::string(error.what()).find("no RTP fallback") != std::string::npos);
    }
  }
  std::cout << "CTP_ENDPOINT_CPU_CONTRACT_PASS\n";
}
