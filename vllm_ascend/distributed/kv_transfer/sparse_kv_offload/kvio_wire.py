# SPDX-License-Identifier: Apache-2.0
"""Config-driven UB-G wire bootstrap for the engine paths.

The fixed endpoint-file mode imports a transport point that belongs to an
export session which may have torn down since (UMC_DETACH_POLICY=unimport
invalidates it), so WQEs land in a dead jetty and drain as -55. The e2e
driver always bootstraps live (HELLO/TRANSPORT/NDESC/DESC/IMPORT); this
module gives engine configs the same dynamic path via
``kvio_urma_wire_server``/``kvio_urma_wire_port``.
"""

import os
import socket
import tempfile


class KVWireControlConnection:
    """One OOB control connection carrying the two bootstrap phases."""

    # host_server's RaSocket wire framing: a 192-byte whitelist tag followed
    # by a 64-byte physical device id must precede any control command, or the
    # server parks the connection in raw mode and never answers HELLO.
    _RAS_TAG = b"kvio-smoke"
    _RAS_TAG_SIZE = 192
    _RAS_DEV_ID_SIZE = 64

    def __init__(self, server, port, *, device_id, transport=None, local_ip=None, timeout=30.0):
        self.server = server
        self.port = int(port)
        self._local_ip = local_ip
        self._connection = socket.create_connection((server, self.port), timeout=timeout)
        frame = bytearray(self._RAS_TAG_SIZE + self._RAS_DEV_ID_SIZE)
        frame[: len(self._RAS_TAG)] = self._RAS_TAG
        digits = str(device_id).encode()
        frame[self._RAS_TAG_SIZE : self._RAS_TAG_SIZE + len(digits)] = digits
        self._connection.sendall(bytes(frame))
        self._raw = self._connection.makefile("rwb", buffering=0)
        # Cooperative-teardown negotiation; an old server answering ERROR is
        # tolerated — every later reply check stays strict.
        if self._command("HELLO 1") != "OK 1":
            import sys

            print(f"[kvio_wire] NOTE: server did not negotiate HELLO 1", file=sys.stderr, flush=True)
        answer = self._command("TRANSPORT")
        if not answer.startswith("TRANSPORT "):
            raise RuntimeError(f"wire transport query failed: {answer}")
        self.transport = answer.split()[1]
        if transport and transport != self.transport:
            raise RuntimeError(f"requested transport {transport} contradicts the server's {self.transport}")
        # 0 RTP, 1 CTP — the requested_transport convention of aiv_init_wire.
        self.transport_code = 0 if self.transport == "rtp" else 1
        # The library publishes this side's reciprocal identity here during
        # aiv_attach; keep one file per process per connection.
        with tempfile.NamedTemporaryFile(prefix="kvio_wire_info_", delete=False) as handle:
            self.info_path = handle.name
        os.environ["KVIO_WIRE_INFO_FILE"] = self.info_path

    def _command(self, text):
        self._raw.write((text + "\n").encode())
        reply = self._raw.readline().decode().strip()
        if not reply:
            raise RuntimeError(f"wire control connection closed on {text!r}")
        return reply

    def bootstrap(self, local_eid):
        """Announce the local jetty EID and return the live DESC answer line."""
        announced = self._local_ip or local_eid
        reply = self._command(f"NDESC {announced}")
        if not reply.startswith("DESC "):
            raise RuntimeError(f"wire bootstrap NDESC failed: {reply}")
        return reply

    def reciprocal(self, info):
        """Forward the published identity so the server runs its IMPORT half."""
        parts = info.split()
        if len(parts) != 5:
            raise RuntimeError(f"malformed wire info line: {info!r}")
        eid, uasid, jetty_id, token, tp = parts
        reply = self._command(f"IMPORT {eid} {uasid} {jetty_id} {token} {tp}")
        # An old server answers a bare "OK"; a new one answers "OK <tp>" and
        # the echo must match what this side published.
        if reply == "OK":
            return
        if not reply.startswith("OK "):
            raise RuntimeError(f"server reciprocal IMPORT failed: {reply}")
        echoed = reply.split()[1]
        if echoed != tp:
            raise RuntimeError(
                f"server reciprocal import echoed tp={echoed}, expected {tp}: "
                "the server imported a different transport point than this side published"
            )

    def close(self):
        try:
            self._raw.close()
        except Exception:
            pass
        try:
            self._connection.close()
        except Exception:
            pass


class WireConfigOverlay:
    """Attribute overlay presenting wire callables through the engine's config.

    Keeps the transport-independent planner reading plain fields while the
    wire connection supplies the dynamic ones. An explicitly provided
    ``kvio_urma_bootstrap`` (the e2e contract) always takes precedence and
    never sees this overlay.
    """

    def __init__(self, base, connection):
        self._base = base
        self._connection = connection

    def __getattr__(self, name):
        if name == "kvio_urma_bootstrap":
            return self._connection.bootstrap
        if name == "kvio_urma_reciprocal":
            return self._connection.reciprocal
        if name == "kvio_urma_transport":
            return self._connection.transport_code
        if name == "kvio_bootstrap_identity":
            return f"{self._connection.server}:{self._connection.port}/{self._connection.transport}"
        return getattr(self._base, name)
