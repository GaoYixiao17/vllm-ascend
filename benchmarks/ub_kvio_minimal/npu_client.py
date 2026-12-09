"""Real NPU GET/PUT against host_server.c; no CPU data transfer fallback."""
import argparse
import ctypes
import json
import os
import re
import socket
import time
from pathlib import Path

HCCP_TAG = b"kvio-smoke"
HCCP_SOCK_EAGAIN = 128201
HCCP_NETWORK_OFFLINE = 1
CTRL_IO_TIMEOUT = 120.0
CTRL_POLL_INTERVAL = 0.02
LIBHCCP_CANDIDATES = (
    "libra.so",
    "libhccp.so",
    "libhccp.so.1",
    "libhccp.so.0",
    "/usr/local/Ascend/ascend-toolkit/latest/lib64/libra.so",
    "/usr/local/Ascend/driver/lib64/libra.so",
    "/usr/local/Ascend/driver/lib64/libhccp.so",
    "/usr/local/Ascend/driver/lib64/libhccp.so.1",
)
LIBHCCP_ENV = "UMC_HCCP_LIB"
LIBHCCP_SCAN_ROOT = "/usr/local/Ascend/driver"
LIBHCCP_SCAN_DEPTH = 3


def _ras_lib_rank(path):
    """Mirror host_server.c's ras_lib_rank: libra outranks libhccp."""
    name = os.path.basename(path)
    for prefix, base in (("libra.so", 3), ("libhccp.so", 1)):
        if name == prefix:
            return base + 2
        if name.startswith(prefix + "."):
            return base + 1
    return 0


def _scan_driver_tree(root, max_depth):
    """Find libra.so*/libhccp.so* under the Ascend driver tree (bounded depth)."""
    found = []
    stack = [(root, 0)]
    while stack:
        directory, depth = stack.pop()
        try:
            entries = list(os.scandir(directory))
        except OSError:
            continue
        for entry in entries:
            if entry.name.startswith("."):
                continue
            try:
                if entry.is_dir(follow_symlinks=True):
                    if depth < max_depth:
                        stack.append((entry.path, depth + 1))
                elif entry.is_file(follow_symlinks=True) and (
                        entry.name.startswith("libra.so")
                        or entry.name.startswith("libhccp.so")):
                    found.append(entry.path)
            except OSError:
                continue
    # Highest rank first (mirrors the C side's best-pick), then by path.
    found.sort(key=lambda p: (-_ras_lib_rank(p), p))
    return found


def libhccp_candidates():
    """RaSocket provider load targets in the same order host_server.c uses.

    The provider is libra.so (CANN ships it in its lib64 — the NPU side
    has CANN, and the production path HCCL/shmem dlopens the same library)
    or libhccp.so (the hcomm build; same ABI). The client-side HAL-direct
    fallback that host_server.c carries is deliberately NOT mirrored: the
    client runs where CANN exists, so libra always resolves. An explicit
    UMC_HCCP_LIB override is the whole list: a failing override is a hard
    error, never silently skipped."""
    override = os.environ.get(LIBHCCP_ENV, "")
    if override:
        return [override]
    return list(LIBHCCP_CANDIDATES) + _scan_driver_tree(LIBHCCP_SCAN_ROOT, LIBHCCP_SCAN_DEPTH)


def ip_text_to_raw(text):
    """Parse IPv4 or full IPv6-shaped EID text into (family, 16 raw bytes)."""
    for family in (socket.AF_INET, socket.AF_INET6):
        try:
            packed = socket.inet_pton(family, text)
        except OSError:
            continue
        raw = bytearray(16)
        raw[: len(packed)] = packed
        return family, bytes(raw)
    raise ValueError(f"{text!r} is neither IPv4 nor IPv6 (EID) text")


def eid_embedded_ipv4(text):
    """Fabric EIDs embed the control IPv4 in their low 32 bits."""
    family, raw = ip_text_to_raw(text)
    if family == socket.AF_INET:
        return text
    return socket.inet_ntop(socket.AF_INET, raw[12:16])


class _HccpIp(ctypes.Union):
    _fields_ = [("v4", ctypes.c_uint32), ("raw", ctypes.c_ubyte * 16)]


class _HccpRdev(ctypes.Structure):
    _fields_ = [("phy_id", ctypes.c_uint32), ("family", ctypes.c_int), ("ip", _HccpIp)]


class _HccpConnInfo(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_void_p), ("remote_ip", _HccpIp),
                ("port", ctypes.c_uint32), ("tag", ctypes.c_char * 192)]


class _HccpSockInfo(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_void_p), ("fd", ctypes.c_void_p), ("remote_ip", _HccpIp),
                ("status", ctypes.c_int), ("tag", ctypes.c_char * 192)]


class _HccpCloseInfo(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_void_p), ("fd", ctypes.c_void_p),
                ("disuse_linger", ctypes.c_int)]


class _TsdProcExtParam(ctypes.Structure):
    _fields_ = [("param_info", ctypes.c_char_p), ("param_len", ctypes.c_uint64)]


class _TsdProcOpenArgs(ctypes.Structure):
    _fields_ = [("proc_type", ctypes.c_int32), ("_pad0", ctypes.c_uint32),
                ("env_para_list", ctypes.c_void_p), ("env_cnt", ctypes.c_uint64),
                ("file_path", ctypes.c_void_p), ("path_len", ctypes.c_uint64),
                ("ext_param_list", ctypes.POINTER(_TsdProcExtParam)),
                ("ext_param_cnt", ctypes.c_uint64),
                ("sub_pid", ctypes.POINTER(ctypes.c_int32))]


class _RaInitConfig(ctypes.Structure):
    _fields_ = [("phy_id", ctypes.c_uint32), ("nic_position", ctypes.c_uint32),
                ("hdc_type", ctypes.c_int), ("enable_hdc_async", ctypes.c_bool)]


# Module state: the HDC session bootstrap (aclrtSetDevice + TsdProcessOpen +
# RaInit) must run exactly once per process before any HDC RaSocket opcode.
_HDC_SESSION_READY = False


def ensure_hdc_session(device_id, provider_lib):
    """Bring up the HDC session every HDC RaSocket opcode requires.

    Mirrors spdk's HcommEndpointCreate (nvme_hcomm_resource.c) and kvio_urma's
    initialize_owned_ra (runtime.cpp): aclrtSetDevice + TsdProcessOpen(
    TSD_SUB_PROC_HCCP, \"--hdcType=18\") + RaInit(hdcType=18) establishes the
    client<->device-OS rs daemon session. Without it RaSocketWhiteListAdd /
    RaSocketBatchConnect fail instantly host-side with SOCK_CLOSE/128203 —
    the request never leaves libra. Idempotent: only the first call per
    process does work; later calls are a no-op so multiple
    RaSocketControl/ras instances share one session."""
    global _HDC_SESSION_READY
    if _HDC_SESSION_READY:
        return
    # Step 1: bind the device (torch.npu.set_device may already have done
    # this; aclrtSetDevice is idempotent, so calling it again is safe).
    try:
        acl = ctypes.CDLL("libascendcl.so")
        acl.aclrtSetDevice.argtypes = [ctypes.c_int32]
        acl.aclrtSetDevice.restype = ctypes.c_int32
        ret = acl.aclrtSetDevice(device_id)
        if ret != 0:
            print(f"WARNING: aclrtSetDevice({device_id}) ret={ret}", flush=True)
    except OSError:
        print("WARNING: libascendcl.so not found; assuming the device is "
              "already bound (e.g. torch.npu)", flush=True)
    # Step 2: spawn the device-side hccp rs subprocess with HDC enabled.
    tsd = ctypes.CDLL("libtsdclient.so")
    tsd.TsdProcessOpen.argtypes = [ctypes.c_uint32,
                                   ctypes.POINTER(_TsdProcOpenArgs)]
    tsd.TsdProcessOpen.restype = ctypes.c_uint32
    hdc_arg = b"--hdcType=18"
    ext = _TsdProcExtParam(param_info=hdc_arg, param_len=len(hdc_arg) + 1)
    sub_pid = ctypes.c_int32(0)
    open_args = _TsdProcOpenArgs(proc_type=0,  # TSD_SUB_PROC_HCCP
                                 ext_param_list=ctypes.pointer(ext),
                                 ext_param_cnt=1,
                                 sub_pid=ctypes.pointer(sub_pid))
    ret = tsd.TsdProcessOpen(device_id, ctypes.byref(open_args))
    if ret != 0:
        raise RuntimeError(
            f"TsdProcessOpen failed ret={ret}; the device-side hccp rs "
            f"subprocess cannot be spawned, HDC RaSocket calls will fail")
    # Step 3: create the HDC client + sync/async sessions (RaHdcInit).
    if not hasattr(provider_lib, "RaInit"):
        raise RuntimeError("provider library lacks RaInit; cannot establish "
                           "the HDC session")
    provider_lib.RaInit.argtypes = [ctypes.POINTER(_RaInitConfig)]
    provider_lib.RaInit.restype = ctypes.c_int
    cfg = _RaInitConfig(phy_id=device_id, nic_position=1, hdc_type=18,
                        enable_hdc_async=True)
    ret = provider_lib.RaInit(ctypes.byref(cfg))
    if ret != 0:
        # HCCL may already own RA in this process (RaHdcInit returns -EEXIST);
        # the session then exists, which is all we need.
        print(f"NOTE: RaInit ret={ret} (HDC session may already exist); "
              "continuing", flush=True)
    _HDC_SESSION_READY = True


class _HccpWlistInfo(ctypes.Structure):
    _fields_ = [("remote_ip", _HccpIp), ("conn_limit", ctypes.c_uint),
                ("tag", ctypes.c_char * 192)]


class RaSocketControl:
    """RaSocket control channel over the RA provider (libra.so/libhccp.so).

    Socket-semantics API whose calls are proxied through the HDC mailbox into
    the Ascend device's network namespace: reachable on EID-only fabrics where
    host TCP cannot route. Mirrors the ABI host_server.c dlopen's (dual
    v1/v2 symbol names), so both ends must use the same tag. Line-oriented
    '\\n'-terminated protocol."""

    def __init__(self, phy_id, local_addr, server_addr, port):
        self._lib = None
        self._handle = None
        self._fd = None
        override = os.environ.get(LIBHCCP_ENV, "")
        tried = []
        for name in libhccp_candidates():
            tried.append(name)
            try:
                self._lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        if self._lib is None:
            if override:
                raise RuntimeError(
                    f"{LIBHCCP_ENV}={override} dlopen failed; an explicit "
                    "override is a hard error, no fallback was attempted"
                )
            raise RuntimeError(
                "No RaSocket provider found (libra.so from CANN's lib64, or"
                " libhccp.so with the same ABI); set "
                f"{LIBHCCP_ENV}=/path/libra.so to override; tried: "
                + ", ".join(tried)
            )
        for struct, size in ((_HccpRdev, 24), (_HccpConnInfo, 224),
                             (_HccpSockInfo, 232), (_HccpCloseInfo, 24)):
            assert ctypes.sizeof(struct) == size, f"{struct.__name__} ABI drift"
        local_family, local_raw = ip_text_to_raw(local_addr)
        server_family, server_raw = ip_text_to_raw(server_addr)
        if local_family != server_family:
            raise ValueError("local and server addresses must use the same family")
        self._fn = self._load_symbols()
        # HDC session bootstrap (aclrtSetDevice + TsdProcessOpen + RaInit):
        # without it every HDC RaSocket opcode below fails host-side with
        # SOCK_CLOSE/128203. Idempotent at module level.
        ensure_hdc_session(phy_id, self._lib)
        rdev = _HccpRdev()
        rdev.phy_id = phy_id
        rdev.family = local_family
        rdev.ip.raw = (ctypes.c_ubyte * 16).from_buffer_copy(local_raw)
        handle = ctypes.c_void_p()
        ret = self._fn["init"](HCCP_NETWORK_OFFLINE, rdev, ctypes.byref(handle))
        if ret != 0 or not handle:
            raise RuntimeError(f"RaSocketInit failed ret={ret} phy_id={phy_id}")
        self._handle = handle
        # Register the connect in the device-side rs subprocess's whitelist
        # BEFORE connecting: unregistered connects are rejected instantly
        # (RaSocketBatchConnect returns SOCK_CLOSE/128203). Mirrors spdk's
        # nvme_hcomm_ra_socket_connect (nvme_hcomm_connect.c): the whitelist
        # entry's tag must equal the connect tag.
        self._wlist = _HccpWlistInfo()
        self._wlist.remote_ip.raw = (ctypes.c_ubyte * 16).from_buffer_copy(server_raw)
        self._wlist.conn_limit = 1
        self._wlist.tag = HCCP_TAG
        if self._fn.get("wlist_add"):
            ret = self._fn["wlist_add"](handle, ctypes.byref(self._wlist), 1)
            if ret != 0:
                print(f"RaSocketWhiteListAdd non-fatal ret={ret}", flush=True)
        conn = _HccpConnInfo()
        conn.handle = handle
        conn.remote_ip.raw = (ctypes.c_ubyte * 16).from_buffer_copy(server_raw)
        conn.port = port
        conn.tag = HCCP_TAG
        ret = self._fn["connect"](ctypes.byref(conn), 1)
        # 0 = initiated; SOCK_EAGAIN = already in progress (both fine, spdk
        # semantics); anything else is a real error.
        if ret != 0 and ret != HCCP_SOCK_EAGAIN:
            self.close()
            raise RuntimeError(f"RaSocketBatchConnect failed ret={ret} port={port}")
        deadline = time.monotonic() + CTRL_IO_TIMEOUT
        while time.monotonic() < deadline:
            info = _HccpSockInfo()
            info.handle = handle
            info.remote_ip.raw = (ctypes.c_ubyte * 16).from_buffer_copy(server_raw)
            info.tag = HCCP_TAG
            connected = ctypes.c_uint(0)
            ret = self._fn["get"](1, ctypes.byref(info), 1, ctypes.byref(connected))
            if ret == 0 and connected.value >= 1:
                self._fd = info.fd
                return
            if ret != 0 and ret != HCCP_SOCK_EAGAIN:
                self.close()
                raise RuntimeError(f"RaGetSockets failed ret={ret} while connecting")
            time.sleep(CTRL_POLL_INTERVAL)
        self.close()
        raise RuntimeError(f"RaSocket connect timeout after {CTRL_IO_TIMEOUT}s (tag={HCCP_TAG!r})")

    @staticmethod
    def _load_sym(lib, v1, v2):
        """Resolve one RaSocket symbol under its v1 CamelCase or v2
        lowercase export name; provider builds differ in which they use."""
        try:
            return getattr(lib, v1)
        except AttributeError:
            try:
                return getattr(lib, v2)
            except AttributeError:
                return None

    def _load_symbols(self):
        """Typed dlsym of the seven required RaSocket functions."""
        specs = (
            ("init", ("RaSocketInit", "ra_socket_init"),
             [ctypes.c_int, _HccpRdev, ctypes.POINTER(ctypes.c_void_p)]),
            ("connect", ("RaSocketBatchConnect", "ra_socket_batch_connect"),
             [ctypes.POINTER(_HccpConnInfo), ctypes.c_uint]),
            ("get", ("RaGetSockets", "ra_get_sockets"),
             [ctypes.c_uint, ctypes.POINTER(_HccpSockInfo), ctypes.c_uint,
              ctypes.POINTER(ctypes.c_uint)]),
            ("send", ("RaSocketSend", "ra_socket_send"),
             [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_ulonglong,
              ctypes.POINTER(ctypes.c_ulonglong)]),
            ("recv", ("RaSocketRecv", "ra_socket_recv"),
             [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_ulonglong,
              ctypes.POINTER(ctypes.c_ulonglong)]),
            ("close", ("RaSocketBatchClose", "ra_socket_batch_close"),
             [ctypes.POINTER(_HccpCloseInfo), ctypes.c_uint]),
            ("deinit", ("RaSocketDeinit", "ra_socket_deinit"),
             [ctypes.c_void_p]),
            # Optional: older provider builds lack the whitelist API. Without
            # it the connect is refused instantly (SOCK_CLOSE), so treat a
            # missing pair as a soft error surfaced at connect time.
            ("wlist_add", ("RaSocketWhiteListAdd", "ra_socket_white_list_add"),
             [ctypes.c_void_p, ctypes.POINTER(_HccpWlistInfo), ctypes.c_uint]),
            ("wlist_del", ("RaSocketWhiteListDel", "ra_socket_white_list_del"),
             [ctypes.c_void_p, ctypes.POINTER(_HccpWlistInfo), ctypes.c_uint]),
        )
        required = ("init", "connect", "get", "send", "recv", "close", "deinit")
        fns = {}
        missing = []
        for key, (v1, v2), argtypes in specs:
            fn = self._load_sym(self._lib, v1, v2)
            if fn is None:
                if key in required:
                    missing.append(f"{v1}/{v2}")
                continue
            fn.argtypes = argtypes
            fn.restype = ctypes.c_int
            fns[key] = fn
        if missing:
            raise RuntimeError(
                "RaSocket provider is missing symbols (tried v1/v2 names): "
                + ", ".join(missing)
            )
        if "wlist_add" not in fns:
            print("WARNING: provider lacks RaSocketWhiteListAdd; the rs "
                  "subprocess will likely refuse the connect (128203)",
                  flush=True)
        return fns

    def command(self, text):
        """Send one command line, return the reply line without the newline."""
        payload = (text + "\n").encode()
        sent = 0
        deadline = time.monotonic() + CTRL_IO_TIMEOUT
        while sent < len(payload):
            n = ctypes.c_ulonglong(0)
            ret = self._fn["send"](self._fd, payload[sent:], len(payload) - sent,
                                    ctypes.byref(n))
            if ret == 0 and n.value > 0:
                sent += int(n.value)
                deadline = time.monotonic() + CTRL_IO_TIMEOUT
                continue
            if ret == HCCP_SOCK_EAGAIN:
                if time.monotonic() > deadline:
                    raise RuntimeError("RaSocket send timeout")
                time.sleep(CTRL_POLL_INTERVAL)
                continue
            raise RuntimeError(f"RaSocketSend failed ret={ret}")
        line = bytearray()
        deadline = time.monotonic() + CTRL_IO_TIMEOUT
        while True:
            chunk = ctypes.create_string_buffer(128)
            n = ctypes.c_ulonglong(0)
            ret = self._fn["recv"](self._fd, chunk, len(chunk), ctypes.byref(n))
            if ret == 0 and n.value > 0:
                for i in range(int(n.value)):
                    line.append(chunk.raw[i])
                    if chunk.raw[i] == 0x0A:
                        return line.decode().rstrip("\n")
                deadline = time.monotonic() + CTRL_IO_TIMEOUT
                continue
            if ret == HCCP_SOCK_EAGAIN:
                if time.monotonic() > deadline:
                    raise RuntimeError("RaSocket recv timeout")
                time.sleep(CTRL_POLL_INTERVAL)
                continue
            raise RuntimeError(f"RaSocketRecv failed ret={ret}")

    def close(self):
        if self._fd is not None and self._handle is not None:
            close_info = _HccpCloseInfo()
            close_info.handle = self._handle
            close_info.fd = self._fd
            close_info.disuse_linger = 0
            self._fn["close"](ctypes.byref(close_info), 1)
            self._fd = None
        if self._handle is not None:
            # Drop the whitelist entry so the rs subprocess does not
            # accumulate stale entries across reconnect cycles (spdk parity).
            if getattr(self, "_wlist", None) is not None and self._fn.get("wlist_del"):
                self._fn["wlist_del"](self._handle, ctypes.byref(self._wlist), 1)
                self._wlist = None
            self._fn["deinit"](self._handle)
            self._handle = None


class TcpControl:
    """Host TCP control channel for IP-reachable labs."""

    def __init__(self, server_ip, port):
        self._sock = socket.create_connection((server_ip, port), timeout=15)
        self._sock.settimeout(CTRL_IO_TIMEOUT)
        self._file = self._sock.makefile("rwb", buffering=0)

    def command(self, text):
        self._file.write((text + "\n").encode())
        return self._file.readline().decode().rstrip("\n")

    def close(self):
        try:
            self._file.close()
        finally:
            self._sock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-ip", required=True)
    parser.add_argument("--server-ip", required=True)
    parser.add_argument("--port", type=int, default=29761)
    parser.add_argument("--endpoints",
                        help="Optional server snapshot file; the live control plane "
                             "(DESC) is the bootstrap source of truth, and an "
                             "--endpoints file is only read to pre-select the "
                             "transport type before the server is asked.")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--qp-num", type=int, default=8)
    parser.add_argument("--counts", type=int, nargs="+", default=[1])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--operations", nargs="+", choices=["GET", "PUT"], default=["GET", "PUT"])
    parser.add_argument("--result", default="npu-result.json")
    parser.add_argument("--jetty-tp", choices=["ctp", "rtp"], default=None,
                        help="Transport-point type: ctp is UB-C, rtp is UB-G. Unset "
                             "follows the endpoint file's transport field, then the "
                             "UMC_JETTY_TP env, then ctp. Forwarded to the UMC runtime "
                             "through UMC_JETTY_TP and must match the server.")
    parser.add_argument("--oob-mode", choices=["ra_socket", "tcp"],
                        default=os.environ.get("UMC_OOB_MODE", "ra_socket"),
                        help="Control-plane transport to host_server: ra_socket (default, for "
                             "EID-only fabrics where host TCP cannot route) or tcp (IP-reachable "
                             "labs). The UMC data-path bootstrap keeps its own static_config OOB.")
    parser.add_argument("--reciprocal-import-log", help="Log receiving this process's UMC stdout/stderr; experimental RM reciprocal import")
    args = parser.parse_args()
    # UB-G keeps the Ubc profile and flips only the transport-point type to RTP;
    # nothing normalizes CTP into RTP implicitly, so the choice must be symmetric
    # on both ends. Resolution order: explicit --jetty-tp, UMC_JETTY_TP env, an
    # optional --endpoints snapshot's transport field, ctp. The DESC handshake
    # then re-checks the server's live answer and refuses a disagreement loudly
    # instead of the silent empty-CQ hang a mismatched pair otherwise produces.
    endpoint_tp = None
    if args.endpoints:
        try:
            endpoint_text = Path(args.endpoints).read_text()
            m = re.search(r"^\s*transport:\s*UB_(RTP|CTP)\b", endpoint_text, re.M)
            if m:
                endpoint_tp = m.group(1).lower()
        except OSError:
            pass  # a stale/missing snapshot is fine; DESC is authoritative
    if args.jetty_tp is not None:
        jetty_tp = args.jetty_tp
        jetty_tp_explicit = True
    elif os.environ.get("UMC_JETTY_TP"):
        jetty_tp = os.environ["UMC_JETTY_TP"]
        jetty_tp_explicit = True
    else:
        jetty_tp = endpoint_tp or None
        jetty_tp_explicit = endpoint_tp is not None
        if endpoint_tp:
            print(f"jetty-tp: following endpoint snapshot transport={jetty_tp}", flush=True)
    if jetty_tp_explicit and not jetty_tp:
        parser.error("explicit transport selection arrived empty")
    if not jetty_tp_explicit:
        # Nothing chose yet: the DESC handshake will follow the live server.
        jetty_tp = "ctp"  # provisional; replaced by the server's answer
    elif endpoint_tp and endpoint_tp != jetty_tp:
        parser.error(
            f"--jetty-tp {jetty_tp} contradicts the endpoint snapshot's transport "
            f"UB_{endpoint_tp.upper()}; a mismatched pair hangs with empty CQs. "
            f"Restart the server with UMC_JETTY_TP={jetty_tp} or pass "
            f"--jetty-tp {endpoint_tp}.")
    args.jetty_tp = jetty_tp
    os.environ["UMC_JETTY_TP"] = jetty_tp
    if not all(1 <= n <= 4096 for n in args.counts) or args.rounds < 1:
        parser.error("counts must be 1..4096 and rounds positive")
    import torch
    import torch_npu  # noqa: F401
    torch.npu.set_device(args.device)
    total = torch.npu.get_device_properties(args.device).total_memory
    torch.npu.set_per_process_memory_fraction(256 * 1024**2 / total, args.device)
    torch.npu.reset_peak_memory_stats(args.device)
    # Initialize the NPU runtime before loading the KVIO extension libraries.
    import ub_kv_ops
    import ub_kvio_ext  # noqa: F401
    device = f"npu:{args.device}"
    count = max(args.counts)
    payload = torch.full((count * 576 + 128,), 0xa5, dtype=torch.uint8, device=device)
    scalar = lambda x: torch.tensor([x], dtype=torch.int64, device=device)
    zeros = torch.zeros(count, dtype=torch.int64, device=device)
    blocks = torch.arange(1, count + 1, dtype=torch.int64, device=device)
    offsets = torch.arange(count, dtype=torch.int64, device=device) * 576
    lengths = torch.full((count,), 576, dtype=torch.int64, device=device)
    # Capacity < 4 selects the kernel's documented blockId*4096 addressing path.
    table = torch.zeros((1, 2), dtype=torch.int64, device=device)
    task, model, namespace = scalar(1), scalar(0), scalar(1)
    records = []
    result = {"passed": False, "scope": "NPU single-sided GET/PUT to remote Host memory"}
    initialized = False
    control = None
    try:
        # Control plane first: it is the sole source of truth for the data
        # plane's bootstrap facts (EID, jetty id, qp key, mem key, remote
        # addr/size, peer TP handle). The announcement precedes DESC on
        # purpose: the server's RTP answer looks up the transport point
        # towards THIS client, which it can only do after learning our EID.
        # A YAML rendered from the reply is only the bridge's required input
        # format (memory filesystem, deleted after ub_init); the server's
        # own endpoint file remains a human-readable snapshot.
        if args.oob_mode == "ra_socket":
            control = RaSocketControl(args.device, args.local_ip, args.server_ip, args.port)
        else:
            control = TcpControl(eid_embedded_ipv4(args.server_ip), args.port)

        def command(text):
            reply = control.command(text)
            assert reply == "OK", (text, reply)

        command(f"EID {args.local_ip}")
        reply = control.command("DESC")
        fields = reply.split()
        if len(fields) < 8 or fields[0] != "DESC":
            raise RuntimeError(f"bad DESC reply: {reply!r}")
        (server_eid, server_jetty, server_qp, server_key,
         server_addr, server_size, server_tp) = fields[1:8]
        # The server answers tp_handle=0 for CTP and a live handle for RTP:
        # when nothing explicitly chose our side, follow the server instead
        # of defaulting to ctp and silently mismatching into empty CQs.
        server_tp = "rtp" if int(server_tp) != 0 else "ctp"
        if not jetty_tp_explicit:
            jetty_tp = server_tp
            args.jetty_tp = jetty_tp
            os.environ["UMC_JETTY_TP"] = jetty_tp
            print(f"jetty-tp: following the server's answer ({jetty_tp})", flush=True)
        elif jetty_tp != server_tp:
            raise RuntimeError(
                f"--jetty-tp {jetty_tp} contradicts the live server ({server_tp}); "
                f"a mismatched pair hangs with empty CQs. Restart the server with "
                f"UMC_JETTY_TP={jetty_tp} or pass --jetty-tp {server_tp}.")
        peer_tp_handle = fields[7] if server_tp == "rtp" and int(fields[7]) != 0 else None
        if jetty_tp == "rtp":
            assert peer_tp_handle, (
                f"RTP data plane needs a nonzero peer_tp_handle, server "
                f"replied: {reply!r}")
        # The bridge consumes a YAML path, so the DESC reply is rendered into
        # that format on a memory filesystem (no disk, no cross-machine copy,
        # deleted after ub_init): the control plane stays the only source of
        # truth, and the server-side endpoint file is just a snapshot.
        generated = Path("/dev/shm") / f"kvio-endpoint-{os.getpid()}.yaml"
        generated.write_text(
            "version: 1\n"
            "cluster:\n"
            "  protocol: UB_PROTO\n"
            f"  transport: UB_{jetty_tp.upper()}\n"
            "  token_policy: NONE\n"
            "peers:\n"
            "  - name: host-memory\n"
            f"    eid: {server_eid}\n"
            "    net_addr:\n"
            "      kind: NONE\n"
            "    jetties:\n"
            f"      - jetty_id: {server_jetty}\n"
            "        qp_key:\n"
            "          size: 32\n"
            f"          value: {server_qp}\n"
            "        segs:\n"
            "          - seg_id: 0\n"
            "            mem_key:\n"
            f"              size: {len(server_key) // 2}\n"
            f"              value: {server_key}\n"
            f"            remote_addr: {server_addr}\n"
            f"            remote_size: {server_size}\n"
            + (f"    peer_tp_handle: {peer_tp_handle}\n" if peer_tp_handle else ""))
        print(f"endpoint bootstrap: DESC over control plane -> {generated}", flush=True)
        import shutil as _sh; _sh.copy(generated, "/tmp/last_endpoint_debug.yaml")
        ok = ub_kv_ops.ub_init(
            local_ip=args.local_ip, remote_ips=[args.server_ip], port=args.port,
            qp_num=args.qp_num, phy_id=args.device, stripe_count=256,
            oob_mode="static_config", profile="ubc", conn_mode="rm",
            static_endpoints_yaml=str(generated.resolve()),
            cache_addrs=[payload.data_ptr()], cache_lens=[payload.numel()],
            rdma_read_block_size=4096, rdma_write_block_size=4096)
        generated.unlink(missing_ok=True)  # the bridge parsed it; drop the copy
        initialized = bool(ok)
        assert initialized and ub_kv_ops.ub_is_ready(), "ub_init did not become ready"
        snapshot = ub_kv_ops.ub_get_resource_snapshot()
        print("RESOURCE", snapshot, flush=True)
        result["resource_snapshot"] = str(snapshot)
        def pattern(n, seed):
            return torch.tensor([
                ((i * 73 + (i >> 8) * 19 + seed * 31) ^ ((i >> 3) + seed)) & 255
                for i in range(n * 576)], dtype=torch.uint8)

        if args.reciprocal_import_log:
            # Use the runtime's actual allocated endpoint, not an invented jetty ID.
            matches = re.findall(r"CreateLocalJetty ok:.*?uasid=(\d+) id=(\d+).*?localEid=(\S+)",
                                 Path(args.reciprocal_import_log).read_text())
            assert matches, "runtime did not log its allocated local endpoint"
            uasid, jetty, eid = matches[0]
            if args.jetty_tp == "rtp":
                # Extended RTP import requires the client's transport-point
                # handle; CTP imports never needed one.
                tp = re.findall(r"tpHandle[=:](\d+)",
                                Path(args.reciprocal_import_log).read_text())
                assert tp, "UB-G reciprocal import needs the client tpHandle in the runtime log"
                command(f"IMPORT {eid} {uasid} {jetty} 4242 {tp[-1]}")
            else:
                command(f"IMPORT {eid} {uasid} {jetty} 4242")

        for n in args.counts:
            for r in range(args.rounds):
                for name in args.operations:
                    opcode, seed = (0x46, 1 + r * 2) if name == "GET" else (0x45, 102 + r * 2)
                    expected = pattern(n, seed)
                    payload.fill_(0xa5)
                    if name == "GET":
                        command(f"FILL {n} {seed}")
                    else:
                        payload[:n * 576].copy_(expected)
                        command(f"CLEAR {n} {seed}")
                    torch.npu.synchronize(args.device)
                    start = time.monotonic()
                    error = torch.ops._C_ascend.npu_get_put_batch(
                        task, model, namespace, scalar(n), scalar(opcode),
                        zeros, blocks, offsets, zeros, lengths, table)
                    done = torch.ops._C_ascend.npu_send_wait(task, scalar(n))
                    torch.npu.synchronize(args.device)
                    elapsed = time.monotonic() - start
                    codes = (int(error.reshape(-1)[0].item()), int(done.reshape(-1)[0].item()))
                    actual = payload.cpu()
                    if codes != (0, 0):
                        result["failed_io"] = dict(operation=name, count=n, codes=codes,
                            payload_matches=bool(torch.equal(actual[:n * 576], expected)),
                            actual_prefix=actual[:32].tolist(), expected_prefix=expected[:32].tolist())
                        # Server-side verification reply is diagnostics only.
                        result["failed_io"]["remote_verify_reply"] = control.command(
                            f"VERIFY {n} {seed}")
                        print("FAILED_IO", json.dumps(result["failed_io"]), flush=True)
                        try:
                            diag = ub_kv_ops.ub_dump_diag()
                            Path(args.result + ".diag.json").write_text(json.dumps(diag, indent=2))
                            print("DIAG", {k: v for k, v in diag.items()
                                           if k in ("hw_async_events", "hw_cr_errs", "jetty_state_name")}, flush=True)
                        except Exception as diag_error:
                            print("DIAG_ERROR", repr(diag_error), flush=True)
                    assert codes == (0, 0), (name, n, codes)
                    assert torch.equal(actual[:n * 576], expected), (name, n, "payload mismatch")
                    assert bool((actual[n * 576:] == 0xa5).all()), "local guard modified"
                    command(f"VERIFY {n} {seed}")
                    rec = dict(operation=name, count=n, bytes_per_io=576, round=r,
                               seconds=elapsed, errors=codes, payload_and_guards=True)
                    records.append(rec)
                    print("PASS", json.dumps(rec), flush=True)
        result["passed"] = True
    except BaseException as exc:
        result["error"] = repr(exc)
        raise
    finally:
        result["cases"] = records
        result["peak_allocated_MiB"] = torch.npu.max_memory_allocated(args.device) / 1024**2
        result["peak_reserved_MiB"] = torch.npu.max_memory_reserved(args.device) / 1024**2
        Path(args.result).write_text(json.dumps(result, indent=2) + "\n")
        try:
            generated.unlink(missing_ok=True)
        except (NameError, OSError):
            pass  # never created, or already removed after ub_init
        if control:
            try:
                control.command("QUIT")
            except (OSError, RuntimeError):
                pass
            control.close()
        if initialized:
            ub_kv_ops.ub_destroy()


if __name__ == "__main__":
    main()
