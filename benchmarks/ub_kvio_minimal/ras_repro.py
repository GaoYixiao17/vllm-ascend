"""Minimal RaSocket reproducer mirroring spdk's nvme_hcomm sequence:
RaGetDevEidInfoNum/List (lazy HDC init trigger?) -> RaSocketInit ->
RaSocketWhiteListAdd -> RaSocketBatchConnect -> RaGetSockets poll."""
import ctypes
import socket
import sys
import time

LIB = "/usr/local/Ascend/ascend-toolkit/latest/lib64/libra.so"
LOCAL = "0000:0000:0008:2d80:0010:0000:b642:8106"
SERVER = "0000:0000:0008:0280:0010:0000:ff00:0d06"
PORT = 33333
TAG = b"kvio-smoke"
EAGAIN, OFFLINE = 128201, 1


class Rai(ctypes.Structure):
    _fields_ = [("mode", ctypes.c_int), ("phy_id", ctypes.c_uint)]


class Ip(ctypes.Union):
    _fields_ = [("v4", ctypes.c_uint32), ("raw", ctypes.c_ubyte * 16)]


class Rdev(ctypes.Structure):
    _fields_ = [("phy_id", ctypes.c_uint), ("family", ctypes.c_int), ("ip", Ip)]


class EidInfo(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char * 64), ("type", ctypes.c_uint),
                ("eid_index", ctypes.c_uint), ("eid", Ip),
                ("die_id", ctypes.c_uint), ("chip_id", ctypes.c_uint),
                ("func_id", ctypes.c_uint), ("resv", ctypes.c_uint)]


class ConnInfo(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_void_p), ("remote_ip", Ip),
                ("port", ctypes.c_uint), ("tag", ctypes.c_char * 192)]


class SockInfo(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_void_p), ("fd", ctypes.c_void_p), ("remote_ip", Ip),
                ("status", ctypes.c_int), ("tag", ctypes.c_char * 192)]


class WlistInfo(ctypes.Structure):
    _fields_ = [("remote_ip", Ip), ("conn_limit", ctypes.c_uint),
                ("tag", ctypes.c_char * 192)]


def raw16(text):
    return (ctypes.c_ubyte * 16).from_buffer_copy(socket.inet_pton(socket.AF_INET6, text))


class RaInitCfg(ctypes.Structure):
    _fields_ = [("phy_id", ctypes.c_uint), ("nic_position", ctypes.c_uint),
                ("hdc_type", ctypes.c_int), ("enable_hdc_async", ctypes.c_bool)]


lib = ctypes.CDLL(LIB)

# Step 0: spdk/HcommEndpointCreate sequence — aclrtSetDevice + RaInit
# (hdcType=18) establishes the HDC session (RaHdcInit) that every later
# HDC socket opcode (WhiteListAdd/BatchConnect) requires; without it they
# all fail instantly with 128203.
class ProcExtParam(ctypes.Structure):
    _fields_ = [("param_info", ctypes.c_char_p), ("param_len", ctypes.c_uint64)]


class ProcOpenArgs(ctypes.Structure):
    _fields_ = [("proc_type", ctypes.c_int32), ("_pad0", ctypes.c_uint32),
                ("env_para_list", ctypes.c_void_p), ("env_cnt", ctypes.c_uint64),
                ("file_path", ctypes.c_void_p), ("path_len", ctypes.c_uint64),
                ("ext_param_list", ctypes.POINTER(ProcExtParam)),
                ("ext_param_cnt", ctypes.c_uint64), ("sub_pid", ctypes.POINTER(ctypes.c_int32))]


libascend = ctypes.CDLL("libascendcl.so")
libascend.aclrtSetDevice.argtypes = [ctypes.c_int32]
libascend.aclrtSetDevice.restype = ctypes.c_int32
print(f"aclrtSetDevice(0) ret={libascend.aclrtSetDevice(0)}", flush=True)

# TsdProcessOpen(TSD_SUB_PROC_HCCP=0, ext="--hdcType=18") — brings up the
# device-side hccp_service.rs child (kvio_urma runtime.cpp:185 parity).
libtsd = ctypes.CDLL("libtsdclient.so")
libtsd.TsdProcessOpen.argtypes = [ctypes.c_uint32, ctypes.POINTER(ProcOpenArgs)]
libtsd.TsdProcessOpen.restype = ctypes.c_uint32
hdc_arg = b"--hdcType=18"
ext = ProcExtParam(param_info=hdc_arg, param_len=len(hdc_arg) + 1)
sub_pid = ctypes.c_int32(0)
oa = ProcOpenArgs(proc_type=0, env_para_list=None, env_cnt=0, file_path=None,
                  path_len=0, ext_param_list=ctypes.pointer(ext), ext_param_cnt=1,
                  sub_pid=ctypes.pointer(sub_pid))
ret = libtsd.TsdProcessOpen(0, ctypes.byref(oa))
print(f"TsdProcessOpen ret={ret} subPid={sub_pid.value}", flush=True)

lib.RaInit.argtypes = [ctypes.POINTER(RaInitCfg)]
lib.RaInit.restype = ctypes.c_int
cfg = RaInitCfg(phy_id=0, nic_position=1, hdc_type=18, enable_hdc_async=True)
ret = lib.RaInit(ctypes.byref(cfg))
print(f"RaInit ret={ret} (phy=0 nic=1 hdc=18 async=True)", flush=True)
if ret != 0:
    print("NOTE: RaInit non-zero — HCCL may already own RA (EEXIST); continuing", flush=True)

lib.RaGetDevEidInfoNum.argtypes = [Rai, ctypes.POINTER(ctypes.c_uint)]
lib.RaGetDevEidInfoList.argtypes = [Rai, ctypes.POINTER(EidInfo), ctypes.POINTER(ctypes.c_uint)]
lib.RaSocketInit.argtypes = [ctypes.c_int, Rdev, ctypes.POINTER(ctypes.c_void_p)]
lib.RaSocketWhiteListAdd.argtypes = [ctypes.c_void_p, ctypes.POINTER(WlistInfo), ctypes.c_uint]
lib.RaSocketBatchConnect.argtypes = [ctypes.POINTER(ConnInfo), ctypes.c_uint]
lib.RaGetSockets.argtypes = [ctypes.c_uint, ctypes.POINTER(SockInfo), ctypes.c_uint,
                             ctypes.POINTER(ctypes.c_uint)]
lib.RaSocketWhiteListDel.argtypes = [ctypes.c_void_p, ctypes.POINTER(WlistInfo), ctypes.c_uint]
lib.RaSocketWhiteListDel.restype = ctypes.c_int
for n in ("RaGetDevEidInfoNum", "RaGetDevEidInfoList", "RaSocketInit",
          "RaSocketWhiteListAdd", "RaSocketBatchConnect", "RaGetSockets"):
    getattr(lib, n).restype = ctypes.c_int

# Step 1: spdk queries EIDs first — suspected lazy HDC/RA session init trigger.
rai = Rai(mode=OFFLINE, phy_id=0)
n = ctypes.c_uint(0)
ret = lib.RaGetDevEidInfoNum(rai, ctypes.byref(n))
print(f"RaGetDevEidInfoNum ret={ret} num={n.value}", flush=True)
if ret == 0 and n.value:
    arr = (EidInfo * n.value)()
    got = ctypes.c_uint(n.value)
    ret = lib.RaGetDevEidInfoList(rai, arr, ctypes.byref(got))
    print(f"RaGetDevEidInfoList ret={ret} got={got.value}", flush=True)
    for i in range(min(got.value, 8)):
        e = arr[i]
        eid_hex = bytes(e.eid.raw).hex(":")
        print(f"  [{i}] name={e.name.decode()} idx={e.eid_index} eid={eid_hex}", flush=True)

# Step 2: RaSocketInit (offline).
rdev = Rdev()
rdev.phy_id = 0
rdev.family = socket.AF_INET6
rdev.ip.raw = raw16(LOCAL)
handle = ctypes.c_void_p()
ret = lib.RaSocketInit(OFFLINE, rdev, ctypes.byref(handle))
print(f"RaSocketInit ret={ret} handle={handle.value}", flush=True)
if ret != 0 or not handle.value:
    sys.exit(1)

# Step 3: whitelist (spdk parity).
wl = WlistInfo()
wl.remote_ip.raw = raw16(SERVER)
wl.conn_limit = 1
wl.tag = TAG
ret = lib.RaSocketWhiteListAdd(handle, ctypes.byref(wl), 1)
print(f"RaSocketWhiteListAdd ret={ret}", flush=True)

# Step 4: batch connect (0 or EAGAIN ok).
conn = ConnInfo()
conn.handle = handle
conn.remote_ip.raw = raw16(SERVER)
conn.port = PORT
conn.tag = TAG
ret = lib.RaSocketBatchConnect(ctypes.byref(conn), 1)
print(f"RaSocketBatchConnect ret={ret}", flush=True)
if ret not in (0, EAGAIN):
    sys.exit(2)

# Step 5: poll RaGetSockets. WhiteListDel in finally: the whitelist entry
# outlives the client process, so without the del the device-OS rs keeps the
# pending connect (and its server-side TCP) alive forever — the exact leak
# that filled the server's 32 control-connection slots.
deadline = time.monotonic() + 120
last_status = None
try:
    while time.monotonic() < deadline:
        info = SockInfo()
        info.handle = handle
        info.remote_ip.raw = raw16(SERVER)
        info.tag = TAG
        connected = ctypes.c_uint(0)
        ret = lib.RaGetSockets(1, ctypes.byref(info), 1, ctypes.byref(connected))
        if ret == 0 and connected.value >= 1 and info.fd:
            print(f"CONNECTED fd={info.fd:#x} status={info.status}", flush=True)
            sys.exit(0)
        if ret != 0 and ret != EAGAIN:
            print(f"RaGetSockets ret={ret} status={info.status}", flush=True)
            sys.exit(3)
        if info.status != last_status:
            last_status = info.status
            print(f"poll: t={int(time.monotonic() % 10000)} status={info.status} "
                  f"connected={connected.value}", flush=True)
        time.sleep(0.2)
    print("TIMEOUT: socket never connected", flush=True)
    sys.exit(4)
finally:
    ret = lib.RaSocketWhiteListDel(handle, ctypes.byref(wl), 1)
    print(f"cleanup: RaSocketWhiteListDel ret={ret}", flush=True)
