/* Host memory exporter for the NPU GetPutBatch single-sided smoke test.
 * CPU handles setup and verification only; it never posts a READ/WRITE WR.
 */
#include <urma_api.h>
#include <arpa/inet.h>
#include <assert.h>
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define DEFAULT_CAP (32U * 1024U * 1024U)
#define MAX_IO 4096U
#define STRIDE 4096U
#define WIDTH 576U
#define MAX_TP_LIST 128U
#define CHECK(x) do { if (!(x)) { perror(#x); exit(2); } } while (0)
static unsigned char pattern(size_t i, unsigned seed) {
    return (unsigned char)((i * 73 + (i >> 8) * 19 + seed * 31) ^ ((i >> 3) + seed));
}
static void hex(FILE *f, const void *v, size_t n, size_t padded) {
    const unsigned char *p = v;
    for (size_t i = 0; i < padded; ++i) fprintf(f, "%02x", i < n ? p[i] : 0);
}
/* ---- Control plane: HCCP RaSocket (default) or host TCP -----------------
 * EID-only fabrics address every node by its URMA EID (e.g.
 * 0000:0000:0048:0a80:0010:0000:0a64:0a0a); the IPv4 embedded in the EID's
 * low 32 bits lives in the Ascend device's network namespace, so host TCP
 * cannot route to it. RaSocket is the RA library's socket API whose calls
 * are proxied through the HDC mailbox into that device namespace — the same
 * channel UMC's oob_mode=ra_socket uses. The provider (libra.so, shipped
 * with the Ascend driver/CANN and dlopen'd by production stacks like HCCL
 * and shmem, or libhccp.so, the hcomm build of the same ABI) is resolved at
 * runtime so the server builds and deploys without any SDK. UMC_OOB_MODE
 * selects ra_socket (default) or tcp for IP-reachable labs. */
#define HCCP_TAG_SIZE 192
#define HCCP_SOCK_EAGAIN 128201
#define CTRL_IO_TIMEOUT 120.0
enum { HCCP_NETWORK_PEER_ONLINE = 0, HCCP_NETWORK_OFFLINE = 1 };
enum { HCCP_LISTEN_OK = 0 };
enum { HCCP_ROLE_SERVER = 0 };
/* ABI mirror of libhccp's public hccp_common.h structs; that layout is the
 * library's stable public contract. The device side matches connections by
 * tag (both ends must use the same string) and by the rdev local IP. */
typedef union { struct in_addr v4; struct in6_addr v6; unsigned char raw[16]; } hccp_ip_t;
typedef struct { unsigned int phy_id; int family; hccp_ip_t local_ip; } hccp_rdev_t;
typedef struct { void *handle; unsigned int port; unsigned int phase; unsigned int err; } hccp_listen_t;
typedef struct { void *handle; hccp_ip_t remote_ip; unsigned int port; char tag[HCCP_TAG_SIZE]; } hccp_connect_t;
typedef struct { void *handle; void *fd; hccp_ip_t remote_ip; int status; char tag[HCCP_TAG_SIZE]; } hccp_sockinfo_t;
typedef struct { void *handle; void *fd; int disuse_linger; } hccp_close_t;
_Static_assert(sizeof(hccp_rdev_t) == 24, "rdev ABI drift");
_Static_assert(sizeof(hccp_listen_t) == 24, "listen info ABI drift");
_Static_assert(sizeof(hccp_connect_t) == 224, "connect info ABI drift");
_Static_assert(sizeof(hccp_sockinfo_t) == 232, "socket info ABI drift");
_Static_assert(sizeof(hccp_close_t) == 24, "close info ABI drift");
#define RAS_TAG "kvio-smoke"
typedef int (*fn_ras_init_t)(int, hccp_rdev_t, void **);
typedef int (*fn_ras_listen_t)(hccp_listen_t[], unsigned int);
typedef int (*fn_ras_get_t)(unsigned int, hccp_sockinfo_t[], unsigned int, unsigned int *);
typedef int (*fn_ras_send_t)(const void *, const void *, unsigned long long, unsigned long long *);
typedef int (*fn_ras_recv_t)(const void *, void *, unsigned long long, unsigned long long *);
typedef int (*fn_ras_close_t)(hccp_close_t[], unsigned int);
typedef int (*fn_ras_deinit_t)(void *);
static FILE *g_tcp;            /* UMC_OOB_MODE=tcp control stream */
static fn_ras_get_t g_ras_get;
static fn_ras_send_t g_ras_send;
static fn_ras_recv_t g_ras_recv;
static fn_ras_close_t g_ras_close;
static fn_ras_deinit_t g_ras_deinit;
static fn_ras_listen_t g_ras_listen_stop;  /* optional cleanup symbol */
static void *g_ras;            /* RaSocketInit handle */
static void *g_ras_fd;         /* accepted control connection */
/* Line-oriented '\n'-terminated request/reply protocol on both transports;
 * fputs on an unbuffered stream and the RaSocket send loop behave alike. */
static int ctrl_sendf(const char *fmt, ...) {
    char buf[192];
    va_list ap;
    va_start(ap, fmt);
    const int len = vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (len < 0 || (size_t)len >= sizeof buf) return -1;
    if (g_tcp) return fputs(buf, g_tcp) == EOF ? -1 : 0;
    size_t sent = 0;
    time_t start = time(NULL);
    while (sent < (size_t)len) {
        unsigned long long n = 0;
        const int ret = g_ras_send(g_ras_fd, buf + sent, (unsigned long long)((size_t)len - sent), &n);
        if (ret == 0 && n > 0) { sent += (size_t)n; start = time(NULL); continue; }
        if (ret == HCCP_SOCK_EAGAIN) {
            if (difftime(time(NULL), start) > CTRL_IO_TIMEOUT) return -1;
            usleep(2000);
            continue;
        }
        return -1;  /* closed or hard error */
    }
    return 0;
}
static int ctrl_recv_line(char *buf, size_t size) {
    if (g_tcp) return fgets(buf, (int)size, g_tcp) ? 0 : -1;
    size_t used = 0;
    time_t start = time(NULL);
    for (;;) {
        char chunk[128];
        unsigned long long got = 0;
        const int ret = g_ras_recv(g_ras_fd, chunk, sizeof chunk, &got);
        if (ret == 0 && got > 0) {
            for (unsigned long long i = 0; i < got; ++i) {
                if (used + 1 >= size) return -1;  /* overlong line */
                buf[used++] = chunk[i];
                if (chunk[i] == '\n') { buf[used] = '\0'; return 0; }
            }
            start = time(NULL);
            continue;
        }
        if (ret == HCCP_SOCK_EAGAIN) {
            if (difftime(time(NULL), start) > CTRL_IO_TIMEOUT) return -1;
            usleep(2000);
            continue;
        }
        return -1;  /* closed or hard error */
    }
}
static unsigned int ctrl_port;
static int ctrl_family;
static int g_tcp_listen = -1;
static void ctrl_close(void) {
    if (g_tcp) { fclose(g_tcp); g_tcp = NULL; return; }
    if (g_ras && g_ras_listen_stop) {
        /* Stop listening before teardown: a listener left behind on the
         * device keeps owning the port and the next run fails with
         * EADDRINUSE. */
        hccp_listen_t linfo;
        memset(&linfo, 0, sizeof linfo);
        linfo.handle = g_ras;
        linfo.port = ctrl_port;
        (void)g_ras_listen_stop(&linfo, 1);
    }
    if (g_ras_fd && g_ras_close) {
        hccp_close_t close_info = {.handle = g_ras, .fd = g_ras_fd, .disuse_linger = 0};
        g_ras_close(&close_info, 1);
        g_ras_fd = NULL;
    }
    if (g_ras && g_ras_deinit) { g_ras_deinit(g_ras); g_ras = NULL; }
}
/* ---- RaSocket provider discovery -----------------------------------------
 * The RaSocket API is exported by two same-ABI libraries: libra.so (the
 * RA library shipped with the Ascend driver / CANN — what production
 * stacks such as HCCL and shmem dlopen, and what machines on this fabric
 * actually carry) and libhccp.so (the hcomm build of the same source).
 * Builds differ in which name style they publish: v1 CamelCase
 * (RaSocketInit) or v2 lowercase (ra_socket_init), so every symbol is
 * resolved under both names. Resolution order, mirrored by npu_client.py:
 *   1. UMC_HCCP_LIB=<path> explicit override; a failing override is a hard
 *      error and is never silently skipped;
 *   2. plain sonames via dlopen (ldconfig cache + LD_LIBRARY_PATH) — the
 *      server package relies on this by shipping the provider in lib/;
 *   3. bounded recursive scan of the driver tree (catches lib64,
 *      lib64/normal and other driver-layout variants); libra outranks
 *      libhccp when both are present.
 * When nothing resolves, the miss message lists every strategy plus the
 * fix: copy libra.so/libhccp.so from a node that has it (package lib/ dir
 * or UMC_HCCP_LIB), or fall back to UMC_OOB_MODE=tcp on IP-reachable
 * fabrics. */
#define HCCP_LIB_ENV "UMC_HCCP_LIB"
#define HCCP_SCAN_ROOT "/usr/local/Ascend/driver"
#define HCCP_SCAN_DEPTH 3
static char g_hccp_path[PATH_MAX];

static int ras_lib_rank(const char *name)
{
    static const struct { const char *prefix; int base; } families[] = {
        {"libra.so", 3}, {"libhccp.so", 1},
    };
    for (size_t i = 0; i < sizeof families / sizeof families[0]; ++i) {
        const size_t prefix = strlen(families[i].prefix);
        if (strncmp(name, families[i].prefix, prefix) != 0)
            continue;
        const size_t n = strlen(name);
        if (n == prefix)
            return families[i].base + 2; /* exact name, usually the dev symlink */
        if (n > prefix + 1 && name[prefix] == '.')
            return families[i].base + 1; /* versioned file */
    }
    return 0;
}

static void hccp_scan_dir(const char *dir, int depth, char *best, int *best_rank)
{
    DIR *d = opendir(dir);
    if (d == NULL)
        return;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (ent->d_name[0] == '.')
            continue;
        char path[PATH_MAX];
        if (snprintf(path, sizeof path, "%s/%s", dir, ent->d_name) >= (int)sizeof path)
            continue;
        struct stat st;
        if (stat(path, &st) != 0)
            continue;
        if (S_ISDIR(st.st_mode)) {
            if (depth > 0)
                hccp_scan_dir(path, depth - 1, best, best_rank);
            continue;
        }
        if (!S_ISREG(st.st_mode))
            continue;
        const int rank = ras_lib_rank(ent->d_name);
        if (rank > *best_rank) {
            *best_rank = rank;
            memcpy(best, path, strlen(path) + 1);
        }
    }
    closedir(d);
}

static void *load_ras_provider(void)
{
    const char *override = getenv(HCCP_LIB_ENV);
    if (override != NULL && *override != '\0') {
        void *lib = dlopen(override, RTLD_NOW | RTLD_GLOBAL);
        if (lib == NULL) {
            fprintf(stderr, "%s dlopen failed: %s\n", HCCP_LIB_ENV, dlerror());
            return NULL;
        }
        snprintf(g_hccp_path, sizeof g_hccp_path, "%s", override);
        return lib;
    }
    static const char *sonames[] = {
        "libra.so", "libhccp.so", "libhccp.so.1", "libhccp.so.0",
    };
    for (size_t i = 0; i < sizeof sonames / sizeof sonames[0]; ++i) {
        void *lib = dlopen(sonames[i], RTLD_NOW | RTLD_GLOBAL);
        if (lib != NULL) {
            snprintf(g_hccp_path, sizeof g_hccp_path, "%s", sonames[i]);
            return lib;
        }
    }
    char best[PATH_MAX];
    best[0] = '\0';
    int best_rank = 0;
    hccp_scan_dir(HCCP_SCAN_ROOT, HCCP_SCAN_DEPTH, best, &best_rank);
    if (best_rank > 0) {
        void *lib = dlopen(best, RTLD_NOW | RTLD_GLOBAL);
        if (lib == NULL) {
            fprintf(stderr, "dlopen(%s) failed: %s\n", best, dlerror());
            return NULL;
        }
        snprintf(g_hccp_path, sizeof g_hccp_path, "%s", best);
        return lib;
    }
    return NULL;
}

/* Resolve one RaSocket symbol under its v1 CamelCase and v2 lowercase
 * export names; libra.so/libhccp.so builds differ in which they publish. */
static void *ras_dlsym(void *lib, const char *v1, const char *v2)
{
    void *sym = dlsym(lib, v1);
    if (sym == NULL)
        sym = dlsym(lib, v2);
    return sym;
}
/* Resolve the RaSocket provider (see load_ras_provider) and bind the
 * listener. UMC_PHY_ID selects the Ascend device index whose namespace
 * owns BIND_IP (the NPU side passes the same index to ub_init as phy_id);
 * the URMA device name is a separate numbering domain and cannot supply
 * it. */
static int ra_setup(const char *device_name, int family, const hccp_ip_t *bind_ip) {
    (void)device_name;
    void *lib = load_ras_provider();
    if (!lib) {
        fprintf(stderr,
                "No RaSocket provider found: the control plane needs libra.so\n"
                "(shipped with the Ascend driver/CANN; what HCCL and shmem use)\n"
                "or libhccp.so (the hcomm build; same ABI).\n"
                "Tried: %s override, dlopen sonames (ldconfig/LD_LIBRARY_PATH),\n"
                "scan of %s (depth %d).\n"
                "Fix: copy libra.so from a node that has the Ascend driver into\n"
                "the package lib/ dir next to this binary, or set %s=/path/libra.so;\n"
                "IP-reachable fabrics can use UMC_OOB_MODE=tcp instead.\n",
                HCCP_LIB_ENV, HCCP_SCAN_ROOT, HCCP_SCAN_DEPTH, HCCP_LIB_ENV);
        return 0;
    }
    fn_ras_init_t init = (fn_ras_init_t)ras_dlsym(lib, "RaSocketInit", "ra_socket_init");
    fn_ras_listen_t ras_listen = (fn_ras_listen_t)ras_dlsym(lib, "RaSocketListenStart", "ra_socket_listen_start");
    g_ras_get = (fn_ras_get_t)ras_dlsym(lib, "RaGetSockets", "ra_get_sockets");
    g_ras_send = (fn_ras_send_t)ras_dlsym(lib, "RaSocketSend", "ra_socket_send");
    g_ras_recv = (fn_ras_recv_t)ras_dlsym(lib, "RaSocketRecv", "ra_socket_recv");
    g_ras_close = (fn_ras_close_t)ras_dlsym(lib, "RaSocketBatchClose", "ra_socket_batch_close");
    g_ras_deinit = (fn_ras_deinit_t)ras_dlsym(lib, "RaSocketDeinit", "ra_socket_deinit");
    g_ras_listen_stop = (fn_ras_listen_t)ras_dlsym(lib, "RaSocketListenStop", "ra_socket_listen_stop");
    if (!init || !ras_listen || !g_ras_get || !g_ras_send || !g_ras_recv || !g_ras_close || !g_ras_deinit) {
        fprintf(stderr, "%s is missing required RaSocket symbols (tried v1/v2 names)\n",
                g_hccp_path);
        return 0;
    }
    const char *phy_env = getenv("UMC_PHY_ID");
    hccp_rdev_t rdev;
    memset(&rdev, 0, sizeof rdev);
    if (phy_env && *phy_env) {
        char *end = NULL;
        errno = 0;
        const long phy = strtol(phy_env, &end, 10);
        if (errno != 0 || !end || *end != '\0' || phy < 0 || phy > 63) {
            fprintf(stderr, "UMC_PHY_ID must be 0..63 decimal, got '%s'\n", phy_env);
            return 0;
        }
        rdev.phy_id = (unsigned int)phy;
    }
    rdev.family = family;
    rdev.local_ip = *bind_ip;
    if (init(HCCP_NETWORK_OFFLINE, rdev, &g_ras) != 0 || !g_ras) {
        fprintf(stderr, "RaSocketInit failed (phy_id=%u family=%d)\n", rdev.phy_id, rdev.family);
        return 0;
    }
    hccp_listen_t linfo;
    memset(&linfo, 0, sizeof linfo);
    linfo.handle = g_ras;
    linfo.port = ctrl_port;
    const int ret = ras_listen(&linfo, 1);
    if (ret != 0 || linfo.phase != HCCP_LISTEN_OK) {
        fprintf(stderr, "RaSocketListenStart failed ret=%d phase=%u err=%u port=%u "
                        "(EADDRINUSE: a stale server still owns this port on the device)\n",
                ret, linfo.phase, linfo.err, ctrl_port);
        g_ras_deinit(g_ras);
        g_ras = NULL;
        return 0;
    }
    fprintf(stderr, "RaSocket control plane: lib=%s port=%u tag=%s phy_id=%u mode=OFFLINE\n",
            g_hccp_path[0] ? g_hccp_path : "?", ctrl_port, RAS_TAG, rdev.phy_id);
    return 1;
}
static int tcp_setup(const hccp_ip_t *bind_ip) {
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof addr);
    addr.sin_family = AF_INET;
    addr.sin_port = htons((unsigned short)ctrl_port);
    if (ctrl_family == AF_INET) {
        addr.sin_addr = bind_ip->v4;
    } else {
        /* EID text: the low 32 bits embed the control NIC's IPv4. */
        memcpy(&addr.sin_addr, bind_ip->raw + 12, 4);
        fprintf(stderr, "BIND_IP is EID text; control plane binds the embedded IPv4 %s\n",
                inet_ntoa(addr.sin_addr));
    }
    g_tcp_listen = socket(AF_INET, SOCK_STREAM, 0);
    if (g_tcp_listen < 0) return 0;
    const int one = 1;
    if (setsockopt(g_tcp_listen, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one) != 0) return 0;
    if (bind(g_tcp_listen, (struct sockaddr *)&addr, sizeof addr) != 0) {
        perror("bind");
        return 0;
    }
    if (listen(g_tcp_listen, 1) != 0) {
        perror("listen");
        return 0;
    }
    return 1;
}
/* Block until the control connection arrives: TCP accept, or RaSocket poll
 * (role=server matches by rdev local_ip and tag). */
static int ctrl_ready(void) {
    if (g_tcp_listen >= 0) {
        const int conn = accept(g_tcp_listen, NULL, NULL);
        close(g_tcp_listen);
        g_tcp_listen = -1;
        if (conn < 0) return 0;
        struct timeval tv = {.tv_sec = (time_t)CTRL_IO_TIMEOUT};
        setsockopt(conn, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        setsockopt(conn, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
        g_tcp = fdopen(conn, "r+");
        if (!g_tcp) return 0;
        setbuf(g_tcp, NULL);
        return 1;
    }
    fprintf(stderr, "RaSocket control plane: waiting for client connection (tag=%s)\n", RAS_TAG);
    for (;;) {
        hccp_sockinfo_t info;
        memset(&info, 0, sizeof info);
        info.handle = g_ras;
        snprintf(info.tag, sizeof info.tag, "%s", RAS_TAG);
        unsigned int connected = 0;
        const int ret = g_ras_get(HCCP_ROLE_SERVER, &info, 1, &connected);
        if (ret == 0 && connected >= 1) {
            g_ras_fd = info.fd;
            fprintf(stderr, "RaSocket control plane: client connected\n");
            return 1;
        }
        if (ret != 0 && ret != HCCP_SOCK_EAGAIN) {
            fprintf(stderr, "RaGetSockets failed ret=%d\n", ret);
            return 0;
        }
        usleep(20000);
    }
}
/* UB-G keeps the Ubc profile and flips only the transport-point type: the
 * server mirrors the NIDS UMC switch, defaulting to CTP under RM and using RTP
 * only when UMC_JETTY_TP=rtp. Nothing here normalizes CTP into RTP. */
static int use_rtp(void) {
    const char *env = getenv("UMC_JETTY_TP");
    if (!env || !*env) return 0;
    if (!strcasecmp(env, "rtp")) return 1;
    if (!strcasecmp(env, "ctp")) return 0;
    fprintf(stderr, "UMC_JETTY_TP must be ctp or rtp, got %s\n", env);
    exit(2);
}
/* Discover the RTP transport point from this server's JFS EID towards the
 * peer EID. The newest (last) entry is selected: TPs left behind by
 * abnormally exited processes can be unreachable. TP retransmission attrs are
 * never set here; the firmware rejects them and the kernel defaults apply. */
static uint64_t lookup_tp(urma_context_t *ctx, const urma_jetty_t *jetty, const urma_eid_t *peer_eid) {
    urma_get_tp_cfg_t cfg = {0};
    cfg.flag.bs.rtp = 1;
    cfg.trans_mode = URMA_TM_RM;
    cfg.local_eid = jetty->jetty_id.eid;
    cfg.peer_eid = *peer_eid;
    urma_tp_info_t list[MAX_TP_LIST];
    uint32_t cnt = MAX_TP_LIST;
    CHECK(urma_get_tp_list(ctx, &cfg, &cnt, list) == 0);
    CHECK(cnt > 0);
    return list[cnt - 1].tp_handle;
}
/* The client's EID is a deployment fact, like the exported device name: the
 * endpoint file is copied to the NPU container out of band, and an RTP export
 * must publish the server-to-client TP handle at startup. UMC_PEER_EID holds
 * the client EID. Fabric EIDs are full IPv6-shaped text whose low 32 bits
 * embed an IPv4 (the fabric routes IPv4 only); urma_str_to_eid accepts that
 * text, ::ffff: mapped text and plain IPv4 alike. */
static int parse_peer_eid(urma_eid_t *peer_eid) {
    const char *env = getenv("UMC_PEER_EID");
    if (!env || !*env) return 0;
    if (urma_str_to_eid(env, peer_eid) != 0) {
        fprintf(stderr, "UMC_PEER_EID must be IPv4 or IPv6 EID text, got %s\n", env);
        exit(2);
    }
    return 1;
}
int main(int argc, char **argv) {
    if (argc != 5 && argc != 6) {
        fprintf(stderr, "usage: %s DEVICE BIND_IP PORT ENDPOINT_YAML [BYTES]\n", argv[0]);
        return 2;
    }
    size_t cap = DEFAULT_CAP;
    if (argc == 6) {
        char *end = NULL;
        errno = 0;
        unsigned long long bytes = strtoull(argv[5], &end, 10);
        CHECK(errno == 0 && end && *end == '\0' && bytes >= DEFAULT_CAP && bytes <= SIZE_MAX);
        cap = (size_t)bytes;
    }
    setbuf(stdout, NULL);
    const int rtp = use_rtp();
    urma_init_attr_t init = {0}; CHECK(urma_init(&init) == 0);
    urma_device_t *dev = urma_get_device_by_name(argv[1]); CHECK(dev);
    urma_context_t *ctx = urma_create_context(dev, 0); CHECK(ctx);
    urma_jfc_cfg_t cc = {.depth = 512};
    urma_jfc_t *cq = urma_create_jfc(ctx, &cc); CHECK(cq);
    urma_jfr_cfg_t rc = {.depth = 16, .trans_mode = URMA_TM_RM, .max_sge = 1, .jfc = cq};
    urma_jfr_t *rq = urma_create_jfr(ctx, &rc); CHECK(rq);
    urma_jetty_cfg_t jc = {0}; jc.flag.bs.share_jfr = 1; jc.shared.jfr = rq;
    jc.jfs_cfg = (urma_jfs_cfg_t){.depth = 16, .trans_mode = URMA_TM_RM,
        .priority = 0, .max_sge = 1, .max_rsge = 1, .rnr_retry = 7,
        .err_timeout = 12, .jfc = cq};
    urma_jetty_t *jetty = urma_create_jetty(ctx, &jc); CHECK(jetty);
    unsigned char *buf = NULL;
    CHECK(posix_memalign((void **)&buf, 4096, cap) == 0); memset(buf, 0xa5, cap);
    urma_seg_cfg_t sc = {.va = (uintptr_t)buf, .len = cap};
    sc.flag.bs.access = URMA_ACCESS_READ | URMA_ACCESS_WRITE;
    urma_target_seg_t *mr = urma_register_seg(ctx, &sc); CHECK(mr);
    /* CANN hccp_ctx.h documents UB QpKey as jetty_id(24) + trans_mode(4),
     * MemKey as exported urma_seg_t. Export the real registration, never a fake key. */
    _Static_assert(sizeof(urma_jetty_id_t) == 24, "unsupported jetty ABI");
    urma_seg_t *exported = NULL; uint32_t exported_size = 0;
    CHECK(urma_get_seg_ctx(mr, &exported, &exported_size) == 0);
    CHECK(exported_size > 0 && exported_size <= 128);
    unsigned char qp[64] = {0}; uint32_t mode = URMA_TM_RM;
    memcpy(qp, &jetty->jetty_id, 24); memcpy(qp + 24, &mode, 4);
    FILE *f = fopen(argv[4], "w"); CHECK(f);
    fprintf(f, "version: 1\ncluster:\n  protocol: UB_PROTO\n  transport: %s\n  token_policy: NONE\npeers:\n  - name: host-memory\n    eid: ",
            rtp ? "UB_RTP" : "UB_CTP");
    hex(f, &jetty->jetty_id.eid, 16, 16);
    fprintf(f, "\n    net_addr:\n      kind: NONE\n    jetties:\n      - jetty_id: %u\n        qp_key:\n          size: 32\n          value: ", jetty->jetty_id.id);
    hex(f, qp, 64, 64);
    fprintf(f, "\n        segs:\n          - seg_id: 0\n            mem_key:\n              size: %u\n              value: ", exported_size);
    hex(f, exported, exported_size, 128);
    fprintf(f, "\n            remote_addr: %" PRIu64 "\n            remote_size: %zu\n", (uint64_t)(uintptr_t)buf, cap);
    if (rtp) {
        urma_eid_t peer_eid;
        if (parse_peer_eid(&peer_eid)) {
            /* OOB phase 2, persisted for file-copy deployments: the NPU
             * client imports with this as peer_tp_handle. Zero is rejected
             * by the client for RTP, so fail loudly instead of exporting a
             * silent CTP-style value. */
            const uint64_t handle = lookup_tp(ctx, jetty, &peer_eid);
            fprintf(f, "    peer_tp_handle: %llu\n", (unsigned long long)handle);
        }
    }
    CHECK(fclose(f) == 0); urma_put_seg_ctx(exported);
    /* ---- Bring the control plane up ----
     * BIND_IP is the server's own address: plain IPv4, or fabric EID text
     * (full IPv6-shaped whose low 32 bits embed the device IPv4). RaSocket
     * needs the EID itself as rdev local_ip plus phy_id (device index) and
     * mode=NETWORK_OFFLINE (NIC on the Ascend device, matching the NIDS UMC
     * profile). TCP needs the embedded IPv4 and a routable control NIC.
     * The device-side connection list matches the rdev local_ip and the tag,
     * so the client's connect request must carry the same values. */
    hccp_ip_t bind_ip;
    memset(&bind_ip, 0, sizeof bind_ip);
    const char *oob_mode = getenv("UMC_OOB_MODE");
    if (!oob_mode || !*oob_mode || !strcasecmp(oob_mode, "ra_socket")) oob_mode = "ra_socket";
    else if (!strcasecmp(oob_mode, "tcp")) oob_mode = "tcp";
    else { fprintf(stderr, "UMC_OOB_MODE must be ra_socket or tcp, got %s\n", oob_mode); return 2; }
    {
        char *end = NULL;
        errno = 0;
        const long port = strtol(argv[3], &end, 10);
        if (errno != 0 || !end || *end != '\0' || port < 1 || port > 65535) {
            fprintf(stderr, "PORT must be 1..65535 decimal, got '%s'\n", argv[3]);
            return 2;
        }
        ctrl_port = (unsigned int)port;
        if (inet_pton(AF_INET, argv[2], &bind_ip.v4) == 1) {
            ctrl_family = AF_INET;
        } else if (inet_pton(AF_INET6, argv[2], &bind_ip.v6) == 1) {
            ctrl_family = AF_INET6;
            /* rdev carries the address for the device-side stack; family stays
             * the address's own family. The device namespace owns this IP. */
        } else {
            fprintf(stderr, "BIND_IP must be the server's plain IPv4 or its EID text, got '%s'\n", argv[2]);
            return 2;
        }
    }
    if (!strcmp(oob_mode, "ra_socket")) {
        if (!ra_setup(argv[1], ctrl_family, &bind_ip)) return 2;
    } else {
        if (!tcp_setup(&bind_ip)) return 2;
    }
    printf("READY host_bytes=%zu endpoint=%s mem_key_bytes=%u jetty=%u transport=%s oob=%s\n",
           cap, argv[4], exported_size, jetty->jetty_id.id, rtp ? "UB_RTP" : "UB_CTP", oob_mode);
    if (!ctrl_ready()) return 2;
    urma_target_jetty_t *peer = NULL;
    char line[128];
    while (ctrl_recv_line(line, sizeof line) == 0) {
        unsigned n, seed; char op[16];
        if (!strncmp(line, "CRC", 3)) {
            /* Verification only; never used to move KV payload. */
            uint32_t table[256];
            for (unsigned i = 0; i < 256; ++i) {
                uint32_t c = i;
                for (unsigned bit = 0; bit < 8; ++bit) c = (c >> 1) ^ ((c & 1) ? 0xedb88320U : 0);
                table[i] = c;
            }
            atomic_thread_fence(memory_order_seq_cst);
            uint32_t crc = 0xffffffffU;
            for (size_t i = 0; i < cap; ++i) crc = table[(crc ^ buf[i]) & 255] ^ (crc >> 8);
            ctrl_sendf("CRC %08x\n", crc ^ 0xffffffffU);
            continue;
        }
        if (!strncmp(line, "QUIT", 4)) { ctrl_sendf("OK\n"); break; }
        if (!strncmp(line, "TP ", 3)) {
            /* OOB phase 2: publish this server's RTP transport-point handle
             * towards the client EID. The client passes it as peer_tp_handle
             * for its extended import. CTP deployments never issue this. */
            char eid[64];
            urma_eid_t peer_eid;
            if (sscanf(line + 3, "%63s", eid) != 1 || urma_str_to_eid(eid, &peer_eid) != 0) {
                ctrl_sendf("ERROR invalid TP\n"); continue;
            }
            if (!rtp) { ctrl_sendf("ERROR TP requires UMC_JETTY_TP=rtp\n"); continue; }
            const uint64_t handle = lookup_tp(ctx, jetty, &peer_eid);
            ctrl_sendf("TP_OK %llu\n", (unsigned long long)handle);
            continue;
        }
        if (!strncmp(line, "IMPORT ", 7)) {
            char eid[64]; unsigned uasid, id, token; unsigned long long client_tp = 0;
            urma_rjetty_t remote = {.trans_mode = URMA_TM_RM, .type = URMA_JETTY,
                                    .tp_type = rtp ? URMA_RTP : URMA_CTP};
            /* OOB phase 1: the client supplies its transport-point handle for
             * the extended RTP import. Both ends use a fixed zero PSN so the
             * published and imported values cannot diverge. */
            const int fields = sscanf(line + 7, "%63s %u %u %u %llu", eid, &uasid, &id, &token, &client_tp);
            if (peer || fields < 4 || (rtp && (fields != 5 || client_tp == 0)) ||
                urma_str_to_eid(eid, &remote.jetty_id.eid) != 0) {
                ctrl_sendf("ERROR invalid IMPORT\n"); continue;
            }
            remote.jetty_id.uasid = uasid; remote.jetty_id.id = id;
            urma_token_t tok = {.token = token};
            if (rtp) {
                urma_import_jetty_ex_cfg_t ex = {0};
                ex.tp_handle = lookup_tp(ctx, jetty, &remote.jetty_id.eid);
                ex.peer_tp_handle = client_tp;
                ex.tag = 0;
                ex.tp_attr.tx_psn = 0;
                ex.tp_attr.rx_psn = 0;
                peer = urma_import_jetty_ex(ctx, &remote, &tok, &ex);
            } else {
                peer = urma_import_jetty(ctx, &remote, &tok);
            }
            ctrl_sendf(peer ? "OK\n" : "ERROR peer import failed\n");
            continue;
        }
        if (sscanf(line, "%15s %u %u", op, &n, &seed) != 3 || n < 1 || n > MAX_IO) {
            ctrl_sendf("ERROR invalid command\n"); continue;
        }
        if (!strcmp(op, "FILL") || !strcmp(op, "CLEAR")) {
            memset(buf, 0xa5, cap);
            if (!strcmp(op, "FILL")) for (unsigned j = 0; j < n; ++j)
                for (unsigned k = 0; k < WIDTH; ++k)
                    buf[(j + 1) * STRIDE + k] = pattern(j * WIDTH + k, seed);
            atomic_thread_fence(memory_order_seq_cst);
            ctrl_sendf("OK\n");
        } else if (!strcmp(op, "VERIFY")) {
            atomic_thread_fence(memory_order_seq_cst);
            size_t bad = cap;
            for (size_t i = 0; i < cap; ++i) {
                size_t b = i / STRIDE, k = i % STRIDE;
                unsigned char want = b >= 1 && b <= n && k < WIDTH
                    ? pattern((b - 1) * WIDTH + k, seed) : 0xa5;
                if (buf[i] != want) { bad = i; break; }
            }
            if (bad == cap) ctrl_sendf("OK\n");
            else ctrl_sendf("ERROR mismatch offset=%zu got=%u\n", bad, buf[bad]);
        } else ctrl_sendf("ERROR unknown command\n");
    }
    ctrl_close();
    if (peer) CHECK(urma_unimport_jetty(peer) == 0);
    CHECK(urma_unregister_seg(mr) == 0); free(buf);
    CHECK(urma_delete_jetty(jetty) == 0); CHECK(urma_delete_jfr(rq) == 0);
    CHECK(urma_delete_jfc(cq) == 0); CHECK(urma_delete_context(ctx) == 0);
    CHECK(urma_uninit() == 0); return 0;
}
