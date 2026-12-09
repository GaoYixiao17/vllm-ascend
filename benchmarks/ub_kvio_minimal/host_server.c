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
#include <netinet/tcp.h>
#include <signal.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/types.h>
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
/* Timestamped stderr log for field debugging: every line carries wall-clock
 * time so captures taken on the server host align with client-side logs
 * across machines. stderr is unbuffered, so no flush is needed. */
static void tlog(const char *fmt, ...) {
    char stamp[24];
    const time_t now = time(NULL);
    struct tm tm;
    va_list ap;
    localtime_r(&now, &tm);
    if (strftime(stamp, sizeof stamp, "%Y-%m-%d %H:%M:%S", &tm) == 0)
        snprintf(stamp, sizeof stamp, "no-time");
    fprintf(stderr, "[%s] ", stamp);
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
}
/* 16 raw EID bytes -> 32-char lowercase hex text (buffer must hold 33). */
static void eid_to_hex(char *out, const unsigned char *raw) {
    static const char digits[] = "0123456789abcdef";
    for (int i = 0; i < 16; ++i) {
        out[2 * i] = digits[raw[i] >> 4];
        out[2 * i + 1] = digits[raw[i] & 15];
    }
}
/* ---- Control plane: HCCP RaSocket (default) or host TCP -----------------
 * EID-only fabrics address every node by its URMA EID (e.g.
 * 0000:0000:0048:0a80:0010:0000:0a64:0a0a); the IPv4 embedded in the EID's
 * low 32 bits lives in the Ascend device's network namespace, so host TCP
 * cannot route to it. RaSocket is the RA library's socket API whose calls
 * are proxied through the HDC mailbox into that device namespace — the same
 * channel UMC's oob_mode=ra_socket uses. Three providers resolve the API
 * at runtime, in order, so the server needs no SDK:
 *   1. libra.so — the RA library shipped with CANN (client/NPU side) or
 *      copied next to the binary; what HCCL and shmem dlopen;
 *   2. libhccp.so — the hcomm build of the same ABI;
 *   3. the HAL-direct backend below: libra/libhccp are themselves only
 *      RPC shims over HDC, whose entry points live in libascend_hal.so —
 *      a DRIVER component present on every host with the Ascend driver.
 *      When no RA library exists (the server's case: driver but no CANN)
 *      we speak the same wire protocol ourselves. UMC_OOB_MODE selects
 *      ra_socket (default) or tcp for IP-reachable labs. */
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
/* RaSocket connection frame the device side sends right after the TCP
 * handshake: 192B tag (NUL padded) + 64B decimal phyId text (NUL padded),
 * per rs_socket.c RsSocketTagSync/RsAllocClientConnNode and
 * hccp_common.h SOCK_CONN_TAG_SIZE / rs_inner.h SOCK_CONN_DEV_ID_SIZE. */
#define RAS_TAG_SIZE 192
#define RAS_DEV_ID_SIZE 64
#define RAS_TAG_FRAME_SIZE (RAS_TAG_SIZE + RAS_DEV_ID_SIZE)
typedef int (*fn_ras_init_t)(int, hccp_rdev_t, void **);
typedef int (*fn_ras_listen_t)(hccp_listen_t[], unsigned int);
typedef int (*fn_ras_get_t)(unsigned int, hccp_sockinfo_t[], unsigned int, unsigned int *);
typedef int (*fn_ras_send_t)(const void *, const void *, unsigned long long, unsigned long long *);
typedef int (*fn_ras_recv_t)(const void *, void *, unsigned long long, unsigned long long *);
typedef int (*fn_ras_close_t)(hccp_close_t[], unsigned int);
typedef int (*fn_ras_deinit_t)(void *);
static FILE *g_tcp;            /* UMC_OOB_MODE=tcp control stream */
static fn_ras_init_t g_ras_init;
static fn_ras_listen_t g_ras_listen;
static fn_ras_get_t g_ras_get;
static fn_ras_send_t g_ras_send;
static fn_ras_recv_t g_ras_recv;
static fn_ras_close_t g_ras_close;
static fn_ras_deinit_t g_ras_deinit;
static fn_ras_listen_t g_ras_listen_stop;  /* optional cleanup symbol */
static void *g_ras;            /* RaSocketInit handle */
static void *g_ras_fd;         /* accepted control connection */
#define CTRL_MAX_CONNS 32
/* Grace for a connection to deliver its first complete command line. The
 * device-OS rs daemon keeps established control TCPs open forever once the
 * client aborts before sending commands, so without a reaper those dead
 * slots permanently eat CTRL_MAX_CONNS and every later connect is refused
 * with "server busy". */
#define CTRL_CMD_GRACE 30.0
typedef struct ctrl_conn {
    int fd;                     /* -1 = free slot (or the ra_socket pseudo-conn) */
    char in[512];
    size_t len;                 /* buffered partial line bytes */
    int eid_known;              /* this connection announced a peer EID */
    urma_eid_t peer_eid;
    uint64_t tp_handle;         /* TP toward peer_eid, queried on announce */
    urma_target_jetty_t *peer;  /* experimental IMPORT target (per connection) */
    time_t opened;              /* accept time, for the first-command reaper */
    int got_line;               /* at least one full command line received */
    int coop;                   /* peer sent HELLO 1: honors the 2026-12-07
                                 * cooperative-teardown protocol (quiesce →
                                 * TEARDOWN → TD_ACK ordering). Gates the
                                 * QUIT-branch detach: an OLD client's QUIT
                                 * arrives AFTER it destroyed its TP pair
                                 * (legacy order), so detaching on it would
                                 * unimport a dead TP — the exact reverse
                                 * order the fix exists to eliminate. */
} ctrl_conn;
static ctrl_conn g_conns[CTRL_MAX_CONNS];
static ctrl_conn *g_cur;        /* connection whose command is being answered */

/* Line-oriented '\n'-terminated request/reply protocol on both transports;
 * fputs on an unbuffered stream and the RaSocket send loop behave alike.
 * 1 KiB: the DESC bootstrap reply alone is ~480 bytes (128B mem key hex,
 * 64B qp key hex, EID hex, numbers) and a short vsnprintf sends nothing. */
static int ctrl_sendf(const char *fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    const int len = vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (len < 0 || (size_t)len >= sizeof buf) return -1;
    if (g_cur && g_cur->fd >= 0) {
        size_t sent = 0;
        while (sent < (size_t)len) {
            const ssize_t n = write(g_cur->fd, buf + sent, (size_t)len - sent);
            if (n > 0) { sent += (size_t)n; continue; }
            if (n < 0 && errno == EINTR) continue;
            return -1;
        }
        return 0;
    }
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
    /* ra_socket mode: single connection, RaSocket recv. */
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
static int g_ras_wire;          /* UMC_OOB_MODE=ras_tcp: drain the RaSocket frame */
static int g_bind_any;          /* BIND_IP wildcard (::, any, or *): production style */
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
/* ---- Perftest-style JFC drain (change 8) ----------------------------------
 * ASU3 root cause: unbinding/unimporting with WRs still in flight lets
 * them hit a TP the firmware has already taken offline; the firmware
 * then reports TP_UNEXPECTED_OPCODE (tpn=0) instead of TPID_FLUSH_DONE,
 * which the driver escalates unconditionally to a whole-card ELR — and
 * the ELR's skip-activate window then kills un-restartable daemons on
 * the host (see UBG_DESIGN_NOTES.md and the ASU3 root-cause report).
 * The urma_perftest recipe (perftest_resources.c destroy_duplex_ctx:
 * modify_jetty_to_error → drain_inflight_wr → unimport/destroy) drains
 * the JFC first so the flush completes gracefully instead.
 * Two modes, mirroring drain_inflight_wr:
 *  - non-blocking (want_flush_done == 0): one poll-discard sweep of
 *    whatever is already complete, never blocks. Used per connection in
 *    conn_drop: the shared jetty serves every later connection, so it
 *    must NOT be put into ERROR for one dying client (invariant 3).
 *  - waiting (want_flush_done == 1): poll until a CQE arrives with
 *    URMA_CR_WR_FLUSH_ERR_DONE, sleeping DRAIN_RETRY_US only on empty
 *    polls — CQE flow resets the retry budget, so steady completion
 *    traffic can never time the drain out (perftest semantics). Bounded
 *    by DRAIN_MAX_RETRY empty polls (~1 s), then a final sweep either
 *    way. Returns 1 only when flush-done was actually seen. */
#define DRAIN_POLL_BATCH 16
#define DRAIN_MAX_RETRY 100
#define DRAIN_RETRY_US 10000
static urma_jfc_t *g_drain_jfc;   /* the exporter's JFC, set once created */
static int drain_jfc(urma_jfc_t *jfc, int want_flush_done)
{
    urma_cr_t cr[DRAIN_POLL_BATCH];

    if (jfc == NULL)
        return 0;
    if (!want_flush_done) {
        while (urma_poll_jfc(jfc, DRAIN_POLL_BATCH, cr) > 0) { /* discard */ }
        return 0;
    }
    int flush_done = 0;
    uint32_t retry = 0;
    while (!flush_done && retry < DRAIN_MAX_RETRY) {
        const int n = urma_poll_jfc(jfc, DRAIN_POLL_BATCH, cr);
        if (n <= 0) {
            usleep(DRAIN_RETRY_US);
            retry++;
            continue;
        }
        retry = 0;   /* live CQE flow: the budget counts idle polls only */
        for (int j = 0; j < n; ++j)
            if (cr[j].status == URMA_CR_WR_FLUSH_ERR_DONE)
                flush_done = 1;
    }
    while (urma_poll_jfc(jfc, DRAIN_POLL_BATCH, cr) > 0) { /* final sweep */ }
    return flush_done;
}
/* ---- P-phase memory mirroring (state carry-over for D-only rounds) -------
 * Why: a full P->D round on the ASU leaves the UB stack wedged (crash chain:
 * teardown with in-flight WRs -> firmware TP_UNEXPECTED_OPCODE -> ELR ->
 * skip-activate kills daemons; reboot-to-recover). P writes are precious —
 * they are the only producer of a known remote memory image. So: after P,
 * save ONLY the bytes P actually changed (dirty pages) into a snapshot file;
 * a later D-only round starts a fresh server process and RESTOREs the file
 * into its buffer before any client attaches. The dirty-page filter matters
 * at scale: registered host memory is mostly untouched; storing it wholesale
 * would waste disk and I/O time per round.
 * Mechanics:
 *  - The data plane is single-sided URMA: the NPU DMA-writes the registered
 *    host memory through physical addresses and the server's CPU is fully
 *    bypassed, so there is no write notification to hook — mprotect,
 *    soft-dirty bits and friends are all MMU/fault-path semantics that
 *    device DMA never triggers. Dirty tracking is therefore a post-hoc
 *    memory FINGERPRINT: SNAPSHOT scans the buffer and saves every 4 KiB
 *    page that differs from this protocol's clean 0xa5 baseline. cap is
 *    host memory: a scan of 32 MiB takes single-digit ms; deployment
 *    scale (GiB) still beats a reboot.
 *  - File format (KVIO snapshot v1), all little-endian, 32-byte header:
 *      u32 magic 'KVB1' | u32 version | u64 buffer_capacity |
 *      u64 total_dirty_bytes | u32 page_count | u32 reserved |
 *      then page_count entries: u64 offset | u32 len | u32 crc32 | len bytes
 *    Entries are SNAP_PAGE-aligned; every entry is SNAP_PAGE-sized except
 *    the tail page of a non-page-multiple cap, which stores its true
 *    partial length ending exactly at cap.
 *  - RESTORE validates magic/version/capacity and sane counts, then
 *    per-entry wrap-safe bounds + CRC before applying. A snapshot from a
 *    different buffer size is rejected: the file mirrors THIS export.
 *  - Disk space is checked BEFORE the first byte is written (spec): the
 *    exact need is header + page_count*(record + len); if a 64 MiB
 *    reserve would not remain, the save is refused with a logged reason
 *    instead of filling the disk mid-write.
 *  - The save writes <dir>/kvio_p_image.bin.tmp and renames it into place,
 *    so an interrupted save leaves the previous snapshot intact rather
 *    than a corrupt half-file. The directory is the endpoint file's own
 *    (writable by construction: the server already writes YAML there). */
#define SNAP_MAGIC 0x3142564BU          /* "KVB1" */
#define SNAP_VERSION 1U
#define SNAP_PAGE 4096U
#define SNAP_ENTRY_HDR 16U              /* per-page record: u64 off + u32 len + u32 crc */
#define SNAP_RESERVE (64ULL << 20)      /* free bytes that must remain after the save */
static uint32_t crc32_buf(const unsigned char *p, size_t n) {
    /* Table-driven CRC32, zlib polynomial — the CRC command's verifier and
     * the snapshot page checksums share this one implementation. */
    uint32_t table[256];
    for (unsigned i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (unsigned bit = 0; bit < 8; ++bit) c = (c >> 1) ^ ((c & 1) ? 0xedb88320U : 0);
        table[i] = c;
    }
    uint32_t crc = 0xffffffffU;
    for (size_t i = 0; i < n; ++i) crc = table[(crc ^ p[i]) & 255] ^ (crc >> 8);
    return crc ^ 0xffffffffU;
}
static int snapshot_path(char *out, size_t outsz, const char *endpoint_path) {
    /* <endpoint-dir>/kvio_p_image.bin — derived from the endpoint YAML the
     * server already owns; no new path configuration surface. */
    const char *slash = strrchr(endpoint_path, '/');
    if (slash) snprintf(out, outsz, "%.*s/kvio_p_image.bin", (int)(slash - endpoint_path), endpoint_path);
    else snprintf(out, outsz, "kvio_p_image.bin");
    return 0;
}
/* Write the incremental snapshot of buf[0..cap): pass 1 fingerprints the
 * buffer and counts dirty pages (exact byte total included), pass 2 writes
 * them. Dirty detection is a post-hoc memory FINGERPRINT, by necessity: the
 * data plane is single-sided URMA, the NPU DMA-writes registered memory
 * directly through physical addresses, and the server's CPU is fully
 * bypassed — no fault, no soft-dirty bit, no notification of any kind
 * (mprotect/pagemap dirty tracking are all MMU semantics that device DMA
 * never touches). The only reliable signal is comparison against the
 * untouched baseline: this protocol's clean page is 0xa5 (memset at
 * startup, and the CLEAR command re-establishes it), so any 4 KiB page
 * that differs from a 0xa5 page was DMA-written. A written page that
 * happens to equal 0xa5 exactly (4096 bytes all 0xa5) would be missed —
 * probability 2^-32768 per page, accepted. *dirty_pages (optional)
 * receives the count for the wire reply, so the caller never re-scans.
 * Returns 0 on success. */
static int save_snapshot(const unsigned char *buf, size_t cap,
                         const char *endpoint_path, uint32_t *dirty_pages) {
    /* tmp must out-size path by the suffix: same-size buffers trip
     * -Werror=format-truncation ("%s.tmp" of a full PATH_MAX string has
     * a 4-byte overflow window) and rightly so. */
    char path[PATH_MAX], tmp[PATH_MAX + 8];
    snapshot_path(path, sizeof path, endpoint_path);
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    unsigned char clean[SNAP_PAGE];
    memset(clean, 0xa5, sizeof clean);
    atomic_thread_fence(memory_order_seq_cst);
    /* ---- pass 1: fingerprint scan (count + exact byte total) ---- */
    const size_t pages = (cap + SNAP_PAGE - 1) / SNAP_PAGE;
    uint32_t dirty = 0;
    uint64_t dirty_bytes = 0;
    for (size_t p = 0; p < pages; ++p) {
        const size_t off = p * SNAP_PAGE;
        const size_t len = (p + 1 == pages) ? cap - off : (size_t)SNAP_PAGE;
        if (memcmp(buf + off, clean, len) != 0) { dirty++; dirty_bytes += len; }
    }
    if (dirty_pages != NULL) *dirty_pages = dirty;
    /* ---- disk space check BEFORE the first byte is written ----
     * statvfs needs an existing path: the snapshot file may not exist yet
     * (first round), but the endpoint YAML does, and both share the
     * deployment directory — hence the same filesystem. */
    const uint64_t need = 32U + (uint64_t)dirty * SNAP_ENTRY_HDR + dirty_bytes;
    struct statvfs vfs;
    if (statvfs(endpoint_path, &vfs) == 0) {
        const uint64_t avail = (uint64_t)vfs.f_bavail * vfs.f_frsize;
        if (avail < need + SNAP_RESERVE) {
            tlog("SNAPSHOT refused: need %llu bytes + %llu reserve, only %llu "
                 "free for %s", (unsigned long long)need,
                 (unsigned long long)SNAP_RESERVE, (unsigned long long)avail, path);
            return -1;
        }
    } else {
        tlog("SNAPSHOT: statvfs(%s) failed (%s) — proceeding; ENOSPC would "
             "fail the write itself", endpoint_path, strerror(errno));
    }
    /* ---- pass 2: write via tmp + rename, so an interrupted save leaves
     * the previous snapshot intact instead of a corrupt half-file ---- */
    FILE *f = fopen(tmp, "w");
    if (!f) { tlog("SNAPSHOT: fopen(%s) failed: %s", tmp, strerror(errno)); return -1; }
    const uint32_t h0[2] = {SNAP_MAGIC, SNAP_VERSION};
    const uint64_t h1[2] = {(uint64_t)cap, dirty_bytes};
    const uint32_t h2[2] = {dirty, 0};
    if (fwrite(h0, sizeof h0, 1, f) != 1 ||
        fwrite(h1, sizeof h1, 1, f) != 1 ||
        fwrite(h2, sizeof h2, 1, f) != 1) goto write_err;
    for (size_t p = 0; p < pages; ++p) {
        const size_t off = p * SNAP_PAGE;
        const size_t len = (p + 1 == pages) ? cap - off : (size_t)SNAP_PAGE;
        if (memcmp(buf + off, clean, len) == 0) continue;
        const uint64_t e_off = (uint64_t)off;
        const uint32_t e_len = (uint32_t)len;   /* SNAP_PAGE; tail page: partial */
        const uint32_t e_crc = crc32_buf(buf + off, len);
        if (fwrite(&e_off, sizeof e_off, 1, f) != 1 ||
            fwrite(&e_len, sizeof e_len, 1, f) != 1 ||
            fwrite(&e_crc, sizeof e_crc, 1, f) != 1 ||
            fwrite(buf + off, len, 1, f) != 1) goto write_err;
    }
    if (fclose(f) != 0) {
        tlog("SNAPSHOT write failed: fclose: %s", strerror(errno));
        unlink(tmp);
        return -1;
    }
    if (rename(tmp, path) != 0) {
        tlog("SNAPSHOT: rename(%s, %s) failed: %s", tmp, path, strerror(errno));
        unlink(tmp);
        return -1;
    }
    tlog("SNAPSHOT saved: %s (%u/%zu dirty pages, %llu bytes of %zu)",
         path, dirty, pages, (unsigned long long)need, cap);
    return 0;
write_err:
    tlog("SNAPSHOT write failed: %s", strerror(errno));
    fclose(f);
    unlink(tmp);
    return -1;
}
/* Restore buf[0..cap) from the snapshot: header validation (magic,
 * version, capacity, sane counts), then per-entry wrap-safe bounds + CRC
 * before the memcpy. A missing file is an explicit error: a D-only round
 * without a prior P round is a caller mistake, never a silent blank
 * buffer. Returns 0 on success. */
static int load_snapshot(unsigned char *buf, size_t cap,
                         const char *endpoint_path) {
    char path[PATH_MAX];
    snapshot_path(path, sizeof path, endpoint_path);
    FILE *f = fopen(path, "r");
    if (!f) { tlog("RESTORE: no snapshot at %s (%s) — run the P phase "
                   "first or check the deployment dir", path, strerror(errno)); return -1; }
    uint32_t h0[2]; uint64_t h1[2]; uint32_t h2[2];
    if (fread(h0, sizeof h0, 1, f) != 1 || h0[0] != SNAP_MAGIC || h0[1] != SNAP_VERSION) {
        tlog("RESTORE: %s is not a KVIO snapshot v1", path); fclose(f); return -1;
    }
    if (fread(h1, sizeof h1, 1, f) != 1 || h1[0] != (uint64_t)cap) {
        tlog("RESTORE: snapshot capacity %llu != buffer %zu — different export "
             "geometry, refusing", (unsigned long long)h1[0], cap);
        fclose(f); return -1;
    }
    if (fread(h2, sizeof h2, 1, f) != 1) { fclose(f); return -1; }
    const uint32_t count = h2[0];
    const uint64_t dirty_bytes = h1[1];
    const size_t pages = (cap + SNAP_PAGE - 1) / SNAP_PAGE;
    if (count > pages || dirty_bytes > cap) {
        tlog("RESTORE: insane header (pages=%u max %zu, bytes=%llu cap %zu)",
             count, pages, (unsigned long long)dirty_bytes, cap);
        fclose(f); return -1;
    }
    uint32_t applied = 0;
    unsigned char page[SNAP_PAGE];
    for (uint32_t i = 0; i < count; ++i) {
        uint64_t e_off; uint32_t e_len, e_crc;
        if (fread(&e_off, sizeof e_off, 1, f) != 1 ||
            fread(&e_len, sizeof e_len, 1, f) != 1 ||
            fread(&e_crc, sizeof e_crc, 1, f) != 1) {
            tlog("RESTORE: truncated entry header at %u/%u", i, count);
            fclose(f); return -1;
        }
        /* Wrap-safe bounds (each side checked before any addition):
         * page-aligned, in-buffer, SNAP_PAGE-sized except a tail page,
         * which must end exactly at cap. */
        if ((e_off % SNAP_PAGE) != 0 || e_len == 0 || e_len > SNAP_PAGE ||
            e_off > cap || e_len > cap - e_off ||
            (e_len != SNAP_PAGE && e_off + e_len != cap)) {
            tlog("RESTORE: entry out of bounds (off=%llu len=%u)",
                 (unsigned long long)e_off, e_len);
            fclose(f); return -1;
        }
        if (fread(page, 1, e_len, f) != e_len) {
            tlog("RESTORE: truncated page data at %u/%u", i, count);
            fclose(f); return -1;
        }
        if (crc32_buf(page, e_len) != e_crc) {
            tlog("RESTORE: CRC mismatch at off=%llu — snapshot corrupt",
                 (unsigned long long)e_off);
            fclose(f); return -1;
        }
        memcpy(buf + e_off, page, e_len);
        applied++;
    }
    fclose(f);
    atomic_thread_fence(memory_order_seq_cst);
    tlog("RESTORE applied %u dirty pages (%llu bytes) from %s (capacity %zu)",
         applied, (unsigned long long)dirty_bytes, path, cap);
    return 0;
}
/* ---- Per-connection state (UB-G multi-client control plane) ---------------
 * One A5 host carries up to 16 NPUs; each NPU runs one worker with its own
 * EID (worker:NPU:EID = 1:1:1), so the server tracks clients by EID, not by
 * host address. TCP and ras_tcp modes keep up to CTRL_MAX_CONNS control
 * connections; each connection announces its own peer EID and receives its
 * own DESC answer with a per-peer TP lookup. ra_socket mode stays the
 * legacy single-connection path and occupies slot 0 with fd -1 (its I/O
 * rides the RaSocket functions). UB-C deployments (CTP, single client,
 * file-copy endpoint) are untouched: they simply never announce more than
 * one EID and never issue TRANSPORT/NDESC.
 * P->D instance swaps re-announce the same EID on a new connection: the
 * old instance's kernel TP still exists but its PSN has advanced, so each
 * EID announce re-queries the TP list and selects the newest entry (the
 * same last-entry selection the NIDS reference server and perftest use),
 * which naturally follows the fresh TP of the new instance. */
/* True while the TCP/ras_tcp listener is up: connections arrive on sockets.
 * ra_socket mode never has a listener; its single connection uses slot 0. */
static int g_tcp_listener_up;
/* EID registry: which EIDs have been announced by live connections. Used to
 * drop the old instance's cached TP answer when a P->D swap re-announces the
 * same EID, and to warn when one connection claims an EID another connection
 * already owns (two different EIDs are two workers; the same EID on a new
 * connection is an instance swap or split-brain). */
static struct { urma_eid_t eid; ctrl_conn *owner; int valid; }
    g_eid_registry[CTRL_MAX_CONNS];
static void conn_drop(ctrl_conn *c);
static int serve_line(ctrl_conn *c, char *line, urma_context_t *ctx,
                      urma_jetty_t *jetty, int rtp, const char *endpoint_path,
                      unsigned char *buf, size_t cap);
static ctrl_conn *conn_slot_new(int fd)
{
    for (int i = 0; i < CTRL_MAX_CONNS; ++i) {
        if (g_conns[i].fd != -1) continue;
        if (i == 0 && !g_tcp_listener_up) continue;  /* slot 0 reserved for ra_socket */
        g_conns[i].fd = fd;
        g_conns[i].len = 0;
        g_conns[i].eid_known = 0;
        g_conns[i].tp_handle = 0;
        g_conns[i].peer = NULL;
        g_conns[i].opened = time(NULL);
        g_conns[i].got_line = 0;
        g_conns[i].coop = 0;
        return &g_conns[i];
    }
    return NULL;
}
/* ---- Residual peer imports (2026-12-08, defect-2 P0 verdict + dual-path) --
 * Machine adjudication (4/4 devices, deterministic, zero-IO repro):
 * urma_unimport_jetty in a LIVE process kills same-process urma_get_tp_list
 * for that EID — ret=-1 on every later query, healing only by server
 * restart. perftest never exercised this path (its unimport runs at process
 * exit). The cooperative handshake fixed the ORDER (defect 1: no crash, TD_ACK
 * clean), but the unimport itself is structurally poisonous to a resident
 * server — the ordering hypothesis of defect 2 is falsified.
 * Under the default policy (UMC_DETACH_POLICY=reuse) the live path NEVER
 * unimports: retired handles go into this table, and the only
 * urma_unimport_jetty runs at process teardown, after the modify→ERROR
 * flush, where perftest's recipe provably applies. The unimport POLICY path
 * (kept for the TP-quota adjudication — throughput wants 4 TPs per
 * connection against a pair cap of 4) does not touch this table; overflow
 * and failures leak to urma_delete_context — the same bounded-leak trade
 * as every other residual here (a leak costs a slot, the crash chain
 * costs the card). */
#define RESIDUAL_IMPORT_MAX 64
static urma_target_jetty_t *g_residual_imports[RESIDUAL_IMPORT_MAX];
static int g_residual_import_cnt;
static void residual_track(urma_target_jetty_t *handle) {
    if (handle == NULL) return;
    if (g_residual_import_cnt >= RESIDUAL_IMPORT_MAX) {
        fprintf(stderr, "WARNING: residual import table full (%d); handle "
                        "stays driver-resident until context destroy\n",
                RESIDUAL_IMPORT_MAX);
        return;
    }
    g_residual_imports[g_residual_import_cnt++] = handle;
}

/* ---- conn_drop: connection close, WITHOUT urma unimport ----------------
 * 2026-12-07 teardown-chain fix (defect 1): the old conn_drop unimported
 * c->peer here, triggered by TCP close — an UNTRUSTED timing event; the two
 * measured whole-card ELRs fired exactly there. 2026-12-08 defect-2 verdict
 * sharpened the policy: NO unimport anywhere in the live process (it also
 * kills in-process TP enumeration), so conn_drop retires the import to the
 * residual table instead of leaving it in the slot (slot reuse would orphan
 * it from the teardown sweep). A client that dies without TEARDOWN leaves
 * the same bounded leak it always did — never a crash. */
static void conn_drop(ctrl_conn *c)
{
    if (c->fd < 0 && !c->eid_known) return;    /* free slot */
    if (c->peer) {
        residual_track(c->peer);
        c->peer = NULL;
    }
    for (size_t i = 0; i < sizeof g_eid_registry / sizeof g_eid_registry[0]; ++i)
        if (g_eid_registry[i].valid && g_eid_registry[i].owner == c)
            g_eid_registry[i].valid = 0;
    if (c->fd >= 0) close(c->fd);
    c->fd = -1;
    c->len = 0;
    c->eid_known = 0;
    c->tp_handle = 0;
    c->got_line = 0;
    c->coop = 0;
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

/* libascend_hal.so is the driver's user-space HAL; unlike libra it ships
 * with the driver package itself, so a driver-only host (no CANN) has it. */
static int hal_lib_rank(const char *name)
{
    static const char prefix[] = "libascend_hal.so";
    if (strncmp(name, prefix, sizeof prefix - 1) != 0)
        return 0;
    const size_t n = strlen(name);
    if (n == sizeof prefix - 1)
        return 3; /* exact name (dev symlink) */
    if (n > sizeof prefix && name[sizeof prefix - 1] == '.')
        return 2; /* versioned file */
    return 0;
}

/* Bounded recursive scan of the driver tree; keeps the highest-ranked
 * regular file per the callback (libra over libhccp, exact over versioned). */
static void scan_dir_ranked(const char *dir, int depth, int (*rank)(const char *),
                            char *best, int *best_rank)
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
                scan_dir_ranked(path, depth - 1, rank, best, best_rank);
            continue;
        }
        if (!S_ISREG(st.st_mode))
            continue;
        /* Local named 'score': the callback parameter is itself 'rank',
         * and a same-block redeclaration would shadow it mid-initializer. */
        const int score = rank(ent->d_name);
        if (score > *best_rank) {
            *best_rank = score;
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
    scan_dir_ranked(HCCP_SCAN_ROOT, HCCP_SCAN_DEPTH, ras_lib_rank, best, &best_rank);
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

/* ---- HAL-direct RaSocket backend -----------------------------------------
 * Provider tier 3 for servers with the Ascend driver but no CANN. Every
 * RaSocket call in libra/libhccp is one synchronous RPC on an HDC session
 * to the AICPU rdma_service: a MsgHead plus an op-specific payload, sent
 * through the driver's libascend_hal.so. This backend speaks that wire
 * protocol directly (the "wrap the kernel interface, skip the RA library"
 * approach the production host server used) and binds the same g_ras_*
 * function pointers, so the control-plane code above never sees a
 * difference. Layouts mirror hcomm's private ra_rs_comm.h / ra_hdc.h /
 * ra_hdc_socket.h and are assert-pinned so ABI drift fails the build. */
enum {
    HAL_OP_SOCKET_CLOSE = 1, HAL_OP_LISTEN_START = 2, HAL_OP_LISTEN_STOP = 3,
    HAL_OP_GET_SOCKET = 4, HAL_OP_SOCKET_SEND = 5, HAL_OP_SOCKET_RECV = 6,
    HAL_OP_SOCKET_DEINIT = 18, HAL_OP_GET_IFACE_VERSION = 24,
    HAL_OP_HDC_SESSION_CLOSE = 1000, HAL_OP_SET_PID = 1004,
};
#define HAL_MAX_SOCKETS 16      /* MAX_SOCKET_NUM */
#define HAL_MAX_PHY_ID 64       /* RA_MAX_PHY_ID_NUM */
#define HAL_SEND_MAX 2048       /* SOCKET_SEND_MAXLEN */
#define HAL_SIGN_LEN 49         /* PROCESS_RA_SIGN_LENGTH */
#define HAL_HDC_FLAG 2ULL       /* RA_HDC_WAIT_TIMEOUT recv mode as send flag */
#define HAL_HDC_TIMEOUT_MS 120000U /* RA_HDC_RECV_SEND_TIMEOUT */
#define HAL_HDC_BUF_MAX 65536   /* MAX_HDC_DATA */
#define HAL_DRV_WAIT_TIMEOUT 16 /* DRV_ERROR_WAIT_TIMEOUT */
#define HAL_HDC_TYPE_RDMA 6         /* HDC_SERVICE_TYPE_RDMA (shmem server) */
#define HAL_HDC_TYPE_RDMA_V2 18     /* HDC_SERVICE_TYPE_RDMA_V2 (multi-process) */
#define HAL_PROC_TYPE_HCCP 4    /* DEVDRV_PROCESS_HCCP */

struct hal_msg_head {
    unsigned int opcode;
    int ret;
    unsigned int rsvd;
    unsigned int msg_data_len;
    int host_tgid;
    char pid_sign[HAL_SIGN_LEN];
};
struct hal_wire_listen {        /* SocketListenInfo */
    unsigned int phy_id;
    int family;
    hccp_ip_t local_ip;
    unsigned int port;
    unsigned int phase;
    unsigned int err;
};
struct hal_wire_fd {            /* SocketFdData */
    int fd;
    unsigned int phy_id;
    int family;
    hccp_ip_t local_ip;
    hccp_ip_t remote_ip;
    int status;
    char tag[HCCP_TAG_SIZE];
};
struct hal_close_fd {           /* CloseFdData */
    unsigned int phy_id;
    int close_fd;
};
union hal_op_listen {           /* OpSocketListenData */
    struct { unsigned int phy_id; unsigned int num; struct hal_wire_listen conn[HAL_MAX_SOCKETS]; } tx;
    struct { unsigned int rsvd; struct hal_wire_listen conn[HAL_MAX_SOCKETS]; } rx;
};
union hal_op_sockinfo {         /* OpSocketInfoData */
    struct { unsigned int num; unsigned int role; struct hal_wire_fd conn[HAL_MAX_SOCKETS]; } tx;
    struct { int num; unsigned int rsvd; struct hal_wire_fd conn[HAL_MAX_SOCKETS]; } rx;
};
union hal_op_send {             /* OpSocketSendData */
    struct { unsigned int fd; unsigned int rsvd; unsigned long long send_size;
             char data[HAL_SEND_MAX]; } tx;
    struct { unsigned long long real_size; unsigned int rsvd[2]; } rx;
};
union hal_op_recv {             /* OpSocketRecvData: response data follows the union */
    struct { unsigned int fd; unsigned int rsvd; unsigned long long recv_size; } tx;
    struct { unsigned long long real_size; unsigned int rsvd[2]; } rx;
};
union hal_op_close {            /* OpSocketCloseData */
    struct { unsigned int num; struct hal_close_fd conn[HAL_MAX_SOCKETS]; } tx;
    struct { unsigned int rsvd[33]; } rx;
};
union hal_op_set_pid {          /* OpSetPidData */
    struct { unsigned int phy_id; int pid; unsigned int rsvd[2];
             char pid_sign[HAL_SIGN_LEN]; char resv[4]; } tx;
    struct { unsigned int rsvd[4]; } rx;
};
union hal_op_version {          /* OpGetVersionData */
    struct { unsigned int opcode; } tx;
    struct { unsigned int version; } rx;
};
union hal_op_deinit {           /* OpSocketDeinitData */
    struct { hccp_rdev_t rdev; unsigned int rsvd; } tx;
    struct { unsigned int rsvd; } rx;
};
union hal_op_hdc_close {        /* OpHdcCloseData */
    struct { unsigned int phy_id; char resv[4]; } tx;
    struct { unsigned int rsvd[4]; } rx;
};
struct hal_process_sign {       /* process_sign */
    pid_t tgid;
    char sign[HAL_SIGN_LEN];
    char resv[4];
};
struct hal_query_devpid {       /* halQueryDevpidInfo */
    pid_t hostpid;
    unsigned int devid;
    unsigned int vfid;
    unsigned int proc_type;
    char resv[8];
};
struct hal_hdc_msg;             /* driver-owned drvHdcMsg descriptor */

_Static_assert(sizeof(struct hal_msg_head) == 72, "msg head ABI drift");
_Static_assert(sizeof(struct hal_wire_listen) == 36, "wire listen ABI drift");
_Static_assert(sizeof(struct hal_wire_fd) == 240, "wire fd ABI drift");
_Static_assert(sizeof(struct hal_close_fd) == 8, "close fd ABI drift");
_Static_assert(sizeof(union hal_op_listen) == 584, "listen op ABI drift");
_Static_assert(sizeof(union hal_op_sockinfo) == 3848, "sockinfo op ABI drift");
_Static_assert(sizeof(union hal_op_send) == 2064, "send op ABI drift");
_Static_assert(sizeof(union hal_op_recv) == 16, "recv op ABI drift");
_Static_assert(sizeof(union hal_op_close) == 132, "close op ABI drift");
_Static_assert(sizeof(union hal_op_set_pid) == 72, "set pid op ABI drift");
_Static_assert(sizeof(union hal_op_version) == 4, "version op ABI drift");
_Static_assert(sizeof(union hal_op_deinit) == 28, "deinit op ABI drift");
_Static_assert(sizeof(union hal_op_hdc_close) == 16, "hdc close op ABI drift");
_Static_assert(sizeof(struct hal_process_sign) == 60, "process sign ABI drift");
_Static_assert(sizeof(struct hal_query_devpid) == 24, "query devpid ABI drift");

/* HDC entry points, dlsym'd from libascend_hal.so exactly like hccp's
 * DlHalInit does. */
static int (*hal_client_create)(void **, int, int, int);
static int (*hal_client_destroy)(void *);
static int (*hal_session_connect)(int, int, void *, void **);
static int (*hal_session_connect_ex)(int, int, int, void *, void **);
static int (*hal_session_close)(void *);
static int (*hal_alloc_msg)(void *, struct hal_hdc_msg **, int);
static int (*hal_free_msg)(struct hal_hdc_msg *);
static int (*hal_reuse_msg)(struct hal_hdc_msg *);
static int (*hal_add_msg_buffer)(struct hal_hdc_msg *, char *, int);
static int (*hal_get_msg_buffer)(struct hal_hdc_msg *, int, char **, int *);
static int (*hal_hdc_recv)(void *, struct hal_hdc_msg *, int, unsigned long long, int *, unsigned int);
static int (*hal_hdc_send)(void *, struct hal_hdc_msg *, unsigned long long, unsigned int);
static int (*hal_session_set_ref)(void *);
static int (*hal_index_by_phyid)(unsigned int, unsigned int *);
static int (*hal_process_sign_fn)(struct hal_process_sign *);
static int (*hal_bare_tgid)(void);
static int (*hal_query_devpid)(struct hal_query_devpid, pid_t *);

static void *hal_client;
static void *hal_session;
static hccp_rdev_t hal_rdev;
static int hal_hdc_type = HAL_HDC_TYPE_RDMA;
static int hal_broken; /* last recv timed out: the session is unusable */

/* Mirror of hccp's ConverReturnCode for the socket module: the public Ra
 * API translates raw errnos into ACL-style module codes (EAGAIN -> 128201)
 * and our control-plane loops poll on exactly those codes. */
static int hal_conv(int raw)
{
    if (raw == 0)
        return 0;
    if (raw / 100000 != 0)
        return raw; /* ACL codes pass through */
    static const struct { int orig; int type; int code; } table[] = {
        {-EPERM, 1, 0}, {-EAGAIN, 1, 1}, {-EACCES, 1, 2}, {-EINVAL, 1, 3},
        {-258 /* ESYSFUNC */, 1, 4}, {-EADDRINUSE, 1, 5}, {-EADDRNOTAVAIL, 1, 6},
        {-261 /* ESOCKCLOSED */, 1, 7}, {-EUSERS, 1, 8},
        {-ENOENT, 2, 0}, {-ESRCH, 2, 1}, {-ENODEV, 2, 2}, {-ENOSPC, 2, 3},
        {-EPROTONOSUPPORT, 2, 4}, {-257 /* EFILEOPER */, 2, 5},
        {-ENOMEM, 3, 0}, {-EFAULT, 3, 1}, {-EEXIST, 3, 2}, {-EPIPE, 3, 3},
        {-ENOLINK, 3, 4}, {-ENETUNREACH, 3, 5}, {-256 /* ESAFEFUNC */, 3, 6},
        {-260 /* EDEFAULT */, 3, 7}, {-262 /* EINVALIDIP */, 3, 8},
        {-524 /* ENOTSUPP */, 5, 2},
    };
    for (size_t i = 0; i < sizeof table / sizeof table[0]; ++i)
        if (table[i].orig == raw)
            return table[i].type * 100000 + 28 * 1000 + 2 * 100 + table[i].code;
    return 3 * 100000 + 28 * 1000 + 2 * 100 + 7; /* DEFAULT(3,7) */
}

/* One synchronous RPC: send (head + payload) and receive the response into
 * the same buffer, exactly hccp's HdcSendRecvPkt flow. Returns negative
 * errno on failure; on success the payload is overwritten with rxData. */
static int hal_rpc(unsigned int opcode, void *payload, unsigned int data_len)
{
    if (hal_session == NULL || payload == NULL || hal_broken)
        return hal_broken ? -ETIMEDOUT : -EINVAL;
    const unsigned int total = (unsigned int)sizeof(struct hal_msg_head) + data_len;
    unsigned char *buf = calloc(1, total);
    if (buf == NULL)
        return -ENOMEM;
    struct hal_msg_head *head = (struct hal_msg_head *)buf;
    head->opcode = opcode;
    head->msg_data_len = data_len;
    head->host_tgid = hal_bare_tgid != NULL ? hal_bare_tgid() : (int)getpid();
    memcpy(buf + sizeof *head, payload, data_len);

    struct hal_hdc_msg *msg = NULL;
    int ret = hal_alloc_msg(hal_session, &msg, 1);
    if (ret != 0 || msg == NULL) {
        free(buf);
        return -EPIPE;
    }
    ret = hal_add_msg_buffer(msg, (char *)buf, (int)total);
    if (ret == 0)
        ret = hal_hdc_send(hal_session, msg, HAL_HDC_FLAG, HAL_HDC_TIMEOUT_MS);
    if (ret == 0)
        ret = hal_reuse_msg(msg);
    char *rbuf = NULL;
    int rlen = 0;
    if (ret == 0) {
        int cnt = 0;
        ret = hal_hdc_recv(hal_session, msg, HAL_HDC_BUF_MAX, HAL_HDC_FLAG, &cnt, HAL_HDC_TIMEOUT_MS);
        if (ret == 0)
            ret = hal_get_msg_buffer(msg, 0, &rbuf, &rlen);
    }
    if (ret != 0 || rbuf == NULL) {
        /* HdcSendRecvPkt: a recv timeout (DRV_ERROR_WAIT_TIMEOUT=16) marks
         * the session broken — every later RPC fails fast until re-init. */
        if (ret == HAL_DRV_WAIT_TIMEOUT) {
            hal_broken = 1;
            ret = -ETIMEDOUT;
        } else {
            ret = -EPIPE;
        }
        hal_free_msg(msg);
        free(buf);
        return ret;
    }
    head = (struct hal_msg_head *)rbuf;
    if (rlen != (int)total) {
        /* HdcSendRecvPktRecvCheck: the special rets are honored on short
         * replies (-EACCES is the device-side speed limit). */
        if (head->ret == -EACCES)
            ret = -EAGAIN;
        else if (head->ret == -EPROTONOSUPPORT)
            ret = -EPROTONOSUPPORT;
        else if (head->ret == -EPERM)
            ret = -EPERM;
        else
            ret = -EPIPE;
        hal_free_msg(msg);
        free(buf);
        return ret;
    }
    memcpy(buf, rbuf, total);
    hal_free_msg(msg);
    head = (struct hal_msg_head *)buf;
    const int wire_ret = head->ret;
    const unsigned int wire_opcode = head->opcode;
    const unsigned int wire_len = head->msg_data_len;
    memcpy(payload, buf + sizeof *head, data_len);
    free(buf);
    if (wire_ret < 0)
        return wire_ret; /* device-side errno wins */
    if (wire_opcode != opcode || wire_len != data_len)
        return -EPERM;
    return 0;
}

/* Device-side opcode version (GET_INTERFACE_VERSION): 0 when unsupported.
 * Version >= 2 means listen carries the real port (USE_PORT bit). */
static int hal_iface_version(unsigned int opcode)
{
    union hal_op_version v;
    memset(&v, 0, sizeof v);
    v.tx.opcode = opcode;
    if (hal_rpc(HAL_OP_GET_IFACE_VERSION, &v, sizeof v) != 0)
        return 0;
    return (int)v.rx.version;
}

static void hal_session_teardown(void)
{
    if (hal_session != NULL) {
        hal_session_close(hal_session);
        hal_session = NULL;
    }
    if (hal_client != NULL) {
        hal_client_destroy(hal_client);
        hal_client = NULL;
    }
    hal_broken = 0;
}

/* RaSocketInit: create the HDC session to the local device's AICPU service
 * and register this process (SET_PID with the driver-issued process sign).
 * The SOCKET_INIT RPC is deliberately skipped: hccp sends it only when
 * local_ip is a vnic index (< 128), never for a real address, and the
 * listen payload carries the full address anyway. */
static int hal_ras_init(int mode, hccp_rdev_t rdev, void **handle)
{
    if (mode != HCCP_NETWORK_OFFLINE || handle == NULL || rdev.phy_id >= HAL_MAX_PHY_ID)
        return hal_conv(-EINVAL);
    unsigned int logic_id = 0;
    int ret = hal_index_by_phyid(rdev.phy_id, &logic_id);
    if (ret != 0)
        return hal_conv(-ENODEV);
    ret = hal_client_create(&hal_client, 2, hal_hdc_type, 0);
    if (ret != 0) {
        hal_client = NULL;
        return hal_conv(-EPERM);
    }
    if (hal_hdc_type == HAL_HDC_TYPE_RDMA_V2) {
        struct hal_query_devpid qi;
        memset(&qi, 0, sizeof qi);
        qi.hostpid = getpid();
        qi.devid = logic_id;
        qi.proc_type = HAL_PROC_TYPE_HCCP;
        pid_t dev_pid = 0;
        if (hal_query_devpid(qi, &dev_pid) != 0) {
            hal_session_teardown();
            return hal_conv(-EPERM);
        }
        ret = hal_session_connect_ex(0, (int)logic_id, (int)dev_pid, hal_client, &hal_session);
    } else {
        ret = hal_session_connect(0, (int)logic_id, hal_client, &hal_session);
    }
    if (ret != 0 || hal_session == NULL) {
        hal_session_teardown();
        return hal_conv(-EPERM);
    }
    (void)hal_session_set_ref(hal_session);
    struct hal_process_sign sign;
    memset(&sign, 0, sizeof sign);
    if (hal_process_sign_fn(&sign) != 0) {
        hal_session_teardown();
        return hal_conv(-EPERM);
    }
    union hal_op_set_pid op;
    memset(&op, 0, sizeof op);
    op.tx.phy_id = rdev.phy_id;
    op.tx.pid = (int)sign.tgid;
    memcpy(op.tx.pid_sign, sign.sign, sizeof op.tx.pid_sign);
    ret = hal_rpc(HAL_OP_SET_PID, &op, sizeof op);
    if (ret != 0) {
        hal_session_teardown();
        return hal_conv(ret);
    }
    hal_rdev = rdev;
    *handle = &hal_rdev; /* opaque, non-NULL marker */
    return 0;
}

/* Listen on the rdev address: the device side owns the port, so a stale
 * listener blocks the next start with EADDRINUSE (see ctrl_close). */
static int hal_ras_listen_start(hccp_listen_t conn[], unsigned int num)
{
    if (conn == NULL || num == 0 || num > HAL_MAX_SOCKETS || conn[0].handle == NULL)
        return hal_conv(-EINVAL);
    union hal_op_listen *op = calloc(1, sizeof *op);
    if (op == NULL)
        return hal_conv(-ENOMEM);
    /* hccp leaves the union-level phyId at 0: the device reads only the
     * per-conn fields (and num, after clearing the compat bit). */
    op->tx.num = num;
    for (unsigned int i = 0; i < num; ++i) {
        op->tx.conn[i].phy_id = hal_rdev.phy_id;
        op->tx.conn[i].family = hal_rdev.family;
        op->tx.conn[i].local_ip = hal_rdev.local_ip;
        op->tx.conn[i].port = conn[i].port;
    }
    if (hal_iface_version(HAL_OP_LISTEN_START) >= 2)
        op->tx.num |= 1U << 31; /* USE_PORT compat bit */
    int ret = hal_rpc(HAL_OP_LISTEN_START, op, sizeof *op);
    if (ret == 0)
        for (unsigned int i = 0; i < num; ++i) {
            /* RaGetSocketListenResult: phase/err/port come back (port may
             * be reassigned by the device side); rdev fields stay ours. */
            conn[i].phase = op->rx.conn[i].phase;
            conn[i].err = op->rx.conn[i].err;
            conn[i].port = op->rx.conn[i].port;
        }
    free(op);
    return hal_conv(ret);
}

static int hal_ras_listen_stop(hccp_listen_t conn[], unsigned int num)
{
    if (conn == NULL || num == 0 || num > HAL_MAX_SOCKETS || conn[0].handle == NULL)
        return hal_conv(-EINVAL);
    union hal_op_listen *op = calloc(1, sizeof *op);
    if (op == NULL)
        return hal_conv(-ENOMEM);
    /* Same shape as LISTEN_START (hccp leaves the union-level phyId 0). */
    op->tx.num = num;
    for (unsigned int i = 0; i < num; ++i) {
        op->tx.conn[i].phy_id = hal_rdev.phy_id;
        op->tx.conn[i].family = hal_rdev.family;
        op->tx.conn[i].local_ip = hal_rdev.local_ip;
        op->tx.conn[i].port = conn[i].port;
    }
    if (hal_iface_version(HAL_OP_LISTEN_STOP) >= 2)
        op->tx.num |= 1U << 31;
    int ret = hal_rpc(HAL_OP_LISTEN_STOP, op, sizeof *op);
    free(op);
    return hal_conv(ret);
}

/* Server-role socket query: fd 0 means "not known yet"; the device matches
 * by phy_id + local address + tag. conn[i].fd carries the device fd as an
 * intptr for our own send/recv/close calls. */
static int hal_ras_get(unsigned int role, hccp_sockinfo_t conn[], unsigned int num,
                       unsigned int *connected)
{
    if (conn == NULL || connected == NULL || num == 0 || num > HAL_MAX_SOCKETS)
        return hal_conv(-EINVAL);
    union hal_op_sockinfo *op = calloc(1, sizeof *op);
    if (op == NULL)
        return hal_conv(-ENOMEM);
    op->tx.num = num;
    op->tx.role = role;
    for (unsigned int i = 0; i < num; ++i) {
        op->tx.conn[i].phy_id = hal_rdev.phy_id;
        op->tx.conn[i].family = hal_rdev.family;
        op->tx.conn[i].local_ip = hal_rdev.local_ip;
        op->tx.conn[i].remote_ip = conn[i].remote_ip;
        memcpy(op->tx.conn[i].tag, conn[i].tag, HCCP_TAG_SIZE);
    }
    int ret = hal_rpc(HAL_OP_GET_SOCKET, op, sizeof *op);
    if (ret != 0) {
        free(op);
        *connected = 0;
        return hal_conv(ret);
    }
    const int n = op->rx.num;
    for (unsigned int i = 0; i < num; ++i) {
        conn[i].fd = (void *)(intptr_t)op->rx.conn[i].fd;
        conn[i].remote_ip = op->rx.conn[i].remote_ip;
        conn[i].status = op->rx.conn[i].status;
    }
    free(op);
    if (n < 0) {
        *connected = 0;
        return hal_conv(n);
    }
    *connected = (unsigned int)n;
    return 0;
}

static int hal_ras_send(const void *fd, const void *data, unsigned long long size,
                        unsigned long long *sent)
{
    if (fd == NULL || data == NULL || sent == NULL || size == 0)
        return hal_conv(-EINVAL);
    if (size > HAL_SEND_MAX)
        size = HAL_SEND_MAX;
    union hal_op_send *op = calloc(1, sizeof *op);
    if (op == NULL)
        return hal_conv(-ENOMEM);
    op->tx.fd = (unsigned int)(intptr_t)fd;
    op->tx.send_size = size;
    memcpy(op->tx.data, data, (size_t)size);
    int ret = hal_rpc(HAL_OP_SOCKET_SEND, op, sizeof *op);
    int raw = ret;
    if (ret == 0) {
        /* public-layer mapping: >0 bytes sent, ==0 peer closed, <0 errno */
        raw = (int)op->rx.real_size;
        if (raw > 0) {
            *sent = op->rx.real_size;
            free(op);
            return 0;
        }
        if (raw == 0)
            raw = -261; /* ESOCKCLOSED */
    }
    free(op);
    *sent = 0;
    return hal_conv(raw);
}

static int hal_ras_recv(const void *fd, void *data, unsigned long long size,
                        unsigned long long *got)
{
    if (fd == NULL || data == NULL || got == NULL || size == 0)
        return hal_conv(-EINVAL);
    if (size > HAL_SEND_MAX)
        size = HAL_SEND_MAX;
    const unsigned int payload = (unsigned int)sizeof(union hal_op_recv) + (unsigned int)size;
    union hal_op_recv *op = calloc(1, payload);
    if (op == NULL)
        return hal_conv(-ENOMEM);
    op->tx.fd = (unsigned int)(intptr_t)fd;
    op->tx.recv_size = size;
    int ret = hal_rpc(HAL_OP_SOCKET_RECV, op, payload);
    int raw = ret;
    if (ret == 0) {
        /* public-layer mapping: >0 bytes received, ==0 peer closed, <0 errno */
        raw = (int)op->rx.real_size;
        if (raw > 0) {
            memcpy(data, (char *)op + sizeof *op, (size_t)raw);
            *got = op->rx.real_size;
            free(op);
            return 0;
        }
        if (raw == 0)
            raw = -261; /* ESOCKCLOSED */
    }
    free(op);
    *got = 0;
    return hal_conv(raw);
}

static int hal_ras_close(hccp_close_t conn[], unsigned int num)
{
    if (conn == NULL || num == 0 || num > HAL_MAX_SOCKETS || conn[0].fd == NULL)
        return hal_conv(-EINVAL);
    union hal_op_close *op = calloc(1, sizeof *op);
    if (op == NULL)
        return hal_conv(-ENOMEM);
    op->tx.num = num;
    for (unsigned int i = 0; i < num; ++i) {
        op->tx.conn[i].phy_id = hal_rdev.phy_id;
        op->tx.conn[i].close_fd = (int)(intptr_t)conn[i].fd;
    }
    /* disuse_linger is always 0 in our teardown, so the compat bit (31)
     * stays clear and close waits out the default linger. */
    int ret = hal_rpc(HAL_OP_SOCKET_CLOSE, op, sizeof *op);
    free(op);
    return hal_conv(ret);
}

/* RaSocketDeinit + RaDeinit in one: socket deinit RPC (best effort), HDC
 * session-close RPC, then the driver-side session/client teardown. */
static int hal_ras_deinit(void *handle)
{
    (void)handle;
    if (hal_session == NULL)
        return 0;
    union hal_op_deinit deinit;
    memset(&deinit, 0, sizeof deinit);
    deinit.tx.rdev = hal_rdev;
    (void)hal_rpc(HAL_OP_SOCKET_DEINIT, &deinit, sizeof deinit);
    union hal_op_hdc_close hc;
    memset(&hc, 0, sizeof hc);
    hc.tx.phy_id = hal_rdev.phy_id;
    (void)hal_rpc(HAL_OP_HDC_SESSION_CLOSE, &hc, sizeof hc);
    hal_session_teardown();
    return 0;
}

/* dlopen libascend_hal.so (ldconfig/LD_LIBRARY_PATH, then the driver tree)
 * and bind the HAL RPC backend to the shared g_ras_* function pointers. */
static int hal_provider_bind(void)
{
    void *lib = dlopen("libascend_hal.so", RTLD_NOW | RTLD_GLOBAL);
    char found[PATH_MAX];
    found[0] = '\0';
    if (lib != NULL) {
        snprintf(found, sizeof found, "libascend_hal.so");
    } else {
        char best[PATH_MAX];
        best[0] = '\0';
        int best_rank = 0;
        scan_dir_ranked(HCCP_SCAN_ROOT, HCCP_SCAN_DEPTH, hal_lib_rank, best, &best_rank);
        if (best_rank > 0) {
            lib = dlopen(best, RTLD_NOW | RTLD_GLOBAL);
            if (lib != NULL)
                snprintf(found, sizeof found, "%s", best);
            else
                fprintf(stderr, "dlopen(%s) failed: %s\n", best, dlerror());
        }
    }
    if (lib == NULL)
        return 0;
    struct { void **slot; const char *name; int optional; } syms[] = {
        {(void **)&hal_client_create, "drvHdcClientCreate", 0},
        {(void **)&hal_client_destroy, "drvHdcClientDestroy", 0},
        {(void **)&hal_session_connect, "drvHdcSessionConnect", 0},
        {(void **)&hal_session_close, "drvHdcSessionClose", 0},
        {(void **)&hal_alloc_msg, "drvHdcAllocMsg", 0},
        {(void **)&hal_free_msg, "drvHdcFreeMsg", 0},
        {(void **)&hal_reuse_msg, "drvHdcReuseMsg", 0},
        {(void **)&hal_add_msg_buffer, "drvHdcAddMsgBuffer", 0},
        {(void **)&hal_get_msg_buffer, "drvHdcGetMsgBuffer", 0},
        {(void **)&hal_hdc_recv, "halHdcRecv", 0},
        {(void **)&hal_hdc_send, "halHdcSend", 0},
        {(void **)&hal_session_set_ref, "drvHdcSetSessionReference", 0},
        {(void **)&hal_index_by_phyid, "drvDeviceGetIndexByPhyId", 0},
        {(void **)&hal_process_sign_fn, "drvGetProcessSign", 0},
        {(void **)&hal_bare_tgid, "drvDeviceGetBareTgid", 0},
        /* V2-only and weak-exported on older drivers: resolved leniently
         * like hccp's DlHalApiInit and checked where they are used. */
        {(void **)&hal_session_connect_ex, "halHdcSessionConnectEx", 1},
        {(void **)&hal_query_devpid, "halQueryDevpid", 1},
    };
    for (size_t i = 0; i < sizeof syms / sizeof syms[0]; ++i) {
        *syms[i].slot = dlsym(lib, syms[i].name);
        if (*syms[i].slot == NULL && !syms[i].optional) {
            fprintf(stderr, "%s is missing %s\n", found, syms[i].name);
            return 0;
        }
    }
    const char *type_env = getenv("UMC_HDC_TYPE");
    if (type_env != NULL && *type_env != '\0') {
        if (strcmp(type_env, "18") == 0) {
            if (hal_session_connect_ex == NULL || hal_query_devpid == NULL) {
                fprintf(stderr, "%s lacks halHdcSessionConnectEx/halQueryDevpid"
                                " (hdcType 18 needs them); using 6\n", found);
            } else {
                hal_hdc_type = HAL_HDC_TYPE_RDMA_V2;
            }
        } else if (strcmp(type_env, "6") != 0) {
            fprintf(stderr, "UMC_HDC_TYPE must be 6 or 18, got '%s'; using 6\n", type_env);
        }
    }
    snprintf(g_hccp_path, sizeof g_hccp_path, "%s", found);
    g_ras_init = hal_ras_init;
    g_ras_listen = hal_ras_listen_start;
    g_ras_get = hal_ras_get;
    g_ras_send = hal_ras_send;
    g_ras_recv = hal_ras_recv;
    g_ras_close = hal_ras_close;
    g_ras_deinit = hal_ras_deinit;
    g_ras_listen_stop = hal_ras_listen_stop;
    return 1;
}
/* Bind the RaSocket control plane (provider tiers, see the header comment)
 * and start the listener. UMC_PHY_ID selects the Ascend device index whose
 * namespace owns BIND_IP (the NPU side passes the same index to ub_init as
 * phy_id); the URMA device name is a separate numbering domain and cannot
 * supply it. */
static int ra_setup(const char *device_name, int family, const hccp_ip_t *bind_ip) {
    (void)device_name;
    int backend = 0; /* 1 = RA library dlopen, 2 = HAL-direct RPC */
    void *lib = load_ras_provider();
    if (lib != NULL) {
        fn_ras_init_t init = (fn_ras_init_t)ras_dlsym(lib, "RaSocketInit", "ra_socket_init");
        fn_ras_listen_t ras_listen = (fn_ras_listen_t)ras_dlsym(lib, "RaSocketListenStart", "ra_socket_listen_start");
        g_ras_get = (fn_ras_get_t)ras_dlsym(lib, "RaGetSockets", "ra_get_sockets");
        g_ras_send = (fn_ras_send_t)ras_dlsym(lib, "RaSocketSend", "ra_socket_send");
        g_ras_recv = (fn_ras_recv_t)ras_dlsym(lib, "RaSocketRecv", "ra_socket_recv");
        g_ras_close = (fn_ras_close_t)ras_dlsym(lib, "RaSocketBatchClose", "ra_socket_batch_close");
        g_ras_deinit = (fn_ras_deinit_t)ras_dlsym(lib, "RaSocketDeinit", "ra_socket_deinit");
        g_ras_listen_stop = (fn_ras_listen_t)ras_dlsym(lib, "RaSocketListenStop", "ra_socket_listen_stop");
        if (init && ras_listen && g_ras_get && g_ras_send && g_ras_recv && g_ras_close && g_ras_deinit) {
            g_ras_init = init;
            g_ras_listen = ras_listen;
            backend = 1;
        } else {
            fprintf(stderr, "%s loaded but lacks RaSocket symbols (tried v1/v2 names);"
                            " falling back to the HAL backend\n",
                    g_hccp_path);
        }
    }
    if (backend == 0 && hal_provider_bind() != 0)
        backend = 2;
    if (backend == 0) {
        fprintf(stderr,
                "No RaSocket provider found. Tried, in order:\n"
                "  1. %s override; dlopen sonames libra.so/libhccp.so\n"
                "     (ldconfig/LD_LIBRARY_PATH); scan of %s (depth %d)\n"
                "  2. libascend_hal.so (dlopen + the same driver-tree scan)\n"
                "     for the HAL-direct RPC backend\n"
                "Fix: the run host needs the Ascend driver (it ships\n"
                "libascend_hal.so for the HAL backend), or a copy of libra.so\n"
                "next to the binary / via %s. A pure-CPU UB server host (udma\n"
                "device, no NPU) has no Ascend device, so RaSocket cannot exist\n"
                "there in any form: run it with UMC_OOB_MODE=tcp (the control\n"
                "plane binds the EID's embedded IPv4), and the NPU client with\n"
                "--oob-mode tcp. IP-reachable fabrics can use tcp the same way.\n",
                HCCP_LIB_ENV, HCCP_SCAN_ROOT, HCCP_SCAN_DEPTH, HCCP_LIB_ENV);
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
    if (g_ras_init(HCCP_NETWORK_OFFLINE, rdev, &g_ras) != 0 || !g_ras) {
        fprintf(stderr, "RaSocketInit failed (phy_id=%u family=%d)\n", rdev.phy_id, rdev.family);
        return 0;
    }
    hccp_listen_t linfo;
    memset(&linfo, 0, sizeof linfo);
    linfo.handle = g_ras;
    linfo.port = ctrl_port;
    const int ret = g_ras_listen(&linfo, 1);
    if (ret != 0 || linfo.phase != HCCP_LISTEN_OK) {
        fprintf(stderr, "RaSocketListenStart failed ret=%d phase=%u err=%u port=%u "
                        "(EADDRINUSE: a stale server still owns this port on the device)\n",
                ret, linfo.phase, linfo.err, ctrl_port);
        g_ras_deinit(g_ras);
        g_ras = NULL;
        return 0;
    }
    fprintf(stderr, "RaSocket control plane: lib=%s backend=%s port=%u tag=%s phy_id=%u mode=OFFLINE\n",
            g_hccp_path[0] ? g_hccp_path : "?",
            backend == 2 ? "hal-rpc" : "ra-lib",
            ctrl_port, RAS_TAG, rdev.phy_id);
    return 1;
}
/* Production-style wildcard bind (kv_hash_staged_server --bind ::): one
 * AF_INET6 any-socket with IPV6_V6ONLY explicitly disabled, so a single
 * listener accepts connections addressed to any local IPv6 *and* any IPv4
 * (mapped) address. Forcing V6ONLY=0 per socket instead of relying on the
 * net.ipv6.bindv6only default (usually 0 but host-configurable) keeps IPv4
 * peers connectable even on hosts where the sysctl was set to 1. The client
 * decides which of this host's addresses to dial, so the server never has
 * to know its own fabric IP — the whole class of "embedded node id is not
 * bindable" failures cannot occur. */
static int tcp_setup_any(void) {
    const int zero = 0, one = 1;
    struct sockaddr_in6 any;
    memset(&any, 0, sizeof any);
    any.sin6_family = AF_INET6;
    any.sin6_addr = in6addr_any;
    any.sin6_port = htons((unsigned short)ctrl_port);
    g_tcp_listen = socket(AF_INET6, SOCK_STREAM, 0);
    if (g_tcp_listen >= 0 &&
        setsockopt(g_tcp_listen, IPPROTO_IPV6, IPV6_V6ONLY, &zero, sizeof zero) == 0 &&
        setsockopt(g_tcp_listen, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one) == 0 &&
        bind(g_tcp_listen, (struct sockaddr *)&any, sizeof any) == 0 &&
        listen(g_tcp_listen, 1) == 0) {
        fprintf(stderr, "Control plane binds :: (dual-stack wildcard; "
                "clients dial any routable local IPv4/IPv6)\n");
        return 1;
    }
    if (g_tcp_listen >= 0) {
        perror("bind");
        close(g_tcp_listen);
        g_tcp_listen = -1;
    }
    return 0;
}
static int tcp_setup(const hccp_ip_t *bind_ip) {
    if (g_bind_any && tcp_setup_any()) return 1;
    /* No IPv6 in the kernel (or the wildcard bind failed): an IPv4 wildcard
     * still accepts every local IPv4 address, which covers the fabric NIC. */
    if (g_bind_any) {
        fprintf(stderr, "falling back to an IPv4 wildcard bind\n");
        hccp_ip_t any4;
        memset(&any4, 0, sizeof any4);
        any4.v4.s_addr = htonl(INADDR_ANY);
        bind_ip = &any4;
        ctrl_family = AF_INET;
    }
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof addr);
    addr.sin_family = AF_INET;
    addr.sin_port = htons((unsigned short)ctrl_port);
    if (ctrl_family == AF_INET) {
        addr.sin_addr = bind_ip->v4;
    } else {
        /* EID text: the low 32 bits embed the control NIC's IPv4. Some hosts
         * (pure-CPU UB servers) carry a fabric logical node id there instead
         * (255.x.x.x style): not bindable; pass the NIC's real IPv4. */
        memcpy(&addr.sin_addr, bind_ip->raw + 12, 4);
        if ((addr.sin_addr.s_addr & htonl(0xff000000u)) == htonl(0xff000000u)) {
            fprintf(stderr, "WARNING: EID's low 32 bits (%s) look like a fabric "
                    "node id, not a NIC IPv4; bind will likely fail. Pass the "
                    "fabric-facing NIC's real IPv4 as BIND_IP for ras/tcp "
                    "modes.\n", inet_ntoa(addr.sin_addr));
        }
        fprintf(stderr, "BIND_IP is EID text; control plane binds the embedded IPv4 %s\n",
                inet_ntoa(addr.sin_addr));
    }
    g_tcp_listen = socket(AF_INET, SOCK_STREAM, 0);
    if (g_tcp_listen < 0) return 0;
    const int one = 1;
    if (setsockopt(g_tcp_listen, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one) != 0) return 0;
    if (bind(g_tcp_listen, (struct sockaddr *)&addr, sizeof addr) != 0) {
        perror("bind");
        /* EID text whose low 32 bits are a fabric logical node id (255.x.x.x
         * style) rather than a NIC IPv4 cannot be bound: bind the wildcard
         * (::) instead, or pass the UB-attached NIC's real IPv4. */
        if (ctrl_family == AF_INET6) {
            fprintf(stderr, "BIND_IP was EID text and the embedded IPv4 is not "
                    "assigned to any local interface. Restart with BIND_IP '::' "
                    "(wildcard, production style) or the fabric-facing NIC's "
                    "real IPv4 (ip -4 addr); the data plane still resolves its "
                    "EID from the device name.\n");
        }
        return 0;
    }
    if (listen(g_tcp_listen, 1) != 0) {
        perror("listen");
        return 0;
    }
    return 1;
}
/* RaSocket-wire-over-TCP acceptor: consumes the 256-byte connection frame the
 * device-side RaSocket client sends right after the TCP handshake
 * (rs_socket.c RsSocketTagSync: SOCK_CONN_TAG_SIZE bytes of tag — NUL
 * padded — followed by SOCK_CONN_DEV_ID_SIZE bytes of decimal phyId text,
 * also NUL padded). The real RA server answers with a 6-byte whitelist
 * verdict (see RsServerSendWlistCheckResult): a whitelist-enabled client
 * (RaSocketWhiteListAdd seen; rs wlistEnable=1) blocks in TAG_SYNC until
 * the verdict arrives, a whitelist-less one treats TAG_SYNC itself as
 * connection-complete. Our clients are whitelist-enabled (spdk parity), so
 * this drains the frame and always answers valid. After that the stream
 * carries our plain line protocol for the rest of the session. This is what
 * lets an RaSocket-mode NPU client (connect proxied from the Ascend device
 * namespace) talk to a pure-CPU UB server host with no Ascend device of its
 * own: the fabric's L3 routes the device-side kernel TCP straight to this
 * host's kernel TCP. */
static int ras_tcp_consume_frame(int fd) {
    unsigned char frame[RAS_TAG_FRAME_SIZE];
    size_t got = 0;
    while (got < sizeof frame) {
        const ssize_t n = read(fd, frame + got, sizeof frame - got);
        if (n == 0) return 0; /* peer closed or error before the frame completed */
        if (n < 0) { if (errno == EINTR) continue; return 0; }
        got += (size_t)n;
    }
    if (memcmp(frame, RAS_TAG, strlen(RAS_TAG)) != 0 || frame[strlen(RAS_TAG)] != '\0') {
        tlog("fd=%d RaSocket-wire frame tag mismatch (expected '%s'); closing — "
             "first wire bytes were NOT the connection frame; raw dump follows",
             fd, RAS_TAG);
        for (size_t i = 0; i < 32 && i < sizeof frame; i += 16)
            tlog("fd=%d frame[%02zu..]=%02x %02x %02x %02x %02x %02x %02x %02x "
                 "%02x %02x %02x %02x %02x %02x %02x %02x", fd, i,
                 frame[i], frame[i+1], frame[i+2], frame[i+3], frame[i+4], frame[i+5],
                 frame[i+6], frame[i+7], frame[i+8], frame[i+9], frame[i+10], frame[i+11],
                 frame[i+12], frame[i+13], frame[i+14], frame[i+15]);
        return 0;
    }
    tlog("fd=%d RaSocket-wire frame consumed: tag=%s peer_dev_id=%.*s",
         fd, RAS_TAG, (int)RAS_DEV_ID_SIZE, frame + RAS_TAG_SIZE);
    /* The real RA server (rs_socket.c RsServerSendWlistCheckResult) answers
     * the connection frame with a 6-byte whitelist verdict — "a5a5a\0" for
     * valid, "5a5a5\0" for invalid. A client that enabled its rs whitelist
     * via RaSocketWhiteListAdd (wlistEnable=1) blocks in TAG_SYNC until it
     * reads this frame: without the reply the connect never completes and rs
     * reconnects forever once the idle reaper closes the stale socket. Our
     * clients always whitelist-add (spdk parity), so always answer valid.
     * A whitelist-less client (wlistEnable=0, e.g. plain tcp labs) never
     * reads this; it would see the 6 bytes as leading garbage — ras_tcp
     * mode is reserved for whitelist-enabled RaSocket clients. */
    static const char valid_flag[6] = "a5a5a";
    size_t sent = 0;
    while (sent < sizeof valid_flag) {
        const ssize_t n = write(fd, valid_flag + sent, sizeof valid_flag - sent);
        if (n < 0) { if (errno == EINTR) continue; return 0; }
        sent += (size_t)n;
    }
    tlog("fd=%d RaSocket-wire whitelist verdict sent (valid)", fd);
    return 1;
}
/* Plain-tcp tolerance for the same frame: the native smoke client always
 * sends the 256-byte connection frame right after connect (ras_tcp
 * requires it), so an explicitly-configured UMC_OOB_MODE=tcp server would
 * otherwise eat those bytes as a garbage command line and fail the first
 * query. Peek the tag instead of assuming: clients that open with a real
 * command (the legacy bundle client) are untouched. A peek timeout (a
 * client that connects and stays silent) simply proceeds to the line
 * protocol. */
static int tcp_maybe_consume_frame(int fd) {
    unsigned char peek[16];
    const size_t need = strlen(RAS_TAG) + 1; /* tag text + NUL */
    ssize_t n;
    do { n = recv(fd, peek, sizeof peek, MSG_PEEK); } while (n < 0 && errno == EINTR);
    if (n == 0) return 0; /* peer closed before speaking */
    if (n < 0) return 1;  /* timeout: no frame, keep going */
    if ((size_t)n < need || memcmp(peek, RAS_TAG, need) != 0) return 1;
    return ras_tcp_consume_frame(fd);
}
/* Block until the control plane is up. ra_socket mode blocks until the one
 * client connects (legacy single-connection path). TCP/ras_tcp modes just
 * verify the listener: the multi-connection serve loop below accepts clients
 * as they arrive, so the server is READY before any client exists — which is
 * also what makes per-client TP discovery correct: the TP toward a client
 * EID exists only after that client has created its local jetty, so the
 * query must happen at announce time, not at startup. */
static int ctrl_ready(void) {
    if (g_tcp_listen >= 0) {
        g_tcp_listener_up = 1;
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
 * only when UMC_JETTY_TP=rtp. Nothing here normalizes CTP into RTP. The one
 * exception is the pure-CPU UB host: cross-switch is its only deployment
 * shape, and the reference server there defaults to RTP, so UMC_JETTY_TP
 * unset selects rtp exactly on udma devices without the Ascend driver. */
static int is_pure_cpu_ub_host(const char *device_name) {
    /* A udma device with no Ascend driver: no NPU, no HDC — the ASU shape. */
    return strncmp(device_name, "udma", 4) == 0 &&
           access("/usr/local/Ascend/driver/libascend_hal.so", F_OK) != 0;
}
static int use_rtp(const char *device_name) {
    const char *env = getenv("UMC_JETTY_TP");
    if (env && *env) {
        if (!strcasecmp(env, "rtp")) return 1;
        if (!strcasecmp(env, "ctp")) return 0;
        fprintf(stderr, "UMC_JETTY_TP must be ctp or rtp, got %s\n", env);
        exit(2);
    }
    if (is_pure_cpu_ub_host(device_name)) {
        fprintf(stderr, "UMC_JETTY_TP=auto: pure-CPU UB host; "
                "defaulting to rtp (cross-switch UB-G; set UMC_JETTY_TP=ctp to override)\n");
        return 1;
    }
    return 0;
}
/* TP cache: the EID-pair RTP TP quota is 4 and urma_get_tp_list allocates a
 * fresh TP per query under RM+RTP, so an uncached lookup per command burns
 * the quota until the fifth allocation fails with ENOMEM and crashes the
 * server. The reference patterns are perftest --tp_reuse (request 1, share
 * it) and hcomm's TpManager (cache per EID pair + refcount): one query per
 * peer EID per process, every site (NDESC/TP/EID/IMPORT/append) reuses the
 * cached handle. A failed import invalidates the cache — the driver may have
 * freed the TP, leaving a dangling handle. See
 * jetty_tp_mapping_and_sharing.md (R5) and UBG_vs_UBC_代码路径差异.md §3.5. */
static urma_eid_t g_tp_cache_eid;
static uint64_t g_tp_cache_handle;
static int g_tp_cache_state; /* 0 = empty, 1 = live handle */
/* Discover the RTP transport point from this server's JFS EID towards the
 * peer EID, cached per peer EID. The newest (last) entry is selected: TPs
 * left behind by abnormally exited processes can be unreachable. UMC_TP_INDEX
 * overrides the selection for field diagnosis. Returns 0 when no usable TP
 * exists — callers answer an ERROR to the client instead of dying, so one
 * bad query cannot take the whole exporter down with it. TP retransmission
 * attrs are never set here; the firmware rejects them and the kernel
 * defaults apply. */
static uint64_t lookup_tp(urma_context_t *ctx, const urma_jetty_t *jetty, const urma_eid_t *peer_eid) {
    /* UMC_TP_HANDLE (hex handle, e.g. from `urma_admin show dev udma1 tp`)
     * bypasses the query entirely: when the EID-pair RTP TP quota is exhausted
     * every urma_get_tp_list variant fails with ENOMEM and the existing TPs —
     * still listed by urma_admin — become unreachable through the API. Setting
     * this pin restores service using a driver-listed handle; 0 disables. */
    const char *h_env = getenv("UMC_TP_HANDLE");
    if (h_env && *h_env) {
        char *end = NULL;
        errno = 0;
        const unsigned long long h = strtoull(h_env, &end, 0);
        if (errno == 0 && end && *end == '\0' && h != 0)
            return (uint64_t)h;
        fprintf(stderr, "UMC_TP_HANDLE=%s is not a valid hex handle, ignoring\n", h_env);
    }
    if (g_tp_cache_state && memcmp(&g_tp_cache_eid, peer_eid, sizeof *peer_eid) == 0)
        return g_tp_cache_handle;
    if (g_tp_cache_state)
        tlog("TP cache evict: a different peer EID replaces the cached handle");
    urma_get_tp_cfg_t cfg = {0};
    cfg.flag.bs.rtp = 1;
    cfg.trans_mode = URMA_TM_RM;
    cfg.local_eid = jetty->jetty_id.eid;
    cfg.peer_eid = *peer_eid;
    urma_tp_info_t list[MAX_TP_LIST];
    /* ENOMEM retry: after an unimport the kernel deactivates the UB device
     * (netif stop) and re-activates it asynchronously 0.05-0.91s later via a
     * work-queue (dmesg: ubase deactivate → udma_ctrlq_get_tpid_list:636
     * ret=-22 → uburma_cmd_get_tp_list:5017 wraps it into ENOMEM). A same-
     * connection re-query landing inside that window fails deterministically;
     * the failed query allocates nothing on the driver side, so retrying until
     * the device is re-activated is safe and converts the race into a bounded
     * wait. See TP泄漏_实验记录_20261209.md §9.5. UMC_TP_QUERY_RETRIES /
     * UMC_TP_QUERY_RETRY_MS tune the loop (defaults 10 × 500ms). */
    unsigned tp_retries = 10;
    const char *r_env = getenv("UMC_TP_QUERY_RETRIES");
    if (r_env && *r_env) {
        char *end = NULL;
        errno = 0;
        const unsigned long v = strtoul(r_env, &end, 0);
        if (errno == 0 && end && *end == '\0') tp_retries = (unsigned)v;
    }
    useconds_t tp_retry_us = 500 * 1000;
    const char *ms_env = getenv("UMC_TP_QUERY_RETRY_MS");
    if (ms_env && *ms_env) {
        char *end = NULL;
        errno = 0;
        const unsigned long v = strtoul(ms_env, &end, 0);
        if (errno == 0 && end && *end == '\0') tp_retry_us = (useconds_t)(v * 1000);
    }
    int ret = 0, tp_errno = 0;
    uint32_t cnt = 0;
    unsigned attempt;
    for (attempt = 1; attempt <= (tp_retries ? tp_retries : 1); ++attempt) {
        cnt = MAX_TP_LIST;
        ret = urma_get_tp_list(ctx, &cfg, &cnt, list);
        tp_errno = ret != 0 ? errno : 0; /* captured at the call: errno is the C1/C2 probe (EAGAIN = upstream 3c95275 semantics) */
        if (ret == 0 && cnt > 0)
            break;
        if (ret != 0 && tp_errno == ENOMEM && attempt < tp_retries) {
            tlog("TP query ENOMEM attempt %u/%u, retrying in %u ms "
                 "(same-connection post-unimport: awaiting async ubase re-activate)",
                 attempt, tp_retries, (unsigned)(tp_retry_us / 1000));
            usleep(tp_retry_us);
            continue;
        }
        break;
    }
    char local_hex[2 * 16 + 1] = {0}, peer_hex[2 * 16 + 1] = {0};
    eid_to_hex(local_hex, jetty->jetty_id.eid.raw);
    eid_to_hex(peer_hex, peer_eid->raw);
    if (ret != 0 || cnt == 0) {
        tlog("TP query FAILED ret=%d errno=%d(%s) cnt=%u attempts=%u local_eid=%s peer_eid=%s "
             "(EID-pair RTP TP quota is 4: leaked TPs from crashed runs must "
             "be reaped, and the client's local jetty must exist first; "
             "EAGAIN here means the kernel advises retry — see "
             "UBG_DEFECT2_ROOT_CAUSE_ANALYSIS.md §4)",
             ret, tp_errno, strerror(tp_errno), cnt, attempt - 1, local_hex, peer_hex);
        return 0;
    }
    if (attempt > 1)
        tlog("TP query recovered on attempt %u/%u (deactivate window passed)", attempt, tp_retries);
    uint32_t pick = cnt - 1; /* newest last: stale TPs from abnormal exits are unreachable */
    const char *idx_env = getenv("UMC_TP_INDEX");
    if (idx_env && *idx_env) {
        char *end = NULL;
        errno = 0;
        const unsigned long idx = strtoul(idx_env, &end, 0);
        if (errno == 0 && end && *end == '\0' && idx < cnt) pick = (uint32_t)idx;
        else fprintf(stderr, "UMC_TP_INDEX=%s out of range (cnt=%u), using newest\n", idx_env, cnt);
    }
    for (uint32_t i = 0; i < cnt; ++i)
        tlog("TP candidate %u/%u handle=%llu%s",
             i + 1, cnt, (unsigned long long)list[i].tp_handle,
             i == pick ? " (selected)" : " (newest last)");
    g_tp_cache_eid = *peer_eid;
    g_tp_cache_handle = list[pick].tp_handle;
    g_tp_cache_state = 1;
    return g_tp_cache_handle;
}
static void tp_cache_invalidate(void) {
    g_tp_cache_state = 0;
    g_tp_cache_handle = 0;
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
/* Runtime-learned peer EID and the deferred peer_tp_handle append: RTP needs
 * a peer-directed transport point, which by definition cannot exist before
 * the client does. The endpoint file gains peer_tp_handle lazily, from
 * UMC_PEER_EID at startup or from the connected client's self-announcement,
 * so the server never has to pre-configure the client. */
static urma_eid_t g_peer_eid;
static int peer_eid_known;
static int peer_tp_handle_pending;
/* The exported seg context is freed right after the YAML snapshot; DESC
 * answers from this copy instead of the dangling pointer. */
static unsigned char g_mem_key[128];
/* The exporter's QpKey (jetty_id + trans_mode) captured at setup; DESC
 * answers it to every connection from this snapshot, never a live pointer. */
static unsigned char g_qp_key[64];
static uint32_t g_mem_key_size;
static void append_peer_tp(const char *yaml_path, urma_context_t *ctx,
                           urma_jetty_t *jetty, const urma_eid_t *peer_eid) {
    const uint64_t handle = lookup_tp(ctx, jetty, peer_eid);
    if (handle == 0) {
        fprintf(stderr, "peer_tp_handle append skipped: no usable TP toward the peer\n");
        return;
    }
    FILE *f = fopen(yaml_path, "a");
    CHECK(f);
    fprintf(f, "    peer_tp_handle: %llu\n", (unsigned long long)handle);
    CHECK(fclose(f) == 0);
    fprintf(stderr, "peer_tp_handle=%llu appended to %s\n",
            (unsigned long long)handle, yaml_path);
}
/* Cooperative shutdown for SIGTERM/SIGINT: the serve loops poll this between
 * blocking calls so the common teardown (unimport, unregister, ctrl close)
 * keeps running on the way out instead of dying mid-connection. */
static volatile sig_atomic_t g_shutdown;
static void on_shutdown(int sig) { (void)sig; g_shutdown = 1; }

int main(int argc, char **argv) {
    /* Build stamp first, before anything can fail: identifies the exact
     * binary a field log came from (compile date/time + compiler version). */
    tlog("host_server build: compiled %s %s, compiler: %s",
         __DATE__, __TIME__, __VERSION__);
    /* A client that dies mid-reply leaves our write() facing a closed socket;
     * SIGPIPE's default disposition would take the whole server down with
     * one flaky client. EPIPE from write() is handled per-connection; the
     * signal itself must never fire. */
    signal(SIGPIPE, SIG_IGN);
    signal(SIGTERM, on_shutdown);
    signal(SIGINT, on_shutdown);
    if (argc != 5 && argc != 6) {
        fprintf(stderr, "usage: %s DEVICE {BIND_IP|::|any|*} PORT ENDPOINT_YAML [BYTES]\n", argv[0]);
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
    const int rtp = use_rtp(argv[1]);
    /* UMC_PEER_EID is optional everywhere now: with it the RTP endpoint file
     * carries peer_tp_handle from the start (file-copy deployments); without
     * it the handle is appended at runtime once the connected client
     * announces its EID, so a server that does not know its clients still
     * exports a complete file. */
    peer_eid_known = parse_peer_eid(&g_peer_eid);
    urma_init_attr_t init = {0}; CHECK(urma_init(&init) == 0);
    urma_device_t *dev = urma_get_device_by_name(argv[1]);
    if (dev == NULL) {
        /* "No such device" with no context sends users chasing a phantom
         * name while the real cause is usually environmental: the device
         * name is per-host (urmd/ubcore name what they see), or this
         * liburma cannot enumerate anything (permissions on the device
         * nodes, or a bundled liburma that does not match the local
         * ubcore driver — USE_SYSTEM_LIBS=1 territory). Print what this
         * library actually sees so the field diagnosis is one look. */
        int n = 0;
        urma_device_t **list = urma_get_device_list(&n);
        fprintf(stderr, "urma device '%s' not found", argv[1]);
        if (list != NULL && n > 0) {
            fprintf(stderr, " — devices visible to this liburma:");
            for (int i = 0; i < n; i++) fprintf(stderr, " %s", list[i]->name);
            fprintf(stderr, "\n");
        } else {
            fprintf(stderr, " (this liburma enumerated 0 devices: check "
                "urma_admin show on THIS host, /dev permissions, or a "
                "liburma/ubcore version mismatch — try USE_SYSTEM_LIBS=1 "
                "with the package launcher)\n");
        }
        if (list != NULL) urma_free_device_list(list);
        exit(2);
    }
    urma_context_t *ctx = urma_create_context(dev, 0); CHECK(ctx);
    urma_jfc_cfg_t cc = {.depth = 512};
    urma_jfc_t *cq = urma_create_jfc(ctx, &cc); CHECK(cq);
    g_drain_jfc = cq;    /* change 8: conn_drop drains this before unimport */
    urma_jfr_cfg_t rc = {.depth = 16, .trans_mode = URMA_TM_RM, .max_sge = 1, .jfc = cq};
    urma_jfr_t *rq = urma_create_jfr(ctx, &rc); CHECK(rq);
    urma_jetty_cfg_t jc = {0}; jc.flag.bs.share_jfr = 1; jc.shared.jfr = rq;
    /* UMC_JFS_PRIORITY: select the ubcore priority slot used when creating
     * the jetty's JFS. The slot -> (SL, tp_type) mapping comes from the
     * driver table (/sys/class/ubcore/<dev>/priority/priority<i>/) and the
     * default 0 maps to a CTP/SL0 slot on the ASU4 udma1 layout, while the
     * RTP resources live in slots >= 2 (SL1). The NPU-side kvio stack picks
     * its slot from the HCCP priorityInfo table (all-RTP, SL7 on npu6), so
     * this knob is the only way to move the server TP onto a different SL
     * when diagnosing an SL/slot-mismatched data plane (WQE silently
     * dropped, permanently empty CQ, kernel -55). */
    unsigned jfs_priority = 0;
    {
        const char *prio_env = getenv("UMC_JFS_PRIORITY");
        if (prio_env != NULL && *prio_env != '\0')
            jfs_priority = (unsigned)strtoul(prio_env, NULL, 10);
    }
    jc.jfs_cfg = (urma_jfs_cfg_t){.depth = 16, .trans_mode = URMA_TM_RM,
        .priority = jfs_priority, .max_sge = 1, .max_rsge = 1, .rnr_retry = 7,
        .err_timeout = 12, .jfc = cq};
    tlog("jfs priority slot = %u (UMC_JFS_PRIORITY)", jfs_priority);
    urma_jetty_t *jetty = urma_create_jetty(ctx, &jc); CHECK(jetty);
    unsigned char *buf = NULL;
    CHECK(posix_memalign((void **)&buf, 4096, cap) == 0); memset(buf, 0xa5, cap);
    /* Startup image restore (P/D carry-over): a D-only round boots a fresh
     * server process; UMC_RESTORE_IMAGE=1 applies the P-phase snapshot into
     * the buffer BEFORE registration so the single-sided data plane sees the
     * restored bytes from the first WQE. Default off: normal rounds and
     * UB-C deployments never touch a snapshot. A present-but-bad file is a
     * hard error (fail closed) — silently running D against a blank buffer
     * wastes the round on garbage comparisons. */
    {
        const char *restore_env = getenv("UMC_RESTORE_IMAGE");
        if (restore_env && *restore_env && strcmp(restore_env, "0") != 0) {
            if (load_snapshot(buf, cap, argv[4]) != 0) {
                tlog("UMC_RESTORE_IMAGE set but restore failed — refusing to "
                     "serve a blank buffer; remove the env or fix the snapshot");
                return 2;
            }
        }
    }
    urma_seg_cfg_t sc = {.va = (uintptr_t)buf, .len = cap};
    sc.flag.bs.access = URMA_ACCESS_READ | URMA_ACCESS_WRITE;
    urma_target_seg_t *mr = urma_register_seg(ctx, &sc); CHECK(mr);
    /* CANN hccp_ctx.h documents UB QpKey as jetty_id(24) + trans_mode(4),
     * MemKey as exported urma_seg_t. Export the real registration, never a fake key. */
    _Static_assert(sizeof(urma_jetty_id_t) == 24, "unsupported jetty ABI");
    urma_seg_t *exported = NULL; uint32_t exported_size = 0;
    CHECK(urma_get_seg_ctx(mr, &exported, &exported_size) == 0);
    CHECK(exported_size > 0 && exported_size <= 128);
    /* qp_key[24..27] carries HCCP trans_mode, whose numeric space is
     * RM=1/RC=2 (design note "trans_mode 枚举两套"). The openEuler urma
     * header this file compiles against has URMA_TM_RM==0; embedding it
     * verbatim is the documented historical accident that makes the
     * client's RaCtxQpImport fail with rc=528101 (trans_mode invalid). */
    unsigned char qp[64] = {0}; uint32_t mode = 1; /* HCCP RM */
    memcpy(qp, &jetty->jetty_id, 24); memcpy(qp + 24, &mode, 4);
    memcpy(g_qp_key, qp, sizeof g_qp_key);
    FILE *f = fopen(argv[4], "w"); CHECK(f);
    fprintf(f, "version: 1\ncluster:\n  protocol: UB_PROTO\n  transport: %s\n  token_policy: NONE\npeers:\n  - name: host-memory\n    eid: ",
            rtp ? "UB_RTP" : "UB_CTP");
    hex(f, &jetty->jetty_id.eid, 16, 16);
    fprintf(f, "\n    net_addr:\n      kind: NONE\n    jetties:\n      - jetty_id: %u\n        qp_key:\n          size: 32\n          value: ", jetty->jetty_id.id);
    hex(f, qp, 64, 64);
    fprintf(f, "\n        segs:\n          - seg_id: 0\n            mem_key:\n              size: %u\n              value: ", exported_size);
    hex(f, exported, exported_size, 128);
    fprintf(f, "\n            remote_addr: %" PRIu64 "\n            remote_size: %zu\n", (uint64_t)(uintptr_t)buf, cap);
    /* The RTP peer_tp_handle is a peer-directed fact: the server cannot know
     * it before a client exists. UMC_PEER_EID still works for file-copy
     * deployments, but the endpoint file gains it lazily — appended after
     * the connected client announces its EID — so no server-side pre-
     * configuration is required. CTP exports never carry it. */
    if (rtp && !peer_eid_known) { peer_tp_handle_pending = 1; }
    memcpy(g_mem_key, exported, exported_size);
    g_mem_key_size = exported_size;
    CHECK(fclose(f) == 0); urma_put_seg_ctx(exported);
    /* Append the RTP peer_tp_handle to the endpoint file once the peer EID
     * is known: at startup from UMC_PEER_EID (file-copy deployments), or at
     * runtime when the connected client announces itself. The client's copy
     * of the file becomes complete only after the append, so the smoke flow
     * re-reads it lazily. */
    if (peer_tp_handle_pending && peer_eid_known) {
        append_peer_tp(argv[4], ctx, jetty, &g_peer_eid);
        peer_tp_handle_pending = 0;
    }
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
    /* Unset UMC_OOB_MODE auto-selects: the deployment's device class decides.
     * A udma device name with no Ascend driver means a pure-CPU UB host where
     * RaSocket cannot exist; the ras_tcp wire-compat acceptor is the only
     * correct default there. Anything else keeps ra_socket. The launcher
     * performs the same classification; this covers direct binary runs. */
    const char *oob_mode = getenv("UMC_OOB_MODE");
    if (!oob_mode || !*oob_mode) {
        oob_mode = is_pure_cpu_ub_host(argv[1]) ? "ras_tcp" : "ra_socket";
    } else if (!strcasecmp(oob_mode, "ra_socket")) oob_mode = "ra_socket";
    else if (!strcasecmp(oob_mode, "tcp")) oob_mode = "tcp";
    else if (!strcasecmp(oob_mode, "ras_tcp")) oob_mode = "ras_tcp";
    else { fprintf(stderr, "UMC_OOB_MODE must be ra_socket, tcp or ras_tcp, got %s\n", oob_mode); return 2; }
    {
        char *end = NULL;
        errno = 0;
        const long port = strtol(argv[3], &end, 10);
        if (errno != 0 || !end || *end != '\0' || port < 1 || port > 65535) {
            fprintf(stderr, "PORT must be 1..65535 decimal, got '%s'\n", argv[3]);
            return 2;
        }
        ctrl_port = (unsigned int)port;
        if (!strcmp(argv[2], "::") || !strcasecmp(argv[2], "any") || !strcmp(argv[2], "*")) {
            /* Production-parity wildcard bind (kv_hash_staged_server's
             * --bind ::): the server does not name an address at all; the
             * client picks whichever of this host's addresses is routable
             * for it. Only meaningful for the TCP-based control planes. */
            g_bind_any = 1;
        } else if (inet_pton(AF_INET, argv[2], &bind_ip.v4) == 1) {
            ctrl_family = AF_INET;
        } else if (inet_pton(AF_INET6, argv[2], &bind_ip.v6) == 1) {
            ctrl_family = AF_INET6;
            /* rdev carries the address for the device-side stack; family stays
             * the address's own family. The device namespace owns this IP. */
        } else {
            fprintf(stderr, "BIND_IP must be ::/any/*, the server's plain IPv4 or its EID text, got '%s'\n", argv[2]);
            return 2;
        }
    }
    if (!strcmp(oob_mode, "ra_socket")) {
        if (g_bind_any) {
            fprintf(stderr, "BIND_IP ::/any/* needs a TCP control plane "
                    "(UMC_OOB_MODE=ras_tcp or tcp); ra_socket requires the "
                    "server's real EID as the rdev local_ip\n");
            return 2;
        }
        if (!ra_setup(argv[1], ctrl_family, &bind_ip)) return 2;
    } else {
        if (!strcmp(oob_mode, "ras_tcp")) g_ras_wire = 1;
        if (!tcp_setup(&bind_ip)) return 2;
    }
    tlog("server up: device=%s bind=%s port=%s oob=%s transport=%s jetty=%u "
         "host_bytes=%zu endpoint=%s UMC_OOB_MODE=%s UMC_JETTY_TP=%s",
         argv[1], g_bind_any ? "(wildcard)" : argv[2], argv[3], oob_mode,
         rtp ? "UB_RTP" : "UB_CTP", jetty->jetty_id.id, cap, argv[4],
         getenv("UMC_OOB_MODE") ? getenv("UMC_OOB_MODE") : "(unset)",
         getenv("UMC_JETTY_TP") ? getenv("UMC_JETTY_TP") : "(unset)");
    printf("READY host_bytes=%zu endpoint=%s mem_key_bytes=%u jetty=%u transport=%s oob=%s\n",
           cap, argv[4], exported_size, jetty->jetty_id.id, rtp ? "UB_RTP" : "UB_CTP", oob_mode);
    if (!ctrl_ready()) return 2;
    /* UB-G multi-connection control plane (TCP/ras_tcp): accept clients as
     * they arrive; every connection gets its own EID/TP state. ra_socket
     * keeps the legacy single-connection loop below. The command ladder is
     * shared: serve_line() targets whichever connection is g_cur. */
    if (g_tcp_listen >= 0) {
        for (;;) {
            fd_set rfds;
            FD_ZERO(&rfds);
            FD_SET(g_tcp_listen, &rfds);
            int max = g_tcp_listen;
            for (int i = 0; i < CTRL_MAX_CONNS; ++i) {
                if (g_conns[i].fd < 0) continue;
                FD_SET(g_conns[i].fd, &rfds);
                if (g_conns[i].fd > max) max = g_conns[i].fd;
            }
            struct timeval tv = {.tv_sec = 1};
            const int ready = select(max + 1, &rfds, NULL, NULL, &tv);
            if (ready < 0) { if (errno == EINTR) continue; perror("select"); return 2; }
            if (g_shutdown) { tlog("shutdown signal received, exiting gracefully"); goto teardown; }
            /* idle reaper: the 1 s select tick gives us a cheap periodic
             * sweep. Connections that consumed the wire frame but never
             * delivered a command line are client-abandoned; rs keeps the
             * TCP half-open on its side, so nothing else would free them. */
            {
                const time_t now = time(NULL);
                for (int i = 0; i < CTRL_MAX_CONNS; ++i) {
                    ctrl_conn *c = &g_conns[i];
                    if (c->fd < 0 || c->got_line) continue;
                    if (difftime(now, c->opened) > CTRL_CMD_GRACE) {
                        tlog("reaping idle control connection %d "
                             "(no command within %.0fs)", c->fd, CTRL_CMD_GRACE);
                        conn_drop(c);
                    }
                }
            }
            if (FD_ISSET(g_tcp_listen, &rfds)) {
                const int conn = accept(g_tcp_listen, NULL, NULL);
                if (conn < 0) { tlog("accept failed: %s", strerror(errno)); continue; }
                {
                    struct sockaddr_storage ss;
                    socklen_t sl = sizeof ss;
                    char peer[INET6_ADDRSTRLEN + 16] = "?";
                    if (getpeername(conn, (struct sockaddr *)&ss, &sl) == 0) {
                        char addr[INET6_ADDRSTRLEN] = {0};
                        const void *src = ss.ss_family == AF_INET6
                            ? (const void *)&((struct sockaddr_in6 *)&ss)->sin6_addr
                            : (const void *)&((struct sockaddr_in *)&ss)->sin_addr;
                        if (inet_ntop(ss.ss_family, src, addr, sizeof addr))
                            snprintf(peer, sizeof peer, "%s%s:%u",
                                     ss.ss_family == AF_INET6 ? "[" : "", addr,
                                     ss.ss_family == AF_INET6
                                         ? ntohs(((struct sockaddr_in6 *)&ss)->sin6_port)
                                         : ntohs(((struct sockaddr_in *)&ss)->sin_port));
                    }
                    tlog("accept fd=%d peer=%s (raw mode: %s)",
                         conn, peer, g_ras_wire ? "ras_tcp" : "plain/tcp");
                }
                struct timeval io = {.tv_sec = (time_t)CTRL_IO_TIMEOUT};
                setsockopt(conn, SOL_SOCKET, SO_RCVTIMEO, &io, sizeof io);
                setsockopt(conn, SOL_SOCKET, SO_SNDTIMEO, &io, sizeof io);
                const int one = 1;
                setsockopt(conn, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
                if (g_ras_wire) {
                    if (!ras_tcp_consume_frame(conn)) { close(conn); continue; }
                } else if (!tcp_maybe_consume_frame(conn)) {
                    close(conn); continue;
                }
                ctrl_conn *c = conn_slot_new(conn);
                if (!c) {
                    /* CTRL_MAX_CONNS is far above the 16 NPUs one A5 host
                     * brings, so this is a misconfigured peer, not scale. */
                    fprintf(stderr, "WARNING: control connection refused (max %d)\n", CTRL_MAX_CONNS);
                    const char *busy = "ERROR server busy\n";
                    if (write(conn, busy, strlen(busy)) < 0) { /* best effort */ }
                    close(conn);
                    continue;
                }
                tlog("control connection %d open", conn);
            }
            for (int i = 0; i < CTRL_MAX_CONNS; ++i) {
                ctrl_conn *c = &g_conns[i];
                if (c->fd < 0 || !FD_ISSET(c->fd, &rfds)) continue;
                ssize_t got;
                while ((got = read(c->fd, c->in + c->len, sizeof c->in - c->len - 1)) > 0) {
                    c->len += (size_t)got;
                    c->in[c->len] = '\0';
                    size_t start = 0;
                    for (size_t j = 0; j <= c->len; ++j) {
                        if (c->in[j] != '\n') continue;
                        c->in[j] = '\0';
                        g_cur = c;
                        c->got_line = 1;    /* live client: exempt from reaper */
                        if (!serve_line(c, c->in + start, ctx, jetty, rtp, argv[4], buf, cap)) {
                            /* QUIT: this connection is finished. */
                            conn_drop(c);
                            goto next_round;
                        }
                        start = j + 1;
                    }
                    if (start) { memmove(c->in, c->in + start, c->len - start + 1); c->len -= start; }
                    if (c->len + 1 >= sizeof c->in) {
                        fprintf(stderr, "control connection %d: overlong line, dropping\n", c->fd);
                        conn_drop(c);
                        goto next_round;
                    }
                    break;  /* drained: wait for the next select round */
                }
                if (got == 0 || (got < 0 && errno != EAGAIN && errno != EINTR)) {
                    tlog("control connection %d closed (%s)", c->fd,
                         got == 0 ? "peer EOF" : strerror(errno));
                    conn_drop(c);
                }
next_round: ;
            }
        }
        /* unreachable: the loop above only exits through return 2 (select
         * hard error) or main teardown after a fatal error elsewhere. */
    }
    /* ---- ra_socket: the legacy single-connection loop ---- */
    g_cur = &g_conns[0];
    for (;;) {
        if (g_shutdown) { tlog("shutdown signal received, exiting gracefully"); break; }
        char line[512];
        if (ctrl_recv_line(line, sizeof line) != 0) break;
        if (!serve_line(&g_conns[0], line, ctx, jetty, rtp, argv[4], buf, cap)) break;
    }
    conn_drop(&g_conns[0]);
teardown:
    for (int i = 0; i < CTRL_MAX_CONNS; ++i)
        if (g_conns[i].fd >= 0 || g_conns[i].peer || g_conns[i].eid_known)
            conn_drop(&g_conns[i]);
    ctrl_close();
    /* Change 8, process-level perftest recipe (destroy_duplex_ctx order):
     * put the jetty into ERROR, then wait (bounded) for the send side's
     * flush-done CQE before any delete. After this point the firmware
     * flushes remaining WRs as CQEs instead of firing the
     * TP_UNEXPECTED_OPCODE path that escalates to a whole-card ELR.
     * A modify failure never skips the drain: the JFC may already hold
     * the flush CQE. */
    {
        urma_jetty_attr_t attr = {.mask = JETTY_STATE, .state = URMA_JETTY_STATE_ERROR};
        if (urma_modify_jetty(jetty, &attr) != 0)
            tlog("teardown: modify_jetty->ERROR failed, draining best-effort");
        if (drain_jfc(cq, 1))
            tlog("teardown: flush-done CQE received, TP quiesced");
        else
            tlog("teardown: no URMA_CR_WR_FLUSH_ERR_DONE seen within 1s, "
                 "drained best-effort");
    }
    /* Residual-import sweep (2026-12-07; sole unimport site since the
     * 2026-12-08 P0 verdict): the live path never unimports — every
     * retired handle (cooperative TEARDOWN/QUIT, re-IMPORT swap, crashed
     * client in conn_drop) lands in g_residual_imports, and an actively
     * serving connection may still hold one in its slot. Now — after
     * modify→ERROR flushed everything and the jetty is dying anyway —
     * unimporting them is the provably safe point, the only place
     * perftest's recipe semantics hold. Table overflow and any failure
     * here stay driver-resident until urma_delete_context reclaims them;
     * that residue is bounded (TP reuse, 4 entries per key). */
    for (int i = 0; i < g_residual_import_cnt; ++i) {
        tlog("teardown: sweeping residual import %d/%d", i + 1, g_residual_import_cnt);
        if (urma_unimport_jetty(g_residual_imports[i]) != 0)
            fprintf(stderr, "WARNING: residual unimport failed on entry %d\n", i);
    }
    for (int i = 0; i < CTRL_MAX_CONNS; ++i) {
        if (g_conns[i].peer != NULL) {
            tlog("teardown: sweeping residual import on slot %d", i);
            if (urma_unimport_jetty(g_conns[i].peer) != 0)
                fprintf(stderr, "WARNING: residual unimport failed on slot %d\n", i);
            g_conns[i].peer = NULL;
        }
    }
    /* Best-effort final teardown (2026-12-09): a CHECK here exit(2)s and
     * skips every later step — one failing unregister_seg used to take
     * delete_jetty/jfr/jfc, delete_context and urma_uninit down with it,
     * exactly the mid-way bail-out that strands driver-side TP/ctx state
     * (server-side analogue of the client HCCP ctx burn, see
     * DEV_NOTES_20261208_NIGHT.md §4.6/§4.6.1). Log each failure, unwind. */
    if (urma_unregister_seg(mr) != 0)
        tlog("teardown: unregister_seg failed, continuing");
    free(buf);
    if (urma_delete_jetty(jetty) != 0)
        tlog("teardown: delete_jetty failed, continuing");
    if (urma_delete_jfr(rq) != 0)
        tlog("teardown: delete_jfr failed, continuing");
    if (urma_delete_jfc(cq) != 0)
        tlog("teardown: delete_jfc failed, continuing");
    if (urma_delete_context(ctx) != 0)
        tlog("teardown: delete_context failed, continuing");
    if (urma_uninit() != 0)
        tlog("teardown: urma_uninit failed, continuing");
    return 0;
}

/* The full data-plane descriptor answer, built from the exporter's setup
 * snapshots (g_qp_key / g_mem_key are captured at registration, before the
 * seg context is released). tp_handle is per-connection: 0 for CTP and for
 * connections that never announced an EID. */
static void send_desc(unsigned long long tp_handle, urma_jetty_t *jetty,
                      unsigned char *buf, size_t cap) {
    char key_hex[2 * 128 + 1] = {0}, qp_hex[2 * 64 + 1] = {0},
         eid_hex[2 * 16 + 1] = {0};
    static const char digits[] = "0123456789abcdef";
    /* B-stack contract: the DESC wire carries exactly the exported
     * urma_seg_t (g_mem_key_size bytes, 48B today) — the native client
     * (endpoint.hpp parse_desc_line) derives mem_key.size from this length
     * and verifies it equals sizeof(urma_seg_t). Printing the zero-padded
     * full 128B array (an earlier A-stack/umc compatibility attempt) breaks
     * that check; the umc static-config parser must instead learn to accept
     * the real exported size. */
    for (uint32_t i = 0; i < g_mem_key_size; ++i) {
        key_hex[2 * i] = digits[g_mem_key[i] >> 4];
        key_hex[2 * i + 1] = digits[g_mem_key[i] & 15];
    }
    for (int i = 0; i < 64; ++i) {
        qp_hex[2 * i] = digits[g_qp_key[i] >> 4];
        qp_hex[2 * i + 1] = digits[g_qp_key[i] & 15];
    }
    for (int i = 0; i < 16; ++i) {
        eid_hex[2 * i] = digits[jetty->jetty_id.eid.raw[i] >> 4];
        eid_hex[2 * i + 1] = digits[jetty->jetty_id.eid.raw[i] & 15];
    }
    ctrl_sendf("DESC %s %u %s %s %" PRIu64 " %zu %llu\n",
               eid_hex, jetty->jetty_id.id, qp_hex, key_hex,
               (uint64_t)(uintptr_t)buf, cap, tp_handle);
}

/* ---- peer_detach: cooperative per-lifetime release -----------------------
 * DUAL-PATH (2026-12-08, user directive): one deployment needs ≥4 TPs per
 * connection for throughput and the EID-pair quota is exactly 4 — one use
 * consumes the whole budget, so TP recycling or reuse is a hard requirement,
 * and which mechanism the driver actually honors is NOT machine-adjudicated
 * yet. Both paths therefore live in the code, selected by UMC_DETACH_POLICY:
 *
 *   reuse (default): the live process NEVER unimports — the handle retires
 *     to g_residual_imports (unimport runs once, at process teardown, after
 *     the ERROR-flush), and the TP cache is KEPT so a re-announce of the
 *     same EID reuses the live TP handle (every get_tp_list query allocates
 *     a fresh TP; hcomm TpManager / perftest --tp_reuse semantics). Basis:
 *     the 2026-12-08 P0 verdict (4/4 devices, deterministic, zero-IO repro)
 *     — a live unimport kills same-process urma_get_tp_list for that EID,
 *     ret=-1 forever, restart-only healing. If the cached handle ever goes
 *     stale, the import fails, the handler evicts just the cache entry, and
 *     the re-query self-heals BECAUSE the enumeration was never poisoned.
 *
 *   unimport: the 2026-12-07/1c84b97 behavior — TEARDOWN unimports after the
 *     silence declaration and invalidates the TP cache. Basis: IF the driver
 *     releases TP quota on unimport, per-connection recycling is the only
 *     arithmetic that supports multi-TP throughput with reconnects; keep
 *     this path for exactly that adjudication (run teardown_smoke --rounds 3
 *     with urma_admin show tp monitoring). Known cost on the adjudicated
 *     machines: same-process get_tp_list dies after it — that is the signal
 *     to switch back, not a regression.
 *
 * TD_ACK semantics follow the path: reuse = silence acked + connection-
 * scoped release + server objects resident for EID reuse (the retired
 * import is passive — server WRs toward the peer exist only inside an
 * active round, never after TEARDOWN, so destroying after the ack stays
 * safe); unimport = import actually removed (client may destroy). In both
 * paths the client destroys only AFTER the ack. */
static int g_detach_unimport = -1;  /* -1 = env not read yet */
static int detach_policy_is_unimport(void) {
    if (g_detach_unimport < 0) {
        const char *env = getenv("UMC_DETACH_POLICY");
        g_detach_unimport = (env && strcmp(env, "unimport") == 0) ? 1 : 0;
        if (env && *env && strcmp(env, "reuse") != 0 && !g_detach_unimport)
            fprintf(stderr, "UMC_DETACH_POLICY=%s unknown (want reuse|unimport); "
                            "using reuse\n", env);
    }
    return g_detach_unimport;
}

static int peer_detach(ctrl_conn *c)
{
    if (c->peer == NULL) return 0;
    /* Non-blocking CQE harvest (P3): the shared jetty is never put into
     * ERROR here (it serves later connections), so a FLUSH_ERR_DONE wait
     * would only burn its idle budget; the RM-ACK contract already proved
     * the fabric quiet. */
    drain_jfc(g_drain_jfc, 0);
    if (detach_policy_is_unimport()) {
        tp_cache_invalidate();
        if (urma_unimport_jetty(c->peer) != 0) {
            /* TD_ACK is a cross-process promise: acking after a FAILED
             * unimport would authorize the client to destroy its TP pair
             * while our import still points at it. Report failure, KEEP
             * the handle (the process-teardown sweep retries it), and let
             * the caller answer ERR so the client falls into its existing
             * not-acked path: skip the destroy, leak both sides. */
            fprintf(stderr, "WARNING: peer unimport failed at detach (stale TP)\n");
            return -1;
        }
        c->peer = NULL;
        for (size_t i = 0; i < sizeof g_eid_registry / sizeof g_eid_registry[0]; ++i)
            if (g_eid_registry[i].valid && g_eid_registry[i].owner == c)
                g_eid_registry[i].valid = 0;
        c->tp_handle = 0;
        c->eid_known = 0;
        tlog("conn %d peer detached (unimport policy): import removed, "
             "TP cache invalidated", c->fd);
        return 0;
    }
    residual_track(c->peer);   /* reuse policy: never unimport in a live process */
    c->peer = NULL;
    /* Connection-scoped protocol reset so the next attach walks the full
     * NDESC/IMPORT path; the TP cache above deliberately survives it. */
    for (size_t i = 0; i < sizeof g_eid_registry / sizeof g_eid_registry[0]; ++i)
        if (g_eid_registry[i].valid && g_eid_registry[i].owner == c)
            g_eid_registry[i].valid = 0;
    c->tp_handle = 0;
    c->eid_known = 0;
    tlog("conn %d peer released (reuse policy): import retired to residual, "
         "TP cache kept", c->fd);
    return 0;
}

/* Per-connection command ladder. Returns 0 when this connection is finished
 * (QUIT); 1 to keep serving it. Replies go to g_cur (the caller sets it
 * before each line), which is how the multi-connection TCP loop and the
 * legacy ra_socket loop share this code. Per-connection state (announced
 * EID, TP handle, experimental IMPORT target) lives in c; the endpoint file
 * append keeps using the first announced EID for UB-C file-copy
 * deployments. */
static int serve_line(ctrl_conn *c, char *line, urma_context_t *ctx,
                      urma_jetty_t *jetty, int rtp, const char *endpoint_path,
                      unsigned char *buf, size_t cap) {
    unsigned n, seed; char op[16];
    {
        const char *sp = strchr(line, ' ');
        tlog("conn %d <- %.*s", c->fd,
             sp ? (int)(sp - line) : (int)strlen(line), line);
    }
    if (!strncmp(line, "CRC", 3)) {
        /* Verification only; never used to move KV payload. Shares
         * crc32_buf with the snapshot page checksums — one polynomial,
         * one implementation. */
        atomic_thread_fence(memory_order_seq_cst);
        ctrl_sendf("CRC %08x\n", crc32_buf(buf, cap));
        return 1;
    }
    if (!strncmp(line, "TEARDOWN", 8) && (line[8] == '\0' || line[8] == '\n')) {
        /* Cooperative per-lifetime detach (2026-12-07 teardown-chain fix).
         * The e2e driver sends this — after its local quiesce — once per
         * storage lifetime (packed/unpacked/P-reupload rounds share ONE
         * control channel). TD_ACK is the ordering guarantee the client
         * waits for before destroying its TP pair; destroying before the
         * ack recreates the crash chain from the other side. A client
         * that never sends this and just drops the connection leaves the
         * import resident (bounded leak, swept at process teardown) —
         * conn_drop never unimports. Protocol gate (review P1): only a
         * connection that announced HELLO 1 may declare silence — a
         * stray TEARDOWN from a half-upgraded client is an unknown
         * ordering, refuse it and let the teardown sweep own the import. */
        if (!c->coop) { ctrl_sendf("ERR NOTNEG\n"); return 1; }
        /* reuse policy: TD_ACK = silence acked + connection-scoped release
         * + server objects resident for EID reuse (the residual path cannot
         * fail, only leak — the designed degradation). unimport policy:
         * TD_ACK = import really removed; a failed unimport answers ERR
         * DETACH instead so the client's existing not-acked path (skip the
         * destroy, leak to process exit) takes over — never a false ack.
         * Client destroys its TP pair only AFTER the ack in both paths. */
        if (peer_detach(c) == 0) ctrl_sendf("TD_ACK\n");
        else ctrl_sendf("ERR DETACH\n");
        return 1;
    }
    if (!strncmp(line, "QUIT", 4)) {
        /* QUIT detach is gated on the connection's HELLO negotiation
         * (review P1, 2026-12-07): an OLD client's QUIT arrives AFTER it
         * destroyed its TP pair — legacy order is close() then QUIT — so
         * unimporting on that QUIT would do exactly what the fix exists
         * to forbid (unimport toward a dead TP), turning the occasional
         * race into a guaranteed one. A negotiated (coop) client's QUIT
         * still runs the detach defensively: quiesced-then-QUIT is the
         * well-behaved flow, and replying OK after the detach means the
         * OK itself implies "server import gone". New clients normally
         * arrive here with c->peer already NULL (their last lifetime
         * ended with TEARDOWN). Legacy (or unannounced) connections get
         * plain OK and their import goes through the process-teardown
         * sweep — same bounded-leak policy as conn_drop. */
        if (c->coop && peer_detach(c) != 0)
            tlog("conn %d QUIT detach failed; residual kept for teardown sweep", c->fd);
        ctrl_sendf("OK\n");
        return 0;
    }
    if (!strncmp(line, "HELLO", 5) && line[5] == ' ') {
        /* Protocol version negotiation (review P1, 2026-12-07). A client
         * that opens with HELLO 1 promises the cooperative-teardown
         * order: quiesce locally (RM-ACK proof) before TEARDOWN, and
         * never destroys its TP pair before TD_ACK/OK. That is the only
         * signal the server can ever have — the old client's QUIT
         * arrives after its TP pair is already dead, and nothing in the
         * wire traffic distinguishes them at QUIT time. Only the client
         * can vouch for its own ordering, so the pledge must come from
         * the client, up front. Version 1 is the only protocol; a
         * higher one from a future client degrades to legacy behavior
         * (no detach on QUIT, TEARDOWN refused) — leak, not crash. */
        unsigned ver = (unsigned)strtoul(line + 5, NULL, 10);
        if (ver != 1) {
            ctrl_sendf("ERR VER %u\n", ver);
            return 1;
        }
        c->coop = 1;
        ctrl_sendf("OK 1\n");
        return 1;
    }
    if (!strncmp(line, "TRANSPORT", 9) && (line[9] == '\0' || line[9] == '\n')) {
        /* Wire-side transport query (ras_tcp native clients): the endpoint
         * file is only written on the server host, so a client that boots
         * from a static config asks the live server which transport-point
         * type this exporter runs. The answer drives UMC_JETTY_TP-equivalent
         * selection client-side; a client that instead read the endpoint
         * file gets it from the transport: field, same string. */
        ctrl_sendf("TRANSPORT %s\n", rtp ? "rtp" : "ctp");
        return 1;
    }
    if (!strncmp(line, "NDESC", 5) && line[5] == ' ') {
        /* Native two-phase bootstrap: the client has already created its
         * local jetty (so the TP toward it exists in the kernel), announces
         * its EID inline, and asks for the full descriptor. The TP handle is
         * cached per EID pair: a re-announce of the same EID reuses it, never
         * re-querying (every RM+RTP query allocates a fresh TP and the EID
         * pair caps at 4 — perftest --tp_reuse / hcomm TpManager semantics). */
        char eid[64];
        urma_eid_t announced;
        if (sscanf(line + 6, "%63s", eid) != 1 || urma_str_to_eid(eid, &announced) != 0) {
            ctrl_sendf("ERROR invalid NDESC\n");
            return 1;
        }
        c->peer_eid = announced;
        c->eid_known = 1;
        if (rtp) {
            c->tp_handle = lookup_tp(ctx, jetty, &announced);
            if (c->tp_handle == 0) {
                ctrl_sendf("ERROR tp query failed\n");
                return 1;
            }
            tlog("peer EID %s announced (conn %d): tp=%llu",
                 eid, c->fd, (unsigned long long)c->tp_handle);
        } else {
            tlog("peer EID %s announced (conn %d): CTP export", eid, c->fd);
        }
        /* Register/refresh: same EID from a new connection is a P->D
         * instance swap — the previous owner's registry entry is dropped
         * so a later announce re-queries rather than answering stale. */
        for (size_t i = 0; i < sizeof g_eid_registry / sizeof g_eid_registry[0]; ++i) {
            if (!g_eid_registry[i].valid) continue;
            if (memcmp(&g_eid_registry[i].eid, &announced, sizeof announced) == 0 &&
                g_eid_registry[i].owner != c) {
                fprintf(stderr, "EID %s re-announced on a new connection: "
                        "P->D instance swap, refreshing TP state\n", eid);
                g_eid_registry[i].valid = 0;
            }
        }
        for (size_t i = 0; i < sizeof g_eid_registry / sizeof g_eid_registry[0]; ++i) {
            if (!g_eid_registry[i].valid) {
                g_eid_registry[i].eid = announced;
                g_eid_registry[i].owner = c;
                g_eid_registry[i].valid = 1;
                break;
            }
        }
        /* Legacy file-copy compatibility: the first announced EID still
         * completes the endpoint file for UB-C deployments. */
        if (!peer_eid_known) {
            g_peer_eid = announced;
            peer_eid_known = 1;
            if (peer_tp_handle_pending) {
                append_peer_tp(endpoint_path, ctx, jetty, &g_peer_eid);
                peer_tp_handle_pending = 0;
            }
        }
        send_desc(rtp && c->eid_known ? c->tp_handle : 0, jetty, buf, cap);
        return 1;
    }
    if (!strncmp(line, "DESC", 4) && (line[4] == '\0' || line[4] == '\n' ||
                                      (line[4] == ' ' && line[5] == '\0'))) {
        /* Everything the client's data plane needs, straight from this
         * server's memory over the live control connection: EID, jetty
         * id, qp key, mem key, remote addr/size, and (RTP) the peer
         * transport-point handle. The endpoint file is only a snapshot
         * for humans; the wire answer is the source of truth. */
        if (rtp && !c->eid_known && peer_eid_known) {
            /* Legacy one-phase DESC: fall back to the global peer for the
             * single-client file-copy deployments this command served. */
            c->peer_eid = g_peer_eid;
            c->eid_known = 1;
            c->tp_handle = lookup_tp(ctx, jetty, &g_peer_eid);
        }
        send_desc(rtp && c->eid_known ? c->tp_handle : 0, jetty, buf, cap);
        return 1;
    }
    if (!strncmp(line, "EID ", 4)) {
        /* Client self-announcement: the server learns its peer lazily,
         * exactly like the reference server's onPeerConnect callback.
         * Completing a pending RTP export needs no pre-configuration.
         * The announcement is per-connection: a second client on another
         * EID gets its own TP answer, never the first client's. */
        char eid[64];
        urma_eid_t announced;
        if (sscanf(line + 4, "%63s", eid) != 1 || urma_str_to_eid(eid, &announced) != 0) {
            ctrl_sendf("ERROR invalid EID\n");
            return 1;
        }
        c->peer_eid = announced;
        c->eid_known = 1;
        if (rtp) {
            c->tp_handle = lookup_tp(ctx, jetty, &announced);
            if (c->tp_handle == 0) { ctrl_sendf("ERROR tp query failed\n"); return 1; }
        }
        tlog("peer EID announced by client (conn %d): %s tp=%llu",
             c->fd, eid, (unsigned long long)c->tp_handle);
        if (!peer_eid_known) {
            g_peer_eid = announced;
            peer_eid_known = 1;
        } else if (memcmp(&g_peer_eid, &announced, sizeof g_peer_eid) != 0) {
            fprintf(stderr, "NOTE: concurrent client EID %s (first was the "
                    "file/export peer); per-connection TP is used for it\n", eid);
        }
        if (peer_tp_handle_pending && peer_eid_known) {
            append_peer_tp(endpoint_path, ctx, jetty, &g_peer_eid);
            peer_tp_handle_pending = 0;
        }
        ctrl_sendf("OK\n");
        return 1;
    }
    if (!strncmp(line, "TP ", 3)) {
        /* OOB phase 2: publish this server's RTP transport-point handle
         * towards the client EID. The client passes it as peer_tp_handle
         * for its extended import. CTP deployments never issue this. */
        char eid[64];
        urma_eid_t peer_eid;
        if (sscanf(line + 3, "%63s", eid) != 1 || urma_str_to_eid(eid, &peer_eid) != 0) {
            ctrl_sendf("ERROR invalid TP\n");
            return 1;
        }
        if (!rtp) { ctrl_sendf("ERROR TP requires UMC_JETTY_TP=rtp\n"); return 1; }
        const uint64_t handle = lookup_tp(ctx, jetty, &peer_eid);
        if (handle == 0) { ctrl_sendf("ERROR tp query failed\n"); return 1; }
        ctrl_sendf("TP_OK %llu\n", (unsigned long long)handle);
        return 1;
    }
    if (!strncmp(line, "IMPORT ", 7)) {
        char eid[64]; unsigned uasid, id, token; unsigned long long client_tp = 0;
        urma_rjetty_t remote = {.trans_mode = URMA_TM_RM, .type = URMA_JETTY,
                                .tp_type = rtp ? URMA_RTP : URMA_CTP};
        /* OOB phase 1: the client supplies its transport-point handle for
         * the extended RTP import. Both ends use a fixed zero PSN so the
         * published and imported values cannot diverge. */
        const int fields = sscanf(line + 7, "%63s %u %u %u %llu", eid, &uasid, &id, &token, &client_tp);
        if (fields < 4 || (rtp && (fields != 5 || client_tp == 0)) ||
            urma_str_to_eid(eid, &remote.jetty_id.eid) != 0) {
            ctrl_sendf("ERROR invalid IMPORT\n");
            return 1;
        }
        if (c->peer != NULL) {
            /* Same-connection re-attach: the e2e driver runs several
             * NativeUrmaStorage lifetimes over ONE control channel
             * (packed/unpacked rounds, the P-phase image re-upload). Each
             * attach destroys the previous client jetty (aiv_destroy)
             * before this IMPORT arrives, so the old import is a stale TP
             * toward a dead jetty. Swap semantics, matching the EID
             * registry's P->D instance refresh: retire the stale import
             * (reuse policy: residual table, TP cache kept — a re-announce
             * reuses the live TP, and each get_tp_list query would allocate
             * a fresh TP against the pair's 4 cap; unimport policy: the
             * 1c84b97 behavior, invalidate the cache). Without this swap,
             * the second attach's IMPORT hits the one-import-per-connection
             * guard and the driver dies at handshake. */
            tlog("conn %d re-IMPORT: retiring previous peer import", c->fd);
            drain_jfc(g_drain_jfc, 0);
            if (detach_policy_is_unimport()) {
                if (urma_unimport_jetty(c->peer) != 0)
                    fprintf(stderr, "WARNING: previous peer unimport failed (stale TP)\n");
                tp_cache_invalidate();
            } else {
                residual_track(c->peer);
            }
            c->peer = NULL;
        }
        remote.jetty_id.uasid = uasid; remote.jetty_id.id = id;
        urma_token_t tok = {.token = token};
        if (rtp) {
            urma_import_jetty_ex_cfg_t ex = {0};
            ex.tp_handle = lookup_tp(ctx, jetty, &remote.jetty_id.eid);
            if (ex.tp_handle == 0) { ctrl_sendf("ERROR tp query failed\n"); return 1; }
            ex.peer_tp_handle = client_tp;
            ex.tag = 0;
            ex.tp_attr.tx_psn = 0;
            ex.tp_attr.rx_psn = 0;
            c->peer = urma_import_jetty_ex(ctx, &remote, &tok, &ex);
            /* A failed import can leave the driver holding a freed TP: the
             * cached handle is dangling, so evict it (hcomm TpManager
             * semantics — never reuse a handle across a failed import). */
            if (c->peer == NULL) tp_cache_invalidate();
        } else {
            c->peer = urma_import_jetty(ctx, &remote, &tok);
        }
        /* The confirmation echoes the client's tp back: the client matches
         * it against what it sent, so a corrupted or mismatched import is
         * caught at handshake time instead of stalling the data plane. */
        if (c->peer == NULL)
            ctrl_sendf("ERROR peer import failed\n");
        else if (rtp)
            ctrl_sendf("OK %llu\n", (unsigned long long)client_tp);
        else
            ctrl_sendf("OK\n");
        return 1;
    }
    if (!strncmp(line, "SNAPSHOT", 8) && (line[8] == '\0' || line[8] == '\n')) {
        /* P-phase image capture: the e2e driver calls this after the P
         * phase's writes (upload_snapshot/PUT) and before QUIT. Only dirty
         * 4 KiB pages (bytes != untouched 0xa5 baseline) are stored; disk
         * space is verified before the first byte is written. The reply
         * carries the dirty-page count (single fingerprint scan inside
         * save_snapshot — the handler never re-scans) so the client can
         * assert P actually wrote something before declaring the phase
         * done. */
        uint32_t dirty = 0;
        if (save_snapshot(buf, cap, endpoint_path, &dirty) != 0) {
            ctrl_sendf("ERROR snapshot failed (disk space or write; see server log)\n");
            return 1;
        }
        ctrl_sendf("OK %u\n", dirty);
        return 1;
    }
    if (!strncmp(line, "RESTORE", 7) && (line[7] == '\0' || line[7] == '\n')) {
        /* D-round state carry: a fresh server process applies the P-phase
         * image into its buffer before any client attaches, then D-only
         * rounds gather/GET against the restored image. Missing or
         * mismatched snapshot is an explicit error — never silently blank. */
        if (load_snapshot(buf, cap, endpoint_path) != 0) {
            ctrl_sendf("ERROR restore failed (missing/corrupt/mismatch; see server log)\n");
            return 1;
        }
        atomic_thread_fence(memory_order_seq_cst);
        ctrl_sendf("OK\n");
        return 1;
    }
    if (sscanf(line, "%15s %u %u", op, &n, &seed) != 3 || n < 1 || n > MAX_IO) {
        ctrl_sendf("ERROR invalid command\n");
        return 1;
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
    return 1;
}
