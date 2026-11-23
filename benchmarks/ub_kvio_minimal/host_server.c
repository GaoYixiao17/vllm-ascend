/* Host memory exporter for the NPU GetPutBatch single-sided smoke test.
 * CPU handles setup and verification only; it never posts a READ/WRITE WR.
 */
#include <urma_api.h>
#include <arpa/inet.h>
#include <assert.h>
#include <errno.h>
#include <inttypes.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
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
 * the client EID. The fabric EIDs are IPv6-shaped containers carrying
 * IPv4-mapped addresses (the switches route IPv4 only), so urma_str_to_eid
 * accepts plain IPv4 text, ::ffff: mapped IPv6 text and full IPv6 text. */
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
    int fd = socket(AF_INET, SOCK_STREAM, 0); CHECK(fd >= 0);
    int one = 1; CHECK(setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one) == 0);
    /* BIND_IP is the server's plain IPv4 control address. inet_pton returns 0
     * without touching errno, so the old CHECK printed "<expr>: Success" via
     * perror and the exit(2) looked like an unexplained crash. EIDs are
     * IPv6-shaped containers of IPv4-mapped addresses: when BIND_IP carries
     * such text (::ffff:... or full v4-mapped IPv6), bind the embedded IPv4 —
     * a pasted EID then still selects the intended NIC. */
    struct sockaddr_in addr = {.sin_family = AF_INET};
    {
        char *end = NULL;
        errno = 0;
        const long port = strtol(argv[3], &end, 10);
        if (errno != 0 || !end || *end != '\0' || port < 1 || port > 65535) {
            fprintf(stderr, "PORT must be 1..65535 decimal, got '%s'\n", argv[3]);
            return 2;
        }
        addr.sin_port = htons((unsigned short)port);
        urma_eid_t eid;
        static const unsigned char v4_mapped[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
        if (inet_pton(AF_INET, argv[2], &addr.sin_addr) == 1) {
            /* plain dotted IPv4 */
        } else if (urma_str_to_eid(argv[2], &eid) == 0 &&
                   memcmp(eid.raw, v4_mapped, sizeof v4_mapped) == 0) {
            memcpy(&addr.sin_addr, eid.raw + 12, 4);
            fprintf(stderr, "BIND_IP '%s' taken as the v4-mapped %u.%u.%u.%u\n",
                    argv[2], eid.raw[12], eid.raw[13], eid.raw[14], eid.raw[15]);
        } else {
            fprintf(stderr, "BIND_IP must be the server's plain IPv4 control address "
                            "(dotted text, e.g. 192.168.0.214), got '%s'\n", argv[2]);
            return 2;
        }
    }
    CHECK(bind(fd, (void *)&addr, sizeof addr) == 0); CHECK(listen(fd, 1) == 0);
    printf("READY host_bytes=%zu endpoint=%s mem_key_bytes=%u jetty=%u transport=%s\n",
           cap, argv[4], exported_size, jetty->jetty_id.id, rtp ? "UB_RTP" : "UB_CTP");
    int conn = accept(fd, NULL, NULL); CHECK(conn >= 0); close(fd);
    struct timeval tv = {.tv_sec = 120};
    setsockopt(conn, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    FILE *control = fdopen(conn, "r+"); CHECK(control); setbuf(control, NULL);
    urma_target_jetty_t *peer = NULL;
    char line[128];
    while (fgets(line, sizeof line, control)) {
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
            fprintf(control, "CRC %08x\n", crc ^ 0xffffffffU);
            continue;
        }
        if (!strncmp(line, "QUIT", 4)) { fprintf(control, "OK\n"); break; }
        if (!strncmp(line, "TP ", 3)) {
            /* OOB phase 2: publish this server's RTP transport-point handle
             * towards the client EID. The client passes it as peer_tp_handle
             * for its extended import. CTP deployments never issue this. */
            char eid[64];
            urma_eid_t peer_eid;
            if (sscanf(line + 3, "%63s", eid) != 1 || urma_str_to_eid(eid, &peer_eid) != 0) {
                fprintf(control, "ERROR invalid TP\n"); continue;
            }
            if (!rtp) { fprintf(control, "ERROR TP requires UMC_JETTY_TP=rtp\n"); continue; }
            const uint64_t handle = lookup_tp(ctx, jetty, &peer_eid);
            fprintf(control, "TP_OK %llu\n", (unsigned long long)handle);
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
                fprintf(control, "ERROR invalid IMPORT\n"); continue;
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
            fprintf(control, peer ? "OK\n" : "ERROR peer import failed\n");
            continue;
        }
        if (sscanf(line, "%15s %u %u", op, &n, &seed) != 3 || n < 1 || n > MAX_IO) {
            fprintf(control, "ERROR invalid command\n"); continue;
        }
        if (!strcmp(op, "FILL") || !strcmp(op, "CLEAR")) {
            memset(buf, 0xa5, cap);
            if (!strcmp(op, "FILL")) for (unsigned j = 0; j < n; ++j)
                for (unsigned k = 0; k < WIDTH; ++k)
                    buf[(j + 1) * STRIDE + k] = pattern(j * WIDTH + k, seed);
            atomic_thread_fence(memory_order_seq_cst);
            fprintf(control, "OK\n");
        } else if (!strcmp(op, "VERIFY")) {
            atomic_thread_fence(memory_order_seq_cst);
            size_t bad = cap;
            for (size_t i = 0; i < cap; ++i) {
                size_t b = i / STRIDE, k = i % STRIDE;
                unsigned char want = b >= 1 && b <= n && k < WIDTH
                    ? pattern((b - 1) * WIDTH + k, seed) : 0xa5;
                if (buf[i] != want) { bad = i; break; }
            }
            if (bad == cap) fprintf(control, "OK\n");
            else fprintf(control, "ERROR mismatch offset=%zu got=%u\n", bad, buf[bad]);
        } else fprintf(control, "ERROR unknown command\n");
    }
    fclose(control);
    if (peer) CHECK(urma_unimport_jetty(peer) == 0);
    CHECK(urma_unregister_seg(mr) == 0); free(buf);
    CHECK(urma_delete_jetty(jetty) == 0); CHECK(urma_delete_jfr(rq) == 0);
    CHECK(urma_delete_jfc(cq) == 0); CHECK(urma_delete_context(ctx) == 0);
    CHECK(urma_uninit() == 0); return 0;
}
