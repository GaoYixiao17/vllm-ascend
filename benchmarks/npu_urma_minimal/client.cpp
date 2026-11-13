#include "client.hpp"
#include "kernel_params.hpp"
#include <acl/acl.h>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cstdio>
#include <chrono>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include <urma_types.h>
#include <runtime/kernel.h>
using namespace minimal_urma;
static void ck(int rc, const char* call) {
    std::printf("CLIENT_API %s rc=%d\n", call, rc);
    if (rc) throw std::runtime_error(call);
}
#define C(x) ck((x), #x)
static void require(bool v, const char* msg) { if (!v) throw std::runtime_error(msg); }
static unsigned char pattern(unsigned i, unsigned seed) {
    return (unsigned char)((i*73+(i>>8)*19+seed*31)^((i>>3)+seed));
}
static void unhex(const std::string& text, void* dst, unsigned bytes) {
    require(text.size() == bytes*2, "wrong endpoint hex length");
    auto p = static_cast<unsigned char*>(dst);
    for (unsigned i=0; i<bytes; ++i) {
        std::size_t used=0; auto n=std::stoul(text.substr(i*2,2),&used,16);
        require(used==2,"invalid endpoint hex"); p[i]=n;
    }
}
void verify_transport(void* ctx, void*& qp, const QpCreateInfo& local,
                      const CqInfoT& cq, const QpCreateAttr& qp_attrs, void* token_handle, const char* binary,
                      const char* endpoint_file, const char* server, unsigned port, unsigned seed_offset, unsigned batch_window, unsigned repeats, unsigned lanes) {
    require(seed_offset<=10000,"seed offset out of range");
    require(batch_window<=4096 && repeats>=1 && repeats<=1000,"batch arguments out of range");
    require(lanes>=1 && lanes<=64 && (lanes&(lanes-1))==0 && (batch_window || lanes==1),"AIV count must be power of two <=64 in batch mode");
    int32_t current_device=-1;
    int64_t vector_cores=0;
    C(aclrtGetDevice(&current_device));
    C(aclrtGetDeviceInfo(current_device,ACL_DEV_ATTR_VECTOR_CORE_NUM,&vector_cores));
    require(int64_t(lanes)<=vector_cores,"requested AIV count exceeds available vector cores");
    std::printf("DEVICE_LIMIT device=%d vector_cores=%lld requested_aivs=%u\n",current_device,(long long)vector_cores,lanes);
    const unsigned count=batch_window?4096:1;
    const size_t buffer_bytes=batch_window?size_t(count)*4096:4096;
    // Read only our Host exporter's deliberately restricted one-peer schema.
    std::ifstream file(endpoint_file); require(bool(file), "cannot open endpoint file");
    std::map<std::string,std::string> values; std::string line, section;
    while (std::getline(file,line)) {
        auto begin=line.find_first_not_of(" -\t"); if (begin==std::string::npos) continue;
        auto colon=line.find(':',begin); if (colon==std::string::npos) continue;
        auto key=line.substr(begin,colon-begin); auto val=line.substr(colon+1);
        auto v=val.find_first_not_of(" \t\r"); val=v==std::string::npos?"":val.substr(v);
        if (key=="qp_key" || key=="mem_key") section=key;
        if (key=="size" || key=="value") key=section+"."+key;
        values[key]=val;
    }
    QpImportInfoT remote{};
    remote.in.key.size=std::stoul(values.at("qp_key.size"));
    require(remote.in.key.size==32, "expected padded 32-byte UB QpKey");
    unhex(values.at("qp_key.value"),remote.in.key.value,64);
    remote.in.ub.mode=JETTY_IMPORT_MODE_NORMAL;
    remote.in.ub.type=TARGET_TYPE_JETTY;
    remote.in.ub.flag.bs.tokenPolicy=TOKEN_POLICY_NONE;
    remote.in.ub.tpType=1; // Installed native URMA_CTP value; no RTP fallback.
    MrImportInfoT mem{};
    mem.in.key.size=std::stoul(values.at("mem_key.size"));
    require(mem.in.key.size>0 && mem.in.key.size<=128,"invalid memory key size");
    unhex(values.at("mem_key.value"),mem.in.key.value,128);
    urma_seg_t exported{};
    require(mem.in.key.size==sizeof(exported), "URMA segment ABI mismatch");
    std::memcpy(&exported,mem.in.key.value,sizeof(exported));
    require(exported.attr.bs.token_policy==URMA_TOKEN_NONE,"only token-none Host export supported");
    mem.in.ub.flags.bs.access=MEM_SEG_ACCESS_READ|MEM_SEG_ACCESS_WRITE;
    uint64_t remote_va=std::stoull(values.at("remote_addr"));
    require(remote_va==exported.ubva.va,"remote VA differs from registered segment");
    require(std::stoull(values.at("remote_size"))>=uint64_t(count+1)*4096,"remote segment too small");
    require(local.ub.dbTokenId==0 && local.ub.wqebbSize==64 && cq.out.cqeSize==64,
            "unsupported queue mapping/format; no token-qualified MMIO guessing");
    void *remote_qp=nullptr,*remote_mem=nullptr,*buf=nullptr,*params=nullptr,*result=nullptr,*lmem=nullptr;
    aclrtStream stream=nullptr; aclrtBinHandle bin=nullptr; int fd=-1; FILE* control=nullptr;
    struct Queue { void* qp=nullptr; void* cq=nullptr; void* rcq=nullptr; QpCreateInfo info{}; CqInfoT completion{}; };
    std::vector<Queue> extra; extra.reserve(lanes-1);
    std::vector<char> image;
    static int smoke_stub,inspect_stub,submit_stub,batch_stub;
    auto cleanup=[&]() {
        bool stopped=true;
        for(auto& queue:extra) if(queue.qp) {
            int rc=RaCtxQpDestroy(queue.qp);
            std::printf("CLIENT_CLEANUP extra_stop_qp rc=%d\n",rc);
            if(!rc) queue.qp=nullptr; else stopped=false;
        }
        bool initial_stopped=!qp;
        if(qp) {
            int rc=RaCtxQpDestroy(qp);
            std::printf("CLIENT_CLEANUP stop_qp rc=%d\n",rc);
            if(rc==0) { qp=nullptr; initial_stopped=true; }
        }
        stopped=stopped && initial_stopped;
        // Flush/stop the QP before releasing either local or remote MR.
        // On a failed destroy, retain registrations until context/process teardown.
        if(!stopped) {
            std::puts("CLIENT_CLEANUP retaining test resources until context/process teardown");
            return;
        }
        if(control) { std::fprintf(control,"QUIT\n"); std::fflush(control); std::fclose(control); }
        else if(fd>=0) close(fd);
        for(auto& queue:extra) {
            if(queue.rcq) RaCtxCqDestroy(ctx,queue.rcq);
            if(queue.cq) RaCtxCqDestroy(ctx,queue.cq);
        }
        if(stream) aclrtDestroyStream(stream);
        if(bin) rtDevBinaryUnRegister(bin);
        if(stopped && lmem) RaCtxLmemUnregister(ctx,lmem);
        if(stopped && remote_mem) RaCtxRmemUnimport(ctx,remote_mem);
        if(stopped && remote_qp) RaCtxQpUnimport(ctx,remote_qp);
        if(result) aclrtFree(result);
        if(params) aclrtFree(params);
        if(stopped && buf) aclrtFree(buf);
    };
    try {
        C(RaCtxQpImport(ctx,&remote,&remote_qp));
        C(RaCtxRmemImport(ctx,&mem,&remote_mem));
        for(unsigned lane=1;lane<lanes;++lane) {
            extra.emplace_back(); auto& queue=extra.back();
            queue.completion.in=cq.in;
            C(RaCtxCqCreate(ctx,&queue.completion,&queue.cq));
            CqInfoT receive{}; receive.in=cq.in;
            C(RaCtxCqCreate(ctx,&receive,&queue.rcq));
            QpCreateAttr attrs=qp_attrs;
            attrs.scqHandle=queue.cq; attrs.rcqHandle=queue.rcq; attrs.srqHandle=queue.cq;
            C(RaCtxQpCreate(ctx,&attrs,&queue.info,&queue.qp));
            require(queue.info.ub.dbTokenId==0 && queue.info.ub.wqebbSize==64 && queue.completion.out.cqeSize==64,"extra queue mapping mismatch");
        }
        C(aclrtMalloc(&buf,buffer_bytes,ACL_MEM_MALLOC_HUGE_FIRST));
        C(aclrtMalloc(&params,sizeof(KernelParams)*lanes,ACL_MEM_MALLOC_HUGE_FIRST));
        C(aclrtMalloc(&result,sizeof(KernelResult)*lanes,ACL_MEM_MALLOC_HUGE_FIRST));
        MrRegInfoT reg{}; reg.in.mem.addr=(uintptr_t)buf; reg.in.mem.size=buffer_bytes;
        reg.in.ub.flags.bs.tokenPolicy=MEM_SEG_TOKEN_PLAIN_TEXT;
        reg.in.ub.flags.bs.access=MEM_SEG_ACCESS_READ|MEM_SEG_ACCESS_WRITE|MEM_SEG_ACCESS_ATOMIC;
        reg.in.ub.flags.bs.cacheable=1;
        reg.in.ub.flags.bs.nonPin=1;
        reg.in.ub.flags.bs.tokenIdValid=1; reg.in.ub.tokenValue=4242;
        reg.in.ub.tokenIdHandle=token_handle;
        std::printf("LOCAL_MR va=%p bytes=%llu flags=0x%x\n",buf,
            (unsigned long long)reg.in.mem.size,reg.in.ub.flags.value);
        C(RaCtxLmemRegister(ctx,&reg,&lmem));
        C(aclrtCreateStream(&stream));
        std::ifstream bin_file(binary,std::ios::binary);
        require(bool(bin_file),"cannot open kernel image");
        image.assign(std::istreambuf_iterator<char>(bin_file),std::istreambuf_iterator<char>());
        rtDevBinary_t descriptor{}; descriptor.magic=RT_DEV_BINARY_MAGIC_ELF_AIVEC;
        descriptor.data=image.data(); descriptor.length=image.size();
        C(rtDevBinaryRegister(&descriptor,&bin));
        C(rtFunctionRegister(bin,&smoke_stub,"minimal_urma_smoke","minimal_urma_smoke",0));
        C(rtFunctionRegister(bin,&inspect_stub,"minimal_urma_inspect","minimal_urma_inspect",0));
        C(rtFunctionRegister(bin,&submit_stub,"minimal_urma_io","minimal_urma_io",0));
        C(rtFunctionRegister(bin,&batch_stub,"minimal_urma_batch","minimal_urma_batch",0));
        void* smoke=&smoke_stub; void* inspect=&inspect_stub; void* submit=&submit_stub;
        KernelParams p{}; p.sq_slot=local.ub.sqBuffVa; p.cq_slot=cq.out.bufAddr;
        p.sq_doorbell=local.ub.dbAddr; p.cq_doorbell=cq.out.swdbAddr;
        p.cq_depth_shift=14; p.max_polls=100000;
        auto launch=[&](aclrtFuncHandle func) {
            KernelResult empty{}; C(aclrtMemcpy(result,sizeof(empty),&empty,sizeof(empty),ACL_MEMCPY_HOST_TO_DEVICE));
            C(aclrtMemcpy(params,sizeof(p),&p,sizeof(p),ACL_MEMCPY_HOST_TO_DEVICE));
            void* args[]={params,result};
            // Legacy rtKernelLaunch consumes Host argument bytes, unlike
            // aclrtLaunchKernel's Device argument block. Binary magic fixes AIV.
            C(rtKernelLaunch(func,1,args,sizeof(args),nullptr,stream));
            C(aclrtSynchronizeStream(stream));
            KernelResult got{}; C(aclrtMemcpy(&got,sizeof(got),result,sizeof(got),ACL_MEMCPY_DEVICE_TO_HOST));
            return got;
        };
        auto smoke_result=launch(smoke);
        require(smoke_result.stage==6 && smoke_result.status==14,"basic NPU kernel ABI failed");
        std::puts("PASS independent AIV kernel ABI using ordinary HBM only");
        auto map_result=launch(inspect);
        require(map_result.stage==5 && !complete(map_result.raw_cqe[0],0,14),
                "NPU queue mapping check failed or fresh CQ unexpectedly active");
        std::puts("PASS NPU CQ mapping inspection; no payload posted yet");
        fd=socket(AF_INET,SOCK_STREAM,0); require(fd>=0,"control socket");
        sockaddr_in addr{}; addr.sin_family=AF_INET; addr.sin_port=htons(port);
        require(inet_pton(AF_INET,server,&addr.sin_addr)==1,"control IP");
        require(connect(fd,(sockaddr*)&addr,sizeof(addr))==0,"control connect");
        timeval tv{15,0}; setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&tv,sizeof(tv));
        control=fdopen(fd,"r+"); require(control,"control fdopen"); setbuf(control,nullptr);
        auto command=[&](const char* cmd,unsigned seed) {
            std::fprintf(control,"%s %u %u\n",cmd,count,seed);
            char reply[128]{}; require(std::fgets(reply,sizeof(reply),control),"control EOF");
            require(std::strcmp(reply,"OK\n")==0,reply);
        };
        if(batch_window) {
            unsigned sequence=0;
            const unsigned per_lane=count/lanes;
            std::vector<KernelParams> lane_params(lanes);
            std::vector<KernelResult> lane_results(lanes);
            for(unsigned op=0;op<2;++op) {
                const bool read=op==1;
                unsigned seed=(read?43:102)+seed_offset;
                std::vector<unsigned char> expected(buffer_bytes,0xa5);
                auto fill_expected=[&]() {
                    for(unsigned j=0;j<count;++j) for(unsigned k=0;k<576;++k)
                        expected[size_t(j)*4096+64+k]=pattern(j*576+k,seed);
                };
                if(!read) fill_expected();
                C(aclrtMemcpy(buf,buffer_bytes,expected.data(),buffer_bytes,ACL_MEMCPY_HOST_TO_DEVICE));
                command(read?"FILL":"CLEAR",seed);
                p.sq_slot=local.ub.sqBuffVa; p.cq_slot=cq.out.bufAddr;
                p.directly_mapped=1; p.count=count; p.window=batch_window;
                p.local_stride=4096; p.remote_stride=4096;
                p.request.local=(uintptr_t)buf+64; p.request.remote=remote_va+4096;
                p.request.bytes=576; p.request.local_token=0;
                p.request.remote_segment=exported.token_id>>8;
                p.request.tpn=remote.out.ub.tpn; p.request.read=read;
                unsigned char eid[16]; unhex(values.at("eid"),eid,16);
                auto le_eid=reinterpret_cast<unsigned char*>(p.request.eid);
                for(unsigned i=0;i<16;++i) le_eid[i]=eid[15-i];
                for(unsigned iteration=0;iteration<repeats+3;++iteration) {
                    // One kernel per 4096 IO. Parameter transfers, result copy,
                    // control commands and verification are outside the timer.
                    seed=(read?43:102)+seed_offset+iteration;
                    std::fill(expected.begin(),expected.end(),0xa5);
                    if(!read) fill_expected();
                    C(aclrtMemcpy(buf,buffer_bytes,expected.data(),buffer_bytes,ACL_MEMCPY_HOST_TO_DEVICE));
                    command(read?"FILL":"CLEAR",seed);
                    for(unsigned lane=0;lane<lanes;++lane) {
                        auto& lp=lane_params[lane]; lp=p;
                        const auto& qi=lane?extra[lane-1].info:local;
                        const auto& ci=lane?extra[lane-1].completion:cq;
                        lp.sq_slot=qi.ub.sqBuffVa; lp.sq_doorbell=qi.ub.dbAddr;
                        lp.cq_slot=ci.out.bufAddr; lp.cq_doorbell=ci.out.swdbAddr;
                        lp.request.local+=uint64_t(lane)*per_lane*4096;
                        lp.request.remote+=uint64_t(lane)*per_lane*4096;
                        lp.count=per_lane; lp.window=std::min(batch_window,per_lane);
                        lp.ci=sequence; lp.next_pi=sequence;
                        lane_results[lane]=KernelResult{};
                    }
                    C(aclrtMemcpy(result,sizeof(KernelResult)*lanes,lane_results.data(),sizeof(KernelResult)*lanes,ACL_MEMCPY_HOST_TO_DEVICE));
                    C(aclrtMemcpy(params,sizeof(KernelParams)*lanes,lane_params.data(),sizeof(KernelParams)*lanes,ACL_MEMCPY_HOST_TO_DEVICE));
                    void* args[]={params,result};
                    auto start=std::chrono::steady_clock::now();
                    int launch_rc=rtKernelLaunch(&batch_stub,lanes,args,sizeof(args),nullptr,stream);
                    int sync_rc=launch_rc?launch_rc:aclrtSynchronizeStream(stream);
                    auto stop=std::chrono::steady_clock::now();
                    C(launch_rc); C(sync_rc);
                    C(aclrtMemcpy(lane_results.data(),sizeof(KernelResult)*lanes,result,sizeof(KernelResult)*lanes,ACL_MEMCPY_DEVICE_TO_HOST));
                    uint64_t max_ticks=0; unsigned completed=0;
                    for(unsigned lane=0;lane<lanes;++lane) {
                        const auto& got=lane_results[lane];
                        std::printf("LANE op=%s aivs=%u lane=%u iteration=%u completed=%u stage=%u status=%u substatus=%u ticks=%llu\n",
                            read?"READ":"WRITE",lanes,lane,iteration,got.completed,got.stage,got.status,got.substatus,(unsigned long long)got.ticks);
                        require(got.stage==3 && got.completed==per_lane && got.status==0 && got.substatus==0,"batch lane completion failure");
                        completed+=got.completed; max_ticks=std::max(max_ticks,got.ticks);
                        C(RaCtxUpdateCi(lane?extra[lane-1].qp:qp,uint16_t(sequence+per_lane)));
                    }
                    std::printf("BATCH op=%s n=%u window=%u aivs=%u iteration=%u warmup=%u sequence=%u completed=%u stage=3 status=0 substatus=0 host_us=%.3f ticks=%llu\n",
                        read?"READ":"WRITE",count,batch_window,lanes,iteration,iteration<3,sequence,completed,
                        std::chrono::duration<double,std::micro>(stop-start).count(),(unsigned long long)max_ticks);
                    sequence+=per_lane;
                    // Every iteration starts with a new pattern and verifies all
                    // payloads/guards, catching stale CQ and missing WR errors.
                    if(read) fill_expected();
                    std::vector<unsigned char> actual(buffer_bytes);
                    C(aclrtMemcpy(actual.data(),buffer_bytes,buf,buffer_bytes,ACL_MEMCPY_DEVICE_TO_HOST));
                    require(actual==expected,"batch local payload or guards differ");
                    command("VERIFY",seed);
                }
                std::printf("PASS BATCH %s n=%u repeats=%u warmup=3 payload_and_guards_verified\n",read?"READ":"WRITE",count,repeats);
            }
        } else {
            for(unsigned op=0;op<2;++op) {
                bool read=op==1; unsigned seed=(read?43:102)+seed_offset;
                std::vector<unsigned char> expected(4096,0xa5);
                if(!read) for(unsigned i=0;i<576;++i) expected[64+i]=pattern(i,seed);
                C(aclrtMemcpy(buf,4096,expected.data(),4096,ACL_MEMCPY_HOST_TO_DEVICE));
                command(read?"FILL":"CLEAR",seed);
                p.sq_slot=local.ub.sqBuffVa+op*64; p.cq_slot=cq.out.bufAddr+op*64;
                p.ci=op; p.next_pi=op+1; p.directly_mapped=1;
                p.request.local=(uintptr_t)buf+64; p.request.remote=remote_va+4096;
                // Native UDMA RMA uses the MR hardware TID, not the jetty ID.
                // UDMA_TID_SHIFT=8 in the installed driver uapi/udma_abi.h.
                p.request.bytes=576; p.request.local_token=0;
                p.request.remote_segment=exported.token_id >> 8;
                p.request.tpn=remote.out.ub.tpn; p.request.pi=op; p.request.owner=1; p.request.read=read;
                unsigned char eid[16]; unhex(values.at("eid"),eid,16);
                auto le_eid=reinterpret_cast<unsigned char*>(p.request.eid);
                for(unsigned i=0;i<16;++i) le_eid[i]=eid[15-i];
                auto got=launch(submit);
                std::printf("COMPLETION op=%s stage=%u status=%u substatus=%u raw0=0x%08x tpn=%u\n",
                    read?"READ":"WRITE",got.stage,got.status,got.substatus,got.raw_cqe[0],p.request.tpn);
                require(got.stage==3 && got.status==0,"NPU completion failure");
                C(RaCtxUpdateCi(qp,op+1));
                if(read) for(unsigned i=0;i<576;++i) expected[64+i]=pattern(i,seed);
                std::vector<unsigned char> actual(4096);
                C(aclrtMemcpy(actual.data(),4096,buf,4096,ACL_MEMCPY_DEVICE_TO_HOST));
                require(actual==expected,"local payload or guards differ");
                command("VERIFY",seed);
                std::printf("PASS %s bytes=576 seed=%u local_and_remote_payload_guards_verified\n",read?"READ":"WRITE",seed);
            }
        }
        cleanup();
    } catch(...) { cleanup(); throw; }
}
