"""CPU-only summary; no device imports, mutations or exporter operations."""
import json,math,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parent
HOSTS=('node04','node03','node05','node07');READS=6554;ROW_BYTES=656

def pct(xs,p):
 xs=sorted(xs);assert xs
 pos=(len(xs)-1)*p;lo=int(pos);hi=math.ceil(pos)
 return xs[lo]*(hi-pos)+xs[hi]*(pos-lo) if hi!=lo else xs[lo]
def distribution(xs):
 return dict(min=min(xs),p05=pct(xs,.05),p50=pct(xs,.5),p95=pct(xs,.95),max=max(xs),mean=statistics.mean(xs))
def queue_delta(a,b):
 assert len(a)==len(b)==16*8
 w=[];c=[]
 for i in range(0,len(a),8):
  for x in [a,b]:assert x[i+1]==0 and x[i+4]==0 and x[i]==x[i+3],(i,x[i:i+8])
  w.append((b[i]-a[i])&0xffffffff);c.append((b[i+2]-a[i+2])&0xffffffff)
 return dict(read_wqes=sum(w),cqes=sum(c),per_jetty_read_wqes=w,per_jetty_cqes=c)
def rates(count,byte_count,seconds):
 return dict(read_iops=count/seconds,payload_GBps=byte_count/seconds/1e9,payload_GiBps=byte_count/seconds/2**30)
def rank_summary(d,mode):
 q=d['results'][mode];samples=q['samples'];assert len(samples)==(40 if mode=='single' else 24)
 calls=1 if mode=='single' else 256
 assert all(x['calls']==calls and x['device_us']>0 and x['host_end_ns']>x['host_start_ns'] for x in samples)
 delta=queue_delta(q['queue_before'],q['queue_after']);assert delta['read_wqes']==q['actual_reads']==READS*calls*len(samples);assert delta['cqes']==q['actual_cqes'] and delta['cqes']>0
 device=[x['device_us']/calls for x in samples];host=[(x['host_end_ns']-x['host_start_ns'])/1000/calls for x in samples]
 return dict(rank=d['rank'],host=d['host'],loopback=d['loopback'],rounds=len(samples),calls_per_round=calls,device_us_per_call=distribution(device),host_observed_us_per_call=distribution(host),device_derived_read_iops=distribution([READS/(t*1e-6) for t in device]),device_derived_payload_GBps=distribution([READS*ROW_BYTES/(t*1e-6)/1e9 for t in device]),device_active_window_rate=rates(delta['read_wqes'],delta['read_wqes']*ROW_BYTES,sum(x['device_us'] for x in samples)*1e-6),actual_cqes_per_call=delta['cqes']/(calls*len(samples)),verified_queue_delta=delta)
def group_summary(ds,mode):
 samples=[d['results'][mode]['samples'] for d in ds];assert len({len(x) for x in samples})==1
 out=[]
 for step,ss in enumerate(zip(*samples)):
  calls=ss[0]['calls'];assert all(s['calls']==calls for s in ss)
  reads=READS*calls*len(ds);payload=reads*ROW_BYTES
  host_s=(max(s['host_end_ns'] for s in ss)-min(s['host_start_ns'] for s in ss))*1e-9
  device_s=max(s['device_us'] for s in ss)*1e-6
  out.append(dict(step=step,calls_per_rank=calls,read_wqes=reads,payload_bytes=payload,host_commonspan_us=host_s*1e6,host_commonspan_us_per_call=host_s*1e6/calls,device_maxelapsed_us_per_call=device_s*1e6/calls,launch_skew_us=(max(s['host_start_ns'] for s in ss)-min(s['host_start_ns'] for s in ss))/1000,host_commonspan_rate=rates(reads,payload,host_s),device_maxelapsed_reference_rate=rates(reads,payload,device_s)))
 totalreads=sum(x['read_wqes'] for x in out);totalpayload=totalreads*ROW_BYTES
 return dict(total_read_wqes=totalreads,total_payload_bytes=totalpayload,sum_host_commonspan_s=sum(x['host_commonspan_us'] for x in out)*1e-6,sum_device_maxelapsed_reference_s=sum(x['device_maxelapsed_us_per_call']*x['calls_per_rank'] for x in out)*1e-6,ranks=[d['rank'] for d in ds],hosts=sorted(set(d['host'] for d in ds)),rounds=len(out),host_commonspan_us_per_call=distribution([x['host_commonspan_us_per_call'] for x in out]),device_maxelapsed_reference_us_per_call=distribution([x['device_maxelapsed_us_per_call'] for x in out]),launch_skew_us=distribution([x['launch_skew_us'] for x in out]),host_commonspan_read_iops=distribution([x['host_commonspan_rate']['read_iops'] for x in out]),host_commonspan_payload_GBps=distribution([x['host_commonspan_rate']['payload_GBps'] for x in out]),device_maxelapsed_reference_read_iops=distribution([x['device_maxelapsed_reference_rate']['read_iops'] for x in out]),host_active_window_rate=rates(totalreads,totalpayload,sum(x['host_commonspan_us'] for x in out)*1e-6),device_active_window_reference_rate=rates(totalreads,totalpayload,sum(x['device_maxelapsed_us_per_call']*x['calls_per_rank'] for x in out)*1e-6),trials=out)

def main():
 ds=[json.loads((ROOT/f'rank{i}.json').read_text()) for i in range(8)]
 for i,d in enumerate(ds):
  assert d['rank']==i and d['host']==HOSTS[i//2] and d['loopback']==(d['host']=='node05')
  assert d['bs']==16 and d['mtp']==3 and d['rows']==64 and d['topk']==2048 and d['row_bytes']==656
  assert d['aivs']==16 and d['window']==64 and d['completion_interval']==16 and d['max_inflight']==2048
  assert d['validated_bytes'] and d['validated_ready']
  assert d['read_wqes_per_call']==READS and d['payload_bytes_per_call']==READS*ROW_BYTES
  assert abs(d['hit_ratio']-(1-READS/(64*2048)))<1e-12
 modes={}
 for mode in ['single','sustained']:
  modes[mode]=dict(per_rank=[rank_summary(d,mode) for d in ds],all_ranks=group_summary(ds,mode),per_host=[group_summary(ds[i:i+2],mode) for i in range(0,8,2)])
 result=dict(workload=dict(bs_per_rank=16,mtp=3,rows_per_rank=64,topk=2048,hit_ratio=1-READS/(64*2048),read_wqes_per_call_per_rank=READS,bytes_per_read=656,payload_bytes_per_call_per_rank=READS*656,allrank_read_wqes_per_call=READS*8,allrank_payload_bytes_per_call=READS*656*8),definitions=dict(device='Device events include full graph submit/wait/finish; sustained latency is amortized over256 calls, not isolated-call latency.',host='Same-node monotonic commonspan=max(end)-min(start) per matched round; excludes pre-round barrier, includes host launch/completion observation overhead. Sustained commonspan is amortized over256 calls.',rates='READ IOPS and payload GB/s or GiB/s are derived operation rates, not hardware port counters or physical DRAM bandwidth. Rates exclude barrier idle time; active-window rate uses total ops divided by sum active durations. Per-host rates are not summed to produce all-rank rate.'),modes=modes)
 (ROOT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
 lines=['# BS16 MTP3 95%-hit eight-NPU Gather benchmark','','All8 NPUs run concurrently on node05, two ranks per Host pool. These are synthetic64-row Gather graph measurements, not whole-model TPOT or acceptance measurements. Readiness and returned miss bytes were validated on every rank. Raw per-jetty counters independently validate timed READ/CQE totals.','','| Mode | Device-max reference P50/P95 us per call | Host commonspan P50/P95 us per call | Host active-window MREAD/s | Host payload GB/s | Device reference MREAD/s |','|---|---:|---:|---:|---:|---:|']
 for mode,m in modes.items():
  g=m['all_ranks'];dev=g['device_maxelapsed_reference_us_per_call'];h=g['host_commonspan_us_per_call'];r=g['host_active_window_rate'];dr=g['device_active_window_reference_rate'];lines.append(f"| {mode} | {dev['p50']:.3f}/{dev['p95']:.3f} | {h['p50']:.3f}/{h['p95']:.3f} | {r['read_iops']/1e6:.3f} | {r['payload_GBps']:.3f} | {dr['read_iops']/1e6:.3f} |")
 lines+=['','Each rank issues6554 READ and4,299,424 payload bytes/call; all8 issue52,432 READ and34,395,392 bytes. Actual hit ratio is94.9996948%. Sustained means24 rounds, each256 Gather calls; its per-call latency is amortized, whereas single uses40 rounds of one call.','','## Per-rank device elapsed','','| Mode | Rank | Host | P50 us/call | P95 us/call | Actual READ | Actual CQE | CQE/call |','|---|---:|---|---:|---:|---:|---:|---:|']
 for mode,m in modes.items():
  for x in m['per_rank']:
   q=x['verified_queue_delta'];t=x['device_us_per_call'];lines.append(f"| {mode} | {x['rank']} | {x['host']} | {t['p50']:.3f} | {t['p95']:.3f} | {q['read_wqes']:,} | {q['cqes']:,} | {x['actual_cqes_per_call']:.3f} |")
 lines+=['','Host commonspan uses the same-round first launch through last completion observation. It excludes the barrier; the device-max reference assumes near-aligned starts and excludes host launch skew. Both are reported because an operating-system scheduling outlier can enlarge host span. These payload rates exclude transport headers and local-hit HBM traffic. Individual or Host-pair rates are not summed into aggregate bandwidth. See summary.json for all raw-derived trial rates, launch skew, per-Host summaries and per-jetty deltas.']
 (ROOT/'summary.md').write_text('\n'.join(lines)+'\n')
 for mode,m in modes.items():
  g=m['all_ranks'];print(mode,'device P50/P95 us',g['device_maxelapsed_reference_us_per_call']['p50'],g['device_maxelapsed_reference_us_per_call']['p95'],'host P50/P95',g['host_commonspan_us_per_call']['p50'],g['host_commonspan_us_per_call']['p95'],'host active',g['host_active_window_rate'])
if __name__=='__main__':main()
