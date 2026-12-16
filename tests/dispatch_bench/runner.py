"""torchrun 入口，单卡也可用 python 直接启动。导出用例不依赖 torch。"""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import os
from pathlib import Path
import struct
import sys

from matrix import matrix, ep32
from plan import (MB, BYTES, INBOX, OUT, MOCK, PACK, MAX_BATCH, MAX_JOBS, MAX_PACK,
                  MAX_RX, SF, STAMP, H, SCALE, META, build, packets, segments, routes,
                  LOCAL, TOPK, CORES, RECORD, META_RX, META_ROW)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def flatten(c, rank, plan, trace):
    jobs, packs, batches, rx = plan[:4]
    gate = {'metadata':1,'arrival':2,'build':3,'publish':4}.get(c.gate,0)
    split = ('serial','alternate','fixed','join').index(c.split)
    values = [c.world,rank,c.bs,c.send,c.recv,c.meta,int(c.shared),gate,split,
              int(c.ready=='sentinel'),len(batches),len(rx),int(trace),c.delay_us*1000,0,0]
    # 批次按 core/stage 排序，末尾预留每核的起点、后台起点和终点。
    index=0
    ranges=[]
    for core in range(CORES):
        first=index
        while index<len(batches) and batches[index][:2]==[core,0]:
            index+=1
        second=index
        while index<len(batches) and batches[index][0]==core:
            index+=1
        ranges.append([first,second,index,0,0,0,0,0])
    batches=batches+[[0]*8]*(MAX_BATCH-CORES-len(batches))+ranges
    for rows, width, limit in ((jobs,16,MAX_JOBS),(packs,24,MAX_PACK),(batches,8,MAX_BATCH),(rx,48,MAX_RX)):
        if len(rows)>limit or any(len(r)!=width for r in rows):
            raise ValueError('任务表超限')
        for row in rows:
            values.extend(row)
        values.extend([0]*((limit-len(rows))*width))
    return values


def pattern(rank, token, size):
    return struct.pack('<I', (rank+1)*1024+token+1+(int(size==SCALE)<<24))*(size//4)


def check_descriptor(plan, data, ptr):
    for core,stage,qp,first,n,bb,_,_ in plan[2]:
        for pe,dest,slot,count,*rest in plan[0][first:first+n]:
            off=core*16384+slot*64
            words=struct.unpack_from('<6Q',data,off)
            expected=(slot|(rest[9]<<16)|(1<<31)|(3<<40),count<<24,0,0,0,ptr+dest)
            if words!=expected:
                raise AssertionError((core,slot,words,expected))
            for i in range(count):
                actual=struct.unpack_from('<IIQ',data,off+48+i*16)
                if actual!=(rest[i+4],123,ptr+rest[i]):
                    raise AssertionError(('SGE',core,slot,i,actual))


def expected_pack(ids, src, meta):
    tail=b''.join(pattern(src,r//6,SCALE) for r in ids)
    if meta:
        tail+=b''.join(struct.pack('<II',(r%6)*512+r//6,0x3f800000+r) for r in ids)
    return tail


def check(c, rank, plan, buf, rotation):
    def read(begin,end):
        return buf[begin:end].cpu().numpy().tobytes()
    if c.world<=8 and c.send:
        check_descriptor(plan,read(MOCK,MOCK+32*16384),buf.data_ptr())
    if plan[1]:
        data=read(PACK,PACK+MB)
        for off,meta,n,*ids in plan[1]:
            expected=expected_pack(ids[:n],rank,meta)
            if data[off-PACK:off-PACK+len(expected)]!=expected:
                raise AssertionError(('pack',off,ids[:n]))
    if c.meta>=4:
        data=read(META_RX,META_RX+c.world*LOCAL*META_ROW)
        stride=((c.bs//c.world+3)&~1)*8
        for src in range(c.world):
            for expert in range(LOCAL):
                off=src*LOCAL*META_ROW+expert*stride
                ids=routes(c.bs,src,rank,expert,c.world)
                count=struct.unpack_from('<I',data,off)[0]
                actual=struct.unpack_from(f'<{len(ids)}Q',data,off+8)
                if count!=len(ids) or actual!=tuple(((0x3f800000+i)<<32)|i for i in ids):
                    raise AssertionError(('remote metadata',src,rank,expert))
    elif c.meta:
        data=read(META+32768,META+32768+384*16)
        for e in range(384):
            count=(c.bs*6+383-(e%6*64+e//6-rank*c.bs*6)%384)//384
            value=struct.unpack_from('<I',data,e*16)[0]
            if (value&65535)!=count:
                raise AssertionError(('metadata',e,value,count))
    if plan[3]:
        data=read(OUT,plan[3][-1][3]+plan[3][-1][2]*5280)
        for row,p in zip(plan[3],plan[5]):
            pos=row[3]-OUT
            for r in p.routes:
                expected=pattern(p.src,r//6,H)+pattern(p.src,r//6,SCALE)
                if data[pos:pos+5280]!=expected:
                    raise AssertionError(('pull',p.key,r))
                pos+=5280
    if c.world>8 and c.send:
        # 包括 G 组纯发、后台流量和没有被搬运的随包 metadata。
        inbox=read(INBOX,OUT)
        for src in range(c.world):
            if src//8==rank//8:
                continue
            for p in packets(c,src,rotation):
                if p.dst!=rank:
                    continue
                for dest,sges,pack in segments(p,c.sgl):
                    expected=b''
                    for start,size in sges:
                        if start< SF:
                            expected+=pattern(src,start//H,H)
                        elif start<PACK:
                            expected+=pattern(src,(start-SF)//SCALE,SCALE)
                        elif start>=RECORD:
                            route=(start-RECORD)//8
                            expected+=struct.pack('<II',(route%TOPK)*512+route//TOPK,0x3f800000+route)
                        else:
                            expected+=expected_pack(pack[2],src,pack[1])
                    if inbox[dest-INBOX:dest-INBOX+len(expected)]!=expected:
                        raise AssertionError(('inbox',p.key,dest))


def setup(torch,buf,c,rank,plan):
    def put(offset,data):
        buf[offset:offset+len(data)].copy_(torch.frombuffer(bytearray(data),dtype=torch.int8))
    for start,size in ((0,H),(SF,SCALE)):
        put(start,b''.join(pattern(rank,t,size) for t in range(512)))
    put(STAMP+32768,struct.pack('<3072I',*(0x3f800000+i for i in range(3072))))
    world=32 if c.world==32 else 64
    start=rank*c.bs*TOPK
    put(STAMP+65536,struct.pack('<3072I',*(i%world*LOCAL+i//world%LOCAL for i in range(start,start+3072))))
    if c.sgl==6:
        put(RECORD,b''.join(struct.pack('<II',(i%TOPK)*512+i//TOPK,0x3f800000+i) for i in range(c.bs*TOPK)))
    if c.world<=8:
        # UDMAMemInfo 的 eidAddr 指向本卡的 16 字节零 EID。
        put(62*MB, struct.pack('<32xQ',buf.data_ptr()+63*MB)*64)
        buf[63*MB:63*MB+16].zero_()
    if c.world==1 and c.recv:
        for row,p in zip(plan[3],plan[5]):
            for i,r in enumerate(p.routes):
                put(row[8+2*i],pattern(p.src,r//6,H))
                put(row[9+2*i],pattern(p.src,r//6,SCALE))


def full(torch,dg,d,c,a,rank,record):
    from test_mega_moe import make_npu_fp4, make_npu_fp8, make_topk
    os.environ['DG_DISPATCH_RETIRE_MODE']=str(c.retire)
    bs,experts=c.bs,a.experts
    local=experts//c.world
    delay=torch.empty(2,dtype=torch.int64,device='npu')
    weights=dg.transform_weights_for_mega_moe(make_npu_fp4((local,4608,H),20000+rank),
                                             make_npu_fp4((local,H,2304),21000+rank))
    sw=dg.transform_weights_for_mega_moe(make_npu_fp8((4608,H),24000),make_npu_fp8((H,2304),25000))
    views=d.slice_inputs(d.handle)
    stats=torch.zeros(local,dtype=torch.int32,device='npu')
    y=torch.empty((bs,H),dtype=torch.bfloat16,device='npu')
    def launch():
        dg._C.fp8_fp4_mega_moe(y,*weights,*sw,stats,d.handle,d.handle.buffer_ptrs,rank,a.capacity,experts,TOPK,H,
            2304,1,(1,1,32),'swiglu',7.0,True,None,None,True,None,True,0,None,False,None,'full')
    inputs=[]
    for seed in range(2):
        x,sf=make_npu_fp8((bs,H),22000+rank+seed)
        r,w=make_topk(bs,TOPK,experts,23000+rank+seed,routing='balanced',num_ranks=c.world,rank_idx=rank)
        if seed:
            r=(r+1)%experts
        for dst,v in zip(views[:4],(x,sf,r,w)):
            dst[:bs].copy_(v)
        # 两组输入的参考输出在原始 retire 模式下生成。
        os.environ['DG_DISPATCH_RETIRE_MODE']='0'
        launch()
        torch.npu.synchronize()
        reference=y.cpu()
        if not torch.isfinite(reference.float()).all():
            raise AssertionError('非有限参考输出')
        inputs.append(((x,sf,r,w),reference))
    for repeat in range(2):
        os.environ['DG_DISPATCH_RETIRE_MODE']=str(c.retire)
        for i in range(a.warmups+a.samples):
            seed=(i+repeat)%2
            values,reference=inputs[seed]
            for dst,v in zip(views[:4],values):
                dst[:bs].copy_(v)
            t0,t1=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
            with d.clock.launch(c.id) as (clock,before):
                before()
                if c.delay_rank==rank and i%2==0:
                    deadline=clock['reference_cycle']-clock['offset_cycles']+2_000_000
                    dg._C._clock_align_sleep_until(deadline,delay)
                t0.record()
                launch()
                t1.record()
                torch.npu.synchronize()
            torch.testing.assert_close(y.cpu(),reference,rtol=0,atol=0)
            if i>=a.warmups:
                record(dict(kind='full',iteration=i+repeat*a.samples,seed=seed,clock=clock,us=t0.elapsed_time(t1)*1000))
    if not (stats.cpu()==(c.world*bs*TOPK//experts)*2*(1+a.warmups+a.samples)).all():
        raise AssertionError('专家行计数错误')


def probe(torch,dg,d,c,a,rank,record,shared):
    buf=d.handle.buffer
    plan=build(c,rank,a.rotation)
    setup(torch,buf,c,rank,plan)
    params=[torch.tensor(flatten(c,rank,plan,t),dtype=torch.int32,device='npu') for t in (0,1)]
    log=torch.zeros((1120,8),dtype=torch.int64,device='npu')
    def launch(trace):
        dg._C._dispatch_probe(d.handle,params[int(trace)],log,shared,c.builder,str(a.include))
    def barrier():
        torch.npu.synchronize()
        if c.world>1:
            d.control.barrier()
    # 先在对齐窗口外装载模块，避免首次 JIT 使同步起跑超时。
    barrier()
    buf[STAMP:STAMP+8].view(torch.int64).fill_(1)
    if c.world>8:
        buf[INBOX:OUT].zero_()
    barrier()
    launch(False)
    barrier()
    if any(r[7] for r in log.cpu().tolist()[64:352]):
        raise RuntimeError('首次装载时队列或接收错误')
    for i in range(-a.warmups,a.samples+a.traces):
        trace=i>=a.samples
        log.zero_()
        buf[STAMP:STAMP+16384].zero_()
        buf[STAMP:STAMP+8].view(torch.int64).fill_(i+a.warmups+1)
        if c.world>8:
            buf[INBOX:OUT].zero_()
        if c.meta:
            buf[META:META_RX+c.world*LOCAL*META_ROW].zero_()
        if trace or i==-a.warmups:
            buf[OUT:MOCK].zero_()
            buf[PACK:PACK+MB].zero_()
        clock=d.clock.launch(c.id) if c.world>1 else nullcontext(({},lambda:None))
        with clock as (alignment,before):
            before()
            launch(trace)
            torch.npu.synchronize()
        data=log.cpu().tolist()
        if any(r[7] for r in data[64:352]):
            raise RuntimeError(f'{c.id} 接收超时或队列错误 {[(k,r[7]) for k,r in enumerate(data) if r[7]]}')
        if i==-a.warmups or trace or i==a.samples-1:
            check(c,rank,plan,buf,a.rotation)
        if any(r[6] for r in data[96:352]):
            raise RuntimeError('门铃等待超出 1ms，已完成兜底提交，本轮不可用')
        if i<0:
            continue
        active=[r for r in data[:96] if r[0]]
        start=min(r[0] for r in active)
        detail=dict(kind='trace' if trace else 'sample',iteration=i,clock=alignment,
                    start=start,us=(max(r[1] for r in active)-start)/1000,
                    metadata_end=max(r[1] for r in data[32:64]),
                    shared_end=max(data[j][1] for j in range(32) if j%16<9),
                    metadata_first=max(r[2] for r in data[32:64]) if c.meta==7 else 0,
                    metadata_cq=max(r[3] for r in data[32:64]) if c.meta==6 else 0,
                    aiv_end=max(r[2] for r in data[64:96]),
                    submit=max(r[3] for r in data[64:96]),
                    background=max(r[4] for r in data[64:96]),
                    block0=max(r[5] for r in data[64:96]),
                    block1=max(r[6] for r in data[64:96]))
        if trace:
            detail['metadata_vf']=data[32:64]
            detail['batches']=[dict(core=b[0],stage=b[1],qp=b[2]+c.world,wqes=b[4],bb=b[5],ticks=data[96+j],
                                    gate=c.gate,gate_ns=data[864+j][0])
                               for j,b in enumerate(plan[2])]
            detail['sends']=[(p.key,j,p.stage) for p,j in plan[4]]
            detail['receives']=[dict(key=p.key,blocks=p.blocks,local=bool(r[4]),ticks=data[352+j])
                                for j,(p,r) in enumerate(zip(plan[5],plan[3]))]
        record(detail)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--world',type=int,choices=(1,8,16,32,64),default=int(os.getenv('WORLD_SIZE','1')))
    ap.add_argument('--groups',default='')
    ap.add_argument('--ids',default='')
    ap.add_argument('--builders',type=int,nargs=2,default=(0,2))
    ap.add_argument('--layouts',type=int,nargs=2,default=(2,3))
    ap.add_argument('--qps',type=int,nargs=2)
    ap.add_argument('--builder',type=int,choices=(0,2,3,4,5,6),default=6)
    ap.add_argument('--background',type=int,default=112)
    ap.add_argument('--rotation',type=int,default=0)
    ap.add_argument('--warmups',type=int,default=10)
    ap.add_argument('--samples',type=int,default=50)
    ap.add_argument('--traces',type=int,default=3)
    ap.add_argument('--lead-us',type=int,default=10000)
    ap.add_argument('--include',type=Path)
    ap.add_argument('--install',type=Path)
    ap.add_argument('--domain',type=int,default=40)
    ap.add_argument('--output',type=Path)
    ap.add_argument('--run',action='store_true')
    a=ap.parse_args()
    a.experts=a.world*LOCAL if a.world==32 else 384
    spec=(ep32(a.builder,tuple(a.qps or (18,6))) if a.world==32 else
          matrix(a.builders,a.layouts,a.background,tuple(a.qps or (24,8))))
    cases=[c for c in spec if c.world==a.world and
           (not a.groups or c.group in a.groups.split(',')) and (not a.ids or c.id in a.ids.split(','))]
    if not cases or min(a.warmups,a.samples,a.traces)<1:
        ap.error('请检查用例选择和采样次数')
    if a.ids and set(a.ids.split(','))!={c.id for c in cases}:
        ap.error('存在不适用的 case ID')
    if a.groups and set(a.groups.split(','))!={c.group for c in cases}:
        ap.error('存在不适用的组名')
    if not a.run:
        for c in cases:
            print(json.dumps(asdict(c)))
        return
    if not a.output or not a.include or not (a.include/'tilexr/comm/udma/device/api.h').is_file():
        ap.error('执行时需要 --output 和 --include')
    if a.world!=int(os.getenv('WORLD_SIZE','1')) or (a.world>1 and not a.install):
        ap.error('检查 torchrun 规模及 --install')
    import torch
    import torch_npu
    import deep_gemm as dg
    from types import SimpleNamespace
    from megamoe_tilexr_control import RankInfo
    from megamoe_tilexr_dispatch import DispatchDomain
    from megamoe_domains import MteDomain
    rank=int(os.getenv('RANK','0'))
    local=int(os.getenv('LOCAL_RANK','0'))
    if a.world>1 and (int(os.getenv('LOCAL_WORLD_SIZE','8'))!=8 or local!=rank%8):
        ap.error('每机必须连续映射 8 个 rank')
    torch.npu.set_device(local)
    a.include=a.include.resolve()
    a.output.mkdir(parents=True,exist_ok=True)
    shared=torch.full((224*MB,),1,dtype=torch.int8,device='npu')
    if a.world==1:
        storage=torch.zeros(BYTES,dtype=torch.int8,device='npu')
        handle=dg._C._tilexr_dispatch_buffer(0,[storage.data_ptr()],BYTES,0,str(a.include),0)
        context=nullcontext(SimpleNamespace(handle=handle))
    else:
        os.environ['TILEXR_COMM_ID']=os.environ['MASTER_ADDR']+':'+os.environ['MASTER_PORT']
        cls=MteDomain if a.world==8 else DispatchDomain
        # EP16 默认全走六口，显式指定与 EP64 相同的 24+8 分配。
        ports={'urma_ports':'6+2'} if a.world>8 else {}
        a.capacity=max([64]+[c.bs for c in cases if c.group=='I'])
        context=cls(RankInfo(rank,a.world),a.install,a.include,(a.experts,a.capacity,TOPK,H,2304,1),a.domain,
                    a.world>8,clock_align=True,lead_us=a.lead_us,**ports)
    with context as d, (a.output/f'rank{rank:04d}.jsonl').open('x',encoding='utf8',buffering=1) as f:
        # 每节点一个进程预热 JIT 磁盘缓存。I 单独使用完整 MegaMoE 工作区。
        micro=[c for c in cases if c.group!='I']
        if local==0 and micro:
            log=torch.zeros((1120,8),dtype=torch.int64,device='npu')
            params=torch.zeros(16+4096*16+2048*12+256*8+512*24,dtype=torch.int32,device='npu')
            dg._C.set_dry_run(True)
            try:
                for b in sorted({c.builder for c in micro}):
                    dg._C._dispatch_probe(d.handle,params,log,shared,b,str(a.include))
            finally:
                dg._C.set_dry_run(False)
        if a.world>1:
            d.control.barrier()
        for c in sorted(cases,key=lambda item:item.group!='I'):
            def record(row):
                f.write(json.dumps(dict(rank=rank,case=c.id,**row))+'\n')
            record(dict(kind='begin',config=asdict(c),experts=a.experts,rotation=a.rotation,
                        warmups=a.warmups,samples=a.samples,traces=a.traces))
            if c.group=='I':
                full(torch,dg,d,c,a,rank,record)
            else:
                probe(torch,dg,d,c,a,rank,record,shared)
            if a.world>1:
                d.control.barrier()
            record(dict(kind='validated'))
            if not rank:
                print('PASS',c.id,flush=True)


if __name__=='__main__':
    main()
