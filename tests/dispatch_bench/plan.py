"""从 balanced 路由生成逻辑包、BB 偏移和收发任务。所有地址均为已注册区内的字节偏移。"""
from collections import defaultdict
from dataclasses import dataclass

MB = 1 << 20
X, SF, PACK, STAMP, INBOX, OUT, MOCK, META = 0, 3*MB, 4*MB, 6*MB, 8*MB, 45*MB, 51*MB, 53*MB
H, SCALE, SLOT, READY = 5120, 160, 49152, 48000
MAX_JOBS, MAX_PACK, MAX_BATCH, MAX_RX = 4096, 2048, 256, 512
BYTES = 64*MB


@dataclass(frozen=True)
class Packet:
    src: int
    dst: int
    virtual: int
    expert: int
    routes: tuple
    stage: int
    slot: int
    blocks: tuple

    @property
    def key(self):
        return f'{self.src}/{self.dst}/{self.virtual}/{self.expert}'

    @property
    def pos(self):
        return INBOX + self.slot*SLOT


def routes(bs, src, virtual, expert):
    base = src*bs*6
    first = (expert*64+virtual-base) % 384
    return tuple(range(first, bs*6, 384))


def packets(c, src, rotation=0):
    # EP16 保留每源 56 条跨机逻辑边，按 7:1 映射到对端 8 卡。
    others = [p for p in range(32 if c.world == 32 else 64) if p//8 != src//8]
    for i, v in enumerate(others):
        dst = (1-src//8)*8+i%8 if c.world == 16 else v
        part = src*7+i//8 if c.world == 16 else src
        if c.group == 'AS':
            yield Packet(src,dst,v,0,tuple(range(0,c.rows*6,6)),0,part*6,(0,))
            return
        ex = [e for e in range(6) if routes(c.bs,src,v,e)]
        if c.group=='GS' and c.bs==32 and c.sgl>=3 and src%2==0:
            ids=routes(c.bs,src,v,0)+routes(c.bs,src,v,1)
            yield Packet(src,dst,v,0,ids,0,part*6,(0,1))
            continue
        first = ex[:2] if c.route == 'prefix' else [e for e in ex if e*((c.bs+255)//256)<2]
        tail = [e for e in ex if e not in first]
        if c.bs == 32 and src%2 == 0:
            tail = []
        extra = c.extra if c.gate != 'none' else 0
        for e in ex:
            ids = routes(c.bs,src,v,e)
            stage = int(e not in first)
            if stage:
                if e not in tail:
                    continue
                start = (tail.index(e)*len(others) + (i-rotation)%len(others))*len(ids)
                ids = ids[:max(0,extra-start)]
                if not ids:
                    continue
            blocks = (2*e,2*e+1) if c.bs == 512 else (e,)
            yield Packet(src,dst,v,e,ids,stage,part*6+e,blocks)


def segments(p, layout):
    """输出 (远端起点, [(本地起点,长度)], 打包参数或 None)。"""
    n = len(p.routes)
    dst = p.pos
    pack = PACK+(p.virtual*6+p.expert)*2048
    if not layout:
        for i,r in enumerate(p.routes):
            yield dst+i*H, [(X+H*(r//6), H)], None
        yield dst+8*H, [(pack if n>1 else SF+SCALE*(p.routes[0]//6),n*SCALE)], (
            (pack,0,p.routes) if n>1 else None)
        return
    width = max(1,layout-1)
    for i in range(0,n,width):
        ids = p.routes[i:i+width]
        data = [(X+H*(r//6), H) for r in ids]
        if layout == 1:
            yield dst, data+[(SF+SCALE*(ids[0]//6),SCALE)], None
        else:
            data.append((pack,168*len(ids)))
            yield dst, data, (pack,1,ids)
        # 每组独立对齐，SGE 之间保持连续。
        dst += (sum(size for _,size in data)+31)//32*32
        pack += 192*len(ids)
    assert dst <= p.pos+READY


def row_offsets(p, layout):
    if not layout:
        return [(p.pos+i*H,p.pos+8*H+i*SCALE) for i in range(len(p.routes))]
    return [(dst+i*H,dst+(len(sges)-1)*H+i*SCALE)
            for dst,sges,_ in segments(p,layout) for i in range(len(sges)-1)]


def build(c, rank, rotation=0):
    groups = defaultdict(list)
    slots = list(range(c.six))+list(range(24,24+c.two))
    if c.send:
        for p in packets(c,rank,rotation):
            idx = p.virtual if c.world != 16 else (p.virtual%8)*7+p.slot//6%7
            if c.world != 16:
                # 每个发送核轮流领取一个远端 peer，按原始 rank 顺序遍历。
                idx -= 8 if p.virtual//8 > rank//8 else 0
            q = idx%(min(c.send,len(slots)) if c.world<=8 else len(slots))
            groups[q%c.send, p.stage, slots[q]].append(p)
    jobs, packs, batches, sent = [], [], [], []
    for (core,stage,qp), group in sorted(groups.items()):
        first = len(jobs)
        bb = 0
        def add(peer, addr, sges, pack=None, flag=0):
            nonlocal bb
            n = len(sges)
            assert 1<=n<=4 and all(0<=o<o+l<=BYTES for o,l in sges)
            assert 0 <= addr < addr+sum(l for _,l in sges) <= BYTES
            if pack:
                start,meta,ids=pack
                packs.append([start,meta,len(ids),*ids,*([0]*(9-len(ids)))])
            jobs.append([peer,addr,bb,n,*[o for o,_ in sges],*([0]*(4-n)),
                         *[l for _,l in sges],*([0]*(4-n)),len(packs) if pack else 0,flag,0,0])
            bb += 1+(n>1)
        if c.wqes:
            for i in range(c.wqes):
                add(8+i%2,INBOX+i*H,[(H*i,H)])
        else:
            for p in group:
                for dest,sges,pack in segments(p,c.sgl):
                    add(p.dst,dest,sges,pack)
                sent.append((p,len(batches)))
            if c.ready != 'sentinel':
                markers = list({p.virtual:p for p in group}.values()) if c.ready == 'peer' else group
                for j,p in enumerate(markers):
                    marker = p.pos+READY if c.ready=='so' else STAMP+128*(1+p.slot//6)
                    add(p.dst,marker,[(STAMP,8)],flag=14 if j==0 or j==len(markers)-1 else 0)
        jobs[-1][13] |= 0x22
        assert bb<=256
        batches.append([core,stage,qp,first,len(jobs)-first,bb,int(any(j[12] for j in jobs[first:])),0])
        if c.wqes:
            break
    rx, received = [], []
    if c.recv:
        if c.world in (1,8):
            # D/E 使用预到达的虚拟 EP64 本地 Inbox，F 直接读取同机 7 个 peer。
            for src in range(64 if c.world==1 else 8):
                if c.world==8 and src==rank:
                    continue
                for e in range(1 if c.bs==512 else 2):
                    ids = routes(c.bs,src,rank,e)
                    if ids:
                        received.append(Packet(src,rank,rank,e,ids,0,src*6+e,(0,1) if c.bs==512 else (e,)))
        else:
            for src in range(c.world):
                if src//8 == rank//8:
                    continue
                received.extend(p for p in packets(c,src,rotation) if p.dst==rank and not p.stage)
        if c.world in (32, 64):
            # 跨机通路之外，首波还需读取机内（含 self）的输入。
            for src in range(rank//8*8,rank//8*8+8):
                for e in range(1 if c.bs==512 else 2):
                    ids=routes(c.bs,src,rank,e)
                    if ids:
                        received.append(Packet(src,rank,rank,e,ids,0,src*6+e,(0,1) if c.bs==512 else (e,)))
        received.sort(key=lambda p:(p.expert,p.src,p.virtual))
        out=OUT
        for i,p in enumerate(received):
            local = c.world>1 and p.src//8==rank//8
            marker = STAMP+128*(1+p.slot//6) if c.ready=='peer' else p.pos+READY
            positions = row_offsets(p,c.sgl)
            if local:
                positions=[(X+H*(r//6),SF+SCALE*(r//6)) for r in p.routes]
            n=len(positions)
            rx.append([p.src,marker,n,out,int(local),p.expert,i%c.recv,0,
                       *[o for pair in positions for o in pair], *([0]*(16-2*n))])
            out+=n*(H+SCALE)
        assert out<=MOCK
    assert len(jobs)<=MAX_JOBS and len(packs)<=MAX_PACK and len(batches)<=MAX_BATCH and len(rx)<=MAX_RX
    return jobs,packs,batches,rx,sent,received
