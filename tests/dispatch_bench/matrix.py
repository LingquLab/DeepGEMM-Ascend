"""可复现的 EP64 首波实验。所有 case ID 由轴值决定。"""
import csv
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path


@dataclass(frozen=True)
class Case:
    id: str
    world: int
    bs: int
    builder: int = 0
    sgl: int = 0
    rows: int = 0
    wqes: int = 0
    send: int = 0
    recv: int = 0
    six: int = 24
    two: int = 8
    meta: int = 0
    shared: bool = False
    route: str = 'consumer'
    ready: str = 'so'
    extra: int = 0
    gate: str = 'immediate'
    split: str = 'serial'
    retire: int = 0
    delay_rank: int = -1
    delay_us: int = 0
    stagger: bool = False

    @property
    def group(self):
        return self.id.split('-')[0]


def matrix(builders=(0, 2), layouts=(2, 3), background=112, qps=(24, 8)):
    if len(set(builders)) != 2 or any(a not in range(4) for a in builders):
        raise ValueError('选择两种不同构造方式 0..3')
    if len(set(layouts)) != 2 or any(a not in range(1, 5) for a in layouts):
        raise ValueError('选择两种不同 SGL 布局 1..4')
    if background not in (28, 56, 112, 168) or qps not in ((24,8),(16,8),(12,4),(8,8),(8,4)):
        raise ValueError('M 流量或 K 队列组合不在初筛范围')
    best = builders[0]
    for b, n in product(range(4), (1, 6, 12, 24, 48, 64)):
        yield Case(f'A-{b}-{n}', 1, 64, b, wqes=n, send=1)
    for s, n in product(range(1, 5), (1, 2, 4, 8)):
        yield Case(f'AS-{s}-{n}', 1, 64, best, s, rows=n, send=1)
    for b, bs, n in product(builders, (64, 256, 512), (8, 16, 32)):
        yield Case(f'B-{b}-{bs}-{n}', 1, bs, b, send=n)
    for bs, meta in product((32,128,512), (1,2,3)):
        yield Case(f'C-{meta-1}-{bs}', 1, bs, meta=meta)
    for bs, n in product((32,128,512), (8,16,32)):
        yield Case(f'D-{bs}-{n}', 1, bs, recv=n)
    for bs in (32,64):
        for i in range(6):
            yield Case(f'E-{i}-{bs}', 1, bs, best, shared=True,
                       meta=int(i in (1,4,5)), send=(16 if i == 5 else 32) if i in (2,4,5) else 0,
                       recv=16 if i == 5 else 32 if i == 3 else 0, split='fixed')
            yield Case(f'F-{i}-{bs}', 8, bs, best, shared=i == 5, meta=int(i != 1),
                       send=16 if i >= 3 else 0, recv=16 if i in (1,2,4,5) else 0, split='fixed')
    for i,(six,two,n) in enumerate(((24,8,32),(16,8,24),(16,8,16),(12,4,16),(8,8,16),(8,4,8))):
        yield Case(f'G-{i}', 16, 64, best, send=n, six=six, two=two)
    for bs in (32,256):
        for s in (0, *layouts):
            yield Case(f'GS-{s}-{bs}', 16, bs, best, s, send=16, recv=16, split='fixed')
    for bs, ready in product((64,256), ('so','peer','sentinel')):
        yield Case(f'H-{ready}-{bs}',16,bs,best,send=16,recv=16,split='fixed',ready=ready)
    for i in range(4):
        yield Case(f'I-{i}',16,64,send=32,recv=32,retire=min(i,2),delay_rank=1 if i==3 else -1)
    for bs, route in product((32,64,512), ('prefix','consumer')):
        yield Case(f'J-{route}-{bs}',64,bs,best,send=16,recv=16,split='fixed',route=route)
    for i,split in enumerate(('serial','alternate','fixed','join')):
        n = 16 if i >= 2 else 32
        yield Case(f'K-{i}',64,64,best,send=n,recv=n,six=qps[0],two=qps[1],split=split,extra=224)
    for n in (0,28,56,112,168):
        yield Case(f'L-{n}',64,32,best,send=16,recv=16,split='fixed',extra=n,meta=1)
    for gate in ('immediate','metadata','arrival'):
        yield Case(f'M-{gate}',64,32,best,send=16,recv=16,split='fixed',extra=background,gate=gate,meta=1)
    for bs,gate in product((32,256),('none','build','publish','immediate')):
        yield Case(f'N-{gate}-{bs}',64,bs,best,send=16,recv=16,split='fixed',meta=1,
                   extra=168 if bs==32 else 896,gate=gate)


def ep32(builder=6, qps=(18,6)):
    # 24 个跨机 peer。32 个发送核的专项对照按 expert 拆分。
    six,two=qps
    if not (0<six<=24 and 0<=two<=8 and 16<=six+two<=24):
        raise ValueError('EP32 固定分核组需要 16 至 24 条 QP')
    def wave(name, bs, **kw):
        return Case(name,32,bs,builder,send=16,recv=16,split='fixed',six=six,two=two,
                    shared=bs<=256,meta=4,**kw)

    for bs in (32,256,512):
        for mode,name in enumerate(('simt','mte','urma','split'),4):
            yield Case(f'P-{name}-{bs}',32,bs,meta=mode)
    for bs in (32,256):
        for b in (0,3,4,5,6):
            yield Case(f'W-{b}-{bs}',32,bs,b,send=24,six=18,two=6)
        for s in (0,1,3,5,6):
            yield Case(f'GS-{s}-{bs}',32,bs,builder,s,send=16,recv=16,split='fixed',six=six,two=two)
        for r in range(3):
            yield Case(f'I-{r}-{bs}',32,bs,retire=r)
        for order in ('linear','rotate'):
            yield wave(f'O-{order}-{bs}',bs,stagger=order=='rotate')
    yield Case('I-3-32',32,32,retire=2,delay_rank=1)
    for i,(a,b,n) in enumerate(((24,0,24),(18,6,24),(16,8,24),(16,8,16),(12,4,16),(24,8,32))):
        yield Case(f'G-{i}',32,64,builder,send=n,six=a,two=b)
    for bs in (32,64,256,512):
        yield wave(f'J-consumer-{bs}',bs)
    for n in (16,24,32):
        yield Case(f'K-{n}',32,64,builder,send=n,recv=32-n if n<32 else n,
                   split='fixed' if n<32 else 'serial',six=24 if n==32 else 18,
                   two=8 if n==32 else 6,extra=192,shared=True,meta=4)
    for n in (0,12,24,48,72,96):
        yield wave(f'L-{n}',32,extra=n)
    for bs,extra in ((32,96),(256,768)):
        for delay in (0,2,4,6,8,12,16):
            yield wave(f'M-{delay}-{bs}',bs,extra=extra,delay_us=delay)
        for gate in ('none','build','publish','immediate'):
            yield wave(f'N-{gate}-{bs}',bs,extra=extra,gate=gate)


if __name__ == '__main__':
    cases = list(matrix())
    with Path(__file__).with_name('cases.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=asdict(cases[0]))
        writer.writeheader()
        writer.writerows(map(asdict, cases))
    print(len(cases))
