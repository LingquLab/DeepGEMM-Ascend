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


if __name__ == '__main__':
    cases = list(matrix())
    with Path(__file__).with_name('cases.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=asdict(cases[0]))
        writer.writeheader()
        writer.writerows(map(asdict, cases))
    print(len(cases))
