import ast
import csv
import json
import tempfile
from collections import Counter
from itertools import chain, product
from pathlib import Path
import unittest
from matrix import matrix, ep32
from plan import build, packets, row_offsets, segments, routes, STAMP, READY
from runner import flatten
from analyze import analyze, join

CASES={c.id:c for c in matrix()}


class TestPlan(unittest.TestCase):
    def test_manifest(self):
        self.assertEqual(len(CASES),148)
        self.assertEqual(Counter(c.world for c in CASES.values()),{1:88,8:12,16:22,64:26})
        with Path(__file__).with_name('cases.csv').open(encoding='utf8') as f:
            self.assertEqual(list(CASES),[r['id'] for r in csv.DictReader(f)])

    def test_real_routing(self):
        tree=ast.parse((Path(__file__).parents[1]/'test_mega_moe.py').read_text(encoding='utf8'))
        f=next(node for node in tree.body if getattr(node,'name','')=='balanced_route_ids')
        ns={}
        exec(compile(ast.Module(body=[f],type_ignores=[]),'routing','exec'),ns)
        for world,bs in product((32,64),(32,64,128,256,512)):
            for rank in range(world):
                ids=ns['balanced_route_ids'](bs,6,world*6,world,rank)
                expected=[[] for _ in range(world*6)]
                for i,e in enumerate(e for token in ids for e in token):
                    expected[e].append(i)
                for e,entries in enumerate(expected):
                    self.assertEqual(tuple(entries),routes(bs,rank,e//6,e%6,world))

    def test_allocations_and_joins(self):
        for c in chain(CASES.values(),ep32()):
            if c.group=='I':
                continue
            tx=set()
            rx=set()
            for rank in range(c.world):
                jobs,packs,batches,reads,sent,received=plan=build(c,rank)
                if not rank:
                    self.assertEqual(len(flatten(c,rank,plan,1)),16+4096*16+2048*12+256*8+512*24)
                owners={}
                for core,stage,qp,first,n,bb,has_pack,_ in batches:
                    self.assertEqual(owners.setdefault(qp,core),core)
                    self.assertTrue(core<c.send and qp<32)
                    self.assertLessEqual(bb,256)
                    self.assertTrue(jobs[first+n-1][13]&32)
                    pos=0
                    for j in jobs[first:first+n]:
                        self.assertEqual(j[2],pos)
                        pos+=1+(j[3]>1)
                        self.assertLessEqual(j[12],len(packs))
                    self.assertEqual(pos,bb)
                positions=set()
                for p,b in sent:
                    self.assertNotIn((p.dst,p.pos),positions)
                    positions.add((p.dst,p.pos))
                    if p.stage==0 and c.world>8 and c.recv:
                        tx.add(p.key)
                    self.assertLessEqual(max(o+sum(n for _,n in s) for o,s,_ in segments(p,c.sgl)),p.ready)
                self.assertLessEqual(len(reads),max(1,c.recv)*64)
                for p,r in zip(received,reads):
                    if not r[4] and c.world>8:
                        rx.add(p.key)
            self.assertEqual(tx,rx,c.id)

    def test_ep32(self):
        cases={c.id:c for c in ep32()}
        for rank in range(32):
            linear=build(cases['O-linear-32'],rank)
            rotated=build(cases['O-rotate-32'],rank)
            self.assertEqual(linear[2],rotated[2])
            self.assertEqual({p.key for p,_ in linear[4]},{p.key for p,_ in rotated[4]})
            self.assertEqual({b[2] for b in linear[2]},set(range(18))|set(range(24,30)))
            self.assertEqual(len({b[0] for b in build(cases['G-5'],rank)[2]}),32)
            for n in (0,12,24,48,72,96):
                self.assertEqual(sum(len(p.routes) for p in packets(cases[f'L-{n}'],rank) if p.stage),n)
            for bs in (32,64,256,512):
                plan=build(cases[f'J-consumer-{bs}'],rank)
                self.assertEqual(sum(r[2] for r in plan[3]),min(bs*2,512))
                self.assertEqual({p.expert for p in plan[5]}, {0} if bs==512 else {0,1})
        self.assertNotEqual(linear[0],rotated[0])
        for layout in (1,5,6):
            self.assertFalse(build(cases[f'GS-{layout}-256'],0)[1])

    def test_wave(self):
        for rank in (0,1):
            for bs,n in ((32,336 if not rank else 0),(64,336),(512,560)):
                self.assertEqual(len(build(CASES[f'J-consumer-{bs}'],rank)[0]),n)
        for n in (0,28,56,112,168):
            self.assertEqual(sum(len(p.routes) for p in packets(CASES[f'L-{n}'],1,17)),n)
        jobs,_,batches,_,_,_=build(CASES['GS-3-32'],0)
        self.assertEqual((len(jobs),sum(b[5] for b in batches)),(112,168))

    def test_simulated_wrap(self):
        for n in (1,2,3,4):
            depth=16384
            bb=(48+16*n+63)//64
            head=depth-1
            self.assertEqual([(head+j)%depth for j in range(bb)],[depth-1] if n==1 else [depth-1,0])
            self.assertEqual((head+bb)//depth%2,1)

    def test_timestamps(self):
        k='0/8/8/0'
        tx=dict(sends=[(k,0,0)],batches=[dict(core=2,qp=17,ticks=[0]*5+[110])],receives=[],
                clock=dict(reference_cycle=1,offset_cycles=10,error_bound_cycles=3))
        rx=dict(sends=[],receives=[dict(key=k,local=False,blocks=[0],ticks=[130,150,160,7,0])],
                clock=dict(reference_cycle=1,offset_cycles=5,error_bound_cycles=2),start=90)
        row,=join({0:tx,8:rx})
        self.assertEqual((row['lower_ns'],row['upper_ns'],row['from_entry_ns']),(10,40,70))
        rx['receives'][0]['ticks'][0]=0
        self.assertEqual(next(join({0:tx,8:rx}))['lower_ns'],'')

    def test_aligned_wave(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for rank,offset in enumerate((0,-200)):
                start=1000+rank*300
                rows=[dict(kind='begin',config=dict(world=2,id='O-test'),samples=1),
                      dict(kind='sample',iteration=0,start=start,us=4,metadata_end=start+2000,
                           shared_end=start+2100,submit=start+500,block0=start+2200,
                           block1=start+2700,aiv_end=start+3000,
                           clock=dict(reference_cycle=900,offset_cycles=offset,
                                      error_bound_cycles=10,release_skew_cycles=15)),
                      dict(kind='validated')]
                (root/f'rank{rank}.jsonl').write_text('\n'.join(json.dumps(dict(rank=rank,case='O-test',**r)) for r in rows))
            analyze(root)
            with (root/'summary.csv').open() as f:
                row=next(csv.DictReader(f))
                self.assertEqual((row['submit_aligned_p50_us'],row['block1_aligned_p50_us'],
                                  row['wave_exposed_p50_us']),('0.6','2.8','0.6'))

    def test_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            trace=dict(kind='trace',iteration=1,clock={},sends=[],receives=[],
                       start=10,batches=[dict(core=0,qp=0,stage=1,wqes=2,bb=3,
                       gate='build',gate_ns=10,ticks=[10,20,30,40,60,70])])
            rows=[dict(kind='begin',config=dict(world=1,id='A-0-1'),samples=1),
                  dict(kind='sample',iteration=0,start=10,metadata_end=25,shared_end=20,
                       aiv_end=35,us=0.03),trace,dict(kind='validated')]
            file=root/'rank0000.jsonl'
            file.write_text('\n'.join(json.dumps(dict(rank=0,case='A-0-1',**r)) for r in rows))
            analyze(root)
            with (root/'batches.csv').open() as f:
                b=next(csv.DictReader(f))
                self.assertEqual((b['publish_ns'],b['commit_ns']),('10','10'))
            file.write_text('\n'.join(file.read_text().splitlines()[:-1]))
            with self.assertRaises(ValueError):
                analyze(root)


if __name__=='__main__':
    unittest.main()
