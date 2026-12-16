"""从所有 rank 的同轮记录还原包级路径；拒绝缺失或未通过校验的轮次。"""
from collections import defaultdict
import csv
import json
from math import ceil
from pathlib import Path
import sys


def table(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        if rows:
            w=csv.DictWriter(f,fieldnames=dict.fromkeys(k for r in rows for k in r))
            w.writeheader()
            w.writerows(rows)


def join(traces):
    tx={}
    for rank,t in traces.items():
        for key,j,stage in t['sends']:
            if key in tx:
                raise ValueError('重复包 '+key)
            tx[key]=(rank,t['batches'][j])
    for dst,t in traces.items():
        clock=t['clock']
        offset=clock.get('offset_cycles',0)
        for rx in t['receives']:
            key=rx['key']
            src,peer,virtual,expert=map(int,key.split('/'))
            if dst!=peer:
                raise ValueError('接收方错误 '+key)
            miss,hit,done,owner,mid=rx['ticks'][:5]
            if not hit or done<hit:
                raise ValueError('接收未完成 '+key)
            db=lower=upper=err=qp=sender=''
            if not rx['local'] and len(traces)>1:
                rank,b=tx[key]
                if src!=rank:
                    raise ValueError('发送方错误 '+key)
                sc=traces[src]['clock']
                if sc['reference_cycle']!=clock['reference_cycle']:
                    raise ValueError('时钟基准不一致')
                db=b['ticks'][5]+sc['offset_cycles']
                err=sc['error_bound_cycles']+clock['error_bound_cycles']
                qp,sender=b['qp'],b['core']
                upper=hit+offset-db+err
                if miss:
                    lower=miss+offset-db-err
            for block in rx['blocks']:
                if block>1:
                    continue
                end=mid if mid and block==0 else done
                yield dict(src=src,dst=dst,virtual=virtual,expert=expert,block=block,
                           path='mock' if len(traces)==1 else 'mte' if rx['local'] else 'urma',
                           qp=qp,send_core=sender,recv_core=owner,db=db,last_miss=miss+offset if miss else '',
                           hit=hit+offset if db else '',lower_ns=lower,upper_ns=upper,clock_error_ns=err,
                           pull_start=hit+offset,complete=end+offset,from_entry_ns=end-t['start'])


def analyze(root):
    groups=defaultdict(lambda:defaultdict(list))
    for file in sorted(root.glob('rank*.jsonl')):
        for line in file.read_text(encoding='utf8').splitlines():
            row=json.loads(line)
            groups[row['case']][row['rank']].append(row)
    if not groups:
        raise ValueError('未找到 rank 日志')
    summary,packets,batches,tails,stages=[],[],[],[],[]
    for case,ranks in groups.items():
        cfg=ranks[0][0]
        world=cfg['config']['world']
        if set(ranks)!=set(range(world)):
            raise ValueError('缺少 rank '+case)
        for records in ranks.values():
            if records[-1]['kind']!='validated' or records[0]['config']!=cfg['config']:
                raise ValueError('未通过校验 '+case)
            if len(records)!=len(ranks[0]):
                raise ValueError('采样数不一致')
        times=[]
        peaks=defaultdict(list)
        for i,first in enumerate(ranks[0][1:-1],1):
            rows={r:data[i] for r,data in ranks.items()}
            if any((r['kind'],r['iteration'],r.get('seed'))!=(first['kind'],first['iteration'],first.get('seed'))
                   for r in rows.values()):
                raise ValueError('轮次不一致')
            if world>1 and (first['kind']!='full' or 'clock' in first) and len({r['clock']['reference_cycle'] for r in rows.values()})!=1:
                raise ValueError('跨 rank 时钟基准不一致 '+case)
            if first['kind']!='trace':
                times.append(max(r['us'] for r in rows.values()))
                sample=first['kind']=='sample'
                starts=[r['start']+r.get('clock',{}).get('offset_cycles',0) for r in rows.values()] if sample else []
                per_rank=[]
                for rank,r in rows.items():
                    clock=r.get('clock',{})
                    stage=dict(case=case,iteration=first['iteration'],rank=rank,
                               clock_error_ns=clock.get('error_bound_cycles',''),
                               release_skew_ns=clock.get('release_skew_cycles',''),
                               start_skew_ns=max(starts)-min(starts) if sample else '')
                    if sample:
                        start=r['start']
                        shift=clock.get('offset_cycles',0)-min(starts)
                        stage['entry_ns']=start+shift
                        for name,field in (('metadata','metadata_end'),('metadata_first','metadata_first'),
                                           ('metadata_cq','metadata_cq'),('shared','shared_end'),
                                           ('submit','submit'),('background','background'),('block0','block0'),
                                           ('block1','block1'),('pre_drain','aiv_end')):
                            t=r.get(field)
                            stage[name+'_us']=(t-start)/1000 if t else ''
                            stage[name+'_aligned_us']=(t+shift)/1000 if t else ''
                        meta,shared=r['metadata_end'],r['shared_end']
                        stage['exposed_us']=max(0,meta-shared)/1000 if shared and meta else ''
                        if shared and r.get('block0') and r.get('block1'):
                            stage['wave_exposed_us']=max(0,max(meta,r['block0'],r['block1'])-shared)/1000
                    per_rank.append(stage)
                stages.extend(per_rank)
                for field in ('submit_aligned_us','block0_aligned_us','block1_aligned_us','metadata_aligned_us','wave_exposed_us'):
                    values=[r[field] for r in per_rank if r.get(field,'')!='']
                    if values:
                        peaks[field].append(max(values))
                continue
            hdr=dict(case=case,iteration=first['iteration'])
            last={}
            for packet in join(rows):
                packets.append(dict(**hdr,**packet))
                key=packet['dst'],packet['block']
                if key not in last or last[key]['complete']<packet['complete']:
                    last[key]=packet
            tails.extend(dict(**hdr,**row) for row in last.values())
            for rank,r in rows.items():
                for b in r['batches']:
                    t=b['ticks']
                    batches.append(dict(**hdr,rank=rank,core=b['core'],qp=b['qp'],stage=b['stage'],
                        wqes=b['wqes'],bb=b['bb'],init_ns=t[1]-t[0],pack_ns=t[2]-t[1],build_ns=t[3]-t[2],
                        per_wqe_ns=(t[3]-t[2])/b['wqes'],gate_ns=b['gate_ns'],
                        publish_ns=t[4]-t[3]-(b['gate_ns'] if b['gate']=='build' else 0),
                        commit_ns=t[5]-t[4]-(b['gate_ns'] if b['gate']!='build' else 0),
                        from_entry_ns=t[5]-r['start']))
        times.sort()
        if len(times)!=cfg['samples']*(2 if cfg['config']['id'].startswith('I-') else 1):
            raise ValueError('正式轮数错误')
        summary.append(dict(case=case,world=world,n=len(times),p50_us=times[ceil(.5*len(times))-1],
                            p95_us=times[ceil(.95*len(times))-1],max_us=times[-1]))
        for field,values in peaks.items():
            values.sort()
            for q in (50,95):
                summary[-1][f'{field[:-3]}_p{q}_us']=values[ceil(q*len(values)/100)-1]
    for name,rows in [('summary',summary),('packets',packets),('batches',batches),('tails',tails),('stages',stages)]:
        table(root/(name+'.csv'),rows)


if __name__=='__main__':
    analyze(Path(sys.argv[1]))
