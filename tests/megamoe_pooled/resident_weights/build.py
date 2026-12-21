#!/usr/bin/env python3
"""Offline direct-launch build: host contract test, perf binary, boundary-trace binary."""
import argparse,hashlib,json,os,pathlib,subprocess
p=argparse.ArgumentParser();p.add_argument('--cann',required=True);p.add_argument('--out',required=True);a=p.parse_args()
repo=pathlib.Path(__file__).resolve().parents[3];cann=pathlib.Path(a.cann);out=pathlib.Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True)
base=repo/'tests/megamoe_pooled/resident_weights';env={**os.environ,'CCC_OVERRIDE_OPTIONS':'+-U__cpp_concepts'}
def run(name,args):
 args=[str(x) for x in args];(out/(name+'.command.json')).write_text(json.dumps(args,indent=2))
 r=subprocess.run(args,capture_output=True,env=env);(out/(name+'.stdout')).write_bytes(r.stdout);(out/(name+'.stderr')).write_bytes(r.stderr)
 if r.returncode:raise RuntimeError(json.dumps({'stage':name,'exit':r.returncode,'errors':r.stderr.decode(errors='replace')[-4000:]}))
run('host-contract-build',['g++','-O2','-std=c++20','-I'+str(repo/'deep_gemm/include'),base/'test_contract.cpp','-o',out/'contract'])
run('host-contract',[out/'contract'])
for name,trace in [('resident-perf',0),('resident-trace',1)]:
 run(name+'-compile',[cann/'bin/bisheng','-O2','--npu-arch=dav-3510','--cce-aicore-only','-mllvm','-enable-hiipu-vf-loop-unroll','-mllvm','-cce-aicore-dcpreload-args=false','--cce-disable-vf-stack-reserved-ubuf','-Wno-deprecated-declarations','-std=c++20','-DRESIDENT6_TRACE='+str(trace),'-I'+str(repo/'deep_gemm/include'),'-I'+str(cann/'aarch64-linux/asc/include/adv_api'),'-c',base/'device.asc','-o',out/(name+'.rel.o')])
 run(name+'-link',[cann/'bin/ld.lld','-m','aicorelinux','-Ttext','0','--no-mmap-output-file',out/(name+'.rel.o'),'-o',out/(name+'.o')])
run('host-build',['g++','-O2','-std=c++20','-I'+str(repo/'deep_gemm/include'),'-I'+str(cann/'include'),base/'host.cpp','-L'+str(cann/'lib64'),'-Wl,-rpath,'+str(cann/'lib64'),'-lascendcl','-o',out/'resident-runner'])
manifest={str(f.name):{'bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()} for f in [out/'resident-perf.o',out/'resident-trace.o',out/'resident-runner']}
(out/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps({'status':'PASS','objects':manifest,'npu_workload_started':False}))
