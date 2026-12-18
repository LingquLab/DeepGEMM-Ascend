#!/usr/bin/env python3
"""Build the module-owned contract test and standalone dav-3510 objects."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cann',type=Path,default=Path(os.environ.get('ASCEND_HOME_PATH','/usr/local/Ascend/cann-9.2.1')))
    parser.add_argument('--output',type=Path)
    parser.add_argument('--cpu-only',action='store_true')
    args=parser.parse_args()
    repo=Path(__file__).resolve().parents[2]
    output=(args.output or repo/'build/pooled-weights').resolve();output.mkdir(parents=True,exist_ok=True)
    def run(name,command,timeout=180):
        p=subprocess.run([str(x) for x in command],capture_output=True,timeout=timeout)
        (output/(name+'.stdout')).write_bytes(p.stdout)
        (output/(name+'.stderr')).write_bytes(p.stderr)
        (output/(name+'.command.json')).write_text(json.dumps([str(x) for x in command],indent=2))
        if p.returncode:
            errors=[line[:500] for line in p.stderr.decode(errors='replace').splitlines() if 'error:' in line][:8]
            raise RuntimeError(json.dumps({'stage':name,'exit_code':p.returncode,'errors':errors,'logs':str(output)}))
        return p.stdout
    cxx=shutil.which('g++')
    if not cxx:raise RuntimeError('g++ is required for the host contract test')
    run('contract-compile',[cxx,'-std=c++17','-O2','-Wall','-Wextra','-Werror',
        '-I'+str(repo/'deep_gemm/include'),repo/'tests/pooled_weights/test_contract.cpp','-o',output/'contract-test'])
    contract=json.loads(run('contract-test',[output/'contract-test']).decode())
    assert contract['status']=='PASS'
    objects=[]
    launcher=None
    if not args.cpu_only:
        compiler=args.cann/'bin/bisheng';linker=args.cann/'bin/ld.lld'
        if not compiler.is_file() or not linker.is_file():raise RuntimeError('Selected CANN compiler/linker is absent')
        for part in (256,128,64,None):
            name='weights-default' if part is None else 'weights-k'+str(part)
            rel=output/(name+'.rel.o');binary=output/(name+'.o')
            command=[compiler,'-O2','--npu-arch=dav-3510','--cce-aicore-only',
                '-mllvm','-enable-hiipu-vf-loop-unroll','-mllvm','-cce-aicore-dcpreload-args=false',
                '--cce-disable-vf-stack-reserved-ubuf','-std=c++17',
                *(['-DWEIGHTS_PART_K='+str(part)] if part is not None else []),'-I'+str(repo/'deep_gemm/include'),
                '-I'+str(args.cann/'aarch64-linux/asc/include/adv_api'),
                repo/'tests/pooled_weights/device.asc','-o',rel]
            run(name+'-compile',command)
            run(name+'-link',[linker,'-m','aicorelinux','-Ttext','0','--no-mmap-output-file',rel,'-o',binary])
            objects.append({'part_k':part if part is not None else 128,'default_entry':part is None,'path':str(binary),'bytes':binary.stat().st_size,
                'sha256':hashlib.sha256(binary.read_bytes()).hexdigest()})
        launcher=output/'weights-runner'
        run('runner-compile',[cxx,'-std=c++17','-O2','-Wall','-Wextra','-Werror',
            '-I'+str(repo/'deep_gemm/include'),'-I'+str(args.cann/'include'),
            repo/'tests/pooled_weights/runner.cpp','-L'+str(args.cann/'lib64'),
            '-Wl,-rpath,'+str(args.cann/'lib64'),'-lascendcl','-o',launcher])
    result={'status':'PASS','scope':'Host contract checks only' if args.cpu_only else 'Host contract checks and offline device compile/link only',
        'contract':contract,'objects':objects,'launcher':str(launcher) if launcher else None,
        'launcher_sha256':hashlib.sha256(launcher.read_bytes()).hexdigest() if launcher else None,'architecture':'dav-3510' if objects else None,'npu_workload_started':False}
    if objects:
        default=next(x for x in objects if x['default_entry'])
        explicit=next(x for x in objects if x['part_k']==128 and not x['default_entry'])
        result['default_part_k']=128
        result['default_matches_explicit_k128']=default['sha256']==explicit['sha256']
    (output/'build-result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
