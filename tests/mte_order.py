"""Run inside the working develop/main DeepGEMM environment, one process per NPU.

torchrun --standalone --nproc-per-node=2 tests/mte_order.py
32P shared-counter run on each of four nodes (set NODE_RANK and MASTER_ADDR)
    torchrun --nnodes=4 --nproc-per-node=8 --node-rank=$NODE_RANK --master-addr=$MASTER_ADDR tests/mte_order.py --lanes 16 --rounds 512 --modes C1 FAN1 FAN8 FAN16
For cross-rack testing run on both hosts with the same master address:
torchrun --nnodes=2 --nproc-per-node=1 --node-rank=$NODE_RANK \
  --master-addr=$MASTER_ADDR --master-port=29500 tests/mte_order.py --lanes 16 --rounds 32
A2: MTE3->S + DSB, scalar Ready. A3: PIPE_ALL, scalar Ready.
A4: PIPE_ALL, MTE3 Ready (128B). B2/C1: separate publisher after a local
MTE3 store/atomic increment. FAN1/FAN8/FAN16: one shared local Atomic Add counter and one publisher per
sending rank. --rounds counts rows per lane and must divide into whole batches.
"""
import argparse
import ctypes as C
import os
from pathlib import Path
import subprocess
import tempfile
from datetime import timedelta

BASE = ('A2', 'A3', 'A4', 'B2', 'C1')
MODES = BASE + ('FAN1', 'FAN8', 'FAN16')
WORDS = 7168 // 4
CYCLES_PER_US = 1000.0


class Args(C.Structure):
    _fields_ = [(name, C.c_void_p) for name in ('local', 'peer', 'rows', 'completed', 'timings')] + [
        (name, C.c_uint32) for name in ('rank', 'mode', 'lanes', 'rounds')]


def timing_stride(epochs):
    return ((epochs + 63) // 64) * 64


def summarize_timings(raw_cycles, completed_rows, batch, epochs):
    samples = []
    for lane, rows_done in enumerate(completed_rows):
        done_batches = max(0, min(rows_done // batch, epochs))
        if done_batches:
            samples.extend(int(x) for x in raw_cycles[lane, :done_batches])
    if not samples:
        return None
    samples.sort()
    k = len(samples)
    def pct(p):
        idx = min(k - 1, int((k - 1) * p))
        return samples[idx] / CYCLES_PER_US
    return dict(
        count=k,
        min_us=samples[0] / CYCLES_PER_US,
        p50_us=pct(0.50),
        p95_us=pct(0.95),
        p99_us=pct(0.99),
        max_us=samples[-1] / CYCLES_PER_US,
        mean_us=(sum(samples) / k) / CYCLES_PER_US,
    )


def save_timings(out_dir, prefix, mode, rank, raw_cycles, completed_rows, batch, epochs):
    if not out_dir:
        return
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)
    csv_path = path / f'{prefix}_{mode}_rank{rank:02d}.csv'
    with csv_path.open('w', encoding='utf-8') as f:
        f.write('lane,batch_idx,cycles,us\n')
        for lane, rows_done in enumerate(completed_rows):
            done_batches = max(0, min(rows_done // batch, epochs))
            for b in range(done_batches):
                cyc = int(raw_cycles[lane, b])
                f.write(f'{lane},{b},{cyc},{cyc / CYCLES_PER_US:.3f}\n')


def build(directory, source=__file__):
    src = Path(source).resolve().with_suffix('.asc')
    sdk = Path(os.environ['ASCEND_HOME_PATH'])
    obj = directory / 'kernel.o'
    binary = directory / 'probe.o'
    subprocess.run([sdk / 'bin/bisheng', '-O2', '--npu-arch=dav-3510', '--cce-aicore-only',
                    '--cce-disable-vf-stack-reserved-ubuf', '-std=c++17',
                    '-I', src.parents[1] / 'deep_gemm/include',
                    '-I', sdk / 'aarch64-linux/asc/include/adv_api',
                    '-I', sdk / 'aarch64-linux/include/ascendc/include/adv_api',
                    src, '-o', obj], check=True)
    subprocess.run([sdk / 'bin/ld.lld', '-m', 'aicorelinux', '-Ttext', '0',
                    '--no-mmap-output-file', '-o', binary, obj], check=True)
    return binary


def check(rc):
    if rc:
        raise RuntimeError(f'ACL error {rc}')


def validate(rows, expected, lanes, completed):
    bad_rows = 0
    histogram = [0] * 14
    first = None
    for lane, count in enumerate(completed):
        for e in range(count):
            start = (e * lanes + lane) * WORDS
            if rows[start:start + WORDS] == expected[start:start + WORDS]:
                continue
            bad_rows += 1
            for block in range(14):
                i = start + block * 128
                if rows[i:i + 128] != expected[i:i + 128]:
                    histogram[block] += 1
                    if first is None:
                        j = next(j for j in range(i, i + 128) if rows[j] != expected[j])
                        first = dict(epoch=e + 1, lane=lane, block=block, word=j - start,
                                     expected=expected[j], actual=rows[j])
    return bad_rows, histogram, first


def run(opts, binary):
    import torch
    import torch_npu  # noqa: F401
    import torch.distributed as dist
    from deep_gemm import _C

    torch.npu.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('hccl', timeout=timedelta(seconds=90))
    rank = dist.get_rank()
    acl = C.CDLL('libascendcl.so')
    ptr, u32 = C.c_void_p, C.c_uint32
    acl.aclrtBinaryLoadFromFile.argtypes = [C.c_char_p, ptr, C.POINTER(ptr)]
    acl.aclrtBinaryGetFunction.argtypes = [ptr, C.c_char_p, C.POINTER(ptr)]
    acl.aclrtLaunchKernelWithHostArgs.argtypes = [ptr, u32, ptr, ptr, ptr, u32, ptr, u32]
    acl.aclrtBinaryUnLoad.argtypes = [ptr]
    handle, kernel = ptr(), ptr()
    failed = False
    try:
        world = dist.get_world_size()
        if world not in (2, 32):
            raise ValueError('requires 2 or 32 ranks')
        half = world // 2
        role = rank // half
        peer = rank ^ half
        check(acl.aclrtBinaryLoadFromFile(os.fsencode(binary), None, C.byref(handle)))
        check(acl.aclrtBinaryGetFunction(handle, b'mte_order_probe', C.byref(kernel)))
        error = torch.zeros(1, dtype=torch.int32, device='npu')
        dist.all_reduce(error)
        torch.npu.synchronize()
        host_group = dist.new_group(backend="gloo")
        dist.barrier(group=host_group)
        comm = dist.group.WORLD._get_backend(torch.device('npu')).get_hccl_comm_name(rank)
        n, rounds = opts.lanes, opts.rounds
        stride = n * (7168 * 16 + 3 * 512)
        # Disjoint workspaces avoid delayed traffic from a previous mode.
        buf = _C.SymmBuffer(rank, world, comm, len(MODES) * stride)
        buf.buffer.zero_()
        if any(not p or p % 512 for p in buf.buffer_ptrs):
            raise RuntimeError('UBMEM address not 512B aligned')
        expected = torch.arange(1, 1 + n * rounds * WORDS, dtype=torch.int32)
        expected += (rank % half) * n * rounds * WORDS
        rows = expected.to('npu') if role == 0 else torch.empty_like(expected, device='npu')
        if role == 1:
            print(f'MTE UBMEM {peer} -> {rank}, lanes={n} rounds={rounds} bytes=7168', flush=True)
        for mode in opts.modes:
            number = MODES.index(mode)
            blocks = 2 * n if role == 0 and mode in ('B2', 'C1') else n
            if mode.startswith("FAN") and role == 0:
                blocks = n + 1
            batch = int(mode[3:]) if mode.startswith("FAN") else 1
            epochs = rounds // batch
            t_stride = timing_stride(epochs)
            completed = torch.full((blocks, 128), -1, dtype=torch.int32, device='npu')
            timings = torch.zeros((n, t_stride), dtype=torch.int64, device='npu') if role == 0 else None
            if role == 1:
                rows.zero_()
            args = Args(buf.buffer_ptrs[rank] + number * stride, buf.buffer_ptrs[peer] + number * stride,
                        rows.data_ptr(), completed.data_ptr(),
                        timings.data_ptr() if timings is not None else 0,
                        role, number, n, rounds)
            torch.npu.synchronize()
            dist.barrier()
            stream = C.c_void_p(torch.npu.current_stream().npu_stream)
            check(acl.aclrtLaunchKernelWithHostArgs(kernel, blocks, stream, None,
                                                    C.byref(args), C.sizeof(args), None, 0))
            torch.npu.synchronize()
            counts = completed.cpu()[:, 0].tolist()
            timeouts = [(i, c) for i, c in enumerate(counts) if c != rounds]
            if timeouts:
                print(f'{mode} rank={rank} incomplete (AIV, rounds)={timeouts}', flush=True)
            if role == 0:
                raw_t = timings.cpu().numpy()
                stats = summarize_timings(raw_t, counts[:n], batch, epochs)
                save_timings(opts.save_timings_dir, 'mte_order', mode, rank, raw_t, counts[:n], batch, epochs)
                if stats:
                    sync_tag = 'pipe_all' if mode in ('A3', 'A4') else 'mte3_s'
                    print(f'{mode} {sync_tag} pair={rank}->{peer} batches={stats["count"]} batch={batch} '
                          f'min={stats["min_us"]:.3f}us p50={stats["p50_us"]:.3f}us p95={stats["p95_us"]:.3f}us '
                          f'p99={stats["p99_us"]:.3f}us max={stats["max_us"]:.3f}us mean={stats["mean_us"]:.3f}us',
                          flush=True)
            bad = 0
            if role == 1:
                bad, hist, first = validate(memoryview(rows.cpu().numpy()), memoryview(expected.numpy()), n,
                                            [max(0, min(c, rounds)) for c in counts])
                print(f'{mode} pair={peer}->{rank} samples={sum(max(0, c) for c in counts)} bad_rows={bad} '
                      f'bad_by_512B={hist} first={first}', flush=True)
            error.fill_(int(bool(timeouts or bad)))
            dist.all_reduce(error)
            failed |= bool(error.item())
    finally:
        if handle.value:
            check(acl.aclrtBinaryUnLoad(handle))
        dist.destroy_process_group()
    return int(failed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--lanes', type=int, default=16)
    parser.add_argument('--rounds', type=int, default=32)
    parser.add_argument('--modes', nargs='+', choices=MODES, default=BASE)
    parser.add_argument('--save-timings-dir', default=os.getenv('MTE_TIMINGS_DIR', ''))
    opts = parser.parse_args()
    if not 1 <= opts.lanes <= 32 or not 1 <= opts.rounds <= 1024:
        parser.error('use 1..32 lanes and 1..1024 rounds')
    if any(opts.rounds % int(m[3:]) for m in opts.modes if m.startswith("FAN")):
        parser.error("rounds must be divisible by each batch size")
    if len(set(opts.modes)) != len(opts.modes):
        parser.error('choose each mode only once')
    with tempfile.TemporaryDirectory() as tmp:
        raise SystemExit(run(opts, os.getenv("MTE_BINARY") or build(Path(tmp))))
