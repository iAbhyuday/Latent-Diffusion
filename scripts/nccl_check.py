"""Find which NCCL settings let multi-GPU DDP run on this machine.

    python scripts/nccl_check.py            # try every setting, print a table (~2 min on 2 GPUs)
    torchrun --standalone --nproc_per_node 2 scripts/nccl_check.py --worker   # one attempt

Each attempt starts a fresh 2-process group and runs what DDP does first:
a tensor all-reduce, then one DistributedDataParallel backward. An attempt
that does not finish within the timeout is reported as HANG. Use a passing
setting by exporting its env vars before `python main.py fit ...` (and set
TORCH_NCCL_* / NCCL_* in the notebook so the training subprocess inherits
them), or fall back to the gloo backend (see configs/kaggle/_t4x2.yaml).
"""
import argparse
import datetime
import os
import subprocess
import sys
import time

# (label, extra env). NCCL picks a transport between GPUs: peer-to-peer (P2P),
# shared memory (SHM) or sockets (NET). Containers often break P2P/SHM, and
# NCCL >= 2.19's cuMem allocator can hang with older drivers.
ATTEMPTS = [
    ("nccl default", {}),
    ("nccl P2P off", {"NCCL_P2P_DISABLE": "1"}),
    ("nccl cuMem off", {"NCCL_CUMEM_ENABLE": "0"}),
    ("nccl P2P off + cuMem off", {"NCCL_P2P_DISABLE": "1", "NCCL_CUMEM_ENABLE": "0"}),
    ("nccl P2P+SHM off (sockets)", {"NCCL_P2P_DISABLE": "1", "NCCL_SHM_DISABLE": "1"}),
    ("nccl P2P+SHM+IB off, cuMem off", {"NCCL_P2P_DISABLE": "1", "NCCL_SHM_DISABLE": "1",
                                         "NCCL_IB_DISABLE": "1", "NCCL_CUMEM_ENABLE": "0"}),
    ("gloo backend", {"CHECK_BACKEND": "gloo"}),
]


def worker():
    import torch
    import torch.distributed as dist

    backend = os.environ.get("CHECK_BACKEND", "nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend, timeout=datetime.timedelta(seconds=60))
    rank = dist.get_rank()
    start = time.time()

    x = torch.full((1 << 20,), float(rank + 1), device="cuda")
    dist.all_reduce(x)
    torch.cuda.synchronize()
    expected = sum(range(1, dist.get_world_size() + 1))
    allreduce_ok = bool(torch.allclose(x, torch.full_like(x, float(expected))))

    model = torch.nn.parallel.DistributedDataParallel(torch.nn.Linear(256, 256).cuda(), device_ids=[local_rank])
    model(torch.randn(32, 256, device="cuda")).sum().backward()
    torch.cuda.synchronize()
    dist.barrier()
    if rank == 0:
        print(f"RESULT allreduce_ok={allreduce_ok} ddp_backward_ok=True seconds={time.time() - start:.2f}", flush=True)
    dist.destroy_process_group()


def environment_report():
    import torch

    print(f"torch {torch.__version__} | CUDA {torch.version.cuda} | NCCL {'.'.join(map(str, torch.cuda.nccl.version()))}")
    print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    for cmd in (["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                ["nvidia-smi", "topo", "-m"], ["df", "-h", "/dev/shm"]):
        try:
            print(subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip())
        except Exception as err:  # tool missing: not fatal
            print(f"({' '.join(cmd)}: {err})")


def matrix(timeout: int, nproc: int):
    environment_report()
    results = []
    for label, extra in ATTEMPTS:
        env = {**os.environ, **extra, "NCCL_DEBUG": "WARN"}
        cmd = ["torchrun", "--standalone", f"--nproc_per_node={nproc}", os.path.abspath(__file__), "--worker"]
        start = time.time()
        try:
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
            out = proc.stdout + proc.stderr
            line = next((l for l in out.splitlines() if l.startswith("RESULT")), "")
            status = "OK" if proc.returncode == 0 and "allreduce_ok=True" in line else f"FAIL (exit {proc.returncode})"
            detail = line or (out.strip().splitlines() or [""])[-1]
        except subprocess.TimeoutExpired:
            subprocess.run(["pkill", "-f", "nccl_check.py --worker"], capture_output=True)
            status, detail = "HANG", f"no result after {timeout}s"
        results.append((label, extra, status, f"{time.time() - start:.0f}s", detail))
        print(f"{status:<14} {label}", flush=True)

    print("\n| setting | env | result | time |\n|---|---|---|---|")
    for label, extra, status, took, _ in results:
        env_text = " ".join(f"{k}={v}" for k, v in extra.items()) or "-"
        print(f"| {label} | `{env_text}` | {status} | {took} |")
    passing = [(label, extra) for label, extra, status, *_ in results if status == "OK"]
    if passing:
        label, extra = passing[0]
        print(f"\nFirst working setting: {label}  ->  " + (" ".join(f"export {k}={v}" for k, v in extra.items()) or "(no env vars needed)"))
    else:
        print("\nNothing worked: multi-GPU is unavailable in this environment; train on one GPU.")
    return passing


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--worker", action="store_true", help="internal: run one attempt under torchrun")
    parser.add_argument("--timeout", type=int, default=90, help="seconds before an attempt counts as a hang")
    parser.add_argument("--nproc", type=int, default=2)
    args = parser.parse_args()
    if args.worker:
        worker()
    else:
        sys.exit(0 if matrix(args.timeout, args.nproc) else 1)
