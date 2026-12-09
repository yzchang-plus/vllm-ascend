#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Multi-rank concurrent host-register probe (no vLLM).

The single-process probe registered all four Engram tables (206 GiB) on one
device. The engine run failed on the last table (rc=207001) with eight ranks
registering the same shared segments. This probe replicates the SharedUvaBuffer
pattern without vLLM: the parent creates the four shared segments; eight child
processes, each pinned to its own NPU card, attach and register them one table
at a time with a barrier after each table, exactly like the engine's collective
registration sequence.

Run inside the validation container:

    cd /vllm-workspace/vllm-ascend/bt_e2e_validation
    python3 probe_host_register_multi.py

Defaults: PROBE_RANKS=8, PROBE_CARD_BASE=8 (cards 8..15), so it needs the back
eight NPUs and ~206 GiB of /dev/shm headroom. Takes about ten minutes.
"""

import ctypes
import mmap
import os
import shutil
import subprocess
import sys
import tempfile
import time
from multiprocessing import shared_memory
from pathlib import Path
from time import monotonic
from unittest.mock import patch

TABLES = [
    ("L1_codes", 98305579008),
    ("L1_scales", 12288197376),
    ("L14_codes", 98308270592),
    ("L14_scales", 12288533824),
]

BARRIER_TIMEOUT_S = 900

try:
    from vllm_ascend.device.device_op import DeviceOperator

    FLAGS = DeviceOperator.host_register_flags()
except Exception as exc:  # noqa: BLE001 - standalone probe fallback
    FLAGS = 0x2 | 0x10000000  # ACL_HOST_REG_MAPPED | ACL_HOST_REG_PINNED
    print(f"DeviceOperator unavailable ({exc}); using MAPPED|PINNED", flush=True)


def barrier(barrier_dir: Path, table: str, rank: int, ranks: int) -> None:
    """File barrier: every rank marks completion for this table, then waits."""
    (barrier_dir / f"{table}_{rank}").touch()
    deadline = monotonic() + BARRIER_TIMEOUT_S
    while monotonic() < deadline:
        done = sum(1 for r in range(ranks) if (barrier_dir / f"{table}_{r}").exists())
        if done == ranks:
            return
        time.sleep(0.5)
    raise TimeoutError(f"rank {rank}: barrier for {table} timed out")


def run_child(rank: int, ranks: int, names: list[str], barrier_dir: str) -> int:
    import torch
    import torch_npu  # noqa: F401

    torch.zeros(1, device="npu")  # device context on this rank's card
    print(f"rank {rank}: flags={FLAGS:#x} device ready", flush=True)

    lib = ctypes.CDLL("libascendcl.so")
    lib.aclrtHostRegisterV2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32]
    lib.aclrtHostRegisterV2.restype = ctypes.c_int
    lib.aclrtHostGetDevicePointer.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_uint32,
    ]
    lib.aclrtHostGetDevicePointer.restype = ctypes.c_int
    lib.aclrtHostUnregister.argtypes = [ctypes.c_void_p]
    lib.aclrtHostUnregister.restype = ctypes.c_int

    bdir = Path(barrier_dir)
    abort_file = bdir / "abort"
    attached = []
    failed = None
    total = 0
    try:
        for (name, size), shm_name in zip(TABLES, names):
            # Match SharedUvaBuffer: attach without taking tracker ownership.
            with patch("multiprocessing.resource_tracker.register", lambda *a, **k: None):
                shm = shared_memory.SharedMemory(name=shm_name)
            assert shm.size >= size
            try:
                shm.buf.obj.madvise(mmap.MADV_HUGEPAGE, 0, size)
            except (AttributeError, OSError) as exc:
                print(f"rank {rank} {name}: madvise failed (continuing): {exc}", flush=True)
            address = ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(shm.buf)))
            started = monotonic()
            rc = lib.aclrtHostRegisterV2(address, size, FLAGS)
            elapsed = monotonic() - started
            if rc == 0:
                out = ctypes.c_void_p()
                rc = lib.aclrtHostGetDevicePointer(address, ctypes.byref(out), 0)
            print(
                f"rank {rank} {name}: {size / 2**30:.2f} GiB rc={rc} elapsed={elapsed:.1f}s",
                flush=True,
            )
            if rc:
                abort_file.touch()
                failed = (name, rc)
                barrier(bdir, name, rank, ranks)
                break
            total += size
            print(f"rank {rank} cumulative registered: {total / 2**30:.2f} GiB", flush=True)
            attached.append((name, shm, address))
            barrier(bdir, name, rank, ranks)
            if abort_file.exists():
                print(f"rank {rank}: aborting after {name} (another rank failed)", flush=True)
                break
    finally:
        for name, shm, address in attached:
            rc = lib.aclrtHostUnregister(address)
            print(f"rank {rank} unregister {name}: rc={rc}", flush=True)
            shm.close()

    if failed is not None:
        print(
            f"rank {rank} FAILED at {failed[0]}: cumulative {total / 2**30:.2f} GiB, rc={failed[1]}",
            flush=True,
        )
        return 1
    print(f"rank {rank} PASS: {total / 2**30:.2f} GiB registered", flush=True)
    return 0


def run_parent(ranks: int, card_base: int) -> int:
    segments = [shared_memory.SharedMemory(create=True, size=size) for _, size in TABLES]
    names = [shm.name for shm in segments]
    barrier_dir = tempfile.mkdtemp(prefix="bt_probe_barrier_")
    try:
        env_base = os.environ.copy()
        env_base["PROBE_SEGMENT_NAMES"] = ",".join(names)
        env_base["PROBE_BARRIER_DIR"] = barrier_dir
        env_base["PROBE_RANKS"] = str(ranks)
        procs = []
        for rank in range(ranks):
            env = env_base.copy()
            env["ASCEND_RT_VISIBLE_DEVICES"] = str(card_base + rank)
            procs.append(
                subprocess.Popen(
                    [sys.executable, os.path.abspath(__file__), "--child", str(rank)],
                    env=env,
                )
            )
        codes = [p.wait() for p in procs]
    finally:
        for shm in segments:
            shm.close()
            shm.unlink()
        shutil.rmtree(barrier_dir, ignore_errors=True)
    ok = sum(1 for code in codes if code == 0)
    print(f"ranks passed: {ok}/{ranks}; exit codes: {codes}", flush=True)
    return 0 if ok == ranks else 1


def main() -> int:
    if len(sys.argv) >= 3 and sys.argv[1] == "--child":
        names = os.environ["PROBE_SEGMENT_NAMES"].split(",")
        return run_child(
            int(sys.argv[2]),
            int(os.environ["PROBE_RANKS"]),
            names,
            os.environ["PROBE_BARRIER_DIR"],
        )
    ranks = int(os.environ.get("PROBE_RANKS", "8"))
    card_base = int(os.environ.get("PROBE_CARD_BASE", "8"))
    return run_parent(ranks, card_base)


if __name__ == "__main__":
    sys.exit(main())
