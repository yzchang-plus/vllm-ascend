#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-process aclrtHostRegisterV2 probe using the real Engram table sizes.

The plain registration sequence (206 GiB, rc=0) and the eight-rank concurrent
variant (probe_host_register_multi.py, 8/8 PASS) both succeed without vLLM,
so the engine failure on the last table must come from other pinned host
memory the engine holds. If driver malloc-host pinned memory and registration
share one per-process budget, the engine's prior usage plus 206 GiB crosses
it while the bare 206 GiB just fits.

This probe registers the four real tables in one process, then measures the
remaining budget with a ladder of extra allocations.

Knobs (all optional):

    PRE_PIN_GIB       allocate this much aclrtMallocHost pinned memory before
                      registering the tables (default 0)
    POST_PIN_MAX_GIB  ladder ceiling after a full pass (default 32)
    POST_PIN_STEP_GIB ladder step size in GiB (default 1)
    LADDER            ladder allocation type: malloc (default), register, none

Run inside the validation container, same environment as the vllm engines:

    cd /vllm-workspace/vllm-ascend/bt_e2e_validation
    ASCEND_RT_VISIBLE_DEVICES=8 python3 probe_host_register.py

Takes several minutes. Everything is freed before exit. Exit code 0 = all
four tables registered.
"""

import ctypes
import mmap
import os
import sys
from multiprocessing import shared_memory
from time import monotonic

import torch
import torch_npu  # noqa: F401

try:
    from vllm_ascend.device.device_op import DeviceOperator

    FLAGS = DeviceOperator.host_register_flags()
except Exception as exc:  # noqa: BLE001 - standalone probe fallback
    print(f"DeviceOperator unavailable ({exc}); using MAPPED|PINNED", flush=True)
    FLAGS = 0x2 | 0x10000000  # ACL_HOST_REG_MAPPED | ACL_HOST_REG_PINNED

# Byte sizes copied from the 04 run log (w4a8 checkpoint, int8 + fp32 scales).
TABLES = [
    ("L1_codes", 98305579008),
    ("L1_scales", 12288197376),
    ("L14_codes", 98308270592),
    ("L14_scales", 12288533824),
]

PRE_PIN_GIB = float(os.environ.get("PRE_PIN_GIB", "0"))
POST_PIN_MAX_GIB = float(os.environ.get("POST_PIN_MAX_GIB", "32"))
POST_PIN_STEP_GIB = float(os.environ.get("POST_PIN_STEP_GIB", "1"))
LADDER = os.environ.get("LADDER", "malloc").lower()


def main() -> int:
    torch.zeros(1, device="npu")  # establish the device context
    print(f"host_register_flags={FLAGS:#x} ladder={LADDER}", flush=True)

    lib = ctypes.CDLL("libascendcl.so")
    lib.aclrtHostRegisterV2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32]
    lib.aclrtHostRegisterV2.restype = ctypes.c_int
    lib.aclrtHostUnregister.argtypes = [ctypes.c_void_p]
    lib.aclrtHostUnregister.restype = ctypes.c_int
    lib.aclrtMallocHost.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint32]
    lib.aclrtMallocHost.restype = ctypes.c_int
    lib.aclrtFreeHost.argtypes = [ctypes.c_void_p]
    lib.aclrtFreeHost.restype = ctypes.c_int

    pinned = []  # (label, pointer) for aclrtMallocHost allocations
    ladder_registered = []  # (label, shm, address) for ladder registrations

    def malloc_pinned(gib: float, label: str) -> bool:
        size = int(gib * 2**30)
        pointer = ctypes.c_void_p()
        rc = lib.aclrtMallocHost(ctypes.byref(pointer), size, 0)
        print(f"malloc_host {label}: {gib:g} GiB rc={rc}", flush=True)
        if rc:
            return False
        ctypes.memset(pointer.value, 0, size)  # fault and pin the pages
        pinned.append((label, pointer))
        return True

    def register_segment(gib: float, label: str) -> bool:
        size = int(gib * 2**30)
        shm = shared_memory.SharedMemory(create=True, size=size)
        try:
            shm.buf.obj.madvise(mmap.MADV_HUGEPAGE, 0, size)
        except (AttributeError, OSError):
            pass
        address = ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(shm.buf)))
        started = monotonic()
        rc = lib.aclrtHostRegisterV2(address, size, FLAGS)
        print(
            f"register {label}: {gib:g} GiB rc={rc} elapsed={monotonic() - started:.1f}s",
            flush=True,
        )
        if rc:
            shm.close()
            shm.unlink()
            return False
        ladder_registered.append((label, shm, address))
        return True

    if PRE_PIN_GIB > 0 and not malloc_pinned(PRE_PIN_GIB, "pre-pin"):
        print("FAILED: pre-pin allocation failed before any registration")
        return 1

    registered = []
    failed = None
    total = 0
    for name, size in TABLES:
        shm = shared_memory.SharedMemory(create=True, size=size)
        try:
            # Same as the product code: ask for shmem THP before registering.
            shm.buf.obj.madvise(mmap.MADV_HUGEPAGE, 0, size)
        except (AttributeError, OSError) as exc:
            print(f"{name}: madvise failed (continuing): {exc}", flush=True)
        address = ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(shm.buf)))
        started = monotonic()
        rc = lib.aclrtHostRegisterV2(address, size, FLAGS)
        elapsed = monotonic() - started
        print(
            f"{name}: {size} bytes ({size / 2**30:.2f} GiB) rc={rc} elapsed={elapsed:.1f}s",
            flush=True,
        )
        if rc:
            failed = (name, rc)
            shm.close()
            shm.unlink()
            break
        total += size
        print(f"cumulative registered: {total / 2**30:.2f} GiB", flush=True)
        registered.append((name, shm, address))

    if failed is None and LADDER != "none" and POST_PIN_MAX_GIB > 0:
        step = POST_PIN_STEP_GIB
        allocate = malloc_pinned if LADDER == "malloc" else register_segment
        capacity = 0.0
        while capacity + step <= POST_PIN_MAX_GIB + 1e-9:
            if allocate(step, f"ladder-{capacity + step:g}GiB"):
                capacity += step
                continue
            print(f"ladder capacity after 206 GiB of tables ≈ {capacity:g} GiB ({LADDER})", flush=True)
            break
        else:
            print(f"ladder capacity after 206 GiB of tables ≥ {capacity:g} GiB ({LADDER}, ceiling)", flush=True)

    for label, pointer in pinned:
        rc = lib.aclrtFreeHost(pointer)
        print(f"free_host {label}: rc={rc}", flush=True)
    for label, shm, address in ladder_registered:
        rc = lib.aclrtHostUnregister(address)
        print(f"unregister {label}: rc={rc}", flush=True)
        shm.close()
        shm.unlink()
    for name, shm, address in registered:
        rc = lib.aclrtHostUnregister(address)
        print(f"unregister {name}: rc={rc}", flush=True)
        shm.close()
        shm.unlink()

    if failed is not None:
        print(f"FAILED at {failed[0]}: cumulative {total / 2**30:.2f} GiB registered, rc={failed[1]}")
        return 1
    print(f"PASS: all four tables registered, {total / 2**30:.2f} GiB total")
    return 0


if __name__ == "__main__":
    sys.exit(main())
