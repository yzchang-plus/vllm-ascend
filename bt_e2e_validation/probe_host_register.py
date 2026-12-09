#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-process aclrtHostRegisterV2 probe using the real Engram table sizes.

Reproduces the exact registration sequence of scenario 04 (four shared tables)
in one process on one device, to locate the failure point observed on A3:

    L1 codes 91.55 GiB rc=0, L1 scales 11.44 GiB rc=0,
    L14 codes 91.56 GiB rc=0, L14 scales 11.44 GiB rc=207001 (all ranks)

Run inside the validation container, same environment as the vllm engines:

    cd /vllm-workspace/vllm-ascend/bt_e2e_validation
    ASCEND_RT_VISIBLE_DEVICES=8 python3 probe_host_register.py

Takes several minutes (tmpfs pages are zeroed on first touch). Segments are
unregistered and unlinked before exit. Exit code 0 = all four tables
registered by a single process.
"""

import ctypes
import mmap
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


def main() -> int:
    torch.zeros(1, device="npu")  # establish the device context
    print(f"host_register_flags={FLAGS:#x}", flush=True)

    lib = ctypes.CDLL("libascendcl.so")
    lib.aclrtHostRegisterV2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32]
    lib.aclrtHostRegisterV2.restype = ctypes.c_int
    lib.aclrtHostUnregister.argtypes = [ctypes.c_void_p]
    lib.aclrtHostUnregister.restype = ctypes.c_int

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
