#!/usr/bin/env python3
"""Measure pinned host-to-device bandwidth (u) for the Theorem 1 prediction of T_u."""
import json
import os
import sys
import time

import torch

os.sched_setaffinity(0, set(range(32, 64)))  # NUMA node 1, local to GPU 5 and the NVMe
nbytes = int(sys.argv[1])
host = torch.empty(nbytes, dtype=torch.uint8).fill_(1).pin_memory()
dev = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
times = []
for i in range(25):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    dev.copy_(host, non_blocking=True)
    torch.cuda.synchronize()
    if i >= 5:  # first 5 are warm-up
        times.append((time.perf_counter() - t0) * 1e3)
print(json.dumps({"bytes": nbytes, "gpu": torch.cuda.get_device_name(0), "times_ms": times}))
