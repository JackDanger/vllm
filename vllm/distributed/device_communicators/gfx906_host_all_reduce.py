"""One-shot all-reduce through shared pinned host memory, for GPUs that cannot reach each other.

gfx906 boards on PCIe without working P2P or HIP IPC fall back to NCCL's host-staged path, which
costs ~33-56 us per decode-sized collective. Here every rank's kernel writes its partial straight
into one host buffer mapped into all ranks, publishes a per-block epoch flag at system scope, waits
for the other ranks' flags and sums all partials. Slots alternate by epoch parity, so a rank that
races ahead into the next collective cannot overwrite data a slower rank is still reading.

Each block is one wave, so the release on its flag orders every store the block made. Flags are
polled with system-scope atomics: plain loads keep hitting the GPU's L2 copy of the host line and
never see a peer's write. Epochs are 64-bit and never wrap. A peer that never arrives means the
ranks disagree on how many collectives they have run, and every later result would be wrong, so
the kernel traps instead of summing stale data. The bound is minutes, so a rank that is merely
slow (a JIT compile mid-request) is waited for.
"""

import ctypes
import mmap
import os
import uuid

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

MAX_ELEMS = 16384
BLOCK = 1024
SPIN_LIMIT = 1_000_000_000
MAX_BLOCKS = triton.cdiv(MAX_ELEMS, BLOCK)
FLAG_STRIDE = 16
_HIP_HOST_REGISTER_PORTABLE_MAPPED = 0x1 | 0x2


@triton.jit
def _trap(x):
    return tl.inline_asm_elementwise("s_trap 2\n v_mov_b32 $0, $1", "=v,v", [x], dtype=tl.int32,
                                     is_pure=False, pack=1)


@triton.jit
def _host_all_reduce_kernel(inp_ptr, out_ptr, data_ptr, flag_ptr, epoch_ptr, n, rank,
                            WORLD: tl.constexpr, MAX_ELEMS: tl.constexpr, MAX_BLOCKS: tl.constexpr,
                            FLAG_STRIDE: tl.constexpr, BLOCK: tl.constexpr,
                            SPIN_LIMIT: tl.constexpr):
    block = tl.program_id(0)
    epoch = tl.load(epoch_ptr + block) + 1
    offs = block * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    slots = data_ptr + (epoch & 1) * WORLD * MAX_ELEMS
    tl.store(slots + rank * MAX_ELEMS + offs, tl.load(inp_ptr + offs, mask=mask), mask=mask,
             cache_modifier=".wt")
    tl.atomic_xchg(flag_ptr + (rank * MAX_BLOCKS + block) * FLAG_STRIDE, epoch, sem="release", scope="sys")
    missing = 0
    for peer in tl.static_range(WORLD):
        flag = flag_ptr + (peer * MAX_BLOCKS + block) * FLAG_STRIDE
        seen = tl.atomic_add(flag, 0, sem="acquire", scope="sys")
        spins = 0
        while (seen < epoch) & (spins < SPIN_LIMIT):
            seen = tl.atomic_add(flag, 0, sem="acquire", scope="sys")
            spins += 1
        missing += (seen < epoch).to(tl.int32)
    if missing > 0:
        _trap(missing)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for peer in tl.static_range(WORLD):
        acc += tl.load(slots + peer * MAX_ELEMS + offs, mask=mask, other=0.0, cache_modifier=".cv").to(tl.float32)
    tl.store(out_ptr + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)
    tl.store(epoch_ptr + block, epoch)


class _DevicePointer:
    def __init__(self, address: int, dtype: torch.dtype):
        self.address = address
        self.dtype = dtype

    def data_ptr(self) -> int:
        return self.address


def _map_into_device(address: int, size: int) -> int:
    hip = ctypes.CDLL("libamdhip64.so")
    rc = hip.hipHostRegister(ctypes.c_void_p(address), ctypes.c_size_t(size),
                             ctypes.c_uint(_HIP_HOST_REGISTER_PORTABLE_MAPPED))
    if rc != 0:
        raise RuntimeError(f"hipHostRegister failed with {rc}")
    device_address = ctypes.c_void_p()
    rc = hip.hipHostGetDevicePointer(ctypes.byref(device_address), ctypes.c_void_p(address), 0)
    if rc != 0:
        raise RuntimeError(f"hipHostGetDevicePointer failed with {rc}")
    return device_address.value


class HostAllReduce:
    def __init__(self, group: ProcessGroup, device: torch.device):
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        data_bytes = 2 * self.world_size * MAX_ELEMS * 2
        flag_bytes = self.world_size * MAX_BLOCKS * FLAG_STRIDE * 8
        size = data_bytes + flag_bytes
        names = [f"vllm-gfx906-host-ar-{uuid.uuid4().hex}" if self.rank == 0 else None]
        dist.broadcast_object_list(names, src=dist.get_global_rank(group, 0), group=group)
        path = f"/dev/shm/{names[0]}"
        if self.rank == 0:
            with open(path, "wb") as f:
                f.truncate(size)
        dist.barrier(group=group)
        fd = os.open(path, os.O_RDWR)
        self._mapping = mmap.mmap(fd, size)
        os.close(fd)
        dist.barrier(group=group)
        if self.rank == 0:
            os.unlink(path)
        host_address = ctypes.addressof(ctypes.c_char.from_buffer(self._mapping))
        with torch.cuda.device(device):
            device_address = _map_into_device(host_address, size)
            self.epochs = torch.zeros(MAX_BLOCKS, dtype=torch.int64, device=device)
        self._data = _DevicePointer(device_address, torch.float16)
        self._flags = _DevicePointer(device_address + data_bytes, torch.int64)

    def should_use(self, inp: torch.Tensor) -> bool:
        return inp.dtype == torch.float16 and inp.is_contiguous() and inp.numel() <= MAX_ELEMS

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        logger.info_once("gfx906 fast path: host-memory all-reduce for TP collectives up to %d elements",
                         MAX_ELEMS)
        out = torch.empty_like(inp)
        n = inp.numel()
        _host_all_reduce_kernel[(triton.cdiv(n, BLOCK),)](
            inp, out, self._data, self._flags, self.epochs, n, self.rank,
            WORLD=self.world_size, MAX_ELEMS=MAX_ELEMS, MAX_BLOCKS=MAX_BLOCKS,
            FLAG_STRIDE=FLAG_STRIDE, BLOCK=BLOCK, SPIN_LIMIT=SPIN_LIMIT, num_warps=1,
        )
        return out
