"""One-shot all-reduce through shared pinned host memory, for GPUs that cannot reach each other.

gfx906 boards on PCIe without working P2P or HIP IPC fall back to NCCL's host-staged path, which
costs ~33-56 us per decode-sized collective. Here every rank's kernel writes its partial straight
into one host buffer mapped into all ranks, publishes a per-block epoch flag at system scope, waits
for every rank's flag and sums all partials in rank order. It polls all ranks' flags with one vector of
atomics and reads all their partials with one load, since one rank after another cost a PCIe round
trip each (28 against 24 us for a 4-row verify). Slots alternate by epoch parity, so a rank that
races ahead into the next collective cannot overwrite data a slower rank is still reading.

Each block is one wave, so the release on its flag orders every store the block made. Flags are
polled with system-scope atomics: plain loads keep hitting the GPU's L2 copy of the host line and
never see a peer's write. Each flag word also carries the low half of the epoch and an integer
checksum of the block, one word per parity, so a reader that loads data that is not what its writer
published re-reads it with system-scope atomics until it agrees, counting each retry: the count is
the direct evidence for or against a stale or late partial. Epochs are 64-bit and never wrap. A peer that never arrives means the
ranks disagree on how many collectives they have run, and every later result would be wrong, so
the kernel traps instead of summing stale data. The bound is minutes, so a rank that is merely
slow (a JIT compile mid-request) is waited for. The buffer is locked in RAM: it is registered with
the GPU driver but not pinned, and kswapd swapping one of its pages out makes KFD stop every
queue until the mapping is restored, which stalled decode for tens of seconds under memory pressure.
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

MAX_ELEMS = 32 * 3072
BLOCK = 1024
SPIN_LIMIT = 1_000_000_000
RETRY_LIMIT = 100_000
_RETRIES: dict[int, torch.Tensor] = {}
MAX_BLOCKS = triton.cdiv(MAX_ELEMS, BLOCK)
FLAG_STRIDE = 16
_HIP_HOST_REGISTER_PORTABLE_MAPPED = 0x1 | 0x2


@triton.jit
def _trap(x):
    return tl.inline_asm_elementwise("s_trap 2\n v_mov_b32 $0, $1", "=v,v", [x], dtype=tl.int32,
                                     is_pure=False, pack=1)


@triton.jit
def _word_sums(parts, axis: tl.constexpr, IS_FP32: tl.constexpr):
    if IS_FP32:
        total = tl.sum(parts.to(tl.int32, bitcast=True).to(tl.int64), axis=axis)
    else:
        total = tl.sum(parts.to(tl.int16, bitcast=True).to(tl.int32), axis=axis).to(tl.int64)
    return total


@triton.jit
def _atomic_read(slot_ptr, block, n, BLOCK: tl.constexpr):
    offs = block * BLOCK + tl.arange(0, BLOCK)
    pairs = block * (BLOCK // 2) + tl.arange(0, BLOCK // 2)
    words = slot_ptr.to(tl.pointer_type(tl.int32)) + pairs
    v = tl.atomic_add(words, tl.zeros((BLOCK // 2,), dtype=tl.int32), mask=pairs * 2 < n,
                      sem="acquire", scope="sys")
    lo = (v & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
    hi = ((v >> 16) & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
    return tl.where(offs < n, tl.reshape(tl.join(lo, hi), (BLOCK,)), 0.0)


@triton.jit
def _host_all_reduce_kernel(inp_ptr, out_ptr, data_ptr, flag_ptr, epoch_ptr, retries_ptr, n, rank,
                                     WORLD: tl.constexpr, WORLD_POW2: tl.constexpr, MAX_ELEMS: tl.constexpr,
                                     MAX_BLOCKS: tl.constexpr, FLAG_STRIDE: tl.constexpr, BLOCK: tl.constexpr,
                                     SPIN_LIMIT: tl.constexpr, RETRY_LIMIT: tl.constexpr,
                                     IS_FP32: tl.constexpr = False):
    block = tl.program_id(0)
    epoch = tl.load(epoch_ptr + block) + 1
    offs = block * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    slots = data_ptr + (epoch & 1) * WORLD * MAX_ELEMS
    mine = tl.load(inp_ptr + offs, mask=mask, other=0.0)
    tl.store(slots + rank * MAX_ELEMS + offs, mine, mask=mask, cache_modifier=".wt")
    tag = epoch & 0xFFFFFFFF
    parity = epoch & 1
    word = (tag << 32) | (_word_sums(mine, 0, IS_FP32) & 0xFFFFFFFF)
    tl.atomic_xchg(flag_ptr + (rank * MAX_BLOCKS + block) * FLAG_STRIDE + parity, word,
                   sem="release", scope="sys")
    peers = tl.arange(0, WORLD_POW2)
    peer_mask = peers < WORLD
    flags = flag_ptr + (peers * MAX_BLOCKS + block) * FLAG_STRIDE + parity
    nothing = tl.zeros((WORLD_POW2,), dtype=tl.int64)
    seen = tl.where(peer_mask, tl.atomic_add(flags, nothing, mask=peer_mask, sem="acquire", scope="sys"),
                    tag << 32)
    spins = 0
    while (tl.sum((((seen >> 32) & 0xFFFFFFFF) != tag).to(tl.int32), axis=0) > 0) & (spins < SPIN_LIMIT):
        seen = tl.where(peer_mask, tl.atomic_add(flags, nothing, mask=peer_mask, sem="acquire", scope="sys"),
                        tag << 32)
        spins += 1
    if tl.sum((((seen >> 32) & 0xFFFFFFFF) != tag).to(tl.int32), axis=0) > 0:
        _trap(spins)
    want = seen & 0xFFFFFFFF
    rows = slots + peers[:, None] * MAX_ELEMS + offs[None, :]
    row_mask = peer_mask[:, None] & mask[None, :]
    parts = tl.load(rows, mask=row_mask, other=0.0, cache_modifier=".cv")
    sums = _word_sums(parts, 1, IS_FP32)
    bad = ((sums & 0xFFFFFFFF) != want) & peer_mask
    tries = 0
    while (tl.sum(bad.to(tl.int32), axis=0) > 0) & (tries < RETRY_LIMIT):
        tl.atomic_add(retries_ptr, 1)
        if IS_FP32:
            words = slots.to(tl.pointer_type(tl.int32)) + peers[:, None] * MAX_ELEMS + offs[None, :]
            v = tl.atomic_add(words, tl.zeros((WORLD_POW2, BLOCK), dtype=tl.int32), mask=row_mask,
                              sem="acquire", scope="sys")
            parts = tl.where(row_mask, v.to(tl.float32, bitcast=True), 0.0)
        else:
            pairs = block * (BLOCK // 2) + tl.arange(0, BLOCK // 2)
            words = (slots.to(tl.pointer_type(tl.int32)) + peers[:, None] * (MAX_ELEMS // 2) + pairs[None, :])
            v = tl.atomic_add(words, tl.zeros((WORLD_POW2, BLOCK // 2), dtype=tl.int32),
                              mask=peer_mask[:, None] & (pairs * 2 < n)[None, :], sem="acquire", scope="sys")
            low = (v & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
            high = ((v >> 16) & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
            parts = tl.where(row_mask, tl.reshape(tl.join(low, high), (WORLD_POW2, BLOCK)), 0.0)
        sums = _word_sums(parts, 1, IS_FP32)
        bad = ((sums & 0xFFFFFFFF) != want) & peer_mask
        tries += 1
    if tl.sum(bad.to(tl.int32), axis=0) > 0:
        _trap(tries)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for peer in tl.static_range(WORLD):
        acc += tl.sum(tl.where(peers[:, None] == peer, parts, 0.0).to(tl.float32), axis=0)
    tl.store(out_ptr + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)
    tl.store(epoch_ptr + block, epoch)


class _DevicePointer:
    def __init__(self, address: int, dtype: torch.dtype):
        self.address = address
        self.dtype = dtype

    def data_ptr(self) -> int:
        return self.address


def _lock_in_ram(address: int, size: int) -> None:
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    if libc.mlock(ctypes.c_void_p(address), ctypes.c_size_t(size)) != 0:
        raise RuntimeError(f"mlock of the {size}-byte host all-reduce buffer failed: "
                           f"{os.strerror(ctypes.get_errno())} (raise the container's memlock limit)")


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
        lane_bytes = data_bytes + flag_bytes
        size = 2 * lane_bytes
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
        _lock_in_ram(host_address, size)
        with torch.cuda.device(device):
            device_address = _map_into_device(host_address, size)
            self._lanes = {
                dtype: (
                    _DevicePointer(device_address + lane * lane_bytes, dtype),
                    _DevicePointer(device_address + lane * lane_bytes + data_bytes, torch.int64),
                    torch.zeros(MAX_BLOCKS, dtype=torch.int64, device=device),
                )
                for lane, dtype in enumerate((torch.float16, torch.float32))
            }
        self.retries = _RETRIES.setdefault(device.index, torch.zeros(1, dtype=torch.int64, device=device))

    def should_use(self, inp: torch.Tensor) -> bool:
        limit = {torch.float16: MAX_ELEMS, torch.float32: MAX_ELEMS // 2}.get(inp.dtype, 0)
        return inp.is_contiguous() and inp.numel() <= limit

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        logger.info_once("gfx906 fast path: host-memory all-reduce for TP collectives up to %d elements",
                         MAX_ELEMS)
        out = torch.empty_like(inp)
        n = inp.numel()
        is_fp32 = inp.dtype == torch.float32
        data, flags, epochs = self._lanes[inp.dtype]
        _host_all_reduce_kernel[(triton.cdiv(n, BLOCK),)](
            inp, out, data, flags, epochs, self.retries, n,
            self.rank, WORLD=self.world_size, WORLD_POW2=triton.next_power_of_2(self.world_size),
            MAX_ELEMS=MAX_ELEMS // 2 if is_fp32 else MAX_ELEMS, MAX_BLOCKS=MAX_BLOCKS, FLAG_STRIDE=FLAG_STRIDE,
            BLOCK=BLOCK, SPIN_LIMIT=SPIN_LIMIT, RETRY_LIMIT=RETRY_LIMIT, IS_FP32=is_fp32, num_warps=1,
        )
        return out


def checksum_retries(device: torch.device) -> int:
    """Peer blocks this device re-read because their data disagreed with the writer's checksum."""
    retries = _RETRIES.get(device.index)
    return int(retries.item()) if retries is not None else 0
