# Source: https://github.com/lulakien/qwen4-35b-a3b-2x3090 (M. Eren Yazicilar, Apache-2.0),
# patches/hostar_ce/cear.py at commit 40e5cb2, unchanged.
"""TP2 all-reduce for LARGE (prefill) tensors through the GPU copy engines, for GPUs without P2P.

Same shared-host-memory idea as hostar.py, but the bulk data moves over the DMA engines instead of SM
loads/stores: each rank splits its partial sum into P pieces and DMAs piece i into its slot of a shared,
cudaHostRegister'ed /dev/shm buffer (D2H on a send stream), then bumps a piece counter there with
cuStreamWriteValue32, ordered after that copy. The peer's recv stream polls the counter with
cuStreamWaitValue32 (GPU front end, no SMs) and DMAs the piece in (H2D) straight into the caller's
output; one add then puts x + peer there (fp32 add, one bf16 rounding -- a+b == b+a, so both ranks get
the same, NCCL-identical sum). With P pieces the D2H of piece i+1 runs while the H2D of piece i is in
flight, so both PCIe directions are busy at once, which is where the win over NCCL's SM-driven ring is.

Eager only: the side-stream semaphores are host-memory waits, so a CUDA graph capture must stay on NCCL
(eligible() returns False while a stream is capturing).

Everything is issued with the driver API on explicit stream handles: two ctypes calls per direction per
piece instead of PyTorch dispatcher round trips, so the host thread stays far ahead of the DMA.

Protocol: both ranks split every collective identically (the plan is a function of nbytes only) and the
peer's piece count tells which piece arrived. Host slots are double-buffered by call parity: when a rank
starts call k+1 its side streams are ordered after all of call k's peer pieces, so the peer had finished
reading our parity-(k+1) slot during call k-1. Counters are 32-bit and compared with >=; they wrap after
4e9 pieces, far beyond a run.
"""
import ctypes
import mmap
import os

import torch

_libcuda = ctypes.CDLL("libcuda.so.1")


def _bind(name, argtypes):
    fn = getattr(_libcuda, name)
    fn.argtypes = argtypes
    fn.restype = ctypes.c_int
    return fn


# cuMemcpyDtoHAsync_v2(void* dstHost, CUdeviceptr srcDevice, size_t, CUstream)
_d2h = _bind("cuMemcpyDtoHAsync_v2",
             [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p])
# cuMemcpyHtoDAsync_v2(CUdeviceptr dstDevice, const void* srcHost, size_t, CUstream)
_h2d = _bind("cuMemcpyHtoDAsync_v2",
             [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p])
# cuMemHostRegister_v2(void* p, size_t, unsigned int flags)
_register = _bind("cuMemHostRegister_v2", [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint])
# cuStreamWriteValue32_v2 / cuStreamWaitValue32_v2(CUstream, CUdeviceptr, cuuint32_t, unsigned)
_write = _bind("cuStreamWriteValue32_v2",
               [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint])
_wait = _bind("cuStreamWaitValue32_v2",
              [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint])
CU_STREAM_WAIT_VALUE_GEQ = 0x0
CU_MEMHOSTREGISTER_PORTABLE = 0x1
CU_MEMHOSTREGISTER_DEVICEMAP = 0x2
FLAG_BYTES = 4096
SUPPORTED = (torch.bfloat16, torch.float16, torch.float32)
PIECE_TARGET = 384 << 10  # bytes per piece before the env piece cap (measured sweet spot)


def shm_size(cap: int) -> int:
    size = FLAG_BYTES + 4 * cap
    return (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE


def create_shm(name: str, cap: int) -> None:
    """Create (zeroed) the shared host buffer; call once, before either rank constructs the class."""
    with open(f"/dev/shm/{name}", "wb") as f:
        f.truncate(shm_size(cap))


class CopyEngineAllReduce:
    """Both ranks construct this with the same shm name, after create_shm().

    cap: largest tensor in bytes (each rank owns 2 slots of cap bytes, one per call parity).
    pieces: max pieces per call (env VLLM_CE_ALLREDUCE_PIECES); a call uses about nbytes /
    PIECE_TARGET of them, never fewer than 2.
    min_bytes: the SM path's cap; smaller tensors are left to it.
    """

    def __init__(self, name: str, rank: int, cap: int, device: torch.device, pieces: int = 10,
                 min_bytes: int = 0):
        self.rank, self.cap, self.device = rank, int(cap), device
        self.pieces = max(2, int(pieces))
        self.min_bytes = int(min_bytes)
        size = shm_size(self.cap)
        fd = os.open(f"/dev/shm/{name}", os.O_RDWR)
        self.mm = mmap.mmap(fd, size)
        os.close(fd)
        self.ptr = ctypes.addressof(ctypes.c_char.from_buffer(self.mm))
        rc = _register(ctypes.c_void_p(self.ptr), size,
                       CU_MEMHOSTREGISTER_DEVICEMAP | CU_MEMHOSTREGISTER_PORTABLE)
        if rc != 0:
            raise RuntimeError(f"cuMemHostRegister({size} B) failed: {rc}")
        # with UVA a registered host address is also its device address
        self.flag_mine = self.ptr + 128 * rank
        self.flag_peer = self.ptr + 128 * (1 - rank)
        self.send_stream = torch.cuda.Stream(device)
        self.recv_stream = torch.cuda.Stream(device)
        self._send_ptr = ctypes.c_void_p(self.send_stream.cuda_stream)
        self._recv_ptr = ctypes.c_void_p(self.recv_stream.cuda_stream)
        self.calls = 0
        self.sent = 0  # pieces sent so far
        self.received = 0  # pieces received so far

    # -- eligibility --------------------------------------------------------------------------
    def eligible(self, x: torch.Tensor) -> bool:
        nbytes = x.numel() * x.element_size()
        return (x.is_cuda and x.device == self.device and x.is_contiguous()
                and x.dtype in SUPPORTED and self.min_bytes < nbytes <= self.cap
                and not torch.cuda.is_current_stream_capturing())

    # -- piece layout -------------------------------------------------------------------------
    def pieces_for(self, nbytes: int) -> int:
        return max(2, min(self.pieces, -(-nbytes // PIECE_TARGET)))

    def _plan(self, nbytes: int) -> list[tuple[int, int]]:
        """(byte offset, nbytes) per piece, 16-byte aligned so the DMAs stay aligned.

        A function of nbytes only, so both ranks always split a collective the same way.
        """
        p = self.pieces_for(nbytes)
        step = -(-nbytes // p)
        step += -step % 16
        plan = []
        off = 0
        while off < nbytes:
            plan.append((off, min(step, nbytes - off)))
            off += step
        return plan

    # -- protocol -----------------------------------------------------------------------------
    def _slot(self, who: int, off: int) -> int:
        return self.ptr + FLAG_BYTES + (who * 2 + self.parity) * self.cap + off

    def begin(self) -> None:
        self.parity = self.calls & 1
        self.calls += 1
        cur = torch.cuda.current_stream(self.device)
        # both side streams ordered after everything the caller had queued (x and out ready, and
        # the peer is done reading this parity's slot -- see the module docstring)
        self.send_stream.wait_stream(cur)
        self.recv_stream.wait_stream(cur)

    def end(self) -> None:
        """The sends must be done before their sources (x) can be recycled."""
        torch.cuda.current_stream(self.device).wait_stream(self.send_stream)

    def all_reduce(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        """out = x + peer(x), bit-identical to NCCL's two-rank sum. `out`, if given, must not alias x."""
        nbytes = x.numel() * x.element_size()
        if nbytes > self.cap:
            raise ValueError(f"ceAR: {nbytes} B tensor exceeds the {self.cap} B cap")
        if out is None:
            out = torch.empty_like(x)
        elif out.data_ptr() == x.data_ptr():
            raise ValueError("ceAR is out-of-place: out must not alias x")
        xp, op = x.data_ptr(), out.data_ptr()
        self.begin()
        # Send before recv, piece by piece: queueing every D2H first would delay the first H2D by
        # the send batch and leave the PCIe read direction idle at the start of the call.
        for off, nb in self._plan(nbytes):
            rc = _d2h(ctypes.c_void_p(self._slot(self.rank, off)), xp + off, nb, self._send_ptr)
            self.sent += 1
            rc |= _write(self._send_ptr, self.flag_mine, self.sent & 0xFFFFFFFF, 0)
            assert rc == 0, f"ceAR send failed: {rc}"
            self.received += 1
            rc = _wait(self._recv_ptr, self.flag_peer, self.received & 0xFFFFFFFF,
                       CU_STREAM_WAIT_VALUE_GEQ)
            rc |= _h2d(op + off, ctypes.c_void_p(self._slot(1 - self.rank, off)), nb,
                       self._recv_ptr)
            assert rc == 0, f"ceAR recv failed: {rc}"
        cur = torch.cuda.current_stream(self.device)
        cur.wait_stream(self.recv_stream)  # every piece is in out
        out.add_(x)  # fp32 add, rounded once: bit-identical to NCCL's two-rank sum
        self.end()
        return out

    # -- [ceAG] all-gather (opt-in, VLLM_CE_ALLGATHER=1): same pieces, slots, counters and parity as all_reduce
    # (both ranks issue the same collectives in the same order), but each H2D lands in the peer's half of the
    # output and this rank's half is a device copy. Pure copies: bit-identical to NCCL's all-gather.
    gather_min = 0

    def eligible_gather(self, x: torch.Tensor) -> bool:
        return (os.environ.get("VLLM_CE_ALLGATHER", "0") == "1" and self.eligible(x)
                and x.numel() * x.element_size() > self.gather_min)

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        """[2, *x.shape] = (rank 0's x, rank 1's x)."""
        nbytes = x.numel() * x.element_size()
        if nbytes > self.cap:
            raise ValueError(f"ceAG: {nbytes} B tensor exceeds the {self.cap} B cap")
        out = torch.empty((2,) + tuple(x.shape), dtype=x.dtype, device=x.device)
        xp, op = x.data_ptr(), out[1 - self.rank].data_ptr()
        self.begin()
        for off, nb in self._plan(nbytes):
            rc = _d2h(ctypes.c_void_p(self._slot(self.rank, off)), xp + off, nb, self._send_ptr)
            self.sent += 1
            rc |= _write(self._send_ptr, self.flag_mine, self.sent & 0xFFFFFFFF, 0)
            assert rc == 0, f"ceAG send failed: {rc}"
            self.received += 1
            rc = _wait(self._recv_ptr, self.flag_peer, self.received & 0xFFFFFFFF,
                       CU_STREAM_WAIT_VALUE_GEQ)
            rc |= _h2d(op + off, ctypes.c_void_p(self._slot(1 - self.rank, off)), nb,
                       self._recv_ptr)
            assert rc == 0, f"ceAG recv failed: {rc}"
        cur = torch.cuda.current_stream(self.device)
        out[self.rank].copy_(x)
        cur.wait_stream(self.recv_stream)
        self.end()
        return out
