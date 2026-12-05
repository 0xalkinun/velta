"""Bit-exact functional simulator for Velta's 16-opcode v0.1 ISA.

Models explicit byte-addressable DRAM and on-chip SRAM scratchpad spaces and
executes decoded 128-bit instruction streams using exact `velta.quant` math.
(Week 3 extends SimStats with cycle-accurate DRAM/SRAM-bank/overlap timing.)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from velta.isa import (
    DMA_OPS,
    Inst,
    MM_ACCUMULATE,
    MM_OUT_FP32,
    MM_SUBFMT_ALT,
    Op,
    PoolOp,
    ReduceOp,
    VecOp,
    decode_program,
)
from velta.quant import (
    BLOCK_NBYTES,
    GROUP_SIZE,
    QuantTensor,
    bf16_bits_to_fp32,
    bf16_round,
    fp32_to_bf16_bits,
    matmul_golden,
    pack_blocks,
    unpack_blocks,
)


@dataclass
class SimStats:
    insts_executed: int = 0
    dma_bytes_read: int = 0
    dma_bytes_written: int = 0
    mac_ops: int = 0
    vec_ops: int = 0


class TileSim:
    """Single-tile Velta functional simulator."""

    def __init__(self, dram_mb: int = 64, sram_kb: int = 4096):
        self.dram = bytearray(dram_mb * 1024 * 1024)
        self.sram = bytearray(sram_kb * 1024)
        self.stats = SimStats()

    # --- Memory helpers ---

    def dram_write(self, addr: int, data: bytes) -> None:
        self.dram[addr : addr + len(data)] = data

    def dram_write_quant(self, addr: int, q: QuantTensor) -> int:
        raw = pack_blocks(q)
        self.dram_write(addr, raw)
        return len(raw)

    def dram_write_bf16(self, addr: int, arr: np.ndarray) -> int:
        raw = np.ascontiguousarray(fp32_to_bf16_bits(arr), dtype="<u2").tobytes()
        self.dram_write(addr, raw)
        return len(raw)

    def dram_read_bf16(self, addr: int, shape: tuple[int, ...]) -> np.ndarray:
        nbytes = int(np.prod(shape)) * 2
        bits = np.frombuffer(self.dram, dtype="<u2", count=nbytes // 2, offset=addr).reshape(shape).copy()
        return bf16_bits_to_fp32(bits)

    def sram_write_bf16(self, addr: int, arr: np.ndarray) -> int:
        raw = np.ascontiguousarray(fp32_to_bf16_bits(arr), dtype="<u2").tobytes()
        self.sram[addr : addr + len(raw)] = raw
        return len(raw)

    def sram_read_bf16(self, addr: int, shape: tuple[int, ...]) -> np.ndarray:
        count = int(np.prod(shape))
        bits = np.frombuffer(self.sram, dtype="<u2", count=count, offset=addr).reshape(shape).copy()
        return bf16_bits_to_fp32(bits)

    def sram_write_fp32(self, addr: int, arr: np.ndarray) -> int:
        raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        self.sram[addr : addr + len(raw)] = raw
        return len(raw)

    def sram_read_fp32(self, addr: int, shape: tuple[int, ...]) -> np.ndarray:
        count = int(np.prod(shape))
        return np.frombuffer(self.sram, dtype="<f4", count=count, offset=addr).reshape(shape).copy()

    # --- Execution engine ---

    def run(self, program: list[Inst] | bytes, *, max_steps: int = 1_000_000) -> SimStats:
        insts = decode_program(program) if isinstance(program, (bytes, bytearray)) else program
        pc = 0
        loop_rem: dict[int, int] = {}
        self.stats = SimStats()

        while 0 <= pc < len(insts):
            if self.stats.insts_executed >= max_steps:
                raise RuntimeError(f"Exceeded max_steps={max_steps} at pc={pc}")
            inst = insts[pc]
            self.stats.insts_executed += 1

            if inst.op == Op.HALT:
                break
            if inst.op == Op.LOOP:
                rem = loop_rem.get(pc, inst.dim0 - 1)
                if rem > 0:
                    loop_rem[pc] = rem - 1
                    pc = inst.dst
                else:
                    loop_rem.pop(pc, None)
                    pc += 1
                continue

            self._exec_one(inst)
            pc += 1

        return self.stats

    def _exec_one(self, inst: Inst) -> None:
        op = inst.op
        if op in DMA_OPS:
            self._exec_dma(inst)
        elif op in (Op.MATMUL_MX4, Op.MATMUL_MX8, Op.MATMUL_BF16):
            self._exec_matmul(inst)
        elif op == Op.VEC_ELEMWISE:
            self._exec_vec_elemwise(inst)
        elif op == Op.VEC_REDUCE:
            self._exec_vec_reduce(inst)
        elif op == Op.ROPE:
            self._exec_rope(inst)
        elif op == Op.CONV_STEP:
            self._exec_conv_step(inst)
        elif op == Op.SSM_STEP:
            self._exec_ssm_step(inst)
        elif op == Op.RESIZE_POOL:
            self._exec_resize_pool(inst)
        elif op == Op.WAIT:
            return
        else:
            raise ValueError(f"Unknown opcode: {op}")

    def _exec_dma(self, inst: Inst) -> None:
        if inst.op == Op.DMA_LOAD:
            n = inst.size
            self.sram[inst.sram_addr : inst.sram_addr + n] = self.dram[inst.dram_addr : inst.dram_addr + n]
            self.stats.dma_bytes_read += n
        elif inst.op == Op.DMA_STORE:
            n = inst.size
            self.dram[inst.dram_addr : inst.dram_addr + n] = self.sram[inst.sram_addr : inst.sram_addr + n]
            self.stats.dma_bytes_written += n
        elif inst.op == Op.DMA_LOAD_2D:
            rows = (inst.size >> 12) & 0xFFF
            cols = inst.size & 0xFFF
            for r in range(rows):
                d_off = inst.dram_addr + r * inst.stride
                s_off = inst.sram_addr + r * cols
                self.sram[s_off : s_off + cols] = self.dram[d_off : d_off + cols]
            self.stats.dma_bytes_read += rows * cols
        elif inst.op == Op.DMA_GATHER:
            n_idx = (inst.size >> 12) & 0xFFF
            row_bytes = inst.size & 0xFFF
            indices = np.frombuffer(self.sram, dtype="<u4", count=n_idx, offset=inst.stride)
            for i, idx in enumerate(indices):
                d_off = inst.dram_addr + int(idx) * row_bytes
                s_off = inst.sram_addr + i * row_bytes
                self.sram[s_off : s_off + row_bytes] = self.dram[d_off : d_off + row_bytes]
            self.stats.dma_bytes_read += n_idx * row_bytes

    def _exec_matmul(self, inst: Inst) -> None:
        m, n, k = inst.dim0, inst.dim1, inst.dim2
        if inst.op == Op.MATMUL_MX4:
            fmt = "int4" if (inst.flags & MM_SUBFMT_ALT) else "mx4"
        elif inst.op == Op.MATMUL_MX8:
            fmt = "int8" if (inst.flags & MM_SUBFMT_ALT) else "mx8"
        else:
            fmt = "bf16"

        a = self.sram_read_bf16(inst.src0, (m, k))
        w_nbytes = (n * k * 2) if fmt == "bf16" else ((n * k) // GROUP_SIZE) * BLOCK_NBYTES[fmt]
        w_q = unpack_blocks(memoryview(self.sram)[inst.src1 : inst.src1 + w_nbytes], fmt, (n, k))
        out = matmul_golden(a, w_q, out_bf16=False)

        if inst.flags & MM_ACCUMULATE:
            out = out + self.sram_read_fp32(inst.dst, (m, n))

        if inst.flags & MM_OUT_FP32:
            self.sram_write_fp32(inst.dst, out)
        else:
            self.sram_write_bf16(inst.dst, out)
        self.stats.mac_ops += m * n * k

    def _exec_vec_elemwise(self, inst: Inst) -> None:
        n_elem = inst.dim0 * max(inst.dim1, 1)
        x = self.sram_read_bf16(inst.src0, (n_elem,))
        sub = VecOp(inst.subop)

        if sub == VecOp.ADD:
            y = x + self.sram_read_bf16(inst.src1, (n_elem,))
        elif sub == VecOp.SUB:
            y = x - self.sram_read_bf16(inst.src1, (n_elem,))
        elif sub == VecOp.MUL:
            y = x * self.sram_read_bf16(inst.src1, (n_elem,))
        elif sub == VecOp.SCALE:
            # 12-bit dim2 stores scale as BF16/FP16? Read 1 BF16 scalar from src1 for exactness!
            scalar = float(self.sram_read_bf16(inst.src1, (1,))[0])
            y = x * scalar
        elif sub == VecOp.SILU:
            y = x / (1.0 + np.exp(-x))
        elif sub == VecOp.GELU:
            y = 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x ** 3))))
        elif sub == VecOp.RELU:
            y = np.maximum(x, 0.0)
        elif sub == VecOp.SIGMOID:
            y = 1.0 / (1.0 + np.exp(-x))
        elif sub == VecOp.EXP:
            y = np.exp(x)
        elif sub == VecOp.COPY:
            y = x
        else:
            raise ValueError(f"Unsupported VecOp: {sub}")

        self.sram_write_bf16(inst.dst, y)
        self.stats.vec_ops += n_elem

    def _exec_vec_reduce(self, inst: Inst) -> None:
        rows, cols = inst.dim0, inst.dim1
        x = self.sram_read_bf16(inst.src0, (rows, cols))
        sub = ReduceOp(inst.subop)

        if sub == ReduceOp.RMSNORM:
            eps = 10.0 ** (-inst.dim2) if inst.dim2 > 0 else 1e-5
            w = self.sram_read_bf16(inst.src1, (cols,))
            inv_rms = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
            y = x * inv_rms * w
            self.sram_write_bf16(inst.dst, y)
        elif sub == ReduceOp.SOFTMAX:
            shifted = x - np.max(x, axis=-1, keepdims=True)
            ex = np.exp(shifted)
            y = ex / np.sum(ex, axis=-1, keepdims=True)
            self.sram_write_bf16(inst.dst, y)
        elif sub == ReduceOp.SUM:
            self.sram_write_bf16(inst.dst, np.sum(x, axis=-1))
        elif sub == ReduceOp.MAX:
            self.sram_write_bf16(inst.dst, np.max(x, axis=-1))
        elif sub == ReduceOp.MEAN:
            self.sram_write_bf16(inst.dst, np.mean(x, axis=-1))
        else:
            raise ValueError(f"Unsupported ReduceOp: {sub}")
        self.stats.vec_ops += rows * cols

    def _exec_rope(self, inst: Inst) -> None:
        # Applies RoPE in-place/out-of-place over [n_heads, head_dim] using precomputed [cos, sin]
        # tables of shape [2, head_dim // 2] at sram[src1] (BF16).
        n_heads, head_dim = inst.dim0, inst.dim1
        half = head_dim // 2
        x = self.sram_read_bf16(inst.src0, (n_heads, head_dim))
        cs = self.sram_read_bf16(inst.src1, (2, half))
        cos_t, sin_t = cs[0][None, :], cs[1][None, :]
        x0, x1 = x[:, :half], x[:, half:]
        out = np.concatenate([x0 * cos_t - x1 * sin_t, x1 * cos_t + x0 * sin_t], axis=-1)
        self.sram_write_bf16(inst.dst, out)
        self.stats.vec_ops += n_heads * head_dim

    def _exec_conv_step(self, inst: Inst) -> None:
        # Causal depthwise 1D short-conv step (LFM2 / Qwen3.5):
        #   src0: x[C] (BF16)
        #   src1: w[C, K] (BF16) followed immediately by persistent state[C, K-1] (BF16)
        #   dst : y[C] (BF16), updates state in-place.
        c, k = inst.dim0, inst.dim1
        x = self.sram_read_bf16(inst.src0, (c, 1))
        w = self.sram_read_bf16(inst.src1, (c, k))
        st_addr = inst.src1 + c * k * 2
        state = self.sram_read_bf16(st_addr, (c, k - 1)) if k > 1 else np.zeros((c, 0), dtype=np.float32)
        window = np.concatenate([state, x], axis=1)  # [C, K]
        y = np.sum(window * w, axis=1)
        if k > 1:
            self.sram_write_bf16(st_addr, window[:, 1:])
        self.sram_write_bf16(inst.dst, y)
        self.stats.vec_ops += c * k

    def _exec_ssm_step(self, inst: Inst) -> None:
        # Gated linear recurrence step in SRAM (FP32 state, BF16 I/O):
        #   src0: packed [x(D), decay(D), b(D), c(D)] (4 * D BF16)
        #   src1: persistent state[D] (FP32, updated in-place)
        #   dst : y[D] (BF16)
        d = inst.dim0
        params = self.sram_read_bf16(inst.src0, (4, d))
        x, decay, b, c = params[0], params[1], params[2], params[3]
        h = self.sram_read_fp32(inst.src1, (d,))
        h_new = decay * h + b * x
        y = c * h_new
        self.sram_write_fp32(inst.src1, h_new)
        self.sram_write_bf16(inst.dst, y)
        self.stats.vec_ops += 3 * d

    def _exec_resize_pool(self, inst: Inst) -> None:
        # 2D spatial pool/resize on [H, W] single-channel tile (extendable by looping over C).
        h, w, k = inst.dim0, inst.dim1, max(inst.dim2, 1)
        x = self.sram_read_bf16(inst.src0, (h, w))
        sub = PoolOp(inst.subop)
        if sub in (PoolOp.MAXPOOL, PoolOp.AVGPOOL):
            oh, ow = h // k, w // k
            view = x[: oh * k, : ow * k].reshape(oh, k, ow, k)
            y = np.max(view, axis=(1, 3)) if sub == PoolOp.MAXPOOL else np.mean(view, axis=(1, 3))
        elif sub == PoolOp.BILINEAR:
            # 2x upsample (k=scale factor) via exact bilinear interpolation
            oh, ow = h * k, w * k
            ry = np.linspace(0, h - 1, oh, dtype=np.float32)
            rx = np.linspace(0, w - 1, ow, dtype=np.float32)
            y0 = np.floor(ry).astype(np.int32)
            x0 = np.floor(rx).astype(np.int32)
            y1 = np.minimum(y0 + 1, h - 1)
            x1 = np.minimum(x0 + 1, w - 1)
            wy = (ry - y0)[:, None]
            wx = (rx - x0)[None, :]
            y = (
                (1 - wy) * (1 - wx) * x[y0[:, None], x0[None, :]]
                + (1 - wy) * wx * x[y0[:, None], x1[None, :]]
                + wy * (1 - wx) * x[y1[:, None], x0[None, :]]
                + wy * wx * x[y1[:, None], x1[None, :]]
            )
        else:
            raise ValueError(f"Unsupported PoolOp: {sub}")
        self.sram_write_bf16(inst.dst, y)
        self.stats.vec_ops += int(y.size)
