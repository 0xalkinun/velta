"""Three-pass deterministic Velta tile compiler & static 0-bank-conflict verifier.

Passes:
  1. pass_fuse_and_quantize : strict-SSA check, auto G=32 quantization, SwiGLU /
                              linear+act fusion, RMSNorm prefetch & in-place add hints.
  2. pass_allocate_sram     : liveness-driven 64B-aligned static 8-bank SRAM allocator
                              with interval reuse, coalescing, and bank isolation.
  3. compile_graph          : dual-regime auto-tiler (decode GEMV + prefill 2D GEMM)
                              and double-buffered async DMA scheduler emitting frozen
                              v0.1 16-opcode ISA, proved bank-conflict-free at compile time.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
import itertools
import math
from typing import Any, Literal
import numpy as np

from velta.schedule import (
    DoubleBufferScheduler, FlashAttnPrefillSRAM, FlashAttnSRAM, SRAMPlan, _align, _matmul_op_and_flags,
    _row_bytes, alloc_flash_attn_prefill_sram, alloc_flash_attn_sram, build_flash_attn_consts,
    build_flash_attn_prefill_consts, emit_tiled_flash_attention, emit_tiled_flash_attention_prefill,
)
from velta.ir import IRGraph, IRNode, TensorSpec, default_weight_fmt
from velta.isa import (
    DMA_OPS, FMT_TO_CODE, Inst, MM_ACCUMULATE, MM_OUT_FP32, MM_SRC1_FP32,
    MM_SUBFMT_ALT, MM_TRANSPOSE_B, Op, PoolOp, ReduceOp, VEC_DST_FP32,
    VEC_SRC0_FP32, VEC_SRC1_FP32, WAIT_ALL, WAIT_COMP, WAIT_DMA, VecOp,
    decode_program, encode_program, wait_comp, wait_dma,
)
from velta.quant import (
    BLOCK_NBYTES, GROUP_SIZE, QuantTensor, bf16_bits_to_fp32, fp32_to_bf16_bits,
    pack_blocks, quantize,
)
from velta.runtime import ExecResult, VeltaBackend
from velta.sim import EDGE_LPDDR5X_CFG, TileConfig, TileSim

_LIN_LIKE_OPS = ("linear", "fused_linear_act", "fused_swiglu", "fused_rmsnorm_linear")
_PREFETCH_BARRIERS = frozenset((*_LIN_LIKE_OPS, "conv2d", "gather_linear", "gather", "flash_attn", "paged_attn", "custom_kernel"))
_W_IDX: dict[str, tuple[int, ...]] = {
    "linear": (1,), "fused_linear_act": (1,), "conv2d": (1,),
    "gather_linear": (1,), "fused_swiglu": (1, 2, 3), "fused_rmsnorm_linear": (2,),
}
_EW_MAP = {
    "add": VecOp.ADD, "sub": VecOp.SUB, "mul": VecOp.MUL, "scale": VecOp.SCALE,
    "silu": VecOp.SILU, "gelu": VecOp.GELU, "relu": VecOp.RELU,
    "sigmoid": VecOp.SIGMOID, "exp": VecOp.EXP, "copy": VecOp.COPY,
}
_RED_MAP = {"rmsnorm": ReduceOp.RMSNORM, "softmax": ReduceOp.SOFTMAX, "sum": ReduceOp.SUM, "max": ReduceOp.MAX, "mean": ReduceOp.MEAN}
_POOL_MAP = {"maxpool": PoolOp.MAXPOOL, "avgpool": PoolOp.AVGPOOL, "bilinear": PoolOp.BILINEAR}


def _is_32b(dtype: str) -> bool:
    return dtype in ("fp32", "u32")


def _elem_bytes(dtype: str) -> int:
    return 4 if _is_32b(dtype) else 2


def _dma_fmt_code(dtype: str) -> int:
    return int(FMT_TO_CODE["fp32" if _is_32b(dtype) else "bf16"])


def _vec_fp32_flags(s0_dt: str, s1_dt: str | None = None, dst_dt: str | None = None) -> int:
    return (
        (VEC_SRC0_FP32 if _is_32b(s0_dt) else 0)
        | (VEC_SRC1_FP32 if (s1_dt is not None and _is_32b(s1_dt)) else 0)
        | (VEC_DST_FP32 if (dst_dt is not None and _is_32b(dst_dt)) else 0)
    )


def _weight_inputs(node: IRNode) -> tuple[str, ...]:
    return tuple(node.inputs[i] for i in _W_IDX.get(node.op, ()))


# ---------------------------------------------------------------------------
# A. Compile-Time 0-Bank-Conflict & Bounds Verifier (Sound for 8-Bank Hardware SRAM)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BankConflictViolation:
    pc: int
    op: str
    kind: str  # "dma_vs_comp" | "comp_vs_dma" | "sram_oob"
    banks: tuple[int, ...]
    detail: str


@dataclass(frozen=True)
class BankConflictProof:
    verified: bool
    inst_count: int
    max_sram_byte: int
    banks_used: frozenset[int]
    conflicts: tuple[BankConflictViolation, ...]

    def raise_if_failed(self) -> None:
        if not self.verified:
            v = self.conflicts[0]
            raise RuntimeError(
                f"Static bank-conflict/bounds verification failed ({len(self.conflicts)} violation(s)): "
                f"pc={v.pc} op={v.op} kind={v.kind} banks={v.banks} ({v.detail})"
            )


def _inst_sram_ranges(inst: Inst) -> tuple[bool, list[tuple[int, int, str]]]:
    """Return (is_dma, [(sram_addr, nbytes, role), ...]) for any frozen ISA opcode."""
    op = inst.op
    if op in (Op.DMA_LOAD, Op.DMA_STORE):
        return True, [(inst.sram_addr, inst.size, "sram")]
    if op == Op.DMA_LOAD_2D:
        rows, cols = (inst.size >> 12) & 0xFFF, inst.size & 0xFFF
        return True, [(inst.sram_addr, rows * cols, "sram_2d")]
    if op == Op.DMA_GATHER:
        n_idx, row_b = (inst.size >> 12) & 0xFFF, inst.size & 0xFFF
        return True, [(inst.sram_addr, n_idx * row_b, "gather_dst"), (inst.stride, n_idx * 4, "gather_idx")]
    if op in (Op.MATMUL_MX4, Op.MATMUL_MX8, Op.MATMUL_BF16):
        m, n, k = inst.dim0, inst.dim1, inst.dim2
        if op == Op.MATMUL_BF16:
            w_b = n * k * (4 if (inst.flags & MM_SRC1_FP32) else 2)
        else:
            fmt = ("int4" if (inst.flags & MM_SUBFMT_ALT) else "mx4") if op == Op.MATMUL_MX4 else ("int8" if (inst.flags & MM_SUBFMT_ALT) else "mx8")
            w_b = (n * ((k + GROUP_SIZE - 1) // GROUP_SIZE) * BLOCK_NBYTES[fmt]) if (n > 0 and k > 0) else 0
        dst_b = m * n * (4 if (inst.flags & (MM_OUT_FP32 | MM_ACCUMULATE)) else 2)
        return False, [(inst.src0, m * k * 2, "src0"), (inst.src1, w_b, "src1"), (inst.dst, dst_b, "dst")]
    if op == Op.VEC_ELEMWISE:
        n_elem, sub = inst.dim0 * max(inst.dim1, 1), VecOp(inst.subop)
        b0, b1, bd = (4 if inst.flags & VEC_SRC0_FP32 else 2), (4 if inst.flags & VEC_SRC1_FP32 else 2), (4 if inst.flags & VEC_DST_FP32 else 2)
        ranges = [(inst.src0, n_elem * b0, "src0"), (inst.dst, n_elem * bd, "dst")]
        if sub in (VecOp.ADD, VecOp.SUB, VecOp.MUL):
            ranges.append((inst.src1, n_elem * b1, "src1"))
        elif sub == VecOp.SCALE:
            ranges.append((inst.src1, b1, "src1"))
        return False, ranges
    if op == Op.VEC_REDUCE:
        rows, cols, sub = inst.dim0, inst.dim1, ReduceOp(inst.subop)
        dst_b = rows * cols * 2 if sub in (ReduceOp.RMSNORM, ReduceOp.SOFTMAX) else rows * 2
        ranges = [(inst.src0, rows * cols * 2, "src0"), (inst.dst, dst_b, "dst")]
        if sub == ReduceOp.RMSNORM:
            ranges.append((inst.src1, cols * 2, "src1"))
        return False, ranges
    if op == Op.ROPE:
        n_h, hd = inst.dim0, inst.dim1
        return False, [(inst.src0, n_h * hd * 2, "src0"), (inst.src1, hd * 2, "src1"), (inst.dst, n_h * hd * 2, "dst")]
    if op == Op.CONV_STEP:
        c, k = inst.dim0, inst.dim1
        return False, [(inst.src0, c * 2, "src0"), (inst.src1, c * (2 * k - 1) * 2 if k > 0 else 0, "src1"), (inst.dst, c * 2, "dst")]
    if op == Op.SSM_STEP:
        d = inst.dim0
        return False, [(inst.src0, 8 * d, "src0"), (inst.src1, 4 * d, "src1"), (inst.dst, 2 * d, "dst")]
    if op == Op.RESIZE_POOL:
        h, w, k = inst.dim0, inst.dim1, max(inst.dim2, 1)
        oh, ow = (h * k, w * k) if PoolOp(inst.subop) == PoolOp.BILINEAR else (h // k, w // k)
        return False, [(inst.src0, h * w * 2, "src0"), (inst.dst, oh * ow * 2, "dst")]
    return False, []


def verify_program_zero_bank_conflicts(program: bytes | list[Inst], cfg: TileConfig = EDGE_LPDDR5X_CFG) -> BankConflictProof:
    """Symbolically prove a Velta ISA program has 0 bank conflicts and 0 SRAM OOB."""
    insts = decode_program(program) if isinstance(program, (bytes, bytearray)) else list(program)
    sram_bytes, bank_bytes = cfg.sram_kb * 1024, cfg.sram_bank_bytes
    violations: list[BankConflictViolation] = []
    seen_v: set[tuple[int, str, str, tuple[int, ...]]] = set()
    banks_used: set[int] = set()
    max_sram_byte = 0

    def record(pc: int, op_name: str, kind: str, banks: tuple[int, ...], detail: str) -> None:
        key = (pc, op_name, kind, banks)
        if key not in seen_v:
            seen_v.add(key)
            violations.append(BankConflictViolation(pc, op_name, kind, banks, detail))

    def snap(ld: dict[int, set[int]], lc: set[int]) -> tuple[frozenset[int], ...]:
        return (frozenset(ld[0]), frozenset(ld[1]), frozenset(ld[2]), frozenset(ld[3]), frozenset(lc))

    def check_slice(start_pc: int, end_pc: int, live_dma: dict[int, set[int]], live_comp: set[int], loop_depth: int = 0) -> bool:
        nonlocal max_sram_byte
        for pc in range(start_pc, end_pc):
            inst = insts[pc]
            op = inst.op
            if op == Op.HALT:
                return True
            if op == Op.WAIT:
                if inst.flags & WAIT_DMA:
                    mask = inst.subop if inst.subop else 0xF
                    for s in range(4):
                        if mask & (1 << s):
                            live_dma[s].clear()
                if inst.flags & WAIT_COMP:
                    live_comp.clear()
                continue
            if op == Op.LOOP:
                if inst.dim0 == 0:
                    record(pc, op.name, "invalid_loop", (), f"LOOP count dim0=0 is invalid at pc={pc}")
                    continue
                if inst.dim0 > 1:
                    if not (0 <= inst.dst < pc):
                        record(pc, op.name, "invalid_loop", (), f"LOOP target dst={inst.dst} invalid for pc={pc}")
                        continue
                    if loop_depth >= 4:
                        record(pc, op.name, "invalid_loop", (), f"LOOP nesting depth {loop_depth + 1} exceeds 4")
                        continue
                    seen_st = {snap(live_dma, live_comp)}
                    extra_iters = inst.dim0 - 1
                    max_iters = min(8, extra_iters)
                    converged = False
                    for it in range(max_iters):
                        if check_slice(inst.dst, pc, live_dma, live_comp, loop_depth + 1):
                            return True
                        st = snap(live_dma, live_comp)
                        if st in seen_st or it + 1 == extra_iters:
                            converged = True
                            break
                        seen_st.add(st)
                    if not converged:
                        record(
                            pc, op.name, "loop_non_convergent", (),
                            f"LOOP at pc={pc} (dst={inst.dst}) did not reach bank-state fixpoint within 8 iterations",
                        )
                continue
            if op == Op.VEC_ELEMWISE and inst.dim0 * max(inst.dim1, 1) > 65535:
                record(pc, op.name, "invalid_dim", (), f"VEC_ELEMWISE total_elem {inst.dim0}*{max(inst.dim1, 1)} exceeds 16-bit limit 65535")

            try:
                is_dma, ranges = _inst_sram_ranges(inst)
            except ValueError as exc:
                record(pc, op.name, "invalid_dim", (), str(exc))
                continue
            touched: set[int] = set()
            for addr, nbytes, role in ranges:
                if nbytes < 0 or addr < 0 or addr + nbytes > sram_bytes:
                    record(pc, op.name, "sram_oob", (), f"{role} [0x{addr:x}, 0x{addr + nbytes:x}) > {sram_bytes}B")
                    continue
                if nbytes > 0:
                    max_sram_byte = max(max_sram_byte, addr + nbytes)
                    b_lo, b_hi = addr // bank_bytes, (addr + nbytes - 1) // bank_bytes
                    touched.update(range(b_lo, b_hi + 1))
                    # Hardware 256-bit compute reads look 16B ahead into the next bank on the last 16B
                    if (not is_dma) and role in ("src0", "src1") and ((addr + nbytes - 1) % bank_bytes) >= bank_bytes - 16:
                        touched.add((b_hi + 1) % cfg.sram_banks)

            banks_used.update(touched)
            if is_dma:
                slot = inst.slot & 3
                overlap = touched & live_comp
                if overlap:
                    record(pc, op.name, "dma_vs_comp", tuple(sorted(overlap)), f"DMA slot {slot} conflicts with live compute on bank(s) {sorted(overlap)}")
                live_dma[slot].update(touched)
            elif op not in DMA_OPS:
                overlap = touched & (live_dma[0] | live_dma[1] | live_dma[2] | live_dma[3])
                if overlap:
                    busy = [s for s in range(4) if touched & live_dma[s]]
                    record(pc, op.name, "comp_vs_dma", tuple(sorted(overlap)), f"{op.name} conflicts with live DMA slot(s) {busy} on bank(s) {sorted(overlap)}")
                live_comp.update(touched)
        return False

    check_slice(0, len(insts), {0: set(), 1: set(), 2: set(), 3: set()}, set())
    return BankConflictProof(len(violations) == 0, len(insts), max_sram_byte, frozenset(banks_used), tuple(violations))


# ---------------------------------------------------------------------------
# B. Pass 1 — Op Fusion & Auto G=32 Quantization
# ---------------------------------------------------------------------------

def _uses_map(nodes: list[IRNode]) -> dict[str, list[int]]:
    uses: dict[str, list[int]] = {}
    for i, node in enumerate(nodes):
        for inp in node.inputs:
            uses.setdefault(inp, []).append(i)
    return uses


def _has_intervening_inplace_mutation(
    nodes: list[IRNode], vroot: dict[str, str], start_idx: int, end_idx: int, tensor: str,
) -> bool:
    r_x = vroot.get(tensor, tensor)
    for k in range(start_idx + 1, end_idx):
        nk = nodes[k]
        if nk.op in ("conv_step", "ssm_step") and vroot.get(nk.inputs[1], nk.inputs[1]) == r_x:
            return True
        if nk.op == "flash_attn" and not nk.attrs.get("prefill") and nk.attrs.get("store_kv", True):
            if vroot.get(nk.inputs[3], nk.inputs[3]) == r_x or vroot.get(nk.inputs[4], nk.inputs[4]) == r_x:
                return True
    return False


def _in_place_liveness(graph: IRGraph, cur_nodes: list[IRNode], graph_outs: set[str]) -> tuple[set[str], dict[str, int]]:
    v_aliased = {
        t for nd in cur_nodes
        if nd.op == "copy" and nd.attrs.get("mode") == "view"
        for t in (*nd.inputs, *nd.outputs)
    }
    reusable = {
        st for st, lay in graph.states.items()
        if lay == "dram"
        and st in graph.state_updates
        and graph.state_updates[st] != st
        and st not in graph.outputs
        and st not in v_aliased
        and not any(u == st for ost, u in graph.state_updates.items() if ost != st)
    }
    prot = set(graph.inputs) | graph_outs | (set(graph.states.keys()) - reusable) | v_aliased
    luse: dict[str, int] = {out: len(cur_nodes) for out in graph_outs}
    for idx_n, nd in enumerate(cur_nodes):
        for inp in nd.inputs:
            luse[inp] = max(luse.get(inp, -1), idx_n)
    return prot, luse


def _quantize_weights(
    graph: IRGraph,
    new_tensors: dict[str, TensorSpec],
    new_data: dict[str, Any],
    *,
    linear_fmt: str,
    overrides: dict[str, str],
    graph_outs: set[str],
) -> list[IRNode]:
    """Auto G=32 quantization (preserve pre-quantized QuantTensor; clone dual-use or multi-format weights)."""
    q_done: set[str] = set()
    q_clones: dict[tuple[str, str, bool, tuple[int, ...]], str] = {}
    non_streamed: set[str] = set(graph_outs)
    for nd in graph.nodes:
        w_idxs = _W_IDX.get(nd.op, ())
        non_streamed.update(nd.inputs[idx] for idx in range(len(nd.inputs)) if idx not in w_idxs)

    # Pre-scan shared weights requested in >1 distinct (fmt, is_conv, shape) so each consumer gets its own clone
    weight_reqs: dict[str, set[tuple[str, bool, tuple[int, ...]]]] = {}
    for nd in graph.nodes:
        if nd.op in ("linear", "conv2d", "gather_linear"):
            w_name = nd.inputs[1]
            w_val = new_data.get(w_name)
            if isinstance(w_val, np.ndarray) and new_tensors[w_name].role in ("weight", "const"):
                is_conv = nd.op == "conv2d"
                if is_conv:
                    cout, kh, kw, cin = w_val.shape
                    k_pad = ((kh * kw * cin + GROUP_SIZE - 1) // GROUP_SIZE) * GROUP_SIZE
                    shape: tuple[int, ...] = (cout, k_pad)
                else:
                    shape = tuple(w_val.shape)
                fmt = (
                    overrides.get(w_name)
                    or nd.attrs.get("fmt")
                    or new_tensors[w_name].fmt
                    or default_weight_fmt(w_name, shape, linear_fmt=linear_fmt)
                )
                weight_reqs.setdefault(w_name, set()).add((fmt, is_conv, shape))
    multi_fmt_weights = {w_name for w_name, reqs in weight_reqs.items() if len(reqs) > 1}
    non_streamed.update(multi_fmt_weights)

    def _quantize_or_clone(
        w_name: str, w_val: np.ndarray, fmt: str, is_conv: bool, shape: tuple[int, ...], k_raw: int = 0,
    ) -> str:
        def _prep() -> np.ndarray:
            if not is_conv:
                return w_val
            w_2d = np.zeros(shape, dtype=np.float32)
            w_2d[:, :k_raw] = w_val.reshape(shape[0], k_raw)
            return w_2d

        if w_name in non_streamed:
            ckey = (w_name, fmt, is_conv, shape)
            if ckey not in q_clones:
                qn = next(
                    f"{w_name}__q{'' if k == 0 else k}"
                    for k in itertools.count()
                    if f"{w_name}__q{'' if k == 0 else k}" not in new_tensors
                )
                new_data[qn] = quantize(_prep(), fmt)
                new_tensors[qn] = TensorSpec(qn, shape, dtype=fmt, role="weight", fmt=fmt)
                q_clones[ckey] = qn
            return q_clones[ckey]
        if w_name not in q_done:
            new_data[w_name] = quantize(_prep(), fmt)
            new_tensors[w_name] = TensorSpec(w_name, shape, dtype=fmt, role=new_tensors[w_name].role, fmt=fmt)
            q_done.add(w_name)
        return w_name

    nodes_q: list[IRNode] = []
    for node in graph.nodes:
        attrs, n_inputs = dict(node.attrs), node.inputs
        if node.op in ("linear", "conv2d", "gather_linear"):
            w_name = node.inputs[1]
            w_val = new_data.get(w_name)
            if isinstance(w_val, QuantTensor):
                attrs["fmt"] = w_val.fmt
                if node.op == "conv2d":
                    attrs.setdefault("k_raw", int(attrs["kh"]) * int(attrs["kw"]) * int(attrs["cin"]))
                    attrs.setdefault("k_pad", w_val.shape[1])
            elif isinstance(w_val, np.ndarray) and new_tensors[w_name].role in ("weight", "const"):
                is_conv = node.op == "conv2d"
                if is_conv:
                    cout, kh, kw, cin = w_val.shape
                    k_raw = kh * kw * cin
                    k_pad = ((k_raw + GROUP_SIZE - 1) // GROUP_SIZE) * GROUP_SIZE
                    shape = (cout, k_pad)
                else:
                    k_raw, k_pad, shape = 0, 0, tuple(w_val.shape)
                fmt = (
                    overrides.get(w_name)
                    or attrs.get("fmt")
                    or new_tensors[w_name].fmt
                    or default_weight_fmt(w_name, shape, linear_fmt=linear_fmt)
                )
                qn = _quantize_or_clone(w_name, w_val, fmt, is_conv, shape, k_raw)
                if qn != w_name:
                    n_inputs = (node.inputs[0], qn, *node.inputs[2:])
                attrs["fmt"] = fmt
                if is_conv:
                    attrs.update(k_raw=k_raw, k_pad=k_pad)
            else:
                ws = new_tensors[w_name]
                if ws.role in ("input", "state"):
                    if node.op == "conv2d":
                        raise NotImplementedError(f"Dynamic {ws.role} weight {w_name!r} is not supported in conv2d")
                    req_fmt = overrides.get(w_name) or attrs.get("fmt")
                    eff_fmt = ws.fmt or ws.dtype
                    if req_fmt is not None and req_fmt != eff_fmt:
                        raise ValueError(
                            f"Dynamic {ws.role} weight {w_name!r} has dtype {eff_fmt!r} and cannot be quantized to {req_fmt!r}"
                        )
                    attrs["fmt"] = eff_fmt
                else:
                    attrs["fmt"] = overrides.get(w_name) or attrs.get("fmt") or ws.fmt or ws.dtype
        nodes_q.append(IRNode(node.op, n_inputs, node.outputs, attrs))

    # Drop orphaned original weights that were fully replaced by per-format clones
    still_used = {inp for nd in nodes_q for inp in nd.inputs}
    for w_name in multi_fmt_weights:
        if (
            w_name not in still_used
            and w_name not in graph_outs
            and w_name not in graph.inputs
            and w_name not in graph.states
        ):
            new_tensors.pop(w_name, None)
            new_data.pop(w_name, None)
    return nodes_q


def _fuse_swiglu(
    nodes_q: list[IRNode],
    new_tensors: dict[str, TensorSpec],
    graph_outs: set[str],
    vroot: dict[str, str],
) -> tuple[list[IRNode], set[str]]:
    """Fuse arbitrary-order SwiGLU subgraphs when intermediates are single-use and mutation-safe."""
    uses = _uses_map(nodes_q)
    def_by = {n.outputs[0]: i for i, n in enumerate(nodes_q) if n.outputs}
    consumed: set[int] = set()
    repl: dict[int, IRNode] = {}
    dead_tensors: set[str] = set()
    is_su = lambda t: t not in graph_outs and len(uses.get(t, [])) == 1
    has_explicit_dram = lambda a_: bool(a_.get("stream_dram") or a_.get("dram_output") or a_.get("layout") == "dram")

    for i_dn, dn in enumerate(nodes_q):
        if dn.op != "linear" or i_dn in consumed or not is_su(dn.inputs[0]) or dn.inputs[0] not in def_by:
            continue
        mid = dn.inputs[0]
        i_mul = def_by[mid]
        mul_n = nodes_q[i_mul]
        if mul_n.op != "mul" or "bcast" in mul_n.attrs or i_mul in consumed:
            continue
        a, b = mul_n.inputs
        for ga, up in ((a, b), (b, a)):
            if not (is_su(ga) and is_su(up)) or ga not in def_by or up not in def_by:
                continue
            i_silu, i_up = def_by[ga], def_by[up]
            silu_n, up_n = nodes_q[i_silu], nodes_q[i_up]
            if silu_n.op != "silu" or up_n.op != "linear":
                continue
            gate = silu_n.inputs[0]
            if not is_su(gate) or gate not in def_by:
                continue
            i_gate = def_by[gate]
            gate_n = nodes_q[i_gate]
            idxs = {i_gate, i_up, i_silu, i_mul, i_dn}
            first_idx = min(i_gate, i_up)
            if (
                gate_n.op == "linear"
                and gate_n.inputs[0] == up_n.inputs[0]
                and len(idxs) == 5
                and not (idxs & consumed)
                and not has_explicit_dram(gate_n.attrs)
                and not has_explicit_dram(up_n.attrs)
                and all(new_tensors[t].dtype == "bf16" for t in (gate, ga, up, mid))
                and not _has_intervening_inplace_mutation(nodes_q, vroot, first_idx, i_dn, gate_n.inputs[0])
                and not _has_intervening_inplace_mutation(nodes_q, vroot, i_gate, i_dn, gate_n.inputs[1])
                and not _has_intervening_inplace_mutation(nodes_q, vroot, i_up, i_dn, up_n.inputs[1])
            ):
                consumed.update(idxs)
                dead_tensors.update((gate, ga, up, mid))
                sw_attrs: dict[str, Any] = {
                    "fmt_gate": gate_n.attrs["fmt"], "fmt_up": up_n.attrs["fmt"], "fmt_down": dn.attrs["fmt"],
                }
                for dk in ("stream_dram", "dram_output", "layout"):
                    if dk in dn.attrs:
                        sw_attrs[dk] = dn.attrs[dk]
                repl[i_dn] = IRNode(
                    "fused_swiglu", (gate_n.inputs[0], gate_n.inputs[1], up_n.inputs[1], dn.inputs[1]), dn.outputs, sw_attrs,
                )
                break

    nodes_s1 = [repl[i] if i in repl else n for i, n in enumerate(nodes_q) if i in repl or i not in consumed]
    return nodes_s1, dead_tensors


def _fuse_linear_act(
    nodes_s1: list[IRNode],
    new_tensors: dict[str, TensorSpec],
    graph_outs: set[str],
    vroot: dict[str, str],
) -> tuple[list[IRNode], set[str]]:
    """Fuse linear -> single-use silu/gelu/relu into fused_linear_act when mutation-safe."""
    uses2 = _uses_map(nodes_s1)
    def_by2 = {n.outputs[0]: i for i, n in enumerate(nodes_s1) if n.outputs}
    consumed2: set[int] = set()
    repl2: dict[int, IRNode] = {}
    dead_tensors: set[str] = set()
    for i_act, act_n in enumerate(nodes_s1):
        if act_n.op not in ("silu", "gelu", "relu") or i_act in consumed2:
            continue
        z = act_n.inputs[0]
        if z in graph_outs or len(uses2.get(z, [])) != 1 or z not in def_by2:
            continue
        i_lin = def_by2[z]
        lin_n = nodes_s1[i_lin]
        if (
            lin_n.op == "linear"
            and i_lin not in consumed2
            and new_tensors[z].dtype == "bf16"
            and new_tensors[act_n.outputs[0]].dtype == "bf16"
            and not _has_intervening_inplace_mutation(nodes_s1, vroot, i_lin, i_act, lin_n.inputs[0])
            and not _has_intervening_inplace_mutation(nodes_s1, vroot, i_lin, i_act, lin_n.inputs[1])
        ):
            consumed2.update((i_lin, i_act))
            dead_tensors.add(z)
            repl2[i_act] = IRNode("fused_linear_act", lin_n.inputs, act_n.outputs, {**lin_n.attrs, "act": act_n.op})

    nodes_s2 = [repl2[i] if i in repl2 else n for i, n in enumerate(nodes_s1) if i in repl2 or i not in consumed2]
    return nodes_s2, dead_tensors


def _fuse_matmul_accumulate(
    graph: IRGraph,
    nodes_s2: list[IRNode],
    new_tensors: dict[str, TensorSpec],
    graph_outs: set[str],
) -> tuple[list[IRNode], set[str]]:
    """Fuse adjacent FP32 matmul + add into in-place MM_ACCUMULATE."""
    protected_s2, last_use_s2 = _in_place_liveness(graph, nodes_s2, graph_outs)
    uses3 = _uses_map(nodes_s2)
    def_by3 = {n.outputs[0]: i for i, n in enumerate(nodes_s2) if n.outputs}
    consumed3: set[int] = set()
    repl3: dict[int, IRNode] = {}
    dead_s3: set[str] = set()
    for i_ad, ad_n in enumerate(nodes_s2):
        if (
            ad_n.op != "add"
            or "bcast" in ad_n.attrs
            or i_ad in consumed3
            or ad_n.attrs.get("stream_dram")
            or ad_n.attrs.get("dram_output")
            or ad_n.attrs.get("layout") == "dram"
        ):
            continue
        y_ad = ad_n.outputs[0]
        if new_tensors[y_ad].dtype != "fp32":
            continue
        for mm_cand, acc_cand in ((ad_n.inputs[0], ad_n.inputs[1]), (ad_n.inputs[1], ad_n.inputs[0])):
            if mm_cand == acc_cand or mm_cand in graph_outs or len(uses3.get(mm_cand, [])) != 1 or mm_cand not in def_by3:
                continue
            i_mm = def_by3[mm_cand]
            if i_mm in consumed3 or i_mm != i_ad - 1:
                continue
            mm_n = nodes_s2[i_mm]
            if (
                mm_n.op != "matmul"
                or mm_n.attrs.get("accumulate")
                or mm_n.attrs.get("stream_dram")
                or mm_n.attrs.get("dram_output")
                or mm_n.attrs.get("layout") == "dram"
            ):
                continue
            a_mm, b_mm = mm_n.inputs[:2]
            a_sp, b_sp, out_sp, acc_sp = new_tensors[a_mm], new_tensors[b_mm], new_tensors[mm_cand], new_tensors[acc_cand]
            if (
                out_sp.dtype == "fp32"
                and acc_sp.dtype == "fp32"
                and acc_sp.shape == out_sp.shape
                and a_sp.dtype == "bf16"
                and b_sp.dtype in ("bf16", "fp32")
                and a_sp.shape[0] <= 65535
                and a_sp.shape[1] <= 4095
                and out_sp.shape[1] <= 4095
                and acc_cand not in (a_mm, b_mm)
                and acc_cand not in protected_s2
                and last_use_s2.get(acc_cand) == i_ad
            ):
                consumed3.update((i_mm, i_ad))
                dead_s3.add(mm_cand)
                repl3[i_ad] = IRNode(
                    "matmul",
                    (a_mm, b_mm, acc_cand),
                    ad_n.outputs,
                    {**mm_n.attrs, "out_fp32": True, "accumulate": True, "in_place_dst": acc_cand},
                )
                break
    nodes_s3 = [repl3[i] if i in repl3 else n for i, n in enumerate(nodes_s2) if i in repl3 or i not in consumed3]
    return nodes_s3, dead_s3


def _annotate_hints(
    graph: IRGraph,
    nodes_s3: list[IRNode],
    new_tensors: dict[str, TensorSpec],
    graph_outs: set[str],
) -> list[IRNode]:
    """Annotate RMSNorm prefetch_next and dead-operand elementwise in_place_dst hints."""
    protected, last_use = _in_place_liveness(graph, nodes_s3, graph_outs)
    _IP_EW_OPS = ("add", "sub", "mul", "scale", "silu", "gelu", "relu", "sigmoid", "exp")
    final_nodes: list[IRNode] = []
    for i, node in enumerate(nodes_s3):
        attrs = dict(node.attrs)
        if node.op == "rmsnorm" and i + 1 < len(nodes_s3):
            nxt = nodes_s3[i + 1]
            if nxt.op in ("linear", "fused_linear_act", "fused_swiglu") and nxt.inputs[0] == node.outputs[0]:
                attrs["prefetch_next"] = True
        elif node.op in _IP_EW_OPS and "bcast" not in attrs and "in_place_dst" not in attrs:
            out_sp = new_tensors[node.outputs[0]]
            cands = (node.inputs[0],) if node.op == "scale" else node.inputs
            for cand in cands:
                csp = new_tensors[cand]
                if cand not in protected and last_use.get(cand) == i and out_sp.dtype == csp.dtype and out_sp.nbytes <= csp.nbytes:
                    attrs["in_place_dst"] = cand
                    break
        elif node.op == "matmul" and attrs.get("accumulate"):
            acc_c = node.inputs[2]
            if acc_c in protected or acc_c in node.inputs[:2] or last_use.get(acc_c) != i:
                attrs.pop("in_place_dst", None)
        final_nodes.append(IRNode(node.op, node.inputs, node.outputs, attrs))
    return final_nodes


def pass_fuse_and_quantize(
    graph: IRGraph, *, linear_fmt: str = "mx4", fmt_overrides: dict[str, str] | None = None,
) -> IRGraph:
    """Pass 1: Validate SSA, auto-quantize G=32 weights, fuse SwiGLU/linear+act, annotate hints."""
    graph.validate_ssa()
    overrides = fmt_overrides or {}
    new_tensors, new_data = dict(graph.tensors), dict(graph.data)
    graph_outs = set(graph.outputs) | set(graph.state_updates.values())
    vroot, _ = _build_view_groups(graph)

    nodes_q = _quantize_weights(
        graph, new_tensors, new_data, linear_fmt=linear_fmt, overrides=overrides, graph_outs=graph_outs,
    )
    nodes_s1, dead_s1 = _fuse_swiglu(nodes_q, new_tensors, graph_outs, vroot)
    nodes_s2, dead_s2 = _fuse_linear_act(nodes_s1, new_tensors, graph_outs, vroot)
    for dt in dead_s1 | dead_s2:
        new_tensors.pop(dt, None)

    nodes_s3, dead_s3 = _fuse_matmul_accumulate(graph, nodes_s2, new_tensors, graph_outs)
    for dt in dead_s3:
        new_tensors.pop(dt, None)

    final_nodes = _annotate_hints(graph, nodes_s3, new_tensors, graph_outs)
    fused = IRGraph(
        name=graph.name, tensors=new_tensors, nodes=final_nodes, inputs=list(graph.inputs),
        outputs=list(graph.outputs), states=dict(graph.states), state_updates=dict(graph.state_updates),
        data=new_data, config=dict(graph.config),
    )
    fused.validate_ssa()
    return fused

# ---------------------------------------------------------------------------
# C. Pass 2 — Dynamic Bank Partitioning & Belady MIN Spillable SRAM Allocator
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SpillOp:
    kind: Literal["spill", "reload", "load_const", "store_state"]
    tensor: str
    sram_addr: int
    nbytes: int
    dram_key: str = ""
    dram_offset: int = 0


@dataclass(frozen=True)
class PingPongStatePlan:
    state: str
    final_tensor: str
    members: tuple[str, ...]
    slot: int
    sram_addr: int
    nbytes: int
    span_start: int
    span_end: int
    group_id: int
    group_pos: int
    group_len: int


@dataclass
class SRAMAllocation:
    offsets: dict[str, int]
    sizes: dict[str, int]
    peak_bytes: int
    total_unreused_bytes: int
    bank_map: dict[str, frozenset[int]]
    sram_plan: SRAMPlan
    flash_attn: FlashAttnSRAM | None
    gather_bank_base: int | None
    flash_attn_prefill: FlashAttnPrefillSRAM | None = None
    scratch: dict[tuple[int, str], tuple[int, int]] = field(default_factory=dict)
    pre_ops: dict[int, tuple[SpillOp, ...]] = field(default_factory=dict)
    post_ops: dict[int, tuple[SpillOp, ...]] = field(default_factory=dict)
    node_offsets: dict[tuple[int, str], int] = field(default_factory=dict)
    spill_tensors: frozenset[str] = field(default_factory=frozenset)
    spill_count: int = 0
    reload_count: int = 0
    gather_idx_base: int = 0
    prologue_tensors: frozenset[str] = field(default_factory=frozenset)
    root_of: dict[str, str] = field(default_factory=dict)
    dram_only: frozenset[str] = field(default_factory=frozenset)
    dram_only_outputs: frozenset[str] = field(default_factory=frozenset)
    fa_consts_clobbered: bool = True
    pp_plans: tuple[PingPongStatePlan, ...] = ()
    pp_by_start: dict[int, int] = field(default_factory=dict)
    pp_by_end: dict[int, int] = field(default_factory=dict)
    pp_blocked_nodes: frozenset[int] = field(default_factory=frozenset)

    def addr_at(self, node_idx: int, tensor: str) -> int:
        return self.node_offsets.get((node_idx, tensor), self.offsets[tensor])


def _tensor_m_k(spec: TensorSpec) -> tuple[int, int]:
    return (1, spec.shape[0]) if len(spec.shape) == 1 else (int(math.prod(spec.shape[:-1])), spec.shape[-1])


def _build_view_groups(graph: IRGraph) -> tuple[dict[str, str], dict[str, list[str]]]:
    vroot: dict[str, str] = {name: name for name in graph.tensors}
    for node in graph.nodes:
        if node.op == "copy" and node.attrs.get("mode") == "view":
            vroot[node.outputs[0]] = vroot[node.inputs[0]]
    vmembers: dict[str, list[str]] = {}
    for name, r in vroot.items():
        vmembers.setdefault(r, []).append(name)
    return vroot, vmembers


def _classify_sram_roles(graph: IRGraph) -> tuple[set[str], set[str]]:
    vroot, vmembers = _build_view_groups(graph)
    non_dram, dram_cand, gather_idx, conv_in, gather_tab, fa_prefill_in, ck_in = set(), set(), set(), set(), set(), set(), set()
    for node in graph.nodes:
        op, ins = node.op, node.inputs
        if op == "copy" and node.attrs.get("mode") == "view":
            continue
        if op == "conv2d":
            conv_in.add(ins[0])
            dram_cand.add(ins[1])
        elif op == "gather":
            gather_tab.add(ins[0])
            if graph.tensors[ins[1]].role in ("input", "weight", "const"):
                gather_idx.add(ins[1])
            else:
                non_dram.add(vroot[ins[1]])
        elif op == "flash_attn":
            if node.attrs.get("prefill"):
                for t in ins[0:3]:
                    fa_prefill_in.add(vroot[t])
            else:
                non_dram.update(vroot[t] for t in ins[0:3])
                dram_cand.update(ins[3:5])
        elif op == "paged_attn":
            non_dram.add(vroot[ins[0]])
            dram_cand.update(ins[1:3])
            gather_idx.add(ins[3])
        elif op == "gather_linear":
            non_dram.add(vroot[ins[0]])
            dram_cand.add(ins[1])
            gather_idx.add(ins[2])
        elif op == "custom_kernel":
            for t in ins:
                ck_in.add(vroot[t])
        else:
            w_idxs = _W_IDX.get(op, ())
            for idx, name in enumerate(ins):
                if idx in w_idxs:
                    dram_cand.add(name)
                else:
                    non_dram.add(vroot[name])
    state_upd_vals = set(graph.state_updates.values())
    for x in conv_in:
        rx = vroot[x]
        if x in graph.inputs and rx not in non_dram and x not in graph.outputs and x not in state_upd_vals:
            dram_cand.add(x)
        else:
            non_dram.add(rx)
    for t in gather_tab:
        sp_t = graph.tensors[t]
        rt = vroot[t]
        if sp_t.role in ("weight", "const", "input") and rt not in non_dram and t not in state_upd_vals and t not in graph.states:
            dram_cand.add(t)
        else:
            non_dram.add(rt)
    for r in fa_prefill_in | ck_in:
        mems = vmembers[r]
        sp_r = graph.tensors[r]
        if (
            sp_r.role in ("input", "weight", "const")
            and r not in non_dram
            and not any(m in graph.outputs or m in state_upd_vals or m in graph.states or m in gather_idx for m in mems)
        ):
            dram_cand.update(mems)
        else:
            non_dram.add(r)
    non_dram_exp = {m for r in non_dram for m in vmembers.get(r, (r,))}
    return dram_cand - non_dram_exp, gather_idx


def _decode_k_tile(k: int, fmt: str, sram_plan: SRAMPlan) -> int:
    if fmt in ("mx4", "int4", "mx8", "int8"):
        max_slot_k = max(GROUP_SIZE, (sram_plan.w_slot_bytes // BLOCK_NBYTES[fmt]) * GROUP_SIZE)
        return min(k, 4064, max_slot_k)
    max_slot_k = max(1, sram_plan.w_slot_bytes // 2)
    return min(k, 4095, max_slot_k)


def _clamp_tiled2d_mk(
    m: int, k: int, fmt: str, sram_plan: SRAMPlan, m_tile: int, k_tile: int,
) -> tuple[int, int]:
    """Clamp 2D tiled GEMM (m_tile, k_tile) consistently to ISA limits and weight slot capacity."""
    kt = min(k, k_tile, _decode_k_tile(k, fmt, sram_plan))
    if fmt in ("mx4", "int4", "mx8", "int8") and k > kt and kt % GROUP_SIZE != 0:
        raise ValueError(f"k_tile={k_tile} must be a multiple of GROUP_SIZE={GROUP_SIZE} for quantized fmt={fmt!r}")
    mt = min(m, m_tile, 65535)
    return mt, kt


def _clamp_decode_nt(
    m: int, n: int, kt: int, fmt: str, sram_plan: SRAMPlan, n_tile: int, bank: int, act_limit: int,
    *, k_chunked: bool, out_is_dram: bool,
) -> int:
    nt = min(n, n_tile, 4095, max(1, sram_plan.w_slot_bytes // _row_bytes(kt, fmt)))
    if k_chunked or out_is_dram:
        eb = 4 if k_chunked else 2
        cap = max(256, min(bank, act_limit // 2))
        nt = min(nt, max(1, cap // (m * eb)))
    return nt


def _conv2d_spatial_tile(oh: int, ow: int, k_pad: int, bank: int, act_limit: int) -> tuple[int, int, int]:
    budget = max(k_pad * 2, min(bank // 2, 64 * 1024, max(4096, act_limit // 3)))
    row_b = ow * k_pad * 2
    if row_b <= budget:
        oh_t = max(1, min(oh, budget // row_b))
        ow_t = ow
    else:
        oh_t = 1
        ow_t = max(1, min(ow, budget // (k_pad * 2)))
    return oh_t, ow_t, oh_t * ow_t


def _matmul_needs_tiling(node: IRNode, graph: IRGraph, dram_only: set[str] | frozenset[str]) -> bool:
    if node.attrs.get("accumulate"):
        return False
    a, b = node.inputs[:2]
    y = node.outputs[0]
    m, k = graph.tensors[a].shape
    n = graph.tensors[y].shape[1]
    return (m > 65535) or (n > 4095) or (k > 4095) or (a in dram_only) or (b in dram_only) or (y in dram_only)


def _matmul_tile_dims(
    m: int, n: int, k: int, b_eb: int, out_fp32: bool, mt0: int, nt0: int, kt0: int, act_limit: int,
) -> tuple[int, int, int]:
    mt = min(m, mt0, 4095)
    nt = min(n, nt0, 4095 // b_eb)
    kt = min(k, kt0, 4095 // b_eb)
    budget = max(4096, min(192 * 1024, act_limit // 3))
    while True:
        acc_eb = 4 if (k > kt or out_fp32) else 2
        tot = _align(mt * kt * 2, 64) + _align(nt * kt * b_eb, 64) + _align(mt * nt * acc_eb, 64)
        if tot <= budget:
            return mt, nt, kt
        if kt >= nt and kt > 16:
            kt = max(16, kt // 2)
        elif nt > 16:
            nt = max(16, nt // 2)
        elif mt > 1:
            mt = max(1, mt // 2)
        elif kt > 1:
            kt = max(1, kt // 2)
        elif nt > 1:
            nt = max(1, nt // 2)
        else:
            return mt, nt, kt


def _gather_plan(
    n_rows: int, full_row_bytes: int, elem_b: int, bank: int, act_limit: int, out_is_dram: bool,
) -> tuple[int, int, int]:
    if full_row_bytes <= 4095 and not out_is_dram:
        return full_row_bytes, 0, 0
    if full_row_bytes <= 4095:
        budget = max(full_row_bytes, min(bank // 2, 64 * 1024, max(4096, act_limit // 2)))
        r_tile = max(1, min(n_rows, 4095, budget // full_row_bytes))
        return full_row_bytes, r_tile, r_tile * full_row_bytes
    ck_max = (4032 // elem_b) * elem_b
    budget = max(ck_max, min(bank // 2, 64 * 1024, max(ck_max, act_limit // 2)))
    r_tile = max(1, min(n_rows, 4095, budget // ck_max))
    return ck_max, r_tile, r_tile * ck_max


def _tiled_scratch_reqs(
    m: int, n: int, k: int, fmt: str, sram_plan: SRAMPlan, mt0: int, nt0: int, kt0: int,
    bank: int, act_limit: int, *, out_is_dram: bool = False, force_tiled2d: bool = False,
) -> list[tuple[str, int]]:
    if m <= 4 and not force_tiled2d:
        kt = _decode_k_tile(k, fmt, sram_plan)
        k_chunked = k > kt
        nt = _clamp_decode_nt(
            m, n, kt, fmt, sram_plan, nt0, bank, act_limit, k_chunked=k_chunked, out_is_dram=out_is_dram,
        )
        if k_chunked:
            reqs: list[tuple[str, int]] = [("acc", m * nt * 4)]
            if m > 1:
                reqs.append(("a_tile", m * kt * 2))
            return reqs
        return [("out_tile", m * nt * 2)] if out_is_dram else []
    mt, kt = _clamp_tiled2d_mk(m, k, fmt, sram_plan, mt0, kt0)
    nt = min(n, nt0, max(1, min(4095, sram_plan.w_slot_bytes // _row_bytes(kt, fmt))))
    if k > kt:
        return [("a_tile", mt * kt * 2), ("acc", mt * nt * 4)]
    return [("acc", mt * nt * 2)] if (m > mt or n > nt or out_is_dram) else []


def _node_scratch_reqs(
    node: IRNode, graph: IRGraph, sp: SRAMPlan, m_t: int, n_t: int, k_t: int,
    bank: int, act_limit: int, dram_only: set[str] | frozenset[str],
) -> list[tuple[str, int]]:
    op = node.op
    if op == "fused_swiglu":
        m, d = _tensor_m_k(graph.tensors[node.inputs[0]])
        inter = graph.tensors[node.inputs[1]].shape[0]
        out_dim = graph.tensors[node.inputs[3]].shape[0]
        y_is_dram = node.outputs[0] in dram_only
        reqs = [("gate", m * inter * 2), ("up", m * inter * 2)]
        if m > 4:
            mt = min(m, m_t, 65535)
            max_kt = max(
                _clamp_tiled2d_mk(m, graph.tensors[wn].shape[1], node.attrs.get(fk) or graph.tensors[wn].fmt or graph.tensors[wn].dtype, sp, m_t, k_t)[1]
                for wn, fk in ((node.inputs[1], "fmt_gate"), (node.inputs[2], "fmt_up"), (node.inputs[3], "fmt_down"))
            )
            nt = min(max(d, inter, out_dim), n_t, 4095)
            reqs.extend([("a_tile", mt * max_kt * 2), ("acc", mt * nt * 4)])
        else:
            max_acc, max_a, out_tile_sz = 0, 0, 0
            for w_name, fmt_k in (
                (node.inputs[1], "fmt_gate"), (node.inputs[2], "fmt_up"), (node.inputs[3], "fmt_down"),
            ):
                ws = graph.tensors[w_name]
                fmt = node.attrs.get(fmt_k) or ws.fmt or ws.dtype
                kt = _decode_k_tile(ws.shape[1], fmt, sp)
                wd_dram = y_is_dram and (fmt_k == "fmt_down")
                if ws.shape[1] > kt:
                    nt = _clamp_decode_nt(
                        m, ws.shape[0], kt, fmt, sp, n_t, bank, act_limit, k_chunked=True, out_is_dram=wd_dram,
                    )
                    max_acc = max(max_acc, m * nt * 4)
                    if m > 1:
                        max_a = max(max_a, m * kt * 2)
                elif wd_dram:
                    nt = _clamp_decode_nt(
                        m, ws.shape[0], kt, fmt, sp, n_t, bank, act_limit, k_chunked=False, out_is_dram=True,
                    )
                    out_tile_sz = m * nt * 2
            if max_a > 0:
                reqs.append(("a_tile", max_a))
            if max_acc > 0:
                reqs.append(("acc", max_acc))
            if out_tile_sz > 0:
                reqs.append(("out_tile", out_tile_sz))
        return reqs
    if op in ("linear", "fused_linear_act", "fused_rmsnorm_linear"):
        m, k = _tensor_m_k(graph.tensors[node.inputs[0]])
        ws = graph.tensors[node.inputs[2 if op == "fused_rmsnorm_linear" else 1]]
        reqs = [("norm", m * k * 2)] if op == "fused_rmsnorm_linear" else []
        return reqs + _tiled_scratch_reqs(
            m, ws.shape[0], k, node.attrs.get("fmt") or ws.fmt or ws.dtype, sp, m_t, n_t, k_t,
            bank, act_limit, out_is_dram=(node.outputs[0] in dram_only),
        )
    if op == "matmul":
        if not _matmul_needs_tiling(node, graph, dram_only):
            return []
        a, b = node.inputs
        y = node.outputs[0]
        m, k = graph.tensors[a].shape
        n = graph.tensors[y].shape[1]
        b_eb = 4 if (node.attrs.get("src1_fp32") or graph.tensors[b].dtype == "fp32") else 2
        out_fp32 = bool(node.attrs.get("out_fp32") or graph.tensors[y].dtype == "fp32")
        mt, nt, kt = _matmul_tile_dims(m, n, k, b_eb, out_fp32, m_t, n_t, k_t, act_limit)
        acc_eb = 4 if (k > kt or out_fp32) else 2
        return [("a_tile", mt * kt * 2), ("b_tile", nt * kt * b_eb), ("acc", mt * nt * acc_eb)]
    if op == "conv2d":
        oh, ow, cout = graph.tensors[node.outputs[0]].shape
        ws = graph.tensors[node.inputs[1]]
        k_pad = int(node.attrs.get("k_pad", ws.shape[1]))
        _, _, m_chunk = _conv2d_spatial_tile(oh, ow, k_pad, bank, act_limit)
        y_is_dram = node.outputs[0] in dram_only
        use_out_tile = y_is_dram and (m_chunk * cout * 2 <= min(bank // 2, 64 * 1024))
        reqs = [("im2col", m_chunk * k_pad * 2)]
        if use_out_tile:
            reqs.append(("conv_out", m_chunk * cout * 2))
        reqs.extend(
            _tiled_scratch_reqs(
                m_chunk, cout, k_pad, node.attrs.get("fmt") or ws.fmt or ws.dtype, sp, m_t, n_t, k_t,
                bank, act_limit, out_is_dram=(y_is_dram and not use_out_tile), force_tiled2d=(m_chunk > 4),
            )
        )
        return reqs
    if op == "gather":
        t_sp, idx_sp = graph.tensors[node.inputs[0]], graph.tensors[node.inputs[1]]
        elem_b = _elem_bytes(t_sp.dtype)
        _, _, buf_b = _gather_plan(idx_sp.shape[0], t_sp.shape[1] * elem_b, elem_b, bank, act_limit, node.outputs[0] in dram_only)
        return [("gather_buf", buf_b)] if buf_b > 0 else []
    if op == "paged_attn":
        hd, sl = int(node.attrs["hd"]), int(node.attrs["seq_len"])
        return [("k", sl * hd * 2), ("v", sl * hd * 2), ("scores", sl * 2), ("scale", 64)]
    if op == "flash_attn":
        return [("scale", 64)]
    if op in ("add", "sub") and "bcast" in node.attrs:
        bc = node.attrs["bcast"]
        if bc["kind"] in ("row_scalar", "scalar"):
            small_sp = graph.tensors[node.inputs[0 if bc.get("swap") else 1]]
            n_sc = min(int(bc["n"]), 4096) if bc["kind"] == "row_scalar" else min(graph.tensors[node.outputs[0]].numel, 4096)
            return [("bcast_ones", n_sc * 2), ("bcast_tmp", n_sc * _elem_bytes(small_sp.dtype))]
    return []


def _overlaps_forbid(addr: int, sz: int, forbid: tuple[tuple[int, int], ...]) -> bool:
    end = addr + sz
    return any(addr < hi and lo < end for lo, hi in forbid)


def _subtract_forbid(st: int, avail: int, forbid: tuple[tuple[int, int], ...]) -> list[tuple[int, int]]:
    segs = [(st, st + avail)]
    for lo, hi in forbid:
        nxt: list[tuple[int, int]] = []
        for a, b in segs:
            if hi <= a or lo >= b:
                nxt.append((a, b))
            else:
                if a < lo:
                    nxt.append((a, lo))
                if hi < b:
                    nxt.append((hi, b))
        segs = nxt
    return segs


class _SRAMAllocator:
    """Pass 2: Dynamic 8-bank partitioning with Belady MIN live-range DRAM spilling."""

    _W_BANK_OPS = frozenset((*_LIN_LIKE_OPS, "conv2d", "gather_linear", "flash_attn", "paged_attn", "custom_kernel"))

    def __init__(
        self,
        graph: IRGraph,
        cfg: TileConfig,
        *,
        m_tile: int,
        n_tile: int,
        k_tile: int,
        fa_b_kv: int | None,
    ) -> None:
        self.graph = graph
        self.cfg = cfg
        self.m_tile, self.n_tile, self.k_tile = m_tile, n_tile, k_tile
        self.fa_b_kv = fa_b_kv
        self.bank = cfg.sram_bank_bytes
        self.sram_plan = SRAMPlan.for_cfg(cfg)
        self.n_nodes = len(graph.nodes)

        self.uses_w_pp = False
        self.has_gather = False
        self.fa_nodes: list[IRNode] = []
        self.gather_idx_base = 0
        self.gather_bank_base: int | None = None
        self.act_limit = 0
        self.flash_attn: FlashAttnSRAM | None = None
        self.flash_attn_prefill: FlashAttnPrefillSRAM | None = None
        self.fa_bank0_end = 0
        self.fa_forbid: tuple[tuple[int, int], ...] = ()

        self.vroot: dict[str, str] = {}
        self.vmembers: dict[str, list[str]] = {}
        self.dram_only: set[str] = set()
        self.gather_idx: set[str] = set()
        self.dram_only_outputs: set[str] = set()
        self.state_upd_vals: set[str] = set(graph.state_updates.values())
        self.root_of: dict[str, str] = {}
        self.def_node: dict[str, int] = {}
        self.dram_states: set[str] = set()
        self.sram_states: set[str] = set()
        self.last_node_use: dict[str, int] = {}
        self.out_roots: set[str] = set()

        self.pp_plans_list: list[PingPongStatePlan] = []
        self.pp_member_addr: dict[str, int] = {}
        self.pp_states_set: set[str] = set()
        self.pp_by_start: dict[int, int] = {}
        self.pp_by_end: dict[int, int] = {}
        self.pp_blocked_nodes_mut: set[int] = set()

        self.dram_state_wb_at: dict[int, list[tuple[str, str]]] = {}
        self.inplace_dram_wb_at: dict[int, list[str]] = {}
        self.deferred_dram_wb: list[tuple[str, str]] = []
        self.epilogue_out_items: list[tuple[str, str]] = []
        self.epilogue_state_items: list[tuple[str, str]] = []
        self.uses_by_root: dict[str, list[int]] = {}

        self.free_list: list[tuple[int, int]] = []
        self.resident: dict[str, tuple[int, int]] = {}
        self.spilled: set[str] = set()
        self.dram_backed: set[str] = set()
        self.spill_tensors: set[str] = set()
        self.was_evicted: set[str] = set()
        self.counted_unreused: set[str] = set()
        self.prologue_tensors: set[str] = set()
        self.offsets: dict[str, int] = {}
        self.sizes: dict[str, int] = {}
        self.touched_banks: dict[str, set[int]] = {}
        self.scratch: dict[tuple[int, str], tuple[int, int]] = {}
        self.pre_ops_mut: dict[int, list[SpillOp]] = {}
        self.post_ops_mut: dict[int, list[SpillOp]] = {}
        self.node_offsets: dict[tuple[int, str], int] = {}
        self.arena_hwm = 0
        self.fa_consts_clobbered = False
        self.gather_used = 0
        self.total_unreused = 0
        self.spill_count = 0
        self.reload_count = 0

    def _partition_banks_and_fa(self) -> None:
        graph, cfg, bank = self.graph, self.cfg, self.bank
        self.uses_w_pp = any(n.op in (*_LIN_LIKE_OPS, "conv2d", "gather_linear") for n in graph.nodes)
        self.has_gather = any(n.op in ("gather_linear", "paged_attn", "gather") for n in graph.nodes)
        self.fa_nodes = [n for n in graph.nodes if n.op == "flash_attn"]

        # Dynamic bank partitioning: unlock all SRAM banks when graph has no streamed linear/conv/gather weights
        top_bytes = (4 * bank) if self.uses_w_pp else (cfg.sram_banks * bank)
        self.sram_plan.act_limit = top_bytes
        self.gather_idx_base = (top_bytes - bank) if self.has_gather else 0
        self.gather_bank_base = self.gather_idx_base if self.has_gather else None
        # Reserve 64B guard tail at top of activation arena so 256-bit compute reads never spill into DMA/next banks
        self.act_limit = (self.gather_idx_base if self.has_gather else top_bytes) - 64

        fa_decode_nodes = [n for n in self.fa_nodes if not n.attrs.get("prefill")]
        fa_prefill_nodes = [n for n in self.fa_nodes if n.attrs.get("prefill")]
        if fa_decode_nodes:
            max_hd = max(int(n.attrs["head_dim"]) for n in fa_decode_nodes)
            max_grp = max(int(n.attrs["n_heads"]) // int(n.attrs["n_kv_heads"]) for n in fa_decode_nodes)
            self.flash_attn = alloc_flash_attn_sram(self.sram_plan, cfg, hd=max_hd, group=max_grp, b_kv=self.fa_b_kv)
        if fa_prefill_nodes:
            max_hd_p = max(int(n.attrs["head_dim"]) for n in fa_prefill_nodes)
            max_sq_p = max(int(n.attrs["sq"]) for n in fa_prefill_nodes)
            self.flash_attn_prefill = alloc_flash_attn_prefill_sram(self.sram_plan, cfg, hd=max_hd_p, max_sq=max_sq_p)
        if self.fa_nodes:
            self.fa_bank0_end = _align(self.sram_plan._cursor, 64)
            self.fa_forbid = (
                ((0, 3 * bank),)
                if self.fa_bank0_end >= bank - 64
                else ((0, self.fa_bank0_end), (bank - 64, 3 * bank))
            )
        else:
            self.fa_bank0_end, self.fa_forbid = 0, ()

        self.free_list = [(0, self.act_limit)] if self.act_limit > 0 else []
        self.arena_hwm = self.fa_bank0_end
        self.fa_consts_clobbered = bool(self.fa_nodes) and any(n.op == "custom_kernel" for n in graph.nodes)

    def _classify_dram_only(self) -> None:
        graph = self.graph
        self.vroot, self.vmembers = _build_view_groups(graph)
        self.dram_only, self.gather_idx = _classify_sram_roles(graph)
        vroot, vmembers = self.vroot, self.vmembers
        dram_only, gather_idx = self.dram_only, self.gather_idx
        dram_only_outputs, state_upd_vals = self.dram_only_outputs, self.state_upd_vals

        consumer_roles: dict[str, set[str]] = {}
        for nd in graph.nodes:
            op_n, ins_n = nd.op, nd.inputs
            if op_n == "copy" and nd.attrs.get("mode") == "view":
                continue
            if op_n == "conv2d":
                consumer_roles.setdefault(vroot[ins_n[0]], set()).add("dram_ok")
                consumer_roles.setdefault(vroot[ins_n[1]], set()).add("dram_ok")
            elif op_n == "gather":
                consumer_roles.setdefault(vroot[ins_n[0]], set()).add("dram_ok")
                consumer_roles.setdefault(vroot[ins_n[1]], set()).add("sram_only")
            elif op_n == "matmul":
                if nd.attrs.get("accumulate"):
                    for t in ins_n:
                        consumer_roles.setdefault(vroot[t], set()).add("sram_only")
                else:
                    consumer_roles.setdefault(vroot[ins_n[0]], set()).add("dram_ok")
                    consumer_roles.setdefault(vroot[ins_n[1]], set()).add("dram_ok")
            elif op_n == "flash_attn":
                if nd.attrs.get("prefill"):
                    for t in ins_n[0:3]:
                        consumer_roles.setdefault(vroot[t], set()).add("dram_ok")
                else:
                    for t in ins_n[0:3]:
                        consumer_roles.setdefault(vroot[t], set()).add("sram_only")
                    for t in ins_n[3:5]:
                        consumer_roles.setdefault(vroot[t], set()).add("dram_ok")
            elif op_n == "paged_attn":
                consumer_roles.setdefault(vroot[ins_n[0]], set()).add("sram_only")
                for t in ins_n[1:3]:
                    consumer_roles.setdefault(vroot[t], set()).add("dram_ok")
                consumer_roles.setdefault(vroot[ins_n[3]], set()).add("sram_only")
            elif op_n == "gather_linear":
                consumer_roles.setdefault(vroot[ins_n[0]], set()).add("sram_only")
                consumer_roles.setdefault(vroot[ins_n[1]], set()).add("dram_ok")
                consumer_roles.setdefault(vroot[ins_n[2]], set()).add("sram_only")
            elif op_n == "custom_kernel":
                for t in ins_n:
                    consumer_roles.setdefault(vroot[t], set()).add("dram_ok")
            else:
                w_idxs = _W_IDX.get(op_n, ())
                for idx_i, t in enumerate(ins_n):
                    consumer_roles.setdefault(vroot[t], set()).add("dram_ok" if idx_i in w_idxs else "sram_only")

        def _can_be_dram_tensor(t: str) -> bool:
            rt = vroot[t]
            mems = vmembers.get(rt, (t,))
            return (
                not any(m in gather_idx or m in state_upd_vals or m in graph.states for m in mems)
                and all(r == "dram_ok" for r in consumer_roles.get(rt, ()))
            )

        for nd in graph.nodes:
            if nd.op == "custom_kernel":
                for y_n in nd.outputs:
                    dram_only_outputs.update(vmembers.get(y_n, [y_n]))
                continue
            is_fa_prefill = nd.op == "flash_attn" and bool(nd.attrs.get("prefill"))
            is_mat_acc = nd.op == "matmul" and bool(nd.attrs.get("accumulate"))
            if is_fa_prefill or (
                not is_mat_acc
                and nd.op in ("linear", "fused_linear_act", "fused_rmsnorm_linear", "fused_swiglu", "matmul", "conv2d", "gather")
            ):
                y_n = nd.outputs[0]
                ys_n = graph.tensors[y_n]
                explicit_dram = bool(nd.attrs.get("stream_dram") or nd.attrs.get("dram_output") or nd.attrs.get("layout") == "dram")
                ys_al = _align(max(ys_n.nbytes, 1), 64)
                mems_y = vmembers.get(y_n, [y_n])
                has_any_c = bool(consumer_roles.get(y_n))
                is_graph_out = any(m in graph.outputs for m in mems_y)
                if _can_be_dram_tensor(y_n) and (
                    explicit_dram
                    or ys_al > self.act_limit
                    or (is_fa_prefill and (is_graph_out or ys_al > self.act_limit // 2))
                    or (y_n in graph.outputs and not has_any_c and ys_al > self.act_limit // 2)
                ):
                    dram_only.update(mems_y)
                    dram_only_outputs.update(mems_y)
            if nd.op == "matmul" and not nd.attrs.get("accumulate"):
                a_n, b_n = nd.inputs[:2]
                y_n = nd.outputs[0]
                for t in (a_n, b_n):
                    sp_t = graph.tensors[t]
                    if t not in dram_only and sp_t.role in ("input", "weight", "const") and _can_be_dram_tensor(t):
                        if _align(max(sp_t.nbytes, 1), 64) > self.act_limit:
                            dram_only.add(t)
                a_sz = _align(max(graph.tensors[a_n].nbytes, 1), 64)
                b_sz = _align(max(graph.tensors[b_n].nbytes, 1), 64)
                y_al = 0 if y_n in dram_only else _align(max(graph.tensors[y_n].nbytes, 1), 64)
                m_mm, k_mm = graph.tensors[a_n].shape
                n_mm = graph.tensors[y_n].shape[1]
                b_eb = 4 if (nd.attrs.get("src1_fp32") or graph.tensors[b_n].dtype == "fp32") else 2
                out_fp32 = bool(nd.attrs.get("out_fp32") or graph.tensors[y_n].dtype == "fp32")
                mt_m, nt_m, kt_m = _matmul_tile_dims(
                    m_mm, n_mm, k_mm, b_eb, out_fp32, self.m_tile, self.n_tile, self.k_tile, self.act_limit,
                )
                acc_eb = 4 if (k_mm > kt_m or out_fp32) else 2
                mm_sc = _align(mt_m * kt_m * 2, 64) + _align(nt_m * kt_m * b_eb, 64) + _align(mt_m * nt_m * acc_eb, 64)
                for t in sorted((b_n, a_n), key=lambda x: -graph.tensors[x].nbytes):
                    rem_sz = (0 if a_n in dram_only else a_sz) + (0 if b_n in dram_only else b_sz)
                    sc_need = mm_sc if _matmul_needs_tiling(nd, graph, dram_only) else 0
                    if rem_sz + sc_need + y_al <= self.act_limit:
                        break
                    if t not in dram_only and graph.tensors[t].role in ("input", "weight", "const") and _can_be_dram_tensor(t):
                        dram_only.add(t)

        # Track canonical root for copy(mode="view") alias groups (never alias across gather_idx or dram_only)
        self.root_of = {name: name for name in graph.tensors}
        self.def_node = {name: -1 for name in graph.tensors}
        for i, node in enumerate(graph.nodes):
            for out in node.outputs:
                self.def_node[out] = i
            if node.op == "copy" and node.attrs.get("mode") == "view":
                r_src = self.root_of[node.inputs[0]]
                if (
                    r_src not in gather_idx
                    and node.outputs[0] not in gather_idx
                    and ((r_src in dram_only) == (node.outputs[0] in dram_only))
                ):
                    self.root_of[node.outputs[0]] = r_src

        self.dram_states = {st for st, lay in graph.states.items() if lay == "dram" and st not in dram_only and st not in gather_idx}
        self.sram_states = {st for st, lay in graph.states.items() if lay != "dram" and st not in dram_only and st not in gather_idx}
        for i, node in enumerate(graph.nodes):
            is_pure_view = (
                node.op == "copy"
                and node.attrs.get("mode") == "view"
                and self.root_of[node.outputs[0]] == self.root_of[node.inputs[0]]
            )
            if is_pure_view:
                continue
            for inp in node.inputs:
                if inp not in dram_only and inp not in gather_idx:
                    r = self.root_of[inp]
                    self.last_node_use[r] = max(self.last_node_use.get(r, -1), i)
        self.out_roots = {self.root_of[out] for out in graph.outputs if out not in dram_only and out not in gather_idx}

    def _plan_ping_pong_states(self) -> None:
        graph, sram_plan = self.graph, self.sram_plan
        if not (self.uses_w_pp and self.dram_states):
            return
        ip_next: dict[str, tuple[int, str]] = {}
        first_node_use: dict[str, int] = {}
        for i, node in enumerate(graph.nodes):
            ip_s = node.attrs.get("in_place_dst")
            if ip_s is not None and node.outputs and node.op not in self._W_BANK_OPS:
                ip_next[ip_s] = (i, node.outputs[0])
            for inp in node.inputs:
                if inp not in first_node_use:
                    first_node_use[inp] = i

        raw_pp_cands: list[tuple[int, int, str, str, tuple[str, ...]]] = []
        for st in sorted(self.dram_states):
            if st not in graph.state_updates or graph.state_updates[st] == st:
                continue
            new_t = graph.state_updates[st]
            st_r = self.root_of[st]
            if st_r != st or len(self.vmembers.get(st, (st,))) != 1 or st in self.out_roots:
                continue
            if graph.tensors[st].nbytes > sram_plan.w_slot_bytes:
                continue
            if any(self.root_of[u] == st_r for ost, u in graph.state_updates.items() if ost != st):
                continue
            if st not in first_node_use:
                continue
            chain = [st]
            cur = st
            ok = True
            seen_c = {st}
            while cur != new_t:
                nxt_info = ip_next.get(cur)
                if nxt_info is None:
                    ok = False
                    break
                ni_c, nxt_t = nxt_info
                if (
                    nxt_t in seen_c
                    or self.root_of[nxt_t] != nxt_t
                    or len(self.vmembers.get(nxt_t, (nxt_t,))) != 1
                    or nxt_t in self.out_roots
                    or self.last_node_use.get(cur, -1) != ni_c
                    or graph.tensors[nxt_t].nbytes > sram_plan.w_slot_bytes
                ):
                    ok = False
                    break
                chain.append(nxt_t)
                seen_c.add(nxt_t)
                cur = nxt_t
            if not ok or new_t in self.out_roots or new_t in self.dram_only:
                continue
            other_upd_roots = {self.root_of[u] for ost, u in graph.state_updates.items() if ost != st}
            if any(m in other_upd_roots for m in chain):
                continue
            s_start = first_node_use[st]
            s_end = max(self.def_node[new_t], self.last_node_use.get(new_t, self.def_node[new_t]))
            if s_end < s_start:
                continue
            if any(graph.nodes[k].op in self._W_BANK_OPS for k in range(s_start, s_end + 1)):
                continue
            raw_pp_cands.append((s_start, s_end, st, new_t, tuple(chain)))

        raw_pp_cands.sort(key=lambda item: (item[0], item[1], item[2]))
        selected_pp: list[tuple[int, int, str, str, tuple[str, ...]]] = []
        for cand in raw_pp_cands:
            if not selected_pp or cand[0] > selected_pp[-1][1]:
                selected_pp.append(cand)

        groups: list[list[tuple[int, int, str, str, tuple[str, ...]]]] = []
        for cand in selected_pp:
            if not groups:
                groups.append([cand])
            else:
                prev_end = groups[-1][-1][1]
                if any(graph.nodes[k].op in self._W_BANK_OPS for k in range(prev_end + 1, cand[0])):
                    groups.append([cand])
                else:
                    groups[-1].append(cand)
        for gid, grp in enumerate(groups):
            glen = len(grp)
            g_first, g_last = grp[0][0], grp[-1][1]
            self.pp_blocked_nodes_mut.update(range(g_first, g_last + 1))
            for gpos, (s_start, s_end, st, new_t, members) in enumerate(grp):
                slot = gpos & 1
                s_addr = sram_plan.w_ping if slot == 0 else sram_plan.w_pong
                plan_idx = len(self.pp_plans_list)
                self.pp_plans_list.append(
                    PingPongStatePlan(
                        state=st, final_tensor=new_t, members=members, slot=slot,
                        sram_addr=s_addr, nbytes=graph.tensors[st].nbytes,
                        span_start=s_start, span_end=s_end,
                        group_id=gid, group_pos=gpos, group_len=glen,
                    )
                )
                self.pp_states_set.add(st)
                self.pp_by_start[s_start] = plan_idx
                self.pp_by_end[s_end] = plan_idx
                for m_name in members:
                    self.pp_member_addr[m_name] = s_addr

    def _classify_state_writebacks(self) -> None:
        graph = self.graph
        for st in self.dram_states:
            if st in self.pp_states_set:
                continue
            if st in graph.state_updates:
                new_t = graph.state_updates[st]
                p = self.def_node[new_t]
                st_r = self.root_of[st]
                read_by_other_state = any(
                    self.root_of[u] == st_r for ost, u in graph.state_updates.items() if ost != st
                )
                ret_aliased = (new_t != st) and (st_r in self.out_roots)
                if (
                    p >= 0
                    and new_t not in self.dram_only_outputs
                    and new_t not in self.gather_idx
                    and self.last_node_use.get(st_r, -1) <= p
                    and not ret_aliased
                    and not read_by_other_state
                ):
                    self.dram_state_wb_at.setdefault(p, []).append((st, new_t))
                else:
                    self.deferred_dram_wb.append((st, new_t))

        for i, node in enumerate(graph.nodes):
            if node.op in ("conv_step", "ssm_step"):
                st = self.root_of[node.inputs[1]]
                later_streamed = any(
                    st == self.root_of[w]
                    for j in range(i + 1, self.n_nodes)
                    for w in _weight_inputs(graph.nodes[j])
                )
                if (st in self.dram_states and st not in graph.state_updates) or (
                    later_streamed and (st in self.dram_states or st in self.sram_states)
                ):
                    wb_list = self.inplace_dram_wb_at.setdefault(i, [])
                    if st not in wb_list:
                        wb_list.append(st)

        uses_sets: dict[str, set[int]] = {}
        for i, node in enumerate(graph.nodes):
            is_pure_view = (
                node.op == "copy"
                and node.attrs.get("mode") == "view"
                and self.root_of[node.outputs[0]] == self.root_of[node.inputs[0]]
            )
            if is_pure_view:
                if i in self.dram_state_wb_at:
                    for _, new_t in self.dram_state_wb_at[i]:
                        uses_sets.setdefault(self.root_of[new_t], set()).add(i)
                continue
            for inp in node.inputs:
                if inp not in self.dram_only and inp not in self.gather_idx:
                    uses_sets.setdefault(self.root_of[inp], set()).add(i)

        for out in graph.outputs:
            if out in self.dram_only or out in self.dram_only_outputs:
                continue
            if out in self.gather_idx:
                if self.def_node[out] >= 0:
                    self.epilogue_out_items.append((out, f"out:{out}"))
                continue
            sp_o = graph.tensors[out]
            if sp_o.role in ("const", "weight") and out not in graph.state_updates:
                continue
            if out in self.dram_states and out not in graph.state_updates:
                continue
            self.epilogue_out_items.append((out, f"out:{out}"))
            uses_sets.setdefault(self.root_of[out], set()).add(self.n_nodes)

        for st in graph.states.keys():
            if st in self.sram_states:
                src_name = graph.state_updates.get(st, st)
                self.epilogue_state_items.append((src_name, f"state:{st}"))
                if src_name not in self.gather_idx:
                    uses_sets.setdefault(self.root_of[src_name], set()).add(self.n_nodes)
        for st, new_t in self.deferred_dram_wb:
            self.epilogue_state_items.append((new_t, f"state:{st}"))
            if new_t not in self.gather_idx:
                uses_sets.setdefault(self.root_of[new_t], set()).add(self.n_nodes)

        self.uses_by_root = {r: sorted(us) for r, us in uses_sets.items()}

    def _next_use(self, r: str, after_i: int) -> int:
        us = self.uses_by_root.get(r)
        if not us:
            return 10**9
        idx = bisect_left(us, after_i)
        return us[idx] if idx < len(us) else 10**9

    def _last_use_of(self, r: str) -> int:
        us = self.uses_by_root.get(r)
        return us[-1] if us else -1

    def _record_placement(self, name: str, addr: int, nbytes: int) -> None:
        self.offsets.setdefault(name, addr)
        self.sizes[name] = nbytes
        if nbytes > 0:
            self.touched_banks.setdefault(name, set()).update(
                range(addr // self.bank, (addr + nbytes - 1) // self.bank + 1)
            )

    def _try_alloc_blk(self, sz: int, forbid: tuple[tuple[int, int], ...] = ()) -> int | None:
        for idx, (st, avail) in enumerate(self.free_list):
            if avail < sz:
                continue
            segs = _subtract_forbid(st, avail, forbid) if forbid else [(st, st + avail)]
            for a, b in segs:
                a_al = _align(a, 64)
                if a_al + sz <= b:
                    end_f = st + avail
                    self.free_list.pop(idx)
                    ins_idx = idx
                    if a_al > st:
                        self.free_list.insert(ins_idx, (st, a_al - st))
                        ins_idx += 1
                    if a_al + sz < end_f:
                        self.free_list.insert(ins_idx, (a_al + sz, end_f - (a_al + sz)))
                    self.arena_hwm = max(self.arena_hwm, a_al + sz)
                    if self.fa_bank0_end > 0 and a_al < self.fa_bank0_end:
                        self.fa_consts_clobbered = True
                    return a_al
        return None

    def _free_blk(self, addr: int, sz: int) -> None:
        self.free_list.append((addr, sz))
        self.free_list.sort()
        merged: list[tuple[int, int]] = []
        for st, ln in self.free_list:
            if merged and merged[-1][0] + merged[-1][1] == st:
                merged[-1] = (merged[-1][0], merged[-1][1] + ln)
            else:
                merged.append((st, ln))
        self.free_list[:] = merged

    def _evict_root(
        self, v: str, at_i: int, *, emit_spill: bool = True, ops_dict: dict[int, list[SpillOp]] | None = None,
    ) -> None:
        addr, sz = self.resident.pop(v)
        nb = self.graph.tensors[v].nbytes
        if emit_spill:
            if v not in self.dram_backed:
                target = self.pre_ops_mut if ops_dict is None else ops_dict
                target.setdefault(at_i, []).append(SpillOp("spill", v, addr, nb, dram_key=f"spill:{v}"))
                self.dram_backed.add(v)
                self.spill_tensors.add(v)
                self.spill_count += 1
            self.was_evicted.add(v)
        else:
            self.prologue_tensors.discard(v)
            self.node_offsets.pop((-1, v), None)
        self._free_blk(addr, sz)
        self.spilled.add(v)

    def _ensure_space(
        self, nbytes: int, pinned: set[str], at_i: int, *,
        forbid: tuple[tuple[int, int], ...] = (), emit_spill: bool = True,
        ops_dict: dict[int, list[SpillOp]] | None = None,
    ) -> tuple[int, int]:
        sz = _align(max(nbytes, 1), 64)
        if forbid:
            for v in sorted(list(self.resident)):
                if v not in pinned and _overlaps_forbid(self.resident[v][0], self.resident[v][1], forbid):
                    self._evict_root(v, at_i, emit_spill=emit_spill, ops_dict=ops_dict)
        while True:
            addr = self._try_alloc_blk(sz, self.fa_forbid) if (self.fa_forbid and not forbid) else None
            if addr is None:
                addr = self._try_alloc_blk(sz, forbid)
            if addr is not None:
                return addr, sz
            cands = [v for v in self.resident if v not in pinned]
            if not cands:
                raise MemoryError(f"SRAM activation arena overflow: need {sz}B (limit {self.act_limit}B)")
            victim = max(cands, key=lambda v: (self._next_use(v, at_i), -self.resident[v][1], v))
            self._evict_root(victim, at_i, emit_spill=emit_spill, ops_dict=ops_dict)

    def _reload_dram_key(self, r: str) -> str:
        return f"spill:{r}" if r in self.spill_tensors else f"tensor:{r}"

    def _emit_dram_state_wb(self, at_i: int) -> None:
        for st, new_t in self.dram_state_wb_at.get(at_i, ()):
            nr = self.root_of[new_t]
            self.post_ops_mut.setdefault(at_i, []).append(
                SpillOp("store_state", new_t, self.resident[nr][0], self.graph.tensors[new_t].nbytes, dram_key=f"state:{st}")
            )

    def _place_prologue(self) -> None:
        graph = self.graph
        for m_name, m_addr in self.pp_member_addr.items():
            self._record_placement(m_name, m_addr, graph.tensors[m_name].nbytes)

        # Dedicated gather index bank (preserve 64B guard tail so 256-bit reads never spill into next bank)
        if self.gather_bank_base is not None:
            g_cur, g_lim = self.gather_bank_base, self.gather_bank_base + self.bank - 64
            for name in sorted(self.gather_idx):
                nb = graph.tensors[name].nbytes
                sz = _align(max(nb, 1), 64)
                if g_cur + sz > g_lim:
                    raise MemoryError(f"SRAM gather index bank overflow: {g_cur + sz} > {g_lim}")
                self._record_placement(name, g_cur, nb)
                if self.def_node[name] == -1:
                    self.prologue_tensors.add(name)
                    self.node_offsets[(-1, name)] = g_cur
                g_cur += sz
                self.gather_used += sz
                self.total_unreused += sz

        # Prologue classification: place nearest-use candidates without evicting already-placed nearer-use roots
        pro_cands: list[str] = []
        for name, sp in graph.tensors.items():
            if name in self.dram_only or name in self.gather_idx or name in self.pp_member_addr or self.def_node[name] != -1:
                continue
            if name in self.dram_states or sp.role in ("const", "weight"):
                self.dram_backed.add(name)
                if self.uses_by_root.get(name):
                    self.spilled.add(name)
            elif sp.role == "input" or name in self.sram_states:
                self.dram_backed.add(name)
                if not self.uses_by_root.get(name):
                    continue
                pro_cands.append(name)

        pro_cands.sort(key=lambda r: (0 if r in self.sram_states else 1, self._next_use(r, 0), r))
        for name in pro_cands:
            nb = graph.tensors[name].nbytes
            sz = _align(max(nb, 1), 64)
            addr = self._try_alloc_blk(sz, self.fa_forbid) if self.fa_forbid else None
            if addr is None:
                addr = self._try_alloc_blk(sz)
            if addr is None:
                self.spilled.add(name)
                continue
            self.resident[name] = (addr, sz)
            self.prologue_tensors.add(name)
            self.node_offsets[(-1, name)] = addr
            self._record_placement(name, addr, nb)
            self.counted_unreused.add(name)
            self.total_unreused += sz

    def _allocate_nodes(self) -> None:
        graph = self.graph
        for i, node in enumerate(graph.nodes):
            is_pure_view = (
                node.op == "copy"
                and node.attrs.get("mode") == "view"
                and self.root_of[node.outputs[0]] == self.root_of[node.inputs[0]]
            )
            if is_pure_view:
                r = self.root_of[node.inputs[0]]
                out = node.outputs[0]
                if i in self.dram_state_wb_at and r in self.spilled:
                    sp_r = graph.tensors[r]
                    addr, sz = self._ensure_space(sp_r.nbytes, set(), i)
                    self.spilled.remove(r)
                    self.resident[r] = (addr, sz)
                    kind_v: Literal["reload", "load_const"] = (
                        "load_const" if (sp_r.role in ("const", "weight") and r not in self.was_evicted) else "reload"
                    )
                    self.pre_ops_mut.setdefault(i, []).append(
                        SpillOp(kind_v, r, addr, sp_r.nbytes, dram_key=self._reload_dram_key(r))
                    )
                    if r in self.was_evicted:
                        self.reload_count += 1
                    self._record_placement(r, addr, sp_r.nbytes)
                    if r not in self.counted_unreused:
                        self.counted_unreused.add(r)
                        self.total_unreused += sz
                if r in self.resident:
                    ra = self.resident[r][0]
                    self.node_offsets[(i, node.inputs[0])] = ra
                    self.node_offsets[(i, out)] = ra
                    self._record_placement(out, ra, graph.tensors[out].nbytes)
                else:
                    self.sizes[out] = graph.tensors[out].nbytes
                self._emit_dram_state_wb(i)
                if r in self.resident and self._last_use_of(r) <= i:
                    ra, rsz = self.resident.pop(r)
                    self._free_blk(ra, rsz)
                    self.spilled.discard(r)
                continue

            if node.op == "custom_kernel":
                self._allocate_custom_kernel(i, node)
                continue

            forbid = self.fa_forbid if node.op == "flash_attn" else ()
            if forbid:
                for v in sorted(list(self.resident)):
                    if _overlaps_forbid(self.resident[v][0], self.resident[v][1], forbid):
                        self._evict_root(v, i)

            inp_roots: list[str] = []
            seen_ir: set[str] = set()
            for inp in node.inputs:
                if inp in self.dram_only or inp in self.gather_idx or inp in self.pp_member_addr:
                    continue
                r = self.root_of[inp]
                if r not in seen_ir:
                    seen_ir.add(r)
                    inp_roots.append(r)

            pinned: set[str] = {r for r in inp_roots if r in self.resident}
            for r in inp_roots:
                if r in self.spilled:
                    sp_r = graph.tensors[r]
                    addr, sz = self._ensure_space(sp_r.nbytes, pinned, i, forbid=forbid)
                    self.spilled.remove(r)
                    self.resident[r] = (addr, sz)
                    kind_r: Literal["reload", "load_const"] = (
                        "load_const" if (sp_r.role in ("const", "weight") and r not in self.was_evicted) else "reload"
                    )
                    self.pre_ops_mut.setdefault(i, []).append(
                        SpillOp(kind_r, r, addr, sp_r.nbytes, dram_key=self._reload_dram_key(r))
                    )
                    if r in self.was_evicted:
                        self.reload_count += 1
                    self._record_placement(r, addr, sp_r.nbytes)
                    if r not in self.counted_unreused:
                        self.counted_unreused.add(r)
                        self.total_unreused += sz
                pinned.add(r)

            for inp in node.inputs:
                if inp in self.pp_member_addr:
                    self.node_offsets[(i, inp)] = self.pp_member_addr[inp]
                elif inp not in self.dram_only and inp not in self.gather_idx:
                    self.node_offsets[(i, inp)] = self.resident[self.root_of[inp]][0]

            sc_blks: list[tuple[int, int]] = []
            for tag, sb in _node_scratch_reqs(
                node, graph, self.sram_plan, self.m_tile, self.n_tile, self.k_tile, self.bank, self.act_limit, self.dram_only,
            ):
                sa, ssz = self._ensure_space(sb, pinned, i, forbid=forbid)
                self.total_unreused += ssz
                self.scratch[(i, tag)] = (sa, sb)
                sc_blks.append((sa, ssz))

            ip_src = node.attrs.get("in_place_dst")
            for out in node.outputs:
                if out in self.dram_only:
                    continue
                if out in self.gather_idx:
                    self.node_offsets[(i, out)] = self.offsets[out]
                    continue
                if out in self.pp_member_addr:
                    self.node_offsets[(i, out)] = self.pp_member_addr[out]
                    continue
                nb = graph.tensors[out].nbytes
                aligned = _align(max(nb, 1), 64)
                can_ip = (
                    ip_src is not None
                    and self.root_of[ip_src] == ip_src
                    and ip_src in self.resident
                    and self._last_use_of(ip_src) == i
                    and aligned <= self.resident[ip_src][1]
                    and not _overlaps_forbid(self.resident[ip_src][0], self.resident[ip_src][1], forbid)
                    and not (
                        node.op == "matmul"
                        and node.attrs.get("accumulate")
                        and ip_src in (self.root_of[node.inputs[0]], self.root_of[node.inputs[1]])
                    )
                )
                if can_ip:
                    addr, sz = self.resident.pop(ip_src)
                    pinned.discard(ip_src)
                else:
                    addr, sz = self._ensure_space(nb, pinned, i, forbid=forbid)
                self.resident[out] = (addr, sz)
                pinned.add(out)
                self._record_placement(out, addr, nb)
                self.node_offsets[(i, out)] = addr
                if out not in self.counted_unreused:
                    self.counted_unreused.add(out)
                    self.total_unreused += sz

            if node.op in ("conv_step", "ssm_step"):
                st_r = self.root_of[node.inputs[1]]
                if st_r not in self.inplace_dram_wb_at.get(i, ()):
                    self.dram_backed.discard(st_r)

            for sa, ssz in sc_blks:
                self._free_blk(sa, ssz)
            wb_keep = {self.root_of[new_t] for _, new_t in self.dram_state_wb_at.get(i, ())} | {
                self.root_of[st] for st in self.inplace_dram_wb_at.get(i, ())
            }
            for t_name in node.inputs:
                if t_name in self.dram_only or t_name in self.gather_idx or t_name in self.pp_member_addr:
                    continue
                r = self.root_of[t_name]
                if r in self.resident and r not in wb_keep and self._last_use_of(r) <= i:
                    ra, rsz = self.resident.pop(r)
                    self._free_blk(ra, rsz)
                    self.spilled.discard(r)

            self._emit_dram_state_wb(i)
            for st in self.inplace_dram_wb_at.get(i, ()):
                st_r = self.root_of[st]
                if node.op == "conv_step":
                    c_dim, k_dim = int(node.attrs["c"]), int(node.attrs["k"])
                    w_off = c_dim * k_dim * 2
                    st_nb = c_dim * (k_dim - 1) * 2
                    self.post_ops_mut.setdefault(i, []).append(
                        SpillOp("store_state", st, self.resident[st_r][0] + w_off, st_nb, dram_key=f"state:{st}", dram_offset=w_off)
                    )
                else:
                    self.post_ops_mut.setdefault(i, []).append(
                        SpillOp("store_state", st, self.resident[st_r][0], graph.tensors[st].nbytes, dram_key=f"state:{st}")
                    )

            for t_name in (*node.inputs, *node.outputs):
                if t_name in self.dram_only or t_name in self.gather_idx or t_name in self.pp_member_addr:
                    continue
                r = self.root_of[t_name]
                if r in self.resident and self._last_use_of(r) <= i:
                    ra, rsz = self.resident.pop(r)
                    self._free_blk(ra, rsz)
                    self.spilled.discard(r)

    def _allocate_custom_kernel(self, i: int, node: IRNode) -> None:
        graph = self.graph
        ck_in_roots = {self.root_of[inp] for inp in node.inputs if inp not in self.dram_only and inp not in self.gather_idx}
        for r in sorted(list(self.resident)):
            if self._last_use_of(r) > i:
                self._evict_root(r, i, emit_spill=True)
            elif r in ck_in_roots:
                ra, rsz = self.resident.pop(r)
                if r not in self.dram_backed:
                    nb_r = graph.tensors[r].nbytes
                    self.pre_ops_mut.setdefault(i, []).append(SpillOp("spill", r, ra, nb_r, dram_key=f"spill:{r}"))
                    self.dram_backed.add(r)
                    self.spill_tensors.add(r)
                    self.spill_count += 1
                self._free_blk(ra, rsz)
                self.spilled.discard(r)
            else:
                ra, rsz = self.resident.pop(r)
                self._free_blk(ra, rsz)
                self.spilled.discard(r)

        # Preserve computed Bank-3 gather_idx tensors before custom_kernel clobbers SRAM
        for g_t in sorted(self.gather_idx):
            if 0 <= self.def_node[g_t] < i and g_t not in self.dram_backed:
                need_after = (
                    g_t in node.inputs
                    or g_t in graph.outputs
                    or g_t in self.state_upd_vals
                    or any(g_t in graph.nodes[j].inputs for j in range(i + 1, self.n_nodes))
                )
                if need_after:
                    nb_g = graph.tensors[g_t].nbytes
                    self.pre_ops_mut.setdefault(i, []).append(
                        SpillOp("spill", g_t, self.offsets[g_t], nb_g, dram_key=f"spill:{g_t}")
                    )
                    self.dram_backed.add(g_t)
                    self.spill_tensors.add(g_t)
                    self.spill_count += 1

        for out in node.outputs:
            self.dram_backed.add(out)
            if out not in self.gather_idx and self._last_use_of(out) > i:
                self.spilled.add(out)

        for g_t in sorted(self.gather_idx):
            g_root = self.root_of[g_t]
            g_ready = (
                g_t in self.prologue_tensors
                or g_root in self.prologue_tensors
                or (0 <= self.def_node[g_root] <= i and g_root in self.dram_backed)
            )
            need_restore = any(g_t in graph.nodes[j].inputs for j in range(i + 1, self.n_nodes)) or (
                self.def_node[g_t] >= 0
                and g_t not in self.dram_only_outputs
                and (g_t in graph.outputs or g_t in self.state_upd_vals)
            )
            if g_ready and need_restore:
                self.post_ops_mut.setdefault(i, []).append(
                    SpillOp(
                        "load_const", g_t, self.offsets[g_t], graph.tensors[g_t].nbytes,
                        dram_key=self._reload_dram_key(g_root),
                    )
                )

    def _emit_epilogue(self) -> None:
        graph, n_nodes = self.graph, self.n_nodes
        ep_rem: dict[str, int] = {}
        for t_name, _ in (*self.epilogue_out_items, *self.epilogue_state_items):
            r = self.root_of[t_name]
            ep_rem[r] = ep_rem.get(r, 0) + 1

        def _ensure_ep_resident(r: str) -> int:
            if r not in self.resident:
                sp_r = graph.tensors[r]
                addr, sz = self._ensure_space(sp_r.nbytes, set(), n_nodes)
                self.spilled.discard(r)
                self.resident[r] = (addr, sz)
                self.pre_ops_mut.setdefault(n_nodes, []).append(
                    SpillOp("reload", r, addr, sp_r.nbytes, dram_key=self._reload_dram_key(r))
                )
                if r in self.was_evicted:
                    self.reload_count += 1
                self._record_placement(r, addr, sp_r.nbytes)
                if r not in self.counted_unreused:
                    self.counted_unreused.add(r)
                    self.total_unreused += sz
            return self.resident[r][0]

        def _emit_ep_chunked_copy(
            src_r: str, dst_t: str, src_dkey: str, dst_dkey: str, *, store_kind: Literal["spill", "store_state"] = "store_state",
        ) -> None:
            total_nb = graph.tensors[dst_t].nbytes
            if total_nb <= 0:
                return
            raw_cap = min(self.act_limit, self.bank, 65535)
            chunk_cap = (raw_cap // 64) * 64 if raw_cap >= 64 else raw_cap
            if chunk_cap <= 0:
                raise MemoryError(f"SRAM activation arena too small for epilogue chunked copy (act_limit={self.act_limit})")
            stg_bytes = min(total_nb, chunk_cap)
            stg_addr, stg_sz = self._ensure_space(stg_bytes, set(), n_nodes)
            self.total_unreused += stg_sz
            ep_list = self.pre_ops_mut.setdefault(n_nodes, [])
            for off in range(0, total_nb, chunk_cap):
                sz = min(chunk_cap, total_nb - off)
                ep_list.append(SpillOp("reload", src_r, stg_addr, sz, dram_key=src_dkey, dram_offset=off))
                ep_list.append(SpillOp(store_kind, dst_t, stg_addr, sz, dram_key=dst_dkey, dram_offset=off))
            self._free_blk(stg_addr, stg_sz)

        def _emit_ep_item(t_name: str, dkey: str) -> None:
            r = self.root_of[t_name]
            if t_name in self.gather_idx and self.def_node[t_name] >= 0 and t_name not in self.dram_only_outputs:
                self.pre_ops_mut.setdefault(n_nodes, []).append(
                    SpillOp("store_state", t_name, self.offsets[t_name], graph.tensors[t_name].nbytes, dram_key=dkey)
                )
                ep_rem[r] -= 1
                return
            if (
                dkey.startswith("out:")
                and r == t_name
                and r not in self.resident
                and r in self.dram_backed
                and r not in self.spill_tensors
                and graph.tensors[r].role == "input"
                and r not in graph.state_updates
            ):
                ep_rem[r] -= 1
                return
            if (
                dkey.startswith("state:")
                and r == dkey[6:]
                and r not in self.resident
                and r in self.dram_backed
                and r not in self.spill_tensors
            ):
                ep_rem[r] -= 1
                return
            if r not in self.resident and (
                _align(max(graph.tensors[r].nbytes, 1), 64) > self.act_limit or r in self.dram_only_outputs
            ):
                _emit_ep_chunked_copy(r, t_name, self._reload_dram_key(r), dkey)
                ep_rem[r] -= 1
                return
            ra = _ensure_ep_resident(r)
            self.pre_ops_mut.setdefault(n_nodes, []).append(
                SpillOp("store_state", t_name, ra, graph.tensors[t_name].nbytes, dram_key=dkey)
            )
            ep_rem[r] -= 1
            if ep_rem[r] <= 0 and r in self.resident:
                fa_a, fa_s = self.resident.pop(r)
                self._free_blk(fa_a, fa_s)

        ordered_outs = [it for it in self.epilogue_out_items if self.root_of[it[0]] in self.resident] + [
            it for it in self.epilogue_out_items if self.root_of[it[0]] not in self.resident
        ]
        for t_name, dkey in ordered_outs:
            _emit_ep_item(t_name, dkey)

        rem_states = list(self.epilogue_state_items)
        while rem_states:
            ready_idx: int | None = None
            for idx, (src_t, dkey) in enumerate(rem_states):
                dst_st = dkey[6:]
                blocked = any(
                    j != idx and self.root_of[o_src] == dst_st for j, (o_src, _) in enumerate(rem_states)
                )
                if not blocked:
                    if ready_idx is None or (
                        self.root_of[src_t] in self.resident and self.root_of[rem_states[ready_idx][0]] not in self.resident
                    ):
                        ready_idx = idx
            if ready_idx is not None:
                src_t, dkey = rem_states.pop(ready_idx)
                _emit_ep_item(src_t, dkey)
                continue
            cyc_idx = next((idx for idx, (_, dk) in enumerate(rem_states) if dk[6:] in self.resident), 0)
            src_t, dkey = rem_states.pop(cyc_idx)
            dst_st = dkey[6:]
            if dst_st not in self.spill_tensors:
                if dst_st not in self.resident and _align(max(graph.tensors[dst_st].nbytes, 1), 64) > self.act_limit:
                    self.spill_tensors.add(dst_st)
                    self.spill_count += 1
                    _emit_ep_chunked_copy(dst_st, dst_st, f"tensor:{dst_st}", f"spill:{dst_st}", store_kind="spill")
                else:
                    _ensure_ep_resident(dst_st)
                    self.dram_backed.discard(dst_st)
            _emit_ep_item(src_t, dkey)

    def allocate(self) -> SRAMAllocation:
        self._partition_banks_and_fa()
        self._classify_dram_only()
        self._plan_ping_pong_states()
        self._classify_state_writebacks()
        self._place_prologue()
        self._allocate_nodes()
        self._emit_epilogue()

        for name, r in self.root_of.items():
            if name != r and r in self.offsets:
                self.offsets.setdefault(name, self.offsets[r])
                self.sizes.setdefault(name, self.graph.tensors[name].nbytes)
                self.touched_banks.setdefault(name, set()).update(self.touched_banks.get(r, ()))

        bank_map = {name: frozenset(self.touched_banks.get(name, ())) for name in self.offsets}
        self.sram_plan._cursor = self.arena_hwm
        return SRAMAllocation(
            offsets=self.offsets,
            sizes=self.sizes,
            peak_bytes=self.arena_hwm + self.gather_used,
            total_unreused_bytes=self.total_unreused,
            bank_map=bank_map,
            sram_plan=self.sram_plan,
            flash_attn=self.flash_attn,
            gather_bank_base=self.gather_bank_base,
            flash_attn_prefill=self.flash_attn_prefill,
            scratch=self.scratch,
            pre_ops={k: tuple(v) for k, v in self.pre_ops_mut.items()},
            post_ops={k: tuple(v) for k, v in self.post_ops_mut.items()},
            node_offsets=self.node_offsets,
            spill_tensors=frozenset(self.spill_tensors),
            spill_count=self.spill_count,
            reload_count=self.reload_count,
            gather_idx_base=self.gather_idx_base,
            prologue_tensors=frozenset(self.prologue_tensors),
            root_of=self.root_of,
            dram_only=frozenset(self.dram_only),
            dram_only_outputs=frozenset(self.dram_only_outputs),
            fa_consts_clobbered=self.fa_consts_clobbered,
            pp_plans=tuple(self.pp_plans_list),
            pp_by_start=self.pp_by_start,
            pp_by_end=self.pp_by_end,
            pp_blocked_nodes=frozenset(self.pp_blocked_nodes_mut),
        )


def pass_allocate_sram(
    graph: IRGraph, cfg: TileConfig = EDGE_LPDDR5X_CFG, *, m_tile: int = 32, n_tile: int = 256, k_tile: int = 256,
    fa_b_kv: int | None = None,
) -> SRAMAllocation:
    """Pass 2: Dynamic 8-bank partitioning with Belady MIN live-range DRAM spilling."""
    graph.validate_ssa()
    if m_tile <= 0 or n_tile <= 0 or k_tile <= 0:
        raise ValueError(f"Tile sizes must be positive: m_tile={m_tile}, n_tile={n_tile}, k_tile={k_tile}")
    return _SRAMAllocator(graph, cfg, m_tile=m_tile, n_tile=n_tile, k_tile=k_tile, fa_b_kv=fa_b_kv).allocate()

# ---------------------------------------------------------------------------
# D. Pass 3 — Dual-Regime Auto-Tiler & Double-Buffer DMA Scheduler
# ---------------------------------------------------------------------------

def _encode_typed(arr: np.ndarray, dtype: str) -> bytes:
    if dtype == "bf16":
        return np.ascontiguousarray(fp32_to_bf16_bits(arr), dtype="<u2").tobytes()
    if _is_32b(dtype):
        return np.ascontiguousarray(arr, dtype="<f4" if dtype == "fp32" else "<u4").tobytes()
    raise ValueError(f"Unsupported runtime I/O dtype: {dtype!r}")


def _decode_typed(raw: bytes, shape: tuple[int, ...], dtype: str) -> np.ndarray:
    if dtype == "bf16":
        return bf16_bits_to_fp32(np.frombuffer(raw, dtype="<u2").reshape(shape).copy())
    if _is_32b(dtype):
        return np.frombuffer(raw, dtype="<f4" if dtype == "fp32" else "<u4").reshape(shape).copy()
    raise ValueError(f"Unsupported runtime I/O dtype: {dtype!r}")


@dataclass
class CompiledGraph:
    name: str
    program: bytes
    dram_used: int
    dram_images: list[tuple[int, bytes]]
    io_addrs: dict[str, tuple[int, tuple[int, ...], str]]
    sram_alloc: SRAMAllocation
    bank_proof: BankConflictProof
    cfg: TileConfig
    fused_graph: IRGraph
    output_addrs: dict[str, tuple[int, tuple[int, ...], str]] = field(default_factory=dict)
    pc_spans: tuple[tuple[int, int, str], ...] = ()

    def load_into(self, target: VeltaBackend | TileSim) -> None:
        write_fn = target.write_dram if isinstance(target, VeltaBackend) else target.dram_write
        for addr, blob in self.dram_images:
            write_fn(addr, blob)

    def _encode_inputs(self, inputs: dict[str, Any] | None, *, strict_shape: bool) -> list[tuple[int, bytes]]:
        out: list[tuple[int, bytes]] = []
        for name, arr in (inputs or {}).items():
            if name not in self.io_addrs:
                raise KeyError(f"Unknown input {name!r}; known I/O: {sorted(self.io_addrs)}")
            addr, shape, dtype = self.io_addrs[name]
            a_np = arr.detach().cpu().numpy() if (not strict_shape and hasattr(arr, "detach") and callable(arr.detach)) else np.asarray(arr)
            if strict_shape:
                if tuple(a_np.shape) != shape:
                    raise ValueError(f"Input {name!r} shape {a_np.shape} != expected {shape}")
            else:
                a_np = a_np.reshape(shape)
            out.append((addr, _encode_typed(a_np, dtype)))
        return out

    def initial_dram(self, inputs: dict[str, Any] | None = None) -> bytearray:
        """Build a fresh DRAM byte image hydrated with weights, constants, and optional inputs."""
        dram = bytearray(max(self.dram_used, 64))
        for addr, blob in self.dram_images:
            dram[addr : addr + len(blob)] = blob
        for addr, raw in self._encode_inputs(inputs, strict_shape=False):
            dram[addr : addr + len(raw)] = raw
        return dram

    def execute(self, backend: VeltaBackend, inputs: dict[str, np.ndarray] | None = None) -> tuple[dict[str, np.ndarray], ExecResult]:
        for addr, raw in self._encode_inputs(inputs, strict_shape=True):
            backend.write_dram(addr, raw)
        res = backend.execute(self.program, self.dram_used)
        outputs = {}
        for name in self.fused_graph.outputs:
            addr, shape, dtype = self.output_addrs.get(name, self.io_addrs[name])
            outputs[name] = _decode_typed(backend.read_dram(addr, int(math.prod(shape)) * _elem_bytes(dtype)), shape, dtype)
        return outputs, res


def _pack_dma_2d_size(hi: int, lo: int, ctx: str) -> int:
    if not (0 < hi <= 0xFFF and 0 < lo <= 0xFFF):
        raise ValueError(f"{ctx} exceeds 12-bit DMA field limit (1..4095): hi={hi}, lo={lo}")
    return (hi << 12) | lo


def _emit_ew(prog: list[Inst], subop: VecOp, *, dst: int, src0: int, src1: int = 0, n_elem: int, flags: int = 0) -> None:
    b0, b1, bd = (4 if flags & VEC_SRC0_FP32 else 2), (4 if flags & VEC_SRC1_FP32 else 2), (4 if flags & VEC_DST_FP32 else 2)
    off = 0
    while off < n_elem:
        rem = n_elem - off
        # Keep d0 * d1 <= 65535 (hardware 16-bit vector total_elem) and d1 <= 4095 (12-bit ISA field)
        d0, d1 = (1, rem) if rem <= 4095 else (min(63, rem // 1024), 1024)
        s1_a = src1 if subop == VecOp.SCALE else (src1 + off * b1)
        prog.append(Inst(op=Op.VEC_ELEMWISE, flags=flags, subop=int(subop), dst=dst + off * bd, src0=src0 + off * b0, src1=s1_a, dim0=d0, dim1=d1))
        off += d0 * d1


class _Pass3Lowerer:
    """Pass 3: DRAM layout, dual-regime auto-tiling, double-buffered ISA emission & bank proof."""

    def __init__(
        self, fused: IRGraph, sram_alloc: SRAMAllocation, cfg: TileConfig, *,
        m_tile: int, n_tile: int, k_tile: int, verify_banks: bool,
        external_dram: dict[str, int] | None = None,
        external_dram_tiles: dict[tuple[str, int, int], tuple[int, int]] | None = None,
        dram_arena_start: int = 0,
        fa_consts_dram: int | None = None,
        fa_consts_bytes: int | None = None,
    ) -> None:
        self.fused, self.sram_alloc, self.cfg, self.offsets = fused, sram_alloc, cfg, sram_alloc.offsets
        self.m_tile, self.n_tile, self.k_tile, self.verify_banks = m_tile, n_tile, k_tile, verify_banks
        self.external_dram: dict[str, int] = dict(external_dram) if external_dram else {}
        self.external_dram_tiles = external_dram_tiles
        self.dram_arena_start = _align(dram_arena_start, 64)
        self.dram_ptr, self.dram_images = self.dram_arena_start, []
        self._ext_fa_consts_dram = fa_consts_dram
        self._ext_fa_consts_bytes = fa_consts_bytes
        self._scale_dram_cache: dict[bytes, int] = {}
        self.io_addrs: dict[str, tuple[int, tuple[int, ...], str]] = {}
        self.out_dram: dict[str, int] = {}
        self.output_addrs: dict[str, tuple[int, tuple[int, ...], str]] = {}
        self.tensor_dram: dict[str, int] = {}
        self.spill_dram: dict[str, int] = {}
        self.w_row_dram: dict[str, tuple[int, str, int, int]] = {}
        self.w_tiled_dram: dict[tuple[str, int, int], dict[tuple[int, int], tuple[int, int]]] = {}
        self.gather_shards_dram: dict[str, list[tuple[int, int, int]]] = {}
        self.sched = DoubleBufferScheduler(sram_alloc.sram_plan)
        self.prog, self.bf16_fmt = self.sched.prog, int(FMT_TO_CODE["bf16"])
        self.prefetch_kind: str | None = None
        self.fa = sram_alloc.flash_attn
        self.fa_prefill = sram_alloc.flash_attn_prefill
        self.bcast_ones_dram = self.fa_consts_dram = self.fa_consts_bytes = 0
        self.fa_prefill_consts_dram = self.fa_prefill_consts_bytes = 0
        self._def_node: dict[str, int] = {o: idx for idx, nd in enumerate(fused.nodes) for o in nd.outputs}
        self._alloc_dram()

    def _dalloc(self, nbytes: int, blob: bytes | None = None) -> int:
        addr = self.dram_ptr
        self.dram_ptr = _align(self.dram_ptr + max(nbytes, 1), 64)
        if blob is not None:
            self.dram_images.append((addr, blob))
        return addr

    def _sc(self, i: int, tag: str) -> int | None:
        return self.sram_alloc.scratch[(i, tag)][0] if (i, tag) in self.sram_alloc.scratch else None

    def _addr(self, i: int, name: str) -> int:
        return self.sram_alloc.addr_at(i, name)

    def _raw_w(self, w_name: str) -> tuple[bytes, str, int, int]:
        val = self.fused.data[w_name]
        if isinstance(val, QuantTensor):
            return pack_blocks(val), val.fmt, val.shape[0], val.shape[1]
        arr = np.asarray(val)
        return _encode_typed(arr, "bf16"), "bf16", arr.shape[0], arr.shape[1]

    def _get_w_row(self, w_name: str) -> tuple[int, str, int, int]:
        if w_name not in self.w_row_dram:
            if w_name in self.external_dram:
                ws = self.fused.tensors[w_name]
                fmt = ws.fmt or ws.dtype
                self.w_row_dram[w_name] = (self.external_dram[w_name], fmt, ws.shape[0], ws.shape[1])
            elif w_name in self.tensor_dram and self.fused.tensors[w_name].role in ("input", "state"):
                ws = self.fused.tensors[w_name]
                fmt = ws.fmt or ws.dtype
                self.w_row_dram[w_name] = (self.tensor_dram[w_name], fmt, ws.shape[0], ws.shape[1])
            else:
                raw, fmt, n, k = self._raw_w(w_name)
                self.w_row_dram[w_name] = (self._dalloc(len(raw), raw), fmt, n, k)
        return self.w_row_dram[w_name]

    def _get_w_tiled(self, w_name: str, nt_e: int, kt_e: int) -> dict[tuple[int, int], tuple[int, int]]:
        ws_role = self.fused.tensors[w_name].role
        if ws_role in ("input", "state"):
            raise NotImplementedError(
                f"Dynamic {ws_role} weight {w_name!r} is not supported in tiled/K-chunked linear; "
                f"use IRGraph.matmul(..., transpose_b=True)"
            )
        key = (w_name, nt_e, kt_e)
        if key not in self.w_tiled_dram:
            if self.external_dram_tiles is not None:
                ws = self.fused.tensors[w_name]
                n, k = ws.shape[0], ws.shape[1]
                ext_tiles: dict[tuple[int, int], tuple[int, int]] = {}
                all_hit = True
                for n0 in range(0, n, nt_e):
                    for k0 in range(0, k, kt_e):
                        ext = self.external_dram_tiles.get((w_name, n0, k0))
                        if ext is None:
                            all_hit = False
                            break
                        ext_tiles[(n0, k0)] = ext
                    if not all_hit:
                        break
                if all_hit:
                    self.w_tiled_dram[key] = ext_tiles
                    return ext_tiles
            w_full, fmt, n, k = self._raw_w(w_name)
            full_rb = _row_bytes(k, fmt)
            tiles: dict[tuple[int, int], tuple[int, int]] = {}
            for n0 in range(0, n, nt_e):
                tn = min(nt_e, n - n0)
                for k0 in range(0, k, kt_e):
                    tk = min(kt_e, k - k0)
                    tk_b, k0_b = _row_bytes(tk, fmt), _row_bytes(k0, fmt)
                    chunk = b"".join(w_full[r * full_rb + k0_b : r * full_rb + k0_b + tk_b] for r in range(n0, n0 + tn))
                    tiles[(n0, k0)] = (self._dalloc(len(chunk), chunk), len(chunk))
            self.w_tiled_dram[key] = tiles
        return self.w_tiled_dram[key]

    def _tiled_first_chunk(self, w_name: str) -> tuple[int, int, str]:
        ws = self.fused.tensors[w_name]
        n, k, fmt = ws.shape[0], ws.shape[1], (ws.fmt or ws.dtype)
        _, kt_e = _clamp_tiled2d_mk(1, k, fmt, self.sram_alloc.sram_plan, self.m_tile, self.k_tile)
        nt_e = self.sched._clamp_n_tile(n, kt_e, fmt, self.n_tile)
        return (*self._get_w_tiled(w_name, nt_e, kt_e)[(0, 0)], fmt)

    def _alloc_dram(self) -> None:
        fused = self.fused
        ext = self.external_dram
        for name in fused.inputs:
            sp = fused.tensors[name]
            if name in ext:
                self.tensor_dram[name] = ext[name]
            else:
                blob = _encode_typed(np.asarray(fused.data[name]), sp.dtype) if name in fused.data else None
                self.tensor_dram[name] = self._dalloc(sp.nbytes, blob)
            self.io_addrs[name] = (self.tensor_dram[name], sp.shape, sp.dtype)
        for name in fused.outputs:
            sp = fused.tensors[name]
            r = self.sram_alloc.root_of.get(name, name)
            ext_addr = ext.get(name, ext.get(r))
            if name in fused.state_updates and fused.state_updates[name] != name:
                addr = ext[name] if name in ext else self._dalloc(sp.nbytes)
                self.out_dram[name], self.output_addrs[name] = addr, (addr, sp.shape, sp.dtype)
            elif (name in self.sram_alloc.dram_only or name in self.sram_alloc.dram_only_outputs) and r in self.out_dram:
                addr = self.out_dram[r]
                self.out_dram[name], self.output_addrs[name] = addr, (addr, sp.shape, sp.dtype)
            else:
                if name not in self.io_addrs:
                    if ext_addr is not None:
                        self.tensor_dram[name] = ext_addr
                    else:
                        val = fused.data.get(name)
                        blob = _encode_typed(np.asarray(val), sp.dtype) if (val is not None and not isinstance(val, QuantTensor)) else None
                        self.tensor_dram[name] = self._dalloc(sp.nbytes, blob)
                    self.io_addrs[name] = (self.tensor_dram[name], sp.shape, sp.dtype)
                self.out_dram[name], self.output_addrs[name] = self.tensor_dram[name], self.io_addrs[name]
                if (name in self.sram_alloc.dram_only or name in self.sram_alloc.dram_only_outputs) and r != name and r not in self.out_dram:
                    self.out_dram[r] = self.out_dram[name]
                    self.tensor_dram[r] = self.out_dram[name]

        for name in sorted(self.sram_alloc.dram_only_outputs):
            if name not in self.out_dram:
                r = self.sram_alloc.root_of.get(name, name)
                if r not in self.out_dram:
                    sp = fused.tensors[r]
                    addr = ext[name] if name in ext else (ext[r] if r in ext else self._dalloc(sp.nbytes))
                    self.out_dram[r] = addr
                    self.tensor_dram[r] = addr
                self.out_dram[name] = self.out_dram[r]
                self.tensor_dram[name] = self.out_dram[r]

        # Static gather tables with row_bytes > 4095 used exclusively by gather are pre-sharded in DRAM
        gather_only_sharded: set[str] = set()
        for node in fused.nodes:
            if node.op == "gather":
                t_name = node.inputs[0]
                ts = fused.tensors[t_name]
                if (
                    ts.shape[1] * _elem_bytes(ts.dtype) > 4095
                    and t_name in self.sram_alloc.dram_only
                    and t_name in fused.data
                    and ts.role in ("weight", "const")
                    and t_name not in fused.outputs
                    and all(nd.op == "gather" and nd.inputs[0] == t_name for nd in fused.nodes if t_name in nd.inputs)
                ):
                    gather_only_sharded.add(t_name)

        streamed_weights = {w for nd in fused.nodes for w in _weight_inputs(nd)}
        ck_inputs = {
            t
            for nd in fused.nodes
            if nd.op == "custom_kernel"
            for inp in nd.inputs
            for t in (inp, self.sram_alloc.root_of.get(inp, inp))
        }
        for name, sp in fused.tensors.items():
            if (
                name in self.tensor_dram
                or (name in streamed_weights and name not in self.offsets and name not in ck_inputs and sp.role != "state")
                or name in gather_only_sharded
                or sp.role not in ("const", "state", "weight", "input")
            ):
                continue
            if name in ext:
                self.tensor_dram[name] = ext[name]
            else:
                val = fused.data.get(name)
                raw = pack_blocks(val) if isinstance(val, QuantTensor) else (_encode_typed(np.asarray(val), sp.dtype) if val is not None else bytes(sp.nbytes))
                self.tensor_dram[name] = self._dalloc(len(raw), raw)
            if sp.role in ("state", "input"):
                self.io_addrs[name] = (self.tensor_dram[name], sp.shape, sp.dtype)

        max_ones_n = 0
        max_conv_zero = 0
        self.conv_zero_dram = 0
        for node in fused.nodes:
            if node.op in _LIN_LIKE_OPS and _tensor_m_k(fused.tensors[node.inputs[0]])[0] <= 4:
                for wn in _weight_inputs(node):
                    ws = fused.tensors[wn]
                    wfmt = ws.fmt or ws.dtype
                    if ws.shape[1] <= _decode_k_tile(ws.shape[1], wfmt, self.sram_alloc.sram_plan):
                        self._get_w_row(wn)
            elif node.op == "gather_linear":
                for wn in _weight_inputs(node):
                    self._get_w_row(wn)
            elif node.op == "conv2d":
                y_c = fused.tensors[node.outputs[0]]
                kh_c, kw_c, cin_c = int(node.attrs["kh"]), int(node.attrs["kw"]), int(node.attrs["cin"])
                ph_c, pw_c = int(node.attrs.get("pad_h", 0)), int(node.attrs.get("pad_w", 0))
                k_raw_c = int(node.attrs.get("k_raw", kh_c * kw_c * cin_c))
                k_pad_c = int(node.attrs.get("k_pad", fused.tensors[node.inputs[1]].shape[1]))
                if k_pad_c > k_raw_c or ph_c > 0 or pw_c > 0:
                    _, _, mc_c = _conv2d_spatial_tile(y_c.shape[0], y_c.shape[1], k_pad_c, self.cfg.sram_bank_bytes, self._act_limit())
                    max_conv_zero = max(max_conv_zero, mc_c * k_pad_c * 2)
            elif node.op in ("add", "sub") and "bcast" in node.attrs:
                bc = node.attrs["bcast"]
                if bc["kind"] == "row_scalar":
                    max_ones_n = max(max_ones_n, min(int(bc["n"]), 4096))
                elif bc["kind"] == "scalar":
                    max_ones_n = max(max_ones_n, min(fused.tensors[node.outputs[0]].numel, 4096))
        if max_ones_n > 0:
            self.bcast_ones_dram = self._dalloc(max_ones_n * 2, _encode_typed(np.ones(max_ones_n, dtype=np.float32), "bf16"))
        if max_conv_zero > 0:
            self.conv_zero_dram = self._dalloc(max_conv_zero, bytes(max_conv_zero))
        for name in sorted(self.sram_alloc.spill_tensors):
            self.spill_dram[name] = self._dalloc(fused.tensors[name].nbytes)
        if self.fa is not None:
            if self._ext_fa_consts_dram is not None:
                self.fa_consts_dram = self._ext_fa_consts_dram
                self.fa_consts_bytes = (
                    self._ext_fa_consts_bytes
                    if self._ext_fa_consts_bytes is not None
                    else int(build_flash_attn_consts(self.fa.b_kv, self.fa.hd)[1]["nbytes"])
                )
            else:
                c_arr, meta = build_flash_attn_consts(self.fa.b_kv, self.fa.hd)
                self.fa_consts_dram, self.fa_consts_bytes = self._dalloc(meta["nbytes"], _encode_typed(c_arr, "bf16")), meta["nbytes"]
        if self.fa_prefill is not None:
            cp_arr, cp_meta = build_flash_attn_prefill_consts(self.fa_prefill.b_q, self.fa_prefill.b_kv, self.fa_prefill.hd)
            self.fa_prefill_consts_dram = self._dalloc(cp_meta["nbytes"], _encode_typed(cp_arr, "bf16"))
            self.fa_prefill_consts_bytes = cp_meta["nbytes"]

    # --- Unified barrier-aware prefetch lookahead & dual-regime linear lowering ---

    def _touches_gather_bank(self, i: int, node: IRNode) -> bool:
        gbase = self.sram_alloc.gather_bank_base
        if gbase is None:
            return False
        gend = gbase + self.cfg.sram_bank_bytes
        for t in (*node.inputs, *node.outputs):
            if t in self.sram_alloc.dram_only:
                continue
            addr = self.sram_alloc.node_offsets.get((i, t), self.offsets.get(t))
            if addr is not None and gbase <= addr < gend:
                return True
        return False

    def _next_prefetch(self, after_idx: int, mode: str) -> Any:
        pp_blocked = self.sram_alloc.pp_blocked_nodes
        if after_idx in pp_blocked:
            return None

        def _weight_updated_before(w_cand: str, end_j: int) -> bool:
            if self.fused.tensors[w_cand].role != "state":
                return False
            st_key = f"state:{w_cand}"
            return any(
                op.dram_key == st_key
                for k in range(after_idx, end_j)
                for op in self.sram_alloc.post_ops.get(k, ())
            )

        for j in range(after_idx + 1, len(self.fused.nodes)):
            if j in pp_blocked:
                return None
            nj = self.fused.nodes[j]
            if nj.op not in _PREFETCH_BARRIERS:
                if mode == "gather" and self._touches_gather_bank(j, nj):
                    return None
                continue
            if mode == "gather":
                if nj.op != "gather_linear":
                    return None
                gx, gw_tab, gidx = nj.inputs
                if self._def_node.get(gidx, -1) >= after_idx or _weight_updated_before(gw_tab, j):
                    return None
                _, gk = _tensor_m_k(self.fused.tensors[gx])
                gn_out = int(nj.attrs["n_out"])
                gwd, gfmt, _, _ = self._get_w_row(gw_tab)
                grb = _row_bytes(gk, gfmt)
                if not (1 <= gk <= 4095 and 1 <= grb <= 4095):
                    return None
                gnt = self.sched._clamp_n_tile(gn_out, gk, gfmt, self.n_tile)
                return (gwd, int(FMT_TO_CODE[gfmt]), min(gnt, gn_out), grb, self.offsets[gidx])
            if nj.op not in _LIN_LIKE_OPS:
                return None
            m, w0 = _tensor_m_k(self.fused.tensors[nj.inputs[0]])[0], _weight_inputs(nj)[0]
            if _weight_updated_before(w0, j):
                return None
            if mode == "decode" and m <= 4:
                ws0 = self.fused.tensors[w0]
                wf0 = ws0.fmt or ws0.dtype
                kt0 = _decode_k_tile(ws0.shape[1], wf0, self.sram_alloc.sram_plan)
                if ws0.shape[1] > kt0:
                    return None
                wd, wf, wn_n, wn_k = self._get_w_row(w0)
                if nj.op != "fused_swiglu" and nj.outputs[0] in self.sram_alloc.dram_only:
                    nt0 = _clamp_decode_nt(
                        m, wn_n, kt0, wf, self.sram_alloc.sram_plan, self.n_tile,
                        self.cfg.sram_bank_bytes, self._act_limit(), k_chunked=False, out_is_dram=True,
                    )
                    return (wd, wn_n, wn_k, wf, nt0)
                return (wd, wn_n, wn_k, wf, self.n_tile)
            if mode == "tiled2d" and m > 4:
                return self._tiled_first_chunk(w0)
            return None
        return None

    def _flush_prefetch(self) -> None:
        if self.sched._prefetched is not None:
            self.prog.append(wait_dma(1 << self.sched._prefetched[0]))
            self.sched._prefetched = None
        self.prefetch_kind = None

    def _resolve_spill_dram(self, op: SpillOp) -> int:
        key = op.dram_key or op.tensor
        if key.startswith("spill:"):
            base = self.spill_dram[key[6:]]
        elif key.startswith("tensor:"):
            base = self.tensor_dram[key[7:]]
        elif key.startswith("out:"):
            base = self.out_dram[key[4:]]
        elif key.startswith("state:"):
            base = self.tensor_dram[key[6:]]
        elif op.kind == "spill":
            base = self.spill_dram[key]
        elif key in self.spill_dram:
            base = self.spill_dram[key]
        else:
            base = self.tensor_dram[key]
        return base + op.dram_offset

    def _emit_spill_ops(self, ops: tuple[SpillOp, ...], *, is_epilogue: bool = False) -> None:
        if not ops:
            return
        bank4 = 4 * self.cfg.sram_bank_bytes
        did_wait_comp = is_epilogue
        pending_slot2 = False
        last_dir: str | None = None
        pending_ranges: list[tuple[int, int]] = []
        stored_ep_dram: set[int] = set()
        for op in ops:
            if op.nbytes <= 0:
                continue
            direction = "store" if op.kind in ("spill", "store_state") else "load"
            dram_addr = self._resolve_spill_dram(op)
            if is_epilogue and op.kind == "store_state":
                if dram_addr in stored_ep_dram:
                    continue
                stored_ep_dram.add(dram_addr)
            if not did_wait_comp:
                self.prog.append(wait_comp())
                did_wait_comp = True
            if op.sram_addr + op.nbytes > bank4 and self.sched._prefetched is not None:
                self._flush_prefetch()
            if pending_slot2 and (
                last_dir != direction
                or any(op.sram_addr < hi and lo < op.sram_addr + op.nbytes for lo, hi in pending_ranges)
            ):
                self.prog.append(wait_dma(1 << 2))
                pending_slot2 = False
                pending_ranges.clear()
            fmt_c = _dma_fmt_code(self.fused.tensors[op.tensor].dtype)
            self.prog.append(
                Inst(
                    op=Op.DMA_STORE if direction == "store" else Op.DMA_LOAD,
                    slot=2,
                    fmt=fmt_c,
                    sram_addr=op.sram_addr,
                    dram_addr=dram_addr,
                    size=op.nbytes,
                )
            )
            pending_slot2 = True
            last_dir = direction
            pending_ranges.append((op.sram_addr, op.sram_addr + op.nbytes))
        if pending_slot2 and not is_epilogue:
            self.prog.append(wait_dma(1 << 2))

    def _act_limit(self) -> int:
        sp = self.sram_alloc.sram_plan
        g_base = self.sram_alloc.gather_bank_base
        return (g_base if g_base is not None else sp.act_limit) - 64

    def _dram_addr_of(self, name: str) -> int:
        r = self.sram_alloc.root_of.get(name, name)
        if name in self.out_dram:
            return self.out_dram[name]
        if r in self.out_dram:
            return self.out_dram[r]
        if name in self.tensor_dram:
            return self.tensor_dram[name]
        return self.tensor_dram[r]

    def _emit_dram_load_2d(
        self, sram_addr: int, dram_addr: int, rows: int, col_bytes: int, dram_stride: int, fmt_c: int,
    ) -> None:
        if dram_stride == col_bytes:
            self.prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=fmt_c, sram_addr=sram_addr, dram_addr=dram_addr, size=rows * col_bytes))
        elif rows <= 4095 and col_bytes <= 4095 and dram_stride <= 0xFFFFFF:
            self.prog.append(
                Inst(
                    op=Op.DMA_LOAD_2D, slot=2, fmt=fmt_c, sram_addr=sram_addr, dram_addr=dram_addr,
                    size=_pack_dma_2d_size(rows, col_bytes, "tiled DMA_LOAD_2D"), stride=dram_stride,
                )
            )
        else:
            for r in range(rows):
                self.prog.append(
                    Inst(
                        op=Op.DMA_LOAD, slot=2, fmt=fmt_c,
                        sram_addr=sram_addr + r * col_bytes, dram_addr=dram_addr + r * dram_stride, size=col_bytes,
                    )
                )

    def _get_gather_shards(self, t_name: str, full_rb: int, ck_max: int) -> list[tuple[int, int, int]]:
        if t_name not in self.gather_shards_dram:
            ts = self.fused.tensors[t_name]
            v_rows = ts.shape[0]
            raw = _encode_typed(np.asarray(self.fused.data[t_name]), ts.dtype)
            shards: list[tuple[int, int, int]] = []
            for c0_b in range(0, full_rb, ck_max):
                ck_b = min(ck_max, full_rb - c0_b)
                blob = b"".join(raw[v * full_rb + c0_b : v * full_rb + c0_b + ck_b] for v in range(v_rows))
                shards.append((c0_b, ck_b, self._dalloc(len(blob), blob)))
            self.gather_shards_dram[t_name] = shards
        return self.gather_shards_dram[t_name]

    def _emit_linear_decode_stream_or_kchunk(
        self, *, dst_sram: int | None, dst_dram: int | None, src_sram: int, w_name: str,
        m: int, n: int, k: int, fmt: str, kt: int, nt_e: int,
        s_a_tile: int | None, s_acc: int | None, s_out: int | None, act: str | None,
        next_prefetch: tuple[int, int, int, str, int] | None = None,
    ) -> None:
        op, base_flags = _matmul_op_and_flags(fmt)
        prog, sched = self.prog, self.sched
        act_op = _EW_MAP[act] if act is not None else None
        n_tiles = [(n0, min(nt_e, n - n0)) for n0 in range(0, n, nt_e)]

        if k <= kt:
            # Decode N-chunked output streaming to dst_dram (no K-chunking)
            assert dst_dram is not None and s_out is not None
            wd, _, _, _ = self._get_w_row(w_name)
            rbytes = _row_bytes(k, fmt)
            if sched._prefetched is not None:
                cur_slot, cur_buf, pf_dram, pf_tn, pf_k, pf_fmt = sched._prefetched
                sched._prefetched = None
                exp_pf = (wd + n_tiles[0][0] * rbytes, n_tiles[0][1], k, fmt)
                if (pf_dram, pf_tn, pf_k, pf_fmt) != exp_pf:
                    raise ValueError(
                        f"Prefetched tile mismatch in decode stream: got {(pf_dram, pf_tn, pf_k, pf_fmt)}, expected {exp_pf}"
                    )
            else:
                cur_slot, cur_buf = sched._issue_load(wd + n_tiles[0][0] * rbytes, n_tiles[0][1] * rbytes, fmt)
            for ti, (n0, tn) in enumerate(n_tiles):
                prog.extend([wait_dma(1 << cur_slot), wait_comp()])
                if ti + 1 < len(n_tiles):
                    n1, tn1 = n_tiles[ti + 1]
                    nxt_slot, nxt_buf = sched._issue_load(wd + n1 * rbytes, tn1 * rbytes, fmt)
                elif next_prefetch is not None:
                    nd, nn, nk, nf, nnt = next_prefetch
                    t0 = sched._clamp_n_tile(nn, nk, nf, nnt)
                    pslot, pbuf = sched._issue_load(nd, t0 * _row_bytes(nk, nf), nf)
                    sched._prefetched = (pslot, pbuf, nd, t0, nk, nf)
                    nxt_slot, nxt_buf = -1, -1
                else:
                    nxt_slot, nxt_buf = -1, -1
                for r in range(m):
                    prog.append(
                        Inst(
                            op=op, flags=base_flags, dst=s_out + r * tn * 2,
                            src0=src_sram + r * k * 2, src1=cur_buf, dim0=1, dim1=tn, dim2=k,
                        )
                    )
                prog.append(wait_comp())
                if act_op is not None:
                    _emit_ew(prog, act_op, dst=s_out, src0=s_out, n_elem=m * tn)
                    prog.append(wait_comp())
                self._emit_dram_store_2d(sram_addr=s_out, dram_addr=dst_dram, tm=m, tn=tn, n_full=n, n0=n0)
                cur_slot, cur_buf = nxt_slot, nxt_buf
            return

        # K-chunked decode linear (K > kt, e.g. K = 6144 > 4064) with ping/pong weight prefetch
        assert s_acc is not None
        tile_w = self._get_w_tiled(w_name, nt_e, kt)
        k_steps = list(range(0, k, kt))
        cur_slot, cur_buf = sched._issue_load(*tile_w[(n_tiles[0][0], k_steps[0])], fmt)
        for ti, (n0, tn) in enumerate(n_tiles):
            for ki, k0 in enumerate(k_steps):
                tk = min(kt, k - k0)
                if m == 1:
                    a_buf = src_sram + k0 * 2
                else:
                    assert s_a_tile is not None
                    if ki > 0:
                        prog.append(wait_comp())
                    for r in range(m):
                        _emit_ew(prog, VecOp.COPY, dst=s_a_tile + r * tk * 2, src0=src_sram + (r * k + k0) * 2, n_elem=tk)
                    a_buf = s_a_tile
                prog.extend([wait_comp(), wait_dma(1 << cur_slot)])
                if ki + 1 < len(k_steps):
                    nxt_slot, nxt_buf = sched._issue_load(*tile_w[(n0, k_steps[ki + 1])], fmt)
                elif ti + 1 < len(n_tiles):
                    nxt_slot, nxt_buf = sched._issue_load(*tile_w[(n_tiles[ti + 1][0], k_steps[0])], fmt)
                else:
                    nxt_slot, nxt_buf = -1, -1
                flags = base_flags | (MM_ACCUMULATE if ki > 0 else 0) | (MM_OUT_FP32 if ki < len(k_steps) - 1 else 0)
                prog.append(Inst(op=op, flags=flags, dst=s_acc, src0=a_buf, src1=cur_buf, dim0=m, dim1=tn, dim2=tk))
                cur_slot, cur_buf = nxt_slot, nxt_buf
            prog.append(wait_comp())
            if act_op is not None:
                _emit_ew(prog, act_op, dst=s_acc, src0=s_acc, n_elem=m * tn)
                prog.append(wait_comp())
            if dst_dram is not None:
                self._emit_dram_store_2d(sram_addr=s_acc, dram_addr=dst_dram, tm=m, tn=tn, n_full=n, n0=n0)
            else:
                assert dst_sram is not None
                if m == 1:
                    _emit_ew(prog, VecOp.COPY, dst=dst_sram + n0 * 2, src0=s_acc, n_elem=tn)
                else:
                    for r in range(m):
                        _emit_ew(prog, VecOp.COPY, dst=dst_sram + (r * n + n0) * 2, src0=s_acc + r * tn * 2, n_elem=tn)
                prog.append(wait_comp())

    def _emit_dram_store_2d(
        self, *, sram_addr: int, dram_addr: int, tm: int, tn: int, n_full: int, m0: int = 0, n0: int = 0,
    ) -> None:
        if tm == 1 or n_full == tn:
            self.prog.append(
                Inst(
                    op=Op.DMA_STORE, slot=2, fmt=self.bf16_fmt,
                    sram_addr=sram_addr, dram_addr=dram_addr + (m0 * n_full + n0) * 2, size=tm * tn * 2,
                )
            )
        else:
            for r in range(tm):
                self.prog.append(
                    Inst(
                        op=Op.DMA_STORE, slot=2, fmt=self.bf16_fmt,
                        sram_addr=sram_addr + r * tn * 2, dram_addr=dram_addr + ((m0 + r) * n_full + n0) * 2, size=tn * 2,
                    )
                )
        self.prog.append(wait_dma(1 << 2))

    def _emit_tiled_2d(
        self, *, dst_sram: int | None, src_sram: int, tile_w_dram: dict[tuple[int, int], tuple[int, int]],
        m: int, n: int, k: int, fmt: str, nt: int, kt: int,
        s_a_tile: int | None, s_acc: int | None, act: str | None, next_prefetch: tuple[int, int, str] | None,
        dst_dram: int | None = None,
    ) -> None:
        op, base_flags = _matmul_op_and_flags(fmt)
        prog, sched = self.prog, self.sched
        mt, _ = _clamp_tiled2d_mk(m, k, fmt, self.sram_alloc.sram_plan, self.m_tile, kt)
        k_steps = list(range(0, k, kt))
        act_op = _EW_MAP[act] if act is not None else None
        direct_dst = (dst_dram is None) and (len(k_steps) == 1) and (n == nt) and (m == mt)
        mn_tiles = [(m0, min(mt, m - m0), n0, min(nt, n - n0)) for m0 in range(0, m, mt) for n0 in range(0, n, nt)]
        if sched._prefetched is not None:
            cur_slot, cur_buf = sched._prefetched[:2]
            sched._prefetched = None
        else:
            cur_slot, cur_buf = sched._issue_load(*tile_w_dram[(mn_tiles[0][2], k_steps[0])], fmt)
        for ti, (m0, tm, n0, tn) in enumerate(mn_tiles):
            for ki, k0 in enumerate(k_steps):
                tk = min(kt, k - k0)
                if len(k_steps) == 1:
                    a_buf = src_sram + m0 * k * 2
                else:
                    assert s_a_tile is not None
                    if ki > 0:
                        prog.append(wait_comp())
                    for r in range(tm):
                        _emit_ew(prog, VecOp.COPY, dst=s_a_tile + r * tk * 2, src0=src_sram + ((m0 + r) * k + k0) * 2, n_elem=tk)
                    a_buf = s_a_tile
                prog.extend([wait_comp(), wait_dma(1 << cur_slot)])
                if ki + 1 < len(k_steps):
                    nxt_slot, nxt_buf = sched._issue_load(*tile_w_dram[(n0, k_steps[ki + 1])], fmt)
                elif ti + 1 < len(mn_tiles):
                    nxt_slot, nxt_buf = sched._issue_load(*tile_w_dram[(mn_tiles[ti + 1][2], k_steps[0])], fmt)
                elif next_prefetch is not None:
                    nxt_slot, nxt_buf = sched._issue_load(*next_prefetch)
                    sched._prefetched = (nxt_slot, nxt_buf, next_prefetch[0], next_prefetch[1], 0, next_prefetch[2])
                else:
                    nxt_slot, nxt_buf = -1, -1
                flags = base_flags | (MM_ACCUMULATE if ki > 0 else 0) | (MM_OUT_FP32 if ki < len(k_steps) - 1 else 0)
                out_buf = dst_sram if direct_dst else s_acc
                assert out_buf is not None
                prog.append(Inst(op=op, flags=flags, dst=out_buf, src0=a_buf, src1=cur_buf, dim0=tm, dim1=tn, dim2=tk))
                cur_slot, cur_buf = nxt_slot, nxt_buf
            prog.append(wait_comp())
            out_buf = dst_sram if direct_dst else s_acc
            assert out_buf is not None
            if act_op is not None:
                _emit_ew(prog, act_op, dst=out_buf, src0=out_buf, n_elem=tm * tn)
                prog.append(wait_comp())
            if dst_dram is not None:
                self._emit_dram_store_2d(sram_addr=out_buf, dram_addr=dst_dram, tm=tm, tn=tn, n_full=n, m0=m0, n0=n0)
            elif not direct_dst:
                assert dst_sram is not None
                if n == tn:
                    _emit_ew(prog, VecOp.COPY, dst=dst_sram + m0 * n * 2, src0=out_buf, n_elem=tm * tn)
                else:
                    for r in range(tm):
                        _emit_ew(prog, VecOp.COPY, dst=dst_sram + ((m0 + r) * n + n0) * 2, src0=out_buf + r * tn * 2, n_elem=tn)
                prog.append(wait_comp())

    def _lower_lin(
        self, src_s: int, dst_s: int | None, w_name: str, m: int, *, act: str | None = None,
        lookahead: tuple[int, int, int, str, int] | None = None, lookahead_2d: tuple[int, int, str] | None = None,
        sc_a: int | None = None, sc_acc: int | None = None, sc_out: int | None = None,
        dst_dram: int | None = None, force_tiled2d: bool = False,
    ) -> None:
        ws = self.fused.tensors[w_name]
        n, k, fmt = ws.shape[0], ws.shape[1], (ws.fmt or ws.dtype)
        if m <= 4 and not force_tiled2d:
            kt = _decode_k_tile(k, fmt, self.sram_alloc.sram_plan)
            k_chunked = k > kt
            if k_chunked or dst_dram is not None:
                if k_chunked or self.prefetch_kind != "decode":
                    self._flush_prefetch()
                nt_e = _clamp_decode_nt(
                    m, n, kt, fmt, self.sram_alloc.sram_plan, self.n_tile,
                    self.cfg.sram_bank_bytes, self._act_limit(),
                    k_chunked=k_chunked, out_is_dram=(dst_dram is not None),
                )
                self._emit_linear_decode_stream_or_kchunk(
                    dst_sram=dst_s, dst_dram=dst_dram, src_sram=src_s, w_name=w_name,
                    m=m, n=n, k=k, fmt=fmt, kt=kt, nt_e=nt_e,
                    s_a_tile=sc_a, s_acc=sc_acc, s_out=sc_out, act=act,
                    next_prefetch=None if k_chunked else lookahead,
                )
                self.prefetch_kind = "decode" if self.sched._prefetched is not None else None
                return
            if self.prefetch_kind != "decode":
                self._flush_prefetch()
            assert dst_s is not None
            wd, fmt, n, k = self._get_w_row(w_name)
            self.sched.emit_linear_decode(dst_sram=dst_s, src_sram=src_s, w_dram=wd, m=m, n=n, k=k, fmt=fmt, n_tile=self.n_tile, next_prefetch=lookahead)
            self.prefetch_kind = "decode" if self.sched._prefetched is not None else None
            self.prog.append(wait_comp())
            if act is not None:
                _emit_ew(self.prog, _EW_MAP[act], dst=dst_s, src0=dst_s, n_elem=m * n)
                self.prog.append(wait_comp())
        else:
            if self.prefetch_kind != "tiled2d":
                self._flush_prefetch()
            _, kt_e = _clamp_tiled2d_mk(m, k, fmt, self.sram_alloc.sram_plan, self.m_tile, self.k_tile)
            nt_e = self.sched._clamp_n_tile(n, kt_e, fmt, self.n_tile)
            self._emit_tiled_2d(
                dst_sram=dst_s, src_sram=src_s, tile_w_dram=self._get_w_tiled(w_name, nt_e, kt_e),
                m=m, n=n, k=k, fmt=fmt, nt=nt_e, kt=kt_e, s_a_tile=sc_a, s_acc=sc_acc, act=act,
                next_prefetch=lookahead_2d, dst_dram=dst_dram,
            )
            self.prefetch_kind = "tiled2d" if self.sched._prefetched is not None else None

    def _emit_rmsnorm_inst(
        self, dst_s: int, x_s: int, w_s: int, rows: int, cols: int, eps: float,
        *, x_dtype: str = "bf16", w_dtype: str = "bf16", y_dtype: str = "bf16",
    ) -> None:
        if x_dtype != "bf16" or w_dtype != "bf16" or y_dtype != "bf16":
            raise ValueError(
                f"VEC_REDUCE (rmsnorm) requires bf16 operands (got x={x_dtype!r}, w={w_dtype!r}, y={y_dtype!r})"
            )
        if not (1 <= cols <= 4095):
            raise ValueError(f"VEC_REDUCE (rmsnorm) reduction width cols={cols} exceeds 12-bit ISA limit [1, 4095]")
        eps_pow = max(1, min(8, round(-math.log10(max(float(eps), 1e-12)))))
        for r0 in range(0, rows, 65535):
            tr = min(65535, rows - r0)
            off = r0 * cols * 2
            self.prog.extend([
                Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=dst_s + off, src0=x_s + off, src1=w_s, dim0=tr, dim1=cols, dim2=eps_pow),
                wait_comp(),
            ])

    # --- Op-family ISA emitters ---

    def _emit_linear_family(self, i: int, node: IRNode) -> None:
        op, addr = node.op, lambda t: self._addr(i, t)
        sc_a, sc_acc, sc_out = self._sc(i, "a_tile"), self._sc(i, "acc"), self._sc(i, "out_tile")
        y = node.outputs[0]
        y_dram = self._dram_addr_of(y) if y in self.sram_alloc.dram_only else None
        y_sram = None if y_dram is not None else addr(y)
        if op in ("linear", "fused_linear_act"):
            x, w = node.inputs
            m = _tensor_m_k(self.fused.tensors[x])[0]
            self._lower_lin(
                addr(x), y_sram, w, m, act=node.attrs.get("act"),
                lookahead=self._next_prefetch(i, "decode") if m <= 4 else None,
                lookahead_2d=self._next_prefetch(i, "tiled2d") if m > 4 else None,
                sc_a=sc_a, sc_acc=sc_acc, sc_out=sc_out, dst_dram=y_dram,
            )
        elif op == "fused_swiglu":
            h, wg, wu, wd = node.inputs
            m, inter = _tensor_m_k(self.fused.tensors[h])[0], self.fused.tensors[wg].shape[0]
            s_g, s_u = self._sc(i, "gate"), self._sc(i, "up")
            assert s_g is not None and s_u is not None
            if m <= 4:
                sp_u, sp_d = self.fused.tensors[wu], self.fused.tensors[wd]
                u_row_ok = sp_u.shape[1] <= _decode_k_tile(sp_u.shape[1], sp_u.fmt or sp_u.dtype, self.sram_alloc.sram_plan)
                d_row_ok = (y_dram is None) and (sp_d.shape[1] <= _decode_k_tile(sp_d.shape[1], sp_d.fmt or sp_d.dtype, self.sram_alloc.sram_plan))
                la_u = (*self._get_w_row(wu), self.n_tile) if u_row_ok else None
                la_d = (*self._get_w_row(wd), self.n_tile) if d_row_ok else None
                la_u_fmt = (la_u[0], la_u[2], la_u[3], la_u[1], la_u[4]) if la_u is not None else None
                la_d_fmt = (la_d[0], la_d[2], la_d[3], la_d[1], la_d[4]) if la_d is not None else None
                self._lower_lin(addr(h), s_g, wg, m, lookahead=la_u_fmt, sc_a=sc_a, sc_acc=sc_acc)
                self._lower_lin(addr(h), s_u, wu, m, lookahead=la_d_fmt, sc_a=sc_a, sc_acc=sc_acc)
                _emit_ew(self.prog, VecOp.SILU, dst=s_g, src0=s_g, n_elem=m * inter)
                _emit_ew(self.prog, VecOp.MUL, dst=s_g, src0=s_g, src1=s_u, n_elem=m * inter)
                self.prog.append(wait_comp())
                self._lower_lin(
                    s_g, y_sram, wd, m, lookahead=self._next_prefetch(i, "decode"),
                    sc_a=sc_a, sc_acc=sc_acc, sc_out=sc_out, dst_dram=y_dram,
                )
            else:
                self._lower_lin(addr(h), s_g, wg, m, act="silu", lookahead_2d=self._tiled_first_chunk(wu), sc_a=sc_a, sc_acc=sc_acc)
                self._lower_lin(addr(h), s_u, wu, m, lookahead_2d=self._tiled_first_chunk(wd), sc_a=sc_a, sc_acc=sc_acc)
                _emit_ew(self.prog, VecOp.MUL, dst=s_g, src0=s_g, src1=s_u, n_elem=m * inter)
                self.prog.append(wait_comp())
                self._lower_lin(
                    s_g, y_sram, wd, m, lookahead_2d=self._next_prefetch(i, "tiled2d"),
                    sc_a=sc_a, sc_acc=sc_acc, dst_dram=y_dram,
                )
        else:  # fused_rmsnorm_linear
            x, nw, w = node.inputs
            m, k = _tensor_m_k(self.fused.tensors[x])
            s_norm = self._sc(i, "norm")
            assert s_norm is not None
            ws_r = self.fused.tensors[w]
            wfmt_r = ws_r.fmt or ws_r.dtype
            if self.sched._prefetched is None:
                if m <= 4:
                    if ws_r.shape[1] <= _decode_k_tile(ws_r.shape[1], wfmt_r, self.sram_alloc.sram_plan) and y_dram is None:
                        wd_r, fmt_r, nr, kr = self._get_w_row(w)
                        self.sched.prefetch_first_tile(wd_r, nr, kr, fmt_r, self.n_tile)
                        self.prefetch_kind = "decode"
                else:
                    fc_d, fc_nb, fc_fmt = self._tiled_first_chunk(w)
                    psl, pbf = self.sched._issue_load(fc_d, fc_nb, fc_fmt)
                    self.sched._prefetched = (psl, pbf, fc_d, fc_nb, 0, fc_fmt)
                    self.prefetch_kind = "tiled2d"
            self._emit_rmsnorm_inst(
                s_norm, addr(x), addr(nw), m, k, float(node.attrs.get("eps", 1e-5)),
                x_dtype=self.fused.tensors[x].dtype, w_dtype=self.fused.tensors[nw].dtype,
            )
            self._lower_lin(
                s_norm, y_sram, w, m,
                lookahead=self._next_prefetch(i, "decode") if m <= 4 else None,
                lookahead_2d=self._next_prefetch(i, "tiled2d") if m > 4 else None,
                sc_a=sc_a, sc_acc=sc_acc, sc_out=sc_out, dst_dram=y_dram,
            )

    def _emit_tiled_matmul(self, i: int, node: IRNode) -> None:
        self._flush_prefetch()
        prog = self.prog
        a, b = node.inputs
        y = node.outputs[0]
        a_sp, b_sp, y_sp = self.fused.tensors[a], self.fused.tensors[b], self.fused.tensors[y]
        m, k = a_sp.shape
        n = y_sp.shape[1]
        trans_b = bool(node.attrs.get("transpose_b"))
        src1_fp32 = bool(node.attrs.get("src1_fp32") or b_sp.dtype == "fp32")
        out_fp32 = bool(node.attrs.get("out_fp32") or y_sp.dtype == "fp32")
        b_dt, y_dt = ("fp32" if src1_fp32 else "bf16"), ("fp32" if out_fp32 else "bf16")
        b_eb, y_eb = (4 if src1_fp32 else 2), (4 if out_fp32 else 2)
        b_fmt_c, y_fmt_c = _dma_fmt_code(b_dt), _dma_fmt_code(y_dt)
        b_vfl, y_vfl = _vec_fp32_flags(b_dt, dst_dt=b_dt), _vec_fp32_flags(y_dt, dst_dt=y_dt)
        base_fl = (MM_TRANSPOSE_B if trans_b else 0) | (MM_SRC1_FP32 if src1_fp32 else 0)

        mt, nt, kt = _matmul_tile_dims(m, n, k, b_eb, out_fp32, self.m_tile, self.n_tile, self.k_tile, self._act_limit())
        s_a, s_b, s_acc = self._sc(i, "a_tile"), self._sc(i, "b_tile"), self._sc(i, "acc")
        assert s_a is not None and s_b is not None and s_acc is not None
        a_in_dram = a in self.sram_alloc.dram_only
        b_in_dram = b in self.sram_alloc.dram_only
        y_in_dram = y in self.sram_alloc.dram_only
        a_dram = self._dram_addr_of(a) if a_in_dram else 0
        b_dram = self._dram_addr_of(b) if b_in_dram else 0
        y_dram = self._dram_addr_of(y) if y_in_dram else 0
        s_a_full = 0 if a_in_dram else self._addr(i, a)
        s_b_full = 0 if b_in_dram else self._addr(i, b)
        s_y_full = 0 if y_in_dram else self._addr(i, y)
        k_steps = list(range(0, k, kt))

        for m0 in range(0, m, mt):
            tm = min(mt, m - m0)
            for n0 in range(0, n, nt):
                tn = min(nt, n - n0)
                for ki, k0 in enumerate(k_steps):
                    tk = min(kt, k - k0)
                    did_dma = False
                    if a_in_dram:
                        self._emit_dram_load_2d(s_a, a_dram + (m0 * k + k0) * 2, tm, tk * 2, k * 2, self.bf16_fmt)
                        did_dma = True
                    if b_in_dram:
                        if not trans_b:
                            self._emit_dram_load_2d(s_b, b_dram + (n0 * k + k0) * b_eb, tn, tk * b_eb, k * b_eb, b_fmt_c)
                        else:
                            self._emit_dram_load_2d(s_b, b_dram + (k0 * n + n0) * b_eb, tk, tn * b_eb, n * b_eb, b_fmt_c)
                        did_dma = True
                    if did_dma:
                        prog.append(wait_dma(1 << 2))

                    did_copy = False
                    if a_in_dram:
                        a_buf = s_a
                    elif k == tk:
                        a_buf = s_a_full + m0 * k * 2
                    else:
                        for r in range(tm):
                            _emit_ew(prog, VecOp.COPY, dst=s_a + r * tk * 2, src0=s_a_full + ((m0 + r) * k + k0) * 2, n_elem=tk)
                        a_buf = s_a
                        did_copy = True

                    if b_in_dram:
                        b_buf = s_b
                    elif not trans_b:
                        if k == tk:
                            b_buf = s_b_full + n0 * k * b_eb
                        else:
                            for r in range(tn):
                                _emit_ew(prog, VecOp.COPY, dst=s_b + r * tk * b_eb, src0=s_b_full + ((n0 + r) * k + k0) * b_eb, n_elem=tk, flags=b_vfl)
                            b_buf = s_b
                            did_copy = True
                    else:
                        if n == tn:
                            b_buf = s_b_full + k0 * n * b_eb
                        else:
                            for r in range(tk):
                                _emit_ew(prog, VecOp.COPY, dst=s_b + r * tn * b_eb, src0=s_b_full + ((k0 + r) * n + n0) * b_eb, n_elem=tn, flags=b_vfl)
                            b_buf = s_b
                            did_copy = True
                    if did_copy:
                        prog.append(wait_comp())

                    is_last_k = ki == len(k_steps) - 1
                    fl_k = base_fl | (MM_ACCUMULATE if ki > 0 else 0) | (MM_OUT_FP32 if (out_fp32 or not is_last_k) else 0)
                    prog.extend([Inst(op=Op.MATMUL_BF16, flags=fl_k, dst=s_acc, src0=a_buf, src1=b_buf, dim0=tm, dim1=tn, dim2=tk), wait_comp()])

                if y_in_dram:
                    if n == tn:
                        prog.append(
                            Inst(op=Op.DMA_STORE, slot=2, fmt=y_fmt_c, sram_addr=s_acc, dram_addr=y_dram + m0 * n * y_eb, size=tm * tn * y_eb)
                        )
                    else:
                        for r in range(tm):
                            prog.append(
                                Inst(
                                    op=Op.DMA_STORE, slot=2, fmt=y_fmt_c,
                                    sram_addr=s_acc + r * tn * y_eb, dram_addr=y_dram + ((m0 + r) * n + n0) * y_eb, size=tn * y_eb,
                                )
                            )
                    prog.append(wait_dma(1 << 2))
                else:
                    if n == tn:
                        _emit_ew(prog, VecOp.COPY, dst=s_y_full + m0 * n * y_eb, src0=s_acc, n_elem=tm * tn, flags=y_vfl)
                    else:
                        for r in range(tm):
                            _emit_ew(prog, VecOp.COPY, dst=s_y_full + ((m0 + r) * n + n0) * y_eb, src0=s_acc + r * tn * y_eb, n_elem=tn, flags=y_vfl)
                    prog.append(wait_comp())

    def _emit_gather(self, i: int, node: IRNode) -> None:
        self._flush_prefetch()
        prog = self.prog
        t_name, idx_name = node.inputs
        y = node.outputs[0]
        ts, idx_sp = self.fused.tensors[t_name], self.fused.tensors[idx_name]
        v_rows, d_cols = ts.shape
        n_rows = idx_sp.shape[0]
        elem_b = _elem_bytes(ts.dtype)
        full_rb = d_cols * elem_b
        fmt_c = _dma_fmt_code(ts.dtype)
        s_idx = self._addr(i, idx_name)
        y_in_dram = y in self.sram_alloc.dram_only
        y_dram = self._dram_addr_of(y) if y_in_dram else 0
        s_y = 0 if y_in_dram else self._addr(i, y)
        ck_max, r_tile, gbuf_bytes = _gather_plan(
            n_rows, full_rb, elem_b, self.cfg.sram_bank_bytes, self._act_limit(), y_in_dram,
        )

        if full_rb <= 4095:
            if t_name in self.sram_alloc.dram_only:
                t_dram = self._dram_addr_of(t_name)
            else:
                t_dram = self._dalloc(ts.nbytes)
                prog.extend([
                    Inst(op=Op.DMA_STORE, slot=2, fmt=fmt_c, sram_addr=self._addr(i, t_name), dram_addr=t_dram, size=ts.nbytes),
                    wait_dma(1 << 2),
                ])
            if not y_in_dram:
                for r0 in range(0, n_rows, 4095):
                    rc = min(4095, n_rows - r0)
                    prog.append(
                        Inst(
                            op=Op.DMA_GATHER, slot=2, fmt=fmt_c, sram_addr=s_y + r0 * full_rb, dram_addr=t_dram,
                            size=_pack_dma_2d_size(rc, full_rb, "gather DMA_GATHER"), stride=s_idx + r0 * 4,
                        )
                    )
                prog.append(wait_dma(1 << 2))
            else:
                s_gbuf = self._sc(i, "gather_buf")
                assert s_gbuf is not None
                for r0 in range(0, n_rows, r_tile):
                    rc = min(r_tile, n_rows - r0)
                    prog.extend([
                        Inst(
                            op=Op.DMA_GATHER, slot=2, fmt=fmt_c, sram_addr=s_gbuf, dram_addr=t_dram,
                            size=_pack_dma_2d_size(rc, full_rb, "gather DMA_GATHER"), stride=s_idx + r0 * 4,
                        ),
                        wait_dma(1 << 2),
                        Inst(
                            op=Op.DMA_STORE, slot=2, fmt=fmt_c, sram_addr=s_gbuf,
                            dram_addr=y_dram + r0 * full_rb, size=rc * full_rb,
                        ),
                        wait_dma(1 << 2),
                    ])
            return

        # Column-sharded DMA_GATHER when full_rb > 4095 (hardware row_cols is 12-bit <= 4095)
        s_gbuf = self._sc(i, "gather_buf")
        assert s_gbuf is not None
        if t_name in self.fused.data and ts.role in ("weight", "const") and t_name in self.sram_alloc.dram_only:
            shards = self._get_gather_shards(t_name, full_rb, ck_max)
        else:
            if t_name in self.sram_alloc.dram_only:
                t_dram = self._dram_addr_of(t_name)
            else:
                t_dram = self._dalloc(ts.nbytes)
                prog.extend([
                    Inst(op=Op.DMA_STORE, slot=2, fmt=fmt_c, sram_addr=self._addr(i, t_name), dram_addr=t_dram, size=ts.nbytes),
                    wait_dma(1 << 2),
                ])
            shards = []
            for c0_b in range(0, full_rb, ck_max):
                ck_b = min(ck_max, full_rb - c0_b)
                shard_d = self._dalloc(v_rows * ck_b)
                v_chunk = max(1, min(v_rows, 4095, gbuf_bytes // ck_b))
                for v0 in range(0, v_rows, v_chunk):
                    vc = min(v_chunk, v_rows - v0)
                    self._emit_dram_load_2d(s_gbuf, t_dram + v0 * full_rb + c0_b, vc, ck_b, full_rb, fmt_c)
                    prog.extend([
                        wait_dma(1 << 2),
                        Inst(op=Op.DMA_STORE, slot=2, fmt=fmt_c, sram_addr=s_gbuf, dram_addr=shard_d + v0 * ck_b, size=vc * ck_b),
                        wait_dma(1 << 2),
                    ])
                shards.append((c0_b, ck_b, shard_d))

        vfl = _vec_fp32_flags(ts.dtype, dst_dt=ts.dtype)
        for r0 in range(0, n_rows, r_tile):
            rc = min(r_tile, n_rows - r0)
            for c0_b, ck_b, shard_d in shards:
                prog.extend([
                    Inst(
                        op=Op.DMA_GATHER, slot=2, fmt=fmt_c, sram_addr=s_gbuf, dram_addr=shard_d,
                        size=_pack_dma_2d_size(rc, ck_b, "gather DMA_GATHER"), stride=s_idx + r0 * 4,
                    ),
                    wait_dma(1 << 2),
                ])
                if not y_in_dram:
                    ck_elems = ck_b // elem_b
                    for r in range(rc):
                        _emit_ew(
                            prog, VecOp.COPY, dst=s_y + (r0 + r) * full_rb + c0_b,
                            src0=s_gbuf + r * ck_b, n_elem=ck_elems, flags=vfl,
                        )
                    prog.append(wait_comp())
                else:
                    for r in range(rc):
                        prog.append(
                            Inst(
                                op=Op.DMA_STORE, slot=2, fmt=fmt_c, sram_addr=s_gbuf + r * ck_b,
                                dram_addr=y_dram + (r0 + r) * full_rb + c0_b, size=ck_b,
                            )
                        )
                    prog.append(wait_dma(1 << 2))

    def _emit_matmul_conv(self, i: int, node: IRNode) -> None:
        op, prog = node.op, self.prog
        if op == "matmul":
            if _matmul_needs_tiling(node, self.fused, self.sram_alloc.dram_only):
                self._emit_tiled_matmul(i, node)
                return
            a, b = node.inputs[:2]
            y = node.outputs[0]
            m, k = self.fused.tensors[a].shape
            n = self.fused.tensors[y].shape[1]
            dst_s = self._addr(i, y)
            acc_fl = MM_ACCUMULATE if node.attrs.get("accumulate") else 0
            if acc_fl:
                acc_s = self._addr(i, node.inputs[2])
                if dst_s != acc_s:
                    _emit_ew(prog, VecOp.COPY, dst=dst_s, src0=acc_s, n_elem=m * n, flags=VEC_SRC0_FP32 | VEC_DST_FP32)
                    prog.append(wait_comp())
            fl = (
                (MM_TRANSPOSE_B if node.attrs.get("transpose_b") else 0)
                | (MM_SRC1_FP32 if (node.attrs.get("src1_fp32") or self.fused.tensors[b].dtype == "fp32") else 0)
                | (MM_OUT_FP32 if (node.attrs.get("out_fp32") or self.fused.tensors[y].dtype == "fp32") else 0)
                | acc_fl
            )
            prog.extend([Inst(op=Op.MATMUL_BF16, flags=fl, dst=dst_s, src0=self._addr(i, a), src1=self._addr(i, b), dim0=m, dim1=n, dim2=k), wait_comp()])
            return
        if op == "gather":
            self._emit_gather(i, node)
            return
        if op == "conv2d":
            self._flush_prefetch()
            x, w = node.inputs
            y = node.outputs[0]
            h_in, w_in, cin = int(node.attrs["h"]), int(node.attrs["w"]), int(node.attrs["cin"])
            kh, kw = int(node.attrs["kh"]), int(node.attrs["kw"])
            sh, sw = int(node.attrs.get("stride_h", node.attrs["stride"])), int(node.attrs.get("stride_w", node.attrs["stride"]))
            ph, pw = int(node.attrs.get("pad_h", 0)), int(node.attrs.get("pad_w", 0))
            oh, ow, cout = self.fused.tensors[y].shape
            k_raw, k_pad = int(node.attrs.get("k_raw", kh * kw * cin)), int(node.attrs.get("k_pad", self.fused.tensors[w].shape[1]))
            oh_t, ow_t, m_chunk = _conv2d_spatial_tile(oh, ow, k_pad, self.cfg.sram_bank_bytes, self._act_limit())
            s_im2col = self._sc(i, "im2col")
            s_out_tile = self._sc(i, "conv_out")
            assert s_im2col is not None
            if x in self.sram_alloc.dram_only:
                x_dram = self._dram_addr_of(x)
            else:
                x_dram = self._dalloc(self.fused.tensors[x].nbytes)
                prog.extend([Inst(op=Op.DMA_STORE, slot=2, fmt=self.bf16_fmt, sram_addr=self._addr(i, x), dram_addr=x_dram, size=self.fused.tensors[x].nbytes), wait_dma(1 << 2)])
            need_zero = k_pad > k_raw or ph > 0 or pw > 0
            z_dram = self.conv_zero_dram if need_zero else 0
            y_in_dram = y in self.sram_alloc.dram_only
            y_dram = self._dram_addr_of(y) if y_in_dram else 0
            s_y_full = 0 if y_in_dram else self._addr(i, y)
            force_2d = m_chunk > 4
            sc_a, sc_acc = self._sc(i, "a_tile"), self._sc(i, "acc")

            for oy0 in range(0, oh, oh_t):
                oy1 = min(oh, oy0 + oh_t)
                for ox0 in range(0, ow, ow_t):
                    ox1 = min(ow, ox0 + ow_t)
                    m_cur = (oy1 - oy0) * (ox1 - ox0)
                    pix0 = oy0 * ow + ox0
                    if need_zero:
                        prog.extend([
                            Inst(op=Op.DMA_LOAD, slot=2, fmt=self.bf16_fmt, sram_addr=s_im2col, dram_addr=z_dram, size=m_cur * k_pad * 2),
                            wait_dma(1 << 2),
                        ])
                    local_idx = 0
                    for oy in range(oy0, oy1):
                        for ox in range(ox0, ox1):
                            row_s, iy0, ix0 = s_im2col + local_idx * k_pad * 2, oy * sh - ph, ox * sw - pw
                            local_idx += 1
                            ky0, ky1, kx0, kx1 = max(0, -iy0), min(kh, h_in - iy0), max(0, -ix0), min(kw, w_in - ix0)
                            if ky0 >= ky1 or kx0 >= kx1:
                                continue
                            if kx0 == 0 and kx1 == kw and kw * cin * 2 <= 4095 and w_in * cin * 2 <= 0xFFFFFF:
                                prog.append(
                                    Inst(
                                        op=Op.DMA_LOAD_2D, slot=2, fmt=self.bf16_fmt,
                                        sram_addr=row_s + (ky0 * kw) * cin * 2,
                                        dram_addr=x_dram + ((iy0 + ky0) * w_in + ix0) * cin * 2,
                                        size=_pack_dma_2d_size(ky1 - ky0, kw * cin * 2, "conv2d DMA_LOAD_2D"),
                                        stride=w_in * cin * 2,
                                    )
                                )
                            else:
                                row_bytes = (kx1 - kx0) * cin * 2
                                for ky in range(ky0, ky1):
                                    prog.append(
                                        Inst(
                                            op=Op.DMA_LOAD, slot=2, fmt=self.bf16_fmt,
                                            sram_addr=row_s + (ky * kw + kx0) * cin * 2,
                                            dram_addr=x_dram + ((iy0 + ky) * w_in + (ix0 + kx0)) * cin * 2,
                                            size=row_bytes,
                                        )
                                    )
                    prog.append(wait_dma(1 << 2))
                    if not y_in_dram:
                        self._lower_lin(
                            s_im2col, s_y_full + pix0 * cout * 2, w, m_cur,
                            sc_a=sc_a, sc_acc=sc_acc, force_tiled2d=force_2d,
                        )
                    elif s_out_tile is not None:
                        self._lower_lin(
                            s_im2col, s_out_tile, w, m_cur,
                            sc_a=sc_a, sc_acc=sc_acc, force_tiled2d=force_2d,
                        )
                        prog.extend([
                            Inst(
                                op=Op.DMA_STORE, slot=2, fmt=self.bf16_fmt, sram_addr=s_out_tile,
                                dram_addr=y_dram + pix0 * cout * 2, size=m_cur * cout * 2,
                            ),
                            wait_dma(1 << 2),
                        ])
                    else:
                        self._lower_lin(
                            s_im2col, None, w, m_cur, sc_a=sc_a, sc_acc=sc_acc, sc_out=self._sc(i, "out_tile"),
                            dst_dram=y_dram + pix0 * cout * 2, force_tiled2d=force_2d,
                        )
            return
        # gather_linear
        if self.prefetch_kind != "gather":
            self._flush_prefetch()
        x, w_tab, idx_t = node.inputs
        y = node.outputs[0]
        m, k = _tensor_m_k(self.fused.tensors[x])
        if not (1 <= k <= 4095):
            raise ValueError(f"gather_linear K={k} exceeds 12-bit ISA matmul dim2 limit [1, 4095]")
        n_out = int(node.attrs["n_out"])
        w_dram, fmt, _, _ = self._get_w_row(w_tab)
        mm_op, mm_fl = _matmul_op_and_flags(fmt)
        row_b, fmt_c, s_idx = _row_bytes(k, fmt), int(FMT_TO_CODE[fmt]), self._addr(i, idx_t)
        if not (1 <= row_b <= 4095):
            raise ValueError(
                f"gather_linear row size {row_b}B (K={k}, fmt={fmt!r}) exceeds 12-bit DMA_GATHER row-byte limit [1, 4095]"
            )
        nt_e = self.sched._clamp_n_tile(n_out, k, fmt, self.n_tile)
        tiles = [(n0, min(nt_e, n_out - n0)) for n0 in range(0, n_out, nt_e)]

        def _gather_raw(wd_: int, fc_: int, tn_: int, rb_: int, idx_a_: int) -> tuple[int, int]:
            sl = self.sched._toggle
            buf = self.sched._bufs[sl]
            self.sched._toggle ^= 1
            prog.append(Inst(op=Op.DMA_GATHER, slot=sl, fmt=fc_, sram_addr=buf, dram_addr=wd_, size=_pack_dma_2d_size(tn_, rb_, "gather_linear DMA_GATHER"), stride=idx_a_))
            return sl, buf

        if self.sched._prefetched is not None:
            cur_sl, cur_buf = self.sched._prefetched[:2]
            self.sched._prefetched, self.prefetch_kind = None, None
        else:
            cur_sl, cur_buf = _gather_raw(w_dram, fmt_c, tiles[0][1], row_b, s_idx + tiles[0][0] * 4)
        ngp = self._next_prefetch(i, "gather")
        for ti, (n0, tn) in enumerate(tiles):
            prog.extend([wait_dma(1 << cur_sl), wait_comp()])
            if ti + 1 < len(tiles):
                nxt_sl, nxt_buf = _gather_raw(w_dram, fmt_c, tiles[ti + 1][1], row_b, s_idx + tiles[ti + 1][0] * 4)
            elif ngp is not None:
                nxt_sl, nxt_buf = _gather_raw(*ngp)
                self.sched._prefetched, self.prefetch_kind = (nxt_sl, nxt_buf, ngp[0], ngp[2], 0, "gather"), "gather"
            else:
                nxt_sl, nxt_buf = -1, -1
            for r in range(m):
                prog.append(Inst(op=mm_op, flags=mm_fl, dst=self._addr(i, y) + (r * n_out + n0) * 2, src0=self._addr(i, x) + r * k * 2, src1=cur_buf, dim0=1, dim1=tn, dim2=k))
            cur_sl, cur_buf = nxt_sl, nxt_buf
        prog.append(wait_comp())

    def _emit_copy_structural(self, i: int, node: IRNode) -> None:
        y, mode = node.outputs[0], node.attrs["mode"]
        ys = self.fused.tensors[y]
        if mode == "view":
            if self.sram_alloc.root_of.get(y, y) == self.sram_alloc.root_of.get(node.inputs[0], node.inputs[0]):
                return
            elem_b, fl = _elem_bytes(ys.dtype), _vec_fp32_flags(ys.dtype, dst_dt=ys.dtype)
            sd, s0 = self._addr(i, y), self._addr(i, node.inputs[0])
            if sd != s0:
                _emit_ew(self.prog, VecOp.COPY, dst=sd, src0=s0, n_elem=ys.numel, flags=fl)
                self.prog.append(wait_comp())
            return
        elem_b, fl, sd = _elem_bytes(ys.dtype), _vec_fp32_flags(ys.dtype, dst_dt=ys.dtype), self._addr(i, y)
        if mode == "slice":
            xs = self.fused.tensors[node.inputs[0]]
            d, st, en = int(node.attrs["dim"]), int(node.attrs["start"]), int(node.attrs["end"])
            outer, inner = (int(math.prod(xs.shape[:d])) if d > 0 else 1), (int(math.prod(xs.shape[d + 1 :])) if d + 1 < len(xs.shape) else 1)
            chunk_n, src_base = (en - st) * inner, self._addr(i, node.inputs[0]) + st * inner * elem_b
            src_stride, dst_stride = xs.shape[d] * inner * elem_b, chunk_n * elem_b
            for o in range(outer):
                _emit_ew(self.prog, VecOp.COPY, dst=sd + o * dst_stride, src0=src_base + o * src_stride, n_elem=chunk_n, flags=fl)
        elif mode == "cat":
            d = int(node.attrs["dim"])
            outer, inner = (int(math.prod(ys.shape[:d])) if d > 0 else 1), (int(math.prod(ys.shape[d + 1 :])) if d + 1 < len(ys.shape) else 1)
            dst_stride, dim_off = ys.shape[d] * inner * elem_b, 0
            for inp in node.inputs:
                d_i = self.fused.tensors[inp].shape[d]
                chunk_n, s_in, dst_base = d_i * inner, self._addr(i, inp), sd + dim_off * inner * elem_b
                for o in range(outer):
                    _emit_ew(self.prog, VecOp.COPY, dst=dst_base + o * dst_stride, src0=s_in + o * chunk_n * elem_b, n_elem=chunk_n, flags=fl)
                dim_off += d_i
        elif mode == "transpose":
            xs = self.fused.tensors[node.inputs[0]]
            in_shp, out_shp, s0 = xs.shape, ys.shape, self._addr(i, node.inputs[0])
            perm = tuple(int(p) for p in node.attrs["perm"])
            ns_order = [p for p in perm if in_shp[p] > 1]
            if ns_order == sorted(ns_order):
                _emit_ew(self.prog, VecOp.COPY, dst=sd, src0=s0, n_elem=xs.numel, flags=fl)
            else:
                eff_nd, block = len(in_shp), 1
                while eff_nd > 0 and perm[eff_nd - 1] == eff_nd - 1:
                    block *= in_shp[eff_nd - 1]
                    eff_nd -= 1
                in_strides = [1] * eff_nd
                for d_i in range(eff_nd - 2, -1, -1):
                    in_strides[d_i] = in_strides[d_i + 1] * in_shp[d_i + 1]
                for dst_idx, idx in enumerate(itertools.product(*(range(out_shp[d_i]) for d_i in range(eff_nd)))):
                    src_idx = sum(idx[d_i] * in_strides[perm[d_i]] for d_i in range(eff_nd))
                    _emit_ew(self.prog, VecOp.COPY, dst=sd + dst_idx * block * elem_b, src0=s0 + src_idx * block * elem_b, n_elem=block, flags=fl)
        else:
            raise ValueError(f"Unsupported structural copy mode: {mode!r}")
        self.prog.append(wait_comp())

    def _emit_ew_node(self, i: int, node: IRNode) -> None:
        op = node.op
        if op == "copy" and "mode" in node.attrs:
            self._emit_copy_structural(i, node)
            return
        y, s0 = node.outputs[0], node.inputs[0]
        s1 = node.inputs[1] if len(node.inputs) > 1 else None
        sp0, spy = self.fused.tensors[s0], self.fused.tensors[y]
        sp1 = self.fused.tensors[s1] if s1 is not None else None
        fl = _vec_fp32_flags(sp0.dtype, sp1.dtype if sp1 is not None else None, spy.dtype)
        if "bcast" not in node.attrs:
            _emit_ew(self.prog, _EW_MAP[op], dst=self._addr(i, y), src0=self._addr(i, s0), src1=self._addr(i, s1) if s1 is not None else 0, n_elem=spy.numel, flags=fl)
            self.prog.append(wait_comp())
            return

        assert s1 is not None and sp1 is not None
        b0, b1, bd = _elem_bytes(sp0.dtype), _elem_bytes(sp1.dtype), _elem_bytes(spy.dtype)
        a0, a1, ad = self._addr(i, s0), self._addr(i, s1), self._addr(i, y)
        bc = node.attrs["bcast"]
        kind, swap = bc["kind"], bool(bc.get("swap", False))
        if kind == "last_dim":
            outer, mid, inner = int(bc.get("outer", 1)), int(bc["m"]), int(bc["n"])
            for o in range(outer):
                for r in range(mid):
                    big_off, sm_off = (o * mid + r) * inner, o * inner
                    r_s0 = (a0 + sm_off * b0) if swap else (a0 + big_off * b0)
                    r_s1 = (a1 + big_off * b1) if swap else (a1 + sm_off * b1)
                    _emit_ew(self.prog, _EW_MAP[op], dst=ad + big_off * bd, src0=r_s0, src1=r_s1, n_elem=inner, flags=fl)
            self.prog.append(wait_comp())
            return
        if kind not in ("row_scalar", "scalar"):
            raise ValueError(f"Unsupported broadcast kind: {kind!r}")

        a_big, b_big, dt_big = (a1, b1, sp1.dtype) if swap else (a0, b0, sp0.dtype)
        a_sm, b_sm, dt_sm = (a0, b0, sp0.dtype) if swap else (a1, b1, sp1.dtype)
        if op == "mul":
            sc_fl = _vec_fp32_flags(dt_big, dt_sm, spy.dtype)
            m_r, n_r = (int(bc["m"]), int(bc["n"])) if kind == "row_scalar" else (1, spy.numel)
            for r in range(m_r):
                _emit_ew(self.prog, VecOp.SCALE, dst=ad + r * n_r * bd, src0=a_big + r * n_r * b_big, src1=a_sm + r * b_sm, n_elem=n_r, flags=sc_fl)
            self.prog.append(wait_comp())
            return

        s_ones, s_tmp = self._sc(i, "bcast_ones"), self._sc(i, "bcast_tmp")
        assert s_ones is not None and s_tmp is not None
        row_n = int(bc["n"]) if kind == "row_scalar" else spy.numel
        chunk = min(row_n, 4096)
        self.prog.extend([Inst(op=Op.DMA_LOAD, slot=2, fmt=self.bf16_fmt, sram_addr=s_ones, dram_addr=self.bcast_ones_dram, size=chunk * 2), wait_dma(1 << 2)])
        exp_fl = _vec_fp32_flags("bf16", dt_sm, dt_sm)

        def _ew_swapped(dst_a: int, big_a: int, cnt: int) -> None:
            _emit_ew(self.prog, _EW_MAP[op], dst=dst_a, src0=s_tmp if swap else big_a, src1=big_a if swap else s_tmp, n_elem=cnt, flags=fl)

        if kind == "row_scalar":
            for r in range(int(bc["m"])):
                _emit_ew(self.prog, VecOp.SCALE, dst=s_tmp, src0=s_ones, src1=a_sm + r * b_sm, n_elem=chunk, flags=exp_fl)
                self.prog.append(wait_comp())
                base_d, base_big = ad + r * row_n * bd, a_big + r * row_n * b_big
                for off in range(0, row_n, chunk):
                    _ew_swapped(base_d + off * bd, base_big + off * b_big, min(chunk, row_n - off))
                self.prog.append(wait_comp())
        else:
            _emit_ew(self.prog, VecOp.SCALE, dst=s_tmp, src0=s_ones, src1=a_sm, n_elem=chunk, flags=exp_fl)
            self.prog.append(wait_comp())
            for off in range(0, spy.numel, chunk):
                _ew_swapped(ad + off * bd, a_big + off * b_big, min(chunk, spy.numel - off))
            self.prog.append(wait_comp())

    def _emit_reduce(self, i: int, node: IRNode) -> None:
        op, x, y = node.op, node.inputs[0], node.outputs[0]
        rows, cols = _tensor_m_k(self.fused.tensors[x])
        if op == "rmsnorm":
            if self.sched._prefetched is None:
                if node.attrs.get("prefetch_next") and rows <= 4:
                    npf = self._next_prefetch(i, "decode")
                    if npf is not None:
                        self.sched.prefetch_first_tile(*npf)
                        self.prefetch_kind = "decode"
                elif rows > 4:
                    npf2 = self._next_prefetch(i, "tiled2d")
                    if npf2 is not None:
                        psl, pbf = self.sched._issue_load(*npf2)
                        self.sched._prefetched = (psl, pbf, npf2[0], npf2[1], 0, npf2[2])
                        self.prefetch_kind = "tiled2d"
            self._emit_rmsnorm_inst(
                self._addr(i, y), self._addr(i, x), self._addr(i, node.inputs[1]), rows, cols, float(node.attrs.get("eps", 1e-5)),
                x_dtype=self.fused.tensors[x].dtype, w_dtype=self.fused.tensors[node.inputs[1]].dtype, y_dtype=self.fused.tensors[y].dtype,
            )
        else:
            x_dt, y_dt = self.fused.tensors[x].dtype, self.fused.tensors[y].dtype
            if x_dt != "bf16" or y_dt != "bf16":
                raise ValueError(f"VEC_REDUCE ({op}) requires bf16 operands (got x={x_dt!r}, y={y_dt!r})")
            if not (1 <= cols <= 4095):
                raise ValueError(f"VEC_REDUCE ({op}) reduction width cols={cols} exceeds 12-bit ISA limit [1, 4095]")
            dst_row_b = cols * 2 if op == "softmax" else 2
            src_a, dst_a = self._addr(i, x), self._addr(i, y)
            for r0 in range(0, rows, 65535):
                tr = min(65535, rows - r0)
                self.prog.extend([
                    Inst(op=Op.VEC_REDUCE, subop=_RED_MAP[op], dst=dst_a + r0 * dst_row_b, src0=src_a + r0 * cols * 2, dim0=tr, dim1=cols),
                    wait_comp(),
                ])

    def _emit_attn(self, i: int, node: IRNode) -> None:
        s_sc = self._sc(i, "scale")
        assert s_sc is not None
        sc_blob = _encode_typed(np.array([float(node.attrs["scale"])], dtype=np.float32), "bf16")
        sc_d = self._scale_dram_cache.get(sc_blob)
        if sc_d is None:
            sc_d = self._dalloc(64, sc_blob)
            self._scale_dram_cache[sc_blob] = sc_d
        if node.op == "flash_attn" and node.attrs.get("prefill"):
            assert self.fa_prefill is not None
            self._flush_prefetch()
            self.prog.append(wait_comp())
            self.prog.extend([
                Inst(op=Op.DMA_LOAD, slot=2, fmt=self.bf16_fmt, sram_addr=s_sc, dram_addr=sc_d, size=2),
                Inst(
                    op=Op.DMA_LOAD, slot=2, fmt=self.bf16_fmt,
                    sram_addr=self.fa_prefill.consts, dram_addr=self.fa_prefill_consts_dram,
                    size=self.fa_prefill_consts_bytes,
                ),
            ])
            q, k, v = node.inputs
            y = node.outputs[0]
            in_dram: list[int] = []
            for t in (q, k, v):
                if t in self.sram_alloc.dram_only:
                    in_dram.append(self._dram_addr_of(t))
                else:
                    nb = self.fused.tensors[t].nbytes
                    d_tmp = self._dalloc(nb)
                    self.prog.append(
                        Inst(op=Op.DMA_STORE, slot=2, fmt=self.bf16_fmt, sram_addr=self._addr(i, t), dram_addr=d_tmp, size=nb)
                    )
                    in_dram.append(d_tmp)
            self.prog.append(wait_dma(1 << 2))
            y_in_dram = y in self.sram_alloc.dram_only
            emit_tiled_flash_attention_prefill(
                self.prog,
                fa=self.fa_prefill,
                q_dram=in_dram[0],
                k_dram=in_dram[1],
                v_dram=in_dram[2],
                o_dram=self._dram_addr_of(y) if y_in_dram else None,
                s_o=None if y_in_dram else self._addr(i, y),
                s_scale=s_sc,
                n_h=int(node.attrs["n_heads"]),
                n_kv=int(node.attrs["n_kv_heads"]),
                sq=int(node.attrs["sq"]),
                sk=int(node.attrs["sk"]),
                hd=int(node.attrs["head_dim"]),
                causal=bool(node.attrs.get("causal", True)),
            )
        elif node.op == "flash_attn":
            assert self.fa is not None
            self._flush_prefetch()
            self.prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=self.bf16_fmt, sram_addr=s_sc, dram_addr=sc_d, size=2))
            if self.sram_alloc.fa_consts_clobbered:
                self.prog.append(
                    Inst(op=Op.DMA_LOAD, slot=2, fmt=self.bf16_fmt, sram_addr=self.fa.consts, dram_addr=self.fa_consts_dram, size=self.fa_consts_bytes)
                )
            self.prog.append(wait_dma(1 << 2))
            q, kn, vn, kc, vc = node.inputs
            emit_tiled_flash_attention(
                self.prog, fa=self.fa, s_q=self._addr(i, q), s_k=self._addr(i, kn), s_v=self._addr(i, vn),
                s_o=self._addr(i, node.outputs[0]), s_scale=s_sc, k_cache_dram=self.tensor_dram[kc], v_cache_dram=self.tensor_dram[vc],
                n_h=int(node.attrs["n_heads"]), n_kv=int(node.attrs["n_kv_heads"]), hd=int(node.attrs["head_dim"]),
                pos=int(node.attrs["pos"]), max_ctx=int(node.attrs["max_ctx"]), store_kv=bool(node.attrs.get("store_kv", True)),
            )
        else:  # paged_attn
            self._flush_prefetch()
            self.prog.extend([Inst(op=Op.DMA_LOAD, slot=2, fmt=self.bf16_fmt, sram_addr=s_sc, dram_addr=sc_d, size=2), wait_dma(1 << 2)])
            q, kp, vp, pidx = node.inputs
            hd, sl = int(node.attrs["hd"]), int(node.attrs["seq_len"])
            s_k, s_v, s_scv = self._sc(i, "k"), self._sc(i, "v"), self._sc(i, "scores")
            assert s_k is not None and s_v is not None and s_scv is not None
            self.prog.extend([
                Inst(op=Op.DMA_GATHER, slot=2, fmt=self.bf16_fmt, sram_addr=s_k, dram_addr=self.tensor_dram[kp], size=_pack_dma_2d_size(sl, hd * 2, "paged_attn DMA_GATHER"), stride=self._addr(i, pidx)),
                Inst(op=Op.DMA_GATHER, slot=3, fmt=self.bf16_fmt, sram_addr=s_v, dram_addr=self.tensor_dram[vp], size=_pack_dma_2d_size(sl, hd * 2, "paged_attn DMA_GATHER"), stride=self._addr(i, pidx)),
                wait_dma((1 << 2) | (1 << 3)),
                Inst(op=Op.MATMUL_BF16, dst=s_scv, src0=self._addr(i, q), src1=s_k, dim0=1, dim1=sl, dim2=hd),
                wait_comp(),
                Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SCALE, dst=s_scv, src0=s_scv, src1=s_sc, dim0=1, dim1=sl),
                Inst(op=Op.VEC_REDUCE, subop=ReduceOp.SOFTMAX, dst=s_scv, src0=s_scv, dim0=1, dim1=sl),
                wait_comp(),
                Inst(op=Op.MATMUL_BF16, flags=MM_TRANSPOSE_B, dst=self._addr(i, node.outputs[0]), src0=s_scv, src1=s_v, dim0=1, dim1=hd, dim2=sl),
                wait_comp(),
            ])

    def _emit_simple_hw(self, i: int, node: IRNode) -> None:
        op, y = node.op, node.outputs[0]
        if op == "rope":
            x, cs = node.inputs
            n_h, hd = self.fused.tensors[x].shape
            inst = Inst(op=Op.ROPE, dst=self._addr(i, y), src0=self._addr(i, x), src1=self._addr(i, cs), dim0=n_h, dim1=hd)
        elif op == "conv_step":
            x, ws = node.inputs
            inst = Inst(op=Op.CONV_STEP, dst=self._addr(i, y), src0=self._addr(i, x), src1=self._addr(i, ws), dim0=int(node.attrs["c"]), dim1=int(node.attrs["k"]))
        elif op == "ssm_step":
            params, st = node.inputs
            inst = Inst(op=Op.SSM_STEP, dst=self._addr(i, y), src0=self._addr(i, params), src1=self._addr(i, st), dim0=int(node.attrs["d"]))
        else:
            x = node.inputs[0]
            h, w_dim = self.fused.tensors[x].shape
            inst = Inst(op=Op.RESIZE_POOL, subop=_POOL_MAP[node.attrs["mode"]], dst=self._addr(i, y), src0=self._addr(i, x), dim0=h, dim1=w_dim, dim2=int(node.attrs["k"]))
        self.prog.extend([inst, wait_comp()])

    def _custom_kernel_input_dram(self, name: str) -> int:
        r = self.sram_alloc.root_of.get(name, name)
        if r in self.spill_dram:
            return self.spill_dram[r]
        if name in self.sram_alloc.dram_only_outputs or r in self.sram_alloc.dram_only_outputs:
            if name in self.out_dram:
                return self.out_dram[name]
            if r in self.out_dram:
                return self.out_dram[r]
        if name in self.tensor_dram:
            return self.tensor_dram[name]
        if r in self.tensor_dram:
            return self.tensor_dram[r]
        return self.out_dram[name] if name in self.out_dram else self.out_dram[r]

    def _emit_custom_kernel(self, i: int, node: IRNode) -> None:
        ck = node.attrs.get("kernel")
        kdef = node.attrs.get("kernel_def")
        ckw = dict(node.attrs.get("compile_kwargs") or {})
        if kdef is not None:
            if ck is None or (ck.cfg.sram_kb, ck.cfg.sram_banks) != (self.cfg.sram_kb, self.cfg.sram_banks):
                ck = kdef.compile(**{**ckw, "cfg": self.cfg})
        elif ck is None:
            raise ValueError(f"custom_kernel node {i} is missing compiled kernel")
        elif (ck.cfg.sram_kb, ck.cfg.sram_banks) != (self.cfg.sram_kb, self.cfg.sram_banks):
            raise ValueError(
                f"Pre-compiled custom_kernel {ck.name!r} targets "
                f"({ck.cfg.sram_kb}KB/{ck.cfg.sram_banks} banks), incompatible with "
                f"compile_graph cfg ({self.cfg.sram_kb}KB/{self.cfg.sram_banks} banks)"
            )

        if len(node.inputs) != len(ck._inputs):
            raise ValueError(
                f"custom_kernel {ck.name!r} expects {len(ck._inputs)} input(s), got {len(node.inputs)}"
            )
        if len(node.outputs) != len(ck.outputs):
            raise ValueError(
                f"custom_kernel {ck.name!r} produces {len(ck.outputs)} output(s), got {len(node.outputs)}"
            )
        exp_out_names = node.attrs.get("out_arg_names")
        if exp_out_names is not None and tuple(exp_out_names) != tuple(ck.outputs):
            raise ValueError(
                f"custom_kernel {ck.name!r} declared output names {list(exp_out_names)} != kernel outputs {list(ck.outputs)}"
            )
        for inp_ir, arg_nm in zip(node.inputs, ck._inputs):
            sp = self.fused.tensors[inp_ir]
            buf = ck.args[arg_nm]
            sp_dt = sp.fmt if sp.fmt is not None else sp.dtype
            if sp.shape != buf.shape or sp_dt != buf.dtype:
                raise ValueError(
                    f"custom_kernel {ck.name!r} input {arg_nm!r} expects ({buf.shape}, {buf.dtype}), "
                    f"got {inp_ir!r} ({sp.shape}, {sp_dt})"
                )
        for out_ir, arg_nm in zip(node.outputs, ck.outputs):
            sp = self.fused.tensors[out_ir]
            buf = ck.args[arg_nm]
            sp_dt = sp.fmt if sp.fmt is not None else sp.dtype
            if sp.shape != buf.shape or sp_dt != buf.dtype:
                raise ValueError(
                    f"custom_kernel {ck.name!r} output {arg_nm!r} expects ({buf.shape}, {buf.dtype}), "
                    f"got {out_ir!r} ({sp.shape}, {sp_dt})"
                )

        self._flush_prefetch()
        self.prog.append(Inst(op=Op.WAIT, flags=WAIT_ALL))

        reloc_intervals: list[tuple[int, int, int]] = []
        for old_addr, blob in ck.dram_images:
            if not blob:
                continue
            new_addr = self._dalloc(len(blob), blob)
            reloc_intervals.append((old_addr, old_addr + len(blob), new_addr))

        in_map = dict(zip(ck._inputs, node.inputs))
        out_map = dict(zip(ck.outputs, node.outputs))
        chunk_max = min(self.cfg.sram_bank_bytes, 0xFFF000)
        for arg_nm, buf in ck.args.items():
            is_in = arg_nm in in_map
            is_out = arg_nm in out_map
            if is_in and not is_out:
                new_addr = self._custom_kernel_input_dram(in_map[arg_nm])
            elif is_out and not is_in:
                new_addr = self.out_dram[out_map[arg_nm]]
            elif is_in and is_out:
                src_dram = self._custom_kernel_input_dram(in_map[arg_nm])
                dst_dram = self.out_dram[out_map[arg_nm]]
                fmt_c = int(FMT_TO_CODE[buf.dtype]) if buf.dtype in FMT_TO_CODE else self.bf16_fmt
                for off in range(0, buf.nbytes, chunk_max):
                    sz = min(chunk_max, buf.nbytes - off)
                    self.prog.extend([
                        Inst(op=Op.DMA_LOAD, slot=0, fmt=fmt_c, sram_addr=0, dram_addr=src_dram + off, size=sz),
                        wait_dma(1 << 0),
                        Inst(op=Op.DMA_STORE, slot=0, fmt=fmt_c, sram_addr=0, dram_addr=dst_dram + off, size=sz),
                        wait_dma(1 << 0),
                    ])
                new_addr = dst_dram
            else:
                continue
            if buf.nbytes > 0:
                reloc_intervals.append((buf.addr, buf.addr + buf.nbytes, new_addr))

        reloc_intervals.sort(key=lambda iv: iv[0])
        for idx_iv in range(1, len(reloc_intervals)):
            if reloc_intervals[idx_iv][0] < reloc_intervals[idx_iv - 1][1]:
                raise ValueError(f"custom_kernel {ck.name!r} has overlapping DRAM relocation intervals")

        body = list(ck.insts)
        if body and body[-1].op == Op.HALT:
            body.pop()

        base_pc = len(self.prog)
        for k_pc, inst in enumerate(body):
            if inst.op == Op.HALT:
                raise ValueError(f"custom_kernel {ck.name!r} contains non-trailing Op.HALT at pc={k_pc}")
            if inst.op == Op.LOOP:
                if not (0 <= inst.dst < k_pc):
                    raise ValueError(
                        f"custom_kernel {ck.name!r} has invalid LOOP target {inst.dst} at pc={k_pc}"
                    )
                self.prog.append(
                    Inst(
                        op=Op.LOOP, flags=inst.flags, subop=inst.subop,
                        dst=base_pc + inst.dst, src0=inst.src0, src1=inst.src1,
                        dim0=inst.dim0, dim1=inst.dim1, dim2=inst.dim2,
                    )
                )
            elif inst.op in DMA_OPS:
                matched: tuple[int, int, int] | None = None
                for iv in reloc_intervals:
                    if iv[0] <= inst.dram_addr < iv[1]:
                        matched = iv
                        break
                if matched is None:
                    raise ValueError(
                        f"custom_kernel {ck.name!r} pc={k_pc} ({inst.op.name}) references "
                        f"unrelocatable DRAM addr 0x{inst.dram_addr:x}"
                    )
                old_s, old_e, new_s = matched
                if inst.op in (Op.DMA_LOAD, Op.DMA_STORE) and inst.dram_addr + inst.size > old_e:
                    raise ValueError(
                        f"custom_kernel {ck.name!r} pc={k_pc} ({inst.op.name}) DRAM transfer "
                        f"[0x{inst.dram_addr:x}, 0x{inst.dram_addr + inst.size:x}) exceeds region end 0x{old_e:x}"
                    )
                if inst.op == Op.DMA_LOAD_2D:
                    rows = (inst.size >> 12) & 0xFFF
                    col_b = inst.size & 0xFFF
                    if rows > 0 and inst.dram_addr + (rows - 1) * inst.stride + col_b > old_e:
                        raise ValueError(
                            f"custom_kernel {ck.name!r} pc={k_pc} (DMA_LOAD_2D) exceeds region end 0x{old_e:x}"
                        )
                if inst.op == Op.DMA_GATHER:
                    n_idx = (inst.size >> 12) & 0xFFF
                    row_b = inst.size & 0xFFF
                    if n_idx > 0 and inst.dram_addr + row_b > old_e:
                        raise ValueError(
                            f"custom_kernel {ck.name!r} pc={k_pc} (DMA_GATHER) exceeds region end 0x{old_e:x}"
                        )
                reloc_dram = new_s + (inst.dram_addr - old_s)
                self.prog.append(
                    Inst(
                        op=inst.op, flags=inst.flags, subop=inst.subop,
                        slot=inst.slot, fmt=inst.fmt, sram_addr=inst.sram_addr,
                        dram_addr=reloc_dram, size=inst.size, stride=inst.stride,
                    )
                )
            else:
                self.prog.append(inst)

        self.prog.append(Inst(op=Op.WAIT, flags=WAIT_ALL))

    _OP_EMITTERS: dict[str, str] = {
        **{op: "_emit_linear_family" for op in _LIN_LIKE_OPS},
        **{op: "_emit_matmul_conv" for op in ("matmul", "conv2d", "gather_linear", "gather")},
        **{op: "_emit_ew_node" for op in _EW_MAP},
        **{op: "_emit_reduce" for op in _RED_MAP},
        **{op: "_emit_attn" for op in ("flash_attn", "paged_attn")},
        **{op: "_emit_simple_hw" for op in ("rope", "conv_step", "ssm_step", "pool")},
        "custom_kernel": "_emit_custom_kernel",
    }

    def compile(self) -> CompiledGraph:
        fused, prog = self.fused, self.prog
        loaded_pro = False
        for name in sorted(self.sram_alloc.prologue_tensors):
            if name in self.tensor_dram and fused.tensors[name].role in ("input", "const", "state", "weight"):
                sp = fused.tensors[name]
                s_addr = self.sram_alloc.addr_at(-1, name)
                prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=_dma_fmt_code(sp.dtype), sram_addr=s_addr, dram_addr=self.tensor_dram[name], size=sp.nbytes))
                loaded_pro = True
        if self.fa is not None and not self.sram_alloc.fa_consts_clobbered:
            prog.append(
                Inst(
                    op=Op.DMA_LOAD, slot=2, fmt=self.bf16_fmt,
                    sram_addr=self.fa.consts, dram_addr=self.fa_consts_dram, size=self.fa_consts_bytes,
                )
            )
            loaded_pro = True
        if loaded_pro:
            prog.append(wait_dma(1 << 2))

        pp_plans = self.sram_alloc.pp_plans
        pp_by_start = self.sram_alloc.pp_by_start
        pp_by_end = self.sram_alloc.pp_by_end
        pc_spans: list[tuple[int, int, str]] = []
        for i, node in enumerate(fused.nodes):
            span_start = len(prog)
            pre = self.sram_alloc.pre_ops.get(i, ())
            if pre:
                self._emit_spill_ops(pre)
            pp_s_idx = pp_by_start.get(i)
            if pp_s_idx is not None:
                pp_s = pp_plans[pp_s_idx]
                if pp_s.group_pos == 0:
                    self._flush_prefetch()
                    prog.append(
                        Inst(
                            op=Op.DMA_LOAD, slot=pp_s.slot,
                            fmt=_dma_fmt_code(fused.tensors[pp_s.state].dtype),
                            sram_addr=pp_s.sram_addr, dram_addr=self.tensor_dram[pp_s.state], size=pp_s.nbytes,
                        )
                    )
                prog.append(wait_dma(1 << pp_s.slot))
                if pp_s.group_pos + 1 < pp_s.group_len:
                    nxt_pp = pp_plans[pp_s_idx + 1]
                    if pp_s.group_pos >= 1:
                        prog.append(wait_dma(1 << nxt_pp.slot))
                    prog.append(
                        Inst(
                            op=Op.DMA_LOAD, slot=nxt_pp.slot,
                            fmt=_dma_fmt_code(fused.tensors[nxt_pp.state].dtype),
                            sram_addr=nxt_pp.sram_addr, dram_addr=self.tensor_dram[nxt_pp.state], size=nxt_pp.nbytes,
                        )
                    )
            if self.prefetch_kind == "gather" and node.op != "gather_linear" and self._touches_gather_bank(i, node):
                self._flush_prefetch()
            emitter = self._OP_EMITTERS.get(node.op)
            if emitter is None:
                raise ValueError(f"Unsupported IR op in Pass 3 lowering: {node.op!r}")
            getattr(self, emitter)(i, node)
            post = self.sram_alloc.post_ops.get(i, ())
            if post:
                self._emit_spill_ops(post)
            pp_e_idx = pp_by_end.get(i)
            if pp_e_idx is not None:
                pp_e = pp_plans[pp_e_idx]
                prog.append(
                    Inst(
                        op=Op.DMA_STORE, slot=pp_e.slot,
                        fmt=_dma_fmt_code(fused.tensors[pp_e.state].dtype),
                        sram_addr=pp_e.sram_addr, dram_addr=self.tensor_dram[pp_e.state], size=pp_e.nbytes,
                    )
                )
                if pp_e.group_pos + 1 == pp_e.group_len:
                    prog.append(wait_dma((1 << 0) | (1 << 1)))
            if len(prog) > span_start:
                pc_spans.append((span_start, len(prog), f"{node.op}:{node.outputs[0]}" if node.outputs else node.op))

        prog.append(wait_comp())
        self._flush_prefetch()
        ep_ops = self.sram_alloc.pre_ops.get(len(fused.nodes), ())
        if ep_ops:
            self._emit_spill_ops(ep_ops, is_epilogue=True)
        prog.extend([Inst(op=Op.WAIT, flags=WAIT_ALL), Inst(op=Op.HALT)])

        program = encode_program(prog)
        bank_proof = verify_program_zero_bank_conflicts(program, self.cfg)
        if self.verify_banks:
            bank_proof.raise_if_failed()
        return CompiledGraph(
            fused.name, program, self.dram_ptr, self.dram_images, self.io_addrs,
            self.sram_alloc, bank_proof, self.cfg, fused, self.output_addrs, tuple(pc_spans),
        )


def compile_graph(
    graph: IRGraph, *, cfg: TileConfig = EDGE_LPDDR5X_CFG, linear_fmt: str = "mx4",
    fmt_overrides: dict[str, str] | None = None, n_tile: int = 256, k_tile: int = 256,
    m_tile: int = 32, verify_banks: bool = True,
    external_dram: dict[str, int] | None = None,
    external_dram_tiles: dict[tuple[str, int, int], tuple[int, int]] | None = None,
    dram_arena_start: int = 0,
    fa_b_kv: int | None = None,
    fa_consts_dram: int | None = None,
    fa_consts_bytes: int | None = None,
) -> CompiledGraph:
    """Compile a canonical IRGraph through all 3 passes into a verified Velta executable."""
    fused = pass_fuse_and_quantize(graph, linear_fmt=linear_fmt, fmt_overrides=fmt_overrides)
    sram_alloc = pass_allocate_sram(fused, cfg, m_tile=m_tile, n_tile=n_tile, k_tile=k_tile, fa_b_kv=fa_b_kv)
    return _Pass3Lowerer(
        fused, sram_alloc, cfg, m_tile=m_tile, n_tile=n_tile, k_tile=k_tile, verify_banks=verify_banks,
        external_dram=external_dram, external_dram_tiles=external_dram_tiles,
        dram_arena_start=dram_arena_start, fa_consts_dram=fa_consts_dram, fa_consts_bytes=fa_consts_bytes,
    ).compile()
