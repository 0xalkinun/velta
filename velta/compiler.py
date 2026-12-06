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

from dataclasses import dataclass, field
import itertools
import math
from typing import Any
import numpy as np

from velta.schedule import (
    DoubleBufferScheduler, FlashAttnSRAM, SRAMPlan, _align, _matmul_op_and_flags,
    _row_bytes, alloc_flash_attn_sram, build_flash_attn_consts, emit_tiled_flash_attention,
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
_PREFETCH_BARRIERS = frozenset((*_LIN_LIKE_OPS, "conv2d", "gather_linear", "flash_attn", "paged_attn"))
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
# A. Compile-Time 0-Bank-Conflict & Bounds Verifier (Sound for velta_sram.sv)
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
        return False, [(inst.src0, c * 2, "src0"), (inst.src1, c * (2 * k - 1) * 2, "src1"), (inst.dst, c * 2, "dst")]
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
                if inst.dim0 > 1:
                    if not (0 <= inst.dst < pc):
                        record(pc, op.name, "invalid_loop", (), f"LOOP target dst={inst.dst} invalid for pc={pc}")
                        continue
                    if loop_depth >= 4:
                        record(pc, op.name, "invalid_loop", (), f"LOOP nesting depth {loop_depth + 1} exceeds 4")
                        continue
                    seen_st = {snap(live_dma, live_comp)}
                    for _ in range(8):
                        if check_slice(inst.dst, pc, live_dma, live_comp, loop_depth + 1):
                            return True
                        st = snap(live_dma, live_comp)
                        if st in seen_st:
                            break
                        seen_st.add(st)
                continue
            if op == Op.VEC_ELEMWISE and inst.dim0 * max(inst.dim1, 1) > 65535:
                record(pc, op.name, "invalid_dim", (), f"VEC_ELEMWISE total_elem {inst.dim0}*{max(inst.dim1, 1)} exceeds 16-bit limit 65535")

            is_dma, ranges = _inst_sram_ranges(inst)
            touched: set[int] = set()
            for addr, nbytes, role in ranges:
                if nbytes < 0 or addr < 0 or addr + nbytes > sram_bytes:
                    record(pc, op.name, "sram_oob", (), f"{role} [0x{addr:x}, 0x{addr + nbytes:x}) > {sram_bytes}B")
                    continue
                if nbytes > 0:
                    max_sram_byte = max(max_sram_byte, addr + nbytes)
                    b_lo, b_hi = addr // bank_bytes, (addr + nbytes - 1) // bank_bytes
                    touched.update(range(b_lo, b_hi + 1))
                    # velta_sram.sv 256-bit compute reads look 16B ahead into the next bank on the last 16B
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


def pass_fuse_and_quantize(
    graph: IRGraph, *, linear_fmt: str = "mx4", fmt_overrides: dict[str, str] | None = None,
) -> IRGraph:
    """Pass 1: Validate SSA, auto-quantize G=32 weights, fuse SwiGLU/linear+act, annotate hints."""
    graph.validate_ssa()
    overrides = fmt_overrides or {}
    new_tensors, new_data = dict(graph.tensors), dict(graph.data)
    q_done: set[str] = set()
    q_clones: dict[tuple[str, str, bool], str] = {}

    graph_outs = set(graph.outputs) | set(graph.state_updates.values())
    non_streamed: set[str] = set(graph_outs)
    for nd in graph.nodes:
        w_idxs = _W_IDX.get(nd.op, ())
        non_streamed.update(nd.inputs[idx] for idx in range(len(nd.inputs)) if idx not in w_idxs)

    def _quantize_or_clone(w_name: str, w_val: np.ndarray, fmt: str, is_conv: bool, shape: tuple[int, ...], k_raw: int = 0) -> str:
        def _prep() -> np.ndarray:
            if not is_conv:
                return w_val
            w_2d = np.zeros(shape, dtype=np.float32)
            w_2d[:, :k_raw] = w_val.reshape(shape[0], k_raw)
            return w_2d

        if w_name in non_streamed:
            ckey = (w_name, fmt, is_conv)
            if ckey not in q_clones:
                qn = next(f"{w_name}__q{'' if k == 0 else k}" for k in itertools.count() if f"{w_name}__q{'' if k == 0 else k}" not in new_tensors)
                new_data[qn] = quantize(_prep(), fmt)
                new_tensors[qn] = TensorSpec(qn, shape, dtype=fmt, role="weight", fmt=fmt)
                q_clones[ckey] = qn
            return q_clones[ckey]
        if w_name not in q_done:
            new_data[w_name] = quantize(_prep(), fmt)
            new_tensors[w_name] = TensorSpec(w_name, shape, dtype=fmt, role=new_tensors[w_name].role, fmt=fmt)
            q_done.add(w_name)
        return w_name

    # 1. Auto G=32 quantization (preserve pre-quantized QuantTensor bit-for-bit; clone dual-use weights)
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
            elif isinstance(w_val, np.ndarray):
                is_conv = node.op == "conv2d"
                if is_conv:
                    cout, kh, kw, cin = w_val.shape
                    k_raw = kh * kw * cin
                    k_pad = ((k_raw + GROUP_SIZE - 1) // GROUP_SIZE) * GROUP_SIZE
                    shape = (cout, k_pad)
                else:
                    k_raw, k_pad, shape = 0, 0, tuple(w_val.shape)
                fmt = overrides.get(w_name) or attrs.get("fmt") or new_tensors[w_name].fmt or default_weight_fmt(w_name, shape, linear_fmt=linear_fmt)
                qn = _quantize_or_clone(w_name, w_val, fmt, is_conv, shape, k_raw)
                if qn != w_name:
                    n_inputs = (node.inputs[0], qn, *node.inputs[2:])
                attrs["fmt"] = fmt
                if is_conv:
                    attrs.update(k_raw=k_raw, k_pad=k_pad)
            else:
                ws = new_tensors[w_name]
                attrs["fmt"] = overrides.get(w_name) or attrs.get("fmt") or ws.fmt or ws.dtype
        nodes_q.append(IRNode(node.op, n_inputs, node.outputs, attrs))

    dead_tensors: set[str] = set()

    # 2. SwiGLU fusion (arbitrary gate/up order, single-use intermediates)
    uses = _uses_map(nodes_q)
    def_by = {n.outputs[0]: i for i, n in enumerate(nodes_q) if n.outputs}
    consumed: set[int] = set()
    repl: dict[int, IRNode] = {}
    is_su = lambda t: t not in graph_outs and len(uses.get(t, [])) == 1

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
            if gate_n.op == "linear" and gate_n.inputs[0] == up_n.inputs[0] and len(idxs) == 5 and not (idxs & consumed) and all(new_tensors[t].dtype == "bf16" for t in (gate, ga, up, mid)):
                consumed.update(idxs)
                dead_tensors.update((gate, ga, up, mid))
                repl[i_dn] = IRNode(
                    "fused_swiglu", (gate_n.inputs[0], gate_n.inputs[1], up_n.inputs[1], dn.inputs[1]), dn.outputs,
                    {"fmt_gate": gate_n.attrs["fmt"], "fmt_up": up_n.attrs["fmt"], "fmt_down": dn.attrs["fmt"]},
                )
                break

    nodes_s1 = [repl[i] if i in repl else n for i, n in enumerate(nodes_q) if i in repl or i not in consumed]

    # 3. linear -> single-use silu/gelu/relu -> fused_linear_act
    uses2 = _uses_map(nodes_s1)
    def_by2 = {n.outputs[0]: i for i, n in enumerate(nodes_s1) if n.outputs}
    consumed2: set[int] = set()
    repl2: dict[int, IRNode] = {}
    for i_act, act_n in enumerate(nodes_s1):
        if act_n.op not in ("silu", "gelu", "relu") or i_act in consumed2:
            continue
        z = act_n.inputs[0]
        if z in graph_outs or len(uses2.get(z, [])) != 1 or z not in def_by2:
            continue
        i_lin = def_by2[z]
        lin_n = nodes_s1[i_lin]
        if lin_n.op == "linear" and i_lin not in consumed2 and new_tensors[z].dtype == "bf16" and new_tensors[act_n.outputs[0]].dtype == "bf16":
            consumed2.update((i_lin, i_act))
            dead_tensors.add(z)
            repl2[i_act] = IRNode("fused_linear_act", lin_n.inputs, act_n.outputs, {**lin_n.attrs, "act": act_n.op})

    nodes_s2 = [repl2[i] if i in repl2 else n for i, n in enumerate(nodes_s1) if i in repl2 or i not in consumed2]
    for dt in dead_tensors:
        new_tensors.pop(dt, None)

    # 4. RMSNorm prefetch_next hint & dead-operand add in_place_dst hint
    view_aliased = {t for nd in nodes_s2 if nd.op == "copy" and nd.attrs.get("mode") == "view" for t in (*nd.inputs, *nd.outputs)}
    protected = set(graph.inputs) | graph_outs | set(graph.states.keys()) | view_aliased
    last_use: dict[str, int] = {out: len(nodes_s2) for out in graph_outs}
    for i, node in enumerate(nodes_s2):
        for inp in node.inputs:
            last_use[inp] = max(last_use.get(inp, -1), i)

    final_nodes: list[IRNode] = []
    for i, node in enumerate(nodes_s2):
        attrs = dict(node.attrs)
        if node.op == "rmsnorm" and i + 1 < len(nodes_s2):
            nxt = nodes_s2[i + 1]
            if nxt.op in ("linear", "fused_linear_act", "fused_swiglu") and nxt.inputs[0] == node.outputs[0]:
                attrs["prefetch_next"] = True
        elif node.op == "add":
            out_b = new_tensors[node.outputs[0]].nbytes
            for cand in node.inputs:
                if cand not in protected and last_use.get(cand) == i and out_b <= new_tensors[cand].nbytes:
                    attrs["in_place_dst"] = cand
                    break
        final_nodes.append(IRNode(node.op, node.inputs, node.outputs, attrs))

    fused = IRGraph(
        name=graph.name, tensors=new_tensors, nodes=final_nodes, inputs=list(graph.inputs),
        outputs=list(graph.outputs), states=dict(graph.states), state_updates=dict(graph.state_updates),
        data=new_data, config=dict(graph.config),
    )
    fused.validate_ssa()
    return fused


# ---------------------------------------------------------------------------
# C. Pass 2 — Liveness-Driven Static 8-Bank SRAM Allocator
# ---------------------------------------------------------------------------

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
    scratch: dict[tuple[int, str], tuple[int, int]] = field(default_factory=dict)


def _tensor_m_k(spec: TensorSpec) -> tuple[int, int]:
    return (1, spec.shape[0]) if len(spec.shape) == 1 else (int(math.prod(spec.shape[:-1])), spec.shape[-1])


def _classify_sram_roles(graph: IRGraph) -> tuple[set[str], set[str]]:
    non_dram, dram_cand, gather_idx, conv_in = set(), set(), set(), set()
    for node in graph.nodes:
        op, ins = node.op, node.inputs
        if op == "conv2d":
            conv_in.add(ins[0])
            dram_cand.add(ins[1])
        elif op == "flash_attn":
            non_dram.update(ins[0:3])
            dram_cand.update(ins[3:5])
        elif op == "paged_attn":
            non_dram.add(ins[0])
            dram_cand.update(ins[1:3])
            gather_idx.add(ins[3])
        elif op == "gather_linear":
            non_dram.add(ins[0])
            dram_cand.add(ins[1])
            gather_idx.add(ins[2])
        else:
            w_idxs = _W_IDX.get(op, ())
            for idx, name in enumerate(ins):
                (dram_cand if idx in w_idxs else non_dram).add(name)
    state_upd_vals = set(graph.state_updates.values())
    for x in conv_in:
        (dram_cand if (x in graph.inputs and x not in non_dram and x not in graph.outputs and x not in state_upd_vals) else non_dram).add(x)
    return dram_cand - non_dram, gather_idx


def _tiled_scratch_reqs(m: int, n: int, k: int, fmt: str, sram_plan: SRAMPlan, mt0: int, nt0: int, kt0: int) -> list[tuple[str, int]]:
    if m <= 4:
        return []
    if fmt in ("mx4", "int4", "mx8", "int8") and k > kt0 and kt0 % GROUP_SIZE != 0:
        raise ValueError(f"k_tile={kt0} must be a multiple of GROUP_SIZE={GROUP_SIZE} for quantized fmt={fmt!r}")
    mt, kt = min(m, mt0), min(k, kt0)
    nt = min(n, nt0, max(1, min(4095, sram_plan.w_slot_bytes // _row_bytes(kt, fmt))))
    if k > kt:
        return [("a_tile", mt * kt * 2), ("acc", mt * nt * 4)]
    return [("acc", mt * nt * 2)] if (m > mt or n > nt) else []


def _node_scratch_reqs(node: IRNode, graph: IRGraph, sp: SRAMPlan, m_t: int, n_t: int, k_t: int) -> list[tuple[str, int]]:
    op = node.op
    if op == "fused_swiglu":
        m, d = _tensor_m_k(graph.tensors[node.inputs[0]])
        inter = graph.tensors[node.inputs[1]].shape[0]
        reqs = [("gate", m * inter * 2), ("up", m * inter * 2)]
        if m > 4:
            mt, kt, nt = min(m, m_t), min(max(d, inter), k_t), min(max(d, inter), n_t)
            reqs.extend([("a_tile", mt * kt * 2), ("acc", mt * nt * 4)])
        return reqs
    if op in ("linear", "fused_linear_act", "fused_rmsnorm_linear"):
        m, k = _tensor_m_k(graph.tensors[node.inputs[0]])
        ws = graph.tensors[node.inputs[2 if op == "fused_rmsnorm_linear" else 1]]
        reqs = [("norm", m * k * 2)] if op == "fused_rmsnorm_linear" else []
        return reqs + _tiled_scratch_reqs(m, ws.shape[0], k, node.attrs.get("fmt") or ws.fmt or ws.dtype, sp, m_t, n_t, k_t)
    if op == "conv2d":
        oh, ow, cout = graph.tensors[node.outputs[0]].shape
        ws = graph.tensors[node.inputs[1]]
        k_pad = int(node.attrs.get("k_pad", ws.shape[1]))
        return [("im2col", oh * ow * k_pad * 2)] + _tiled_scratch_reqs(oh * ow, cout, k_pad, node.attrs.get("fmt") or ws.fmt or ws.dtype, sp, m_t, n_t, k_t)
    if op == "paged_attn":
        hd, sl = int(node.attrs["hd"]), int(node.attrs["seq_len"])
        return [("k", sl * hd * 2), ("v", sl * hd * 2), ("scores", sl * 2), ("scale", 64)]
    if op == "flash_attn":
        return [("scale", 64)]
    if op in ("add", "sub") and "bcast" in node.attrs:
        bc = node.attrs["bcast"]
        if bc["kind"] in ("row_scalar", "scalar"):
            small_sp = graph.tensors[node.inputs[0 if bc.get("swap") else 1]]
            n_sc = int(bc["n"]) if bc["kind"] == "row_scalar" else min(graph.tensors[node.outputs[0]].numel, 4096)
            return [("bcast_ones", n_sc * 2), ("bcast_tmp", n_sc * _elem_bytes(small_sp.dtype))]
    return []


def pass_allocate_sram(
    graph: IRGraph, cfg: TileConfig = EDGE_LPDDR5X_CFG, *, m_tile: int = 32, n_tile: int = 256, k_tile: int = 256,
) -> SRAMAllocation:
    """Pass 2: Liveness-driven static 8-bank SRAM allocator with interval reuse."""
    graph.validate_ssa()
    if m_tile <= 0 or n_tile <= 0 or k_tile <= 0:
        raise ValueError(f"Tile sizes must be positive: m_tile={m_tile}, n_tile={n_tile}, k_tile={k_tile}")
    bank, sram_plan = cfg.sram_bank_bytes, SRAMPlan.for_cfg(cfg)
    fa_nodes = [n for n in graph.nodes if n.op == "flash_attn"]
    has_gather = any(n.op in ("gather_linear", "paged_attn") for n in graph.nodes)
    gather_bank_base = (3 * bank) if has_gather else None
    # Reserve 64B guard tail at top of activation arena so 256-bit compute reads never spill into DMA banks
    if fa_nodes:
        max_hd = max(int(n.attrs["head_dim"]) for n in fa_nodes)
        max_grp = max(int(n.attrs["n_heads"]) // int(n.attrs["n_kv_heads"]) for n in fa_nodes)
        flash_attn: FlashAttnSRAM | None = alloc_flash_attn_sram(sram_plan, cfg, hd=max_hd, group=max_grp)
        act_limit, arena_start = bank - 64, _align(sram_plan._cursor, 64)
    else:
        flash_attn, act_limit, arena_start = None, (3 * bank if has_gather else 4 * bank) - 64, 0

    dram_only, gather_idx = _classify_sram_roles(graph)
    first_def: dict[str, int] = {
        name: -1 for name, sp in graph.tensors.items()
        if name not in dram_only and name not in gather_idx and sp.role in ("input", "weight", "const", "state")
    }
    for i, node in enumerate(graph.nodes):
        for out in node.outputs:
            first_def[out] = i
    last_use = dict(first_def)
    for i, node in enumerate(graph.nodes):
        for inp in node.inputs:
            if inp in last_use:
                last_use[inp] = max(last_use[inp], i)
    for name in (*graph.outputs, *graph.states.keys(), *graph.state_updates.values()):
        if name in last_use:
            last_use[name] = len(graph.nodes)

    free_list: list[tuple[int, int]] = [(arena_start, act_limit - arena_start)] if act_limit > arena_start else []
    offsets: dict[str, int] = {}
    sizes: dict[str, int] = {}
    scratch: dict[tuple[int, str], tuple[int, int]] = {}
    alloc_blk: dict[str, tuple[int, int]] = {}
    ref_cnt: dict[int, int] = {}
    arena_hwm = total_unreused = arena_start

    def alloc_blk_fn(nbytes: int) -> tuple[int, int]:
        nonlocal arena_hwm
        sz = _align(max(nbytes, 1), 64)
        for idx, (st, avail) in enumerate(free_list):
            if avail >= sz:
                if avail == sz:
                    free_list.pop(idx)
                else:
                    free_list[idx] = (st + sz, avail - sz)
                arena_hwm = max(arena_hwm, st + sz)
                return st, sz
        raise MemoryError(f"SRAM activation arena overflow: need {sz}B (limit {act_limit}B)")

    def free_blk_fn(addr: int, sz: int) -> None:
        free_list.append((addr, sz))
        free_list.sort()
        merged: list[tuple[int, int]] = []
        for st, ln in free_list:
            if merged and merged[-1][0] + merged[-1][1] == st:
                merged[-1] = (merged[-1][0], merged[-1][1] + ln)
            else:
                merged.append((st, ln))
        free_list[:] = merged

    def bind(name: str, nbytes: int, reuse_from: str | None = None) -> None:
        nonlocal total_unreused
        aligned = _align(max(nbytes, 1), 64)
        total_unreused += aligned
        addr, sz = alloc_blk[reuse_from] if (reuse_from is not None and reuse_from in alloc_blk and aligned <= alloc_blk[reuse_from][1]) else alloc_blk_fn(nbytes)
        offsets[name], sizes[name], alloc_blk[name] = addr, nbytes, (addr, sz)
        ref_cnt[addr] = ref_cnt.get(addr, 0) + 1

    def release(name: str) -> None:
        if name not in alloc_blk:
            return
        addr, sz = alloc_blk[name]
        rem = ref_cnt.get(addr, 1) - 1
        if rem <= 0:
            ref_cnt.pop(addr, None)
            free_blk_fn(addr, sz)
        else:
            ref_cnt[addr] = rem

    gather_used = 0
    if gather_bank_base is not None:
        g_cur, g_lim = gather_bank_base, gather_bank_base + bank
        for name in sorted(gather_idx):
            nb = graph.tensors[name].nbytes
            sz = _align(max(nb, 1), 64)
            if g_cur + sz > g_lim:
                raise MemoryError(f"SRAM Bank 3 gather index overflow: {g_cur + sz} > {g_lim}")
            offsets[name], sizes[name] = g_cur, nb
            g_cur += sz
            gather_used += sz
            total_unreused += sz

    for name, fdef in first_def.items():
        if fdef == -1:
            bind(name, graph.tensors[name].nbytes)

    for i, node in enumerate(graph.nodes):
        sc_blks: list[tuple[int, int]] = []
        for tag, sb in _node_scratch_reqs(node, graph, sram_plan, m_tile, n_tile, k_tile):
            sa, ssz = alloc_blk_fn(sb)
            total_unreused += ssz
            scratch[(i, tag)] = (sa, sb)
            sc_blks.append((sa, ssz))
        ip_src = node.attrs.get("in_place_dst")
        is_view = node.op == "copy" and node.attrs.get("mode") == "view"
        for out in node.outputs:
            reuse = node.inputs[0] if is_view else (ip_src if (ip_src is not None and last_use.get(ip_src) == i) else None)
            bind(out, graph.tensors[out].nbytes, reuse_from=reuse)
        for sa, ssz in sc_blks:
            free_blk_fn(sa, ssz)
        for inp in set(node.inputs):
            if last_use.get(inp) == i:
                release(inp)

    bank_map = {
        name: (frozenset(range(a // bank, (a + sizes[name] - 1) // bank + 1)) if sizes[name] > 0 else frozenset())
        for name, a in offsets.items()
    }
    sram_plan._cursor = arena_hwm
    return SRAMAllocation(
        offsets=offsets, sizes=sizes, peak_bytes=arena_hwm + gather_used,
        total_unreused_bytes=total_unreused, bank_map=bank_map, sram_plan=sram_plan,
        flash_attn=flash_attn, gather_bank_base=gather_bank_base, scratch=scratch,
    )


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
        # Keep d0 * d1 <= 65535 (velta_vec.sv 16-bit total_elem) and d1 <= 4095 (12-bit ISA field)
        d0, d1 = (1, rem) if rem <= 4095 else (min(63, rem // 1024), 1024)
        s1_a = src1 if subop == VecOp.SCALE else (src1 + off * b1)
        prog.append(Inst(op=Op.VEC_ELEMWISE, flags=flags, subop=int(subop), dst=dst + off * bd, src0=src0 + off * b0, src1=s1_a, dim0=d0, dim1=d1))
        off += d0 * d1


class _Pass3Lowerer:
    """Pass 3: DRAM layout, dual-regime auto-tiling, double-buffered ISA emission & bank proof."""

    def __init__(
        self, fused: IRGraph, sram_alloc: SRAMAllocation, cfg: TileConfig, *,
        m_tile: int, n_tile: int, k_tile: int, verify_banks: bool,
    ) -> None:
        self.fused, self.sram_alloc, self.cfg, self.offsets = fused, sram_alloc, cfg, sram_alloc.offsets
        self.m_tile, self.n_tile, self.k_tile, self.verify_banks = m_tile, n_tile, k_tile, verify_banks
        self.dram_ptr, self.dram_images = 0, []
        self.io_addrs: dict[str, tuple[int, tuple[int, ...], str]] = {}
        self.out_dram: dict[str, int] = {}
        self.output_addrs: dict[str, tuple[int, tuple[int, ...], str]] = {}
        self.tensor_dram: dict[str, int] = {}
        self.w_row_dram: dict[str, tuple[int, str, int, int]] = {}
        self.w_tiled_dram: dict[tuple[str, int, int], dict[tuple[int, int], tuple[int, int]]] = {}
        self.sched = DoubleBufferScheduler(sram_alloc.sram_plan)
        self.prog, self.bf16_fmt = self.sched.prog, int(FMT_TO_CODE["bf16"])
        self.prefetch_kind: str | None = None
        self.fa = sram_alloc.flash_attn
        self.bcast_ones_dram = self.fa_consts_dram = self.fa_consts_bytes = 0
        self._alloc_dram()

    def _dalloc(self, nbytes: int, blob: bytes | None = None) -> int:
        addr = self.dram_ptr
        self.dram_ptr = _align(self.dram_ptr + max(nbytes, 1), 64)
        if blob is not None:
            self.dram_images.append((addr, blob))
        return addr

    def _sc(self, i: int, tag: str) -> int | None:
        return self.sram_alloc.scratch[(i, tag)][0] if (i, tag) in self.sram_alloc.scratch else None

    def _raw_w(self, w_name: str) -> tuple[bytes, str, int, int]:
        val = self.fused.data[w_name]
        if isinstance(val, QuantTensor):
            return pack_blocks(val), val.fmt, val.shape[0], val.shape[1]
        arr = np.asarray(val)
        return _encode_typed(arr, "bf16"), "bf16", arr.shape[0], arr.shape[1]

    def _get_w_row(self, w_name: str) -> tuple[int, str, int, int]:
        if w_name not in self.w_row_dram:
            raw, fmt, n, k = self._raw_w(w_name)
            self.w_row_dram[w_name] = (self._dalloc(len(raw), raw), fmt, n, k)
        return self.w_row_dram[w_name]

    def _get_w_tiled(self, w_name: str, nt_e: int, kt_e: int) -> dict[tuple[int, int], tuple[int, int]]:
        key = (w_name, nt_e, kt_e)
        if key not in self.w_tiled_dram:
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
        kt_e = min(k, self.k_tile)
        nt_e = self.sched._clamp_n_tile(n, kt_e, fmt, self.n_tile)
        return (*self._get_w_tiled(w_name, nt_e, kt_e)[(0, 0)], fmt)

    def _alloc_dram(self) -> None:
        fused = self.fused
        for name in fused.inputs:
            sp = fused.tensors[name]
            blob = _encode_typed(np.asarray(fused.data[name]), sp.dtype) if name in fused.data else None
            self.tensor_dram[name] = self._dalloc(sp.nbytes, blob)
            self.io_addrs[name] = (self.tensor_dram[name], sp.shape, sp.dtype)
        for name in fused.outputs:
            sp = fused.tensors[name]
            if name in fused.state_updates and fused.state_updates[name] != name:
                addr = self._dalloc(sp.nbytes)
                self.out_dram[name], self.output_addrs[name] = addr, (addr, sp.shape, sp.dtype)
            else:
                if name not in self.io_addrs:
                    val = fused.data.get(name)
                    blob = _encode_typed(np.asarray(val), sp.dtype) if (val is not None and not isinstance(val, QuantTensor)) else None
                    self.tensor_dram[name] = self._dalloc(sp.nbytes, blob)
                    self.io_addrs[name] = (self.tensor_dram[name], sp.shape, sp.dtype)
                self.out_dram[name], self.output_addrs[name] = self.tensor_dram[name], self.io_addrs[name]

        streamed_weights = {w for nd in fused.nodes for w in _weight_inputs(nd)}
        for name, sp in fused.tensors.items():
            if name in self.tensor_dram or (name in streamed_weights and name not in self.offsets) or sp.role not in ("const", "state", "weight", "input"):
                continue
            val = fused.data.get(name)
            raw = pack_blocks(val) if isinstance(val, QuantTensor) else (_encode_typed(np.asarray(val), sp.dtype) if val is not None else bytes(sp.nbytes))
            self.tensor_dram[name] = self._dalloc(len(raw), raw)
            if sp.role in ("state", "input"):
                self.io_addrs[name] = (self.tensor_dram[name], sp.shape, sp.dtype)

        max_ones_n = 0
        for node in fused.nodes:
            if (node.op in _LIN_LIKE_OPS and _tensor_m_k(fused.tensors[node.inputs[0]])[0] <= 4) or node.op == "gather_linear":
                for wn in _weight_inputs(node):
                    self._get_w_row(wn)
            elif node.op in ("add", "sub") and "bcast" in node.attrs:
                bc = node.attrs["bcast"]
                if bc["kind"] == "row_scalar":
                    max_ones_n = max(max_ones_n, int(bc["n"]))
                elif bc["kind"] == "scalar":
                    max_ones_n = max(max_ones_n, min(fused.tensors[node.outputs[0]].numel, 4096))
        if max_ones_n > 0:
            self.bcast_ones_dram = self._dalloc(max_ones_n * 2, _encode_typed(np.ones(max_ones_n, dtype=np.float32), "bf16"))
        if self.fa is not None:
            c_arr, meta = build_flash_attn_consts(self.fa.b_kv, self.fa.hd)
            self.fa_consts_dram, self.fa_consts_bytes = self._dalloc(meta["nbytes"], _encode_typed(c_arr, "bf16")), meta["nbytes"]

    # --- Unified barrier-aware prefetch lookahead & dual-regime linear lowering ---

    def _next_prefetch(self, after_idx: int, mode: str) -> Any:
        for nj in self.fused.nodes[after_idx + 1 :]:
            if nj.op not in _PREFETCH_BARRIERS:
                continue
            if mode == "gather":
                if nj.op != "gather_linear":
                    return None
                gx, gw_tab, gidx = nj.inputs
                _, gk = _tensor_m_k(self.fused.tensors[gx])
                gn_out = int(nj.attrs["n_out"])
                gwd, gfmt, _, _ = self._get_w_row(gw_tab)
                gnt = self.sched._clamp_n_tile(gn_out, gk, gfmt, self.n_tile)
                return (gwd, int(FMT_TO_CODE[gfmt]), min(gnt, gn_out), _row_bytes(gk, gfmt), self.offsets[gidx])
            if nj.op not in _LIN_LIKE_OPS:
                return None
            m, w0 = _tensor_m_k(self.fused.tensors[nj.inputs[0]])[0], _weight_inputs(nj)[0]
            if mode == "decode" and m <= 4:
                wd, wf, wn_n, wn_k = self._get_w_row(w0)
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

    def _emit_tiled_2d(
        self, *, dst_sram: int, src_sram: int, tile_w_dram: dict[tuple[int, int], tuple[int, int]],
        m: int, n: int, k: int, fmt: str, nt: int, kt: int,
        s_a_tile: int | None, s_acc: int | None, act: str | None, next_prefetch: tuple[int, int, str] | None,
    ) -> None:
        op, base_flags = _matmul_op_and_flags(fmt)
        prog, sched = self.prog, self.sched
        mt, k_steps = min(m, self.m_tile), list(range(0, k, kt))
        act_op = _EW_MAP[act] if act is not None else None
        direct_dst = (len(k_steps) == 1) and (n == nt) and (m == mt)
        mn_tiles = [(m0, min(mt, m - m0), n0, min(nt, n - n0)) for m0 in range(0, m, mt) for n0 in range(0, n, nt)]
        if sched._prefetched is not None:
            cur_slot, cur_buf = sched._prefetched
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
                    sched._prefetched = (nxt_slot, nxt_buf)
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
            if not direct_dst:
                if n == tn:
                    _emit_ew(prog, VecOp.COPY, dst=dst_sram + m0 * n * 2, src0=out_buf, n_elem=tm * tn)
                else:
                    for r in range(tm):
                        _emit_ew(prog, VecOp.COPY, dst=dst_sram + ((m0 + r) * n + n0) * 2, src0=out_buf + r * tn * 2, n_elem=tn)
                prog.append(wait_comp())

    def _lower_lin(
        self, src_s: int, dst_s: int, w_name: str, m: int, *, act: str | None = None,
        lookahead: tuple[int, int, int, str, int] | None = None, lookahead_2d: tuple[int, int, str] | None = None,
        sc_a: int | None = None, sc_acc: int | None = None,
    ) -> None:
        if m <= 4:
            if self.prefetch_kind != "decode":
                self._flush_prefetch()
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
            ws = self.fused.tensors[w_name]
            n, k, fmt = ws.shape[0], ws.shape[1], (ws.fmt or ws.dtype)
            if fmt in ("mx4", "int4", "mx8", "int8") and k > self.k_tile and self.k_tile % GROUP_SIZE != 0:
                raise ValueError(f"k_tile={self.k_tile} must be a multiple of GROUP_SIZE={GROUP_SIZE} for quantized fmt={fmt!r}")
            kt_e = min(k, self.k_tile)
            nt_e = self.sched._clamp_n_tile(n, kt_e, fmt, self.n_tile)
            self._emit_tiled_2d(
                dst_sram=dst_s, src_sram=src_s, tile_w_dram=self._get_w_tiled(w_name, nt_e, kt_e),
                m=m, n=n, k=k, fmt=fmt, nt=nt_e, kt=kt_e, s_a_tile=sc_a, s_acc=sc_acc, act=act, next_prefetch=lookahead_2d,
            )
            self.prefetch_kind = "tiled2d" if self.sched._prefetched is not None else None

    def _emit_rmsnorm_inst(self, dst_s: int, x_s: int, w_s: int, rows: int, cols: int, eps: float) -> None:
        eps_pow = max(1, min(12, round(-math.log10(max(float(eps), 1e-12)))))
        self.prog.extend([Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=dst_s, src0=x_s, src1=w_s, dim0=rows, dim1=cols, dim2=eps_pow), wait_comp()])

    # --- Op-family ISA emitters ---

    def _emit_linear_family(self, i: int, node: IRNode) -> None:
        op, off = node.op, self.offsets
        sc_a, sc_acc = self._sc(i, "a_tile"), self._sc(i, "acc")
        if op in ("linear", "fused_linear_act"):
            x, w = node.inputs
            m = _tensor_m_k(self.fused.tensors[x])[0]
            self._lower_lin(off[x], off[node.outputs[0]], w, m, act=node.attrs.get("act"),
                            lookahead=self._next_prefetch(i, "decode") if m <= 4 else None,
                            lookahead_2d=self._next_prefetch(i, "tiled2d") if m > 4 else None, sc_a=sc_a, sc_acc=sc_acc)
        elif op == "fused_swiglu":
            h, wg, wu, wd = node.inputs
            m, inter = _tensor_m_k(self.fused.tensors[h])[0], self.fused.tensors[wg].shape[0]
            s_g, s_u = self._sc(i, "gate"), self._sc(i, "up")
            assert s_g is not None and s_u is not None
            if m <= 4:
                wd_u, fmt_u, nu, ku = self._get_w_row(wu)
                wd_d, fmt_d, nd, kd = self._get_w_row(wd)
                self._lower_lin(off[h], s_g, wg, m, lookahead=(wd_u, nu, ku, fmt_u, self.n_tile))
                self._lower_lin(off[h], s_u, wu, m, lookahead=(wd_d, nd, kd, fmt_d, self.n_tile))
                _emit_ew(self.prog, VecOp.SILU, dst=s_g, src0=s_g, n_elem=m * inter)
                _emit_ew(self.prog, VecOp.MUL, dst=s_g, src0=s_g, src1=s_u, n_elem=m * inter)
                self.prog.append(wait_comp())
                self._lower_lin(s_g, off[node.outputs[0]], wd, m, lookahead=self._next_prefetch(i, "decode"))
            else:
                self._lower_lin(off[h], s_g, wg, m, act="silu", lookahead_2d=self._tiled_first_chunk(wu), sc_a=sc_a, sc_acc=sc_acc)
                self._lower_lin(off[h], s_u, wu, m, lookahead_2d=self._tiled_first_chunk(wd), sc_a=sc_a, sc_acc=sc_acc)
                _emit_ew(self.prog, VecOp.MUL, dst=s_g, src0=s_g, src1=s_u, n_elem=m * inter)
                self.prog.append(wait_comp())
                self._lower_lin(s_g, off[node.outputs[0]], wd, m, lookahead_2d=self._next_prefetch(i, "tiled2d"), sc_a=sc_a, sc_acc=sc_acc)
        else:  # fused_rmsnorm_linear
            x, nw, w = node.inputs
            m, k = _tensor_m_k(self.fused.tensors[x])
            s_norm = self._sc(i, "norm")
            assert s_norm is not None
            if self.sched._prefetched is None:
                if m <= 4:
                    wd_r, fmt_r, nr, kr = self._get_w_row(w)
                    self.sched.prefetch_first_tile(wd_r, nr, kr, fmt_r, self.n_tile)
                    self.prefetch_kind = "decode"
                else:
                    self.sched._prefetched = self.sched._issue_load(*self._tiled_first_chunk(w))
                    self.prefetch_kind = "tiled2d"
            self._emit_rmsnorm_inst(s_norm, off[x], off[nw], m, k, float(node.attrs.get("eps", 1e-5)))
            self._lower_lin(s_norm, off[node.outputs[0]], w, m,
                            lookahead=self._next_prefetch(i, "decode") if m <= 4 else None,
                            lookahead_2d=self._next_prefetch(i, "tiled2d") if m > 4 else None, sc_a=sc_a, sc_acc=sc_acc)

    def _emit_matmul_conv(self, i: int, node: IRNode) -> None:
        op, off, prog = node.op, self.offsets, self.prog
        if op == "matmul":
            a, b = node.inputs
            y = node.outputs[0]
            m, k = self.fused.tensors[a].shape
            n = self.fused.tensors[y].shape[1]
            fl = (
                (MM_TRANSPOSE_B if node.attrs.get("transpose_b") else 0)
                | (MM_SRC1_FP32 if (node.attrs.get("src1_fp32") or self.fused.tensors[b].dtype == "fp32") else 0)
                | (MM_OUT_FP32 if (node.attrs.get("out_fp32") or self.fused.tensors[y].dtype == "fp32") else 0)
            )
            prog.extend([Inst(op=Op.MATMUL_BF16, flags=fl, dst=off[y], src0=off[a], src1=off[b], dim0=m, dim1=n, dim2=k), wait_comp()])
            return
        if op == "conv2d":
            self._flush_prefetch()
            x, w = node.inputs
            y = node.outputs[0]
            h_in, w_in, cin = int(node.attrs["h"]), int(node.attrs["w"]), int(node.attrs["cin"])
            kh, kw = int(node.attrs["kh"]), int(node.attrs["kw"])
            sh, sw = int(node.attrs.get("stride_h", node.attrs["stride"])), int(node.attrs.get("stride_w", node.attrs["stride"]))
            ph, pw = int(node.attrs.get("pad_h", 0)), int(node.attrs.get("pad_w", 0))
            oh, ow, _ = self.fused.tensors[y].shape
            k_raw, k_pad = int(node.attrs.get("k_raw", kh * kw * cin)), int(node.attrs.get("k_pad", self.fused.tensors[w].shape[1]))
            m, s_im2col = oh * ow, self._sc(i, "im2col")
            assert s_im2col is not None
            if x in self.tensor_dram and x not in off:
                x_dram = self.tensor_dram[x]
            else:
                x_dram = self._dalloc(self.fused.tensors[x].nbytes)
                prog.extend([Inst(op=Op.DMA_STORE, slot=2, fmt=self.bf16_fmt, sram_addr=off[x], dram_addr=x_dram, size=self.fused.tensors[x].nbytes), wait_dma(1 << 2)])
            if k_pad > k_raw or ph > 0 or pw > 0:
                z_dram = self._dalloc(m * k_pad * 2, bytes(m * k_pad * 2))
                prog.extend([Inst(op=Op.DMA_LOAD, slot=2, fmt=self.bf16_fmt, sram_addr=s_im2col, dram_addr=z_dram, size=m * k_pad * 2), wait_dma(1 << 2)])
            for oy in range(oh):
                for ox in range(ow):
                    row_s, iy0, ix0 = s_im2col + (oy * ow + ox) * k_pad * 2, oy * sh - ph, ox * sw - pw
                    ky0, ky1, kx0, kx1 = max(0, -iy0), min(kh, h_in - iy0), max(0, -ix0), min(kw, w_in - ix0)
                    if ky0 >= ky1 or kx0 >= kx1:
                        continue
                    if kx0 == 0 and kx1 == kw:
                        prog.append(Inst(op=Op.DMA_LOAD_2D, slot=2, fmt=self.bf16_fmt, sram_addr=row_s + (ky0 * kw) * cin * 2,
                                         dram_addr=x_dram + ((iy0 + ky0) * w_in + ix0) * cin * 2,
                                         size=_pack_dma_2d_size(ky1 - ky0, kw * cin * 2, "conv2d DMA_LOAD_2D"), stride=w_in * cin * 2))
                    else:
                        row_bytes = (kx1 - kx0) * cin * 2
                        for ky in range(ky0, ky1):
                            prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=self.bf16_fmt, sram_addr=row_s + (ky * kw + kx0) * cin * 2,
                                             dram_addr=x_dram + ((iy0 + ky) * w_in + (ix0 + kx0)) * cin * 2, size=row_bytes))
            prog.append(wait_dma(1 << 2))
            self._lower_lin(s_im2col, off[y], w, m, sc_a=self._sc(i, "a_tile"), sc_acc=self._sc(i, "acc"))
            return
        # gather_linear
        if self.prefetch_kind != "gather":
            self._flush_prefetch()
        x, w_tab, idx_t = node.inputs
        y = node.outputs[0]
        m, k = _tensor_m_k(self.fused.tensors[x])
        n_out = int(node.attrs["n_out"])
        w_dram, fmt, _, _ = self._get_w_row(w_tab)
        mm_op, mm_fl = _matmul_op_and_flags(fmt)
        row_b, fmt_c, s_idx = _row_bytes(k, fmt), int(FMT_TO_CODE[fmt]), off[idx_t]
        nt_e = self.sched._clamp_n_tile(n_out, k, fmt, self.n_tile)
        tiles = [(n0, min(nt_e, n_out - n0)) for n0 in range(0, n_out, nt_e)]

        def _gather_raw(wd_: int, fc_: int, tn_: int, rb_: int, idx_a_: int) -> tuple[int, int]:
            sl = self.sched._toggle
            buf = self.sched._bufs[sl]
            self.sched._toggle ^= 1
            prog.append(Inst(op=Op.DMA_GATHER, slot=sl, fmt=fc_, sram_addr=buf, dram_addr=wd_, size=_pack_dma_2d_size(tn_, rb_, "gather_linear DMA_GATHER"), stride=idx_a_))
            return sl, buf

        if self.sched._prefetched is not None:
            cur_sl, cur_buf = self.sched._prefetched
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
                self.sched._prefetched, self.prefetch_kind = (nxt_sl, nxt_buf), "gather"
            else:
                nxt_sl, nxt_buf = -1, -1
            for r in range(m):
                prog.append(Inst(op=mm_op, flags=mm_fl, dst=off[y] + (r * n_out + n0) * 2, src0=off[x] + r * k * 2, src1=cur_buf, dim0=1, dim1=tn, dim2=k))
            cur_sl, cur_buf = nxt_sl, nxt_buf
        prog.append(wait_comp())

    def _emit_copy_structural(self, node: IRNode) -> None:
        y, mode = node.outputs[0], node.attrs["mode"]
        ys = self.fused.tensors[y]
        elem_b, fl, sd = _elem_bytes(ys.dtype), _vec_fp32_flags(ys.dtype, dst_dt=ys.dtype), self.offsets[y]
        if mode == "view":
            s0 = self.offsets[node.inputs[0]]
            if sd != s0:
                _emit_ew(self.prog, VecOp.COPY, dst=sd, src0=s0, n_elem=ys.numel, flags=fl)
                self.prog.append(wait_comp())
            return
        if mode == "slice":
            xs = self.fused.tensors[node.inputs[0]]
            d, st, en = int(node.attrs["dim"]), int(node.attrs["start"]), int(node.attrs["end"])
            outer, inner = (int(math.prod(xs.shape[:d])) if d > 0 else 1), (int(math.prod(xs.shape[d + 1 :])) if d + 1 < len(xs.shape) else 1)
            chunk_n, src_base = (en - st) * inner, self.offsets[node.inputs[0]] + st * inner * elem_b
            src_stride, dst_stride = xs.shape[d] * inner * elem_b, chunk_n * elem_b
            for o in range(outer):
                _emit_ew(self.prog, VecOp.COPY, dst=sd + o * dst_stride, src0=src_base + o * src_stride, n_elem=chunk_n, flags=fl)
        elif mode == "cat":
            d = int(node.attrs["dim"])
            outer, inner = (int(math.prod(ys.shape[:d])) if d > 0 else 1), (int(math.prod(ys.shape[d + 1 :])) if d + 1 < len(ys.shape) else 1)
            dst_stride, dim_off = ys.shape[d] * inner * elem_b, 0
            for inp in node.inputs:
                d_i = self.fused.tensors[inp].shape[d]
                chunk_n, s_in, dst_base = d_i * inner, self.offsets[inp], sd + dim_off * inner * elem_b
                for o in range(outer):
                    _emit_ew(self.prog, VecOp.COPY, dst=dst_base + o * dst_stride, src0=s_in + o * chunk_n * elem_b, n_elem=chunk_n, flags=fl)
                dim_off += d_i
        elif mode == "transpose":
            xs = self.fused.tensors[node.inputs[0]]
            in_shp, out_shp, s0 = xs.shape, ys.shape, self.offsets[node.inputs[0]]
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
            self._emit_copy_structural(node)
            return
        y, s0 = node.outputs[0], node.inputs[0]
        s1 = node.inputs[1] if len(node.inputs) > 1 else None
        sp0, spy = self.fused.tensors[s0], self.fused.tensors[y]
        sp1 = self.fused.tensors[s1] if s1 is not None else None
        fl = _vec_fp32_flags(sp0.dtype, sp1.dtype if sp1 is not None else None, spy.dtype)
        if "bcast" not in node.attrs:
            _emit_ew(self.prog, _EW_MAP[op], dst=self.offsets[y], src0=self.offsets[s0], src1=self.offsets[s1] if s1 is not None else 0, n_elem=spy.numel, flags=fl)
            self.prog.append(wait_comp())
            return

        assert s1 is not None and sp1 is not None
        b0, b1, bd = _elem_bytes(sp0.dtype), _elem_bytes(sp1.dtype), _elem_bytes(spy.dtype)
        a0, a1, ad = self.offsets[s0], self.offsets[s1], self.offsets[y]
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
        chunk = int(bc["n"]) if kind == "row_scalar" else min(spy.numel, 4096)
        self.prog.extend([Inst(op=Op.DMA_LOAD, slot=2, fmt=self.bf16_fmt, sram_addr=s_ones, dram_addr=self.bcast_ones_dram, size=chunk * 2), wait_dma(1 << 2)])
        exp_fl = _vec_fp32_flags("bf16", dt_sm, dt_sm)

        def _ew_swapped(dst_a: int, big_a: int, cnt: int) -> None:
            _emit_ew(self.prog, _EW_MAP[op], dst=dst_a, src0=s_tmp if swap else big_a, src1=big_a if swap else s_tmp, n_elem=cnt, flags=fl)

        if kind == "row_scalar":
            for r in range(int(bc["m"])):
                _emit_ew(self.prog, VecOp.SCALE, dst=s_tmp, src0=s_ones, src1=a_sm + r * b_sm, n_elem=chunk, flags=exp_fl)
                self.prog.append(wait_comp())
                _ew_swapped(ad + r * chunk * bd, a_big + r * chunk * b_big, chunk)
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
                        self.sched._prefetched = self.sched._issue_load(*npf2)
                        self.prefetch_kind = "tiled2d"
            self._emit_rmsnorm_inst(self.offsets[y], self.offsets[x], self.offsets[node.inputs[1]], rows, cols, float(node.attrs.get("eps", 1e-5)))
        else:
            self.prog.extend([Inst(op=Op.VEC_REDUCE, subop=_RED_MAP[op], dst=self.offsets[y], src0=self.offsets[x], dim0=rows, dim1=cols), wait_comp()])

    def _emit_attn(self, i: int, node: IRNode) -> None:
        s_sc = self._sc(i, "scale")
        assert s_sc is not None
        sc_d = self._dalloc(64, _encode_typed(np.array([float(node.attrs["scale"])], dtype=np.float32), "bf16"))
        self.prog.extend([Inst(op=Op.DMA_LOAD, slot=2, fmt=self.bf16_fmt, sram_addr=s_sc, dram_addr=sc_d, size=2), wait_dma(1 << 2)])
        if node.op == "flash_attn":
            assert self.fa is not None
            q, kn, vn, kc, vc = node.inputs
            emit_tiled_flash_attention(
                self.prog, fa=self.fa, s_q=self.offsets[q], s_k=self.offsets[kn], s_v=self.offsets[vn],
                s_o=self.offsets[node.outputs[0]], s_scale=s_sc, k_cache_dram=self.tensor_dram[kc], v_cache_dram=self.tensor_dram[vc],
                n_h=int(node.attrs["n_heads"]), n_kv=int(node.attrs["n_kv_heads"]), hd=int(node.attrs["head_dim"]),
                pos=int(node.attrs["pos"]), max_ctx=int(node.attrs["max_ctx"]), store_kv=bool(node.attrs.get("store_kv", True)),
            )
        else:  # paged_attn
            q, kp, vp, pidx = node.inputs
            hd, sl = int(node.attrs["hd"]), int(node.attrs["seq_len"])
            s_k, s_v, s_scv = self._sc(i, "k"), self._sc(i, "v"), self._sc(i, "scores")
            assert s_k is not None and s_v is not None and s_scv is not None
            self.prog.extend([
                Inst(op=Op.DMA_GATHER, slot=2, fmt=self.bf16_fmt, sram_addr=s_k, dram_addr=self.tensor_dram[kp], size=_pack_dma_2d_size(sl, hd * 2, "paged_attn DMA_GATHER"), stride=self.offsets[pidx]),
                Inst(op=Op.DMA_GATHER, slot=3, fmt=self.bf16_fmt, sram_addr=s_v, dram_addr=self.tensor_dram[vp], size=_pack_dma_2d_size(sl, hd * 2, "paged_attn DMA_GATHER"), stride=self.offsets[pidx]),
                wait_dma((1 << 2) | (1 << 3)),
                Inst(op=Op.MATMUL_BF16, dst=s_scv, src0=self.offsets[q], src1=s_k, dim0=1, dim1=sl, dim2=hd),
                Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SCALE, dst=s_scv, src0=s_scv, src1=s_sc, dim0=1, dim1=sl),
                Inst(op=Op.VEC_REDUCE, subop=ReduceOp.SOFTMAX, dst=s_scv, src0=s_scv, dim0=1, dim1=sl),
                Inst(op=Op.MATMUL_BF16, flags=MM_TRANSPOSE_B, dst=self.offsets[node.outputs[0]], src0=s_scv, src1=s_v, dim0=1, dim1=hd, dim2=sl),
                wait_comp(),
            ])

    def _emit_simple_hw(self, i: int, node: IRNode) -> None:
        op, y, off = node.op, node.outputs[0], self.offsets
        if op == "rope":
            x, cs = node.inputs
            n_h, hd = self.fused.tensors[x].shape
            inst = Inst(op=Op.ROPE, dst=off[y], src0=off[x], src1=off[cs], dim0=n_h, dim1=hd)
        elif op == "conv_step":
            x, ws = node.inputs
            inst = Inst(op=Op.CONV_STEP, dst=off[y], src0=off[x], src1=off[ws], dim0=int(node.attrs["c"]), dim1=int(node.attrs["k"]))
        elif op == "ssm_step":
            params, st = node.inputs
            inst = Inst(op=Op.SSM_STEP, dst=off[y], src0=off[params], src1=off[st], dim0=int(node.attrs["d"]))
        else:
            x = node.inputs[0]
            h, w_dim = self.fused.tensors[x].shape
            inst = Inst(op=Op.RESIZE_POOL, subop=_POOL_MAP[node.attrs["mode"]], dst=off[y], src0=off[x], dim0=h, dim1=w_dim, dim2=int(node.attrs["k"]))
        self.prog.extend([inst, wait_comp()])

    _OP_EMITTERS: dict[str, str] = {
        **{op: "_emit_linear_family" for op in _LIN_LIKE_OPS},
        **{op: "_emit_matmul_conv" for op in ("matmul", "conv2d", "gather_linear")},
        **{op: "_emit_ew_node" for op in _EW_MAP},
        **{op: "_emit_reduce" for op in _RED_MAP},
        **{op: "_emit_attn" for op in ("flash_attn", "paged_attn")},
        **{op: "_emit_simple_hw" for op in ("rope", "conv_step", "ssm_step", "pool")},
    }

    def compile(self) -> CompiledGraph:
        fused, prog = self.fused, self.prog
        loaded_pro = False
        for name, s_addr in self.offsets.items():
            if name in self.tensor_dram and fused.tensors[name].role in ("input", "const", "state", "weight"):
                sp = fused.tensors[name]
                prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=_dma_fmt_code(sp.dtype), sram_addr=s_addr, dram_addr=self.tensor_dram[name], size=sp.nbytes))
                loaded_pro = True
        if self.fa is not None:
            prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=self.bf16_fmt, sram_addr=self.fa.consts, dram_addr=self.fa_consts_dram, size=self.fa_consts_bytes))
            loaded_pro = True
        if loaded_pro:
            prog.append(wait_dma(1 << 2))

        pc_spans: list[tuple[int, int, str]] = []
        for i, node in enumerate(fused.nodes):
            span_start = len(prog)
            emitter = self._OP_EMITTERS.get(node.op)
            if emitter is None:
                raise ValueError(f"Unsupported IR op in Pass 3 lowering: {node.op!r}")
            getattr(self, emitter)(i, node)
            if len(prog) > span_start:
                pc_spans.append((span_start, len(prog), f"{node.op}:{node.outputs[0]}" if node.outputs else node.op))

        prog.append(wait_comp())
        self._flush_prefetch()
        stored_dram: set[int] = set()
        for name in fused.outputs:
            if name in self.offsets and name in self.out_dram and self.out_dram[name] not in stored_dram:
                sp = fused.tensors[name]
                prog.append(Inst(op=Op.DMA_STORE, slot=2, fmt=_dma_fmt_code(sp.dtype), sram_addr=self.offsets[name], dram_addr=self.out_dram[name], size=sp.nbytes))
                stored_dram.add(self.out_dram[name])
        for st in fused.states.keys():
            src_name = fused.state_updates.get(st, st)
            if st in self.tensor_dram and src_name in self.offsets and (st in fused.state_updates or self.tensor_dram[st] not in stored_dram):
                sp = fused.tensors[st]
                prog.append(Inst(op=Op.DMA_STORE, slot=2, fmt=_dma_fmt_code(sp.dtype), sram_addr=self.offsets[src_name], dram_addr=self.tensor_dram[st], size=sp.nbytes))
                stored_dram.add(self.tensor_dram[st])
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
) -> CompiledGraph:
    """Compile a canonical IRGraph through all 3 passes into a verified Velta executable."""
    fused = pass_fuse_and_quantize(graph, linear_fmt=linear_fmt, fmt_overrides=fmt_overrides)
    sram_alloc = pass_allocate_sram(fused, cfg, m_tile=m_tile, n_tile=n_tile, k_tile=k_tile)
    return _Pass3Lowerer(fused, sram_alloc, cfg, m_tile=m_tile, n_tile=n_tile, k_tile=k_tile, verify_banks=verify_banks).compile()
