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
import numpy as np

from velta.schedule import (
    DoubleBufferScheduler,
    FlashAttnSRAM,
    SRAMPlan,
    _align,
    _matmul_op_and_flags,
    _row_bytes,
    alloc_flash_attn_sram,
    build_flash_attn_consts,
    emit_tiled_flash_attention,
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
            fmt = (("int4" if (inst.flags & MM_SUBFMT_ALT) else "mx4") if op == Op.MATMUL_MX4
                   else ("int8" if (inst.flags & MM_SUBFMT_ALT) else "mx8"))
            w_b = (n * ((k + GROUP_SIZE - 1) // GROUP_SIZE) * BLOCK_NBYTES[fmt]) if (n > 0 and k > 0) else 0
        dst_b = m * n * (4 if (inst.flags & (MM_OUT_FP32 | MM_ACCUMULATE)) else 2)
        return False, [(inst.src0, m * k * 2, "src0"), (inst.src1, w_b, "src1"), (inst.dst, dst_b, "dst")]
    if op == Op.VEC_ELEMWISE:
        n_elem, sub = inst.dim0 * max(inst.dim1, 1), VecOp(inst.subop)
        b0 = 4 if (inst.flags & VEC_SRC0_FP32) else 2
        b1 = 4 if (inst.flags & VEC_SRC1_FP32) else 2
        bd = 4 if (inst.flags & VEC_DST_FP32) else 2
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


def verify_program_zero_bank_conflicts(
    program: bytes | list[Inst],
    cfg: TileConfig = EDGE_LPDDR5X_CFG,
) -> BankConflictProof:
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

    def check_slice(
        start_pc: int, end_pc: int, live_dma: dict[int, set[int]], live_comp: set[int], loop_depth: int = 0
    ) -> bool:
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
                record(
                    pc, op.name, "invalid_dim", (),
                    f"VEC_ELEMWISE total_elem {inst.dim0}*{max(inst.dim1, 1)} exceeds 16-bit limit 65535",
                )

            is_dma, ranges = _inst_sram_ranges(inst)
            touched: set[int] = set()
            for addr, nbytes, role in ranges:
                if nbytes < 0 or addr < 0 or addr + nbytes > sram_bytes:
                    record(pc, op.name, "sram_oob", (), f"{role} [0x{addr:x}, 0x{addr + nbytes:x}) > {sram_bytes}B")
                    continue
                if nbytes > 0:
                    max_sram_byte = max(max_sram_byte, addr + nbytes)
                    b_lo = addr // bank_bytes
                    b_hi = (addr + nbytes - 1) // bank_bytes
                    touched.update(range(b_lo, b_hi + 1))
                    # velta_sram.sv 256-bit compute reads look 16B ahead into the next bank on the last 16B
                    if (not is_dma) and role in ("src0", "src1") and ((addr + nbytes - 1) % bank_bytes) >= bank_bytes - 16:
                        touched.add((b_hi + 1) % cfg.sram_banks)

            banks_used.update(touched)
            if is_dma:
                slot = inst.slot & 3
                overlap = touched & live_comp
                if overlap:
                    record(pc, op.name, "dma_vs_comp", tuple(sorted(overlap)),
                           f"DMA slot {slot} conflicts with live compute on bank(s) {sorted(overlap)}")
                live_dma[slot].update(touched)
            elif op not in DMA_OPS:
                overlap = touched & (live_dma[0] | live_dma[1] | live_dma[2] | live_dma[3])
                if overlap:
                    busy = [s for s in range(4) if touched & live_dma[s]]
                    record(pc, op.name, "comp_vs_dma", tuple(sorted(overlap)),
                           f"{op.name} conflicts with live DMA slot(s) {busy} on bank(s) {sorted(overlap)}")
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
    graph: IRGraph,
    *,
    linear_fmt: str = "mx4",
    fmt_overrides: dict[str, str] | None = None,
) -> IRGraph:
    """Pass 1: Validate SSA, auto-quantize G=32 weights, fuse SwiGLU/linear+act, annotate hints."""
    graph.validate_ssa()
    overrides = fmt_overrides or {}
    new_tensors, new_data = dict(graph.tensors), dict(graph.data)
    q_done: set[str] = set()
    q_clones: dict[tuple[str, str, bool], str] = {}

    non_streamed: set[str] = set(graph.outputs) | set(graph.state_updates.values())
    for nd in graph.nodes:
        if nd.op in ("linear", "conv2d", "fused_linear_act"):
            non_streamed.add(nd.inputs[0])
        elif nd.op == "gather_linear":
            non_streamed.add(nd.inputs[0]); non_streamed.add(nd.inputs[2])
        elif nd.op == "fused_swiglu":
            non_streamed.add(nd.inputs[0])
        elif nd.op == "fused_rmsnorm_linear":
            non_streamed.update(nd.inputs[0:2])
        else:
            non_streamed.update(nd.inputs)

    def _fresh_q_name(base: str) -> str:
        cand = f"{base}__q"
        idx = 1
        while cand in new_tensors:
            cand = f"{base}__q{idx}"
            idx += 1
        return cand

    # 1. Auto G=32 quantization (preserve pre-quantized QuantTensor bit-for-bit; clone dual-use weights)
    nodes_q: list[IRNode] = []
    for node in graph.nodes:
        attrs = dict(node.attrs)
        n_inputs = node.inputs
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
                    fmt = overrides.get(w_name) or attrs.get("fmt") or new_tensors[w_name].fmt or default_weight_fmt(w_name, (cout, k_pad), linear_fmt=linear_fmt)
                    if w_name in non_streamed:
                        ckey = (w_name, fmt, True)
                        if ckey not in q_clones:
                            qn = _fresh_q_name(w_name)
                            w_2d = np.zeros((cout, k_pad), dtype=np.float32)
                            w_2d[:, :k_raw] = w_val.reshape(cout, k_raw)
                            new_data[qn] = quantize(w_2d, fmt)
                            new_tensors[qn] = TensorSpec(qn, (cout, k_pad), dtype=fmt, role="weight", fmt=fmt)
                            q_clones[ckey] = qn
                        n_inputs = (node.inputs[0], q_clones[ckey], *node.inputs[2:])
                    elif w_name not in q_done:
                        w_2d = np.zeros((cout, k_pad), dtype=np.float32)
                        w_2d[:, :k_raw] = w_val.reshape(cout, k_raw)
                        new_data[w_name] = quantize(w_2d, fmt)
                        new_tensors[w_name] = TensorSpec(w_name, (cout, k_pad), dtype=fmt, role=new_tensors[w_name].role, fmt=fmt)
                        q_done.add(w_name)
                    attrs.update(k_raw=k_raw, k_pad=k_pad, fmt=fmt)
                else:
                    fmt = overrides.get(w_name) or attrs.get("fmt") or new_tensors[w_name].fmt or default_weight_fmt(w_name, w_val.shape, linear_fmt=linear_fmt)
                    if w_name in non_streamed:
                        ckey = (w_name, fmt, False)
                        if ckey not in q_clones:
                            qn = _fresh_q_name(w_name)
                            new_data[qn] = quantize(w_val, fmt)
                            new_tensors[qn] = TensorSpec(qn, tuple(w_val.shape), dtype=fmt, role="weight", fmt=fmt)
                            q_clones[ckey] = qn
                        n_inputs = (node.inputs[0], q_clones[ckey], *node.inputs[2:])
                    elif w_name not in q_done:
                        new_data[w_name] = quantize(w_val, fmt)
                        new_tensors[w_name] = TensorSpec(w_name, tuple(w_val.shape), dtype=fmt, role=new_tensors[w_name].role, fmt=fmt)
                        q_done.add(w_name)
                    attrs["fmt"] = fmt
            else:
                ws = new_tensors[w_name]
                attrs["fmt"] = overrides.get(w_name) or attrs.get("fmt") or ws.fmt or ws.dtype
        nodes_q.append(IRNode(node.op, n_inputs, node.outputs, attrs))

    graph_outs = set(graph.outputs) | set(graph.state_updates.values())
    dead_tensors: set[str] = set()

    # 2. SwiGLU fusion (arbitrary gate/up order, single-use intermediates)
    uses = _uses_map(nodes_q)
    def_by = {n.outputs[0]: i for i, n in enumerate(nodes_q) if n.outputs}
    consumed: set[int] = set()
    repl: dict[int, IRNode] = {}
    is_su = lambda t: t not in graph_outs and len(uses.get(t, [])) == 1

    for i_dn, dn in enumerate(nodes_q):
        if dn.op != "linear" or i_dn in consumed:
            continue
        mid = dn.inputs[0]
        if not is_su(mid) or mid not in def_by:
            continue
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
    view_aliased: set[str] = set()
    for node in nodes_s2:
        if node.op == "copy" and node.attrs.get("mode") == "view":
            view_aliased.update(node.inputs)
            view_aliased.update(node.outputs)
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
            a, b = node.inputs
            out_b = new_tensors[node.outputs[0]].nbytes
            for cand in (a, b):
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
        if op in ("linear", "fused_linear_act"):
            non_dram.add(ins[0]); dram_cand.add(ins[1])
        elif op == "fused_swiglu":
            non_dram.add(ins[0]); dram_cand.update(ins[1:4])
        elif op == "fused_rmsnorm_linear":
            non_dram.update(ins[0:2]); dram_cand.add(ins[2])
        elif op == "conv2d":
            conv_in.add(ins[0]); dram_cand.add(ins[1])
        elif op == "gather_linear":
            non_dram.add(ins[0]); dram_cand.add(ins[1]); gather_idx.add(ins[2])
        elif op == "flash_attn":
            non_dram.update(ins[0:3]); dram_cand.update(ins[3:5])
        elif op == "paged_attn":
            non_dram.add(ins[0]); dram_cand.update(ins[1:3]); gather_idx.add(ins[3])
        else:
            non_dram.update(ins)
    state_upd_vals = set(graph.state_updates.values())
    for x in conv_in:
        if x in graph.inputs and x not in non_dram and x not in graph.outputs and x not in state_upd_vals:
            dram_cand.add(x)
        else:
            non_dram.add(x)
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
        fmt = node.attrs.get("fmt") or ws.fmt or ws.dtype
        return reqs + _tiled_scratch_reqs(m, ws.shape[0], k, fmt, sp, m_t, n_t, k_t)
    if op == "conv2d":
        oh, ow, cout = graph.tensors[node.outputs[0]].shape
        ws = graph.tensors[node.inputs[1]]
        k_pad = int(node.attrs.get("k_pad", ws.shape[1]))
        fmt = node.attrs.get("fmt") or ws.fmt or ws.dtype
        return [("im2col", oh * ow * k_pad * 2)] + _tiled_scratch_reqs(oh * ow, cout, k_pad, fmt, sp, m_t, n_t, k_t)
    if op == "paged_attn":
        hd, sl = int(node.attrs["hd"]), int(node.attrs["seq_len"])
        return [("k", sl * hd * 2), ("v", sl * hd * 2), ("scores", sl * 2), ("scale", 64)]
    if op == "flash_attn":
        return [("scale", 64)]
    if op in ("add", "sub") and "bcast" in node.attrs:
        bc = node.attrs["bcast"]
        kind = bc["kind"]
        if kind in ("row_scalar", "scalar"):
            small_sp = graph.tensors[node.inputs[0 if bc.get("swap") else 1]]
            b_small = 4 if small_sp.dtype in ("fp32", "u32") else 2
            n_sc = int(bc["n"]) if kind == "row_scalar" else min(graph.tensors[node.outputs[0]].numel, 4096)
            return [("bcast_ones", n_sc * 2), ("bcast_tmp", n_sc * b_small)]
    return []


def pass_allocate_sram(
    graph: IRGraph,
    cfg: TileConfig = EDGE_LPDDR5X_CFG,
    *,
    m_tile: int = 32,
    n_tile: int = 256,
    k_tile: int = 256,
) -> SRAMAllocation:
    """Pass 2: Liveness-driven static 8-bank SRAM allocator with interval reuse."""
    graph.validate_ssa()
    bank = cfg.sram_bank_bytes
    sram_plan = SRAMPlan.for_cfg(cfg)

    fa_nodes = [n for n in graph.nodes if n.op == "flash_attn"]
    has_gather = any(n.op in ("gather_linear", "paged_attn") for n in graph.nodes)
    gather_bank_base = (3 * bank) if has_gather else None

    if m_tile <= 0 or n_tile <= 0 or k_tile <= 0:
        raise ValueError(f"Tile sizes must be positive: m_tile={m_tile}, n_tile={n_tile}, k_tile={k_tile}")
    # Reserve 64B guard tail at top of activation arena so 256-bit compute reads never spill into DMA banks
    if fa_nodes:
        max_hd = max(int(n.attrs["head_dim"]) for n in fa_nodes)
        max_grp = max(int(n.attrs["n_heads"]) // int(n.attrs["n_kv_heads"]) for n in fa_nodes)
        flash_attn: FlashAttnSRAM | None = alloc_flash_attn_sram(sram_plan, cfg, hd=max_hd, group=max_grp)
        act_limit, arena_start = bank - 64, _align(sram_plan._cursor, 64)
    else:
        flash_attn, act_limit, arena_start = None, (3 * bank if has_gather else 4 * bank) - 64, 0

    dram_only, gather_idx = _classify_sram_roles(graph)
    n_nodes = len(graph.nodes)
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
    for name in list(graph.outputs) + list(graph.states.keys()) + list(graph.state_updates.values()):
        if name in last_use:
            last_use[name] = n_nodes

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
        if reuse_from is not None and reuse_from in alloc_blk and aligned <= alloc_blk[reuse_from][1]:
            addr, sz = alloc_blk[reuse_from]
        else:
            addr, sz = alloc_blk_fn(nbytes)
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
            g_cur += sz; gather_used += sz; total_unreused += sz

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
    if dtype in ("fp32", "u32"):
        return np.ascontiguousarray(arr, dtype="<f4" if dtype == "fp32" else "<u4").tobytes()
    raise ValueError(f"Unsupported runtime I/O dtype: {dtype!r}")


def _decode_typed(raw: bytes, shape: tuple[int, ...], dtype: str) -> np.ndarray:
    if dtype == "bf16":
        return bf16_bits_to_fp32(np.frombuffer(raw, dtype="<u2").reshape(shape).copy())
    if dtype in ("fp32", "u32"):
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

    def initial_dram(self, inputs: dict[str, Any] | None = None) -> bytearray:
        """Build a fresh DRAM byte image hydrated with weights, constants, and optional inputs."""
        dram = bytearray(max(self.dram_used, 64))
        for addr, blob in self.dram_images:
            dram[addr : addr + len(blob)] = blob
        if inputs:
            for name, arr in inputs.items():
                if name not in self.io_addrs:
                    raise KeyError(f"Unknown input {name!r}; known I/O: {sorted(self.io_addrs)}")
                addr, shape, dtype = self.io_addrs[name]
                a_np = arr.detach().cpu().numpy() if hasattr(arr, "detach") and callable(arr.detach) else np.asarray(arr)
                raw = _encode_typed(a_np.reshape(shape), dtype)
                dram[addr : addr + len(raw)] = raw
        return dram

    def execute(
        self,
        backend: VeltaBackend,
        inputs: dict[str, np.ndarray] | None = None,
    ) -> tuple[dict[str, np.ndarray], ExecResult]:
        if inputs:
            for name, arr in inputs.items():
                if name not in self.io_addrs:
                    raise KeyError(f"Unknown input {name!r}; known I/O: {sorted(self.io_addrs)}")
                addr, shape, dtype = self.io_addrs[name]
                a_np = np.asarray(arr)
                if tuple(a_np.shape) != shape:
                    raise ValueError(f"Input {name!r} shape {a_np.shape} != expected {shape}")
                backend.write_dram(addr, _encode_typed(a_np, dtype))
        res = backend.execute(self.program, self.dram_used)
        outputs = {}
        for name in self.fused_graph.outputs:
            addr, shape, dtype = self.output_addrs.get(name, self.io_addrs[name])
            nbytes = int(math.prod(shape)) * (2 if dtype == "bf16" else 4)
            outputs[name] = _decode_typed(backend.read_dram(addr, nbytes), shape, dtype)
        return outputs, res


_EW_MAP = {
    "add": VecOp.ADD, "sub": VecOp.SUB, "mul": VecOp.MUL, "scale": VecOp.SCALE,
    "silu": VecOp.SILU, "gelu": VecOp.GELU, "relu": VecOp.RELU,
    "sigmoid": VecOp.SIGMOID, "exp": VecOp.EXP, "copy": VecOp.COPY,
}
_RED_MAP = {"rmsnorm": ReduceOp.RMSNORM, "softmax": ReduceOp.SOFTMAX, "sum": ReduceOp.SUM, "max": ReduceOp.MAX, "mean": ReduceOp.MEAN}
_POOL_MAP = {"maxpool": PoolOp.MAXPOOL, "avgpool": PoolOp.AVGPOOL, "bilinear": PoolOp.BILINEAR}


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


def emit_linear_tiled_2d(
    sched: DoubleBufferScheduler, *, dst_sram: int, src_sram: int,
    tile_w_dram: dict[tuple[int, int], tuple[int, int]],
    m: int, n: int, k: int, fmt: str, m_tile: int, n_tile: int, k_tile: int,
    s_a_tile: int | None = None, s_acc: int | None = None, act: str | None = None,
    next_prefetch: tuple[int, int, str] | None = None,
) -> None:
    """Emit prefill/vision 2D tiled GEMM (M > 4) with PING/PONG weight overlap & optional act."""
    op, base_flags = _matmul_op_and_flags(fmt)
    prog = sched.prog
    mt, kt = min(m, m_tile), min(k, k_tile)
    nt = sched._clamp_n_tile(n, kt, fmt, n_tile)
    k_steps = list(range(0, k, kt))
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


def compile_graph(
    graph: IRGraph,
    *,
    cfg: TileConfig = EDGE_LPDDR5X_CFG,
    linear_fmt: str = "mx4",
    fmt_overrides: dict[str, str] | None = None,
    n_tile: int = 256,
    k_tile: int = 256,
    m_tile: int = 32,
    verify_banks: bool = True,
) -> CompiledGraph:
    """Compile a canonical IRGraph through all 3 passes into a verified Velta executable."""
    fused = pass_fuse_and_quantize(graph, linear_fmt=linear_fmt, fmt_overrides=fmt_overrides)
    sram_alloc = pass_allocate_sram(fused, cfg, m_tile=m_tile, n_tile=n_tile, k_tile=k_tile)
    offsets = sram_alloc.offsets
    dram_only, _ = _classify_sram_roles(fused)

    dram_ptr = 0
    dram_images: list[tuple[int, bytes]] = []
    io_addrs: dict[str, tuple[int, tuple[int, ...], str]] = {}
    tensor_dram: dict[str, int] = {}

    def dalloc(nbytes: int, blob: bytes | None = None) -> int:
        nonlocal dram_ptr
        addr = dram_ptr
        dram_ptr = _align(dram_ptr + max(nbytes, 1), 64)
        if blob is not None:
            dram_images.append((addr, blob))
        return addr

    for name in fused.inputs:
        sp = fused.tensors[name]
        blob = _encode_typed(np.asarray(fused.data[name]), sp.dtype) if name in fused.data else None
        tensor_dram[name] = dalloc(sp.nbytes, blob)
        io_addrs[name] = (tensor_dram[name], sp.shape, sp.dtype)
    out_dram: dict[str, int] = {}
    output_addrs: dict[str, tuple[int, tuple[int, ...], str]] = {}
    for name in fused.outputs:
        sp = fused.tensors[name]
        if name in fused.state_updates and fused.state_updates[name] != name:
            addr = dalloc(sp.nbytes)
            out_dram[name] = addr
            output_addrs[name] = (addr, sp.shape, sp.dtype)
        else:
            if name not in io_addrs:
                val = fused.data.get(name)
                blob = _encode_typed(np.asarray(val), sp.dtype) if (val is not None and not isinstance(val, QuantTensor)) else None
                tensor_dram[name] = dalloc(sp.nbytes, blob)
                io_addrs[name] = (tensor_dram[name], sp.shape, sp.dtype)
            out_dram[name] = tensor_dram[name]
            output_addrs[name] = io_addrs[name]
    streamed_weights: set[str] = set()
    for node in fused.nodes:
        if node.op in ("linear", "fused_linear_act", "conv2d", "gather_linear"):
            streamed_weights.add(node.inputs[1])
        elif node.op == "fused_swiglu":
            streamed_weights.update(node.inputs[1:4])
        elif node.op == "fused_rmsnorm_linear":
            streamed_weights.add(node.inputs[2])

    for name, sp in fused.tensors.items():
        if name in tensor_dram or (name in streamed_weights and name not in offsets):
            continue
        val = fused.data.get(name)
        if sp.role in ("const", "state", "weight", "input"):
            raw = pack_blocks(val) if isinstance(val, QuantTensor) else (_encode_typed(np.asarray(val), sp.dtype) if val is not None else bytes(sp.nbytes))
            tensor_dram[name] = dalloc(len(raw), raw)
            if sp.role in ("state", "input"):
                io_addrs[name] = (tensor_dram[name], sp.shape, sp.dtype)

    w_row_dram: dict[str, tuple[int, str, int, int]] = {}
    w_tiled_dram: dict[tuple[str, int, int], dict[tuple[int, int], tuple[int, int]]] = {}

    def _raw_w(w_name: str) -> tuple[bytes, str, int, int]:
        val = fused.data[w_name]
        if isinstance(val, QuantTensor):
            return pack_blocks(val), val.fmt, val.shape[0], val.shape[1]
        arr = np.asarray(val)
        return _encode_typed(arr, "bf16"), "bf16", arr.shape[0], arr.shape[1]

    def get_w_row(w_name: str) -> tuple[int, str, int, int]:
        if w_name not in w_row_dram:
            raw, fmt, n, k = _raw_w(w_name)
            w_row_dram[w_name] = (dalloc(len(raw), raw), fmt, n, k)
        return w_row_dram[w_name]

    def get_w_tiled(w_name: str, nt_e: int, kt_e: int) -> dict[tuple[int, int], tuple[int, int]]:
        key = (w_name, nt_e, kt_e)
        if key not in w_tiled_dram:
            w_full, fmt, n, k = _raw_w(w_name)
            full_rb = _row_bytes(k, fmt)
            tiles: dict[tuple[int, int], tuple[int, int]] = {}
            for n0 in range(0, n, nt_e):
                tn = min(nt_e, n - n0)
                for k0 in range(0, k, kt_e):
                    tk = min(kt_e, k - k0)
                    tk_b, k0_b = _row_bytes(tk, fmt), _row_bytes(k0, fmt)
                    chunk = b"".join(w_full[r * full_rb + k0_b : r * full_rb + k0_b + tk_b] for r in range(n0, n0 + tn))
                    tiles[(n0, k0)] = (dalloc(len(chunk), chunk), len(chunk))
            w_tiled_dram[key] = tiles
        return w_tiled_dram[key]

    for node in fused.nodes:
        if node.op in ("linear", "fused_linear_act", "fused_swiglu", "fused_rmsnorm_linear") and _tensor_m_k(fused.tensors[node.inputs[0]])[0] <= 4:
            for wn in (node.inputs[1:4] if node.op == "fused_swiglu" else (node.inputs[2 if node.op == "fused_rmsnorm_linear" else 1],)):
                get_w_row(wn)
        elif node.op == "gather_linear":
            get_w_row(node.inputs[1])

    max_ones_n = 0
    for node in fused.nodes:
        if node.op in ("add", "sub") and "bcast" in node.attrs:
            bc = node.attrs["bcast"]
            if bc["kind"] == "row_scalar":
                max_ones_n = max(max_ones_n, int(bc["n"]))
            elif bc["kind"] == "scalar":
                max_ones_n = max(max_ones_n, min(fused.tensors[node.outputs[0]].numel, 4096))
    bcast_ones_dram = dalloc(max_ones_n * 2, _encode_typed(np.ones(max_ones_n, dtype=np.float32), "bf16")) if max_ones_n > 0 else 0

    fa = sram_alloc.flash_attn
    fa_consts_dram = fa_consts_bytes = 0
    if fa is not None:
        c_arr, meta = build_flash_attn_consts(fa.b_kv, fa.hd)
        fa_consts_dram = dalloc(meta["nbytes"], _encode_typed(c_arr, "bf16"))
        fa_consts_bytes = meta["nbytes"]

    sched = DoubleBufferScheduler(sram_alloc.sram_plan)
    prog, bf16_fmt = sched.prog, int(FMT_TO_CODE["bf16"])

    loaded_pro = False
    for name, s_addr in offsets.items():
        if name in tensor_dram and fused.tensors[name].role in ("input", "const", "state", "weight"):
            sp = fused.tensors[name]
            fc = int(FMT_TO_CODE["fp32" if sp.dtype in ("fp32", "u32") else "bf16"])
            prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=fc, sram_addr=s_addr, dram_addr=tensor_dram[name], size=sp.nbytes))
            loaded_pro = True
    if fa is not None:
        prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=fa.consts, dram_addr=fa_consts_dram, size=fa_consts_bytes))
        loaded_pro = True
    if loaded_pro:
        prog.append(wait_dma(1 << 2))

    prefetch_kind: str | None = None

    def _tiled_first_chunk(w_name: str) -> tuple[int, int, str]:
        ws = fused.tensors[w_name]
        n, k, fmt = ws.shape[0], ws.shape[1], (ws.fmt or ws.dtype)
        kt_e = min(k, k_tile)
        nt_e = sched._clamp_n_tile(n, kt_e, fmt, n_tile)
        addr, sz = get_w_tiled(w_name, nt_e, kt_e)[(0, 0)]
        return addr, sz, fmt

    def next_prefetch(after_idx: int) -> tuple[int, int, int, str, int] | None:
        for j in range(after_idx + 1, len(fused.nodes)):
            nj = fused.nodes[j]
            if nj.op in ("linear", "fused_linear_act", "fused_swiglu", "fused_rmsnorm_linear"):
                if _tensor_m_k(fused.tensors[nj.inputs[0]])[0] <= 4:
                    wd, wf, wn_n, wn_k = get_w_row(nj.inputs[2 if nj.op == "fused_rmsnorm_linear" else 1])
                    return (wd, wn_n, wn_k, wf, n_tile)
                return None
            if nj.op in ("conv2d", "gather_linear", "flash_attn", "paged_attn"):
                return None
        return None

    def next_prefetch_2d(after_idx: int) -> tuple[int, int, str] | None:
        for j in range(after_idx + 1, len(fused.nodes)):
            nj = fused.nodes[j]
            if nj.op in ("linear", "fused_linear_act", "fused_swiglu", "fused_rmsnorm_linear"):
                if _tensor_m_k(fused.tensors[nj.inputs[0]])[0] > 4:
                    return _tiled_first_chunk(nj.inputs[2 if nj.op == "fused_rmsnorm_linear" else 1])
                return None
            if nj.op in ("conv2d", "gather_linear", "flash_attn", "paged_attn"):
                return None
        return None

    def next_gather_prefetch(after_idx: int) -> tuple[int, int, int, int, int] | None:
        for j in range(after_idx + 1, len(fused.nodes)):
            nj = fused.nodes[j]
            if nj.op == "gather_linear":
                gx, gw_tab, gidx = nj.inputs
                _, gk = _tensor_m_k(fused.tensors[gx])
                gn_out = int(nj.attrs["n_out"])
                gwd, gfmt, _, _ = get_w_row(gw_tab)
                gnt = sched._clamp_n_tile(gn_out, gk, gfmt, n_tile)
                return (gwd, int(FMT_TO_CODE[gfmt]), min(gnt, gn_out), _row_bytes(gk, gfmt), offsets[gidx])
            if nj.op in ("linear", "fused_linear_act", "fused_swiglu", "fused_rmsnorm_linear", "conv2d", "flash_attn", "paged_attn"):
                return None
        return None

    def flush_prefetch() -> None:
        nonlocal prefetch_kind
        if sched._prefetched is not None:
            prog.append(wait_dma(1 << sched._prefetched[0]))
            sched._prefetched = None
        prefetch_kind = None

    def lower_lin(src_s: int, dst_s: int, w_name: str, m: int, *, act: str | None = None,
                  lookahead: tuple[int, int, int, str, int] | None = None,
                  lookahead_2d: tuple[int, int, str] | None = None,
                  sc_a: int | None = None, sc_acc: int | None = None) -> None:
        nonlocal prefetch_kind
        if m <= 4:
            if prefetch_kind != "decode":
                flush_prefetch()
            wd, fmt, n, k = get_w_row(w_name)
            sched.emit_linear_decode(dst_sram=dst_s, src_sram=src_s, w_dram=wd, m=m, n=n, k=k, fmt=fmt, n_tile=n_tile, next_prefetch=lookahead)
            prefetch_kind = "decode" if sched._prefetched is not None else None
            prog.append(wait_comp())
            if act is not None:
                _emit_ew(prog, _EW_MAP[act], dst=dst_s, src0=dst_s, n_elem=m * n)
                prog.append(wait_comp())
        else:
            if prefetch_kind != "tiled2d":
                flush_prefetch()
            ws = fused.tensors[w_name]
            n, k, fmt = ws.shape[0], ws.shape[1], (ws.fmt or ws.dtype)
            if fmt in ("mx4", "int4", "mx8", "int8") and k > k_tile and k_tile % GROUP_SIZE != 0:
                raise ValueError(f"k_tile={k_tile} must be a multiple of GROUP_SIZE={GROUP_SIZE} for quantized fmt={fmt!r}")
            kt_e = min(k, k_tile)
            nt_e = sched._clamp_n_tile(n, kt_e, fmt, n_tile)
            emit_linear_tiled_2d(
                sched, dst_sram=dst_s, src_sram=src_s, tile_w_dram=get_w_tiled(w_name, nt_e, kt_e),
                m=m, n=n, k=k, fmt=fmt, m_tile=m_tile, n_tile=nt_e, k_tile=kt_e, s_a_tile=sc_a, s_acc=sc_acc, act=act,
                next_prefetch=lookahead_2d,
            )
            prefetch_kind = "tiled2d" if sched._prefetched is not None else None

    pc_spans: list[tuple[int, int, str]] = []
    for i, node in enumerate(fused.nodes):
        span_start = len(prog)
        op = node.op
        sc = lambda tag: sram_alloc.scratch[(i, tag)][0] if (i, tag) in sram_alloc.scratch else None

        if op in ("linear", "fused_linear_act"):
            x, w = node.inputs
            m_lin = _tensor_m_k(fused.tensors[x])[0]
            lower_lin(offsets[x], offsets[node.outputs[0]], w, m_lin,
                      act=node.attrs.get("act"),
                      lookahead=next_prefetch(i) if m_lin <= 4 else None,
                      lookahead_2d=next_prefetch_2d(i) if m_lin > 4 else None,
                      sc_a=sc("a_tile"), sc_acc=sc("acc"))
        elif op == "fused_swiglu":
            h, wg, wu, wd = node.inputs
            m = _tensor_m_k(fused.tensors[h])[0]
            inter = fused.tensors[wg].shape[0]
            s_g, s_u = sc("gate"), sc("up")
            assert s_g is not None and s_u is not None
            if m <= 4:
                wd_u, fmt_u, nu, ku = get_w_row(wu)
                wd_d, fmt_d, nd, kd = get_w_row(wd)
                lower_lin(offsets[h], s_g, wg, m, lookahead=(wd_u, nu, ku, fmt_u, n_tile))
                lower_lin(offsets[h], s_u, wu, m, lookahead=(wd_d, nd, kd, fmt_d, n_tile))
                _emit_ew(prog, VecOp.SILU, dst=s_g, src0=s_g, n_elem=m * inter)
                _emit_ew(prog, VecOp.MUL, dst=s_g, src0=s_g, src1=s_u, n_elem=m * inter)
                prog.append(wait_comp())
                lower_lin(s_g, offsets[node.outputs[0]], wd, m, lookahead=next_prefetch(i))
            else:
                lower_lin(offsets[h], s_g, wg, m, act="silu", lookahead_2d=_tiled_first_chunk(wu), sc_a=sc("a_tile"), sc_acc=sc("acc"))
                lower_lin(offsets[h], s_u, wu, m, lookahead_2d=_tiled_first_chunk(wd), sc_a=sc("a_tile"), sc_acc=sc("acc"))
                _emit_ew(prog, VecOp.MUL, dst=s_g, src0=s_g, src1=s_u, n_elem=m * inter)
                prog.append(wait_comp())
                lower_lin(s_g, offsets[node.outputs[0]], wd, m, lookahead_2d=next_prefetch_2d(i), sc_a=sc("a_tile"), sc_acc=sc("acc"))
        elif op == "fused_rmsnorm_linear":
            x, nw, w = node.inputs
            m, k = _tensor_m_k(fused.tensors[x])
            s_norm = sc("norm")
            assert s_norm is not None
            if sched._prefetched is None:
                if m <= 4:
                    wd_r, fmt_r, nr, kr = get_w_row(w)
                    sched.prefetch_first_tile(wd_r, nr, kr, fmt_r, n_tile)
                    prefetch_kind = "decode"
                else:
                    sched._prefetched = sched._issue_load(*_tiled_first_chunk(w))
                    prefetch_kind = "tiled2d"
            eps_pow = max(1, min(12, round(-math.log10(max(float(node.attrs.get("eps", 1e-5)), 1e-12)))))
            prog.extend([Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=s_norm, src0=offsets[x], src1=offsets[nw], dim0=m, dim1=k, dim2=eps_pow), wait_comp()])
            lower_lin(s_norm, offsets[node.outputs[0]], w, m,
                      lookahead=next_prefetch(i) if m <= 4 else None,
                      lookahead_2d=next_prefetch_2d(i) if m > 4 else None,
                      sc_a=sc("a_tile"), sc_acc=sc("acc"))
        elif op == "matmul":
            a, b = node.inputs
            y = node.outputs[0]
            m, k = fused.tensors[a].shape
            n = fused.tensors[y].shape[1]
            fl = ((MM_TRANSPOSE_B if node.attrs.get("transpose_b") else 0)
                  | (MM_SRC1_FP32 if (node.attrs.get("src1_fp32") or fused.tensors[b].dtype == "fp32") else 0)
                  | (MM_OUT_FP32 if (node.attrs.get("out_fp32") or fused.tensors[y].dtype == "fp32") else 0))
            prog.extend([Inst(op=Op.MATMUL_BF16, flags=fl, dst=offsets[y], src0=offsets[a], src1=offsets[b], dim0=m, dim1=n, dim2=k), wait_comp()])
        elif op == "conv2d":
            flush_prefetch()
            x, w = node.inputs
            y = node.outputs[0]
            h_in, w_in, cin = int(node.attrs["h"]), int(node.attrs["w"]), int(node.attrs["cin"])
            kh, kw = int(node.attrs["kh"]), int(node.attrs["kw"])
            sh = int(node.attrs.get("stride_h", node.attrs["stride"]))
            sw = int(node.attrs.get("stride_w", node.attrs["stride"]))
            ph, pw = int(node.attrs.get("pad_h", 0)), int(node.attrs.get("pad_w", 0))
            oh, ow, _ = fused.tensors[y].shape
            k_raw, k_pad = int(node.attrs.get("k_raw", kh * kw * cin)), int(node.attrs.get("k_pad", fused.tensors[w].shape[1]))
            m, s_im2col = oh * ow, sc("im2col")
            assert s_im2col is not None
            if x in tensor_dram and x not in offsets:
                x_dram = tensor_dram[x]
            else:
                x_dram = dalloc(fused.tensors[x].nbytes)
                prog.extend([Inst(op=Op.DMA_STORE, slot=2, fmt=bf16_fmt, sram_addr=offsets[x], dram_addr=x_dram, size=fused.tensors[x].nbytes), wait_dma(1 << 2)])
            if k_pad > k_raw or ph > 0 or pw > 0:
                z_dram = dalloc(m * k_pad * 2, bytes(m * k_pad * 2))
                prog.extend([Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_im2col, dram_addr=z_dram, size=m * k_pad * 2), wait_dma(1 << 2)])
            for oy in range(oh):
                for ox in range(ow):
                    row_s = s_im2col + (oy * ow + ox) * k_pad * 2
                    iy0, ix0 = oy * sh - ph, ox * sw - pw
                    if ph == 0 and pw == 0:
                        prog.append(Inst(op=Op.DMA_LOAD_2D, slot=2, fmt=bf16_fmt, sram_addr=row_s,
                                         dram_addr=x_dram + (iy0 * w_in + ix0) * cin * 2,
                                         size=_pack_dma_2d_size(kh, kw * cin * 2, "conv2d DMA_LOAD_2D"), stride=w_in * cin * 2))
                    else:
                        ky0, ky1 = max(0, -iy0), min(kh, h_in - iy0)
                        kx0, kx1 = max(0, -ix0), min(kw, w_in - ix0)
                        if ky0 >= ky1 or kx0 >= kx1:
                            continue
                        if kx0 == 0 and kx1 == kw:
                            prog.append(Inst(op=Op.DMA_LOAD_2D, slot=2, fmt=bf16_fmt,
                                             sram_addr=row_s + (ky0 * kw) * cin * 2,
                                             dram_addr=x_dram + ((iy0 + ky0) * w_in + ix0) * cin * 2,
                                             size=_pack_dma_2d_size(ky1 - ky0, kw * cin * 2, "conv2d DMA_LOAD_2D"), stride=w_in * cin * 2))
                        else:
                            row_bytes = (kx1 - kx0) * cin * 2
                            for ky in range(ky0, ky1):
                                prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt,
                                                 sram_addr=row_s + (ky * kw + kx0) * cin * 2,
                                                 dram_addr=x_dram + ((iy0 + ky) * w_in + (ix0 + kx0)) * cin * 2,
                                                 size=row_bytes))
            prog.append(wait_dma(1 << 2))
            lower_lin(s_im2col, offsets[y], w, m, sc_a=sc("a_tile"), sc_acc=sc("acc"))
        elif op == "gather_linear":
            if prefetch_kind != "gather":
                flush_prefetch()
            x, w_tab, idx_t = node.inputs
            y = node.outputs[0]
            m, k = _tensor_m_k(fused.tensors[x])
            n_out = int(node.attrs["n_out"])
            w_dram, fmt, _, _ = get_w_row(w_tab)
            mm_op, mm_fl = _matmul_op_and_flags(fmt)
            row_b, fmt_c, s_idx = _row_bytes(k, fmt), int(FMT_TO_CODE[fmt]), offsets[idx_t]
            nt_e = sched._clamp_n_tile(n_out, k, fmt, n_tile)
            tiles = [(n0, min(nt_e, n_out - n0)) for n0 in range(0, n_out, nt_e)]
            def _gather_raw(wd_: int, fc_: int, tn_: int, rb_: int, idx_a_: int) -> tuple[int, int]:
                sl = sched._toggle; buf = sched._bufs[sl]; sched._toggle ^= 1
                prog.append(Inst(op=Op.DMA_GATHER, slot=sl, fmt=fc_, sram_addr=buf, dram_addr=wd_, size=_pack_dma_2d_size(tn_, rb_, "gather_linear DMA_GATHER"), stride=idx_a_))
                return sl, buf
            if sched._prefetched is not None:
                cur_sl, cur_buf = sched._prefetched
                sched._prefetched = None
                prefetch_kind = None
            else:
                cur_sl, cur_buf = _gather_raw(w_dram, fmt_c, tiles[0][1], row_b, s_idx + tiles[0][0] * 4)
            ngp = next_gather_prefetch(i)
            for ti, (n0, tn) in enumerate(tiles):
                prog.extend([wait_dma(1 << cur_sl), wait_comp()])
                if ti + 1 < len(tiles):
                    nxt_sl, nxt_buf = _gather_raw(w_dram, fmt_c, tiles[ti + 1][1], row_b, s_idx + tiles[ti + 1][0] * 4)
                elif ngp is not None:
                    nxt_sl, nxt_buf = _gather_raw(*ngp)
                    sched._prefetched = (nxt_sl, nxt_buf)
                    prefetch_kind = "gather"
                else:
                    nxt_sl, nxt_buf = -1, -1
                for r in range(m):
                    prog.append(Inst(op=mm_op, flags=mm_fl, dst=offsets[y] + (r * n_out + n0) * 2, src0=offsets[x] + r * k * 2, src1=cur_buf, dim0=1, dim1=tn, dim2=k))
                cur_sl, cur_buf = nxt_sl, nxt_buf
            prog.append(wait_comp())
        elif op == "copy" and "mode" in node.attrs:
            y = node.outputs[0]
            mode = node.attrs["mode"]
            ys = fused.tensors[y]
            elem_b = 4 if ys.dtype in ("fp32", "u32") else 2
            fl = (VEC_SRC0_FP32 | VEC_DST_FP32) if elem_b == 4 else 0
            sd = offsets[y]
            if mode == "view":
                s0 = offsets[node.inputs[0]]
                if sd != s0:
                    _emit_ew(prog, VecOp.COPY, dst=sd, src0=s0, n_elem=ys.numel, flags=fl)
                    prog.append(wait_comp())
            elif mode == "slice":
                xs = fused.tensors[node.inputs[0]]
                d, st, en = int(node.attrs["dim"]), int(node.attrs["start"]), int(node.attrs["end"])
                outer = int(math.prod(xs.shape[:d])) if d > 0 else 1
                inner = int(math.prod(xs.shape[d + 1 :])) if d + 1 < len(xs.shape) else 1
                chunk_n = (en - st) * inner
                src_base = offsets[node.inputs[0]] + st * inner * elem_b
                src_stride, dst_stride = xs.shape[d] * inner * elem_b, chunk_n * elem_b
                for o in range(outer):
                    _emit_ew(prog, VecOp.COPY, dst=sd + o * dst_stride, src0=src_base + o * src_stride, n_elem=chunk_n, flags=fl)
                prog.append(wait_comp())
            elif mode == "cat":
                d = int(node.attrs["dim"])
                outer = int(math.prod(ys.shape[:d])) if d > 0 else 1
                inner = int(math.prod(ys.shape[d + 1 :])) if d + 1 < len(ys.shape) else 1
                dst_stride = ys.shape[d] * inner * elem_b
                dim_off = 0
                for inp in node.inputs:
                    d_i = fused.tensors[inp].shape[d]
                    chunk_n = d_i * inner
                    src_stride = chunk_n * elem_b
                    s_in = offsets[inp]
                    dst_base = sd + dim_off * inner * elem_b
                    for o in range(outer):
                        _emit_ew(prog, VecOp.COPY, dst=dst_base + o * dst_stride, src0=s_in + o * src_stride, n_elem=chunk_n, flags=fl)
                    dim_off += d_i
                prog.append(wait_comp())
            elif mode == "transpose":
                xs = fused.tensors[node.inputs[0]]
                in_shp, out_shp = xs.shape, ys.shape
                perm = tuple(int(p) for p in node.attrs["perm"])
                s0 = offsets[node.inputs[0]]
                # Fast path: non-singleton dimensions preserve relative order -> contiguous copy
                ns_order = [p for p in perm if in_shp[p] > 1]
                if ns_order == sorted(ns_order):
                    _emit_ew(prog, VecOp.COPY, dst=sd, src0=s0, n_elem=xs.numel, flags=fl)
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
                        _emit_ew(prog, VecOp.COPY, dst=sd + dst_idx * block * elem_b, src0=s0 + src_idx * block * elem_b, n_elem=block, flags=fl)
                prog.append(wait_comp())
            else:
                raise ValueError(f"Unsupported structural copy mode: {mode!r}")
        elif op in _EW_MAP and "bcast" in node.attrs:
            y, s0, s1 = node.outputs[0], node.inputs[0], node.inputs[1]
            sp0, sp1, spy = fused.tensors[s0], fused.tensors[s1], fused.tensors[y]
            b0 = 4 if sp0.dtype in ("fp32", "u32") else 2
            b1 = 4 if sp1.dtype in ("fp32", "u32") else 2
            bd = 4 if spy.dtype in ("fp32", "u32") else 2
            fl = ((VEC_SRC0_FP32 if b0 == 4 else 0)
                  | (VEC_SRC1_FP32 if b1 == 4 else 0)
                  | (VEC_DST_FP32 if bd == 4 else 0))
            bc = node.attrs["bcast"]
            kind, swap = bc["kind"], bool(bc.get("swap", False))
            a0, a1, ad = offsets[s0], offsets[s1], offsets[y]
            if kind == "last_dim":
                outer, mid, inner = int(bc.get("outer", 1)), int(bc["m"]), int(bc["n"])
                for o in range(outer):
                    for r in range(mid):
                        big_off, sm_off = (o * mid + r) * inner, o * inner
                        r_s0 = (a0 + sm_off * b0) if swap else (a0 + big_off * b0)
                        r_s1 = (a1 + big_off * b1) if swap else (a1 + sm_off * b1)
                        _emit_ew(prog, _EW_MAP[op], dst=ad + big_off * bd, src0=r_s0, src1=r_s1, n_elem=inner, flags=fl)
                prog.append(wait_comp())
            elif kind == "row_scalar":
                m_r, n_r = int(bc["m"]), int(bc["n"])
                a_big, b_big = (a1, b1) if swap else (a0, b0)
                a_sm, b_sm = (a0, b0) if swap else (a1, b1)
                if op == "mul":
                    sc_fl = (VEC_SRC0_FP32 if b_big == 4 else 0) | (VEC_SRC1_FP32 if b_sm == 4 else 0) | (VEC_DST_FP32 if bd == 4 else 0)
                    for r in range(m_r):
                        _emit_ew(prog, VecOp.SCALE, dst=ad + r * n_r * bd, src0=a_big + r * n_r * b_big, src1=a_sm + r * b_sm, n_elem=n_r, flags=sc_fl)
                    prog.append(wait_comp())
                else:
                    s_ones, s_tmp = sc("bcast_ones"), sc("bcast_tmp")
                    assert s_ones is not None and s_tmp is not None
                    prog.extend([Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_ones, dram_addr=bcast_ones_dram, size=n_r * 2), wait_dma(1 << 2)])
                    exp_fl = (VEC_SRC1_FP32 | VEC_DST_FP32) if b_sm == 4 else 0
                    for r in range(m_r):
                        _emit_ew(prog, VecOp.SCALE, dst=s_tmp, src0=s_ones, src1=a_sm + r * b_sm, n_elem=n_r, flags=exp_fl)
                        prog.append(wait_comp())
                        r_s0 = s_tmp if swap else (a_big + r * n_r * b_big)
                        r_s1 = (a_big + r * n_r * b_big) if swap else s_tmp
                        _emit_ew(prog, _EW_MAP[op], dst=ad + r * n_r * bd, src0=r_s0, src1=r_s1, n_elem=n_r, flags=fl)
                        prog.append(wait_comp())
            elif kind == "scalar":
                n_el = spy.numel
                a_big, b_big = (a1, b1) if swap else (a0, b0)
                a_sm, b_sm = (a0, b0) if swap else (a1, b1)
                if op == "mul":
                    sc_fl = (VEC_SRC0_FP32 if b_big == 4 else 0) | (VEC_SRC1_FP32 if b_sm == 4 else 0) | (VEC_DST_FP32 if bd == 4 else 0)
                    _emit_ew(prog, VecOp.SCALE, dst=ad, src0=a_big, src1=a_sm, n_elem=n_el, flags=sc_fl)
                    prog.append(wait_comp())
                else:
                    s_ones, s_tmp = sc("bcast_ones"), sc("bcast_tmp")
                    assert s_ones is not None and s_tmp is not None
                    chunk = min(n_el, 4096)
                    prog.extend([Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_ones, dram_addr=bcast_ones_dram, size=chunk * 2), wait_dma(1 << 2)])
                    exp_fl = (VEC_SRC1_FP32 | VEC_DST_FP32) if b_sm == 4 else 0
                    _emit_ew(prog, VecOp.SCALE, dst=s_tmp, src0=s_ones, src1=a_sm, n_elem=chunk, flags=exp_fl)
                    prog.append(wait_comp())
                    for off in range(0, n_el, chunk):
                        cnt = min(chunk, n_el - off)
                        r_s0 = s_tmp if swap else (a_big + off * b_big)
                        r_s1 = (a_big + off * b_big) if swap else s_tmp
                        _emit_ew(prog, _EW_MAP[op], dst=ad + off * bd, src0=r_s0, src1=r_s1, n_elem=cnt, flags=fl)
                    prog.append(wait_comp())
            else:
                raise ValueError(f"Unsupported broadcast kind: {kind!r}")
        elif op in _EW_MAP:
            y, s0, s1 = node.outputs[0], node.inputs[0], (node.inputs[1] if len(node.inputs) > 1 else None)
            fl = ((VEC_SRC0_FP32 if fused.tensors[s0].dtype in ("fp32", "u32") else 0)
                  | (VEC_SRC1_FP32 if (s1 is not None and fused.tensors[s1].dtype in ("fp32", "u32")) else 0)
                  | (VEC_DST_FP32 if fused.tensors[y].dtype in ("fp32", "u32") else 0))
            _emit_ew(prog, _EW_MAP[op], dst=offsets[y], src0=offsets[s0], src1=offsets[s1] if s1 is not None else 0, n_elem=fused.tensors[y].numel, flags=fl)
            prog.append(wait_comp())
        elif op in _RED_MAP:
            x, y = node.inputs[0], node.outputs[0]
            rows, cols = _tensor_m_k(fused.tensors[x])
            if op == "rmsnorm":
                if sched._prefetched is None:
                    if node.attrs.get("prefetch_next") and rows <= 4:
                        npf = next_prefetch(i)
                        if npf is not None:
                            sched.prefetch_first_tile(*npf)
                            prefetch_kind = "decode"
                    elif rows > 4:
                        npf2 = next_prefetch_2d(i)
                        if npf2 is not None:
                            sched._prefetched = sched._issue_load(*npf2)
                            prefetch_kind = "tiled2d"
                eps_pow = max(1, min(12, round(-math.log10(max(float(node.attrs.get("eps", 1e-5)), 1e-12)))))
                prog.append(Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=offsets[y], src0=offsets[x], src1=offsets[node.inputs[1]], dim0=rows, dim1=cols, dim2=eps_pow))
            else:
                prog.append(Inst(op=Op.VEC_REDUCE, subop=_RED_MAP[op], dst=offsets[y], src0=offsets[x], dim0=rows, dim1=cols))
            prog.append(wait_comp())
        elif op == "rope":
            x, cs = node.inputs
            n_h, hd = fused.tensors[x].shape
            prog.extend([Inst(op=Op.ROPE, dst=offsets[node.outputs[0]], src0=offsets[x], src1=offsets[cs], dim0=n_h, dim1=hd), wait_comp()])
        elif op == "conv_step":
            x, ws = node.inputs
            prog.extend([Inst(op=Op.CONV_STEP, dst=offsets[node.outputs[0]], src0=offsets[x], src1=offsets[ws], dim0=int(node.attrs["c"]), dim1=int(node.attrs["k"])), wait_comp()])
        elif op == "ssm_step":
            params, st = node.inputs
            prog.extend([Inst(op=Op.SSM_STEP, dst=offsets[node.outputs[0]], src0=offsets[params], src1=offsets[st], dim0=int(node.attrs["d"])), wait_comp()])
        elif op == "flash_attn":
            assert fa is not None
            q, kn, vn, kc, vc = node.inputs
            s_sc = sc("scale")
            assert s_sc is not None
            sc_d = dalloc(64, _encode_typed(np.array([float(node.attrs["scale"])], dtype=np.float32), "bf16"))
            prog.extend([Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_sc, dram_addr=sc_d, size=2), wait_dma(1 << 2)])
            emit_tiled_flash_attention(
                prog, fa=fa, s_q=offsets[q], s_k=offsets[kn], s_v=offsets[vn], s_o=offsets[node.outputs[0]], s_scale=s_sc,
                k_cache_dram=tensor_dram[kc], v_cache_dram=tensor_dram[vc], n_h=int(node.attrs["n_heads"]),
                n_kv=int(node.attrs["n_kv_heads"]), hd=int(node.attrs["head_dim"]), pos=int(node.attrs["pos"]),
                max_ctx=int(node.attrs["max_ctx"]), store_kv=bool(node.attrs.get("store_kv", True)),
            )
        elif op == "paged_attn":
            q, kp, vp, pidx = node.inputs
            hd, sl = int(node.attrs["hd"]), int(node.attrs["seq_len"])
            s_k, s_v, s_scv, s_sc = sc("k"), sc("v"), sc("scores"), sc("scale")
            assert s_k is not None and s_v is not None and s_scv is not None and s_sc is not None
            sc_d = dalloc(64, _encode_typed(np.array([float(node.attrs["scale"])], dtype=np.float32), "bf16"))
            prog.extend([
                Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_sc, dram_addr=sc_d, size=2), wait_dma(1 << 2),
                Inst(op=Op.DMA_GATHER, slot=2, fmt=bf16_fmt, sram_addr=s_k, dram_addr=tensor_dram[kp], size=_pack_dma_2d_size(sl, hd * 2, "paged_attn DMA_GATHER"), stride=offsets[pidx]),
                Inst(op=Op.DMA_GATHER, slot=3, fmt=bf16_fmt, sram_addr=s_v, dram_addr=tensor_dram[vp], size=_pack_dma_2d_size(sl, hd * 2, "paged_attn DMA_GATHER"), stride=offsets[pidx]),
                wait_dma((1 << 2) | (1 << 3)),
                Inst(op=Op.MATMUL_BF16, dst=s_scv, src0=offsets[q], src1=s_k, dim0=1, dim1=sl, dim2=hd),
                Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SCALE, dst=s_scv, src0=s_scv, src1=s_sc, dim0=1, dim1=sl),
                Inst(op=Op.VEC_REDUCE, subop=ReduceOp.SOFTMAX, dst=s_scv, src0=s_scv, dim0=1, dim1=sl),
                Inst(op=Op.MATMUL_BF16, flags=MM_TRANSPOSE_B, dst=offsets[node.outputs[0]], src0=s_scv, src1=s_v, dim0=1, dim1=hd, dim2=sl),
                wait_comp(),
            ])
        elif op == "pool":
            x = node.inputs[0]
            h, w_dim = fused.tensors[x].shape
            prog.extend([Inst(op=Op.RESIZE_POOL, subop=_POOL_MAP[node.attrs["mode"]], dst=offsets[node.outputs[0]], src0=offsets[x], dim0=h, dim1=w_dim, dim2=int(node.attrs["k"])), wait_comp()])
        else:
            raise ValueError(f"Unsupported IR op in Pass 3 lowering: {op!r}")
        if len(prog) > span_start:
            lbl = f"{node.op}:{node.outputs[0]}" if node.outputs else node.op
            pc_spans.append((span_start, len(prog), lbl))

    prog.append(wait_comp())
    flush_prefetch()
    stored_dram: set[int] = set()
    for name in fused.outputs:
        if name in offsets and name in out_dram and out_dram[name] not in stored_dram:
            sp = fused.tensors[name]
            fc = int(FMT_TO_CODE["fp32" if sp.dtype in ("fp32", "u32") else "bf16"])
            prog.append(Inst(op=Op.DMA_STORE, slot=2, fmt=fc, sram_addr=offsets[name], dram_addr=out_dram[name], size=sp.nbytes))
            stored_dram.add(out_dram[name])
    for st in fused.states.keys():
        src_name = fused.state_updates.get(st, st)
        if st in tensor_dram and src_name in offsets and (st in fused.state_updates or tensor_dram[st] not in stored_dram):
            sp = fused.tensors[st]
            fc = int(FMT_TO_CODE["fp32" if sp.dtype in ("fp32", "u32") else "bf16"])
            prog.append(Inst(op=Op.DMA_STORE, slot=2, fmt=fc, sram_addr=offsets[src_name], dram_addr=tensor_dram[st], size=sp.nbytes))
            stored_dram.add(tensor_dram[st])
    prog.extend([Inst(op=Op.WAIT, flags=WAIT_ALL), Inst(op=Op.HALT)])

    program = encode_program(prog)
    bank_proof = verify_program_zero_bank_conflicts(program, cfg)
    if verify_banks:
        bank_proof.raise_if_failed()
    return CompiledGraph(fused.name, program, dram_ptr, dram_images, io_addrs, sram_alloc, bank_proof, cfg, fused, output_addrs, tuple(pc_spans))
