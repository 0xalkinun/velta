"""Velta 3-pass compiler and a static check for DMA versus compute SRAM bank conflicts."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields
import itertools
import math
from typing import Any
import weakref
import numpy as np

from velta.ir import IRGraph, IRNode, TensorSpec
from velta.isa import (
    AluOp, Bcast, DmaOp, GemmFlag, GemmFmt, Inst, Op, ReduceOp, SfuOp, VecFlag,
    WaitFlag, alu, decode_program, dma_gather, dma_load, dma_load_2d, dma_store,
    dma_store_2d, encode_program, gemm, halt, reduce, sfu, wait_all, wait_comp, wait_dma,
)
from velta.quant import GROUP_SIZE, bf16_bytes_to_f32, f32_to_bf16_bytes, pack_blocks, quantize, row_bytes, tensor_nbytes
from velta.runtime import ExecResult, VeltaBackend
from velta.sim import RTL_EXACT_CFG, TileConfig

_ALIGN = 64
_ALU_MAP = {op.name.lower(): op for op in AluOp}
_SFU_MAP = {op.name.lower(): op for op in SfuOp}
_RED_MAP = {op.name.lower(): op for op in ReduceOp}
_FMT_MAP = {"mx4": GemmFmt.MX4, "mx8": GemmFmt.MX8, "bf16": GemmFmt.BF16}
_COMMUTATIVE = {"add", "mul", "max", "min"}


def _align(n: int, a: int = _ALIGN) -> int: return ((n + a - 1) // a) * a


def _pack_arr(arr: np.ndarray, dtype: str) -> bytes:
    if dtype == "bf16":
        return f32_to_bf16_bytes(arr)
    if dtype in ("fp32", "u32"):
        return np.ascontiguousarray(arr, dtype="<f4" if dtype == "fp32" else "<u4").tobytes()
    raise ValueError(f"Unsupported dtype {dtype!r}")


def _unpack_arr(raw: bytes, shape: tuple[int, ...], dtype: str) -> np.ndarray:
    if dtype == "bf16":
        return bf16_bytes_to_f32(raw, shape)
    if dtype in ("fp32", "u32"):
        return np.frombuffer(raw, dtype="<f4" if dtype == "fp32" else "<u4", count=int(math.prod(shape))).reshape(shape).copy()
    raise ValueError(f"Unsupported dtype {dtype!r}")


def _check_backend_cfg(compiled: TileConfig, backend: Any) -> None:
    """Raise ValueError if `backend` runs a TileConfig with other values than `compiled`."""
    params = [f.name for f in fields(TileConfig) if f.name != "name"]
    diff = [p for p in params if getattr(backend.cfg, p) != getattr(compiled, p)]
    if diff:
        raise ValueError(
            f"Backend config {backend.cfg.name!r} differs from compiled config "
            f"{compiled.name!r} in {', '.join(diff)}; pass the same cfg= to both"
        )


def _float_or_bool(arr: np.ndarray) -> bool:
    return np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.bool_)


def _pack_inputs(
    graph_name: str, names: Sequence[str], specs: dict[str, TensorSpec],
    gather_bounds: Sequence[tuple[str, int]], inputs: dict[str, np.ndarray],
) -> dict[str, bytes]:
    """Check each input's presence, shape, and gather bounds, then pack it for DRAM."""
    for nm in names:
        if nm not in inputs:
            raise KeyError(f"Missing required input {nm!r} for graph {graph_name!r}")
        want, got = specs[nm].shape, tuple(np.asarray(inputs[nm]).shape)
        if got != want:
            raise ValueError(f"Input {nm!r} shape mismatch: expected {want}, got {got}")
    for idx_nm, v_rows in gather_bounds:
        arr = np.asarray(inputs[idx_nm])
        if _float_or_bool(arr):
            raise TypeError(f"Gather index {idx_nm!r} must be integer, got {arr.dtype}")
        if arr.size and (int(arr.min()) < 0 or int(arr.max()) >= v_rows):
            raise IndexError(
                f"Gather index {idx_nm!r} OOB [0, {v_rows}): min={arr.min()}, max={arr.max()}"
            )
    packed: dict[str, bytes] = {}
    for nm in names:
        sp, arr = specs[nm], np.asarray(inputs[nm])
        if sp.dtype == "u32" and (_float_or_bool(arr) or (arr.size and int(arr.min()) < 0)):
            raise ValueError(f"u32 input {nm!r} must be non-negative integers")
        packed[nm] = _pack_arr(arr, sp.dtype)
    return packed


# --- Static bank-conflict check ---

@dataclass(frozen=True)
class BankProof:
    verified: bool
    conflicts: int
    oob_errors: int
    inst_count: int
    overlap_pairs: int = 0
    detail: str = ""


def _inst_sram_ranges(inst: Inst) -> tuple[str, list[tuple[int, int]]]:
    op = inst.op
    if op == Op.DMA:
        sub = DmaOp(inst.subop)
        if sub in (DmaOp.LOAD_1D, DmaOp.STORE_1D):
            return "DMA", [(inst.sram_addr, inst.size)] if inst.size > 0 else []
        n0, n1 = (inst.size >> 12) & 0xFFF, inst.size & 0xFFF
        n = n0 * n1
        return "DMA", ([(inst.sram_addr, n), (inst.stride, n0 * 4)] if sub == DmaOp.GATHER else [(inst.sram_addr, n)]) if n > 0 else []
    if op == Op.GEMM:
        m, n, k, fe = inst.dim0, inst.dim1, inst.dim2, GemmFmt(inst.subop)
        wb = n * k * (4 if (inst.flags & GemmFlag.SRC1_FP32) else 2) if fe == GemmFmt.BF16 else tensor_nbytes((n, k), "mx4" if fe == GemmFmt.MX4 else "mx8")
        return "COMP", [(inst.src0, m * k * 2), (inst.src1, wb), (inst.dst, m * n * (4 if (inst.flags & (GemmFlag.OUT_FP32 | GemmFlag.ACCUMULATE)) else 2))]
    if op in (Op.ALU, Op.SFU, Op.REDUCE):
        r, c = inst.dim0, inst.dim1
        ranges = [(inst.src0, r * c * (4 if (inst.flags & VecFlag.SRC0_FP32) else 2)), (inst.dst, (r if op == Op.REDUCE else r * c) * (4 if (inst.flags & VecFlag.OUT_FP32) else 2))]
        if op == Op.ALU and AluOp(inst.subop) not in (AluOp.NEG, AluOp.ABS, AluOp.COPY, AluOp.CAST):
            b = Bcast(inst.dim2)
            s1n = r * c if b == Bcast.ELEM else (1 if b == Bcast.SCALAR else (r if b == Bcast.ROW else c))
            ranges.append((inst.src1, s1n * (4 if (inst.flags & VecFlag.SRC1_FP32) else 2)))
        return "COMP", ranges
    return "CTRL", []


def verify_zero_bank_conflicts(program: Sequence[Inst] | bytes, cfg: TileConfig = RTL_EXACT_CFG) -> BankProof:
    """Check a program statically for SRAM bank conflicts, OOB accesses, and a missing HALT.

    A conflict is a DMA and a compute instruction that may use the same SRAM bank between
    WAITs. Two DMAs are not checked against each other, and LOOP bodies are walked at
    most twice.
    """
    insts = decode_program(program) if isinstance(program, (bytes, bytearray, memoryview)) else list(program)
    if not insts:
        return BankProof(False, 0, 0, 0, 0, "Empty program (missing HALT)")
    sram_bytes, bsz, nb = cfg.sram_kb * 1024, cfg.sram_bank_bytes, cfg.sram_banks
    active_dma, active_comp, conflicts, oob, overlap, pc, steps = [0, 0, 0, 0], 0, 0, 0, 0, 0, 0
    first_err, loop_rem, max_steps, halted = "", {}, max(1000, len(insts) * 20), False
    while 0 <= pc < len(insts) and steps < max_steps:
        steps += 1
        inst = insts[pc]
        if inst.op == Op.HALT:
            halted = True
            break
        if inst.op == Op.LOOP:
            if not (0 <= inst.dst <= pc) or inst.dim0 < 1:
                return BankProof(False, conflicts, oob, len(insts), overlap, f"Invalid LOOP at pc={pc}: target={inst.dst}, count={inst.dim0}")
            rem = loop_rem.get(pc, min(inst.dim0, 2)) - 1
            if rem > 0:
                if pc not in loop_rem and len(loop_rem) >= 4:
                    return BankProof(False, conflicts, oob, len(insts), overlap, f"LOOP nesting depth exceeds hardware limit of 4 at pc={pc}")
                loop_rem[pc], pc = rem, inst.dst
            else:
                loop_rem.pop(pc, None)
                pc += 1
            continue
        if inst.op == Op.WAIT:
            if inst.flags & WaitFlag.WAIT_DMA:
                mask = inst.slot or 0xF
                active_dma = [0 if (mask & (1 << s)) else active_dma[s] for s in range(4)]
            if inst.flags & WaitFlag.WAIT_COMP:
                active_comp = 0
            pc += 1
            continue
        kind, ranges = _inst_sram_ranges(inst)
        m, bad = 0, False
        for a, sz in ranges:
            if sz > 0:
                if a < 0 or a + sz > sram_bytes:
                    bad = True
                else:
                    b0, b1 = a // bsz, min(nb - 1, (a + sz - 1) // bsz)
                    m |= ((1 << (b1 - b0 + 1)) - 1) << b0
        if bad:
            oob += 1
            first_err = first_err or f"SRAM OOB at pc={pc} ({inst.op.name}): {ranges} / {sram_bytes}"
        if kind == "DMA":
            if m & active_comp:
                conflicts += 1
                first_err = first_err or f"DMA/COMP conflict pc={pc}: dma=0x{m:x} comp=0x{active_comp:x}"
            elif m and active_comp:
                overlap += 1
            active_dma[inst.slot] |= m
        elif kind == "COMP":
            all_dma = active_dma[0] | active_dma[1] | active_dma[2] | active_dma[3]
            if m & all_dma:
                conflicts += 1
                first_err = first_err or f"COMP/DMA conflict pc={pc}: comp=0x{m:x} dma=0x{all_dma:x}"
            elif m and all_dma:
                overlap += 1
            active_comp |= m
        pc += 1
    if not halted:
        first_err = first_err or (f"Verifier step limit ({max_steps}) reached without HALT" if steps >= max_steps else "Program terminated without HALT")
    ok = halted and conflicts == 0 and oob == 0
    return BankProof(ok, conflicts, oob, len(insts), overlap, "0 bank conflicts verified" if ok else first_err)


# --- Pass 1: Quantize, Prune Dead Nodes & Validate ---

@dataclass
class QuantizedGraph:
    name: str
    tensors: dict[str, TensorSpec]
    nodes: list[IRNode]
    inputs: list[str]
    outputs: list[str]
    states: list[str]
    state_updates: dict[str, str]
    state_row_writes: list[tuple[str, str, int, int]]
    static_blobs: dict[str, bytes]
    init_state_blobs: dict[str, bytes]
    linear_fmts: dict[str, str]
    streamed_weights: set[str]
    gather_tables: set[str]
    gather_bounds: list[tuple[str, int]]


def pass_quantize(graph: IRGraph, fmt_overrides: dict[str, str] | None = None) -> QuantizedGraph:
    """Pass 1: validate graph, prune dead nodes, clone multi-format weights, and quantize/pack."""
    defined = set(graph.inputs) | set(graph.weights) | set(graph.consts) | set(graph.states)
    for nd in graph.nodes:
        if any(inp not in defined for inp in nd.inputs):
            raise ValueError(f"Node {nd.output!r} ({nd.op}) references undefined input")
        defined.add(nd.output)
    if any(nm not in defined for nm in graph.outputs) or any(st not in graph.states or src not in defined for st, src in graph.state_updates.items()) or any(st not in graph.states or src not in defined or st in graph.state_updates for st, src, _, _ in graph.state_row_writes):
        raise ValueError("Invalid graph outputs, state_updates, or state_row_writes")

    # Dead-node pruning backward from outputs, state_updates & state_row_writes
    live = set(graph.outputs) | set(graph.state_updates.values()) | {src for _, src, _, _ in graph.state_row_writes}
    for nd in reversed(graph.nodes):
        if nd.output in live:
            live.update(nd.inputs)
    active_nodes, after_map, last_nv = [], [-1] * (len(graph.nodes) + 1), -1
    for orig_i, nd in enumerate(graph.nodes):
        after_map[orig_i] = last_nv
        if nd.output in live:
            if nd.op != "view":
                last_nv = len(active_nodes)
            active_nodes.append(nd)
    after_map[len(graph.nodes)] = last_nv
    mapped_row_writes = [(st, src, ax, after_map[min(max(ai, 0), len(graph.nodes))]) for st, src, ax, ai in graph.state_row_writes]

    overrides, tensors = dict(fmt_overrides or {}), dict(graph.tensors)
    static_blobs, init_state_blobs, linear_fmts = {}, {}, {}
    streamed_weights, gather_tables, gather_bounds = set(), set(), []
    non_lin = {inp for nd in active_nodes for k, inp in enumerate(nd.inputs) if not (nd.op == "linear" and k == 1)}
    alias_of = {nm: nm for nm in tensors}
    u32_sources: dict[str, set[str]] = {nm: {nm} for nm, sp in tensors.items() if sp.dtype == "u32" and sp.role in ("input", "const", "state")}
    new_nodes, w_clones = [], {}

    for nd in active_nodes:
        if nd.op == "view":
            alias_of[nd.output] = alias_of[nd.inputs[0]]
        if nd.op in ("view", "slice", "permute", "cat") and tensors[nd.output].dtype == "u32":
            u32_sources[nd.output] = set().union(*(u32_sources.get(i, set()) for i in nd.inputs))
        if nd.op == "linear":
            x, w = nd.inputs
            if w not in graph.weights:
                raise ValueError(f"linear weight {w!r} must be static")
            ws = tensors[w]
            fmt = overrides.get(nd.output) or overrides.get(w) or nd.attrs.get("fmt") or ws.fmt or "bf16"
            if fmt in ("mx4", "mx8") and ws.shape[1] % GROUP_SIZE != 0:
                fmt = "bf16"
            if (w, fmt) in w_clones:
                wn = w_clones[(w, fmt)]
            else:
                wn = w if (w not in streamed_weights and w not in non_lin) else f"{w}__q_{fmt}_{len(w_clones)}"
                tensors[wn] = TensorSpec(wn, ws.shape, dtype="bf16", role="weight", fmt=fmt)
                w_clones[(w, fmt)] = wn
            streamed_weights.add(wn)
            linear_fmts[nd.output] = fmt
            static_blobs.setdefault(wn, pack_blocks(quantize(graph.weights[w], fmt)))
            new_nodes.append(IRNode("linear", (x, wn), nd.output, {"fmt": fmt}))
        elif nd.op == "gather":
            tbl, idx = nd.inputs
            gather_tables.add(tbl)
            v_rows = tensors[tbl].shape[0]
            idx_root = alias_of.get(idx, idx)
            if idx_root in graph.consts and graph.consts[idx_root].size and (int(graph.consts[idx_root].min()) < 0 or int(graph.consts[idx_root].max()) >= v_rows):
                raise IndexError(f"Constant gather indices {idx!r} OOB for table {tbl!r} (V={v_rows})")
            for src_nm in sorted(u32_sources.get(idx, {idx_root})):
                if src_nm in graph.inputs and (src_nm, v_rows) not in gather_bounds:
                    gather_bounds.append((src_nm, v_rows))
            new_nodes.append(nd)
        else:
            new_nodes.append(nd)

    for w, arr in graph.weights.items():
        if w in live and (w not in streamed_weights or w in non_lin):
            static_blobs[w] = _pack_arr(arr, tensors[w].dtype)
    for c, arr in graph.consts.items():
        if c in live:
            static_blobs[c] = _pack_arr(arr, tensors[c].dtype)
    for s, arr in graph.states.items():
        init_state_blobs[s] = _pack_arr(arr, tensors[s].dtype)
    return QuantizedGraph(
        graph.name,
        tensors,
        new_nodes,
        list(graph.inputs),
        list(graph.outputs),
        list(graph.states),
        dict(graph.state_updates),
        mapped_row_writes,
        static_blobs,
        init_state_blobs,
        linear_fmts,
        streamed_weights,
        gather_tables,
        gather_bounds,
    )


# --- Pass 2: Dynamic 8-Bank SRAM Allocator + Belady MIN Spilling ---

@dataclass(frozen=True, slots=True)
class MemOp:
    kind: str
    tensor: str
    sram_addr: int
    dram_addr: int
    size: int
    src_dram: int = 0
    outer: int = 1
    outer_stride: int = 0
    max_pos: int = 1


@dataclass
class AllocationPlan:
    qgraph: QuantizedGraph
    cfg: TileConfig
    dram_base: int
    static_end: int
    state_end: int
    dram_used: int
    dram_addrs: dict[str, int]
    output_addrs: dict[str, int]
    alias_of: dict[str, str]
    init_ops: list[MemOp]
    node_pre: list[list[MemOp]]
    node_post: list[list[MemOp]]
    node_locs: list[dict[str, tuple[str, int]]]
    post_ops: list[MemOp]
    weight_banks: tuple[int, ...]
    gather_bank: int | None
    scratch_bank: int
    num_spills: int
    num_reloads: int
    spill_bytes: int
    peak_sram_bytes: int


class _FreePool:
    def __init__(self, segments: list[tuple[int, int]]) -> None:
        self.free, self.used, self.peak = sorted(segments), 0, 0

    def alloc(self, size: int) -> int | None:
        need = _align(max(size, _ALIGN))
        for i, (lo, hi) in enumerate(self.free):
            if hi - lo >= need:
                self.free.pop(i) if hi - lo == need else self.free.__setitem__(i, (lo + need, hi))
                self.used += need
                self.peak = max(self.peak, self.used)
                return lo
        return None

    def release(self, addr: int, size: int) -> None:
        need = _align(max(size, _ALIGN))
        lo, hi, self.used = addr, addr + need, self.used - need
        idx = next((i for i, (a, _) in enumerate(self.free) if a >= lo), len(self.free))
        self.free.insert(idx, (lo, hi))
        if idx > 0 and self.free[idx - 1][1] == lo:
            self.free[idx - 1] = (self.free[idx - 1][0], hi)
            self.free.pop(idx)
            idx -= 1
        if idx + 1 < len(self.free) and self.free[idx][1] == self.free[idx + 1][0]:
            self.free[idx] = (self.free[idx][0], self.free[idx + 1][1])
            self.free.pop(idx + 1)


def pass_allocate_sram(qgraph: QuantizedGraph, cfg: TileConfig, *, dram_base: int = 0) -> AllocationPlan:
    """Pass 2: bank partitioning, DRAM layout, view aliasing, and Belady MIN SRAM allocation."""
    if dram_base < 0 or dram_base % _ALIGN != 0:
        raise ValueError(f"dram_base must be non-negative {_ALIGN}B-aligned, got {dram_base}")
    bsz, nb = cfg.sram_bank_bytes, cfg.sram_banks
    w_banks: tuple[int, ...] = (4, 5) if qgraph.streamed_weights else ()
    g_bank: int | None = 3 if qgraph.gather_tables else None
    avail = [b for b in range(nb) if b not in set(w_banks) and b != g_bank]
    if len(avail) < 2:
        raise RuntimeError(f"Need >= 2 free SRAM banks, got {avail}")
    scratch_bank, act_runs = avail[-1], []
    for b in sorted(avail[:-1]):
        lo, hi = b * bsz, (b + 1) * bsz
        if act_runs and act_runs[-1][1] == lo:
            act_runs[-1] = (act_runs[-1][0], hi)
        else:
            act_runs.append((lo, hi))
    max_res = max(hi - lo for lo, hi in act_runs) // 2

    alias_of = {nm: nm for nm in qgraph.tensors}
    for nd in qgraph.nodes:
        if nd.op == "view":
            alias_of[nd.output] = alias_of[nd.inputs[0]]

    dram_addrs, cursor = {}, dram_base

    def alloc_dram(nb_: int) -> int:
        nonlocal cursor
        a, cursor = cursor, cursor + _align(max(nb_, _ALIGN))
        return a

    for nm, blob in qgraph.static_blobs.items():
        dram_addrs[nm] = alloc_dram(len(blob))
    static_end = cursor
    for nm, blob in qgraph.init_state_blobs.items():
        dram_addrs[nm] = alloc_dram(len(blob))
    state_end = cursor
    for nm in qgraph.inputs:
        dram_addrs[nm] = alloc_dram(qgraph.tensors[nm].nbytes)

    n_nodes, uses, def_step = len(qgraph.nodes), {}, {}
    for i, nd in enumerate(qgraph.nodes):
        if nd.op != "view":
            def_step[nd.output] = i
            for k, inp in enumerate(nd.inputs):
                if not (nd.op == "linear" and k == 1):
                    uses.setdefault(alias_of[inp], []).append(i)
    row_triggers: dict[int, list[tuple[str, str, int]]] = {}
    for st, src, ax, mapped_after in qgraph.state_row_writes:
        sroot = alias_of[src]
        trig = max(def_step.get(sroot, -1), mapped_after)
        row_triggers.setdefault(trig, []).append((st, sroot, ax))
        uses.setdefault(sroot, []).append(max(trig, 0))
    for nm in (*qgraph.outputs, *qgraph.state_updates.values()):
        uses.setdefault(alias_of[nm], []).append(n_nodes)

    def next_use(root: str, step: int) -> int:
        return next((u for u in uses.get(root, ()) if u >= step), n_nodes + 10)

    def ensure_dram(root: str) -> int:
        return dram_addrs.setdefault(root, alloc_dram(qgraph.tensors[root].nbytes)) if root not in dram_addrs else dram_addrs[root]

    pool, resident = _FreePool(act_runs), {}
    init_ops: list[MemOp] = []
    node_pre: list[list[MemOp]] = [[] for _ in range(n_nodes)]
    node_post: list[list[MemOp]] = [[] for _ in range(n_nodes)]
    node_locs: list[dict[str, tuple[str, int]]] = [{} for _ in range(n_nodes)]
    num_spills = num_reloads = spill_bytes = 0

    def emit_row_writes(trig: int, dst_ops: list[MemOp]) -> None:
        for st, sroot, ax in row_triggers.get(trig, ()):
            sp = qgraph.tensors[st]
            outer, dim, inner = int(math.prod(sp.shape[:ax])), sp.shape[ax], int(math.prod(sp.shape[ax + 1 :]))
            row_b, st_da = inner * sp.elem_bytes, dram_addrs[st]
            if st in resident:
                pool.release(*resident.pop(st)[:2])
            if sroot in resident:
                dst_ops.append(MemOp("store_row", st, resident[sroot][0], st_da, row_b, 0, outer, dim * row_b, dim))
            else:
                dst_ops.append(MemOp("dram_copy_row", st, 0, st_da, row_b, ensure_dram(sroot), outer, dim * row_b, dim))

    emit_row_writes(-1, init_ops)

    def alloc_belady(size: int, step: int, pinned: set[str], pre: list[MemOp]) -> int | None:
        nonlocal num_spills, spill_bytes
        while (addr := pool.alloc(size)) is None:
            cands = [r for r in resident if r not in pinned]
            if not cands:
                return None
            victim = max(cands, key=lambda r: next_use(r, step))
            v_addr, v_sz, v_dirty = resident.pop(victim)
            if v_dirty and next_use(victim, step) <= n_nodes:
                pre.append(MemOp("store", victim, v_addr, ensure_dram(victim), v_sz))
                num_spills += 1
                spill_bytes += v_sz
            pool.release(v_addr, v_sz)
        return addr

    for i, nd in enumerate(qgraph.nodes):
        if nd.op == "view":
            continue
        pre, locs, pinned = node_pre[i], {}, set()
        for r in [r for r in resident if next_use(r, i) > n_nodes]:
            pool.release(*resident.pop(r)[:2])
        for k, inp in enumerate(nd.inputs):
            root, sz = alias_of[inp], qgraph.tensors[alias_of[inp]].nbytes
            if (nd.op == "linear" and k == 1) or nd.op == "gather":
                if root in resident and resident[root][2]:
                    ra, rs, _ = resident[root]
                    pre.append(MemOp("store", root, ra, ensure_dram(root), rs))
                    resident[root] = (ra, rs, False)
                locs[inp] = ("dram", ensure_dram(root))
                continue
            pinned.add(root)
            if root in resident:
                locs[inp] = ("sram", resident[root][0])
            elif sz <= max_res and (addr := alloc_belady(sz, i, pinned, pre)) is not None:
                pre.append(MemOp("load", root, addr, ensure_dram(root), sz))
                resident[root] = (addr, sz, False)
                if root not in qgraph.inputs and root not in qgraph.static_blobs and root not in qgraph.init_state_blobs:
                    num_reloads += 1
                locs[inp] = ("sram", addr)
            else:
                locs[inp] = ("dram", ensure_dram(root))
        out, osz = nd.output, qgraph.tensors[nd.output].nbytes
        if osz <= max_res and (addr := alloc_belady(osz, i, pinned, pre)) is not None:
            resident[out] = (addr, osz, True)
            locs[out] = ("sram", addr)
        else:
            locs[out] = ("dram", ensure_dram(out))
        node_locs[i] = locs
        if i in row_triggers:
            emit_row_writes(i, node_post[i])

    post_ops, output_addrs, mutated = [], {}, set(qgraph.state_updates)
    for out in qgraph.outputs:
        root, sz = alias_of[out], qgraph.tensors[alias_of[out]].nbytes
        if root in mutated:
            da = alloc_dram(sz)
            output_addrs[out] = da
            post_ops.append(MemOp("store", out, resident[root][0], da, sz) if root in resident else MemOp("dram_copy", out, 0, da, sz, dram_addrs[root]))
        else:
            da = ensure_dram(root)
            output_addrs[out] = da
            if root in resident and resident[root][2]:
                ra, rs, _ = resident[root]
                post_ops.append(MemOp("store", root, ra, da, rs))
                resident[root] = (ra, rs, False)
    # Stage DRAM-resident mutated states before writebacks to eliminate WAR hazards (e.g. state swaps)
    staged: dict[str, int] = {}
    for st, src in qgraph.state_updates.items():
        root = alias_of[src]
        if root in mutated and root not in resident and dram_addrs.get(root) != dram_addrs[st] and root not in staged:
            sz = qgraph.tensors[root].nbytes
            tmp_da = alloc_dram(sz)
            post_ops.append(MemOp("dram_copy", root, 0, tmp_da, sz, dram_addrs[root]))
            staged[root] = tmp_da
    for st, src in qgraph.state_updates.items():
        root, st_da, sz = alias_of[src], dram_addrs[st], qgraph.tensors[st].nbytes
        if root in resident:
            post_ops.append(MemOp("store", st, resident[root][0], st_da, sz))
        else:
            src_da = staged.get(root, dram_addrs[root])
            if src_da != st_da:
                post_ops.append(MemOp("dram_copy", st, 0, st_da, sz, src_da))
    return AllocationPlan(qgraph, cfg, dram_base, static_end, state_end, cursor, dram_addrs, output_addrs, alias_of, init_ops, node_pre, node_post, node_locs, post_ops, w_banks, g_bank, scratch_bank, num_spills, num_reloads, spill_bytes, pool.peak)


# --- Pass 3: Lowering to 8-Opcode Velta ISA ---

class _Lowerer:
    def __init__(self, plan: AllocationPlan) -> None:
        self.plan, self.qg, self.cfg, self.bsz = plan, plan.qgraph, plan.cfg, plan.cfg.sram_bank_bytes
        self.scr, self.scr_q, self.scr_h = plan.scratch_bank * self.bsz, self.bsz // 4, self.bsz // 2
        self.scr_a, self.scr_b, self.scr_c = self.scr, self.scr + self.scr_q, self.scr + self.scr_h
        self.insts: list[Inst] = []
        self.pos_patches: list[tuple[int, int, int, int]] = []
        self._dma_mask, self._comp = 0, False

    def emit_dma(self, inst: Inst) -> None:
        self.insts.append(inst)
        self._dma_mask |= 1 << inst.slot

    def emit_comp(self, inst: Inst) -> None:
        self.insts.append(inst)
        self._comp = True

    def sync_dma(self, slot_mask: int = 0) -> None:
        if self._dma_mask & (slot_mask or 0xF):
            self.insts.append(wait_dma(slot_mask))
            self._dma_mask &= ~(slot_mask or 0xF)

    def sync_comp(self) -> None:
        if self._comp:
            self.insts.append(wait_comp())
            self._comp = False

    def sync_all(self) -> None:
        if self._dma_mask and self._comp:
            self.insts.append(wait_all())
            self._dma_mask, self._comp = 0, False
        elif self._dma_mask:
            self.sync_dma()
        elif self._comp:
            self.sync_comp()

    def _run_mem_op(self, op: MemOp) -> None:
        if op.kind in ("load", "store"):
            self.sync_comp()
            self.emit_dma((dma_load if op.kind == "load" else dma_store)(op.sram_addr, op.dram_addr, op.size, slot=0))
            self.sync_dma(1)
        elif op.kind == "dram_copy":
            for off in range(0, op.size, self.bsz):
                c = min(self.bsz, op.size - off)
                self.sync_all()
                self.emit_dma(dma_load(self.scr, op.src_dram + off, c, slot=0))
                self.sync_dma(1)
                self.emit_dma(dma_store(self.scr, op.dram_addr + off, c, slot=0))
                self.sync_dma(1)
        elif op.kind == "store_row":
            self.sync_comp()
            for o in range(op.outer):
                da = op.dram_addr + o * op.outer_stride
                self.pos_patches.append((len(self.insts), da, op.size, op.max_pos))
                self.emit_dma(dma_store(op.sram_addr + o * op.size, da, op.size, slot=0))
                self.sync_dma(1)
        elif op.kind == "dram_copy_row":
            for o in range(op.outer):
                for off in range(0, op.size, self.bsz):
                    c = min(self.bsz, op.size - off)
                    self.sync_all()
                    self.emit_dma(dma_load(self.scr, op.src_dram + o * op.size + off, c, slot=0))
                    self.sync_dma(1)
                    da = op.dram_addr + o * op.outer_stride + off
                    self.pos_patches.append((len(self.insts), da, op.size, op.max_pos))
                    self.emit_dma(dma_store(self.scr, da, c, slot=0))
                    self.sync_dma(1)

    def _to_sram(self, loc: tuple[str, int], off: int, nb: int, dst: int) -> int:
        if loc[0] == "sram":
            return loc[1] + off
        self.sync_comp()
        self.emit_dma(dma_load(dst, loc[1] + off, nb, slot=0))
        self.sync_dma(1)
        return dst

    def _from_sram(self, loc: tuple[str, int], off: int, nb: int, src: int, wide32: bool = False) -> None:
        if loc[0] == "sram":
            if loc[1] + off != src:
                self._copy_elems_sram(loc[1] + off, src, nb // (4 if wide32 else 2), wide32)
            return
        self.sync_comp()
        self.emit_dma(dma_store(src, loc[1] + off, nb, slot=0))
        self.sync_dma(1)

    def _emit_flat(self, fn: Any, dst: int, src0: int, n: int, eb_in: int, eb_out: int) -> None:
        off = 0
        while off < n:
            rem = n - off
            c = rem if rem <= 4095 else 4095
            r = 1 if rem <= 4095 else min(65535, rem // c)
            fn(dst + off * eb_out, src0 + off * eb_in, r, c)
            off += r * c

    def _copy_elems_sram(self, dst: int, src: int, n: int, wide32: bool) -> None:
        if dst != src and n > 0:
            eb, fl = (4, int(VecFlag.SRC0_FP32 | VecFlag.OUT_FP32)) if wide32 else (2, 0)
            self._emit_flat(lambda d, s, r, c: self.emit_comp(alu(AluOp.COPY, d, s, 0, r, c, Bcast.ELEM, fl)), dst, src, n, eb, eb)

    def _cast_sram(self, dst: int, src: int, n: int, sf: bool, df: bool) -> None:
        fl = int((VecFlag.SRC0_FP32 if sf else 0) | (VecFlag.OUT_FP32 if df else 0))
        self._emit_flat(lambda d, s, r, c: self.emit_comp(alu(AluOp.CAST, d, s, 0, r, c, Bcast.ELEM, fl)), dst, src, n, 4 if sf else 2, 4 if df else 2)

    def _copy_loc(self, d_loc: tuple[str, int], d_off: int, s_loc: tuple[str, int], s_off: int, nb: int, wide32: bool) -> None:
        if nb <= 0:
            return
        if d_loc[0] == "sram" and s_loc[0] == "sram":
            self._copy_elems_sram(d_loc[1] + d_off, s_loc[1] + s_off, nb // (4 if wide32 else 2), wide32)
            return
        if d_loc[0] == "sram" and s_loc[0] == "dram":
            self.sync_comp()
            self.emit_dma(dma_load(d_loc[1] + d_off, s_loc[1] + s_off, nb, slot=0))
            self.sync_dma(1)
            return
        if d_loc[0] == "dram" and s_loc[0] == "sram":
            self.sync_comp()
            self.emit_dma(dma_store(s_loc[1] + s_off, d_loc[1] + d_off, nb, slot=0))
            self.sync_dma(1)
            return
        for off in range(0, nb, self.bsz):
            c = min(self.bsz, nb - off)
            self.sync_comp()
            self.emit_dma(dma_load(self.scr, s_loc[1] + s_off + off, c, slot=0))
            self.sync_dma(1)
            self.emit_dma(dma_store(self.scr, d_loc[1] + d_off + off, c, slot=0))
            self.sync_dma(1)

    def _lower_unary(self, fn: Any, x_nm: str, out_nm: str, locs: dict[str, tuple[str, int]]) -> None:
        sx, so, xl, yl = self.qg.tensors[x_nm], self.qg.tensors[out_nm], locs[x_nm], locs[out_nm]
        xeb, oeb = sx.elem_bytes, so.elem_bytes
        if xl[0] == "sram" and yl[0] == "sram":
            self._emit_flat(fn, yl[1], xl[1], so.numel, xeb, oeb)
            return
        max_e = max(1, min(self.scr_q // xeb, self.scr_h // oeb))
        for off in range(0, so.numel, max_e):
            cnt = min(max_e, so.numel - off)
            s = self._to_sram(xl, off * xeb, cnt * xeb, self.scr_a)
            d = yl[1] + off * oeb if yl[0] == "sram" else self.scr_c
            self._emit_flat(fn, d, s, cnt, xeb, oeb)
            if yl[0] == "dram":
                self._from_sram(yl, off * oeb, cnt * oeb, d, wide32=(oeb == 4))

    def lower(self) -> list[Inst]:
        for mop in self.plan.init_ops:
            self._run_mem_op(mop)
        for i, nd in enumerate(self.qg.nodes):
            if nd.op != "view":
                for mop in self.plan.node_pre[i]:
                    self._run_mem_op(mop)
                getattr(self, f"_lower_{nd.op}")(nd, self.plan.node_locs[i])
                for mop in self.plan.node_post[i]:
                    self._run_mem_op(mop)
        self.sync_all()
        for mop in self.plan.post_ops:
            self._run_mem_op(mop)
        self.sync_all()
        self.insts.append(halt())
        return self.insts

    def _lower_linear(self, nd: IRNode, locs: dict[str, tuple[str, int]]) -> None:
        x_nm, w_nm, out_nm = nd.inputs[0], nd.inputs[1], nd.output
        xs, ws, os = self.qg.tensors[x_nm], self.qg.tensors[w_nm], self.qg.tensors[out_nm]
        fmt = self.qg.linear_fmts[out_nm]
        fmt_e, m, k, n = _FMT_MAP[fmt], xs.numel // xs.shape[-1], ws.shape[1], ws.shape[0]
        x_loc, w_dram, y_loc = locs[x_nm], locs[w_nm][1], locs[out_nm]
        w_rb, out_f32, x_f32, out_eb, x_eb = row_bytes(k, fmt), os.dtype == "fp32", xs.dtype == "fp32", os.elem_bytes, xs.elem_bytes
        ping, pong = self.plan.weight_banks[0] * self.bsz, self.plan.weight_banks[1] * self.bsz
        step_k = GROUP_SIZE if fmt in ("mx4", "mx8") else 1
        max_k = min(k, 4095 - (4095 % step_k) if step_k > 1 else 4095)
        while row_bytes(max_k, fmt) > self.bsz or (max_k < k and row_bytes(max_k, fmt) > 4095):
            max_k -= step_k
        if x_loc[0] == "dram" or x_f32 or max_k < k:
            while max_k > step_k and max_k * max(x_eb, 2) > self.scr_q:
                max_k -= step_k
        k_tile = max(step_k, max_k)
        n_tile = max(1, min(n, 4095, self.bsz // row_bytes(k_tile, fmt)))
        k_tiles, n_tiles = [(k0, min(k_tile, k - k0)) for k0 in range(0, k, k_tile)], [(n0, min(n_tile, n - n0)) for n0 in range(0, n, n_tile)]
        direct_y = y_loc[0] == "sram" and len(k_tiles) == 1 and (len(n_tiles) == 1 or m == 1)
        direct_x = x_loc[0] == "sram" and not x_f32 and len(k_tiles) == 1
        if not direct_y:
            n_tile = min(n_tile, max(1, self.scr_h // 4))
            n_tiles = [(n0, min(n_tile, n - n0)) for n0 in range(0, n, n_tile)]
        m_tile = max(1, min(m, 65535, (self.scr_q // (k_tile * max(x_eb, 2))) if not direct_x else m, (self.scr_h // (n_tile * 4)) if not direct_y else m))

        def load_w(sa: int, n0: int, nc: int, k0: int, kc: int, slot: int) -> None:
            da = w_dram + n0 * w_rb + (row_bytes(k0, fmt) if k0 > 0 else 0)
            self.emit_dma(dma_load(sa, da, nc * w_rb, slot=slot) if kc == k else dma_load_2d(sa, da, nc, row_bytes(kc, fmt), w_rb, slot=slot))

        for m0 in range(0, m, m_tile):
            mc = min(m_tile, m - m0)
            sched = [(n0, nc, k0, kc, ki) for (n0, nc) in n_tiles for ki, (k0, kc) in enumerate(k_tiles)]
            self.sync_all()
            load_w(ping, *sched[0][:4], 0)
            for ti, (n0, nc, k0, kc, ki) in enumerate(sched):
                cs, ns = ti & 1, (ti & 1) ^ 1
                cw, nw = (ping, pong) if cs == 0 else (pong, ping)
                if direct_x:
                    x_sram = x_loc[1] + m0 * k * 2
                else:
                    self.sync_comp()
                    x_sram = self.scr_a
                    if x_loc[0] == "sram":
                        for r in range(mc):
                            (self._cast_sram(x_sram + r * kc * 2, x_loc[1] + ((m0 + r) * k + k0) * 4, kc, True, False) if x_f32 else self._copy_elems_sram(x_sram + r * kc * 2, x_loc[1] + ((m0 + r) * k + k0) * 2, kc, False))
                    else:
                        tx = self.scr_b if x_f32 else self.scr_a
                        if kc == k:
                            self.emit_dma(dma_load(tx, x_loc[1] + m0 * k * x_eb, mc * k * x_eb, slot=2))
                        else:
                            for r in range(mc):
                                self.emit_dma(dma_load(tx + r * kc * x_eb, x_loc[1] + ((m0 + r) * k + k0) * x_eb, kc * x_eb, slot=2))
                        self.sync_dma(1 << 2)
                        if x_f32:
                            self._cast_sram(self.scr_a, self.scr_b, mc * kc, True, False)
                if ti > 0:
                    self.sync_comp()
                self.sync_dma(1 << cs)
                if ti + 1 < len(sched):
                    load_w(nw, *sched[ti + 1][:4], ns)
                last_k = ki == len(k_tiles) - 1
                fl = (GemmFlag.ACCUMULATE if ki > 0 else 0) | (GemmFlag.OUT_FP32 if (not last_k or out_f32 or not direct_y) else 0)
                self.emit_comp(gemm((y_loc[1] + (m0 * n + n0) * out_eb) if direct_y else self.scr_c, x_sram, cw, mc, nc, kc, fmt_e, int(fl)))
                if last_k and not direct_y:
                    src_out = self.scr_c if out_f32 else self.scr_b
                    if not out_f32:
                        self._cast_sram(self.scr_b, self.scr_c, mc * nc, True, False)
                    if y_loc[0] == "sram":
                        for r in range(mc):
                            self._copy_elems_sram(y_loc[1] + ((m0 + r) * n + n0) * out_eb, src_out + r * nc * out_eb, nc, out_f32)
                    else:
                        self.sync_comp()
                        if nc == n:
                            self.emit_dma(dma_store(src_out, y_loc[1] + m0 * n * out_eb, mc * n * out_eb, slot=2))
                        elif nc * out_eb <= 4095 and mc <= 4095:
                            self.emit_dma(dma_store_2d(src_out, y_loc[1] + (m0 * n + n0) * out_eb, mc, nc * out_eb, n * out_eb, slot=2))
                        else:
                            for r in range(mc):
                                self.emit_dma(dma_store(src_out + r * nc * out_eb, y_loc[1] + ((m0 + r) * n + n0) * out_eb, nc * out_eb, slot=2))
                        self.sync_dma(1 << 2)
            self.sync_all()

    def _lower_gemm(self, nd: IRNode, locs: dict[str, tuple[str, int]]) -> None:
        a_nm, b_nm, out_nm = nd.inputs[0], nd.inputs[1], nd.output
        sa, sb, so, ir_tb = self.qg.tensors[a_nm], self.qg.tensors[b_nm], self.qg.tensors[out_nm], bool(nd.attrs["transpose_b"])
        m, k, n = sa.shape[-2], sa.shape[-1], sb.shape[-2] if ir_tb else sb.shape[-1]
        al, bl, cl = locs[a_nm], locs[b_nm], locs[out_nm]
        af, bf, cf, aeb, beb, ceb = sa.dtype == "fp32", sb.dtype == "fp32", so.dtype == "fp32", sa.elem_bytes, sb.elem_bytes, so.elem_bytes
        batch = so.shape[:-2]

        def b_st(sh: tuple[int, ...], mat: int) -> list[int]:
            st, acc = [], mat
            for d in reversed((1,) * (len(batch) - len(sh)) + sh):
                st.append(0 if d == 1 else acc)
                acc *= d
            return list(reversed(st))

        sa_st, sb_st, sc_st = b_st(sa.shape[:-2], m * k), b_st(sb.shape[:-2], k * n), b_st(batch, m * n)
        direct = al[0] == "sram" and bl[0] == "sram" and cl[0] == "sram" and not af and m <= 65535 and n <= 4095 and k <= 4095
        base_fl = (GemmFlag.TRANSPOSE_B if not ir_tb else 0) | (GemmFlag.SRC1_FP32 if bf else 0)
        for idx in (itertools.product(*(range(d) for d in batch)) if batch else [()]):
            ao, bo, co = sum(i * s for i, s in zip(idx, sa_st)) * aeb, sum(i * s for i, s in zip(idx, sb_st)) * beb, sum(i * s for i, s in zip(idx, sc_st)) * ceb
            if direct:
                self.emit_comp(gemm(cl[1] + co, al[1] + ao, bl[1] + bo, m, n, k, GemmFmt.BF16, int(base_fl | (GemmFlag.OUT_FP32 if cf else 0))))
                continue
            k_t, n_t = min(k, 4095, max(1, self.scr_q // max(aeb, beb, 2))), min(n, 4095, max(1, self.scr_h // 4))
            while (k_t > 1 or n_t > 1) and n_t * k_t * beb > self.scr_q:
                if k_t > 1:
                    k_t = max(1, k_t // 2)
                else:
                    n_t = max(1, n_t // 2)
            m_t = max(1, min(m, 65535, self.scr_q // (k_t * max(aeb, 2)), self.scr_h // (n_t * 4)))
            for m0 in range(0, m, m_t):
                mc = min(m_t, m - m0)
                for n0 in range(0, n, n_t):
                    nc = min(n_t, n - n0)
                    for ki, k0 in enumerate(range(0, k, k_t)):
                        kc = min(k_t, k - k0)
                        for r in range(mc):
                            if af:
                                self._cast_sram(self.scr_a + r * kc * 2, self._to_sram(al, ao + ((m0 + r) * k + k0) * 4, kc * 4, self.scr_b), kc, True, False)
                            else:
                                self._copy_loc(("sram", self.scr_a), r * kc * 2, al, ao + ((m0 + r) * k + k0) * 2, kc * 2, False)
                        if (ir_tb and kc == k) or (not ir_tb and nc == n):
                            self._copy_loc(("sram", self.scr_b), 0, bl, bo + (n0 * k if ir_tb else k0 * n) * beb, nc * kc * beb, bf)
                        else:
                            for r in range(nc if ir_tb else kc):
                                self._copy_loc(("sram", self.scr_b), r * (kc if ir_tb else nc) * beb, bl, bo + (((n0 + r) * k + k0) if ir_tb else ((k0 + r) * n + n0)) * beb, (kc if ir_tb else nc) * beb, bf)
                        self.emit_comp(gemm(self.scr_c, self.scr_a, self.scr_b, mc, nc, kc, GemmFmt.BF16, int(base_fl | GemmFlag.OUT_FP32 | (GemmFlag.ACCUMULATE if ki > 0 else 0))))
                    src_out = self.scr_c if cf else self.scr_b
                    if not cf:
                        self._cast_sram(self.scr_b, self.scr_c, mc * nc, True, False)
                    for r in range(mc):
                        self._copy_loc(cl, co + ((m0 + r) * n + n0) * ceb, ("sram", src_out), r * nc * ceb, nc * ceb, cf)

    def _lower_sfu(self, nd: IRNode, locs: dict[str, tuple[str, int]]) -> None:
        sub, sx, so = _SFU_MAP[nd.attrs["op"]], self.qg.tensors[nd.inputs[0]], self.qg.tensors[nd.output]
        fl = int((VecFlag.SRC0_FP32 if sx.dtype == "fp32" else 0) | (VecFlag.OUT_FP32 if so.dtype == "fp32" else 0))
        self._lower_unary(lambda d, s, r, c: self.emit_comp(sfu(sub, d, s, r, c, fl)), nd.inputs[0], nd.output, locs)

    def _lower_alu(self, nd: IRNode, locs: dict[str, tuple[str, int]]) -> None:
        op_s, sub, out_nm = nd.attrs["op"], _ALU_MAP[nd.attrs["op"]], nd.output
        so = self.qg.tensors[out_nm]
        of, oeb = so.dtype == "fp32", so.elem_bytes
        if len(nd.inputs) == 1:
            sx = self.qg.tensors[nd.inputs[0]]
            fl = int((VecFlag.SRC0_FP32 if sx.dtype == "fp32" else 0) | (VecFlag.OUT_FP32 if of else 0))
            self._lower_unary(lambda d, s, r, c: self.emit_comp(alu(sub, d, s, 0, r, c, Bcast.ELEM, fl)), nd.inputs[0], out_nm, locs)
            return
        x_nm, y_nm = nd.inputs
        sx, sy, xl, yl, ol = self.qg.tensors[x_nm], self.qg.tensors[y_nm], locs[x_nm], locs[y_nm], locs[out_nm]
        xf, yf, xeb, yeb = sx.dtype == "fp32", sy.dtype == "fp32", sx.elem_bytes, sy.elem_bytes
        m_out, m_x, m_y = [], [], []
        for do, dx, dy in zip(so.shape, (1,) * (so.ndim - sx.ndim) + sx.shape, (1,) * (so.ndim - sy.ndim) + sy.shape):
            if do == 1:
                continue
            if m_out and (m_x[-1] > 1, m_y[-1] > 1) == (dx > 1, dy > 1):
                m_out[-1], m_x[-1], m_y[-1] = m_out[-1] * do, m_x[-1] * dx, m_y[-1] * dy
            else:
                m_out.append(do)
                m_x.append(dx)
                m_y.append(dy)
        if not m_out:
            m_out, m_x, m_y = [1], [1], [1]

        def strides(dims: list[int]) -> list[int]:
            st, acc = [], 1
            for d in reversed(dims):
                st.append(0 if d == 1 else acc)
                acc *= d
            return list(reversed(st))

        st_o, st_x, st_y = strides(m_out), strides(m_x), strides(m_y)

        def emit_2d(dl, do, s0l, s0o, s1l, s1o, rows, cols, bc, s0f, s1f) -> None:
            fl = int((VecFlag.SRC0_FP32 if s0f else 0) | (VecFlag.SRC1_FP32 if s1f else 0) | (VecFlag.OUT_FP32 if of else 0))
            eb0, eb1, all_s = (4 if s0f else 2), (4 if s1f else 2), (dl[0] == "sram" and s0l[0] == "sram" and s1l[0] == "sram")
            if all_s and cols <= 4095 and rows <= 65535:
                self.emit_comp(alu(sub, dl[1] + do, s0l[1] + s0o, s1l[1] + s1o, rows, cols, bc, fl))
                return
            mc = min(cols, 4095, max(1, min(self.scr_q // max(eb0, eb1), self.scr_h // oeb)))
            mr = min(rows, 65535, max(1, min(self.scr_q // (mc * max(eb0, eb1)), self.scr_h // (mc * oeb))))
            for r0 in range(0, rows, mr):
                rc = min(mr, rows - r0)
                for c0 in range(0, cols, mc):
                    cc = min(mc, cols - c0)
                    if all_s and cc == cols:
                        s1a = s1l[1] + s1o + (0 if bc in (Bcast.SCALAR, Bcast.COL) else r0 * (1 if bc == Bcast.ROW else cols) * eb1)
                        self.emit_comp(alu(sub, dl[1] + do + r0 * cols * oeb, s0l[1] + s0o + r0 * cols * eb0, s1a, rc, cc, bc, fl))
                        continue
                    for rr in range(rc):
                        self._copy_loc(("sram", self.scr_a), rr * cc * eb0, s0l, s0o + ((r0 + rr) * cols + c0) * eb0, cc * eb0, s0f)
                    if bc == Bcast.ELEM:
                        for rr in range(rc):
                            self._copy_loc(("sram", self.scr_b), rr * cc * eb1, s1l, s1o + ((r0 + rr) * cols + c0) * eb1, cc * eb1, s1f)
                        s1a = self.scr_b
                    else:
                        off1, sz1 = (0, eb1) if bc == Bcast.SCALAR else ((c0 * eb1, cc * eb1) if bc == Bcast.COL else (r0 * eb1, rc * eb1))
                        s1a = self._to_sram(s1l, s1o + off1, sz1, self.scr_b)
                    self.emit_comp(alu(sub, self.scr_c, self.scr_a, s1a, rc, cc, bc, fl))
                    for rr in range(rc):
                        self._copy_loc(dl, do + ((r0 + rr) * cols + c0) * oeb, ("sram", self.scr_c), rr * cc * oeb, cc * oeb, of)

        def sub_swap(do, xo, yo, n) -> None:
            mc = min(n, 4095, max(1, min(self.scr_q // max(yeb, 4), self.scr_h // oeb)))
            nfl, afl = int((VecFlag.SRC0_FP32 if yf else 0) | VecFlag.OUT_FP32), int(VecFlag.SRC0_FP32 | (VecFlag.SRC1_FP32 if xf else 0) | (VecFlag.OUT_FP32 if of else 0))
            xs_a = self._to_sram(xl, xo, xeb, self.scr_b)
            for off in range(0, n, mc):
                cnt = min(mc, n - off)
                self.emit_comp(alu(AluOp.NEG, self.scr_c, self._to_sram(yl, yo + off * yeb, cnt * yeb, self.scr_a), 0, 1, cnt, Bcast.ELEM, nfl))
                dst = ol[1] + do + off * oeb if ol[0] == "sram" else self.scr_a
                self.emit_comp(alu(AluOp.ADD, dst, self.scr_c, xs_a, 1, cnt, Bcast.SCALAR, afl))
                if ol[0] == "dram":
                    self._from_sram(ol, do + off * oeb, cnt * oeb, dst, wide32=of)

        if len(m_out) == 1:
            n = m_out[0]
            if m_x[0] == m_y[0] and xl[0] == "sram" and yl[0] == "sram" and ol[0] == "sram":
                fl = int((VecFlag.SRC0_FP32 if xf else 0) | (VecFlag.SRC1_FP32 if yf else 0) | (VecFlag.OUT_FP32 if of else 0))
                off = 0
                while off < n:
                    rem = n - off
                    c = rem if rem <= 4095 else 4095
                    r = 1 if rem <= 4095 else min(65535, rem // c)
                    self.emit_comp(alu(sub, ol[1] + off * oeb, xl[1] + off * xeb, yl[1] + off * yeb, r, c, Bcast.ELEM, fl))
                    off += r * c
            elif m_x[0] == m_y[0] or m_y[0] == 1:
                emit_2d(ol, 0, xl, 0, yl, 0, 1, n, Bcast.ELEM if m_x[0] == m_y[0] else Bcast.SCALAR, xf, yf)
            elif op_s in _COMMUTATIVE:
                emit_2d(ol, 0, yl, 0, xl, 0, 1, n, Bcast.SCALAR, yf, xf)
            else:
                sub_swap(0, 0, 0, n)
            return

        r_dim, c_dim, rx, cx, ry, cy = m_out[-2], m_out[-1], m_x[-2], m_x[-1], m_y[-2], m_y[-1]
        for idx in (itertools.product(*(range(d) for d in m_out[:-2])) if len(m_out) > 2 else [()]):
            oo, xo, yo = sum(i * s for i, s in zip(idx, st_o[:-2])) * oeb, sum(i * s for i, s in zip(idx, st_x[:-2])) * xeb, sum(i * s for i, s in zip(idx, st_y[:-2])) * yeb
            if rx == r_dim and cx == c_dim:
                bc = Bcast.ELEM if (ry == r_dim and cy == c_dim) else (Bcast.ROW if (ry == r_dim and cy == 1) else (Bcast.COL if (ry == 1 and cy == c_dim) else Bcast.SCALAR))
                emit_2d(ol, oo, xl, xo, yl, yo, r_dim, c_dim, bc, xf, yf)
            elif ry == r_dim and cy == c_dim:
                bc = Bcast.ROW if (rx == r_dim and cx == 1) else (Bcast.COL if (rx == 1 and cx == c_dim) else Bcast.SCALAR)
                if op_s in _COMMUTATIVE:
                    emit_2d(ol, oo, yl, yo, xl, xo, r_dim, c_dim, bc, yf, xf)
                else:
                    for rr in range(r_dim):
                        xr, yr, or_ = xo + (rr * cx if rx == r_dim else 0) * xeb, yo + rr * c_dim * yeb, oo + rr * c_dim * oeb
                        sub_swap(or_, xr, yr, c_dim) if cx == 1 else emit_2d(ol, or_, xl, xr, yl, yr, 1, c_dim, Bcast.ELEM, xf, yf)
            elif rx == r_dim and cx == 1 and ry == 1 and cy == c_dim:
                for rr in range(r_dim):
                    emit_2d(ol, oo + rr * c_dim * oeb, yl, yo, xl, xo + rr * xeb, 1, c_dim, Bcast.SCALAR, yf, xf) if op_s in _COMMUTATIVE else sub_swap(oo + rr * c_dim * oeb, xo + rr * xeb, yo, c_dim)
            else:
                for rr in range(r_dim):
                    emit_2d(ol, oo + rr * c_dim * oeb, xl, xo, yl, yo + rr * yeb, 1, c_dim, Bcast.SCALAR, xf, yf)

    def _lower_reduce(self, nd: IRNode, locs: dict[str, tuple[str, int]]) -> None:
        sub, ax = _RED_MAP[nd.attrs["op"]], nd.attrs["axis"]
        sx, so, xl, yl = self.qg.tensors[nd.inputs[0]], self.qg.tensors[nd.output], locs[nd.inputs[0]], locs[nd.output]
        sf, of, xeb, oeb = sx.dtype == "fp32", so.dtype == "fp32", sx.elem_bytes, so.elem_bytes
        fl = int((VecFlag.SRC0_FP32 if sf else 0) | (VecFlag.OUT_FP32 if of else 0))
        fl_p, fl_f = int((VecFlag.SRC0_FP32 if sf else 0) | VecFlag.OUT_FP32), int(VecFlag.SRC0_FP32 | (VecFlag.OUT_FP32 if of else 0))
        if ax == sx.ndim - 1:
            rows, cols = sx.numel // sx.shape[-1], sx.shape[-1]
            if xl[0] == "sram" and yl[0] == "sram" and cols <= 4095 and rows <= 65535:
                self.emit_comp(reduce(sub, yl[1], xl[1], rows, cols, fl))
                return
            if cols <= 4095 and cols * xeb <= self.scr_q:
                mr = min(rows, 65535, max(1, min(self.scr_q // (cols * xeb), self.scr_h // oeb)))
                for r0 in range(0, rows, mr):
                    rc = min(mr, rows - r0)
                    d = yl[1] + r0 * oeb if yl[0] == "sram" else self.scr_c
                    self.emit_comp(reduce(sub, d, self._to_sram(xl, r0 * cols * xeb, rc * cols * xeb, self.scr_a), rc, cols, fl))
                    if yl[0] == "dram":
                        self._from_sram(yl, r0 * oeb, rc * oeb, d, wide32=of)
                return
            mc = min(cols, 4095, max(1, self.scr_q // xeb))
            for r in range(rows):
                n_ch = (cols + mc - 1) // mc
                for ci in range(n_ch):
                    cc = min(mc, cols - ci * mc)
                    self.emit_comp(reduce(sub, self.scr_c + ci * 4, self._to_sram(xl, (r * cols + ci * mc) * xeb, cc * xeb, self.scr_a), 1, cc, fl_p))
                d = yl[1] + r * oeb if yl[0] == "sram" else self.scr_b
                self.emit_comp(reduce(sub, d, self.scr_c, 1, n_ch, fl_f))
                if yl[0] == "dram":
                    self._from_sram(yl, r * oeb, oeb, d, wide32=of)
            return
        outer, red_d, inner = int(math.prod(sx.shape[:ax])), sx.shape[ax], int(math.prod(sx.shape[ax + 1 :]))
        mc = min(red_d, 4095, max(1, self.scr_q // xeb))
        for o in range(outer):
            for j in range(inner):
                n_ch = (red_d + mc - 1) // mc
                for ci in range(n_ch):
                    kc = min(mc, red_d - ci * mc)
                    for k in range(kc):
                        self._copy_loc(("sram", self.scr_a), k * xeb, xl, ((o * red_d + ci * mc + k) * inner + j) * xeb, xeb, sf)
                    self.emit_comp(reduce(sub, self.scr_c + ci * 4, self.scr_a, 1, kc, fl_p))
                if n_ch == 1:
                    if not of:
                        self._cast_sram(self.scr_b, self.scr_c, 1, True, False)
                    self._copy_loc(yl, (o * inner + j) * oeb, ("sram", self.scr_c if of else self.scr_b), 0, oeb, of)
                else:
                    self.emit_comp(reduce(sub, self.scr_b, self.scr_c, 1, n_ch, fl_f))
                    self._copy_loc(yl, (o * inner + j) * oeb, ("sram", self.scr_b), 0, oeb, of)

    def _lower_gather(self, nd: IRNode, locs: dict[str, tuple[str, int]]) -> None:
        st, si = self.qg.tensors[nd.inputs[0]], self.qg.tensors[nd.inputs[1]]
        row_b = st.shape[1] * st.elem_bytes
        if row_b > 4095:
            raise ValueError(f"gather row_bytes={row_b} exceeds 12-bit DMA_GATHER limit (4095)")
        assert self.plan.gather_bank is not None
        idx_sram, tbl_dram, idx_dram, ol = self.plan.gather_bank * self.bsz, locs[nd.inputs[0]][1], locs[nd.inputs[1]][1], locs[nd.output]
        step = max(1, min(4095, (self.bsz - 64) // 4, self.bsz // row_b if ol[0] == "dram" else 4095))
        for off in range(0, si.numel, step):
            cnt = min(step, si.numel - off)
            self.sync_all()
            self.emit_dma(dma_load(idx_sram, idx_dram + off * 4, cnt * 4, slot=0))
            self.sync_dma(1)
            dst = ol[1] + off * row_b if ol[0] == "sram" else self.scr
            self.emit_dma(dma_gather(dst, tbl_dram, cnt, row_b, idx_sram, slot=0))
            self.sync_dma(1)
            if ol[0] == "dram":
                self.emit_dma(dma_store(dst, ol[1] + off * row_b, cnt * row_b, slot=0))
                self.sync_dma(1)

    def _lower_slice(self, nd: IRNode, locs: dict[str, tuple[str, int]]) -> None:
        sx, so, xl, yl = self.qg.tensors[nd.inputs[0]], self.qg.tensors[nd.output], locs[nd.inputs[0]], locs[nd.output]
        ax, start, step, eb, wide32 = nd.attrs["axis"], nd.attrs["start"], nd.attrs["step"], sx.elem_bytes, sx.elem_bytes == 4
        outer, dim, out_dim, inner = int(math.prod(sx.shape[:ax])), sx.shape[ax], so.shape[ax], int(math.prod(sx.shape[ax + 1 :]))
        if step == 1:
            cb = out_dim * inner * eb
            for o in range(outer):
                self._copy_loc(yl, o * cb, xl, (o * dim + start) * inner * eb, cb, wide32)
        else:
            bb = inner * eb
            for o in range(outer):
                for j in range(out_dim):
                    self._copy_loc(yl, (o * out_dim + j) * bb, xl, (o * dim + start + j * step) * bb, bb, wide32)

    def _lower_permute(self, nd: IRNode, locs: dict[str, tuple[str, int]]) -> None:
        sx, so, dims, xl, yl = self.qg.tensors[nd.inputs[0]], self.qg.tensors[nd.output], nd.attrs["dims"], locs[nd.inputs[0]], locs[nd.output]
        eb, wide32 = sx.elem_bytes, sx.elem_bytes == 4
        if [d for d in dims if sx.shape[d] > 1] == sorted(d for d in dims if sx.shape[d] > 1):
            self._copy_loc(yl, 0, xl, 0, sx.nbytes, wide32)
            return
        in_st, out_st = [1] * sx.ndim, [1] * so.ndim
        for i in range(sx.ndim - 2, -1, -1):
            in_st[i], out_st[i] = in_st[i + 1] * sx.shape[i + 1], out_st[i + 1] * so.shape[i + 1]
        tail = 0
        while tail < sx.ndim and dims[sx.ndim - 1 - tail] == sx.ndim - 1 - tail:
            tail += 1
        blk_b, lr = (int(math.prod(so.shape[so.ndim - tail :])) if tail > 0 else 1) * eb, so.ndim - tail
        l_in, l_out = [in_st[dims[i]] for i in range(lr)], out_st[:lr]
        for coord in itertools.product(*(range(d) for d in so.shape[:lr])):
            self._copy_loc(yl, sum(c * s for c, s in zip(coord, l_out)) * eb, xl, sum(c * s for c, s in zip(coord, l_in)) * eb, blk_b, wide32)

    def _lower_cat(self, nd: IRNode, locs: dict[str, tuple[str, int]]) -> None:
        so, ax, yl = self.qg.tensors[nd.output], nd.attrs["axis"], locs[nd.output]
        eb, wide32, outer, out_dim, inner, ax_off = so.elem_bytes, so.elem_bytes == 4, int(math.prod(so.shape[:ax])), so.shape[ax], int(math.prod(so.shape[ax + 1 :])), 0
        for inp in nd.inputs:
            d_i = self.qg.tensors[inp].shape[ax]
            bb = d_i * inner * eb
            for o in range(outer):
                self._copy_loc(yl, (o * out_dim + ax_off) * inner * eb, locs[inp], o * bb, bb, wide32)
            ax_off += d_i


# --- CompiledGraph & Non-Overlapping Resident Tracking ---

_RESIDENT_MAP: weakref.WeakKeyDictionary[VeltaBackend, weakref.WeakKeyDictionary[CompiledGraph, tuple[int, int]]] = weakref.WeakKeyDictionary()
_KNOWN_SEQ: weakref.WeakKeyDictionary[VeltaBackend, int] = weakref.WeakKeyDictionary()


@dataclass(eq=False)
class CompiledGraph:
    name: str
    cfg: TileConfig
    program: bytes
    insts: list[Inst]
    bank_proof: BankProof
    plan: AllocationPlan
    dram_base: int
    static_end: int
    state_end: int
    dram_used: int
    pos_patches: tuple[tuple[int, int, int, int], ...] = ()
    pos: int = 0

    def stats(self) -> dict[str, Any]:
        return {
            "name": self.name, "insts": len(self.insts), "program_bytes": len(self.program),
            "dram_base": self.dram_base, "dram_used": self.dram_used,
            "static_bytes": self.static_end - self.dram_base, "state_bytes": self.state_end - self.static_end,
            "peak_sram_bytes": self.plan.peak_sram_bytes, "spills": self.plan.num_spills,
            "reloads": self.plan.num_reloads, "spill_bytes": self.plan.spill_bytes,
            "bank_proof_verified": self.bank_proof.verified, "bank_conflicts_static": self.bank_proof.conflicts,
            "overlap_pairs_static": self.bank_proof.overlap_pairs,
        }

    def _is_resident(self, backend: VeltaBackend) -> bool:
        if _KNOWN_SEQ.get(backend) != backend._dram_write_seq:
            _RESIDENT_MAP.pop(backend, None)
            return False
        reg = _RESIDENT_MAP.get(backend)
        return reg is not None and self in reg

    def load_into(self, backend: VeltaBackend, *, force: bool = False) -> bool:
        """Write weights and initial states to backend DRAM. execute() calls this too.

        Raises ValueError if the backend's config differs from the compiled one.
        """
        _check_backend_cfg(self.cfg, backend)
        if not force and self._is_resident(backend):
            return False
        if _KNOWN_SEQ.get(backend) != backend._dram_write_seq:
            _RESIDENT_MAP[backend] = weakref.WeakKeyDictionary()
        reg = _RESIDENT_MAP.setdefault(backend, weakref.WeakKeyDictionary())
        for cg, (lo, hi) in list(reg.items()):
            if cg is not self and not (hi <= self.dram_base or lo >= self.dram_used):
                del reg[cg]
        qg = self.plan.qgraph
        for nm, blob in (*qg.static_blobs.items(), *qg.init_state_blobs.items()):
            backend.write_dram(self.plan.dram_addrs[nm], blob)
        reg[self] = (self.dram_base, self.dram_used)
        _KNOWN_SEQ[backend] = backend._dram_write_seq
        return True

    def read_states(self, backend: VeltaBackend) -> dict[str, np.ndarray]:
        qg = self.plan.qgraph
        return {nm: _unpack_arr(backend.read_dram(self.plan.dram_addrs[nm], qg.tensors[nm].nbytes), qg.tensors[nm].shape, qg.tensors[nm].dtype) for nm in qg.states}

    def write_states(self, backend: VeltaBackend, states: dict[str, np.ndarray]) -> None:
        qg, was_res = self.plan.qgraph, self._is_resident(backend)
        for nm in states:
            if nm not in qg.states:
                raise KeyError(f"Unknown state {nm!r} for graph {self.name!r}")
        for nm, arr in states.items():
            sp = qg.tensors[nm]
            backend.write_dram(self.plan.dram_addrs[nm], _pack_arr(np.asarray(arr).reshape(sp.shape), sp.dtype))
        if was_res:
            _KNOWN_SEQ[backend] = backend._dram_write_seq

    def reset_states(self, backend: VeltaBackend) -> None:
        qg, was_res = self.plan.qgraph, self._is_resident(backend)
        for nm, blob in qg.init_state_blobs.items():
            backend.write_dram(self.plan.dram_addrs[nm], blob)
        if was_res:
            _KNOWN_SEQ[backend] = backend._dram_write_seq
        if self.pos_patches:
            self.set_pos(0)
        else:
            self.pos = 0

    def set_pos(self, pos: int) -> None:
        """Patch dynamic row-write DMA DRAM addresses in-place for decode step `pos` (zero recompile)."""
        if isinstance(pos, bool) or not isinstance(pos, int) or pos < 0:
            raise ValueError(f"pos must be a non-negative int, got {pos!r}")
        if not self.pos_patches or pos == self.pos:
            self.pos = pos
            return
        for _, _, _, max_pos in self.pos_patches:
            if pos >= max_pos:
                raise IndexError(f"pos={pos} out of bounds for max_pos={max_pos} in graph {self.name!r}")
        prog = bytearray(self.program)
        for idx, base_da, step_b, _ in self.pos_patches:
            orig = self.insts[idx]
            patched = dma_store(orig.sram_addr, base_da + pos * step_b, orig.size, slot=orig.slot)
            self.insts[idx] = patched
            prog[idx * 16 : (idx + 1) * 16] = patched.encode()
        self.program = bytes(prog)
        self.pos = pos

    def execute(
        self, backend: VeltaBackend, inputs: dict[str, np.ndarray], *, dram_top: int | None = None, read_outputs: bool = True
    ) -> tuple[dict[str, np.ndarray], ExecResult]:
        qg = self.plan.qgraph
        packed = _pack_inputs(self.name, qg.inputs, qg.tensors, qg.gather_bounds, inputs)
        self.load_into(backend)
        for inp_nm, raw in packed.items():
            backend.write_dram(self.plan.dram_addrs[inp_nm], raw)
        _KNOWN_SEQ[backend] = backend._dram_write_seq
        exec_dram = max(self.dram_used, 0 if dram_top is None else int(dram_top))
        res = backend.execute(self.program, exec_dram)
        if (reg := _RESIDENT_MAP.get(backend)) is not None:
            for cg, (_, hi) in list(reg.items()):
                if hi > exec_dram:
                    del reg[cg]
        _KNOWN_SEQ[backend] = backend._dram_write_seq
        outs = {nm: _unpack_arr(backend.read_dram(self.plan.output_addrs[nm], qg.tensors[nm].nbytes), qg.tensors[nm].shape, qg.tensors[nm].dtype) for nm in qg.outputs} if read_outputs else {}
        return outs, res


def compile_graph(
    graph: IRGraph, cfg: TileConfig = RTL_EXACT_CFG, fmt_overrides: dict[str, str] | None = None, *, dram_base: int = 0
) -> CompiledGraph:
    """Compile an IRGraph: quantize, allocate SRAM (Belady), lower, then run the bank check."""
    qg = pass_quantize(graph, fmt_overrides=fmt_overrides)
    plan = pass_allocate_sram(qg, cfg, dram_base=dram_base)
    low = _Lowerer(plan)
    insts = low.lower()
    proof = verify_zero_bank_conflicts(insts, cfg)
    if not proof.verified:
        raise RuntimeError(f"Static 0-bank-conflict verification failed for {graph.name!r}: {proof.detail}")
    return CompiledGraph(graph.name, cfg, encode_program(insts), insts, proof, plan, plan.dram_base, plan.static_end, plan.state_end, plan.dram_used, tuple(low.pos_patches))
