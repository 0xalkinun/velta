"""The Velta compiler: IRGraph to instructions in three passes, then a bank-conflict check.

Pass 1, pass_quantize: check the graph, drop dead nodes, quantize and pack the weights.
Pass 2, pass_allocate_sram: lay out DRAM and give tensors SRAM space. When SRAM is full, spill the tensor whose next
use is furthest away (Belady's rule).
Pass 3, _Lowerer: emit instructions, tiling work to fit the 12- and 16-bit fields and the scratch bank.
verify_zero_bank_conflicts then checks the program.
"""

from __future__ import annotations

import itertools
import math
import weakref
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from velta.helpers import align
from velta.ir import IRGraph, IRNode, TensorSpec
from velta.isa import (
    ALU_UNARY, AluOp, Bcast, DmaOp, GemmFlag, GemmFmt, Inst, Op, ReduceOp, SfuOp, VecFlag, WaitFlag, alu,
    decode_program, dma_gather, dma_load, dma_load_2d, dma_store, dma_store_2d, encode_program, gemm, gemm_flags, halt,
    reduce, sfu, vec_flags, wait_all, wait_comp, wait_dma,
)
from velta.quant import GROUP_SIZE, pack_array, pack_blocks, quantize, row_bytes, tensor_nbytes, unpack_array
from velta.runtime import ExecResult, VeltaBackend, check_backend_cfg
from velta.sim import RTL_EXACT_CFG, TileConfig

_DIM_MAX = 4095  # 12-bit fields: GEMM N and K, vector cols, 2-D DMA rows and row bytes
_ROWS_MAX = 65535  # 16-bit dim0: GEMM M and vector rows
_COMMUTATIVE = {"add", "mul", "max", "min"}

Loc = tuple[str, int]  # ("sram" or "dram", byte address)
_Operand = tuple[Loc, int, bool]  # (location, byte offset, holds fp32)


def _is_linear_weight(nd: IRNode, k: int) -> bool:
    """Whether input k of `nd` is a linear's weight, which DMA streams from DRAM."""
    return nd.op == "linear" and k == 1


def live_tensors(graph: IRGraph) -> set[str]:
    """Names that the graph's outputs and state writes depend on."""
    live = set(graph.outputs) | set(graph.state_updates.values())
    live |= {src for _, src, _, _ in graph.state_row_writes}
    for nd in reversed(graph.nodes):
        if nd.output in live:
            live.update(nd.inputs)
    return live


def linear_fmt(node: IRNode, weight: TensorSpec, overrides: dict[str, str]) -> str:
    """The weight format a linear asks for: an override for its output, then one for its
    weight, then the node's fmt, then the weight's fmt, then bf16."""
    override = overrides.get(node.output) or overrides.get(node.inputs[1])
    return override or node.attrs.get("fmt") or weight.fmt or "bf16"


def gather_bounds(graph: IRGraph, nodes: Sequence[IRNode]) -> list[tuple[str, int]]:
    """(input, table rows) for each u32 graph input that feeds the indices of a gather.

    execute() checks these inputs against the table size before running the program.
    """
    # u32 tensor -> the u32 inputs, consts, and states it was reshaped, sliced, or cut from.
    sources = {
        nm: {nm}
        for nm, sp in graph.tensors.items()
        if sp.dtype == "u32" and sp.role in ("input", "const", "state")
    }
    bounds: list[tuple[str, int]] = []
    for nd in nodes:
        if nd.op in ("view", "slice", "permute", "cat") and graph.tensors[nd.output].dtype == "u32":
            sources[nd.output] = set().union(*(sources.get(i, set()) for i in nd.inputs))
        if nd.op != "gather":
            continue
        table, idx = nd.inputs
        n_rows = graph.tensors[table].shape[0]
        for src in sorted(sources.get(idx, {idx})):
            if src in graph.inputs and (src, n_rows) not in bounds:
                bounds.append((src, n_rows))
    return bounds


def _is_float_or_bool(arr: np.ndarray) -> bool:
    return np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.bool_)


def pack_inputs(
    graph_name: str, names: Sequence[str], specs: dict[str, TensorSpec],
    bounds: Sequence[tuple[str, int]], inputs: dict[str, np.ndarray],
) -> dict[str, bytes]:
    """Check each input's presence, shape, and gather bounds, then pack it for DRAM."""
    for nm in names:
        if nm not in inputs:
            raise KeyError(f"Missing required input {nm!r} for graph {graph_name!r}")
        want = specs[nm].shape
        got = tuple(np.asarray(inputs[nm]).shape)
        if got != want:
            raise ValueError(f"Input {nm!r} shape mismatch: expected {want}, got {got}")
    for idx_nm, n_rows in bounds:
        arr = np.asarray(inputs[idx_nm])
        if _is_float_or_bool(arr):
            raise TypeError(f"Gather index {idx_nm!r} must be integer, got {arr.dtype}")
        if arr.size and (int(arr.min()) < 0 or int(arr.max()) >= n_rows):
            raise IndexError(f"Gather index {idx_nm!r} OOB [0, {n_rows}): min={arr.min()}, max={arr.max()}")
    packed: dict[str, bytes] = {}
    for nm in names:
        spec = specs[nm]
        arr = np.asarray(inputs[nm])
        if spec.dtype == "u32" and (_is_float_or_bool(arr) or (arr.size and int(arr.min()) < 0)):
            raise ValueError(f"u32 input {nm!r} must be non-negative integers")
        packed[nm] = pack_array(arr, spec.dtype)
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


def _dma_sram_ranges(inst: Inst) -> list[tuple[int, int]]:
    sub = DmaOp(inst.subop)
    if sub in (DmaOp.LOAD_1D, DmaOp.STORE_1D):
        return [(inst.sram_addr, inst.size)] if inst.size > 0 else []
    rows = (inst.size >> 12) & 0xFFF
    nbytes = rows * (inst.size & 0xFFF)
    if nbytes == 0:
        return []
    if sub == DmaOp.GATHER:
        # The gather's index list sits in SRAM at `stride`, 4 bytes per row.
        return [(inst.sram_addr, nbytes), (inst.stride, rows * 4)]
    return [(inst.sram_addr, nbytes)]


def _gemm_sram_ranges(inst: Inst) -> list[tuple[int, int]]:
    m, n, k = inst.dim0, inst.dim1, inst.dim2
    fmt = GemmFmt(inst.subop)
    if fmt == GemmFmt.BF16:
        w_bytes = n * k * (4 if inst.flags & GemmFlag.SRC1_FP32 else 2)
    else:
        w_bytes = tensor_nbytes((n, k), fmt.name.lower())
    out_fp32 = inst.flags & (GemmFlag.OUT_FP32 | GemmFlag.ACCUMULATE)
    out_bytes = m * n * (4 if out_fp32 else 2)
    return [(inst.src0, m * k * 2), (inst.src1, w_bytes), (inst.dst, out_bytes)]


def _vec_sram_ranges(inst: Inst) -> list[tuple[int, int]]:
    rows, cols = inst.dim0, inst.dim1
    src0_bytes = 4 if inst.flags & VecFlag.SRC0_FP32 else 2
    out_bytes = 4 if inst.flags & VecFlag.OUT_FP32 else 2
    out_count = rows if inst.op == Op.REDUCE else rows * cols
    ranges = [(inst.src0, rows * cols * src0_bytes), (inst.dst, out_count * out_bytes)]
    if inst.op == Op.ALU and AluOp(inst.subop) not in ALU_UNARY:
        bcast = Bcast(inst.dim2)
        counts = {Bcast.ELEM: rows * cols, Bcast.SCALAR: 1, Bcast.ROW: rows, Bcast.COL: cols}
        src1_bytes = 4 if inst.flags & VecFlag.SRC1_FP32 else 2
        ranges.append((inst.src1, counts[bcast] * src1_bytes))
    return ranges


def _inst_sram_ranges(inst: Inst) -> tuple[str, list[tuple[int, int]]]:
    """The engine an instruction uses ("DMA", "COMP", or "CTRL") and the SRAM it touches."""
    if inst.op == Op.DMA:
        return "DMA", _dma_sram_ranges(inst)
    if inst.op == Op.GEMM:
        return "COMP", _gemm_sram_ranges(inst)
    if inst.op in (Op.ALU, Op.SFU, Op.REDUCE):
        return "COMP", _vec_sram_ranges(inst)
    return "CTRL", []


def _bank_mask(ranges: list[tuple[int, int]], cfg: TileConfig) -> tuple[int, bool]:
    """A bit mask of the SRAM banks that `ranges` touch, and whether all of them fit."""
    sram_bytes = cfg.sram_kb * 1024
    bank_bytes = cfg.sram_bank_bytes
    mask = 0
    in_bounds = True
    for addr, size in ranges:
        if size <= 0:
            continue
        if addr < 0 or addr + size > sram_bytes:
            in_bounds = False
            continue
        first = addr // bank_bytes
        last = min(cfg.sram_banks - 1, (addr + size - 1) // bank_bytes)
        mask |= ((1 << (last - first + 1)) - 1) << first
    return mask, in_bounds


def verify_zero_bank_conflicts(program: Sequence[Inst] | bytes, cfg: TileConfig = RTL_EXACT_CFG) -> BankProof:
    """Check a program statically for SRAM bank conflicts, OOB accesses, and a missing HALT.

    A conflict is a DMA and a compute instruction that may use the same SRAM bank between WAITs. Two DMAs are not
    checked against each other, and LOOP bodies are walked at most twice.
    """
    insts = decode_program(program) if isinstance(program, (bytes, bytearray, memoryview)) else list(program)
    if not insts:
        return BankProof(False, 0, 0, 0, 0, "Empty program (missing HALT)")
    sram_bytes = cfg.sram_kb * 1024
    dma_banks = [0, 0, 0, 0]  # per DMA slot: banks a transfer may still be using
    comp_banks = 0  # banks that compute may still be using
    conflicts = oob = overlap = 0
    first_err = ""
    loop_left: dict[int, int] = {}  # LOOP pc -> passes left
    max_steps = max(1000, len(insts) * 20)
    pc = steps = 0
    halted = False
    while 0 <= pc < len(insts) and steps < max_steps:
        steps += 1
        inst = insts[pc]
        if inst.op == Op.HALT:
            halted = True
            break
        if inst.op == Op.LOOP:
            if not (0 <= inst.dst <= pc) or inst.dim0 < 1:
                detail = f"Invalid LOOP at pc={pc}: target={inst.dst}, count={inst.dim0}"
                return BankProof(False, conflicts, oob, len(insts), overlap, detail)
            left = loop_left.get(pc, min(inst.dim0, 2)) - 1
            if left > 0:
                if pc not in loop_left and len(loop_left) >= 4:
                    detail = f"LOOP nesting depth exceeds hardware limit of 4 at pc={pc}"
                    return BankProof(False, conflicts, oob, len(insts), overlap, detail)
                loop_left[pc] = left
                pc = inst.dst
            else:
                loop_left.pop(pc, None)
                pc += 1
            continue
        if inst.op == Op.WAIT:
            if inst.flags & WaitFlag.WAIT_DMA:
                slots = inst.slot or 0xF
                dma_banks = [0 if slots & (1 << s) else dma_banks[s] for s in range(4)]
            if inst.flags & WaitFlag.WAIT_COMP:
                comp_banks = 0
            pc += 1
            continue
        engine, ranges = _inst_sram_ranges(inst)
        banks, in_bounds = _bank_mask(ranges, cfg)
        if not in_bounds:
            oob += 1
            msg = f"SRAM OOB at pc={pc} ({inst.op.name}): {ranges} / {sram_bytes}"
            first_err = first_err or msg
        if engine == "DMA":
            if banks & comp_banks:
                conflicts += 1
                msg = f"DMA/COMP conflict pc={pc}: dma=0x{banks:x} comp=0x{comp_banks:x}"
                first_err = first_err or msg
            elif banks and comp_banks:
                overlap += 1
            dma_banks[inst.slot] |= banks
        elif engine == "COMP":
            all_dma = dma_banks[0] | dma_banks[1] | dma_banks[2] | dma_banks[3]
            if banks & all_dma:
                conflicts += 1
                msg = f"COMP/DMA conflict pc={pc}: comp=0x{banks:x} dma=0x{all_dma:x}"
                first_err = first_err or msg
            elif banks and all_dma:
                overlap += 1
            comp_banks |= banks
        pc += 1
    if not halted and not first_err:
        if steps >= max_steps:
            first_err = f"Verifier step limit ({max_steps}) reached without HALT"
        else:
            first_err = "Program terminated without HALT"
    ok = halted and conflicts == 0 and oob == 0
    detail = "0 bank conflicts verified" if ok else first_err
    return BankProof(ok, conflicts, oob, len(insts), overlap, detail)


# --- Pass 1: validate, prune dead nodes, quantize ---


@dataclass
class QuantizedGraph:
    """Pass 1 output: the live nodes, with every linear weight quantized and packed."""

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


def _check_graph(graph: IRGraph) -> None:
    """Raise ValueError if a node, output, or state write names an undefined tensor."""
    defined = set(graph.inputs) | set(graph.weights) | set(graph.consts) | set(graph.states)
    for nd in graph.nodes:
        if any(inp not in defined for inp in nd.inputs):
            raise ValueError(f"Node {nd.output!r} ({nd.op}) references undefined input")
        defined.add(nd.output)
    bad_output = any(nm not in defined for nm in graph.outputs)
    bad_update = any(st not in graph.states or src not in defined for st, src in graph.state_updates.items())
    bad_row_write = any(
        st not in graph.states or src not in defined or st in graph.state_updates
        for st, src, _, _ in graph.state_row_writes
    )
    if bad_output or bad_update or bad_row_write:
        raise ValueError("Invalid graph outputs, state_updates, or state_row_writes")


def _live_nodes(graph: IRGraph, live: set[str]) -> tuple[list[IRNode], list[tuple[str, str, int, int]]]:
    """The live nodes in order, and the state row writes with their position remapped.

    write_state_row records how many nodes existed when it was called. That becomes the
    index, among the live nodes, of the last non-view node made before the call, or -1.
    """
    nodes: list[IRNode] = []
    last_compute: list[int] = []  # per graph node: the last live non-view node before it
    last = -1
    for nd in graph.nodes:
        last_compute.append(last)
        if nd.output in live:
            if nd.op != "view":
                last = len(nodes)
            nodes.append(nd)
    last_compute.append(last)
    row_writes = []
    for state, src, axis, n_before in graph.state_row_writes:
        i = min(max(n_before, 0), len(graph.nodes))
        row_writes.append((state, src, axis, last_compute[i]))
    return nodes, row_writes


def pass_quantize(graph: IRGraph, fmt_overrides: dict[str, str] | None = None) -> QuantizedGraph:
    """Pass 1: validate the graph, prune dead nodes, and quantize and pack the weights.

    A weight gets one packed copy per format its linears use. The first copy keeps the
    weight's name unless another op reads the weight directly.
    """
    _check_graph(graph)
    live = live_tensors(graph)
    nodes, row_writes = _live_nodes(graph, live)
    overrides = dict(fmt_overrides or {})
    tensors = dict(graph.tensors)
    read_directly = {inp for nd in nodes for k, inp in enumerate(nd.inputs) if not _is_linear_weight(nd, k)}
    alias_of = {nm: nm for nm in tensors}
    static_blobs: dict[str, bytes] = {}
    linear_fmts: dict[str, str] = {}
    streamed: set[str] = set()
    gather_tables: set[str] = set()
    packed_names: dict[tuple[str, str], str] = {}  # (weight, fmt) -> name of the packed copy
    new_nodes: list[IRNode] = []
    for nd in nodes:
        if nd.op == "view":
            alias_of[nd.output] = alias_of[nd.inputs[0]]
        if nd.op == "linear":
            x, w = nd.inputs
            if w not in graph.weights:
                raise ValueError(f"linear weight {w!r} must be static")
            spec = tensors[w]
            fmt = linear_fmt(nd, spec, overrides)
            if fmt in ("mx4", "mx8") and spec.shape[1] % GROUP_SIZE != 0:
                fmt = "bf16"
            if (w, fmt) not in packed_names:
                reuse = w not in streamed and w not in read_directly
                name = w if reuse else f"{w}__q_{fmt}_{len(packed_names)}"
                tensors[name] = TensorSpec(name, spec.shape, dtype="bf16", role="weight", fmt=fmt)
                packed_names[(w, fmt)] = name
            wq = packed_names[(w, fmt)]
            streamed.add(wq)
            linear_fmts[nd.output] = fmt
            if wq not in static_blobs:
                static_blobs[wq] = pack_blocks(quantize(graph.weights[w], fmt))
            new_nodes.append(IRNode("linear", (x, wq), nd.output, {"fmt": fmt}))
            continue
        if nd.op == "gather":
            table, idx = nd.inputs
            gather_tables.add(table)
            n_rows = tensors[table].shape[0]
            const_idx = graph.consts.get(alias_of.get(idx, idx))
            if const_idx is not None and const_idx.size:
                if int(const_idx.min()) < 0 or int(const_idx.max()) >= n_rows:
                    raise IndexError(f"Constant gather indices {idx!r} OOB for table {table!r} (V={n_rows})")
        new_nodes.append(nd)

    for w, arr in graph.weights.items():
        if w in live and (w not in streamed or w in read_directly):
            static_blobs[w] = pack_array(arr, tensors[w].dtype)
    for c, arr in graph.consts.items():
        if c in live:
            static_blobs[c] = pack_array(arr, tensors[c].dtype)
    init_state_blobs = {s: pack_array(arr, tensors[s].dtype) for s, arr in graph.states.items()}
    return QuantizedGraph(
        name=graph.name, tensors=tensors, nodes=new_nodes, inputs=list(graph.inputs), outputs=list(graph.outputs),
        states=list(graph.states), state_updates=dict(graph.state_updates), state_row_writes=row_writes,
        static_blobs=static_blobs, init_state_blobs=init_state_blobs, linear_fmts=linear_fmts,
        streamed_weights=streamed, gather_tables=gather_tables, gather_bounds=gather_bounds(graph, nodes),
    )


# --- Pass 2: DRAM layout and SRAM allocation with Belady spilling ---


@dataclass(frozen=True, slots=True)
class MemOp:
    """A data move that pass 2 schedules before or after a node.

    kind is "load" or "store" (between SRAM and DRAM), "dram_copy" (DRAM to DRAM), or
    "store_row" / "dram_copy_row": write one row of a state at the position that
    CompiledGraph.set_pos picks. A row write repeats `outer` times, `outer_stride` apart.
    """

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
    """Pass 2 output: DRAM addresses, and per node the moves and operand locations."""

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
    node_locs: list[dict[str, Loc]]
    post_ops: list[MemOp]
    weight_banks: tuple[int, ...]
    gather_bank: int | None
    scratch_bank: int
    num_spills: int
    num_reloads: int
    spill_bytes: int
    peak_sram_bytes: int


class _FreePool:
    """First-fit allocator over free SRAM byte ranges, in 64-byte units."""

    def __init__(self, segments: list[tuple[int, int]]) -> None:
        self.free = sorted(segments)
        self.used = 0
        self.peak = 0

    def alloc(self, size: int) -> int | None:
        need = align(max(size, 64))
        for i, (lo, hi) in enumerate(self.free):
            if hi - lo < need:
                continue
            if hi - lo == need:
                self.free.pop(i)
            else:
                self.free[i] = (lo + need, hi)
            self.used += need
            self.peak = max(self.peak, self.used)
            return lo
        return None

    def release(self, addr: int, size: int) -> None:
        need = align(max(size, 64))
        lo, hi = addr, addr + need
        self.used -= need
        idx = next((i for i, (a, _) in enumerate(self.free) if a >= lo), len(self.free))
        self.free.insert(idx, (lo, hi))
        # Merge with the free ranges on either side.
        if idx > 0 and self.free[idx - 1][1] == lo:
            self.free[idx - 1] = (self.free[idx - 1][0], hi)
            self.free.pop(idx)
            idx -= 1
        if idx + 1 < len(self.free) and self.free[idx][1] == self.free[idx + 1][0]:
            self.free[idx] = (self.free[idx][0], self.free[idx + 1][1])
            self.free.pop(idx + 1)


def _partition_banks(
    qgraph: QuantizedGraph, cfg: TileConfig
) -> tuple[tuple[int, ...], int | None, int, list[tuple[int, int]]]:
    """Split the SRAM banks into weight ping-pong (4, 5), gather indices (3), scratch, and
    activations. Returns those, with the activations as merged byte ranges."""
    weight_banks: tuple[int, ...] = (4, 5) if qgraph.streamed_weights else ()
    gather_bank = 3 if qgraph.gather_tables else None
    free = [b for b in range(cfg.sram_banks) if b not in weight_banks and b != gather_bank]
    if len(free) < 2:
        raise RuntimeError(f"Need >= 2 free SRAM banks, got {free}")
    bank_bytes = cfg.sram_bank_bytes
    act_ranges: list[tuple[int, int]] = []
    for b in sorted(free[:-1]):
        lo, hi = b * bank_bytes, (b + 1) * bank_bytes
        if act_ranges and act_ranges[-1][1] == lo:
            act_ranges[-1] = (act_ranges[-1][0], hi)
        else:
            act_ranges.append((lo, hi))
    return weight_banks, gather_bank, free[-1], act_ranges


def _use_steps(
    qgraph: QuantizedGraph, alias_of: dict[str, str]
) -> tuple[dict[str, list[int]], dict[int, list[tuple[str, str, int]]]]:
    """When each tensor is read, and which state row writes run after which node.

    uses[root] lists node indices in the order found, not sorted. len(nodes) means read
    after the last node, by an output or a state update. A row write runs after the
    later of its source's node and its place in the graph (-1: before the first node).
    """
    n_nodes = len(qgraph.nodes)
    uses: dict[str, list[int]] = {}
    defined_at: dict[str, int] = {}
    for i, nd in enumerate(qgraph.nodes):
        if nd.op == "view":
            continue
        defined_at[nd.output] = i
        for k, inp in enumerate(nd.inputs):
            if not _is_linear_weight(nd, k):
                uses.setdefault(alias_of[inp], []).append(i)
    row_triggers: dict[int, list[tuple[str, str, int]]] = {}
    for state, src, axis, after in qgraph.state_row_writes:
        root = alias_of[src]
        trigger = max(defined_at.get(root, -1), after)
        row_triggers.setdefault(trigger, []).append((state, root, axis))
        uses.setdefault(root, []).append(max(trigger, 0))
    for nm in (*qgraph.outputs, *qgraph.state_updates.values()):
        uses.setdefault(alias_of[nm], []).append(n_nodes)
    return uses, row_triggers


class _Allocator:
    """Pass 2 bookkeeping: a DRAM bump allocator, and which tensors are in SRAM.

    Views share their source's storage, so everything is tracked by root name.
    """

    def __init__(self, qgraph: QuantizedGraph, act_ranges: list[tuple[int, int]], dram_base: int):
        self.qg = qgraph
        self.alias_of = {nm: nm for nm in qgraph.tensors}
        for nd in qgraph.nodes:
            if nd.op == "view":
                self.alias_of[nd.output] = self.alias_of[nd.inputs[0]]
        self.dram_addrs: dict[str, int] = {}
        self.dram_end = dram_base
        self.pool = _FreePool(act_ranges)
        # Bigger tensors never enter SRAM; compute reaches them through the scratch bank.
        self.max_resident = max(hi - lo for lo, hi in act_ranges) // 2
        self.resident: dict[str, tuple[int, int, bool]] = {}  # root -> (addr, size, dirty)
        self.uses, self.row_triggers = _use_steps(qgraph, self.alias_of)
        self.num_spills = 0
        self.num_reloads = 0
        self.spill_bytes = 0

    def alloc_dram(self, nbytes: int) -> int:
        addr = self.dram_end
        self.dram_end += align(max(nbytes, 64))
        return addr

    def dram_addr(self, root: str) -> int:
        """The DRAM home of `root`, allocated on first request."""
        if root not in self.dram_addrs:
            self.dram_addrs[root] = self.alloc_dram(self.qg.tensors[root].nbytes)
        return self.dram_addrs[root]

    def next_use(self, root: str, step: int) -> int:
        """The first recorded use of `root` at or after `step`, or a step past the end."""
        return next((u for u in self.uses.get(root, ()) if u >= step), len(self.qg.nodes) + 10)

    def free(self, root: str) -> None:
        addr, size, _ = self.resident.pop(root)
        self.pool.release(addr, size)

    def clean(self, root: str, dram_addr: int, ops: list[MemOp]) -> None:
        """If `root` is in SRAM with changes DRAM lacks, store it to `dram_addr`."""
        if root in self.resident and self.resident[root][2]:
            addr, size, _ = self.resident[root]
            ops.append(MemOp("store", root, addr, dram_addr, size))
            self.resident[root] = (addr, size, False)

    def alloc_sram(self, size: int, step: int, pinned: set[str], ops: list[MemOp]) -> int | None:
        """Find `size` bytes of SRAM, evicting the tensors whose next use is furthest away.

        An evicted tensor that is dirty and still needed is stored to DRAM first. Returns
        None if evicting every tensor not in `pinned` still leaves too little room.
        """
        while (addr := self.pool.alloc(size)) is None:
            candidates = [r for r in self.resident if r not in pinned]
            if not candidates:
                return None
            victim = max(candidates, key=lambda r: self.next_use(r, step))
            v_addr, v_size, v_dirty = self.resident.pop(victim)
            if v_dirty and self.next_use(victim, step) <= len(self.qg.nodes):
                ops.append(MemOp("store", victim, v_addr, self.dram_addr(victim), v_size))
                self.num_spills += 1
                self.spill_bytes += v_size
            self.pool.release(v_addr, v_size)
        return addr

    def place_node(self, i: int, nd: IRNode, pre: list[MemOp]) -> dict[str, Loc]:
        """Choose SRAM or DRAM for the inputs and output of node i. Moves go into `pre`."""
        for root in [r for r in self.resident if self.next_use(r, i) > len(self.qg.nodes)]:
            self.free(root)
        locs: dict[str, Loc] = {}
        pinned: set[str] = set()
        for k, inp in enumerate(nd.inputs):
            root = self.alias_of[inp]
            size = self.qg.tensors[root].nbytes
            state_slice = nd.op == "slice" and root in self.qg.init_state_blobs and root not in self.resident
            if _is_linear_weight(nd, k) or nd.op == "gather" or state_slice:
                # DMA reads these from DRAM, so DRAM must hold the latest values. A slice of a state that is not in
                # SRAM loads only its part, as when attention reads the live part of a KV cache.
                addr = self.dram_addr(root)
                self.clean(root, addr, pre)
                locs[inp] = ("dram", addr)
                continue
            pinned.add(root)
            if root in self.resident:
                locs[inp] = ("sram", self.resident[root][0])
                continue
            addr = self.alloc_sram(size, i, pinned, pre) if size <= self.max_resident else None
            if addr is None:
                locs[inp] = ("dram", self.dram_addr(root))
                continue
            pre.append(MemOp("load", root, addr, self.dram_addr(root), size))
            self.resident[root] = (addr, size, False)
            qg = self.qg
            from_home = root in qg.inputs or root in qg.static_blobs or root in qg.init_state_blobs
            if not from_home:
                self.num_reloads += 1  # it was spilled earlier
            locs[inp] = ("sram", addr)
        out = nd.output
        size = self.qg.tensors[out].nbytes
        addr = self.alloc_sram(size, i, pinned, pre) if size <= self.max_resident else None
        if addr is None:
            locs[out] = ("dram", self.dram_addr(out))
        else:
            self.resident[out] = (addr, size, True)
            locs[out] = ("sram", addr)
        return locs

    def row_writes(self, trigger: int, ops: list[MemOp]) -> None:
        """Add the state row writes that run after node `trigger` (-1: before any node)."""
        for state, src_root, axis in self.row_triggers.get(trigger, ()):
            spec = self.qg.tensors[state]
            outer = int(math.prod(spec.shape[:axis]))
            dim = spec.shape[axis]
            row_size = int(math.prod(spec.shape[axis + 1 :])) * spec.elem_bytes
            state_addr = self.dram_addrs[state]
            if state in self.resident:
                self.free(state)
            if src_root in self.resident:
                kind, sram_addr, src_dram = "store_row", self.resident[src_root][0], 0
            else:
                kind, sram_addr, src_dram = "dram_copy_row", 0, self.dram_addr(src_root)
            ops.append(MemOp(
                kind, state, sram_addr, state_addr, row_size, src_dram,
                outer=outer, outer_stride=dim * row_size, max_pos=dim,
            ))

    def final_ops(self) -> tuple[list[MemOp], dict[str, int]]:
        """Moves after the last node: outputs to DRAM, then state updates to their homes.

        Returns the moves and each output's DRAM address.
        """
        qg = self.qg
        ops: list[MemOp] = []
        output_addrs: dict[str, int] = {}
        updated = set(qg.state_updates)
        for out in qg.outputs:
            root = self.alias_of[out]
            size = qg.tensors[root].nbytes
            if root not in updated:
                addr = self.dram_addr(root)
                output_addrs[out] = addr
                self.clean(root, addr, ops)
                continue
            # The output is a state that gets overwritten below, so copy it out first.
            addr = self.alloc_dram(size)
            output_addrs[out] = addr
            if root in self.resident:
                ops.append(MemOp("store", out, self.resident[root][0], addr, size))
            else:
                ops.append(MemOp("dram_copy", out, 0, addr, size, self.dram_addrs[root]))
        # Copy DRAM-only update sources aside first, so that writing one state cannot
        # clobber the source of another (for example two states that swap).
        staged: dict[str, int] = {}
        for state, src in qg.state_updates.items():
            root = self.alias_of[src]
            if root not in updated or root in self.resident or root in staged:
                continue
            if self.dram_addrs.get(root) != self.dram_addrs[state]:
                size = qg.tensors[root].nbytes
                tmp = self.alloc_dram(size)
                ops.append(MemOp("dram_copy", root, 0, tmp, size, self.dram_addrs[root]))
                staged[root] = tmp
        for state, src in qg.state_updates.items():
            root = self.alias_of[src]
            state_addr = self.dram_addrs[state]
            size = qg.tensors[state].nbytes
            if root in self.resident:
                ops.append(MemOp("store", state, self.resident[root][0], state_addr, size))
                continue
            src_addr = staged.get(root, self.dram_addrs[root])
            if src_addr != state_addr:
                ops.append(MemOp("dram_copy", state, 0, state_addr, size, src_addr))
        return ops, output_addrs


def pass_allocate_sram(qgraph: QuantizedGraph, cfg: TileConfig, *, dram_base: int = 0) -> AllocationPlan:
    """Pass 2: partition the banks, lay out DRAM, and place tensors in SRAM.

    DRAM holds weights and consts, then states, then inputs, then other tensors as they first need a DRAM home.
    """
    if dram_base < 0 or dram_base % 64 != 0:
        raise ValueError(f"dram_base must be non-negative 64B-aligned, got {dram_base}")
    weight_banks, gather_bank, scratch_bank, act_ranges = _partition_banks(qgraph, cfg)
    al = _Allocator(qgraph, act_ranges, dram_base)
    for nm, blob in qgraph.static_blobs.items():
        al.dram_addrs[nm] = al.alloc_dram(len(blob))
    static_end = al.dram_end
    for nm, blob in qgraph.init_state_blobs.items():
        al.dram_addrs[nm] = al.alloc_dram(len(blob))
    state_end = al.dram_end
    for nm in qgraph.inputs:
        al.dram_addrs[nm] = al.alloc_dram(qgraph.tensors[nm].nbytes)

    n_nodes = len(qgraph.nodes)
    init_ops: list[MemOp] = []
    node_pre: list[list[MemOp]] = [[] for _ in range(n_nodes)]
    node_post: list[list[MemOp]] = [[] for _ in range(n_nodes)]
    node_locs: list[dict[str, Loc]] = [{} for _ in range(n_nodes)]
    al.row_writes(-1, init_ops)
    for i, nd in enumerate(qgraph.nodes):
        if nd.op != "view":
            node_locs[i] = al.place_node(i, nd, node_pre[i])
            al.row_writes(i, node_post[i])
    post_ops, output_addrs = al.final_ops()
    return AllocationPlan(
        qgraph=qgraph, cfg=cfg, dram_base=dram_base, static_end=static_end, state_end=state_end, dram_used=al.dram_end,
        dram_addrs=al.dram_addrs, output_addrs=output_addrs, alias_of=al.alias_of, init_ops=init_ops, node_pre=node_pre,
        node_post=node_post, node_locs=node_locs, post_ops=post_ops, weight_banks=weight_banks, gather_bank=gather_bank,
        scratch_bank=scratch_bank, num_spills=al.num_spills, num_reloads=al.num_reloads, spill_bytes=al.spill_bytes,
        peak_sram_bytes=al.pool.peak,
    )


# --- Pass 3: lowering to instructions ---


def _flat_chunks(n: int) -> Iterator[tuple[int, int, int]]:
    """Split n contiguous elements into (offset, rows, cols) pieces for vector instructions."""
    off = 0
    while off < n:
        left = n - off
        if left <= _DIM_MAX:
            rows, cols = 1, left
        else:
            rows, cols = min(_ROWS_MAX, left // _DIM_MAX), _DIM_MAX
        yield off, rows, cols
        off += rows * cols


def _tiles(total: int, tile: int) -> list[tuple[int, int]]:
    """(start, size) pairs that cover range(total) in steps of `tile`."""
    return [(start, min(tile, total - start)) for start in range(0, total, tile)]


def _dot(index: Sequence[int], strides: Sequence[int]) -> int:
    return sum(i * s for i, s in zip(index, strides))


def _bcast_strides(dims: Sequence[int], unit: int = 1) -> list[int]:
    """Row-major strides of `dims` in units of `unit` elements, 0 for size-1 dims."""
    strides = []
    acc = unit
    for d in reversed(dims):
        strides.append(0 if d == 1 else acc)
        acc *= d
    return strides[::-1]


def _merge_broadcast_dims(
    out_shape: tuple[int, ...], x_shape: tuple[int, ...], y_shape: tuple[int, ...]
) -> tuple[list[int], list[int], list[int]]:
    """Drop size-1 output dims and merge neighbors that broadcast the same way.

    Returns equal-length dims for out, x, and y. Each x or y dim equals the out dim or 1.
    """
    ndim = len(out_shape)
    x_pad = (1,) * (ndim - len(x_shape)) + x_shape
    y_pad = (1,) * (ndim - len(y_shape)) + y_shape
    m_out: list[int] = []
    m_x: list[int] = []
    m_y: list[int] = []
    for do, dx, dy in zip(out_shape, x_pad, y_pad):
        if do == 1:
            continue
        if m_out and (m_x[-1] > 1, m_y[-1] > 1) == (dx > 1, dy > 1):
            m_out[-1] *= do
            m_x[-1] *= dx
            m_y[-1] *= dy
        else:
            m_out.append(do)
            m_x.append(dx)
            m_y.append(dy)
    if not m_out:
        return [1], [1], [1]
    return m_out, m_x, m_y


def _bcast_of(rows: int, cols: int, out_rows: int, out_cols: int) -> Bcast:
    """How a [rows, cols] operand broadcasts over [out_rows, out_cols]."""
    if rows == out_rows and cols == out_cols:
        return Bcast.ELEM
    if rows == out_rows and cols == 1:
        return Bcast.ROW
    if rows == 1 and cols == out_cols:
        return Bcast.COL
    return Bcast.SCALAR


@dataclass
class _LinearTiles:
    """How pass 3 tiles a linear y[m, n] = x[m, k] @ w[n, k].T.

    A weight tile must fit one bank and the 12-bit fields. Direct x or y means the GEMM uses it in place in SRAM,
    without the scratch bank.
    """

    x: TensorSpec
    y: TensorSpec
    x_loc: Loc
    y_loc: Loc
    fmt: str
    m: int
    n: int
    k: int
    k_tiles: list[tuple[int, int]]
    n_tiles: list[tuple[int, int]]
    m_tile: int
    direct_x: bool
    direct_y: bool


class _Lowerer:
    """Pass 3: emit the instructions for an AllocationPlan.

    Compute reads and writes SRAM only. Operands in DRAM go through the scratch bank, which holds three buffers:
    a at scr (first quarter), b at scr_b (second quarter), and c at scr_c (second half).
    A WAIT is emitted only when a DMA or compute it must wait for is in flight.
    """

    def __init__(self, plan: AllocationPlan) -> None:
        self.plan = plan
        self.qg = plan.qgraph
        self.bsz = plan.cfg.sram_bank_bytes
        self.scr = plan.scratch_bank * self.bsz
        self.scr_q = self.bsz // 4
        self.scr_h = self.bsz // 2
        self.scr_b = self.scr + self.scr_q
        self.scr_c = self.scr + self.scr_h
        self.insts: list[Inst] = []
        # (inst index, base DRAM address, bytes per position, max position) for set_pos.
        self.pos_patches: list[tuple[int, int, int, int]] = []
        self._dma_mask = 0  # DMA slots with a transfer in flight
        self._comp = False  # whether compute is in flight

    def emit_dma(self, inst: Inst) -> None:
        self.insts.append(inst)
        self._dma_mask |= 1 << inst.slot

    def emit_comp(self, inst: Inst) -> None:
        self.insts.append(inst)
        self._comp = True

    def sync_dma(self, slot_mask: int = 0) -> None:
        mask = slot_mask or 0xF
        if self._dma_mask & mask:
            self.insts.append(wait_dma(slot_mask))
            self._dma_mask &= ~mask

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

    def _dma_wait(self, inst: Inst) -> None:
        self.emit_dma(inst)
        self.sync_dma(1)

    def _run_mem_op(self, op: MemOp) -> None:
        if op.kind in ("load", "store"):
            self.sync_comp()
            move = dma_load if op.kind == "load" else dma_store
            self._dma_wait(move(op.sram_addr, op.dram_addr, op.size, slot=0))
        elif op.kind == "dram_copy":
            for off in range(0, op.size, self.bsz):
                n = min(self.bsz, op.size - off)
                self.sync_all()
                self._dma_wait(dma_load(self.scr, op.src_dram + off, n, slot=0))
                self._dma_wait(dma_store(self.scr, op.dram_addr + off, n, slot=0))
        elif op.kind == "store_row":
            self.sync_comp()
            for o in range(op.outer):
                dram_addr = op.dram_addr + o * op.outer_stride
                self.pos_patches.append((len(self.insts), dram_addr, op.size, op.max_pos))
                self._dma_wait(dma_store(op.sram_addr + o * op.size, dram_addr, op.size, slot=0))
        elif op.kind == "dram_copy_row":
            for o in range(op.outer):
                for off in range(0, op.size, self.bsz):
                    n = min(self.bsz, op.size - off)
                    self.sync_all()
                    self._dma_wait(dma_load(self.scr, op.src_dram + o * op.size + off, n, slot=0))
                    dram_addr = op.dram_addr + o * op.outer_stride + off
                    self.pos_patches.append((len(self.insts), dram_addr, op.size, op.max_pos))
                    self._dma_wait(dma_store(self.scr, dram_addr, n, slot=0))

    def _to_sram(self, loc: Loc, off: int, nbytes: int, staging: int) -> int:
        """The SRAM address of `nbytes` at loc + off, loading them into `staging` if in DRAM."""
        if loc[0] == "sram":
            return loc[1] + off
        self.sync_comp()
        self._dma_wait(dma_load(staging, loc[1] + off, nbytes, slot=0))
        return staging

    def _from_sram(self, loc: Loc, off: int, nbytes: int, src: int, wide32: bool = False) -> None:
        """Move `nbytes` from SRAM address `src` to loc + off."""
        if loc[0] == "sram":
            if loc[1] + off != src:
                self._convert_sram(loc[1] + off, src, nbytes // (4 if wide32 else 2), wide32, wide32)
            return
        self.sync_comp()
        self._dma_wait(dma_store(src, loc[1] + off, nbytes, slot=0))

    def _emit_flat(
        self, make: Callable[[int, int, int, int], Inst], dst: int, src: int, n: int, src_bytes: int, dst_bytes: int
    ) -> None:
        """Apply a one-input vector op to n contiguous elements. make(dst, src, rows, cols)."""
        for off, rows, cols in _flat_chunks(n):
            self.emit_comp(make(dst + off * dst_bytes, src + off * src_bytes, rows, cols))

    def _convert_sram(self, dst: int, src: int, n: int, src_fp32: bool, dst_fp32: bool) -> None:
        """Copy n elements within SRAM, casting between fp32 and bf16 when the two sides differ."""
        if dst == src and src_fp32 == dst_fp32:
            return
        op = AluOp.COPY if src_fp32 == dst_fp32 else AluOp.CAST
        flags = vec_flags(src0_fp32=src_fp32, out_fp32=dst_fp32)
        for off, rows, cols in _flat_chunks(n):
            d = dst + off * (4 if dst_fp32 else 2)
            s = src + off * (4 if src_fp32 else 2)
            self.emit_comp(alu(op, d, s, 0, rows, cols, Bcast.ELEM, flags))

    def _copy_loc(self, dst: Loc, dst_off: int, src: Loc, src_off: int, nbytes: int, wide32: bool) -> None:
        """Copy nbytes between any two locations. DRAM to DRAM goes through scratch."""
        if nbytes <= 0:
            return
        dst_addr = dst[1] + dst_off
        src_addr = src[1] + src_off
        if dst[0] == "sram" and src[0] == "sram":
            self._convert_sram(dst_addr, src_addr, nbytes // (4 if wide32 else 2), wide32, wide32)
        elif dst[0] == "sram":
            self.sync_comp()
            self._dma_wait(dma_load(dst_addr, src_addr, nbytes, slot=0))
        elif src[0] == "sram":
            self.sync_comp()
            self._dma_wait(dma_store(src_addr, dst_addr, nbytes, slot=0))
        else:
            for off in range(0, nbytes, self.bsz):
                n = min(self.bsz, nbytes - off)
                self.sync_comp()
                self._dma_wait(dma_load(self.scr, src_addr + off, n, slot=0))
                self._dma_wait(dma_store(self.scr, dst_addr + off, n, slot=0))

    def lower(self) -> list[Inst]:
        for op in self.plan.init_ops:
            self._run_mem_op(op)
        for i, nd in enumerate(self.qg.nodes):
            if nd.op == "view":
                continue  # a view shares its source's bytes
            for op in self.plan.node_pre[i]:
                self._run_mem_op(op)
            getattr(self, f"_lower_{nd.op}")(nd, self.plan.node_locs[i])
            for op in self.plan.node_post[i]:
                self._run_mem_op(op)
        self.sync_all()
        for op in self.plan.post_ops:
            self._run_mem_op(op)
        self.sync_all()
        self.insts.append(halt())
        return self.insts

    def _lower_unary(
        self, make: Callable[[int, int, int, int], Inst], x_nm: str, out_nm: str, locs: dict[str, Loc]
    ) -> None:
        sx = self.qg.tensors[x_nm]
        so = self.qg.tensors[out_nm]
        xl, yl = locs[x_nm], locs[out_nm]
        xeb, oeb = sx.elem_bytes, so.elem_bytes
        if xl[0] == "sram" and yl[0] == "sram":
            self._emit_flat(make, yl[1], xl[1], so.numel, xeb, oeb)
            return
        chunk = max(1, min(self.scr_q // xeb, self.scr_h // oeb))
        for off in range(0, so.numel, chunk):
            cnt = min(chunk, so.numel - off)
            src = self._to_sram(xl, off * xeb, cnt * xeb, self.scr)
            dst = yl[1] + off * oeb if yl[0] == "sram" else self.scr_c
            self._emit_flat(make, dst, src, cnt, xeb, oeb)
            if yl[0] == "dram":
                self._from_sram(yl, off * oeb, cnt * oeb, dst, wide32=(oeb == 4))

    # --- linear ---

    def _lower_linear(self, nd: IRNode, locs: dict[str, Loc]) -> None:
        """y = x @ w.T, with w streamed from DRAM in tiles through the two weight banks.

        While one weight tile computes, the next one loads into the other bank.
        """
        t = self._linear_tiles(nd, locs)
        w_dram = locs[nd.inputs[1]][1]
        w_row = row_bytes(t.k, t.fmt)
        bufs = [b * self.bsz for b in self.plan.weight_banks[:2]]
        gemm_fmt = GemmFmt[t.fmt.upper()]
        sched = [(n0, nc, k0, kc, ki) for n0, nc in t.n_tiles for ki, (k0, kc) in enumerate(t.k_tiles)]

        def load_w(buf: int, tile: tuple[int, int, int, int, int], slot: int) -> None:
            n0, nc, k0, kc, _ = tile
            addr = w_dram + n0 * w_row + (row_bytes(k0, t.fmt) if k0 > 0 else 0)
            if kc == t.k:
                self.emit_dma(dma_load(buf, addr, nc * w_row, slot=slot))
            else:
                self.emit_dma(dma_load_2d(buf, addr, nc, row_bytes(kc, t.fmt), w_row, slot=slot))

        for m0, mc in _tiles(t.m, t.m_tile):
            self.sync_all()
            load_w(bufs[0], sched[0], 0)
            for ti, (n0, nc, k0, kc, ki) in enumerate(sched):
                slot = ti & 1  # tile ti is in bufs[slot], loaded on DMA slot `slot`
                x_sram = t.x_loc[1] + m0 * t.k * 2 if t.direct_x else self._stage_linear_x(t, m0, mc, k0, kc)
                if ti > 0:
                    self.sync_comp()
                self.sync_dma(1 << slot)
                if ti + 1 < len(sched):
                    load_w(bufs[slot ^ 1], sched[ti + 1], slot ^ 1)
                last_k = ki == len(t.k_tiles) - 1
                out_fp32 = not last_k or t.y.dtype == "fp32" or not t.direct_y
                flags = gemm_flags(accumulate=ki > 0, out_fp32=out_fp32)
                dst = t.y_loc[1] + (m0 * t.n + n0) * t.y.elem_bytes if t.direct_y else self.scr_c
                self.emit_comp(gemm(dst, x_sram, bufs[slot], mc, nc, kc, gemm_fmt, flags))
                if last_k and not t.direct_y:
                    self._store_linear_tile(t, m0, mc, n0, nc)
            self.sync_all()

    def _linear_tiles(self, nd: IRNode, locs: dict[str, Loc]) -> _LinearTiles:
        x_nm, w_nm = nd.inputs
        xs = self.qg.tensors[x_nm]
        n, k = self.qg.tensors[w_nm].shape
        m = xs.numel // xs.shape[-1]
        fmt = self.qg.linear_fmts[nd.output]
        x_loc, y_loc = locs[x_nm], locs[nd.output]
        x_bytes = xs.elem_bytes
        x_fp32 = xs.dtype == "fp32"
        k_step = GROUP_SIZE if fmt in ("mx4", "mx8") else 1  # MX tiles hold whole blocks
        max_k = min(k, _DIM_MAX - _DIM_MAX % k_step if k_step > 1 else _DIM_MAX)
        while row_bytes(max_k, fmt) > self.bsz or (max_k < k and row_bytes(max_k, fmt) > _DIM_MAX):
            max_k -= k_step
        if x_loc[0] == "dram" or x_fp32 or max_k < k:
            # x goes through scratch a, a quarter bank.
            while max_k > k_step and max_k * max(x_bytes, 2) > self.scr_q:
                max_k -= k_step
        k_tile = max(k_step, max_k)
        n_tile = max(1, min(n, _DIM_MAX, self.bsz // row_bytes(k_tile, fmt)))
        k_tiles = _tiles(k, k_tile)
        n_tiles = _tiles(n, n_tile)
        direct_y = y_loc[0] == "sram" and len(k_tiles) == 1 and (len(n_tiles) == 1 or m == 1)
        direct_x = x_loc[0] == "sram" and not x_fp32 and len(k_tiles) == 1
        if not direct_y:
            # y accumulates in fp32 in scratch c, half a bank.
            n_tile = min(n_tile, max(1, self.scr_h // 4))
            n_tiles = _tiles(n, n_tile)
        m_tile = min(m, _ROWS_MAX)
        if not direct_x:
            m_tile = min(m_tile, self.scr_q // (k_tile * max(x_bytes, 2)))
        if not direct_y:
            m_tile = min(m_tile, self.scr_h // (n_tile * 4))
        return _LinearTiles(
            x=xs, y=self.qg.tensors[nd.output], x_loc=x_loc, y_loc=y_loc, fmt=fmt, m=m, n=n, k=k, k_tiles=k_tiles,
            n_tiles=n_tiles, m_tile=max(1, m_tile), direct_x=direct_x, direct_y=direct_y,
        )

    def _stage_linear_x(self, t: _LinearTiles, m0: int, mc: int, k0: int, kc: int) -> int:
        """Copy rows m0:m0+mc, columns k0:k0+kc of x into scratch a as bf16."""
        self.sync_comp()
        x_bytes = t.x.elem_bytes
        x_fp32 = t.x.dtype == "fp32"
        if t.x_loc[0] == "sram":
            for r in range(mc):
                src = t.x_loc[1] + ((m0 + r) * t.k + k0) * x_bytes
                self._convert_sram(self.scr + r * kc * 2, src, kc, x_fp32, False)
            return self.scr
        # fp32 x from DRAM lands in scratch b, then is cast into a.
        staging = self.scr_b if x_fp32 else self.scr
        if kc == t.k:
            self.emit_dma(dma_load(staging, t.x_loc[1] + m0 * t.k * x_bytes, mc * t.k * x_bytes, slot=2))
        else:
            for r in range(mc):
                src = t.x_loc[1] + ((m0 + r) * t.k + k0) * x_bytes
                self.emit_dma(dma_load(staging + r * kc * x_bytes, src, kc * x_bytes, slot=2))
        self.sync_dma(1 << 2)
        if x_fp32:
            self._convert_sram(self.scr, self.scr_b, mc * kc, True, False)
        return self.scr

    def _store_linear_tile(self, t: _LinearTiles, m0: int, mc: int, n0: int, nc: int) -> None:
        """Move a finished [mc, nc] fp32 tile from scratch c to y, as bf16 unless y is fp32."""
        out_fp32 = t.y.dtype == "fp32"
        eb = t.y.elem_bytes
        n = t.n
        if out_fp32:
            src = self.scr_c
        else:
            self._convert_sram(self.scr_b, self.scr_c, mc * nc, True, False)
            src = self.scr_b
        if t.y_loc[0] == "sram":
            for r in range(mc):
                self._convert_sram(t.y_loc[1] + ((m0 + r) * n + n0) * eb, src + r * nc * eb, nc, out_fp32, out_fp32)
            return
        self.sync_comp()
        if nc == n:
            self.emit_dma(dma_store(src, t.y_loc[1] + m0 * n * eb, mc * n * eb, slot=2))
        elif nc * eb <= _DIM_MAX and mc <= _DIM_MAX:
            self.emit_dma(dma_store_2d(src, t.y_loc[1] + (m0 * n + n0) * eb, mc, nc * eb, n * eb, slot=2))
        else:
            for r in range(mc):
                dst = t.y_loc[1] + ((m0 + r) * n + n0) * eb
                self.emit_dma(dma_store(src + r * nc * eb, dst, nc * eb, slot=2))
        self.sync_dma(1 << 2)

    # --- gemm ---

    def _gemm_shapes(self, nd: IRNode) -> tuple[TensorSpec, TensorSpec, TensorSpec, int, int, int]:
        """(a, b, c specs, m, n, k). IR transpose_b means b is [n, k]."""
        sa = self.qg.tensors[nd.inputs[0]]
        sb = self.qg.tensors[nd.inputs[1]]
        sc = self.qg.tensors[nd.output]
        m, k = sa.shape[-2], sa.shape[-1]
        n = sb.shape[-2] if nd.attrs["transpose_b"] else sb.shape[-1]
        return sa, sb, sc, m, n, k

    def _lower_gemm(self, nd: IRNode, locs: dict[str, Loc]) -> None:
        """c = a @ b (or a @ b.T) on BF16 operands, once per index of the batch dims."""
        sa, sb, sc, m, n, k = self._gemm_shapes(nd)
        a_loc, b_loc, c_loc = locs[nd.inputs[0]], locs[nd.inputs[1]], locs[nd.output]
        batch = sc.shape[:-2]
        a_strides = _bcast_strides((1,) * (len(batch) - len(sa.shape[:-2])) + sa.shape[:-2], m * k)
        b_strides = _bcast_strides((1,) * (len(batch) - len(sb.shape[:-2])) + sb.shape[:-2], k * n)
        c_strides = _bcast_strides(batch, m * n)
        all_sram = a_loc[0] == b_loc[0] == c_loc[0] == "sram"
        direct = all_sram and sa.dtype != "fp32" and m <= _ROWS_MAX
        direct = direct and n <= _DIM_MAX and k <= _DIM_MAX
        # Hardware TRANSPOSE_B means b is [k, n]: the opposite of the IR flag.
        flags = gemm_flags(
            transpose_b=not nd.attrs["transpose_b"], src1_fp32=sb.dtype == "fp32", out_fp32=sc.dtype == "fp32"
        )
        for idx in itertools.product(*(range(d) for d in batch)):
            a_off = _dot(idx, a_strides) * sa.elem_bytes
            b_off = _dot(idx, b_strides) * sb.elem_bytes
            c_off = _dot(idx, c_strides) * sc.elem_bytes
            if direct:
                a, b, c = a_loc[1] + a_off, b_loc[1] + b_off, c_loc[1] + c_off
                self.emit_comp(gemm(c, a, b, m, n, k, GemmFmt.BF16, flags))
            else:
                self._gemm_tiled(nd, locs, a_off, b_off, c_off)

    def _gemm_tiled(self, nd: IRNode, locs: dict[str, Loc], a_off: int, b_off: int, c_off: int) -> None:
        """One batch item of a gemm, tiled through scratch: a in a, b in b, fp32 c in c."""
        sa, sb, sc, m, n, k = self._gemm_shapes(nd)
        b_is_nk = bool(nd.attrs["transpose_b"])
        a_loc, b_loc, c_loc = locs[nd.inputs[0]], locs[nd.inputs[1]], locs[nd.output]
        aeb, beb, ceb = sa.elem_bytes, sb.elem_bytes, sc.elem_bytes
        c_fp32 = sc.dtype == "fp32"
        k_t = min(k, _DIM_MAX, max(1, self.scr_q // max(aeb, beb, 2)))
        n_t = min(n, _DIM_MAX, max(1, self.scr_h // 4))
        while (k_t > 1 or n_t > 1) and n_t * k_t * beb > self.scr_q:
            if k_t > 1:
                k_t = max(1, k_t // 2)
            else:
                n_t = max(1, n_t // 2)
        m_t = max(1, min(m, _ROWS_MAX, self.scr_q // (k_t * max(aeb, 2)), self.scr_h // (n_t * 4)))
        base_flags = gemm_flags(transpose_b=not b_is_nk, src1_fp32=sb.dtype == "fp32")
        for m0, mc in _tiles(m, m_t):
            for n0, nc in _tiles(n, n_t):
                for ki, (k0, kc) in enumerate(_tiles(k, k_t)):
                    self._stage_gemm_a(a_loc, sa, a_off, k, (m0, mc), (k0, kc))
                    self._stage_gemm_b(b_loc, sb, b_off, b_is_nk, n, k, (n0, nc), (k0, kc))
                    flags = base_flags | gemm_flags(accumulate=ki > 0, out_fp32=True)
                    self.emit_comp(gemm(self.scr_c, self.scr, self.scr_b, mc, nc, kc, GemmFmt.BF16, flags))
                if c_fp32:
                    src = self.scr_c
                else:
                    self._convert_sram(self.scr_b, self.scr_c, mc * nc, True, False)
                    src = self.scr_b
                for r in range(mc):
                    dst_off = c_off + ((m0 + r) * n + n0) * ceb
                    self._copy_loc(c_loc, dst_off, ("sram", src), r * nc * ceb, nc * ceb, c_fp32)

    def _stage_gemm_a(
        self, a_loc: Loc, sa: TensorSpec, a_off: int, k: int, m_tile: tuple[int, int], k_tile: tuple[int, int]
    ) -> None:
        """Copy the (m, k) tile of a into scratch a as bf16."""
        (m0, mc), (k0, kc) = m_tile, k_tile
        for r in range(mc):
            row = (m0 + r) * k + k0
            dst = self.scr + r * kc * 2
            if sa.dtype == "fp32":
                src = self._to_sram(a_loc, a_off + row * 4, kc * 4, self.scr_b)
                self._convert_sram(dst, src, kc, True, False)
            else:
                self._copy_loc(("sram", dst), 0, a_loc, a_off + row * 2, kc * 2, False)

    def _stage_gemm_b(
        self, b_loc: Loc, sb: TensorSpec, b_off: int, b_is_nk: bool, n: int, k: int,
        n_tile: tuple[int, int], k_tile: tuple[int, int],
    ) -> None:
        """Copy the (n, k) tile of b into scratch b, keeping b's layout ([n, k] or [k, n])."""
        (n0, nc), (k0, kc) = n_tile, k_tile
        beb = sb.elem_bytes
        b_fp32 = sb.dtype == "fp32"
        scratch = ("sram", self.scr_b)
        if (b_is_nk and kc == k) or (not b_is_nk and nc == n):
            start = n0 * k if b_is_nk else k0 * n
            self._copy_loc(scratch, 0, b_loc, b_off + start * beb, nc * kc * beb, b_fp32)
            return
        n_rows, row_len = (nc, kc) if b_is_nk else (kc, nc)
        for r in range(n_rows):
            start = (n0 + r) * k + k0 if b_is_nk else (k0 + r) * n + n0
            self._copy_loc(scratch, r * row_len * beb, b_loc, b_off + start * beb, row_len * beb, b_fp32)

    # --- vector ops ---

    def _lower_sfu(self, nd: IRNode, locs: dict[str, Loc]) -> None:
        op = SfuOp[nd.attrs["op"].upper()]
        x_fp32 = self.qg.tensors[nd.inputs[0]].dtype == "fp32"
        out_fp32 = self.qg.tensors[nd.output].dtype == "fp32"
        flags = vec_flags(src0_fp32=x_fp32, out_fp32=out_fp32)
        self._lower_unary(lambda d, s, r, c: sfu(op, d, s, r, c, flags), nd.inputs[0], nd.output, locs)

    def _lower_alu(self, nd: IRNode, locs: dict[str, Loc]) -> None:
        if len(nd.inputs) == 2:
            self._lower_binary_alu(nd, locs)
            return
        op = AluOp[nd.attrs["op"].upper()]
        x_fp32 = self.qg.tensors[nd.inputs[0]].dtype == "fp32"
        out_fp32 = self.qg.tensors[nd.output].dtype == "fp32"
        flags = vec_flags(src0_fp32=x_fp32, out_fp32=out_fp32)
        self._lower_unary(lambda d, s, r, c: alu(op, d, s, 0, r, c, Bcast.ELEM, flags), nd.inputs[0], nd.output, locs)

    def _lower_binary_alu(self, nd: IRNode, locs: dict[str, Loc]) -> None:
        """out = x <op> y with NumPy broadcasting.

        Dims are merged down to [rows, cols] blocks. The hardware broadcasts only src1, so
        a broadcast x swaps places with y (or, for sub, becomes -y + x).
        """
        op = AluOp[nd.attrs["op"].upper()]
        commutative = nd.attrs["op"] in _COMMUTATIVE
        x_nm, y_nm = nd.inputs
        sx, sy, so = self.qg.tensors[x_nm], self.qg.tensors[y_nm], self.qg.tensors[nd.output]
        xl, yl, ol = locs[x_nm], locs[y_nm], locs[nd.output]
        xf, yf, of = sx.dtype == "fp32", sy.dtype == "fp32", so.dtype == "fp32"
        xeb, yeb, oeb = sx.elem_bytes, sy.elem_bytes, so.elem_bytes
        m_out, m_x, m_y = _merge_broadcast_dims(so.shape, sx.shape, sy.shape)

        if len(m_out) == 1:
            n = m_out[0]
            x, y, out = (xl, 0, xf), (yl, 0, yf), (ol, 0, of)
            if m_x[0] == m_y[0] and xl[0] == yl[0] == ol[0] == "sram":
                flags = vec_flags(xf, yf, of)
                for off, rows, cols in _flat_chunks(n):
                    o, a, b = ol[1] + off * oeb, xl[1] + off * xeb, yl[1] + off * yeb
                    self.emit_comp(alu(op, o, a, b, rows, cols, Bcast.ELEM, flags))
            elif m_x[0] == m_y[0] or m_y[0] == 1:
                bcast = Bcast.ELEM if m_x[0] == m_y[0] else Bcast.SCALAR
                self._alu_2d(op, out, x, y, 1, n, bcast)
            elif commutative:
                self._alu_2d(op, out, y, x, 1, n, Bcast.SCALAR)
            else:
                self._sub_from_scalar(out, x, y, n)
            return

        r_dim, c_dim = m_out[-2], m_out[-1]
        rx, cx = m_x[-2], m_x[-1]
        ry, cy = m_y[-2], m_y[-1]
        st_o, st_x, st_y = _bcast_strides(m_out), _bcast_strides(m_x), _bcast_strides(m_y)
        for idx in itertools.product(*(range(d) for d in m_out[:-2])):
            oo = _dot(idx, st_o) * oeb
            xo = _dot(idx, st_x) * xeb
            yo = _dot(idx, st_y) * yeb
            out, x, y = (ol, oo, of), (xl, xo, xf), (yl, yo, yf)
            if rx == r_dim and cx == c_dim:
                self._alu_2d(op, out, x, y, r_dim, c_dim, _bcast_of(ry, cy, r_dim, c_dim))
            elif ry == r_dim and cy == c_dim:
                if commutative:
                    self._alu_2d(op, out, y, x, r_dim, c_dim, _bcast_of(rx, cx, r_dim, c_dim))
                    continue
                for rr in range(r_dim):
                    x_row = (xl, xo + (rr * cx if rx == r_dim else 0) * xeb, xf)
                    y_row = (yl, yo + rr * c_dim * yeb, yf)
                    out_row = (ol, oo + rr * c_dim * oeb, of)
                    if cx == 1:
                        self._sub_from_scalar(out_row, x_row, y_row, c_dim)
                    else:
                        self._alu_2d(op, out_row, x_row, y_row, 1, c_dim, Bcast.ELEM)
            elif rx == r_dim and cx == 1 and ry == 1 and cy == c_dim:
                # x is a column and y a row: each element of x makes one output row.
                for rr in range(r_dim):
                    out_row = (ol, oo + rr * c_dim * oeb, of)
                    x_elem = (xl, xo + rr * xeb, xf)
                    if commutative:
                        self._alu_2d(op, out_row, y, x_elem, 1, c_dim, Bcast.SCALAR)
                    else:
                        self._sub_from_scalar(out_row, x_elem, y, c_dim)
            else:
                for rr in range(r_dim):
                    out_row = (ol, oo + rr * c_dim * oeb, of)
                    y_elem = (yl, yo + rr * yeb, yf)
                    self._alu_2d(op, out_row, x, y_elem, 1, c_dim, Bcast.SCALAR)

    def _alu_2d(
        self, op: AluOp, out: _Operand, src0: _Operand, src1: _Operand, rows: int, cols: int, bcast: Bcast
    ) -> None:
        """out = src0 <op> src1 over [rows, cols], with src1 broadcast by `bcast`.

        If all three operands are in SRAM and the block fits one instruction, emit it.
        Otherwise go a tile at a time, through scratch when an operand is in DRAM.
        """
        (dl, do, of), (l0, o0, f0), (l1, o1, f1) = out, src0, src1
        eb0, eb1, oeb = (4 if f0 else 2), (4 if f1 else 2), (4 if of else 2)
        flags = vec_flags(f0, f1, of)
        all_sram = dl[0] == "sram" and l0[0] == "sram" and l1[0] == "sram"
        if all_sram and cols <= _DIM_MAX and rows <= _ROWS_MAX:
            self.emit_comp(alu(op, dl[1] + do, l0[1] + o0, l1[1] + o1, rows, cols, bcast, flags))
            return
        in_bytes = max(eb0, eb1)
        mc = min(cols, _DIM_MAX, max(1, min(self.scr_q // in_bytes, self.scr_h // oeb)))
        mr = min(self.scr_q // (mc * in_bytes), self.scr_h // (mc * oeb))
        mr = min(rows, _ROWS_MAX, max(1, mr))
        scr_a, scr_b, scr_c = ("sram", self.scr), ("sram", self.scr_b), ("sram", self.scr_c)
        for r0, rc in _tiles(rows, mr):
            for c0, cc in _tiles(cols, mc):
                if all_sram and cc == cols:
                    # Whole rows in SRAM: work in place, rc rows at a time.
                    if bcast in (Bcast.SCALAR, Bcast.COL):
                        src1_skip = 0
                    else:
                        src1_skip = r0 * (1 if bcast == Bcast.ROW else cols) * eb1
                    o = dl[1] + do + r0 * cols * oeb
                    a = l0[1] + o0 + r0 * cols * eb0
                    b = l1[1] + o1 + src1_skip
                    self.emit_comp(alu(op, o, a, b, rc, cc, bcast, flags))
                    continue
                for rr in range(rc):
                    off = (r0 + rr) * cols + c0
                    self._copy_loc(scr_a, rr * cc * eb0, l0, o0 + off * eb0, cc * eb0, f0)
                if bcast == Bcast.ELEM:
                    for rr in range(rc):
                        off = (r0 + rr) * cols + c0
                        self._copy_loc(scr_b, rr * cc * eb1, l1, o1 + off * eb1, cc * eb1, f1)
                    src1_addr = self.scr_b
                else:
                    if bcast == Bcast.SCALAR:
                        off1, n1 = 0, eb1
                    elif bcast == Bcast.COL:
                        off1, n1 = c0 * eb1, cc * eb1
                    else:
                        off1, n1 = r0 * eb1, rc * eb1
                    src1_addr = self._to_sram(l1, o1 + off1, n1, self.scr_b)
                self.emit_comp(alu(op, self.scr_c, self.scr, src1_addr, rc, cc, bcast, flags))
                for rr in range(rc):
                    off = (r0 + rr) * cols + c0
                    self._copy_loc(dl, do + off * oeb, scr_c, rr * cc * oeb, cc * oeb, of)

    def _sub_from_scalar(self, out: _Operand, x: _Operand, y: _Operand, n: int) -> None:
        """out[i] = x - y[i] for one element x. Only src1 broadcasts, so this is -y + x."""
        (ol, oo, of), (xl, xo, xf), (yl, yo, yf) = out, x, y
        xeb, yeb, oeb = (4 if xf else 2), (4 if yf else 2), (4 if of else 2)
        chunk = min(n, _DIM_MAX, max(1, min(self.scr_q // max(yeb, 4), self.scr_h // oeb)))
        neg_flags = vec_flags(src0_fp32=yf, out_fp32=True)
        add_flags = vec_flags(src0_fp32=True, src1_fp32=xf, out_fp32=of)
        x_addr = self._to_sram(xl, xo, xeb, self.scr_b)
        for off, cnt in _tiles(n, chunk):
            y_addr = self._to_sram(yl, yo + off * yeb, cnt * yeb, self.scr)
            self.emit_comp(alu(AluOp.NEG, self.scr_c, y_addr, 0, 1, cnt, Bcast.ELEM, neg_flags))
            dst = ol[1] + oo + off * oeb if ol[0] == "sram" else self.scr
            self.emit_comp(alu(AluOp.ADD, dst, self.scr_c, x_addr, 1, cnt, Bcast.SCALAR, add_flags))
            if ol[0] == "dram":
                self._from_sram(ol, oo + off * oeb, cnt * oeb, dst, wide32=of)

    def _lower_reduce(self, nd: IRNode, locs: dict[str, Loc]) -> None:
        op = ReduceOp[nd.attrs["op"].upper()]
        sx, so = self.qg.tensors[nd.inputs[0]], self.qg.tensors[nd.output]
        xl, yl = locs[nd.inputs[0]], locs[nd.output]
        if nd.attrs["axis"] == sx.ndim - 1:
            self._reduce_last_axis(op, sx, so, xl, yl)
        else:
            self._reduce_inner_axis(op, nd.attrs["axis"], sx, so, xl, yl)

    def _reduce_last_axis(self, op: ReduceOp, sx: TensorSpec, so: TensorSpec, xl: Loc, yl: Loc) -> None:
        x_fp32, out_fp32 = sx.dtype == "fp32", so.dtype == "fp32"
        xeb, oeb = sx.elem_bytes, so.elem_bytes
        flags = vec_flags(src0_fp32=x_fp32, out_fp32=out_fp32)
        rows, cols = sx.numel // sx.shape[-1], sx.shape[-1]
        if xl[0] == "sram" and yl[0] == "sram" and cols <= _DIM_MAX and rows <= _ROWS_MAX:
            self.emit_comp(reduce(op, yl[1], xl[1], rows, cols, flags))
            return
        if cols <= _DIM_MAX and cols * xeb <= self.scr_q:
            # Whole rows fit in scratch a: reduce a block of rows at a time.
            mr = min(rows, _ROWS_MAX, max(1, min(self.scr_q // (cols * xeb), self.scr_h // oeb)))
            for r0, rc in _tiles(rows, mr):
                dst = yl[1] + r0 * oeb if yl[0] == "sram" else self.scr_c
                src = self._to_sram(xl, r0 * cols * xeb, rc * cols * xeb, self.scr)
                self.emit_comp(reduce(op, dst, src, rc, cols, flags))
                if yl[0] == "dram":
                    self._from_sram(yl, r0 * oeb, rc * oeb, dst, wide32=out_fp32)
            return
        # Long rows: reduce chunks into fp32 partials in scratch c, then reduce those.
        partial_flags = vec_flags(src0_fp32=x_fp32, out_fp32=True)
        final_flags = vec_flags(src0_fp32=True, out_fp32=out_fp32)
        chunks = _tiles(cols, min(cols, _DIM_MAX, max(1, self.scr_q // xeb)))
        for r in range(rows):
            for ci, (c0, cc) in enumerate(chunks):
                src = self._to_sram(xl, (r * cols + c0) * xeb, cc * xeb, self.scr)
                self.emit_comp(reduce(op, self.scr_c + ci * 4, src, 1, cc, partial_flags))
            dst = yl[1] + r * oeb if yl[0] == "sram" else self.scr_b
            self.emit_comp(reduce(op, dst, self.scr_c, 1, len(chunks), final_flags))
            if yl[0] == "dram":
                self._from_sram(yl, r * oeb, oeb, dst, wide32=out_fp32)

    def _reduce_inner_axis(self, op: ReduceOp, axis: int, sx: TensorSpec, so: TensorSpec, xl: Loc, yl: Loc) -> None:
        """Reduce a non-last axis: gather its strided elements into scratch, then reduce."""
        x_fp32, out_fp32 = sx.dtype == "fp32", so.dtype == "fp32"
        xeb, oeb = sx.elem_bytes, so.elem_bytes
        partial_flags = vec_flags(src0_fp32=x_fp32, out_fp32=True)
        final_flags = vec_flags(src0_fp32=True, out_fp32=out_fp32)
        outer = int(math.prod(sx.shape[:axis]))
        red = sx.shape[axis]
        inner = int(math.prod(sx.shape[axis + 1 :]))
        chunks = _tiles(red, min(red, _DIM_MAX, max(1, self.scr_q // xeb)))
        scr_a = ("sram", self.scr)
        for o in range(outer):
            for j in range(inner):
                for ci, (e0, cnt) in enumerate(chunks):
                    for e in range(cnt):
                        src_off = ((o * red + e0 + e) * inner + j) * xeb
                        self._copy_loc(scr_a, e * xeb, xl, src_off, xeb, x_fp32)
                    partial = self.scr_c + ci * 4
                    self.emit_comp(reduce(op, partial, self.scr, 1, cnt, partial_flags))
                dst_off = (o * inner + j) * oeb
                if len(chunks) > 1:
                    self.emit_comp(reduce(op, self.scr_b, self.scr_c, 1, len(chunks), final_flags))
                    self._copy_loc(yl, dst_off, ("sram", self.scr_b), 0, oeb, out_fp32)
                elif out_fp32:
                    self._copy_loc(yl, dst_off, ("sram", self.scr_c), 0, oeb, out_fp32)
                else:
                    self._convert_sram(self.scr_b, self.scr_c, 1, True, False)
                    self._copy_loc(yl, dst_off, ("sram", self.scr_b), 0, oeb, out_fp32)

    # --- data movement ---

    def _lower_gather(self, nd: IRNode, locs: dict[str, Loc]) -> None:
        """out[i] = table[idx[i]]: load indices into the gather bank, then DMA_GATHER rows."""
        table, idx = nd.inputs
        st, si = self.qg.tensors[table], self.qg.tensors[idx]
        row_size = st.shape[1] * st.elem_bytes
        if row_size > _DIM_MAX:
            raise ValueError(f"gather row_bytes={row_size} exceeds 12-bit DMA_GATHER limit (4095)")
        assert self.plan.gather_bank is not None
        idx_sram = self.plan.gather_bank * self.bsz
        table_dram, idx_dram, ol = locs[table][1], locs[idx][1], locs[nd.output]
        # Indices are 4 bytes each. A DRAM output is staged in scratch, one bank at most.
        row_limit = self.bsz // row_size if ol[0] == "dram" else _DIM_MAX
        step = max(1, min(_DIM_MAX, (self.bsz - 64) // 4, row_limit))
        for off, cnt in _tiles(si.numel, step):
            self.sync_all()
            self._dma_wait(dma_load(idx_sram, idx_dram + off * 4, cnt * 4, slot=0))
            dst = ol[1] + off * row_size if ol[0] == "sram" else self.scr
            self._dma_wait(dma_gather(dst, table_dram, cnt, row_size, idx_sram, slot=0))
            if ol[0] == "dram":
                self._dma_wait(dma_store(dst, ol[1] + off * row_size, cnt * row_size, slot=0))

    def _lower_slice(self, nd: IRNode, locs: dict[str, Loc]) -> None:
        sx, so = self.qg.tensors[nd.inputs[0]], self.qg.tensors[nd.output]
        xl, yl = locs[nd.inputs[0]], locs[nd.output]
        axis, start, step = nd.attrs["axis"], nd.attrs["start"], nd.attrs["step"]
        eb = sx.elem_bytes
        outer = int(math.prod(sx.shape[:axis]))
        dim, out_dim = sx.shape[axis], so.shape[axis]
        inner = int(math.prod(sx.shape[axis + 1 :]))
        if step == 1:
            block = out_dim * inner * eb
            for o in range(outer):
                self._copy_loc(yl, o * block, xl, (o * dim + start) * inner * eb, block, eb == 4)
            return
        block = inner * eb
        for o in range(outer):
            for j in range(out_dim):
                dst_off = (o * out_dim + j) * block
                src_off = (o * dim + start + j * step) * block
                self._copy_loc(yl, dst_off, xl, src_off, block, eb == 4)

    def _lower_permute(self, nd: IRNode, locs: dict[str, Loc]) -> None:
        sx, so = self.qg.tensors[nd.inputs[0]], self.qg.tensors[nd.output]
        xl, yl = locs[nd.inputs[0]], locs[nd.output]
        dims = nd.attrs["dims"]
        eb = sx.elem_bytes
        moved = [d for d in dims if sx.shape[d] > 1]
        if moved == sorted(moved):
            # Only size-1 dims move, so the bytes keep their order.
            self._copy_loc(yl, 0, xl, 0, sx.nbytes, eb == 4)
            return
        in_strides = [int(math.prod(sx.shape[i + 1 :])) for i in range(sx.ndim)]
        out_strides = [int(math.prod(so.shape[i + 1 :])) for i in range(so.ndim)]
        # Trailing dims that stay put form one contiguous block per copy.
        tail = 0
        while tail < sx.ndim and dims[sx.ndim - 1 - tail] == sx.ndim - 1 - tail:
            tail += 1
        lead = so.ndim - tail
        block = int(math.prod(so.shape[lead:])) * eb
        src_strides = [in_strides[dims[i]] for i in range(lead)]
        for coord in itertools.product(*(range(d) for d in so.shape[:lead])):
            dst_off = _dot(coord, out_strides[:lead]) * eb
            self._copy_loc(yl, dst_off, xl, _dot(coord, src_strides) * eb, block, eb == 4)

    def _lower_cat(self, nd: IRNode, locs: dict[str, Loc]) -> None:
        so, axis, yl = self.qg.tensors[nd.output], nd.attrs["axis"], locs[nd.output]
        eb = so.elem_bytes
        outer = int(math.prod(so.shape[:axis]))
        out_dim = so.shape[axis]
        inner = int(math.prod(so.shape[axis + 1 :]))
        start = 0
        for inp in nd.inputs:
            dim = self.qg.tensors[inp].shape[axis]
            block = dim * inner * eb
            for o in range(outer):
                dst_off = (o * out_dim + start) * inner * eb
                self._copy_loc(yl, dst_off, locs[inp], o * block, block, eb == 4)
            start += dim


# --- CompiledGraph and DRAM residency ---

# backend -> {compiled graph: (dram_base, dram_used)} for the graphs whose weights and
# initial states are in that backend's DRAM.
_RESIDENT_MAP: weakref.WeakKeyDictionary[
    VeltaBackend, weakref.WeakKeyDictionary[CompiledGraph, tuple[int, int]]
] = weakref.WeakKeyDictionary()
# backend -> its _dram_write_seq after our own last write. Any other value means
# someone else wrote DRAM since, so no graph can count as resident.
_KNOWN_SEQ: weakref.WeakKeyDictionary[VeltaBackend, int] = weakref.WeakKeyDictionary()


@dataclass(eq=False)
class CompiledGraph:
    """A compiled program with its DRAM layout. execute() runs it on a backend."""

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
    owner: CompiledGraph | None = None  # the graph whose DRAM data this one runs on (compile_graph share=)

    def stats(self) -> dict[str, Any]:
        plan, proof = self.plan, self.bank_proof
        return {
            "name": self.name, "insts": len(self.insts), "program_bytes": len(self.program),
            "dram_base": self.dram_base, "dram_used": self.dram_used, "static_bytes": self.static_end - self.dram_base,
            "state_bytes": self.state_end - self.static_end, "peak_sram_bytes": plan.peak_sram_bytes,
            "spills": plan.num_spills, "reloads": plan.num_reloads, "spill_bytes": plan.spill_bytes,
            "bank_proof_verified": proof.verified, "bank_conflicts_static": proof.conflicts,
            "overlap_pairs_static": proof.overlap_pairs,
        }

    def _is_resident(self, backend: VeltaBackend) -> bool:
        if _KNOWN_SEQ.get(backend) != backend._dram_write_seq:
            _RESIDENT_MAP.pop(backend, None)
            return False
        reg = _RESIDENT_MAP.get(backend)
        return reg is not None and (self.owner or self) in reg

    def load_into(self, backend: VeltaBackend, *, force: bool = False) -> bool:
        """Write weights and initial states to backend DRAM. execute() calls this too.

        Raises ValueError if the backend's config differs from the compiled one.
        """
        check_backend_cfg(self.cfg, backend)
        if self.owner is not None:
            return self.owner.load_into(backend, force=force)
        if not force and self._is_resident(backend):
            return False
        if _KNOWN_SEQ.get(backend) != backend._dram_write_seq:
            _RESIDENT_MAP[backend] = weakref.WeakKeyDictionary()
        reg = _RESIDENT_MAP.setdefault(backend, weakref.WeakKeyDictionary())
        # Graphs whose DRAM range overlaps ours lose their data now.
        for cg, (lo, hi) in list(reg.items()):
            if cg is not self and not (hi <= self.dram_base or lo >= self.dram_used):
                del reg[cg]
        qg = self.plan.qgraph
        for nm, blob in (*qg.static_blobs.items(), *qg.init_state_blobs.items()):
            backend.write_dram(self.plan.dram_addrs[nm], blob)
        reg[self] = (self.dram_base, self.dram_used)
        _KNOWN_SEQ[backend] = backend._dram_write_seq
        return True

    def _read(self, backend: VeltaBackend, name: str, addr: int) -> np.ndarray:
        spec = self.plan.qgraph.tensors[name]
        return unpack_array(backend.read_dram(addr, spec.nbytes), spec.shape, spec.dtype)

    def read_states(self, backend: VeltaBackend) -> dict[str, np.ndarray]:
        qg = self.plan.qgraph
        return {nm: self._read(backend, nm, self.plan.dram_addrs[nm]) for nm in qg.states}

    def write_states(self, backend: VeltaBackend, states: dict[str, np.ndarray]) -> None:
        qg = self.plan.qgraph
        was_resident = self._is_resident(backend)
        for nm in states:
            if nm not in qg.states:
                raise KeyError(f"Unknown state {nm!r} for graph {self.name!r}")
        for nm, arr in states.items():
            spec = qg.tensors[nm]
            raw = pack_array(np.asarray(arr).reshape(spec.shape), spec.dtype)
            backend.write_dram(self.plan.dram_addrs[nm], raw)
        if was_resident:
            _KNOWN_SEQ[backend] = backend._dram_write_seq

    def reset_states(self, backend: VeltaBackend) -> None:
        was_resident = self._is_resident(backend)
        for nm, blob in self.plan.qgraph.init_state_blobs.items():
            backend.write_dram(self.plan.dram_addrs[nm], blob)
        if was_resident:
            _KNOWN_SEQ[backend] = backend._dram_write_seq
        if self.pos_patches:
            self.set_pos(0)
        else:
            self.pos = 0

    def set_pos(self, pos: int) -> None:
        """Point the state row-write DMAs at position `pos`, patching the program in place."""
        if isinstance(pos, bool) or not isinstance(pos, int) or pos < 0:
            raise ValueError(f"pos must be a non-negative int, got {pos!r}")
        if not self.pos_patches or pos == self.pos:
            self.pos = pos
            return
        for _, _, _, max_pos in self.pos_patches:
            if pos >= max_pos:
                raise IndexError(f"pos={pos} out of bounds for max_pos={max_pos} in graph {self.name!r}")
        prog = bytearray(self.program)
        for idx, base_addr, pos_bytes, _ in self.pos_patches:
            old = self.insts[idx]
            new = dma_store(old.sram_addr, base_addr + pos * pos_bytes, old.size, slot=old.slot)
            self.insts[idx] = new
            prog[idx * 16 : (idx + 1) * 16] = new.encode()
        self.program = bytes(prog)
        self.pos = pos

    def execute(
        self, backend: VeltaBackend, inputs: dict[str, np.ndarray], *,
        dram_top: int | None = None, read_outputs: bool = True,
    ) -> tuple[dict[str, np.ndarray], ExecResult]:
        """Run on `backend` and return (outputs by name, ExecResult).

        dram_top raises the DRAM size passed to the backend, for programs that share it.
        """
        qg = self.plan.qgraph
        packed = pack_inputs(self.name, qg.inputs, qg.tensors, qg.gather_bounds, inputs)
        self.load_into(backend)
        for nm, raw in packed.items():
            backend.write_dram(self.plan.dram_addrs[nm], raw)
        _KNOWN_SEQ[backend] = backend._dram_write_seq
        exec_dram = max(self.dram_used, 0 if dram_top is None else int(dram_top))
        res = backend.execute(self.program, exec_dram)
        # The backend may place the program above exec_dram, over graphs resident there.
        reg = _RESIDENT_MAP.get(backend)
        if reg is not None:
            for cg, (_, hi) in list(reg.items()):
                if hi > exec_dram:
                    del reg[cg]
        _KNOWN_SEQ[backend] = backend._dram_write_seq
        outs = {}
        if read_outputs:
            outs = {nm: self._read(backend, nm, self.plan.output_addrs[nm]) for nm in qg.outputs}
        return outs, res


def compile_graph(
    graph: IRGraph, cfg: TileConfig = RTL_EXACT_CFG, fmt_overrides: dict[str, str] | None = None, *, dram_base: int = 0,
    share: CompiledGraph | None = None,
) -> CompiledGraph:
    """Compile an IRGraph: quantize, allocate SRAM (Belady), lower, then run the bank check.

    With share, the program runs on share's weights, consts, and states in DRAM, so it must have the same ones, in the
    same order, and its states must have the same names. It is placed at share's dram_base and must fit in share's
    DRAM range.
    """
    qg = pass_quantize(graph, fmt_overrides=fmt_overrides)
    if share is not None:
        if dram_base:
            raise ValueError("compile_graph takes dram_base or share, not both")
        sq, dram_base = share.plan.qgraph, share.dram_base
        # Programs write states, so a state must keep its name and spec. Consts are read-only and may have other
        # auto names: equal bytes in the same order land at the same addresses.
        states = [(qg.tensors[n], blob) for n, blob in qg.init_state_blobs.items()]
        their_states = [(sq.tensors[n], blob) for n, blob in sq.init_state_blobs.items()]
        if states != their_states or list(qg.static_blobs.values()) != list(sq.static_blobs.values()):
            raise ValueError(f"{graph.name!r} differs from {share.name!r} in its weights, consts, or states")
        qg.static_blobs.update(zip(list(qg.static_blobs), sq.static_blobs.values()))  # keep one copy of the bytes
        qg.init_state_blobs.update(sq.init_state_blobs)
    plan = pass_allocate_sram(qg, cfg, dram_base=dram_base)
    if share is not None and plan.dram_used > share.dram_used:
        raise ValueError(f"{graph.name!r} needs more DRAM than {share.name!r}, so it cannot share it")
    lowerer = _Lowerer(plan)
    insts = lowerer.lower()
    proof = verify_zero_bank_conflicts(insts, cfg)
    if not proof.verified:
        raise RuntimeError(f"Static 0-bank-conflict verification failed for {graph.name!r}: {proof.detail}")
    return CompiledGraph(
        name=graph.name, cfg=cfg, program=encode_program(insts), insts=insts, bank_proof=proof, plan=plan,
        dram_base=plan.dram_base, static_end=plan.static_end, state_end=plan.state_end,
        dram_used=share.dram_used if share else plan.dram_used, pos_patches=tuple(lowerer.pos_patches),
        owner=None if share is None else (share.owner or share),
    )
