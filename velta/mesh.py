"""Tensor-parallel compilation across 1, 2, or 4 tiles, and the multi-tile backends.

compile_mesh splits weights by column or by row, as in Megatron-LM. A row-split linear
ends a stage: each tile loads its partial sum into SRAM, the backend adds the tiles'
sums over the ring NoC (an all-reduce), and the next stage stores the sum to DRAM.
"""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from velta.compiler import (
    BankProof,
    CompiledGraph,
    compile_graph,
    gather_bounds,
    linear_fmt,
    live_tensors,
    pack_inputs,
    verify_zero_bank_conflicts,
)
from velta.helpers import align, is_int
from velta.ir import IRGraph, IRNode, TensorSpec
from velta.isa import Inst, Op, dma_load, dma_store, encode_program, halt, loop, wait_dma
from velta.quant import GROUP_SIZE, bf16_bytes_to_f32, f32_to_bf16_bytes, unpack_array
from velta.runtime import ExecResult, VeltaBackend, check_backend_cfg
from velta.sim import RTL_EXACT_CFG, TileConfig, TileSim

# A fused bias: (row-split linear, the add of a bias right after it, weight format).
_Fused = tuple[IRNode, IRNode, str]
# A stage: (nodes, tensor to all-reduce at the end or None, fused bias or None).
_Stage = tuple[list[IRNode], str | None, _Fused | None]


def _shard_slice(arr: np.ndarray, axis: int, tile: int, n_tiles: int) -> np.ndarray:
    """Tile `tile`'s equal part of `arr` along `axis`."""
    size = arr.shape[axis] // n_tiles
    index = (slice(None),) * axis + (slice(tile * size, (tile + 1) * size),)
    return np.ascontiguousarray(arr[index])


def _tile_shape(shape: tuple[int, ...], axis: int | None, n_tiles: int) -> tuple[int, ...]:
    """The part of `shape` one tile holds when split along `axis` (None: not split)."""
    if axis is None:
        return shape
    return (*shape[:axis], shape[axis] // n_tiles, *shape[axis + 1 :])


def _tile_nbytes(spec: TensorSpec, axis: int | None, n_tiles: int) -> int:
    return int(math.prod(_tile_shape(spec.shape, axis, n_tiles))) * spec.elem_bytes


def _copy_dram(src: int, dst: int, nbytes: int, chunk: int) -> list[Inst]:
    """Instructions that copy DRAM to DRAM through SRAM address 0, `chunk` bytes at a time."""
    insts: list[Inst] = []
    for off in range(0, nbytes, chunk):
        n = min(chunk, nbytes - off)
        insts += [dma_load(0, src + off, n, 0), wait_dma(1)]
        insts += [dma_store(0, dst + off, n, 0), wait_dma(1)]
    return insts


@dataclass(frozen=True)
class MeshStage:
    """One program per tile. With noc_enable, the backend then all-reduces vec_len bf16
    values from src_sram on every tile to dst_sram on every tile."""

    programs: tuple[bytes, ...]
    insts: tuple[list[Inst], ...]
    bank_proofs: tuple[BankProof, ...]
    noc_enable: bool = False
    src_sram: int = 0
    dst_sram: int = 0
    vec_len: int = 0


def _verified_stage(
    insts: list[list[Inst]], cfg: TileConfig, label: str, noc: bool = False, vec_len: int = 0
) -> MeshStage:
    proofs = [verify_zero_bank_conflicts(ins, cfg) for ins in insts]
    for r, proof in enumerate(proofs):
        if not proof.verified:
            raise RuntimeError(f"{label} tile {r} bank proof failed: {proof.detail}")
    programs = tuple(encode_program(ins) for ins in insts)
    return MeshStage(programs, tuple(insts), tuple(proofs), noc_enable=noc, vec_len=vec_len)


@dataclass
class CompiledMesh:
    """A graph compiled for n_tiles tiles. execute() runs it on a mesh backend."""

    name: str
    n_tiles: int
    cfg: TileConfig
    stages: list[MeshStage]
    inputs: list[str]
    outputs: list[str]
    specs: dict[str, TensorSpec]
    input_addrs: dict[str, tuple[list[int], ...]]  # per tile, every DRAM copy of the input
    output_addrs: dict[str, int]
    output_shard_axes: dict[str, int | None]
    static_writes: tuple[list[tuple[int, bytes]], ...]  # per tile: (DRAM address, bytes)
    dram_size: int
    gather_bounds: tuple[tuple[str, int], ...] = ()
    _single: CompiledGraph | None = None

    @property
    def bank_proof_verified(self) -> bool:
        return all(p.verified for st in self.stages for p in st.bank_proofs)

    @property
    def num_allreduces(self) -> int:
        return sum(int(st.noc_enable) for st in self.stages)

    def stats(self) -> dict[str, Any]:
        n_insts = sum(sum(len(i) for i in st.insts) for st in self.stages)
        return {
            "name": self.name, "n_tiles": self.n_tiles, "stages": len(self.stages),
            "num_allreduces": self.num_allreduces, "dram_size": self.dram_size,
            "insts": n_insts, "bank_proof_verified": self.bank_proof_verified,
        }

    def _unpack_outputs(self, read: Callable[[int, int, int], bytes]) -> dict[str, np.ndarray]:
        """Outputs from read(tile, addr, nbytes). Split outputs are joined along their axis."""
        outs: dict[str, np.ndarray] = {}
        for nm in self.outputs:
            spec, axis = self.specs[nm], self.output_shard_axes[nm]
            shape = _tile_shape(spec.shape, axis, self.n_tiles)
            nbytes = int(math.prod(shape)) * spec.elem_bytes
            raws = [read(t, self.output_addrs[nm], nbytes) for t in range(self.n_tiles)]
            if axis is not None:
                parts = [unpack_array(raw, shape, spec.dtype) for raw in raws]
                outs[nm] = np.concatenate(parts, axis=axis)
                continue
            if any(raw != raws[0] for raw in raws[1:]):
                raise RuntimeError(f"Tile output divergence on replicated {nm!r}")
            outs[nm] = unpack_array(raws[0], spec.shape, spec.dtype)
        return outs

    def execute(
        self, backend: Any, inputs: dict[str, np.ndarray]
    ) -> tuple[dict[str, np.ndarray], ExecResult]:
        if isinstance(backend, (VeltaBackend, SimMeshBackend, VerilatorMeshBackend)):
            check_backend_cfg(self.cfg, backend)
        if self.n_tiles == 1 and isinstance(backend, VeltaBackend):
            assert self._single is not None
            return self._single.execute(backend, inputs)
        if not isinstance(backend, (SimMeshBackend, VerilatorMeshBackend)):
            raise TypeError(f"Unsupported backend {type(backend).__name__}")
        if backend.n_tiles != self.n_tiles:
            raise ValueError(f"Backend n_tiles={backend.n_tiles} != compiled {self.n_tiles}")
        packed = pack_inputs(self.name, self.inputs, self.specs, self.gather_bounds, inputs)
        return backend.run_compiled_mesh(self, packed)


class SimMeshBackend:
    """N-tile Python mesh backend [sim-mesh-*]: one TileSim per tile.

    The all-reduce sums tiles in FP32 with NumPy and rounds to BF16. Its modeled cost goes
    into `noc_cycles`, not `cycles`.
    """

    def __init__(
        self, n_tiles: int = 2, dram_mb: int = 64, cfg: TileConfig = RTL_EXACT_CFG
    ) -> None:
        bad_tiles = not is_int(n_tiles) or n_tiles not in (1, 2, 4)
        if bad_tiles or not is_int(dram_mb) or dram_mb <= 0:
            raise ValueError(f"Invalid SimMeshBackend({n_tiles!r}, {dram_mb!r})")
        self.n_tiles = n_tiles
        self.cfg = cfg
        self.tag = "[sim]" if n_tiles == 1 else f"[sim-mesh-{n_tiles}x]"
        self.tiles = [TileSim(dram_mb=dram_mb, cfg=cfg) for _ in range(n_tiles)]

    def run_compiled_mesh(
        self, cm: CompiledMesh, packed: dict[str, bytes]
    ) -> tuple[dict[str, np.ndarray], ExecResult]:
        for t, tile in enumerate(self.tiles):
            if cm.dram_size > len(tile.dram):
                raise MemoryError(f"Tile {t} needs {cm.dram_size}B DRAM")
            for addr, blob in cm.static_writes[t]:
                tile.dram_write(addr, blob)
            for nm, raw in packed.items():
                for addr in cm.input_addrs[nm][t]:
                    tile.dram_write(addr, raw)
        cycles = noc = insts = dma = mac = vec = overlap = conflicts = 0
        energy = 0.0
        for st in cm.stages:
            stats = [tile.run(st.programs[t]) for t, tile in enumerate(self.tiles)]
            # Tiles run side by side: time is the slowest tile's, counts add up.
            cycles += max(s.total_cycles for s in stats)
            dma += max(s.dma_busy_cycles for s in stats)
            mac += max(s.mac_busy_cycles for s in stats)
            vec += max(s.vec_busy_cycles for s in stats)
            insts += sum(s.insts_executed for s in stats)
            overlap += sum(s.overlap_cycles for s in stats)
            conflicts += sum(s.bank_conflicts for s in stats)
            energy += sum(s.energy_mj for s in stats)
            if st.noc_enable:
                self._all_reduce(st)
                noc += 1 if st.vec_len == 0 else st.vec_len * (4 * self.n_tiles - 1) + 1
        outs = cm._unpack_outputs(lambda t, a, n: self.tiles[t].dram_read(a, n))
        res = ExecResult(
            self.tag, cycles, insts, dma_cycles=dma, overlap_cycles=overlap,
            bank_conflicts=conflicts, energy_mj=energy, mac_cycles=mac, vec_cycles=vec,
            noc_cycles=noc,
        )
        return outs, res

    def _all_reduce(self, st: MeshStage) -> None:
        """Sum vec_len bf16 values at src_sram over the tiles in fp32, and write the bf16
        sum to dst_sram on every tile."""
        if st.vec_len == 0:
            return
        nbytes = st.vec_len * 2
        parts = [bytes(tile.sram[st.src_sram : st.src_sram + nbytes]) for tile in self.tiles]
        acc = bf16_bytes_to_f32(parts[0], (st.vec_len,))
        for part in parts[1:]:
            acc = (acc + bf16_bytes_to_f32(part, (st.vec_len,))).astype(np.float32)
        total = f32_to_bf16_bytes(acc)
        for tile in self.tiles:
            tile.sram[st.dst_sram : st.dst_sram + nbytes] = total


def _parse_mesh_result(stdout: str) -> dict[str, str]:
    """key=value pairs from the MESH_RESULT lines of the Verilator mesh binary."""
    kv: dict[str, str] = {}
    for line in stdout.splitlines():
        if not line.startswith("MESH_RESULT "):
            continue
        for tok in line.split()[1:]:
            if "=" in tok:
                key, value = tok.split("=", 1)
                kv[key] = value
    return kv


class VerilatorMeshBackend:
    """Drives Vvelta_mesh (2x) / Vvelta_mesh4 (4x) RTL via --run-dir [verilator-mesh-*]."""

    def __init__(
        self, mesh_bin: str | Path, n_tiles: int = 2, cfg: TileConfig = RTL_EXACT_CFG, *,
        timeout_s: float = 300.0,
    ) -> None:
        if not is_int(n_tiles) or n_tiles not in (2, 4):
            raise ValueError(f"VerilatorMeshBackend requires n_tiles in (2, 4), got {n_tiles!r}")
        rtl = RTL_EXACT_CFG
        if (cfg.sram_kb, cfg.sram_banks) != (rtl.sram_kb, rtl.sram_banks):
            raise ValueError(
                f"VerilatorMeshBackend requires RTL SRAM ({rtl.sram_kb}KB, {rtl.sram_banks} "
                f"banks), got ({cfg.sram_kb}KB, {cfg.sram_banks} banks)"
            )
        path = Path(mesh_bin)
        if not path.is_file():
            raise FileNotFoundError(f"Verilator mesh binary not found: {path}")
        if not os.access(path, os.X_OK):
            raise PermissionError(f"Verilator mesh binary is not executable: {path}")
        self.mesh_bin = path
        self.n_tiles = n_tiles
        self.cfg = cfg
        self.timeout_s = float(timeout_s)
        self.tag = f"[verilator-mesh-{n_tiles}x]"

    def run_compiled_mesh(
        self, cm: CompiledMesh, packed: dict[str, bytes]
    ) -> tuple[dict[str, np.ndarray], ExecResult]:
        # The binary writes back DRAM [lo, hi), which covers every output.
        ends = []
        for nm in cm.outputs:
            nbytes = _tile_nbytes(cm.specs[nm], cm.output_shard_axes[nm], self.n_tiles)
            ends.append(cm.output_addrs[nm] + nbytes)
        lo = min(cm.output_addrs[nm] for nm in cm.outputs)
        hi = max(ends)
        with tempfile.TemporaryDirectory(prefix="velta_mesh_") as tmp:
            run_dir = Path(tmp)
            for t in range(self.n_tiles):
                dram = bytearray(cm.dram_size)
                for addr, blob in cm.static_writes[t]:
                    dram[addr : addr + len(blob)] = blob
                for nm, raw in packed.items():
                    for addr in cm.input_addrs[nm][t]:
                        dram[addr : addr + len(raw)] = raw
                (run_dir / f"dram_t{t}.bin").write_bytes(dram)
            plan = [str(len(cm.stages))]
            for st in cm.stages:
                plan.append(f"{int(st.noc_enable)} {st.src_sram} {st.dst_sram} {st.vec_len}")
            plan.append(f"{lo} {hi - lo}")
            for s, st in enumerate(cm.stages):
                for t in range(self.n_tiles):
                    (run_dir / f"s{s}_t{t}.vbin").write_bytes(st.programs[t])
            (run_dir / "plan.txt").write_text("\n".join(plan) + "\n")
            cmd = [str(self.mesh_bin), "--run-dir", str(run_dir)]
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=self.timeout_s, check=False
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Verilator mesh failed rc={proc.returncode}:\n{proc.stdout}\n{proc.stderr}"
                )
            kv = _parse_mesh_result(proc.stdout)
            if kv.get("tag") != self.tag or int(kv.get("oob_errs", "1")) != 0:
                raise RuntimeError(f"Unexpected Verilator mesh result: {proc.stdout.strip()}")
            out_bufs = [(run_dir / f"out_t{t}.bin").read_bytes() for t in range(self.n_tiles)]
        outs = cm._unpack_outputs(lambda t, a, n: out_bufs[t][a - lo : a - lo + n])
        n_insts = sum(sum(len(i) for i in st.insts) for st in cm.stages)
        res = ExecResult(
            self.tag, int(kv["cycles"]), n_insts, overlap_cycles=int(kv["overlap"]),
            bank_conflicts=int(kv["bank_conflicts"]), noc_cycles=int(kv["noc_cycles"]),
        )
        return outs, res


# --- Sharding plan ---


def _merge_shard(
    out: TensorSpec, a: str, a_axis: int | None, b: str, b_axis: int | None, g: IRGraph,
    allow_slice: bool = False,
) -> tuple[int | None, tuple[str, int] | None]:
    """The split axis of a broadcasting binary op's output, from its operands' axes.

    Returns (axis, slice). slice is (operand, its axis) when a replicated const or weight
    operand must be cut per tile to line up with the split operand.
    """

    def out_axis(name: str, axis: int | None) -> int | None:
        return None if axis is None else axis + out.ndim - g.spec(name).ndim

    oa, ob = out_axis(a, a_axis), out_axis(b, b_axis)
    if oa == ob:
        return oa, None
    if oa is not None and ob is not None:
        raise ValueError(f"Incompatible shard axes {oa}/{ob} for {out.name!r}")
    axis, rep = (oa, b) if oa is not None else (ob, a)
    rep_spec = g.spec(rep)
    rep_axis = axis - (out.ndim - rep_spec.ndim)
    if rep_axis < 0 or rep_spec.shape[rep_axis] == 1:
        return axis, None  # the replicated operand broadcasts along the split axis
    can_slice = allow_slice and rep_spec.role in ("const", "weight")
    if can_slice and rep_spec.shape[rep_axis] == out.shape[axis]:
        return axis, (rep, rep_axis)
    raise ValueError(f"Cannot mix sharded axis {axis} with replicated {rep!r} in {out.name!r}")


def _view_axis(
    in_shape: tuple[int, ...], out_shape: tuple[int, ...], axis: int | None, n_tiles: int
) -> int | None:
    """The split axis after a view: the one with as many elements before it as before."""
    if axis is None:
        return None
    before = math.prod(in_shape[:axis])
    for k in range(len(out_shape)):
        if math.prod(out_shape[:k]) == before and out_shape[k] % n_tiles == 0:
            return k
    raise ValueError(f"view {in_shape}->{out_shape} breaks sharding on axis {axis}")


def _propagate_axis(
    g: IRGraph, nd: IRNode, axes: dict[str, int | None],
    const_slices: dict[tuple[str, str], int], n_tiles: int,
) -> None:
    """Set axes[nd.output], the split axis of a node's output. Not for linear nodes."""
    out = g.spec(nd.output)
    x = nd.inputs[0]
    if nd.op == "alu" and len(nd.inputs) == 2:
        y = nd.inputs[1]
        axis, cut = _merge_shard(out, x, axes[x], y, axes[y], g, allow_slice=True)
        axes[nd.output] = axis
        if cut is not None:
            const_slices[(nd.output, cut[0])] = cut[1]
    elif nd.op in ("alu", "sfu"):
        axes[nd.output] = axes[x]
    elif nd.op == "reduce":
        x_axis, axis = axes[x], nd.attrs["axis"]
        if x_axis == axis:
            raise ValueError(f"Cannot reduce({nd.attrs['op']!r}) across sharded axis {axis}")
        if x_axis is None or nd.attrs["keepdim"] or x_axis < axis:
            axes[nd.output] = x_axis
        else:
            axes[nd.output] = x_axis - 1
    elif nd.op == "gemm":
        a, b = nd.inputs
        a_matrix_split = axes[a] is not None and axes[a] >= g.spec(a).ndim - 2
        b_matrix_split = axes[b] is not None and axes[b] >= g.spec(b).ndim - 2
        if a_matrix_split or b_matrix_split:
            raise ValueError("gemm cannot shard matrix dims")
        axes[nd.output], _ = _merge_shard(out, a, axes[a], b, axes[b], g)
    elif nd.op == "view":
        axes[nd.output] = _view_axis(g.spec(x).shape, nd.attrs["shape"], axes[x], n_tiles)
    elif nd.op == "permute":
        axes[nd.output] = None if axes[x] is None else nd.attrs["dims"].index(axes[x])
    elif nd.op == "slice":
        if axes[x] == nd.attrs["axis"]:
            raise ValueError(f"Cannot slice along sharded axis {nd.attrs['axis']}")
        axes[nd.output] = axes[x]
    elif nd.op == "cat":
        found = {axes[t] for t in nd.inputs}
        if len(found) != 1 or next(iter(found)) == nd.attrs["axis"]:
            raise ValueError(f"Invalid cat along axis {nd.attrs['axis']}")
        axes[nd.output] = next(iter(found))
    elif nd.op == "gather":
        if any(axes[t] is not None for t in nd.inputs):
            raise ValueError("gather does not support sharded operands")
        axes[nd.output] = None


def _fusable_bias(
    g: IRGraph, nodes: list[IRNode], i: int, uses: dict[str, int]
) -> IRNode | None:
    """The node after the row-split linear nodes[i], if all it does is add a bias.

    The linear's output must have no other use, and the bias must be a const or weight
    of shape [N] or [1, N].
    """
    nd = nodes[i]
    if i + 1 >= len(nodes) or uses.get(nd.output, 0) != 1 or nd.output in g.outputs:
        return None
    nxt = nodes[i + 1]
    if nxt.op != "alu" or nxt.attrs["op"] != "add" or nd.output not in nxt.inputs:
        return None
    bias = g.spec(nxt.inputs[1] if nxt.inputs[0] == nd.output else nxt.inputs[0])
    n_out = g.spec(nd.inputs[1]).shape[0]
    if bias.role not in ("const", "weight") or bias.shape not in ((n_out,), (1, n_out)):
        return None
    if g.spec(nxt.output).shape != g.spec(nd.output).shape:
        return None
    return nxt


def _plan_stages(
    g: IRGraph, nodes: list[IRNode], n_tiles: int, shard: dict[str, str],
    overrides: dict[str, str], uses: dict[str, int], sram_bytes: int,
) -> tuple[dict[str, int | None], dict[tuple[str, str], int], list[_Stage]]:
    """Track the split axis of every tensor, and cut the nodes into stages.

    Returns (split axis per tensor, const slices, stages). Each row-split linear ends a
    stage, and its output (or its bias add's output) is all-reduced.
    """
    axes: dict[str, int | None] = {nm: None for nm in (*g.inputs, *g.weights, *g.consts)}
    const_slices: dict[tuple[str, str], int] = {}
    stages: list[_Stage] = []
    cur: list[IRNode] = []
    i = 0
    while i < len(nodes):
        nd = nodes[i]
        i += 1
        if nd.op != "linear":
            _propagate_axis(g, nd, axes, const_slices, n_tiles)
            cur.append(nd)
            continue
        x, w = nd.inputs
        mode = shard.get(w)
        x_axis = axes[x]
        if mode is None:
            if x_axis == g.spec(x).ndim - 1:
                raise ValueError(f"Unsharded linear {w!r} cannot consume sharded axis {x_axis}")
            axes[nd.output] = x_axis
            cur.append(nd)
            continue
        if mode == "col":
            if x_axis is not None:
                raise ValueError(f"Col-sharded linear {w!r} requires replicated input")
            axes[nd.output] = g.spec(nd.output).ndim - 1
            cur.append(nd)
            continue
        fmt = linear_fmt(nd, g.spec(w), overrides)
        k_shard = g.spec(w).shape[1] // n_tiles
        if x_axis != g.spec(x).ndim - 1 or (fmt in ("mx4", "mx8") and k_shard % GROUP_SIZE != 0):
            raise ValueError(
                f"Invalid row-sharded linear {w!r} (sx={x_axis}, fmt={fmt}, K_shard={k_shard})"
            )
        bias_add = _fusable_bias(g, nodes, i - 1, uses)
        cur.append(nd)
        if bias_add is None:
            fused, reduced = None, nd.output
        else:
            fused, reduced = (nd, bias_add, fmt), bias_add.output
            cur.append(bias_add)
            i += 1
        spec = g.spec(reduced)
        if spec.dtype != "bf16" or spec.numel > 0xFFFF or spec.nbytes > sram_bytes:
            raise ValueError(
                f"AllReduce tensor {reduced!r} ({spec}) incompatible with BF16 Ring NoC / SRAM"
            )
        axes[nd.output] = None
        axes[reduced] = None
        stages.append((cur, reduced, fused))
        cur = []
    if cur:
        stages.append((cur, None, None))
    return axes, const_slices, stages


def _stage_io(g: IRGraph, stages: list[_Stage]) -> tuple[list[list[str]], list[list[str]]]:
    """Per stage: the tensors it reads from earlier stages or graph inputs, and the tensors
    it must output (its all-reduce tensor, then what later stages and the graph read)."""
    inputs: list[list[str]] = []
    outputs: list[list[str]] = [[] for _ in stages]
    made_in: dict[str, int] = {}
    for s, (stage_nodes, reduced, _) in enumerate(stages):
        local: set[str] = set()
        external: list[str] = []
        for nd in stage_nodes:
            for x in nd.inputs:
                from_outside = x not in local and x not in g.weights and x not in g.consts
                if from_outside and x not in external:
                    external.append(x)
            local.add(nd.output)
            made_in[nd.output] = s
        inputs.append(external)
        if reduced is not None:
            outputs[s].append(reduced)
    for nm in [x for ext in inputs for x in ext] + list(g.outputs):
        if nm in made_in and nm not in outputs[made_in[nm]]:
            outputs[made_in[nm]].append(nm)
    return inputs, outputs


def _emit_tile(
    g: IRGraph, src: IRGraph, nd: IRNode, r: int, n_tiles: int, shard: dict[str, str],
    axes: dict[str, int | None], const_slices: dict[tuple[str, str], int],
) -> None:
    """Add node `nd` of `src` to tile r's graph `g`, slicing split weights and consts."""
    inps: list[str] = []
    for k, x in enumerate(nd.inputs):
        if x not in src.weights and x not in src.consts:
            inps.append(x)
            continue
        split_weight = nd.op == "linear" and k == 1 and x in shard
        if split_weight:
            axis = 0 if shard[x] == "col" else 1
        else:
            axis = const_slices.get((nd.output, x))
        name = x if (split_weight or axis is None) else f"{x}__sh{axis}"
        if name not in g.tensors:
            spec = src.spec(x)
            data = src.weights[x] if spec.role == "weight" else src.consts[x]
            if axis is not None:
                data = _shard_slice(data, axis, r, n_tiles)
            if spec.role == "weight":
                g.weight(name, data, fmt=spec.fmt or "bf16", dtype=spec.dtype)
            else:
                g.const(name, data, dtype=spec.dtype)
        inps.append(name)
    dt, a, nm = src.spec(nd.output).dtype, nd.attrs, nd.output
    if nd.op == "linear":
        g.linear(inps[0], inps[1], fmt=a["fmt"], out_dtype=dt, name=nm)
    elif nd.op == "gemm":
        g.gemm(inps[0], inps[1], transpose_b=a["transpose_b"], out_dtype=dt, name=nm)
    elif nd.op == "alu":
        y = inps[1] if len(inps) == 2 else None
        g.alu(a["op"], inps[0], y, out_dtype=dt, name=nm)
    elif nd.op == "sfu":
        g.sfu(a["op"], inps[0], out_dtype=dt, name=nm)
    elif nd.op == "reduce":
        g.reduce(a["op"], inps[0], axis=a["axis"], keepdim=a["keepdim"], out_dtype=dt, name=nm)
    elif nd.op == "gather":
        g.gather(inps[0], inps[1], name=nm)
    elif nd.op == "view":
        g.view(inps[0], _tile_shape(a["shape"], axes[nm], n_tiles), name=nm)
    elif nd.op == "slice":
        g.slice(inps[0], a["axis"], a["start"], a["end"], step=a["step"], name=nm)
    elif nd.op == "permute":
        g.permute(inps[0], a["dims"], name=nm)
    elif nd.op == "cat":
        g.cat(inps, axis=a["axis"], name=nm)


def _stage_program(
    cg: CompiledGraph, prologue: list[Inst], reduced: str | None, reduced_bytes: int
) -> list[Inst]:
    """A tile's program for a stage: the prologue, the compiled body, and, when the stage
    ends in an all-reduce, a load of the tile's partial sum into SRAM at 0."""
    if prologue:
        # LOOP targets are absolute, so move them past the prologue.
        body = [loop(i.dst + len(prologue), i.dim0) if i.op == Op.LOOP else i for i in cg.insts]
    else:
        body = list(cg.insts)
    if reduced is not None:
        load_sum = dma_load(0, cg.plan.output_addrs[reduced], reduced_bytes, 0)
        body = body[:-1] + [load_sum, wait_dma(1), halt()]
    return prologue + body


# --- compile_mesh ---


class _MeshCompiler:
    """compile_mesh for 2 or 4 tiles: compile each stage once per tile, in order.

    Between stages, home[name][tile] is the DRAM address of a tensor's latest value on
    that tile, and the sum from the last all-reduce (`reduced`) waits in SRAM at 0.
    """

    def __init__(
        self, graph: IRGraph, n_tiles: int, shard: dict[str, str], cfg: TileConfig,
        overrides: dict[str, str], axes: dict[str, int | None],
        const_slices: dict[tuple[str, str], int],
    ) -> None:
        self.graph = graph
        self.n_tiles = n_tiles
        self.shard = shard
        self.cfg = cfg
        self.overrides = overrides
        self.axes = axes
        self.const_slices = const_slices
        self.sram_bytes = cfg.sram_kb * 1024
        self.stages: list[MeshStage] = []
        self.static_writes: tuple[list[tuple[int, bytes]], ...] = tuple(
            [] for _ in range(n_tiles)
        )
        self.input_addrs = {nm: tuple([] for _ in range(n_tiles)) for nm in graph.inputs}
        self.home: dict[str, list[int]] = {}
        self.prev_outputs: list[dict[str, int]] = [{} for _ in range(n_tiles)]
        self.dram_base = 0
        self.reduced: str | None = None
        self.reduced_bytes = 0

    def tile_graph(
        self, s: int, r: int, stage: _Stage, inputs: list[str], outputs: list[str]
    ) -> IRGraph:
        """Stage s for tile r as an IRGraph, with split weights cut to the tile's part."""
        stage_nodes, _, fused = stage
        g = self.graph
        tg = IRGraph(f"{g.name}_s{s}_t{r}")
        for nm in inputs:
            shape = _tile_shape(g.spec(nm).shape, self.axes[nm], self.n_tiles)
            tg.input(nm, shape, g.spec(nm).dtype)
        for nd in stage_nodes:
            if fused is not None and r > 0 and nd is fused[1]:
                continue  # only tile 0 adds the bias, so the all-reduce adds it once
            if fused is not None and r > 0 and nd is fused[0]:
                # With no bias add, the linear's output takes the add's name.
                _, bias_add, fmt = fused
                x, w = nd.inputs
                if w not in tg.tensors:
                    w_part = _shard_slice(g.weights[w], 1, r, self.n_tiles)
                    tg.weight(w, w_part, fmt=fmt, dtype=g.spec(w).dtype)
                out_dtype = g.spec(bias_add.output).dtype
                tg.linear(x, w, fmt=fmt, out_dtype=out_dtype, name=bias_add.output)
                continue
            _emit_tile(tg, g, nd, r, self.n_tiles, self.shard, self.axes, self.const_slices)
        tg.mark_output(*outputs)
        return tg

    def compile_stage(self, s: int, stage: _Stage, inputs: list[str], outputs: list[str]) -> None:
        _, reduced, fused = stage
        cgs = []
        for r in range(self.n_tiles):
            tg = self.tile_graph(s, r, stage, inputs, outputs)
            overrides = None
            if self.overrides:
                overrides = self.overrides
                if fused is not None and r > 0:
                    overrides = {**self.overrides, fused[1].output: fused[2]}
            cg = compile_graph(tg, cfg=self.cfg, fmt_overrides=overrides, dram_base=self.dram_base)
            cgs.append(cg)
        reduced_bytes = self.graph.spec(reduced).nbytes if reduced is not None else 0
        programs = []
        for r, cg in enumerate(cgs):
            prologue = self._prologue(r, cg, inputs)
            programs.append(_stage_program(cg, prologue, reduced, reduced_bytes))
            statics = cg.plan.qgraph.static_blobs.items()
            self.static_writes[r].extend((cg.plan.dram_addrs[nm], blob) for nm, blob in statics)
            for nm in outputs:
                if nm != reduced:
                    self.home.setdefault(nm, [0] * self.n_tiles)[r] = cg.plan.output_addrs[nm]
            self.prev_outputs[r] = dict(cg.plan.output_addrs)
        vec_len = self.graph.spec(reduced).numel if reduced is not None else 0
        label = f"Mesh stage {s}"
        self.stages.append(_verified_stage(programs, self.cfg, label, reduced is not None, vec_len))
        self.dram_base = align(max(cg.dram_used for cg in cgs))
        self.reduced, self.reduced_bytes = reduced, reduced_bytes

    def _prologue(self, r: int, cg: CompiledGraph, inputs: list[str]) -> list[Inst]:
        """Instructions that put stage inputs where tile r's compiled program expects them."""
        prologue: list[Inst] = []
        if self.reduced is not None:
            # Store the last all-reduce sum from SRAM 0 to where this stage reads it.
            prev_addr = self.prev_outputs[r].get(self.reduced, 0)
            addr = cg.plan.dram_addrs.get(self.reduced, prev_addr)
            prologue += [dma_store(0, addr, self.reduced_bytes, 0), wait_dma(1)]
            self.home.setdefault(self.reduced, [0] * self.n_tiles)[r] = addr
        for nm in inputs:
            if nm in self.graph.inputs:
                self.input_addrs[nm][r].append(cg.plan.dram_addrs[nm])
            elif nm != self.reduced:
                nbytes = cg.plan.qgraph.tensors[nm].nbytes
                dst = cg.plan.dram_addrs[nm]
                prologue += _copy_dram(self.home[nm][r], dst, nbytes, self.sram_bytes)
        return prologue

    def final_stage(self) -> None:
        """Store the last all-reduce sum, and move outputs that sit at different addresses
        on different tiles to one address."""
        g, n_tiles = self.graph, self.n_tiles
        spread = [
            o for o in g.outputs
            if o != self.reduced and o in self.home and len(set(self.home[o])) > 1
        ]
        if self.reduced is None and not spread:
            return
        final_addr: dict[str, int] = {}
        end = self.dram_base
        if self.reduced is not None:
            final_addr[self.reduced] = end
            end = align(end + self.reduced_bytes)
        for o in spread:
            final_addr[o] = end
            end = align(end + _tile_nbytes(g.spec(o), self.axes[o], n_tiles))
        programs = []
        for r in range(n_tiles):
            insts: list[Inst] = []
            if self.reduced is not None:
                addr = final_addr[self.reduced]
                insts += [dma_store(0, addr, self.reduced_bytes, 0), wait_dma(1)]
                self.home.setdefault(self.reduced, [0] * n_tiles)[r] = addr
            for o in spread:
                nbytes = _tile_nbytes(g.spec(o), self.axes[o], n_tiles)
                insts += _copy_dram(self.home[o][r], final_addr[o], nbytes, self.sram_bytes)
                self.home[o][r] = final_addr[o]
            programs.append(insts + [halt()])
        self.stages.append(_verified_stage(programs, self.cfg, "Final store stage"))
        self.dram_base = end


def _check_mesh_args(graph: IRGraph, n_tiles: int, shard: dict[str, str]) -> None:
    bad_tiles = not is_int(n_tiles) or n_tiles not in (1, 2, 4)
    if bad_tiles or not graph.outputs or (n_tiles > 1 and graph.states):
        raise ValueError(
            f"Invalid compile_mesh(n_tiles={n_tiles}, outputs={len(graph.outputs)}, "
            f"states={len(graph.states)})"
        )
    for wn, mode in shard.items():
        if wn not in graph.weights or mode not in ("col", "row"):
            raise ValueError(f"Invalid shard spec ({wn!r}: {mode!r})")
        ws = graph.spec(wn)
        split_dim = 0 if mode == "col" else 1
        if ws.ndim != 2 or (n_tiles > 1 and ws.shape[split_dim] % n_tiles != 0):
            raise ValueError(
                f"Weight {wn!r} shape {ws.shape} invalid for {mode!r} shard on {n_tiles} tiles"
            )


def _compile_one_tile(
    graph: IRGraph, cfg: TileConfig, fmt_overrides: dict[str, str] | None
) -> CompiledMesh:
    cg = compile_graph(graph, cfg=cfg, fmt_overrides=fmt_overrides)
    plan = cg.plan
    blobs = (*plan.qgraph.static_blobs.items(), *plan.qgraph.init_state_blobs.items())
    return CompiledMesh(
        name=graph.name, n_tiles=1, cfg=cfg,
        stages=[MeshStage((cg.program,), (cg.insts,), (cg.bank_proof,))],
        inputs=list(graph.inputs), outputs=list(graph.outputs), specs=dict(graph.tensors),
        input_addrs={nm: ([plan.dram_addrs[nm]],) for nm in graph.inputs},
        output_addrs={nm: plan.output_addrs[nm] for nm in graph.outputs},
        output_shard_axes={nm: None for nm in graph.outputs},
        static_writes=([(plan.dram_addrs[nm], blob) for nm, blob in blobs],),
        dram_size=max(64, cg.dram_used), gather_bounds=tuple(plan.qgraph.gather_bounds),
        _single=cg,
    )


def compile_mesh(
    graph: IRGraph, n_tiles: int, shard: dict[str, str], cfg: TileConfig = RTL_EXACT_CFG,
    fmt_overrides: dict[str, str] | None = None,
) -> CompiledMesh:
    """Split an IRGraph across 1, 2, or 4 tiles, with an all-reduce after each row split.

    `shard` maps weight names to "col" (split output features) or "row" (split input
    features). Other weights are copied to every tile.
    """
    _check_mesh_args(graph, n_tiles, shard)
    if n_tiles == 1:
        return _compile_one_tile(graph, cfg, fmt_overrides)
    live = live_tensors(graph)
    nodes = [nd for nd in graph.nodes if nd.output in live]
    produced = {nd.output for nd in nodes}
    if any(o not in produced for o in graph.outputs):
        raise ValueError("All mesh outputs must be produced by IR nodes")
    uses: dict[str, int] = {o: 1 for o in graph.outputs}
    for nd in nodes:
        for k, x in enumerate(nd.inputs):
            if x in shard and not (nd.op == "linear" and k == 1):
                raise ValueError(f"Sharded weight {x!r} only valid in linear (got {nd.op})")
            uses[x] = uses.get(x, 0) + 1
    overrides = dict(fmt_overrides or {})
    sram_bytes = cfg.sram_kb * 1024
    axes, const_slices, stages = _plan_stages(
        graph, nodes, n_tiles, shard, overrides, uses, sram_bytes
    )
    stage_inputs, stage_outputs = _stage_io(graph, stages)
    mc = _MeshCompiler(graph, n_tiles, shard, cfg, overrides, axes, const_slices)
    for s, stage in enumerate(stages):
        mc.compile_stage(s, stage, stage_inputs[s], stage_outputs[s])
    mc.final_stage()
    return CompiledMesh(
        name=graph.name, n_tiles=n_tiles, cfg=cfg, stages=mc.stages,
        inputs=list(graph.inputs), outputs=list(graph.outputs), specs=dict(graph.tensors),
        input_addrs=mc.input_addrs, output_addrs={o: mc.home[o][0] for o in graph.outputs},
        output_shard_axes={nm: axes[nm] for nm in graph.outputs},
        static_writes=mc.static_writes, dram_size=max(64, mc.dram_base),
        gather_bounds=tuple(gather_bounds(graph, nodes)),
    )
