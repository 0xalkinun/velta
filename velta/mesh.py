"""Minimal declarative tensor-parallel compiler & multi-tile Ring NoC MeshBackend."""

from __future__ import annotations

from dataclasses import dataclass
import math, os, subprocess, tempfile
from pathlib import Path
from typing import Any
import numpy as np

from velta.compiler import BankProof, CompiledGraph, _align, _pack_arr, _unpack_arr, compile_graph, verify_zero_bank_conflicts
from velta.ir import IRGraph, IRNode, TensorSpec
from velta.isa import Inst, Op, dma_load, dma_store, encode_program, halt, loop, wait_dma
from velta.quant import GROUP_SIZE, bf16_bytes_to_f32, f32_to_bf16_bytes
from velta.runtime import ExecResult, VeltaBackend
from velta.sim import RTL_EXACT_CFG, TileConfig, TileSim

_slice_ax = lambda a, ax, r, nt: np.ascontiguousarray(a[(slice(None),) * ax + (slice(r * (a.shape[ax] // nt), (r + 1) * (a.shape[ax] // nt)),)])
_tshape = lambda sh, ax, nt: sh if ax is None else (*sh[:ax], sh[ax] // nt, *sh[ax + 1 :])
_copy_dram = lambda s, d, nb, sb: [i for o in range(0, nb, sb) for n in (min(sb, nb - o),) for i in (dma_load(0, s + o, n, 0), wait_dma(1), dma_store(0, d + o, n, 0), wait_dma(1))]
_is_int = lambda v: isinstance(v, int) and not isinstance(v, bool)


def _make_stage(insts: list[list[Inst]], cfg: TileConfig, lbl: str, noc: bool = False, vlen: int = 0) -> MeshStage:
    pfs = [verify_zero_bank_conflicts(ins, cfg) for ins in insts]
    for r, pf in enumerate(pfs):
        if not pf.verified: raise RuntimeError(f"{lbl} tile {r} bank proof failed: {pf.detail}")
    return MeshStage(tuple(encode_program(i) for i in insts), tuple(insts), tuple(pfs), noc, 0, 0, vlen)


@dataclass(frozen=True)
class MeshStage:
    programs: tuple[bytes, ...]; insts: tuple[list[Inst], ...]; bank_proofs: tuple[BankProof, ...]
    noc_enable: bool = False; src_sram: int = 0; dst_sram: int = 0; vec_len: int = 0


@dataclass
class CompiledMesh:
    name: str; n_tiles: int; cfg: TileConfig; stages: list[MeshStage]; inputs: list[str]; outputs: list[str]
    specs: dict[str, TensorSpec]; input_addrs: dict[str, tuple[list[int], ...]]; output_addrs: dict[str, int]
    output_shard_axes: dict[str, int | None]; static_writes: tuple[list[tuple[int, bytes]], ...]
    dram_size: int; gather_bounds: tuple[tuple[str, int], ...] = (); _single: CompiledGraph | None = None

    @property
    def bank_proof_verified(self) -> bool: return all(p.verified for st in self.stages for p in st.bank_proofs)
    @property
    def num_allreduces(self) -> int: return sum(int(st.noc_enable) for st in self.stages)

    def stats(self) -> dict[str, Any]:
        return {"name": self.name, "n_tiles": self.n_tiles, "stages": len(self.stages), "num_allreduces": self.num_allreduces,
                "dram_size": self.dram_size, "insts": sum(sum(len(i) for i in s.insts) for s in self.stages), "bank_proof_verified": self.bank_proof_verified}

    def _pack_inputs(self, inputs: dict[str, np.ndarray]) -> dict[str, bytes]:
        for nm in self.inputs:
            if nm not in inputs: raise KeyError(f"Missing required input {nm!r} for mesh graph {self.name!r}")
            sp, arr = self.specs[nm], np.asarray(inputs[nm])
            if tuple(arr.shape) != sp.shape: raise ValueError(f"Input {nm!r} shape mismatch: expected {sp.shape}, got {tuple(arr.shape)}")
        for idx_nm, v_rows in self.gather_bounds:
            arr = np.asarray(inputs[idx_nm])
            if np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.bool_):
                raise TypeError(f"Gather index {idx_nm!r} must be integer, got {arr.dtype}")
            if arr.size and (int(arr.min()) < 0 or int(arr.max()) >= v_rows):
                raise IndexError(f"Gather index {idx_nm!r} OOB [0, {v_rows}): min={arr.min()}, max={arr.max()}")
        packed: dict[str, bytes] = {}
        for nm in self.inputs:
            sp, arr = self.specs[nm], np.asarray(inputs[nm])
            if sp.dtype == "u32" and (np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.bool_) or (arr.size and int(arr.min()) < 0)):
                raise ValueError(f"u32 input {nm!r} must be non-negative integers")
            packed[nm] = _pack_arr(arr, sp.dtype)
        return packed

    def _unpack_outputs(self, reader: Any) -> dict[str, np.ndarray]:
        outs: dict[str, np.ndarray] = {}
        for nm in self.outputs:
            sp, ax = self.specs[nm], self.output_shard_axes[nm]
            tsh = _tshape(sp.shape, ax, self.n_tiles)
            raws = [reader(t, self.output_addrs[nm], int(math.prod(tsh)) * sp.elem_bytes) for t in range(self.n_tiles)]
            if ax is None:
                if any(r != raws[0] for r in raws[1:]): raise RuntimeError(f"Tile output divergence on replicated {nm!r}")
                outs[nm] = _unpack_arr(raws[0], sp.shape, sp.dtype)
            else: outs[nm] = np.concatenate([_unpack_arr(r, tsh, sp.dtype) for r in raws], axis=ax)
        return outs

    def execute(self, backend: Any, inputs: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], ExecResult]:
        if isinstance(backend, (VeltaBackend, SimMeshBackend, VerilatorMeshBackend)):
            if (self.cfg.sram_kb, self.cfg.sram_banks) != (backend.cfg.sram_kb, backend.cfg.sram_banks):
                raise ValueError(f"Backend SRAM ({backend.cfg.sram_kb}KB, {backend.cfg.sram_banks} banks) != compiled ({self.cfg.sram_kb}KB, {self.cfg.sram_banks} banks)")
        if self.n_tiles == 1 and isinstance(backend, VeltaBackend):
            assert self._single is not None
            return self._single.execute(backend, inputs)
        if not isinstance(backend, (SimMeshBackend, VerilatorMeshBackend)): raise TypeError(f"Unsupported backend {type(backend).__name__}")
        if backend.n_tiles != self.n_tiles: raise ValueError(f"Backend n_tiles={backend.n_tiles} != compiled {self.n_tiles}")
        return backend.run_compiled_mesh(self, self._pack_inputs(inputs))


class SimMeshBackend:
    """Cycle-accurate N-tile Python mesh + 0-ULP Ring NoC AllReduce backend [sim-mesh-*]."""
    def __init__(self, n_tiles: int = 2, dram_mb: int = 64, cfg: TileConfig = RTL_EXACT_CFG) -> None:
        if not _is_int(n_tiles) or n_tiles not in (1, 2, 4) or not _is_int(dram_mb) or dram_mb <= 0: raise ValueError(f"Invalid SimMeshBackend({n_tiles!r}, {dram_mb!r})")
        self.n_tiles, self.cfg, self.tag = n_tiles, cfg, ("[sim]" if n_tiles == 1 else f"[sim-mesh-{n_tiles}x]")
        self.tiles = [TileSim(dram_mb=dram_mb, cfg=cfg) for _ in range(n_tiles)]

    def run_compiled_mesh(self, cm: CompiledMesh, packed: dict[str, bytes]) -> tuple[dict[str, np.ndarray], ExecResult]:
        for t, tile in enumerate(self.tiles):
            if cm.dram_size > len(tile.dram): raise MemoryError(f"Tile {t} needs {cm.dram_size}B DRAM")
            for a, b in cm.static_writes[t]: tile.dram_write(a, b)
            for nm, raw in packed.items():
                for a in cm.input_addrs[nm][t]: tile.dram_write(a, raw)
        cyc = noc = insts = dma = mac = vec = ovl = bc = 0; energy = 0.0
        for st in cm.stages:
            sts = [tile.run(st.programs[t]) for t, tile in enumerate(self.tiles)]
            cyc += max(s.total_cycles for s in sts); dma += max(s.dma_busy_cycles for s in sts)
            mac += max(s.mac_busy_cycles for s in sts); vec += max(s.vec_busy_cycles for s in sts)
            insts += sum(s.insts_executed for s in sts); ovl += sum(s.overlap_cycles for s in sts)
            bc += sum(s.bank_conflicts for s in sts); energy += sum(s.energy_mj for s in sts)
            if st.noc_enable:
                nb = st.vec_len * 2
                if st.vec_len > 0:
                    acc = bf16_bytes_to_f32(bytes(self.tiles[0].sram[st.src_sram : st.src_sram + nb]), (st.vec_len,))
                    for tile in self.tiles[1:]: acc = (acc + bf16_bytes_to_f32(bytes(tile.sram[st.src_sram : st.src_sram + nb]), (st.vec_len,))).astype(np.float32)
                    red = f32_to_bf16_bytes(acc)
                    for tile in self.tiles: tile.sram[st.dst_sram : st.dst_sram + nb] = red
                noc += 1 if st.vec_len == 0 else st.vec_len * (4 * self.n_tiles - 1) + 1
        return cm._unpack_outputs(lambda t, a, n: self.tiles[t].dram_read(a, n)), ExecResult(
            self.tag, cyc, insts, dma, ovl, bc, energy_mj=energy, mac_cycles=mac, vec_cycles=vec, noc_cycles=noc)


class VerilatorMeshBackend:
    """Drives Vvelta_mesh (2x) / Vvelta_mesh4 (4x) RTL via --run-dir [verilator-mesh-*]."""
    def __init__(self, mesh_bin: str | Path, n_tiles: int = 2, cfg: TileConfig = RTL_EXACT_CFG, *, timeout_s: float = 300.0) -> None:
        if not _is_int(n_tiles) or n_tiles not in (2, 4): raise ValueError(f"VerilatorMeshBackend requires n_tiles in (2, 4), got {n_tiles!r}")
        if (cfg.sram_kb, cfg.sram_banks) != (RTL_EXACT_CFG.sram_kb, RTL_EXACT_CFG.sram_banks):
            raise ValueError(f"VerilatorMeshBackend requires RTL SRAM ({RTL_EXACT_CFG.sram_kb}KB, {RTL_EXACT_CFG.sram_banks} banks), got ({cfg.sram_kb}KB, {cfg.sram_banks} banks)")
        bp = Path(mesh_bin)
        if not bp.is_file(): raise FileNotFoundError(f"Verilator mesh binary not found: {bp}")
        if not os.access(bp, os.X_OK): raise PermissionError(f"Verilator mesh binary is not executable: {bp}")
        self.mesh_bin, self.n_tiles, self.cfg, self.timeout_s, self.tag = bp, n_tiles, cfg, float(timeout_s), f"[verilator-mesh-{n_tiles}x]"

    def run_compiled_mesh(self, cm: CompiledMesh, packed: dict[str, bytes]) -> tuple[dict[str, np.ndarray], ExecResult]:
        lo = min(cm.output_addrs[n] for n in cm.outputs)
        hi = max(cm.output_addrs[n] + int(math.prod(_tshape(cm.specs[n].shape, cm.output_shard_axes[n], self.n_tiles))) * cm.specs[n].elem_bytes for n in cm.outputs)
        with tempfile.TemporaryDirectory(prefix="velta_mesh_") as td:
            tdp = Path(td)
            for t in range(self.n_tiles):
                buf = bytearray(cm.dram_size)
                for a, b in cm.static_writes[t]: buf[a : a + len(b)] = b
                for nm, raw in packed.items():
                    for a in cm.input_addrs[nm][t]: buf[a : a + len(raw)] = raw
                (tdp / f"dram_t{t}.bin").write_bytes(buf)
            lines = [str(len(cm.stages))] + [f"{int(st.noc_enable)} {st.src_sram} {st.dst_sram} {st.vec_len}" for st in cm.stages] + [f"{lo} {hi - lo}"]
            for s, st in enumerate(cm.stages):
                for t in range(self.n_tiles): (tdp / f"s{s}_t{t}.vbin").write_bytes(st.programs[t])
            (tdp / "plan.txt").write_text("\n".join(lines) + "\n")
            r = subprocess.run([str(self.mesh_bin), "--run-dir", str(tdp)], capture_output=True, text=True, timeout=self.timeout_s, check=False)
            if r.returncode != 0: raise RuntimeError(f"Verilator mesh failed rc={r.returncode}:\n{r.stdout}\n{r.stderr}")
            kv = dict(tok.split("=", 1) for ln in r.stdout.splitlines() if ln.startswith("MESH_RESULT ") for tok in ln.split()[1:] if "=" in tok)
            if kv.get("tag") != self.tag or int(kv.get("oob_errs", "1")) != 0: raise RuntimeError(f"Unexpected Verilator mesh result: {r.stdout.strip()}")
            out_bufs = [(tdp / f"out_t{t}.bin").read_bytes() for t in range(self.n_tiles)]
        return cm._unpack_outputs(lambda t, a, n: out_bufs[t][a - lo : a - lo + n]), ExecResult(
            self.tag, int(kv["cycles"]), sum(sum(len(i) for i in st.insts) for st in cm.stages),
            overlap_cycles=int(kv["overlap"]), bank_conflicts=int(kv["bank_conflicts"]), noc_cycles=int(kv["noc_cycles"]))


def _merge_shard(osp: TensorSpec, a: str, sa: int | None, b: str, sb: int | None, g: IRGraph, allow_slice: bool = False) -> tuple[int | None, tuple[str, int] | None]:
    oa, ob = (None if s is None else s + osp.ndim - g.spec(x).ndim for x, s in ((a, sa), (b, sb)))
    if oa == ob: return oa, None
    if oa is not None and ob is not None: raise ValueError(f"Incompatible shard axes {oa}/{ob} for {osp.name!r}")
    sh_o, rep = (oa, b) if oa is not None else (ob, a); assert sh_o is not None
    rsp = g.spec(rep); r_ax = sh_o - (osp.ndim - rsp.ndim)
    if r_ax < 0 or rsp.shape[r_ax] == 1: return sh_o, None
    if allow_slice and rsp.role in ("const", "weight") and rsp.shape[r_ax] == osp.shape[sh_o]: return sh_o, (rep, r_ax)
    raise ValueError(f"Cannot mix sharded axis {sh_o} with replicated {rep!r} in {osp.name!r}")


def _emit_tile(g: IRGraph, src: IRGraph, nd: IRNode, r: int, nt: int, shard: dict[str, str], sh_ax: dict[str, int | None], cslice: dict[tuple[str, str], int]) -> None:
    inps: list[str] = []
    for k, x in enumerate(nd.inputs):
        if x in src.weights or x in src.consts:
            is_sw = nd.op == "linear" and k == 1 and x in shard
            sax = (0 if shard[x] == "col" else 1) if is_sw else cslice.get((nd.output, x))
            tn = x if (is_sw or sax is None) else f"{x}__sh{sax}"
            if tn not in g.tensors:
                sp = src.spec(x); arr = _slice_ax(src.weights[x] if sp.role == "weight" else src.consts[x], sax, r, nt) if sax is not None else (src.weights[x] if sp.role == "weight" else src.consts[x])
                g.weight(tn, arr, fmt=sp.fmt or "bf16", dtype=sp.dtype) if sp.role == "weight" else g.const(tn, arr, dtype=sp.dtype)
            inps.append(tn)
        else: inps.append(x)
    dt, a, nm = src.spec(nd.output).dtype, nd.attrs, nd.output
    if nd.op == "linear": g.linear(inps[0], inps[1], fmt=a["fmt"], out_dtype=dt, name=nm)
    elif nd.op == "gemm": g.gemm(inps[0], inps[1], transpose_b=a["transpose_b"], out_dtype=dt, name=nm)
    elif nd.op == "alu": g.alu(a["op"], inps[0], inps[1] if len(inps) == 2 else None, out_dtype=dt, name=nm)
    elif nd.op == "sfu": g.sfu(a["op"], inps[0], out_dtype=dt, name=nm)
    elif nd.op == "reduce": g.reduce(a["op"], inps[0], axis=a["axis"], keepdim=a["keepdim"], out_dtype=dt, name=nm)
    elif nd.op == "gather": g.gather(inps[0], inps[1], name=nm)
    elif nd.op == "view": g.view(inps[0], _tshape(a["shape"], sh_ax[nm], nt), name=nm)
    elif nd.op == "slice": g.slice(inps[0], a["axis"], a["start"], a["end"], step=a["step"], name=nm)
    elif nd.op == "permute": g.permute(inps[0], a["dims"], name=nm)
    elif nd.op == "cat": g.cat(inps, axis=a["axis"], name=nm)


def compile_mesh(graph: IRGraph, n_tiles: int, shard: dict[str, str], cfg: TileConfig = RTL_EXACT_CFG, fmt_overrides: dict[str, str] | None = None) -> CompiledMesh:
    """Declaratively shard an IRGraph across 1, 2, or 4 tiles with automatic Ring NoC AllReduce."""
    if not _is_int(n_tiles) or n_tiles not in (1, 2, 4) or not graph.outputs or (n_tiles > 1 and graph.states):
        raise ValueError(f"Invalid compile_mesh(n_tiles={n_tiles}, outputs={len(graph.outputs)}, states={len(graph.states)})")
    for wn, mode in shard.items():
        if wn not in graph.weights or mode not in ("col", "row"): raise ValueError(f"Invalid shard spec ({wn!r}: {mode!r})")
        ws = graph.spec(wn)
        if ws.ndim != 2 or (n_tiles > 1 and ws.shape[0 if mode == "col" else 1] % n_tiles != 0):
            raise ValueError(f"Weight {wn!r} shape {ws.shape} invalid for {mode!r} shard on {n_tiles} tiles")
    if n_tiles == 1:
        cg = compile_graph(graph, cfg=cfg, fmt_overrides=fmt_overrides)
        return CompiledMesh(graph.name, 1, cfg, [MeshStage((cg.program,), (cg.insts,), (cg.bank_proof,))], list(graph.inputs), list(graph.outputs),
            dict(graph.tensors), {n: ([cg.plan.dram_addrs[n]],) for n in graph.inputs}, {n: cg.plan.output_addrs[n] for n in graph.outputs}, {n: None for n in graph.outputs},
            ([(cg.plan.dram_addrs[n], b) for n, b in (*cg.plan.qgraph.static_blobs.items(), *cg.plan.qgraph.init_state_blobs.items())],), max(64, cg.dram_used), tuple(cg.plan.qgraph.gather_bounds), cg)

    live = set(graph.outputs)
    for nd in reversed(graph.nodes):
        if nd.output in live: live.update(nd.inputs)
    nodes = [nd for nd in graph.nodes if nd.output in live]
    if any(o not in {nd.output for nd in nodes} for o in graph.outputs): raise ValueError("All mesh outputs must be produced by IR nodes")
    uses: dict[str, int] = {o: 1 for o in graph.outputs}
    for nd in nodes:
        for k, x in enumerate(nd.inputs):
            if x in shard and not (nd.op == "linear" and k == 1): raise ValueError(f"Sharded weight {x!r} only valid in linear (got {nd.op})")
            uses[x] = uses.get(x, 0) + 1

    sh_ax: dict[str, int | None] = {nm: None for nm in (*graph.inputs, *graph.weights, *graph.consts)}
    u32_src: dict[str, set[str]] = {nm: {nm} for nm in (*graph.inputs, *graph.consts) if graph.spec(nm).dtype == "u32"}
    gather_bounds: list[tuple[str, int]] = []
    cslice: dict[tuple[str, str], int] = {}; cuts: list[tuple[list[IRNode], str | None, tuple[IRNode, IRNode, str] | None]] = []
    cur, ovr, sram_b, i = [], dict(fmt_overrides or {}), cfg.sram_kb * 1024, 0
    while i < len(nodes):
        nd, o_sp = nodes[i], graph.spec(nodes[i].output)
        if nd.op == "linear":
            x, w = nd.inputs; sx, mode, x_sp, w_sp = sh_ax[x], shard.get(w), graph.spec(x), graph.spec(w)
            eff = ovr.get(nd.output) or ovr.get(w) or nd.attrs.get("fmt") or w_sp.fmt or "bf16"
            if mode is None:
                if sx == x_sp.ndim - 1: raise ValueError(f"Unsharded linear {w!r} cannot consume sharded axis {sx}")
                sh_ax[nd.output] = sx; cur.append(nd)
            elif mode == "col":
                if sx is not None: raise ValueError(f"Col-sharded linear {w!r} requires replicated input")
                sh_ax[nd.output] = o_sp.ndim - 1; cur.append(nd)
            else:
                if sx != x_sp.ndim - 1 or (eff in ("mx4", "mx8") and (w_sp.shape[1] // n_tiles) % GROUP_SIZE != 0):
                    raise ValueError(f"Invalid row-sharded linear {w!r} (sx={sx}, fmt={eff}, K_shard={w_sp.shape[1] // n_tiles})")
                fb: tuple[IRNode, IRNode, str] | None = None
                if i + 1 < len(nodes) and uses.get(nd.output, 0) == 1 and nd.output not in graph.outputs:
                    nxt = nodes[i + 1]
                    if nxt.op == "alu" and nxt.attrs["op"] == "add" and nd.output in nxt.inputs:
                        other = nxt.inputs[1] if nxt.inputs[0] == nd.output else nxt.inputs[0]
                        if graph.spec(other).role in ("const", "weight") and graph.spec(other).shape in ((w_sp.shape[0],), (1, w_sp.shape[0])) and graph.spec(nxt.output).shape == o_sp.shape:
                            fb = (nd, nxt, eff); i += 1
                ar_nm = fb[1].output if fb else nd.output; ar_sp = graph.spec(ar_nm)
                if ar_sp.dtype != "bf16" or ar_sp.numel > 0xFFFF or ar_sp.nbytes > sram_b:
                    raise ValueError(f"AllReduce tensor {ar_nm!r} ({ar_sp}) incompatible with BF16 Ring NoC / SRAM")
                cur.extend((nd, fb[1]) if fb else (nd,)); sh_ax[nd.output] = sh_ax[ar_nm] = None; cuts.append((cur, ar_nm, fb)); cur = []
            i += 1; continue
        if nd.op == "alu" and len(nd.inputs) == 2:
            sh_ax[nd.output], cs = _merge_shard(o_sp, nd.inputs[0], sh_ax[nd.inputs[0]], nd.inputs[1], sh_ax[nd.inputs[1]], graph, True)
            if cs is not None: cslice[(nd.output, cs[0])] = cs[1]
        elif nd.op in ("alu", "sfu"): sh_ax[nd.output] = sh_ax[nd.inputs[0]]
        elif nd.op == "reduce":
            sx, ax = sh_ax[nd.inputs[0]], nd.attrs["axis"]
            if sx == ax: raise ValueError(f"Cannot reduce({nd.attrs['op']!r}) across sharded axis {ax}")
            sh_ax[nd.output] = None if sx is None else (sx if (nd.attrs["keepdim"] or sx < ax) else sx - 1)
        elif nd.op == "gemm":
            a, b = nd.inputs; sa, sb = sh_ax[a], sh_ax[b]
            if (sa is not None and sa >= graph.spec(a).ndim - 2) or (sb is not None and sb >= graph.spec(b).ndim - 2): raise ValueError("gemm cannot shard matrix dims")
            sh_ax[nd.output], _ = _merge_shard(o_sp, a, sa, b, sb, graph)
        elif nd.op == "view":
            sx = sh_ax[nd.inputs[0]]
            if sx is None: sh_ax[nd.output] = None
            else:
                in_sh, out_sh = graph.spec(nd.inputs[0]).shape, nd.attrs["shape"]; pref = math.prod(in_sh[:sx])
                sy = next((k for k in range(len(out_sh)) if math.prod(out_sh[:k]) == pref and out_sh[k] % n_tiles == 0), None)
                if sy is None: raise ValueError(f"view {in_sh}->{out_sh} breaks sharding on axis {sx}")
                sh_ax[nd.output] = sy
        elif nd.op == "permute": sh_ax[nd.output] = None if sh_ax[nd.inputs[0]] is None else nd.attrs["dims"].index(sh_ax[nd.inputs[0]])
        elif nd.op == "slice":
            if sh_ax[nd.inputs[0]] == nd.attrs["axis"]: raise ValueError(f"Cannot slice along sharded axis {nd.attrs['axis']}")
            sh_ax[nd.output] = sh_ax[nd.inputs[0]]
        elif nd.op == "cat":
            sxs = {sh_ax[t] for t in nd.inputs}
            if len(sxs) != 1 or next(iter(sxs)) == nd.attrs["axis"]: raise ValueError(f"Invalid cat along axis {nd.attrs['axis']}")
            sh_ax[nd.output] = next(iter(sxs))
        elif nd.op == "gather":
            if any(sh_ax[x] is not None for x in nd.inputs): raise ValueError("gather does not support sharded operands")
            v_rows = graph.spec(nd.inputs[0]).shape[0]
            for src_nm in sorted(u32_src.get(nd.inputs[1], {nd.inputs[1]})):
                if src_nm in graph.inputs and (src_nm, v_rows) not in gather_bounds: gather_bounds.append((src_nm, v_rows))
            sh_ax[nd.output] = None
        if nd.op in ("view", "slice", "permute", "cat") and o_sp.dtype == "u32":
            u32_src[nd.output] = set().union(*(u32_src.get(x, set()) for x in nd.inputs))
        cur.append(nd); i += 1
    if cur: cuts.append((cur, None, None))

    ext_inps: list[list[str]] = []; prod_st: dict[str, int] = {}; req_outs: list[list[str]] = [[] for _ in cuts]
    for s, (snodes, ar_nm, _) in enumerate(cuts):
        loc: set[str] = set(); seen: list[str] = []
        for nd in snodes:
            for x in nd.inputs:
                if x not in loc and x not in graph.weights and x not in graph.consts and x not in seen: seen.append(x)
            loc.add(nd.output); prod_st[nd.output] = s
        ext_inps.append(seen)
        if ar_nm is not None: req_outs[s].append(ar_nm)
    for nm in [x for seen in ext_inps for x in seen] + list(graph.outputs):
        if nm in prod_st and nm not in req_outs[prod_st[nm]]: req_outs[prod_st[nm]].append(nm)

    stages: list[MeshStage] = []; static_w: tuple[list[tuple[int, bytes]], ...] = tuple([] for _ in range(n_tiles))
    in_addrs: dict[str, tuple[list[int], ...]] = {n: tuple([] for _ in range(n_tiles)) for n in graph.inputs}
    dram_src: dict[str, list[int]] = {}; prev_out: list[dict[str, int]] = [{} for _ in range(n_tiles)]
    dram_base, prev_ar, prev_ar_b = 0, None, 0

    for s, (snodes, ar_nm, fb) in enumerate(cuts):
        cgs: list[CompiledGraph] = []
        for r in range(n_tiles):
            sg = IRGraph(f"{graph.name}_s{s}_t{r}")
            for nm in ext_inps[s]: sg.input(nm, _tshape(graph.spec(nm).shape, sh_ax[nm], n_tiles), graph.spec(nm).dtype)
            for nd in snodes:
                if fb is not None and r > 0 and nd is fb[0]:
                    x, w = nd.inputs
                    wn = w if w in sg.tensors else sg.weight(w, _slice_ax(graph.weights[w], 1, r, n_tiles), fmt=fb[2], dtype=graph.spec(w).dtype)
                    sg.linear(x, wn, fmt=fb[2], out_dtype=graph.spec(fb[1].output).dtype, name=fb[1].output)
                elif not (fb is not None and r > 0 and nd is fb[1]): _emit_tile(sg, graph, nd, r, n_tiles, shard, sh_ax, cslice)
            sg.mark_output(*req_outs[s])
            t_ovr = ({**ovr, fb[1].output: fb[2]} if (fb is not None and r > 0) else ovr) if ovr else None
            cgs.append(compile_graph(sg, cfg=cfg, fmt_overrides=t_ovr, dram_base=dram_base))
        st_ins, ar_b = [], (graph.spec(ar_nm).nbytes if ar_nm is not None else 0)
        for r, cg in enumerate(cgs):
            pro: list[Inst] = []
            if prev_ar is not None:
                da = cg.plan.dram_addrs.get(prev_ar, prev_out[r].get(prev_ar, 0))
                pro.extend((dma_store(0, da, prev_ar_b, 0), wait_dma(1))); dram_src.setdefault(prev_ar, [0] * n_tiles)[r] = da
            for nm in ext_inps[s]:
                if nm in graph.inputs: in_addrs[nm][r].append(cg.plan.dram_addrs[nm])
                elif nm != prev_ar: pro.extend(_copy_dram(dram_src[nm][r], cg.plan.dram_addrs[nm], cg.plan.qgraph.tensors[nm].nbytes, sram_b))
            body = [loop(ins.dst + len(pro), ins.dim0) if ins.op == Op.LOOP else ins for ins in cg.insts] if pro else list(cg.insts)
            if ar_nm is not None: body = body[:-1] + [dma_load(0, cg.plan.output_addrs[ar_nm], ar_b, 0), wait_dma(1), halt()]
            st_ins.append(pro + body); static_w[r].extend((cg.plan.dram_addrs[n], b) for n, b in cg.plan.qgraph.static_blobs.items())
            for nm in req_outs[s]:
                if nm != ar_nm: dram_src.setdefault(nm, [0] * n_tiles)[r] = cg.plan.output_addrs[nm]
            prev_out[r] = dict(cg.plan.output_addrs)
        stages.append(_make_stage(st_ins, cfg, f"Mesh stage {s}", ar_nm is not None, graph.spec(ar_nm).numel if ar_nm is not None else 0))
        dram_base, prev_ar, prev_ar_b = _align(max(cg.dram_used for cg in cgs)), ar_nm, ar_b

    need_cp = [o for o in graph.outputs if o != prev_ar and o in dram_src and len(set(dram_src[o])) > 1]
    if prev_ar is not None or need_cp:
        fin_a, cur_da, fin_ins = {}, dram_base, []
        if prev_ar is not None: fin_a[prev_ar], cur_da = cur_da, _align(cur_da + prev_ar_b)
        for o in need_cp: fin_a[o], cur_da = cur_da, _align(cur_da + int(math.prod(_tshape(graph.spec(o).shape, sh_ax[o], n_tiles))) * graph.spec(o).elem_bytes)
        for r in range(n_tiles):
            ins: list[Inst] = []
            if prev_ar is not None: ins.extend((dma_store(0, fin_a[prev_ar], prev_ar_b, 0), wait_dma(1))); dram_src.setdefault(prev_ar, [0] * n_tiles)[r] = fin_a[prev_ar]
            for o in need_cp:
                ins.extend(_copy_dram(dram_src[o][r], fin_a[o], int(math.prod(_tshape(graph.spec(o).shape, sh_ax[o], n_tiles))) * graph.spec(o).elem_bytes, sram_b))
                dram_src[o][r] = fin_a[o]
            fin_ins.append(ins + [halt()])
        stages.append(_make_stage(fin_ins, cfg, "Final store stage")); dram_base = cur_da

    return CompiledMesh(graph.name, n_tiles, cfg, stages, list(graph.inputs), list(graph.outputs), dict(graph.tensors),
        in_addrs, {o: dram_src[o][0] for o in graph.outputs}, {n: sh_ax[n] for n in graph.outputs}, static_w, max(64, dram_base), tuple(gather_bounds))
