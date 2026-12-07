"""Full multi-layer model compilers for Velta (`CompiledTransformer` & `CompiledHybridModel`).

Compiles real HuggingFace / GGUF dense Transformers (Llama / SmolLM) and hybrid
SSM + GQA models (Qwen3.5 Gated DeltaNet + GQA) through Velta's unified 3-pass
`IRGraph` -> `compile_graph` compiler with persistent external DRAM arenas,
zero host CPU fallback ops, and static 0-bank-conflict proofs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np

from velta.compiler import CompiledGraph, compile_graph
from velta.ir import IRGraph, default_weight_fmt
from velta.quant import QuantTensor, bf16_round, pack_blocks, quantize
from velta.runtime import ExecResult, SimBackend, VeltaBackend
from velta.schedule import (
    _align,
    _row_bytes,
    build_flash_attn_consts,
    flash_attn_tile_size,
)
from velta.sim import EDGE_LPDDR5X_CFG, SimStats, TileConfig
from velta.weights import GGUFStore, SafetensorsStore


class _ModelCompilerMixin:
    """Shared persistent DRAM arena, RoPE table, SwiGLU IR, and ephemeral upload helpers."""

    backend: VeltaBackend
    _dram_ptr: int
    d: int
    inter: int

    def _alloc_dram(self, nbytes: int) -> int:
        addr = self._dram_ptr
        self._dram_ptr = _align(addr + nbytes, 64)
        return addr

    def _write_bf16(self, arr: np.ndarray) -> int:
        addr = self._alloc_dram(arr.size * 2)
        self.backend.write_bf16(addr, arr)
        return addr

    def _write_quant(self, q: QuantTensor) -> int:
        raw = pack_blocks(q)
        addr = self._alloc_dram(len(raw))
        self.backend.write_dram(addr, raw)
        return addr

    def _build_rope_tables(self, max_ctx: int, head_dim: int, rope_theta: float) -> list[int]:
        """Precompute [max_ctx, 2, head_dim//2] BF16 RoPE cos/sin tables in DRAM."""
        inv_freq = 1.0 / (rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
        return [
            self._write_bf16(np.stack([np.cos(pos * inv_freq), np.sin(pos * inv_freq)], axis=0))
            for pos in range(max_ctx)
        ]

    def _upload_ephemeral(self, compiled: CompiledGraph) -> None:
        """Write any compiler-emitted ephemeral constants above the persistent DRAM arena."""
        for addr, blob in compiled.dram_images:
            self.backend.write_dram(addr, blob)

    def _emit_swiglu_ir(
        self,
        g: IRGraph,
        ext: dict[str, int],
        *,
        prefix: str,
        h: str,
        gate_dram: int,
        up_dram: int,
        down_chunks_dram: list[int],
        down_chunk_k: int,
        gate_fmt: str,
        up_fmt: str,
        down_fmt: str,
    ) -> str:
        """Emit SwiGLU MLP (`down(silu(gate(h)) * up(h))`), supporting K-chunked down_proj."""
        wg = g.weight(f"{prefix}.gate_proj", (self.inter, self.d), dtype=gate_fmt, fmt=gate_fmt)
        wu = g.weight(f"{prefix}.up_proj", (self.inter, self.d), dtype=up_fmt, fmt=up_fmt)
        ext[wg] = gate_dram
        ext[wu] = up_dram
        gate = g.linear(h, wg, fmt=gate_fmt)
        up = g.linear(h, wu, fmt=up_fmt)
        mid = g.mul(g.silu(gate), up)
        if len(down_chunks_dram) == 1:
            wd = g.weight(f"{prefix}.down_proj", (self.d, self.inter), dtype=down_fmt, fmt=down_fmt)
            ext[wd] = down_chunks_dram[0]
            return g.linear(mid, wd, fmt=down_fmt)
        acc: str | None = None
        for kc, d_dram in enumerate(down_chunks_dram):
            k0 = kc * down_chunk_k
            k1 = min(self.inter, k0 + down_chunk_k)
            wd_k = g.weight(f"{prefix}.down_proj_k{kc}", (self.d, k1 - k0), dtype=down_fmt, fmt=down_fmt)
            ext[wd_k] = d_dram
            part = g.linear(g.slice(mid, 1, k0, k1), wd_k, fmt=down_fmt)
            acc = part if acc is None else g.add(acc, part)
        assert acc is not None
        return acc


@dataclass
class CompiledLayerAddr:
    norm1_dram: int
    norm2_dram: int
    q_dram: int
    k_dram: int
    v_dram: int
    o_dram: int
    gate_dram: int
    up_dram: int
    down_dram: int
    fmts: dict[str, str]
    k_cache_dram: int
    v_cache_dram: int


class CompiledTransformer(_ModelCompilerMixin):
    """Full multi-layer Transformer compiled via Velta's unified IRGraph compiler."""

    def __init__(
        self,
        store: SafetensorsStore | GGUFStore,
        *,
        cfg: TileConfig = EDGE_LPDDR5X_CFG,
        backend: VeltaBackend | None = None,
        linear_fmt: str = "mx4",
        head_fmt: str = "mx8",
        max_ctx: int = 128,
        n_layers: int | None = None,
        n_tile: int = 256,
    ):
        is_gguf = isinstance(store, GGUFStore)

        if is_gguf:
            md = store.metadata
            arch = str(md.get("general.architecture", "llama"))
            self.mc = {
                "hidden_size": int(md[f"{arch}.embedding_length"]),
                "num_hidden_layers": int(md[f"{arch}.block_count"]),
                "num_attention_heads": int(md[f"{arch}.attention.head_count"]),
                "num_key_value_heads": int(md.get(f"{arch}.attention.head_count_kv", md[f"{arch}.attention.head_count"])),
                "intermediate_size": int(md[f"{arch}.feed_forward_length"]),
                "rms_norm_eps": float(md.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5)),
                "rope_theta": float(md.get(f"{arch}.rope.freq_base", 10000.0)),
            }
            emb = store.load("token_embd.weight")
            self.mc["vocab_size"] = int(emb.shape[0])
            lm_w = store.load("output.weight") if "output.weight" in store.keys() else emb
            final_norm = store.load("output_norm.weight")
        else:
            self.mc = store.config
            emb = store.load("model.embed_tokens.weight")
            lm_w = store.load("lm_head.weight") if "lm_head.weight" in store else emb
            final_norm = store.load("model.norm.weight")

        self.d = int(self.mc["hidden_size"])
        self.n_layers = int(n_layers if n_layers is not None else self.mc["num_hidden_layers"])
        self.n_h = int(self.mc["num_attention_heads"])
        self.n_kv = int(self.mc.get("num_key_value_heads", self.n_h))
        self.hd = int(self.mc.get("head_dim", self.d // self.n_h))
        self.q_dim = self.n_h * self.hd
        self.kv_dim = self.n_kv * self.hd
        self.inter = int(self.mc["intermediate_size"])
        self.vocab = int(self.mc["vocab_size"])
        self.eps_pow = int(round(-math.log10(float(self.mc.get("rms_norm_eps", 1e-5)))))
        self.rope_theta = float(self.mc.get("rope_theta", 10000.0))
        self.max_ctx = max_ctx
        self.n_tile = n_tile
        self._dram_ptr = 0

        if backend is None:
            safe_small_fmt = "bf16" if linear_fmt == "bf16" else ("mx8" if linear_fmt in ("mx4", "int4", "mx8") else linear_fmt)
            est_layer_w = (
                self.q_dim * _row_bytes(self.d, safe_small_fmt)
                + 2 * self.kv_dim * _row_bytes(self.d, safe_small_fmt)
                + self.d * _row_bytes(self.q_dim, linear_fmt)
                + 2 * self.inter * _row_bytes(self.d, linear_fmt)
                + self.d * _row_bytes(self.inter, linear_fmt)
                + 2 * self.d * 2
            )
            est_head = self.vocab * _row_bytes(self.d, head_fmt)
            est_kv = self.n_layers * 2 * self.n_kv * max_ctx * self.hd * 2
            est_rope = max_ctx * _align(self.hd * 2, 64)
            est_total = self.n_layers * est_layer_w + est_head + est_kv + est_rope + self.vocab * 2 + (64 << 20)
            dram_mb = max(256, (est_total + (1 << 20) - 1) >> 20)
            self.backend: VeltaBackend = SimBackend(dram_mb=dram_mb, cfg=cfg)
        else:
            self.backend = backend
        self.cfg = self.backend.cfg
        self.sim = self.backend.sim if isinstance(self.backend, SimBackend) else None

        self.embed_table = bf16_round(emb)
        self.head_fmt = head_fmt
        self.lm_head_q = quantize(lm_w, head_fmt)
        self.lm_head_dram = self._write_quant(self.lm_head_q)
        self.final_norm_dram = self._write_bf16(final_norm)

        self.rope_dram = self._build_rope_tables(max_ctx, self.hd, self.rope_theta)
        self.fa_b_kv = flash_attn_tile_size(self.cfg, self.hd)
        fa_consts_arr, fa_consts_meta = build_flash_attn_consts(self.fa_b_kv, self.hd)
        self.fa_consts_dram = self._write_bf16(fa_consts_arr)
        self.fa_consts_bytes = int(fa_consts_meta["nbytes"])
        self.x_dram = self._alloc_dram(self.d * 2)
        self.logits_dram = self._alloc_dram(self.vocab * 2)

        # Pack all layers into DRAM
        self.layers: list[CompiledLayerAddr] = []
        self.quant_weights: list[dict[str, QuantTensor | np.ndarray]] = []
        for li in range(self.n_layers):
            wdict: dict[str, QuantTensor | np.ndarray] = {}
            if is_gguf:
                pfx = f"blk.{li}"
                n1 = store.load(f"{pfx}.attn_norm.weight")
                n2 = store.load(f"{pfx}.ffn_norm.weight")
                proj_names = [
                    ("q_proj", "attn_q.weight"), ("k_proj", "attn_k.weight"),
                    ("v_proj", "attn_v.weight"), ("o_proj", "attn_output.weight"),
                    ("gate_proj", "ffn_gate.weight"), ("up_proj", "ffn_up.weight"),
                    ("down_proj", "ffn_down.weight"),
                ]
            else:
                pfx = f"model.layers.{li}"
                n1 = store.load(f"{pfx}.input_layernorm.weight")
                n2 = store.load(f"{pfx}.post_attention_layernorm.weight")
                proj_names = [
                    ("q_proj", "self_attn.q_proj.weight"), ("k_proj", "self_attn.k_proj.weight"),
                    ("v_proj", "self_attn.v_proj.weight"), ("o_proj", "self_attn.o_proj.weight"),
                    ("gate_proj", "mlp.gate_proj.weight"), ("up_proj", "mlp.up_proj.weight"),
                    ("down_proj", "mlp.down_proj.weight"),
                ]
            wdict["norm1"] = n1
            wdict["norm2"] = n2

            fmts: dict[str, str] = {}
            addrs: dict[str, int] = {}
            for short, sub in proj_names:
                w = store.load(f"{pfx}.{sub}")
                fmt = default_weight_fmt(short, w.shape, linear_fmt=linear_fmt)
                q = quantize(w, fmt)
                fmts[short] = fmt
                wdict[short] = q
                addrs[short] = self._write_quant(q)

            # DRAM KV cache: K[n_kv, max_ctx, hd], V[n_kv, max_ctx, hd] (BF16)
            kc_dram = self._alloc_dram(self.n_kv * max_ctx * self.hd * 2)
            vc_dram = self._alloc_dram(self.n_kv * self.hd * max_ctx * 2)
            self.layers.append(
                CompiledLayerAddr(
                    norm1_dram=self._write_bf16(n1),
                    norm2_dram=self._write_bf16(n2),
                    q_dram=addrs["q_proj"],
                    k_dram=addrs["k_proj"],
                    v_dram=addrs["v_proj"],
                    o_dram=addrs["o_proj"],
                    gate_dram=addrs["gate_proj"],
                    up_dram=addrs["up_proj"],
                    down_dram=addrs["down_proj"],
                    fmts=fmts,
                    k_cache_dram=kc_dram,
                    v_cache_dram=vc_dram,
                )
            )
            self.quant_weights.append(wdict)

        self._arena_base = self._dram_ptr
        self.dram_used_bytes = self._dram_ptr
        self.last_compiled: CompiledGraph | None = None

    def build_decode_graph(self, pos: int) -> tuple[IRGraph, dict[str, int]]:
        """Build the canonical SSA IRGraph and external DRAM address map for decode step `pos`."""
        if not (0 <= pos < self.max_ctx):
            raise ValueError(f"pos={pos} out of range [0, {self.max_ctx})")
        g = IRGraph(f"transformer_decode_pos{pos}")
        ext: dict[str, int] = {}
        eps = 10.0 ** (-self.eps_pow)
        scale = 1.0 / math.sqrt(self.hd)

        x = g.input("x", (1, self.d), dtype="bf16")
        ext[x] = self.x_dram
        rope_cs = g.weight("rope_cs", (2, self.hd // 2), dtype="bf16")
        ext[rope_cs] = self.rope_dram[pos]

        for li, ly in enumerate(self.layers):
            n1 = g.weight(f"l{li}.norm1", (self.d,), dtype="bf16")
            n2 = g.weight(f"l{li}.norm2", (self.d,), dtype="bf16")
            wq = g.weight(f"l{li}.q_proj", (self.q_dim, self.d), dtype=ly.fmts["q_proj"], fmt=ly.fmts["q_proj"])
            wk = g.weight(f"l{li}.k_proj", (self.kv_dim, self.d), dtype=ly.fmts["k_proj"], fmt=ly.fmts["k_proj"])
            wv = g.weight(f"l{li}.v_proj", (self.kv_dim, self.d), dtype=ly.fmts["v_proj"], fmt=ly.fmts["v_proj"])
            wo = g.weight(f"l{li}.o_proj", (self.d, self.q_dim), dtype=ly.fmts["o_proj"], fmt=ly.fmts["o_proj"])
            ext[n1], ext[n2] = ly.norm1_dram, ly.norm2_dram
            ext[wq], ext[wk], ext[wv], ext[wo] = ly.q_dram, ly.k_dram, ly.v_dram, ly.o_dram

            kc = g.state(f"l{li}.k_cache", (self.n_kv, self.max_ctx, self.hd), dtype="bf16", layout="dram", external=True)
            vc = g.state(f"l{li}.v_cache", (self.n_kv, self.max_ctx, self.hd), dtype="bf16", layout="dram", external=True)
            ext[kc], ext[vc] = ly.k_cache_dram, ly.v_cache_dram

            h = g.rmsnorm(x, n1, eps=eps)
            q = g.view(g.linear(h, wq, fmt=ly.fmts["q_proj"]), (self.n_h, self.hd))
            k = g.view(g.linear(h, wk, fmt=ly.fmts["k_proj"]), (self.n_kv, self.hd))
            v = g.view(g.linear(h, wv, fmt=ly.fmts["v_proj"]), (self.n_kv, self.hd))
            q = g.rope(q, rope_cs)
            k = g.rope(k, rope_cs)
            attn = g.flash_attn(
                q, k, v, kc, vc,
                n_heads=self.n_h, n_kv_heads=self.n_kv, head_dim=self.hd,
                pos=pos, max_ctx=self.max_ctx, scale=scale,
            )
            o = g.linear(g.view(attn, (1, self.q_dim)), wo, fmt=ly.fmts["o_proj"])
            x = g.add(x, o)

            h2 = g.rmsnorm(x, n2, eps=eps)
            mlp = self._emit_swiglu_ir(
                g, ext,
                prefix=f"l{li}", h=h2,
                gate_dram=ly.gate_dram, up_dram=ly.up_dram,
                down_chunks_dram=[ly.down_dram], down_chunk_k=self.inter,
                gate_fmt=ly.fmts["gate_proj"], up_fmt=ly.fmts["up_proj"], down_fmt=ly.fmts["down_proj"],
            )
            x = g.add(x, mlp)

        fn = g.weight("final_norm", (self.d,), dtype="bf16")
        w_head = g.weight("lm_head", (self.vocab, self.d), dtype=self.head_fmt, fmt=self.head_fmt)
        ext[fn], ext[w_head] = self.final_norm_dram, self.lm_head_dram

        h_final = g.rmsnorm(x, fn, eps=eps)
        stream_logits = self.vocab * 2 > self.cfg.sram_bank_bytes - 4096
        logits = g.linear(h_final, w_head, fmt=self.head_fmt, stream_dram=stream_logits, out_name="logits")
        ext[logits] = self.logits_dram
        g.mark_output(logits)
        return g, ext

    def compile_decode_step(self, pos: int, *, verify_banks: bool = True) -> bytes:
        """Compile a complete deterministic multi-layer decode step at sequence index `pos`."""
        g, ext = self.build_decode_graph(pos)
        arena_start = max(self._arena_base, self._dram_ptr)
        compiled = compile_graph(
            g,
            cfg=self.cfg,
            n_tile=self.n_tile,
            verify_banks=verify_banks,
            external_dram=ext,
            dram_arena_start=arena_start,
            fa_b_kv=self.fa_b_kv,
            fa_consts_dram=self.fa_consts_dram,
            fa_consts_bytes=self.fa_consts_bytes,
        )
        self._upload_ephemeral(compiled)
        self.dram_used_bytes = max(arena_start, compiled.dram_used)
        self.last_compiled = compiled
        return compiled.program

    def run_token_exec(self, token_id: int, pos: int) -> tuple[np.ndarray, ExecResult]:
        """Run one full decode step through the active VeltaBackend (sim / verilator-axi4 / fpga)."""
        if isinstance(token_id, bool) or not (0 <= token_id < self.embed_table.shape[0]):
            raise ValueError(f"token_id={token_id} out of range [0, {self.embed_table.shape[0]})")
        self.backend.write_bf16(self.x_dram, self.embed_table[token_id : token_id + 1])
        prog = self.compile_decode_step(pos)
        res = self.backend.execute(prog, self.dram_used_bytes)
        logits = self.backend.read_bf16(self.logits_dram, (self.vocab,))
        return logits, res

    def run_token(self, token_id: int, pos: int) -> tuple[np.ndarray, SimStats]:
        """Run one full autoregressive decode step on SimBackend and return (logits, SimStats)."""
        if not isinstance(self.backend, SimBackend):
            raise TypeError("run_token() requires SimBackend; use run_token_exec() for generic VeltaBackend")
        logits, _ = self.run_token_exec(token_id, pos)
        if self.backend.last_sim_stats is None:
            raise RuntimeError("SimBackend did not record SimStats for run_token()")
        return logits, self.backend.last_sim_stats


@dataclass
class _LinearAttnAddr:
    norm1_dram: int
    norm2_dram: int
    qkv_dram: int
    z_dram: int
    a_dram: int
    b_dram: int
    conv_chunks_dram: list[int]  # 3 chunks of contiguous [conv_w(2048,4), conv_state(2048,3)]
    neg_a_dram: int              # [16] BF16 (-exp(A_log))
    dt_bias_dram: int            # [16] BF16
    rec_state_dram: int          # [16, 128, 128] BF16 (512 KB) or FP32 (1 MB) persistent recurrent state
    gnorm_w_dram: int            # [128] BF16 (direct weight, NOT +1)
    out_dram: int
    gate_dram: int
    up_dram: int
    down_chunks_dram: list[int]  # K-chunks of [d, 2048]
    conv_chunk_lens: list[int] = field(default_factory=list)


@dataclass
class _FullAttnAddr:
    norm1_dram: int
    norm2_dram: int
    q_dram: int
    qgate_dram: int
    k_dram: int
    v_dram: int
    q_norm_dram: int
    k_norm_dram: int
    o_dram: int
    gate_dram: int
    up_dram: int
    down_chunks_dram: list[int]
    k_cache_dram: int
    v_cache_dram: int


class CompiledHybridModel(_ModelCompilerMixin):
    """Multi-layer Qwen3.5 Hybrid (Gated DeltaNet + Full GQA) compiled via IRGraph."""

    def __init__(
        self,
        store: SafetensorsStore,
        *,
        cfg: TileConfig = EDGE_LPDDR5X_CFG,
        backend: VeltaBackend | None = None,
        linear_fmt: str = "mx4",
        gate_fmt: str = "mx8",
        head_fmt: str = "mx8",
        max_ctx: int = 64,
        n_layers: int | None = None,
        n_tile: int = 256,
        include_lm_head: bool = True,
        vocab_limit: int | None = None,
        state_dtype: str = "fp32",
    ):
        tcfg = store.config.get("text_config", store.config)
        self.mc = tcfg
        self.prefix = "model.language_model" if "model.language_model.embed_tokens.weight" in store else "model"
        self.d = int(tcfg["hidden_size"])
        self.inter = int(tcfg["intermediate_size"])
        self.n_layers = int(n_layers if n_layers is not None else tcfg["num_hidden_layers"])
        self.layer_types: list[str] = list(tcfg["layer_types"][: self.n_layers])
        self.eps_pow = int(round(-math.log10(float(tcfg.get("rms_norm_eps", 1e-6)))))

        # Full attention geometry
        self.n_h = int(tcfg["num_attention_heads"])
        self.n_kv = int(tcfg["num_key_value_heads"])
        self.hd = int(tcfg["head_dim"])
        self.kv_dim = self.n_kv * self.hd
        rp = tcfg.get("rope_parameters", {})
        self.rope_theta = float(rp.get("rope_theta", tcfg.get("rope_theta", 10_000_000.0)))
        self.rot_dim = int(round(self.hd * float(rp.get("partial_rotary_factor", 0.25))))

        # Linear attention (Gated DeltaNet) geometry
        self.conv_k = int(tcfg.get("linear_conv_kernel_dim", 4))
        self.lin_kh = int(tcfg.get("linear_num_key_heads", 16))
        self.lin_vh = int(tcfg.get("linear_num_value_heads", 16))
        self.lin_kd = int(tcfg.get("linear_key_head_dim", 128))
        self.lin_vd = int(tcfg.get("linear_value_head_dim", 128))
        if self.lin_kh != self.lin_vh or self.lin_kd != self.lin_vd:
            raise ValueError(
                f"Hybrid linear_attention requires equal key/value heads and dims "
                f"(got kh={self.lin_kh}, vh={self.lin_vh}, kd={self.lin_kd}, vd={self.lin_vd})"
            )
        self.lin_qkv_dim = self.lin_kh * self.lin_kd * 2 + self.lin_vh * self.lin_vd
        self.conv_chunk = min(2048, self.lin_qkv_dim)
        self.down_chunk = min(2048, self.inter)

        if state_dtype not in ("bf16", "fp32"):
            raise ValueError(f"Unsupported state_dtype={state_dtype!r}; expected 'bf16' or 'fp32'")
        self.state_dtype = state_dtype
        self.state_elem_bytes = 4 if state_dtype == "fp32" else 2
        self.linear_fmt = linear_fmt
        self.gate_fmt = gate_fmt
        self.head_fmt = head_fmt
        self.max_ctx = max_ctx
        self.n_tile = n_tile
        self.include_lm_head = include_lm_head

        # Estimate DRAM needed (weights + KV cache + recurrent state + RoPE + generous headroom)
        n_full_layers = sum(1 for lt in self.layer_types if lt != "linear_attention")
        n_lin_layers = self.n_layers - n_full_layers
        kv_total_bytes = n_full_layers * 2 * self.n_kv * max_ctx * self.hd * 2
        rec_total_bytes = n_lin_layers * self.lin_vh * self.lin_kd * self.lin_vd * self.state_elem_bytes
        rope_total_bytes = max_ctx * _align(self.rot_dim * 2, 64)
        extra_ctx_mb = (kv_total_bytes + rec_total_bytes + rope_total_bytes + (1 << 20) - 1) >> 20
        mb_per_layer = 140 if linear_fmt == "bf16" else (72 if linear_fmt in ("mx8", "int8") else 40)
        est_mb = max(64, int(self.n_layers * mb_per_layer + extra_ctx_mb + (560 if include_lm_head and vocab_limit is None else 64)))
        self.backend: VeltaBackend = backend if backend is not None else SimBackend(dram_mb=est_mb, cfg=cfg)
        self.cfg = self.backend.cfg
        self.sim = self.backend.sim if isinstance(self.backend, SimBackend) else None
        self._dram_ptr = 0

        emb = store.load(f"{self.prefix}.embed_tokens.weight")
        self.embed_table = bf16_round(emb)
        self.vocab = int(vocab_limit if vocab_limit is not None else emb.shape[0])
        self.final_norm_dram = self._write_bf16(1.0 + store.load(f"{self.prefix}.norm.weight"))

        if include_lm_head:
            lm_w = store.load("lm_head.weight") if "lm_head.weight" in store else emb
            if vocab_limit is not None:
                lm_w = lm_w[:vocab_limit]
            self.lm_head_dram = self._write_quant(quantize(lm_w, head_fmt))
        else:
            self.lm_head_dram = 0

        self.rope_dram = self._build_rope_tables(max_ctx, self.rot_dim, self.rope_theta)

        # Constant vectors/scalars in DRAM (all pure-Velta on-chip ops, zero host math)
        self.l2_k_w_dram = self._write_bf16(np.full((self.lin_kd,), 1.0 / math.sqrt(self.lin_kd), dtype=np.float32))
        self.l2_q_w_dram = self._write_bf16(np.full((self.lin_kd,), 1.0 / self.lin_kd, dtype=np.float32))
        # Minimax degree-3 poly for log(1+t) on [0,1] (max err < 4e-4) + scalar -2.0
        nh = self.lin_vh
        consts = np.concatenate([
            np.full((nh,), 0.9999, dtype=np.float32),
            np.full((nh,), -0.4955, dtype=np.float32),
            np.full((nh,), 0.2810, dtype=np.float32),
            np.full((nh,), -0.0923, dtype=np.float32),
            np.array([-2.0], dtype=np.float32),
        ])
        self.sp_consts_dram = self._write_bf16(consts)
        self.fa_b_kv = flash_attn_tile_size(self.cfg, self.hd)
        fa_consts_arr, fa_consts_meta = build_flash_attn_consts(self.fa_b_kv, self.hd)
        self.fa_consts_dram = self._write_bf16(fa_consts_arr)
        self.fa_consts_bytes = int(fa_consts_meta["nbytes"])

        self.x_dram = self._alloc_dram(self.d * 2)
        self.out_hidden_dram = self._alloc_dram(self.d * 2)
        self.logits_dram = self._alloc_dram(self.vocab * 2) if include_lm_head else 0

        # Pack all layers into DRAM
        self.layers: list[_LinearAttnAddr | _FullAttnAddr] = []
        for li in range(self.n_layers):
            lp = f"{self.prefix}.layers.{li}"
            n1 = self._write_bf16(1.0 + store.load(f"{lp}.input_layernorm.weight"))
            n2 = self._write_bf16(1.0 + store.load(f"{lp}.post_attention_layernorm.weight"))
            gate_d = self._write_quant(quantize(store.load(f"{lp}.mlp.gate_proj.weight"), linear_fmt))
            up_d = self._write_quant(quantize(store.load(f"{lp}.mlp.up_proj.weight"), linear_fmt))
            down_w = store.load(f"{lp}.mlp.down_proj.weight")
            down_chunks = [
                self._write_quant(quantize(down_w[:, k0 : k0 + self.down_chunk], linear_fmt))
                for k0 in range(0, self.inter, self.down_chunk)
            ]

            if self.layer_types[li] == "linear_attention":
                cw = store.load(f"{lp}.linear_attn.conv1d.weight").reshape(self.lin_qkv_dim, self.conv_k)
                conv_chunks: list[int] = []
                conv_chunk_lens: list[int] = []
                for c0 in range(0, self.lin_qkv_dim, self.conv_chunk):
                    chunk_w = cw[c0 : c0 + self.conv_chunk]
                    c_len = int(chunk_w.shape[0])
                    # Single contiguous zero-initialized [conv_w (c_len, conv_k), conv_state (c_len, conv_k - 1)]
                    packed_ws = np.concatenate([chunk_w.ravel(), np.zeros(c_len * (self.conv_k - 1), dtype=np.float32)])
                    w_addr = self._write_bf16(packed_ws)
                    conv_chunks.append(w_addr)
                    conv_chunk_lens.append(c_len)
                neg_a = -np.exp(store.load(f"{lp}.linear_attn.A_log").astype(np.float32))
                dt_b = store.load(f"{lp}.linear_attn.dt_bias")
                rec_bytes = self.lin_vh * self.lin_kd * self.lin_vd * self.state_elem_bytes
                rec_addr = self._alloc_dram(rec_bytes)
                self.backend.write_dram(rec_addr, bytes(rec_bytes))
                self.layers.append(_LinearAttnAddr(
                    norm1_dram=n1,
                    norm2_dram=n2,
                    qkv_dram=self._write_quant(quantize(store.load(f"{lp}.linear_attn.in_proj_qkv.weight"), linear_fmt)),
                    z_dram=self._write_quant(quantize(store.load(f"{lp}.linear_attn.in_proj_z.weight"), linear_fmt)),
                    a_dram=self._write_quant(quantize(store.load(f"{lp}.linear_attn.in_proj_a.weight"), gate_fmt)),
                    b_dram=self._write_quant(quantize(store.load(f"{lp}.linear_attn.in_proj_b.weight"), gate_fmt)),
                    conv_chunks_dram=conv_chunks,
                    neg_a_dram=self._write_bf16(neg_a),
                    dt_bias_dram=self._write_bf16(dt_b),
                    rec_state_dram=rec_addr,
                    gnorm_w_dram=self._write_bf16(store.load(f"{lp}.linear_attn.norm.weight")),
                    out_dram=self._write_quant(quantize(store.load(f"{lp}.linear_attn.out_proj.weight"), linear_fmt)),
                    gate_dram=gate_d,
                    up_dram=up_d,
                    down_chunks_dram=down_chunks,
                    conv_chunk_lens=conv_chunk_lens,
                ))
            else:
                # Reorder q_proj [n_h, 2*hd, d] -> separate q [n_h*hd, d] and gate [n_h*hd, d]
                qp = store.load(f"{lp}.self_attn.q_proj.weight").reshape(self.n_h, 2, self.hd, self.d)
                q_w = qp[:, 0, :, :].reshape(self.n_h * self.hd, self.d)
                qg_w = qp[:, 1, :, :].reshape(self.n_h * self.hd, self.d)
                kv_bytes = self.n_kv * max_ctx * self.hd * 2
                self.layers.append(_FullAttnAddr(
                    norm1_dram=n1,
                    norm2_dram=n2,
                    q_dram=self._write_quant(quantize(q_w, linear_fmt)),
                    qgate_dram=self._write_quant(quantize(qg_w, linear_fmt)),
                    k_dram=self._write_quant(quantize(store.load(f"{lp}.self_attn.k_proj.weight"), linear_fmt)),
                    v_dram=self._write_quant(quantize(store.load(f"{lp}.self_attn.v_proj.weight"), linear_fmt)),
                    q_norm_dram=self._write_bf16(1.0 + store.load(f"{lp}.self_attn.q_norm.weight")),
                    k_norm_dram=self._write_bf16(1.0 + store.load(f"{lp}.self_attn.k_norm.weight")),
                    o_dram=self._write_quant(quantize(store.load(f"{lp}.self_attn.o_proj.weight"), linear_fmt)),
                    gate_dram=gate_d,
                    up_dram=up_d,
                    down_chunks_dram=down_chunks,
                    k_cache_dram=self._alloc_dram(kv_bytes),
                    v_cache_dram=self._alloc_dram(kv_bytes),
                ))

        self._arena_base = self._dram_ptr
        self.dram_used = self._dram_ptr
        self.last_compiled: CompiledGraph | None = None

    def reset_state(self) -> None:
        """Zero all persistent conv states, recurrent DeltaNet states, and KV caches."""
        for la in self.layers:
            if isinstance(la, _LinearAttnAddr):
                for cc, c_len in zip(la.conv_chunks_dram, la.conv_chunk_lens):
                    self.backend.write_dram(cc + c_len * self.conv_k * 2, bytes(c_len * (self.conv_k - 1) * 2))
                self.backend.write_dram(la.rec_state_dram, bytes(self.lin_vh * self.lin_kd * self.lin_vd * self.state_elem_bytes))
            else:
                kv_b = self.n_kv * self.max_ctx * self.hd * 2
                self.backend.write_dram(la.k_cache_dram, bytes(kv_b))
                self.backend.write_dram(la.v_cache_dram, bytes(kv_b))

    def build_decode_graph(self, pos: int, *, compute_logits: bool | None = None) -> tuple[IRGraph, dict[str, int]]:
        """Build the canonical SSA IRGraph and external DRAM address map for hybrid decode step `pos`."""
        if not (0 <= pos < self.max_ctx):
            raise ValueError(f"pos={pos} out of range [0, {self.max_ctx})")
        g = IRGraph(f"hybrid_decode_pos{pos}")
        ext: dict[str, int] = {}
        eps = 10.0 ** (-self.eps_pow)
        scale = 1.0 / math.sqrt(self.hd)
        d, nh, kd, vd = self.d, self.lin_vh, self.lin_kd, self.lin_vd
        lin_d = self.lin_kh * kd
        fp32_state = self.state_dtype == "fp32"
        st_bytes = kd * vd * self.state_elem_bytes

        x = g.input("x", (1, d), dtype="bf16")
        ext[x] = self.x_dram

        has_lin = any(isinstance(la, _LinearAttnAddr) for la in self.layers)
        has_full = any(isinstance(la, _FullAttnAddr) for la in self.layers)

        if has_full:
            rope_cs = g.weight("rope_cs", (2, self.rot_dim // 2), dtype="bf16")
            ext[rope_cs] = self.rope_dram[pos]
        else:
            rope_cs = ""

        if has_lin:
            l2_q_w = g.weight("l2_q_w", (kd,), dtype="bf16")
            l2_k_w = g.weight("l2_k_w", (kd,), dtype="bf16")
            vp0 = g.weight("sp_vp0", (1, nh), dtype="bf16")
            vp1 = g.weight("sp_vp1", (1, nh), dtype="bf16")
            vp2 = g.weight("sp_vp2", (1, nh), dtype="bf16")
            vp3 = g.weight("sp_vp3", (1, nh), dtype="bf16")
            cm2 = g.weight("sp_cm2", (1,), dtype="bf16")
            ext[l2_q_w] = self.l2_q_w_dram
            ext[l2_k_w] = self.l2_k_w_dram
            ext[vp0] = self.sp_consts_dram
            ext[vp1] = self.sp_consts_dram + nh * 2
            ext[vp2] = self.sp_consts_dram + nh * 4
            ext[vp3] = self.sp_consts_dram + nh * 6
            ext[cm2] = self.sp_consts_dram + nh * 8
        else:
            l2_q_w = l2_k_w = vp0 = vp1 = vp2 = vp3 = cm2 = ""

        for li, la in enumerate(self.layers):
            n1 = g.weight(f"l{li}.norm1", (d,), dtype="bf16")
            n2 = g.weight(f"l{li}.norm2", (d,), dtype="bf16")
            ext[n1], ext[n2] = la.norm1_dram, la.norm2_dram
            h = g.rmsnorm(x, n1, eps=eps)

            if isinstance(la, _LinearAttnAddr):
                # 1. Input projections
                w_qkv = g.weight(f"l{li}.in_qkv", (self.lin_qkv_dim, d), dtype=self.linear_fmt, fmt=self.linear_fmt)
                w_z = g.weight(f"l{li}.in_z", (nh * kd, d), dtype=self.linear_fmt, fmt=self.linear_fmt)
                w_a = g.weight(f"l{li}.in_a", (nh, d), dtype=self.gate_fmt, fmt=self.gate_fmt)
                w_b = g.weight(f"l{li}.in_b", (nh, d), dtype=self.gate_fmt, fmt=self.gate_fmt)
                ext[w_qkv], ext[w_z], ext[w_a], ext[w_b] = la.qkv_dram, la.z_dram, la.a_dram, la.b_dram

                mixed_qkv = g.linear(h, w_qkv, fmt=self.linear_fmt)
                z_vec = g.linear(h, w_z, fmt=self.linear_fmt)
                a_vec = g.linear(h, w_a, fmt=self.gate_fmt)
                b_vec = g.linear(h, w_b, fmt=self.gate_fmt)

                # 2. Causal depthwise short-conv + SiLU
                conv_outs: list[str] = []
                c0 = 0
                for ci, (cc_dram, c_len) in enumerate(zip(la.conv_chunks_dram, la.conv_chunk_lens)):
                    c_st = g.state(
                        f"l{li}.conv_{ci}", (c_len, 2 * self.conv_k - 1),
                        dtype="bf16", layout="dram", external=True,
                    )
                    ext[c_st] = cc_dram
                    x_ch = mixed_qkv if len(la.conv_chunks_dram) == 1 else g.slice(mixed_qkv, 1, c0, c0 + c_len)
                    conv_outs.append(g.silu(g.conv_step(x_ch, c_st, k=self.conv_k)))
                    c0 += c_len

                if len(conv_outs) == 3 and self.conv_chunk == lin_d and all(cl == lin_d for cl in la.conv_chunk_lens):
                    q_lin = g.view(conv_outs[0], (nh, kd))
                    k_lin = g.view(conv_outs[1], (nh, kd))
                    v_lin = g.view(conv_outs[2], (nh, vd))
                else:
                    conv_all = conv_outs[0] if len(conv_outs) == 1 else g.cat(conv_outs, dim=1)
                    q_lin = g.view(g.slice(conv_all, 1, 0, lin_d), (nh, kd))
                    k_lin = g.view(g.slice(conv_all, 1, lin_d, 2 * lin_d), (nh, kd))
                    v_lin = g.view(g.slice(conv_all, 1, 2 * lin_d, 3 * lin_d), (nh, vd))

                # 3. L2-norm Q/K + pure-Velta Horner softplus decay & sigmoid beta
                q_lin = g.rmsnorm(q_lin, l2_q_w, eps=1e-6)
                k_lin = g.rmsnorm(k_lin, l2_k_w, eps=1e-6)

                neg_a = g.weight(f"l{li}.neg_a", (1, nh), dtype="bf16")
                dt_b = g.weight(f"l{li}.dt_bias", (1, nh), dtype="bf16")
                ext[neg_a], ext[dt_b] = la.neg_a_dram, la.dt_bias_dram

                beta = g.sigmoid(b_vec)
                u = g.add(a_vec, dt_b)
                ru = g.relu(u)
                t = g.exp(g.add(u, g.scale(ru, cm2)))
                p = g.add(g.mul(t, vp3), vp2)
                p = g.add(g.mul(p, t), vp1)
                p = g.add(g.mul(p, t), vp0)
                decay = g.exp(g.mul(g.add(ru, g.mul(p, t)), neg_a))

                # 4. Gated Delta Rule recurrence across nh heads (auto ping-ponged in w_ping/w_pong!)
                o_heads: list[str] = []
                for hi in range(nh):
                    s_h = g.state(
                        f"l{li}.rec_h{hi}", (kd, vd), dtype=self.state_dtype, layout="dram", external=True,
                    )
                    ext[s_h] = la.rec_state_dram + hi * st_bytes
                    qh = g.slice(q_lin, 0, hi, hi + 1)
                    kh = g.slice(k_lin, 0, hi, hi + 1)
                    vh = g.slice(v_lin, 0, hi, hi + 1)
                    dec_h = g.slice(decay, 1, hi, hi + 1)
                    bet_h = g.slice(beta, 1, hi, hi + 1)

                    s_scaled = g.scale(s_h, dec_h)
                    kv_mem = g.matmul(kh, s_scaled, transpose_b=True, src1_fp32=fp32_state, out_fp32=fp32_state)
                    diff = g.sub(vh, kv_mem, out_dtype=self.state_dtype)
                    delta = g.scale(diff, bet_h, out_dtype="bf16")
                    outer = g.matmul(g.view(kh, (kd, 1)), g.view(delta, (vd, 1)), out_fp32=fp32_state)
                    s_new = g.add(s_scaled, outer, out_dtype=self.state_dtype)
                    oh = g.matmul(qh, s_new, transpose_b=True, src1_fp32=fp32_state)
                    g.update_state(s_h, s_new)
                    o_heads.append(oh)

                o_cat = o_heads[0] if nh == 1 else g.cat(o_heads, dim=0)

                # 5. Gated RMSNorm (RMSNorm(o) * silu(z)) + out_proj + residual
                gn_w = g.weight(f"l{li}.gnorm_w", (kd,), dtype="bf16")
                w_out = g.weight(f"l{li}.out_proj", (d, lin_d), dtype=self.linear_fmt, fmt=self.linear_fmt)
                ext[gn_w], ext[w_out] = la.gnorm_w_dram, la.out_dram
                o_norm = g.view(g.rmsnorm(o_cat, gn_w, eps=eps), (1, lin_d))
                o_gated = g.mul(o_norm, g.silu(z_vec))
                x = g.add(x, g.linear(o_gated, w_out, fmt=self.linear_fmt))
            else:
                # Full Gated GQA Attention layer
                q_dim = self.n_h * self.hd
                wq = g.weight(f"l{li}.q_proj", (q_dim, d), dtype=self.linear_fmt, fmt=self.linear_fmt)
                wqg = g.weight(f"l{li}.qgate_proj", (q_dim, d), dtype=self.linear_fmt, fmt=self.linear_fmt)
                wk = g.weight(f"l{li}.k_proj", (self.kv_dim, d), dtype=self.linear_fmt, fmt=self.linear_fmt)
                wv = g.weight(f"l{li}.v_proj", (self.kv_dim, d), dtype=self.linear_fmt, fmt=self.linear_fmt)
                qn_w = g.weight(f"l{li}.q_norm", (self.hd,), dtype="bf16")
                kn_w = g.weight(f"l{li}.k_norm", (self.hd,), dtype="bf16")
                wo = g.weight(f"l{li}.o_proj", (d, q_dim), dtype=self.linear_fmt, fmt=self.linear_fmt)
                ext[wq], ext[wqg], ext[wk], ext[wv] = la.q_dram, la.qgate_dram, la.k_dram, la.v_dram
                ext[qn_w], ext[kn_w], ext[wo] = la.q_norm_dram, la.k_norm_dram, la.o_dram

                kc = g.state(f"l{li}.k_cache", (self.n_kv, self.max_ctx, self.hd), dtype="bf16", layout="dram", external=True)
                vc = g.state(f"l{li}.v_cache", (self.n_kv, self.max_ctx, self.hd), dtype="bf16", layout="dram", external=True)
                ext[kc], ext[vc] = la.k_cache_dram, la.v_cache_dram

                q = g.view(g.linear(h, wq, fmt=self.linear_fmt), (self.n_h, self.hd))
                qgate = g.linear(h, wqg, fmt=self.linear_fmt)
                k = g.view(g.linear(h, wk, fmt=self.linear_fmt), (self.n_kv, self.hd))
                v = g.view(g.linear(h, wv, fmt=self.linear_fmt), (self.n_kv, self.hd))

                # QK-Norm + Partial RoPE on first rot_dim dims of each head
                q = g.rmsnorm(q, qn_w, eps=eps)
                k = g.rmsnorm(k, kn_w, eps=eps)
                if self.rot_dim == self.hd:
                    q = g.rope(q, rope_cs)
                    k = g.rope(k, rope_cs)
                else:
                    q = g.cat([g.rope(g.slice(q, 1, 0, self.rot_dim), rope_cs), g.slice(q, 1, self.rot_dim, self.hd)], dim=1)
                    k = g.cat([g.rope(g.slice(k, 1, 0, self.rot_dim), rope_cs), g.slice(k, 1, self.rot_dim, self.hd)], dim=1)

                attn = g.flash_attn(
                    q, k, v, kc, vc,
                    n_heads=self.n_h, n_kv_heads=self.n_kv, head_dim=self.hd,
                    pos=pos, max_ctx=self.max_ctx, scale=scale,
                )
                attn_gated = g.mul(g.view(attn, (1, q_dim)), g.sigmoid(qgate))
                x = g.add(x, g.linear(attn_gated, wo, fmt=self.linear_fmt))

            # Shared SwiGLU MLP + residual
            h2 = g.rmsnorm(x, n2, eps=eps)
            mlp = self._emit_swiglu_ir(
                g, ext,
                prefix=f"l{li}", h=h2,
                gate_dram=la.gate_dram, up_dram=la.up_dram,
                down_chunks_dram=la.down_chunks_dram, down_chunk_k=self.down_chunk,
                gate_fmt=self.linear_fmt, up_fmt=self.linear_fmt, down_fmt=self.linear_fmt,
            )
            x = g.add(x, mlp)

        # Final RMSNorm -> out_hidden (+ optional lm_head -> logits)
        fn = g.weight("final_norm", (d,), dtype="bf16")
        ext[fn] = self.final_norm_dram
        h_final = g.rmsnorm(x, fn, eps=eps, out_name="out_hidden")
        ext[h_final] = self.out_hidden_dram
        g.mark_output(h_final)

        run_head = self.include_lm_head if compute_logits is None else (self.include_lm_head and compute_logits)
        if run_head:
            w_head = g.weight("lm_head", (self.vocab, d), dtype=self.head_fmt, fmt=self.head_fmt)
            ext[w_head] = self.lm_head_dram
            stream_logits = self.vocab * 2 > self.cfg.sram_bank_bytes - 4096
            logits = g.linear(h_final, w_head, fmt=self.head_fmt, stream_dram=stream_logits, out_name="logits")
            ext[logits] = self.logits_dram
            g.mark_output(logits)

        return g, ext

    def build_step_program(self, pos: int, *, compute_logits: bool | None = None, verify_banks: bool = True) -> bytes:
        """Compile a deterministic decode step for token position `pos`."""
        g, ext = self.build_decode_graph(pos, compute_logits=compute_logits)
        arena_start = max(self._arena_base, self._dram_ptr)
        compiled = compile_graph(
            g,
            cfg=self.cfg,
            n_tile=self.n_tile,
            verify_banks=verify_banks,
            external_dram=ext,
            dram_arena_start=arena_start,
            fa_b_kv=self.fa_b_kv,
            fa_consts_dram=self.fa_consts_dram,
            fa_consts_bytes=self.fa_consts_bytes,
        )
        self._upload_ephemeral(compiled)
        self.dram_used = max(arena_start, compiled.dram_used)
        self.last_compiled = compiled
        return compiled.program

    @property
    def dram_used_bytes(self) -> int:
        return self.dram_used

    def decode_step(self, token_id: int, pos: int, *, compute_logits: bool | None = None) -> tuple[np.ndarray, ExecResult]:
        """Run one full hybrid decode step and return (logits or final_hidden, ExecResult)."""
        if isinstance(token_id, bool) or not (0 <= token_id < self.embed_table.shape[0]):
            raise ValueError(f"token_id={token_id} out of range [0, {self.embed_table.shape[0]})")
        self.backend.write_bf16(self.x_dram, self.embed_table[token_id : token_id + 1])
        run_head = self.include_lm_head if compute_logits is None else (self.include_lm_head and compute_logits)
        prog = self.build_step_program(pos, compute_logits=run_head)
        stats = self.backend.execute(prog, self.dram_used)
        if run_head:
            out = self.backend.read_bf16(self.logits_dram, (self.vocab,))
        else:
            out = self.backend.read_bf16(self.out_hidden_dram, (self.d,))
        return out, stats

    def run_token_exec(self, token_id: int, pos: int, *, compute_logits: bool = True) -> tuple[np.ndarray, ExecResult]:
        return self.decode_step(token_id, pos, compute_logits=compute_logits)
