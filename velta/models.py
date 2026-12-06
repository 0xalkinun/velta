"""Full multi-layer model compilers for Velta (`CompiledTransformer` & `CompiledHybridModel`).

Compiles real HuggingFace / GGUF dense Transformers (Llama / SmolLM) and hybrid
SSM + GQA models (Qwen3.5 Gated DeltaNet + GQA) directly to Velta's frozen
16-opcode binary ISA with zero host CPU fallback ops and static 0-bank-conflict proofs.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from velta.compiler import verify_program_zero_bank_conflicts
from velta.ir import default_weight_fmt
from velta.weights import GGUFStore, SafetensorsStore
from velta.isa import (
    FMT_TO_CODE,
    Inst,
    MM_ACCUMULATE,
    MM_OUT_FP32,
    MM_SRC1_FP32,
    MM_TRANSPOSE_B,
    Op,
    ReduceOp,
    VEC_DST_FP32,
    VEC_SRC0_FP32,
    VEC_SRC1_FP32,
    VecOp,
    encode_program,
    wait_comp,
    wait_dma,
)
from velta.quant import QuantTensor, bf16_round, pack_blocks, quantize
from velta.runtime import ExecResult, SimBackend, VeltaBackend
from velta.schedule import (
    DoubleBufferScheduler,
    SRAMPlan,
    _align,
    _row_bytes,
    alloc_flash_attn_sram,
    build_flash_attn_consts,
    emit_tiled_flash_attention,
    flash_attn_tile_size,
)
from velta.sim import EDGE_LPDDR5X_CFG, SimStats, TileConfig


def _vec(
    subop: VecOp,
    dst: int,
    src0: int,
    dim1: int,
    src1: int = 0,
    *,
    dim0: int = 1,
    flags: int = 0,
) -> Inst:
    return Inst(
        op=Op.VEC_ELEMWISE,
        flags=flags,
        subop=int(subop),
        dst=dst,
        src0=src0,
        src1=src1,
        dim0=dim0,
        dim1=dim1,
    )


class _ModelCompilerMixin:
    """Shared DRAM arena, RoPE table, SwiGLU MLP, and lm_head emitters."""

    backend: VeltaBackend
    _dram_ptr: int
    d: int
    inter: int
    vocab: int
    head_fmt: str
    lm_head_dram: int
    logits_dram: int
    n_tile: int
    eps_pow: int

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

    @staticmethod
    def _emit_ew_chunked(
        prog: list[Inst],
        subop: VecOp,
        *,
        dst: int,
        src0: int,
        n_elem: int,
        src1: int = 0,
    ) -> None:
        """Emit 1D BF16 VEC_ELEMWISE respecting hardware dim1 <= 4095 limits."""
        if n_elem <= 4095:
            prog.append(_vec(subop, dst, src0, n_elem, src1))
        elif n_elem % 2048 == 0 and n_elem // 2048 <= 4095:
            prog.append(_vec(subop, dst, src0, 2048, src1, dim0=n_elem // 2048))
        else:
            for off in range(0, n_elem, 2048):
                n = min(2048, n_elem - off)
                s1 = (src1 + off * 2) if src1 else 0
                prog.append(_vec(subop, dst + off * 2, src0 + off * 2, n, s1))

    def _emit_swiglu_mlp(
        self,
        sched: DoubleBufferScheduler,
        *,
        s_x: int,
        s_norm: int,
        s_gate: int,
        s_up: int,
        s_o: int,
        gate_dram: int,
        up_dram: int,
        down_chunks_dram: list[int],
        down_chunk_k: int,
        gate_fmt: str,
        up_fmt: str,
        down_fmt: str,
        s_tmp: int = 0,
        norm2_dram: int | None = None,
        s_norm_w: int = 0,
        next_prefetch: tuple[int, int, int, str, int] | None = None,
    ) -> None:
        d, inter = self.d, self.inter
        bf16_fmt = int(FMT_TO_CODE["bf16"])
        if norm2_dram is not None:
            sched.prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_norm_w, dram_addr=norm2_dram, size=d * 2))
            sched.prog.append(wait_dma(1 << 2))
            sched.prog.append(Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=s_norm, src0=s_x, src1=s_norm_w, dim0=1, dim1=d, dim2=self.eps_pow))
            sched.prefetch_first_tile(gate_dram, inter, d, gate_fmt, self.n_tile)
            sched.prog.append(wait_comp())

        sched.emit_linear_decode(
            dst_sram=s_gate, src_sram=s_norm, w_dram=gate_dram, m=1, n=inter, k=d,
            fmt=gate_fmt, n_tile=self.n_tile,
            next_prefetch=(up_dram, inter, d, up_fmt, self.n_tile),
        )
        sched.emit_linear_decode(
            dst_sram=s_up, src_sram=s_norm, w_dram=up_dram, m=1, n=inter, k=d,
            fmt=up_fmt, n_tile=self.n_tile,
            next_prefetch=(down_chunks_dram[0], d, down_chunk_k, down_fmt, self.n_tile),
        )
        sched.prog.append(wait_comp())
        self._emit_ew_chunked(sched.prog, VecOp.SILU, dst=s_gate, src0=s_gate, n_elem=inter)
        self._emit_ew_chunked(sched.prog, VecOp.MUL, dst=s_gate, src0=s_gate, src1=s_up, n_elem=inter)
        sched.prog.append(wait_comp())

        for kc, d_dram in enumerate(down_chunks_dram):
            nxt = (
                (down_chunks_dram[kc + 1], d, down_chunk_k, down_fmt, self.n_tile)
                if kc + 1 < len(down_chunks_dram)
                else next_prefetch
            )
            dst = s_o if kc == 0 else s_tmp
            sched.emit_linear_decode(
                dst_sram=dst, src_sram=s_gate + kc * down_chunk_k * 2, w_dram=d_dram, m=1, n=d, k=down_chunk_k,
                fmt=down_fmt, n_tile=self.n_tile, next_prefetch=nxt,
            )
            sched.prog.append(wait_comp())
            if kc > 0:
                sched.prog.append(_vec(VecOp.ADD, s_o, s_o, d, s_tmp))
                sched.prog.append(wait_comp())

        sched.prog.append(_vec(VecOp.ADD, s_x, s_x, d, s_o))
        sched.prog.append(wait_comp())

    def _emit_lm_head(
        self,
        sched: DoubleBufferScheduler,
        *,
        s_src: int,
        s_logits: int,
        chunk_n: int,
        prefetch_first: bool = False,
    ) -> None:
        """Stream chunked lm_head projection into DRAM logits buffer."""
        d = self.d
        row_b = _row_bytes(d, self.head_fmt)
        bf16_fmt = int(FMT_TO_CODE["bf16"])
        if prefetch_first:
            sched.prefetch_first_tile(
                self.lm_head_dram, min(chunk_n, self.vocab), d, self.head_fmt, self.n_tile
            )
        for v0 in range(0, self.vocab, chunk_n):
            vn = min(chunk_n, self.vocab - v0)
            nxt = (
                (
                    self.lm_head_dram + (v0 + chunk_n) * row_b,
                    min(chunk_n, self.vocab - v0 - chunk_n),
                    d,
                    self.head_fmt,
                    self.n_tile,
                )
                if v0 + chunk_n < self.vocab
                else None
            )
            sched.emit_linear_decode(
                dst_sram=s_logits, src_sram=s_src, w_dram=self.lm_head_dram + v0 * row_b,
                m=1, n=vn, k=d, fmt=self.head_fmt, n_tile=self.n_tile, next_prefetch=nxt,
            )
            sched.prog.append(wait_comp())
            sched.prog.append(
                Inst(
                    op=Op.DMA_STORE, slot=2, fmt=bf16_fmt,
                    sram_addr=s_logits, dram_addr=self.logits_dram + v0 * 2, size=vn * 2,
                )
            )
            sched.prog.append(wait_dma(1 << 2))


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
    """Full multi-layer Transformer compiled to Velta's 16-opcode ISA on TileSim."""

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
                self.d * _row_bytes(self.d, safe_small_fmt)
                + 2 * self.kv_dim * _row_bytes(self.d, safe_small_fmt)
                + self.d * _row_bytes(self.d, linear_fmt)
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
        self.scale_dram = self._write_bf16(np.array([1.0 / math.sqrt(self.hd)], dtype=np.float32))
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

        self.dram_used_bytes = self._dram_ptr

    def compile_decode_step(self, pos: int, *, verify_banks: bool = True) -> bytes:
        """Compile a complete deterministic multi-layer decode step at sequence index `pos`."""
        if not (0 <= pos < self.max_ctx):
            raise ValueError(f"pos={pos} out of range [0, {self.max_ctx})")
        sram = SRAMPlan.for_cfg(self.cfg)
        bank = self.cfg.sram_bank_bytes
        d, kv_dim, hd, n_h, n_kv, inter = self.d, self.kv_dim, self.hd, self.n_h, self.n_kv, self.inter
        group = n_h // n_kv
        bf16_fmt = int(FMT_TO_CODE["bf16"])

        # Bank 0: activations + FlashAttention scratch/consts (strictly <= bank)
        s_x = sram.alloc(d * 2)
        s_h = sram.alloc(d * 2)
        s_n1 = sram.alloc(d * 2)
        s_n2 = sram.alloc(d * 2)
        s_rope = sram.alloc(hd * 2)
        s_scale = sram.alloc(64)
        s_q = sram.alloc(d * 2)
        s_k = sram.alloc(kv_dim * 2)
        s_v = sram.alloc(kv_dim * 2)
        s_attn = sram.alloc(d * 2)
        s_o = sram.alloc(d * 2)
        s_gate = sram.alloc(inter * 2)
        s_up = sram.alloc(inter * 2)
        fa = alloc_flash_attn_sram(sram, self.cfg, hd=hd, group=group, b_kv=self.fa_b_kv)
        # Banks 1..3 reused for final lm_head logits AFTER all transformer layers complete
        s_logits = bank
        max_logits_n = (sram.act_limit - bank) // 2
        if self.vocab <= max_logits_n:
            logits_chunk_n = self.vocab
        else:
            logits_chunk_n = (max_logits_n // self.n_tile) * self.n_tile if max_logits_n >= self.n_tile else max_logits_n
            if logits_chunk_n < 1:
                raise MemoryError(f"SRAM Banks 1..3 ({sram.act_limit - bank}B) too small for logits")

        sched = DoubleBufferScheduler(sram)
        prog = sched.prog

        # Load input embedding, RoPE[pos], attention scale, and FlashAttention constants once per step
        prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_x, dram_addr=self.x_dram, size=d * 2))
        prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_rope, dram_addr=self.rope_dram[pos], size=hd * 2))
        prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_scale, dram_addr=self.scale_dram, size=2))
        prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=fa.consts, dram_addr=self.fa_consts_dram, size=self.fa_consts_bytes))

        for li, ly in enumerate(self.layers):
            prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_n1, dram_addr=ly.norm1_dram, size=d * 2))
            prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_n2, dram_addr=ly.norm2_dram, size=d * 2))
            prog.append(wait_dma(1 << 2))
            if li == 0:
                sched.prefetch_first_tile(ly.q_dram, d, d, ly.fmts["q_proj"], self.n_tile)

            prog.append(Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=s_h, src0=s_x, src1=s_n1, dim0=1, dim1=d, dim2=self.eps_pow))
            prog.append(wait_comp())

            # Q -> K -> V chained with cross-op double-buffered prefetching
            sched.emit_linear_decode(
                dst_sram=s_q, src_sram=s_h, w_dram=ly.q_dram, m=1, n=d, k=d, fmt=ly.fmts["q_proj"], n_tile=self.n_tile,
                next_prefetch=(ly.k_dram, kv_dim, d, ly.fmts["k_proj"], self.n_tile),
            )
            sched.emit_linear_decode(
                dst_sram=s_k, src_sram=s_h, w_dram=ly.k_dram, m=1, n=kv_dim, k=d, fmt=ly.fmts["k_proj"], n_tile=self.n_tile,
                next_prefetch=(ly.v_dram, kv_dim, d, ly.fmts["v_proj"], self.n_tile),
            )
            sched.emit_linear_decode(
                dst_sram=s_v, src_sram=s_h, w_dram=ly.v_dram, m=1, n=kv_dim, k=d, fmt=ly.fmts["v_proj"], n_tile=self.n_tile,
                next_prefetch=(ly.o_dram, d, d, ly.fmts["o_proj"], self.n_tile),
            )
            prog.append(wait_comp())

            # RoPE on Q and K
            prog.append(Inst(op=Op.ROPE, dst=s_q, src0=s_q, src1=s_rope, dim0=n_h, dim1=hd, dim2=pos))
            prog.append(Inst(op=Op.ROPE, dst=s_k, src0=s_k, src1=s_rope, dim0=n_kv, dim1=hd, dim2=pos))
            prog.append(wait_comp())

            # Bank-separated ping-pong tiled FlashAttention (Banks 1 & 2, slots 2 & 3)
            emit_tiled_flash_attention(
                prog,
                fa=fa,
                s_q=s_q,
                s_k=s_k,
                s_v=s_v,
                s_o=s_attn,
                s_scale=s_scale,
                k_cache_dram=ly.k_cache_dram,
                v_cache_dram=ly.v_cache_dram,
                n_h=n_h,
                n_kv=n_kv,
                hd=hd,
                pos=pos,
                max_ctx=self.max_ctx,
            )

            # O_proj (already prefetched!) -> prefetch gate_proj -> residual + RMSNorm2
            sched.emit_linear_decode(
                dst_sram=s_o, src_sram=s_attn, w_dram=ly.o_dram, m=1, n=d, k=d, fmt=ly.fmts["o_proj"], n_tile=self.n_tile,
                next_prefetch=(ly.gate_dram, inter, d, ly.fmts["gate_proj"], self.n_tile),
            )
            prog.append(wait_comp())
            prog.append(_vec(VecOp.ADD, s_x, s_x, d, s_o))
            prog.append(Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=s_h, src0=s_x, src1=s_n2, dim0=1, dim1=d, dim2=self.eps_pow))
            prog.append(wait_comp())

            # SwiGLU MLP: gate -> up -> SiLU*up -> down -> prefetch next layer q_proj (or lm_head!)
            if li + 1 < self.n_layers:
                nxt = self.layers[li + 1]
                nxt_pre = (nxt.q_dram, d, d, nxt.fmts["q_proj"], self.n_tile)
            else:
                nxt_pre = (self.lm_head_dram, min(logits_chunk_n, self.vocab), d, self.head_fmt, self.n_tile)

            self._emit_swiglu_mlp(
                sched,
                s_x=s_x, s_norm=s_h, s_gate=s_gate, s_up=s_up, s_o=s_o,
                gate_dram=ly.gate_dram, up_dram=ly.up_dram,
                down_chunks_dram=[ly.down_dram], down_chunk_k=inter,
                gate_fmt=ly.fmts["gate_proj"], up_fmt=ly.fmts["up_proj"], down_fmt=ly.fmts["down_proj"],
                next_prefetch=nxt_pre,
            )

        # Final RMSNorm + MX8 lm_head -> DMA_STORE logits -> HALT
        prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_n1, dram_addr=self.final_norm_dram, size=d * 2))
        prog.append(wait_dma(1 << 2))
        prog.append(Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=s_h, src0=s_x, src1=s_n1, dim0=1, dim1=d, dim2=self.eps_pow))
        prog.append(wait_comp())
        self._emit_lm_head(sched, s_src=s_h, s_logits=s_logits, chunk_n=logits_chunk_n, prefetch_first=False)
        prog.append(Inst(op=Op.HALT))
        prog_bytes = encode_program(prog)
        if verify_banks:
            verify_program_zero_bank_conflicts(prog_bytes, self.cfg).raise_if_failed()
        return prog_bytes

    def run_token_exec(self, token_id: int, pos: int) -> tuple[np.ndarray, ExecResult]:
        """Run one full decode step through the active VeltaBackend (sim / verilator-axi4 / fpga)."""
        self.backend.write_bf16(self.x_dram, self.embed_table[token_id : token_id + 1])
        prog = self.compile_decode_step(pos)
        res = self.backend.execute(prog, self.dram_used_bytes)
        logits = self.backend.read_bf16(self.logits_dram, (self.vocab,))
        return logits, res

    def run_token(self, token_id: int, pos: int) -> tuple[np.ndarray, SimStats]:
        """Run one full autoregressive decode step on SimBackend and return (logits, SimStats)."""
        logits, _ = self.run_token_exec(token_id, pos)
        assert isinstance(self.backend, SimBackend) and self.backend.last_sim_stats is not None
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
    neg_a_dram: int              # -exp(A_log) [16]
    dt_bias_dram: int            # dt_bias [16]
    rec_state_dram: int          # [16, 128, 128] BF16 (512 KB) or FP32 (1 MB) persistent recurrent state
    gnorm_w_dram: int            # linear_attn.norm.weight [128] (no +1)
    out_dram: int
    gate_dram: int
    up_dram: int
    down_chunks_dram: list[int]  # K-chunks of [d, 2048]


@dataclass
class _FullAttnAddr:
    norm1_dram: int
    norm2_dram: int
    q_dram: int                  # [n_h*hd, d] (reordered Q half of q_proj)
    qgate_dram: int              # [n_h*hd, d] (reordered gate half of q_proj)
    k_dram: int
    v_dram: int
    q_norm_dram: int             # 1 + q_norm.weight [hd]
    k_norm_dram: int             # 1 + k_norm.weight [hd]
    o_dram: int
    gate_dram: int
    up_dram: int
    down_chunks_dram: list[int]
    k_cache_dram: int            # [n_kv, max_ctx, hd] BF16
    v_cache_dram: int            # [n_kv, max_ctx, hd] BF16


class CompiledHybridModel(_ModelCompilerMixin):
    """Multi-layer Qwen3.5 Hybrid SSM (Gated DeltaNet) + Full GQA Attention compiler."""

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
        assert self.lin_kh == self.lin_vh and self.lin_kd == self.lin_vd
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
        self.attn_scale_dram = self._write_bf16(np.array([1.0 / math.sqrt(self.hd)], dtype=np.float32))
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
        self.sp_consts_bytes = consts.size * 2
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
                for c0 in range(0, self.lin_qkv_dim, self.conv_chunk):
                    chunk_w = cw[c0 : c0 + self.conv_chunk]
                    # Contiguous [conv_w (2048, 4), conv_state (2048, 3)] in DRAM
                    w_addr = self._write_bf16(chunk_w)
                    self._alloc_dram(self.conv_chunk * (self.conv_k - 1) * 2)  # zero-init conv_state
                    conv_chunks.append(w_addr)
                neg_a = -np.exp(store.load(f"{lp}.linear_attn.A_log").astype(np.float32))
                dt_b = store.load(f"{lp}.linear_attn.dt_bias")
                rec_bytes = self.lin_vh * self.lin_kd * self.lin_vd * self.state_elem_bytes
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
                    rec_state_dram=self._alloc_dram(rec_bytes),
                    gnorm_w_dram=self._write_bf16(store.load(f"{lp}.linear_attn.norm.weight")),
                    out_dram=self._write_quant(quantize(store.load(f"{lp}.linear_attn.out_proj.weight"), linear_fmt)),
                    gate_dram=gate_d,
                    up_dram=up_d,
                    down_chunks_dram=down_chunks,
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

        self.dram_used = self._dram_ptr

    def reset_state(self) -> None:
        """Zero all persistent conv states, recurrent DeltaNet states, and KV caches."""
        for la in self.layers:
            if isinstance(la, _LinearAttnAddr):
                for cc in la.conv_chunks_dram:
                    self.backend.write_dram(cc + self.conv_chunk * self.conv_k * 2, bytes(self.conv_chunk * (self.conv_k - 1) * 2))
                self.backend.write_dram(la.rec_state_dram, bytes(self.lin_vh * self.lin_kd * self.lin_vd * self.state_elem_bytes))
            else:
                kv_b = self.n_kv * self.max_ctx * self.hd * 2
                self.backend.write_dram(la.k_cache_dram, bytes(kv_b))
                self.backend.write_dram(la.v_cache_dram, bytes(kv_b))

    def _emit_deltanet_head_step(
        self,
        prog: list[Inst],
        *,
        cbuf: int,
        cs: int,
        st_fmt: int,
        rec_dram: int,
        st_bytes: int,
        qh: int,
        kh: int,
        vh: int,
        oh: int,
        s_decay_h: int,
        s_beta_h: int,
        s_kv_mem: int,
        s_delta: int,
        s_delta_fp32: int,
        s_state_tmp: int,
    ) -> None:
        """Emit one Gated DeltaNet head recurrence update (FP32 in-place or BF16 state)."""
        kd, vd = self.lin_kd, self.lin_vd
        fp32 = self.state_dtype == "fp32"
        s_sub_dst = s_delta_fp32 if fp32 else s_delta
        mm_st = MM_SRC1_FP32 if fp32 else 0

        prog.extend([
            _vec(
                VecOp.SCALE, cbuf, cbuf, vd, s_decay_h,
                dim0=kd, flags=(VEC_SRC0_FP32 | VEC_DST_FP32) if fp32 else 0,
            ),
            wait_comp(),
            Inst(
                op=Op.MATMUL_BF16,
                flags=mm_st | MM_TRANSPOSE_B | (MM_OUT_FP32 if fp32 else 0),
                dst=s_kv_mem, src0=kh, src1=cbuf, dim0=1, dim1=vd, dim2=kd,
            ),
            wait_comp(),
            _vec(
                VecOp.SUB, s_sub_dst, vh, vd, s_kv_mem,
                flags=(VEC_SRC1_FP32 | VEC_DST_FP32) if fp32 else 0,
            ),
            _vec(
                VecOp.SCALE, s_delta, s_sub_dst, vd, s_beta_h,
                flags=VEC_SRC0_FP32 if fp32 else 0,
            ),
            wait_comp(),
        ])
        if fp32:
            prog.extend([
                Inst(
                    op=Op.MATMUL_BF16, flags=MM_ACCUMULATE | MM_OUT_FP32,
                    dst=cbuf, src0=kh, src1=s_delta, dim0=kd, dim1=vd, dim2=1,
                ),
                wait_comp(),
            ])
        else:
            prog.extend([
                Inst(op=Op.MATMUL_BF16, dst=s_state_tmp, src0=kh, src1=s_delta, dim0=kd, dim1=vd, dim2=1),
                wait_comp(),
                _vec(VecOp.ADD, cbuf, cbuf, vd, s_state_tmp, dim0=kd),
                wait_comp(),
            ])
        prog.extend([
            Inst(op=Op.MATMUL_BF16, flags=mm_st | MM_TRANSPOSE_B, dst=oh, src0=qh, src1=cbuf, dim0=1, dim1=vd, dim2=kd),
            wait_comp(),
            Inst(op=Op.DMA_STORE, slot=cs, fmt=st_fmt, sram_addr=cbuf, dram_addr=rec_dram, size=st_bytes),
        ])

    def build_step_program(self, pos: int, *, compute_logits: bool | None = None, verify_banks: bool = True) -> bytes:
        """Compile a deterministic decode step for token position `pos`."""
        assert 0 <= pos < self.max_ctx
        sram = SRAMPlan.for_cfg(self.cfg)
        bank = self.cfg.sram_bank_bytes
        d, inter = self.d, self.inter
        nh, kd, vd = self.lin_vh, self.lin_kd, self.lin_vd
        bf16_fmt = int(FMT_TO_CODE["bf16"])

        # Bank 0: activations, norms, constants, small scratch (< 128 KB)
        s_x = sram.alloc(d * 2)
        s_norm = sram.alloc(d * 2)
        s_tmp = sram.alloc(d * 2)
        s_mid = sram.alloc(max(inter, self.lin_qkv_dim) * 2)  # 12 KB
        s_up = sram.alloc(inter * 2)                          # 12 KB
        s_z = sram.alloc(d * 2)                               # 4 KB (z or full_attn gate)
        s_o = sram.alloc(d * 2)                               # 4 KB
        s_k = sram.alloc(max(self.kv_dim, d) * 2)             # 4 KB
        s_v = sram.alloc(max(self.kv_dim, d) * 2)             # 4 KB
        s_norm_w = sram.alloc(d * 2)                          # 4 KB
        s_qn_w = sram.alloc(max(self.hd, kd) * 2)
        s_kn_w = sram.alloc(self.hd * 2)
        s_l2_q = sram.alloc(kd * 2)
        s_l2_k = sram.alloc(kd * 2)
        s_rope = sram.alloc(self.rot_dim * 2)
        s_scale = sram.alloc(64)
        s_sp_c = sram.alloc(self.sp_consts_bytes)
        s_a = sram.alloc(64)
        s_b = sram.alloc(64)
        s_neg_a = sram.alloc(64)
        s_dt_b = sram.alloc(64)
        s_ru = sram.alloc(64)
        s_t1 = sram.alloc(64)
        s_t2 = sram.alloc(64)
        s_beta = sram.alloc(64)
        s_decay = sram.alloc(64)
        s_kv_mem = sram.alloc(vd * self.state_elem_bytes)
        s_delta = sram.alloc(vd * 2)
        s_delta_fp32 = sram.alloc(vd * 4) if self.state_dtype == "fp32" else 0
        s_conv = sram.alloc(self.conv_chunk * (2 * self.conv_k - 1) * 2)  # 28 KB
        fa = alloc_flash_attn_sram(sram, self.cfg, hd=self.hd, group=self.n_h // self.n_kv, b_kv=self.fa_b_kv)
        assert sram._cursor <= bank, f"Bank 0 overflow: {sram._cursor} > {bank}"

        # Bank 1: BF16-state outer-product scratch [128, 128] BF16 (32 KB; unused in FP32 in-place mode)
        s_state_tmp = bank
        if self.state_dtype == "bf16":
            assert s_state_tmp + kd * vd * 2 <= 2 * bank

        # Softplus constant offsets inside s_sp_c
        s_vp0 = s_sp_c
        s_vp1 = s_sp_c + nh * 2
        s_vp2 = s_sp_c + nh * 4
        s_vp3 = s_sp_c + nh * 6
        s_cm2 = s_sp_c + nh * 8

        sched = DoubleBufferScheduler(sram)
        # Load input hidden state + static constants once per step
        sched.prog.extend([
            Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_x, dram_addr=self.x_dram, size=d * 2),
            Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_scale, dram_addr=self.attn_scale_dram, size=2),
            Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_l2_q, dram_addr=self.l2_q_w_dram, size=kd * 2),
            Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_l2_k, dram_addr=self.l2_k_w_dram, size=kd * 2),
            Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_sp_c, dram_addr=self.sp_consts_dram, size=self.sp_consts_bytes),
            Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_rope, dram_addr=self.rope_dram[pos], size=self.rot_dim * 2),
            Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=fa.consts, dram_addr=self.fa_consts_dram, size=self.fa_consts_bytes),
            wait_dma(1 << 2),
        ])

        for la in self.layers:
            if isinstance(la, _LinearAttnAddr):
                # 1. Input RMSNorm + double-buffered linear projections
                sched.prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_norm_w, dram_addr=la.norm1_dram, size=d * 2))
                sched.prog.append(wait_dma(1 << 2))
                sched.prog.append(Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=s_norm, src0=s_x, src1=s_norm_w, dim0=1, dim1=d, dim2=self.eps_pow))
                sched.prefetch_first_tile(la.qkv_dram, self.lin_qkv_dim, d, self.linear_fmt, self.n_tile)
                sched.prog.append(wait_comp())

                sched.emit_linear_decode(
                    dst_sram=s_mid, src_sram=s_norm, w_dram=la.qkv_dram, m=1, n=self.lin_qkv_dim, k=d,
                    fmt=self.linear_fmt, n_tile=self.n_tile,
                    next_prefetch=(la.z_dram, nh * kd, d, self.linear_fmt, self.n_tile),
                )
                sched.emit_linear_decode(
                    dst_sram=s_z, src_sram=s_norm, w_dram=la.z_dram, m=1, n=nh * kd, k=d,
                    fmt=self.linear_fmt, n_tile=self.n_tile,
                    next_prefetch=(la.a_dram, nh, d, self.gate_fmt, nh),
                )
                sched.emit_linear_decode(
                    dst_sram=s_a, src_sram=s_norm, w_dram=la.a_dram, m=1, n=nh, k=d,
                    fmt=self.gate_fmt, n_tile=nh,
                    next_prefetch=(la.b_dram, nh, d, self.gate_fmt, nh),
                )
                sched.emit_linear_decode(
                    dst_sram=s_b, src_sram=s_norm, w_dram=la.b_dram, m=1, n=nh, k=d,
                    fmt=self.gate_fmt, n_tile=nh,
                )
                sched.prog.append(wait_comp())

                # 2. Causal Depthwise Short-Conv (C=6144, K=4) in 3 chunks of 2048 + SiLU
                chunk_w_b = self.conv_chunk * self.conv_k * 2
                chunk_st_b = self.conv_chunk * (self.conv_k - 1) * 2
                for ci, cc_dram in enumerate(la.conv_chunks_dram):
                    c_sram = s_mid + ci * self.conv_chunk * 2
                    sched.prog.extend([
                        Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_conv, dram_addr=cc_dram, size=chunk_w_b + chunk_st_b),
                        wait_dma(1 << 2),
                        Inst(op=Op.CONV_STEP, dst=c_sram, src0=c_sram, src1=s_conv, dim0=self.conv_chunk, dim1=self.conv_k),
                        _vec(VecOp.SILU, c_sram, c_sram, self.conv_chunk),
                        wait_comp(),
                        Inst(op=Op.DMA_STORE, slot=2, fmt=bf16_fmt, sram_addr=s_conv + chunk_w_b, dram_addr=cc_dram + chunk_w_b, size=chunk_st_b),
                        wait_dma(1 << 2),
                    ])

                # Split mixed_qkv in s_mid: q=[0..2048), k=[2048..4096), v=[4096..6144)
                lin_d = self.lin_kh * self.lin_kd
                s_q_lin = s_mid
                s_k_lin = s_mid + lin_d * 2
                s_v_lin = s_mid + lin_d * 4

                # 3. L2-norm Q (with fused 1/sqrt(128) scale -> weight=1/128) & L2-norm K (weight=1/sqrt(128))
                # + Pure-Velta gates: beta = sigmoid(b), decay = exp(-exp(A_log) * softplus(a + dt_bias))
                sched.prog.extend([
                    Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_neg_a, dram_addr=la.neg_a_dram, size=nh * 2),
                    Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_dt_b, dram_addr=la.dt_bias_dram, size=nh * 2),
                    Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_qn_w, dram_addr=la.gnorm_w_dram, size=kd * 2),
                    wait_dma(1 << 2),
                    Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=s_q_lin, src0=s_q_lin, src1=s_l2_q, dim0=nh, dim1=kd, dim2=6),
                    Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=s_k_lin, src0=s_k_lin, src1=s_l2_k, dim0=nh, dim1=kd, dim2=6),
                    _vec(VecOp.SIGMOID, s_beta, s_b, nh),
                    _vec(VecOp.ADD, s_t2, s_a, nh, s_dt_b),
                    _vec(VecOp.RELU, s_ru, s_t2, nh),
                    _vec(VecOp.SCALE, s_t1, s_ru, nh, s_cm2),
                    _vec(VecOp.ADD, s_t1, s_t2, nh, s_t1),
                    _vec(VecOp.EXP, s_t2, s_t1, nh),  # t = exp(-|u|)
                    _vec(VecOp.MUL, s_t1, s_t2, nh, s_vp3),
                    _vec(VecOp.ADD, s_t1, s_t1, nh, s_vp2),
                    _vec(VecOp.MUL, s_t1, s_t1, nh, s_t2),
                    _vec(VecOp.ADD, s_t1, s_t1, nh, s_vp1),
                    _vec(VecOp.MUL, s_t1, s_t1, nh, s_t2),
                    _vec(VecOp.ADD, s_t1, s_t1, nh, s_vp0),
                    _vec(VecOp.MUL, s_t1, s_t1, nh, s_t2),
                    _vec(VecOp.ADD, s_t1, s_ru, nh, s_t1),
                    _vec(VecOp.MUL, s_t1, s_t1, nh, s_neg_a),
                    _vec(VecOp.EXP, s_decay, s_t1, nh),
                    wait_comp(),
                ])

                # 4. Gated Delta Rule Recurrence across 16 heads (S_h ping-pong in w_ping / w_pong -> 0 bank conflicts!)
                st_bytes = kd * vd * self.state_elem_bytes  # 32 KB (BF16) or 64 KB (FP32) per head
                assert st_bytes <= sram.w_slot_bytes, f"DeltaNet state {st_bytes}B exceeds weight slot {sram.w_slot_bytes}B"
                st_fmt = int(FMT_TO_CODE[self.state_dtype])
                bufs = (sram.w_ping, sram.w_pong)
                sched.prog.append(Inst(op=Op.DMA_LOAD, slot=0, fmt=st_fmt, sram_addr=bufs[0], dram_addr=la.rec_state_dram, size=st_bytes))

                for h in range(nh):
                    cs = h & 1
                    ns = cs ^ 1
                    cbuf, nbuf = bufs[cs], bufs[ns]
                    sched.prog.append(wait_dma(1 << cs))
                    if h + 1 < nh:
                        if h >= 1:
                            sched.prog.append(wait_dma(1 << ns))
                        sched.prog.append(
                            Inst(op=Op.DMA_LOAD, slot=ns, fmt=st_fmt, sram_addr=nbuf, dram_addr=la.rec_state_dram + (h + 1) * st_bytes, size=st_bytes)
                        )
                    self._emit_deltanet_head_step(
                        sched.prog,
                        cbuf=cbuf,
                        cs=cs,
                        st_fmt=st_fmt,
                        rec_dram=la.rec_state_dram + h * st_bytes,
                        st_bytes=st_bytes,
                        qh=s_q_lin + h * kd * 2,
                        kh=s_k_lin + h * kd * 2,
                        vh=s_v_lin + h * vd * 2,
                        oh=s_o + h * vd * 2,
                        s_decay_h=s_decay + h * 2,
                        s_beta_h=s_beta + h * 2,
                        s_kv_mem=s_kv_mem,
                        s_delta=s_delta,
                        s_delta_fp32=s_delta_fp32,
                        s_state_tmp=s_state_tmp,
                    )
                sched.prog.append(wait_dma((1 << 0) | (1 << 1)))

                # 5. Gated RMSNorm (RMSNorm(o) * silu(z)) + out_proj + residual
                sched.prog.extend([
                    Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=s_o, src0=s_o, src1=s_qn_w, dim0=nh, dim1=kd, dim2=self.eps_pow),
                    _vec(VecOp.SILU, s_z, s_z, lin_d),
                    _vec(VecOp.MUL, s_o, s_o, lin_d, s_z),
                ])
                sched.prefetch_first_tile(la.out_dram, d, lin_d, self.linear_fmt, self.n_tile)
                sched.prog.append(wait_comp())
                sched.emit_linear_decode(dst_sram=s_tmp, src_sram=s_o, w_dram=la.out_dram, m=1, n=d, k=lin_d, fmt=self.linear_fmt, n_tile=self.n_tile)
                sched.prog.append(wait_comp())
                sched.prog.append(_vec(VecOp.ADD, s_x, s_x, d, s_tmp))
                sched.prog.append(wait_comp())

            else:
                # Full Gated GQA Attention layer (Qwen3.5 layers 3, 7, 11, 15, 19, 23)
                sched.prog.extend([
                    Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_norm_w, dram_addr=la.norm1_dram, size=d * 2),
                    Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_qn_w, dram_addr=la.q_norm_dram, size=self.hd * 2),
                    Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_kn_w, dram_addr=la.k_norm_dram, size=self.hd * 2),
                    wait_dma(1 << 2),
                    Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=s_norm, src0=s_x, src1=s_norm_w, dim0=1, dim1=d, dim2=self.eps_pow),
                ])
                q_dim = self.n_h * self.hd
                sched.prefetch_first_tile(la.q_dram, q_dim, d, self.linear_fmt, self.n_tile)
                sched.prog.append(wait_comp())

                sched.emit_linear_decode(
                    dst_sram=s_mid, src_sram=s_norm, w_dram=la.q_dram, m=1, n=q_dim, k=d,
                    fmt=self.linear_fmt, n_tile=self.n_tile,
                    next_prefetch=(la.qgate_dram, q_dim, d, self.linear_fmt, self.n_tile),
                )
                sched.emit_linear_decode(
                    dst_sram=s_z, src_sram=s_norm, w_dram=la.qgate_dram, m=1, n=q_dim, k=d,
                    fmt=self.linear_fmt, n_tile=self.n_tile,
                    next_prefetch=(la.k_dram, self.kv_dim, d, self.linear_fmt, self.n_tile),
                )
                sched.emit_linear_decode(
                    dst_sram=s_k, src_sram=s_norm, w_dram=la.k_dram, m=1, n=self.kv_dim, k=d,
                    fmt=self.linear_fmt, n_tile=self.n_tile,
                    next_prefetch=(la.v_dram, self.kv_dim, d, self.linear_fmt, self.n_tile),
                )
                sched.emit_linear_decode(
                    dst_sram=s_v, src_sram=s_norm, w_dram=la.v_dram, m=1, n=self.kv_dim, k=d,
                    fmt=self.linear_fmt, n_tile=self.n_tile,
                )
                sched.prog.append(wait_comp())

                # QK-Norm + Partial RoPE on first rot_dim=64 dims of each head
                sched.prog.append(Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=s_mid, src0=s_mid, src1=s_qn_w, dim0=self.n_h, dim1=self.hd, dim2=self.eps_pow))
                sched.prog.append(Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=s_k, src0=s_k, src1=s_kn_w, dim0=self.n_kv, dim1=self.hd, dim2=self.eps_pow))
                for h in range(self.n_h):
                    qh = s_mid + h * self.hd * 2
                    sched.prog.append(Inst(op=Op.ROPE, dst=qh, src0=qh, src1=s_rope, dim0=1, dim1=self.rot_dim))
                for kvh in range(self.n_kv):
                    kh = s_k + kvh * self.hd * 2
                    sched.prog.append(Inst(op=Op.ROPE, dst=kh, src0=kh, src1=s_rope, dim0=1, dim1=self.rot_dim))
                sched.prog.append(wait_comp())

                # Bank-separated ping-pong tiled FlashAttention (Banks 1 & 2, slots 2 & 3)
                emit_tiled_flash_attention(
                    sched.prog,
                    fa=fa,
                    s_q=s_mid,
                    s_k=s_k,
                    s_v=s_v,
                    s_o=s_o,
                    s_scale=s_scale,
                    k_cache_dram=la.k_cache_dram,
                    v_cache_dram=la.v_cache_dram,
                    n_h=self.n_h,
                    n_kv=self.n_kv,
                    hd=self.hd,
                    pos=pos,
                    max_ctx=self.max_ctx,
                )

                # Output gate: attn_out * sigmoid(gate) + o_proj + residual
                sched.prog.extend([
                    _vec(VecOp.SIGMOID, s_z, s_z, q_dim),
                    _vec(VecOp.MUL, s_o, s_o, q_dim, s_z),
                ])
                sched.prefetch_first_tile(la.o_dram, d, q_dim, self.linear_fmt, self.n_tile)
                sched.prog.append(wait_comp())
                sched.emit_linear_decode(dst_sram=s_tmp, src_sram=s_o, w_dram=la.o_dram, m=1, n=d, k=q_dim, fmt=self.linear_fmt, n_tile=self.n_tile)
                sched.prog.append(wait_comp())
                sched.prog.append(_vec(VecOp.ADD, s_x, s_x, d, s_tmp))
                sched.prog.append(wait_comp())

            # Shared SwiGLU MLP + residual
            self._emit_swiglu_mlp(
                sched,
                s_x=s_x, s_norm=s_norm, s_gate=s_mid, s_up=s_up, s_o=s_o, s_tmp=s_tmp,
                norm2_dram=la.norm2_dram, s_norm_w=s_norm_w,
                gate_dram=la.gate_dram, up_dram=la.up_dram,
                down_chunks_dram=la.down_chunks_dram, down_chunk_k=self.down_chunk,
                gate_fmt=self.linear_fmt, up_fmt=self.linear_fmt, down_fmt=self.linear_fmt,
            )

        # Final RMSNorm + store hidden state (+ optional lm_head)
        sched.prog.extend([
            Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_norm_w, dram_addr=self.final_norm_dram, size=d * 2),
            wait_dma(1 << 2),
            Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=s_norm, src0=s_x, src1=s_norm_w, dim0=1, dim1=d, dim2=self.eps_pow),
            wait_comp(),
            Inst(op=Op.DMA_STORE, slot=2, fmt=bf16_fmt, sram_addr=s_norm, dram_addr=self.out_hidden_dram, size=d * 2),
            wait_dma(1 << 2),
        ])

        run_head = self.include_lm_head if compute_logits is None else (self.include_lm_head and compute_logits)
        if run_head:
            # Stream lm_head in chunks fitting s_mid in Bank 0 (12 KB fits 4096 * 2 = 8 KB cleanly)
            chunk_n = min(self.vocab, max(inter, self.lin_qkv_dim), 4096)
            self._emit_lm_head(sched, s_src=s_norm, s_logits=s_mid, chunk_n=chunk_n, prefetch_first=True)

        sched.prog.append(Inst(op=Op.HALT))
        prog_bytes = encode_program(sched.prog)
        if verify_banks:
            verify_program_zero_bank_conflicts(prog_bytes, self.cfg).raise_if_failed()
        return prog_bytes

    @property
    def dram_used_bytes(self) -> int:
        return self.dram_used

    def decode_step(self, token_id: int, pos: int, *, compute_logits: bool | None = None) -> tuple[np.ndarray, ExecResult]:
        """Run one full hybrid decode step and return (logits or final_hidden, ExecResult)."""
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
