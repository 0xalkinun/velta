"""Full multi-layer Hybrid SSM + Attention compiler for Velta (Qwen3.5 Gated DeltaNet + GQA).

Compiles real HuggingFace Qwen3.5 hybrid models (3x Gated DeltaNet linear_attention layers
+ 1x Gated GQA full_attention layer repeated) to Velta's frozen 16-opcode ISA with zero
ISA changes, zero host CPU fallback ops, and zero SRAM bank conflicts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .compile import (
    DoubleBufferScheduler,
    SRAMPlan,
    _align,
    _row_bytes,
    alloc_flash_attn_sram,
    build_flash_attn_consts,
    emit_tiled_flash_attention,
    flash_attn_tile_size,
    wait_comp,
    wait_dma,
)
from .ir import SafetensorsStore
from .isa import (
    FMT_TO_CODE,
    MM_ACCUMULATE,
    MM_OUT_FP32,
    MM_SRC1_FP32,
    MM_TRANSPOSE_B,
    VEC_DST_FP32,
    VEC_SRC0_FP32,
    VEC_SRC1_FP32,
    Inst,
    Op,
    ReduceOp,
    VecOp,
    encode_program,
)
from .quant import QuantTensor, bf16_round, quantize
from .runtime import ExecResult, SimBackend, VeltaBackend
from .sim import EDGE_LPDDR5X_CFG, SimStats, TileConfig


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


class CompiledHybridModel:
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

        # Precompute partial RoPE cos/sin [max_ctx, 2, rot_dim//2]
        inv_freq = 1.0 / (self.rope_theta ** (np.arange(0, self.rot_dim, 2, dtype=np.float32) / self.rot_dim))
        self.rope_dram: list[int] = []
        for pos in range(max_ctx):
            ang = pos * inv_freq
            self.rope_dram.append(self._write_bf16(np.stack([np.cos(ang), np.sin(ang)], axis=0)))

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

    def _alloc_dram(self, nbytes: int) -> int:
        addr = self._dram_ptr
        self._dram_ptr = _align(addr + nbytes, 64)
        return addr

    def _write_bf16(self, arr: np.ndarray) -> int:
        a = self._alloc_dram(arr.size * 2)
        self.backend.write_bf16(a, arr)
        return a

    def _write_quant(self, q: QuantTensor) -> int:
        from .quant import pack_blocks
        raw = pack_blocks(q)
        a = self._alloc_dram(len(raw))
        self.backend.write_dram(a, raw)
        return a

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

    def _emit_mlp(
        self,
        sched: DoubleBufferScheduler,
        *,
        s_x: int,
        s_norm: int,
        s_norm_w: int,
        s_mid: int,
        s_up: int,
        s_tmp: int,
        s_o: int,
        norm2_dram: int,
        gate_dram: int,
        up_dram: int,
        down_chunks_dram: list[int],
    ) -> None:
        d, inter = self.d, self.inter
        sched.prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_norm_w, dram_addr=norm2_dram, size=d * 2))
        sched.prog.append(wait_dma(1 << 2))
        sched.prog.append(Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=s_norm, src0=s_x, src1=s_norm_w, dim0=1, dim1=d, dim2=self.eps_pow))
        sched.prefetch_first_tile(gate_dram, inter, d, self.linear_fmt, self.n_tile)
        sched.prog.append(wait_comp())

        sched.emit_linear_decode(
            dst_sram=s_mid, src_sram=s_norm, w_dram=gate_dram, m=1, n=inter, k=d,
            fmt=self.linear_fmt, n_tile=self.n_tile,
            next_prefetch=(up_dram, inter, d, self.linear_fmt, self.n_tile),
        )
        sched.emit_linear_decode(
            dst_sram=s_up, src_sram=s_norm, w_dram=up_dram, m=1, n=inter, k=d,
            fmt=self.linear_fmt, n_tile=self.n_tile,
            next_prefetch=(down_chunks_dram[0], d, self.down_chunk, self.linear_fmt, self.n_tile),
        )
        sched.prog.append(wait_comp())
        vr, vc = (inter // 2048, 2048) if inter > 4095 else (1, inter)
        sched.prog.append(Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SILU, dst=s_mid, src0=s_mid, dim0=vr, dim1=vc))
        sched.prog.append(Inst(op=Op.VEC_ELEMWISE, subop=VecOp.MUL, dst=s_mid, src0=s_mid, src1=s_up, dim0=vr, dim1=vc))
        sched.prog.append(wait_comp())

        # K-chunked down_proj ([d, 6144] -> 3 x [d, 2048])
        for kc, d_dram in enumerate(down_chunks_dram):
            nxt = (down_chunks_dram[kc + 1], d, self.down_chunk, self.linear_fmt, self.n_tile) if kc + 1 < len(down_chunks_dram) else None
            dst = s_o if kc == 0 else s_tmp
            sched.emit_linear_decode(
                dst_sram=dst, src_sram=s_mid + kc * self.down_chunk * 2, w_dram=d_dram, m=1, n=d, k=self.down_chunk,
                fmt=self.linear_fmt, n_tile=self.n_tile, next_prefetch=nxt,
            )
            sched.prog.append(wait_comp())
            if kc > 0:
                sched.prog.append(Inst(op=Op.VEC_ELEMWISE, subop=VecOp.ADD, dst=s_o, src0=s_o, src1=s_tmp, dim0=1, dim1=d))
                sched.prog.append(wait_comp())

        sched.prog.append(Inst(op=Op.VEC_ELEMWISE, subop=VecOp.ADD, dst=s_x, src0=s_x, src1=s_o, dim0=1, dim1=d))
        sched.prog.append(wait_comp())

    def build_step_program(self, pos: int, *, compute_logits: bool | None = None, verify_banks: bool = True) -> bytes:
        """Compile a deterministic decode step for token position `pos`."""
        assert 0 <= pos < self.max_ctx
        sram = SRAMPlan.for_cfg(self.cfg)
        bank = self.cfg.sram_bank_bytes
        d, inter = self.d, self.inter
        nh, kd, vd = self.lin_vh, self.lin_kd, self.lin_vd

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
            Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_x, dram_addr=self.x_dram, size=d * 2),
            Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_scale, dram_addr=self.attn_scale_dram, size=2),
            Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_l2_q, dram_addr=self.l2_q_w_dram, size=kd * 2),
            Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_l2_k, dram_addr=self.l2_k_w_dram, size=kd * 2),
            Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_sp_c, dram_addr=self.sp_consts_dram, size=self.sp_consts_bytes),
            Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_rope, dram_addr=self.rope_dram[pos], size=self.rot_dim * 2),
            Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=fa.consts, dram_addr=self.fa_consts_dram, size=self.fa_consts_bytes),
            wait_dma(1 << 2),
        ])

        for la in self.layers:
            if isinstance(la, _LinearAttnAddr):
                # 1. Input RMSNorm + double-buffered linear projections
                sched.prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_norm_w, dram_addr=la.norm1_dram, size=d * 2))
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
                        Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_conv, dram_addr=cc_dram, size=chunk_w_b + chunk_st_b),
                        wait_dma(1 << 2),
                        Inst(op=Op.CONV_STEP, dst=c_sram, src0=c_sram, src1=s_conv, dim0=self.conv_chunk, dim1=self.conv_k),
                        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SILU, dst=c_sram, src0=c_sram, dim0=1, dim1=self.conv_chunk),
                        wait_comp(),
                        Inst(op=Op.DMA_STORE, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_conv + chunk_w_b, dram_addr=cc_dram + chunk_w_b, size=chunk_st_b),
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
                    Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_neg_a, dram_addr=la.neg_a_dram, size=nh * 2),
                    Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_dt_b, dram_addr=la.dt_bias_dram, size=nh * 2),
                    Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_qn_w, dram_addr=la.gnorm_w_dram, size=kd * 2),
                    wait_dma(1 << 2),
                    Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=s_q_lin, src0=s_q_lin, src1=s_l2_q, dim0=nh, dim1=kd, dim2=6),
                    Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=s_k_lin, src0=s_k_lin, src1=s_l2_k, dim0=nh, dim1=kd, dim2=6),
                    Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SIGMOID, dst=s_beta, src0=s_b, dim0=1, dim1=nh),
                    Inst(op=Op.VEC_ELEMWISE, subop=VecOp.ADD, dst=s_t2, src0=s_a, src1=s_dt_b, dim0=1, dim1=nh),
                    Inst(op=Op.VEC_ELEMWISE, subop=VecOp.RELU, dst=s_ru, src0=s_t2, dim0=1, dim1=nh),
                    Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SCALE, dst=s_t1, src0=s_ru, src1=s_cm2, dim0=1, dim1=nh),
                    Inst(op=Op.VEC_ELEMWISE, subop=VecOp.ADD, dst=s_t1, src0=s_t2, src1=s_t1, dim0=1, dim1=nh),
                    Inst(op=Op.VEC_ELEMWISE, subop=VecOp.EXP, dst=s_t2, src0=s_t1, dim0=1, dim1=nh),  # t = exp(-|u|)
                    Inst(op=Op.VEC_ELEMWISE, subop=VecOp.MUL, dst=s_t1, src0=s_t2, src1=s_vp3, dim0=1, dim1=nh),
                    Inst(op=Op.VEC_ELEMWISE, subop=VecOp.ADD, dst=s_t1, src0=s_t1, src1=s_vp2, dim0=1, dim1=nh),
                    Inst(op=Op.VEC_ELEMWISE, subop=VecOp.MUL, dst=s_t1, src0=s_t1, src1=s_t2, dim0=1, dim1=nh),
                    Inst(op=Op.VEC_ELEMWISE, subop=VecOp.ADD, dst=s_t1, src0=s_t1, src1=s_vp1, dim0=1, dim1=nh),
                    Inst(op=Op.VEC_ELEMWISE, subop=VecOp.MUL, dst=s_t1, src0=s_t1, src1=s_t2, dim0=1, dim1=nh),
                    Inst(op=Op.VEC_ELEMWISE, subop=VecOp.ADD, dst=s_t1, src0=s_t1, src1=s_vp0, dim0=1, dim1=nh),
                    Inst(op=Op.VEC_ELEMWISE, subop=VecOp.MUL, dst=s_t1, src0=s_t1, src1=s_t2, dim0=1, dim1=nh),
                    Inst(op=Op.VEC_ELEMWISE, subop=VecOp.ADD, dst=s_t1, src0=s_ru, src1=s_t1, dim0=1, dim1=nh),
                    Inst(op=Op.VEC_ELEMWISE, subop=VecOp.MUL, dst=s_t1, src0=s_t1, src1=s_neg_a, dim0=1, dim1=nh),
                    Inst(op=Op.VEC_ELEMWISE, subop=VecOp.EXP, dst=s_decay, src0=s_t1, dim0=1, dim1=nh),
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
                    qh = s_q_lin + h * kd * 2
                    kh = s_k_lin + h * kd * 2
                    vh = s_v_lin + h * vd * 2
                    oh = s_o + h * vd * 2
                    if self.state_dtype == "fp32":
                        sched.prog.extend([
                            Inst(op=Op.VEC_ELEMWISE, flags=VEC_SRC0_FP32 | VEC_DST_FP32, subop=VecOp.SCALE, dst=cbuf, src0=cbuf, src1=s_decay + h * 2, dim0=kd, dim1=vd),
                            wait_comp(),
                            Inst(op=Op.MATMUL_BF16, flags=MM_SRC1_FP32 | MM_TRANSPOSE_B | MM_OUT_FP32, dst=s_kv_mem, src0=kh, src1=cbuf, dim0=1, dim1=vd, dim2=kd),
                            wait_comp(),
                            Inst(op=Op.VEC_ELEMWISE, flags=VEC_SRC1_FP32 | VEC_DST_FP32, subop=VecOp.SUB, dst=s_delta_fp32, src0=vh, src1=s_kv_mem, dim0=1, dim1=vd),
                            Inst(op=Op.VEC_ELEMWISE, flags=VEC_SRC0_FP32, subop=VecOp.SCALE, dst=s_delta, src0=s_delta_fp32, src1=s_beta + h * 2, dim0=1, dim1=vd),
                            wait_comp(),
                            Inst(op=Op.MATMUL_BF16, flags=MM_ACCUMULATE | MM_OUT_FP32, dst=cbuf, src0=kh, src1=s_delta, dim0=kd, dim1=vd, dim2=1),
                            wait_comp(),
                            Inst(op=Op.MATMUL_BF16, flags=MM_SRC1_FP32 | MM_TRANSPOSE_B, dst=oh, src0=qh, src1=cbuf, dim0=1, dim1=vd, dim2=kd),
                            wait_comp(),
                            Inst(op=Op.DMA_STORE, slot=cs, fmt=st_fmt, sram_addr=cbuf, dram_addr=la.rec_state_dram + h * st_bytes, size=st_bytes),
                        ])
                    else:
                        sched.prog.extend([
                            Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SCALE, dst=cbuf, src0=cbuf, src1=s_decay + h * 2, dim0=kd, dim1=vd),
                            wait_comp(),
                            Inst(op=Op.MATMUL_BF16, flags=MM_TRANSPOSE_B, dst=s_kv_mem, src0=kh, src1=cbuf, dim0=1, dim1=vd, dim2=kd),
                            wait_comp(),
                            Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SUB, dst=s_delta, src0=vh, src1=s_kv_mem, dim0=1, dim1=vd),
                            Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SCALE, dst=s_delta, src0=s_delta, src1=s_beta + h * 2, dim0=1, dim1=vd),
                            wait_comp(),
                            Inst(op=Op.MATMUL_BF16, dst=s_state_tmp, src0=kh, src1=s_delta, dim0=kd, dim1=vd, dim2=1),
                            wait_comp(),
                            Inst(op=Op.VEC_ELEMWISE, subop=VecOp.ADD, dst=cbuf, src0=cbuf, src1=s_state_tmp, dim0=kd, dim1=vd),
                            wait_comp(),
                            Inst(op=Op.MATMUL_BF16, flags=MM_TRANSPOSE_B, dst=oh, src0=qh, src1=cbuf, dim0=1, dim1=vd, dim2=kd),
                            wait_comp(),
                            Inst(op=Op.DMA_STORE, slot=cs, fmt=st_fmt, sram_addr=cbuf, dram_addr=la.rec_state_dram + h * st_bytes, size=st_bytes),
                        ])
                sched.prog.append(wait_dma((1 << 0) | (1 << 1)))

                # 5. Gated RMSNorm (RMSNorm(o) * silu(z)) + out_proj + residual
                sched.prog.extend([
                    Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=s_o, src0=s_o, src1=s_qn_w, dim0=nh, dim1=kd, dim2=self.eps_pow),
                    Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SILU, dst=s_z, src0=s_z, dim0=1, dim1=lin_d),
                    Inst(op=Op.VEC_ELEMWISE, subop=VecOp.MUL, dst=s_o, src0=s_o, src1=s_z, dim0=1, dim1=lin_d),
                ])
                sched.prefetch_first_tile(la.out_dram, d, lin_d, self.linear_fmt, self.n_tile)
                sched.prog.append(wait_comp())
                sched.emit_linear_decode(dst_sram=s_tmp, src_sram=s_o, w_dram=la.out_dram, m=1, n=d, k=lin_d, fmt=self.linear_fmt, n_tile=self.n_tile)
                sched.prog.append(wait_comp())
                sched.prog.append(Inst(op=Op.VEC_ELEMWISE, subop=VecOp.ADD, dst=s_x, src0=s_x, src1=s_tmp, dim0=1, dim1=d))
                sched.prog.append(wait_comp())

            else:
                # Full Gated GQA Attention layer (Qwen3.5 layers 3, 7, 11, 15, 19, 23)
                sched.prog.extend([
                    Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_norm_w, dram_addr=la.norm1_dram, size=d * 2),
                    Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_qn_w, dram_addr=la.q_norm_dram, size=self.hd * 2),
                    Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_kn_w, dram_addr=la.k_norm_dram, size=self.hd * 2),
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
                    Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SIGMOID, dst=s_z, src0=s_z, dim0=1, dim1=q_dim),
                    Inst(op=Op.VEC_ELEMWISE, subop=VecOp.MUL, dst=s_o, src0=s_o, src1=s_z, dim0=1, dim1=q_dim),
                ])
                sched.prefetch_first_tile(la.o_dram, d, q_dim, self.linear_fmt, self.n_tile)
                sched.prog.append(wait_comp())
                sched.emit_linear_decode(dst_sram=s_tmp, src_sram=s_o, w_dram=la.o_dram, m=1, n=d, k=q_dim, fmt=self.linear_fmt, n_tile=self.n_tile)
                sched.prog.append(wait_comp())
                sched.prog.append(Inst(op=Op.VEC_ELEMWISE, subop=VecOp.ADD, dst=s_x, src0=s_x, src1=s_tmp, dim0=1, dim1=d))
                sched.prog.append(wait_comp())

            # Shared SwiGLU MLP + residual
            self._emit_mlp(
                sched,
                s_x=s_x, s_norm=s_norm, s_norm_w=s_norm_w, s_mid=s_mid, s_up=s_up, s_tmp=s_tmp, s_o=s_o,
                norm2_dram=la.norm2_dram, gate_dram=la.gate_dram, up_dram=la.up_dram, down_chunks_dram=la.down_chunks_dram,
            )

        # Final RMSNorm + store hidden state (+ optional lm_head)
        sched.prog.extend([
            Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_norm_w, dram_addr=self.final_norm_dram, size=d * 2),
            wait_dma(1 << 2),
            Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=s_norm, src0=s_x, src1=s_norm_w, dim0=1, dim1=d, dim2=self.eps_pow),
            wait_comp(),
            Inst(op=Op.DMA_STORE, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_norm, dram_addr=self.out_hidden_dram, size=d * 2),
            wait_dma(1 << 2),
        ])

        run_head = self.include_lm_head if compute_logits is None else (self.include_lm_head and compute_logits)
        if run_head:
            # Stream lm_head in chunks fitting s_mid in Bank 0
            chunk_n = min(self.vocab, max(inter, self.lin_qkv_dim), 4096)
            s_log = s_mid  # 12 KB fits 4096 * 2 = 8 KB cleanly
            row_b = _row_bytes(d, self.head_fmt)
            sched.prefetch_first_tile(self.lm_head_dram, min(chunk_n, self.vocab), d, self.head_fmt, self.n_tile)
            for v0 in range(0, self.vocab, chunk_n):
                vn = min(chunk_n, self.vocab - v0)
                nxt = (self.lm_head_dram + (v0 + chunk_n) * row_b, min(chunk_n, self.vocab - v0 - chunk_n), d, self.head_fmt, self.n_tile) if v0 + chunk_n < self.vocab else None
                sched.emit_linear_decode(
                    dst_sram=s_log, src_sram=s_norm, w_dram=self.lm_head_dram + v0 * row_b,
                    m=1, n=vn, k=d, fmt=self.head_fmt, n_tile=self.n_tile, next_prefetch=nxt,
                )
                sched.prog.append(wait_comp())
                sched.prog.append(Inst(op=Op.DMA_STORE, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_log, dram_addr=self.logits_dram + v0 * 2, size=vn * 2))
                sched.prog.append(wait_dma(1 << 2))

        sched.prog.append(Inst(op=Op.HALT))
        prog_bytes = encode_program(sched.prog)
        if verify_banks:
            from velta.compiler import verify_program_zero_bank_conflicts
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
