"""Fast end-to-end regression suite runner for Velta."""

from __future__ import annotations

import sys

from tests import test_compiler, test_core, test_kernel, test_runtime, test_tools, test_torch

_MODULES = (test_core, test_compiler, test_torch, test_kernel, test_runtime, test_tools)
_BY_NAME = {fn.__name__: fn for mod in _MODULES for fn in mod.TESTS}
_ORDER = (
    "test_package_metadata", "test_isa_spec_present", "test_bf16_round_to_nearest_even",
    "test_quant_pack_sizes_and_zeros", "test_mx4_exact_grid_roundtrip",
    "test_quant_accuracy_and_matmul_golden", "test_roofline_analytical_invariants",
    "test_quant_sweep_torch_parity", "test_isa_binary_roundtrip",
    "test_quant_block_pack_roundtrip", "test_safetensors_and_gguf_loaders",
    "test_real_cached_safetensors_ir", "test_sim_dma_state_pool_and_loop",
    "test_sim_full_real_transformer_layer_bit_exact", "test_compile_tiled_gemm_prefill_bit_exact",
    "test_compile_full_real_model_decode_bw_gate", "test_compile_paged_kv_gather_bit_exact",
    "test_compile_real_vision_and_hybrid_ssm_blocks", "test_cosim_bundle_export_and_verify",
    "test_compile_yolo_conv2d_and_dit_adaln_bit_exact", "test_fpga_mmio_backend_and_gguf_compiled_decode",
    "test_multitile_ring_noc_scaling_real_weights", "test_compile_sparse_moe_top2_of_8_bit_exact",
    "test_compile_hybrid_qwen35_multilayer", "test_vla_robotics_pipeline_determinism",
    "test_fpga_1mb_qwen35_and_scheduler_clamping", "test_runtime_and_cli_bounds_checks",
    "test_scheduler_emit_loop_bit_exact_and_guards", "test_tiled_flash_attention_4k_ctx_1mb_sram",
    "test_fp32_deltanet_state_and_pytorch_parity", "test_rtl_exact_calibration_and_bank_conflict_stalls",
    "test_three_pass_compiler_and_static_bank_proof",
    "test_dynamic_sram_spilling_dram_states_and_on_demand_consts",
    "test_tiled_matmul_conv2d_kn_streaming_and_gather", "test_external_dram_arena_and_vel27_regressions",
    "test_torch_frontend_compile_and_backend",
    "test_torch_frontend_architectures_and_quant", "test_torch_frontend_dynamic_gather_norms_and_core_ops",
    "test_torch_frontend_flash_sdpa_grouped_conv_and_nhwc",
    "test_velta_kernel_dsl", "test_composable_custom_kernel_in_irgraph",
    "test_native_libvelta_runtime", "test_profiler_sanitizer_and_verify_cli",
    "test_docs_snippets_runnable",
    "test_vel28_slice1_compiler_and_model_regressions",
    "test_vel28_slice1_torch_regressions",
    "test_vel28_slice1_kernel_regressions",
    "test_vel28_slice2_tools_regressions",
    "test_vel28_slice2_core_cli_regressions",
    "test_vel28_slice2_runtime_regressions",
    "test_flash_attn_prefill_bkv_override_autosizing",
    "test_compiler_prefetch_gather_idx_fusion_and_mesh_bf16",
    "test_torch_frontend_const_buf_mutation_multi_subgraph_and_fold",
    "test_sim_dma_conflict_bounds_isa_quant_and_weights_safety",
    "test_native_default_timeout_and_mmio_soft_rst_pend",
)


def main(filters: list[str] | None = None) -> None:
    assert sum(len(m.TESTS) for m in _MODULES) == len(_BY_NAME), "Duplicate test name across modules"
    assert set(_ORDER) == set(_BY_NAME), "Mismatch between _ORDER and module TESTS"
    pats = [f.lower() for f in (filters if filters is not None else sys.argv[1:])]
    selected = [
        _BY_NAME[n] for n in _ORDER
        if not pats or any(p in n.lower() or p in _BY_NAME[n].__module__.lower() for p in pats)
    ]
    if not selected:
        raise SystemExit(f"No tests matched filters: {pats}")
    for fn in selected:
        fn()
    print(f"OK ({len(selected)} tests passed)")


if __name__ == "__main__":
    main()
