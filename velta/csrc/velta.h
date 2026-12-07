/* Velta C11/C++17 host runtime ABI (libvelta).
 *
 * Pure zero-dependency native runtime for Velta accelerators supporting:
 *   - VELTA_BACKEND_SIM       : host DRAM buffer + in-process simulator callback
 *   - VELTA_BACKEND_VERILATOR : out-of-process Verilator AXI4-MM/AXI4-Lite runner
 *   - VELTA_BACKEND_MMIO      : Linux mmap AXI4-Lite BAR + DDR4/HBM FPGA driver
 */

#ifndef VELTA_H
#define VELTA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Documented AXI4-Lite register map (byte offsets, 32-bit little-endian). */
#define VELTA_REG_CTRL           0x00u
#define VELTA_REG_STATUS         0x04u
#define VELTA_REG_CYCLE_COUNT    0x08u
#define VELTA_REG_INST_COUNT     0x0Cu
#define VELTA_REG_DMA_BUSY_CYC   0x10u
#define VELTA_REG_MAC_BUSY_CYC   0x14u
#define VELTA_REG_VEC_BUSY_CYC   0x18u
#define VELTA_REG_OVERLAP_CYC    0x1Cu
#define VELTA_REG_BANK_CONFLICTS 0x20u
#define VELTA_REG_AXI_RD_BEATS   0x24u
#define VELTA_REG_AXI_RD_BURSTS  0x28u
#define VELTA_REG_IMEM_WR_PC     0x30u
#define VELTA_REG_IMEM_W0        0x34u
#define VELTA_REG_IMEM_W1        0x38u
#define VELTA_REG_IMEM_W2        0x3Cu
#define VELTA_REG_IMEM_W3        0x40u
#define VELTA_REG_PROG_BASE_LO   0x44u
#define VELTA_REG_PROG_BASE_HI   0x48u
#define VELTA_REG_PROG_LEN       0x4Cu
#define VELTA_REG_ICACHE_MISSES  0x50u
#define VELTA_REG_AXI_WR_BEATS   0x54u
#define VELTA_REG_AXI_WR_BURSTS  0x58u

/* VELTA_REG_STATUS bit masks. */
#define VELTA_STATUS_HALTED        0x1u
#define VELTA_STATUS_SOFT_RST_PEND 0x2u

/* Hardware instruction & DRAM address capacity ceilings. */
#define VELTA_IMEM_MAX_INSTS     4096u
#define VELTA_PROG_LEN_MAX       0xFFFFFFu
#define VELTA_DRAM_ADDR_LIMIT    (1ULL << 40)

/* Status / error codes returned by libvelta API functions. */
typedef enum velta_status {
    VELTA_OK              =  0,
    VELTA_ERR_INVALID_ARG = -1,
    VELTA_ERR_IO          = -2,
    VELTA_ERR_OOB         = -3,
    VELTA_ERR_TIMEOUT     = -4,
    VELTA_ERR_EXEC        = -5,
    VELTA_ERR_UNSUPPORTED = -6
} velta_status_t;

/* Execution backend selector. */
typedef enum velta_backend_kind {
    VELTA_BACKEND_SIM       = 0,
    VELTA_BACKEND_VERILATOR = 1,
    VELTA_BACKEND_MMIO      = 2
} velta_backend_kind_t;

/* Provenance-tagged execution telemetry returned by velta_execute(). */
typedef struct velta_exec_result {
    char     tag[32];
    uint64_t cycles;
    uint64_t insts;
    uint64_t dma_cycles;
    uint64_t mac_cycles;
    uint64_t vec_cycles;
    uint64_t overlap_cycles;
    uint64_t bank_conflicts;
    uint64_t axi_rd_beats;
    uint64_t axi_rd_bursts;
    uint64_t axi_wr_beats;
    uint64_t axi_wr_bursts;
    uint64_t icache_misses;
} velta_exec_result_t;

/* In-process host/simulator execution bridge callback for VELTA_BACKEND_SIM. */
typedef int (*velta_sim_exec_fn)(
    void                *user_data,
    uint8_t             *dram,
    size_t               dram_size,
    const uint8_t       *program,
    size_t               prog_bytes,
    uint64_t             dram_used,
    velta_exec_result_t *res);

/* Backend creation options passed to velta_open(). */
typedef struct velta_open_opts {
    velta_backend_kind_t kind;
    const char          *ctrl_path;
    const char          *dram_path;
    const char          *verilator_bin;
    const char          *dram_mode;     /* NULL or "fixed" | "ddr4" | "lpddr5x" */
    double               clk_mhz;       /* <= 0 defaults to 250.0 */
    size_t               ctrl_size;     /* MMIO BAR size, must be >= 0x60 */
    size_t               dram_size;     /* Mapped or host DRAM size (> 0) */
    uint64_t             dram_offset;   /* MMIO DRAM file offset (page-aligned) */
    uint32_t             timeout_ms;    /* 0 defaults to 30000 ms for MMIO */
    velta_sim_exec_fn    sim_fn;
    void                *sim_user_data;
} velta_open_opts_t;

/* Opaque Velta runtime handle. */
typedef struct velta_ctx velta_ctx_t;

int         velta_open(const velta_open_opts_t *opts, velta_ctx_t **out);
int         velta_write_dram(velta_ctx_t *ctx, uint64_t addr, const void *src, size_t nbytes);
int         velta_read_dram(velta_ctx_t *ctx, uint64_t addr, void *dst, size_t nbytes);
int         velta_execute(velta_ctx_t *ctx, const void *program, size_t prog_bytes,
                          uint64_t dram_used, velta_exec_result_t *res);
int         velta_mmio_load_imem(velta_ctx_t *ctx, const void *program, size_t prog_bytes);
int         velta_set_timeout_ms(velta_ctx_t *ctx, uint32_t timeout_ms);
uint8_t    *velta_dram_ptr(velta_ctx_t *ctx, size_t *size_out);
const char *velta_last_error(const velta_ctx_t *ctx);
void        velta_close(velta_ctx_t *ctx);

#ifdef __cplusplus
}
#endif

#endif /* VELTA_H */
