/* Velta C11/C++17 host runtime ABI (libvelta).
 *
 * One API over three backends:
 *   - VELTA_BACKEND_SIM: DRAM in host memory, and a callback that runs the program (velta.NativeBackend passes
 *     the Python simulator).
 *   - VELTA_BACKEND_VERILATOR: runs a Verilator build of the AXI top level as a child process, once per
 *     velta_execute(), and exchanges DRAM through files.
 *   - VELTA_BACKEND_MMIO: maps the AXI4-Lite registers and DRAM of an FPGA board from two files, such as
 *     /dev/uio0 and a reserved DRAM buffer. Linux only. Not yet run on hardware.
 *
 * Calls on one context are not thread safe.
 */

#ifndef VELTA_H
#define VELTA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* AXI4-Lite registers: byte offsets of 32-bit little-endian registers, named as in the RTL register map.
 * libvelta does not use the IMEM_* registers (MMIO program mode). It does not yet read FAULT or FAULT_PC, or
 * set WDOG_LIMIT. */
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
#define VELTA_REG_FAULT          0x5Cu
#define VELTA_REG_FAULT_PC       0x60u
#define VELTA_REG_WDOG_LIMIT     0x64u

/* VELTA_REG_CTRL bits. Soft reset takes priority over start. */
#define VELTA_CTRL_START      0x1u
#define VELTA_CTRL_SOFT_RESET 0x2u

/* VELTA_REG_STATUS bits. */
#define VELTA_STATUS_HALTED        0x1u
#define VELTA_STATUS_SOFT_RST_PEND 0x2u
#define VELTA_STATUS_FAULT         0x4u

/* The longest program in instructions (PROG_LEN has 24 bits), and the size of the 40-bit DRAM address space. */
#define VELTA_PROG_LEN_MAX    0xFFFFFFu
#define VELTA_DRAM_ADDR_LIMIT (1ULL << 40)

/* Return codes. After an error on a non-NULL context, velta_last_error() describes it. velta_open() has no
 * context to hold a message. */
typedef enum velta_status {
    VELTA_OK = 0,
    VELTA_ERR_INVALID_ARG = -1, /* A NULL pointer, a bad option, or a malformed program. */
    VELTA_ERR_IO = -2,          /* A file, pipe or mmap error, or an MMIO STATUS read of 0xFFFFFFFF. */
    VELTA_ERR_OOB = -3,         /* An access outside DRAM, or out of host memory. */
    VELTA_ERR_TIMEOUT = -4,     /* The Verilator process or the MMIO device ran past timeout_ms. */
    VELTA_ERR_EXEC = -5,        /* Verilator did not run, failed or printed bad telemetry, or an internal error. */
    VELTA_ERR_UNSUPPORTED = -6  /* A SIM context without sim_fn. */
} velta_status_t;

typedef enum velta_backend_kind {
    VELTA_BACKEND_SIM = 0,
    VELTA_BACKEND_VERILATOR = 1,
    VELTA_BACKEND_MMIO = 2
} velta_backend_kind_t;

/* Telemetry from velta_execute(). velta_execute() zeroes it first, and fields a backend does not report stay 0.
 * tag is NUL terminated and names the source: "[sim]" (or what sim_fn wrote), the harness tag such as
 * "[verilator-axi4]" or "[verilator-axi4-ddr4]", or "[fpga]".
 * VERILATOR: axi_rd_beats and axi_wr_beats are the printed averages times the burst counts, rounded.
 * MMIO: every counter comes from its register, so each wraps at 2^32. */
typedef struct velta_exec_result {
    char tag[32];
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

/* Runs a program for VELTA_BACKEND_SIM. dram is the whole host DRAM (dram_size bytes) and may be changed in place.
 * Returns VELTA_OK or an error code, which velta_execute() returns. If tag is left empty it becomes "[sim]". */
typedef int (*velta_sim_exec_fn)(void* user_data, uint8_t* dram, size_t dram_size, const uint8_t* program,
                                 size_t prog_bytes, uint64_t dram_used, velta_exec_result_t* res);

/* Options for velta_open(). Each field is read only by the backends named in its comment. */
typedef struct velta_open_opts {
    velta_backend_kind_t kind;
    const char* ctrl_path;     /* MMIO: file to map the registers from, such as /dev/uio0. */
    const char* dram_path;     /* MMIO: file to map DRAM from. */
    const char* verilator_bin; /* VERILATOR: harness binary. NULL or "" reads $VELTA_VERILATOR_BIN. */
    const char* dram_mode;     /* VERILATOR: NULL, "", "fixed", "ddr4" or "lpddr5x". NULL and "" mean "fixed". */
    double clk_mhz;            /* VERILATOR: clock for the DDR4 and LPDDR5X models. Finite; <= 0 means 250. */
    size_t ctrl_size;          /* MMIO: bytes of registers to map, at least 0x60. */
    size_t dram_size;          /* All: DRAM bytes, 1 to VELTA_DRAM_ADDR_LIMIT. */
    uint64_t dram_offset;      /* MMIO: page-aligned offset of DRAM in dram_path. */
    uint32_t timeout_ms;       /* VERILATOR: 0 means no timeout. MMIO: 0 means 30000. */
    velta_sim_exec_fn sim_fn;  /* SIM: the program runner. Without it velta_execute() fails. */
    void* sim_user_data;       /* SIM: passed to sim_fn as user_data. */
} velta_open_opts_t;

typedef struct velta_ctx velta_ctx_t;

/* Creates a context in *out. SIM and VERILATOR allocate zeroed host DRAM. VERILATOR checks that the binary is an
 * executable file. MMIO opens and maps both files, and a regular file must be long enough. On failure *out is NULL
 * and there is no error message. */
int velta_open(const velta_open_opts_t* opts, velta_ctx_t** out);

/* Copy nbytes to or from DRAM at addr. The range must lie inside dram_size. nbytes may be 0, with a NULL buffer. */
int velta_write_dram(velta_ctx_t* ctx, uint64_t addr, const void* src, size_t nbytes);
int velta_read_dram(velta_ctx_t* ctx, uint64_t addr, void* dst, size_t nbytes);

/* Runs a program of 16-byte instructions, 1 to VELTA_PROG_LEN_MAX of them, and fills *res. dram_used is the number
 * of bytes at the start of DRAM that hold the program's data, at most dram_size.
 * The program's DRAM address is the first 64-byte boundary at or after dram_used. It must end below
 * VELTA_DRAM_ADDR_LIMIT.
 * VERILATOR: only the dram_used bytes go to the harness and come back. The harness places the program itself.
 * MMIO: soft-resets the device, copies the program to its address, which must end within dram_size, starts it,
 * and waits for STATUS.halted. */
int velta_execute(velta_ctx_t* ctx, const void* program, size_t prog_bytes, uint64_t dram_used,
                  velta_exec_result_t* res);

/* The message for the last failed call on ctx, or "" if there is none or ctx is NULL. Valid until the next call. */
const char* velta_last_error(const velta_ctx_t* ctx);

/* Frees ctx and unmaps any MMIO mappings. NULL is allowed. */
void velta_close(velta_ctx_t* ctx);

#ifdef __cplusplus
}
#endif

#endif /* VELTA_H */
