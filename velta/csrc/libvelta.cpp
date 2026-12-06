/* Velta production C++17 host runtime (libvelta).
 *
 * Implements the C ABI declared in velta.h with zero third-party dependencies.
 */

#include "velta.h"

#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

struct velta_ctx {
    velta_backend_kind_t kind = VELTA_BACKEND_SIM;
    size_t               dram_size = 0;
    size_t               ctrl_size = 0;
    uint32_t             timeout_ms = 30000;

    // Host DRAM storage for SIM and VERILATOR backends.
    std::vector<uint8_t> dram_buf;

    // SIM callback bridge.
    velta_sim_exec_fn    sim_fn = nullptr;
    void                *sim_user_data = nullptr;

    // VERILATOR runner configuration.
    std::string          verilator_bin;
    std::string          dram_mode = "fixed";
    double               clk_mhz = 250.0;

    // MMIO mappings & file descriptors.
    int                  ctrl_fd = -1;
    int                  dram_fd = -1;
    void                *ctrl_map = nullptr;
    void                *dram_map = nullptr;

    // Fixed-size error buffer (non-allocating, safe inside catch blocks).
    char                 last_error[512] = {0};

    ~velta_ctx() noexcept {
        if (dram_map != nullptr && dram_map != MAP_FAILED) {
            ::munmap(dram_map, dram_size);
        }
        if (ctrl_map != nullptr && ctrl_map != MAP_FAILED) {
            ::munmap(ctrl_map, ctrl_size);
        }
        if (dram_fd >= 0) {
            ::close(dram_fd);
        }
        if (ctrl_fd >= 0) {
            ::close(ctrl_fd);
        }
    }
};

namespace {

inline void clear_err(velta_ctx *ctx) noexcept {
    if (ctx != nullptr) {
        ctx->last_error[0] = '\0';
    }
}

inline void set_err(velta_ctx *ctx, const char *msg) noexcept {
    if (ctx == nullptr) return;
    if (msg == nullptr) {
        ctx->last_error[0] = '\0';
        return;
    }
    std::strncpy(ctx->last_error, msg, sizeof(ctx->last_error) - 1);
    ctx->last_error[sizeof(ctx->last_error) - 1] = '\0';
}

inline void copy_tag(char (&dst)[32], const char *src) noexcept {
    std::memset(dst, 0, sizeof(dst));
    if (src != nullptr) {
        std::strncpy(dst, src, sizeof(dst) - 1);
    }
}

inline uint32_t mmio_read32(const velta_ctx *ctx, uint32_t off) noexcept {
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    const auto *ptr = reinterpret_cast<const volatile uint32_t *>(
        static_cast<const uint8_t *>(ctx->ctrl_map) + off);
    uint32_t val = *ptr;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    return val;
}

inline void mmio_write32(velta_ctx *ctx, uint32_t off, uint32_t val) noexcept {
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    auto *ptr = reinterpret_cast<volatile uint32_t *>(
        static_cast<uint8_t *>(ctx->ctrl_map) + off);
    *ptr = val;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
}

bool check_range_oob(uint64_t addr, size_t nbytes, size_t limit) noexcept {
    if (addr > limit || nbytes > limit - addr) {
        return false;
    }
    if (addr > VELTA_DRAM_ADDR_LIMIT || nbytes > VELTA_DRAM_ADDR_LIMIT - addr) {
        return false;
    }
    return true;
}

bool check_regular_file_size(int fd, uint64_t offset, size_t length) noexcept {
    struct stat st;
    if (::fstat(fd, &st) != 0) {
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        return true; // Character devices (/dev/uio*, /dev/mem, /dev/xdma*) have st_size == 0.
    }
    if (st.st_size < 0) {
        return false;
    }
    uint64_t fsz = static_cast<uint64_t>(st.st_size);
    return offset <= fsz && length <= fsz - offset;
}

struct TempDirGuard {
    char path[PATH_MAX] = {0};

    explicit TempDirGuard(const char *dir) noexcept {
        if (dir != nullptr) {
            std::strncpy(path, dir, sizeof(path) - 1);
            path[sizeof(path) - 1] = '\0';
        }
    }

    ~TempDirGuard() noexcept {
        try {
            if (path[0] == '\0') return;
            static constexpr const char *kFiles[] = {"program.vbin", "dram_init.bin", "dram_rtl.bin"};
            char fbuf[PATH_MAX];
            for (const char *name : kFiles) {
                int n = std::snprintf(fbuf, sizeof(fbuf), "%s/%s", path, name);
                if (n > 0 && static_cast<size_t>(n) < sizeof(fbuf)) {
                    ::unlink(fbuf);
                }
            }
            ::rmdir(path);
        } catch (...) {
        }
    }
};

bool write_all_file(const std::string &path, const uint8_t *data, size_t nbytes, velta_ctx *ctx) {
    int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) {
        std::string msg = "failed to create temp file: " + path;
        set_err(ctx, msg.c_str());
        return false;
    }
    size_t written = 0;
    while (written < nbytes) {
        ssize_t n = ::write(fd, data + written, nbytes - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            std::string msg = "write failed for temp file: " + path;
            set_err(ctx, msg.c_str());
            ::close(fd);
            return false;
        }
        written += static_cast<size_t>(n);
    }
    if (::close(fd) != 0) {
        std::string msg = "close failed for temp file: " + path;
        set_err(ctx, msg.c_str());
        return false;
    }
    return true;
}

bool read_exact_file(const std::string &path, uint8_t *dst, size_t expected, velta_ctx *ctx) {
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        std::string msg = "failed to open output file: " + path;
        set_err(ctx, msg.c_str());
        return false;
    }
    struct stat st;
    if (::fstat(fd, &st) != 0 || st.st_size < 0 || static_cast<uint64_t>(st.st_size) != expected) {
        std::string msg = "unexpected dram_rtl.bin size (expected " + std::to_string(expected) + " bytes)";
        set_err(ctx, msg.c_str());
        ::close(fd);
        return false;
    }
    size_t got = 0;
    while (got < expected) {
        ssize_t n = ::read(fd, dst + got, expected - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            std::string msg = "read failed for output file: " + path;
            set_err(ctx, msg.c_str());
            ::close(fd);
            return false;
        }
        if (n == 0) {
            std::string msg = "premature EOF reading output file: " + path;
            set_err(ctx, msg.c_str());
            ::close(fd);
            return false;
        }
        got += static_cast<size_t>(n);
    }
    ::close(fd);
    return true;
}

bool parse_u64(const std::string &s, uint64_t &out) noexcept {
    if (s.empty() || s[0] == '-' || s[0] == '+') return false;
    errno = 0;
    char *endp = nullptr;
    unsigned long long v = std::strtoull(s.c_str(), &endp, 10);
    if (errno != 0 || endp != s.c_str() + s.size()) return false;
    out = static_cast<uint64_t>(v);
    return true;
}

bool parse_double(const std::string &s, double &out) noexcept {
    if (s.empty()) return false;
    errno = 0;
    char *endp = nullptr;
    double v = std::strtod(s.c_str(), &endp);
    if (errno != 0 || endp != s.c_str() + s.size() || !std::isfinite(v) || v < 0.0) return false;
    out = v;
    return true;
}

bool parse_verilator_telemetry(const std::string &output, velta_exec_result_t *res, velta_ctx *ctx) {
    size_t pos = 0;
    std::string line;
    while (pos < output.size()) {
        size_t nl = output.find('\n', pos);
        std::string cur = (nl == std::string::npos) ? output.substr(pos) : output.substr(pos, nl - pos);
        if (cur.find("[verilator-") != std::string::npos) {
            line = cur;
            break;
        }
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }
    if (line.empty()) {
        set_err(ctx, "missing [verilator-*] telemetry line in Verilator output");
        return false;
    }

    size_t tag_l = line.find('[');
    size_t tag_r = (tag_l != std::string::npos) ? line.find(']', tag_l) : std::string::npos;
    if (tag_l == std::string::npos || tag_r == std::string::npos || tag_r <= tag_l) {
        set_err(ctx, "malformed tag in Verilator telemetry");
        return false;
    }
    std::string tag = line.substr(tag_l, tag_r - tag_l + 1);
    copy_tag(res->tag, tag.c_str());

    bool has_cycles = false, has_insts = false, has_dma = false, has_ov = false;
    bool has_bursts = false, has_avg_b = false, has_bc = false;
    double avg_rd_beats = 0.0;
    double avg_wr_beats = 0.0;

    size_t i = tag_r + 1;
    while (i < line.size()) {
        while (i < line.size() && (line[i] == ' ' || line[i] == '\t' || line[i] == '\r')) ++i;
        if (i >= line.size()) break;
        size_t j = i;
        while (j < line.size() && line[j] != ' ' && line[j] != '\t' && line[j] != '\r') ++j;
        std::string tok = line.substr(i, j - i);
        i = j;

        size_t eq = tok.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 >= tok.size()) continue;
        std::string key = tok.substr(0, eq);
        std::string val = tok.substr(eq + 1);

        if (key == "cycles") {
            if (!parse_u64(val, res->cycles)) return false;
            has_cycles = true;
        } else if (key == "insts") {
            if (!parse_u64(val, res->insts)) return false;
            has_insts = true;
        } else if (key == "dma_cyc") {
            if (!parse_u64(val, res->dma_cycles)) return false;
            has_dma = true;
        } else if (key == "mac_cyc") {
            if (!parse_u64(val, res->mac_cycles)) return false;
        } else if (key == "vec_cyc") {
            if (!parse_u64(val, res->vec_cycles)) return false;
        } else if (key == "overlap") {
            if (!parse_u64(val, res->overlap_cycles)) return false;
            has_ov = true;
        } else if (key == "bursts") {
            if (!parse_u64(val, res->axi_rd_bursts)) return false;
            has_bursts = true;
        } else if (key == "avg_beats") {
            if (!parse_double(val, avg_rd_beats)) return false;
            has_avg_b = true;
        } else if (key == "bank_conflicts") {
            if (!parse_u64(val, res->bank_conflicts)) return false;
            has_bc = true;
        } else if (key == "icache_misses") {
            if (!parse_u64(val, res->icache_misses)) return false;
        } else if (key == "wr_bursts") {
            if (!parse_u64(val, res->axi_wr_bursts)) return false;
        } else if (key == "avg_wr_beats") {
            if (!parse_double(val, avg_wr_beats)) return false;
        }
    }

    if (!(has_cycles && has_insts && has_dma && has_ov && has_bursts && has_avg_b && has_bc)) {
        std::string msg = "incomplete Verilator telemetry fields: " + line;
        set_err(ctx, msg.c_str());
        return false;
    }

    constexpr double kMaxLlround = 9223372036854775808.0; // 2^63
    double rd_prod = avg_rd_beats * static_cast<double>(res->axi_rd_bursts);
    double wr_prod = avg_wr_beats * static_cast<double>(res->axi_wr_bursts);
    if (!std::isfinite(rd_prod) || rd_prod < 0.0 || rd_prod >= kMaxLlround ||
        !std::isfinite(wr_prod) || wr_prod < 0.0 || wr_prod >= kMaxLlround) {
        set_err(ctx, "AXI beat product overflow in Verilator telemetry");
        return false;
    }

    res->axi_rd_beats = static_cast<uint64_t>(std::llround(rd_prod));
    res->axi_wr_beats = static_cast<uint64_t>(std::llround(wr_prod));
    return true;
}

int exec_verilator(velta_ctx *ctx, const uint8_t *program, size_t prog_bytes,
                   uint64_t dram_used, velta_exec_result_t *res) {
    char tmpl[] = "/tmp/velta_c_XXXXXX";
    char *dir = ::mkdtemp(tmpl);
    if (dir == nullptr) {
        set_err(ctx, "mkdtemp failed");
        return VELTA_ERR_IO;
    }
    TempDirGuard guard(dir);
    std::string dir_s(guard.path);

    if (!write_all_file(dir_s + "/program.vbin", program, prog_bytes, ctx)) {
        return VELTA_ERR_IO;
    }
    if (!write_all_file(dir_s + "/dram_init.bin", ctx->dram_buf.data(),
                        static_cast<size_t>(dram_used), ctx)) {
        return VELTA_ERR_IO;
    }

    std::vector<std::string> args;
    args.push_back(ctx->verilator_bin);
    args.push_back(dir_s);
    if (ctx->dram_mode != "fixed") {
        args.push_back("--dram-model");
        args.push_back(ctx->dram_mode);
        char clk_buf[64];
        std::snprintf(clk_buf, sizeof(clk_buf), "%.6g", ctx->clk_mhz);
        args.push_back("--clk-mhz");
        args.push_back(clk_buf);
    }

    std::vector<char *> argv_c;
    argv_c.reserve(args.size() + 1);
    for (auto &a : args) {
        argv_c.push_back(a.data());
    }
    argv_c.push_back(nullptr);

    int pipefd[2];
    if (::pipe2(pipefd, O_CLOEXEC) != 0) {
        set_err(ctx, "pipe2() failed");
        return VELTA_ERR_IO;
    }

    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        set_err(ctx, "fork() failed");
        return VELTA_ERR_EXEC;
    }

    if (pid == 0) {
        ::close(pipefd[0]);
        if (pipefd[1] == STDOUT_FILENO) {
            ::fcntl(STDOUT_FILENO, F_SETFD, 0);
        } else {
            ::dup2(pipefd[1], STDOUT_FILENO);
        }
        if (pipefd[1] == STDERR_FILENO) {
            ::fcntl(STDERR_FILENO, F_SETFD, 0);
        } else {
            ::dup2(pipefd[1], STDERR_FILENO);
        }
        if (pipefd[1] != STDOUT_FILENO && pipefd[1] != STDERR_FILENO) {
            ::close(pipefd[1]);
        }
        ::execv(argv_c[0], argv_c.data());
        ::_exit(127);
    }

    ::close(pipefd[1]);
    std::string output;
    char buf[4096];
    for (;;) {
        ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        output.append(buf, static_cast<size_t>(n));
    }
    ::close(pipefd[0]);

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            set_err(ctx, "waitpid() failed");
            return VELTA_ERR_EXEC;
        }
    }

    if (WIFSIGNALED(status)) {
        std::string snippet = output.substr(0, 256);
        std::string msg = "verilator process terminated by signal " +
                          std::to_string(WTERMSIG(status)) + ": " + snippet;
        set_err(ctx, msg.c_str());
        return VELTA_ERR_EXEC;
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
        std::string snippet = output.substr(0, 256);
        std::string msg = "verilator process exited with code " +
                          std::to_string(code) + ": " + snippet;
        set_err(ctx, msg.c_str());
        return VELTA_ERR_EXEC;
    }

    if (!read_exact_file(dir_s + "/dram_rtl.bin", ctx->dram_buf.data(),
                         static_cast<size_t>(dram_used), ctx)) {
        return VELTA_ERR_IO;
    }

    if (!parse_verilator_telemetry(output, res, ctx)) {
        if (ctx->last_error[0] == '\0') {
            set_err(ctx, "failed to parse Verilator telemetry");
        }
        return VELTA_ERR_EXEC;
    }

    return VELTA_OK;
}

int exec_mmio(velta_ctx *ctx, const uint8_t *program, size_t prog_bytes,
              uint64_t dram_used, uint64_t prog_base, velta_exec_result_t *res) noexcept {
    if (!check_range_oob(prog_base, prog_bytes, ctx->dram_size)) {
        set_err(ctx, "program placement at aligned DRAM base exceeds mapped DRAM size");
        return VELTA_ERR_OOB;
    }

    std::memcpy(static_cast<uint8_t *>(ctx->dram_map) + prog_base, program, prog_bytes);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(ctx->timeout_ms);
    const uint32_t n_insts = static_cast<uint32_t>(prog_bytes / 16);

    mmio_write32(ctx, VELTA_REG_CTRL, 0x2u); // soft reset tile
    uint32_t rst_spins = 0;
    while ((mmio_read32(ctx, VELTA_REG_STATUS) & 0x1u) != 0u) {
        if (std::chrono::steady_clock::now() >= deadline) {
            set_err(ctx, "MMIO soft-reset timed out waiting for STATUS.halted to clear");
            return VELTA_ERR_TIMEOUT;
        }
        if (++rst_spins > 1000u) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }

    mmio_write32(ctx, VELTA_REG_PROG_BASE_LO, static_cast<uint32_t>(prog_base & 0xFFFFFFFFULL));
    mmio_write32(ctx, VELTA_REG_PROG_BASE_HI, static_cast<uint32_t>((prog_base >> 32) & 0xFFULL));
    mmio_write32(ctx, VELTA_REG_PROG_LEN, n_insts);
    mmio_write32(ctx, VELTA_REG_CTRL, 0x1u); // start pulse

    uint32_t spins = 0;
    while ((mmio_read32(ctx, VELTA_REG_STATUS) & 0x1u) == 0u) {
        if (std::chrono::steady_clock::now() >= deadline) {
            set_err(ctx, "MMIO execution timed out waiting for STATUS.halted");
            return VELTA_ERR_TIMEOUT;
        }
        if (++spins > 1000u) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }

    copy_tag(res->tag, "[fpga]");
    res->cycles         = mmio_read32(ctx, VELTA_REG_CYCLE_COUNT);
    res->insts          = mmio_read32(ctx, VELTA_REG_INST_COUNT);
    res->dma_cycles     = mmio_read32(ctx, VELTA_REG_DMA_BUSY_CYC);
    res->mac_cycles     = mmio_read32(ctx, VELTA_REG_MAC_BUSY_CYC);
    res->vec_cycles     = mmio_read32(ctx, VELTA_REG_VEC_BUSY_CYC);
    res->overlap_cycles = mmio_read32(ctx, VELTA_REG_OVERLAP_CYC);
    res->bank_conflicts = mmio_read32(ctx, VELTA_REG_BANK_CONFLICTS);
    res->axi_rd_beats   = mmio_read32(ctx, VELTA_REG_AXI_RD_BEATS);
    res->axi_rd_bursts  = mmio_read32(ctx, VELTA_REG_AXI_RD_BURSTS);
    res->icache_misses  = mmio_read32(ctx, VELTA_REG_ICACHE_MISSES);
    res->axi_wr_beats   = mmio_read32(ctx, VELTA_REG_AXI_WR_BEATS);
    res->axi_wr_bursts  = mmio_read32(ctx, VELTA_REG_AXI_WR_BURSTS);
    (void)dram_used;
    return VELTA_OK;
}

} // namespace

extern "C" {

int velta_open(const velta_open_opts_t *opts, velta_ctx_t **out) {
    try {
        if (opts == nullptr || out == nullptr) {
            return VELTA_ERR_INVALID_ARG;
        }
        *out = nullptr;

        if (opts->dram_size == 0 || opts->dram_size > VELTA_DRAM_ADDR_LIMIT) {
            return VELTA_ERR_INVALID_ARG;
        }

        std::unique_ptr<velta_ctx> ctx(new velta_ctx());
        ctx->kind = opts->kind;
        ctx->dram_size = opts->dram_size;
        ctx->timeout_ms = (opts->timeout_ms > 0) ? opts->timeout_ms : 30000u;

        switch (opts->kind) {
        case VELTA_BACKEND_SIM: {
            ctx->dram_buf.assign(opts->dram_size, 0);
            ctx->sim_fn = opts->sim_fn;
            ctx->sim_user_data = opts->sim_user_data;
            break;
        }
        case VELTA_BACKEND_VERILATOR: {
            const char *bin = opts->verilator_bin;
            if (bin == nullptr || bin[0] == '\0') {
                bin = std::getenv("VELTA_VERILATOR_BIN");
            }
            if (bin == nullptr || bin[0] == '\0') {
                return VELTA_ERR_INVALID_ARG;
            }
            struct stat st;
            if (::stat(bin, &st) != 0 || !S_ISREG(st.st_mode) || ::access(bin, X_OK) != 0) {
                return VELTA_ERR_IO;
            }
            ctx->verilator_bin = bin;

            if (opts->dram_mode != nullptr && opts->dram_mode[0] != '\0') {
                std::string dm = opts->dram_mode;
                if (dm != "fixed" && dm != "ddr4" && dm != "lpddr5x") {
                    return VELTA_ERR_INVALID_ARG;
                }
                ctx->dram_mode = dm;
            }

            if (!std::isfinite(opts->clk_mhz)) {
                return VELTA_ERR_INVALID_ARG;
            }
            ctx->clk_mhz = (opts->clk_mhz > 0.0) ? opts->clk_mhz : 250.0;
            ctx->dram_buf.assign(opts->dram_size, 0);
            break;
        }
        case VELTA_BACKEND_MMIO: {
            if (opts->ctrl_path == nullptr || opts->ctrl_path[0] == '\0' ||
                opts->dram_path == nullptr || opts->dram_path[0] == '\0') {
                return VELTA_ERR_INVALID_ARG;
            }
            if (opts->ctrl_size < 0x60u) {
                return VELTA_ERR_INVALID_ARG;
            }
            long ps = ::sysconf(_SC_PAGESIZE);
            if (ps <= 0 || (opts->dram_offset % static_cast<uint64_t>(ps)) != 0ULL) {
                return VELTA_ERR_INVALID_ARG;
            }
            constexpr uint64_t max_off = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
            if (opts->dram_offset > max_off || opts->dram_size > max_off - opts->dram_offset) {
                return VELTA_ERR_INVALID_ARG;
            }
            ctx->ctrl_size = opts->ctrl_size;

            ctx->ctrl_fd = ::open(opts->ctrl_path, O_RDWR | O_SYNC | O_CLOEXEC);
            if (ctx->ctrl_fd < 0) {
                return VELTA_ERR_IO;
            }
            ctx->dram_fd = ::open(opts->dram_path, O_RDWR | O_SYNC | O_CLOEXEC);
            if (ctx->dram_fd < 0) {
                return VELTA_ERR_IO;
            }
            if (!check_regular_file_size(ctx->ctrl_fd, 0, ctx->ctrl_size) ||
                !check_regular_file_size(ctx->dram_fd, opts->dram_offset, ctx->dram_size)) {
                return VELTA_ERR_IO;
            }

            ctx->ctrl_map = ::mmap(nullptr, ctx->ctrl_size, PROT_READ | PROT_WRITE,
                                   MAP_SHARED, ctx->ctrl_fd, 0);
            if (ctx->ctrl_map == MAP_FAILED) {
                ctx->ctrl_map = nullptr;
                return VELTA_ERR_IO;
            }
            ctx->dram_map = ::mmap(nullptr, ctx->dram_size, PROT_READ | PROT_WRITE,
                                   MAP_SHARED, ctx->dram_fd, static_cast<off_t>(opts->dram_offset));
            if (ctx->dram_map == MAP_FAILED) {
                ctx->dram_map = nullptr;
                return VELTA_ERR_IO;
            }
            break;
        }
        default:
            return VELTA_ERR_INVALID_ARG;
        }

        *out = ctx.release();
        return VELTA_OK;
    } catch (const std::bad_alloc &) {
        return VELTA_ERR_OOB;
    } catch (...) {
        return VELTA_ERR_EXEC;
    }
}

int velta_write_dram(velta_ctx_t *ctx, uint64_t addr, const void *src, size_t nbytes) {
    try {
        if (ctx == nullptr || (nbytes > 0 && src == nullptr)) {
            return VELTA_ERR_INVALID_ARG;
        }
        clear_err(ctx);
        if (!check_range_oob(addr, nbytes, ctx->dram_size)) {
            set_err(ctx, "velta_write_dram out of bounds");
            return VELTA_ERR_OOB;
        }
        if (nbytes == 0) {
            return VELTA_OK;
        }
        uint8_t *base = (ctx->kind == VELTA_BACKEND_MMIO)
            ? static_cast<uint8_t *>(ctx->dram_map)
            : ctx->dram_buf.data();
        std::memcpy(base + addr, src, nbytes);
        if (ctx->kind == VELTA_BACKEND_MMIO) {
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
        }
        return VELTA_OK;
    } catch (const std::bad_alloc &) {
        set_err(ctx, "out of memory");
        return VELTA_ERR_OOB;
    } catch (...) {
        set_err(ctx, "internal exception in velta_write_dram");
        return VELTA_ERR_EXEC;
    }
}

int velta_read_dram(velta_ctx_t *ctx, uint64_t addr, void *dst, size_t nbytes) {
    try {
        if (ctx == nullptr || (nbytes > 0 && dst == nullptr)) {
            return VELTA_ERR_INVALID_ARG;
        }
        clear_err(ctx);
        if (!check_range_oob(addr, nbytes, ctx->dram_size)) {
            set_err(ctx, "velta_read_dram out of bounds");
            return VELTA_ERR_OOB;
        }
        if (nbytes == 0) {
            return VELTA_OK;
        }
        if (ctx->kind == VELTA_BACKEND_MMIO) {
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
        }
        const uint8_t *base = (ctx->kind == VELTA_BACKEND_MMIO)
            ? static_cast<const uint8_t *>(ctx->dram_map)
            : ctx->dram_buf.data();
        std::memcpy(dst, base + addr, nbytes);
        return VELTA_OK;
    } catch (const std::bad_alloc &) {
        set_err(ctx, "out of memory");
        return VELTA_ERR_OOB;
    } catch (...) {
        set_err(ctx, "internal exception in velta_read_dram");
        return VELTA_ERR_EXEC;
    }
}

int velta_mmio_load_imem(velta_ctx_t *ctx, const void *program, size_t prog_bytes) {
    try {
        if (ctx == nullptr || program == nullptr) {
            return VELTA_ERR_INVALID_ARG;
        }
        clear_err(ctx);
        if (ctx->kind != VELTA_BACKEND_MMIO) {
            set_err(ctx, "velta_mmio_load_imem is only supported on VELTA_BACKEND_MMIO");
            return VELTA_ERR_UNSUPPORTED;
        }
        if (prog_bytes == 0 || (prog_bytes % 16) != 0) {
            set_err(ctx, "program must be non-empty and a multiple of 16 bytes");
            return VELTA_ERR_INVALID_ARG;
        }
        size_t n_insts = prog_bytes / 16;
        if (n_insts > VELTA_IMEM_MAX_INSTS) {
            set_err(ctx, "program exceeds direct MMIO IMEM ceiling (4096 instructions)");
            return VELTA_ERR_INVALID_ARG;
        }
        mmio_write32(ctx, VELTA_REG_PROG_LEN, 0u);
        mmio_write32(ctx, VELTA_REG_IMEM_WR_PC, 0u);
        const auto *p = static_cast<const uint8_t *>(program);
        for (size_t i = 0; i < prog_bytes; i += 16) {
            uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
            std::memcpy(&w0, p + i + 0, 4);
            std::memcpy(&w1, p + i + 4, 4);
            std::memcpy(&w2, p + i + 8, 4);
            std::memcpy(&w3, p + i + 12, 4);
            mmio_write32(ctx, VELTA_REG_IMEM_W0, w0);
            mmio_write32(ctx, VELTA_REG_IMEM_W1, w1);
            mmio_write32(ctx, VELTA_REG_IMEM_W2, w2);
            mmio_write32(ctx, VELTA_REG_IMEM_W3, w3);
        }
        return VELTA_OK;
    } catch (const std::bad_alloc &) {
        set_err(ctx, "out of memory");
        return VELTA_ERR_OOB;
    } catch (...) {
        set_err(ctx, "internal exception in velta_mmio_load_imem");
        return VELTA_ERR_EXEC;
    }
}

int velta_execute(velta_ctx_t *ctx, const void *program, size_t prog_bytes,
                  uint64_t dram_used, velta_exec_result_t *res) {
    try {
        if (ctx == nullptr || program == nullptr || res == nullptr) {
            return VELTA_ERR_INVALID_ARG;
        }
        clear_err(ctx);
        std::memset(res, 0, sizeof(*res));

        if (prog_bytes == 0 || (prog_bytes % 16) != 0) {
            set_err(ctx, "program must be non-empty and a multiple of 16 bytes");
            return VELTA_ERR_INVALID_ARG;
        }
        uint64_t n_insts = static_cast<uint64_t>(prog_bytes / 16);
        if (n_insts > VELTA_PROG_LEN_MAX) {
            set_err(ctx, "program exceeds VELTA_PROG_LEN_MAX");
            return VELTA_ERR_INVALID_ARG;
        }
        if (dram_used > ctx->dram_size) {
            set_err(ctx, "dram_used exceeds DRAM size");
            return VELTA_ERR_OOB;
        }
        if (dram_used > std::numeric_limits<uint64_t>::max() - 63ULL) {
            set_err(ctx, "dram_used alignment overflow");
            return VELTA_ERR_OOB;
        }
        uint64_t prog_base = (dram_used + 63ULL) & ~63ULL;
        if (prog_base > VELTA_DRAM_ADDR_LIMIT || prog_bytes > VELTA_DRAM_ADDR_LIMIT - prog_base) {
            set_err(ctx, "program end exceeds 40-bit DRAM address limit");
            return VELTA_ERR_OOB;
        }

        const auto *prog_u8 = static_cast<const uint8_t *>(program);
        switch (ctx->kind) {
        case VELTA_BACKEND_SIM: {
            if (ctx->sim_fn == nullptr) {
                set_err(ctx, "no sim_fn callback registered");
                return VELTA_ERR_UNSUPPORTED;
            }
            copy_tag(res->tag, "[sim]");
            int rc = ctx->sim_fn(ctx->sim_user_data, ctx->dram_buf.data(), ctx->dram_buf.size(),
                                 prog_u8, prog_bytes, dram_used, res);
            res->tag[sizeof(res->tag) - 1] = '\0';
            if (res->tag[0] == '\0') {
                copy_tag(res->tag, "[sim]");
            }
            if (rc != VELTA_OK) {
                set_err(ctx, "sim_fn callback failed");
            }
            return rc;
        }
        case VELTA_BACKEND_VERILATOR:
            return exec_verilator(ctx, prog_u8, prog_bytes, dram_used, res);
        case VELTA_BACKEND_MMIO:
            return exec_mmio(ctx, prog_u8, prog_bytes, dram_used, prog_base, res);
        default:
            set_err(ctx, "unsupported backend kind");
            return VELTA_ERR_UNSUPPORTED;
        }
    } catch (const std::bad_alloc &) {
        set_err(ctx, "out of memory");
        return VELTA_ERR_OOB;
    } catch (...) {
        set_err(ctx, "internal exception in velta_execute");
        return VELTA_ERR_EXEC;
    }
}

uint8_t *velta_dram_ptr(velta_ctx_t *ctx, size_t *size_out) {
    try {
        if (ctx == nullptr) {
            if (size_out != nullptr) *size_out = 0;
            return nullptr;
        }
        if (size_out != nullptr) {
            *size_out = ctx->dram_size;
        }
        return (ctx->kind == VELTA_BACKEND_MMIO)
            ? static_cast<uint8_t *>(ctx->dram_map)
            : ctx->dram_buf.data();
    } catch (...) {
        if (size_out != nullptr) *size_out = 0;
        return nullptr;
    }
}

const char *velta_last_error(const velta_ctx_t *ctx) {
    try {
        return (ctx != nullptr) ? ctx->last_error : "";
    } catch (...) {
        return "";
    }
}

void velta_close(velta_ctx_t *ctx) {
    try {
        delete ctx;
    } catch (...) {
    }
}

} // extern "C"
