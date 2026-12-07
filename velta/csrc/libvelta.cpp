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
#include <dirent.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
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

namespace {

struct ScopedFd {
    int fd = -1;
    ScopedFd() noexcept = default;
    explicit ScopedFd(int f) noexcept : fd(f) {}
    ~ScopedFd() noexcept { close(); }
    ScopedFd(const ScopedFd &) = delete;
    ScopedFd &operator=(const ScopedFd &) = delete;
    void reset(int f = -1) noexcept {
        close();
        fd = f;
    }
    int release() noexcept {
        int out = fd;
        fd = -1;
        return out;
    }
    int close() noexcept {
        if (fd < 0) return 0;
        int rc = ::close(fd);
        fd = -1;
        return rc;
    }
    explicit operator bool() const noexcept { return fd >= 0; }
};

} // namespace

struct velta_ctx {
    velta_backend_kind_t kind = VELTA_BACKEND_SIM;
    size_t               dram_size = 0;
    size_t               ctrl_size = 0;
    uint32_t             timeout_ms = 30000;
    std::vector<uint8_t> dram_buf;
    velta_sim_exec_fn    sim_fn = nullptr;
    void                *sim_user_data = nullptr;
    std::string          verilator_bin;
    std::string          dram_mode = "fixed";
    double               clk_mhz = 250.0;
    ScopedFd             ctrl_fd;
    ScopedFd             dram_fd;
    void                *ctrl_map = nullptr;
    void                *dram_map = nullptr;
    char                 last_error[512] = {0};

    ~velta_ctx() noexcept {
        if (dram_map != nullptr && dram_map != MAP_FAILED) ::munmap(dram_map, dram_size);
        if (ctrl_map != nullptr && ctrl_map != MAP_FAILED) ::munmap(ctrl_map, ctrl_size);
    }
};

namespace {

inline void set_err(velta_ctx *ctx, const char *msg) noexcept {
    if (ctx == nullptr) return;
    if (msg == nullptr) {
        ctx->last_error[0] = '\0';
        return;
    }
    std::strncpy(ctx->last_error, msg, sizeof(ctx->last_error) - 1);
    ctx->last_error[sizeof(ctx->last_error) - 1] = '\0';
}

inline int fail(velta_ctx *ctx, int rc, const char *msg) noexcept {
    set_err(ctx, msg);
    return rc;
}

inline bool fail_b(velta_ctx *ctx, const char *msg) noexcept {
    set_err(ctx, msg);
    return false;
}

inline void copy_tag(char (&dst)[32], const char *src) noexcept {
    std::memset(dst, 0, sizeof(dst));
    if (src != nullptr) std::strncpy(dst, src, sizeof(dst) - 1);
}

inline uint8_t *dram_base(velta_ctx *ctx) noexcept {
    return (ctx->kind == VELTA_BACKEND_MMIO)
        ? static_cast<uint8_t *>(ctx->dram_map)
        : ctx->dram_buf.data();
}

template <typename Fn>
int api_guard(velta_ctx *ctx, const char *fn_name, Fn &&fn) noexcept {
    try {
        return fn();
    } catch (const std::bad_alloc &) {
        return fail(ctx, VELTA_ERR_OOB, "out of memory");
    } catch (...) {
        char msg[128];
        std::snprintf(msg, sizeof(msg), "internal exception in %s", fn_name);
        return fail(ctx, VELTA_ERR_EXEC, msg);
    }
}

inline volatile uint32_t *mmio_reg(const velta_ctx *ctx, uint32_t off) noexcept {
    return reinterpret_cast<volatile uint32_t *>(static_cast<uint8_t *>(ctx->ctrl_map) + off);
}

inline uint32_t mmio_read32(const velta_ctx *ctx, uint32_t off) noexcept {
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    uint32_t val = *mmio_reg(ctx, off);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    return val;
}

inline void mmio_write32(velta_ctx *ctx, uint32_t off, uint32_t val) noexcept {
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    *mmio_reg(ctx, off) = val;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
}

bool check_range_oob(uint64_t addr, size_t nbytes, size_t limit) noexcept {
    return addr <= limit && nbytes <= limit - addr &&
           addr <= VELTA_DRAM_ADDR_LIMIT && nbytes <= VELTA_DRAM_ADDR_LIMIT - addr;
}

int check_program(velta_ctx *ctx, size_t prog_bytes, uint64_t max_insts, const char *limit_msg) noexcept {
    if (prog_bytes == 0 || (prog_bytes % 16) != 0) {
        return fail(ctx, VELTA_ERR_INVALID_ARG, "program must be non-empty and a multiple of 16 bytes");
    }
    if (static_cast<uint64_t>(prog_bytes / 16) > max_insts) {
        return fail(ctx, VELTA_ERR_INVALID_ARG, limit_msg);
    }
    return VELTA_OK;
}

bool check_regular_file_size(int fd, uint64_t offset, size_t length) noexcept {
    struct stat st;
    if (::fstat(fd, &st) != 0) return false;
    if (!S_ISREG(st.st_mode)) return true; // Character devices (/dev/uio*, /dev/xdma*) have st_size == 0.
    if (st.st_size < 0) return false;
    uint64_t fsz = static_cast<uint64_t>(st.st_size);
    return offset <= fsz && length <= fsz - offset;
}

bool mmap_region(int fd, size_t length, off_t offset, void *&out) noexcept {
    void *p = ::mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, offset);
    if (p == MAP_FAILED) return false;
    out = p;
    return true;
}

void remove_dir_recursive(const char *dir_path) noexcept {
    if (dir_path == nullptr || dir_path[0] == '\0') return;
    DIR *dp = ::opendir(dir_path);
    if (dp != nullptr) {
        struct dirent *ent = nullptr;
        while ((ent = ::readdir(dp)) != nullptr) {
            if (std::strcmp(ent->d_name, ".") == 0 || std::strcmp(ent->d_name, "..") == 0) continue;
            char child[PATH_MAX];
            int n = std::snprintf(child, sizeof(child), "%s/%s", dir_path, ent->d_name);
            if (n <= 0 || static_cast<size_t>(n) >= sizeof(child)) continue;
            struct stat st;
            if (::lstat(child, &st) == 0 && S_ISDIR(st.st_mode)) {
                remove_dir_recursive(child);
            } else {
                ::unlink(child);
            }
        }
        ::closedir(dp);
    }
    ::rmdir(dir_path);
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
        if (path[0] != '\0') remove_dir_recursive(path);
    }
};

bool write_all_file(const std::string &path, const uint8_t *data, size_t nbytes, velta_ctx *ctx) {
    ScopedFd fd(::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600));
    if (!fd) return fail_b(ctx, ("failed to create temp file: " + path).c_str());
    size_t written = 0;
    while (written < nbytes) {
        ssize_t n = ::write(fd.fd, data + written, nbytes - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            return fail_b(ctx, ("write failed for temp file: " + path).c_str());
        }
        written += static_cast<size_t>(n);
    }
    return fd.close() == 0 || fail_b(ctx, ("close failed for temp file: " + path).c_str());
}

bool read_exact_file(const std::string &path, uint8_t *dst, size_t expected, velta_ctx *ctx) {
    ScopedFd fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC));
    if (!fd) return fail_b(ctx, ("failed to open output file: " + path).c_str());
    struct stat st;
    if (::fstat(fd.fd, &st) != 0 || st.st_size < 0 || static_cast<uint64_t>(st.st_size) != expected) {
        return fail_b(ctx, ("unexpected dram_rtl.bin size (expected " + std::to_string(expected) + " bytes)").c_str());
    }
    size_t got = 0;
    while (got < expected) {
        ssize_t n = ::read(fd.fd, dst + got, expected - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            return fail_b(ctx, ("read failed for output file: " + path).c_str());
        }
        if (n == 0) return fail_b(ctx, ("premature EOF reading output file: " + path).c_str());
        got += static_cast<size_t>(n);
    }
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
    size_t hit = output.find("[verilator-");
    if (hit == std::string::npos) return fail_b(ctx, "missing [verilator-*] telemetry line in Verilator output");
    size_t ls = output.rfind('\n', hit);
    ls = (ls == std::string::npos) ? 0 : ls + 1;
    size_t le = output.find('\n', hit);
    std::string line = (le == std::string::npos) ? output.substr(ls) : output.substr(ls, le - ls);

    size_t tag_l = line.find('[');
    size_t tag_r = (tag_l != std::string::npos) ? line.find(']', tag_l) : std::string::npos;
    if (tag_l == std::string::npos || tag_r == std::string::npos || tag_r <= tag_l) {
        return fail_b(ctx, "malformed tag in Verilator telemetry");
    }
    copy_tag(res->tag, line.substr(tag_l, tag_r - tag_l + 1).c_str());

    double avg_rd_beats = 0.0;
    double avg_wr_beats = 0.0;
    struct TelemField {
        const char *key;
        uint64_t   *u64_out;
        double     *dbl_out;
        uint32_t    req_bit;
    };
    const TelemField fields[] = {
        {"cycles",         &res->cycles,         nullptr,       1u << 0},
        {"insts",          &res->insts,          nullptr,       1u << 1},
        {"dma_cyc",        &res->dma_cycles,     nullptr,       1u << 2},
        {"mac_cyc",        &res->mac_cycles,     nullptr,       0u},
        {"vec_cyc",        &res->vec_cycles,     nullptr,       0u},
        {"overlap",        &res->overlap_cycles, nullptr,       1u << 3},
        {"bursts",         &res->axi_rd_bursts,  nullptr,       1u << 4},
        {"avg_beats",      nullptr,              &avg_rd_beats, 1u << 5},
        {"bank_conflicts", &res->bank_conflicts, nullptr,       1u << 6},
        {"icache_misses",  &res->icache_misses,  nullptr,       0u},
        {"wr_bursts",      &res->axi_wr_bursts,  nullptr,       0u},
        {"avg_wr_beats",   nullptr,              &avg_wr_beats, 0u},
    };
    constexpr uint32_t kRequiredMask = (1u << 7) - 1u;
    uint32_t seen_mask = 0u;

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
        for (const auto &f : fields) {
            if (key != f.key) continue;
            if (!(f.u64_out ? parse_u64(val, *f.u64_out) : parse_double(val, *f.dbl_out))) return false;
            seen_mask |= f.req_bit;
            break;
        }
    }

    if ((seen_mask & kRequiredMask) != kRequiredMask) {
        return fail_b(ctx, ("incomplete Verilator telemetry fields: " + line).c_str());
    }
    constexpr double kMaxLlround = 9223372036854775808.0; // 2^63
    double rd_prod = avg_rd_beats * static_cast<double>(res->axi_rd_bursts);
    double wr_prod = avg_wr_beats * static_cast<double>(res->axi_wr_bursts);
    if (!std::isfinite(rd_prod) || rd_prod < 0.0 || rd_prod >= kMaxLlround ||
        !std::isfinite(wr_prod) || wr_prod < 0.0 || wr_prod >= kMaxLlround) {
        return fail_b(ctx, "AXI beat product overflow in Verilator telemetry");
    }
    res->axi_rd_beats = static_cast<uint64_t>(std::llround(rd_prod));
    res->axi_wr_beats = static_cast<uint64_t>(std::llround(wr_prod));
    return true;
}

int exec_verilator(velta_ctx *ctx, const uint8_t *program, size_t prog_bytes,
                   uint64_t dram_used, velta_exec_result_t *res) {
    const char *tmp_env = std::getenv("TMPDIR");
    std::string tmp_root = (tmp_env != nullptr && tmp_env[0] != '\0') ? tmp_env : "/tmp";
    while (tmp_root.size() > 1 && tmp_root.back() == '/') tmp_root.pop_back();
    std::string tmpl_s = tmp_root + "/velta_c_XXXXXX";
    std::vector<char> tmpl(tmpl_s.begin(), tmpl_s.end());
    tmpl.push_back('\0');
    char *dir = ::mkdtemp(tmpl.data());
    if (dir == nullptr) return fail(ctx, VELTA_ERR_IO, "mkdtemp failed");
    TempDirGuard guard(dir);
    std::string dir_s(guard.path);

    if (!write_all_file(dir_s + "/program.vbin", program, prog_bytes, ctx) ||
        !write_all_file(dir_s + "/dram_init.bin", ctx->dram_buf.data(), static_cast<size_t>(dram_used), ctx)) {
        return VELTA_ERR_IO;
    }

    std::vector<std::string> args = {ctx->verilator_bin, dir_s};
    if (ctx->dram_mode != "fixed") {
        char clk_buf[64];
        std::snprintf(clk_buf, sizeof(clk_buf), "%.6g", ctx->clk_mhz);
        args.insert(args.end(), {"--dram-model", ctx->dram_mode, "--clk-mhz", clk_buf});
    }
    std::vector<char *> argv_c;
    argv_c.reserve(args.size() + 1);
    for (auto &a : args) argv_c.push_back(a.data());
    argv_c.push_back(nullptr);

    int raw_pipe[2];
    if (::pipe(raw_pipe) != 0) return fail(ctx, VELTA_ERR_IO, "pipe() failed");
    ScopedFd rd_fd(raw_pipe[0]);
    ScopedFd wr_fd(raw_pipe[1]);
    if (::fcntl(rd_fd.fd, F_SETFD, FD_CLOEXEC) != 0 ||
        ::fcntl(wr_fd.fd, F_SETFD, FD_CLOEXEC) != 0) {
        return fail(ctx, VELTA_ERR_IO, "fcntl(FD_CLOEXEC) failed");
    }

    pid_t pid = ::fork();
    if (pid < 0) return fail(ctx, VELTA_ERR_EXEC, "fork() failed");
    if (pid == 0) {
        (void)::setpgid(0, 0);
        int wfd = wr_fd.release();
        rd_fd.close();
        for (int dst_fd : {STDOUT_FILENO, STDERR_FILENO}) {
            if (wfd == dst_fd) ::fcntl(dst_fd, F_SETFD, 0);
            else ::dup2(wfd, dst_fd);
        }
        if (wfd != STDOUT_FILENO && wfd != STDERR_FILENO) ::close(wfd);
        ::execv(argv_c[0], argv_c.data());
        ::_exit(127);
    }

    wr_fd.close();
    const bool has_timeout = (ctx->timeout_ms > 0u);
    const auto deadline = has_timeout
        ? (std::chrono::steady_clock::now() + std::chrono::milliseconds(ctx->timeout_ms))
        : std::chrono::steady_clock::time_point{};
    bool timed_out = false;
    std::string output;
    char buf[4096];
    for (;;) {
        if (has_timeout) {
            auto now = std::chrono::steady_clock::now();
            if (now >= deadline) {
                timed_out = true;
                break;
            }
            auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
            int poll_ms = (rem_ms > static_cast<long long>(INT_MAX))
                ? INT_MAX
                : static_cast<int>((rem_ms > 0) ? rem_ms : 1);
            struct pollfd pfd;
            pfd.fd = rd_fd.fd;
            pfd.events = POLLIN;
            pfd.revents = 0;
            int prc = ::poll(&pfd, static_cast<nfds_t>(1), poll_ms);
            if (prc < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (prc == 0) continue;
        }
        ssize_t n = ::read(rd_fd.fd, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        output.append(buf, static_cast<size_t>(n));
    }
    rd_fd.close();

    auto kill_and_reap = [&](int &st_out) noexcept {
        if (::kill(-pid, SIGKILL) != 0) (void)::kill(pid, SIGKILL);
        while (::waitpid(pid, &st_out, 0) < 0 && errno == EINTR) {}
    };

    int status = 0;
    if (timed_out) {
        kill_and_reap(status);
        return fail(ctx, VELTA_ERR_TIMEOUT, "verilator process timed out");
    }
    if (has_timeout) {
        for (;;) {
            pid_t wrc = ::waitpid(pid, &status, WNOHANG);
            if (wrc == pid) break;
            if (wrc < 0) {
                if (errno == EINTR) continue;
                return fail(ctx, VELTA_ERR_EXEC, "waitpid() failed");
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                kill_and_reap(status);
                return fail(ctx, VELTA_ERR_TIMEOUT, "verilator process timed out");
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    } else {
        while (::waitpid(pid, &status, 0) < 0) {
            if (errno != EINTR) return fail(ctx, VELTA_ERR_EXEC, "waitpid() failed");
        }
    }

    if (WIFSIGNALED(status) || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        std::string msg = WIFSIGNALED(status)
            ? ("verilator process terminated by signal " + std::to_string(WTERMSIG(status)))
            : ("verilator process exited with code " + std::to_string(WIFEXITED(status) ? WEXITSTATUS(status) : -1));
        return fail(ctx, VELTA_ERR_EXEC, (msg + ": " + output.substr(0, 256)).c_str());
    }

    if (!read_exact_file(dir_s + "/dram_rtl.bin", ctx->dram_buf.data(), static_cast<size_t>(dram_used), ctx)) {
        return VELTA_ERR_IO;
    }
    if (!parse_verilator_telemetry(output, res, ctx)) {
        if (ctx->last_error[0] == '\0') set_err(ctx, "failed to parse Verilator telemetry");
        return VELTA_ERR_EXEC;
    }
    return VELTA_OK;
}

int wait_status_mask(velta_ctx *ctx, uint32_t mask, uint32_t expected,
                     std::chrono::steady_clock::time_point deadline,
                     const char *timeout_msg) noexcept {
    uint32_t spins = 0;
    for (;;) {
        uint32_t st = mmio_read32(ctx, VELTA_REG_STATUS);
        if (st == 0xFFFFFFFFu) {
            return fail(ctx, VELTA_ERR_IO, "MMIO status read returned 0xFFFFFFFF (PCIe dead link)");
        }
        if ((st & mask) == expected) {
            return VELTA_OK;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            return fail(ctx, VELTA_ERR_TIMEOUT, timeout_msg);
        }
        if (++spins > 1000u) std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
}

int exec_mmio(velta_ctx *ctx, const uint8_t *program, size_t prog_bytes,
              uint64_t prog_base, velta_exec_result_t *res) noexcept {
    if (!check_range_oob(prog_base, prog_bytes, ctx->dram_size)) {
        return fail(ctx, VELTA_ERR_OOB, "program placement at aligned DRAM base exceeds mapped DRAM size");
    }
    std::memcpy(static_cast<uint8_t *>(ctx->dram_map) + prog_base, program, prog_bytes);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(ctx->timeout_ms);
    mmio_write32(ctx, VELTA_REG_CTRL, 0x2u); // soft reset tile
    int wrc = wait_status_mask(
        ctx,
        VELTA_STATUS_HALTED | VELTA_STATUS_SOFT_RST_PEND,
        0u,
        deadline,
        "MMIO soft-reset timed out waiting for STATUS.halted and STATUS.soft_rst_pend to clear");
    if (wrc != VELTA_OK) return wrc;

    mmio_write32(ctx, VELTA_REG_PROG_BASE_LO, static_cast<uint32_t>(prog_base & 0xFFFFFFFFULL));
    mmio_write32(ctx, VELTA_REG_PROG_BASE_HI, static_cast<uint32_t>((prog_base >> 32) & 0xFFULL));
    mmio_write32(ctx, VELTA_REG_PROG_LEN, static_cast<uint32_t>(prog_bytes / 16));
    mmio_write32(ctx, VELTA_REG_CTRL, 0x1u); // start pulse
    wrc = wait_status_mask(
        ctx,
        VELTA_STATUS_HALTED,
        VELTA_STATUS_HALTED,
        deadline,
        "MMIO execution timed out waiting for STATUS.halted");
    if (wrc != VELTA_OK) return wrc;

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
    return VELTA_OK;
}

int open_mmio(const velta_open_opts_t *opts, velta_ctx *ctx) noexcept {
    if (opts->ctrl_path == nullptr || opts->ctrl_path[0] == '\0' ||
        opts->dram_path == nullptr || opts->dram_path[0] == '\0' ||
        opts->ctrl_size < 0x60u) {
        return VELTA_ERR_INVALID_ARG;
    }
    long ps = ::sysconf(_SC_PAGESIZE);
    constexpr uint64_t kMaxOff = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
    if (ps <= 0 || (opts->dram_offset % static_cast<uint64_t>(ps)) != 0ULL ||
        opts->dram_offset > kMaxOff || opts->dram_size > kMaxOff - opts->dram_offset) {
        return VELTA_ERR_INVALID_ARG;
    }
    ctx->ctrl_size = opts->ctrl_size;
    ctx->ctrl_fd.reset(::open(opts->ctrl_path, O_RDWR | O_SYNC | O_CLOEXEC));
    ctx->dram_fd.reset(::open(opts->dram_path, O_RDWR | O_SYNC | O_CLOEXEC));
    if (!ctx->ctrl_fd || !ctx->dram_fd ||
        !check_regular_file_size(ctx->ctrl_fd.fd, 0, ctx->ctrl_size) ||
        !check_regular_file_size(ctx->dram_fd.fd, opts->dram_offset, ctx->dram_size) ||
        !mmap_region(ctx->ctrl_fd.fd, ctx->ctrl_size, 0, ctx->ctrl_map) ||
        !mmap_region(ctx->dram_fd.fd, ctx->dram_size, static_cast<off_t>(opts->dram_offset), ctx->dram_map)) {
        return VELTA_ERR_IO;
    }
    return VELTA_OK;
}

int dram_copy(velta_ctx *ctx, uint64_t addr, const void *src, void *dst,
              size_t nbytes, bool is_write, const char *op_name) noexcept {
    if (ctx == nullptr || (nbytes > 0 && (is_write ? src == nullptr : dst == nullptr))) {
        return VELTA_ERR_INVALID_ARG;
    }
    set_err(ctx, nullptr);
    if (!check_range_oob(addr, nbytes, ctx->dram_size)) {
        char msg[64];
        std::snprintf(msg, sizeof(msg), "%s out of bounds", op_name);
        return fail(ctx, VELTA_ERR_OOB, msg);
    }
    if (nbytes == 0) return VELTA_OK;

    uint8_t *base = dram_base(ctx);
    if (is_write) {
        std::memcpy(base + addr, src, nbytes);
        if (ctx->kind == VELTA_BACKEND_MMIO) __atomic_thread_fence(__ATOMIC_SEQ_CST);
    } else {
        if (ctx->kind == VELTA_BACKEND_MMIO) __atomic_thread_fence(__ATOMIC_SEQ_CST);
        std::memcpy(dst, base + addr, nbytes);
    }
    return VELTA_OK;
}

} // namespace

extern "C" {

int velta_open(const velta_open_opts_t *opts, velta_ctx_t **out) {
    return api_guard(nullptr, "velta_open", [&]() -> int {
        if (opts == nullptr || out == nullptr) return VELTA_ERR_INVALID_ARG;
        *out = nullptr;
        if (opts->dram_size == 0 || opts->dram_size > VELTA_DRAM_ADDR_LIMIT) return VELTA_ERR_INVALID_ARG;

        std::unique_ptr<velta_ctx> ctx(new velta_ctx());
        ctx->kind = opts->kind;
        ctx->dram_size = opts->dram_size;
        ctx->timeout_ms = (opts->timeout_ms > 0u) ? opts->timeout_ms : ((opts->kind == VELTA_BACKEND_MMIO) ? 30000u : 0u);

        switch (opts->kind) {
        case VELTA_BACKEND_SIM:
            ctx->dram_buf.assign(opts->dram_size, 0);
            ctx->sim_fn = opts->sim_fn;
            ctx->sim_user_data = opts->sim_user_data;
            break;
        case VELTA_BACKEND_VERILATOR: {
            const char *bin = (opts->verilator_bin && opts->verilator_bin[0] != '\0')
                ? opts->verilator_bin
                : std::getenv("VELTA_VERILATOR_BIN");
            if (bin == nullptr || bin[0] == '\0') return VELTA_ERR_INVALID_ARG;
            char resolved[PATH_MAX];
            if (::realpath(bin, resolved) == nullptr) return VELTA_ERR_IO;
            struct stat st;
            if (::stat(resolved, &st) != 0 || !S_ISREG(st.st_mode) || ::access(resolved, X_OK) != 0) return VELTA_ERR_IO;
            ctx->verilator_bin = resolved;
            if (opts->dram_mode != nullptr && opts->dram_mode[0] != '\0') {
                std::string dm = opts->dram_mode;
                if (dm != "fixed" && dm != "ddr4" && dm != "lpddr5x") return VELTA_ERR_INVALID_ARG;
                ctx->dram_mode = std::move(dm);
            }
            if (!std::isfinite(opts->clk_mhz)) return VELTA_ERR_INVALID_ARG;
            ctx->clk_mhz = (opts->clk_mhz > 0.0) ? opts->clk_mhz : 250.0;
            ctx->dram_buf.assign(opts->dram_size, 0);
            break;
        }
        case VELTA_BACKEND_MMIO: {
            int rc = open_mmio(opts, ctx.get());
            if (rc != VELTA_OK) return rc;
            break;
        }
        default:
            return VELTA_ERR_INVALID_ARG;
        }

        *out = ctx.release();
        return VELTA_OK;
    });
}

int velta_write_dram(velta_ctx_t *ctx, uint64_t addr, const void *src, size_t nbytes) {
    return api_guard(ctx, "velta_write_dram", [&]() noexcept {
        return dram_copy(ctx, addr, src, nullptr, nbytes, true, "velta_write_dram");
    });
}

int velta_read_dram(velta_ctx_t *ctx, uint64_t addr, void *dst, size_t nbytes) {
    return api_guard(ctx, "velta_read_dram", [&]() noexcept {
        return dram_copy(ctx, addr, nullptr, dst, nbytes, false, "velta_read_dram");
    });
}

int velta_mmio_load_imem(velta_ctx_t *ctx, const void *program, size_t prog_bytes) {
    return api_guard(ctx, "velta_mmio_load_imem", [&]() noexcept -> int {
        if (ctx == nullptr || program == nullptr) return VELTA_ERR_INVALID_ARG;
        set_err(ctx, nullptr);
        if (ctx->kind != VELTA_BACKEND_MMIO) {
            return fail(ctx, VELTA_ERR_UNSUPPORTED, "velta_mmio_load_imem is only supported on VELTA_BACKEND_MMIO");
        }
        int chk = check_program(ctx, prog_bytes, VELTA_IMEM_MAX_INSTS,
                                "program exceeds direct MMIO IMEM ceiling (4096 instructions)");
        if (chk != VELTA_OK) return chk;
        mmio_write32(ctx, VELTA_REG_PROG_LEN, 0u);
        mmio_write32(ctx, VELTA_REG_IMEM_WR_PC, 0u);
        static constexpr uint32_t kImemRegs[4] = {
            VELTA_REG_IMEM_W0, VELTA_REG_IMEM_W1, VELTA_REG_IMEM_W2, VELTA_REG_IMEM_W3
        };
        const auto *p = static_cast<const uint8_t *>(program);
        for (size_t i = 0; i < prog_bytes; i += 16) {
            for (size_t k = 0; k < 4; ++k) {
                uint32_t word = 0;
                std::memcpy(&word, p + i + k * 4, 4);
                mmio_write32(ctx, kImemRegs[k], word);
            }
        }
        return VELTA_OK;
    });
}

int velta_set_timeout_ms(velta_ctx_t *ctx, uint32_t timeout_ms) {
    return api_guard(ctx, "velta_set_timeout_ms", [&]() noexcept -> int {
        if (ctx == nullptr) return VELTA_ERR_INVALID_ARG;
        set_err(ctx, nullptr);
        ctx->timeout_ms = (timeout_ms > 0u)
            ? timeout_ms
            : ((ctx->kind == VELTA_BACKEND_MMIO) ? 30000u : 0u);
        return VELTA_OK;
    });
}

int velta_execute(velta_ctx_t *ctx, const void *program, size_t prog_bytes,
                  uint64_t dram_used, velta_exec_result_t *res) {
    return api_guard(ctx, "velta_execute", [&]() -> int {
        if (ctx == nullptr || program == nullptr || res == nullptr) return VELTA_ERR_INVALID_ARG;
        set_err(ctx, nullptr);
        std::memset(res, 0, sizeof(*res));

        int chk = check_program(ctx, prog_bytes, VELTA_PROG_LEN_MAX, "program exceeds VELTA_PROG_LEN_MAX");
        if (chk != VELTA_OK) return chk;
        if (dram_used > ctx->dram_size) return fail(ctx, VELTA_ERR_OOB, "dram_used exceeds DRAM size");
        if (dram_used > std::numeric_limits<uint64_t>::max() - 63ULL) {
            return fail(ctx, VELTA_ERR_OOB, "dram_used alignment overflow");
        }
        uint64_t prog_base = (dram_used + 63ULL) & ~63ULL;
        if (prog_base > VELTA_DRAM_ADDR_LIMIT || prog_bytes > VELTA_DRAM_ADDR_LIMIT - prog_base) {
            return fail(ctx, VELTA_ERR_OOB, "program end exceeds 40-bit DRAM address limit");
        }

        const auto *prog_u8 = static_cast<const uint8_t *>(program);
        switch (ctx->kind) {
        case VELTA_BACKEND_SIM: {
            if (ctx->sim_fn == nullptr) return fail(ctx, VELTA_ERR_UNSUPPORTED, "no sim_fn callback registered");
            copy_tag(res->tag, "[sim]");
            int rc = ctx->sim_fn(ctx->sim_user_data, ctx->dram_buf.data(), ctx->dram_buf.size(),
                                 prog_u8, prog_bytes, dram_used, res);
            res->tag[sizeof(res->tag) - 1] = '\0';
            if (res->tag[0] == '\0') copy_tag(res->tag, "[sim]");
            if (rc != VELTA_OK) set_err(ctx, "sim_fn callback failed");
            return rc;
        }
        case VELTA_BACKEND_VERILATOR:
            return exec_verilator(ctx, prog_u8, prog_bytes, dram_used, res);
        case VELTA_BACKEND_MMIO:
            return exec_mmio(ctx, prog_u8, prog_bytes, prog_base, res);
        default:
            return fail(ctx, VELTA_ERR_UNSUPPORTED, "unsupported backend kind");
        }
    });
}

uint8_t *velta_dram_ptr(velta_ctx_t *ctx, size_t *size_out) {
    if (ctx == nullptr) {
        if (size_out != nullptr) *size_out = 0;
        return nullptr;
    }
    if (size_out != nullptr) *size_out = ctx->dram_size;
    return dram_base(ctx);
}

const char *velta_last_error(const velta_ctx_t *ctx) {
    return (ctx != nullptr) ? ctx->last_error : "";
}

void velta_close(velta_ctx_t *ctx) {
    delete ctx;
}

} // extern "C"
