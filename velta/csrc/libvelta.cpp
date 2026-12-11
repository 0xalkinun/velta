/* Velta C++17 host runtime (libvelta).
 *
 * Implements the C ABI declared in velta.h with no third-party dependencies.
 */

#include "velta.h"

#include <dirent.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

constexpr size_t kInstBytes = 16;
// The Verilator harness puts the program at the first 64-byte boundary after dram_init.bin. MMIO does the same.
constexpr uint64_t kProgAlign = 64;
// Covers every register libvelta reads or writes.
constexpr size_t kMinCtrlBytes = 0x60;
constexpr uint32_t kMmioDefaultTimeoutMs = 30000;
constexpr double kDefaultClkMhz = 250.0;
// A read that no device answers, for example over a PCIe link that is down, returns all ones.
constexpr uint32_t kDeadBusRead = 0xFFFFFFFFu;

struct ScopedFd {
    int fd = -1;
    ScopedFd() noexcept = default;
    explicit ScopedFd(int f) noexcept : fd(f) {}
    ~ScopedFd() noexcept { close(); }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    int release() noexcept {
        int out = fd;
        fd = -1;
        return out;
    }
    int close() noexcept {
        if (fd < 0) {
            return 0;
        }
        int rc = ::close(fd);
        fd = -1;
        return rc;
    }
    explicit operator bool() const noexcept { return fd >= 0; }
};

}  // namespace

struct velta_ctx {
    velta_backend_kind_t kind = VELTA_BACKEND_SIM;
    // DRAM as the host sees it: dram_buf for SIM and VERILATOR, a shared mapping for MMIO.
    uint8_t* dram = nullptr;
    size_t dram_size = 0;
    std::vector<uint8_t> dram_buf;
    uint32_t timeout_ms = 0;
    velta_sim_exec_fn sim_fn = nullptr;
    void* sim_user_data = nullptr;
    std::string verilator_bin;
    std::string dram_mode = "fixed";
    double clk_mhz = kDefaultClkMhz;
    uint8_t* regs = nullptr;
    size_t ctrl_size = 0;
    char last_error[512] = {0};

    ~velta_ctx() noexcept {
        if (kind != VELTA_BACKEND_MMIO) {
            return;
        }
        if (regs != nullptr) {
            ::munmap(regs, ctrl_size);
        }
        if (dram != nullptr) {
            ::munmap(dram, dram_size);
        }
    }
};

namespace {

void set_err(velta_ctx* ctx, const char* msg) noexcept {
    if (ctx == nullptr) {
        return;
    }
    std::strncpy(ctx->last_error, msg, sizeof(ctx->last_error) - 1);
    ctx->last_error[sizeof(ctx->last_error) - 1] = '\0';
}

void clear_err(velta_ctx* ctx) noexcept {
    ctx->last_error[0] = '\0';
}

int fail(velta_ctx* ctx, int rc, const char* msg) noexcept {
    set_err(ctx, msg);
    return rc;
}

int fail(velta_ctx* ctx, int rc, const std::string& msg) noexcept {
    return fail(ctx, rc, msg.c_str());
}

bool is_set(const char* s) noexcept {
    return s != nullptr && s[0] != '\0';
}

void copy_tag(char (&dst)[32], const char* src) noexcept {
    std::memset(dst, 0, sizeof(dst));
    std::strncpy(dst, src, sizeof(dst) - 1);
}

// True if [addr, addr + nbytes) lies inside [0, limit).
bool in_range(uint64_t addr, size_t nbytes, uint64_t limit) noexcept {
    return addr <= limit && nbytes <= limit - addr;
}

// Turns a C++ exception into an error code, so none crosses the C ABI.
template <typename Fn>
int api_guard(velta_ctx* ctx, const char* fn_name, Fn&& fn) noexcept {
    try {
        return fn();
    } catch (const std::bad_alloc&) {
        return fail(ctx, VELTA_ERR_OOB, "out of memory");
    } catch (...) {
        char msg[128];
        std::snprintf(msg, sizeof(msg), "internal exception in %s", fn_name);
        return fail(ctx, VELTA_ERR_EXEC, msg);
    }
}

// ---- Verilator backend ----

void remove_tree(const char* dir_path) noexcept {
    DIR* dp = ::opendir(dir_path);
    if (dp != nullptr) {
        struct dirent* ent = nullptr;
        while ((ent = ::readdir(dp)) != nullptr) {
            if (std::strcmp(ent->d_name, ".") == 0 || std::strcmp(ent->d_name, "..") == 0) {
                continue;
            }
            char child[PATH_MAX];
            int n = std::snprintf(child, sizeof(child), "%s/%s", dir_path, ent->d_name);
            if (n <= 0 || static_cast<size_t>(n) >= sizeof(child)) {
                continue;
            }
            struct stat st;
            if (::lstat(child, &st) == 0 && S_ISDIR(st.st_mode)) {
                remove_tree(child);
            } else {
                ::unlink(child);
            }
        }
        ::closedir(dp);
    }
    ::rmdir(dir_path);
}

// A new directory under $TMPDIR, or /tmp, removed with its contents when the object goes out of scope.
struct TempDir {
    std::string path;

    bool create() {
        const char* root_env = std::getenv("TMPDIR");
        std::string root = is_set(root_env) ? root_env : "/tmp";
        while (root.size() > 1 && root.back() == '/') {
            root.pop_back();
        }
        std::string tmpl = root + "/velta_c_XXXXXX";
        if (::mkdtemp(tmpl.data()) == nullptr) {
            return false;
        }
        path = tmpl;
        return true;
    }

    ~TempDir() noexcept {
        if (!path.empty()) {
            remove_tree(path.c_str());
        }
    }
};

int write_file(velta_ctx* ctx, const std::string& path, const uint8_t* data, size_t nbytes) {
    ScopedFd fd(::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600));
    if (!fd) {
        return fail(ctx, VELTA_ERR_IO, "failed to create temp file: " + path);
    }
    size_t written = 0;
    while (written < nbytes) {
        ssize_t n = ::write(fd.fd, data + written, nbytes - written);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n < 0) {
            return fail(ctx, VELTA_ERR_IO, "write failed for temp file: " + path);
        }
        written += static_cast<size_t>(n);
    }
    if (fd.close() != 0) {
        return fail(ctx, VELTA_ERR_IO, "close failed for temp file: " + path);
    }
    return VELTA_OK;
}

// Reads exactly nbytes, and fails if the file has any other size.
int read_file_exact(velta_ctx* ctx, const std::string& path, uint8_t* dst, size_t nbytes) {
    ScopedFd fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC));
    if (!fd) {
        return fail(ctx, VELTA_ERR_IO, "failed to open output file: " + path);
    }
    struct stat st;
    if (::fstat(fd.fd, &st) != 0 || st.st_size < 0 || static_cast<uint64_t>(st.st_size) != nbytes) {
        return fail(ctx, VELTA_ERR_IO, "unexpected dram_rtl.bin size (expected " + std::to_string(nbytes) + " bytes)");
    }
    size_t got = 0;
    while (got < nbytes) {
        ssize_t n = ::read(fd.fd, dst + got, nbytes - got);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n < 0) {
            return fail(ctx, VELTA_ERR_IO, "read failed for output file: " + path);
        }
        if (n == 0) {
            return fail(ctx, VELTA_ERR_IO, "premature EOF reading output file: " + path);
        }
        got += static_cast<size_t>(n);
    }
    return VELTA_OK;
}

// Accepts only plain decimal digits: strtoull alone would also take a sign or leading spaces.
bool parse_u64(const std::string& s, uint64_t& out) noexcept {
    if (s.empty() || s[0] == '-' || s[0] == '+') {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (errno != 0 || end != s.c_str() + s.size()) {
        return false;
    }
    out = static_cast<uint64_t>(v);
    return true;
}

bool parse_double(const std::string& s, double& out) noexcept {
    if (s.empty()) {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    double v = std::strtod(s.c_str(), &end);
    if (errno != 0 || end != s.c_str() + s.size() || !std::isfinite(v) || v < 0.0) {
        return false;
    }
    out = v;
    return true;
}

// The harness prints beats as an average per burst, so the total is rebuilt and rounded.
bool total_beats(double avg_beats, uint64_t bursts, uint64_t& out) noexcept {
    constexpr double kTwoPow63 = 9223372036854775808.0;  // llround returns a signed 64-bit value.
    double total = avg_beats * static_cast<double>(bursts);
    if (!std::isfinite(total) || total < 0.0 || total >= kTwoPow63) {
        return false;
    }
    out = static_cast<uint64_t>(std::llround(total));
    return true;
}

// Fills res from the harness telemetry line, for example
//   [verilator-axi4] cycles=812 insts=40 dma_cyc=300 overlap=120 bursts=9 avg_beats=12.5 bank_conflicts=0 ...
// Unknown keys and tokens that are not key=value are skipped.
int parse_telemetry(velta_ctx* ctx, const std::string& output, velta_exec_result_t* res) {
    size_t tag_begin = output.find("[verilator-");
    if (tag_begin == std::string::npos) {
        return fail(ctx, VELTA_ERR_EXEC, "missing [verilator-*] telemetry line in Verilator output");
    }
    size_t line_end = output.find('\n', tag_begin);
    std::string line = output.substr(tag_begin, line_end - tag_begin);
    size_t tag_end = line.find(']');
    if (tag_end == std::string::npos) {
        return fail(ctx, VELTA_ERR_EXEC, "malformed tag in Verilator telemetry");
    }
    copy_tag(res->tag, line.substr(0, tag_end + 1).c_str());

    double avg_rd_beats = 0.0;
    double avg_wr_beats = 0.0;
    struct Field {
        const char* key;
        uint64_t* count;  // Set for counts.
        double* average;  // Set for averages.
        bool required;
        bool seen = false;
    };
    Field fields[] = {
        {"cycles", &res->cycles, nullptr, true},
        {"insts", &res->insts, nullptr, true},
        {"dma_cyc", &res->dma_cycles, nullptr, true},
        {"mac_cyc", &res->mac_cycles, nullptr, false},
        {"vec_cyc", &res->vec_cycles, nullptr, false},
        {"overlap", &res->overlap_cycles, nullptr, true},
        {"bursts", &res->axi_rd_bursts, nullptr, true},
        {"avg_beats", nullptr, &avg_rd_beats, true},
        {"bank_conflicts", &res->bank_conflicts, nullptr, true},
        {"icache_misses", &res->icache_misses, nullptr, false},
        {"wr_bursts", &res->axi_wr_bursts, nullptr, false},
        {"avg_wr_beats", nullptr, &avg_wr_beats, false},
    };

    std::istringstream tokens(line.substr(tag_end + 1));
    std::string token;
    while (tokens >> token) {
        size_t eq = token.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 == token.size()) {
            continue;
        }
        std::string key = token.substr(0, eq);
        std::string value = token.substr(eq + 1);
        for (Field& f : fields) {
            if (key != f.key) {
                continue;
            }
            bool ok = (f.count != nullptr) ? parse_u64(value, *f.count) : parse_double(value, *f.average);
            if (!ok) {
                return fail(ctx, VELTA_ERR_EXEC, "bad value in Verilator telemetry: " + token);
            }
            f.seen = true;
            break;
        }
    }
    for (const Field& f : fields) {
        if (f.required && !f.seen) {
            return fail(ctx, VELTA_ERR_EXEC, "incomplete Verilator telemetry fields: " + line);
        }
    }

    bool rd_ok = total_beats(avg_rd_beats, res->axi_rd_bursts, res->axi_rd_beats);
    bool wr_ok = total_beats(avg_wr_beats, res->axi_wr_bursts, res->axi_wr_beats);
    if (!rd_ok || !wr_ok) {
        return fail(ctx, VELTA_ERR_EXEC, "AXI beat product overflow in Verilator telemetry");
    }
    return VELTA_OK;
}

// Runs args[0] with stdout and stderr on one pipe and collects both in output.
// On VELTA_OK, status holds the waitpid() status. With a timeout, a child still running at the deadline is killed.
int run_process(velta_ctx* ctx, std::vector<std::string>& args, std::string& output, int& status) {
    // Build argv before fork(): the child of a threaded process should not allocate.
    std::vector<char*> argv;
    for (std::string& a : args) {
        argv.push_back(a.data());
    }
    argv.push_back(nullptr);

    int pipe_fds[2];
    if (::pipe(pipe_fds) != 0) {
        return fail(ctx, VELTA_ERR_IO, "pipe() failed");
    }
    ScopedFd read_end(pipe_fds[0]);
    ScopedFd write_end(pipe_fds[1]);
    // Close-on-exec, so a process that another host thread starts does not hold the pipe open.
    if (::fcntl(read_end.fd, F_SETFD, FD_CLOEXEC) != 0 || ::fcntl(write_end.fd, F_SETFD, FD_CLOEXEC) != 0) {
        return fail(ctx, VELTA_ERR_IO, "fcntl(FD_CLOEXEC) failed");
    }

    pid_t pid = ::fork();
    if (pid < 0) {
        return fail(ctx, VELTA_ERR_EXEC, "fork() failed");
    }
    if (pid == 0) {
        // A process group of its own, so a timeout kills the harness and anything it started.
        ::setpgid(0, 0);
        int out = write_end.release();
        read_end.close();
        for (int std_fd : {STDOUT_FILENO, STDERR_FILENO}) {
            if (out == std_fd) {
                // The pipe already sits on this descriptor. Clear close-on-exec, as dup2() would.
                ::fcntl(std_fd, F_SETFD, 0);
            } else {
                ::dup2(out, std_fd);
            }
        }
        if (out != STDOUT_FILENO && out != STDERR_FILENO) {
            ::close(out);
        }
        ::execv(argv[0], argv.data());
        ::_exit(127);
    }

    write_end.close();
    const bool has_timeout = ctx->timeout_ms > 0;
    const auto deadline = Clock::now() + std::chrono::milliseconds(ctx->timeout_ms);
    bool timed_out = false;
    char buf[4096];
    for (;;) {
        int poll_ms = -1;
        if (has_timeout) {
            auto now = Clock::now();
            if (now >= deadline) {
                timed_out = true;
                break;
            }
            long long left_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
            poll_ms = static_cast<int>(std::clamp<long long>(left_ms, 1, INT_MAX));
        }
        struct pollfd pfd = {read_end.fd, POLLIN, 0};
        int ready = ::poll(&pfd, 1, poll_ms);
        if (ready < 0 && errno == EINTR) {
            continue;
        }
        if (ready < 0) {
            break;
        }
        if (ready == 0) {
            continue;
        }
        ssize_t n = ::read(read_end.fd, buf, sizeof(buf));
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            break;
        }
        output.append(buf, static_cast<size_t>(n));
    }
    read_end.close();

    // Kills the whole process group, so no grandchild that still holds the pipe outlives the run.
    auto kill_and_reap = [&]() noexcept {
        if (::kill(-pid, SIGKILL) != 0) {
            ::kill(pid, SIGKILL);
        }
        while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
        }
        return fail(ctx, VELTA_ERR_TIMEOUT, "verilator process timed out");
    };
    if (timed_out) {
        return kill_and_reap();
    }
    // With a timeout, poll the child, since it can close its output and keep running.
    const int wait_flags = has_timeout ? WNOHANG : 0;
    for (;;) {
        pid_t got = ::waitpid(pid, &status, wait_flags);
        if (got == pid) {
            return VELTA_OK;
        }
        if (got < 0 && errno != EINTR) {
            return fail(ctx, VELTA_ERR_EXEC, "waitpid() failed");
        }
        if (has_timeout && Clock::now() >= deadline) {
            return kill_and_reap();
        }
        if (got == 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
}

// The harness protocol: run `<bin> <dir> [--dram-model <mode> --clk-mhz <mhz>]`, where <dir> holds program.vbin
// and dram_init.bin (the first dram_used bytes of DRAM). On exit code 0 the harness has written dram_rtl.bin, of
// the same size as dram_init.bin, and printed one telemetry line.
int exec_verilator(velta_ctx* ctx, const uint8_t* program, size_t prog_bytes, uint64_t dram_used,
                   velta_exec_result_t* res) {
    TempDir dir;
    if (!dir.create()) {
        return fail(ctx, VELTA_ERR_IO, "mkdtemp failed");
    }
    int rc = write_file(ctx, dir.path + "/program.vbin", program, prog_bytes);
    if (rc != VELTA_OK) {
        return rc;
    }
    rc = write_file(ctx, dir.path + "/dram_init.bin", ctx->dram, dram_used);
    if (rc != VELTA_OK) {
        return rc;
    }

    std::vector<std::string> args = {ctx->verilator_bin, dir.path};
    if (ctx->dram_mode != "fixed") {
        char clk_mhz[64];
        std::snprintf(clk_mhz, sizeof(clk_mhz), "%.6g", ctx->clk_mhz);
        args.insert(args.end(), {"--dram-model", ctx->dram_mode, "--clk-mhz", clk_mhz});
    }
    std::string output;
    int status = 0;
    rc = run_process(ctx, args, output, status);
    if (rc != VELTA_OK) {
        return rc;
    }

    std::string output_head = output.substr(0, 256);
    if (WIFSIGNALED(status)) {
        std::string signal = std::to_string(WTERMSIG(status));
        return fail(ctx, VELTA_ERR_EXEC, "verilator process terminated by signal " + signal + ": " + output_head);
    }
    int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    if (code != 0) {
        std::string code_s = std::to_string(code);
        return fail(ctx, VELTA_ERR_EXEC, "verilator process exited with code " + code_s + ": " + output_head);
    }

    rc = read_file_exact(ctx, dir.path + "/dram_rtl.bin", ctx->dram, dram_used);
    if (rc != VELTA_OK) {
        return rc;
    }
    return parse_telemetry(ctx, output, res);
}

// ---- MMIO backend ----

// Full fences keep each register access in program order with the others and with the DRAM copies.
uint32_t mmio_read32(const velta_ctx* ctx, uint32_t offset) noexcept {
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    uint32_t value = *reinterpret_cast<volatile uint32_t*>(ctx->regs + offset);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    return value;
}

void mmio_write32(velta_ctx* ctx, uint32_t offset, uint32_t value) noexcept {
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    *reinterpret_cast<volatile uint32_t*>(ctx->regs + offset) = value;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
}

int wait_for_status(velta_ctx* ctx, uint32_t mask, uint32_t expected, Clock::time_point deadline,
                    const char* timeout_msg) noexcept {
    // Spin first, since short programs halt within microseconds, then back off to spare the CPU.
    constexpr uint32_t kSpinsBeforeSleep = 1000;
    uint32_t spins = 0;
    for (;;) {
        uint32_t status = mmio_read32(ctx, VELTA_REG_STATUS);
        if (status == kDeadBusRead) {
            return fail(ctx, VELTA_ERR_IO, "MMIO status read returned 0xFFFFFFFF (PCIe dead link)");
        }
        if ((status & mask) == expected) {
            return VELTA_OK;
        }
        if (Clock::now() >= deadline) {
            return fail(ctx, VELTA_ERR_TIMEOUT, timeout_msg);
        }
        spins++;
        if (spins > kSpinsBeforeSleep) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
}

// The host sequence in section 9 of the RTL integration guide, in DRAM program mode.
int exec_mmio(velta_ctx* ctx, const uint8_t* program, size_t prog_bytes, uint64_t prog_base,
              velta_exec_result_t* res) noexcept {
    if (!in_range(prog_base, prog_bytes, ctx->dram_size)) {
        return fail(ctx, VELTA_ERR_OOB, "program placement at aligned DRAM base exceeds mapped DRAM size");
    }
    std::memcpy(ctx->dram + prog_base, program, prog_bytes);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);

    const auto deadline = Clock::now() + std::chrono::milliseconds(ctx->timeout_ms);
    mmio_write32(ctx, VELTA_REG_CTRL, VELTA_CTRL_SOFT_RESET);
    int rc = wait_for_status(ctx, VELTA_STATUS_HALTED | VELTA_STATUS_SOFT_RST_PEND, 0, deadline,
                             "MMIO soft-reset timed out waiting for STATUS.halted and STATUS.soft_rst_pend to clear");
    if (rc != VELTA_OK) {
        return rc;
    }

    uint32_t base_lo = static_cast<uint32_t>(prog_base);                // Address bits [31:0].
    uint32_t base_hi = static_cast<uint32_t>(prog_base >> 32) & 0xFFu;  // Address bits [39:32].
    mmio_write32(ctx, VELTA_REG_PROG_BASE_LO, base_lo);
    mmio_write32(ctx, VELTA_REG_PROG_BASE_HI, base_hi);
    mmio_write32(ctx, VELTA_REG_PROG_LEN, static_cast<uint32_t>(prog_bytes / kInstBytes));
    mmio_write32(ctx, VELTA_REG_CTRL, VELTA_CTRL_START);
    rc = wait_for_status(ctx, VELTA_STATUS_HALTED, VELTA_STATUS_HALTED, deadline,
                         "MMIO execution timed out waiting for STATUS.halted");
    if (rc != VELTA_OK) {
        return rc;
    }

    copy_tag(res->tag, "[fpga]");
    res->cycles = mmio_read32(ctx, VELTA_REG_CYCLE_COUNT);
    res->insts = mmio_read32(ctx, VELTA_REG_INST_COUNT);
    res->dma_cycles = mmio_read32(ctx, VELTA_REG_DMA_BUSY_CYC);
    res->mac_cycles = mmio_read32(ctx, VELTA_REG_MAC_BUSY_CYC);
    res->vec_cycles = mmio_read32(ctx, VELTA_REG_VEC_BUSY_CYC);
    res->overlap_cycles = mmio_read32(ctx, VELTA_REG_OVERLAP_CYC);
    res->bank_conflicts = mmio_read32(ctx, VELTA_REG_BANK_CONFLICTS);
    res->axi_rd_beats = mmio_read32(ctx, VELTA_REG_AXI_RD_BEATS);
    res->axi_rd_bursts = mmio_read32(ctx, VELTA_REG_AXI_RD_BURSTS);
    res->icache_misses = mmio_read32(ctx, VELTA_REG_ICACHE_MISSES);
    res->axi_wr_beats = mmio_read32(ctx, VELTA_REG_AXI_WR_BEATS);
    res->axi_wr_bursts = mmio_read32(ctx, VELTA_REG_AXI_WR_BURSTS);
    return VELTA_OK;
}

// True if a regular file is long enough to map [offset, offset + length). Device files such as /dev/uio* and
// /dev/xdma* report a size of 0, so they pass.
bool file_covers(int fd, uint64_t offset, size_t length) noexcept {
    struct stat st;
    if (::fstat(fd, &st) != 0) {
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        return true;
    }
    if (st.st_size < 0) {
        return false;
    }
    uint64_t file_size = static_cast<uint64_t>(st.st_size);
    return offset <= file_size && length <= file_size - offset;
}

uint8_t* map_shared(int fd, size_t length, off_t offset) noexcept {
    void* p = ::mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, offset);
    return (p == MAP_FAILED) ? nullptr : static_cast<uint8_t*>(p);
}

int open_mmio(const velta_open_opts_t* opts, velta_ctx* ctx) noexcept {
    if (!is_set(opts->ctrl_path) || !is_set(opts->dram_path) || opts->ctrl_size < kMinCtrlBytes) {
        return VELTA_ERR_INVALID_ARG;
    }
    // mmap() needs an offset that is page aligned and fits in off_t.
    long page_size = ::sysconf(_SC_PAGESIZE);
    if (page_size <= 0 || opts->dram_offset % static_cast<uint64_t>(page_size) != 0) {
        return VELTA_ERR_INVALID_ARG;
    }
    constexpr uint64_t kMaxOffset = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
    if (opts->dram_offset > kMaxOffset || opts->dram_size > kMaxOffset - opts->dram_offset) {
        return VELTA_ERR_INVALID_ARG;
    }

    // The mappings stay valid after the descriptors close.
    ScopedFd ctrl_fd(::open(opts->ctrl_path, O_RDWR | O_SYNC | O_CLOEXEC));
    ScopedFd dram_fd(::open(opts->dram_path, O_RDWR | O_SYNC | O_CLOEXEC));
    if (!ctrl_fd || !dram_fd) {
        return VELTA_ERR_IO;
    }
    if (!file_covers(ctrl_fd.fd, 0, opts->ctrl_size) || !file_covers(dram_fd.fd, opts->dram_offset, opts->dram_size)) {
        return VELTA_ERR_IO;
    }
    ctx->ctrl_size = opts->ctrl_size;
    ctx->regs = map_shared(ctrl_fd.fd, opts->ctrl_size, 0);
    ctx->dram = map_shared(dram_fd.fd, opts->dram_size, static_cast<off_t>(opts->dram_offset));
    if (ctx->regs == nullptr || ctx->dram == nullptr) {
        return VELTA_ERR_IO;
    }
    ctx->timeout_ms = (opts->timeout_ms > 0) ? opts->timeout_ms : kMmioDefaultTimeoutMs;
    return VELTA_OK;
}

// ---- Verilator and simulator setup ----

int open_verilator(const velta_open_opts_t* opts, velta_ctx* ctx) {
    const char* bin = is_set(opts->verilator_bin) ? opts->verilator_bin : std::getenv("VELTA_VERILATOR_BIN");
    if (!is_set(bin)) {
        return VELTA_ERR_INVALID_ARG;
    }
    char resolved[PATH_MAX];
    if (::realpath(bin, resolved) == nullptr) {
        return VELTA_ERR_IO;
    }
    struct stat st;
    if (::stat(resolved, &st) != 0 || !S_ISREG(st.st_mode) || ::access(resolved, X_OK) != 0) {
        return VELTA_ERR_IO;
    }
    ctx->verilator_bin = resolved;

    if (is_set(opts->dram_mode)) {
        std::string mode = opts->dram_mode;
        if (mode != "fixed" && mode != "ddr4" && mode != "lpddr5x") {
            return VELTA_ERR_INVALID_ARG;
        }
        ctx->dram_mode = mode;
    }
    if (!std::isfinite(opts->clk_mhz)) {
        return VELTA_ERR_INVALID_ARG;
    }
    if (opts->clk_mhz > 0.0) {
        ctx->clk_mhz = opts->clk_mhz;
    }
    ctx->timeout_ms = opts->timeout_ms;
    return VELTA_OK;
}

int exec_sim(velta_ctx* ctx, const uint8_t* program, size_t prog_bytes, uint64_t dram_used, velta_exec_result_t* res) {
    if (ctx->sim_fn == nullptr) {
        return fail(ctx, VELTA_ERR_UNSUPPORTED, "no sim_fn callback registered");
    }
    int rc = ctx->sim_fn(ctx->sim_user_data, ctx->dram, ctx->dram_size, program, prog_bytes, dram_used, res);
    // The callback may leave the tag empty or unterminated.
    res->tag[sizeof(res->tag) - 1] = '\0';
    if (res->tag[0] == '\0') {
        copy_tag(res->tag, "[sim]");
    }
    if (rc != VELTA_OK) {
        set_err(ctx, "sim_fn callback failed");
    }
    return rc;
}

// Clears the last error, then checks the buffer and that [addr, addr + nbytes) is inside DRAM.
int check_dram_access(velta_ctx* ctx, uint64_t addr, const void* buf, size_t nbytes, const char* fn_name) noexcept {
    clear_err(ctx);
    char msg[64];
    if (nbytes > 0 && buf == nullptr) {
        std::snprintf(msg, sizeof(msg), "%s: NULL buffer", fn_name);
        return fail(ctx, VELTA_ERR_INVALID_ARG, msg);
    }
    if (!in_range(addr, nbytes, ctx->dram_size)) {
        std::snprintf(msg, sizeof(msg), "%s out of bounds", fn_name);
        return fail(ctx, VELTA_ERR_OOB, msg);
    }
    return VELTA_OK;
}

}  // namespace

extern "C" {

int velta_open(const velta_open_opts_t* opts, velta_ctx_t** out) {
    return api_guard(nullptr, "velta_open", [&]() -> int {
        if (out == nullptr) {
            return VELTA_ERR_INVALID_ARG;
        }
        *out = nullptr;
        if (opts == nullptr) {
            return VELTA_ERR_INVALID_ARG;
        }
        if (opts->dram_size == 0 || opts->dram_size > VELTA_DRAM_ADDR_LIMIT) {
            return VELTA_ERR_INVALID_ARG;
        }

        std::unique_ptr<velta_ctx> ctx(new velta_ctx());
        ctx->kind = opts->kind;
        ctx->dram_size = opts->dram_size;
        int rc = VELTA_ERR_INVALID_ARG;
        switch (opts->kind) {
            case VELTA_BACKEND_SIM:
                ctx->sim_fn = opts->sim_fn;
                ctx->sim_user_data = opts->sim_user_data;
                rc = VELTA_OK;
                break;
            case VELTA_BACKEND_VERILATOR:
                rc = open_verilator(opts, ctx.get());
                break;
            case VELTA_BACKEND_MMIO:
                rc = open_mmio(opts, ctx.get());
                break;
        }
        if (rc != VELTA_OK) {
            return rc;
        }
        if (ctx->kind != VELTA_BACKEND_MMIO) {
            ctx->dram_buf.assign(opts->dram_size, 0);
            ctx->dram = ctx->dram_buf.data();
        }
        *out = ctx.release();
        return VELTA_OK;
    });
}

int velta_write_dram(velta_ctx_t* ctx, uint64_t addr, const void* src, size_t nbytes) {
    if (ctx == nullptr) {
        return VELTA_ERR_INVALID_ARG;
    }
    int rc = check_dram_access(ctx, addr, src, nbytes, "velta_write_dram");
    if (rc != VELTA_OK || nbytes == 0) {
        return rc;
    }
    std::memcpy(ctx->dram + addr, src, nbytes);
    // On MMIO, make the bytes visible before a later register write starts the device.
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    return VELTA_OK;
}

int velta_read_dram(velta_ctx_t* ctx, uint64_t addr, void* dst, size_t nbytes) {
    if (ctx == nullptr) {
        return VELTA_ERR_INVALID_ARG;
    }
    int rc = check_dram_access(ctx, addr, dst, nbytes, "velta_read_dram");
    if (rc != VELTA_OK || nbytes == 0) {
        return rc;
    }
    // On MMIO, order the copy after the STATUS read that saw the device halt.
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    std::memcpy(dst, ctx->dram + addr, nbytes);
    return VELTA_OK;
}

int velta_execute(velta_ctx_t* ctx, const void* program, size_t prog_bytes, uint64_t dram_used,
                  velta_exec_result_t* res) {
    return api_guard(ctx, "velta_execute", [&]() -> int {
        if (ctx == nullptr) {
            return VELTA_ERR_INVALID_ARG;
        }
        clear_err(ctx);
        if (program == nullptr || res == nullptr) {
            return fail(ctx, VELTA_ERR_INVALID_ARG, "program and res must not be NULL");
        }
        std::memset(res, 0, sizeof(*res));

        if (prog_bytes == 0 || prog_bytes % kInstBytes != 0) {
            return fail(ctx, VELTA_ERR_INVALID_ARG, "program must be non-empty and a multiple of 16 bytes");
        }
        if (prog_bytes / kInstBytes > VELTA_PROG_LEN_MAX) {
            return fail(ctx, VELTA_ERR_INVALID_ARG, "program exceeds VELTA_PROG_LEN_MAX");
        }
        if (dram_used > ctx->dram_size) {
            return fail(ctx, VELTA_ERR_OOB, "dram_used exceeds DRAM size");
        }
        uint64_t prog_base = (dram_used + kProgAlign - 1) & ~(kProgAlign - 1);
        if (!in_range(prog_base, prog_bytes, VELTA_DRAM_ADDR_LIMIT)) {
            return fail(ctx, VELTA_ERR_OOB, "program end exceeds 40-bit DRAM address limit");
        }

        const auto* prog = static_cast<const uint8_t*>(program);
        switch (ctx->kind) {
            case VELTA_BACKEND_SIM:
                return exec_sim(ctx, prog, prog_bytes, dram_used, res);
            case VELTA_BACKEND_VERILATOR:
                return exec_verilator(ctx, prog, prog_bytes, dram_used, res);
            case VELTA_BACKEND_MMIO:
                return exec_mmio(ctx, prog, prog_bytes, prog_base, res);
        }
        return fail(ctx, VELTA_ERR_UNSUPPORTED, "unsupported backend kind");
    });
}

const char* velta_last_error(const velta_ctx_t* ctx) {
    return (ctx != nullptr) ? ctx->last_error : "";
}

void velta_close(velta_ctx_t* ctx) {
    delete ctx;
}

}  // extern "C"
