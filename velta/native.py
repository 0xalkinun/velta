"""ctypes bridge to the zero-dependency C++17 Velta runtime (libvelta)."""

from __future__ import annotations

import contextlib
import ctypes
import math
import os
import shlex
import shutil
import subprocess
import tempfile
import threading
import uuid
import weakref
from pathlib import Path
from typing import Any

from velta.runtime import ExecResult, VeltaBackend
from velta.sim import RTL_EXACT_CFG, TileConfig, TileSim

_VELTA_OK = 0
_VELTA_ERR_INVALID_ARG = -1
_VELTA_ERR_IO = -2
_VELTA_ERR_OOB = -3
_VELTA_ERR_TIMEOUT = -4
_VELTA_ERR_EXEC = -5
_VELTA_ERR_UNSUPPORTED = -6

_KIND_MAP = {"sim": 0, "verilator": 1, "mmio": 2}
_VALID_DRAM_MODES = ("fixed", "ddr4", "lpddr5x")
_ERR_MAP: dict[int, type[Exception]] = {
    _VELTA_ERR_INVALID_ARG: ValueError,
    _VELTA_ERR_IO: OSError,
    _VELTA_ERR_OOB: MemoryError,
    _VELTA_ERR_TIMEOUT: TimeoutError,
    _VELTA_ERR_UNSUPPORTED: NotImplementedError,
}


class _VeltaExecResult(ctypes.Structure):
    _fields_ = [
        ("tag", ctypes.c_char * 32),
        ("cycles", ctypes.c_uint64),
        ("insts", ctypes.c_uint64),
        ("dma_cycles", ctypes.c_uint64),
        ("mac_cycles", ctypes.c_uint64),
        ("vec_cycles", ctypes.c_uint64),
        ("overlap_cycles", ctypes.c_uint64),
        ("bank_conflicts", ctypes.c_uint64),
        ("axi_rd_beats", ctypes.c_uint64),
        ("axi_rd_bursts", ctypes.c_uint64),
        ("axi_wr_beats", ctypes.c_uint64),
        ("axi_wr_bursts", ctypes.c_uint64),
        ("icache_misses", ctypes.c_uint64),
    ]


# int sim_fn(user_data, dram, dram_size, program, program_size, dram_used, result)
_SIM_EXEC_CB = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t, ctypes.c_uint64,
    ctypes.POINTER(_VeltaExecResult),
)


class _VeltaOpenOpts(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int),
        ("ctrl_path", ctypes.c_char_p),
        ("dram_path", ctypes.c_char_p),
        ("verilator_bin", ctypes.c_char_p),
        ("dram_mode", ctypes.c_char_p),
        ("clk_mhz", ctypes.c_double),
        ("ctrl_size", ctypes.c_size_t),
        ("dram_size", ctypes.c_size_t),
        ("dram_offset", ctypes.c_uint64),
        ("timeout_ms", ctypes.c_uint32),
        ("sim_fn", _SIM_EXEC_CB),
        ("sim_user_data", ctypes.c_void_p),
    ]


_CTX = ctypes.c_void_p
_U8_PTR = ctypes.POINTER(ctypes.c_uint8)
# name -> (argtypes, restype), as declared in velta.h.
_API_SIGNATURES: dict[str, tuple[list[Any], Any]] = {
    "velta_open": ([ctypes.POINTER(_VeltaOpenOpts), ctypes.POINTER(_CTX)], ctypes.c_int),
    "velta_write_dram": ([_CTX, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t], ctypes.c_int),
    "velta_read_dram": ([_CTX, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t], ctypes.c_int),
    "velta_execute": (
        [
            _CTX, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64,
            ctypes.POINTER(_VeltaExecResult),
        ],
        ctypes.c_int,
    ),
    "velta_mmio_load_imem": ([_CTX, ctypes.c_void_p, ctypes.c_size_t], ctypes.c_int),
    "velta_set_timeout_ms": ([_CTX, ctypes.c_uint32], ctypes.c_int),
    "velta_dram_ptr": ([_CTX, ctypes.POINTER(ctypes.c_size_t)], _U8_PTR),
    "velta_last_error": ([_CTX], ctypes.c_char_p),
    "velta_close": ([_CTX], None),
}

_LIB_LOCK = threading.Lock()
_LIB_CACHE: ctypes.CDLL | None = None


def _check_u64(
    val: int, name: str, *, positive: bool = False, overflow_exc: type[Exception] = MemoryError
) -> None:
    too_small = val <= 0 if positive else val < 0
    if too_small:
        what = "positive" if positive else "non-negative"
        raise ValueError(f"{name} must be {what} (got {val})")
    if val >= (1 << 64):
        raise overflow_exc(f"{name} 0x{val:x} exceeds 64-bit range")


def _select_so_path(csrc_dir: Path, src_mtime: float, rebuild: bool) -> tuple[Path, bool]:
    pkg_so = csrc_dir / "libvelta.so"
    if not rebuild and pkg_so.is_file() and pkg_so.stat().st_mtime >= src_mtime:
        return pkg_so, False
    if os.access(csrc_dir, os.W_OK):
        return pkg_so, True
    # The package directory is read-only: build into a user cache directory instead.
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    xdg_path = Path(xdg).expanduser() if xdg else None
    if xdg_path is not None and xdg_path.is_absolute():
        cache_root = xdg_path
    else:
        cache_root = Path.home() / ".cache"
    cache_base = cache_root / "velta"
    uid_dir = f"velta_lib_{os.getuid()}" if hasattr(os, "getuid") else "velta_lib"
    for cand in (cache_base, Path(tempfile.gettempdir()) / uid_dir):
        try:
            cand.mkdir(parents=True, exist_ok=True)
            if os.access(cand, os.W_OK):
                so_path = cand / "libvelta.so"
                needs = rebuild or not so_path.is_file() or so_path.stat().st_mtime < src_mtime
                return so_path, needs
        except OSError:
            continue
    raise PermissionError(
        f"Neither {csrc_dir} nor fallback cache directories are writable for libvelta.so"
    )


def _ensure_libvelta_locked(rebuild: bool = False) -> Path:
    csrc_dir = Path(__file__).resolve().parent / "csrc"
    cpp_path, h_path = csrc_dir / "libvelta.cpp", csrc_dir / "velta.h"
    if not cpp_path.is_file() or not h_path.is_file():
        raise FileNotFoundError(f"libvelta sources not found under {csrc_dir}")

    src_mtime = max(cpp_path.stat().st_mtime, h_path.stat().st_mtime)
    so_path, needs_build = _select_so_path(csrc_dir, src_mtime, rebuild)

    if needs_build:
        cxx_raw = os.environ.get("CXX")
        if cxx_raw:
            cxx_cmd = shlex.split(cxx_raw)
        else:
            found = shutil.which("g++") or shutil.which("clang++")
            cxx_cmd = [found] if found else []
        if not cxx_cmd:
            raise RuntimeError("No C++17 compiler found (set CXX or install g++/clang++)")
        # Build to a unique name, then rename, so concurrent builds never see a partial file.
        unique = f"{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}"
        tmp_so = so_path.parent / f".libvelta.{unique}.tmp.so"
        cmd = [
            *cxx_cmd, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
            "-o", str(tmp_so), str(cpp_path),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Failed to compile libvelta.so ({proc.returncode}): {proc.stderr.strip()}"
                )
            os.replace(tmp_so, so_path)
        finally:
            tmp_so.unlink(missing_ok=True)
    return so_path


def ensure_libvelta(rebuild: bool = False) -> Path:
    """Locate velta/csrc/libvelta.so, compiling it with g++/clang++ if missing or stale."""
    with _LIB_LOCK:
        return _ensure_libvelta_locked(rebuild=rebuild)


def _load_libvelta(rebuild: bool = False) -> ctypes.CDLL:
    global _LIB_CACHE
    with _LIB_LOCK:
        if _LIB_CACHE is not None and not rebuild:
            return _LIB_CACHE
        lib = ctypes.CDLL(str(_ensure_libvelta_locked(rebuild=rebuild)))
        for name, (argtypes, restype) in _API_SIGNATURES.items():
            fn = getattr(lib, name)
            fn.argtypes = argtypes
            fn.restype = restype
        _LIB_CACHE = lib
        return lib


def _raise_for_status(lib: ctypes.CDLL, ctx: ctypes.c_void_p | None, rc: int, op: str) -> None:
    raw = lib.velta_last_error(ctx) if ctx else None
    detail = raw.decode("utf-8", errors="replace") if raw else ""
    msg = f"{op} failed (rc={rc})" + (f": {detail}" if detail else "")
    raise _ERR_MAP.get(rc, RuntimeError)(msg)


class NativeBackend(VeltaBackend):
    """Drop-in VeltaBackend backed by the C++17 libvelta native runtime."""

    def __init__(
        self,
        kind: str = "sim",
        *,
        ctrl_path: str | Path | None = None,
        dram_path: str | Path | None = None,
        verilator_bin: str | Path | None = None,
        dram_mode: str = "fixed",
        clk_mhz: float = 250.0,
        ctrl_size: int = 4096,
        dram_size: int | None = None,
        dram_mb: int = 128,
        dram_offset: int = 0,
        timeout_ms: int = 0,
        cfg: TileConfig | None = RTL_EXACT_CFG,
    ) -> None:
        self._ctx: ctypes.c_void_p | None = None
        self._lib: ctypes.CDLL | None = None
        self._sim: TileSim | None = None
        self._sim_cb: Any = None
        self._cb_exc: BaseException | None = None
        self.last_sim_stats = None

        if kind not in _KIND_MAP:
            raise ValueError(
                f"Unknown NativeBackend kind {kind!r} (expected 'sim', 'verilator', or 'mmio')"
            )
        if not isinstance(dram_mode, str) or dram_mode not in _VALID_DRAM_MODES:
            raise ValueError(
                f"Unknown dram_mode {dram_mode!r} (expected one of {_VALID_DRAM_MODES})"
            )
        if dram_size is None:
            if dram_mb <= 0:
                raise ValueError(f"dram_mb must be positive (got {dram_mb})")
            dram_size = dram_mb * 1024 * 1024
        _check_u64(dram_size, "dram_size", positive=True, overflow_exc=ValueError)
        _check_u64(ctrl_size, "ctrl_size", overflow_exc=ValueError)
        _check_u64(dram_offset, "dram_offset", overflow_exc=ValueError)
        if timeout_ms < 0 or timeout_ms > 0xFFFFFFFF:
            raise ValueError(f"timeout_ms must be in [0, 2^32-1] (got {timeout_ms})")
        clk_val = float(clk_mhz)
        if not math.isfinite(clk_val) or clk_val < 0.0:
            raise ValueError(f"clk_mhz must be finite and non-negative (got {clk_mhz})")

        self.kind = kind
        self.dram_size = int(dram_size)
        self.cfg = cfg or RTL_EXACT_CFG
        if kind == "verilator" and dram_mode == "fixed":
            self.tag = "[verilator-axi4]"
        elif kind == "verilator":
            self.tag = f"[verilator-axi4-{dram_mode}]"
        elif kind == "sim":
            self.tag = "[sim]"
        else:
            self.tag = "[fpga]"

        lib = _load_libvelta()
        opts = _VeltaOpenOpts(
            kind=_KIND_MAP[kind],
            ctrl_path=os.fsencode(ctrl_path) if ctrl_path is not None else None,
            dram_path=os.fsencode(dram_path) if dram_path is not None else None,
            verilator_bin=os.fsencode(verilator_bin) if verilator_bin is not None else None,
            dram_mode=dram_mode.encode("utf-8"),
            clk_mhz=clk_val,
            ctrl_size=int(ctrl_size),
            dram_size=int(dram_size),
            dram_offset=int(dram_offset),
            timeout_ms=int(timeout_ms),
        )

        if kind == "sim":
            self._sim = TileSim(dram_mb=0, cfg=self.cfg)
            self_ref = weakref.ref(self)

            # libvelta calls this to run a program. A weak reference lets the backend be freed.
            def _sim_trampoline(
                _ud: Any, d_ptr: Any, d_sz: int, p_ptr: Any, p_sz: int, _used: int, r_ptr: Any
            ) -> int:
                owner = self_ref()
                if owner is None:
                    return _VELTA_ERR_EXEC
                return owner._run_sim_callback(d_ptr, d_sz, p_ptr, p_sz, r_ptr)

            self._sim_cb = _SIM_EXEC_CB(_sim_trampoline)
            opts.sim_fn = self._sim_cb
            opts.sim_user_data = None

        ctx = ctypes.c_void_p()
        rc = lib.velta_open(ctypes.byref(opts), ctypes.byref(ctx))
        if rc != _VELTA_OK:
            self._sim_cb = None
            self._sim = None
            _raise_for_status(lib, None, rc, f"velta_open(kind={kind!r})")
        self._lib, self._ctx = lib, ctx
        self._dram_write_seq = 0

    def _run_sim_callback(
        self, dram_ptr: Any, dram_size: int, prog_ptr: Any, prog_bytes: int, res_ptr: Any
    ) -> int:
        assert self._sim is not None
        try:
            dram_addr = ctypes.cast(dram_ptr, ctypes.c_void_p).value
            prog_addr = ctypes.cast(prog_ptr, ctypes.c_void_p).value
            dram_view = memoryview((ctypes.c_uint8 * dram_size).from_address(dram_addr)).cast("B")
            prog_raw = ctypes.string_at(prog_addr, prog_bytes)
            self._sim.dram = dram_view  # type: ignore[assignment]
            try:
                st = self._sim.run(prog_raw)
            finally:
                self._sim.dram = bytearray()
                dram_view.release()
            self.last_sim_stats = st
            res = res_ptr.contents
            res.tag = b"[sim]"
            res.cycles = st.total_cycles
            res.insts = st.insts_executed
            res.dma_cycles = st.dma_busy_cycles
            res.mac_cycles = st.mac_busy_cycles
            res.vec_cycles = st.vec_busy_cycles
            res.overlap_cycles = st.overlap_cycles
            res.bank_conflicts = st.bank_conflicts
            return _VELTA_OK
        except BaseException as exc:
            self._cb_exc = exc
            return _VELTA_ERR_EXEC

    def _require_open(self) -> tuple[ctypes.CDLL, ctypes.c_void_p]:
        if self._lib is None or not self._ctx:
            raise RuntimeError("NativeBackend is closed")
        return self._lib, self._ctx

    def close(self) -> None:
        lib, ctx = self._lib, self._ctx
        self._ctx = None
        if lib is not None and ctx:
            lib.velta_close(ctx)
        self._sim_cb = None
        self._sim = None

    def __enter__(self) -> NativeBackend:
        self._require_open()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()

    def write_dram(self, addr: int, data: bytes) -> None:
        _check_u64(addr, "DRAM address")
        lib, ctx = self._require_open()
        raw = bytes(data)
        rc = lib.velta_write_dram(ctx, addr, raw if raw else None, len(raw))
        if rc != _VELTA_OK:
            _raise_for_status(lib, ctx, rc, "velta_write_dram")
        self._dram_write_seq += 1

    def read_dram(self, addr: int, size: int) -> bytes:
        _check_u64(addr, "DRAM address")
        _check_u64(size, "DRAM size")
        lib, ctx = self._require_open()
        buf = bytearray(size)
        c_buf = (ctypes.c_uint8 * size).from_buffer(buf) if size else None
        rc = lib.velta_read_dram(ctx, addr, c_buf, size)
        if rc != _VELTA_OK:
            _raise_for_status(lib, ctx, rc, "velta_read_dram")
        return bytes(buf)

    def set_timeout_ms(self, timeout_ms: int) -> None:
        if timeout_ms < 0 or timeout_ms > 0xFFFFFFFF:
            raise ValueError(f"timeout_ms must be in [0, 2^32-1] (got {timeout_ms})")
        lib, ctx = self._require_open()
        rc = lib.velta_set_timeout_ms(ctx, int(timeout_ms))
        if rc != _VELTA_OK:
            _raise_for_status(lib, ctx, rc, "velta_set_timeout_ms")

    def load_program(self, program: bytes) -> None:
        lib, ctx = self._require_open()
        raw = bytes(program)
        rc = lib.velta_mmio_load_imem(ctx, raw, len(raw))
        if rc != _VELTA_OK:
            _raise_for_status(lib, ctx, rc, "velta_mmio_load_imem")

    def execute(self, program: bytes, dram_used: int) -> ExecResult:
        _check_u64(dram_used, "dram_used")
        lib, ctx = self._require_open()
        raw = bytes(program)
        c_res = _VeltaExecResult()
        self._cb_exc = None
        try:
            rc = lib.velta_execute(ctx, raw, len(raw), dram_used, ctypes.byref(c_res))
        finally:
            if self.kind == "mmio":
                self._dram_write_seq += 1
        if rc != _VELTA_OK:
            if self._cb_exc is not None:
                exc, self._cb_exc = self._cb_exc, None
                raise exc
            _raise_for_status(lib, ctx, rc, "velta_execute")

        rd_bursts, wr_bursts = int(c_res.axi_rd_bursts), int(c_res.axi_wr_bursts)
        st = self.last_sim_stats if self.kind == "sim" else None
        return ExecResult(
            tag=c_res.tag.decode("utf-8", errors="replace") or self.tag,
            cycles=int(c_res.cycles),
            insts=int(c_res.insts),
            dma_cycles=int(c_res.dma_cycles),
            overlap_cycles=int(c_res.overlap_cycles),
            bank_conflicts=int(c_res.bank_conflicts),
            eff_dram_bw_gbs=st.eff_dram_bw_gbs if st is not None else 0.0,
            dram_bw_util_pct=st.dram_bw_util_pct if st is not None else 0.0,
            energy_mj=st.energy_mj if st is not None else 0.0,
            axi_bursts=rd_bursts,
            axi_avg_beats=(c_res.axi_rd_beats / rd_bursts) if rd_bursts else 0.0,
            mac_cycles=int(c_res.mac_cycles),
            vec_cycles=int(c_res.vec_cycles),
            icache_misses=int(c_res.icache_misses),
            axi_wr_bursts=wr_bursts,
            axi_wr_avg_beats=(c_res.axi_wr_beats / wr_bursts) if wr_bursts else 0.0,
        )
