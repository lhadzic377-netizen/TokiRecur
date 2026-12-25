"""Hardware profiling + adaptive defaults.

TokiRecur ships without curated model lists; users run whatever GGUF
they pull. That means install defaults have to adapt to wildly
different machines — Intel Core Ultra 155U (2 P-cores + 8 E-cores,
Meteor Lake), MacBook Air M2 (8 perf + 2 efficiency), Threadripper
(64 cores, no GPU), Steam Deck (Zen 2 + RDNA 2 iGPU), a server with
4× H100. One rule doesn't fit all.

This module profiles the actual box once and persists a structured
``HardwareProfile`` to ``~/.config/tokirecur/hardware.json``. The
installer, the daemon launcher, and ``toki doctor --profile`` all
read that file instead of running vendor-name heuristics.

The profile is measured-not-guessed where possible (SIMD capabilities
via ``/proc/cpuinfo``, P-cores vs E-cores via per-CPU max frequency,
GPU vendors via ``/sys/class/drm`` + Vulkan ICD JSONs, llama-server
build flags by inspecting the unpacked release asset). It is *not* a
real-world matmul benchmark at install time — that requires a model,
and install-llama runs before any model exists. A synthetic benchmark
is shipped as an opt-in via ``toki doctor --profile --bench`` for
users who want to validate the recommendation against their actual
workload.

The profile is cached for 30 days. After that, the next install or
doctor run re-profiles.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# Bumped to 5 for Windows GPU coverage: Intel discrete now recommends
# the SYCL build, and AMD/Intel VRAM comes from the 64-bit driver
# registry value instead of WMI's 4 GB-capped AdapterRAM. The cached
# recommendation must be rebuilt, not reused.
PROFILE_VERSION = 7
# 6: a UMA AMD carve (0.5 GB on a Strix Halo) is judged on the
# system pool, not on the reserved slice — profiles written by
# 5 carry the slice and would keep recommending CPU.
# 7: multi-GPU identity and placement data (index, UUID, free VRAM,
# compute capability, PCI bus, NVLink/topology); a profile from 6 has
# no per-device identities for multi-GPU planning or reporting.
# Cache the profile for 30 days; after that, re-profile.
# How long a cached hardware profile is trusted before re-profiling.
# TOKI_PROFILE_TTL (seconds) overrides. 30 days is long because the
# profile is also re-saved on every `toki doctor`; the TTL is only
# about stale data surviving a reboot after a GPU swap.
PROFILE_TTL_SECONDS = int(
    os.environ.get("TOKI_PROFILE_TTL", "2592000")   # 30 * 24 * 3600
)
# Fallback when /proc/cpuinfo isn't readable: assume 4 logical cores.
_FALLBACK_LOGICAL = 4

# Known performance-core CPU IDs on Intel hybrid CPUs. The KVM-style
# /sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq read is the
# canonical way to detect P vs E on Linux; the constants below cover
# platforms where that sysfs path is missing (containers, WSL1).
_INTEL_P_CORE_FAMILIES = {6}  # Core/Core-Xeon
_INTEL_E_CORE_FAMILIES = {6}  # same family; disambiguated by max freq

# Intel iGPU device-ID prefixes. Anything NOT in this list is treated
# as a discrete GPU (Arc Alchemist, Battlemage, etc.) — discrete Arc
# has dedicated VRAM and is usable for LLM, unlike iGPUs.
#
# Coverage:
#   0x9a..   Intel Xe / Iris Xe / Arc iGPU on Tiger Lake / Alder Lake /
#             Raptor Lake / Meteor Lake / Arrow Lake (family 6).
#   0x46..   Older Skylake GT2 / GT4 / Iris Pro (family 6).
#   0x4c..   Atom-class integrated graphics (Cherry Trail, Goldmont).
#   0x3e..   Kaby Lake / Coffee Lake UHD 620/630.
#: Intel integrated-GPU device-id prefixes.
#:
#: Alder Lake (0x9a), Alder Lake-N (0x46), Meteor Lake (0x4c), Tiger
#: Lake (0x3e) and Lunar Lake (0x7d — the Arc 140V in the Core Ultra
#: 200V series) are all integrated parts with no dedicated VRAM.
#: Discrete Arc (0x56, 0x57, 0x64) is deliberately absent: those cards
#: report real VRAM from sysfs and are worth offloading to.
_INTEL_IGPU_PREFIXES = ("0x9a", "0x46", "0x4c", "0x3e", "0x7d")


# ── CPU ────────────────────────────────────────────────────────────


@dataclass
class CPUProfile:
    vendor: str          # "GenuineIntel", "AuthenticAMD", "Apple"
    name: str            # "Intel(R) Core(TM) Ultra 7 155U"
    family: int
    model: int
    physical_cores: int
    logical_cores: int
    p_core_ids: list[int]   # CPU IDs to pin matmul threads to
    e_core_ids: list[int]
    max_boost_mhz: float
    simd: list[str]       # ["sse4_2", "avx", "avx2", "avx_vnni", ...]
    # Per-core max frequency in MHz, indexed by CPU ID. Empty when the
    # platform can't report it (macOS, Windows, containers without
    # cpufreq); ``effective_cpu_threads`` then falls back to
    # ``physical_cores`` rather than guessing tiers it can't measure.
    core_max_freqs_mhz: list[float] = field(default_factory=list)


def _read_proc_cpuinfo() -> dict[str, str]:
    """Parse /proc/cpuinfo into a flat dict keyed by field name."""
    out: dict[str, str] = {}
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8")
    except OSError:
        return out
    for line in text.splitlines():
        if ":" not in line:
            continue
        k, _, v = line.partition(":")
        out[k.strip()] = v.strip()
    return out


def _count_logical_cpus() -> int:
    """How many logical CPUs does this machine report?

    Counts ``processor N:`` blocks in /proc/cpuinfo on Linux, falls back
    to os.cpu_count() elsewhere. Factored out so tests can stub the
    Linux path without re-implementing the regex.
    """
    if sys.platform.startswith("linux"):
        try:
            text = Path("/proc/cpuinfo").read_text(encoding="utf-8")
            return len(re.findall(r"^processor\s*:\s*\d+", text, re.M))
        except OSError:
            pass
    return os.cpu_count() or _FALLBACK_LOGICAL


def _cpu_max_freq_path(cpu_id: int) -> Path | None:
    """Where the kernel exposes this CPU's max frequency, in kHz."""
    p = Path(f"/sys/devices/system/cpu/cpu{cpu_id}/cpufreq/cpuinfo_max_freq")
    return p if p.exists() else None


def _total_ram_gb() -> float:
    """Total system RAM in GB.

    Linux: ``/proc/meminfo`` MemTotal. macOS: ``sysctl hw.memsize``
    (bytes). Falls back to 0.0 on other platforms or when unreadable.
    """
    if sys.platform.startswith("linux"):
        try:
            text = Path("/proc/meminfo").read_text(encoding="utf-8")
        except OSError:
            return 0.0
        for line in text.splitlines():
            if line.startswith("MemTotal:"):
                try:
                    return int(line.split()[1]) / 1048576.0
                except (ValueError, IndexError):
                    return 0.0
    elif sys.platform == "darwin":
        try:
            r = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True, text=True, timeout=5,
            )
            if r.returncode == 0:
                return int(r.stdout.strip()) / 1024**3
        except (OSError, ValueError):
            return 0.0
    return 0.0


def _cpu_capacity_path(cpu_id: int) -> Path | None:
    """Sysfs capacity value (1024 = baseline). Not always present."""
    p = Path(f"/sys/devices/system/cpu/cpu{cpu_id}/cpu_capacity")
    return p if p.exists() else None


def _detect_simd_linux() -> list[str]:
    """Parse the ``flags`` line from /proc/cpuinfo for the first CPU.
    Order doesn't matter; consumers pick what they need."""
    info = _read_proc_cpuinfo()
    flags = info.get("flags", "")
    out = []
    for k, nice in (
        ("sse4_2", "sse4_2"),
        ("avx", "avx"),
        ("avx2", "avx2"),
        ("avx512f", "avx512f"),
        ("avx512_vnni", "avx512_vnni"),
        ("avx_vnni", "avx_vnni"),
        ("amx_tile", "amx_tile"),
        ("amx_bf16", "amx_bf16"),
    ):
        if k in flags.split():
            out.append(nice)
    return out


def _detect_simd_macos() -> list[str]:
    """Use sysctl hw.optional for Apple Silicon + Intel Macs."""
    out = []
    pairs = (
        ("hw.optional.avx2", "avx2"),
        ("hw.optional.avx512f", "avx512f"),
        ("hw.optional.amx_tile", "amx_tile"),
        ("hw.optional.neon", "neon"),
        ("hw.optional.neon_hpfp", "neon_hpfp"),
        ("hw.optional.neon_fp16", "neon_fp16"),
    )
    for key, nice in pairs:
        try:
            r = subprocess.run(
                ["sysctl", "-n", key], capture_output=True, text=True, timeout=2,
            )
            if r.returncode == 0 and r.stdout.strip() == "1":
                out.append(nice)
        except Exception:
            pass
    return out


def _detect_simd_windows() -> list[str]:
    """No reliable user-mode SIMD query on Windows without admin. Use the
    registry's processor brand string and assume AVX2 on any x86 CPU
    made after 2015. Real detection would need WMI/cpuid; deferred."""
    info = _read_proc_cpuinfo() if sys.platform != "win32" else {}
    if not info:
        return ["avx2"]   # safe default for any modern Windows CPU
    return _detect_simd_linux()


def cpu_topology() -> CPUProfile:
    """Probe this box's CPU and return a structured profile.

    Detection is OS-specific but the output shape is identical. P-cores
    are detected via per-CPU max frequency on Linux (the kernel exposes
    it for any modern Intel hybrid CPU) and via ``hw.perflevel`` on
    macOS. When neither path works, all cores are treated as P-cores
    — better to over-thread than to under-utilise.
    """
    if sys.platform.startswith("linux"):
        return _cpu_topology_linux()
    if sys.platform == "darwin":
        return _cpu_topology_macos()
    if sys.platform.startswith("win"):
        return _cpu_topology_windows()
    return CPUProfile(
        vendor="unknown", name="unknown", family=0, model=0,
        physical_cores=max(1, os.cpu_count() or 1),
        logical_cores=max(1, os.cpu_count() or 1),
        p_core_ids=[], e_core_ids=[],
        max_boost_mhz=0.0, core_max_freqs_mhz=[],
        simd=[],
    )


def _cpu_topology_linux() -> CPUProfile:
    info = _read_proc_cpuinfo()
    vendor = info.get("vendor_id", info.get("Hardware", "unknown"))
    name = info.get("model name", "unknown")
    try:
        family = int(info.get("cpu family", "0"))
        model = int(info.get("model", "0"))
    except ValueError:
        family = model = 0

    # /proc/cpuinfo is one big block per CPU. cpu cores is the
    # number of physical cores per package; siblings is the total
    # number of logical CPUs in the same package. Use cpu cores
    # directly to get the physical-core count.
    cores_field = info.get("cpu cores", "1")
    try:
        physical_cores = max(1, int(cores_field))
    except ValueError:
        physical_cores = max(1, _count_logical_cpus() // 2)
    cpu_count = _count_logical_cpus()

    # P-core vs E-core: per-CPU max frequency. P-cores boost higher.
    p_ids: list[int] = []
    e_ids: list[int] = []
    max_freqs: list[float] = []
    if cpu_count:
        for cpu_id in range(cpu_count):
            f = _cpu_max_freq_path(cpu_id)
            if f is None:
                continue
            try:
                khz = int(f.read_text(encoding="utf-8").strip())
                max_freqs.append(khz / 1000.0)
            except (OSError, ValueError):
                continue
        if max_freqs:
            # Group CPUs by max freq; the highest-freq cluster is P.
            threshold = max(max_freqs) * 0.85
            for i, freq in enumerate(max_freqs):
                if freq >= threshold:
                    p_ids.append(i)
                else:
                    e_ids.append(i)

    # Fallback when cpufreq isn't readable (containers, WSL1):
    # assume all physical cores are P.
    if not p_ids and not e_ids:
        p_ids = list(range(physical_cores))

    simd = _detect_simd_linux()

    # core_max_freqs_mhz mirrors max_freqs by CPU ID. Cores whose
    # cpufreq file is unreadable default to 0 so the freq-tier filter
    # ignores them — partial data must never inflate the thread count.
    core_max_freqs_mhz: list[float] = list(max_freqs)
    if len(core_max_freqs_mhz) < cpu_count:
        core_max_freqs_mhz.extend([0.0] * (cpu_count - len(core_max_freqs_mhz)))

    return CPUProfile(
        vendor=vendor, name=name, family=family, model=model,
        physical_cores=physical_cores, logical_cores=cpu_count or physical_cores,
        p_core_ids=p_ids, e_core_ids=e_ids,
        max_boost_mhz=max(max_freqs) if max_freqs else 0.0,
        core_max_freqs_mhz=core_max_freqs_mhz,
        simd=simd,
    )


def _cpu_topology_macos() -> CPUProfile:
    info = {}
    try:
        out = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True, text=True, timeout=2,
        ).stdout.strip()
        info["name"] = out
    except Exception:
        info["name"] = "Apple Silicon"
    # hw.physicalcpu = physical cores, hw.logicalcpu = with HT (Intel)
    # or perf + efficiency (Apple). On Apple Silicon the OS doesn't
    # expose P/E separately, so we treat all perf cores as P.
    physical_cores = int(os.environ.get("TOKI_TEST_PHYSICAL_CORES", "0"))
    if not physical_cores:
        try:
            physical_cores = int(subprocess.run(
                ["sysctl", "-n", "hw.physicalcpu"],
                capture_output=True, text=True, timeout=2,
            ).stdout.strip())
        except Exception:
            physical_cores = os.cpu_count() or _FALLBACK_LOGICAL
    logical_cores = os.cpu_count() or physical_cores

    # Apple Silicon: detect via sysctl. perflevel0 = perf, perflevel1 = eff.
    p_ids = list(range(physical_cores))
    e_ids: list[int] = []
    freqs_mhz: list[float] = []
    if "Apple" in info["name"]:
        perf_count: int | None = None
        eff_count: int | None = None
        try:
            r = subprocess.run(
                ["sysctl", "-n", "hw.perflevel0.logicalcpu"],
                capture_output=True, text=True, timeout=2,
            )
            if r.returncode == 0 and r.stdout.strip().isdigit():
                perf_count = int(r.stdout.strip())
        except Exception:
            pass
        try:
            r = subprocess.run(
                ["sysctl", "-n", "hw.perflevel1.logicalcpu"],
                capture_output=True, text=True, timeout=2,
            )
            if r.returncode == 0 and r.stdout.strip().isdigit():
                eff_count = int(r.stdout.strip())
        except Exception:
            pass
        if perf_count is not None and perf_count > 0:
            eff_count = eff_count or 0
            # Efficiency cores start after the performance cores on
            # Apple SoCs (per Apple's published topology).
            p_ids = list(range(perf_count))
            e_ids = list(range(perf_count, perf_count + eff_count))
            logical_cores = max(logical_cores, perf_count + eff_count)
            # No per-core frequency reads on macOS; encode the P/E
            # split as synthetic max-freq values (arbitrary units).
            # The freq-tier filter in effective_cpu_threads compares
            # ratios: 0.65 < _FREQ_TIER_RATIO (0.70) drops the
            # efficiency cores, exactly like Intel LPE cores.
            freqs_mhz = [1000.0] * perf_count + [650.0] * eff_count

    simd = _detect_simd_macos()

    return CPUProfile(
        vendor="Apple", name=info["name"], family=0, model=0,
        physical_cores=physical_cores, logical_cores=logical_cores,
        p_core_ids=p_ids, e_core_ids=e_ids,
        max_boost_mhz=0.0, core_max_freqs_mhz=freqs_mhz,
        simd=simd,
    )


def _cpu_topology_windows() -> CPUProfile:
    """Windows: read environment hints + CPU brand from registry. Real
    P/E detection needs WMI; we approximate with logical_cores as the
    physical count and trust the user to override via TOKI_TEST_*."""
    info = _read_proc_cpuinfo()
    name = info.get("model name", info.get("ProcessorNameString", "Windows CPU"))
    try:
        physical_cores = int(os.environ.get(
            "NUMBER_OF_PROCESSORS", str(os.cpu_count() or _FALLBACK_LOGICAL),
        ))
    except ValueError:
        physical_cores = os.cpu_count() or _FALLBACK_LOGICAL
    logical_cores = os.cpu_count() or physical_cores
    simd = _detect_simd_windows()
    return CPUProfile(
        vendor=info.get("vendor_id", "unknown"), name=name,
        family=0, model=0,
        physical_cores=physical_cores, logical_cores=logical_cores,
        p_core_ids=list(range(physical_cores)), e_core_ids=[],
        max_boost_mhz=0.0, core_max_freqs_mhz=[],
        simd=simd,
    )


# ── Thread-count policy ─────────────────────────────────────────────


# Fraction of the fastest core's max frequency that a core must meet
# to count as "fast tier" for llama.cpp's thread pool. On hybrid Intel
# (P+E+LPE) this drops the 2 LPE cores — they're 40–50 % of the P-core
# boost and gate every ggml matmul on the slowest thread. On a plain
# (non-hybrid) box every core is within ~10 % of the fastest, so the
# filter is a no-op and the count equals physical_cores.
_FREQ_TIER_RATIO = 0.70


def effective_cpu_threads(cpu: CPUProfile) -> int:
    """Thread count to hand to llama-server's ``-t`` on CPU backends.

    Counts cores whose ``cpuinfo_max_freq`` is at least 70 % of the
    fastest core on the box, then subtracts HT siblings so the result
    reflects physical fast cores — not per-logical-CPU fast cores.
    On a Core Ultra 155U (2P+8E+2LPE, 14 logical / 12 physical) the
    filter drops the 2 LPE cores and the 2 P-core HT siblings, so
    llama.cpp's pool sees 10 threads on distinct fast cores instead
    of 14 (which would gate every matmul on the 1.5 GHz LPE cores).

    On a non-hybrid box every core passes the threshold and HT
    siblings cancel out, so the result equals ``physical_cores``.
    When per-core frequencies aren't readable (containers without
    cpufreq) the function falls back to ``physical_cores``. On
    Apple Silicon the macOS profiler encodes the P/E split as
    synthetic max-freq values (1000/650), so the same filter drops
    the efficiency cores there too.
    """
    freqs = [f for f in cpu.core_max_freqs_mhz if f > 0]
    if not freqs:
        return max(1, cpu.physical_cores)
    peak = max(freqs)
    threshold = peak * _FREQ_TIER_RATIO
    fast_logical = sum(1 for f in freqs if f >= threshold)
    # HT siblings live on the fastest tier by Intel convention;
    # subtract the (logical - physical) surplus so the count matches
    # physical fast cores rather than logical fast cores. On a box
    # without HT (logical == physical) the surplus is 0 and the
    # count is unchanged.
    ht_surplus = max(0, cpu.logical_cores - cpu.physical_cores)
    physical_fast = max(1, fast_logical - ht_surplus)
    return physical_fast


# ── GPU ────────────────────────────────────────────────────────────


@dataclass
class GPUProfile:
    vendor: str          # "NVIDIA", "AMD", "Intel", "Apple"
    name: str
    vram_gb: float
    driver: str | None
    vulkan_score: float  # 0–1 heuristic of whether this GPU is worth using
    shared_ram: bool
    use_for_llm: bool
    reason: str
    # Multi-GPU identity. Defaults keep older callers/tests that build a
    # GPUProfile from the original eight fields working unchanged.
    index: int | None = None
    uuid: str | None = None
    vram_free_gb: float | None = None
    compute_capability: str | None = None
    pci_bus: str | None = None
    nvlink: bool | None = None
    topology: str | None = None


def _parse_mib_value(text: str) -> float | None:
    """Parse a nvidia-smi memory cell (MiB or bare nounits number) to GiB."""
    raw = (text or "").strip()
    if not raw or raw.upper() == "[N/A]":
        return None
    raw = re.sub(r"(?i)\s*mib\s*$", "", raw).strip()
    try:
        value = float(raw)
    except ValueError:
        return None
    if value < 0 or not math.isfinite(value):
        return None
    return value / 1024.0


def _nvidia_smi_raw(args: list[str], timeout: float = 5.0) -> tuple[bool, str]:
    exe = shutil.which("nvidia-smi") or "nvidia-smi"
    try:
        r = subprocess.run(
            [exe, *args], capture_output=True, text=True, timeout=timeout,
        )
        return (
            getattr(r, "returncode", 1) == 0,
            (getattr(r, "stdout", "") or "").strip(),
        )
    except (OSError, subprocess.SubprocessError):
        return False, ""


def _parse_nvidia_smi_rows(text: str) -> list[GPUProfile]:
    """Parse nvidia-smi --query-gpu CSV rows, extended or legacy.

    Extended rows: index, name, uuid, total, free, driver, compute_cap,
    [pci_bus]. Legacy rows: name, total, [driver]. Rows that are not
    GPU data (headers, warnings, [N/A]) are ignored instead of turning
    into a bogus GPU.
    """
    out: list[GPUProfile] = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        idx = len(out)
        uuid = free_gb = cc = pci = None
        if len(parts) >= 7 and parts[0].isdigit():
            idx = int(parts[0])
            name = parts[1]
            raw_uuid = parts[2]
            uuid = raw_uuid if raw_uuid and raw_uuid.upper() != "[N/A]" else None
            total = _parse_mib_value(parts[3])
            free_gb = _parse_mib_value(parts[4])
            raw_driver = parts[5]
            driver = raw_driver if raw_driver and raw_driver.upper() != "[N/A]" else None
            raw_cc = parts[6]
            cc = raw_cc if raw_cc and raw_cc.upper() != "[N/A]" else None
            if len(parts) > 7 and parts[7] and parts[7].upper() != "[N/A]":
                pci = parts[7]
        elif len(parts) >= 2:
            name = parts[0]
            total = _parse_mib_value(parts[1])
            raw_driver = parts[2] if len(parts) > 2 else ""
            driver = raw_driver if raw_driver and raw_driver.upper() != "[N/A]" else None
        else:
            continue
        if not name or total is None:
            continue
        out.append(GPUProfile(
            vendor="NVIDIA", name=name, vram_gb=total, driver=driver,
            vulkan_score=1.0, shared_ram=False,
            use_for_llm=total >= 4,
            reason=f"{total:.1f} GB VRAM" if total < 4 else "discrete GPU",
            index=idx, uuid=uuid, vram_free_gb=free_gb,
            compute_capability=cc, pci_bus=pci,
        ))
    return out


def _annotate_nvidia_topology(gpus: list[GPUProfile]) -> None:
    """Fill NVLink/topology facts for multi-GPU NVIDIA hosts.

    nvidia-smi topo -m does not work in every sandbox (gVisor returns
    "Failed to run topology matrix"), and PCI bus ids can be [N/A].
    That is missing evidence, not an error: record topology as unknown.
    """
    ok, out = _nvidia_smi_raw(["nvlink", "-s"])
    if ok and out:
        current: GPUProfile | None = None
        for line in out.splitlines():
            m = re.match(r"\s*GPU\s+(\d+)\s*:", line)
            if m:
                wanted = int(m.group(1))
                current = next(
                    (g for i, g in enumerate(gpus)
                     if (g.index if g.index is not None else i) == wanted),
                    None,
                )
                continue
            if current is None:
                continue
            low = line.lower()
            if "does not have or support nvlink" in low or "not supported" in low:
                current.nvlink = False
            elif re.search(r"\bLink\s+\d+", line):
                current.nvlink = True
    ok, topo = _nvidia_smi_raw(["topo", "-m"])
    if not ok or not topo or "Failed to run topology" in topo:
        for g in gpus:
            g.topology = "unknown (nvidia-smi topo unavailable)"
        return
    cells: set[str] = set()
    for line in topo.splitlines():
        m = re.match(r"\s*GPU(\d+)\s+(.*)", line)
        if not m:
            continue
        tokens = m.group(2).split()
        if len(tokens) < len(gpus):
            continue
        for j, tok in enumerate(tokens[:len(gpus)]):
            if j != int(m.group(1)) and tok != "X":
                cells.add(tok)
    if not cells:
        summary = "unknown"
    elif any(tok.startswith("NV") for tok in cells):
        summary = "NVLink"
    elif any(tok in ("SYS", "NODE") for tok in cells):
        summary = "PCIe/system interconnect"
    else:
        summary = "PCIe"
    for g in gpus:
        g.topology = summary


def enumerate_gpus() -> list[GPUProfile]:
    if sys.platform.startswith("linux"):
        return _enumerate_gpus_linux()
    if sys.platform == "darwin":
        return _enumerate_gpus_macos()
    if sys.platform.startswith("win"):
        return _enumerate_gpus_windows()
    return []


def _enumerate_gpus_linux() -> list[GPUProfile]:
    out: list[GPUProfile] = []

    # NVIDIA: nvidia-smi is the source of truth when present. When
    # missing (headless server, minimal driver install), the PCI scan
    # below picks up the card via /sys/class/drm and reads VRAM from
    # mem_info_vram_total.
    if shutil.which("nvidia-smi"):
        extended = [
            "--query-gpu=index,name,uuid,memory.total,memory.free,"
            "driver_version,compute_cap,pci.bus_id",
            "--format=csv,noheader,nounits",
        ]
        legacy = [
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ]
        ok, text = _nvidia_smi_raw(extended)
        rows = _parse_nvidia_smi_rows(text) if ok else []
        if not rows:
            # Older drivers reject compute_cap; fall back to the basic query.
            ok, text = _nvidia_smi_raw(legacy)
            rows = _parse_nvidia_smi_rows(text) if ok else []
        if len(rows) >= 2:
            _annotate_nvidia_topology(rows)
        out.extend(rows)

    # AMD discrete: rocm-smi. Two rocm-smi calls — one for product
    # name, one for VRAM. Without VRAM, the vram_gb >= 4 gate in
    # _recommend_defaults wrongly skips the GPU.
    if shutil.which("rocm-smi"):
        try:
            r = subprocess.run(
                ["rocm-smi", "--showproductname", "--csv"],
                capture_output=True, text=True, timeout=5,
            )
            if r.returncode == 0 and "GPU" in r.stdout:
                for line in r.stdout.splitlines()[1:]:
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 2:
                        vram_gb = _amd_rocm_vram_gb()
                        use = vram_gb >= 4 if vram_gb > 0 else True
                        # A sub-2 GB carve on an AMD ROCm device is the
                        # reserved slice of an integrated GPU (Strix Halo,
                        # Phoenix, Strix Point), not the usable budget:
                        # the weights live in shared system RAM behind
                        # GGML_HIP_UMA, so fit is judged on MemAvailable,
                        # never on this number. Marking shared_ram keeps
                        # every VRAM-based gate downstream honest — without
                        # it a 0.5 GB carve reads as "no usable GPU" on a
                        # box that runs 35B models on the iGPU.
                        uma = 0 < vram_gb < 2
                        reason = (
                            f"iGPU carve ({vram_gb:.1f} GB reserved) — weights live in "
                            "shared system RAM; fit judged on system RAM"
                            if uma
                            else (
                                f"{vram_gb:.1f} GB VRAM"
                                if 0 < vram_gb < 4
                                else "AMD discrete ROCm device"
                            )
                        )
                        out.append(GPUProfile(
                            vendor="AMD", name=parts[1],
                            vram_gb=vram_gb, driver=None,
                            vulkan_score=0.9, shared_ram=uma,
                            use_for_llm=use,
                            reason=reason,
                        ))
                        break
        except Exception:
            pass

    # Intel/AMD iGPU + anything else: read PCI vendor from /sys/class/drm.
    out.extend(_scan_pci_gpus(Path("/sys/class/drm"), out))
    return out


def _scan_pci_gpus(drm_root: Path, already: list[GPUProfile]) -> list[GPUProfile]:
    """Enumerate GPUs from the DRM PCI bus (/sys/class/drm/card*/device).

    This is the fallback and completeness pass: it catches every GPU
    the vendor tools (nvidia-smi / rocm-smi) miss — Intel iGPUs, AMD
    APUs, discrete Arc — and doubles as the source of truth when the
    vendor tool isn't installed. ``already`` holds GPUs found by the
    vendor tools; NVIDIA and discrete AMD cards found there are not
    duplicated here.
    """
    found: list[GPUProfile] = []
    if not drm_root.is_dir():
        return found
    for card in sorted(drm_root.glob("card*"), key=lambda p: p.name):
        dev = card / "device"
        if not dev.is_dir():
            continue
        try:
            vendor_id = (dev / "vendor").read_text(encoding="utf-8").strip()
        except OSError:
            continue
        try:
            device_id = (dev / "device").read_text(encoding="utf-8").strip()
        except OSError:
            device_id = ""
        name = _pci_device_name(vendor_id, device_id) or f"{vendor_id}/{device_id}"
        vendor = {
            "0x10de": "NVIDIA", "0x1002": "AMD",
            "0x8086": "Intel", "0x106b": "Apple",
        }.get(vendor_id, "unknown")
        if vendor == "NVIDIA" and any(g.vendor == "NVIDIA" for g in already):
            continue   # already covered by nvidia-smi
        if vendor == "AMD" and any(g.vendor == "AMD" for g in already):
            continue   # PCI scan already found this card; rocm-smi adds nothing
        shared = vendor == "Intel" and device_id.startswith(_INTEL_IGPU_PREFIXES)
        # Discrete GPU vendors (NVIDIA, AMD, Intel Arc) report
        # VRAM from sysfs. UMA/integrated parts report 0.
        if vendor in ("NVIDIA", "AMD"):
            vram = _pci_vram_gb(dev)
        elif vendor == "Intel":
            # Intel iGPU: shared RAM, conservative placeholder.
            # Intel Arc discrete: dedicated VRAM from sysfs.
            if shared:
                vram = _estimate_intel_vram_gb(device_id)
            else:
                vram = _pci_vram_gb(dev)
                if vram == 0.0:
                    # An Intel GPU with no dedicated VRAM is an
                    # integrated part, whatever its device id: a
                    # discrete Arc card reports its VRAM from sysfs.
                    # Without this the card reads as "discrete GPU" with
                    # 0 GB, which is both wrong and the reason the
                    # install wanted to replace a working Vulkan build
                    # with a CPU one.
                    shared = True
                    vram = _estimate_intel_vram_gb(device_id)
        else:
            vram = 0.0
        # AMD GPUs on UMA systems (Strix Halo, AMD APUs) report no
        # dedicated VRAM from sysfs/KFD — the GPU shares system RAM
        # and can use the full pool (CPU + GPU draw from the same
        # unified memory). Estimate usable memory from system RAM so
        # the vram_gb >= 4 gate in _recommend_defaults recognises
        # them as usable. The value is a signal, not a runtime cap;
        # llama.cpp manages actual allocation at launch.
        if vendor == "AMD" and vram == 0.0:
            total_ram = _total_ram_gb()
            if total_ram >= 4:
                vram = total_ram
        # A sub-2 GB sysfs figure on AMD is the reserved carve of an
        # integrated GPU, not a discrete card's budget (no 1 GB dGPU
        # ships on a box big enough to run this profiler for LLMs).
        # Mark it shared so every VRAM-based gate downstream judges fit
        # on system RAM — the pool the weights actually live in behind
        # GGML_HIP_UMA. Without this a 0.5 GB carve reads as "no usable
        # GPU" on a box that runs 35B models on the iGPU.
        uma_carve = vendor == "AMD" and 0.0 < vram < 2.0
        carve = None
        if uma_carve:
            shared = True
            # The sysfs figure is the slice the firmware reserved, not
            # the budget: the GPU draws from the same pool as the CPU.
            # Judge it on the pool, like the zero-VRAM path above and
            # like Apple's unified memory, or a box that runs 35B
            # models on the iGPU is told it has no usable GPU. The
            # carve survives in the reason line.
            carve = vram
            pool = _total_ram_gb()
            if pool >= 4:
                vram = pool
        score = 0.3 if shared else 0.8 if vram >= 4 else 0.5
        use = (
            (vendor == "AMD" and uma_carve)
            or (not shared and (vram >= 4 or vendor != "Intel"))
        )
        reason = _gpu_reason(vendor, vram, shared, uma_carve, carve)
        found.append(GPUProfile(
            vendor=vendor, name=name, vram_gb=vram,
            driver=None, vulkan_score=score, shared_ram=shared,
            use_for_llm=use, reason=reason,
        ))
    return found


def _macos_gpu_names() -> list[str]:
    """GPU names from system_profiler, then ioreg/Apple Silicon fallback.

    ``system_profiler SPDisplaysDataType`` returns nothing on headless
    Macs and virtual machines even though Metal enumerates a real device
    (``AppleParavirtGPU`` on an Apple VM). Without a fallback the
    hardware profile reported no GPU and recommended the CPU build on a
    machine whose Metal device works.
    """
    names: list[str] = []
    try:
        r = subprocess.run(
            ["system_profiler", "SPDisplaysDataType"],
            capture_output=True, text=True, timeout=8,
        )
        if r.returncode == 0:
            for match in re.finditer(r"Chipset Model:\s*(.+)", r.stdout):
                name = match.group(1).strip()
                if name and name not in names:
                    names.append(name)
    except (OSError, subprocess.SubprocessError):
        pass
    if names:
        return names
    try:
        r = subprocess.run(
            ["ioreg", "-rd1", "-c", "AppleParavirtGPU"],
            capture_output=True, text=True, timeout=5,
        )
        text = (r.stdout or "") if r.returncode == 0 else ""
        if "AppleParavirtGPU" in text or "AppleParavirtGPUMetalIOGPUFamily" in text:
            return ["AppleParavirtGPU"]
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        r = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True, text=True, timeout=2,
        )
        brand = r.stdout.strip() if r.returncode == 0 else ""
        if "Apple" in brand:
            return [brand]
    except (OSError, subprocess.SubprocessError):
        pass
    return []


def _enumerate_gpus_macos() -> list[GPUProfile]:
    out = []
    vram = _total_ram_gb()
    for name in _macos_gpu_names():
        # Apple Silicon GPUs are unified memory: the GPU can use the
        # full system-RAM pool, exactly like AMD UMA. sysctl hw.memsize
        # is the whole-pool figure; report it so the vram_gb >= 4 gate
        # and the KV budget recognise the GPU as usable on any Mac.
        reason = (
            "Apple Paravirtual GPU — unified memory; Metal backend"
            if name == "AppleParavirtGPU"
            else "Apple Silicon unified memory; Metal backend"
        )
        out.append(GPUProfile(
            vendor="Apple", name=name, vram_gb=vram,
            driver=None, vulkan_score=0.95, shared_ram=True,
            use_for_llm=vram >= 4,
            reason=reason,
        ))
    return out


def _windows_registry_vram() -> dict[str, float]:
    """Real VRAM from the display driver's 64-bit registry value.

    WMI's ``AdapterRAM`` is a uint32: a card with more than 4 GB
    reports the 0xffffffff sentinel, so an RX 7900 XTX or an Arc A770
    looks like a 4 GB card and every memory-fit estimate is wrong.
    ``HardwareInformation.qwMemorySize`` is a QWORD with the real
    size. Returns ``{driver_desc_lower: GB}``; empty when the registry
    is unreadable (non-Windows, locked-down policy, no display class).
    """
    if not sys.platform.startswith("win"):
        return {}
    try:
        import winreg
    except ImportError:
        return {}
    base = (r"SYSTEM\CurrentControlSet\Control\Class"
            r"\{4d36e968-e325-11ce-bfc1-08002be10318}")
    out: dict[str, float] = {}
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as root:
            for i in range(winreg.QueryInfoKey(root)[0]):
                try:
                    with winreg.OpenKey(root, winreg.EnumKey(root, i)) as key:
                        try:
                            desc = winreg.QueryValueEx(key, "DriverDesc")[0]
                        except OSError:
                            continue
                        try:
                            size = winreg.QueryValueEx(
                                key, "HardwareInformation.qwMemorySize",
                            )[0]
                        except OSError:
                            continue
                        if not isinstance(size, int) or size <= 0:
                            continue
                        gb = size / (1024 ** 3)
                        if 0.1 <= gb <= 1024:
                            out[str(desc).strip().lower()] = gb
                except OSError:
                    continue
    except OSError:
        return {}
    return out


def _registry_vram_for(name: str, table: dict[str, float]) -> float | None:
    """Match a WMI adapter name to a DriverDesc in ``table``."""
    key = name.strip().lower()
    if key in table:
        return table[key]
    for desc, gb in table.items():
        if desc and (desc in key or key in desc):
            return gb
    return None


def _enumerate_gpus_windows() -> list[GPUProfile]:
    """Windows GPU enumeration via nvidia-smi + WMI/CIM.

    NVIDIA is read from nvidia-smi, which reports accurate VRAM. AMD
    and Intel are read from ``Win32_VideoController`` (wmic on older
    builds, PowerShell CIM on current Win11 where wmic was removed).
    AdapterRAM is a uint32 with a 4 GB sentinel, so the real size is
    taken from the driver's 64-bit registry value whenever it exists.
    """
    out = []
    if shutil.which("nvidia-smi"):
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=8,
            )
            if r.returncode == 0:
                for line in r.stdout.splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 2 and parts[1].isdigit():
                        vram = int(parts[1]) / 1024
                        out.append(GPUProfile(
                            vendor="NVIDIA", name=parts[0],
                            vram_gb=vram, driver=None,
                            vulkan_score=1.0, shared_ram=False,
                            use_for_llm=vram >= 4,
                            reason=f"{vram:.1f} GB VRAM" if vram < 4 else "discrete GPU",
                        ))
        except Exception:
            pass
    wmi_gpus: list[tuple[str, float]] = []
    try:
        r = subprocess.run(
            ["wmic", "path", "win32_VideoController", "get",
             "Name,AdapterRAM", "/format:csv"],
            capture_output=True, text=True, timeout=8,
        )
        if r.returncode == 0:
            for line in r.stdout.splitlines():
                if "win32_VideoController" not in line.lower() and "," in line:
                    # CSV: Node,AdapterRAM,Name — the name is last and
                    # may itself contain a comma, so split only twice.
                    parts = [p.strip() for p in line.split(",", 2)]
                    if len(parts) >= 3 and parts[2]:
                        name = parts[2]
                        try:
                            ram = (int(parts[1]) / (1024 ** 3)
                                   if parts[1].isdigit() else 0.0)
                        except ValueError:
                            ram = 0.0
                        wmi_gpus.append((name, ram))
    except Exception:
        pass
    if not wmi_gpus:
        # PowerShell CIM fallback. A cold WMI service can take longer
        # than a 5 s budget, and timing out means the GPU silently
        # disappears from the profile (CPU build on a gaming laptop).
        ps_exe = (shutil.which("powershell")
                  or shutil.which("pwsh")
                  or "powershell.exe")
        try:
            ps = (
                "Get-CimInstance Win32_VideoController | ForEach-Object { "
                "\"{0},{1}\" -f $_.Name,$_.AdapterRAM }"
            )
            r = subprocess.run(
                [ps_exe, "-NoProfile", "-Command", ps],
                capture_output=True, text=True, timeout=15,
            )
            if r.returncode == 0:
                for line in r.stdout.splitlines():
                    if "," in line:
                        name, ram_s = line.rsplit(",", 1)
                        name, ram_s = name.strip(), ram_s.strip()
                        try:
                            ram = (int(ram_s) / (1024 ** 3)
                                   if ram_s.lstrip("-").isdigit() else 0.0)
                        except ValueError:
                            ram = 0.0
                        if name:
                            wmi_gpus.append((name, ram))
        except Exception:
            pass
    registry_vram = _windows_registry_vram()
    for name, vram in wmi_gpus:
        low = name.lower()
        if "nvidia" in low:
            # nvidia-smi is authoritative; a WMI-only NVIDIA entry means
            # the driver (and therefore CUDA) is not usable.
            continue
        if "amd" in low or "radeon" in low:
            vendor = "AMD"
        elif "intel" in low:
            vendor = "Intel"
        else:
            continue
        real = _registry_vram_for(name, registry_vram)
        if real is not None:
            vram = real
        elif vram >= 3.9:
            # 0xffffffff sentinel: AdapterRAM caps at 4 GB.
            vram = 4.0
        # Intel iGPUs share system RAM. The names moved from HD/UHD/Iris
        # to "Intel(R) Graphics" and "Intel(R) Arc(TM) Graphics" (Meteor
        # Lake and newer); the discrete Arc names always carry a model
        # number (A770, B580), so the bare phrase is the iGPU.
        is_intel_igpu = vendor == "Intel" and any(
            k in low for k in (
                "uhd", "hd graphics", "iris",
                "arc(tm) graphics", "intel(r) graphics",
            )
        )
        shared = is_intel_igpu
        use = not shared and vram >= 4
        reason = (
            "shared RAM (iGPU)" if shared
            else (f"{vram:.1f} GB VRAM" if vram < 4 else "discrete GPU")
        )
        out.append(GPUProfile(
            vendor=vendor, name=name,
            vram_gb=vram, driver=None,
            vulkan_score=1.0, shared_ram=shared,
            use_for_llm=use, reason=reason,
        ))
    return out


def _pci_device_name(vendor: str, device: str) -> str | None:
    """Look up a PCI device name from /usr/share/hwdata or the kernel's
    modalias. Returns None when neither works."""
    p = Path(f"/sys/bus/pci/devices/{vendor}:{device}/modalias")
    if p.exists():
        # modalias looks like "pci:v000010DEd00002684sv..."
        return None
    hw = Path("/usr/share/hwdata/pci.ids")
    if not hw.exists():
        return None
    vendor_l = vendor.lstrip("0").lower()
    device_l = device.lstrip("0").lower()
    text = hw.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    in_vendor = False
    for line in lines:
        if line.startswith(vendor_l):
            in_vendor = True
            continue
        if in_vendor:
            if not line.strip():
                break
            if line.startswith("\t"):
                stripped = line.lstrip("\t").strip()
                if stripped.startswith(device_l + " "):
                    return stripped.split(" ", 1)[1]
    return None


def _estimate_intel_vram_gb(device_id: str) -> float:
    """Conservative shared-RAM budget for Intel iGPUs (no dedicated VRAM).
    Reports a small number — the OS will steal system RAM; this is
    just a placeholder for the LLM matmul workload estimate."""
    return 0.5


def _amd_rocm_vram_gb() -> float:
    """Query VRAM in GB from ``rocm-smi --showmeminfo vram --csv``.

    Returns 0.0 on any failure (no rocm-smi, parse error, GPU with
    no VRAM reported). The caller is expected to keep ``use_for_llm=
    True`` for true ROCm devices — a 0 return only means "we couldn't
    measure it", not "the GPU is UMA".
    """
    try:
        r = subprocess.run(
            ["rocm-smi", "--showmeminfo", "vram", "--csv"],
            capture_output=True, text=True, timeout=5,
        )
    except Exception:
        return 0.0
    if r.returncode != 0:
        return 0.0
    lines = r.stdout.splitlines()
    # Real rocm-smi emits a CSV header row ("device,VRAM Total Memory
    # (B),VRAM Total Used Memory (B)") then one data row per card
    # ("card0,536870912,..."). The number is on the data row and the label
    # on the header, so a "label and number on the same line" scan never
    # matches it and silently reports 0 GB — which demotes a usable GPU to
    # a CPU build. Locate the total-memory column from the header first.
    if lines:
        first = [c.strip() for c in lines[0].split(",")]
        col = next(
            (i for i, c in enumerate(first)
             if "vram" in c.lower() and "total" in c.lower()
             and "used" not in c.lower()),
            None,
        )
        if col is not None and not first[col].isdigit():
            for row in lines[1:]:
                cells = row.split(",")
                if len(cells) > col and cells[col].strip().isdigit():
                    return int(cells[col].strip()) / 1024**3
    # Older/alternate builds put the label and value on one line, comma-
    # or colon-separated ("GPU[0], VRAM Total Memory (B): 8589934592").
    for line in lines:
        if "VRAM" not in line or "Total" not in line:
            continue
        for tok in line.replace(":", ",").split(","):
            tok = tok.strip()
            if tok.isdigit():
                return int(tok) / 1024**3
    return 0.0


def _pci_vram_gb(card_dev_path: Path) -> float:
    """Read a DRM card's dedicated VRAM from sysfs in bytes, return GB.

    Discrete GPUs report a non-zero ``mem_info_vram_total``; UMA GPUs
    (AMD APUs, Intel iGPUs, Strix Halo) report 0. Returns 0.0 when
    the file is missing or unreadable.
    """
    f = card_dev_path / "mem_info_vram_total"
    if not f.exists():
        return 0.0
    try:
        return int(f.read_text(encoding="utf-8").strip()) / 1024**3
    except (OSError, ValueError):
        return 0.0


# ── Profile lifecycle ─────────────────────────────────────────────


@dataclass
class BackendScore:
    """One entry in the recommended-backends table. Populated by
    ``toki doctor --profile --bench`` (micro-benchmark), empty when
    the user hasn't run a bench yet. The installer falls back to
    heuristics when this dict is empty."""
    name: str           # "cpu_p_cores_avx_vnni", "vulkan_intel_icd"
    prompt_ms: float
    decode_tps: float
    threads: int
    simd: str | None


@dataclass
class HardwareProfile:
    schema_version: int
    profiled_at: str         # ISO 8601
    os: str
    cpu: CPUProfile
    gpus: list[GPUProfile]
    ram_gb: float
    benchmarks: dict[str, BackendScore]
    recommended: dict = field(default_factory=dict)

    def age_seconds(self) -> float:
        try:
            t = time.mktime(time.strptime(self.profiled_at, "%Y-%m-%dT%H:%M:%SZ"))
        except ValueError:
            return float("inf")
        return time.time() - t

    def is_fresh(self) -> bool:
        return self.age_seconds() < PROFILE_TTL_SECONDS

    def backend_for(self, model_size_class: str) -> str:
        """Pick the recommended backend for this profile."""
        if self.recommended.get("backend"):
            return self.recommended["backend"]
        return _pick_backend(self.cpu, self.gpus, self.os)["backend"]


def profile_box(force: bool = False) -> HardwareProfile:
    """Build a HardwareProfile from the actual machine.

    If a cached profile exists in ``~/.config/tokirecur/hardware.json``
    and is younger than ``PROFILE_TTL_SECONDS``, return it. Otherwise
    re-profile and persist.
    """
    cached = load_profile() if not force else None
    live_gpus: list | None = None
    if cached is not None and cached.ram_gb <= 0:
        # A profile with no RAM in it is a bad reading, not a fact: it
        # sizes every KV and thread decision to nothing. Re-profile.
        logger.info("hardware profile has no RAM recorded — re-profiling")
        cached = None
    if cached is not None and cached.is_fresh() \
            and cached.schema_version == PROFILE_VERSION:
        live_gpus = enumerate_gpus()
        if _same_gpu_set(live_gpus, cached.gpus):
            return cached
        logger.info("hardware profile gpus changed %r -> %r — re-profiling",
                    [g.name for g in cached.gpus], [g.name for g in live_gpus])

    cpu = cpu_topology()
    gpus = live_gpus if live_gpus is not None else enumerate_gpus()
    ram_gb = _available_gb()
    profile = HardwareProfile(
        schema_version=PROFILE_VERSION,
        profiled_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        os=_os_name(),
        cpu=cpu,
        gpus=gpus,
        ram_gb=ram_gb,
        benchmarks={},
        recommended=_recommend_defaults(cpu, gpus),
    )
    save_profile(profile)
    return profile


def _os_name() -> str:
    if sys.platform.startswith("linux"):
        return "linux"
    if sys.platform == "darwin":
        return "darwin"
    if sys.platform.startswith("win"):
        return "windows"
    return "unknown"


# Vendor → backend per OS. The picker walks eligible GPUs in
# preference order (discrete first) and consults this table.
_BACKEND_TABLE: dict[str, dict[str, str]] = {
    "NVIDIA": {"linux": "cuda", "windows": "cuda", "darwin": "metal"},
    "AMD": {"linux": "rocm", "windows": "vulkan", "darwin": "metal"},
    # llama.cpp ships a self-contained Windows SYCL build; it is the
    # vendor-native path for discrete Arc. Intel iGPUs are filtered out
    # by _gpu_eligible before this table is consulted, so they still
    # get the CPU build.
    "Intel": {"linux": "vulkan", "windows": "sycl", "darwin": "metal"},
    # macOS ships one universal Metal build. There is no CUDA, ROCm or
    # Vulkan release asset for macOS, so every Mac GPU (Apple, AMD,
    # Intel, and legacy NVIDIA) uses Metal.
    "Apple": {"darwin": "metal", "linux": "vulkan", "windows": "vulkan"},
}


def _gpu_reason(vendor: str, vram: float, shared: bool,
                uma_carve: bool = False,
                carve: float | None = None) -> str:
    """Why this GPU is (or is not) used for LLM offload, in one line.

    The line has to be true: an Intel iGPU with no dedicated VRAM used
    to be described as a "discrete GPU", because the VRAM clause was
    skipped when the number was zero. That is how a laptop with a
    working Vulkan build ended up being told it had a CPU-only GPU.
    """
    if vendor == "Intel" and vram == 0.0:
        # No dedicated VRAM means an integrated part, whatever the
        # device id says.
        shared = True
    reason_bits = []
    if uma_carve:
        reserved = vram if carve is None else carve
        reason_bits.append(
            f"AMD iGPU carve ({reserved:.1f} GB reserved) — unified memory"
        )
    elif shared:
        reason_bits.append(
            "integrated GPU — shared system RAM"
            if vendor == "Intel" else "shared system RAM"
        )
    if vram and vram < 4 and not uma_carve and not (vendor == "Intel" and shared):
        reason_bits.append(f"only {vram:.1f} GB VRAM")
    if vendor == "Intel" and shared:
        reason_bits.append("Intel iGPU — CPU is faster for LLM matmul")
    elif vendor == "Intel" and vram and vram < 4:
        reason_bits.append(f"Intel discrete with only {vram:.1f} GB VRAM")
    if not reason_bits:
        return "integrated GPU — shared system RAM" if shared else "discrete GPU"
    return "; ".join(reason_bits)


def _gpu_eligible(gpu: GPUProfile) -> bool:
    """Is this GPU worth using for LLM offload?

    - NVIDIA/Apple: any use_for_llm GPU with >= 4 GB VRAM. Apple's
      unified memory is shared by design but Metal handles it fine.
    - AMD: same — UMA parts (Strix Halo, APUs) are genuinely fast
      for LLM matmul; shared_ram is NOT a disqualifier.
    - Intel: only discrete Arc (shared iGPU is slower than the CPU).
    """
    if not gpu.use_for_llm or gpu.vram_gb < 4:
        return False
    if gpu.vendor == "Intel":
        return not gpu.shared_ram
    return True


def usable_gpus(gpus: list[GPUProfile]) -> list[GPUProfile]:
    """Eligible GPUs, discrete first, then most VRAM, then lowest index."""
    eligible = [g for g in gpus if _gpu_eligible(g)]
    eligible.sort(key=lambda g: (
        g.shared_ram, -g.vram_gb,
        g.index if g.index is not None else 1 << 30,
    ))
    return eligible


def total_vram_gb(gpus: list[GPUProfile]) -> float:
    """Combined usable VRAM for a GPU pool (GiB).

    Shared-memory GPUs (Apple/AMD UMA/iGPU) draw from the same pool as
    the CPU, so they are only used when there is no discrete GPU to sum.
    """
    eligible = usable_gpus(gpus)
    discrete = [g for g in eligible if not g.shared_ram]
    pool = discrete or eligible
    return sum(g.vram_gb for g in pool)


def _same_gpu_set(a: list[GPUProfile], b: list[GPUProfile]) -> bool:
    """Stable GPU identity for the profile cache.

    Free VRAM changes as models start and stop; treating it as a cache
    miss would re-profile and rewrite hardware.json on every command.
    """
    def ident(gpus: list[GPUProfile]) -> list[tuple]:
        return [
            (g.vendor, g.name, round(g.vram_gb, 3), g.driver, g.index, g.uuid,
             g.compute_capability, g.pci_bus, g.shared_ram, g.use_for_llm,
             g.reason, g.nvlink, g.topology)
            for g in gpus
        ]
    return ident(a) == ident(b)


def _pick_backend(cpu: CPUProfile, gpus: list[GPUProfile],
                  os_name: str) -> dict:
    """Choose backend + ngl + threads from the profile.

    Table-driven: _BACKEND_TABLE maps vendor → per-OS backend.
    Preference order for multi-GPU boxes: discrete before UMA, then
    most VRAM first. Falls back to CPU when no GPU is eligible.
    """
    eligible = [g for g in gpus if _gpu_eligible(g)]
    eligible.sort(key=lambda g: (g.shared_ram, -g.vram_gb))
    for gpu in eligible:
        backend = _BACKEND_TABLE.get(gpu.vendor, {}).get(os_name, "vulkan")
        return {"backend": backend, "ngl": 99,
                "threads": cpu.physical_cores}

    # No usable GPU. CPU it is. Drop the slowest tier on
    # hybrid chips so the LPE cores don't gate ggml's matmul sync —
    # every other core passes the freq filter, so a non-hybrid box
    # keeps all its cores. We used to cap threads at the P-core
    # cluster size and pin matmul to it with taskset; on a Core
    # Ultra 155U (2P+8E) that left the 8 E-cores idle and dropped a
    # 9B to ~1 TPS. The freq-tier filter keeps E-cores, drops LPE,
    # and leaves non-hybrid boxes untouched.
    threads = effective_cpu_threads(cpu)
    return {
        "backend": "cpu",
        "ngl": 0,
        "threads": threads,
        "build_hint": "ubuntu-x64.tar.gz (CPU)",
    }


def _recommend_defaults(cpu: CPUProfile, gpus: list[GPUProfile]) -> dict:
    """Heuristic recommendation when no bench data exists yet.

    The rule set is intentionally conservative — preferring CPU over a
    marginal GPU — because the bench data, when present, overrides it.
    Wrong-in-the-wrong-direction means the user pays a few percent of
    CPU throughput, not their whole session.
    """
    return _pick_backend(cpu, gpus, _os_name())


# ── Persistence ───────────────────────────────────────────────────


def profile_path() -> Path:
    """Where the cached profile lives. ``~/.config/tokirecur/`` is the
    XDG default and matches the rest of the project."""
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("APPDATA", str(Path.home())))
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config")))
    return base / "tokirecur" / "hardware.json"


def load_profile() -> HardwareProfile | None:
    p = profile_path()
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    return _from_dict(data)


def save_profile(profile: HardwareProfile) -> None:
    p = profile_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(_to_dict(profile), indent=2), encoding="utf-8")


def _to_dict(profile: HardwareProfile) -> dict:
    d = asdict(profile)
    d["schema_version"] = profile.schema_version
    return d


def _from_dict(data: dict) -> HardwareProfile:
    """Tolerant deserialisation.

    Missing keys take safe defaults; unknown keys are ignored. The
    schema version is read but NOT enforced here — callers decide
    whether a cached profile is fresh enough (``profile_box``
    re-profiles when ``schema_version != PROFILE_VERSION``, which
    is the v2 → v3 migration path: the next load re-profiles and
    re-saves, so the freq-tier data ``core_max_freqs_mhz`` (new in
    v3) is never silently lost from a cached v2 file).
    """
    cpu = data.get("cpu", {})
    cpu_p = CPUProfile(
        vendor=cpu.get("vendor", "unknown"),
        name=cpu.get("name", "unknown"),
        family=cpu.get("family", 0),
        model=cpu.get("model", 0),
        physical_cores=cpu.get("physical_cores", 1),
        logical_cores=cpu.get("logical_cores", 1),
        p_core_ids=cpu.get("p_core_ids", []),
        e_core_ids=cpu.get("e_core_ids", []),
        max_boost_mhz=cpu.get("max_boost_mhz", 0.0),
        core_max_freqs_mhz=cpu.get("core_max_freqs_mhz", []),
        simd=cpu.get("simd", []),
    )
    gpus = []
    for g in data.get("gpus") or []:
        if not isinstance(g, dict):
            continue
        gpus.append(GPUProfile(
            vendor=g.get("vendor", "unknown"),
            name=g.get("name", "unknown"),
            vram_gb=g.get("vram_gb", 0.0),
            driver=g.get("driver"),
            vulkan_score=g.get("vulkan_score", 0.0),
            shared_ram=g.get("shared_ram", False),
            use_for_llm=g.get("use_for_llm", True),
            reason=g.get("reason", ""),
            index=g.get("index"),
            uuid=g.get("uuid"),
            vram_free_gb=g.get("vram_free_gb"),
            compute_capability=g.get("compute_capability"),
            pci_bus=g.get("pci_bus"),
            nvlink=g.get("nvlink"),
            topology=g.get("topology"),
        ))
    benches = {}
    for k, v in (data.get("benchmarks") or {}).items():
        if not isinstance(v, dict):
            continue
        benches[k] = BackendScore(
            name=v.get("name", k),
            prompt_ms=v.get("prompt_ms", 0.0),
            decode_tps=v.get("decode_tps", 0.0),
            threads=v.get("threads", 0),
            simd=v.get("simd"),
        )
    return HardwareProfile(
        schema_version=data.get("schema_version", PROFILE_VERSION),
        profiled_at=data.get("profiled_at", ""),
        os=data.get("os", _os_name()),
        cpu=cpu_p,
        gpus=gpus,
        ram_gb=data.get("ram_gb", 0.0),
        benchmarks=benches,
        recommended=data.get("recommended", {}),
    )


def _ram_from_meminfo(text: str) -> float:
    """Free RAM in GB, from the text of ``/proc/meminfo``.

    ``MemAvailable`` is the honest number, but some kernels report it
    as zero (or omit it) under a cgroup limit. A zero would size every
    KV and thread decision to nothing, so fall back to half the total.
    """
    total = available = 0.0
    for line in text.splitlines():
        try:
            # /proc/meminfo reports kibibytes: 1024 * 1024 kB in a GB.
            # Dividing by 1024**3 (as this did) made every number a
            # thousand times too small, so an 8 GB box reported 0.008 GB
            # and the profile printed "ram=0GB".
            if line.startswith("MemTotal:"):
                total = int(line.split()[1]) / 1048576.0
            elif line.startswith("MemAvailable:"):
                available = int(line.split()[1]) / 1048576.0
        except (ValueError, IndexError):
            continue
    if available > 0:
        return available
    if total > 0:
        return total * 0.5
    return 0.0


def _available_gb() -> float:
    """Best-effort free RAM. Used to size thread count and KV cache
    decisions. Falls back to 16 GB (a common midrange desktop) when
    the platform doesn't expose it cleanly.

    A zero reading is never returned: some kernels report
    ``MemAvailable: 0`` (or omit it) under a cgroup limit, and a
    profile with 0 GB of RAM sizes every KV decision to nothing.
    """
    if sys.platform == "darwin":
        try:
            r = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True, text=True, timeout=2,
            ).stdout.strip()
            if r.isdigit():
                return int(r) / 1024**3
        except Exception:
            pass
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/meminfo", encoding="utf-8", errors="replace") as f:
                return _ram_from_meminfo(f.read())
        except (OSError, ValueError, IndexError):
            pass
    if sys.platform.startswith("win"):
        try:
            import ctypes
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return stat.ullAvailPhys / 1024**3
        except Exception:
            pass
    return 16.0


# ── Inspect llama-server binary for SIMD backends ──────────────────


def llama_simd_backends(binary_dir: Path) -> list[str]:
    """List the CPU-specific libggml-cpu-*.so libraries shipped alongside
    ``llama-server``. Their filenames encode the CPU family they
    optimise for (alderlake, cascadelake, icelake, …). Returns an
    empty list when no per-family library is found (generic CPU build).

    Used by install-llama to warn when the chosen binary lacks an
    optimised path for the detected CPU family.
    """
    out: list[str] = []
    if not binary_dir.exists():
        return out
    pat = re.compile(r"libggml-cpu-([a-z0-9_]+)\.so(\.\d+)?$", re.I)
    for f in binary_dir.iterdir():
        m = pat.match(f.name)
        if m:
            out.append(m.group(1))
    # Windows uses the same naming with .dll.
    pat_dll = re.compile(r"libggml-cpu-([a-z0-9_]+)\.dll$", re.I)
    for f in binary_dir.iterdir():
        m = pat_dll.match(f.name)
        if m and m.group(1) not in out:
            out.append(m.group(1))
    return sorted(set(out))


def has_simd_for(profile: HardwareProfile) -> bool:
    """Return True when the profile's CPU has a SIMD extension that
    any recent llama.cpp release will use. AVX2 is the floor — every
    x86_64 build since 2017 supports it. AVX-VNNI is the meaningful
    speedup on Meteor Lake/Raptor Lake."""
    return any(s in profile.cpu.simd for s in ("avx2", "avx_vnni", "amx_tile",
                                             "avx512f", "neon_hpfp", "neon"))
