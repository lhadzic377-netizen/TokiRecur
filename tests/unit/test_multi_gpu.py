"""Multi-GPU CUDA detection, placement planning and observability tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tokirecur import cli, ctl, diagnose, hardware


@pytest.fixture(autouse=True)
def _clean_gpu_env(monkeypatch):
    for name in (
        "TOKI_CUDA_DEVICES", "TOKI_SPLIT_MODE", "TOKI_TENSOR_SPLIT",
        "TOKI_MAIN_GPU", "TOKI_NGL", "CUDA_VISIBLE_DEVICES",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def iso_env(tmp_path, monkeypatch):
    monkeypatch.setattr(ctl, "STATE_ROOT", tmp_path)
    monkeypatch.setattr(ctl, "DEFAULT_REGISTRY", tmp_path / "models.yaml")
    monkeypatch.setattr(ctl, "ACTIVE_MARKER", tmp_path / "active")
    return tmp_path


def _l4(index: int, vram_gb: float = 22.5, free_gb: float | None = 22.0,
        uuid: str | None = None) -> hardware.GPUProfile:
    return hardware.GPUProfile(
        vendor="NVIDIA", name="NVIDIA L4", vram_gb=vram_gb, driver="595.112.07",
        vulkan_score=1.0, shared_ram=False, use_for_llm=True,
        reason="discrete GPU", index=index,
        uuid=uuid or f"GPU-{index:04d}", vram_free_gb=free_gb,
        compute_capability="8.9", pci_bus=None, nvlink=False,
        topology="unknown (nvidia-smi topo unavailable)",
    )


def _slots() -> list[ctl.GpuSlot]:
    return [
        ctl.GpuSlot("CUDA0", "NVIDIA L4", 22.5, 22.0, index=0, uuid="GPU-0"),
        ctl.GpuSlot("CUDA1", "NVIDIA L4", 22.5, 22.0, index=1, uuid="GPU-1"),
    ]


def _spec(tmp_path: Path, **overrides) -> ctl.ModelSpec:
    gguf = tmp_path / "model.gguf"
    if not gguf.exists():
        gguf.write_bytes(b"x")
    raw = {
        "name": "m", "label": "m", "gguf": str(gguf),
        "llama_port": 18088, "daemon_port": 18787,
        "ctx_size": 4096, "parallel": 2, "kv": "f16",
        "max_tokens": 4096, "model_id": "m",
    }
    raw.update(overrides)
    return ctl._build_spec(raw)


def _plan(monkeypatch, weight_gb: float, cache_bytes: float = 1e9,
          slots: list[ctl.GpuSlot] | None = None) -> ctl.GpuPlan:
    # CUDA placement is a Linux/Windows feature; the tests simulate a
    # Linux host so they behave the same when run on macOS.
    monkeypatch.setattr(ctl.sys, "platform", "linux")
    monkeypatch.setattr(ctl, "_current_cuda_slots", lambda: list(slots or _slots()))
    monkeypatch.setattr(ctl, "_model_weight_gb", lambda spec: weight_gb)
    monkeypatch.setattr(ctl, "_cache_memory_bytes", lambda *a, **k: cache_bytes)
    return None


# ── hardware profile ────────────────────────────────────────────────


def test_parse_nvidia_smi_extended_and_legacy_rows():
    text = (
        "0, NVIDIA L4, GPU-aaa, 23034, 22566, 595.112.07, 8.9, [N/A]\n"
        "1, NVIDIA L4, GPU-bbb, 23034, 21000, 595.112.07, 8.9, 00000000:00:04.0\n"
    )
    rows = hardware._parse_nvidia_smi_rows(text)
    assert len(rows) == 2
    assert [g.index for g in rows] == [0, 1]
    assert rows[0].uuid == "GPU-aaa"
    assert rows[0].vram_gb == pytest.approx(23034 / 1024)
    assert rows[0].vram_free_gb == pytest.approx(22566 / 1024)
    assert rows[0].compute_capability == "8.9"
    assert rows[0].pci_bus is None
    assert rows[1].pci_bus == "00000000:00:04.0"
    assert rows[0].use_for_llm is True

    legacy = hardware._parse_nvidia_smi_rows("NVIDIA RTX 4090, 12282, 555.42\n")
    assert len(legacy) == 1
    assert legacy[0].vram_gb == pytest.approx(12282 / 1024)
    assert legacy[0].driver == "555.42"
    assert legacy[0].uuid is None


def test_enumerate_nvidia_two_l4s_with_unknown_topology(monkeypatch):
    monkeypatch.setattr(hardware.sys, "platform", "linux")
    monkeypatch.setattr(hardware.shutil, "which",
                        lambda name: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None)
    monkeypatch.setattr(hardware, "_scan_pci_gpus", lambda root, already: [])
    calls: list[list[str]] = []

    def fake_raw(args, timeout=5.0):
        calls.append(list(args))
        if args and args[0].startswith("--query-gpu=index"):
            return True, (
                "0, NVIDIA L4, GPU-aaa, 23034, 22566, 595.112.07, 8.9, [N/A]\n"
                "1, NVIDIA L4, GPU-bbb, 23034, 22566, 595.112.07, 8.9, [N/A]\n"
            )
        if args[:1] == ["nvlink"]:
            return True, (
                "GPU 0: NVIDIA L4 (UUID: GPU-aaa)\n"
                "Device does not have or support Nvlink\n"
                "GPU 1: NVIDIA L4 (UUID: GPU-bbb)\n"
                "Device does not have or support Nvlink\n"
            )
        if args[:1] == ["topo"]:
            return False, "Failed to run topology matrix"
        return False, ""

    monkeypatch.setattr(hardware, "_nvidia_smi_raw", fake_raw)
    gpus = hardware._enumerate_gpus_linux()
    assert len(gpus) == 2
    assert [g.index for g in gpus] == [0, 1]
    assert [g.uuid for g in gpus] == ["GPU-aaa", "GPU-bbb"]
    assert all(g.nvlink is False for g in gpus)
    assert all("unknown" in (g.topology or "") for g in gpus)
    assert hardware.total_vram_gb(gpus) == pytest.approx(2 * 23034 / 1024)


def test_profile_cache_ignores_free_vram_drift():
    a = [_l4(0, free_gb=22.0), _l4(1, free_gb=22.0)]
    b = [_l4(0, free_gb=18.0), _l4(1, free_gb=21.0)]
    assert hardware._same_gpu_set(a, b)
    c = [_l4(0), _l4(1, uuid="GPU-other")]
    assert not hardware._same_gpu_set(a, c)


def test_gpu_profile_roundtrips_new_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(hardware, "profile_path", lambda: tmp_path / "hw.json")
    prof = hardware.HardwareProfile(
        schema_version=hardware.PROFILE_VERSION,
        profiled_at="2026-12-25T00:00:00Z", os="linux",
        cpu=hardware.CPUProfile(
            vendor="GenuineIntel", name="unknown", family=6, model=85,
            physical_cores=22, logical_cores=22,
            p_core_ids=list(range(22)), e_core_ids=[], max_boost_mhz=0.0,
            simd=["avx2"],
        ),
        gpus=[_l4(0), _l4(1)], ram_gb=72.0, benchmarks={},
        recommended={"backend": "cuda", "ngl": 99, "threads": 22},
    )
    hardware.save_profile(prof)
    loaded = hardware.load_profile()
    assert loaded is not None
    assert [g.uuid for g in loaded.gpus] == ["GPU-0000", "GPU-0001"]
    assert loaded.gpus[0].compute_capability == "8.9"
    assert loaded.gpus[0].vram_free_gb == 22.0
    assert loaded.gpus[0].topology == "unknown (nvidia-smi topo unavailable)"


def test_total_vram_ignores_shared_gpu_when_discrete_exists():
    shared = hardware.GPUProfile(
        vendor="AMD", name="Radeon 8060S", vram_gb=125.0, driver=None,
        vulkan_score=0.9, shared_ram=True, use_for_llm=True, reason="UMA",
    )
    discrete = _l4(0)
    assert hardware.total_vram_gb([shared, discrete]) == discrete.vram_gb
    assert hardware.total_vram_gb([shared]) == 125.0


# ── diagnose / CLI reporting ─────────────────────────────────────────


def test_gpu_hardware_reports_both_l4s(monkeypatch):
    monkeypatch.setattr(diagnose.sys, "platform", "linux")
    monkeypatch.setattr(diagnose.shutil, "which", lambda cmd: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(
        diagnose, "_run",
        lambda argv, timeout=5.0: (
            "0, NVIDIA L4, GPU-aaa, 23034 MiB, 22566 MiB, 595.112.07, 8.9\n"
            "1, NVIDIA L4, GPU-bbb, 23034 MiB, 22000 MiB, 595.112.07, 8.9\n"
        ),
    )
    hw = diagnose.gpu_hardware()
    assert hw["backend"] == "CUDA"
    assert hw["name"] == "NVIDIA L4"
    assert hw["vram"] == "23034 MiB"
    assert hw["driver"] == "595.112.07"
    assert hw["count"] == 2
    assert hw["vram_total"] == "46068 MiB"
    assert hw["vram_total_gb"] == pytest.approx(44.99, abs=0.01)
    assert [g["uuid"] for g in hw["gpus"]] == ["GPU-aaa", "GPU-bbb"]
    assert hw["gpus"][1]["vram_free"] == "22000 MiB"


def test_doctor_lists_every_gpu_and_unknown_topology(monkeypatch):
    monkeypatch.setattr(diagnose, "gpu_hardware", lambda: {
        "backend": "CUDA", "name": "NVIDIA L4", "vram": "23034 MiB",
        "driver": "595.112.07", "count": 2, "vram_total": "46068 MiB",
        "gpus": [
            {"index": 0, "name": "NVIDIA L4", "vram": "23034 MiB",
             "vram_free": "22566 MiB", "compute_capability": "8.9",
             "nvlink": False, "topology": "unknown (nvidia-smi topo unavailable)"},
            {"index": 1, "name": "NVIDIA L4", "vram": "23034 MiB",
             "vram_free": "22566 MiB", "compute_capability": "8.9",
             "nvlink": False, "topology": "unknown (nvidia-smi topo unavailable)"},
        ],
    })
    monkeypatch.setattr(diagnose, "driver_version", lambda: (595, 112))
    monkeypatch.setattr(diagnose, "installed_build",
                        lambda: {"state_bin": "", "registry": []})
    monkeypatch.setattr(diagnose, "_active_spec", lambda: None)
    monkeypatch.setattr(diagnose.sys, "platform", "linux")
    out = diagnose.run()
    assert "gpu: CUDA · 2 × NVIDIA L4 · 46068 MiB total · driver 595.112.07" in out
    assert "gpu 0: CUDA0 · NVIDIA L4 · 23034 MiB (22566 MiB free)" in out
    assert "gpu 1: CUDA1 · NVIDIA L4 · 23034 MiB (22566 MiB free)" in out
    assert "gpu topology: unknown (nvidia-smi topo unavailable)" in out


def test_probe_gpu_device_prints_every_device(monkeypatch, capsys):
    monkeypatch.setattr(
        "tokirecur.cli.subprocess.run",
        lambda argv, **kw: type("R", (), {
            "returncode": 0,
            "stdout": (
                "  CUDA0: NVIDIA L4 (22565 MiB, 22371 MiB free)\n"
                "  CUDA1: NVIDIA L4 (22565 MiB, 22371 MiB free)\n"
            ),
            "stderr": "",
        })(),
    )
    device = cli._probe_gpu_device(
        Path("/tmp/llama-server"), r"\bCUDA\d+\b", "CUDA", "hint",
    )
    out = capsys.readouterr().out
    assert "verify: CUDA0: NVIDIA L4" in out
    assert "verify: CUDA1: NVIDIA L4" in out
    assert "CUDA0" in device


def test_hardware_command_reports_all_gpus(tmp_path, monkeypatch):
    from click.testing import CliRunner

    profile = hardware.HardwareProfile(
        schema_version=hardware.PROFILE_VERSION, profiled_at="2026-12-25T00:00:00Z",
        os="linux", cpu=hardware.CPUProfile(
            vendor="GenuineIntel", name="unknown", family=6, model=85,
            physical_cores=22, logical_cores=22, p_core_ids=[], e_core_ids=[],
            max_boost_mhz=0.0, simd=["avx2"],
        ), gpus=[_l4(0), _l4(1)], ram_gb=72.0, benchmarks={},
        recommended={"backend": "cuda", "ngl": 99, "threads": 22},
    )
    monkeypatch.setattr(hardware, "profile_box", lambda force=False: profile)
    monkeypatch.setattr(hardware, "_total_ram_gb", lambda: 72.0)
    monkeypatch.setattr(ctl, "_available_gb", lambda: 71.0)
    monkeypatch.setattr(ctl, "load_registry", lambda: [])
    result = CliRunner().invoke(cli.cli, ["hardware"])
    assert result.exit_code == 0, result.output
    assert "GPU 0 (CUDA0): NVIDIA L4" in result.output
    assert "GPU 1 (CUDA1): NVIDIA L4" in result.output
    assert "GPU pool: 2 usable GPUs" in result.output
    assert "45.0 GB total VRAM" in result.output

    result = CliRunner().invoke(cli.cli, ["hardware", "--json"])
    assert result.exit_code == 0, result.output
    doc = json.loads(result.output)
    assert doc["gpu_count"] == 2
    assert len(doc["gpus"]) == 2
    assert doc["vram_total_gb"] == pytest.approx(45.0)
    assert doc["gpus"][1]["uuid"] == "GPU-0001"
    assert doc["gpu"]["name"] == "NVIDIA L4"


# ── placement planner ────────────────────────────────────────────────


def _planner(monkeypatch, tmp_path, weight_gb, cache_bytes=1e9,
             slots=None, **spec_kw):
    _plan(monkeypatch, weight_gb, cache_bytes, slots)
    return ctl.plan_gpu_placement(_spec(tmp_path, **spec_kw), enabled=True)


def test_auto_plan_single_gpu_when_model_fits(tmp_path, monkeypatch):
    plan = _planner(monkeypatch, tmp_path, 10.0)
    assert plan.mode == "single"
    assert plan.devices == ("CUDA0",)
    assert plan.split_mode == ""
    assert plan.fits


def test_auto_plan_splits_when_model_exceeds_one_card(tmp_path, monkeypatch):
    plan = _planner(monkeypatch, tmp_path, 30.0)
    assert plan.mode == "split"
    assert plan.devices == ("CUDA0", "CUDA1")
    assert plan.split_mode == "layer"
    assert plan.tensor_split == pytest.approx((0.5, 0.5))


def test_auto_plan_split_follows_vram_proportions(tmp_path, monkeypatch):
    slots = [
        ctl.GpuSlot("CUDA0", "A", 30.0, 30.0, index=0),
        ctl.GpuSlot("CUDA1", "B", 10.0, 10.0, index=1),
    ]
    plan = _planner(monkeypatch, tmp_path, 30.0, slots=slots)
    assert plan.mode == "split"
    assert plan.tensor_split == pytest.approx((0.75, 0.25))


def test_auto_plan_reports_unfit_pool(tmp_path, monkeypatch):
    plan = _planner(monkeypatch, tmp_path, 50.0)
    assert plan.mode == "unfit"
    assert "usable VRAM" in plan.reason
    assert plan.devices == ("CUDA0", "CUDA1")


def test_explicit_device_selection_wins(tmp_path, monkeypatch):
    plan = _planner(monkeypatch, tmp_path, 10.0, devices="CUDA1")
    assert plan.mode == "single"
    assert plan.devices == ("CUDA1",)
    assert plan.explicit


def test_explicit_row_split_and_tensor_split(tmp_path, monkeypatch):
    plan = _planner(
        monkeypatch, tmp_path, 30.0, devices=["CUDA0", "CUDA1"],
        split_mode="ROW", tensor_split="0.3, 0.7", main_gpu="1",
    )
    assert plan.mode == "split"
    assert plan.split_mode == "row"
    assert plan.tensor_split == pytest.approx((0.3, 0.7))
    assert plan.main_gpu == 1


def test_env_overrides_device_split_and_main(tmp_path, monkeypatch):
    monkeypatch.setenv("TOKI_CUDA_DEVICES", "1")
    plan = _planner(monkeypatch, tmp_path, 10.0)
    assert plan.devices == ("CUDA1",)
    monkeypatch.setenv("TOKI_CUDA_DEVICES", "CUDA0,CUDA1")
    monkeypatch.setenv("TOKI_SPLIT_MODE", "row")
    monkeypatch.setenv("TOKI_TENSOR_SPLIT", "2,1")
    monkeypatch.setenv("TOKI_MAIN_GPU", "0")
    plan = _planner(monkeypatch, tmp_path, 30.0)
    assert plan.mode == "split"
    assert plan.split_mode == "row"
    assert plan.tensor_split == pytest.approx((2.0, 1.0))
    assert plan.main_gpu == 0


def test_visible_devices_remap_from_profile(monkeypatch):
    monkeypatch.setattr(ctl.sys, "platform", "linux")
    monkeypatch.setattr(hardware, "load_profile", lambda: type("P", (), {
        "gpus": [_l4(0), _l4(1)],
    })())
    assert [s.name for s in ctl._current_cuda_slots()] == ["CUDA0", "CUDA1"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    slots = ctl._current_cuda_slots()
    assert [(s.name, s.index) for s in slots] == [("CUDA0", 1)]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert ctl._current_cuda_slots() == []
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert ctl._current_cuda_slots() == []


def test_build_spec_normalizes_placement_fields(tmp_path):
    spec = _spec(
        tmp_path, devices="0, CUDA1", split_mode=" ROW ",
        tensor_split="0.5, 0.5", main_gpu="1",
    )
    assert spec.devices == ["0", "CUDA1"]
    assert spec.split_mode == "row"
    assert spec.tensor_split == pytest.approx([0.5, 0.5])
    assert spec.main_gpu == 1
    assert spec.raw["devices"] == "0, CUDA1"


# ── launch args ──────────────────────────────────────────────────────


def _args(monkeypatch, spec, slots=None):
    monkeypatch.setattr(ctl, "_current_cuda_slots", lambda: list(slots or _slots()))
    monkeypatch.setattr(ctl, "_effective_ngl",
                        lambda s, binary=None: int(__import__("os").environ.get("TOKI_NGL", "99")))
    monkeypatch.setattr(ctl, "_resolve_binary", lambda s: "/fake/bin/llama-server")
    monkeypatch.setattr(ctl, "_binary_supports",
                        lambda binary, flag: flag in {
                            "--device", "--split-mode", "--tensor-split",
                            "--main-gpu",
                        })
    monkeypatch.setattr(ctl, "_warn_gpu_offload_without_gpu_binary",
                        lambda *a, **k: None)
    return ctl._llama_args(spec, ctx_override=4096, kv_override="f16",
                           parallel_override=2)


def test_args_single_gpu_emits_device_only(tmp_path, monkeypatch):
    monkeypatch.setattr(ctl, "_model_weight_gb", lambda spec: 10.0)
    monkeypatch.setattr(ctl, "_cache_memory_bytes", lambda *a, **k: 1e9)
    args = _args(monkeypatch, _spec(tmp_path))
    i = args.index("--device")
    assert args[i + 1] == "CUDA0"
    assert "--split-mode" not in args
    assert "--tensor-split" not in args


def test_args_split_emits_layer_and_tensor_split(tmp_path, monkeypatch):
    monkeypatch.setattr(ctl, "_model_weight_gb", lambda spec: 30.0)
    monkeypatch.setattr(ctl, "_cache_memory_bytes", lambda *a, **k: 1e9)
    args = _args(monkeypatch, _spec(tmp_path))
    assert args[args.index("--device") + 1] == "CUDA0,CUDA1"
    assert args[args.index("--split-mode") + 1] == "layer"
    assert args[args.index("--tensor-split") + 1] == "0.5,0.5"


def test_args_extra_args_pin_wins(tmp_path, monkeypatch):
    monkeypatch.setattr(ctl, "_model_weight_gb", lambda spec: 30.0)
    monkeypatch.setattr(ctl, "_cache_memory_bytes", lambda *a, **k: 1e9)
    spec = _spec(tmp_path, extra_args=["--device", "CUDA1",
                                       "--split-mode", "row"])
    args = _args(monkeypatch, spec)
    assert args.count("--device") == 1
    assert args[args.index("--device") + 1] == "CUDA1"
    assert args.count("--split-mode") == 1
    assert args[args.index("--split-mode") + 1] == "row"


def test_args_cpu_mode_keeps_device_none(tmp_path, monkeypatch):
    monkeypatch.setenv("TOKI_NGL", "0")
    monkeypatch.setattr(ctl, "_model_weight_gb", lambda spec: 30.0)
    args = _args(monkeypatch, _spec(tmp_path))
    assert args[args.index("--device") + 1] == "none"
    assert "--split-mode" not in args
    assert "--device" in args


def test_args_skip_placement_for_old_binary(tmp_path, monkeypatch):
    monkeypatch.setattr(ctl, "_model_weight_gb", lambda spec: 30.0)
    monkeypatch.setattr(ctl, "_cache_memory_bytes", lambda *a, **k: 1e9)
    monkeypatch.setattr(ctl, "_current_cuda_slots", lambda: _slots())
    monkeypatch.setattr(ctl, "_effective_ngl", lambda s, binary=None: 99)
    monkeypatch.setattr(ctl, "_resolve_binary", lambda s: "/old/llama-server")
    monkeypatch.setattr(ctl, "_binary_supports", lambda binary, flag: False)
    monkeypatch.setattr(ctl, "_warn_gpu_offload_without_gpu_binary",
                        lambda *a, **k: None)
    args = ctl._llama_args(_spec(tmp_path), ctx_override=4096,
                           kv_override="f16", parallel_override=2)
    assert "--device" not in args
    assert "--split-mode" not in args


# ── gpu_state ─────────────────────────────────────────────────────────


def test_gpu_state_multi_device_logs(iso_env, monkeypatch):
    spec = _spec(iso_env)
    d = spec.state_dir()
    d.mkdir(parents=True)
    (d / "llama.log").write_text(
        "0.00.001 I srv llama_server: initializing ...\n"
        "0.00.100 I cmn - CUDA0 : NVIDIA L4 (sm_89, 22565 MiB, 22371 MiB free)\n"
        "0.00.101 I cmn - CUDA1 : NVIDIA L4 (sm_89, 22565 MiB, 22371 MiB free)\n"
        "0.00.200 W resolve_fused_ops: layer 0 is assigned to device CUDA0\n"
        "0.00.201 W resolve_fused_ops: layer 1 is assigned to device CUDA1\n"
        "0.00.202 W resolve_fused_ops: layer 2 is assigned to device CUDA0\n"
    )
    monkeypatch.setattr(ctl, "_pid_on_port", lambda port: None)
    st = ctl.gpu_state(spec)
    assert st["backend"] == "CUDA"
    assert st["device"] == "NVIDIA L4"
    assert st["devices"] == ["CUDA0", "CUDA1"]
    assert st["layers_by_device"] == {"CUDA0": 2, "CUDA1": 1}


def test_gpu_state_process_fallback_reports_placement(iso_env, monkeypatch):
    spec = _spec(iso_env)
    d = spec.state_dir()
    d.mkdir(parents=True)
    (d / "llama.log").write_text(
        "0.00.001 I srv llama_server: initializing ...\n"
        "0.00.100 I srv server_on_li: listening\n"
    )
    monkeypatch.setattr(ctl, "_pid_on_port", lambda port: 4242 if port == spec.llama_port else None)
    monkeypatch.setattr(ctl, "_gpu_backend_of_process", lambda pid: "CUDA")
    monkeypatch.setattr(ctl, "_gpu_placement_of_process", lambda pid: {
        "devices": ["CUDA0", "CUDA1"], "split": "layer",
        "tensor_split": ["0.5", "0.5"], "main_gpu": 0,
    })
    st = ctl.gpu_state(spec)
    assert st["backend"] == "CUDA"
    assert st["devices"] == ["CUDA0", "CUDA1"]
    assert st["split"] == "layer"
    assert st["tensor_split"] == ["0.5", "0.5"]
    assert st["main_gpu"] == 0


def test_gpu_state_cpu_run_with_device_none_stays_legacy(iso_env, monkeypatch):
    spec = _spec(iso_env)
    d = spec.state_dir()
    d.mkdir(parents=True)
    (d / "llama.log").write_text(
        "0.00.001 I srv llama_server: initializing ...\n"
        "0.00.100 I srv server_on_li: listening\n"
    )
    monkeypatch.setattr(ctl, "_pid_on_port", lambda port: 4242 if port == spec.llama_port else None)
    monkeypatch.setattr(ctl, "_gpu_backend_of_process", lambda pid: None)
    monkeypatch.setattr(ctl, "_gpu_placement_of_process", lambda pid: {"devices": []})
    assert ctl.gpu_state(spec) == {"backend": None, "device": None, "layers": None}


# ── GPU-aware fit guards ─────────────────────────────────────────────


def test_check_ram_relaxes_host_guard_when_gpu_plan_fits(tmp_path, monkeypatch):
    _plan(monkeypatch, 30.0, cache_bytes=1e9)
    spec = _spec(tmp_path)
    monkeypatch.setattr(ctl, "_available_gb", lambda: 8.0)
    ctl._check_ram(spec, ctx=4096, kv="f16", parallel=2)  # does not raise
    monkeypatch.setattr(ctl, "_available_gb", lambda: 1.0)
    with pytest.raises(RuntimeError, match="not enough free RAM"):
        ctl._check_ram(spec, ctx=4096, kv="f16", parallel=2)


def test_check_ram_refuses_explicit_device_too_small(tmp_path, monkeypatch):
    _plan(monkeypatch, 30.0, cache_bytes=1e9)
    spec = _spec(tmp_path, devices=["CUDA0"])
    monkeypatch.setattr(ctl, "_available_gb", lambda: 100.0)
    with pytest.raises(RuntimeError, match="GPU memory"):
        ctl._check_ram(spec, ctx=4096, kv="f16", parallel=2)


def test_gpu_kv_budget_uses_pool_capacity(tmp_path, monkeypatch):
    _plan(monkeypatch, 30.0, cache_bytes=1e9)
    spec = _spec(tmp_path)
    budget = ctl._gpu_kv_budget_gb(spec, 30.0, 4096, "f16", 2)
    assert budget == pytest.approx(2 * 22.0 - 30.0 * 1.02)
