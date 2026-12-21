"""Unit tests for the minimal GGUF header reader."""

import struct

import pytest

from tokirecur.ggufmeta import GgufMeta, read_gguf_meta

# GGUF value types used by these headers.
_I32, _F32, _BOOL, _STRING, _ARRAY = 5, 6, 7, 8, 9


def _gguf_bytes(kv: dict[str, object]) -> bytes:
    """Build a minimal valid GGUF v3 header (metadata only, no tensors)."""
    out = bytearray(b"GGUF")
    out += struct.pack("<I", 3)  # version
    out += struct.pack("<Q", 0)  # tensor count
    out += struct.pack("<Q", len(kv))  # kv count
    for key, value in kv.items():
        b = key.encode()
        out += struct.pack("<Q", len(b)) + b
        if isinstance(value, bool):
            out += struct.pack("<I", _BOOL) + struct.pack("<B", value)
        elif isinstance(value, int):
            out += struct.pack("<I", _I32) + struct.pack("<i", value)
        elif isinstance(value, float):
            out += struct.pack("<I", _F32) + struct.pack("<f", value)
        elif isinstance(value, str):
            sb = value.encode()
            out += struct.pack("<I", _STRING) + struct.pack("<Q", len(sb)) + sb
        elif isinstance(value, list):
            if all(isinstance(v, bool) for v in value):
                elem_type, fmt = _BOOL, "<B"
            elif all(isinstance(v, int) and not isinstance(v, bool) for v in value):
                elem_type, fmt = _I32, "<i"
            else:
                raise AssertionError(f"unsupported test array {value!r}")
            out += struct.pack("<I", _ARRAY)
            out += struct.pack("<I", elem_type) + struct.pack("<Q", len(value))
            for item in value:
                out += struct.pack(fmt, item)
        else:
            raise AssertionError(f"unsupported test value {value!r}")
    return bytes(out)


def _write(tmp_path, kv):
    p = tmp_path / "model.gguf"
    p.write_bytes(_gguf_bytes(kv))
    return p


def test_reads_core_metadata(tmp_path):
    p = _write(tmp_path, {
        "general.architecture": "qwen2",
        "qwen2.embedding_length": 1024,
        "qwen2.block_count": 16,
        "qwen2.attention.head_count": 16,
        "qwen2.attention.head_count_kv": 8,
        "qwen2.context_length": 32768,
    })
    meta = read_gguf_meta(p)
    assert meta == GgufMeta(1024, 16, 16, 8, 32768, architecture="qwen2")
    assert meta.complete


def test_reads_nemochonk_per_layer_memory_layout(tmp_path):
    p = _write(tmp_path, {
        "general.architecture": "nemochonk",
        "nemochonk.embedding_length": 3072,
        "nemochonk.block_count": 4,
        "nemochonk.attention.head_count": 16,
        "nemochonk.attention.head_count_kv": [0, 1, 0, 1],
        "nemochonk.attention.key_length": 256,
        "nemochonk.attention.value_length": 256,
        "nemochonk.attention.indexer.head_count": 4,
        "nemochonk.attention.indexer.key_length": 128,
        "nemochonk.attention.indexer.top_k": 2048,
        "nemochonk.ssm.conv_kernel": 4,
        "nemochonk.ssm.group_count": 24,
        "nemochonk.ssm.state_size": 128,
        "nemochonk.ssm.time_step_rank": 24,
        "nemochonk.ssm.inner_size": 1536,
    })
    meta = read_gguf_meta(p)
    assert meta.n_head_kv is None  # never coerce the array to a scalar
    assert not meta.complete
    assert meta.memory.head_count_kv == (0, 1, 0, 1)
    assert meta.memory.key_length == 256
    assert meta.memory.value_length == 256
    assert meta.memory.indexer_head_count == 4
    assert meta.memory.indexer_key_length == 128
    assert meta.memory.indexer_top_k == 2048
    assert meta.memory.ssm_conv_kernel == 4
    assert meta.memory.ssm_group_count == 24
    assert meta.memory.ssm_state_size == 128
    assert meta.memory.ssm_time_step_rank == 24
    assert meta.memory.ssm_inner_size == 1536
    assert meta.memory.invalid_keys == ()


def test_reads_muse_sliding_window_pattern(tmp_path):
    p = _write(tmp_path, {
        "general.architecture": "muse-glimmer",
        "muse-glimmer.embedding_length": 6656,
        "muse-glimmer.block_count": 4,
        "muse-glimmer.attention.head_count": 32,
        "muse-glimmer.attention.head_count_kv": 2,
        "muse-glimmer.attention.key_length": 128,
        "muse-glimmer.attention.value_length": 128,
        "muse-glimmer.attention.sliding_window": 2048,
        "muse-glimmer.attention.sliding_window_pattern": [True, True, False, True],
    })
    meta = read_gguf_meta(p)
    assert meta.complete
    assert meta.memory.head_count_kv == 2
    assert meta.memory.sliding_window == 2048
    assert meta.memory.sliding_window_pattern == (True, True, False, True)


def test_llama_fallback_still_reads_heads_after_arch_dimensions(tmp_path):
    p = _write(tmp_path, {
        "general.architecture": "custom",
        "custom.embedding_length": 1024,
        "custom.block_count": 16,
        "llama.attention.head_count": 8,
        "llama.attention.head_count_kv": 4,
        "llama.context_length": 4096,
    })
    meta = read_gguf_meta(p)
    assert meta.n_embd == 1024
    assert meta.n_layer == 16
    assert meta.n_head == 8
    assert meta.n_head_kv == 4
    assert meta.context_length == 4096
    assert meta.complete


def test_reads_context_length(tmp_path):
    p = _write(tmp_path, {
        "general.architecture": "qwen2",
        "qwen2.embedding_length": 1024,
        "qwen2.block_count": 16,
        "qwen2.attention.head_count": 16,
        "qwen2.attention.head_count_kv": 8,
        "qwen2.context_length": 128000,
    })
    assert read_gguf_meta(p).context_length == 128000


def test_reads_the_rope_configuration_a_model_ships(tmp_path):
    """A GGUF converted from a YaRN-trained model carries the scaling.

    llama.cpp applies it with no command-line flags, so the window the
    model can address is its trained one times its own factor — and the
    only way to know that is to read the file.
    """
    p = _write(tmp_path, {
        "general.architecture": "llama",
        "llama.embedding_length": 1024,
        "llama.block_count": 16,
        "llama.attention.head_count": 16,
        "llama.attention.head_count_kv": 8,
        "llama.context_length": 32768,
        "llama.rope.scaling.type": "yarn",
        "llama.rope.scaling.factor": 4.0,
        "llama.rope.scaling.original_context_length": 32768,
        "llama.rope.scaling.yarn_log_multiplier": 0.25,
        "llama.rope.scaling.yarn_ext_factor": 0.5,
        "llama.rope.scaling.yarn_attn_factor": 1.1386,
        "llama.rope.scaling.yarn_beta_fast": 32.0,
        "llama.rope.scaling.yarn_beta_slow": 1.0,
    })
    meta = read_gguf_meta(p)
    rope = meta.rope
    assert rope.is_yarn
    assert rope.stretches
    assert rope.factor == 4.0
    assert rope.original_context_length == 32768
    assert rope.yarn_log_multiplier == 0.25
    assert rope.yarn_beta_fast == 32.0
    # 32768 trained, stretched 4x.
    assert rope.effective_context(meta.context_length) == 131072
    assert rope.describe() == "yarn 4×"


def test_a_model_without_rope_metadata_stays_untouched(tmp_path):
    p = _write(tmp_path, {
        "general.architecture": "qwen2",
        "qwen2.embedding_length": 1024,
        "qwen2.block_count": 16,
        "qwen2.attention.head_count": 16,
        "qwen2.attention.head_count_kv": 8,
        "qwen2.context_length": 262144,
    })
    meta = read_gguf_meta(p)
    assert meta.rope.scaling_type is None
    assert not meta.rope.stretches
    assert meta.rope.effective_context(meta.context_length) is None
    assert meta.rope.describe() == ""


def test_a_stretch_of_one_is_not_an_extension(tmp_path):
    """yarn with factor 1 is the trained window, not a bigger one."""
    p = _write(tmp_path, {
        "general.architecture": "llama",
        "llama.embedding_length": 1024,
        "llama.block_count": 16,
        "llama.attention.head_count": 16,
        "llama.attention.head_count_kv": 8,
        "llama.context_length": 32768,
        "llama.rope.scaling.type": "yarn",
        "llama.rope.scaling.factor": 1.0,
    })
    rope = read_gguf_meta(p).rope
    assert rope.is_yarn
    assert not rope.stretches
    assert rope.effective_context(32768) is None


def test_max_position_embeddings_fallback(tmp_path):
    """Older GGUFs use max_position_embeddings instead of context_length."""
    p = _write(tmp_path, {
        "general.architecture": "llama",
        "llama.embedding_length": 1024,
        "llama.block_count": 16,
        "llama.attention.head_count": 16,
        "llama.attention.head_count_kv": 8,
        "llama.max_position_embeddings": 64000,
    })
    assert read_gguf_meta(p).context_length == 64000


def test_unknown_architecture_falls_back_to_llama(tmp_path):
    p = _write(tmp_path, {
        "general.architecture": "unknownarch",
        "llama.embedding_length": 512,
        "llama.block_count": 8,
        "llama.attention.head_count": 8,
        "llama.attention.head_count_kv": 8,
        "llama.context_length": 4096,
    })
    meta = read_gguf_meta(p)
    assert meta == GgufMeta(512, 8, 8, 8, 4096, architecture="unknownarch")


def test_missing_context_length_is_none(tmp_path):
    p = _write(tmp_path, {
        "general.architecture": "llama",
        "llama.embedding_length": 512,
        "llama.block_count": 8,
        "llama.attention.head_count": 8,
        "llama.attention.head_count_kv": 8,
    })
    meta = read_gguf_meta(p)
    assert meta.context_length is None
    assert meta.complete  # head fields still fine without context


def test_garbage_file_returns_empty_meta(tmp_path):
    p = tmp_path / "junk.gguf"
    p.write_bytes(b"not a gguf at all")
    assert read_gguf_meta(p) == GgufMeta()


def test_missing_file_returns_empty_meta(tmp_path):
    assert read_gguf_meta(tmp_path / "absent.gguf") == GgufMeta()


def test_truncated_header_returns_empty_meta(tmp_path):
    p = tmp_path / "trunc.gguf"
    p.write_bytes(b"GGUF" + b"\x03" * 8)
    assert read_gguf_meta(p) == GgufMeta()


@pytest.mark.parametrize("head_kv,expected", [(8, 8), (0, 0)])
def test_zero_kv_heads_is_still_read(tmp_path, head_kv, expected):
    p = _write(tmp_path, {
        "general.architecture": "llama",
        "llama.embedding_length": 512,
        "llama.block_count": 8,
        "llama.attention.head_count": 8,
        "llama.attention.head_count_kv": head_kv,
    })
    assert read_gguf_meta(p).n_head_kv == expected


def test_tts_and_adapter_architectures_are_classified():
    from tokirecur.ggufmeta import classify_kind

    assert classify_kind("breeze-tts-2") == "tts"
    assert classify_kind("dflash") == "adapter"
    assert classify_kind("qwen4exp") is None
