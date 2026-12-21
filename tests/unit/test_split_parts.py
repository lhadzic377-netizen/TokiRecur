"""Unit tests for the split-part resolver and the lazy-load decision.

Two failures these guard:

1. A repository that publishes a split part under a different name leaves
   the model half-downloaded and unable to boot. The part is found by
   reading its own header (``split.no``), not by guessing from filenames.

2. A model with a tensor too big to hold resident has to keep it on disk.
   Loaded eagerly, a 110 GB table kills the server in the OOM killer
   before it can report anything.
"""

import struct

import pytest

from tokirecur.ctl import (
    _model_needs_lazy_load,
    _model_weight_gb,
)
from tokirecur.ggufsplit import (
    LAZY_TENSOR_NAMES,
    SplitInfo,
    lazy_tensor_bytes,
)

# ── GGUF header builders ───────────────────────────────────────────────

_MAGIC = b"GGUF"
_U16, _U32, _I32, _STRING = 2, 4, 5, 8


def _string(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def _kv(key: str, vtype: int, payload: bytes) -> bytes:
    return _string(key) + struct.pack("<I", vtype) + payload


def _header(entries: list[bytes], tensors: list[tuple[str, int]] | None = None) -> bytes:
    """A GGUF v3 header. ``tensors`` is (name, byte size) per tensor."""
    tensors = tensors or []
    out = bytearray(_MAGIC)
    out += struct.pack("<I", 3)
    out += struct.pack("<Q", len(tensors))
    out += struct.pack("<Q", len(entries))
    for e in entries:
        out += e
    # Tensor directory: name, n_dims, dims, type, offset. The offsets
    # are what read_gguf_tensor_sizes turns into sizes.
    offset = 0
    for name, size in tensors:
        out += _string(name)
        out += struct.pack("<I", 1)
        out += struct.pack("<Q", max(size, 1))
        out += struct.pack("<I", 20)  # IQ4_NL, size only matters via layout
        out += struct.pack("<Q", offset)
        offset += size
    return bytes(out)


def _split_entries(count: int, index: int, tensors: int = 1043) -> list[bytes]:
    return [
        _kv("split.no", _U16, struct.pack("<H", index)),
        _kv("split.count", _U16, struct.pack("<H", count)),
        _kv("split.tensors.count", _I32, struct.pack("<i", tensors)),
    ]


def _write_part(path, *, count: int, index: int, tensors=None, size: int = 0):
    path.parent.mkdir(parents=True, exist_ok=True)
    body = _header(_split_entries(count, index), tensors)
    if size:
        body += b"\x00" * size
    path.write_bytes(body)


# ── the resolver ───────────────────────────────────────────────────────

def test_resolver_links_a_part_published_under_another_name(tmp_path, monkeypatch):
    """A root-to-root alias must work without Windows symlink privileges."""
    from tokirecur import ctl

    first, alias = "M-00001-of-00002.gguf", "Engram.gguf"
    parts = {first: 0, alias: 1}

    def download(repo, part, directory, **kwargs):
        _write_part(directory / part, count=2, index=parts[part])
        return str(directory / part)

    monkeypatch.setattr(ctl, "remote_split_header", lambda *a, **k: SplitInfo(2, 1, 1043))
    monkeypatch.setattr(ctl, "download_artifact", download)
    actual, _ = ctl._download_model_files(
        "owner/repo", tmp_path, first, dict.fromkeys(parts), "https://mirror.example",
        "a" * 40, None,
    )
    assert actual == tmp_path / first
    assert (tmp_path / "M-00002-of-00002.gguf").samefile(tmp_path / alias)


def test_resolver_refuses_missing_or_ambiguous_shards(tmp_path, monkeypatch):
    from tokirecur import ctl

    first = "M-00001-of-00002.gguf"
    for aliases, error in [([], "missing"), (["A.gguf", "B.gguf"], "ambiguous")]:
        monkeypatch.setattr(ctl, "remote_split_header", lambda *a, **k: SplitInfo(2, 1, 1043))
        with pytest.raises(RuntimeError, match=f"{error} split part"):
            ctl._download_model_files(
                "owner/repo", tmp_path, first, dict.fromkeys([first, *aliases]),
                "https://mirror.example", "a" * 40, None,
            )
        assert not list(tmp_path.iterdir())


# ── the lazy-load decision ─────────────────────────────────────────────

def _spec(gguf, name="m"):
    from tokirecur.ctl import ModelSpec

    raw = {
        "name": name, "label": name.capitalize(), "gguf": str(gguf),
        "llama_port": 8088, "daemon_port": 8787, "ctx_size": 4096,
        "parallel": 1, "kv": "f16", "max_tokens": 2048, "model_id": name,
    }
    return ModelSpec(raw=raw, **raw)


def test_lazy_tensor_bytes_finds_the_tensor_across_the_split(tmp_path):
    """The Engram table lives in the last shard; the others do not have it."""
    local = tmp_path
    first = local / "M-00001-of-00003.gguf"
    _write_part(first, count=3, index=0)
    _write_part(local / "M-00002-of-00003.gguf", count=3, index=1)
    big = 5 * (1 << 30)
    _write_part(
        local / "M-00003-of-00003.gguf", count=3, index=2,
        tensors=[(LAZY_TENSOR_NAMES[0], big)], size=0,
    )
    assert lazy_tensor_bytes(first) > 0


def test_lazy_tensor_bytes_is_zero_without_the_tensor(tmp_path):
    local = tmp_path
    first = local / "M-00001-of-00002.gguf"
    _write_part(first, count=2, index=0)
    _write_part(local / "M-00002-of-00002.gguf", count=2, index=1,
                tensors=[("blk.0.attn_q.weight", 1024)], size=1024)
    assert lazy_tensor_bytes(first) == 0


def test_lazy_tensor_bytes_is_zero_for_a_plain_model(tmp_path):
    plain = tmp_path / "plain.gguf"
    plain.write_bytes(_header([_kv("general.architecture", _STRING, _string("llama"))]))
    assert lazy_tensor_bytes(plain) == 0


def test_model_needs_lazy_load_is_false_without_a_lazy_tensor(tmp_path):
    gguf = tmp_path / "plain.gguf"
    gguf.write_bytes(_header([_kv("general.architecture", _STRING, _string("llama"))]))
    spec = _spec(gguf, "plain")
    assert _model_needs_lazy_load(spec) is False


def test_weight_gb_counts_every_part_of_the_split(tmp_path):
    """Sizing a split from its first shard alone reports 5.8 MB for 72 GB."""
    local = tmp_path
    first = local / "M-00001-of-00003.gguf"
    _write_part(first, count=3, index=0, size=8 << 20)
    _write_part(local / "M-00002-of-00003.gguf", count=3, index=1, size=32 << 20)
    _write_part(local / "M-00003-of-00003.gguf", count=3, index=2, size=16 << 20)
    spec = _spec(first, "split")
    weight = _model_weight_gb(spec)
    # 8 + 32 + 16 MiB of payload, and the metadata shards count too.
    assert weight > (56 << 20) / 1e9
    # The whole split, not the first shard alone.
    assert weight > 0.05


def test_json_size_counts_every_split_shard(tmp_path):
    from tokirecur.cli import _model_json_row

    first = tmp_path / "M-00001-of-00003.gguf"
    parts = [first]
    _write_part(first, count=3, index=0, size=8 << 20)
    for index, size in ((1, 32 << 20), (2, 16 << 20)):
        part = tmp_path / f"M-{index + 1:05d}-of-00003.gguf"
        _write_part(part, count=3, index=index, size=size)
        parts.append(part)
    row = _model_json_row(_spec(first, "split"), None)
    expected = round(sum(part.stat().st_size for part in parts) / 1e9, 1)
    assert row["size_gb"] == expected == 0.1
    assert row["size_gb"] != round(first.stat().st_size / 1e9, 1)


def test_json_size_is_null_when_a_split_shard_is_missing(tmp_path):
    from tokirecur.cli import _model_json_row

    first = tmp_path / "M-00001-of-00003.gguf"
    _write_part(first, count=3, index=0, size=8 << 20)
    _write_part(tmp_path / "M-00002-of-00003.gguf", count=3, index=1, size=32 << 20)
    row = _model_json_row(_spec(first, "split"), None)
    assert row["size_gb"] is None
    with pytest.raises(RuntimeError, match="weights are incomplete"):
        _model_weight_gb(_spec(first, "split"))
