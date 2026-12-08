"""Shared Hugging Face request policy for model artifacts."""

from __future__ import annotations

import errno
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from .ggufsplit import SplitInfo, SplitInfoError, read_split_info, read_split_info_bytes

_DEVICE = re.compile(r"^(?:con|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³])$", re.I)


def artifact_path(filename: str) -> str:
    """Use only paths which mean the same thing on Windows and POSIX."""
    if any(
        not part or part in (".", "..") or part.endswith((" ", "."))
        or _DEVICE.fullmatch(part.split(".", 1)[0])
        or any(c in '<>:"\\|?*' or ord(c) < 32 or ord(c) == 127 for c in part)
        for part in filename.split("/")
    ):
        raise ValueError(f"Not a portable model path: {filename!r}")
    return filename


def hub_options(endpoint: str | None = None) -> dict:
    endpoint = (endpoint or os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    try:
        url = urlsplit(endpoint)
        if (url.scheme not in ("http", "https") or not url.hostname
                or url.username is not None or url.password is not None
                or url.query or url.fragment or "\\" in endpoint
                or any(c.isspace() or ord(c) < 32 for c in endpoint)):
            raise ValueError
        port = url.port
    except ValueError:
        raise ValueError("Use an HTTP(S) Hugging Face endpoint without credentials.") from None
    official = (
        url.scheme == "https" and url.hostname == "huggingface.co"
        and port in (None, 443) and not url.path
    )
    # An existing Hub login must never be lent to a mirror.
    return {"endpoint": endpoint} if official else {"endpoint": endpoint, "token": False}


def repository_files(repo: str, *, endpoint: str | None = None,
                     revision: str | None = None) -> tuple[str, dict[str, int | None]]:
    from huggingface_hub import HfApi

    info = HfApi(**hub_options(endpoint)).model_info(
        repo, revision=revision, files_metadata=True,
    )
    if not info.sha or not re.fullmatch(r"[0-9a-f]{40}", info.sha):
        raise RuntimeError("Hugging Face did not return an immutable commit for this revision.")
    return info.sha, {f.rfilename: f.size for f in info.siblings or []}


def local_artifact(directory: Path, filename: str) -> Path:
    path = directory / artifact_path(filename)
    if path.is_symlink() or not path.resolve().is_relative_to(directory.resolve()):
        raise ValueError(f"Model path points outside its download directory: {filename!r}")
    return path


def download_artifact(repo: str, filename: str, directory: Path, *,
                      endpoint: str | None = None, revision: str | None = None) -> str:
    from huggingface_hub import hf_hub_download

    options = hub_options(endpoint)
    if revision:
        options["revision"] = revision
    local_artifact(directory, filename)
    return hf_hub_download(repo, filename, local_dir=str(directory), **options)


def check_gguf(path: Path, expected_size: int | None) -> SplitInfo | None:
    if expected_size is not None and path.stat().st_size != expected_size:
        raise RuntimeError(f"size mismatch for {path.name}; retry the download")
    try:
        return read_split_info(path, strict=True)
    except SplitInfoError as exc:
        raise RuntimeError(f"{path.name}: {exc}") from None


def remote_split_header(repo: str, filename: str, *, endpoint: str | None,
                        revision: str | None):
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers

    options = hub_options(endpoint)
    url = hf_hub_url(repo, artifact_path(filename), endpoint=options["endpoint"],
                     revision=revision)
    headers = build_hf_headers(token=options.get("token"))
    limit = 64 * 1024
    headers.update({"Range": f"bytes=0-{limit - 1}", "Accept-Encoding": "identity"})
    # Some mirrors ignore Range. Never read the complete response in that case.
    with httpx.stream("GET", url, follow_redirects=True, timeout=15, headers=headers) as response:
        response.raise_for_status()
        prefix = bytearray()
        for chunk in response.iter_raw(chunk_size=8192):
            prefix.extend(chunk[:limit - len(prefix)])
            if len(prefix) == limit:
                break
    return read_split_info_bytes(bytes(prefix))


def hub_problem(error: Exception) -> str:
    """Explain failures without printing request URLs or server bodies."""
    kind = type(error).__name__
    response = getattr(error, "response", None)
    status = getattr(response, "status_code", None)
    if isinstance(error, OSError) and error.errno in (errno.ENOSPC, errno.EDQUOT):
        return "not enough disk space; free space and retry to resume"
    if kind == "GatedRepoError" or status in (401, 403):
        return "access denied; check repository approval and sign in with `hf auth login`"
    if kind == "RevisionNotFoundError":
        return "revision not found; check the branch, tag, or commit"
    if kind in ("EntryNotFoundError", "RemoteEntryNotFoundError"):
        return "file not found at the selected revision"
    if status == 404 or kind == "RepositoryNotFoundError":
        return "repository not found; check its name and access"
    if status == 429:
        return "Hugging Face rate limit reached; wait and retry"
    if isinstance(error, PermissionError):
        return "the model directory is not writable"
    if kind in ("HFValidationError", "ValidationError"):
        return "invalid repository name; use an owner/repository identifier"
    return f"Hub request failed ({kind}); check the network or mirror and retry"
