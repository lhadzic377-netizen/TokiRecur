"""Small networking helpers shared by the CLI, daemon and web proxy."""

from __future__ import annotations

from urllib.parse import urlparse


def is_loopback_url(url: str) -> bool:
    """True for loopback hosts whose requests must bypass system proxies."""
    try:
        host = (urlparse(url).hostname or "").lower().rstrip(".")
    except ValueError:
        return False
    return (
        host == "localhost"
        or host == "::1"
        or host.startswith("127.")
    )


def trust_env_for_url(url: str) -> bool:
    """Whether httpx should honor ambient/system proxies for this URL."""
    return not is_loopback_url(url)
