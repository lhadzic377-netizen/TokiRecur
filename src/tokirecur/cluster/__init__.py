"""TokiRecur cluster v1: authenticated workers, coordinator and placement.

The cluster layer is deliberately small and process-oriented:

- a worker agent owns one TokiRecur stack on a node (or GPU subset) and
  exposes an authenticated node API plus a streaming proxy to its local
  daemon;
- a coordinator routes OpenAI/Anthropic/Gemini-compatible requests to
  healthy workers with session affinity, retries before the first byte
  and a local pooled backend for llama.cpp RPC;
- ``toki cluster ...`` manages config, placement and status.

No module here imports :mod:`tokirecur.ctl` at import time; the worker
resolves registry/state paths when it starts so per-worker environment
isolates state cleanly.
"""

from __future__ import annotations

__all__ = ["config"]
