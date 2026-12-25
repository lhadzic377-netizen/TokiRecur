"""Persistent slot pool for hot prefixes.

STATUS: experimental. The recycling engine calls ``PersistentSlotPool.acquire``
to track hot prefixes; pool ownership is purely an in-memory routing hint
(owned slots survive normal spills and get priority in ``_pick_slot``). No
``?action=save`` / ``?action=restore`` round-trips are made — those were
removed because restoring disk KV corrupted precision (cached outputs
diverged from baseline). The upstream-endpoint helpers below are kept
importable so the design can be revived behind a precision-safe backend.

The pool maintains a priority list of prefixes and their corresponding
slot IDs. When a slot is requested and is not in use, it can be reused
without restore.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import httpx

logger = logging.getLogger(__name__)


@dataclass
class PersistentSlot:
    """A slot that's been pre-loaded with a hot prefix's KV state."""

    slot_id: int
    cache_id: str  # filename used in --slot-save-path
    n_past: int
    last_used_at: float = field(default_factory=time.time)
    # The token IDs of the prefix this slot owns. Lets the engine
    # route by prefix-match against the pool without a second
    # lookup. ``None`` for callers that don't have tokens handy
    # (legacy pool owners that only track slot IDs).
    prefix_tokens: list[int] | None = None
    use_count: int = 0


class PersistentSlotPool:
    """LRU pool of persistent slots pre-loaded with hot prefixes.

    Capacity: `max_slots`. The pool allocates slots on first encounter
    with a new prefix and evicts the least-recently-used slot when full.
    """

    def __init__(
        self,
        *,
        max_slots: int = 4,
        llama_base_url: str = "http://127.0.0.1:8088",
        min_reuse_for_pooling: int = 50,
    ) -> None:
        self.max_slots = max_slots
        self.llama_base_url = llama_base_url.rstrip("/")
        self.min_reuse_for_pooling = min_reuse_for_pooling
        # The pool's maps are shared by every request that routes
        # through the engine, so they are guarded.
        self._lock = threading.Lock()
        # map: cache_id -> PersistentSlot
        self._slots: OrderedDict[str, PersistentSlot] = OrderedDict()
        # map: cache_id -> use_count
        self._use_counts: dict[str, int] = {}

    def _evict_lru(self) -> None:
        """Evict the least-recently-used slot if over capacity."""
        while len(self._slots) >= self.max_slots:
            evicted_cache_id, evicted_slot = self._slots.popitem(last=False)
            logger.info(
                "evicting persistent slot cache_id=%s slot=%d (use_count=%d)",
                evicted_cache_id, evicted_slot.slot_id, evicted_slot.use_count,
            )

    def _allocate_slot(self) -> int | None:
        """Find a free slot. llama-server exposes slot IDs via /slots.
        We use the first slot that's not currently processing."""
        try:
            r = httpx.get(f"{self.llama_base_url}/slots", timeout=2.0, trust_env=False)
            r.raise_for_status()
            slots = r.json()
            for s in slots:
                if not s.get("is_processing", True):
                    return int(s["id"])
        except Exception as e:
            logger.warning("could not query slots: %s", e)
        return None

    def _save_to_slot(self, slot_id: int, cache_id: str, filename: str) -> dict:
        """Use ?action=save to persist the slot's KV to disk."""
        r = httpx.post(
            f"{self.llama_base_url}/slots/{slot_id}",
            json=[{"slot_id": slot_id, "action": "save", "filename": filename}],
            timeout=30.0,
            trust_env=False,
        )
        r.raise_for_status()
        return r.json()[0]

    def _restore_to_slot(self, slot_id: int, cache_id: str, filename: str) -> dict:
        """Use ?action=restore to load a previously saved KV state."""
        r = httpx.post(
            f"{self.llama_base_url}/slots/{slot_id}",
            json=[{"slot_id": slot_id, "action": "restore", "filename": filename}],
            timeout=30.0,
            trust_env=False,
        )
        r.raise_for_status()
        return r.json()[0]

    def acquire(
        self,
        cache_id: str,
        filename: str,
        n_past: int,
        prefix_tokens: list[int] | None = None,
    ) -> PersistentSlot | None:
        """Acquire pool ownership for ``cache_id``'s slot.

        Returns the slot if poolable, None if the pool is full and this
        prefix doesn't deserve a slot (below `min_reuse_for_pooling`).

        ``prefix_tokens`` is stored on the returned :class:`PersistentSlot`
        so the engine can route by prefix-match against the pool without
        a second lookup (e.g. ``index.search`` or a per-slot cache).

        ``filename`` is retained in the signature for API stability with
        the disk-persistence design; no file is read or written here.
        KV is loaded lazily by llama-server on the first ``cache_prompt``
        request routed to the allocated slot.
        """
        # Already pooled.
        with self._lock:
            if cache_id in self._slots:
                slot = self._slots[cache_id]
                slot.last_used_at = time.time()
                slot.use_count += 1
                self._slots.move_to_end(cache_id)
                self._use_counts[cache_id] = slot.use_count
                return slot

            # Not pooled yet. Check whether this prefix has earned its keep.
            if self._use_counts.get(cache_id, 0) < self.min_reuse_for_pooling:
                self._use_counts[cache_id] = self._use_counts.get(cache_id, 0) + 1
                return None

            # Evict if needed. The slot is reserved for this prefix; its
            # KV gets prefilled on the next routed request.
            self._evict_lru()

        # The slot query is a round-trip to llama-server; it is made
        # outside the lock so a slow server does not hold up routing.
        slot_id = self._allocate_slot()
        if slot_id is None:
            logger.warning("no free slot available for %s", cache_id)
            return None
        slot = PersistentSlot(
            slot_id=slot_id,
            cache_id=cache_id,
            n_past=n_past,
            use_count=self._use_counts.get(cache_id, 0),
            prefix_tokens=list(prefix_tokens) if prefix_tokens is not None else None,
        )
        with self._lock:
            self._slots[cache_id] = slot
        logger.info(
            "persistent slot pool: cache_id=%s slot=%d n_past=%d",
            cache_id, slot_id, n_past,
        )
        return slot

    def owns_slot(self, slot_id: int) -> bool:
        """True when ``slot_id`` is currently owned by the pool.

        ``_slots`` is keyed by cache_id (str), so membership must be tested
        against the slots' ``slot_id`` — never ``slot_id in self._slots``.
        """
        return any(s.slot_id == slot_id for s in self._slots.values())

    @property
    def owned_slot_ids(self) -> set[int]:
        """The set of slot ids the pool currently owns."""
        return {s.slot_id for s in self._slots.values()}

    def stats(self) -> dict:
        return {
            "pooled_slots": len(self._slots),
            "max_slots": self.max_slots,
            "track_counts": dict(self._use_counts),
        }
