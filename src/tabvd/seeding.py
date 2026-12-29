"""Deterministic randomness keyed by names instead of call order.

keyed_seed hashes its keys (a JSON list, SHA-256, the first 8 bytes little-endian, 63 bits), so a random choice
such as "the context rows of member 3 for seed 0 on a table of 5,000 rows" can be recomputed from its keys alone,
in any process.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np


def keyed_seed(*keys) -> int:
    """A 63-bit seed that depends on the keys only (JSON-serializable values; others through str)."""
    payload = json.dumps(list(keys), ensure_ascii=True, separators=(",", ":"), default=str)
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "little") & ((1 << 63) - 1)


def keyed_rng(*keys) -> np.random.Generator:
    """A numpy generator seeded with keyed_seed(*keys)."""
    return np.random.default_rng(keyed_seed(*keys))
