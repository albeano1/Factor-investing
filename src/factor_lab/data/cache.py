from __future__ import annotations

import hashlib
from pathlib import Path


def cache_key(parts: list[str]) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode())
    return h.hexdigest()[:16]


def cache_path(cache_dir: Path, namespace: str, key: str) -> Path:
    return cache_dir / namespace / f"{key}.parquet"
