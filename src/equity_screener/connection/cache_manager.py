"""Parquet-based caching layer for WRDS queries."""

import hashlib
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Optional

import pandas as pd
from dotenv import load_dotenv


class CacheManager:
    """Manages Parquet file caching for expensive WRDS queries."""

    def __init__(self, cache_dir: Optional[str] = None, expiry_days: Optional[int] = None):
        load_dotenv()

        self.cache_dir = Path(
            cache_dir or os.getenv("CACHE_DIR", "./cache")
        ).resolve()
        self.expiry_days = expiry_days or int(os.getenv("CACHE_EXPIRY_DAYS", "7"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_cache_path(self, key: str) -> Path:
        """Generate cache file path from key."""
        hash_key = hashlib.md5(key.encode()).hexdigest()[:16]
        safe_key = "".join(c if c.isalnum() else "_" for c in key[:50])
        return self.cache_dir / f"{safe_key}_{hash_key}.parquet"

    def _is_expired(self, cache_path: Path) -> bool:
        """Check if cache file is expired."""
        if not cache_path.exists():
            return True

        mtime = datetime.fromtimestamp(cache_path.stat().st_mtime)
        return datetime.now() - mtime > timedelta(days=self.expiry_days)

    def get(self, key: str) -> Optional[pd.DataFrame]:
        """Retrieve cached DataFrame if exists and not expired."""
        cache_path = self._get_cache_path(key)

        if cache_path.exists() and not self._is_expired(cache_path):
            return pd.read_parquet(cache_path)

        return None

    def set(self, key: str, df: pd.DataFrame) -> None:
        """Cache DataFrame to Parquet file."""
        cache_path = self._get_cache_path(key)
        df.to_parquet(cache_path, index=False)

    def get_or_fetch(
        self,
        key: str,
        fetch_func: Callable[[], pd.DataFrame],
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Get from cache or fetch using provided function."""
        if not force_refresh:
            cached = self.get(key)
            if cached is not None:
                return cached

        df = fetch_func()
        self.set(key, df)
        return df

    def clear(self, key: Optional[str] = None) -> int:
        """Clear specific cache entry or all cache files. Returns count of files removed."""
        removed = 0

        if key:
            cache_path = self._get_cache_path(key)
            if cache_path.exists():
                cache_path.unlink()
                removed = 1
        else:
            for f in self.cache_dir.glob("*.parquet"):
                f.unlink()
                removed += 1

        return removed

    def clear_expired(self) -> int:
        """Remove all expired cache files. Returns count of files removed."""
        removed = 0

        for f in self.cache_dir.glob("*.parquet"):
            if self._is_expired(f):
                f.unlink()
                removed += 1

        return removed
