"""Compatibility alias for SQLiteRepo."""

from .repo import SQLiteRepo, new_id, utc_now

__all__ = ["SQLiteRepo", "new_id", "utc_now"]
