"""Small helpers shared by domain models."""

from __future__ import annotations

from datetime import datetime, timezone


def utc_now() -> datetime:
    """Timezone-aware current UTC time. Injected into objects that need a clock."""
    return datetime.now(timezone.utc)
