"""The closed label set. One place, so train/serve/validate cannot disagree."""

from __future__ import annotations

LABELS: tuple[str, ...] = ("business", "entertainment", "politics", "sports", "technology")
