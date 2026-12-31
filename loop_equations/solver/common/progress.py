from __future__ import annotations

from typing import Any

ProgressCallback = Any


def _emit_progress(progress_callback: ProgressCallback | None, event: str, **data: Any) -> None:
    if progress_callback is None:
        return
    progress_callback(event, data)
