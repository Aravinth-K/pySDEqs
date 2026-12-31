from __future__ import annotations

import os
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from .progress import ProgressCallback, _emit_progress

_PIPELINE_CHECKPOINT_VERSION = 2


class _PipelineCheckpoint:
    """Resume from a trusted local pickle. Loading it can execute arbitrary code."""

    def __init__(
        self,
        path: str | os.PathLike[str] | None,
        *,
        resume: bool = True,
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        self.path = Path(path) if path else None
        self.progress_callback = progress_callback
        self.data: dict[str, Any] = {"version": _PIPELINE_CHECKPOINT_VERSION, "stages": {}}
        if self.path is None or not resume or not self.path.exists():
            return
        try:
            with self.path.open("rb") as handle:
                loaded = pickle.load(handle)
            if (
                isinstance(loaded, dict)
                and loaded.get("version") == _PIPELINE_CHECKPOINT_VERSION
                and isinstance(loaded.get("stages"), dict)
            ):
                self.data = loaded
                _emit_progress(
                    self.progress_callback,
                    "checkpoint_loaded",
                    path=str(self.path),
                    stage_count=len(self.data["stages"]),
                )
            else:
                _emit_progress(
                    self.progress_callback,
                    "checkpoint_ignored",
                    path=str(self.path),
                    reason="version_mismatch",
                )
        except Exception as exc:
            _emit_progress(
                self.progress_callback,
                "checkpoint_ignored",
                path=str(self.path),
                reason=type(exc).__name__,
            )

    def load(self, stage: str) -> Any:
        return self.data.get("stages", {}).get(stage)

    def discard_stages(self) -> None:
        """Invalidate derived state before saving a different pipeline input."""
        if self.data["stages"]:
            self.data["stages"].clear()
            _emit_progress(self.progress_callback, "checkpoint_ignored", path=str(self.path), reason="input_changed")

    def save(self, stage: str, payload: Any) -> None:
        if self.path is None:
            return
        snapshot = {**self.data, "stages": {**self.data["stages"], stage: payload}}
        tmp_path = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Concurrent runs can target the same checkpoint. Each replacement
            # must publish a complete snapshot from exactly one of those runs.
            with NamedTemporaryFile(dir=self.path.parent, prefix=f"{self.path.name}.", delete=False) as handle:
                tmp_path = Path(handle.name)
                pickle.dump(snapshot, handle, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp_path, self.path)
        except Exception as exc:
            _emit_progress(
                self.progress_callback,
                "checkpoint_save_failed",
                path=str(self.path),
                stage=stage,
                reason=type(exc).__name__,
            )
            return
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
        self.data = snapshot
        _emit_progress(self.progress_callback, "checkpoint_saved", path=str(self.path), stage=stage)


def _checkpoint_config_matches(payload: Any, expected_config: dict[str, Any]) -> bool:
    return isinstance(payload, dict) and payload.get("Config") == expected_config
