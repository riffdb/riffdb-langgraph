"""Hatchling wheel build hook to package the complete RiffDB deployment tree in-place."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):  # type: ignore[misc]
    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        if self.target_name != "wheel":
            return
        client_src = Path(self.root) / "src" / "riffdb_langgraph" / "generated" / "client.py"
        self._tmp_dir = tempfile.TemporaryDirectory(prefix="riffdb-langgraph-wheel-")
        staged_client = Path(self._tmp_dir.name) / "client.py"
        shutil.copy2(client_src, staged_client)
        build_data["force_include"][str(staged_client)] = (
            "riffdb_langgraph/_deployment/src/riffdb_langgraph/generated/client.py"
        )

    def finalize(self, version: str, build_data: dict[str, Any], artifact_path: str) -> None:
        tmp_dir = getattr(self, "_tmp_dir", None)
        if tmp_dir is not None:
            tmp_dir.cleanup()
