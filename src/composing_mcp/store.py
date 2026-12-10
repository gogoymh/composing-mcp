"""Project state store with JSON persistence, Undo/Redo stack, and named checkpoint snapshots."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import Project


class ProjectStore:
    """In-memory active project store with undo/redo history and checkpoint snapshots."""

    def __init__(self, max_history: int = 50) -> None:
        self._projects: dict[str, Project] = {}
        self._active_id: str | None = None
        self._undo: dict[str, list[dict[str, Any]]] = {}
        self._redo: dict[str, list[dict[str, Any]]] = {}
        self._snapshots: dict[str, dict[str, dict[str, Any]]] = {}
        self._snapshot_meta: dict[str, dict[str, dict[str, Any]]] = {}
        self._max_history = max_history

    def register(self, project: Project, set_active: bool = True) -> Project:
        self._projects[project.id] = project
        self._undo.setdefault(project.id, [])
        self._redo.setdefault(project.id, [])
        self._snapshots.setdefault(project.id, {})
        self._snapshot_meta.setdefault(project.id, {})
        if set_active:
            self._active_id = project.id
        return project

    def get(self, project_id: str | None = None) -> Project:
        pid = project_id or self._active_id
        if not pid or pid not in self._projects:
            raise KeyError(
                f"Project '{pid}' not found. Active projects: {sorted(self._projects.keys())}"
            )
        return self._projects[pid]

    def push_undo(self, project_id: str | None = None) -> None:
        proj = self.get(project_id)
        stack = self._undo.setdefault(proj.id, [])
        stack.append(proj.model_dump())
        if len(stack) > self._max_history:
            stack.pop(0)
        self._redo[proj.id] = []

    def undo(self, project_id: str | None = None) -> Project:
        proj = self.get(project_id)
        stack = self._undo.get(proj.id, [])
        if not stack:
            raise ValueError("Nothing to undo.")
        self._redo.setdefault(proj.id, []).append(proj.model_dump())
        prev_data = stack.pop()
        restored = Project.model_validate(prev_data)
        self._projects[proj.id] = restored
        return restored

    def redo(self, project_id: str | None = None) -> Project:
        proj = self.get(project_id)
        stack = self._redo.get(proj.id, [])
        if not stack:
            raise ValueError("Nothing to redo.")
        self._undo.setdefault(proj.id, []).append(proj.model_dump())
        next_data = stack.pop()
        restored = Project.model_validate(next_data)
        self._projects[proj.id] = restored
        return restored

    def save_snapshot(self, name: str, project_id: str | None = None) -> dict[str, Any]:
        proj = self.get(project_id)
        snaps = self._snapshots.setdefault(proj.id, {})
        meta_map = self._snapshot_meta.setdefault(proj.id, {})
        snaps[name] = proj.model_dump()
        meta = {
            "name": name,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "bpm": proj.bpm,
            "length_bars": proj.length_bars,
            "track_count": len(proj.tracks),
            "total_notes": sum(len(t.notes) for t in proj.tracks),
        }
        meta_map[name] = meta
        return {"project_id": proj.id, "snapshot": name, "metadata": meta, "total_snapshots": len(snaps)}

    def list_snapshots(self, project_id: str | None = None) -> list[str]:
        proj = self.get(project_id)
        return sorted(self._snapshots.get(proj.id, {}).keys())

    def list_snapshots_detailed(self, project_id: str | None = None) -> list[dict[str, Any]]:
        proj = self.get(project_id)
        meta_map = self._snapshot_meta.get(proj.id, {})
        return [meta_map.get(name, {"name": name}) for name in self.list_snapshots(proj.id)]

    def history_status(self, project_id: str | None = None) -> dict[str, Any]:
        proj = self.get(project_id)
        return {
            "project_id": proj.id,
            "undo_depth": len(self._undo.get(proj.id, [])),
            "redo_depth": len(self._redo.get(proj.id, [])),
            "snapshots": self.list_snapshots_detailed(proj.id),
        }

    def restore_snapshot(self, name: str, project_id: str | None = None) -> Project:
        proj = self.get(project_id)
        snaps = self._snapshots.get(proj.id, {})
        if name not in snaps:
            raise KeyError(f"Snapshot '{name}' not found. Available: {sorted(snaps.keys())}")
        self.push_undo(proj.id)
        restored = Project.model_validate(snaps[name])
        self._projects[proj.id] = restored
        return restored

    def save_json(self, path: str | Path, project_id: str | None = None) -> Path:
        proj = self.get(project_id)
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(proj.model_dump(), indent=2, ensure_ascii=False), encoding="utf-8")
        return out.resolve()

    def load_json(self, path: str | Path, set_active: bool = True) -> Project:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Project file not found: {p}")
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Corrupt or invalid JSON project file '{p}': {exc}") from exc
        proj = Project.model_validate(data)
        return self.register(proj, set_active=set_active)
