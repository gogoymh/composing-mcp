"""FastMCP stdio server for composing-mcp."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Literal

try:
    from mcp.server.fastmcp import FastMCP
except ImportError:
    from mcp.server.mcpserver import MCPServer as FastMCP

from .ear import analyze_render, generate_visualizations
from .exporters import export_master_wav, export_midi, export_play_guide, export_stems_wav
from .models import (
    AutomationCurve,
    AutomationPoint,
    EffectConfig,
    MAX_NOTES_PER_TRACK,
    MAX_PROJECT_BARS,
    MAX_TRACKS,
    MasterBusConfig,
    Note,
    PerformanceConstraints,
    Project,
    Section,
    SynthPatch,
    TimeSignature,
    Track,
)
from .presets import get_preset, list_presets
from .reference import ReferenceError, ReferenceStore
from .renderer import ProjectRenderer, write_wav
from .store import ProjectStore
from .theory import (
    DRUM_PITCH_MAP,
    build_instrument_constraints,
    generate_arpeggio_notes,
    generate_drum_pattern_notes,
    humanize_notes,
    midi_to_note_name,
    parse_chord_symbol,
    parse_pitch,
    snap_pitch_to_allowed,
    validate_track_constraints,
    vary_motif_notes,
)


mcp = FastMCP("composing-mcp")
store = ProjectStore()
renderer = ProjectRenderer()
ref_store = ReferenceStore()


def _err(code: str, message: str, field: str | None = None, allowed: Any = None) -> dict[str, Any]:
    info: dict[str, Any] = {"code": code, "message": message}
    if field is not None:
        info["field"] = field
    if allowed is not None:
        info["allowed"] = allowed
    return {"ok": False, "error": info}


def _find_track(project: Project, track_id: str) -> Track:
    for t in project.tracks:
        if t.id == track_id:
            return t
    raise KeyError(f"Track '{track_id}' not found. Available tracks: {[t.id for t in project.tracks]}")


@mcp.tool()
def preset_list(tag: str | None = None, role: str | None = None) -> dict[str, Any]:
    """List built-in instrument presets with mood tags, recommended ranges, and descriptions."""
    return {"ok": True, "presets": list_presets(tag=tag, role=role)}


@mcp.tool()
def project_create(
    name: str,
    project_id: str | None = None,
    bpm: float = 90.0,
    time_signature_num: int = 4,
    time_signature_den: int = 4,
    key: str = "C",
    scale: str = "major",
    length_bars: int = 16,
    seed: int = 42,
    workspace_dir: str = ".",
    sections: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Create and activate a new multitrack composition project."""
    try:
        pid = project_id or f"proj_{uuid.uuid4().hex[:8]}"
        sec_models = [Section.model_validate(s) for s in (sections or [])]
        proj = Project(
            id=pid,
            name=name,
            bpm=bpm,
            time_signature=TimeSignature(numerator=time_signature_num, denominator=time_signature_den),
            key=key,
            scale=scale,
            length_bars=length_bars,
            seed=seed,
            sections=sec_models,
            workspace_dir=str(Path(workspace_dir).resolve()),
        )
        store.register(proj, set_active=True)
        return {
            "ok": True,
            "project_id": proj.id,
            "name": proj.name,
            "bpm": proj.bpm,
            "key": f"{proj.key} {proj.scale}",
            "length_bars": proj.length_bars,
            "workspace_dir": proj.workspace_dir,
        }
    except Exception as exc:
        return _err("INVALID_PROJECT", str(exc))


@mcp.tool()
def project_get_summary(project_id: str | None = None) -> dict[str, Any]:
    """Return a concise summary of the active or specified project, tracks, sections, and constraints."""
    try:
        proj = store.get(project_id)
        return {
            "ok": True,
            "project": {
                "id": proj.id,
                "name": proj.name,
                "bpm": proj.bpm,
                "time_signature": f"{proj.time_signature.numerator}/{proj.time_signature.denominator}",
                "key": proj.key,
                "scale": proj.scale,
                "length_bars": proj.length_bars,
                "seed": proj.seed,
                "workspace_dir": proj.workspace_dir,
                "sections": [s.model_dump() for s in proj.sections],
                "tracks": [
                    {
                        "id": t.id,
                        "name": t.name,
                        "role": t.role,
                        "preset": t.preset,
                        "volume_db": t.volume_db,
                        "pan": t.pan,
                        "mute": t.mute,
                        "solo": t.solo,
                        "note_count": len(t.notes),
                        "effects": [e.type for e in t.effects if e.enabled],
                        "has_constraints": t.constraints is not None,
                    }
                    for t in proj.tracks
                ],
                "snapshots": store.list_snapshots(proj.id),
            },
        }
    except Exception as exc:
        return _err("PROJECT_NOT_FOUND", str(exc))


@mcp.tool()
def project_update_timeline(
    project_id: str | None = None,
    bpm: float | None = None,
    key: str | None = None,
    scale: str | None = None,
    length_bars: int | None = None,
    sections: list[dict[str, Any]] | None = None,
    master_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Update project tempo, key/scale, length, section markers, or master bus settings."""
    try:
        proj = store.get(project_id)
        store.push_undo(proj.id)
        if bpm is not None:
            if not (30.0 <= bpm <= 260.0):
                return _err("INVALID_BPM", "BPM must be between 30 and 260", field="bpm", allowed="[30, 260]")
            proj.bpm = bpm
        if key is not None:
            proj.key = key
        if scale is not None:
            proj.scale = scale
        if length_bars is not None:
            if not (1 <= length_bars <= MAX_PROJECT_BARS):
                return _err("INVALID_LENGTH", f"length_bars must be 1..{MAX_PROJECT_BARS}", field="length_bars")
            proj.length_bars = length_bars
        if sections is not None:
            proj.sections = [Section.model_validate(s) for s in sections]
        if master_config is not None:
            proj.master = MasterBusConfig.model_validate({**proj.master.model_dump(), **master_config})
        return {"ok": True, "project_id": proj.id, "bpm": proj.bpm, "length_bars": proj.length_bars, "sections": [s.model_dump() for s in proj.sections]}
    except Exception as exc:
        return _err("UPDATE_FAILED", str(exc))


@mcp.tool()
def project_history_and_storage(
    action: Literal["save_json", "load_json", "undo", "redo", "snapshot_save", "snapshot_list", "snapshot_restore", "status"],
    path: str | None = None,
    snapshot_name: str | None = None,
    project_id: str | None = None,
) -> dict[str, Any]:
    """Persist project JSON, undo/redo edits, inspect history status, or manage named checkpoint snapshots."""
    try:
        if action == "save_json":
            if not path:
                return _err("MISSING_FIELD", "path is required for save_json", field="path")
            saved = store.save_json(path, project_id)
            return {"ok": True, "action": action, "path": str(saved)}
        if action == "load_json":
            if not path:
                return _err("MISSING_FIELD", "path is required for load_json", field="path")
            proj = store.load_json(path, set_active=True)
            return {"ok": True, "action": action, "project_id": proj.id, "name": proj.name}
        if action == "undo":
            proj = store.undo(project_id)
            return {"ok": True, "action": action, "project_id": proj.id, **store.history_status(proj.id)}
        if action == "redo":
            proj = store.redo(project_id)
            return {"ok": True, "action": action, "project_id": proj.id, **store.history_status(proj.id)}
        if action == "snapshot_save":
            if not snapshot_name:
                return _err("MISSING_FIELD", "snapshot_name is required", field="snapshot_name")
            return {"ok": True, **store.save_snapshot(snapshot_name, project_id)}
        if action == "snapshot_list":
            return {
                "ok": True,
                "snapshots": store.list_snapshots(project_id),
                "details": store.list_snapshots_detailed(project_id),
            }
        if action == "snapshot_restore":
            if not snapshot_name:
                return _err("MISSING_FIELD", "snapshot_name is required", field="snapshot_name")
            proj = store.restore_snapshot(snapshot_name, project_id)
            return {"ok": True, "action": action, "project_id": proj.id, "restored": snapshot_name}
        if action == "status":
            return {"ok": True, **store.history_status(project_id)}
        return _err("INVALID_ACTION", f"Unsupported action '{action}'")
    except Exception as exc:
        return _err("HISTORY_ERROR", str(exc))


@mcp.tool()
def track_manage(
    action: Literal["add", "update", "duplicate", "delete"],
    track_id: str,
    name: str | None = None,
    role: Literal["drums", "bass", "chords", "melody", "pad", "percussion", "fx", "solo"] | None = None,
    preset: str | None = None,
    volume_db: float | None = None,
    pan: float | None = None,
    mute: bool | None = None,
    solo: bool | None = None,
    patch_overrides: dict[str, Any] | None = None,
    effects: list[dict[str, Any]] | None = None,
    automations: list[dict[str, Any]] | None = None,
    new_track_id: str | None = None,
    project_id: str | None = None,
) -> dict[str, Any]:
    """Add, update, duplicate, or delete a track, including preset, synth patch, mixer faders, effects, and automations."""
    try:
        proj = store.get(project_id)
        store.push_undo(proj.id)

        if action == "add":
            if len(proj.tracks) >= MAX_TRACKS:
                return _err("TRACK_LIMIT", f"Maximum {MAX_TRACKS} tracks allowed")
            if any(t.id == track_id for t in proj.tracks):
                return _err("DUPLICATE_TRACK", f"Track '{track_id}' already exists", field="track_id")
            preset_info = get_preset(preset or "electric_piano")
            patch = preset_info["patch"]
            if patch_overrides:
                patch = SynthPatch.model_validate({**patch.model_dump(), **patch_overrides})
            fx_list = (
                [EffectConfig.model_validate(e) for e in effects]
                if effects is not None
                else preset_info["effects"]
            )
            auto_list = [AutomationCurve.model_validate(a) for a in (automations or [])]
            trk = Track(
                id=track_id,
                name=name or track_id,
                role=role or preset_info["role"],
                preset=preset_info["id"],
                patch=patch,
                volume_db=volume_db if volume_db is not None else -3.0,
                pan=pan if pan is not None else 0.0,
                mute=mute if mute is not None else False,
                solo=solo if solo is not None else False,
                effects=fx_list,
                automations=auto_list,
            )
            proj.tracks.append(trk)
            return {"ok": True, "action": "add", "track_id": trk.id, "preset": trk.preset, "role": trk.role}

        trk = _find_track(proj, track_id)
        if action == "delete":
            proj.tracks = [t for t in proj.tracks if t.id != track_id]
            return {"ok": True, "action": "delete", "track_id": track_id}

        if action == "duplicate":
            dup_id = new_track_id or f"{track_id}_copy"
            if any(t.id == dup_id for t in proj.tracks):
                return _err("DUPLICATE_TRACK", f"Track '{dup_id}' already exists", field="new_track_id")
            dup = trk.model_copy(deep=True)
            dup.id = dup_id
            dup.name = name or f"{trk.name} Copy"
            proj.tracks.append(dup)
            return {"ok": True, "action": "duplicate", "track_id": dup.id}

        # action == "update"
        if name is not None:
            trk.name = name
        if role is not None:
            trk.role = role
        if preset is not None:
            pinfo = get_preset(preset)
            trk.preset = pinfo["id"]
            trk.patch = pinfo["patch"]
            if effects is None:
                trk.effects = pinfo["effects"]
        if patch_overrides:
            trk.patch = SynthPatch.model_validate({**trk.patch.model_dump(), **patch_overrides})
        if volume_db is not None:
            if not (-60.0 <= volume_db <= 12.0):
                return _err("INVALID_VOLUME", "volume_db must be in [-60, 12]", field="volume_db")
            trk.volume_db = volume_db
        if pan is not None:
            if not (-1.0 <= pan <= 1.0):
                return _err("INVALID_PAN", "pan must be in [-1, 1]", field="pan")
            trk.pan = pan
        if mute is not None:
            trk.mute = mute
        if solo is not None:
            trk.solo = solo
        if effects is not None:
            trk.effects = [EffectConfig.model_validate(e) for e in effects]
        if automations is not None:
            trk.automations = [AutomationCurve.model_validate(a) for a in automations]

        return {
            "ok": True,
            "action": "update",
            "track_id": trk.id,
            "volume_db": trk.volume_db,
            "pan": trk.pan,
            "effects": [e.type for e in trk.effects if e.enabled],
        }
    except Exception as exc:
        return _err("TRACK_ERROR", str(exc))


@mcp.tool()
def synth_tune_patch(
    track_id: str,
    params: dict[str, Any] | None = None,
    effects: list[dict[str, Any]] | None = None,
    project_id: str | None = None,
) -> dict[str, Any]:
    """Inspect or directly tune custom synthesizer parameters (oscillator, filter, ADSR, LFO, FM, Karplus-Strong pluck, resonant percussion) and optional insert DSP chain on a track."""
    try:
        proj = store.get(project_id)
        trk = _find_track(proj, track_id)
        if params or effects is not None:
            store.push_undo(proj.id)
        if params:
            merged = trk.patch.model_dump()
            for k, v in params.items():
                if k in ("amp_env", "filter_env") and isinstance(v, dict) and isinstance(merged.get(k), dict):
                    merged[k] = {**merged[k], **v}
                else:
                    merged[k] = v
            trk.patch = SynthPatch.model_validate(merged)
        if effects is not None:
            trk.effects = [EffectConfig.model_validate(e) for e in effects]
        return {
            "ok": True,
            "track_id": trk.id,
            "preset": trk.preset,
            "patch": trk.patch.model_dump(),
            "effects": [e.model_dump() for e in trk.effects],
        }
    except Exception as exc:
        return _err("SYNTH_TUNE_ERROR", str(exc))


@mcp.tool()
def track_set_automation(
    track_id: str,
    parameter: Literal[
        "volume_db",
        "pan",
        "filter_cutoff",
        "filter_resonance",
        "reverb_wet",
        "delay_wet",
        "chorus_wet",
        "saturation_mix",
        "effect_mix",
    ],
    points: list[dict[str, Any]] | None = None,
    interpolation: Literal["linear", "exponential"] = "linear",
    effect_index: int | None = None,
    clear: bool = False,
    project_id: str | None = None,
) -> dict[str, Any]:
    """Add, update, or clear a timeline automation curve on a track. Each point accepts {'beat': float, 'value': float} or {'bar': int, 'beat': float, 'value': float}."""
    try:
        proj = store.get(project_id)
        trk = _find_track(proj, track_id)
        bpb = proj.time_signature.beats_per_bar
        store.push_undo(proj.id)

        if clear:
            trk.automations = [a for a in trk.automations if a.parameter != parameter]
            return {"ok": True, "track_id": track_id, "parameter": parameter, "cleared": True}

        if not points:
            return _err("MISSING_FIELD", "points list is required unless clear=True", field="points")

        parsed_pts: list[AutomationPoint] = []
        for pt in points:
            if "value" not in pt:
                return _err("MISSING_FIELD", "Each automation point requires 'value'", field="points")
            if "bar" in pt:
                bar_num = int(pt["bar"])
                beat_in_bar = float(pt.get("beat", 1.0))
                if bar_num < 1 or beat_in_bar < 1.0:
                    return _err("INVALID_TIMELINE", "bar and beat must be >= 1", field="points")
                beat_pos = (bar_num - 1) * bpb + (beat_in_bar - 1.0)
            elif "beat" in pt:
                beat_pos = float(pt["beat"])
                if beat_pos < 0.0:
                    return _err("INVALID_TIMELINE", "beat must be >= 0", field="points")
            else:
                return _err("MISSING_FIELD", "Each automation point needs 'beat' or 'bar'", field="points")
            parsed_pts.append(AutomationPoint(beat=round(beat_pos, 4), value=float(pt["value"])))

        curve = AutomationCurve(
            parameter=parameter,
            interpolation=interpolation,
            effect_index=effect_index,
            points=sorted(parsed_pts, key=lambda p: p.beat),
        )
        trk.automations = [a for a in trk.automations if a.parameter != parameter] + [curve]
        return {
            "ok": True,
            "track_id": track_id,
            "parameter": parameter,
            "interpolation": interpolation,
            "points_count": len(curve.points),
            "automations": [a.parameter for a in trk.automations],
        }
    except Exception as exc:
        return _err("AUTOMATION_ERROR", str(exc))


@mcp.tool()
def track_set_constraints(
    track_id: str,
    instrument_scale: str | None = None,
    allowed_notes: list[int | str] | None = None,
    allowed_note_labels: dict[str, str] | None = None,
    constraint_mode: Literal["reject", "snap", "warn"] = "reject",
    max_simultaneous_notes: int | None = None,
    min_strike_interval_beats: float | None = None,
    clear: bool = False,
    project_id: str | None = None,
) -> dict[str, Any]:
    """Configure custom allowed_notes and physical playability constraints (e.g., handpan D Kurd 9, max 2 simultaneous strikes)."""
    try:
        proj = store.get(project_id)
        trk = _find_track(proj, track_id)
        store.push_undo(proj.id)

        if clear:
            trk.constraints = None
            return {"ok": True, "track_id": track_id, "constraints": None}

        if instrument_scale:
            c = build_instrument_constraints(instrument_scale)
            c.constraint_mode = constraint_mode
            if max_simultaneous_notes is not None:
                c.max_simultaneous_notes = max_simultaneous_notes
            if min_strike_interval_beats is not None:
                c.min_strike_interval_beats = min_strike_interval_beats
        else:
            parsed_notes = [parse_pitch(p) for p in allowed_notes] if allowed_notes is not None else None
            parsed_labels: dict[int, str] | None = None
            if allowed_note_labels:
                parsed_labels = {parse_pitch(k): v for k, v in allowed_note_labels.items()}
            c = PerformanceConstraints(
                allowed_notes=parsed_notes,
                allowed_note_labels=parsed_labels,
                constraint_mode=constraint_mode,
                max_simultaneous_notes=max_simultaneous_notes,
                min_strike_interval_beats=min_strike_interval_beats,
            )

        trk.constraints = c
        existing_viols = validate_track_constraints(trk.notes, c)
        return {
            "ok": True,
            "track_id": track_id,
            "allowed_notes": [midi_to_note_name(p) for p in (c.allowed_notes or [])],
            "max_simultaneous_notes": c.max_simultaneous_notes,
            "min_strike_interval_beats": c.min_strike_interval_beats,
            "constraint_mode": c.constraint_mode,
            "existing_violations": len(existing_viols),
        }
    except Exception as exc:
        return _err("CONSTRAINT_ERROR", str(exc))


def _apply_note_additions(proj: Project, trk: Track, incoming: list[Note]) -> tuple[list[Note], list[dict[str, Any]]]:
    """Validate and optionally snap incoming notes against track/project constraints."""
    constraints = trk.constraints or proj.project_constraints
    processed: list[Note] = []
    if constraints and constraints.allowed_notes is not None:
        allowed_set = set(constraints.allowed_notes)
        for n in incoming:
            if n.pitch not in allowed_set:
                if constraints.constraint_mode == "reject":
                    raise ValueError(
                        f"Note {midi_to_note_name(n.pitch)} ({n.pitch}) at beat {n.start_beat} is outside allowed_notes "
                        f"{[midi_to_note_name(p) for p in constraints.allowed_notes]}"
                    )
                if constraints.constraint_mode == "snap":
                    snapped = snap_pitch_to_allowed(n.pitch, constraints.allowed_notes)
                    n = n.model_copy(update={"pitch": snapped})
            processed.append(n)
    else:
        processed = list(incoming)

    candidate_notes = trk.notes + processed
    if len(candidate_notes) > MAX_NOTES_PER_TRACK:
        raise ValueError(f"Track note count exceeds limit {MAX_NOTES_PER_TRACK}")

    violations = validate_track_constraints(candidate_notes, constraints)
    if violations and constraints and constraints.constraint_mode == "reject":
        raise ValueError(f"Playability constraint violated: {violations[0]['message']}")
    return processed, violations


@mcp.tool()
def notes_edit(
    track_id: str,
    action: Literal["add", "delete", "clear", "transpose", "copy_bars"],
    notes: list[dict[str, Any]] | None = None,
    note_ids: list[str] | None = None,
    start_bar: int | None = None,
    end_bar: int | None = None,
    semitones: int = 0,
    target_bar: int | None = None,
    project_id: str | None = None,
) -> dict[str, Any]:
    """Add, delete, clear, transpose, or copy notes on a track while enforcing scale & playability constraints."""
    try:
        proj = store.get(project_id)
        trk = _find_track(proj, track_id)
        bpb = proj.time_signature.beats_per_bar
        store.push_undo(proj.id)

        if action == "clear":
            if start_bar is not None and end_bar is not None:
                lo = (start_bar - 1) * bpb
                hi = end_bar * bpb
                before = len(trk.notes)
                trk.notes = [n for n in trk.notes if not (lo <= n.start_beat < hi)]
                return {"ok": True, "action": "clear", "removed": before - len(trk.notes), "remaining": len(trk.notes)}
            removed = len(trk.notes)
            trk.notes = []
            return {"ok": True, "action": "clear", "removed": removed, "remaining": 0}

        if action == "delete":
            ids_set = set(note_ids or [])
            before = len(trk.notes)
            trk.notes = [n for n in trk.notes if n.id not in ids_set]
            return {"ok": True, "action": "delete", "removed": before - len(trk.notes), "remaining": len(trk.notes)}

        if action == "transpose":
            lo = ((start_bar - 1) * bpb) if start_bar is not None else 0.0
            hi = (end_bar * bpb) if end_bar is not None else (proj.length_bars * bpb + 1.0)
            updated: list[Note] = []
            for n in trk.notes:
                if lo <= n.start_beat < hi:
                    npitch = n.pitch + semitones
                    if not (0 <= npitch <= 127):
                        return _err("PITCH_OUT_OF_RANGE", f"Transposed pitch {npitch} out of 0..127", field="semitones")
                    updated.append(n.model_copy(update={"pitch": npitch}))
                else:
                    updated.append(n)
            constraints = trk.constraints or proj.project_constraints
            viols = validate_track_constraints(updated, constraints)
            if viols and constraints and constraints.constraint_mode == "reject":
                return _err("CONSTRAINT_VIOLATION", viols[0]["message"])
            trk.notes = updated
            return {"ok": True, "action": "transpose", "semitones": semitones, "note_count": len(trk.notes)}

        if action == "copy_bars":
            if start_bar is None or end_bar is None or target_bar is None:
                return _err("MISSING_FIELD", "start_bar, end_bar, and target_bar are required for copy_bars")
            lo = (start_bar - 1) * bpb
            hi = end_bar * bpb
            shift = (target_bar - start_bar) * bpb
            copied = [
                n.model_copy(update={"id": f"cp_{uuid.uuid4().hex[:6]}", "start_beat": round(n.start_beat + shift, 4)})
                for n in trk.notes
                if lo <= n.start_beat < hi
            ]
            added, viols = _apply_note_additions(proj, trk, copied)
            trk.notes.extend(added)
            return {"ok": True, "action": "copy_bars", "added": len(added), "warnings": len(viols)}

        # action == "add"
        if not notes:
            return _err("MISSING_FIELD", "notes list is required for add", field="notes")
        parsed_notes: list[Note] = []
        for idx, item in enumerate(notes):
            pitch = parse_pitch(item["pitch"])
            if "start_beat" in item:
                sb = float(item["start_beat"])
            elif "bar" in item:
                bar_num = int(item["bar"])
                beat_in_bar = float(item.get("beat", 1.0))
                if bar_num < 1 or beat_in_bar < 1.0:
                    return _err("INVALID_TIMELINE", "bar and beat must be >= 1", field="bar/beat")
                sb = (bar_num - 1) * bpb + (beat_in_bar - 1.0)
            else:
                return _err("MISSING_FIELD", "Each note needs either 'start_beat' or 'bar' (+ optional 'beat')")
            dur = float(item.get("duration_beats", item.get("duration", 0.5)))
            vel = int(item.get("velocity", 92))
            hand = str(item.get("hand", ""))
            nid = str(item.get("id") or f"n_{uuid.uuid4().hex[:6]}_{idx}")
            parsed_notes.append(
                Note(
                    id=nid,
                    pitch=pitch,
                    start_beat=round(sb, 4),
                    duration_beats=dur,
                    velocity=vel,
                    pitch_bend=float(item.get("pitch_bend", 0.0)),
                    hand=hand if hand in ("L", "R", "") else "",
                )
            )

        added, viols = _apply_note_additions(proj, trk, parsed_notes)
        trk.notes.extend(added)
        return {
            "ok": True,
            "action": "add",
            "added_count": len(added),
            "total_notes": len(trk.notes),
            "constraint_warnings": viols,
        }
    except Exception as exc:
        return _err("NOTES_ERROR", str(exc))


@mcp.tool()
def compose_chord_progression(
    track_id: str,
    chords: list[str],
    start_bar: int = 1,
    bars_per_chord: float = 1.0,
    octave: int = 3,
    voicing: Literal["close", "spread", "drop2"] = "close",
    rhythm: Literal["whole", "half", "lofi_syncopated", "arpeggio_up", "arpeggio_down"] = "whole",
    velocity: int = 84,
    clear_range: bool = False,
    project_id: str | None = None,
) -> dict[str, Any]:
    """Batch-enter a chord progression with voicing and rhythmic pattern on a track."""
    try:
        proj = store.get(project_id)
        trk = _find_track(proj, track_id)
        bpb = proj.time_signature.beats_per_bar
        store.push_undo(proj.id)

        start_beat_0 = (start_bar - 1) * bpb
        chord_dur_beats = bars_per_chord * bpb
        end_beat_all = start_beat_0 + len(chords) * chord_dur_beats

        if clear_range:
            trk.notes = [n for n in trk.notes if not (start_beat_0 <= n.start_beat < end_beat_all)]

        generated: list[Note] = []
        for idx, sym in enumerate(chords):
            pitches = parse_chord_symbol(sym, base_octave=octave)
            if voicing == "spread" and len(pitches) >= 3:
                pitches = [pitches[0], pitches[2], pitches[1] + 12] + pitches[3:]
            elif voicing == "drop2" and len(pitches) >= 4:
                pitches = [pitches[-2] - 12] + pitches[:-2] + [pitches[-1]]
            pitches = [p for p in pitches if 0 <= p <= 127]

            c_start = start_beat_0 + idx * chord_dur_beats
            if rhythm == "whole":
                hits = [(0.0, chord_dur_beats * 0.94, velocity)]
            elif rhythm == "half":
                half = chord_dur_beats * 0.5
                hits = [(0.0, half * 0.92, velocity), (half, half * 0.92, max(1, velocity - 8))]
            elif rhythm == "lofi_syncopated":
                hits = [
                    (0.0, min(1.4, chord_dur_beats * 0.45), velocity),
                    (min(1.5, chord_dur_beats * 0.375), min(1.2, chord_dur_beats * 0.35), max(1, velocity - 10)),
                    (min(2.75, chord_dur_beats * 0.7), max(0.5, chord_dur_beats * 0.28), max(1, velocity - 6)),
                ]
            elif rhythm in ("arpeggio_up", "arpeggio_down"):
                arp_pitches = pitches if rhythm == "arpeggio_up" else list(reversed(pitches))
                step = 0.5
                steps = max(1, int(round(chord_dur_beats / step)))
                for s_i in range(steps):
                    p = arp_pitches[s_i % len(arp_pitches)]
                    generated.append(
                        Note(
                            id=f"ch_{uuid.uuid4().hex[:6]}_{idx}_{s_i}",
                            pitch=p,
                            start_beat=round(c_start + s_i * step, 4),
                            duration_beats=step * 1.25,
                            velocity=max(1, velocity - (6 if s_i % 2 else 0)),
                        )
                    )
                continue
            else:
                hits = [(0.0, chord_dur_beats * 0.94, velocity)]

            for h_i, (off, dur, vel) in enumerate(hits):
                if off >= chord_dur_beats:
                    continue
                for p_i, p in enumerate(pitches):
                    generated.append(
                        Note(
                            id=f"ch_{uuid.uuid4().hex[:6]}_{idx}_{h_i}_{p_i}",
                            pitch=p,
                            start_beat=round(c_start + off, 4),
                            duration_beats=round(min(dur, chord_dur_beats - off), 4),
                            velocity=vel,
                        )
                    )

        added, viols = _apply_note_additions(proj, trk, generated)
        trk.notes.extend(added)
        return {
            "ok": True,
            "track_id": track_id,
            "chords_entered": chords,
            "notes_added": len(added),
            "constraint_warnings": viols,
        }
    except Exception as exc:
        return _err("CHORD_ERROR", str(exc))


@mcp.tool()
def compose_drum_groove(
    track_id: str,
    style: Literal["lofi_chill", "lofi_sparse", "pop_basic", "four_on_floor"] = "lofi_chill",
    start_bar: int = 1,
    num_bars: int = 4,
    velocity_scale: float = 1.0,
    clear_range: bool = False,
    project_id: str | None = None,
) -> dict[str, Any]:
    """Generate a musical drum groove pattern across a bar range."""
    try:
        proj = store.get(project_id)
        trk = _find_track(proj, track_id)
        bpb = proj.time_signature.beats_per_bar
        store.push_undo(proj.id)

        if clear_range:
            lo = (start_bar - 1) * bpb
            hi = (start_bar - 1 + num_bars) * bpb
            trk.notes = [n for n in trk.notes if not (lo <= n.start_beat < hi)]

        new_notes = generate_drum_pattern_notes(
            style=style,
            start_bar=start_bar,
            num_bars=num_bars,
            beats_per_bar=bpb,
            velocity_scale=velocity_scale,
            id_prefix=f"drm_{uuid.uuid4().hex[:4]}",
        )
        trk.notes.extend(new_notes)
        return {"ok": True, "track_id": track_id, "style": style, "notes_added": len(new_notes)}
    except Exception as exc:
        return _err("DRUM_GROOVE_ERROR", str(exc))


@mcp.tool()
def compose_arpeggio(
    track_id: str,
    chords: list[str],
    start_bar: int = 1,
    bars_per_chord: float = 1.0,
    octave: int = 4,
    pattern: Literal["up", "down", "up_down", "down_up", "broken", "random"] = "up_down",
    subdivision: float = 0.5,
    octaves: int = 1,
    gate: float = 0.9,
    velocity: int = 82,
    clear_range: bool = False,
    project_id: str | None = None,
) -> dict[str, Any]:
    """Generate a musical arpeggio across a chord progression with pattern, subdivision, octave span, and gate control."""
    try:
        proj = store.get(project_id)
        trk = _find_track(proj, track_id)
        bpb = proj.time_signature.beats_per_bar
        store.push_undo(proj.id)

        if clear_range:
            lo = (start_bar - 1) * bpb
            hi = lo + len(chords) * bars_per_chord * bpb
            trk.notes = [n for n in trk.notes if not (lo <= n.start_beat < hi)]

        gen = generate_arpeggio_notes(
            chords=chords,
            start_bar=start_bar,
            bars_per_chord=bars_per_chord,
            beats_per_bar=bpb,
            octave=octave,
            pattern=pattern,
            subdivision=subdivision,
            octaves=octaves,
            gate=gate,
            velocity=velocity,
            seed=proj.seed,
            id_prefix=f"arp_{uuid.uuid4().hex[:4]}",
        )
        added, viols = _apply_note_additions(proj, trk, gen)
        trk.notes.extend(added)
        return {
            "ok": True,
            "track_id": track_id,
            "pattern": pattern,
            "notes_added": len(added),
            "constraint_warnings": viols,
        }
    except Exception as exc:
        return _err("ARPEGGIO_ERROR", str(exc))


@mcp.tool()
def compose_motif_variation(
    track_id: str,
    source_start_bar: int,
    source_end_bar: int,
    target_bar: int,
    variation_type: Literal["ending_change", "octave_shift", "rhythmic_variation", "invert", "embellish"] = "ending_change",
    octave_shift: int = 1,
    clear_target: bool = True,
    project_id: str | None = None,
) -> dict[str, Any]:
    """Create a musical motif variation from [source_start_bar, source_end_bar] and place it at target_bar."""
    try:
        proj = store.get(project_id)
        trk = _find_track(proj, track_id)
        bpb = proj.time_signature.beats_per_bar
        if source_start_bar < 1 or source_end_bar < source_start_bar or target_bar < 1:
            return _err("INVALID_BAR_RANGE", "source_start_bar <= source_end_bar and all bar numbers must be >= 1")
        store.push_undo(proj.id)

        span_bars = source_end_bar - source_start_bar + 1
        varied = vary_motif_notes(
            trk.notes,
            source_start_bar=source_start_bar,
            source_end_bar=source_end_bar,
            target_bar=target_bar,
            beats_per_bar=bpb,
            variation_type=variation_type,
            key=proj.key,
            scale=proj.scale,
            octave_shift=octave_shift,
            seed=proj.seed,
            id_prefix=f"var_{uuid.uuid4().hex[:4]}",
        )
        if clear_target:
            t_lo = (target_bar - 1) * bpb
            t_hi = (target_bar - 1 + span_bars) * bpb
            trk.notes = [n for n in trk.notes if not (t_lo <= n.start_beat < t_hi)]

        added, viols = _apply_note_additions(proj, trk, varied)
        trk.notes.extend(added)
        return {
            "ok": True,
            "track_id": track_id,
            "variation_type": variation_type,
            "target_bar": target_bar,
            "notes_added": len(added),
            "constraint_warnings": viols,
        }
    except Exception as exc:
        return _err("MOTIF_VARIATION_ERROR", str(exc))


@mcp.tool()
def compose_section_duplicate_and_vary(
    source_start_bar: int,
    source_end_bar: int,
    target_start_bar: int,
    new_section_name: str | None = None,
    include_tracks: list[str] | None = None,
    exclude_tracks: list[str] | None = None,
    octave_lift_tracks: list[str] | None = None,
    velocity_delta: int = 0,
    add_drum_fill: bool = True,
    vary_melody_ending: bool = True,
    clear_target: bool = True,
    project_id: str | None = None,
) -> dict[str, Any]:
    """Duplicate a multi-track section to target_start_bar and apply arrangement variations (layer filtering, octave lift, velocity shift, drum fill, melody ending turnaround)."""
    try:
        proj = store.get(project_id)
        bpb = proj.time_signature.beats_per_bar
        if source_start_bar < 1 or source_end_bar < source_start_bar or target_start_bar < 1:
            return _err("INVALID_BAR_RANGE", "Invalid source/target bar range")
        store.push_undo(proj.id)

        span_bars = source_end_bar - source_start_bar + 1
        target_end_bar = target_start_bar + span_bars - 1
        if target_end_bar > proj.length_bars:
            if target_end_bar > MAX_PROJECT_BARS:
                return _err("INVALID_LENGTH", f"Target exceeds MAX_PROJECT_BARS ({MAX_PROJECT_BARS})")
            proj.length_bars = target_end_bar

        lo = (source_start_bar - 1) * bpb
        hi = source_end_bar * bpb
        t_lo = (target_start_bar - 1) * bpb
        t_hi = target_end_bar * bpb
        shift = (target_start_bar - source_start_bar) * bpb

        inc_set = set(include_tracks) if include_tracks else None
        exc_set = set(exclude_tracks or [])
        lift_set = set(octave_lift_tracks or [])

        modified_tracks: dict[str, int] = {}
        for trk in proj.tracks:
            if inc_set is not None and trk.id not in inc_set:
                continue
            if trk.id in exc_set:
                continue
            src_notes = [n for n in trk.notes if lo <= n.start_beat < hi]
            if not src_notes:
                continue

            if clear_target:
                trk.notes = [n for n in trk.notes if not (t_lo <= n.start_beat < t_hi)]

            if vary_melody_ending and trk.role in ("melody", "solo"):
                new_notes = vary_motif_notes(
                    trk.notes + src_notes,
                    source_start_bar=source_start_bar,
                    source_end_bar=source_end_bar,
                    target_bar=target_start_bar,
                    beats_per_bar=bpb,
                    variation_type="ending_change",
                    key=proj.key,
                    scale=proj.scale,
                    seed=proj.seed,
                    id_prefix=f"sec_{uuid.uuid4().hex[:4]}",
                )
            else:
                new_notes = [
                    n.model_copy(
                        update={
                            "id": f"sec_{uuid.uuid4().hex[:5]}_{i}",
                            "start_beat": round(n.start_beat + shift, 4),
                        }
                    )
                    for i, n in enumerate(src_notes)
                ]

            if trk.id in lift_set and trk.role != "drums":
                new_notes = [
                    n.model_copy(update={"pitch": min(127, n.pitch + 12)})
                    for n in new_notes
                ]
            if velocity_delta != 0:
                new_notes = [
                    n.model_copy(update={"velocity": int(max(1, min(127, n.velocity + velocity_delta)))})
                    for n in new_notes
                ]

            if add_drum_fill and trk.role == "drums" and bpb >= 4.0:
                last_bar_start = (target_end_bar - 1) * bpb
                for f_i, (off, dname, fvel) in enumerate(
                    [(3.0, "snare", 86), (3.25, "tom_high", 84), (3.5, "tom_mid", 88), (3.75, "tom_low", 94)]
                ):
                    new_notes.append(
                        Note(
                            id=f"fill_{uuid.uuid4().hex[:5]}_{f_i}",
                            pitch=DRUM_PITCH_MAP[dname],
                            start_beat=round(last_bar_start + off, 4),
                            duration_beats=0.2,
                            velocity=int(max(1, min(127, fvel + velocity_delta))),
                        )
                    )

            added, _ = _apply_note_additions(proj, trk, new_notes)
            trk.notes.extend(added)
            modified_tracks[trk.id] = len(added)

        if new_section_name:
            proj.sections = [
                s for s in proj.sections if not (s.start_bar == target_start_bar and s.end_bar == target_end_bar)
            ]
            proj.sections.append(Section(name=new_section_name, start_bar=target_start_bar, end_bar=target_end_bar))
            proj.sections.sort(key=lambda s: s.start_bar)

        return {
            "ok": True,
            "target_range": {"start_bar": target_start_bar, "end_bar": target_end_bar},
            "section_name": new_section_name,
            "modified_tracks": modified_tracks,
        }
    except Exception as exc:
        return _err("SECTION_VARY_ERROR", str(exc))


@mcp.tool()
def track_humanize(
    track_id: str,
    swing: float = 0.15,
    timing_jitter_beats: float = 0.015,
    velocity_jitter: int = 6,
    seed: int | None = None,
    project_id: str | None = None,
) -> dict[str, Any]:
    """Apply deterministic swing, micro-timing jitter, and velocity variation to a track."""
    try:
        proj = store.get(project_id)
        trk = _find_track(proj, track_id)
        store.push_undo(proj.id)
        use_seed = seed if seed is not None else proj.seed
        trk.notes = humanize_notes(
            trk.notes,
            swing=swing,
            timing_jitter_beats=timing_jitter_beats,
            velocity_jitter=velocity_jitter,
            seed=use_seed,
        )
        return {"ok": True, "track_id": track_id, "notes_humanized": len(trk.notes), "swing": swing}
    except Exception as exc:
        return _err("HUMANIZE_ERROR", str(exc))


@mcp.tool()
def render_and_listen(
    mode: Literal["preview", "master"] = "preview",
    start_bar: int = 1,
    end_bar: int | None = None,
    solo_track_ids: list[str] | None = None,
    output_dir: str | None = None,
    wav_filename: str | None = None,
    generate_charts: bool = True,
    spectrogram_filename: str = "spectrogram_waveform.png",
    save_report_json: str | None = None,
    project_id: str | None = None,
) -> dict[str, Any]:
    """Hybrid 'Ear' tool: render audio (preview or 44.1kHz 24-bit master), compute quantitative acoustic & musicality report, and generate PNG visualizations."""
    try:
        proj = store.get(project_id)
        res = renderer.render(
            proj,
            mode=mode,
            start_bar=start_bar,
            end_bar=end_bar,
            solo_track_ids=solo_track_ids,
        )
        out_base = Path(output_dir) if output_dir else (Path(proj.workspace_dir) / "renders" / proj.id)
        out_base.mkdir(parents=True, exist_ok=True)

        wav_name = wav_filename or f"{mode}_bars_{res.start_bar}_{res.end_bar}.wav"
        bit_depth: Literal[16, 24] = 24 if mode == "master" else 16
        wav_path = write_wav(out_base / wav_name, res.master_audio, res.sample_rate, bit_depth=bit_depth)

        report = analyze_render(proj, res)
        charts: dict[str, str] = {}
        if generate_charts:
            charts = generate_visualizations(
                proj,
                res,
                report,
                out_base,
                spectrogram_filename=spectrogram_filename,
            )

        report_path: str | None = None
        if save_report_json:
            rp = Path(save_report_json)
            if not rp.is_absolute():
                rp = out_base / rp
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            report_path = str(rp.resolve())

        return {
            "ok": True,
            "wav_path": str(wav_path.resolve()),
            "charts": charts,
            "report_json_path": report_path,
            "report": report,
        }
    except Exception as exc:
        return _err("RENDER_ERROR", str(exc))


@mcp.tool()
def compare_ear_reports(report_before_path: str, report_after_path: str) -> dict[str, Any]:
    """Compare two saved ear report JSON files (e.g., v1 vs v2) to verify acoustic and musical improvements."""
    try:
        p1, p2 = Path(report_before_path), Path(report_after_path)
        if not p1.exists() or not p2.exists():
            return _err("FILE_NOT_FOUND", f"Report file missing: {p1} or {p2}")
        r1 = json.loads(p1.read_text(encoding="utf-8"))
        r2 = json.loads(p2.read_text(encoding="utf-8"))
        return {
            "ok": True,
            "comparison": {
                "integrated_lufs": {
                    "before": r1["loudness"]["integrated_lufs"],
                    "after": r2["loudness"]["integrated_lufs"],
                    "delta": round(r2["loudness"]["integrated_lufs"] - r1["loudness"]["integrated_lufs"], 2),
                },
                "true_peak_dbtp": {
                    "before": r1["loudness"]["true_peak_dbtp"],
                    "after": r2["loudness"]["true_peak_dbtp"],
                },
                "limiter_max_gr_db": {
                    "before": r1["loudness"]["limiter_max_gr_db"],
                    "after": r2["loudness"]["limiter_max_gr_db"],
                },
                "clipped_samples": {
                    "before": r1["clipping"]["clipped_samples"],
                    "after": r2["clipping"]["clipped_samples"],
                },
                "masking_warnings_count": {
                    "before": len(r1["masking_warnings"]),
                    "after": len(r2["masking_warnings"]),
                },
                "repetition_warnings_count": {
                    "before": len(r1["musicality"]["repetition_warnings"]),
                    "after": len(r2["musicality"]["repetition_warnings"]),
                },
                "section_contrast_warnings_count": {
                    "before": len(r1["musicality"]["section_contrast_warnings"]),
                    "after": len(r2["musicality"]["section_contrast_warnings"]),
                },
                "total_warnings": {
                    "before": len(r1["warnings_summary"]),
                    "after": len(r2["warnings_summary"]),
                },
            },
        }
    except Exception as exc:
        return _err("COMPARE_ERROR", str(exc))


@mcp.tool()
def reference_register_and_analyze(
    path: str,
    reference_id: str | None = None,
) -> dict[str, Any]:
    """Register and analyze a local reference audio (WAV/MP3/etc.) or Standard MIDI (.mid) file, extracting estimated tempo, key, loudness, 7-band spectral profile, and segment energy curve."""
    try:
        info = ref_store.register_and_analyze(path=path, reference_id=reference_id)
        return {"ok": True, **info}
    except ReferenceError as exc:
        return _err(exc.code, exc.message, field="path")
    except Exception as exc:
        return _err("REFERENCE_ERROR", str(exc), field="path")


@mcp.tool()
def reference_list() -> dict[str, Any]:
    """List all registered reference tracks."""
    return {"ok": True, "references": ref_store.list_references()}


@mcp.tool()
def reference_compare(
    reference_id: str,
    mode: Literal["preview", "master"] = "preview",
    start_bar: int = 1,
    end_bar: int | None = None,
    output_dir: str | None = None,
    comparison_image_filename: str = "reference_comparison.png",
    save_report_json: str | None = None,
    project_id: str | None = None,
) -> dict[str, Any]:
    """Compare the current project against a registered reference, returning a quantitative JSON diff report and a spectrum-overlay + stacked-spectrogram comparison PNG."""
    try:
        proj = store.get(project_id)
        res = renderer.render(proj, mode=mode, start_bar=start_bar, end_bar=end_bar)
        proj_report = analyze_render(proj, res)
        out_base = Path(output_dir) if output_dir else (Path(proj.workspace_dir) / "renders" / proj.id)
        comp = ref_store.compare_with_render(
            reference_id=reference_id,
            project=proj,
            render_res=res,
            project_report=proj_report,
            output_dir=out_base,
            comparison_image_filename=comparison_image_filename,
            save_report_json=save_report_json,
        )
        return {"ok": True, **comp}
    except ReferenceError as exc:
        return _err(exc.code, exc.message, field="reference_id")
    except Exception as exc:
        return _err("REFERENCE_COMPARE_ERROR", str(exc))


@mcp.tool()
def export_deliverables(
    output_dir: str,
    export_wav: bool = True,
    wav_filename: str = "master.wav",
    bit_depth: Literal[16, 24] = 24,
    export_stems: bool = False,
    export_mid: bool = True,
    midi_filename: str = "song.mid",
    play_guide_track_id: str | None = None,
    play_guide_filename: str = "play_guide.md",
    project_id: str | None = None,
) -> dict[str, Any]:
    """Export final deliverables: Master WAV, optional Stems WAV, Standard MIDI (.mid), and Restricted-Scale Playing Guide (Markdown)."""
    try:
        proj = store.get(project_id)
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        artifacts: dict[str, Any] = {}

        if export_wav:
            artifacts["master_wav"] = export_master_wav(proj, renderer, out / wav_filename, bit_depth=bit_depth)
        if export_stems:
            artifacts["stems"] = export_stems_wav(proj, renderer, out / "stems", bit_depth=bit_depth)
        if export_mid:
            artifacts["midi"] = export_midi(proj, out / midi_filename)
        if play_guide_track_id:
            artifacts["play_guide"] = export_play_guide(proj, play_guide_track_id, out / play_guide_filename)

        return {"ok": True, "project_id": proj.id, "artifacts": artifacts}
    except Exception as exc:
        return _err("EXPORT_ERROR", str(exc))


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
