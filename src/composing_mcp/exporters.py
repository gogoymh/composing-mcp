"""Exporters: Master WAV, Stems WAV, Standard MIDI (.mid), and Restricted-Scale Playing Guide (Markdown)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import mido

from .models import Project, Track
from .renderer import ProjectRenderer, write_wav
from .theory import midi_to_note_name


def export_master_wav(
    project: Project,
    renderer: ProjectRenderer,
    output_path: str | Path,
    bit_depth: Literal[16, 24] = 24,
) -> dict:
    """Render and export full master WAV at 44.1kHz."""
    res = renderer.render(project, mode="master", start_bar=1, end_bar=project.length_bars)
    saved = write_wav(output_path, res.master_audio, res.sample_rate, bit_depth=bit_depth)
    return {
        "path": str(saved.resolve()),
        "sample_rate": res.sample_rate,
        "bit_depth": bit_depth,
        "duration_sec": round(res.master_audio.shape[0] / res.sample_rate, 3),
        "master_stats": res.master_stats,
    }


def export_stems_wav(
    project: Project,
    renderer: ProjectRenderer,
    output_dir: str | Path,
    bit_depth: Literal[16, 24] = 24,
    include_muted: bool = False,
) -> dict:
    """Render and export per-track stereo stems as WAV files."""
    solo_ids = [t.id for t in project.tracks] if include_muted else None
    res = renderer.render(
        project,
        mode="master",
        start_bar=1,
        end_bar=project.length_bars,
        solo_track_ids=solo_ids,
    )
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    for tid, stem_audio in res.track_audios.items():
        safe_name = "".join(c if (c.isalnum() or c in ("-", "_")) else "_" for c in tid).strip("_") or "track"
        p = write_wav(out_dir / f"{safe_name}.wav", stem_audio, res.sample_rate, bit_depth=bit_depth)
        files[tid] = str(p.resolve())
    return {
        "output_dir": str(out_dir.resolve()),
        "sample_rate": res.sample_rate,
        "bit_depth": bit_depth,
        "duration_sec": round(res.master_audio.shape[0] / res.sample_rate, 3),
        "stem_count": len(files),
        "stems": files,
    }


def export_midi(project: Project, output_path: str | Path, ticks_per_beat: int = 480) -> dict:
    """Export project tracks, tempo, time signature, and notes to Standard MIDI (.mid)."""
    mid = mido.MidiFile(ticks_per_beat=ticks_per_beat, type=1)
    # Conductor track (track 0)
    meta_track = mido.MidiTrack()
    meta_track.append(mido.MetaMessage("track_name", name=project.name, time=0))
    meta_track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(project.bpm), time=0))
    meta_track.append(
        mido.MetaMessage(
            "time_signature",
            numerator=project.time_signature.numerator,
            denominator=project.time_signature.denominator,
            time=0,
        )
    )
    meta_track.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(meta_track)

    non_drum_ch = 0
    for track in project.tracks:
        if track.mute:
            continue
        mt = mido.MidiTrack()
        mt.append(mido.MetaMessage("track_name", name=track.name, time=0))
        if track.role == "drums":
            channel = 9
        else:
            channel = non_drum_ch if non_drum_ch < 9 else non_drum_ch + 1
            non_drum_ch = (non_drum_ch + 1) % 15

        events: list[tuple[int, int, mido.Message]] = []
        for n in track.notes:
            on_tick = max(0, int(round(n.start_beat * ticks_per_beat)))
            off_tick = max(on_tick + 1, int(round((n.start_beat + n.duration_beats) * ticks_per_beat)))
            # Sort note_off (priority 0) before note_on (priority 1) at identical ticks
            events.append((on_tick, 1, mido.Message("note_on", note=n.pitch, velocity=n.velocity, channel=channel)))
            events.append((off_tick, 0, mido.Message("note_off", note=n.pitch, velocity=0, channel=channel)))

        events.sort(key=lambda e: (e[0], e[1]))
        prev_tick = 0
        for tick, _, msg in events:
            delta = max(0, tick - prev_tick)
            mt.append(msg.copy(time=delta))
            prev_tick = tick
        mt.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks.append(mt)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(out_path))
    return {
        "path": str(out_path.resolve()),
        "tracks_exported": len(mid.tracks) - 1,
        "ticks_per_beat": ticks_per_beat,
    }


def export_play_guide(
    project: Project,
    track_id: str,
    output_path: str | Path,
) -> dict:
    """Export a human-readable Markdown playing guide for restricted-scale instruments (handpan, kalimba, etc.)."""
    track: Track | None = next((t for t in project.tracks if t.id == track_id), None)
    if track is None:
        raise ValueError(f"Track '{track_id}' not found")

    bpb = project.time_signature.beats_per_bar
    constraints = track.constraints or project.project_constraints
    labels: dict[int, str] = {}
    if constraints and constraints.allowed_note_labels:
        labels = dict(constraints.allowed_note_labels)
    elif constraints and constraints.allowed_notes:
        for i, p in enumerate(sorted(constraints.allowed_notes)):
            labels[p] = "D" if i == 0 else str(i)

    def _note_label(pitch: int) -> str:
        lbl = labels.get(pitch)
        name = midi_to_note_name(pitch, use_flats=True)
        return f"{lbl}({name})" if lbl else name

    # Group notes by bar and assign natural alternating R/L hand recommendations if not already annotated
    section_by_bar: dict[int, str] = {}
    for sec in project.sections:
        for b in range(sec.start_bar, sec.end_bar + 1):
            section_by_bar[b] = sec.name

    sorted_notes = sorted(track.notes, key=lambda n: (n.start_beat, n.pitch))
    # Group simultaneous strikes
    groups: list[list] = []
    for n in sorted_notes:
        if not groups or abs(n.start_beat - groups[-1][0].start_beat) > 0.025:
            groups.append([n])
        else:
            groups[-1].append(n)

    lines: list[str] = [
        f"# {project.name} — 연주 가이드 ({track.name})",
        "",
        f"- **템포**: {project.bpm:.1f} BPM | **박자**: {project.time_signature.numerator}/{project.time_signature.denominator} | **길이**: {project.length_bars}마디",
        f"- **조성**: {project.key} {project.scale}",
    ]
    if constraints and constraints.allowed_notes:
        mapping_str = ", ".join(_note_label(p) for p in sorted(constraints.allowed_notes))
        lines.append(f"- **사용 음계 ({len(constraints.allowed_notes)}음)**: {mapping_str}")
    if constraints and constraints.max_simultaneous_notes:
        lines.append(f"- **연주 제약**: 최대 동시 타격 {constraints.max_simultaneous_notes}음")
    lines.append("")
    lines.append("## 마디별 연주 패턴")
    lines.append("")
    lines.append("| 마디 | 섹션 | 박자 위치 | 음 번호(음명) | 권장 손 | 강약(Vel) |")
    lines.append("|---:|---|---|---|---|---|")

    last_hand = "L"
    prev_section = ""
    for grp in groups:
        beat = grp[0].start_beat
        bar = int(beat // bpb) + 1
        beat_in_bar = (beat % bpb) + 1.0
        sec_name = section_by_bar.get(bar, "-")
        sec_display = sec_name if sec_name != prev_section else ""
        prev_section = sec_name

        if len(grp) == 2:
            # Two-hand simultaneous strike: lower note on L (or Ding), higher note on R
            p_low, p_high = sorted(grp, key=lambda x: x.pitch)
            note_str = f"{_note_label(p_low.pitch)} + {_note_label(p_high.pitch)}"
            hand_str = "L + R"
            vel_str = f"{p_low.velocity}/{p_high.velocity}"
            last_hand = "R"
        else:
            n = grp[0]
            note_str = _note_label(n.pitch)
            if n.hand in ("L", "R"):
                hand_str = n.hand
                last_hand = n.hand
            else:
                # Alternate hands naturally
                hand_str = "R" if last_hand == "L" else "L"
                last_hand = hand_str
            vel_str = str(n.velocity)

        lines.append(f"| {bar} | {sec_display} | {beat_in_bar:.2f} | {note_str} | {hand_str} | {vel_str} |")

    lines.append("")
    lines.append("## 연주 팁")
    lines.append("- 동시 타격(`L + R`)은 낮은 음(또는 Ding)을 왼손, 높은 음을 오른손으로 가볍게 튕겨 울림을 살립니다.")
    lines.append("- 강약(Vel)이 낮은 음(60 이하)은 고스트 노트처럼 부드럽게 터치해 여백과 호흡을 만듭니다.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "path": str(out_path.resolve()),
        "track_id": track_id,
        "total_strikes": len(groups),
        "total_notes": len(sorted_notes),
    }
