"""Music theory utilities: note parsing, scales, chords, constraints, grooves, humanization."""

from __future__ import annotations

import re
from typing import Any
import numpy as np

from .models import Note, PerformanceConstraints, Track


NOTE_NAME_TO_SEMITONE: dict[str, int] = {
    "C": 0, "B#": 0,
    "C#": 1, "Db": 1,
    "D": 2,
    "D#": 3, "Eb": 3,
    "E": 4, "Fb": 4,
    "F": 5, "E#": 5,
    "F#": 6, "Gb": 6,
    "G": 7,
    "G#": 8, "Ab": 8,
    "A": 9,
    "A#": 10, "Bb": 10,
    "B": 11, "Cb": 11,
}

SEMITONE_TO_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
SEMITONE_TO_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

SCALES: dict[str, list[int]] = {
    "major": [0, 2, 4, 5, 7, 9, 11],
    "minor": [0, 2, 3, 5, 7, 8, 10],
    "natural_minor": [0, 2, 3, 5, 7, 8, 10],
    "harmonic_minor": [0, 2, 3, 5, 7, 8, 11],
    "melodic_minor": [0, 2, 3, 5, 7, 9, 11],
    "dorian": [0, 2, 3, 5, 7, 9, 10],
    "phrygian": [0, 1, 3, 5, 7, 8, 10],
    "lydian": [0, 2, 4, 6, 7, 9, 11],
    "mixolydian": [0, 2, 4, 5, 7, 9, 10],
    "pentatonic_major": [0, 2, 4, 7, 9],
    "pentatonic_minor": [0, 3, 5, 7, 10],
    "blues": [0, 3, 5, 6, 7, 10],
    "chromatic": list(range(12)),
}

# Built-in restricted-scale instrument definitions
INSTRUMENT_SCALES: dict[str, dict[str, Any]] = {
    "handpan_d_kurd_9": {
        "name": "D Kurd 9 (Handpan)",
        "notes": ["D3", "A3", "Bb3", "C4", "D4", "E4", "F4", "G4", "A4"],
        "labels": {
            "D3": "D",
            "A3": "1",
            "Bb3": "2",
            "C4": "3",
            "D4": "4",
            "E4": "5",
            "F4": "6",
            "G4": "7",
            "A4": "8",
        },
        "max_simultaneous_notes": 2,
        "min_strike_interval_beats": 0.125,
    },
    "handpan_d_kurd_10": {
        "name": "D Kurd 10 (Handpan)",
        "notes": ["D3", "A3", "Bb3", "C4", "D4", "E4", "F4", "G4", "A4", "C5"],
        "labels": {
            "D3": "D",
            "A3": "1",
            "Bb3": "2",
            "C4": "3",
            "D4": "4",
            "E4": "5",
            "F4": "6",
            "G4": "7",
            "A4": "8",
            "C5": "9",
        },
        "max_simultaneous_notes": 2,
        "min_strike_interval_beats": 0.125,
    },
    "kalimba_c_17": {
        "name": "C Major 17-Key Kalimba",
        "notes": [
            "C4", "D4", "E4", "F4", "G4", "A4", "B4",
            "C5", "D5", "E5", "F5", "G5", "A5", "B5",
            "C6", "D6", "E6",
        ],
        "labels": {
            "C4": "1", "D4": "2", "E4": "3", "F4": "4", "G4": "5", "A4": "6", "B4": "7",
            "C5": "1'", "D5": "2'", "E5": "3'", "F5": "4'", "G5": "5'", "A5": "6'", "B5": "7'",
            "C6": "1''", "D6": "2''", "E6": "3''",
        },
        "max_simultaneous_notes": 2,
        "min_strike_interval_beats": 0.125,
    },
}

CHORD_INTERVALS: dict[str, list[int]] = {
    "": [0, 4, 7],
    "maj": [0, 4, 7],
    "m": [0, 3, 7],
    "min": [0, 3, 7],
    "dim": [0, 3, 6],
    "aug": [0, 4, 8],
    "sus2": [0, 2, 7],
    "sus4": [0, 5, 7],
    "5": [0, 7],
    "6": [0, 4, 7, 9],
    "m6": [0, 3, 7, 9],
    "7": [0, 4, 7, 10],
    "maj7": [0, 4, 7, 11],
    "m7": [0, 3, 7, 10],
    "min7": [0, 3, 7, 10],
    "m7b5": [0, 3, 6, 10],
    "dim7": [0, 3, 6, 9],
    "9": [0, 4, 7, 10, 14],
    "maj9": [0, 4, 7, 11, 14],
    "m9": [0, 3, 7, 10, 14],
    "add9": [0, 4, 7, 14],
    "madd9": [0, 3, 7, 14],
}

# Standard General MIDI drum note mapping used by our drum synth
DRUM_PITCH_MAP: dict[str, int] = {
    "kick": 36,
    "rim": 37,
    "snare": 38,
    "clap": 39,
    "tom_low": 41,
    "hihat_closed": 42,
    "tom_mid": 45,
    "hihat_open": 46,
    "tom_high": 48,
    "crash": 49,
    "ride": 51,
    "shaker": 70,
}

_NOTE_RE = re.compile(r"^([A-Ga-g])([#b]?)(-?\d)$")
_CHORD_RE = re.compile(r"^([A-Ga-g][#b]?)([a-zA-Z0-9]*)(?:/([A-Ga-g][#b]?))?$")


def note_name_to_midi(name: str) -> int:
    """Convert note name like 'D3', 'Bb3', 'C#4' to MIDI pitch (0..127)."""
    s = name.strip()
    m = _NOTE_RE.match(s)
    if not m:
        raise ValueError(f"Invalid note name: '{name}'. Expected format like 'D3', 'Bb3', 'C#4'.")
    letter = m.group(1).upper()
    accidental = m.group(2)
    octave = int(m.group(3))
    key = f"{letter}{accidental}"
    if key not in NOTE_NAME_TO_SEMITONE:
        raise ValueError(f"Unknown note pitch class: '{key}'")
    midi = (octave + 1) * 12 + NOTE_NAME_TO_SEMITONE[key]
    if not (0 <= midi <= 127):
        raise ValueError(f"Note '{name}' maps to MIDI {midi}, outside 0..127")
    return midi


def parse_pitch(pitch: int | str) -> int:
    """Parse either an integer MIDI pitch or note name string."""
    if isinstance(pitch, int):
        if not (0 <= pitch <= 127):
            raise ValueError(f"MIDI pitch {pitch} out of range 0..127")
        return pitch
    if isinstance(pitch, str):
        if pitch.strip().lstrip("-").isdigit():
            val = int(pitch.strip())
            if not (0 <= val <= 127):
                raise ValueError(f"MIDI pitch {val} out of range 0..127")
            return val
        return note_name_to_midi(pitch)
    raise ValueError(f"Unsupported pitch value: {pitch!r}")


def midi_to_note_name(midi: int, use_flats: bool = True) -> str:
    """Convert MIDI pitch (0..127) to note name (e.g., 50 -> 'D3', 58 -> 'Bb3')."""
    if not (0 <= midi <= 127):
        raise ValueError(f"MIDI pitch {midi} out of range 0..127")
    octave = (midi // 12) - 1
    names = SEMITONE_TO_FLAT if use_flats else SEMITONE_TO_SHARP
    return f"{names[midi % 12]}{octave}"


def midi_to_hz(midi: float | np.ndarray) -> float | np.ndarray:
    """Convert MIDI note number(s) to frequency in Hz (A4=440Hz)."""
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def get_scale_pitch_classes(key: str, scale: str) -> set[int]:
    """Return set of pitch classes (0..11) for a key and scale name."""
    root_key = key.strip()
    if root_key not in NOTE_NAME_TO_SEMITONE:
        raise ValueError(f"Unknown key: '{key}'")
    scale_key = scale.strip().lower()
    if scale_key not in SCALES:
        raise ValueError(f"Unknown scale: '{scale}'. Available: {sorted(SCALES.keys())}")
    root = NOTE_NAME_TO_SEMITONE[root_key]
    return {(root + iv) % 12 for iv in SCALES[scale_key]}


def build_instrument_constraints(preset_scale: str) -> PerformanceConstraints:
    """Build PerformanceConstraints from a named instrument scale like 'handpan_d_kurd_9'."""
    key = preset_scale.strip().lower()
    if key not in INSTRUMENT_SCALES:
        raise ValueError(
            f"Unknown instrument scale '{preset_scale}'. Available: {sorted(INSTRUMENT_SCALES.keys())}"
        )
    spec = INSTRUMENT_SCALES[key]
    pitches = [note_name_to_midi(n) for n in spec["notes"]]
    labels = {note_name_to_midi(n): lbl for n, lbl in spec["labels"].items()}
    return PerformanceConstraints(
        allowed_notes=pitches,
        allowed_note_labels=labels,
        constraint_mode="reject",
        max_simultaneous_notes=spec["max_simultaneous_notes"],
        min_strike_interval_beats=spec["min_strike_interval_beats"],
    )


def parse_chord_symbol(symbol: str, base_octave: int = 3) -> list[int]:
    """Parse a chord symbol like 'Dm7', 'Bbmaj7', 'G7/B' into MIDI pitches."""
    m = _CHORD_RE.match(symbol.strip())
    if not m:
        raise ValueError(f"Invalid chord symbol: '{symbol}'")
    root_str = m.group(1)[0].upper() + m.group(1)[1:]
    quality = m.group(2)
    bass_str = m.group(3)
    if root_str not in NOTE_NAME_TO_SEMITONE:
        raise ValueError(f"Unknown chord root: '{root_str}'")
    if quality not in CHORD_INTERVALS:
        raise ValueError(
            f"Unknown chord quality '{quality}' in '{symbol}'. Supported: {sorted(CHORD_INTERVALS.keys())}"
        )
    root_midi = (base_octave + 1) * 12 + NOTE_NAME_TO_SEMITONE[root_str]
    pitches = [root_midi + iv for iv in CHORD_INTERVALS[quality]]
    if bass_str:
        b_key = bass_str[0].upper() + bass_str[1:]
        if b_key in NOTE_NAME_TO_SEMITONE:
            bass_midi = base_octave * 12 + NOTE_NAME_TO_SEMITONE[b_key]
            if bass_midi < pitches[0]:
                pitches = [bass_midi] + pitches
    return [p for p in pitches if 0 <= p <= 127]


def snap_pitch_to_allowed(pitch: int, allowed_notes: list[int]) -> int:
    """Snap a MIDI pitch to the closest allowed note."""
    return min(allowed_notes, key=lambda a: (abs(a - pitch), a))


def validate_track_constraints(
    notes: list[Note],
    constraints: PerformanceConstraints | None,
    simultaneous_tolerance_beats: float = 0.02,
) -> list[dict[str, Any]]:
    """Validate notes against allowed_notes, max_simultaneous_notes, and min_strike_interval_beats."""
    if constraints is None:
        return []
    violations: list[dict[str, Any]] = []

    if constraints.allowed_notes is not None:
        allowed_set = set(constraints.allowed_notes)
        for n in notes:
            if n.pitch not in allowed_set:
                violations.append(
                    {
                        "type": "disallowed_note",
                        "note_id": n.id,
                        "pitch": n.pitch,
                        "note_name": midi_to_note_name(n.pitch),
                        "start_beat": n.start_beat,
                        "message": f"Pitch {midi_to_note_name(n.pitch)} ({n.pitch}) is outside allowed_notes",
                    }
                )

    if not notes:
        return violations

    # Group strikes by onset within simultaneous_tolerance_beats
    sorted_notes = sorted(notes, key=lambda x: (x.start_beat, x.pitch))
    groups: list[list[Note]] = []
    for n in sorted_notes:
        if not groups or (n.start_beat - groups[-1][0].start_beat) > simultaneous_tolerance_beats:
            groups.append([n])
        else:
            groups[-1].append(n)

    if constraints.max_simultaneous_notes is not None:
        for grp in groups:
            if len(grp) > constraints.max_simultaneous_notes:
                violations.append(
                    {
                        "type": "max_simultaneous_exceeded",
                        "start_beat": grp[0].start_beat,
                        "count": len(grp),
                        "limit": constraints.max_simultaneous_notes,
                        "note_ids": [n.id for n in grp],
                        "message": (
                            f"{len(grp)} simultaneous notes at beat {grp[0].start_beat:.3f} "
                            f"exceeds limit {constraints.max_simultaneous_notes}"
                        ),
                    }
                )

    if constraints.min_strike_interval_beats is not None and len(groups) > 1:
        for prev_grp, curr_grp in zip(groups, groups[1:]):
            dt = curr_grp[0].start_beat - prev_grp[0].start_beat
            if dt < constraints.min_strike_interval_beats - 1e-6:
                violations.append(
                    {
                        "type": "min_strike_interval_violated",
                        "start_beat": curr_grp[0].start_beat,
                        "interval_beats": round(dt, 4),
                        "limit_beats": constraints.min_strike_interval_beats,
                        "note_ids": [n.id for n in curr_grp],
                        "message": (
                            f"Strike interval {dt:.4f} beats at beat {curr_grp[0].start_beat:.3f} "
                            f"is faster than limit {constraints.min_strike_interval_beats}"
                        ),
                    }
                )

    return violations


def generate_drum_pattern_notes(
    style: str,
    start_bar: int,
    num_bars: int,
    beats_per_bar: float = 4.0,
    velocity_scale: float = 1.0,
    id_prefix: str = "drm",
) -> list[Note]:
    """Generate musical drum groove notes for a given style and bar range."""
    style_key = style.strip().lower()
    # Patterns defined as list of (drum_name, beat_in_bar, velocity, duration)
    patterns: dict[str, list[tuple[str, float, int, float]]] = {
        "lofi_chill": [
            ("kick", 0.0, 98, 0.25),
            ("kick", 1.75, 76, 0.25),
            ("kick", 2.5, 86, 0.25),
            ("snare", 1.0, 88, 0.25),
            ("snare", 3.0, 92, 0.25),
            ("rim", 3.75, 58, 0.15),
            ("hihat_closed", 0.0, 62, 0.15),
            ("hihat_closed", 0.5, 48, 0.15),
            ("hihat_closed", 1.0, 64, 0.15),
            ("hihat_closed", 1.5, 46, 0.15),
            ("hihat_closed", 2.0, 60, 0.15),
            ("hihat_closed", 2.5, 48, 0.15),
            ("hihat_closed", 3.0, 64, 0.15),
            ("hihat_open", 3.5, 56, 0.4),
        ],
        "lofi_sparse": [
            ("kick", 0.0, 92, 0.25),
            ("kick", 2.5, 80, 0.25),
            ("rim", 1.0, 74, 0.2),
            ("snare", 3.0, 82, 0.25),
            ("hihat_closed", 0.5, 44, 0.15),
            ("hihat_closed", 1.5, 42, 0.15),
            ("hihat_closed", 2.5, 44, 0.15),
            ("hihat_closed", 3.5, 46, 0.15),
        ],
        "pop_basic": [
            ("kick", 0.0, 106, 0.25),
            ("kick", 2.0, 100, 0.25),
            ("kick", 2.5, 82, 0.25),
            ("snare", 1.0, 102, 0.25),
            ("snare", 3.0, 104, 0.25),
            ("hihat_closed", 0.0, 70, 0.15),
            ("hihat_closed", 0.5, 55, 0.15),
            ("hihat_closed", 1.0, 72, 0.15),
            ("hihat_closed", 1.5, 55, 0.15),
            ("hihat_closed", 2.0, 70, 0.15),
            ("hihat_closed", 2.5, 55, 0.15),
            ("hihat_closed", 3.0, 72, 0.15),
            ("hihat_open", 3.5, 68, 0.35),
        ],
        "four_on_floor": [
            ("kick", 0.0, 110, 0.25),
            ("kick", 1.0, 106, 0.25),
            ("kick", 2.0, 108, 0.25),
            ("kick", 3.0, 106, 0.25),
            ("clap", 1.0, 92, 0.2),
            ("clap", 3.0, 94, 0.2),
            ("hihat_closed", 0.5, 74, 0.2),
            ("hihat_closed", 1.5, 74, 0.2),
            ("hihat_closed", 2.5, 74, 0.2),
            ("hihat_open", 3.5, 78, 0.35),
        ],
    }
    if style_key not in patterns:
        raise ValueError(f"Unknown drum style '{style}'. Available: {sorted(patterns.keys())}")

    base_pat = patterns[style_key]
    out: list[Note] = []
    idx = 0
    for bar_offset in range(num_bars):
        bar_start = (start_bar - 1 + bar_offset) * beats_per_bar
        for drum_name, beat_in_bar, vel, dur in base_pat:
            if beat_in_bar >= beats_per_bar:
                continue
            v = int(np.clip(round(vel * velocity_scale), 1, 127))
            out.append(
                Note(
                    id=f"{id_prefix}_{idx}",
                    pitch=DRUM_PITCH_MAP[drum_name],
                    start_beat=round(bar_start + beat_in_bar, 4),
                    duration_beats=dur,
                    velocity=v,
                )
            )
            idx += 1
        # Add subtle fill on every 4th bar
        if (bar_offset + 1) % 4 == 0 and beats_per_bar >= 4.0:
            for fill_beat, fill_drum, fill_vel in [
                (3.25, "snare", 68),
                (3.5, "tom_mid", 74),
                (3.75, "tom_low", 80),
            ]:
                out.append(
                    Note(
                        id=f"{id_prefix}_{idx}",
                        pitch=DRUM_PITCH_MAP[fill_drum],
                        start_beat=round(bar_start + fill_beat, 4),
                        duration_beats=0.2,
                        velocity=int(np.clip(round(fill_vel * velocity_scale), 1, 127)),
                    )
                )
                idx += 1
    return out


def humanize_notes(
    notes: list[Note],
    swing: float = 0.0,
    timing_jitter_beats: float = 0.015,
    velocity_jitter: int = 6,
    seed: int = 42,
) -> list[Note]:
    """Apply swing, subtle timing jitter, and velocity variation deterministically.
    Simultaneous notes (within 0.02 beats) share the same onset shift to preserve two-hand strikes/chords.
    """
    rng = np.random.default_rng(seed)
    onset_shifts: dict[int, float] = {}
    result: list[Note] = []
    for n in notes:
        sb = n.start_beat
        bucket = int(round(sb / 0.02))
        if bucket not in onset_shifts:
            shift = 0.0
            frac = sb - np.floor(sb)
            if swing > 0.0 and abs(frac - 0.5) < 0.06:
                shift += swing * 0.1667
            if timing_jitter_beats > 0.0:
                shift += float(rng.uniform(-timing_jitter_beats, timing_jitter_beats))
            onset_shifts[bucket] = shift
        new_sb = max(0.0, sb + onset_shifts[bucket])
        vel = n.velocity
        if velocity_jitter > 0:
            vel = int(np.clip(vel + int(rng.integers(-velocity_jitter, velocity_jitter + 1)), 1, 127))
        result.append(n.model_copy(update={"start_beat": round(new_sb, 4), "velocity": vel}))
    return result
