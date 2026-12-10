"""Tests for music theory, custom scales, and physical playability constraints."""

import pytest

from composing_mcp.models import Note, PerformanceConstraints
from composing_mcp.theory import (
    build_instrument_constraints,
    generate_drum_pattern_notes,
    humanize_notes,
    midi_to_note_name,
    note_name_to_midi,
    parse_chord_symbol,
    snap_pitch_to_allowed,
    validate_track_constraints,
)


def test_note_name_roundtrip():
    assert note_name_to_midi("D3") == 50
    assert note_name_to_midi("Bb3") == 58
    assert note_name_to_midi("A4") == 69
    assert midi_to_note_name(50) == "D3"
    assert midi_to_note_name(58, use_flats=True) == "Bb3"
    with pytest.raises(ValueError):
        note_name_to_midi("H4")


def test_chord_parsing():
    dm7 = parse_chord_symbol("Dm7", base_octave=3)
    assert dm7 == [50, 53, 57, 60]
    cmaj7 = parse_chord_symbol("Cmaj7", base_octave=4)
    assert cmaj7 == [60, 64, 67, 71]


def test_handpan_d_kurd_constraints():
    c = build_instrument_constraints("handpan_d_kurd_9")
    assert c.allowed_notes is not None
    assert len(c.allowed_notes) == 9
    assert c.max_simultaneous_notes == 2
    assert c.min_strike_interval_beats == 0.125

    # Valid 2-note strike
    valid_notes = [
        Note(id="n1", pitch=50, start_beat=0.0, duration_beats=1.0, velocity=90),
        Note(id="n2", pitch=57, start_beat=0.0, duration_beats=1.0, velocity=85),
        Note(id="n3", pitch=62, start_beat=0.5, duration_beats=0.5, velocity=88),
    ]
    assert validate_track_constraints(valid_notes, c) == []

    # 3 simultaneous notes violates max_simultaneous_notes=2
    three_notes = valid_notes[:2] + [Note(id="n3b", pitch=62, start_beat=0.0, duration_beats=1.0, velocity=80)]
    viols = validate_track_constraints(three_notes, c)
    assert any(v["type"] == "max_simultaneous_exceeded" for v in viols)

    # Disallowed pitch (Eb4 = 63 not in D Kurd)
    bad_pitch = [Note(id="b1", pitch=63, start_beat=0.0, duration_beats=1.0, velocity=80)]
    viols_p = validate_track_constraints(bad_pitch, c)
    assert any(v["type"] == "disallowed_note" for v in viols_p)
    assert snap_pitch_to_allowed(63, c.allowed_notes) in (62, 64)

    # Too fast strike interval
    fast_notes = [
        Note(id="f1", pitch=50, start_beat=0.0, duration_beats=0.5, velocity=80),
        Note(id="f2", pitch=57, start_beat=0.05, duration_beats=0.5, velocity=80),
    ]
    viols_f = validate_track_constraints(fast_notes, c)
    assert any(v["type"] == "min_strike_interval_violated" for v in viols_f)


def test_drum_groove_and_humanize_determinism():
    notes = generate_drum_pattern_notes("lofi_chill", start_bar=1, num_bars=4)
    assert len(notes) > 20
    h1 = humanize_notes(notes, swing=0.2, timing_jitter_beats=0.015, velocity_jitter=5, seed=123)
    h2 = humanize_notes(notes, swing=0.2, timing_jitter_beats=0.015, velocity_jitter=5, seed=123)
    assert [n.model_dump() for n in h1] == [n.model_dump() for n in h2]
