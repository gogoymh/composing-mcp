"""Tests for renderer determinism, track caching, 2-stage rendering, exporters, and store history."""

import wave
from pathlib import Path

import mido
import numpy as np

from composing_mcp.exporters import export_master_wav, export_midi, export_play_guide, export_stems_wav
from composing_mcp.models import Note, Project, Section, Track
from composing_mcp.presets import get_preset
from composing_mcp.renderer import MASTER_SR, PREVIEW_SR, ProjectRenderer
from composing_mcp.store import ProjectStore
from composing_mcp.theory import build_instrument_constraints


def _sample_project(tmp_path: Path) -> Project:
    hp = get_preset("handpan")
    t1 = Track(
        id="handpan",
        name="Handpan D Kurd",
        role="solo",
        preset="handpan",
        patch=hp["patch"],
        effects=hp["effects"],
        constraints=build_instrument_constraints("handpan_d_kurd_9"),
        notes=[
            Note(id="n1", pitch=50, start_beat=0.0, duration_beats=1.0, velocity=92),
            Note(id="n2", pitch=57, start_beat=1.0, duration_beats=1.0, velocity=86),
            Note(id="n3", pitch=62, start_beat=2.0, duration_beats=1.0, velocity=90),
            Note(id="n4", pitch=65, start_beat=2.0, duration_beats=1.0, velocity=84),
            Note(id="n5", pitch=69, start_beat=3.0, duration_beats=1.0, velocity=88),
        ],
    )
    return Project(
        id="test_hp",
        name="Test Handpan",
        bpm=84.0,
        key="D",
        scale="minor",
        length_bars=2,
        seed=99,
        sections=[Section(name="Intro", start_bar=1, end_bar=2)],
        tracks=[t1],
        workspace_dir=str(tmp_path),
    )


def test_renderer_determinism_and_caching(tmp_path: Path):
    proj = _sample_project(tmp_path)
    r1 = ProjectRenderer()
    r2 = ProjectRenderer()

    res1 = r1.render(proj, mode="preview", start_bar=1, end_bar=2)
    res2 = r2.render(proj, mode="preview", start_bar=1, end_bar=2)
    assert res1.sample_rate == PREVIEW_SR
    assert np.array_equal(res1.master_audio, res2.master_audio)
    assert res1.cache_misses == ["handpan"]

    # Second render on same renderer hits track cache
    res1_again = r1.render(proj, mode="preview", start_bar=1, end_bar=2)
    assert res1_again.cache_hits == ["handpan"]
    assert res1_again.cache_misses == []
    assert np.array_equal(res1.master_audio, res1_again.master_audio)


def test_exporters_wav_24bit_midi_and_play_guide(tmp_path: Path):
    proj = _sample_project(tmp_path)
    renderer = ProjectRenderer()

    wav_info = export_master_wav(proj, renderer, tmp_path / "master.wav", bit_depth=24)
    assert wav_info["sample_rate"] == MASTER_SR
    with wave.open(wav_info["path"], "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getsampwidth() == 3  # 24-bit PCM
        assert wf.getframerate() == 44100
        assert wf.getnframes() > 44100

    stems_info = export_stems_wav(proj, renderer, tmp_path / "stems", bit_depth=24)
    assert "handpan" in stems_info["stems"]

    mid_info = export_midi(proj, tmp_path / "song.mid")
    mid = mido.MidiFile(mid_info["path"])
    assert len(mid.tracks) == 2

    guide_info = export_play_guide(proj, "handpan", tmp_path / "play_guide.md")
    text = Path(guide_info["path"]).read_text(encoding="utf-8")
    assert "D(D3)" in text
    assert "L + R" in text


def test_store_json_undo_redo_and_snapshots(tmp_path: Path):
    store = ProjectStore()
    proj = _sample_project(tmp_path)
    store.register(proj)

    store.save_snapshot("v1", proj.id)
    store.push_undo(proj.id)
    proj.bpm = 110.0
    assert store.get(proj.id).bpm == 110.0

    restored_undo = store.undo(proj.id)
    assert restored_undo.bpm == 84.0
    restored_redo = store.redo(proj.id)
    assert restored_redo.bpm == 110.0

    restored_snap = store.restore_snapshot("v1", proj.id)
    assert restored_snap.bpm == 84.0

    saved_path = store.save_json(tmp_path / "proj.json", proj.id)
    store2 = ProjectStore()
    loaded = store2.load_json(saved_path)
    assert loaded.id == proj.id
    assert len(loaded.tracks[0].notes) == 5
