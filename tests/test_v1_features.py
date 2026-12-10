"""Comprehensive tests for CM-3 v1 features: physical modeling, DSP, automation, arrangement variations, reference comparison, stems, and error guards."""

from __future__ import annotations

import wave
from pathlib import Path

import mido
import numpy as np
import pytest

from composing_mcp.dsp import glue_compressor, saturation, stereo_chorus
from composing_mcp.models import AutomationCurve, AutomationPoint, Note, Project, Section, Track
from composing_mcp.presets import get_preset, list_presets
from composing_mcp.renderer import ProjectRenderer, write_wav
from composing_mcp.server import (
    compose_arpeggio,
    compose_chord_progression,
    compose_drum_groove,
    compose_motif_variation,
    compose_section_duplicate_and_vary,
    export_deliverables,
    mcp,
    notes_edit,
    preset_list,
    project_create,
    project_history_and_storage,
    reference_compare,
    reference_list,
    reference_register_and_analyze,
    render_and_listen,
    synth_tune_patch,
    track_manage,
    track_set_automation,
)
from composing_mcp.synth import synthesize_note


SR = 22050


@pytest.mark.asyncio
async def test_mcp_exposes_all_v1_tools():
    tools = await mcp.list_tools()
    names = {t.name for t in tools}
    for expected in (
        "preset_list",
        "project_create",
        "project_history_and_storage",
        "track_manage",
        "synth_tune_patch",
        "track_set_automation",
        "compose_chord_progression",
        "compose_arpeggio",
        "compose_motif_variation",
        "compose_section_duplicate_and_vary",
        "compose_drum_groove",
        "render_and_listen",
        "reference_register_and_analyze",
        "reference_compare",
        "reference_list",
        "export_deliverables",
    ):
        assert expected in names, f"Missing MCP tool: {expected}"


def test_karplus_strong_physical_modeling_and_full_preset_catalog():
    note = Note(id="ks1", pitch=64, start_beat=0.0, duration_beats=1.0, velocity=100)
    outputs = {}
    for pid in ("pluck", "acoustic_guitar", "concert_harp"):
        patch = get_preset(pid)["patch"]
        assert patch.engine == "pluck"
        audio = synthesize_note(note, patch, 1.0, SR, np.random.default_rng(11))
        assert audio.ndim == 2 and audio.shape[1] == 2
        assert np.all(np.isfinite(audio))
        assert float(np.max(np.abs(audio))) > 0.05
        outputs[pid] = audio

    # Guitar and harp should produce distinct timbres / lengths
    assert not np.allclose(outputs["acoustic_guitar"][:4000], outputs["concert_harp"][:4000])

    # All new catalog presets synthesize cleanly and mood tag search works
    all_presets = list_presets()
    assert len(all_presets) >= 18
    for pid in ("string_pad", "fm_bell", "synth_pluck", "bright_lead", "marimba"):
        patch = get_preset(pid)["patch"]
        audio = synthesize_note(note, patch, 0.75, SR, np.random.default_rng(12))
        assert np.all(np.isfinite(audio)) and float(np.max(np.abs(audio))) > 1e-3

    acoustic_tagged = preset_list(tag="어쿠스틱")["presets"]
    ids = {p["id"] for p in acoustic_tagged}
    assert {"acoustic_guitar", "concert_harp", "handpan"}.issubset(ids)


def test_dsp_warm_drive_chorus_and_glue_compressor():
    t = np.arange(SR, dtype=np.float64) / SR
    sig = np.column_stack([np.sin(2.0 * np.pi * 220.0 * t), np.sin(2.0 * np.pi * 220.0 * t)]) * 0.6

    for mode in ("tape", "tube", "soft"):
        sat = saturation(sig, drive=3.0, mix=0.6, warmth=0.4, mode=mode)
        assert sat.shape == sig.shape and np.all(np.isfinite(sat))
        assert not np.allclose(sat, sig)

    ch = stereo_chorus(sig, SR, rate_hz=0.8, depth_ms=3.5, mix=0.4, feedback=0.2)
    assert ch.shape == sig.shape and np.all(np.isfinite(ch))
    # Quadrature chorus creates stereo difference from mono input
    assert float(np.mean(np.abs(ch[:, 0] - ch[:, 1]))) > 1e-3

    glued, gr_db = glue_compressor(sig, SR, threshold_db=-18.0, ratio=3.0, attack_ms=10.0, release_ms=100.0, knee_db=6.0)
    assert glued.shape == sig.shape and np.all(np.isfinite(glued))
    assert gr_db > 1.5


def test_timeline_automation_curves_filter_and_effects(tmp_path: Path):
    pad_info = get_preset("warm_pad")
    notes = [
        Note(id=f"p{i}", pitch=p, start_beat=0.0, duration_beats=8.0, velocity=96)
        for i, p in enumerate((57, 60, 64, 67))
    ]
    trk = Track(
        id="pad",
        name="Pad",
        role="pad",
        preset="warm_pad",
        patch=pad_info["patch"],
        effects=pad_info["effects"],
        notes=notes,
        automations=[
            AutomationCurve(
                parameter="filter_cutoff",
                interpolation="exponential",
                points=[AutomationPoint(beat=0.0, value=250.0), AutomationPoint(beat=8.0, value=4500.0)],
            ),
            AutomationCurve(
                parameter="filter_resonance",
                interpolation="linear",
                points=[AutomationPoint(beat=0.0, value=0.7), AutomationPoint(beat=8.0, value=3.2)],
            ),
            AutomationCurve(
                parameter="reverb_wet",
                interpolation="exponential",
                points=[AutomationPoint(beat=0.0, value=0.0), AutomationPoint(beat=8.0, value=0.55)],
            ),
            AutomationCurve(
                parameter="volume_db",
                interpolation="exponential",
                points=[AutomationPoint(beat=0.0, value=-12.0), AutomationPoint(beat=8.0, value=-2.0)],
            ),
            AutomationCurve(
                parameter="pan",
                interpolation="linear",
                points=[AutomationPoint(beat=0.0, value=-0.6), AutomationPoint(beat=8.0, value=0.6)],
            ),
        ],
    )
    proj = Project(
        id="auto_test",
        name="Automation Test",
        bpm=100.0,
        key="A",
        scale="minor",
        length_bars=2,
        tracks=[trk],
        workspace_dir=str(tmp_path),
    )

    r = ProjectRenderer()
    res = r.render(proj, mode="preview", start_bar=1, end_bar=2)
    assert np.all(np.isfinite(res.master_audio))
    # Volume/filter swell means second half is clearly louder than initial quarter
    n = res.master_audio.shape[0]
    rms_early = float(np.sqrt(np.mean(res.master_audio[: n // 4] ** 2)))
    rms_late = float(np.sqrt(np.mean(res.master_audio[n // 2 : (3 * n) // 4] ** 2)))
    assert rms_late > rms_early * 1.4

    # Updating filter_cutoff automation invalidates track cache
    trk.automations[0].points[1].value = 1200.0
    res2 = r.render(proj, mode="preview", start_bar=1, end_bar=2)
    assert "pad" in res2.cache_misses
    assert not np.allclose(res.master_audio, res2.master_audio)


def test_mcp_synth_tune_automation_arrangement_history_and_stems(tmp_path: Path):
    pid = "v1_flow"
    assert project_create(
        name="V1 Flow Test",
        project_id=pid,
        bpm=96.0,
        key="A",
        scale="minor",
        length_bars=8,
        workspace_dir=str(tmp_path),
        sections=[{"name": "Verse", "start_bar": 1, "end_bar": 4}],
    )["ok"]

    assert track_manage(action="add", track_id="drums", name="Drums", preset="pop_drums", project_id=pid)["ok"]
    assert track_manage(action="add", track_id="gtr", name="Guitar", preset="acoustic_guitar", project_id=pid)["ok"]
    assert track_manage(action="add", track_id="arp", name="Harp Arp", preset="concert_harp", project_id=pid)["ok"]
    assert track_manage(action="add", track_id="lead", name="Lead", preset="mellow_lead", project_id=pid)["ok"]

    # Custom synth parameter tuning
    tuned = synth_tune_patch(
        track_id="lead",
        params={"filter_cutoff": 2800.0, "filter_resonance": 1.6, "amp_env": {"attack": 0.02}},
        project_id=pid,
    )
    assert tuned["ok"]
    assert tuned["patch"]["filter_cutoff"] == 2800.0
    assert tuned["patch"]["amp_env"]["attack"] == 0.02

    # Automation via MCP tool
    auto_res = track_set_automation(
        track_id="lead",
        parameter="filter_cutoff",
        interpolation="exponential",
        points=[{"bar": 1, "beat": 1.0, "value": 900.0}, {"bar": 8, "beat": 4.0, "value": 4200.0}],
        project_id=pid,
    )
    assert auto_res["ok"] and auto_res["points_count"] == 2

    # High-level arrangement tools: drum groove, chords, arpeggio, motif variation, section duplicate & vary
    assert compose_drum_groove(track_id="drums", style="pop_basic", start_bar=1, num_bars=4, project_id=pid)["ok"]
    assert compose_chord_progression(
        track_id="gtr", chords=["Am7", "Fmaj7", "C", "G"], start_bar=1, bars_per_chord=1.0, octave=3, project_id=pid
    )["ok"]
    arp_res = compose_arpeggio(
        track_id="arp",
        chords=["Am7", "Fmaj7", "C", "G"],
        start_bar=1,
        bars_per_chord=1.0,
        octave=4,
        pattern="up_down",
        subdivision=0.5,
        octaves=2,
        project_id=pid,
    )
    assert arp_res["ok"] and arp_res["notes_added"] >= 24

    assert notes_edit(
        track_id="lead",
        action="add",
        notes=[
            {"pitch": "A4", "bar": 1, "beat": 1.0, "duration_beats": 1.5, "velocity": 92},
            {"pitch": "C5", "bar": 1, "beat": 2.5, "duration_beats": 1.5, "velocity": 90},
            {"pitch": "E5", "bar": 2, "beat": 1.0, "duration_beats": 2.0, "velocity": 96},
            {"pitch": "D5", "bar": 2, "beat": 3.0, "duration_beats": 1.5, "velocity": 88},
        ],
        project_id=pid,
    )["ok"]

    var_res = compose_motif_variation(
        track_id="lead",
        source_start_bar=1,
        source_end_bar=2,
        target_bar=3,
        variation_type="ending_change",
        project_id=pid,
    )
    assert var_res["ok"] and var_res["notes_added"] == 4

    sec_res = compose_section_duplicate_and_vary(
        source_start_bar=1,
        source_end_bar=4,
        target_start_bar=5,
        new_section_name="Chorus",
        octave_lift_tracks=["arp"],
        velocity_delta=6,
        add_drum_fill=True,
        vary_melody_ending=True,
        project_id=pid,
    )
    assert sec_res["ok"]
    assert set(sec_res["modified_tracks"].keys()) == {"drums", "gtr", "arp", "lead"}

    # Snapshot, Undo/Redo, JSON save/load
    assert project_history_and_storage(action="snapshot_save", snapshot_name="before_mix", project_id=pid)["ok"]
    snaps = project_history_and_storage(action="snapshot_list", project_id=pid)
    assert "before_mix" in snaps["snapshots"]
    assert project_history_and_storage(action="undo", project_id=pid)["ok"]
    assert project_history_and_storage(action="redo", project_id=pid)["ok"]
    assert project_history_and_storage(action="snapshot_restore", snapshot_name="before_mix", project_id=pid)["ok"]
    json_path = tmp_path / "saved_v1.json"
    assert project_history_and_storage(action="save_json", path=str(json_path), project_id=pid)["ok"]
    assert project_history_and_storage(action="load_json", path=str(json_path))["ok"]

    # Corrupt JSON error guard
    bad_json = tmp_path / "corrupt.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    assert not project_history_and_storage(action="load_json", path=str(bad_json))["ok"]

    # Export master WAV, stems WAV, and MIDI
    exp = export_deliverables(
        output_dir=str(tmp_path / "exports"),
        export_wav=True,
        export_stems=True,
        export_mid=True,
        project_id=pid,
    )
    assert exp["ok"]
    stems = exp["artifacts"]["stems"]["stems"]
    assert set(stems.keys()) == {"drums", "gtr", "arp", "lead"}
    for stem_path in stems.values():
        assert Path(stem_path).exists()
        with wave.open(stem_path, "rb") as wf:
            assert wf.getnchannels() == 2
            assert wf.getsampwidth() == 3
            assert wf.getframerate() == 44100


def test_reference_comparison_wav_midi_and_error_guards(tmp_path: Path):
    # Create a clean test project
    pid = "ref_proj"
    assert project_create(
        name="Ref Target",
        project_id=pid,
        bpm=100.0,
        key="C",
        scale="major",
        length_bars=4,
        workspace_dir=str(tmp_path),
    )["ok"]
    assert track_manage(action="add", track_id="ep", name="EP", preset="electric_piano", project_id=pid)["ok"]
    assert track_manage(action="add", track_id="bass", name="Bass", preset="sub_bass", project_id=pid)["ok"]
    assert compose_chord_progression(
        track_id="ep", chords=["C", "Am", "F", "G"], start_bar=1, bars_per_chord=1.0, octave=4, project_id=pid
    )["ok"]
    assert notes_edit(
        track_id="bass",
        action="add",
        notes=[
            {"pitch": "C2", "bar": 1, "beat": 1.0, "duration_beats": 3.5, "velocity": 95},
            {"pitch": "A1", "bar": 2, "beat": 1.0, "duration_beats": 3.5, "velocity": 95},
            {"pitch": "F1", "bar": 3, "beat": 1.0, "duration_beats": 3.5, "velocity": 95},
            {"pitch": "G1", "bar": 4, "beat": 1.0, "duration_beats": 3.5, "velocity": 95},
        ],
        project_id=pid,
    )["ok"]

    # Export WAV & MIDI to use as valid local references
    exp = export_deliverables(
        output_dir=str(tmp_path / "ref_src"),
        export_wav=True,
        export_mid=True,
        project_id=pid,
    )
    wav_ref = exp["artifacts"]["master_wav"]["path"]
    mid_ref = exp["artifacts"]["midi"]["path"]

    # 1. WAV reference registration & comparison
    r_wav = reference_register_and_analyze(path=wav_ref, reference_id="wav_ref_1")
    assert r_wav["ok"]
    assert r_wav["source_type"] == "audio"
    assert 60.0 <= r_wav["analysis"]["estimated_bpm"] <= 180.0
    assert len(r_wav["analysis"]["frequency_bands_7"]) == 7

    cmp_wav = reference_compare(
        reference_id="wav_ref_1",
        mode="preview",
        output_dir=str(tmp_path / "cmp_out"),
        save_report_json="cmp_wav.json",
        project_id=pid,
    )
    assert cmp_wav["ok"]
    assert Path(cmp_wav["comparison_image_path"]).exists()
    assert Path(cmp_wav["comparison_image_path"]).stat().st_size > 5000
    assert Path(cmp_wav["report_json_path"]).exists()
    assert len(cmp_wav["report"]["band_energy_diff_db"]) == 7

    # 2. MIDI reference registration & comparison
    r_mid = reference_register_and_analyze(path=mid_ref, reference_id="mid_ref_1")
    assert r_mid["ok"]
    assert r_mid["source_type"] == "midi"
    assert r_mid["analysis"]["estimated_bpm"] == 100.0
    assert len(reference_list()["references"]) >= 2

    cmp_mid = reference_compare(
        reference_id="mid_ref_1",
        mode="preview",
        output_dir=str(tmp_path / "cmp_out"),
        comparison_image_filename="cmp_midi.png",
        project_id=pid,
    )
    assert cmp_mid["ok"]
    assert Path(cmp_mid["comparison_image_path"]).exists()

    # 3. Error guards: missing, unsupported, corrupt WAV, silent WAV, corrupt MIDI, empty MIDI
    assert reference_register_and_analyze(path=str(tmp_path / "nope.wav"))["error"]["code"] == "FILE_NOT_FOUND"

    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("hello", encoding="utf-8")
    assert reference_register_and_analyze(path=str(txt_file))["error"]["code"] == "UNSUPPORTED_FORMAT"

    corrupt_wav = tmp_path / "corrupt.wav"
    corrupt_wav.write_bytes(b"RIFF____BADDATA")
    assert reference_register_and_analyze(path=str(corrupt_wav))["error"]["code"] == "CORRUPT_FILE"

    silent_wav = tmp_path / "silent.wav"
    write_wav(silent_wav, np.zeros((SR, 2), dtype=np.float64), SR, bit_depth=16)
    assert reference_register_and_analyze(path=str(silent_wav))["error"]["code"] == "SILENT_AUDIO"

    corrupt_mid = tmp_path / "corrupt.mid"
    corrupt_mid.write_bytes(b"NOT_A_MIDI_FILE")
    assert reference_register_and_analyze(path=str(corrupt_mid))["error"]["code"] == "CORRUPT_FILE"

    empty_mid_path = tmp_path / "empty.mid"
    empty_mid = mido.MidiFile()
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("end_of_track", time=0))
    empty_mid.tracks.append(tr)
    empty_mid.save(str(empty_mid_path))
    assert reference_register_and_analyze(path=str(empty_mid_path))["error"]["code"] == "EMPTY_MIDI"
